#!/usr/bin/env python3
"""Benchmark Ollama on the exact same local GGUF and prompts as loopy and llama.cpp.

One command covers every headline metric of the comparison chart:

- single: the per-prompt suite plus tg128 (plain decode, uncached TTFT every round)
- prefill: pp128 / pp512 / pp2048 measured through /api/generate on random uncached prompts
- mtp: speculative decode with the model's built-in MTP head (API option draft_num_predict)
- batch: N concurrent streaming requests with OLLAMA_NUM_PARALLEL=N, same slots and
  formulas as llama_runner.LlamaServerSession.complete_batch (llama:npN in compare.py)

Ollama keeps a prompt cache inside its llama-server runner (including a RAM cache of
earlier prompts). The bench unloads the model before every round so each round starts
from an empty cache, and it records prompt_eval_cached_count for every request.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import check_token_parity, format_parity_label, summarize  # noqa: E402
from llama_runner import (  # noqa: E402
    default_model_path,
    find_free_port,
    get_rss_bytes,
    load_prompts,
    tokenize_with_llama,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ALL_SECTIONS = ("single", "prefill", "mtp", "batch")
PREFILL_SIZES = (128, 512, 2048)

# Common English words used to build random prefill prompts. Random word order plus a
# per-request nonce means no two prompts share a prefix the runner could reuse.
WORDS = (
    "time year people way day man thing woman life child world school state family student group "
    "country problem hand part place case week company system program question work government "
    "number night point home water room mother area money story fact month lot right study book "
    "eye job word business issue side kind head house service friend father power hour game line "
    "end member law car city community name president team minute idea kid body information back "
    "parent face others level office door health person art war history party result change morning "
    "reason research girl guy moment air teacher force education river table window garden market "
    "music paper road light field color train phone heart music voice price plant summer winter "
    "letter animal island valley bridge forest machine engine signal camera doctor village kitchen "
    "travel weather ocean mountain picture library station picture energy method theory figure"
).split()


def process_tree(root_pid: int) -> tuple[list[int], int]:
    """Return (pids, total RSS bytes) for root_pid and all its descendants."""
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss="], stderr=subprocess.DEVNULL, text=True)
    except subprocess.SubprocessError:
        return [root_pid], get_rss_bytes(root_pid)

    children: dict[int, list[int]] = {}
    rss_kb: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, kb = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        rss_kb[pid] = kb
        children.setdefault(ppid, []).append(pid)

    pids: list[int] = []
    stack = [root_pid]
    while stack:
        p = stack.pop()
        if p in pids:
            continue
        pids.append(p)
        stack.extend(children.get(p, []))
    return pids, sum(rss_kb.get(p, 0) for p in pids) * 1024


def get_tree_rss_bytes(root_pid: int) -> int:
    """Sum RSS of root_pid and all descendant processes (captures the ollama runner)."""
    return process_tree(root_pid)[1]


def random_text(n_words: int, rng: random.Random) -> str:
    nonce = uuid.uuid4().hex[:12]
    return f"[{nonce}] " + " ".join(rng.choice(WORDS) for _ in range(max(1, n_words)))


class OllamaServerSession:
    """Context manager for an isolated local `ollama serve` instance or existing server."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        flash_attention: bool = True,
        keep_alive: str = "10m",
        num_parallel: int | None = None,
        models_dir: Path | None = None,
        server_log: Path | None = None,
        startup_timeout_s: float = 60.0,
    ) -> None:
        self.external = base_url is not None
        if base_url:
            self.base_url = base_url.rstrip("/")
            self.host_env = self.base_url.removeprefix("http://").removeprefix("https://")
        else:
            port = find_free_port()
            self.host_env = f"127.0.0.1:{port}"
            self.base_url = f"http://{self.host_env}"
        self.flash_attention = flash_attention
        self.keep_alive = keep_alive
        self.num_parallel = num_parallel
        self.models_dir = models_dir
        self.server_log = server_log
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self.peak_rss_bytes = 0
        self.runner_cmds: list[str] = []
        self.spec_log_lines: list[str] = []
        self._seen_pids: set[int] = set()
        self._stop_rss = threading.Event()
        self._rss_thread: threading.Thread | None = None
        self._stderr_tail: list[str] = []
        self._log_fh: Any = None
        # Linear fit of prompt tokens vs random words: tokens ~= a + b * words.
        self.words_fit: tuple[float, float] | None = None

    def env(self) -> dict[str, str]:
        e = dict(os.environ)
        e["OLLAMA_HOST"] = self.host_env
        e["OLLAMA_FLASH_ATTENTION"] = "1" if self.flash_attention else "0"
        e["OLLAMA_KEEP_ALIVE"] = self.keep_alive
        if self.num_parallel is not None:
            e["OLLAMA_NUM_PARALLEL"] = str(self.num_parallel)
        if self.models_dir is not None:
            e["OLLAMA_MODELS"] = str(self.models_dir)
        return e

    def _poll_rss(self) -> None:
        while not self._stop_rss.is_set() and self.proc is not None:
            if self.proc.poll() is not None:
                break
            pids, rss = process_tree(self.proc.pid)
            self._seen_pids.update(pids)
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            self._stop_rss.wait(0.05)

    def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            line = line.rstrip()
            if self._log_fh is not None:
                self._log_fh.write(line + "\n")
            if "starting llama-server" in line:
                m = re.search(r'cmd="([^"]*)"', line)
                # Drop the random port so identical runner configs dedupe.
                self.runner_cmds.append(re.sub(r" --port \d+", "", m.group(1) if m else line))
            if "draft acceptance" in line or "speculative" in line:
                self.spec_log_lines.append(line)
            self._stderr_tail.append(line)
            if len(self._stderr_tail) > 80:
                self._stderr_tail.pop(0)

    def __enter__(self) -> "OllamaServerSession":
        if not self.external:
            ollama_bin = shutil.which("ollama")
            if not ollama_bin:
                raise FileNotFoundError("ollama binary not found in PATH")
            if self.server_log is not None:
                self.server_log.parent.mkdir(parents=True, exist_ok=True)
                self._log_fh = open(self.server_log, "a", encoding="utf-8", buffering=1)
                self._log_fh.write(f"\n=== ollama serve OLLAMA_NUM_PARALLEL={self.num_parallel} ===\n")
            self.proc = subprocess.Popen(
                [ollama_bin, "serve"],
                env=self.env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            threading.Thread(target=self._drain_stderr, daemon=True).start()
            self._rss_thread = threading.Thread(target=self._poll_rss, daemon=True)
            self._rss_thread.start()

        deadline = time.perf_counter() + self.startup_timeout_s
        while time.perf_counter() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                tail = "\n".join(self._stderr_tail[-30:])
                raise RuntimeError(f"ollama serve exited early (rc={self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/api/version", timeout=1.0) as resp:
                    if resp.status == 200:
                        return self
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(0.1)

        tail = "\n".join(self._stderr_tail[-30:])
        self.__exit__(None, None, None)
        raise TimeoutError(f"ollama serve did not become ready within {self.startup_timeout_s}s:\n{tail}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_rss.set()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self._rss_thread is not None:
            self._rss_thread.join(timeout=1.0)
        # The runner (llama-server) is a child of `ollama serve`. Make sure none outlive it,
        # so the GPU is free the moment this session ends.
        if self.proc is not None:
            for pid in self._seen_pids - {self.proc.pid}:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def _post(self, path: str, payload: dict[str, Any], timeout: float = 600.0) -> Any:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=timeout)

    def _get_json(self, path: str) -> Any:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def version(self) -> str:
        return str(self._get_json("/api/version").get("version", "unknown"))

    def has_model(self, model_name: str) -> bool:
        names = {m.get("name", "") for m in self._get_json("/api/tags").get("models", [])}
        return model_name in names or f"{model_name}:latest" in names

    def show(self, model_name: str) -> dict[str, Any]:
        with self._post("/api/show", {"model": model_name, "verbose": False}, timeout=60.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def loaded(self) -> list[dict[str, Any]]:
        return list(self._get_json("/api/ps").get("models", []))

    def unload(self, model_name: str, timeout_s: float = 60.0) -> None:
        """Unload the model (stops its runner), which also drops every cached prompt."""
        with self._post("/api/generate", {"model": model_name, "keep_alive": 0}, timeout=60.0) as resp:
            resp.read()
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if not self.loaded():
                return
            time.sleep(0.2)
        raise TimeoutError(f"model {model_name} still loaded {timeout_s}s after keep_alive=0")

    def create_local_model(self, model_name: str, gguf_path: Path, ctx_size: int) -> None:
        modelfile_body = "\n".join(
            [
                f"FROM {gguf_path.resolve()}",
                "PARAMETER temperature 0",
                "PARAMETER top_k 1",
                "PARAMETER top_p 1.0",
                "PARAMETER repeat_penalty 1.0",
                "PARAMETER seed 42",
                f"PARAMETER num_ctx {ctx_size}",
                "",
            ]
        )
        with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as mf:
            mf.write(modelfile_body)
            mf_path = Path(mf.name)
        try:
            proc = subprocess.run(
                ["ollama", "create", model_name, "-f", str(mf_path)],
                env=self.env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ollama create {model_name} failed (rc={proc.returncode}):\n"
                    f"stderr:\n{proc.stderr[-2000:]}\nstdout:\n{proc.stdout[-1000:]}"
                )
        finally:
            mf_path.unlink(missing_ok=True)

    def remove_model(self, model_name: str) -> None:
        subprocess.run(
            ["ollama", "rm", model_name],
            env=self.env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    def generate(
        self,
        *,
        model_name: str,
        prompt: str,
        max_tokens: int = 128,
        temp: float = 0.0,
        seed: int = 42,
        ctx_size: int = 8192,
        raw: bool = True,
        extra_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": temp,
            "seed": seed,
            "num_predict": max_tokens,
            "num_ctx": ctx_size,
        }
        if temp == 0.0:
            options.update(
                {
                    "top_k": 1,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "repeat_penalty": 1.0,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                }
            )
        if extra_options:
            options.update(extra_options)
        payload: dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "raw": raw,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": options,
        }

        t_start = time.perf_counter()
        t_first: float | None = None
        text_parts: list[str] = []
        final_obj: dict[str, Any] = {}

        with self._post("/api/generate", payload) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                evt = json.loads(line)
                if evt.get("error"):
                    raise RuntimeError(f"Ollama /api/generate error: {evt['error']}")
                chunk = evt.get("response") or ""
                is_done = bool(evt.get("done"))
                if t_first is None and (chunk or is_done):
                    t_first = time.perf_counter()
                if chunk:
                    text_parts.append(chunk)
                if is_done:
                    final_obj = evt
                    break

        t_end = time.perf_counter()
        if t_first is None:
            t_first = t_end
        total_ms = (t_end - t_start) * 1000.0
        ttft_ms = (t_first - t_start) * 1000.0

        prompt_eval_count = int(final_obj.get("prompt_eval_count", 0))
        prompt_eval_ns = float(final_obj.get("prompt_eval_duration", 0))
        eval_count = int(final_obj.get("eval_count", 0))
        eval_ns = float(final_obj.get("eval_duration", 0))
        load_ns = float(final_obj.get("load_duration", 0))
        total_ns = float(final_obj.get("total_duration", 0))

        prefill_tok_s = (
            prompt_eval_count / (prompt_eval_ns / 1e9) if prompt_eval_ns > 0 and prompt_eval_count > 0 else 0.0
        )
        decode_tok_s = eval_count / (eval_ns / 1e9) if eval_ns > 0 and eval_count > 0 else 0.0

        return {
            "prompt_tokens": prompt_eval_count,
            "prompt_cached_tokens": int(final_obj.get("prompt_eval_cached_count", 0)),
            "generated_tokens": eval_count,
            "ttft_ms": ttft_ms,
            "prefill_ms": prompt_eval_ns / 1e6,
            "prefill_tok_s": prefill_tok_s,
            "decode_ms": eval_ns / 1e6,
            "decode_tok_s": decode_tok_s,
            "load_ms": load_ns / 1e6,
            "server_total_ms": total_ns / 1e6,
            "total_ms": total_ms,
            "text": "".join(text_parts),
            "done_reason": final_obj.get("done_reason"),
            "peak_rss_bytes": self.peak_rss_bytes,
            "_t_start": t_start,
            "_t_first_tok": t_first,
            "_t_end": t_end,
        }

    def warm(
        self,
        *,
        model_name: str,
        ctx_size: int,
        seed: int,
        extra_options: dict[str, Any] | None = None,
    ) -> None:
        """Load the model and run untimed requests over small and large prompt shapes.

        The warm prompts are random text, so they share no prefix with the bench prompts.
        The first call also fits tokens-per-word for the random prefill prompts.
        """
        rng = random.Random()
        kw: dict[str, Any] = dict(model_name=model_name, temp=0.0, seed=seed, ctx_size=ctx_size, raw=True,
                                  extra_options=extra_options)
        self.generate(prompt="Hello", max_tokens=4, **kw)
        small = self.generate(prompt=random_text(100, rng), max_tokens=8, **kw)
        large = self.generate(prompt=random_text(1500, rng), max_tokens=2, **kw)
        if self.words_fit is None and large["prompt_tokens"] > small["prompt_tokens"] > 0:
            b = (large["prompt_tokens"] - small["prompt_tokens"]) / 1400.0
            self.words_fit = (small["prompt_tokens"] - b * 100.0, b)


def strip_private(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def run_concurrent_batch(
    srv: OllamaServerSession,
    *,
    model_name: str,
    prompts: list[dict[str, Any]],
    batch_size: int,
    max_tokens: int,
    ctx_size: int,
    seed: int,
) -> dict[str, Any]:
    """Fire batch_size concurrent streaming requests released by a barrier.

    Slot assignment and every derived metric follow LlamaServerSession.complete_batch
    in bench/llama_runner.py, which produces compare.py's llama:npN rows.
    """
    barrier = threading.Barrier(batch_size)
    slots = [prompts[i % len(prompts)] for i in range(batch_size)]

    def worker(idx: int) -> dict[str, Any]:
        p = slots[idx]
        fmt = p.get("formatted_prompt") or p["prompt"]
        barrier.wait()
        res = srv.generate(
            model_name=model_name,
            prompt=fmt,
            max_tokens=max_tokens,
            temp=float(p.get("temp", 0.0)),
            seed=seed,
            ctx_size=ctx_size,
            raw=True,
        )
        res["slot"] = idx
        res["prompt_id"] = p["id"]
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
        results = list(ex.map(worker, range(batch_size)))

    t0 = min(r["_t_start"] for r in results)
    t_first = min(r["_t_first_tok"] for r in results)
    t_last_ttft = max(r["_t_first_tok"] for r in results)
    t_end = max(r["_t_end"] for r in results)

    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_gen = sum(r["generated_tokens"] for r in results)
    total_wall_ms = (t_end - t0) * 1000.0
    decode_window_ms = max(1e-6, (t_end - t_first) * 1000.0)
    all_prefill_to_end_ms = max(1e-6, (t_end - t_last_ttft) * 1000.0)

    return {
        "batch_size": batch_size,
        "total_prompt_tokens": total_prompt,
        "total_cached_prompt_tokens": sum(r["prompt_cached_tokens"] for r in results),
        "total_generated_tokens": total_gen,
        "prefill_ms": (t_last_ttft - t0) * 1000.0,
        "decode_ms": decode_window_ms,
        "total_wall_ms": total_wall_ms,
        "aggregate_decode_tok_s": total_gen / (decode_window_ms / 1000.0),
        "aggregate_steady_decode_tok_s": total_gen / (all_prefill_to_end_ms / 1000.0),
        "sum_per_stream_decode_tok_s": sum(r["decode_tok_s"] for r in results),
        "aggregate_total_tok_s": (total_prompt + total_gen) / (total_wall_ms / 1000.0),
        "aggregate_e2e_gen_tok_s": total_gen / (total_wall_ms / 1000.0),
        "per_stream_decode_tok_s": (total_gen / (decode_window_ms / 1000.0)) / batch_size,
        "mean_ttft_ms": statistics.fmean(r["ttft_ms"] for r in results),
        "max_ttft_ms": max(r["ttft_ms"] for r in results),
        "peak_rss_bytes": srv.peak_rss_bytes,
        "streams": [strip_private(r) for r in results],
    }


def load_reference_data(
    comparison_json: Path | None,
    baseline_json: Path | None,
    max_tokens: int,
) -> tuple[dict[str, list[int]], dict[str, str]]:
    """Load reference greedy token IDs (preferring FP32 llama_baseline.json) and text."""
    ref_ids: dict[str, list[int]] = {}
    ref_text: dict[str, str] = {}

    if baseline_json and baseline_json.exists():
        bdata = json.loads(baseline_json.read_text(encoding="utf-8"))
        ref_key = f"greedy_{max_tokens}_token_ids"
        for pid, entry in (bdata.get("reference_prompts") or {}).items():
            toks = entry.get(ref_key) or entry.get("greedy_128_token_ids") or []
            if toks:
                ref_ids[pid] = [int(t) for t in toks[:max_tokens]]

    if comparison_json and comparison_json.exists():
        cdata = json.loads(comparison_json.read_text(encoding="utf-8"))
        for rnd in cdata.get("raw_rounds") or []:
            r_prompts = rnd.get("prompts") or {}
            rows = r_prompts.get("llama:none") or []
            for row in rows:
                pid = row.get("id")
                if not pid:
                    continue
                if pid not in ref_ids and row.get("token_ids"):
                    ref_ids[pid] = [int(t) for t in row["token_ids"][:max_tokens]]
                if pid not in ref_text and isinstance(row.get("text"), str):
                    ref_text[pid] = row["text"]
            if ref_text:
                break

    return ref_ids, ref_text


def check_text_match(got_text: str, ref_text: str) -> dict[str, Any]:
    if not ref_text:
        return {"has_ref": False, "exact_match": False, "matched_prefix_chars": 0, "ref_chars": 0}
    n = min(len(got_text), len(ref_text))
    mm = next((i for i in range(n) if got_text[i] != ref_text[i]), None)
    matched = mm if mm is not None else n
    return {
        "has_ref": True,
        "exact_match": got_text == ref_text,
        "matched_prefix_chars": matched,
        "got_chars": len(got_text),
        "ref_chars": len(ref_text),
    }


def try_tokenize(model_path: Path, text: str) -> list[int]:
    if not text:
        return []
    try:
        return tokenize_with_llama(model_path, text, add_special=False, parse_special=True)
    except Exception:
        return []


def summarize_prompt_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "prompt_tokens": entries[0]["prompt_tokens"] if entries else 0,
        "generated_tokens": entries[0]["generated_tokens"] if entries else 0,
        "ttft_ms": summarize([e["ttft_ms"] for e in entries]),
        "ttft_ms_round1": entries[0]["ttft_ms"] if entries else 0.0,
        "prefill_ms": summarize([e["prefill_ms"] for e in entries]),
        "prefill_tok_s": summarize([e["prefill_tok_s"] for e in entries]),
        "decode_ms": summarize([e["decode_ms"] for e in entries]),
        "decode_tok_s": summarize([e["decode_tok_s"] for e in entries]),
        "total_ms": summarize([e["total_ms"] for e in entries]),
        "peak_rss_bytes": summarize([float(e["peak_rss_bytes"]) for e in entries]),
        "max_prompt_cached_tokens": max((e.get("prompt_cached_tokens", 0) for e in entries), default=0),
    }


def summarize_batch_entries(label: str, batch_size: int, entries: list[dict[str, Any]],
                            ref_text: dict[str, str]) -> dict[str, Any]:
    passes = total = 0
    first_fail = None
    for entry in entries:
        for s in entry.get("streams", []):
            ref = ref_text.get(s.get("prompt_id", ""))
            if not ref:
                continue
            total += 1
            tp = check_text_match(s.get("text", ""), ref)
            if tp["exact_match"]:
                passes += 1
            elif first_fail is None:
                first_fail = {"slot": s.get("slot"), "prompt_id": s.get("prompt_id"), **tp}

    def stat(key: str) -> dict[str, float]:
        return summarize([float(e.get(key, 0.0)) for e in entries])

    return {
        "label": label,
        "batch_size": batch_size,
        "total_prompt_tokens": entries[0].get("total_prompt_tokens", 0) if entries else 0,
        "total_generated_tokens": entries[0].get("total_generated_tokens", 0) if entries else 0,
        "total_wall_ms": stat("total_wall_ms"),
        "prefill_ms": stat("prefill_ms"),
        "decode_ms": stat("decode_ms"),
        "aggregate_decode_tok_s": stat("aggregate_decode_tok_s"),
        "aggregate_e2e_gen_tok_s": stat("aggregate_e2e_gen_tok_s"),
        "aggregate_total_tok_s": stat("aggregate_total_tok_s"),
        "per_stream_decode_tok_s": stat("per_stream_decode_tok_s"),
        "mean_ttft_ms": stat("mean_ttft_ms"),
        "peak_rss_bytes": stat("peak_rss_bytes"),
        "max_cached_prompt_tokens": max((e.get("total_cached_prompt_tokens", 0) for e in entries), default=0),
        "slot_text_parity_vs_ollama_single": {
            "passed_slots": passes,
            "total_slots": total,
            "all_pass": total > 0 and passes == total,
            "first_failure": first_fail,
        },
    }


def format_markdown_summary(
    ollama_summary: dict[str, Any],
    comparison_json: Path | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# Ollama benchmark summary")
    lines.append("")
    lines.append(f"- Timestamp (UTC): `{ollama_summary['generated_at_utc']}`")
    lines.append(f"- Ollama version: `{ollama_summary['ollama_version']}`")
    lines.append(f"- Model GGUF: `{ollama_summary['model']}`")
    lines.append(f"- Rounds: `{ollama_summary['rounds']}`")
    lines.append("")

    syn = ollama_summary.get("synthetic", {})
    tg = syn.get("tg128")
    pp_rows = [(k, syn[k]) for k in (f"pp{n}" for n in PREFILL_SIZES) if k in syn]
    if tg or pp_rows:
        lines.append("## Synthetic (Ollama API, not a dedicated bench tool)")
        lines.append("")
        lines.append("| Case | tok/s (median) | Prompt tokens (median) |")
        lines.append("| --- | ---: | ---: |")
        for key, row in pp_rows:
            lines.append(
                f"| `{key}` | {row['tok_per_sec']['median']:.1f} | {row['prompt_tokens']['median']:.0f} |"
            )
        if tg:
            lines.append(f"| `tg128` | {tg['decode_tok_s']['median']:.2f} | {tg['prompt_tokens']} |")
        lines.append("")

    if ollama_summary.get("prompts"):
        lines.append("## End-to-end prompt suite (Ollama, plain decode)")
        lines.append("")
        lines.append(
            "| Prompt | Prompt toks | Gen toks | TTFT ms (median) | TTFT ms (round 1) | Prefill tok/s | Decode tok/s | Greedy parity |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for pid, st in ollama_summary["prompts"].items():
            par = format_parity_label(st.get("parity", {}))
            lines.append(
                f"| `{pid}` | {st['prompt_tokens']} | {st['generated_tokens']} | "
                f"{st['ttft_ms']['median']:.1f} | {st.get('ttft_ms_round1', 0.0):.1f} | "
                f"{st['prefill_tok_s']['median']:.1f} | {st['decode_tok_s']['median']:.2f} | {par} |"
            )
        lines.append("")

    spec = ollama_summary.get("speculative") or {}
    if spec:
        lines.append("## Speculative decode (Ollama MTP)")
        lines.append("")
        lines.append(f"- Supported: `{spec.get('supported')}`; mode: `{spec.get('mode')}`")
        lines.append(f"- Evidence: {spec.get('evidence')}")
        lines.append("")
        if spec.get("prompts"):
            lines.append("| Prompt | Decode tok/s MTP | Decode tok/s plain | TTFT ms MTP | Text equals plain |")
            lines.append("| --- | ---: | ---: | ---: | --- |")
            for pid, st in spec["prompts"].items():
                plain = ollama_summary.get("prompts", {}).get(pid, {}).get("decode_tok_s", {}).get("median", 0.0)
                same = st.get("text_parity_vs_plain", {}).get("exact_match")
                lines.append(
                    f"| `{pid}` | {st['decode_tok_s']['median']:.2f} | {plain:.2f} | "
                    f"{st['ttft_ms']['median']:.1f} | {same} |"
                )
            lines.append("")

    if ollama_summary.get("batches"):
        lines.append("## Concurrent users (Ollama, OLLAMA_NUM_PARALLEL=N)")
        lines.append("")
        lines.append(
            "| Mode | Wall ms | Agg decode tok/s | Agg e2e gen tok/s | Agg total tok/s | Per-stream tok/s | Mean TTFT ms | Gen toks | Text parity |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for b in ollama_summary["batches"]:
            sp = b.get("slot_text_parity_vs_ollama_single", {})
            lines.append(
                f"| `{b['label']}` | {b['total_wall_ms']['median']:.1f} | {b['aggregate_decode_tok_s']['median']:.1f} | "
                f"{b['aggregate_e2e_gen_tok_s']['median']:.1f} | {b['aggregate_total_tok_s']['median']:.1f} | "
                f"{b['per_stream_decode_tok_s']['median']:.2f} | {b['mean_ttft_ms']['median']:.1f} | "
                f"{b['total_generated_tokens']} | {sp.get('passed_slots', 0)}/{sp.get('total_slots', 0)} |"
            )
        lines.append("")

    if comparison_json and comparison_json.exists() and ollama_summary.get("prompts"):
        cmp_data = json.loads(comparison_json.read_text(encoding="utf-8"))
        spec_prompts = spec.get("prompts") or {}
        lines.append("## 3-way decode comparison (loopy vs llama.cpp vs Ollama)")
        lines.append("")
        lines.append(
            "| Prompt | loopy:off | loopy:mtp | llama:none | llama:draft-mtp | ollama | ollama:mtp | loopy:off vs ollama | loopy best vs ollama best |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for pid, o_st in ollama_summary["prompts"].items():
            c_modes = cmp_data.get("prompts", {}).get(pid, {})

            def cm(label: str) -> float:
                return c_modes.get(label, {}).get("decode_tok_s", {}).get("median", 0.0)

            lp_off, lp_mtp, lp_auto = cm("loopy:off"), cm("loopy:mtp"), cm("loopy:auto")
            o_dec = o_st["decode_tok_s"]["median"]
            o_mtp = spec_prompts.get(pid, {}).get("decode_tok_s", {}).get("median", 0.0)
            lp_best = max(lp_off, lp_mtp, lp_auto)
            o_best = max(o_dec, o_mtp)
            r_off = f"{lp_off / o_dec:.2f}x" if o_dec > 0 and lp_off > 0 else "N/A"
            r_best = f"{lp_best / o_best:.2f}x" if o_best > 0 and lp_best > 0 else "N/A"
            lines.append(
                f"| `{pid}` | {lp_off:.2f} | {lp_mtp:.2f} | {cm('llama:none'):.2f} | {cm('llama:draft-mtp'):.2f} | "
                f"{o_dec:.2f} | {o_mtp:.2f} | {r_off} | {r_best} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--model-name", type=str, default="loopy-gemma4-26b-q4")
    parser.add_argument("--prompts-json", type=Path, default=REPO_ROOT / "bench/prompts.json")
    parser.add_argument("--comparison-json", type=Path, default=REPO_ROOT / "bench/results/comparison_5090.json")
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "bench/results/ollama_5090.json")
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ctx-size", type=int, default=8192, help="num_ctx for single-stream sections")
    parser.add_argument(
        "--sections",
        type=str,
        default=",".join(ALL_SECTIONS),
        help="Comma-separated subset of: single,prefill,mtp,batch",
    )
    parser.add_argument("--batch-sizes", type=str, default="8,16")
    parser.add_argument(
        "--batch-ctx-size",
        type=int,
        default=8192,
        help="num_ctx per request in batch runs; Ollama gives every parallel slot this much context",
    )
    parser.add_argument("--mtp-draft-n", type=int, default=3, help="draft_num_predict for the MTP section")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Start from the existing --out-json and replace only the sections run now",
    )
    parser.add_argument("--models-dir", type=Path, default=None, help="OLLAMA_MODELS (default ~/.ollama/models)")
    parser.add_argument("--server-log", type=Path, default=None, help="Append the ollama serve log here")
    parser.add_argument("--base-url", type=str, default=None, help="Reuse an already-running Ollama URL")
    parser.add_argument("--skip-create", action="store_true", help="Assume --model-name already exists in Ollama")
    parser.add_argument("--cleanup-model", action="store_true", help="Run `ollama rm` on --model-name after bench")
    args = parser.parse_args()

    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    bad = [s for s in sections if s not in ALL_SECTIONS]
    if bad:
        parser.error(f"unknown sections: {bad}")
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()] if "batch" in sections else []
    if args.base_url and batch_sizes:
        parser.error("batch needs to restart ollama serve with OLLAMA_NUM_PARALLEL; drop --base-url")
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    models_dir = args.models_dir or Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama/models")

    baseline_json_path: Path | None = args.baseline_json
    if baseline_json_path is None and "gemma" in args.model.name.lower():
        baseline_json_path = REPO_ROOT / "bench/results/llama_baseline.json"

    prompts_raw = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    prompts = load_prompts(args.prompts_json)
    ref_ids_map, ref_text_map = load_reference_data(args.comparison_json, baseline_json_path, args.max_tokens)

    # Short prompt for tg128 that avoids early EOS and keeps KV cache minimal,
    # using the model's chat template format from prompts_json.
    chat_tmpl = (
        prompts_raw.get("chat_template_format") if isinstance(prompts_raw, dict) else None
    ) or "<|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    tg128_prompt = (
        chat_tmpl.format(prompt="Count upward starting from 1, writing one number per word with commas and no stopping.")
        + "1, 2, 3,"
    )

    output: dict[str, Any] = {}
    if args.merge and args.out_json.exists():
        output = json.loads(args.out_json.read_text(encoding="utf-8"))

    plain_opts: dict[str, Any] = {}
    mtp_opts: dict[str, Any] = {"draft_num_predict": args.mtp_draft_n}
    tg128_samples: list[dict[str, Any]] = []
    prompt_samples: dict[str, list[dict[str, Any]]] = {p["id"]: [] for p in prompts}
    mtp_tg_samples: list[dict[str, Any]] = []
    mtp_samples: dict[str, list[dict[str, Any]]] = {p["id"]: [] for p in prompts}
    pp_samples: dict[str, list[dict[str, Any]]] = {f"pp{n}": [] for n in PREFILL_SIZES}
    raw_rounds: list[dict[str, Any]] = []
    runner_cmds: dict[str, list[str]] = {}
    model_info: dict[str, Any] = {}
    spec_log_lines: list[str] = []
    ollama_ver = output.get("ollama_version", "unknown")
    run_single = "single" in sections
    run_prefill = "prefill" in sections
    run_mtp = "mtp" in sections

    def run_tokens(srv: OllamaServerSession, prompt: str, temp: float, opts: dict[str, Any]) -> dict[str, Any]:
        return srv.generate(
            model_name=args.model_name,
            prompt=prompt,
            max_tokens=args.max_tokens,
            temp=temp,
            seed=args.seed,
            ctx_size=args.ctx_size,
            raw=True,
            extra_options=opts,
        )

    def log_row(tag: str, res: dict[str, Any]) -> None:
        print(
            f"  {tag:22s}: prompt={res['prompt_tokens']} cached={res['prompt_cached_tokens']} "
            f"gen={res['generated_tokens']} ttft={res['ttft_ms']:.1f}ms pp={res['prefill_tok_s']:.1f} tok/s "
            f"tg={res['decode_tok_s']:.2f} tok/s",
            file=sys.stderr,
        )

    created_here = False
    if run_single or run_prefill or run_mtp:
        with OllamaServerSession(base_url=args.base_url, num_parallel=1, models_dir=models_dir,
                                 server_log=args.server_log) as srv:
            ollama_ver = srv.version()
            print(f"Ollama server ready at {srv.base_url} (version {ollama_ver})", file=sys.stderr)
            if not args.skip_create and not srv.has_model(args.model_name):
                print(f"Creating local Ollama model '{args.model_name}' from {args.model}...", file=sys.stderr)
                t_create = time.perf_counter()
                srv.create_local_model(args.model_name, args.model, ctx_size=args.ctx_size)
                created_here = True
                print(f"Created '{args.model_name}' in {time.perf_counter() - t_create:.1f}s", file=sys.stderr)
            model_info = srv.show(args.model_name).get("model_info", {}) or {}

            for r in range(1, args.rounds + 1):
                print(f"\n=== [Ollama] Round {r}/{args.rounds} ===", file=sys.stderr)
                round_rec: dict[str, Any] = {"round": r}

                if run_single or run_prefill:
                    # A fresh runner per round: no prompt from an earlier round is cached.
                    srv.unload(args.model_name)
                    srv.warm(model_name=args.model_name, ctx_size=args.ctx_size, seed=args.seed,
                             extra_options=plain_opts)
                if run_single:
                    tg_res = run_tokens(srv, tg128_prompt, 0.0, plain_opts)
                    tg128_samples.append(tg_res)
                    round_rec["tg128"] = strip_private(tg_res)
                    log_row("tg128", tg_res)
                    round_rec["prompts"] = []
                    for p in prompts:
                        pid = p["id"]
                        res = run_tokens(srv, p.get("formatted_prompt") or p["prompt"], float(p.get("temp", 0.0)),
                                         plain_opts)
                        res["id"] = pid
                        if r == 1:
                            res["token_ids"] = try_tokenize(args.model, res["text"])
                        prompt_samples[pid].append(res)
                        round_rec["prompts"].append(strip_private(res))
                        log_row(pid, res)
                if run_prefill:
                    a, b = srv.words_fit or (8.0, 1.0)
                    rng = random.Random()
                    round_rec["prefill"] = {}
                    for n in PREFILL_SIZES:
                        n_words = max(1, round((n - a) / b))
                        res = srv.generate(model_name=args.model_name, prompt=random_text(n_words, rng),
                                           max_tokens=1, temp=0.0, seed=args.seed, ctx_size=args.ctx_size,
                                           raw=True, extra_options=plain_opts)
                        res.pop("text", None)
                        pp_samples[f"pp{n}"].append(res)
                        round_rec["prefill"][f"pp{n}"] = strip_private(res)
                        log_row(f"pp{n}", res)

                if run_mtp:
                    srv.unload(args.model_name)
                    srv.warm(model_name=args.model_name, ctx_size=args.ctx_size, seed=args.seed,
                             extra_options=mtp_opts)
                    tg_res = run_tokens(srv, tg128_prompt, 0.0, mtp_opts)
                    mtp_tg_samples.append(tg_res)
                    round_rec["mtp"] = {"tg128": strip_private(tg_res), "prompts": []}
                    log_row("mtp tg128", tg_res)
                    for p in prompts:
                        pid = p["id"]
                        res = run_tokens(srv, p.get("formatted_prompt") or p["prompt"], float(p.get("temp", 0.0)),
                                         mtp_opts)
                        res["id"] = pid
                        mtp_samples[pid].append(res)
                        round_rec["mtp"]["prompts"].append(strip_private(res))
                        log_row(f"mtp {pid}", res)

                raw_rounds.append(round_rec)
            srv.unload(args.model_name)
            runner_cmds["single"] = list(dict.fromkeys(srv.runner_cmds))
            spec_log_lines = srv.spec_log_lines[-20:]

    # Text references for batch slot parity: this run's plain round-1 text, else a merged one.
    plain_text: dict[str, str] = {pid: e[0]["text"] for pid, e in prompt_samples.items() if e}
    if not plain_text and output.get("raw_rounds"):
        for row in output["raw_rounds"][0].get("prompts", []):
            plain_text[row["id"]] = row.get("text", "")

    batch_results: list[dict[str, Any]] = []
    for bsz in batch_sizes:
        label = f"ollama:np{bsz}"
        entries: list[dict[str, Any]] = []
        b_rounds: list[dict[str, Any]] = []
        with OllamaServerSession(num_parallel=bsz, models_dir=models_dir, server_log=args.server_log) as srv:
            ollama_ver = srv.version()
            if not args.skip_create and not srv.has_model(args.model_name):
                srv.create_local_model(args.model_name, args.model, ctx_size=args.ctx_size)
                created_here = True
            for r in range(1, args.rounds + 1):
                print(f"\n=== [Ollama batch={bsz}] Round {r}/{args.rounds} ===", file=sys.stderr)
                srv.unload(args.model_name)
                srv.warm(model_name=args.model_name, ctx_size=args.batch_ctx_size, seed=args.seed)
                res = run_concurrent_batch(srv, model_name=args.model_name, prompts=prompts, batch_size=bsz,
                                           max_tokens=args.max_tokens, ctx_size=args.batch_ctx_size, seed=args.seed)
                entries.append(res)
                b_rounds.append({"round": r, label: res})
                print(
                    f"  {label}: wall={res['total_wall_ms']:.1f}ms agg_decode={res['aggregate_decode_tok_s']:.1f} "
                    f"tok/s mean_ttft={res['mean_ttft_ms']:.1f}ms gen={res['total_generated_tokens']} "
                    f"cached={res['total_cached_prompt_tokens']}",
                    file=sys.stderr,
                )
            srv.unload(args.model_name)
            runner_cmds[label] = list(dict.fromkeys(srv.runner_cmds))
        st = summarize_batch_entries(label, bsz, entries, plain_text)
        batch_results.append({**st, "ctx_per_slot": args.batch_ctx_size, "modes": {label: st}, "raw_rounds": b_rounds})

    if args.cleanup_model and created_here:
        with OllamaServerSession(models_dir=models_dir) as srv:
            srv.remove_model(args.model_name)

    # ---- assemble JSON ----
    output.update(
        {
            "schema_version": 2,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "ollama_version": ollama_ver,
            "model": str(args.model),
            "ollama_model_name": args.model_name,
            "rounds": args.rounds,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "ctx_size": args.ctx_size,
        }
    )
    settings = dict(output.get("settings") or {})
    settings.update(
        {
            "flash_attention": True,
            "kv_cache_type": os.environ.get("OLLAMA_KV_CACHE_TYPE") or "f16 (Ollama default)",
            "prompt_cache": "Ollama cannot disable it per request; the model is unloaded before every round",
            "sections_last_run": sections,
        }
    )
    settings.setdefault("runner_cmds", {}).update(runner_cmds)
    output["settings"] = settings

    if run_single or run_prefill:
        syn = dict(output.get("synthetic") or {})
        if run_single:
            syn["tg128"] = {
                "prompt_tokens": tg128_samples[0]["prompt_tokens"] if tg128_samples else 0,
                "generated_tokens": tg128_samples[0]["generated_tokens"] if tg128_samples else 0,
                "decode_tok_s": summarize([e["decode_tok_s"] for e in tg128_samples]),
                "tok_per_sec": summarize([e["decode_tok_s"] for e in tg128_samples]),
                "decode_ms": summarize([e["decode_ms"] for e in tg128_samples]),
                "wall_ms": summarize([e["total_ms"] for e in tg128_samples]),
                "samples_tok_s": [e["decode_tok_s"] for e in tg128_samples],
            }
        if run_prefill:
            for key, entries in pp_samples.items():
                syn[key] = {
                    "method": "Ollama /api/generate, raw random prompt with a unique nonce, num_predict=1; "
                    "tok/s = prompt_eval_count / prompt_eval_duration",
                    "target_prompt_tokens": int(key[2:]),
                    "prompt_tokens": summarize([float(e["prompt_tokens"]) for e in entries]),
                    "tok_per_sec": summarize([e["prefill_tok_s"] for e in entries]),
                    "wall_ms": summarize([e["prefill_ms"] for e in entries]),
                    "ttft_ms": summarize([e["ttft_ms"] for e in entries]),
                    "samples_tok_s": [e["prefill_tok_s"] for e in entries],
                    "samples_prompt_tokens": [e["prompt_tokens"] for e in entries],
                    "max_prompt_cached_tokens": max((e["prompt_cached_tokens"] for e in entries), default=0),
                }
        output["synthetic"] = syn

    if run_single:
        prompt_summary: dict[str, Any] = {}
        for p in prompts:
            pid = p["id"]
            entries = prompt_samples[pid]
            ref_ids = ref_ids_map.get(pid, [])
            got_ids = entries[0].get("token_ids", []) if entries else []
            st = summarize_prompt_entries(entries)
            st["parity"] = check_token_parity(
                got_ids, ref_ids[: len(got_ids)] if ref_ids and len(ref_ids) >= len(got_ids) else ref_ids
            )
            st["text_parity"] = check_text_match(entries[0]["text"] if entries else "", ref_text_map.get(pid, ""))
            prompt_summary[pid] = st
        output["prompts"] = prompt_summary

    if run_single or run_prefill or run_mtp:
        old_rounds = output.get("raw_rounds") or [] if args.merge else []
        merged = []
        for i, rec in enumerate(raw_rounds):
            base = dict(old_rounds[i]) if i < len(old_rounds) else {}
            base.update(rec)
            merged.append(base)
        output["raw_rounds"] = merged

    if run_mtp:
        nextn = next((v for k, v in model_info.items() if k.endswith("nextn_predict_layers")), None)
        mtp_cmds = [c for c in runner_cmds.get("single", []) if "--spec-type" in c]
        plain_cmds = [c for c in runner_cmds.get("single", []) if "--spec-type" not in c]
        spec_prompts: dict[str, Any] = {}
        for p in prompts:
            pid = p["id"]
            entries = mtp_samples[pid]
            st = summarize_prompt_entries(entries)
            st["text_parity_vs_plain"] = check_text_match(entries[0]["text"] if entries else "",
                                                          plain_text.get(pid, ""))
            spec_prompts[pid] = st
        output["speculative"] = {
            "supported": bool(mtp_cmds),
            "mode": f"draft-mtp (built-in nextn head), API option draft_num_predict={args.mtp_draft_n}",
            "draft_num_predict": args.mtp_draft_n,
            "evidence": (
                f"Ollama {ollama_ver} runs GGUF models through its bundled llama-server. The GGUF reports "
                f"nextn_predict_layers={nextn}. Without draft_num_predict the runner starts with no --spec-type "
                "and llama-server logs the nextn tensors as unused. With the request option "
                f"draft_num_predict={args.mtp_draft_n}, Ollama restarts the runner with "
                f"--spec-type draft-mtp --spec-draft-n-max {args.mtp_draft_n}. Ollama's Modelfile docs say: "
                "'Separate draft models default to 4; embedded MTP tensors require setting this parameter. "
                "Set to 0 to disable speculative drafting.'"
            ),
            "default_enabled": False,
            "runner_cmd_mtp": mtp_cmds[-1] if mtp_cmds else None,
            "runner_cmd_plain": plain_cmds[-1] if plain_cmds else None,
            "server_spec_log": spec_log_lines,
            "tg128": {
                "decode_tok_s": summarize([e["decode_tok_s"] for e in mtp_tg_samples]),
                "generated_tokens": mtp_tg_samples[0]["generated_tokens"] if mtp_tg_samples else 0,
            },
            "prompts": spec_prompts,
        }

    if batch_sizes:
        output["batch_ctx_size"] = args.batch_ctx_size
        output["batches"] = batch_results
        output["batch"] = batch_results[0]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")

    md = format_markdown_summary(output, comparison_json=args.comparison_json)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved {args.out_json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
