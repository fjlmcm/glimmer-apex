#!/usr/bin/env python3
"""Shared helpers for driving llama.cpp tools and parsing benchmark outputs."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def resolve_llama_bin(name: str) -> str:
    bin_dir = os.environ.get("LLAMA_BIN_DIR")
    if bin_dir:
        candidate = Path(bin_dir) / name
        if candidate.exists():
            return str(candidate)
    return name


def default_model_path() -> Path:
    return Path(
        os.environ.get(
            "LOOPY_MODEL",
            Path.home() / ".cache/loopy/models/gemma-4-26B_q4_0-it.gguf",
        )
    )


def default_assistant_path() -> Path:
    env_val = os.environ.get("LOOPY_ASSISTANT")
    if env_val:
        return Path(env_val)
    p1 = Path.home() / ".cache/loopy/models/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
    if p1.exists():
        return p1
    return Path.home() / ".cache/loopy/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"


def default_q2_k_path() -> Path:
    return Path(
        os.environ.get(
            "LOOPY_Q2K_MODEL",
            Path.home() / ".cache/loopy/models/google_gemma-4-26B-A4B-it-Q2_K.gguf",
        )
    )


def default_qwen4_path() -> Path:
    return Path(
        os.environ.get(
            "LOOPY_QWEN4_MODEL",
            Path.home() / ".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf",
        )
    )


def default_inkling2_path() -> Path:
    return Path(
        os.environ.get(
            "LOOPY_INKLING2_MODEL",
            Path.home() / ".cache/loopy/models/Inkling-2-Mini-NVFP4.gguf",
        )
    )


def load_prompts(prompts_path: str | Path) -> list[dict[str, Any]]:
    with open(prompts_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "prompts" in data:
        return list(data["prompts"])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported prompts JSON format in {prompts_path}")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_rss_bytes(pid: int) -> int:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return int(out) * 1024
    except (subprocess.SubprocessError, ValueError):
        pass
    return 0


def parse_trailing_json(text: str) -> Any:
    """Parse JSON from stdout that may include preceding ggml/Metal log lines."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty command output where JSON was expected")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    # Scan lines backwards to locate trailing JSON after Metal/ggml init logs.
    lines = stripped.splitlines()
    for start in range(len(lines) - 1, -1, -1):
        line = lines[start].lstrip()
        if line.startswith("[") or line.startswith("{"):
            candidate = "\n".join(lines[start:])
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not locate valid JSON in output:\n{stripped[-1000:]}")


def tokenize_with_llama(
    model_path: str | Path,
    text: str,
    add_special: bool = True,
    parse_special: bool = True,
) -> list[int]:
    cmd = [resolve_llama_bin("llama-tokenize"), "-m", str(model_path), "--stdin", "--ids"]
    if not add_special:
        cmd.append("--no-bos")
    if not parse_special:
        cmd.append("--no-parse-special")
    proc = subprocess.run(
        cmd,
        input=text.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    ids = parse_trailing_json(proc.stdout.decode("utf-8", errors="replace"))
    if not isinstance(ids, list):
        raise ValueError(f"Expected token ID list from llama-tokenize, got {type(ids)}")
    return [int(x) for x in ids]


def run_llama_bench(
    model_path: str | Path,
    pp_sizes: tuple[int, ...] = (128, 512, 2048),
    tg_sizes: tuple[int, ...] = (128, 256),
    reps: int = 3,
    ngl: int = 99,
    fa: str = "on",
    no_warmup: bool = False,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    base_cmd = [
        resolve_llama_bin("llama-bench"),
        "-m",
        str(model_path),
        "-ngl",
        str(ngl),
        "-fa",
        fa,
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    if no_warmup:
        base_cmd.append("--no-warmup")

    runs = []
    if pp_sizes:
        runs.append(base_cmd + ["-p", ",".join(str(x) for x in pp_sizes), "-n", "0"])
    if tg_sizes:
        runs.append(base_cmd + ["-p", "0", "-n", ",".join(str(x) for x in tg_sizes)])

    for cmd in runs:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        rows = parse_trailing_json(proc.stdout)
        for row in rows:
            n_prompt = int(row.get("n_prompt", 0))
            n_gen = int(row.get("n_gen", 0))
            if n_prompt > 0 and n_gen == 0:
                key = f"pp{n_prompt}"
            elif n_gen > 0 and n_prompt == 0:
                key = f"tg{n_gen}"
            else:
                key = f"pp{n_prompt}_tg{n_gen}"
            avg_ns = float(row.get("avg_ns", 0.0))
            avg_ts = float(row.get("avg_ts", 0.0))
            stddev_ts = float(row.get("stddev_ts", 0.0))
            samples_ts = [float(x) for x in row.get("samples_ts", [])]
            results[key] = {
                "n_prompt": n_prompt,
                "n_gen": n_gen,
                "wall_ms": avg_ns / 1e6,
                "tok_per_sec": avg_ts,
                "stddev_tok_s": stddev_ts,
                "samples_tok_s": samples_ts,
                "raw": row,
            }
    return results


class LlamaServerSession:
    """Context manager running llama-server on a local port and tracking peak RSS."""

    def __init__(
        self,
        model_path: str | Path,
        assistant_path: str | Path | None = None,
        spec_mode: str = "none",
        draft_len: int = 3,
        ctx_size: int = 8192,
        n_parallel: int = 1,
        ngl: int = 99,
        fa: str = "on",
        port: int = 0,
        startup_timeout_s: float = 180.0,
        extra_args: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.assistant_path = Path(assistant_path) if assistant_path else None
        self.spec_mode = spec_mode
        self.draft_len = draft_len
        self.ctx_size = ctx_size
        self.n_parallel = n_parallel
        self.ngl = ngl
        self.fa = fa
        self.port = port or find_free_port()
        self.startup_timeout_s = startup_timeout_s
        self.extra_args = list(extra_args or [])
        self.proc: subprocess.Popen[str] | None = None
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.model_load_ms = 0.0
        self.peak_rss_bytes = 0
        self._stop_rss = threading.Event()
        self._rss_thread: threading.Thread | None = None
        self._stderr_tail: list[str] = []

    def _poll_rss(self) -> None:
        while not self._stop_rss.is_set() and self.proc is not None:
            if self.proc.poll() is not None:
                break
            rss = get_rss_bytes(self.proc.pid)
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            self._stop_rss.wait(0.05)

    def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_tail.append(line.rstrip())
            if len(self._stderr_tail) > 80:
                self._stderr_tail.pop(0)

    def __enter__(self) -> "LlamaServerSession":
        cmd = [
            resolve_llama_bin("llama-server"),
            "-m",
            str(self.model_path),
            "-ngl",
            str(self.ngl),
            "-fa",
            self.fa,
            "-c",
            str(self.ctx_size),
            "-np",
            str(self.n_parallel),
            "--no-cache-prompt",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--metrics",
            "--reasoning",
            "off",
        ]
        if self.spec_mode in ("none", "off"):
            cmd.extend(["--spec-type", "none"])
        elif self.spec_mode in ("ngram", "ngram-simple"):
            cmd.extend(
                [
                    "--spec-type",
                    "ngram-simple",
                    "--spec-draft-n-max",
                    str(self.draft_len),
                ]
            )
        elif self.spec_mode == "ngram-mod":
            cmd.extend(
                [
                    "--spec-type",
                    "ngram-mod",
                    "--spec-draft-n-max",
                    str(self.draft_len),
                ]
            )
        elif self.spec_mode in ("draft-mtp", "mtp"):
            if self.assistant_path is not None:
                if not self.assistant_path.exists():
                    raise FileNotFoundError(
                        f"MTP assistant GGUF not found for spec_mode={self.spec_mode}: {self.assistant_path}"
                    )
                cmd.extend(
                    [
                        "--spec-type",
                        "draft-mtp",
                        "--model-draft",
                        str(self.assistant_path),
                        "--spec-draft-n-max",
                        str(self.draft_len),
                        "-ngld",
                        str(self.ngl),
                    ]
                )
            else:
                # Built-in MTP (e.g., Qwen4-35B-A3B nextn_predict_layers=1 in main GGUF).
                cmd.extend(
                    [
                        "--spec-type",
                        "draft-mtp",
                        "--spec-draft-n-max",
                        str(self.draft_len),
                    ]
                )
        elif self.spec_mode == "draft-dspark":
            if self.assistant_path is None or not self.assistant_path.exists():
                raise FileNotFoundError(f"DSpark drafter GGUF not found: {self.assistant_path}")
            cmd.extend(
                [
                    "--spec-type",
                    "draft-dspark",
                    "--model-draft",
                    str(self.assistant_path),
                    "--spec-draft-n-max",
                    str(self.draft_len),
                    "-ngld",
                    str(self.ngl),
                ]
            )
        else:
            raise ValueError(f"Unsupported llama-server spec_mode: {self.spec_mode}")
        cmd.extend(self.extra_args)

        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        self._rss_thread = threading.Thread(target=self._poll_rss, daemon=True)
        self._rss_thread.start()

        deadline = t0 + self.startup_timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                tail = "\n".join(self._stderr_tail[-30:])
                raise RuntimeError(
                    f"llama-server exited early (rc={self.proc.returncode}):\n{tail}"
                )
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        self.model_load_ms = (time.perf_counter() - t0) * 1000.0
                        return self
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(0.1)

        tail = "\n".join(self._stderr_tail[-30:])
        self.__exit__(None, None, None)
        raise TimeoutError(
            f"llama-server did not become healthy within {self.startup_timeout_s}s:\n{tail}"
        )

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_rss.set()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self._rss_thread is not None:
            self._rss_thread.join(timeout=1.0)

    def warmup(self) -> None:
        self.complete("Hello", max_tokens=4, temp=0.0)

    def _post_json(self, path: str, payload: dict[str, Any]) -> urllib.request.addinfourl:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=600.0)

    def complete(
        self,
        prompt: str,
        max_tokens: int = 128,
        temp: float = 0.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        res = self._complete_raw(prompt, max_tokens=max_tokens, temp=temp, seed=seed)
        return {k: v for k, v in res.items() if not k.startswith("_")}

    def _complete_raw(
        self,
        prompt: str,
        max_tokens: int = 128,
        temp: float = 0.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temp,
            "seed": seed,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": True,
        }
        if temp == 0.0:
            payload.update(
                {
                    "top_k": 1,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "typical_p": 1.0,
                    "repeat_penalty": 1.0,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                    "dry_multiplier": 0.0,
                    "samplers": ["top_k", "temperature"],
                }
            )

        t_start = time.perf_counter()
        ttft_ms: float | None = None
        t_first_tok_abs: float | None = None
        text_parts: list[str] = []
        stream_tokens: list[int] = []
        final_obj: dict[str, Any] = {}

        with self._post_json("/completion", payload) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                evt = json.loads(body)
                content = evt.get("content") or ""
                toks = evt.get("tokens") or []
                is_stop = bool(evt.get("stop"))
                if ttft_ms is None and (content or toks or is_stop):
                    t_first_tok_abs = time.perf_counter()
                    ttft_ms = (t_first_tok_abs - t_start) * 1000.0
                if content:
                    text_parts.append(content)
                if toks and not is_stop:
                    stream_tokens.extend(int(t) for t in toks)
                if is_stop:
                    final_obj = evt
                    if toks and not stream_tokens:
                        stream_tokens = [int(t) for t in toks]
                    break

        t_end_abs = time.perf_counter()
        total_ms = (t_end_abs - t_start) * 1000.0
        timings = final_obj.get("timings") or {}

        # llama-server holds back a token whose bytes end mid UTF-8 character and then
        # sends only the completing token's id with the merged text, so the streamed id
        # list can come up short (seen on superscript digits). Fetch the ids again
        # without streaming when the stream sent none or fewer than predicted_n.
        token_ids_source = "stream"
        pred_n_reported = int(timings.get("predicted_n", -1))
        short_stream = 0 <= pred_n_reported != len(stream_tokens)
        if (not stream_tokens or short_stream) and max_tokens > 0:
            non_stream = dict(payload)
            non_stream["stream"] = False
            with self._post_json("/completion", non_stream) as resp2:
                ns_obj = json.loads(resp2.read().decode("utf-8"))
            ns_tokens = [int(t) for t in (ns_obj.get("tokens") or [])]
            if ns_tokens and (not stream_tokens or len(ns_tokens) > len(stream_tokens)):
                stream_tokens = ns_tokens
                token_ids_source = "non_stream_refetch"
            if not timings:
                timings = ns_obj.get("timings") or {}

        prompt_n = int(timings.get("prompt_n", 0))
        prompt_ms = float(timings.get("prompt_ms", 0.0))
        prompt_tps = float(timings.get("prompt_per_second", 0.0))
        pred_n = int(timings.get("predicted_n", len(stream_tokens)))
        pred_ms = float(timings.get("predicted_ms", 0.0))
        pred_tps = float(timings.get("predicted_per_second", 0.0))
        if prompt_tps == 0.0 and prompt_ms > 0 and prompt_n > 0:
            prompt_tps = prompt_n / (prompt_ms / 1000.0)
        if pred_tps == 0.0 and pred_ms > 0 and pred_n > 0:
            pred_tps = pred_n / (pred_ms / 1000.0)

        draft_n = int(timings.get("draft_n", 0))
        draft_accepted = int(timings.get("draft_n_accepted", 0))
        accept_rate = (draft_accepted / draft_n) if draft_n > 0 else 0.0

        if ttft_ms is None:
            ttft_ms = total_ms
            t_first_tok_abs = t_end_abs

        return {
            "prompt_tokens": prompt_n,
            "generated_tokens": pred_n,
            "ttft_ms": ttft_ms,
            "prefill_ms": prompt_ms,
            "prefill_tok_s": prompt_tps,
            "decode_ms": pred_ms,
            "decode_tok_s": pred_tps,
            "total_ms": total_ms,
            "spec_drafted": draft_n,
            "spec_accepted": draft_accepted,
            "spec_accept_rate": accept_rate,
            "token_ids": stream_tokens,
            "token_ids_source": token_ids_source,
            "text": "".join(text_parts),
            "peak_rss_bytes": self.peak_rss_bytes,
            "timings": timings,
            "stop_type": final_obj.get("stop_type"),
            "_t_start": t_start,
            "_t_first_tok": t_first_tok_abs,
            "_t_end": t_end_abs,
        }

    def complete_batch(
        self,
        prompts: list[dict[str, Any]],
        batch_size: int = 8,
        max_tokens: int = 128,
    ) -> dict[str, Any]:
        """Run `batch_size` concurrent streaming HTTP requests synchronized by a barrier."""
        barrier = threading.Barrier(batch_size)
        slots = [prompts[i % len(prompts)] for i in range(batch_size)]

        def worker(idx: int) -> dict[str, Any]:
            p = slots[idx]
            fmt = p.get("formatted_prompt") or p["prompt"]
            barrier.wait()
            res = self._complete_raw(
                fmt, max_tokens=max_tokens, temp=float(p.get("temp", 0.0))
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
        sum_per_stream_decode = sum(r["decode_tok_s"] for r in results)

        streams = []
        for r in results:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            streams.append(clean)

        return {
            "batch_size": batch_size,
            "total_prompt_tokens": total_prompt,
            "total_generated_tokens": total_gen,
            "prefill_ms": (t_last_ttft - t0) * 1000.0,
            "decode_ms": decode_window_ms,
            "total_wall_ms": total_wall_ms,
            "aggregate_decode_tok_s": total_gen / (decode_window_ms / 1000.0),
            "aggregate_steady_decode_tok_s": total_gen / (all_prefill_to_end_ms / 1000.0),
            "sum_per_stream_decode_tok_s": sum_per_stream_decode,
            "aggregate_total_tok_s": (total_prompt + total_gen) / (total_wall_ms / 1000.0),
            "aggregate_e2e_gen_tok_s": total_gen / (total_wall_ms / 1000.0),
            "per_stream_decode_tok_s": (total_gen / (decode_window_ms / 1000.0)) / batch_size,
            "mean_ttft_ms": statistics.fmean(r["ttft_ms"] for r in results),
            "max_ttft_ms": max(r["ttft_ms"] for r in results),
            "peak_rss_bytes": self.peak_rss_bytes,
            "model_load_ms": self.model_load_ms,
            "streams": streams,
        }
