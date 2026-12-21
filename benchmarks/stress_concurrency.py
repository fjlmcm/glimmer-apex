#!/usr/bin/env python3
"""High-Concurrency Stress Test Suite for Custom CUDA Loopy (1 -> 96 Slots + 128 Overload + Mixed Multimodal Chaos)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_e2e import make_ocr_png_b64

API_BASE = os.environ.get("LOOPY_API_BASE", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("LOOPY_MODEL", "Muse-Glimmer-1.5-30B-Apex")


def make_session(pool_size: int = 160) -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


SESSION = make_session(160)


def run_chat(idx: int, temp: float, top_p: float = 0.95, max_tokens: int = 256) -> dict:
    t0 = time.perf_counter()
    try:
        r = SESSION.post(
            f"{API_BASE}/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Request #{idx}: Write a clear, structured technical explanation of lock-free ring buffers, "
                            f"acquire-release memory ordering, cache line bouncing, and ABA mitigation."
                        ),
                    }
                ],
                "temperature": temp,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "reasoning_effort": "low",
                "stream": False,
            },
            timeout=300,
        )
        wall = time.perf_counter() - t0
        if r.status_code != 200:
            return {"ok": False, "status": r.status_code, "err": r.text[:160], "tok": 0, "ttft": 0.0, "wall": wall}
        body = r.json()
        tok = body.get("usage", {}).get("completion_tokens", 0)
        ttft = float(r.headers.get("x-loopy-ttft-ms", 0.0))
        txt = (body["choices"][0]["message"].get("content") or "") + (
            body["choices"][0]["message"].get("reasoning_content") or ""
        )
        return {"ok": tok > 0 and len(txt) > 20, "status": 200, "tok": tok, "ttft": ttft, "wall": wall}
    except Exception as exc:
        return {"ok": False, "status": -1, "err": str(exc), "tok": 0, "ttft": 0.0, "wall": time.perf_counter() - t0}


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(len(s) * q)))
    return s[i]


def main() -> None:
    h = SESSION.get(f"{API_BASE}/health", timeout=10).json()
    print("=== Server Health ===")
    print(json.dumps(h, indent=2, ensure_ascii=False))

    print("\n=== Phase 1: Tiered Concurrency Sweep (C = 1, 8, 16, 32, 64, 96) — Greedy (temp=0.0) & Stochastic (temp=0.7, top_p=0.95) ===")
    for temp in (0.0, 0.7):
        for conc in (1, 8, 16, 32, 64, 96):
            max_tok = 256 if conc <= 64 else 192
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as ex:
                outs = list(ex.map(lambda i: run_chat(i, temp, 0.95, max_tok), range(conc)))
            wall = time.perf_counter() - t0
            ok_cnt = sum(1 for o in outs if o["ok"])
            err_cnt = conc - ok_cnt
            tot_tok = sum(o["tok"] for o in outs)
            ttfts = [o["ttft"] for o in outs if o["ok"]]
            print(
                f"[temp={temp:.1f} C={conc:3d}] ok={ok_cnt:3d}/{conc:3d} err={err_cnt} "
                f"tokens={tot_tok:5d} wall={wall:6.2f}s | agg={tot_tok / wall:7.1f} tok/s "
                f"per_req={tot_tok / wall / max(1, conc):5.1f} tok/s | "
                f"TTFT p50={pct(ttfts, 0.50):6.1f}ms p95={pct(ttfts, 0.95):7.1f}ms p99={pct(ttfts, 0.99):7.1f}ms",
                flush=True,
            )
            if err_cnt > 0:
                bad = [o for o in outs if not o["ok"]][:3]
                print("  sample errors:", bad, flush=True)

    print("\n=== Phase 2: Overload & Queue Backpressure Stress (C = 128 Simultaneous Clients -> 64/96 Slots) ===")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=128) as ex:
        outs128 = list(ex.map(lambda i: run_chat(i, 0.7, 0.95, 160), range(128)))
    wall128 = time.perf_counter() - t0
    ok128 = sum(1 for o in outs128 if o["ok"])
    tok128 = sum(o["tok"] for o in outs128)
    ttft128 = [o["ttft"] for o in outs128 if o["ok"]]
    print(
        f"[OVERLOAD C=128 temp=0.7] ok={ok128}/128 err={128 - ok128} tokens={tok128} "
        f"wall={wall128:.2f}s | agg={tok128 / wall128:.1f} tok/s | "
        f"TTFT p50={pct(ttft128, 0.50):.1f}ms p95={pct(ttft128, 0.95):.1f}ms",
        flush=True,
    )

    print("\n=== Phase 3: Mixed Multimodal + Penalty + Coding Chaos Verification (24 Concurrent Mixed Streams) ===")
    ocr_b64 = make_ocr_png_b64("BLACKWELL NVFP4 7788")

    def chaos_worker(i: int) -> dict:
        if i % 6 == 0:
            r = SESSION.post(
                f"{API_BASE}/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": ocr_b64}},
                                {"type": "text", "text": "Read the exact text and numbers in this image. Reply concisely."},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 192,
                    "reasoning_effort": "low",
                },
                timeout=240,
            )
            r.raise_for_status()
            b = r.json()
            ans = (b["choices"][0]["message"].get("content") or "").strip()
            return {
                "kind": "vision",
                "ok": "BLACKWELL" in ans.upper() and "7788" in ans,
                "tok": b["usage"]["completion_tokens"],
                "ans": ans,
            }
        elif i % 6 == 1:
            r = SESSION.post(
                f"{API_BASE}/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": f"Chaos #{i}: list 5 properties of B+ trees."}],
                    "temperature": 0.8,
                    "top_p": 0.9,
                    "presence_penalty": 0.4,
                    "frequency_penalty": 0.4,
                    "max_tokens": 192,
                    "reasoning_effort": "low",
                },
                timeout=240,
            )
            r.raise_for_status()
            b = r.json()
            return {"kind": "penalty", "ok": b["usage"]["completion_tokens"] > 20, "tok": b["usage"]["completion_tokens"]}
        else:
            o = run_chat(i, 0.7, 0.95, 192)
            return {"kind": "gpu_sample", "ok": o["ok"], "tok": o["tok"]}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=24) as ex:
        chaos = list(ex.map(chaos_worker, range(24)))
    c_wall = time.perf_counter() - t0
    c_ok = sum(1 for x in chaos if x["ok"])
    c_tok = sum(x["tok"] for x in chaos)
    vis_ans = [x["ans"] for x in chaos if x["kind"] == "vision"]
    print(f"[CHAOS C=24] ok={c_ok}/24 tokens={c_tok} wall={c_wall:.2f}s agg={c_tok / c_wall:.1f} tok/s")
    print(f"  concurrent vision OCR answers ({len(vis_ans)}x): {vis_ans}")


if __name__ == "__main__":
    main()
