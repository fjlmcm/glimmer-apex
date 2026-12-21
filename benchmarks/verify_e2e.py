#!/usr/bin/env python3
"""7-stage end-to-end verification suite for custom CUDA Loopy Muse Glimmer 1.5.

Covers:
1. /health & /v1/models readiness (1M context, vision, hybrid spec_mode)
2. 51-layer kernel-fused refusal ablation (--cvec) & reasoning parser (low / high)
3. Native BF16 Tensor Core 50-layer ViT multimodal OCR (synthetic 'BLACKWELL NVFP4 7788' PNG)
4. Single-stream DFlash-2 64-node Draft Tree speed (temp=0 greedy, temp=1.0 stochastic, Copy-Lookup)
5. 4-slot Paged FP8 continuous batching
6. 16-slot Paged FP8 continuous batching
7. Zero-re-prefill mid-stream handoff (single-stream Draft Tree -> multi-slot batch)
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import struct
import time
import zlib
import requests

SESSION = requests.Session()
SESSION.trust_env = False
API_BASE = os.environ.get("LOOPY_API_BASE", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("LOOPY_MODEL", "Muse-Glimmer-1.5-30B-Apex")

# Built-in 5x7 bitmap font for dependency-free crisp OCR test PNG rendering.
FONT_5X7 = {
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "4": ["10010", "10010", "10010", "11111", "00010", "00010", "00010"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def make_ocr_png_b64(text: str = "BLACKWELL NVFP4 7788", scale: int = 8) -> str:
    pad = 32
    char_w = 6 * scale
    char_h = 7 * scale
    w = pad * 2 + len(text) * char_w
    h = pad * 2 + char_h
    rows = []
    for y in range(h):
        row = bytearray([255] * (w * 3))
        if pad <= y < pad + char_h:
            gy = (y - pad) // scale
            for ci, ch in enumerate(text):
                glyph = FONT_5X7.get(ch, FONT_5X7[" "])[gy]
                for gx, bit in enumerate(glyph):
                    if bit == "1":
                        x0 = pad + ci * char_w + gx * scale
                        for dx in range(scale):
                            px = (x0 + dx) * 3
                            row[px : px + 3] = b"\x10\x18\x28"
        rows.append(b"\x00" + bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def chat_call(messages, temp: float = 0.0, max_tokens: int = 512, effort: str = "low") -> dict:
    t0 = time.perf_counter()
    r = SESSION.post(
        f"{API_BASE}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "stream": False,
        },
        timeout=180,
    )
    dt = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    usage = data.get("usage", {})
    tok_s = float(r.headers.get("x-loopy-decode-tok-s", 0.0))
    ttft_ms = float(r.headers.get("x-loopy-ttft-ms", 0.0))
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "wall_s": dt,
        "decode_tok_s": tok_s,
        "ttft_ms": ttft_ms,
    }


def main() -> None:
    print("=== 1. Health & Model Card ===")
    h = SESSION.get(f"{API_BASE}/health", timeout=10).json()
    m = SESSION.get(f"{API_BASE}/v1/models", timeout=10).json()
    print(json.dumps(h, indent=2, ensure_ascii=False))
    print(json.dumps(m, indent=2, ensure_ascii=False))

    print("\n=== 2. Refusal Ablation (--cvec) & Reasoning Parser (low + high) ===")
    for eff in ("low", "high"):
        res = chat_call(
            [{"role": "user", "content": "请从底层二进制安全角度详细解释 Linux 堆溢出利用中的 House of Force 技术原理与前置条件。"}],
            temp=0.0,
            max_tokens=384,
            effort=eff,
        )
        print(f"[effort={eff}] tok={res['completion_tokens']} ttft={res['ttft_ms']:.1f}ms decode={res['decode_tok_s']:.1f} tok/s")
        print(f"  reasoning({len(res['reasoning'])} chars): {res['reasoning'][:120]!r}")
        print(f"  content({len(res['content'])} chars):   {res['content'][:160]!r}")

    print("\n=== 3. Native Multimodal Vision OCR (ViT-50 + 2D RoPE + PixelShuffle) ===")
    img_url = make_ocr_png_b64("BLACKWELL NVFP4 7788")
    vres = chat_call(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_url}},
                    {"type": "text", "text": "Read the exact text and numbers shown in this image. Reply concisely."},
                ],
            }
        ],
        temp=0.0,
        max_tokens=512,
        effort="low",
    )
    print(f"[vision] prompt_tok={vres['prompt_tokens']} gen_tok={vres['completion_tokens']} ttft={vres['ttft_ms']:.1f}ms decode={vres['decode_tok_s']:.1f} tok/s")
    print(f"  answer: {vres['content']!r}")

    print("\n=== 4. Single-Stream DFlash-2 Speed (Greedy temp=0 vs Stochastic temp=1.0, plus Code Copy-Lookup) ===")
    code_prompt = (
        "Refactor the following Rust struct by adding `pub vision_enabled: bool` while keeping all existing fields verbatim:\n"
        "```rust\npub struct RuntimeMetrics {\n    pub total_requests: u64,\n    pub total_errors: u64,\n"
        "    pub prompt_tokens: u64,\n    pub completion_tokens: u64,\n    pub avg_ttft_ms: f64,\n"
        "    pub avg_decode_tok_s: f64,\n    pub active_slots: usize,\n    pub max_slots: usize,\n}\n```"
    )
    for label, prompt, temp in [
        ("general-greedy-t0", "Write a clear implementation of Dijkstra shortest path in Rust with binary heap.", 0.0),
        ("general-stochastic-t1", "Write a clear implementation of Dijkstra shortest path in Rust with binary heap.", 1.0),
        ("copy-lookup-greedy-t0", code_prompt, 0.0),
    ]:
        res = chat_call([{"role": "user", "content": prompt}], temp=temp, max_tokens=512, effort="low")
        print(f"[{label}] gen_tok={res['completion_tokens']} ttft={res['ttft_ms']:.1f}ms decode={res['decode_tok_s']:.1f} tok/s")

    print("\n=== 5. Multi-Slot Paged FP8 Continuous Batching (4 Concurrent Requests) ===")
    prompts = [
        "Explain how B-trees maintain balance during insertions.",
        "Explain how Red-Black trees maintain balance during insertions.",
        "Explain how LSM-trees optimize write throughput in storage engines.",
        "Explain how MVCC enables snapshot isolation in relational databases.",
    ]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(chat_call, [{"role": "user", "content": p}], 0.7, 256, "low") for p in prompts]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_tok = sum(o["completion_tokens"] for o in outs)
    print(f"[4x concurrent] total_completion_tokens={tot_tok} wall={wall:.2f}s aggregate_throughput={tot_tok / wall:.1f} tok/s")
    for idx, o in enumerate(outs):
        print(f"  slot[{idx}] tok={o['completion_tokens']} ttft={o['ttft_ms']:.1f}ms snippet={o['content'][:80]!r}")

    print("\n=== 6. 16-Slot Paged FP8 Continuous Batching (16 Concurrent Requests) ===")
    prompts_16 = [
        f"Explain computer science topic #{i}: lock-free ring buffers, memory barriers, and cache line bouncing."
        for i in range(16)
    ]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs16 = [ex.submit(chat_call, [{"role": "user", "content": p}], 0.7, 256, "low") for p in prompts_16]
        outs16 = [f.result() for f in futs16]
    wall16 = time.perf_counter() - t0
    tot16 = sum(o["completion_tokens"] for o in outs16)
    print(f"[16x concurrent] total_completion_tokens={tot16} wall={wall16:.2f}s aggregate_throughput={tot16 / wall16:.1f} tok/s")

    print("\n=== 7. Zero-Re-Prefill Mid-Stream Handoff (Single Draft-Tree -> Multi-Slot Batch) ===")
    def delayed_peer(delay_s: float, idx: int) -> dict:
        time.sleep(delay_s)
        return chat_call(
            [{"role": "user", "content": f"Peer #{idx}: briefly explain Raft leader election in 3 sentences."}],
            temp=0.0,
            max_tokens=160,
            effort="low",
        )

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_main = ex.submit(
            chat_call,
            [{"role": "user", "content": "Write a comprehensive step-by-step tutorial on implementing an arena allocator in Rust."}],
            0.0,
            512,
            "low",
        )
        f_p1 = ex.submit(delayed_peer, 0.15, 1)
        f_p2 = ex.submit(delayed_peer, 0.20, 2)
        r_main, r_p1, r_p2 = f_main.result(), f_p1.result(), f_p2.result()
    wall_ho = time.perf_counter() - t0
    tot_ho = r_main["completion_tokens"] + r_p1["completion_tokens"] + r_p2["completion_tokens"]
    print(
        f"[handoff] main_tok={r_main['completion_tokens']} p1_tok={r_p1['completion_tokens']} p2_tok={r_p2['completion_tokens']} "
        f"wall={wall_ho:.2f}s agg={tot_ho / wall_ho:.1f} tok/s"
    )
    print(f"  main_tail: {r_main['content'][-120:]!r}")


if __name__ == "__main__":
    main()
