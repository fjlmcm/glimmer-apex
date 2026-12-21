#!/usr/bin/env python3
"""Renders the Gemma 4 31B Mac mini summary image in the dark card style.

Usage:
    python3 scripts/render_gemma4_31b_mac_card.py [--png out.png] [--height 738]

Reads bench/results/mac/comparison_gemma4_31b_mac.json (bench/mac/jobs/gemma4_31b_compare.sh) and
the stored llama.cpp run bench/results/mac/llama_gemma4_31b_mac_baseline.json, then captures a 2x
PNG at 760px CSS width with headless Chrome.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from render_inkling2_mac_card import build_html
from render_qwen4_card import PROMPTS, med, screenshot

ROOT = Path(__file__).resolve().parent.parent
MAC = ROOT / "bench" / "results" / "mac"
DEFAULT_HEIGHT = 738


def load_metrics(cmp_path: Path, llama_path: Path) -> tuple[list[dict], str, int, dict]:
    cmp_ = json.loads(cmp_path.read_text(encoding="utf-8"))
    base = json.loads(llama_path.read_text(encoding="utf-8"))

    def decode(mode: str) -> float:
        return statistics.fmean(med(cmp_["prompts"][p][mode], "decode_tok_s") for p in PROMPTS)

    def syn(name: str, eng: str) -> float:
        return med(cmp_["synthetic"][name][eng], "tok_per_sec")

    close = {"ratio_digits": 2, "decimals": True}
    cards = [
        {
            "title": "Decode, 1 user, with the MTP drafter",
            "sub": "tok/s, mean of 4 prompts, higher is better",
            "rows": [("loopy", decode("loopy:mtp")), ("llama", decode("llama:draft-mtp"))],
            **close,
        },
        {
            "title": "Decode, 1 user, no speculation",
            "sub": "tok/s (tg128), higher is better",
            "rows": [("loopy", syn("tg128", "loopy")), ("llama", syn("tg128", "llama"))],
            **close,
        },
        {
            "title": "Prefill, 512-token prompt",
            "sub": "tok/s (pp512), higher is better",
            "rows": [("loopy", syn("pp512", "loopy")), ("llama", syn("pp512", "llama"))],
            **close,
        },
        {
            "title": "Prefill, 2048-token prompt",
            "sub": "tok/s (pp2048), higher is better",
            "rows": [("loopy", syn("pp2048", "loopy")), ("llama", syn("pp2048", "llama"))],
            **close,
        },
    ]
    # Tokens the two engines' plain greedy outputs share before they first differ, per prompt.
    shared = [int(cmp_["prompts"][p]["loopy:off"].get("parity", {}).get("matched_prefix", 0)) for p in PROMPTS]
    extra = {
        "llama_draft_len": int(base.get("draft_len", 3)),
        "llama_ctx": int(base.get("ctx_size", 4096)),
        "llama_commit": str(base.get("llama_version", "")).split("commit ")[-1].rstrip(")"),
        "llama_date": str(base.get("generated_at_utc", ""))[:10],
        "shared_min": min(shared),
        "shared_max": max(shared),
    }
    date_str = str(cmp_.get("generated_at_utc", ""))[:10]
    rounds = int(cmp_.get("rounds", 5))
    return cards, date_str, rounds, extra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, default=MAC / "loopy_gemma4_31b_mac.png")
    ap.add_argument("--comparison", type=Path, default=MAC / "comparison_gemma4_31b_mac.json")
    ap.add_argument("--llama", type=Path, default=MAC / "llama_gemma4_31b_mac_baseline.json")
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    args = ap.parse_args()

    cards, date_str, rounds, extra = load_metrics(args.comparison, args.llama)
    footnote = (
        "Gemma 4 31B (UD-IQ3_XXS, 11 GiB, the largest Gemma 4 that fits in 16 GB) on an instabox Mac mini VM "
        "(M4 Pro, 16 GB, Metal), same GGUF and the same mtp-gemma-4-31B-it-Q8_0.gguf drafter for both engines. "
        f"llama.cpp (commit {extra['llama_commit']}, patched to run on this VM's GPU) drafts up to "
        f"{extra['llama_draft_len']} tokens per step with a {extra['llama_ctx']} context. "
        "loopy drafts 6 per step and runs a 2304 context, which is what fits next to the weights. "
        "Prefill matmuls round activations to f16 in both engines, llama.cpp rounds the weights too. "
        f"loopy numbers are medians of {rounds} rounds on {date_str}. llama.cpp numbers come from one stored run "
        f"on {extra['llama_date']}, 5 samples per synthetic case. "
        "No multi-user row because more K/V caches do not fit in 16 GB."
    )
    page = build_html(
        cards,
        title="Gemma 4 31B UD-IQ3_XXS on a Mac mini (M4 Pro, 16 GB)",
        footnote=footnote,
        height=args.height,
    )
    screenshot(page, args.png, args.height)


if __name__ == "__main__":
    main()
