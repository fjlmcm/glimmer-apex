#!/usr/bin/env python3
"""Renders the Gemma 4 26B-A4B Mac mini summary image in the dark card style.

Usage:
    python3 scripts/render_gemma4_26b_a4b_mac_card.py [--png out.png] [--height 772]

Reads bench/results/mac/comparison_gemma4_26b_a4b_mac.json (bench/mac/jobs/gemma4_26b_a4b_compare.sh)
and the stored llama.cpp run bench/results/mac/llama_gemma4_26b_a4b_mac_baseline.json, then captures
a 2x PNG at 760px CSS width with headless Chrome.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from render_gemma4_31b_mac_card import load_metrics
from render_inkling2_mac_card import build_html
from render_qwen4_card import screenshot

ROOT = Path(__file__).resolve().parent.parent
MAC = ROOT / "bench" / "results" / "mac"
DEFAULT_HEIGHT = 772


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, default=MAC / "loopy_gemma4_26b_a4b_mac.png")
    ap.add_argument("--comparison", type=Path, default=MAC / "comparison_gemma4_26b_a4b_mac.json")
    ap.add_argument("--llama", type=Path, default=MAC / "llama_gemma4_26b_a4b_mac_baseline.json")
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    args = ap.parse_args()

    cards, date_str, rounds, extra = load_metrics(args.comparison, args.llama)
    footnote = (
        "Gemma 4 26B-A4B (UD-IQ3_XXS, a mixture-of-experts model that runs 8 of 128 experts per token) on an "
        "instabox Mac mini VM (M4 Pro, 16 GB, Metal), same GGUF and the same mtp-gemma-4-26B-A4B-it-Q8_0.gguf "
        f"drafter for both engines. llama.cpp (commit {extra['llama_commit']}, patched to run on this VM's GPU) "
        f"and loopy both draft up to {extra['llama_draft_len']} tokens per step. llama.cpp runs a "
        f"{extra['llama_ctx']} context, loopy a 2304 one. "
        "Both engines prefill random token ids, llama-bench's default. "
        f"loopy numbers are medians of {rounds} rounds on {date_str}. llama.cpp numbers come from one stored run "
        f"on {extra['llama_date']}, 5 samples per synthetic case. "
        f"The two engines' 128-token greedy outputs part ways after {extra['shared_min']} to {extra['shared_max']} tokens. "
        "This model has no precision reference in the repo, so the run does not show which engine is closer to exact. "
        "No multi-user row, batch decode was not measured on this model."
    )
    page = build_html(
        cards,
        title="Gemma 4 26B-A4B UD-IQ3_XXS on a Mac mini (M4 Pro, 16 GB)",
        footnote=footnote,
        height=args.height,
    )
    screenshot(page, args.png, args.height)


if __name__ == "__main__":
    main()
