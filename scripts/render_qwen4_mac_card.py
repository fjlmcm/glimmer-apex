#!/usr/bin/env python3
"""Renders the Qwen4-35B-A3B Mac mini summary image, in the same style as the RTX 5090 card.

Usage:
    python3 scripts/render_qwen4_mac_card.py [--png out.png]

Reads bench/results/mac/comparison_qwen4_mac.json: 5 loopy rounds next to one stored llama.cpp
run on the instabox M4 Pro VM (bench/mac/jobs/qwen4_compare.sh). The llama.cpp date comes from
the stored baseline JSON that file names. Captures a 1520x1420 screenshot (760x710 CSS pixels
at 2x) with headless Chrome.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from render_qwen4_card import PROMPTS, build_html, med, screenshot

ROOT = Path(__file__).resolve().parent.parent
MAC = ROOT / "bench" / "results" / "mac"
HEIGHT = 710


def stored_llama_date(cmp_: dict) -> str:
    """Date of the stored llama.cpp run a Mac comparison JSON was scored against."""
    ref = ROOT / str(cmp_.get("parity_reference", ""))
    if not ref.is_file():
        return "an earlier date"
    return str(json.loads(ref.read_text(encoding="utf-8")).get("generated_at_utc", ""))[:10]


def load_cards(cmp_path: Path) -> tuple[list[dict], str, int, tuple[float, float], str]:
    cmp_ = json.loads(cmp_path.read_text(encoding="utf-8"))
    batches = {b["batch_size"]: b["modes"] for b in cmp_.get("batches", [])}

    def mtp(mode: str) -> float:
        return statistics.fmean(med(cmp_["prompts"][p][mode], "decode_tok_s") for p in PROMPTS)

    def pp(n: int, eng: str) -> float:
        return med(cmp_["synthetic"][f"pp{n}"][eng], "tok_per_sec")

    cards = [
        {
            "title": "Decode, 1 user, with MTP",
            "sub": "tok/s, mean of 4 prompts, higher is better",
            "rows": [("loopy", mtp("loopy:mtp")), ("llama", mtp("llama:draft-mtp"))],
        },
        {
            "title": "Prefill, 512-token prompt",
            "sub": "tok/s (pp512), higher is better",
            "rows": [("loopy", pp(512, "loopy")), ("llama", pp(512, "llama"))],
        },
        {
            "title": "Prefill, 2048-token prompt",
            "sub": "tok/s (pp2048), higher is better",
            "rows": [("loopy", pp(2048, "loopy")), ("llama", pp(2048, "llama"))],
        },
        {
            "title": "8 users at once",
            "sub": "aggregate decode tok/s, higher is better",
            "rows": [
                ("loopy", med(batches[8]["loopy:batch8"], "aggregate_decode_tok_s")),
                ("llama", med(batches[8]["llama:np8"], "aggregate_decode_tok_s")),
            ],
        },
    ]
    date_str = str(cmp_.get("generated_at_utc", ""))[:10]
    b16 = (
        med(batches[16]["llama:np16"], "aggregate_decode_tok_s"),
        med(batches[16]["loopy:batch16"], "aggregate_decode_tok_s"),
    )
    return cards, date_str, int(cmp_.get("rounds", 5)), b16, stored_llama_date(cmp_)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, default=MAC / "loopy_qwen4_mac_final.png")
    ap.add_argument("--comparison", type=Path, default=MAC / "comparison_qwen4_mac.json")
    args = ap.parse_args()

    cards, date_str, rounds, (b16_llama, b16_loopy), llama_date = load_cards(args.comparison)
    footnote = (
        "Qwen4-35B-A3B IQ2_XS (2-bit, about 2.5 bits per expert weight) on an instabox Mac mini VM (M4 Pro, 16 GB, Metal), same GGUF for both "
        "engines, built-in MTP head for both. llama.cpp patched to run on this VM's GPU. "
        f"loopy numbers are medians of {rounds} rounds on {date_str}, each timed case after one untimed pass. "
        f"llama.cpp numbers come from one stored run on {llama_date}. At 16 users llama.cpp runs out of "
        f"memory and swaps ({b16_llama:.1f} tok/s vs {b16_loopy:.0f})."
    )
    page = build_html(
        cards,
        date_str,
        rounds,
        title="Qwen4-35B-A3B IQ2_XS on a Mac mini (M4 Pro, 16 GB)",
        legend_items=[("loopy", "loopy"), ("llama", "llama.cpp")],
        footnote=footnote,
        height=HEIGHT,
        card_height=118,
        ratio_label="vs llama.cpp",
    )
    screenshot(page, args.png, HEIGHT)


if __name__ == "__main__":
    main()
