#!/usr/bin/env python3
"""Renders the Inkling 2 Mini Mac mini summary image in the dark card style.

Usage:
    python3 scripts/render_inkling2_mac_card.py [--png out.png] [--height 736]

Reads bench/results/mac/comparison_inkling2_mac_dspark.json,
bench/results/mac/comparison_inkling2_mac_dspark_batch16.json and the llama.cpp draft-dspark runs
bench/results/mac/llama_inkling2_mac_dspark_r*.json (bench/run_llama_baseline.py --dspark), then
captures a 2x PNG at 760px CSS width with headless Chrome.

The comparison JSON holds 5 loopy rounds next to one stored llama.cpp run, which supplies the
llama.cpp prefill and 8-user rows. The llama.cpp decode rows come from the r*.json runs.
"""

from __future__ import annotations

import argparse
import html
import json
import statistics
from pathlib import Path

from render_qwen4_card import COLORS, NAMES, PROMPTS, med, screenshot

ROOT = Path(__file__).resolve().parent.parent
MAC = ROOT / "bench" / "results" / "mac"
DEFAULT_HEIGHT = 736


def llama_spec_mean(paths: list[Path], mode: str) -> float:
    """Mean over the 4 prompts of each prompt's median decode tok/s across the llama.cpp runs."""
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    per_prompt = []
    for pid in PROMPTS:
        vals = [
            next(r for r in run["modes"][mode]["runs_by_length"]["128"] if r["id"] == pid)["decode_tok_s"]
            for run in runs
        ]
        per_prompt.append(statistics.median(vals))
    return statistics.fmean(per_prompt)


def load_metrics(
    cmp_path: Path, b16_path: Path, llama_dspark: list[Path]
) -> tuple[list[dict], str, int, dict]:
    cmp_ = json.loads(cmp_path.read_text(encoding="utf-8"))
    b16 = json.loads(b16_path.read_text(encoding="utf-8"))
    batches = {b["batch_size"]: b["modes"] for b in cmp_.get("batches", [])}
    b16_modes = {b["batch_size"]: b["modes"] for b in b16.get("batches", [])}

    def single_decode(mode: str) -> float:
        return statistics.fmean(med(cmp_["prompts"][p][mode], "decode_tok_s") for p in PROMPTS)

    def pp(n: int, eng: str) -> float:
        return med(cmp_["synthetic"][f"pp{n}"][eng], "tok_per_sec")

    b8_loopy = med(batches[8]["loopy:batch8"], "aggregate_decode_tok_s")
    b8_llama = med(batches[8]["llama:np8"], "aggregate_decode_tok_s")
    b16_loopy = med(b16_modes[16]["loopy:batch16"], "aggregate_decode_tok_s")
    b16_rss_gb = (med(b16_modes[16]["loopy:batch16"], "peak_rss_bytes") or 0.0) / 1e9

    cards = [
        {
            "title": "Decode, 1 user, with DSpark",
            "sub": "tok/s, mean of 4 prompts, higher is better",
            "rows": [("loopy", single_decode("loopy:mtp")), ("llama", llama_spec_mean(llama_dspark, "draft-dspark"))],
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
            "rows": [("loopy", b8_loopy), ("llama", b8_llama)],
        },
    ]
    date_str = str(cmp_.get("generated_at_utc", ""))[:10]
    rounds = int(cmp_.get("rounds", 5))
    stored = ROOT / str(cmp_.get("parity_reference", ""))
    stored_date = (
        str(json.loads(stored.read_text(encoding="utf-8")).get("generated_at_utc", ""))[:10]
        if stored.is_file()
        else "an earlier date"
    )
    dspark_dates = sorted(
        {str(json.loads(p.read_text(encoding="utf-8")).get("generated_at_utc", ""))[:10] for p in llama_dspark}
    )
    extra = {
        "llama_stored_date": stored_date,
        "llama_dspark_dates": " and ".join(dspark_dates),
        "off_loopy": single_decode("loopy:off"),
        "off_llama": llama_spec_mean(llama_dspark, "none"),
        "n_llama_runs": len(llama_dspark),
        "b8_llama": b8_llama,
        "b8_loopy": b8_loopy,
        "b16_loopy": b16_loopy,
        "b16_rss": b16_rss_gb,
    }
    return cards, date_str, rounds, extra


def render_card(card: dict) -> str:
    rows = card["rows"]
    vals = {eng: v for eng, v in rows if v is not None}
    top = max(vals.values()) if vals else 1.0
    next_best = max((v for eng, v in vals.items() if eng != "loopy"), default=0.0)
    speedup = (vals["loopy"] / next_best) if (next_best and "loopy" in vals) else 0.0
    # Cards with close numbers set "ratio_digits": 2 and "decimals": True.
    ratio_digits = int(card.get("ratio_digits", 1))
    ratio_txt = f"{speedup:.{ratio_digits}f}"
    ratio_style = "" if float(ratio_txt) >= 1.0 else ' style="color:#9c9c9c"'
    use_decimal = bool(card.get("decimals")) or any(v < 10.0 for v in vals.values())

    row_html = []
    for eng, v in rows:
        pct = (100.0 * v / top) if (v is not None and top) else 0.0
        if v is None:
            val_txt = "n/a"
        elif use_decimal:
            val_txt = f"{v:,.1f}"
        else:
            val_txt = f"{round(v):,}"
        min_w = "min-width:4px;" if (v is not None and v > 0) else ""
        cls = "val me" if eng == "loopy" else "val"
        row_html.append(
            f'<div class="row">'
            f'<span class="eng">{NAMES[eng]}</span>'
            f'<span class="track"><span class="bar" style="width:{pct:.2f}%;{min_w}background:{COLORS[eng]}"></span></span>'
            f'<span class="{cls}">{val_txt}</span>'
            f'</div>'
        )

    return (
        f'<section class="card">'
        f'<div class="chead">'
        f'<div><div class="ctitle">{html.escape(card["title"])}</div>'
        f'<div class="csub">{html.escape(card["sub"])}</div></div>'
        f'<div class="ratio"{ratio_style}>{ratio_txt}x vs llama.cpp</div>'
        f'</div>'
        f'<div class="rows">{"".join(row_html)}</div>'
        f'</section>'
    )


def build_html(
    cards: list[dict],
    title: str,
    footnote: str,
    height: int,
    card_height: int = 118,
) -> str:
    legend = "".join(
        f'<span><i style="background:{COLORS[k]}"></i>{html.escape(label)}</span>'
        for k, label in [("loopy", "loopy"), ("llama", "llama.cpp")]
    )
    cards_html = "".join(render_card(c) for c in cards)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
* {{ box-sizing:border-box; margin:0; padding:0; }}
html, body {{
  width:760px;
  height:{height}px;
  background:#0b0b0d;
  color:#efefef;
  font:13px/1.35 -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  -webkit-font-smoothing:antialiased;
}}
body {{
  padding:26px 28px 20px;
  display:flex;
  flex-direction:column;
}}
h1 {{
  font-size:21px;
  font-weight:700;
  letter-spacing:-0.015em;
  line-height:1.2;
  color:#efefef;
  margin-bottom:10px;
}}
.legend {{
  display:flex;
  align-items:center;
  gap:22px;
  color:#9c9c9c;
  font-size:13px;
  margin-bottom:18px;
}}
.legend span {{
  display:inline-flex;
  align-items:center;
}}
.legend i {{
  display:inline-block;
  width:10px;
  height:10px;
  border-radius:3px;
  margin-right:7px;
}}
.cards {{
  display:flex;
  flex-direction:column;
  gap:13px;
}}
.card {{
  height:{card_height}px;
  background:#0b0b0d;
  border:1px solid #2a2a2e;
  border-radius:11px;
  padding:14px 18px 14px 18px;
  display:flex;
  flex-direction:column;
  justify-content:space-between;
}}
.chead {{
  display:flex;
  justify-content:space-between;
  align-items:flex-start;
}}
.ctitle {{
  font-size:14.5px;
  font-weight:700;
  color:#efefef;
  line-height:1.25;
}}
.csub {{
  font-size:12px;
  color:#9c9c9c;
  margin-top:2px;
}}
.ratio {{
  font-size:13px;
  font-weight:700;
  color:#34d399;
  font-variant-numeric:tabular-nums;
  line-height:1.25;
}}
.rows {{
  display:flex;
  flex-direction:column;
  gap:12px;
  margin-bottom:2px;
}}
.row {{
  display:grid;
  grid-template-columns:76px 514px 1fr;
  align-items:center;
  height:14px;
}}
.eng {{
  color:#9c9c9c;
  font-size:13px;
}}
.track {{
  height:14px;
  display:flex;
  align-items:center;
}}
.bar {{
  display:block;
  height:14px;
  border-radius:3px;
}}
.val {{
  text-align:right;
  font-size:13.5px;
  font-variant-numeric:tabular-nums;
  color:#efefef;
  font-weight:500;
}}
.val.me {{
  font-weight:700;
}}
.foot {{
  margin-top:16px;
  color:#9c9c9c;
  font-size:12px;
  line-height:1.45;
}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="legend">{legend}</div>
<div class="cards">{cards_html}</div>
<div class="foot">{html.escape(footnote)}</div>
</body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, default=MAC / "loopy_inkling2_mac_final.png")
    ap.add_argument("--comparison", type=Path, default=MAC / "comparison_inkling2_mac_dspark.json")
    ap.add_argument("--batch16", type=Path, default=MAC / "comparison_inkling2_mac_dspark_batch16.json")
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    args = ap.parse_args()

    llama_dspark = sorted(MAC.glob("llama_inkling2_mac_dspark_r*.json"))
    if not llama_dspark:
        raise FileNotFoundError("no bench/results/mac/llama_inkling2_mac_dspark_r*.json runs")
    cards, date_str, rounds, extra = load_metrics(args.comparison, args.batch16, llama_dspark)
    footnote = (
        "Inkling 2 Mini (26B total, 4.9B active, UD-IQ3_XXS) on an instabox Mac mini VM (M4 Pro, 16 GB, Metal), "
        "same GGUF and the same dspark-Inkling-2-Mini-Q8_0.gguf drafter for both engines, up to 3 draft tokens per step. "
        f"Without speculation loopy decodes {extra['off_loopy']:.1f} tok/s and llama.cpp {extra['off_llama']:.1f}. "
        "llama.cpp patched to run on this VM's GPU. "
        f"loopy numbers are medians of {rounds} rounds on {date_str}. llama.cpp decode is the median of "
        f"{extra['n_llama_runs']} runs on {extra['llama_dspark_dates']}, and its prefill and 8-user numbers come from "
        f"stored runs on {extra['llama_stored_date']}. "
        "At 8 users llama.cpp's 13.9 GB RSS swaps, so that ratio mostly measures memory; "
        f"loopy reaches {extra['b16_loopy']:.1f} tok/s at 16 users ({extra['b16_rss']:.1f} GB RSS)."
    )
    page = build_html(
        cards,
        title="Inkling 2 Mini UD-IQ3_XXS on a Mac mini (M4 Pro, 16 GB)",
        footnote=footnote,
        height=args.height,
    )
    screenshot(page, args.png, args.height)


if __name__ == "__main__":
    main()
