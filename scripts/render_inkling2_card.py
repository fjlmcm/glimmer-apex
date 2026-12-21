#!/usr/bin/env python3
"""Renders the compact 3-card Inkling 2 Mini RTX 5090 summary image.

Usage:
    python3 scripts/render_inkling2_card.py [--png out.png] [--theme dark|light] [--height 594]

Reads bench/results/comparison_inkling2_5090.json (loopy and llama.cpp, interleaved
rounds) and, when present, bench/results/comparison_inkling2_dspark_5090.json (a
loopy-only run with the DSpark drafter). Writes a temporary HTML page next to the
PNG and captures a 2x screenshot (760px CSS width) with headless Chrome. Uses the
same palette and layout as scripts/render_qwen4_card.py.

The 1-user card puts loopy with DSpark next to llama.cpp plain decode, because the
comparison file holds no llama.cpp run with a drafter. The footer says so.
"""

from __future__ import annotations

import argparse
import html
import json
import statistics
from pathlib import Path

from render_qwen4_card import NAMES, PROMPTS, THEMES, med, screenshot

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
BEHIND_COLORS = {"dark": "#f59e0b", "light": "#b45309"}
DEFAULT_TITLE = "Inkling 2 Mini NVFP4 on one RTX 5090"
DEFAULT_SUBTITLE = (
    "ggml-org/Inkling-2-Mini-NVFP4.gguf, 17.6 GB: native NVFP4 experts L0-19, "
    "Q8_0 L20-23, attn & LM head, F32 norms/ctrl"
)


def load_metrics(
    cmp_path: Path,
    dspark_path: Path | None,
    *,
    loopy_mtp_override: float | None = None,
    loopy_plain_override: float | None = None,
    loopy_pp2048_override: float | None = None,
    loopy_batch16_override: float | None = None,
) -> tuple[list[dict], str, int, float | None, float, dict]:
    """Load comparison JSON metrics and apply any in-memory CLI overrides."""
    cmp_ = json.loads(cmp_path.read_text(encoding="utf-8"))
    ds = json.loads(dspark_path.read_text(encoding="utf-8")) if dspark_path and dspark_path.exists() else {}
    prompts = cmp_["prompts"]
    syn = cmp_["synthetic"]
    batches = {b["batch_size"]: b["modes"] for b in cmp_.get("batches", [])}

    def decode_mean(src_prompts: dict, mode: str) -> float:
        return statistics.fmean(med(src_prompts[p][mode], "decode_tok_s") for p in PROMPTS)

    loopy_plain = loopy_plain_override if loopy_plain_override is not None else decode_mean(prompts, "loopy:off")
    llama_plain = decode_mean(prompts, "llama:none")
    ds_prompts = ds.get("prompts") or {}
    if loopy_mtp_override is not None:
        loopy_mtp = loopy_mtp_override
    elif ds_prompts and all("loopy:mtp" in ds_prompts.get(p, {}) for p in PROMPTS):
        loopy_mtp = decode_mean(ds_prompts, "loopy:mtp")
    else:
        loopy_mtp = None
    use_mtp = loopy_mtp is not None and loopy_mtp > loopy_plain

    if use_mtp:
        card1 = {
            "title": "Decode, 1 user, loopy with DSpark",
            "sub": "tok/s, mean of 4 prompts, higher is better",
            "rows": [("loopy", loopy_mtp), ("llama", llama_plain)],
        }
    else:
        card1 = {
            "title": "Decode, 1 user",
            "sub": "tok/s, mean of 4 prompts, higher is better",
            "rows": [("loopy", loopy_plain), ("llama", llama_plain)],
        }

    b16 = batches.get(16, {})
    b16_loopy = (
        loopy_batch16_override
        if loopy_batch16_override is not None
        else med(b16.get("loopy:batch16"), "aggregate_decode_tok_s")
    )
    b16_llama = med(b16.get("llama:np16"), "aggregate_decode_tok_s")
    b8 = batches.get(8, {})
    b8_loopy = med(b8.get("loopy:batch8"), "aggregate_decode_tok_s")
    b8_llama = med(b8.get("llama:np8"), "aggregate_decode_tok_s")
    if b16_loopy is not None and b16_llama is not None:
        card3 = {
            "title": "16 users at once",
            "sub": "aggregate decode tok/s, higher is better",
            "rows": [("loopy", b16_loopy), ("llama", b16_llama)],
        }
    elif b8_loopy is not None and b8_llama is not None:
        card3 = {
            "title": "8 users at once",
            "sub": "aggregate decode tok/s, higher is better",
            "rows": [("loopy", b8_loopy), ("llama", b8_llama)],
        }
    else:
        card3 = {
            "title": "Prefill, 512-token prompt",
            "sub": "tok/s (pp512), higher is better",
            "rows": [
                ("loopy", med(syn["pp512"]["loopy"], "tok_per_sec")),
                ("llama", med(syn["pp512"]["llama"], "tok_per_sec")),
            ],
        }

    pp2048_loopy = (
        loopy_pp2048_override
        if loopy_pp2048_override is not None
        else med(syn["pp2048"]["loopy"], "tok_per_sec")
    )
    cards = [
        card1,
        {
            "title": "Prefill, 2048-token prompt",
            "sub": "tok/s (pp2048), higher is better",
            "rows": [
                ("loopy", pp2048_loopy),
                ("llama", med(syn["pp2048"]["llama"], "tok_per_sec")),
            ],
        },
        card3,
    ]

    date_str = str(cmp_.get("generated_at_utc", ""))[:10]
    rounds = int(cmp_.get("rounds", 5))
    llama_ngram = (
        decode_mean(prompts, "llama:ngram-simple")
        if all("llama:ngram-simple" in prompts.get(p, {}) for p in PROMPTS)
        else None
    )
    dspark_run = {
        "date": str(ds.get("generated_at_utc", ""))[:10],
        "rounds": int(ds.get("rounds", 0)),
        "llama_ngram": llama_ngram,
        "llama_plain": llama_plain,
        "overridden": loopy_mtp_override is not None,
    }
    return cards, date_str, rounds, (loopy_mtp if use_mtp else None), loopy_plain, dspark_run


def render_card(card: dict, bar_colors: dict[str, str]) -> str:
    """Render one comparison card HTML block."""
    rows = card["rows"]
    vals = {eng: v for eng, v in rows if v is not None}
    top = max(vals.values()) if vals else 1.0
    next_best = max((v for eng, v in vals.items() if eng != "loopy"), default=0.0)
    speedup = (vals["loopy"] / next_best) if (next_best and "loopy" in vals) else 0.0

    if speedup >= 1.0:
        ratio_cls, ratio_txt = "ratio", f"{speedup:.1f}x vs next best"
    else:
        ratio_cls, ratio_txt = "ratio behind", f"{speedup:.2f}x of llama.cpp"

    row_html = []
    for eng, v in rows:
        pct = (100.0 * v / top) if (v is not None and top) else 0.0
        val_txt = f"{round(v):,}" if v is not None else "n/a"
        cls = "val me" if eng == "loopy" else "val"
        row_html.append(
            f'<div class="row">'
            f'<span class="eng">{NAMES[eng]}</span>'
            f'<span class="track"><span class="bar" style="width:{pct:.2f}%;background:{bar_colors[eng]}"></span></span>'
            f'<span class="{cls}">{val_txt}</span>'
            f'</div>'
        )

    return (
        f'<section class="card">'
        f'<div class="chead">'
        f'<div><div class="ctitle">{html.escape(card["title"])}</div>'
        f'<div class="csub">{html.escape(card["sub"])}</div></div>'
        f'<div class="{ratio_cls}">{ratio_txt}</div>'
        f'</div>'
        f'<div class="rows">{"".join(row_html)}</div>'
        f'</section>'
    )


def build_html(
    cards: list[dict],
    date_str: str,
    rounds: int,
    loopy_mtp: float | None,
    loopy_plain: float,
    theme_name: str = "dark",
    title: str = DEFAULT_TITLE,
    subtitle: str | None = DEFAULT_SUBTITLE,
    footnote: str | None = None,
    height: int = 594,
    dspark_run: dict | None = None,
) -> str:
    """Build the self-contained HTML page for headless Chrome screenshotting."""
    t = THEMES[theme_name]
    bar_colors = t["colors"]
    behind_color = BEHIND_COLORS[theme_name]
    legend_items = [
        ("loopy", "loopy"),
        ("llama", "llama.cpp"),
    ]
    legend = "".join(
        f'<span><i style="background:{bar_colors[k]}"></i>{html.escape(label)}</span>'
        for k, label in legend_items
    )
    cards_html = "".join(render_card(c, bar_colors) for c in cards)
    subhead_html = f'<div class="subhead">{html.escape(subtitle)}</div>\n' if subtitle else ""
    if footnote is None:
        ds_run = dspark_run or {}
        if loopy_mtp is not None:
            ngram_note = (
                f", and its n-gram mode was slower at {round(ds_run['llama_ngram']):,} tok/s."
                if ds_run.get("llama_ngram") is not None
                else "."
            )
            decode_note = (
                f"The 1-user card is loopy with its DSpark Q8_0 drafter against llama.cpp plain decode. "
                f"loopy decodes {round(loopy_plain):,} tok/s without the drafter. "
                f"llama.cpp ran no drafter in this comparison{ngram_note}"
            )
            if ds_run.get("overridden"):
                ds_note = " The DSpark number was passed on the command line."
            else:
                ds_note = (
                    f" The DSpark number is from a loopy-only run of {ds_run.get('rounds', 0)} rounds "
                    f"on {ds_run.get('date', '')}."
                )
        else:
            decode_note = "Speculative decoding off."
            ds_note = ""
        footnote = (
            f"Same GGUF and F16 KV cache on one RTX 5090. {decode_note} "
            f"loopy and llama.cpp numbers are medians of {rounds} interleaved rounds on {date_str}.{ds_note}"
        )

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
* {{ box-sizing:border-box; margin:0; padding:0; }}
html, body {{
  width:760px;
  height:{height}px;
  background:{t["bg"]};
  color:{t["fg"]};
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
  color:{t["fg"]};
  margin-bottom:10px;
}}
.subhead {{
  font-size:12px;
  color:{t["muted"]};
  margin-top:-6px;
  margin-bottom:12px;
  line-height:1.35;
}}
.legend {{
  display:flex;
  align-items:center;
  gap:22px;
  color:{t["muted"]};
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
  height:120px;
  background:{t["card_bg"]};
  border:1px solid {t["border"]};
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
  color:{t["fg"]};
  line-height:1.25;
}}
.csub {{
  font-size:12px;
  color:{t["muted"]};
  margin-top:2px;
}}
.ratio {{
  font-size:13px;
  font-weight:700;
  color:{t["ratio"]};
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
  color:{t["muted"]};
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
.ratio.behind {{
  color:{behind_color};
}}
.val {{
  text-align:right;
  font-size:13.5px;
  font-variant-numeric:tabular-nums;
  color:{t["fg"]};
  font-weight:500;
}}
.val.me {{
  font-weight:700;
}}
.foot {{
  margin-top:16px;
  color:{t["muted"]};
  font-size:12px;
  line-height:1.45;
}}
</style></head><body>
<h1>{html.escape(title)}</h1>
{subhead_html}<div class="legend">{legend}</div>
<div class="cards">{cards_html}</div>
<div class="foot">{html.escape(footnote)}</div>
</body></html>"""


def main() -> None:
    """Parse arguments and render the summary card PNG."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, default=RESULTS / "loopy_inkling2_5090.png")
    ap.add_argument("--comparison", type=Path, default=RESULTS / "comparison_inkling2_5090.json")
    ap.add_argument("--dspark", type=Path, default=RESULTS / "comparison_inkling2_dspark_5090.json")
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--title", type=str, default=DEFAULT_TITLE)
    ap.add_argument("--subtitle", type=str, default=DEFAULT_SUBTITLE)
    ap.add_argument("--loopy-mtp", type=float, default=None)
    ap.add_argument("--loopy-plain", type=float, default=None)
    ap.add_argument("--loopy-pp2048", type=float, default=None)
    ap.add_argument("--loopy-batch16", type=float, default=None)
    ap.add_argument("--footnote", type=str, default=None)
    ap.add_argument("--height", type=int, default=594)
    args = ap.parse_args()

    cards, date_str, rounds, loopy_mtp, loopy_plain, dspark_run = load_metrics(
        args.comparison,
        args.dspark,
        loopy_mtp_override=args.loopy_mtp,
        loopy_plain_override=args.loopy_plain,
        loopy_pp2048_override=args.loopy_pp2048,
        loopy_batch16_override=args.loopy_batch16,
    )
    page = build_html(
        cards,
        date_str,
        rounds,
        loopy_mtp,
        loopy_plain,
        args.theme,
        title=args.title,
        subtitle=args.subtitle or None,
        footnote=args.footnote,
        height=args.height,
        dspark_run=dspark_run,
    )
    screenshot(page, args.png, args.height)


if __name__ == "__main__":
    main()
