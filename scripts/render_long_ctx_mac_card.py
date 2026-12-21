#!/usr/bin/env python3
"""Renders the long-context Mac mini summary image in the dark card style.

Usage:
    python3 scripts/render_long_ctx_mac_card.py [--png out.png] [--height 942]

Reads bench/results/mac/long_ctx/long_ctx_mac.json (Inkling 2 Mini before and after the
fixed-shape attention kernels) and bench/results/mac/long_ctx/qwen4_kv_offload_mac.json (Qwen4
with the K/V cache in GPU memory and with --kv-offload), then captures a 2x PNG at 760px CSS
width with headless Chrome.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from render_qwen4_card import COLORS, screenshot

ROOT = Path(__file__).resolve().parent.parent
LONG = ROOT / "bench" / "results" / "mac" / "long_ctx"
DEFAULT_HEIGHT = 942
SERIES = {
    "now": (COLORS["loopy"], "loopy"),
    "before": ("#5b5b62", "loopy before this work"),
    "offload": ("#a78bfa", "loopy with --kv-offload"),
}


def ctx_label(tokens: int) -> str:
    return f"{round(tokens / 1000)}K"


def inkling_card(rows: list[dict], mode: str) -> dict:
    """Groups of (now, before) per context for one Inkling mode."""
    groups = []
    for r in sorted((r for r in rows if r["model"] == "inkling2" and r["mode"] == mode), key=lambda r: r["prompt_tokens"]):
        groups.append((ctx_label(r["prompt_tokens"]), [("now", r["decode_tok_s"]), ("before", r["decode_tok_s_before_075063a"])]))
    last = groups[-1]
    return {
        "title": "Inkling 2 Mini, decode with DSpark" if mode == "dspark" else "Inkling 2 Mini, plain decode",
        "sub": "tok/s by context length, higher is better",
        "ratio": f"{last[1][0][1] / last[1][1][1]:.1f}x at {last[0]} context",
        "groups": groups,
    }


def qwen_card(rows: list[dict], mode: str, prompt_ids: list[str]) -> dict:
    """Groups of (in GPU memory, offload) per context for one Qwen4 mode. A missing in-GPU row
    is a context that does not fit in GPU memory."""
    groups = []
    for pid in prompt_ids:
        sel = {r["kv"]: r for r in rows if r["mode"] == mode and r["prompt_id"] == pid}
        if "offload" not in sel:
            continue
        gpu = sel["gpu"]["decode_tok_s"] if "gpu" in sel else None
        groups.append((ctx_label(sel["offload"]["prompt_tokens"]), [("now", gpu), ("offload", sel["offload"]["decode_tok_s"])]))
    return {
        "title": "Qwen4-35B-A3B IQ2_XS, decode with MTP" if mode == "mtp" else "Qwen4-35B-A3B IQ2_XS, plain decode",
        "sub": "tok/s by context length, higher is better",
        "ratio": f"{groups[-1][0]} context runs with --kv-offload",
        "groups": groups,
    }


def render_card(card: dict) -> str:
    top = max(v for _, bars in card["groups"] for _, v in bars if v is not None)
    groups_html = []
    for label, bars in card["groups"]:
        bar_html = []
        for series, v in bars:
            color = SERIES[series][0]
            if v is None:
                bar_html.append('<div class="bar-row"><span class="track"><span class="oom">out of GPU memory</span></span><span class="val"></span></div>')
                continue
            cls = "val" if series == "before" else "val me"
            bar_html.append(
                f'<div class="bar-row"><span class="track"><span class="bar" style="width:{100.0 * v / top:.2f}%;background:{color}"></span></span>'
                f'<span class="{cls}">{v:.1f}</span></div>'
            )
        groups_html.append(f'<div class="group"><span class="eng">{html.escape(label)}</span><div class="bars">{"".join(bar_html)}</div></div>')
    return (
        f'<section class="card">'
        f'<div class="chead">'
        f'<div><div class="ctitle">{html.escape(card["title"])}</div>'
        f'<div class="csub">{html.escape(card["sub"])}</div></div>'
        f'<div class="ratio">{html.escape(card["ratio"])}</div>'
        f'</div>'
        f'<div class="groups">{"".join(groups_html)}</div>'
        f'</section>'
    )


def build_html(cards: list[dict], title: str, footnote: str, height: int) -> str:
    legend = "".join(f'<span><i style="background:{color}"></i>{html.escape(label)}</span>' for color, label in SERIES.values())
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
body {{ padding:26px 28px 20px; display:flex; flex-direction:column; }}
h1 {{ font-size:21px; font-weight:700; letter-spacing:-0.015em; line-height:1.2; color:#efefef; margin-bottom:10px; }}
.legend {{ display:flex; align-items:center; gap:22px; color:#9c9c9c; font-size:13px; margin-bottom:18px; }}
.legend span {{ display:inline-flex; align-items:center; }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:7px; }}
.cards {{ display:flex; flex-direction:column; gap:13px; }}
.card {{ background:#0b0b0d; border:1px solid #2a2a2e; border-radius:11px; padding:14px 18px 16px 18px; }}
.chead {{ display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:14px; }}
.ctitle {{ font-size:14.5px; font-weight:700; color:#efefef; line-height:1.25; }}
.csub {{ font-size:12px; color:#9c9c9c; margin-top:2px; }}
.ratio {{ font-size:13px; font-weight:700; color:#34d399; font-variant-numeric:tabular-nums; line-height:1.25; }}
.groups {{ display:flex; flex-direction:column; gap:11px; }}
.group {{ display:grid; grid-template-columns:76px 1fr; align-items:center; }}
.eng {{ color:#9c9c9c; font-size:13px; font-variant-numeric:tabular-nums; }}
.bars {{ display:flex; flex-direction:column; gap:4px; }}
.bar-row {{ display:grid; grid-template-columns:514px 1fr; align-items:center; height:12px; }}
.track {{ height:12px; display:flex; align-items:center; }}
.bar {{ display:block; height:12px; border-radius:3px; min-width:4px; }}
.oom {{ color:#6f6f76; font-size:11.5px; font-style:italic; }}
.val {{ text-align:right; font-size:13px; font-variant-numeric:tabular-nums; color:#b9b9bd; font-weight:500; }}
.val.me {{ color:#efefef; font-weight:700; }}
.foot {{ margin-top:16px; color:#9c9c9c; font-size:12px; line-height:1.45; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="legend">{legend}</div>
<div class="cards">{cards_html}</div>
<div class="foot">{html.escape(footnote)}</div>
</body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, default=ROOT / "bench" / "results" / "mac" / "loopy_long_ctx_mac.png")
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    args = ap.parse_args()

    ink = json.loads((LONG / "long_ctx_mac.json").read_text(encoding="utf-8"))["rows"]
    qwen = json.loads((LONG / "qwen4_kv_offload_mac.json").read_text(encoding="utf-8"))["rows"]
    ids = ["ctx_12k", "ctx_24k", "ctx_55k", "ctx_100k", "ctx_200k"]
    cards = [inkling_card(ink, "dspark"), qwen_card(qwen, "mtp", ids), qwen_card(qwen, "off", ids)]
    plain = {r["prompt_id"]: r for r in ink if r["model"] == "inkling2" and r["mode"] == "off"}["ctx_55k"]
    big = next(r for r in qwen if r["prompt_id"] == "ctx_200k")
    footnote = (
        "Inkling 2 Mini UD-IQ3_XXS and Qwen4-35B-A3B IQ2_XS on an instabox Mac mini VM (M4 Pro, 16 GB, Metal). "
        "128 greedy tokens after one long prompt built from this repo's docs and source. "
        "Before = loopy before the fixed-shape attention kernels; plain Inkling decode at "
        f"{ctx_label(plain['prompt_tokens'])} went from {plain['decode_tok_s_before_075063a']:.1f} to {plain['decode_tok_s']:.1f} tok/s. "
        "--kv-offload keeps Qwen4's K/V cache in a memory-mapped file and copies in the key blocks sparse attention selects; "
        "it emits the tokens of the in-GPU engine at every context both can run. "
        "Qwen4 with MTP at 53K ran out of GPU memory before this work. "
        f"At {ctx_label(big['prompt_tokens'])} the 4.1 GiB store no longer fits in RAM, so the SSD sets the pace."
    )
    page = build_html(cards, title="Long context on a Mac mini (M4 Pro, 16 GB)", footnote=footnote, height=args.height)
    screenshot(page, args.png, args.height)


if __name__ == "__main__":
    main()
