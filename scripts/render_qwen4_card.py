#!/usr/bin/env python3
"""Renders the compact 3-card Qwen4-35B-A3B RTX 5090 summary image.

Usage:
    python3 scripts/render_qwen4_card.py [--png out.png] [--theme dark|light]

Reads bench/results/loopy_qwen4_5090_final.json (loopy and llama.cpp, interleaved rounds) and
bench/results/ollama_qwen4_5090.json (Ollama, a separate run), writes a temporary HTML page
next to the PNG, and captures a 1520x1320 screenshot (760x660 CSS pixels at 2x) with
headless Chrome.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
PROMPTS = ["short_qa", "code_refactor", "long_context", "story_gen"]
THEMES = {
    "dark": {
        "bg": "#0b0b0d",
        "card_bg": "#0b0b0d",
        "border": "#2a2a2e",
        "fg": "#efefef",
        "muted": "#9c9c9c",
        "ratio": "#34d399",
        "colors": {"loopy": "#338ced", "llama": "#e76624", "ollama": "#00a888"},
    },
    "light": {
        "bg": "#ffffff",
        "card_bg": "#ffffff",
        "border": "#e2e4e9",
        "fg": "#111216",
        "muted": "#5c616d",
        "ratio": "#047857",
        "colors": {"loopy": "#257be5", "llama": "#e76624", "ollama": "#00997b"},
    },
}
COLORS = THEMES["dark"]["colors"]
NAMES = {"loopy": "loopy", "llama": "llama.cpp", "ollama": "Ollama"}
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
]


def med(entry: dict | None, key: str) -> float | None:
    if not entry:
        return None
    v = entry.get(key)
    return v.get("median") if isinstance(v, dict) else v


def load_metrics(cmp_path: Path, oll_path: Path) -> tuple[list[dict], str, int, dict]:
    cmp_ = json.loads(cmp_path.read_text(encoding="utf-8"))
    oll = json.loads(oll_path.read_text(encoding="utf-8")) if oll_path.exists() else {}

    batches = {b["batch_size"]: b["modes"] for b in cmp_.get("batches", [])}
    obatches = {
        b["batch_size"]: b.get("modes", {}).get(f"ollama:np{b['batch_size']}", b)
        for b in oll.get("batches", [])
    }

    mtp_loopy = statistics.fmean(
        med(cmp_["prompts"][p]["loopy:mtp"], "decode_tok_s") for p in PROMPTS
    )
    mtp_llama = statistics.fmean(
        med(cmp_["prompts"][p]["llama:draft-mtp"], "decode_tok_s") for p in PROMPTS
    )
    mtp_ollama = statistics.fmean(
        med(oll.get("speculative", {}).get("prompts", {}).get(p), "decode_tok_s")
        for p in PROMPTS
    )

    cards = [
        {
            "title": "Decode, 1 user, with MTP",
            "sub": "tok/s, mean of 4 prompts, higher is better",
            "rows": [("loopy", mtp_loopy), ("llama", mtp_llama), ("ollama", mtp_ollama)],
        },
        {
            "title": "Prefill, 2048-token prompt",
            "sub": "tok/s (pp2048), higher is better",
            "rows": [
                ("loopy", med(cmp_["synthetic"]["pp2048"]["loopy"], "tok_per_sec")),
                ("llama", med(cmp_["synthetic"]["pp2048"]["llama"], "tok_per_sec")),
                ("ollama", med(oll.get("synthetic", {}).get("pp2048"), "tok_per_sec")),
            ],
        },
        {
            "title": "16 users at once",
            "sub": "aggregate decode tok/s, higher is better",
            "rows": [
                ("loopy", med(batches[16]["loopy:batch16"], "aggregate_decode_tok_s")),
                ("llama", med(batches[16]["llama:np16"], "aggregate_decode_tok_s")),
                ("ollama", med(obatches[16], "aggregate_decode_tok_s")),
            ],
        },
    ]

    date_str = str(cmp_.get("generated_at_utc", ""))[:10]
    rounds = int(cmp_.get("rounds", 5))
    ollama = {
        "version": str(oll.get("ollama_version", "")),
        "date": str(oll.get("generated_at_utc", ""))[:10],
        "rounds": int(oll.get("rounds", 0)),
    }
    return cards, date_str, rounds, ollama


def render_card(card: dict, bar_colors: dict[str, str], ratio_label: str = "vs next best") -> str:
    rows = card["rows"]
    vals = {eng: v for eng, v in rows if v is not None}
    top = max(vals.values()) if vals else 1.0
    next_best = max((v for eng, v in vals.items() if eng != "loopy"), default=0.0)
    speedup = (vals["loopy"] / next_best) if (next_best and "loopy" in vals) else 0.0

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
        f'<div class="ratio">{speedup:.1f}x {html.escape(ratio_label)}</div>'
        f'</div>'
        f'<div class="rows">{"".join(row_html)}</div>'
        f'</section>'
    )


def build_html(
    cards: list[dict],
    date_str: str,
    rounds: int,
    theme_name: str = "dark",
    *,
    title: str = "Qwen4-35B-A3B on one RTX 5090",
    legend_items: list[tuple[str, str]] | None = None,
    footnote: str | None = None,
    height: int = 660,
    card_height: int = 148,
    ratio_label: str = "vs next best",
    ollama: dict | None = None,
) -> str:
    t = THEMES[theme_name]
    bar_colors = t["colors"]
    ollama = ollama or {}
    ollama_name = f"Ollama {ollama['version']}" if ollama.get("version") else "Ollama"
    if legend_items is None:
        legend_items = [
            ("loopy", "loopy"),
            ("llama", "llama.cpp"),
            ("ollama", ollama_name),
        ]
    if footnote is None:
        footnote = (
            "Qwen4-35B-A3B Q4_K_M on one RTX 5090, same GGUF for every engine, MTP on for all three. "
            f"loopy and llama.cpp numbers are medians of {rounds} interleaved rounds on {date_str}. "
            f"{ollama_name} was measured separately on {ollama.get('date', '')}, medians of "
            f"{ollama.get('rounds', 0)} rounds, with prefill read through its API."
        )
    legend = "".join(
        f'<span><i style="background:{bar_colors[k]}"></i>{html.escape(label)}</span>'
        for k, label in legend_items
    )
    cards_html = "".join(render_card(c, bar_colors, ratio_label) for c in cards)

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
  height:{card_height}px;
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
<div class="legend">{legend}</div>
<div class="cards">{cards_html}</div>
<div class="foot">{html.escape(footnote)}</div>
</body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, default=RESULTS / "loopy_qwen4_5090_final.png")
    ap.add_argument("--comparison", type=Path, default=RESULTS / "loopy_qwen4_5090_final.json")
    ap.add_argument("--ollama", type=Path, default=RESULTS / "ollama_qwen4_5090.json")
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    args = ap.parse_args()

    cards, date_str, rounds, ollama = load_metrics(args.comparison, args.ollama)
    screenshot(build_html(cards, date_str, rounds, args.theme, ollama=ollama), args.png, 660)


def screenshot(page: str, png: Path, height: int) -> None:
    png_path = png.resolve()
    html_path = png_path.with_suffix(".html")
    html_path.write_text(page, encoding="utf-8")

    chrome = next((c for c in CHROME_CANDIDATES if Path(c).exists() or shutil.which(c)), None)
    if chrome is None:
        raise RuntimeError("No Chrome or Chromium binary found for headless screenshot")

    subprocess.run(
        [
            chrome,
            "--headless",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--screenshot={png_path}",
            f"--window-size=760,{height}",
            html_path.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    html_path.unlink()
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
