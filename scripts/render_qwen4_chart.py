#!/usr/bin/env python3
"""Renders the Qwen4-35B-A3B RTX 5090 summary chart from the bench JSON files.

Usage:
    python3 scripts/render_qwen4_chart.py [--png out.png]

Reads bench/results/comparison_qwen4_5090.json (loopy vs llama.cpp, from bench/compare.py) and
bench/results/ollama_qwen4_5090.json (Ollama, from bench/bench_ollama.py), writes an HTML page
next to the PNG and, when Google Chrome is installed, screenshots it with headless Chrome.
The Ollama file is a separate run with its own date. The footer prints both dates.

The top row holds the three headline numbers (decode with MTP, prefill at 2048 tokens, 16
concurrent users). The cards below break each one down.
"""

import argparse
import html
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"

COLORS = {"loopy": "#3b82f6", "llama": "#2dd4bf", "ollama": "#fbbf24"}
NAMES = {"loopy": "loopy", "llama": "llama.cpp", "ollama": "Ollama"}
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
]
PROMPTS = ["short_qa", "code_refactor", "long_context", "story_gen"]
SHORT = {"short_qa": "short_qa (36t)", "code_refactor": "code_ref (571t)",
         "long_context": "long_ctx (3029t)", "story_gen": "story_gen (47t)"}


def med(entry, key):
    if not entry:
        return None
    v = entry.get(key)
    if isinstance(v, dict):
        return v.get("median")
    return v


def load(cmp_path, oll_path):
    cmp_ = json.loads(cmp_path.read_text())
    oll = json.loads(oll_path.read_text()) if oll_path.exists() else {}
    return cmp_, oll


class Data:
    def __init__(self, cmp_, oll):
        self.c = cmp_
        self.o = oll
        self.batches = {b["batch_size"]: b["modes"] for b in cmp_.get("batches", [])}
        self.obatches = {b["batch_size"]: b.get("modes", {}).get(f"ollama:np{b['batch_size']}", b)
                         for b in oll.get("batches", [])}
        self.oll_r1 = {}
        for r in oll.get("raw_rounds", []):
            if r.get("round") == 1:
                self.oll_r1 = {x.get("id"): x for x in r.get("prompts", [])}

    def p(self, pid, mode, key):
        return med(self.c["prompts"].get(pid, {}).get(mode), key)

    def syn(self, case, eng):
        return med(self.c["synthetic"].get(case, {}).get(eng), "tok_per_sec")

    def o_syn(self, case):
        return med(self.o.get("synthetic", {}).get(case), "tok_per_sec")

    def o_prompt(self, pid, key):
        return med(self.o.get("prompts", {}).get(pid), key)

    def o_mtp(self, pid):
        spec = self.o.get("speculative", {})
        if not spec.get("supported"):
            return None
        return med(spec.get("prompts", {}).get(pid), "decode_tok_s")

    def o_ttft(self, pid):
        e = self.o.get("prompts", {}).get(pid, {})
        if "ttft_ms_round1" in e:
            return e["ttft_ms_round1"]
        r1 = self.oll_r1.get(pid)
        return r1.get("ttft_ms") if r1 else None

    def b(self, n, eng, key):
        if eng == "ollama":
            return med(self.obatches.get(n), key)
        label = f"loopy:batch{n}" if eng == "loopy" else f"llama:np{n}"
        return med(self.batches.get(n, {}).get(label), key)


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def ratio_text(rows, higher_better):
    vals = {e: v for e, v in rows if v is not None}
    lo = vals.get("loopy")
    out = []
    for e, v in rows:
        if e == "loopy" or v is None or not lo:
            continue
        out.append(f"{(lo / v) if higher_better else (v / lo):.2f}x")
    win = lo is not None and all((lo >= v if higher_better else lo <= v) for e, v in vals.items() if e != "loopy")
    return " / ".join(out), win


def group(title, rows, unit, higher_better, digits=1):
    vals = {e: v for e, v in rows if v is not None}
    top = max(vals.values()) if vals else 1.0
    rt, win = ratio_text(rows, higher_better)
    bars = []
    for e, v in rows:
        if v is None:
            bars.append(f'<div class="row"><span class="eng">{NAMES[e]}</span><span class="track"></span>'
                        f'<span class="val na">n/a</span></div>')
            continue
        w = 100.0 * v / top if top else 0
        strong = ' me' if e == "loopy" else ""
        bars.append(
            f'<div class="row"><span class="eng">{NAMES[e]}</span>'
            f'<span class="track"><span class="bar" style="width:{w:.1f}%;background:{COLORS[e]}"></span></span>'
            f'<span class="val{strong}">{v:,.{digits}f} <small>{unit}</small></span></div>'
        )
    return (
        f'<div class="group"><div class="ghead"><span>{html.escape(title)}</span>'
        f'<span class="{"good" if win else "bad"}">{rt}</span></div>{"".join(bars)}</div>'
    )


def hero(title, sub, rows, unit, digits=0):
    vals = {e: v for e, v in rows if v is not None}
    top = max(vals.values()) if vals else 1.0
    rt, win = ratio_text(rows, True)
    cols = []
    for e, v in rows:
        h = 100.0 * v / top if (v and top) else 0
        label = f"{v:,.{digits}f}" if v is not None else "n/a"
        cols.append(
            f'<div class="hcol"><div class="hval{" me" if e == "loopy" else ""}">{label}</div>'
            f'<div class="htrack"><div class="hbar" style="height:{h:.1f}%;background:{COLORS[e]}"></div></div>'
            f'<div class="heng">{NAMES[e]}</div></div>'
        )
    return (
        f'<section class="hero"><div class="htitle">{html.escape(title)}</div>'
        f'<div class="hsub">{html.escape(sub)}</div>'
        f'<div class="hratio {"good" if win else "bad"}">{rt} <small>{unit}</small></div>'
        f'<div class="hcols">{"".join(cols)}</div></section>'
    )


def build(d):
    mtp_rows = [
        ("loopy", mean([d.p(p, "loopy:mtp", "decode_tok_s") for p in PROMPTS])),
        ("llama", mean([d.p(p, "llama:draft-mtp", "decode_tok_s") for p in PROMPTS])),
        ("ollama", mean([d.o_mtp(p) for p in PROMPTS])),
    ]
    heroes = [
        hero("Decode with MTP", "tok/s, mean of 4 prompts, 128 greedy tokens", mtp_rows, "tok/s", 1),
        hero("Prefill, 2048 tokens", "tok/s (Ollama via its API)",
             [("loopy", d.syn("pp2048", "loopy")), ("llama", d.syn("pp2048", "llama")),
              ("ollama", d.o_syn("pp2048"))], "tok/s"),
        hero("16 users at once", "aggregate decode tok/s, 128 tokens per stream",
             [("loopy", d.b(16, "loopy", "aggregate_decode_tok_s")), ("llama", d.b(16, "llama", "aggregate_decode_tok_s")),
              ("ollama", d.b(16, "ollama", "aggregate_decode_tok_s"))], "tok/s"),
    ]

    decode = []
    for pid in PROMPTS:
        decode.append(group(f"{SHORT[pid]}, MTP",
                            [("loopy", d.p(pid, "loopy:mtp", "decode_tok_s")),
                             ("llama", d.p(pid, "llama:draft-mtp", "decode_tok_s")),
                             ("ollama", d.o_mtp(pid))], "t/s", True))
    decode.append(group("tg128, no speculation",
                        [("loopy", d.syn("tg128", "loopy")), ("llama", d.syn("tg128", "llama")),
                         ("ollama", d.o_syn("tg128"))], "t/s", True))

    prefill = []
    for case in ["pp128", "pp512", "pp2048"]:
        prefill.append(group(f"{case} prefill",
                             [("loopy", d.syn(case, "loopy")), ("llama", d.syn(case, "llama")),
                              ("ollama", d.o_syn(case))], "t/s", True, digits=0))
    for pid, lab in [("long_context", "long_ctx TTFT (3029t)"), ("short_qa", "short_qa TTFT (36t)")]:
        prefill.append(group(lab, [("loopy", d.p(pid, "loopy:off", "ttft_ms")),
                                   ("llama", d.p(pid, "llama:none", "ttft_ms")),
                                   ("ollama", d.o_ttft(pid))], "ms", False))

    batch = []
    for n in (8, 16):
        batch.append(group(f"batch-{n} aggregate decode",
                           [(e, d.b(n, e, "aggregate_decode_tok_s")) for e in ("loopy", "llama", "ollama")],
                           "t/s", True))
        batch.append(group(f"batch-{n} wall time",
                           [(e, d.b(n, e, "total_wall_ms")) for e in ("loopy", "llama", "ollama")],
                           "ms", False, digits=0))
        batch.append(group(f"batch-{n} mean TTFT",
                           [(e, d.b(n, e, "mean_ttft_ms")) for e in ("loopy", "llama", "ollama")],
                           "ms", False, digits=0))
    return heroes, decode, prefill, batch


def page(heroes, decode, prefill, batch, subtitle, rounds, cmp_date, oll_rounds, oll_date):
    legend = "".join(f'<span><i style="background:{COLORS[e]}"></i>{NAMES[e]}</span>' for e in COLORS)

    def card(title, sub, groups):
        return (f'<section class="card"><h2>{title}</h2><p class="sub">{sub}</p>{"".join(groups)}</section>')

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Qwen4 RTX 5090</title>
<style>
:root {{ --bg:#0b0b0d; --card:#141417; --line:#26262b; --fg:#f4f4f5; --mut:#9ca3af; }}
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.4 -apple-system, "Helvetica Neue", Arial, sans-serif; padding:32px 36px; width:1280px; }}
header {{ display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; }}
h1 {{ font-size:22px; font-weight:700; }}
.meta {{ color:var(--mut); font:12px ui-monospace, Menlo, monospace; }}
.legend {{ display:flex; gap:16px; color:var(--mut); font-size:12px; margin:8px 0 18px; }}
.legend i {{ display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:6px; }}
.heroes {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:16px; margin-bottom:16px; }}
.hero {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px 22px 16px; }}
.htitle {{ font-size:17px; font-weight:650; }}
.hsub {{ color:var(--mut); font-size:12px; margin-top:2px; }}
.hratio {{ font:600 15px ui-monospace, Menlo, monospace; margin:10px 0 8px; }}
.hcols {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:14px; align-items:end; }}
.hcol {{ text-align:center; }}
.hval {{ font:600 15px ui-monospace, Menlo, monospace; color:var(--mut); margin-bottom:6px; }}
.hval.me {{ color:var(--fg); font-size:18px; }}
.htrack {{ height:120px; display:flex; align-items:flex-end; justify-content:center; }}
.hbar {{ width:56px; border-radius:6px 6px 2px 2px; }}
.heng {{ color:var(--mut); font-size:12px; margin-top:8px; }}
.grid {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:16px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px 22px; }}
h2 {{ font-size:15px; font-weight:600; }}
.sub {{ color:var(--mut); font-size:12px; margin:3px 0 12px; }}
.group {{ margin-bottom:11px; }}
.ghead {{ display:flex; justify-content:space-between; font:12px ui-monospace, Menlo, monospace; margin-bottom:4px; }}
.good {{ color:#34d399; font-weight:600; }} .bad {{ color:var(--mut); }}
.row {{ display:grid; grid-template-columns:68px 1fr 100px; align-items:center; gap:8px; height:19px; font:11.5px ui-monospace, Menlo, monospace; color:var(--mut); }}
.track {{ height:6px; }} .bar {{ display:block; height:6px; border-radius:3px; }}
.val {{ text-align:right; }} .val.me {{ color:var(--fg); font-weight:700; }} .val.na {{ opacity:.6; }}
small {{ font-size:10.5px; font-weight:400; color:var(--mut); }}
.foot {{ color:var(--mut); font-size:11.5px; margin-top:14px; }}
</style></head><body>
<header><h1>Qwen4-35B-A3B (Q4_K_M) &middot; NVIDIA RTX 5090</h1><span class="meta">{html.escape(subtitle)}</span></header>
<div class="legend">{legend}</div>
<div class="heroes">{"".join(heroes)}</div>
<div class="grid">
{card("Decode speed", "tok/s, higher is better. loopy MTP output is token-identical to loopy without speculation.", decode)}
{card("Prefill and time to first token", "Prefill tok/s (higher is better), TTFT ms (lower is better, uncached)", prefill)}
{card("Concurrent serving", "Mixed prompt suite, 128 tokens per stream, 8192 context per slot", batch)}
</div>
<div class="foot">loopy and llama.cpp numbers are medians of {rounds} interleaved rounds on the same GGUF, {cmp_date}. Ollama numbers are medians of {oll_rounds} rounds from a separate run on {oll_date}. Ratios are loopy vs llama.cpp / loopy vs Ollama. Ollama prefill is measured through its API (prompt_eval_count / prompt_eval_duration).</div>
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", type=Path, default=RESULTS / "loopy_rtx5090_qwen4_35b_simple.png")
    ap.add_argument("--comparison", type=Path, default=RESULTS / "comparison_qwen4_5090.json")
    ap.add_argument("--ollama", type=Path, default=RESULTS / "ollama_qwen4_5090.json")
    ap.add_argument("--subtitle", default="21.6 GiB VRAM · greedy decoding")
    args = ap.parse_args()
    cmp_, oll = load(args.comparison, args.ollama)
    d = Data(cmp_, oll)
    heroes, decode, prefill, batch = build(d)
    html_path = args.png.with_suffix(".html")
    html_path.write_text(page(
        heroes, decode, prefill, batch, args.subtitle, cmp_.get("rounds", "?"),
        str(cmp_.get("generated_at_utc", ""))[:10], oll.get("rounds", "?"), str(oll.get("generated_at_utc", ""))[:10],
    ))
    chrome = next((c for c in CHROME_CANDIDATES if Path(c).exists() or shutil.which(c)), None)
    if chrome is None:
        print(f"wrote {html_path}; no Chrome found, skipping PNG")
        return
    subprocess.run(
        [chrome, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
         f"--screenshot={args.png}", "--window-size=1280,1110", html_path.as_uri()],
        check=True, capture_output=True,
    )
    html_path.unlink()
    print(f"wrote {args.png}")


if __name__ == "__main__":
    main()
