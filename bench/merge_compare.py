#!/usr/bin/env python3
"""Merges sectioned compare.py runs into one comparison JSON and markdown report.

Usage:
    python3 bench/merge_compare.py <out_prefix> --main main.json --batch batch.json \
        [--loopy-override loopy.json ...] --reference bench/results/qwen4_f32_reference.json

This is how bench/results/comparison_qwen4_5090.{json,md} was built: one compare.py run for
synthetic + prompts (--skip-batch), one for batches (--skip-synthetic --skip-prompts), and a
--loopy-only run on the final tree that replaced the loopy columns.

--main supplies synthetic + prompts (+ raw_rounds), --batch supplies batches. A --loopy-override
run (compare.py --loopy-only) replaces every loopy entry (synthetic loopy column, loopy:* prompt
modes, loopy:batchN modes) and greedy parity is recomputed against the kept llama:none tokens.
"""
import argparse, importlib.util, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out_prefix", type=Path)
ap.add_argument("--bench-dir", type=Path, default=Path(__file__).resolve().parent)
ap.add_argument("--main", type=Path, required=True)
ap.add_argument("--batch", type=Path, required=True)
ap.add_argument("--loopy-override", type=Path, action="append", default=[])
ap.add_argument("--reference", type=Path, required=True)
ap.add_argument("--near-tie", type=float, default=0.25)
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("compare", a.bench_dir / "compare.py")
cmp_mod = importlib.util.module_from_spec(spec)
sys.argv = ["compare.py"]
spec.loader.exec_module(cmp_mod)

main = json.loads(a.main.read_text())
batch = json.loads(a.batch.read_text())
out = dict(main)
out["batches"] = batch.get("batches") or []
if batch.get("batch"):
    out["batch"] = batch["batch"]
out["sections"] = {"synthetic_and_prompts": str(a.main), "batches": str(a.batch)}

for ov_path in a.loopy_override:
    ov = json.loads(ov_path.read_text())
    if ov.get("generated_at_utc"):
        out["generated_at_utc"] = ov["generated_at_utc"]
    out["sections"].setdefault("loopy_override", []).append(str(ov_path))
    for case, v in (ov.get("synthetic") or {}).items():
        if "loopy" in v:
            out["synthetic"].setdefault(case, {})["loopy"] = v["loopy"]
    for pid, modes in (ov.get("prompts") or {}).items():
        for label, st in modes.items():
            if label.startswith("loopy"):
                out["prompts"].setdefault(pid, {})[label] = st
    for ob in ov.get("batches") or []:
        for tb in out["batches"]:
            if tb["batch_size"] == ob["batch_size"]:
                for label, st in ob["modes"].items():
                    if label.startswith("loopy"):
                        tb["modes"][label] = st
                # Raw batch rounds carry the per-slot tokens used by the slot check below.
                for i, orr in enumerate(ob.get("raw_rounds") or []):
                    if i >= len(tb.get("raw_rounds") or []):
                        break
                    for label, ent in orr.items():
                        if label.startswith("loopy"):
                            tb["raw_rounds"][i][label] = ent
    # Swap the loopy entries of each raw round for the override's, round by round.
    for i, orr in enumerate(ov.get("raw_rounds") or []):
        if i >= len(out["raw_rounds"]):
            break
        for label, entries in (orr.get("prompts") or {}).items():
            if label.startswith("loopy"):
                out["raw_rounds"][i].setdefault("prompts", {})[label] = entries
if out.get("batches"):
    out["batch"] = out["batches"][0]

# Recompute greedy parity of every loopy prompt mode against llama:none's actual tokens,
# the same way compare.py does (first failing round, else round 1).
none_ids = {}
for rr in out.get("raw_rounds") or []:
    for e in (rr.get("prompts") or {}).get("llama:none", []):
        none_ids.setdefault(e["id"], e["token_ids"])
if a.loopy_override:
    for pid, modes in out.get("prompts", {}).items():
        ref_ids = none_ids.get(pid)
        if not ref_ids:
            continue
        for label in [l for l in modes if l.startswith("loopy")]:
            ents = [e for rr in out["raw_rounds"] for e in (rr.get("prompts") or {}).get(label, []) if e["id"] == pid]
            pars = [cmp_mod.check_token_parity(e["token_ids"], ref_ids[: len(e["token_ids"])]) for e in ents]
            if pars:
                modes[label]["parity"] = next((p for p in pars if not p["exact_match"]), pars[0])

# Batch slot parity: compares every slot with the SAME engine's single-stream greedy output
# (loopy:batchN vs loopy:off, llama:npN vs llama:none), across all rounds. compare.py's
# default compares every engine against llama.cpp, which says nothing about whether batching
# changes an engine's own answers.
own = {}
for rr in out.get("raw_rounds") or []:
    for lab in ("loopy:off", "llama:none"):
        for e in (rr.get("prompts") or {}).get(lab, []):
            own.setdefault(lab, {}).setdefault(e["id"], e["token_ids"])
for bb in out["batches"]:
    for label, st in bb["modes"].items():
        ref_lab = "loopy:off" if label.startswith("loopy") else "llama:none"
        passed = total = 0
        first = None
        for rr in bb.get("raw_rounds") or []:
            ent = rr.get(label)
            if not ent:
                continue
            for s in ent.get("streams", []):
                r = own.get(ref_lab, {}).get(s["prompt_id"])
                if not r:
                    continue
                total += 1
                p = cmp_mod.check_token_parity(s["token_ids"], r[: len(s["token_ids"])])
                if p["exact_match"]:
                    passed += 1
                elif first is None:
                    first = {"slot": s.get("slot"), "prompt_id": s["prompt_id"], "round": rr.get("round"), **p}
        st["slot_parity"] = {"passed_slots": passed, "total_slots": total, "all_pass": total > 0 and passed == total,
                             "first_failure": first, "reference": ref_lab}
    bb["all_loopy_batch_parity_pass"] = all(
        st["slot_parity"]["all_pass"] for l, st in bb["modes"].items() if l.startswith("loopy"))

ref = cmp_mod.load_precision_reference(a.reference, Path(out["model"]))
cmp_mod.attach_precision_reference(out, ref, a.near_tie)

md = cmp_mod.build_markdown_report(out)
md = md.replace("| Slot Parity |", "| Slots = own single stream |")
a.out_prefix.with_suffix(".md").write_text(md, encoding="utf-8")
a.out_prefix.with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("wrote", a.out_prefix.with_suffix(".md"), a.out_prefix.with_suffix(".json"))
