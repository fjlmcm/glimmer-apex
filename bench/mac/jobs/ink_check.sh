#!/bin/bash
# Exactness + speed check for Inkling 2 Mini on the box: runs the 4-prompt suite plain and with
# DSpark and compares token ids with the stored streams in bench/results/mac. Run from a repo dir.
# Usage: ink_check.sh [extra env...]
source $HOME/.cargo/env
D=$(pwd)
M=$HOME/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
A=$HOME/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf
R=$D/bench/results/mac
out=$(mktemp -d /tmp/inkcheck.XXXX)
source $D/bench/mac/gpu_lock.sh
gpu_lock_acquire
env "$@" LOOPY_BENCH_WARM=1 ./target/release/loopy bench -m $M --prompts-json bench/prompts_inkling2.json --skip-synthetic --spec off --json > $out/off.json 2>$out/off.err
env "$@" LOOPY_BENCH_WARM=1 ./target/release/loopy bench -m $M --assistant $A --prompts-json bench/prompts_inkling2.json --skip-synthetic --spec mtp --json > $out/mtp.json 2>$out/mtp.err
python3 - $out $R <<'PY'
import json, sys
out, R = sys.argv[1], sys.argv[2]
for mode, ref in (("off", "inkling2_tokens_loopy_off.json"), ("mtp", "inkling2_tokens_loopy_dspark.json")):
    try:
        got = {p["id"]: p for p in json.load(open(f"{out}/{mode}.json"))["prompts"]}
    except Exception as e:
        print(mode, "FAILED", e, open(f"{out}/{mode}.err").read()[-500:]); continue
    want = {p["id"]: p["token_ids"] for p in json.load(open(f"{R}/{ref}"))["prompts"]}
    for pid, w in want.items():
        g = got[pid]["token_ids"]
        n = next((i for i, (a, b) in enumerate(zip(g, w)) if a != b), min(len(g), len(w)))
        st = "MATCH" if g == w else f"DIFF@{n}"
        print(f"{mode:4} {pid:14} {got[pid]['decode_tok_s']:7.2f} tok/s  {st}")
PY
