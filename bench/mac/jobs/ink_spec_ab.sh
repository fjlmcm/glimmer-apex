#!/bin/bash
# Interleaved DSpark prompt-suite A/B for Inkling 2 Mini: mean decode tok/s over the 4 prompts per side.
# Usage (from the repo dir): ink_spec_ab.sh <out-name> "<env side A>|<env side B>|..." [reps]
source $HOME/.cargo/env
out=$HOME/logs/$1
IFS='|' read -r -a SIDES <<< "$2"
reps=${3:-2}
mkdir -p $out
M=$HOME/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
A=$HOME/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf
cargo build --release -p loopy-cli 2>&1 | grep -E "^error" -A8
source bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "locked $(date)"
for i in $(seq 1 $reps); do
  for k in "${!SIDES[@]}"; do
    e="${SIDES[$k]}"; [[ "$e" == "-" ]] && e=""
    env $e LOOPY_BENCH_WARM=1 ./target/release/loopy bench -m $M --assistant $A --prompts-json bench/prompts_inkling2.json --skip-synthetic --spec mtp --json 2>/dev/null > $out/s${k}_$i.json
  done
done
python3 - $out "$2" <<'PY'
import glob, json, statistics, sys
out, sides = sys.argv[1], sys.argv[2].split('|')
for k, e in enumerate(sides):
    runs = []
    for f in sorted(glob.glob(f"{out}/s{k}_*.json")):
        try:
            ps = json.load(open(f))["prompts"]
            runs.append({p["id"]: p["decode_tok_s"] for p in ps})
        except Exception: pass
    if not runs:
        print(f"FAILED [{e}]"); continue
    ids = list(runs[0])
    med = {i: statistics.median(r[i] for r in runs) for i in ids}
    print(f"mtp mean {statistics.mean(med.values()):6.2f}  " + " ".join(f"{i}={med[i]:.2f}" for i in ids) + f"  [{e}]")
PY
echo "done $(date)"
