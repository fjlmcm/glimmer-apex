#!/bin/bash
# Interleaved batch-N aggregate decode A/B between loopy binaries (or wrapper scripts) for Inkling 2 Mini.
# Usage: ink_batch_ab.sh <out-name> "<bin A>|<bin B>|..." [reps] [batch]
out=$HOME/logs/$1
IFS='|' read -r -a BINS <<< "$2"
reps=${3:-3}
bs=${4:-16}
D=$(pwd)
mkdir -p $out
M=$HOME/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
source $D/bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "locked $(date)"
for i in $(seq 1 $reps); do
  for k in "${!BINS[@]}"; do
    LOOPY_BENCH_WARM=1 ${BINS[$k]} bench -m $M --prompts-json bench/prompts_inkling2.json --skip-synthetic --skip-prompts --batch $bs --json 2>/dev/null > $out/s${k}_$i.json
  done
done
python3 - $out "$2" $bs <<'PY'
import glob, json, statistics, sys
out, bins, bs = sys.argv[1], sys.argv[2].split('|'), sys.argv[3]
for k, b in enumerate(bins):
    v = []
    for f in sorted(glob.glob(f"{out}/s{k}_*.json")):
        try:
            bt = json.load(open(f))["batches"]
            v.append(next(iter(bt.values()))["aggregate_decode_tok_s"])
        except Exception: pass
    m = statistics.median(v) if v else float('nan')
    print(f"batch{bs} {m:7.2f} agg tok/s {[round(x,2) for x in v]}  [{b}]")
PY
echo "done $(date)"
