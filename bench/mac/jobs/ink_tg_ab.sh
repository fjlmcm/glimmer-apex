#!/bin/bash
# Interleaved tg128 A/B for Inkling 2 Mini: one process per run, sides cycled R times.
# Usage (from the repo dir): ink_tg_ab.sh <out-name> "<env side A>|<env side B>|..." [reps] [case]
#   An empty side ("" or "-") runs with no extra env. case defaults to tg128.
source $HOME/.cargo/env
out=$HOME/logs/$1
IFS='|' read -r -a SIDES <<< "$2"
reps=${3:-3}
case=${4:-tg128}
D=$(pwd)
mkdir -p $out
M=$HOME/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
cargo build --release -p loopy-cli 2>&1 | grep -E "^error" -A8
source $D/bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "locked $(date)"
LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m $M --skip-prompts --spec off --json >/dev/null 2>&1
for i in $(seq 1 $reps); do
  for k in "${!SIDES[@]}"; do
    e="${SIDES[$k]}"; [[ "$e" == "-" ]] && e=""
    env $e LOOPY_BENCH_WARM=1 LOOPY_BENCH_ONLY=$case ./target/release/loopy bench -m $M --skip-prompts --spec off --json 2>/dev/null > $out/s${k}_$i.json
  done
done
python3 - $out "$2" $case <<'PY'
import glob, json, statistics, sys
out, sides, case = sys.argv[1], sys.argv[2].split('|'), sys.argv[3]
for k, e in enumerate(sides):
    v = []
    for f in sorted(glob.glob(f"{out}/s{k}_*.json")):
        try: v.append(json.load(open(f))["synthetic"][case]["tok_per_sec"])
        except Exception: pass
    m = statistics.median(v) if v else float('nan')
    print(f"{case} {m:7.2f} tok/s {1000/m if v else 0:6.2f} ms/tok {[round(x,2) for x in v]}  [{e}]")
PY
echo "done $(date)"
