#!/bin/bash
# Prefill A/B in one binary: control, candidate, control, candidate, ... (env strings A and B),
# each a separate `loopy bench` process with LOOPY_BENCH_WARM=1 (untimed pass before every case).
# Usage: pp_ab.sh <out-name> "<env A>" "<env B>" [reps] [cases]
#   cases default: pp40,pp128,pp512,pp2048 (pp40 via LOOPY_BENCH_PP_EXTRA).
# Takes the GPU lock itself; run detached.
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
source bench/mac/gpu_lock.sh
gpu_lock_acquire
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
out=bench/results/mac_eng/${1:-pp_ab}
A=$2
B=$3
reps=${4:-5}
cases=${5:-pp40,pp128,pp512,pp2048}
mkdir -p $out
echo "start $(date) A=[$A] B=[$B]"
run() {
  env $1 LOOPY_BENCH_WARM=1 LOOPY_BENCH_PP_EXTRA=40 LOOPY_BENCH_ONLY=$cases ./target/release/loopy bench -m $M \
    --skip-prompts --spec off --json > $out/$2.json 2>/dev/null
}
run "$A" A_0
for i in $(seq 1 $reps); do
  run "$B" B_$i
  run "$A" A_$i
done
python3 - "$out" "$cases" <<'PY'
import json, glob, statistics, sys
out, cases = sys.argv[1], sys.argv[2].split(',')
for case in cases:
    row = []
    for side in ["A", "B"]:
        v = []
        for f in sorted(glob.glob(f"{out}/{side}_[0-9]*.json")):
            try:
                v.append(json.load(open(f))["synthetic"][case]["tok_per_sec"])
            except Exception as e:
                pass
        row.append((statistics.median(v) if v else 0.0, v))
    (ma, va), (mb, vb) = row
    print(f"{case:7} A median {ma:7.1f} {[round(x, 1) for x in va]}  B median {mb:7.1f} {[round(x, 1) for x in vb]}  B/A {mb / ma if ma else 0:.3f}")
PY
echo "done $(date)"
