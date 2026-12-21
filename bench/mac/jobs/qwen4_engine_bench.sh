#!/bin/bash
# Metal Qwen4 engine synthetic bench: 5 separate processes per case group, median reported.
# Run detached on the box; takes the GPU lock itself.
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
source bench/mac/gpu_lock.sh
gpu_lock_acquire
export QWEN4_MAC_MODEL=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
out=bench/results/mac_eng/${1:-bench}
mkdir -p $out
echo "start $(date)"
for i in 1 2 3 4 5; do
  LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m $QWEN4_MAC_MODEL --skip-prompts --spec off --json > $out/tg128_$i.json 2>/dev/null
  LOOPY_QWEN4_PIPE=0 LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m $QWEN4_MAC_MODEL --skip-prompts --spec off --json > $out/tg128_nopipe_$i.json 2>/dev/null
  LOOPY_BENCH_ONLY=pp128,pp512,pp2048 ./target/release/loopy bench -m $QWEN4_MAC_MODEL --skip-prompts --spec off --json > $out/pp_$i.json 2>/dev/null
done
python3 - "$out" <<'PY'
import json, glob, statistics, sys
out = sys.argv[1]
def col(pat, case):
    v = []
    for f in sorted(glob.glob(f"{out}/{pat}_[0-9]*.json")):
        try:
            v.append(json.load(open(f))["synthetic"][case]["tok_per_sec"])
        except Exception as e:
            print("bad", f, e)
    return v
for pat, case in [("tg128", "tg128"), ("tg128_nopipe", "tg128"), ("pp", "pp128"), ("pp", "pp512"), ("pp", "pp2048")]:
    v = col(pat, case)
    if v:
        print(f"{pat}:{case} median {statistics.median(v):.2f} runs {[round(x, 2) for x in v]}")
PY
echo "done $(date)"
