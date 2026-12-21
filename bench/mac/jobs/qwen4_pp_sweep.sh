#!/bin/bash
# Prefill chunk sweep of the Metal Qwen4 engine: pp128/pp512/pp2048, 3 processes per chunk size.
# Usage: qwen4_pp_sweep.sh <out-name> "<chunk> [<chunk> ...]". Takes the GPU lock itself.
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
source bench/mac/gpu_lock.sh
gpu_lock_acquire
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
out=bench/results/mac_eng/${1:-pp_sweep}
chunks=${2:-"512 1024 2048"}
mkdir -p $out
echo "start $(date)"
for c in $chunks; do
  for i in 1 2 3; do
    LOOPY_QWEN4_PREFILL_CHUNK=$c LOOPY_BENCH_ONLY=pp128,pp512,pp2048 ./target/release/loopy bench -m $M --skip-prompts --spec off --json > $out/pp_c${c}_$i.json 2>/dev/null
  done
done
python3 - "$out" $chunks <<'PY'
import json, glob, statistics, sys
out, chunks = sys.argv[1], sys.argv[2:]
for c in chunks:
    for case in ["pp128", "pp512", "pp2048"]:
        v = []
        for f in sorted(glob.glob(f"{out}/pp_c{c}_[0-9]*.json")):
            try:
                v.append(json.load(open(f))["synthetic"][case]["tok_per_sec"])
            except Exception as e:
                print("bad", f, e)
        if v:
            print(f"chunk {c:5} {case:7} median {statistics.median(v):7.1f} runs {[round(x, 1) for x in v]}")
PY
echo "done $(date)"
