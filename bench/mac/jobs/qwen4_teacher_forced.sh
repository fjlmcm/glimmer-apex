#!/bin/bash
# Teacher-forced agreement with the f64 CPU reference for loopy and llama.cpp on all 4 prompts.
# Takes greedy tokens from a comparison JSON (loopy:off from round 1, llama:none from the stored
# round 0), reruns `loopy reference --teacher-force` and writes
# bench/results/mac/qwen4_iq2xs_f64_teacher_forced.json. CPU only, about 50 minutes, but it pages
# most of the GGUF through the 16 GB of RAM, so it holds the GPU lock to keep other jobs' timings
# clean. Run detached: nohup bash bench/mac/jobs/qwen4_teacher_forced.sh [comparison.json] &
set -uo pipefail
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
R=bench/results/mac
CMP=${1:-$R/comparison_qwen4_mac.json}
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
TMP=$HOME/logs/tf_seqs
mkdir -p $TMP
python3 - "$CMP" "$TMP" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for engine, name in (("loopy:off", "loopy"), ("llama:none", "llama")):
    rows = next(r["prompts"][engine] for r in d["raw_rounds"] if engine in r["prompts"])
    out = {"prompts": [{"id": r["id"], "token_ids": r["token_ids"]} for r in rows]}
    json.dump(out, open(f"{sys.argv[2]}/{name}.json", "w"))
    print(engine, [(r["id"], len(r["token_ids"])) for r in rows])
EOF
source bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "start $(date -u +%FT%TZ)"
target/release/loopy reference -m "$M" --prompts-json bench/prompts_qwen4.json \
    --device cpu --accum f64 --max-tokens 128 --threads "${THREADS:-10}" \
    --compare loopy=$TMP/loopy.json --compare llama=$TMP/llama.json --teacher-force \
    --out $R/qwen4_iq2xs_f64_teacher_forced.json
echo "TF_EXIT $? $(date -u +%FT%TZ)"
