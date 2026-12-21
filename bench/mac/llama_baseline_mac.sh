#!/usr/bin/env bash
# llama.cpp Metal baseline for Qwen4-35B-A3B IQ2_XS on the instabox macOS VM. Runs on the box.
# GGML_METAL_FORCE_SIMDGROUP=1 needs llama.cpp with the force-simdgroup patch (see scripts/instabox_mac.sh).
set -uo pipefail
cd "$HOME/loopy"
export LLAMA_BIN_DIR="$HOME/llama.cpp/build/bin"
export PATH="$LLAMA_BIN_DIR:$PATH"
export GGML_METAL_FORCE_SIMDGROUP=1
MODEL="$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"
TAG="${1:-baseline}"
OUT=bench/results/mac
mkdir -p "$OUT"
source bench/mac/gpu_lock.sh
gpu_lock_acquire
[[ "$(sysctl -n iogpu.wired_limit_mb)" == "14336" ]] || sudo sysctl iogpu.wired_limit_mb=14336
pgrep -x llama-server && { echo "another llama-server is running"; exit 1; }
echo "env: $(sysctl -n iogpu.wired_limit_mb) MiB wired limit, load $(sysctl -n vm.loadavg)"
python3 bench/run_llama_baseline.py --model "$MODEL" --builtin-mtp --prompts-json bench/prompts_qwen4.json \
    --bench-reps 5 --lengths 128 --out "$OUT/llama_qwen4_mac_${TAG}.json"
for n in 8 16; do
    python3 bench/run_llama_baseline.py --model "$MODEL" --prompts-json bench/prompts_qwen4.json \
        --batch-only --batch-size $n --batch-rounds 3 --ctx-size $((n * 8192)) --out "$OUT/llama_qwen4_mac_${TAG}_batch$n.json"
done
echo "env end: load $(sysctl -n vm.loadavg)"
echo "BENCH_EXIT $?"
