#!/usr/bin/env bash
# llama.cpp batch-N baseline on the Mac VM with PER_SLOT_CTX tokens of context per slot.
# 8192 per slot (131072 total at batch 16) swaps the 16 GB VM until requests time out.
set -uo pipefail
cd "$HOME/loopy"
export LLAMA_BIN_DIR="$HOME/llama.cpp/build/bin"
export PATH="$LLAMA_BIN_DIR:$PATH"
export GGML_METAL_FORCE_SIMDGROUP=1
MODEL="$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"
PER_SLOT_CTX="${PER_SLOT_CTX:-4096}"
OUT=bench/results/mac
source bench/mac/gpu_lock.sh
gpu_lock_acquire
for n in ${SIZES:-8 16}; do
    python3 -u bench/run_llama_baseline.py --model "$MODEL" --prompts-json bench/prompts_qwen4.json \
        --batch-only --batch-size $n --batch-rounds 3 --ctx-size $((n * PER_SLOT_CTX)) \
        --out "$OUT/llama_qwen4_mac_baseline_batch${n}_ctx${PER_SLOT_CTX}.json"
    echo "swap after batch $n: $(sysctl -n vm.swapusage)"
done
echo "BENCH_EXIT $?"
