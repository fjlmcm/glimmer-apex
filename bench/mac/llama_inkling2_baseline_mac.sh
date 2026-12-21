#!/usr/bin/env bash
# Capture Inkling 2 Mini UD-IQ3_XXS mainline llama.cpp Metal baselines (single-stream + batch 8/16)
# on the instabox Mac box. Serialized with gpu_lock so only one model load holds wired RAM.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$SCRIPT_DIR/gpu_lock.sh"
gpu_lock_acquire

export LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-$HOME/llama.cpp/build/bin}"
export PATH="$LLAMA_BIN_DIR:$PATH"
export GGML_METAL_FORCE_SIMDGROUP="${GGML_METAL_FORCE_SIMDGROUP:-1}"

if [[ "$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)" != "14336" ]]; then
    sudo sysctl iogpu.wired_limit_mb=14336 || true
fi

if pgrep -x llama-server >/dev/null 2>&1; then
    echo "another llama-server is running" >&2
    exit 1
fi

MODEL="${INKLING2_MODEL:-$HOME/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf}"
PER_SLOT_CTX="${PER_SLOT_CTX:-4096}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/bench/results/mac}"
mkdir -p "$OUT_DIR"

echo "env start: wired=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?) MiB, load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"

python3 -u bench/run_llama_baseline.py \
    --model "$MODEL" \
    --prompts-json bench/prompts_inkling2.json \
    --skip-mtp \
    --bench-reps 5 \
    --lengths 128 \
    --out "$OUT_DIR/llama_inkling2_mac_baseline.json"
single_rc=$?
echo "single_rc=$single_rc load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?) swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"

for n in 8 16; do
    python3 -u bench/run_llama_baseline.py \
        --model "$MODEL" \
        --prompts-json bench/prompts_inkling2.json \
        --batch-only \
        --batch-size "$n" \
        --batch-rounds 3 \
        --ctx-size "$((n * PER_SLOT_CTX))" \
        --out "$OUT_DIR/llama_inkling2_mac_baseline_batch${n}_ctx${PER_SLOT_CTX}.json"
    batch_rc=$?
    echo "batch${n}_rc=$batch_rc load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?) swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"
done

echo "env end: wired=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?) MiB, load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"
exit "$single_rc"
