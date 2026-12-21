#!/usr/bin/env bash
# Capture Gemma 4 mainline llama.cpp Metal baselines (single-stream with draft-mtp, then any batch sizes in BATCHES)
# on the instabox Mac box. Serialized with gpu_lock so only one model load holds wired RAM.
# Defaults to the 31B UD-IQ3_XXS. For the 26B-A4B set GEMMA4_TAG=26b_a4b, GEMMA4_MODEL and GEMMA4_ASSISTANT.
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

MODEL="${GEMMA4_MODEL:-$HOME/.cache/loopy/models/gemma-4-31B-it-UD-IQ3_XXS.gguf}"
ASSISTANT="${GEMMA4_ASSISTANT:-$HOME/.cache/loopy/models/MTP/mtp-gemma-4-31B-it-Q8_0.gguf}"
TAG="${GEMMA4_TAG:-31b}"
PER_SLOT_CTX="${PER_SLOT_CTX:-4096}"
# The 11.8 GB model leaves about 2 GB on the 16 GB box. llama-server's defaults (-c 8192, 32 context
# checkpoints, 8 GiB prompt cache) page weights at about 2 GB/s on the 2049-token prompt, so the
# single-stream server runs with a 4096-token context and both caches off.
SINGLE_CTX="${SINGLE_CTX:-4096}"
SERVER_ARGS="${SERVER_ARGS:--ctxcp 0 -cram 0}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/bench/results/mac}"
mkdir -p "$OUT_DIR"

echo "env start: wired=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?) MiB, load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"

python3 -u bench/run_llama_baseline.py \
    --model "$MODEL" \
    --prompts-json bench/prompts.json \
    --assistant "$ASSISTANT" \
    --skip-ngram \
    --bench-reps 5 \
    --lengths 128 \
    --ctx-size "$SINGLE_CTX" \
    --server-arg="$SERVER_ARGS" \
    --out "$OUT_DIR/llama_gemma4_${TAG}_mac_baseline.json"
single_rc=$?
echo "single_rc=$single_rc load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?) swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"

for n in ${BATCHES:-}; do
    python3 -u bench/run_llama_baseline.py \
        --model "$MODEL" \
        --prompts-json bench/prompts.json \
        --batch-only \
        --batch-size "$n" \
        --batch-rounds 3 \
        --ctx-size "$((n * PER_SLOT_CTX))" \
        --server-arg="$SERVER_ARGS" \
        --out "$OUT_DIR/llama_gemma4_${TAG}_mac_baseline_batch${n}_ctx${PER_SLOT_CTX}.json"
    batch_rc=$?
    echo "batch${n}_rc=$batch_rc load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?) swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"
done

echo "env end: wired=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?) MiB, load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"
exit "$single_rc"
