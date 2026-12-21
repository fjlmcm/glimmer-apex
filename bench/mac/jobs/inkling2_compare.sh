#!/usr/bin/env bash
# Full loopy vs llama.cpp Inkling 2 Mini comparison on the Mac mini VM:
# loopy runs live while llama.cpp comes from the stored baseline JSONs.
set -uo pipefail

source "$HOME/.cargo/env"
cd "$HOME/${LOOPY_REMOTE_REPO:-loopy}"
source bench/mac/gpu_lock.sh
gpu_lock_acquire

M="$HOME/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf"
A="$HOME/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf"
R="bench/results/mac"
rounds="${1:-5}"
stem="${2:-$R/comparison_inkling2_mac}"

echo "start $(date)"
echo "env start: wired=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?) MiB, load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"

LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m "$M" --skip-prompts --spec off --json > /dev/null 2>&1 || true
export LOOPY_BENCH_WARM=1

python3 -u bench/compare.py \
  --model "$M" \
  --prompts-json bench/prompts_inkling2.json \
  --loopy-bin ./target/release/loopy \
  --skip-build \
  --rounds "$rounds" \
  --assistant "$A" \
  --specs off,mtp \
  --llama-stored-json "$R/llama_inkling2_mac_baseline.json" \
  --llama-stored-batch 8="$R/llama_inkling2_mac_baseline_batch8_ctx4096.json" \
  --batch-sizes 8 \
  --batch-parity-ref single \
  --precision-reference "$R/inkling2_f64_reference.json" \
  --out-md "$stem.md" \
  --out-json "$stem.json"
compare_main_exit=$?
echo "compare_main_exit=$compare_main_exit"

python3 -u bench/compare.py \
  --model "$M" \
  --prompts-json bench/prompts_inkling2.json \
  --loopy-bin ./target/release/loopy \
  --skip-build \
  --rounds "$rounds" \
  --loopy-only \
  --skip-synthetic \
  --skip-prompts \
  --batch-sizes 16 \
  --out-md "${stem}_batch16.md" \
  --out-json "${stem}_batch16.json"
compare_b16_exit=$?
echo "compare_b16_exit=$compare_b16_exit"

echo "env end: load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"
echo "INKLING2_COMPARE_DONE"
