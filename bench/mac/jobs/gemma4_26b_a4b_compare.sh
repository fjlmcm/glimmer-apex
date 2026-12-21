#!/usr/bin/env bash
# loopy vs llama.cpp on Gemma 4 26B-A4B UD-IQ3_XXS on the Mac mini VM: loopy runs live, llama.cpp
# comes from the stored baseline JSON (GEMMA4_TAG=26b_a4b bench/mac/llama_gemma4_baseline_mac.sh).
# No batch rows, batch decode is untested on this model.
set -uo pipefail

source "$HOME/.cargo/env"
cd "$HOME/${LOOPY_REMOTE_REPO:-loopy}"
source bench/mac/gpu_lock.sh
gpu_lock_acquire

M="$HOME/.cache/loopy/models/gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf"
A="$HOME/.cache/loopy/models/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
R="bench/results/mac"
rounds="${1:-5}"
stem="${2:-$R/comparison_gemma4_26b_a4b_mac}"
LOOPY_BIN="${LOOPY_BIN:-./target/release/loopy}"

# A 2304-position context covers pp2048 and the longest prompt run. The prefill window and the MTP
# draft length are the model's own defaults (512 tokens, 3 drafts). llama-server ran with a 4096
# context and draft length 3.
export LOOPY_GEMMA4_KV_CAP="${LOOPY_GEMMA4_KV_CAP:-2304}"

# llama-bench feeds its pp cases random token ids. This model routes consecutive ids to fewer
# experts (64 of 128 at 512 tokens against 87), so loopy's pp cases use random ids here too.
export LOOPY_BENCH_PP_TOKENS="${LOOPY_BENCH_PP_TOKENS:-random}"

echo "start $(date)"
echo "env start: wired=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?) MiB, load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"

python3 -u bench/compare.py \
  --model "$M" \
  --prompts-json bench/prompts.json \
  --loopy-bin "$LOOPY_BIN" \
  --skip-build \
  --rounds "$rounds" \
  --assistant "$A" \
  --specs off,mtp \
  --llama-stored-json "$R/llama_gemma4_26b_a4b_mac_baseline.json" \
  --skip-batch \
  --out-md "$stem.md" \
  --out-json "$stem.json"
echo "compare_exit=$?"

echo "env end: load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"
echo "GEMMA4_26B_A4B_COMPARE_DONE"
