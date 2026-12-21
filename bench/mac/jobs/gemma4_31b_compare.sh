#!/usr/bin/env bash
# loopy vs llama.cpp on Gemma 4 31B UD-IQ3_XXS on the Mac mini VM: loopy runs live, llama.cpp comes
# from the stored baseline JSON (bench/mac/llama_gemma4_baseline_mac.sh). No batch rows: eight K/V
# caches for a 60-layer model do not fit next to 11 GiB of weights in 16 GB.
set -uo pipefail

source "$HOME/.cargo/env"
cd "$HOME/${LOOPY_REMOTE_REPO:-loopy}"
source bench/mac/gpu_lock.sh
gpu_lock_acquire

M="$HOME/.cache/loopy/models/gemma-4-31B-it-UD-IQ3_XXS.gguf"
A="$HOME/.cache/loopy/models/MTP/mtp-gemma-4-31B-it-Q8_0.gguf"
R="bench/results/mac"
rounds="${1:-5}"
stem="${2:-$R/comparison_gemma4_31b_mac}"
LOOPY_BIN="${LOOPY_BIN:-./target/release/loopy}"

# The weights leave about 2 GB on this box. A 2304-position context and 128-token prefill chunks
# keep peak wired memory near 13.5 GiB with the MTP head loaded. The longest case is pp2048 and
# the longest prompt run is under 1200 positions. llama-server ran with a 4096 context.
export LOOPY_GEMMA4_KV_CAP="${LOOPY_GEMMA4_KV_CAP:-2304}"
export LOOPY_GEMMA4_MAX_BATCH="${LOOPY_GEMMA4_MAX_BATCH:-128}"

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
  --llama-stored-json "$R/llama_gemma4_31b_mac_baseline.json" \
  --skip-batch \
  --out-md "$stem.md" \
  --out-json "$stem.json"
echo "compare_exit=$?"

echo "env end: load=$(sysctl -n vm.loadavg 2>/dev/null || echo ?), swap=$(sysctl -n vm.swapusage 2>/dev/null || echo ?)"
echo "GEMMA4_31B_COMPARE_DONE"
