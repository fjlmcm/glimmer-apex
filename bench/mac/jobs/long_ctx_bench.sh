#!/usr/bin/env bash
# Decode speed at long context on the Mac mini: Inkling 2 Mini plain and with DSpark, Qwen4 IQ2_XS
# plain and with MTP, on prompts of about 12K, 24K and 55K tokens built by long_ctx_prompts.py.
# QWEN_KV_CAP sets the Qwen4 context size (default 28672). On the 16 GB VM 59392 fits with MTP
# and 75776 fits plain decode; 88064 runs out of GPU memory. Past that, LOOPY_QWEN4_KV_OFFLOAD
# (or --kv-offload) keeps the K/V rows out of GPU memory: see qwen4_offload_check.sh.
# LONG_CTX_MODELS picks the models (default "inkling2 qwen4").
# Usage: long_ctx_bench.sh [out_dir] [targets...]
set -uo pipefail
source "$HOME/.cargo/env"
cd "$HOME/${LOOPY_REMOTE_REPO:-loopy}"
source bench/mac/gpu_lock.sh
gpu_lock_acquire

MD="$HOME/.cache/loopy/models"
INK="$MD/Inkling-2-Mini-UD-IQ3_XXS.gguf"
ASSIST="$MD/dspark-Inkling-2-Mini-Q8_0.gguf"
QWEN="$MD/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"
out="${1:-bench/results/mac/long_ctx}"
shift || true
mkdir -p "$out"
python3 bench/mac/jobs/long_ctx_prompts.py "$out" "$@"

echo "start $(date)  swap=$(sysctl -n vm.swapusage)"
run() { # name model spec extra...
  local name=$1 model=$2 spec=$3; shift 3
  local t0=$(date +%s)
  /usr/bin/time -l ./target/release/loopy bench -m "$model" "$@" --skip-synthetic --spec "$spec" --json \
    > "$out/$name.json" 2> "$out/$name.err"
  echo "$name exit=$? $(( $(date +%s) - t0 ))s maxrss=$(grep 'maximum resident' "$out/$name.err" | awk '{print $1}') swap=$(sysctl -n vm.swapusage | awk '{print $6}')"
  python3 - "$out/$name.json" <<'PY'
import json, sys
try:
    for p in json.load(open(sys.argv[1]))["prompts"]:
        print(f"  {p['id']:8} prompt={p.get('prompt_tokens')} prefill_ms={p.get('prefill_ms', 0):.0f} "
              f"gen={p.get('generated_tokens', len(p.get('token_ids', [])))} decode={p['decode_tok_s']:.2f} tok/s")
except Exception as e:
    print("  parse failed:", e)
PY
}
models="${LONG_CTX_MODELS:-inkling2 qwen4}"
if [[ " $models " == *" inkling2 "* ]]; then
  run inkling2_off   "$INK"  off --prompts-json "$out/long_ctx_inkling2.json"
  run inkling2_dspark "$INK" mtp --assistant "$ASSIST" --prompts-json "$out/long_ctx_inkling2.json"
fi
if [[ " $models " == *" qwen4 "* ]]; then
  LOOPY_QWEN4_KV_CAP=${QWEN_KV_CAP:-28672} LOOPY_BENCH_WARM=1 run qwen4_off "$QWEN" off --prompts-json "$out/long_ctx_qwen4.json"
  LOOPY_QWEN4_KV_CAP=${QWEN_KV_CAP:-28672} LOOPY_BENCH_WARM=1 run qwen4_mtp "$QWEN" mtp --prompts-json "$out/long_ctx_qwen4.json"
fi
echo "end $(date)  swap=$(sysctl -n vm.swapusage)"
echo LONG_CTX_DONE
