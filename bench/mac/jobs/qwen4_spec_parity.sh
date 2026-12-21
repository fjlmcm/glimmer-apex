#!/bin/bash
# Prompt-suite runs of the Metal Qwen4 engine in several spec modes, then a token diff of every
# mode against --spec off and against the llama.cpp baseline. Takes the GPU lock itself.
# Usage: qwen4_spec_parity.sh <out-name> "<mode> [<mode> ...]"   (mode: off, mtp1, mtp2, auto, suffix)
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
source bench/mac/gpu_lock.sh
gpu_lock_acquire
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
out=bench/results/mac_eng/${1:-spec}
modes=${2:-"off mtp1 auto"}
mkdir -p $out
echo "start $(date)"
for m in $modes; do
  case $m in
    off) args="--spec off" ;;
    auto) args="--spec auto" ;;
    suffix) args="--spec suffix" ;;
    mtp*) args="--spec mtp --draft-len ${m#mtp}" ;;
  esac
  LOOPY_VERBOSE=1 ./target/release/loopy bench -m $M --skip-synthetic $args --json > $out/$m.json 2> $out/$m.err
  echo "$m exit $?"
done
python3 - "$out" $modes <<'PY'
import json, sys
out, modes = sys.argv[1], sys.argv[2:]
base = json.load(open("bench/results/mac/llama_qwen4_mac_baseline.json"))["reference_prompts"]
f64 = json.load(open("bench/results/mac/qwen4_iq2xs_f64_reference.json"))["prompts"]
runs = {}
for m in modes:
    try:
        runs[m] = {p["id"]: p for p in json.load(open(f"{out}/{m}.json"))["prompts"]}
    except Exception as e:
        print(m, "failed", e)
def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))
ref = runs.get("off")
for m, r in runs.items():
    for pid, p in r.items():
        d_off = first_diff(p["token_ids"], ref[pid]["token_ids"]) if ref else "-"
        d_ll = first_diff(p["token_ids"], base[pid]["greedy_128_token_ids"])
        d_ref = first_diff(p["token_ids"], f64[pid]["token_ids"])
        print(f"{m:7} {pid:14} prefill {p['prefill_tok_s']:7.1f} decode {p['decode_tok_s']:6.2f} "
              f"accept_len {p['mean_accept_len']:.2f} rate {p['spec_accept_rate']:.2f} "
              f"vs_off {'SAME' if d_off is None else d_off} vs_llama {'SAME' if d_ll is None else d_ll} vs_f64 {'SAME' if d_ref is None else d_ref} n={len(p['token_ids'])}")
PY
echo "done $(date)"
