#!/usr/bin/env bash
# Full f64 CPU reference for Qwen4 IQ2_XS on the Mac box (no GPU). Run detached from ~/loopy:
#   nohup bash bench/mac/qwen4_f64_reference.sh > ~/logs/qwen4_f64_reference.log 2>&1 &
# Writes bench/results/mac/qwen4_iq2xs_f64_reference.json after every prompt.
set -uo pipefail
cd "$HOME/loopy"
MODEL="$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"
echo "start $(date -u +%FT%TZ) load $(sysctl -n vm.loadavg)"
nice -n 5 /usr/bin/time -l target/release/loopy reference -m "$MODEL" --prompts-json bench/prompts_qwen4.json \
    --device cpu --accum f64 --max-tokens 128 --threads "${THREADS:-10}" \
    --out bench/results/mac/qwen4_iq2xs_f64_reference.json
echo "REF_EXIT $? $(date -u +%FT%TZ)"
