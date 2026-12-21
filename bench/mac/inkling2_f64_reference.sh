#!/usr/bin/env bash
# Full f64 CPU reference for Inkling 2 Mini UD-IQ3_XXS on the Mac box (no GPU), 128 tokens on
# every prompt, scored against stored loopy and llama.cpp token streams. Run detached from ~/loopy:
#   nohup bash bench/mac/inkling2_f64_reference.sh > ~/logs/inkling2_f64_reference.log 2>&1 &
set -uo pipefail
cd "$HOME/loopy"
MODEL="$HOME/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf"
R=bench/results/mac
BIN="${REF_BIN:-target/release/loopy}"
echo "start $(date -u +%FT%TZ) load $(sysctl -n vm.loadavg)"
nice -n 5 /usr/bin/time -l "$BIN" reference -m "$MODEL" --prompts-json bench/prompts_inkling2.json \
    --device cpu --accum f64 --max-tokens 128 --threads "${THREADS:-10}" \
    --compare "loopy_off=$R/inkling2_tokens_loopy_off.json" \
    --compare "loopy_dspark=$R/inkling2_tokens_loopy_dspark.json" \
    --compare "llama_none=$R/inkling2_tokens_llama_none.json" \
    ${TEACHER_FORCE:+--teacher-force} \
    --out "${OUT:-$R/inkling2_f64_reference.json}"
echo "REF_EXIT $? $(date -u +%FT%TZ)"
