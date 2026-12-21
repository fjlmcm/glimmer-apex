#!/bin/bash
# Knock-out timing: tg128 with one kernel class left out of every decode token.
# Usage (under the GPU lock): bash bench/mac/jobs/qwen4_skip_profile.sh [classes...]
classes=${@:-none hc proj gdn out attn router moe lm}
for c in $classes; do
  s=$c; [[ $c == none ]] && s=
  line=$(LOOPY_QWEN4_SKIP=$s LOOPY_VERBOSE=1 LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m $QWEN4_MAC_MODEL --skip-prompts --spec off --json 2>&1 >/tmp/q4skip.json | grep 'ms/token' | tail -1)
  tps=$(python3 -c "import json; print(round(json.load(open('/tmp/q4skip.json'))['synthetic']['tg128']['tok_per_sec'],2))")
  echo "skip=$c tg128=$tps ${line#*seq_len}"
done
