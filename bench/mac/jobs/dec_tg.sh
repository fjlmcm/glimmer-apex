#!/bin/bash
# Synthetic tg128 of the Metal Qwen4 engine, alternating a control env and a candidate env, one
# process per run. Usage: dec_tg.sh <out-name> "<control env>" "<candidate env>" [runs]
# Output: bench/results/mac_dec/<out-name>.txt. Takes the GPU lock itself.
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
source bench/mac/gpu_lock.sh
gpu_lock_acquire
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
out=bench/results/mac_dec/$1.txt
echo "start $(date)" > $out
tg() {
  env $1 LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m $M --skip-prompts --spec off --json 2>/dev/null \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["synthetic"]["tg128"]["tok_per_sec"])'
}
for i in $(seq 1 ${4:-5}); do
  echo "control $(tg "$2")" >> $out
  echo "candidate $(tg "$3")" >> $out
done
echo "done $(date)" >> $out
