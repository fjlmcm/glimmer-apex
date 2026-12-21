#!/bin/bash
# Runs a list of decode-track steps under one GPU lock acquisition, after building everything
# without the lock. Usage: dec_run.sh <out-name> <step> [<step> ...], where a step is one of
#   quant[:ENV=V;...]           loopy-metal qwen4_quant_test + qwen4_ops_test (real tensors)
#   qt:<test>[:ENV=V;...]       one test of loopy-metal qwen4_quant_test (real tensors)
#   eng:<test>[:ENV=V;...]      one test of crates/loopy-engine/tests/qwen4_metal_tests.rs
# Output: bench/results/mac_dec/<out-name>.txt
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
mkdir -p bench/results/mac_dec
out=bench/results/mac_dec/$1.txt
shift
{
  echo "build $(date)"
  cargo test --release -p loopy-engine --test qwen4_metal_tests --no-run 2>&1 | grep -E "^error" -A8
  cargo test --release -p loopy-metal --test qwen4_quant_test --test qwen4_ops_test --no-run 2>&1 | grep -E "^error" -A8
  cargo build --release -p loopy-cli 2>&1 | grep -E "^error" -A8
} > $out
source bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "locked $(date)" >> $out
export LOOPY_QWEN4_GGUF=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
for step in "$@"; do
  IFS=: read -r kind a b <<< "$step"
  if [[ $kind == quant ]]; then envs=${a//;/ }; else envs=${b//;/ }; fi
  echo "== $step $(date)" >> $out
  if [[ $kind == quant ]]; then
    env $envs cargo test -p loopy-metal --release --test qwen4_quant_test --test qwen4_ops_test -- --test-threads=1 2>&1 \
      | grep -E "^test |result|panicked|error|BENCH" >> $out
  elif [[ $kind == qt ]]; then
    env $envs cargo test -p loopy-metal --release --test qwen4_quant_test -- --test-threads=1 --nocapture --exact $a 2>&1 \
      | grep -E "^test |result|panicked|error|BENCH|assert" >> $out
  elif [[ $kind == eng ]]; then
    env $envs cargo test --release -p loopy-engine --test qwen4_metal_tests -- --test-threads=1 --nocapture --exact $a 2>&1 \
      | grep -vE "^\s*(Compiling|Finished|Running)|^running|^$" >> $out
  fi
done
echo "done $(date)" >> $out
