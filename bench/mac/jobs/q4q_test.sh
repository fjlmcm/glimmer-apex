#!/bin/bash
# Builds the qwen4 kernel test binaries without the GPU lock, then runs one test (or a filter)
# of qwen4_quant_test / qwen4_ops_test under the lock.
# Usage: q4q_test.sh <quant|ops> <filter> [ENV=VAL ...]
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
suite=qwen4_${1}_test
filter=$2
shift 2
cargo test -p loopy-metal --release --test $suite --no-run 2>&1 | grep -E "^error" -A8
source bench/mac/gpu_lock.sh
gpu_lock_acquire
export LOOPY_QWEN4_GGUF=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
env "$@" cargo test -p loopy-metal --release --test $suite -- --test-threads=1 --nocapture $filter 2>&1 \
  | grep -vE "^\s*(Compiling|Finished|Running)|^$"
