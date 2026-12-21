#!/bin/bash
source $HOME/.cargo/env
cd $HOME/loopy
source bench/mac/gpu_lock.sh
gpu_lock_acquire
echo LOCKED $(date)
export LOOPY_QWEN4_GGUF=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
cargo test -p loopy-metal --release --test qwen4_quant_test -- --test-threads=1 2>&1 | grep -E "^test |result|panicked"
cargo test -p loopy-metal --release --test qwen4_ops_test -- --test-threads=1 2>&1 | grep -E "^test |result|panicked"
echo DONE $(date)
