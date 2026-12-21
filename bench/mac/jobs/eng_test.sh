#!/bin/bash
# Runs one test of crates/loopy-engine/tests/qwen4_metal_tests.rs on the box under the GPU lock.
# Usage: eng_test.sh <test-name> [extra env assignments...]
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
cargo test --release -p loopy-engine --test qwen4_metal_tests --no-run 2>&1 | grep -E "^error" -A8
source bench/mac/gpu_lock.sh
gpu_lock_acquire
export LOOPY_QWEN4_GGUF=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
t=$1; shift
env "$@" cargo test --release -p loopy-engine --test qwen4_metal_tests -- --test-threads=1 --nocapture --exact "$t" 2>&1 | grep -vE "^\s*(Compiling|Finished|Running)"
