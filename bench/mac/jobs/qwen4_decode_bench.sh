#!/bin/bash
# Single-process decode bench (decode_bench in crates/loopy-engine/tests/qwen4_metal_tests.rs).
# Builds without the lock, then takes the GPU lock.
# Usage: qwen4_decode_bench.sh <out-name> [VAR=value ...]
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
cargo test --release -p loopy-engine --test qwen4_metal_tests --no-run 2>&1 | grep -E "^error" -A8
source bench/mac/gpu_lock.sh
gpu_lock_acquire
export LOOPY_QWEN4_GGUF=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
mkdir -p bench/results/mac_dec
name=$1
shift
env "$@" cargo test --release -p loopy-engine --test qwen4_metal_tests -- --test-threads=1 --nocapture --exact decode_bench 2>&1 \
  | grep -E "^(DB|MISMATCH|test |thread|assert)" > bench/results/mac_dec/$name.txt
echo "done $(date)" >> bench/results/mac_dec/$name.txt
