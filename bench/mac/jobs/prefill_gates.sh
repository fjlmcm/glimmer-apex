#!/bin/bash
# Accuracy gates for a prefill change: release build and test binaries (no lock), then the spec
# parity suite (off, mtp1, auto), batch parity against that run's off.json, and both kernel suites.
# Each step takes the GPU lock itself. Run detached.
# Usage: prefill_gates.sh <out-name> [ENV=VAL ...]   (env applies to the engine runs)
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
name=$1
shift
echo "build $(date)"
cargo build --release -p loopy-cli 2>&1 | grep -E "^error" -A8
cargo test -p loopy-metal --release --test qwen4_quant_test --test qwen4_ops_test --no-run 2>&1 | grep -E "^error" -A8
env "$@" bash bench/mac/jobs/qwen4_spec_parity.sh $name "off mtp1 auto"
env "$@" bash bench/mac/jobs/qwen4_batch_parity.sh ${name}_batch $name 8,16
source bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "kernel suites $(date)"
export LOOPY_QWEN4_GGUF=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
cargo test -p loopy-metal --release --test qwen4_quant_test --test qwen4_ops_test -- --test-threads=1 2>&1 \
  | grep -E "^test |result|panicked"
echo "gates done $(date)"
