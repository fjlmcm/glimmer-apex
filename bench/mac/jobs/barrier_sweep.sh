#!/bin/bash
# FUSE track job: builds without the GPU lock, then runs steps under one lock acquisition.
# Usage: barrier_sweep.sh <out-name> [step ...], where a step is
#   sweep                  the barrier_sweep test (configs from LOOPY_SW_CFGS, see the test)
#   ops:<test>[@E=V,...]   one test of loopy-metal qwen4_ops_test (real tensors)
#   quant:<test>[@E=V,...] one test of loopy-metal qwen4_quant_test (real tensors)
#   opsbench[@E=V,...]     bench_qwen4_ops_real_shapes (ignored by default)
# With no step it runs sweep. Output: bench/results/mac_dec/<out-name>.txt
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
mkdir -p bench/results/mac_dec
out=bench/results/mac_dec/$1.txt
shift
steps=("$@")
[[ ${#steps[@]} -eq 0 ]] && steps=(sweep)
echo "build $(date)" > $out
cargo test --release -p loopy-engine --test qwen4_metal_tests --no-run 2>&1 | grep -E "^error" -A8 >> $out
cargo test --release -p loopy-metal --test qwen4_ops_test --test qwen4_quant_test --no-run 2>&1 | grep -E "^error" -A8 >> $out
source bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "locked $(date)" >> $out
export LOOPY_QWEN4_GGUF=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
for step in "${steps[@]}"; do
  name=${step%%@*}
  envs=""
  [[ $step == *@* ]] && envs=${step#*@} && envs=${envs//,/ }
  echo "== $step $(date)" >> $out
  case $name in
    sweep)
      env $envs cargo test --release -p loopy-engine --test qwen4_metal_tests -- --test-threads=1 --nocapture --exact barrier_sweep 2>&1 \
        | grep -E "^(SW|test |thread|error)" >> $out ;;
    ops:*)
      env $envs cargo test --release -p loopy-metal --test qwen4_ops_test -- --test-threads=1 --nocapture --exact ${name#ops:} 2>&1 \
        | grep -E "^(test |thread|error)|panicked|result" >> $out ;;
    quant:*)
      env $envs cargo test --release -p loopy-metal --test qwen4_quant_test -- --test-threads=1 --nocapture --exact ${name#quant:} 2>&1 \
        | grep -E "^(test |thread|error)|panicked|result|BENCH" >> $out ;;
    opsbench)
      env $envs cargo test --release -p loopy-metal --test qwen4_ops_test -- --ignored --nocapture --exact bench_qwen4_ops_real_shapes 2>&1 \
        | grep -E "^(BENCH|test |thread|error)" >> $out ;;
  esac
done
echo "done $(date)" >> $out
