#!/bin/bash
# Full loopy vs llama.cpp comparison on the box: loopy runs live, llama.cpp comes from the stored
# baseline JSONs in bench/results/mac, Ref Parity from the f64 reference. Run detached (nohup);
# takes the GPU lock itself. Usage: qwen4_compare.sh [rounds] [out-stem]
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
source bench/mac/gpu_lock.sh
gpu_lock_acquire
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
R=bench/results/mac
stem=${2:-$R/comparison_qwen4_mac}
echo "start $(date)"
# One untimed run first, so the model pages are resident after the build. LOOPY_BENCH_WARM=1
# makes every timed prefill and prompt run once untimed first (see bench_warm_pass in bench.rs).
export LOOPY_BENCH_WARM=1
LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m $M --skip-prompts --spec off --json > /dev/null 2>&1
python3 bench/compare.py --model $M --prompts-json bench/prompts_qwen4.json \
  --loopy-bin ./target/release/loopy --skip-build --rounds ${1:-5} --specs off,mtp,auto \
  --llama-stored-json $R/llama_qwen4_mac_baseline.json \
  --llama-stored-batch 8=$R/llama_qwen4_mac_baseline_batch8_ctx4096.json 16=$R/llama_qwen4_mac_baseline_batch16_ctx4096.json \
  --batch-sizes 8,16 --batch-parity-ref single --precision-reference $R/qwen4_iq2xs_f64_reference.json \
  --out-md $stem.md --out-json $stem.json
echo "compare exit $?"
echo "done $(date)"
