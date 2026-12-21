#!/bin/bash
# Batch decode step A/B (batch_step_bench in crates/loopy-engine/tests/qwen4_metal_tests.rs):
# control A, candidate B, A, B, ... one process each. Builds without the GPU lock, then takes it.
# Usage: batch_ab.sh <out-name> "<env A>" "<env B>" [reps] [slots, default 8,16]
# Output: bench/results/mac_batch/<out-name>.txt (BS lines; tokens hash must match across A and B
# when the change keeps the bits).
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
mkdir -p bench/results/mac_batch
out=bench/results/mac_batch/$1.txt
A=$2
B=$3
reps=${4:-3}
export LOOPY_BS_SLOTS=${5:-8,16}
echo "build $(date)" > $out
# Run the built test binary directly, so a later sync cannot trigger a rebuild between runs.
bin=$(cargo test --release -p loopy-engine --test qwen4_metal_tests --no-run 2>&1 | tee -a $out.build | grep -oE "\(target/[^)]*qwen4_metal_tests-[0-9a-f]+\)" | tail -1 | tr -d "()")
grep -E "^error" -A8 $out.build >> $out; rm -f $out.build
cp $bin target/release/batch_ab_bin_$$
bin=target/release/batch_ab_bin_$$
source bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "locked $(date) A=[$A] B=[$B]" >> $out
export LOOPY_QWEN4_GGUF=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
run() {
  (cd crates/loopy-engine && env $2 ../../$bin --test-threads=1 --nocapture --exact batch_step_bench 2>&1) \
    | grep -vE "^\s*(Compiling|Finished|Running)|^running|^$|^test result|^\[loopy\]" | sed "s/^/$1 /" >> $out
}
run A0 "$A"
for i in $(seq 1 $reps); do
  run B$i "$B"
  run A$i "$A"
done
python3 - "$out" <<'PY'
import re, sys, statistics
rows = {}
for line in open(sys.argv[1]):
    m = re.match(r"([AB])(\d+) .*BS b=\s*(\d+): prefill (\d+) ms, step gpu ([\d.]+) ms, wall ([\d.]+) ms, ([\d.]+) tok/s.*hash (\w+)", line)
    if m and m.group(2) != "0":
        rows.setdefault((m.group(3), m.group(1)), []).append((float(m.group(5)), float(m.group(6)), m.group(8), int(m.group(4))))
for b in sorted({k[0] for k in rows}, key=int):
    out = []
    for side in "AB":
        v = rows.get((b, side), [])
        if v:
            out.append(f"{side}: gpu {statistics.median(x[0] for x in v):.2f} wall {statistics.median(x[1] for x in v):.2f} ms "
                       f"({int(b) * 1000 / statistics.median(x[1] for x in v):.1f} tok/s) prefill {statistics.median(x[3] for x in v)} ms "
                       f"gpu runs {[x[0] for x in v]} hashes {sorted(set(x[2] for x in v))}")
    print(f"b={b} " + " | ".join(out))
PY
rm -f $bin
echo "done $(date)" >> $out
