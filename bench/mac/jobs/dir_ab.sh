#!/bin/bash
# Control-candidate A/B between two builds in two directories on the box (for example the
# pre-merge head against a merge). Alternates C X C X ... one process per run, after building
# both trees without the GPU lock. Usage: dir_ab.sh <out-name> <control dir> <candidate dir> [steps]
#   steps (comma separated, default db,tg,pp,bs):
#     db  decode_bench, modes off,mtp1,auto, 5 timed reps per process, 3 C and 2 X processes
#     tg  synthetic tg128 (LOOPY_BENCH_WARM=1), 6 C and 5 X processes
#     pp  synthetic pp128,pp512,pp2048 (LOOPY_BENCH_WARM=1), 4 C and 3 X processes
#     bs  batch_step_bench at batch 8 and 16, 3 C and 2 X processes
# Output: $HOME/logs/<out-name>/ (one file per run) and a summary on stdout.
source $HOME/.cargo/env
out=$HOME/logs/$1
C=$2
X=$3
steps=${4:-db,tg,pp,bs}
mkdir -p $out
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
export LOOPY_QWEN4_GGUF=$M
for d in $C $X; do
  (cd $d && cargo build --release -p loopy-cli 2>&1 | grep -E "^error" -A8
   bin=$(cargo test --release -p loopy-engine --test qwen4_metal_tests --no-run 2>&1 | grep -oE "\(target/[^)]*qwen4_metal_tests-[0-9a-f]+\)" | tail -1 | tr -d "()")
   cp $bin target/release/dir_ab_tests)
done
source $X/bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "locked $(date)"
db() { (cd $1/crates/loopy-engine && LOOPY_DB_MODES=off,mtp1,auto ../../target/release/dir_ab_tests --test-threads=1 --nocapture --exact decode_bench 2>&1 | grep -E "^(DB |DBWIN|DBDRAFT|MISMATCH|test )"); }
bs() { (cd $1/crates/loopy-engine && ../../target/release/dir_ab_tests --test-threads=1 --nocapture --exact batch_step_bench 2>&1 | grep -E "BS b="); }
tg() { (cd $1 && LOOPY_BENCH_WARM=1 LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m $M --skip-prompts --spec off --json 2>/dev/null); }
pp() { (cd $1 && LOOPY_BENCH_WARM=1 LOOPY_BENCH_ONLY=pp128,pp512,pp2048 ./target/release/loopy bench -m $M --skip-prompts --spec off --json 2>/dev/null); }
for s in ${steps//,/ }; do
  case $s in db) n=2 ;; tg) n=5 ;; pp) n=3 ;; bs) n=2 ;; esac
  echo "== $s $(date)"
  $s $C > $out/${s}_C0.txt
  for i in $(seq 1 $n); do
    $s $X > $out/${s}_X$i.txt
    $s $C > $out/${s}_C$i.txt
  done
done
rm -f $C/target/release/dir_ab_tests $X/target/release/dir_ab_tests
python3 - $out <<'PY'
import glob, json, re, statistics, sys, os
out = sys.argv[1]
def med(v): return statistics.median(v) if v else float("nan")
def files(s, side): return sorted(glob.glob(f"{out}/{s}_{side}[0-9]*.txt"))
# decode_bench: per (prompt, mode) median of the per-process medians
for side in "CX":
    cells, win, acc = {}, {}, {}
    for f in files("db", side):
        for line in open(f):
            m = re.match(r"DB (\S+)\s+(\S+)\s+median\s+([\d.]+) tok/s .*accept_len ([\d.]+)", line)
            if m:
                cells.setdefault((m[1], m[2]), []).append(float(m[3])); acc[(m[1], m[2])] = float(m[4])
            m = re.match(r"DBWIN n=(\d): wall ([\d.]+) ms, gpu ([\d.]+)", line)
            if m: win.setdefault(m[1], []).append(float(m[3]))
            m = re.match(r"DBDRAFT k=1: wall ([\d.]+)", line)
            if m: win.setdefault("draft", []).append(float(m[1]))
    for k, v in sorted(cells.items()):
        print(f"db {side} {k[0]:14} {k[1]:5} {med(v):7.2f} {[round(x, 2) for x in v]} acc {acc[k]:.2f}")
    for k, v in sorted(win.items()):
        print(f"db {side} window {k:5} gpu/wall ms {med(v):6.2f} {v}")
for s, cases in (("tg", ["tg128"]), ("pp", ["pp128", "pp512", "pp2048"])):
    for side in "CX":
        for case in cases:
            v = []
            for f in files(s, side):
                try: v.append(json.load(open(f))["synthetic"][case]["tok_per_sec"])
                except Exception: pass
            print(f"{s} {side} {case:7} {med(v):7.1f} {[round(x, 1) for x in v]}")
for side in "CX":
    rows = {}
    for f in files("bs", side):
        for line in open(f):
            m = re.search(r"BS b=\s*(\d+): .*step gpu ([\d.]+) ms, wall ([\d.]+) ms, ([\d.]+) tok/s.*hash (\w+)", line)
            if m: rows.setdefault(m[1], []).append((float(m[4]), m[5]))
    for b, v in sorted(rows.items(), key=lambda x: int(x[0])):
        print(f"bs {side} b={b:3} {med([x[0] for x in v]):7.1f} tok/s {[x[0] for x in v]} hashes {sorted(set(x[1] for x in v))}")
PY
echo "done $(date)"
