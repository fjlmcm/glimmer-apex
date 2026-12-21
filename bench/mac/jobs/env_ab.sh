#!/bin/bash
# Control-candidate A/B of two environment settings in one build (a knob off against on).
# Alternates C X C X ... one process per run, after building without the GPU lock.
# Usage: env_ab.sh <out-name> "<control VAR=V ...>" "<candidate VAR=V ...>[|<candidate 2>[|<candidate 3>]]" [steps]
#   steps as in dir_ab.sh (db, tg, pp, bs; default db,tg,pp,bs). Run from the repo dir.
#   Several candidates (sides X, Y, Z) share one lock: C X C Y C X C Y C, each run between controls.
source $HOME/.cargo/env
out=$HOME/logs/$1
CE=$2
XE=$3
steps=${4:-db,tg,pp,bs}
D=$(pwd)
mkdir -p $out
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
export LOOPY_QWEN4_GGUF=$M
cargo build --release -p loopy-cli 2>&1 | grep -E "^error" -A8
bin=$(cargo test --release -p loopy-engine --test qwen4_metal_tests --no-run 2>&1 | grep -oE "\(target/[^)]*qwen4_metal_tests-[0-9a-f]+\)" | tail -1 | tr -d "()")
cp $bin target/release/env_ab_tests
echo "control: $CE" > $out/envs.txt
IFS='|' read -r -a XS <<< "$XE"
sides=(X Y Z)
for k in "${!XS[@]}"; do echo "candidate ${sides[$k]}: ${XS[$k]}" >> $out/envs.txt; done
source $D/bench/mac/gpu_lock.sh
gpu_lock_acquire
echo "locked $(date)"
db() { (cd $D/crates/loopy-engine && env $1 LOOPY_DB_MODES=off,mtp1,auto ../../target/release/env_ab_tests --test-threads=1 --nocapture --exact decode_bench 2>&1 | grep -E "^(DB |DBWIN|DBDRAFT|MISMATCH|test )"); }
bs() { (cd $D/crates/loopy-engine && env $1 ../../target/release/env_ab_tests --test-threads=1 --nocapture --exact batch_step_bench 2>&1 | grep -E "BS b="); }
tg() { (cd $D && env $1 LOOPY_BENCH_WARM=1 LOOPY_BENCH_ONLY=tg128 ./target/release/loopy bench -m $M --skip-prompts --spec off --json 2>/dev/null); }
pp() { (cd $D && env $1 LOOPY_BENCH_WARM=1 LOOPY_BENCH_ONLY=pp128,pp512,pp2048 ./target/release/loopy bench -m $M --skip-prompts --spec off --json 2>/dev/null); }
for s in ${steps//,/ }; do
  case $s in db) n=2 ;; tg) n=5 ;; pp) n=3 ;; bs) n=2 ;; esac
  echo "== $s $(date)"
  $s "$CE" > $out/${s}_C0.txt
  c=1
  for i in $(seq 1 $n); do
    for k in "${!XS[@]}"; do
      $s "${XS[$k]}" > $out/${s}_${sides[$k]}$i.txt
      $s "$CE" > $out/${s}_C$c.txt
      c=$((c + 1))
    done
  done
done
rm -f $D/target/release/env_ab_tests
python3 - $out <<'PY'
import glob, json, re, statistics, sys, os
out = sys.argv[1]
def med(v): return statistics.median(v) if v else float("nan")
def files(s, side): return sorted(glob.glob(f"{out}/{s}_{side}[0-9]*.txt"))
# decode_bench: per (prompt, mode) median of the per-process medians
for side in "CXYZ":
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
    if not cells: continue
    for k, v in sorted(cells.items()):
        print(f"db {side} {k[0]:14} {k[1]:5} {med(v):7.2f} {[round(x, 2) for x in v]} acc {acc[k]:.2f}")
    for k, v in sorted(win.items()):
        print(f"db {side} window {k:5} gpu/wall ms {med(v):6.2f} {v}")
for s, cases in (("tg", ["tg128"]), ("pp", ["pp128", "pp512", "pp2048"])):
    for side in "CXYZ":
        if not files(s, side): continue
        for case in cases:
            v = []
            for f in files(s, side):
                try: v.append(json.load(open(f))["synthetic"][case]["tok_per_sec"])
                except Exception: pass
            print(f"{s} {side} {case:7} {med(v):7.1f} {[round(x, 1) for x in v]}")
for side in "CXYZ":
    rows = {}
    for f in files("bs", side):
        for line in open(f):
            m = re.search(r"BS b=\s*(\d+): .*step gpu ([\d.]+) ms, wall ([\d.]+) ms, ([\d.]+) tok/s.*hash (\w+)", line)
            if m: rows.setdefault(m[1], []).append((float(m[4]), m[5]))
    for b, v in sorted(rows.items(), key=lambda x: int(x[0])):
        print(f"bs {side} b={b:3} {med([x[0] for x in v]):7.1f} tok/s {[x[0] for x in v]} hashes {sorted(set(x[1] for x in v))}")
PY
echo "done $(date)"
