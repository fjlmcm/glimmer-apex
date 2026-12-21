#!/bin/bash
# Qwen4 K/V offload check on the box: the offloaded engine must emit the tokens of the in-GPU
# engine. Runs the 4-prompt suite and long prompts with LOOPY_QWEN4_KV_OFFLOAD on and off,
# plain and with MTP, and prints decode tok/s for both. Run from a repo dir.
# Usage: qwen4_offload_check.sh [targets...]   (long-prompt token targets, default 12000 24000)
# Env: OUT_DIR keeps the bench JSON there, KV_OFFLOAD_DIR is the store (default /tmp, `mem` for
# anonymous memory), QWEN_KV_CAP the context size. PROMPTS_FROM reuses the long prompts of an
# earlier OUT_DIR: they are built from this repo's text, so they change when the repo does.
source $HOME/.cargo/env
D=$(pwd)
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
out=${OUT_DIR:-$(mktemp -d /tmp/q4off.XXXX)}
mkdir -p $out
store=${KV_OFFLOAD_DIR:-/tmp}
cap=${QWEN_KV_CAP:-28672}
[ $# -eq 0 ] && set -- 12000 24000
if [ -n "${PROMPTS_FROM:-}" ]; then cp $PROMPTS_FROM/long_ctx_qwen4.json $out/; else python3 bench/mac/jobs/long_ctx_prompts.py $out "$@" > /dev/null; fi
source $D/bench/mac/gpu_lock.sh
gpu_lock_acquire
for suite in "short bench/prompts_qwen4.json" "long $out/long_ctx_qwen4.json"; do set -- $suite
  for spec in off mtp; do
    LOOPY_QWEN4_KV_CAP=$cap LOOPY_BENCH_WARM=1 ./target/release/loopy bench -m $M --prompts-json $2 --skip-synthetic --spec $spec --json > $out/$1.$spec.gpu.json 2> $out/$1.$spec.gpu.err
    LOOPY_QWEN4_KV_CAP=$cap LOOPY_BENCH_WARM=1 LOOPY_KV_OFFLOAD_STATS=1 LOOPY_QWEN4_KV_OFFLOAD=$store ./target/release/loopy bench -m $M --prompts-json $2 --skip-synthetic --spec $spec --json > $out/$1.$spec.off.json 2> $out/$1.$spec.off.err
    python3 - $out/$1.$spec <<'PY'
import json, sys
b = sys.argv[1]
try:
    g = {p["id"]: p for p in json.load(open(b + ".gpu.json"))["prompts"]}
    o = {p["id"]: p for p in json.load(open(b + ".off.json"))["prompts"]}
except Exception as e:
    print(b, "FAILED", e)
    for f in (".gpu.err", ".off.err"):
        print(open(b + f).read()[-600:])
    sys.exit(0)
for pid, gp in g.items():
    a, c = gp["token_ids"], o[pid]["token_ids"]
    n = next((i for i, (x, y) in enumerate(zip(a, c)) if x != y), min(len(a), len(c)))
    st = "MATCH" if a == c else f"DIFF@{n}"
    print(f"{b.split('/')[-1]:10} {pid:14} prompt={gp.get('prompt_tokens')} gpu={gp['decode_tok_s']:6.2f} offload={o[pid]['decode_tok_s']:6.2f} tok/s  pp gpu={gp.get('prefill_ms',0)/1000:.1f}s off={o[pid].get('prefill_ms',0)/1000:.1f}s  {st}")
PY
    grep 'kv offload' $out/$1.$spec.off.err
  done
done
echo OFFLOAD_CHECK_DONE
