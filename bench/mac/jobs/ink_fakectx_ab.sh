#!/bin/bash
# Interleaved timing A/B of Inkling 2 plain decode at a faked context length (timing only: the
# tokens are wrong, see LOOPY_INKLING2_TIMING_FAKE_CTX). Run from a repo dir.
# Usage: ink_fakectx_ab.sh <ctx> "envA|envB|..." [reps]     (an empty env is the baseline)
source $HOME/.cargo/env
D=$(pwd)
ctx=$1; IFS='|' read -ra envs <<< "$2"; reps=${3:-2}
M=$HOME/.cache/loopy/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
out=$(mktemp -d /tmp/inkfake.XXXX)
python3 - "$D/bench/prompts_inkling2.json" "$out/p.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); d["prompts"] = d["prompts"][:1]; json.dump(d, open(sys.argv[2], "w"))
PY
source $D/bench/mac/gpu_lock.sh
gpu_lock_acquire
for r in $(seq 1 $reps); do
  for i in "${!envs[@]}"; do
    e="${envs[$i]}"
    env $e LOOPY_INKLING2_TIMING_FAKE_CTX=$ctx ./target/release/loopy bench -m $M --prompts-json $out/p.json --skip-synthetic --spec off --json > $out/r.json 2>$out/r.err \
      && python3 -c "
import json,sys
p=json.load(open('$out/r.json'))['prompts'][0]
print(f'ctx=$ctx [{sys.argv[1]:40}] {p[\"decode_tok_s\"]:7.2f} tok/s  {1000/p[\"decode_tok_s\"]:7.2f} ms/tok')" "$e" || { echo "FAILED [$e]"; tail -3 $out/r.err; }
  done
done
