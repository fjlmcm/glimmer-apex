#!/bin/bash
# Batch runs of the Metal Qwen4 engine, then a token diff of every slot against the single-stream
# --spec off run of the same prompt (bench/results/mac_eng/<ref>/off.json from qwen4_spec_parity.sh).
# Usage: qwen4_batch_parity.sh <out-name> <ref-name> "<batch sizes, comma separated>". Takes the GPU lock.
source $HOME/.cargo/env
cd $HOME/${LOOPY_REMOTE_REPO:-loopy}
source bench/mac/gpu_lock.sh
gpu_lock_acquire
M=$HOME/.cache/loopy/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf
out=bench/results/mac_eng/${1:-batch}
ref=bench/results/mac_eng/${2:-spec_v2}/off.json
mkdir -p $out
echo "start $(date)"
LOOPY_VERBOSE=1 ./target/release/loopy bench -m $M --skip-synthetic --skip-prompts --spec off --batch ${3:-8,16} --json > $out/batch.json 2> $out/batch.err
echo "batch exit $?"
python3 - "$out/batch.json" "$ref" <<'PY'
import json, sys
b = json.load(open(sys.argv[1]))
ref = {p["id"]: p["token_ids"] for p in json.load(open(sys.argv[2]))["prompts"]}
for name, r in b["batches"].items():
    same = 0
    for s in r["streams"]:
        t = ref[s["prompt_id"]]
        d = next((i for i, (x, y) in enumerate(zip(s["token_ids"], t)) if x != y), None)
        if d is None and len(s["token_ids"]) != len(t):
            d = min(len(s["token_ids"]), len(t))
        same += d is None
        if d is not None:
            print(f"  {name} slot {s['slot']} {s['prompt_id']} first diff {d}")
    print(f"{name}: agg decode {r['aggregate_decode_tok_s']:.1f} tok/s, e2e gen {r['aggregate_e2e_gen_tok_s']:.1f}, "
          f"total {r['aggregate_total_tok_s']:.1f}, prefill {r['prefill_ms']:.0f} ms, decode {r['decode_ms']:.0f} ms, "
          f"ttft {r['mean_ttft_ms']:.0f} ms, rss {r['peak_rss_bytes']/2**30:.2f} GiB, slots matching single-stream {same}/{len(r['streams'])}")
PY
echo "done $(date)"
