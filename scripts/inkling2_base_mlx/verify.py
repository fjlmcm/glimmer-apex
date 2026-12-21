"""Load a finished build with mlx-lm, time it, and save what scoring needs.

usage: verify.py WORK OUT [N_EVAL]

Writes OUT/verify.json (load time, speeds, memory) and WORK/build_hidden.npy,
the build's final hidden states at the scored eval positions. `score.py` turns
those into KL divergence in a second process, because the original head and a
loaded build do not fit in memory together.
"""

import json
import os
import subprocess
import sys
import threading
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

import data

N_CTX = 4096
FIRST = N_CTX // 2
PAGE = 16384
# The GPU of the 16 GB box stalls near 14.0 GiB of wired memory. Stop before that.
WIRED_ABORT_GIB = float(os.environ.get("INK_WIRED_ABORT_GIB", "13.6"))


class WiredWatch(threading.Thread):
    """Samples the machine's wired memory, which is what the GPU limit counts."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0.0
        self.stop = False

    @staticmethod
    def wired_gib() -> float:
        for line in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
            if "wired down" in line:
                return int(line.split(":")[1].strip().rstrip(".")) * PAGE / 2**30
        return 0.0

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, self.wired_gib())
            if self.peak > WIRED_ABORT_GIB:
                print(f"ABORT wired memory {self.peak:.2f} GiB over {WIRED_ABORT_GIB}", flush=True)
                os._exit(3)
            time.sleep(0.2)


work, out = sys.argv[1], sys.argv[2]
n_eval = int(sys.argv[3]) if len(sys.argv) > 3 else 4
res = {"wired_idle_gib": round(WiredWatch.wired_gib(), 2)}
watch = WiredWatch()
watch.start()
mx.set_cache_limit(256 << 20)

t = time.time()
model, tok = load(out)
res["load_s"] = round(time.time() - t, 1)
res["weights_gb"] = round(mx.get_active_memory() / 1e9, 3)
time.sleep(2)
res["wired_loaded_gib"] = round(WiredWatch.wired_gib(), 2)
print("loaded", res, flush=True)

# Raw completions. The base model has no chat template.
#
# mlx-lm evaluates a whole prefill step as one graph, and on this model that
# costs about 2.3 MB of transient memory per prompt token. Its default step of
# 2048 tokens does not fit beside the weights on a 16 GB machine, so the step
# is set here. The larger step runs last because it comes closest to the limit.
greedy = make_sampler(temp=0.0)
ids = data.tokens(work, "eval")
res["generate"] = {}


def timed(name: str, prompt: list[int], step: int) -> None:
    watch.peak = 0.0
    for rep in range(2):  # the first run of each shape compiles kernels
        text, last = "", None
        for last in stream_generate(model, tok, prompt, max_tokens=128, sampler=greedy, prefill_step_size=step):
            text += last.text
    res["generate"][name] = {
        "prompt_tokens": last.prompt_tokens,
        "prefill_step": step,
        "prompt_tps": round(last.prompt_tps, 1),
        "generation_tps": round(last.generation_tps, 2),
        "mlx_peak_gb": round(last.peak_memory, 2),
        "wired_peak_gib": round(watch.peak, 2),
    }
    if name == "short":
        res["short_text"] = text
    print(name, res["generate"][name], flush=True)
    mx.clear_cache()
    json.dump(res, open(os.path.join(out, "verify.json"), "w"), indent=2)


timed("short", tok.encode("The capital of France is"), 256)
timed("pp512_step256", ids[5000:5512].tolist(), 256)
timed("pp2048_step256", ids[9000:11048].tolist(), 256)

# Hidden states at the scored positions, fed 256 tokens at a time.
chunks = data.eval_chunks(work, n_eval, N_CTX)
lm = model.model.language_model
hidden = []
watch.peak = 0.0
t = time.time()
for chunk in chunks:
    cache = model.make_cache()
    parts = []
    for a in range(0, N_CTX, 256):
        h = lm(mx.array(chunk[None, a : a + 256]), cache=cache)
        mx.eval(h)
        parts.append(np.array(h[0].astype(mx.float32)))
    hidden.append(np.concatenate(parts)[FIRST:-1])
    del cache
    mx.clear_cache()
res["eval_s"] = round(time.time() - t, 1)
np.save(os.path.join(work, "build_hidden.npy"), np.stack(hidden))
res["wired_peak_eval_gib"] = round(watch.peak, 2)
res["disk_gb"] = round(sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e9, 3)
json.dump(res, open(os.path.join(out, "verify.json"), "w"), indent=2)
print("VERIFY", json.dumps(res), flush=True)

if os.environ.get("INK_STEP512") == "1":
    timed("pp2048_step512", ids[9000:11048].tolist(), 512)
watch.stop = True
print("VERIFY DONE", flush=True)
