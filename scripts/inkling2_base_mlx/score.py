"""KL divergence of a finished build against the original checkpoint.

usage: score.py WORK OUT [N_EVAL]

Needs WORK/ref_hidden_N.npy from the reference sweep and WORK/build_hidden.npy
from verify.py. The reference logits use the original bf16 head, read straight
from the checkpoint. The build's logits use its own quantized head.
"""

import glob
import json
import os
import sys

import mlx.core as mx
import numpy as np

import data
from remote import RemoteSafetensors
from stream import score

N_CTX = 4096
FIRST = N_CTX // 2
CAP, VOCAB = 30.0, 200058

work, out = sys.argv[1], sys.argv[2]
n_eval = int(sys.argv[3]) if len(sys.argv) > 3 else 4
config = json.load(open(os.path.join(out, "config.json")))
text = config["text_config"]
assert text["final_logit_softcapping"] == CAP and text["unpadded_vocab_size"] == VOCAB

remote = RemoteSafetensors()
ref_head = mx.array(remote.fetch(["model.llm.unembed.weight"])["model.llm.unembed.weight"]).view(mx.bfloat16)
head = {}
for f in glob.glob(os.path.join(out, "model*.safetensors")):
    for k, v in mx.load(f).items():
        if k.startswith("lm_head."):
            head[k[len("lm_head.") :]] = v
q = config["quantization"].get("lm_head")


def softcap(x):
    return (mx.tanh(x.astype(mx.float32) / CAP) * CAP)[..., :VOCAB]


def build_logits(h):
    if q is None:
        return softcap(h @ head["weight"].T)
    return softcap(mx.quantized_matmul(h, head["weight"], head["scales"], head["biases"], transpose=True,
                                       group_size=q["group_size"], bits=q["bits"], mode=q["mode"]))


ref = np.load(os.path.join(work, f"ref_hidden_{n_eval}.npy"))
got = np.load(os.path.join(work, "build_hidden.npy"))
assert ref.shape == got.shape, (ref.shape, got.shape)
chunks = data.eval_chunks(work, n_eval, N_CTX)
tot = {"n": 0, "kl": 0.0, "top1": 0, "nll_ref": 0.0, "nll": 0.0}
kls = []
for ci in range(n_eval):
    tgt = mx.array(chunks[ci][FIRST + 1 :])
    for a in range(0, ref.shape[1], 256):
        lr = softcap(mx.array(ref[ci, a : a + 256]).astype(mx.bfloat16) @ ref_head.T)
        lq = build_logits(mx.array(got[ci, a : a + 256]).astype(mx.bfloat16))
        r = score(lr, lq, tgt[a : a + 256])
        kls.append(r.pop("kl_all"))
        for k in tot:
            tot[k] += r[k]
kls = np.concatenate(kls)
n = tot["n"]
res = {
    "tokens": n,
    "kl": tot["kl"] / n,
    "kl_p99": float(np.quantile(kls, 0.99)),
    "top1": tot["top1"] / n,
    "ppl_ref": float(np.exp(tot["nll_ref"] / n)),
    "ppl": float(np.exp(tot["nll"] / n)),
}
json.dump(res, open(os.path.join(out, "fidelity.json"), "w"), indent=2)
print("SCORE", json.dumps(res), flush=True)
