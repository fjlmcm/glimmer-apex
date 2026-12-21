"""Score a quantization choice against the original checkpoint.

The reference sweep stores the original model's final hidden states for the
scored positions of the eval text. A trial quantizes layers in memory as the
sweep reaches them, so nothing has to be written to disk to compare two ideas.
The eval text and the scoring rule are the ones behind the published GGUF
numbers for this model: 4096 token chunks, scored on the second half.
"""

import json
import os
import time

import mlx.core as mx
import numpy as np
from mlx import nn

import data
from calib import quantize_matrix
from stream import State, Streamer, make_switch, score

N_CTX = 4096
FIRST = N_CTX // 2


def affine(bits: int, group_size: int) -> dict:
    return {"bits": bits, "group_size": group_size, "mode": "affine"}


class Lab:
    def __init__(self, work: str, n_eval: int = 6):
        self.work = work
        mx.set_cache_limit(1 << 30)
        self.st = Streamer(work)
        self.chunks = data.eval_chunks(work, n_eval, N_CTX)
        self.ref_head = self.st.model.lm_head.weight  # the original head, kept for the reference logits
        self.ref_path = os.path.join(work, f"ref_hidden_{n_eval}.npy")
        self.results = os.path.join(work, "results.jsonl")

    def states(self) -> list[State]:
        return [State(self.st.embed(mx.array(c[None]))) for c in self.chunks]

    def quantize_non_expert(self, plan) -> None:
        """plan(path, module) returns a quantization dict or False."""
        def pred(path, module):
            if not hasattr(module, "to_quantized"):
                return False
            return plan(path, module)

        nn.quantize(self.st.model, class_predicate=pred)
        mx.eval(self.st.model.parameters())

    def run_reference(self) -> None:
        outs = self.st.sweep(self.states(), lambda v: self.st.native_experts(v.layer))
        hidden = np.stack([np.array(o[0, FIRST:-1].astype(mx.float32)) for o in outs])
        np.save(self.ref_path, hidden)
        self.report("reference", outs)

    def report(self, name: str, outs: list[mx.array], extra: dict | None = None) -> dict:
        ref = np.load(self.ref_path)
        tot = {"n": 0, "kl": 0.0, "top1": 0, "nll_ref": 0.0, "nll": 0.0}
        kls = []
        for ci, o in enumerate(outs):
            hs = o[0, FIRST:-1]
            tgt = mx.array(self.chunks[ci][FIRST + 1 :])
            for a in range(0, hs.shape[0], 256):
                href = mx.array(ref[ci, a : a + 256]).astype(mx.bfloat16)
                lr = self.st.logits(href, head=lambda h: h @ self.ref_head.T)
                lq = self.st.logits(hs[a : a + 256])
                r = score(lr, lq, tgt[a : a + 256])
                kls.append(r.pop("kl_all"))
                for k in tot:
                    tot[k] += r[k]
        kls = np.concatenate(kls)
        n = tot["n"]
        res = {
            "name": name,
            "tokens": n,
            "kl": tot["kl"] / n,
            "kl_p99": float(np.quantile(kls, 0.99)),
            "top1": tot["top1"] / n,
            "ppl_ref": float(np.exp(tot["nll_ref"] / n)),
            "ppl": float(np.exp(tot["nll"] / n)),
        }
        res.update(extra or {})
        with open(self.results, "a") as f:
            f.write(json.dumps(res) + "\n")
        print("RESULT", json.dumps(res), flush=True)
        return res

    def trial(self, name: str, expert_plan, extra: dict | None = None) -> dict:
        """expert_plan(layer, matrix) returns None for the original weights or
        (bits, group_size) for fitted round-to-nearest."""
        def experts_for(v):
            mods = self.st.native_experts(v.layer)
            for mname in ("gate_up_proj", "down_proj"):
                cfg = expert_plan(v.layer, mname)
                if cfg is not None:
                    mods[mname], _ = quantize_matrix(mods[mname], None, None, 0.0, *cfg, "rtn")
            return mods

        t = time.time()
        outs = self.st.sweep(self.states(), experts_for, log=lambda *a, **k: None)
        return self.report(name, outs, {"seconds": round(time.time() - t), **(extra or {})})

    def trial_build(self, name: str, out: str, only: str | None = None) -> dict:
        """The experts of a finished build, run through the sweep with the
        original non-expert weights. Separates what the experts lose from what
        the rest of a build loses. `only` takes one matrix from the build and
        keeps the checkpoint's own for the other."""
        q = json.load(open(os.path.join(out, "config.json")))["quantization"]
        n = self.st.args.text.num_hidden_layers + 1

        def experts_for(v):
            w = mx.load(os.path.join(out, f"model-{v.layer + 1:05d}-of-{n:05d}.safetensors"))
            mods = self.st.native_experts(v.layer) if only else {}
            for mname in ((only,) if only else ("gate_up_proj", "down_proj")):
                p = f"model.language_model.layers.{v.layer}.mlp.experts.{mname}"
                c = q[p]
                mods[mname] = make_switch(w[p + ".weight"], w[p + ".scales"], w.get(p + ".biases"), None,
                                          group_size=c["group_size"], bits=c["bits"], mode=c["mode"])
                mx.eval(mods[mname].parameters())
            return mods

        t = time.time()
        outs = self.st.sweep(self.states(), experts_for, log=lambda *a, **k: None)
        return self.report(name, outs, {"seconds": round(time.time() - t)})
