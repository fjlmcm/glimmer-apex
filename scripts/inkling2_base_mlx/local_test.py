"""Compare quantizers on one layer by the error of its expert block's output.

usage: local_test.py WORK LAYER N_CALIB_CHUNKS BITS GROUP

Runs the original model up to LAYER on calibration text, quantizes that layer's
experts three ways, and measures each on text the quantizers did not see.
"""

import os
import sys
import time

import mlx.core as mx
import numpy as np

import data
import quant
from calib import LayerInputs, _native_chunk, quantize_layer
from stream import State, Streamer

work, target, n_calib, bits, group = sys.argv[1], *map(int, sys.argv[2:6])
quant.self_test()
mx.set_cache_limit(1 << 30)
st = Streamer(work)
chunks = data.calib_chunks(work, n_calib + 4, 1024)
held_chunks = chunks[n_calib:]
if os.environ.get("INK_HELD") == "eval":  # measure on the eval text instead of unseen calibration text
    held_chunks = data.tokens(work, "eval")[: 4 * 1024].reshape(4, 1024)
batches = [chunks[i : i + 8] for i in range(0, n_calib, 8)] + [held_chunks]
states = [State(st.embed(mx.array(b))) for b in batches]
inputs, held, native = LayerInputs(), LayerInputs(), {}
first = next(v.index for v in st.visits if v.layer == target)


def tap(v, si, moe, x):
    if v.index == first:
        (held if si == len(states) - 1 else inputs).add(moe, x)


def experts_for(v):
    mods = st.native_experts(v.layer)
    if v.index == first:
        native.update(mods)
    return mods


st.sweep(states, experts_for, tap=tap, stop_after=first, log=lambda *a, **k: None)
del states
inputs.finish(128)
held.finish(128)
print(f"layer {target}: {inputs.x.shape[0]} calibration tokens, {held.x.shape[0]} held out; "
      f"pairs per expert min {inputs.counts.min()} median {int(sorted(inputs.counts)[64])} max {inputs.counts.max()}",
      flush=True)

moe = st.lm.layers[target].mlp
act = moe.experts.act_fn


def block_out(mods):
    st.set_experts(target, mods)
    y = moe(held.x[None]).astype(mx.float32)
    mx.eval(y)
    st.set_experts(target, None)
    return y


y_ref = block_out(native)
ref_energy = float((y_ref * y_ref).sum())


def weight_error(mods) -> str:
    """Relative squared weight error per matrix: what inputs unlike the
    calibration text would see."""
    out = []
    for k in ("gate_up_proj", "down_proj"):
        if mods[k] is native[k]:
            continue
        err = ref = 0.0
        for e0 in range(0, 128, 16):
            w = _native_chunk(native[k], e0, e0 + 16)
            m = mods[k]
            q = mx.dequantize(m.weight[e0 : e0 + 16], m.scales[e0 : e0 + 16], m.biases[e0 : e0 + 16],
                              m.group_size, m.bits, m.mode, dtype=mx.float32)
            err += float(((q - w) ** 2).sum())
            ref += float((w * w).sum())
        out.append(f"{k[:-5]} {err / ref:.5f}")
    return ", ".join(out)


def report(name, mods, t):
    y = block_out(mods)
    n_tok = y_ref.size // y_ref.shape[-1]
    per_tok = np.array(((y - y_ref) ** 2).sum(axis=-1).reshape(-1)) / (ref_energy / n_tok)
    print(f"{name:34s} output error {per_tok.mean():.5f}  p99 {np.quantile(per_tok, 0.99):.4f} "
          f"max {per_tok.max():.3f}  weight error {weight_error(mods)}  ({time.time() - t:.0f}s)", flush=True)


# How uneven are the inputs? A flat spectrum leaves gptq nothing to exploit.
tok_w = mx.zeros((inputs.x.shape[0],)).at[inputs.tok].add(inputs.w * inputs.w)
xs = inputs.x.astype(mx.float32) * mx.sqrt(tok_w)[:, None]
ev = np.linalg.eigvalsh(np.array(xs.T @ xs).astype(np.float64))[::-1]
print("input spectrum: top 1 / 10 / 100 share of energy",
      [round(float(ev[:k].sum() / ev.sum()), 3) for k in (1, 10, 100)],
      "participation ratio", round(float(ev.sum() ** 2 / (ev * ev).sum()), 1), flush=True)

# Variants: "matrix:bits:group:method[:refit][:damp=0.3]" as extra arguments.
variants = sys.argv[6:] or [f"gate_up_proj:{bits}:{group}:rtn", f"gate_up_proj:{bits}:{group}:gptq"]
for spec in variants:
    f = spec.split(":")
    keep, vb, vg, method = f[0], int(f[1]), int(f[2]), f[3]
    refit = "refit" in f[4:]
    damp = next((float(x[5:]) for x in f[4:] if x.startswith("damp=")), 0.01)
    t = time.time()
    plan = {k: (0, 0, "native") for k in ("gate_up_proj", "down_proj")}
    for k in (("gate_up_proj", "down_proj") if keep == "both" else (keep,)):
        plan[k] = (vb, vg, method)
    mods = quantize_layer(native, inputs, plan, act, prior_frac=4.0, refit=refit, damp=damp)
    report(spec, mods, t)
print("DONE")
