"""Quantize one layer of experts against the inputs the original model gives it."""

import os
import time

import mlx.core as mx
import numpy as np

import quant
from stream import make_switch

CHUNK = int(os.environ.get("INK_EXPERT_CHUNK", "16"))  # experts per batch; 8 saves about 1 GB


class LayerInputs:
    """What an expert block saw during calibration: its inputs and its routing.
    A layer of the looped core collects three visits."""

    def __init__(self):
        self.x, self.idx, self.r = [], [], []

    def add(self, moe, x: mx.array, keep: slice | None = None) -> None:
        idx, r = moe.gate(x)
        d = x.shape[-1]
        x, idx, r = x.reshape(-1, d), idx.reshape(-1, idx.shape[-1]), r.reshape(-1, r.shape[-1])
        if keep is not None:
            x, idx, r = x[keep], idx[keep], r[keep]
        mx.eval(x, idx, r)
        self.x.append(x)
        self.idx.append(idx.astype(mx.int32))
        self.r.append(r.astype(mx.float32))

    def finish(self, n_experts: int) -> None:
        """Sort the (token, expert) pairs by expert."""
        self.x = mx.concatenate(self.x) if isinstance(self.x, list) else self.x
        idx, r = mx.concatenate(self.idx), mx.concatenate(self.r)
        k = idx.shape[-1]
        flat = idx.reshape(-1)
        order = mx.argsort(flat)
        self.tok = order // k
        self.exp = flat[order]
        self.w = r.reshape(-1)[order]
        counts = np.bincount(np.array(self.exp), minlength=n_experts)
        self.off = np.concatenate([[0], np.cumsum(counts)])
        self.counts = counts
        self.mass = float((self.w * self.w).sum())
        mx.eval(self.x, self.tok, self.exp, self.w)

    def rows(self, e: int):
        a, b = int(self.off[e]), int(self.off[e + 1])
        return self.tok[a:b], self.w[a:b]


def _gram(x: mx.array, w: mx.array) -> mx.array:
    x = x.astype(mx.float32) * w[:, None]
    return x.T @ x


def _native_chunk(m, e0: int, e1: int) -> mx.array:
    """Float32 weights of experts e0..e1 of a packed checkpoint matrix."""
    if m.global_scale is not None:
        return mx.stack(
            [
                mx.dequantize(m.weight[e], m.scales[e], group_size=m.group_size, bits=m.bits,
                              mode=m.mode, global_scale=m.global_scale[e], dtype=mx.float32)
                for e in range(e0, e1)
            ]
        )
    return mx.dequantize(m.weight[e0:e1], m.scales[e0:e1], None, m.group_size, m.bits, m.mode,
                         dtype=mx.float32)


def _assemble(parts, bits: int, group: int):
    weight = mx.concatenate([p[0] for p in parts])
    scales = mx.concatenate([p[1] for p in parts]).astype(mx.bfloat16)
    biases = mx.concatenate([p[2] for p in parts]).astype(mx.bfloat16)
    m = make_switch(weight, scales, biases, None, group_size=group, bits=bits, mode="affine")
    mx.eval(m.parameters())
    return m


def quantize_matrix(native, hessian_for, prior, prior_weight, bits, group, method, damp=0.01, refit=False):
    """Quantize all experts of one matrix. `hessian_for(e0, e1)` returns the
    second moments [E, n, n] of the inputs of experts e0..e1."""
    n_exp = native.weight.shape[0]
    parts, err, ref = [], 0.0, 0.0
    for e0 in range(0, n_exp, CHUNK):
        e1 = min(e0 + CHUNK, n_exp)
        w = _native_chunk(native, e0, e1)
        if method == "gptq":
            h = hessian_for(e0, e1)
            u = quant.prepare_hessian(h, prior, prior_weight, damp)
            c, s, b = quant.gptq(w, u, bits, group)
            del u
            if refit:
                hh = h + prior_weight * prior[None] if prior is not None else h
                s, b, _, _ = quant.refit_affine(w, c, s, b, hh, group)
        elif method.startswith("gptq"):  # "gptq2" or "gptq2x3": static scales, refit, N rounds
            h = hessian_for(e0, e1)
            hh = h + prior_weight * prior[None] if prior is not None else h
            rounds = int(method.split("x")[1]) if "x" in method else 2
            c, s, b, _ = quant.gptq_refit(w, hh, bits, group, rounds=rounds, damp=damp)
            del hh
        elif method == "rtn":
            c, s, b = quant.rtn(w, bits, group)
            h = None
        else:
            raise ValueError(method)
        s16, b16 = s.astype(mx.bfloat16).astype(mx.float32), b.astype(mx.bfloat16).astype(mx.float32)
        if h is not None:
            # The loss gptq works on: tr(dW H dW^T), against tr(W H W^T).
            dw = quant.dequantize_codes(c, s16, b16, group) - w
            hh = h + prior_weight * prior[None] if prior is not None else h
            err += float(((dw @ hh) * dw).sum())
            ref += float(((w @ hh) * w).sum())
        parts.append((quant.pack_codes_mx(c, bits), s16, b16))
        mx.eval(parts[-1])
        del w, c, s, b, h
        mx.clear_cache()
    return _assemble(parts, bits, group), (err / ref if ref else None)


def quantize_layer(native: dict, inputs: LayerInputs, plan: dict, act_fn, prior_frac=0.25, log=print, refit=False,
                   damp=0.01):
    """plan maps "gate_up_proj" and "down_proj" to (bits, group, method), with
    method "gptq", "rtn" or "native". Returns the new modules.

    Each expert's second moments are mixed with the layer average, weighted as
    `prior_frac` times the mass of an average expert. `prior_frac=None` uses
    the layer average alone."""
    shared = prior_frac is None
    out, t0 = {}, time.time()
    n_exp = native["gate_up_proj"].weight.shape[0]
    mean_mass = inputs.mass / n_exp if inputs is not None else 0.0

    bits, group, method = plan["gate_up_proj"]
    if method == "native":
        out["gate_up_proj"] = native["gate_up_proj"]
    else:
        prior = None
        if method.startswith("gptq"):
            tok_w = mx.zeros((inputs.x.shape[0],)).at[inputs.tok].add(inputs.w * inputs.w)
            prior = _gram(inputs.x, mx.sqrt(tok_w)) / inputs.mass

        def h_gate_up(e0, e1):
            if shared:
                return mx.zeros((e1 - e0, *prior.shape))
            hs = []
            for e in range(e0, e1):
                tok, w = inputs.rows(e)
                hs.append(_gram(inputs.x[tok], w) if tok.size else mx.zeros_like(prior))
            h = mx.stack(hs)
            mx.eval(h)
            return h

        out["gate_up_proj"], rel = quantize_matrix(
            native["gate_up_proj"], h_gate_up, prior, 1.0 if shared else prior_frac * mean_mass, bits, group, method,
            refit=refit, damp=damp,
        )
        log(f"  gate_up {bits}b g{group} {method} rel loss {rel} {time.time() - t0:.0f}s", flush=True)

    bits, group, method = plan["down_proj"]
    if method == "native":
        out["down_proj"] = native["down_proj"]
        return out
    h_all = prior = None
    if method.startswith("gptq"):
        # The down projection sees the activations of the quantized gate/up.
        gu = out["gate_up_proj"]
        hs = []
        for e0 in range(0, n_exp, CHUNK):
            a0, a1 = int(inputs.off[e0]), int(inputs.off[min(e0 + CHUNK, n_exp)])
            if a1 == a0:
                hs += [None] * (min(e0 + CHUNK, n_exp) - e0)
                continue
            x = inputs.x[inputs.tok[a0:a1]][:, None, :]
            y = gu(x, inputs.exp[a0:a1], sorted_indices=True)
            act = act_fn(y[..., 0::2], y[..., 1::2])[:, 0, :].astype(mx.float32)
            for e in range(e0, min(e0 + CHUNK, n_exp)):
                b0, b1 = int(inputs.off[e]) - a0, int(inputs.off[e + 1]) - a0
                hs.append(_gram(act[b0:b1], inputs.w[a0 + b0 : a0 + b1]) if b1 > b0 else None)
            mx.eval([h for h in hs if h is not None])
            del x, y, act
        zero = mx.zeros_like(next(h for h in hs if h is not None))
        h_all = mx.stack([zero if h is None else h for h in hs])
        prior = h_all.sum(axis=0) / inputs.mass
        mx.eval(h_all, prior)

    def h_down(e0, e1):
        return mx.zeros((e1 - e0, *prior.shape)) if shared else h_all[e0:e1]

    out["down_proj"], rel = quantize_matrix(
        native["down_proj"], h_down, prior, 1.0 if shared else prior_frac * mean_mass, bits, group, method,
        refit=refit, damp=damp,
    )
    log(f"  down    {bits}b g{group} {method} rel loss {rel} {time.time() - t0:.0f}s", flush=True)
    return out
