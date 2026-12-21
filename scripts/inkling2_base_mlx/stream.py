"""Run Inkling 2 Mini Base one layer at a time, with the expert weights streamed in.

The routed experts are 93% of the model. Everything else (attention, embeddings,
head, routers, loop controllers) is 3.3 GB in bf16 and stays in memory. A sweep
visits the 48 layer applications in order and holds one layer of experts at a
time, so the reference model runs on a 16 GB Mac that cannot store it.
"""

import json
import os
import time
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np
import requests
from mlx import nn
from mlx_lm.layers.moe import QuantizedSwitchLinear
from mlx_lm.models.inkling2 import Model, ModelArgs
from mlx_lm.models.inkling2 import layers as ink_layers
from mlx_lm.models.inkling2.layers import unweighted_rms_norm

from remote import RemoteSafetensors, repo_url

EXPERT_MARK = ".mlp.experts."
VISION_MARK = "model.visual."


def to_mx(name: str, arr: np.ndarray, dtype: str) -> mx.array:
    a = mx.array(arr)
    return a.view(mx.bfloat16) if dtype == "BF16" else a


def make_switch(weight, scales, biases=None, global_scale=None, *, group_size, bits, mode):
    """A QuantizedSwitchLinear around existing arrays, without its random init."""
    m = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
    nn.Module.__init__(m)
    m.group_size, m.bits, m.mode = group_size, bits, mode
    m.weight, m.scales, m.biases, m.global_scale = weight, scales, biases, global_scale
    m.freeze()
    return m


class _Tap:
    """Lets a sweep see the input of every expert block."""

    fn = None


_orig_moe_call = ink_layers.SparseMoeBlock.__call__


def _tapped_moe_call(self, hidden_states):
    if _Tap.fn is not None:
        _Tap.fn(self, hidden_states)
    return _orig_moe_call(self, hidden_states)


ink_layers.SparseMoeBlock.__call__ = _tapped_moe_call


@dataclass
class Visit:
    index: int
    layer: int
    loop_pass: int | None  # None outside the looped core
    core_index: int | None


@dataclass
class State:
    h: mx.array
    bs: mx.array | None = None
    prelude: tuple | None = None
    bank: tuple | None = None
    extra: dict = field(default_factory=dict)


class Streamer:
    def __init__(self, work_dir: str, remote: RemoteSafetensors | None = None, cache: bool = True):
        self.work = work_dir
        # Keep a 3 GB copy of the non-expert weights in work_dir. INK_NO_CACHE=1 turns it off.
        self.cache = cache and os.environ.get("INK_NO_CACHE") != "1"
        os.makedirs(work_dir, exist_ok=True)
        self.remote = remote or RemoteSafetensors()
        cfg_path = os.path.join(work_dir, "config.json")
        if not os.path.exists(cfg_path):
            r = requests.get(repo_url("config.json"), headers={"User-Agent": "curl"}, timeout=60)
            r.raise_for_status()
            open(cfg_path, "wb").write(r.content)
        self.config = json.load(open(cfg_path))
        cfg = dict(self.config)
        cfg["vision_config"] = None  # the text path never touches the vision tower
        self.args = ModelArgs.from_dict(cfg)
        self.model = Model(self.args)
        self.lm = self.model.model.language_model
        for layer in self.lm.layers:
            layer.mlp.experts.gate_up_proj = None
            layer.mlp.experts.down_proj = None
        self._load_non_expert()
        self.model.eval()
        text = self.args.text
        core = text.loop_core
        self.visits: list[Visit] = []
        order = [(i, None, None) for i in range(core.start)]
        for p in range(text.loop_config["num_passes"]):
            order += [(i, p, i - core.start) for i in core]
        order += [(i, None, None) for i in range(core.stop, text.num_hidden_layers)]
        self.visits = [Visit(n, *o) for n, o in enumerate(order)]
        self.visit_count = {i: sum(v.layer == i for v in self.visits) for i in range(text.num_hidden_layers)}

    # ---- weights -----------------------------------------------------------

    def non_expert_names(self, vision: bool = False) -> list[str]:
        return [
            n
            for n in self.remote.names()
            if EXPERT_MARK not in n and (vision or not n.startswith(VISION_MARK))
        ]

    def fetch_raw(self, names: list[str]) -> dict[str, mx.array]:
        raw = self.remote.fetch(names)
        return {n: to_mx(n, a, self.remote.dtype(n)) for n, a in raw.items()}

    def _load_non_expert(self) -> None:
        cache = os.path.join(self.work, "non_expert.safetensors")
        if os.path.exists(cache):
            raw = mx.load(cache)
        else:
            t = time.time()
            raw = self.fetch_raw(self.non_expert_names())
            if self.cache:
                mx.save_safetensors(cache, raw)
            print(f"fetched {len(raw)} non-expert tensors in {time.time() - t:.0f}s", flush=True)
        self.raw = raw  # shares its arrays with the model
        weights = self.model.sanitize(raw)
        self.model.load_weights(list(weights.items()), strict=False)
        mx.eval(list(weights.values()), list(raw.values()))

    def drop_tables(self) -> None:
        """Free the embedding and the head, 1.9 GB together. A sweep needs neither
        once its inputs are embedded. `fetch_raw` reads them again when asked."""
        vocab = self.args.text.vocab_size
        for name in [n for n, a in self.raw.items() if a.ndim == 2 and a.shape[0] == vocab]:
            del self.raw[name]
        self.model.lm_head.weight = mx.zeros((1, 1))
        self.lm.embed_tokens.weight = mx.zeros((1, 1))
        mx.clear_cache()

    def expert_names(self, layer: int) -> list[str]:
        prefix = f"model.llm.layers.{layer}.mlp.experts."
        return [n for n in self.remote.names() if n.startswith(prefix)]

    def native_raw(self, layer: int) -> dict[str, mx.array]:
        """One layer of expert tensors under their checkpoint names. Layers of the
        looped core are kept on disk when INK_CACHE_CORE=1, since a sweep reads
        each of them three times."""
        path = os.path.join(self.work, f"native_{layer:02d}.safetensors")
        if os.path.exists(path):
            return mx.load(path)
        raw = self.fetch_raw(self.expert_names(layer))
        if os.environ.get("INK_CACHE_CORE") == "1" and self.visit_count[layer] > 1:
            mx.save_safetensors(path, raw)
        return raw

    def native_experts(self, layer: int) -> dict[str, QuantizedSwitchLinear]:
        """The checkpoint's own experts for one layer: NVFP4 or MXFP8, untouched."""
        w = self.model.sanitize(self.native_raw(layer))
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        out = {}
        for name in ("gate_up_proj", "down_proj"):
            weight = w[f"{prefix}{name}.weight"]
            scales = w[f"{prefix}{name}.scales"]
            gscale = w.get(f"{prefix}{name}.global_scale")
            mode = "nvfp4" if gscale is not None else "mxfp8"
            gs, bits = (16, 4) if mode == "nvfp4" else (32, 8)
            out[name] = make_switch(weight, scales, None, gscale, group_size=gs, bits=bits, mode=mode)
            mx.eval(out[name].parameters())
        return out

    def set_experts(self, layer: int, mods: dict | None) -> None:
        ex = self.lm.layers[layer].mlp.experts
        ex.gate_up_proj = mods["gate_up_proj"] if mods else None
        ex.down_proj = mods["down_proj"] if mods else None

    # ---- forward -----------------------------------------------------------

    def embed(self, tokens: mx.array) -> mx.array:
        return self.lm.embed(tokens)

    def sweep(self, states: list[State], experts_for, on_visit=None, tap=None, log=print, stop_after=None) -> list[mx.array]:
        """Push every state through all 48 visits. `experts_for(visit)` returns the
        two expert modules of that layer. Returns the final hidden states, before
        the head."""
        lm = self.lm
        t0 = time.time()
        for v in self.visits:
            if v.core_index == 0:
                for st in states:
                    if v.loop_pass == 0:
                        st.prelude = (st.h, st.bs)
                    else:
                        st.bank = (
                            st.bs[st.prelude[1].shape[0] + 1 :],
                            unweighted_rms_norm(st.h.astype(mx.float32)),
                        )
                        mx.eval(st.bank)
                        st.h, st.bs = st.prelude
            tf = time.time()
            mods = experts_for(v)
            self.set_experts(v.layer, mods)
            tc = time.time()
            layer = lm.layers[v.layer]
            for si, st in enumerate(states):
                messages = None
                if v.loop_pass:
                    messages = lm.message_input(st.bank, v.core_index)
                if tap is not None:
                    _Tap.fn = lambda moe, x, si=si: tap(v, si, moe, x)
                st.h, st.bs = layer(st.h, st.bs, cache=None, conv_mask=None, messages=messages)
                mx.eval(st.h, st.bs)
                _Tap.fn = None
            if on_visit is not None:
                on_visit(v, mods)
            self.set_experts(v.layer, None)
            del mods
            mx.clear_cache()
            log(
                f"visit {v.index:2d} layer {v.layer:2d} pass {v.loop_pass} "
                f"fetch {tc - tf:5.1f}s run {time.time() - tc:5.1f}s total {time.time() - t0:6.0f}s",
                flush=True,
            )
            if stop_after is not None and v.index >= stop_after:
                return []
        outs = []
        for st in states:
            normed = unweighted_rms_norm(st.h.astype(mx.float32))
            hs = lm.final_input(st.bs, normed)[..., 0, :]
            hs = lm.norm(hs).astype(st.h.dtype)
            mx.eval(hs)
            outs.append(hs)
        return outs

    def logits(self, hidden: mx.array, head=None) -> mx.array:
        text = self.args.text
        out = (head or self.model.lm_head)(hidden).astype(mx.float32)
        cap = text.final_logit_softcapping
        return (mx.tanh(out / cap) * cap)[..., : text.unpadded_vocab_size]


def dequantize_switch(m: QuantizedSwitchLinear, dtype=mx.float32) -> mx.array:
    """Float weights [experts, out, in] of a packed expert matrix."""
    if m.global_scale is not None:
        w = mx.stack(
            [
                mx.dequantize(
                    m.weight[e], m.scales[e], group_size=m.group_size, bits=m.bits,
                    mode=m.mode, global_scale=m.global_scale[e], dtype=dtype,
                )
                for e in range(m.weight.shape[0])
            ]
        )
    else:
        w = mx.dequantize(m.weight, m.scales, m.get("biases"), m.group_size, m.bits, m.mode, dtype=dtype)
    return w


def score(logits_ref: mx.array, logits: mx.array, targets: mx.array) -> dict:
    """Sums over tokens of KL(ref || test), top-1 agreement and both NLLs."""
    lp_ref = logits_ref - mx.logsumexp(logits_ref, axis=-1, keepdims=True)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    kl = (mx.exp(lp_ref) * (lp_ref - lp)).sum(axis=-1)
    same = mx.argmax(lp_ref, axis=-1) == mx.argmax(lp, axis=-1)
    idx = targets[..., None]
    return {
        "n": int(targets.size),
        "kl": kl.sum().item(),
        "kl_all": np.array(kl.reshape(-1)),
        "top1": same.sum().item(),
        "nll_ref": -mx.take_along_axis(lp_ref, idx, axis=-1).sum().item(),
        "nll": -mx.take_along_axis(lp, idx, axis=-1).sum().item(),
    }
