#!/usr/bin/env python3
"""Native MLX DSpark + Suffix Speculative Decoder for Inkling 2 Mini Base.

Loads `dspark-Inkling-2-Mini-Q8_0.gguf` directly into MLX (default 4-bit quantized, ~250 MB
wired RAM, total < 12.5 GiB on a 16 GB Mac), shares `embed_tokens` and `lm_head` with
`FastInkling2Model`, and verifies drafted blocks with exact greedy parity + O(1) KV/conv rollback.
"""

from __future__ import annotations

import math
import os
import struct
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from fast_model import FastInkling2Cache, FastInkling2Model, _wired_gib


# ---------------------------------------------------------------------------
# Minimal fast GGUF v2/v3 reader (F32, F16, BF16, Q8_0)
# ---------------------------------------------------------------------------
_GGUF_TYPE_FMT = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


class GgufReader:
    def __init__(self, path: str):
        self.path = path
        self.meta: dict[str, Any] = {}
        self.tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}  # name -> (dims, ggml_type, offset)
        self._fp = open(path, "rb")
        magic = self._fp.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", self._fp.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {ver}")

        for _ in range(n_kv):
            k = self._read_str()
            vtype = struct.unpack("<I", self._fp.read(4))[0]
            self.meta[k] = self._read_val(vtype)

        for _ in range(n_tensors):
            name = self._read_str()
            n_dims = struct.unpack("<I", self._fp.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", self._fp.read(8 * n_dims))
            t_type, off = struct.unpack("<IQ", self._fp.read(12))
            self.tensors[name] = (dims, t_type, off)

        align = int(self.meta.get("general.alignment", 32))
        pos = self._fp.tell()
        self.data_offset = (pos + align - 1) // align * align

    def _read_str(self) -> str:
        n = struct.unpack("<Q", self._fp.read(8))[0]
        return self._fp.read(n).decode("utf-8")

    def _read_val(self, vtype: int) -> Any:
        if vtype == 8:
            return self._read_str()
        if vtype == 9:
            elem_type, count = struct.unpack("<IQ", self._fp.read(12))
            if elem_type in _GGUF_TYPE_FMT:
                fmt = _GGUF_TYPE_FMT[elem_type]
                sz = struct.calcsize(fmt)
                buf = self._fp.read(sz * count)
                return list(struct.unpack(f"<{count}{fmt[1:]}", buf))
            return [self._read_val(elem_type) for _ in range(count)]
        fmt = _GGUF_TYPE_FMT[vtype]
        return struct.unpack(fmt, self._fp.read(struct.calcsize(fmt)))[0]

    def read_f32(self, name: str) -> np.ndarray:
        dims, t_type, off = self.tensors[name]
        # GGUF dims are reversed relative to row-major numpy (dims[0] = cols/innermost).
        shape = tuple(reversed(dims))
        n_elem = 1
        for d in shape:
            n_elem *= d
        self._fp.seek(self.data_offset + off)
        if t_type == 0:  # F32
            arr = np.frombuffer(self._fp.read(n_elem * 4), dtype=np.float32).copy()
        elif t_type == 1:  # F16
            arr = np.frombuffer(self._fp.read(n_elem * 2), dtype=np.float16).astype(np.float32)
        elif t_type == 30:  # BF16
            u16 = np.frombuffer(self._fp.read(n_elem * 2), dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif t_type == 8:  # Q8_0: blocks of 32 -> 2-byte f16 scale + 32 int8 = 34 bytes
            assert n_elem % 32 == 0
            n_blk = n_elem // 32
            raw = np.frombuffer(self._fp.read(n_blk * 34), dtype=np.uint8).reshape(n_blk, 34)
            scales = raw[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blk, 1)
            qs = raw[:, 2:].view(np.int8).astype(np.float32)  # (n_blk, 32)
            arr = (qs * scales).reshape(n_elem)
        else:
            raise ValueError(f"Unsupported ggml_type {t_type} for {name}")
        return arr.reshape(shape)

    def close(self) -> None:
        self._fp.close()


# ---------------------------------------------------------------------------
# Quantized MLX DSpark layer & drafter
# ---------------------------------------------------------------------------
def _quantize_mat(w_np: np.ndarray, bits: int, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array]:
    w = mx.array(w_np, dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits)
    sc = sc.astype(mx.bfloat16)
    bi = bi.astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


class DSparkLayer:
    def __init__(self, rdr: GgufReader, il: int, bits: int, group_size: int):
        p = f"blk.{il}"
        self.attn_norm = mx.array(rdr.read_f32(f"{p}.attn_norm.weight"), dtype=mx.bfloat16)
        self.q_norm = mx.array(rdr.read_f32(f"{p}.attn_q_norm.weight"), dtype=mx.bfloat16)
        self.k_norm = mx.array(rdr.read_f32(f"{p}.attn_k_norm.weight"), dtype=mx.bfloat16)
        self.ctx_mix = mx.array(rdr.read_f32(f"{p}.ctx_mix.weight"), dtype=mx.float32)  # (4,)
        self.ctx_norm = mx.array(rdr.read_f32(f"{p}.ctx_norm.weight"), dtype=mx.bfloat16)
        self.k_ctx_norm = mx.array(rdr.read_f32(f"{p}.attn_k_ctx_norm.weight"), dtype=mx.bfloat16)
        self.ffn_norm = mx.array(rdr.read_f32(f"{p}.ffn_norm.weight"), dtype=mx.bfloat16)

        # Fuse q+k+v, k_ctx+v_ctx, gate+up!
        wq = rdr.read_f32(f"{p}.attn_q.weight")
        wk = rdr.read_f32(f"{p}.attn_k.weight")
        wv = rdr.read_f32(f"{p}.attn_v.weight")
        self.q_dim = wq.shape[0]
        self.kv_dim = wk.shape[0]
        self.qkv_w, self.qkv_s, self.qkv_b = _quantize_mat(np.concatenate([wq, wk, wv], axis=0), bits, group_size)
        del wq, wk, wv

        wo = rdr.read_f32(f"{p}.attn_output.weight")
        self.wo_w, self.wo_s, self.wo_b = _quantize_mat(wo, bits, group_size)
        del wo

        wkc = rdr.read_f32(f"{p}.attn_k_ctx.weight")
        wvc = rdr.read_f32(f"{p}.attn_v_ctx.weight")
        self.kvc_w, self.kvc_s, self.kvc_b = _quantize_mat(np.concatenate([wkc, wvc], axis=0), bits, group_size)
        del wkc, wvc

        wg = rdr.read_f32(f"{p}.ffn_gate.weight")
        wu = rdr.read_f32(f"{p}.ffn_up.weight")
        self.ff_dim = wg.shape[0]
        self.gu_w, self.gu_s, self.gu_b = _quantize_mat(np.concatenate([wg, wu], axis=0), bits, group_size)
        del wg, wu

        wd = rdr.read_f32(f"{p}.ffn_down.weight")
        self.dn_w, self.dn_s, self.dn_b = _quantize_mat(wd, bits, group_size)
        del wd


class DSparkState:
    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, hidden_size: int, max_ctx: int):
        self.n_layers = n_layers
        self.max_ctx = max_ctx
        self.n_ctx = 0
        self.ctx_k = [mx.zeros((1, n_kv_heads, max_ctx, head_dim), dtype=mx.bfloat16) for _ in range(n_layers)]
        self.ctx_v = [mx.zeros((1, n_kv_heads, max_ctx, head_dim), dtype=mx.bfloat16) for _ in range(n_layers)]
        self.last_f_rnn = mx.zeros((1, hidden_size), dtype=mx.bfloat16)
        mx.eval(*self.ctx_k, *self.ctx_v, self.last_f_rnn)


class FastDSparkDrafter:
    """Native MLX DSpark drafter sharing embed_tokens and lm_head with FastInkling2Model."""

    def __init__(
        self,
        gguf_path: str,
        target: FastInkling2Model,
        bits: int = 4,
        markov_bits: int = 4,
        group_size: int = 64,
    ):
        t0 = time.perf_counter()
        self.target = target
        self.bits = bits
        self.markov_bits = markov_bits
        self.gs = group_size

        rdr = GgufReader(gguf_path)
        m = rdr.meta
        self.n_layers = int(m["dflash.block_count"])
        self.hidden_size = int(m["dflash.embedding_length"])
        self.ff_dim = int(m["dflash.feed_forward_length"])
        self.n_heads = int(m["dflash.attention.head_count"])
        self.n_kv_heads = int(m.get("dflash.attention.head_count_kv", self.n_heads))
        self.head_dim = int(m.get("dflash.attention.key_length", self.hidden_size // self.n_heads))
        self.rope_dim = int(m.get("dflash.rope.dimension_count", self.head_dim))
        self.rope_theta = float(m.get("dflash.rope.freq_base", 10000.0))
        self.eps = float(m["dflash.attention.layer_norm_rms_epsilon"])
        sc_meta = float(m.get("dflash.attention.scale", 0.0))
        self.attn_scale = sc_meta if sc_meta != 0.0 else (self.head_dim ** -0.5)
        self.embedding_scale = float(m.get("dflash.embedding_scale", 0.0))
        self.sliding_window = int(m.get("dflash.attention.sliding_window", 0))
        if self.sliding_window > 0:
            self.layer_is_swa = [bool(x) for x in m["dflash.attention.sliding_window_pattern"]]
        else:
            self.layer_is_swa = [False] * self.n_layers
        self.softcap = float(m.get("dflash.final_logit_softcapping", 0.0))
        self.block_size = int(m["dflash.block_size"])
        self.max_draft = self.block_size - 1
        self.target_layers = [int(x) for x in m["dflash.target_layers"]]

        self.token_embd_norm = mx.array(rdr.read_f32("token_embd_norm.weight"), dtype=mx.bfloat16)
        self.output_norm = mx.array(rdr.read_f32("output_norm.weight"), dtype=mx.bfloat16)
        self.mask_embd = mx.array(rdr.read_f32("mask_embd.weight"), dtype=mx.bfloat16)  # (max_draft, D)
        self.markov_ctx_mix = mx.array(rdr.read_f32("markov_ctx_mix.weight"), dtype=mx.float32)  # (4,)
        self.markov_ctx_norm = mx.array(rdr.read_f32("markov_ctx_norm.weight"), dtype=mx.bfloat16)

        w1 = rdr.read_f32("markov_w1.weight")  # (V, R)
        self.vocab_size, self.markov_rank = w1.shape
        self.w1_w, self.w1_s, self.w1_b = _quantize_mat(w1, markov_bits, group_size)
        del w1

        w2 = rdr.read_f32("markov_w2.weight")  # (V, R)
        self.w2_w, self.w2_s, self.w2_b = _quantize_mat(w2, markov_bits, group_size)
        del w2

        if "markov_w2.bias" in rdr.tensors:
            self.w2_bias = mx.array(rdr.read_f32("markov_w2.bias"), dtype=mx.float32)
        else:
            self.w2_bias = None

        jp = rdr.read_f32("joint_proj.weight")  # (3*R, 2*R + 2*D)
        self.jp_w, self.jp_s, self.jp_b = _quantize_mat(jp, bits, group_size)
        del jp
        self.jp_bias = mx.array(rdr.read_f32("joint_proj.bias"), dtype=mx.float32)

        self.layers = [DSparkLayer(rdr, il, bits, group_size) for il in range(self.n_layers)]
        rdr.close()

        mx.eval(
            self.token_embd_norm, self.output_norm, self.mask_embd,
            self.markov_ctx_mix, self.markov_ctx_norm, self.jp_bias,
            *([self.w2_bias] if self.w2_bias is not None else []),
        )
        self._compiled_markov = mx.compile(self._markov_step_impl)
        self._compiled_markov_sub = mx.compile(self._markov_step_shortlist_impl)
        self._compiled_post = [mx.compile(self._make_post_fn(lw)) for lw in self.layers]
        self._compiled_pre = [mx.compile(self._make_pre_fn(lw)) for lw in self.layers]
        self._compiled_inject: dict[int, Any] = {}
        self.load_s = time.perf_counter() - t0

    def _make_pre_fn(self, lw: DSparkLayer):
        def _fn(x: mx.array):
            L = x.shape[1]
            xn = mx.fast.rms_norm(x, lw.attn_norm, self.eps)
            qkv = mx.quantized_matmul(
                xn, lw.qkv_w, lw.qkv_s, lw.qkv_b,
                transpose=True, group_size=self.gs, bits=self.bits,
            )
            q = mx.fast.rms_norm(
                qkv[..., : lw.q_dim].reshape(1, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3),
                lw.q_norm, self.eps,
            )
            kb = mx.fast.rms_norm(
                qkv[..., lw.q_dim : lw.q_dim + lw.kv_dim].reshape(1, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3),
                lw.k_norm, self.eps,
            )
            vb = qkv[..., lw.q_dim + lw.kv_dim :].reshape(1, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            return q, kb, vb
        return _fn

    def _make_post_fn(self, lw: DSparkLayer):
        def _fn(x: mx.array, ao: mx.array):
            L = x.shape[1]
            ao = ao.transpose(0, 2, 1, 3).reshape(1, L, lw.q_dim)
            ao = mx.quantized_matmul(
                ao, lw.wo_w, lw.wo_s, lw.wo_b,
                transpose=True, group_size=self.gs, bits=self.bits,
            )
            x = x + ao
            fn = mx.fast.rms_norm(x, lw.ffn_norm, self.eps)
            gu = mx.quantized_matmul(
                fn, lw.gu_w, lw.gu_s, lw.gu_b,
                transpose=True, group_size=self.gs, bits=self.bits,
            )
            g = gu[..., : lw.ff_dim].astype(mx.float32)
            u = gu[..., lw.ff_dim :].astype(mx.float32)
            act = (g * mx.sigmoid(g) * u).astype(mx.bfloat16)
            ffn = mx.quantized_matmul(
                act, lw.dn_w, lw.dn_s, lw.dn_b,
                transpose=True, group_size=self.gs, bits=self.bits,
            )
            return x + ffn
        return _fn

    def make_state(self, max_ctx: int) -> DSparkState:
        return DSparkState(self.n_layers, self.n_kv_heads, self.head_dim, self.hidden_size, max_ctx)

    def _w1_row(self, tok_id: mx.array) -> mx.array:
        """Dequantize 1 row of markov_w1 (tok_id: (1,) int32 -> (1, R) bf16)."""
        w_r = self.w1_w[tok_id]  # (1, R_packed)
        s_r = self.w1_s[tok_id]
        b_r = self.w1_b[tok_id]
        return mx.dequantize(w_r, s_r, b_r, group_size=self.gs, bits=self.markov_bits).astype(mx.bfloat16)

    def inject_taps(self, state: DSparkState, taps: mx.array) -> None:
        """Inject `taps: (4, 1, L_new, D)` f32 at positions `state.n_ctx .. state.n_ctx + L_new - 1`."""
        L_new = taps.shape[2]
        if L_new == 0:
            return
        start_pos = state.n_ctx
        pos_arr = mx.array([start_pos], dtype=mx.int32)

        # Pop refs for in-place slice_update donation
        ck_in, cv_in = state.ctx_k, state.ctx_v
        state.ctx_k, state.ctx_v = [], []
        new_ck, new_cv = [], []

        for il, lw in enumerate(self.layers):
            # Mix 4 taps -> (1, L_new, D)
            mix_w = lw.ctx_mix[:, None, None, None]  # (4, 1, 1, 1)
            c = mx.sum(taps * mix_w, axis=0)  # (1, L_new, D) f32
            c = mx.fast.rms_norm(c.astype(mx.bfloat16), lw.ctx_norm, self.eps)
            kvc = mx.quantized_matmul(
                c, lw.kvc_w, lw.kvc_s, lw.kvc_b,
                transpose=True, group_size=self.gs, bits=self.bits,
            )
            k = kvc[..., : lw.kv_dim].reshape(1, L_new, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = kvc[..., lw.kv_dim :].reshape(1, L_new, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(k, lw.k_ctx_norm, self.eps)
            k = mx.fast.rope(
                k, dims=self.rope_dim, traditional=False,
                base=self.rope_theta, scale=1.0, offset=start_pos,
            )
            new_ck.append(mx.slice_update(ck_in[il], k, pos_arr, axes=(2,)))
            new_cv.append(mx.slice_update(cv_in[il], v, pos_arr, axes=(2,)))

        del ck_in, cv_in
        # Markov context vector only needed for the newest committed position!
        last_taps = taps[:, :, -1:, :]  # (4, 1, 1, D)
        f_mix = mx.sum(last_taps * self.markov_ctx_mix[:, None, None, None], axis=0)[:, 0, :]  # (1, D) f32
        state.last_f_rnn = mx.fast.rms_norm(f_mix.astype(mx.bfloat16), self.markov_ctx_norm, self.eps)
        state.ctx_k = new_ck
        state.ctx_v = new_cv
        state.n_ctx = start_pos + L_new

    def _block_hidden_and_base(self, state: DSparkState, anchor_tok: int, k: int) -> tuple[mx.array, mx.array]:
        """Run 3-layer DSpark backbone on [anchor, mask_0..mask_{k-1}] + 1 batched target lm_head call.
        Uses in-place slice_update at offset `state.n_ctx` (zero KV copy!).
        Returns (h_draft (k, D) bf16, base_logits (k, V) bf16)."""
        n = state.n_ctx
        L = k + 1
        pos_n = mx.array([n], dtype=mx.int32)
        raw_emb = self.target.embed_tokens(mx.array([[anchor_tok]], dtype=mx.int32))  # (1, 1, D) bf16
        a = mx.fast.rms_norm(raw_emb, self.token_embd_norm, self.eps)
        x = mx.concatenate([a, self.mask_embd[:k][None, :, :]], axis=1)  # (1, L, D) bf16
        if self.embedding_scale != 0.0:
            x = (x.astype(mx.float32) * self.embedding_scale).astype(mx.bfloat16)

        ck_in, cv_in = state.ctx_k, state.ctx_v
        state.ctx_k, state.ctx_v = [], []
        new_ck, new_cv = [], []

        for il in range(self.n_layers):
            q, kb, vb = self._compiled_pre[il](x)
            q = mx.fast.rope(q, dims=self.rope_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=n)
            kb = mx.fast.rope(kb, dims=self.rope_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=n)

            # Write draft block [n : n+L] in-place (n_ctx stays unchanged so next inject_taps overwrites it!)
            ck_il = mx.slice_update(ck_in[il], kb, pos_n, axes=(2,))
            cv_il = mx.slice_update(cv_in[il], vb, pos_n, axes=(2,))
            new_ck.append(ck_il)
            new_cv.append(cv_il)

            if self.layer_is_swa[il] and self.sliding_window > 0 and n >= self.sliding_window:
                c_start = n - self.sliding_window + 1
            else:
                c_start = 0
            k_all = ck_il[:, :, c_start : n + L, :]
            v_all = cv_il[:, :, c_start : n + L, :]
            ao = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.attn_scale)
            x = self._compiled_post[il](x, ao)

        del ck_in, cv_in
        state.ctx_k, state.ctx_v = new_ck, new_cv

        h_draft = mx.fast.rms_norm(x[:, 1:, :], self.output_norm, self.eps)[0]  # (k, D) bf16
        # Batch target lm_head ONCE across all k draft slots!
        base_lg = mx.quantized_matmul(
            h_draft, self.target.head_w, self.target.head_s, self.target.head_b,
            transpose=True, group_size=self.target.head_gs, bits=self.target.head_bits,
        )[..., : self.vocab_size]  # (k, V) bf16
        return h_draft, base_lg

    def _markov_step_shortlist_impl(
        self,
        s: mx.array,         # (1, R) f32
        prev_tok: mx.array,  # (1,) int32
        h_j: mx.array,       # (1, D) bf16
        f_rnn: mx.array,     # (1, D) bf16
        base_sub: mx.array,  # (1, S) bf16
        cand_ids: mx.array,  # (S,) int32
    ) -> tuple[mx.array, mx.array, mx.array]:
        R = self.markov_rank
        w1p = self._w1_row(prev_tok)  # (1, R) bf16
        joint = mx.concatenate([s.astype(mx.bfloat16), w1p, h_j, f_rnn], axis=-1)
        j = mx.quantized_matmul(
            joint, self.jp_w, self.jp_s, self.jp_b,
            transpose=True, group_size=self.gs, bits=self.bits,
        ).astype(mx.float32) + self.jp_bias
        gate = mx.sigmoid(j[:, :R])
        cand = mx.tanh(j[:, R : 2 * R])
        s_new = cand + gate * (s - cand)
        m_act = mx.tanh(j[:, 2 * R : 3 * R]).astype(mx.bfloat16)
        w2_w_s = self.w2_w[cand_ids]
        w2_s_s = self.w2_s[cand_ids]
        w2_b_s = self.w2_b[cand_ids]
        delta = mx.quantized_matmul(
            m_act, w2_w_s, w2_s_s, w2_b_s,
            transpose=True, group_size=self.gs, bits=self.markov_bits,
        ).astype(mx.float32)
        col = base_sub.astype(mx.float32) + delta
        if self.w2_bias is not None:
            col = col + self.w2_bias[cand_ids]
        if self.softcap > 0.0:
            col = mx.tanh(col * (1.0 / self.softcap)) * self.softcap
        loc = mx.argmax(col, axis=-1).astype(mx.int32)  # (1,)
        tok = cand_ids[loc]  # (1,)
        mx_v = mx.max(col, axis=-1, keepdims=True)
        conf = mx.exp(mx_v[:, 0] - mx.logsumexp(col, axis=-1))  # (1,)
        return s_new, tok, conf

    def _markov_step_impl(
        self,
        s: mx.array,        # (1, R) f32
        prev_tok: mx.array, # (1,) int32
        h_j: mx.array,      # (1, D) bf16
        f_rnn: mx.array,    # (1, D) bf16
        base_j: mx.array,   # (1, V) bf16
    ) -> tuple[mx.array, mx.array, mx.array]:
        R = self.markov_rank
        w1p = self._w1_row(prev_tok)  # (1, R) bf16
        joint = mx.concatenate([s.astype(mx.bfloat16), w1p, h_j, f_rnn], axis=-1)
        j = mx.quantized_matmul(
            joint, self.jp_w, self.jp_s, self.jp_b,
            transpose=True, group_size=self.gs, bits=self.bits,
        ).astype(mx.float32) + self.jp_bias
        gate = mx.sigmoid(j[:, :R])
        cand = mx.tanh(j[:, R : 2 * R])
        s_new = cand + gate * (s - cand)
        m_act = mx.tanh(j[:, 2 * R : 3 * R]).astype(mx.bfloat16)
        delta = mx.quantized_matmul(
            m_act, self.w2_w, self.w2_s, self.w2_b,
            transpose=True, group_size=self.gs, bits=self.markov_bits,
        ).astype(mx.float32)
        col = base_j.astype(mx.float32) + delta
        if self.w2_bias is not None:
            col = col + self.w2_bias
        if self.softcap > 0.0:
            col = mx.tanh(col * (1.0 / self.softcap)) * self.softcap
        tok = mx.argmax(col, axis=-1).astype(mx.int32)  # (1,)
        mx_v = mx.max(col, axis=-1, keepdims=True)
        conf = mx.exp(mx_v[:, 0] - mx.logsumexp(col, axis=-1))  # (1,)
        return s_new, tok, conf

    def draft(
        self,
        state: DSparkState,
        anchor_tok: int,
        k: int = 7,
        gate0: float = 0.0,
        gate: float = 0.0,
        min_draft: int = 1,
        use_dp: bool = True,
        cost_table: tuple[float, ...] = (17.2, 24.5, 30.5, 36.0, 41.5, 47.0, 52.5, 58.0),
        draft_ms: float = 3.0,
        conf_power: float = 1.65,
        shortlist: int = 0,
    ) -> tuple[list[int], list[float]]:
        """Draft up to `k` tokens in ONE GPU graph (zero mid-loop syncs!), then pick optimal length."""
        k = min(k, self.max_draft)
        h_draft, base_lg = self._block_hidden_and_base(state, anchor_tok, k)
        s = mx.zeros((1, self.markov_rank), dtype=mx.float32)
        prev = mx.array([anchor_tok], dtype=mx.int32)
        f_rnn = state.last_f_rnn

        toks_arr = []
        confs_arr = []
        if 0 < shortlist < self.vocab_size:
            # Top-S shortlist from base_lg avoids reading all 131K rows of markov_w2 k times!
            cands = mx.argpartition(-base_lg, kth=shortlist, axis=-1)[:, :shortlist].astype(mx.int32)  # (k, S)
            base_sub = mx.take_along_axis(base_lg, cands, axis=-1)  # (k, S)
            for j in range(k):
                s, prev, conf = self._compiled_markov_sub(
                    s, prev, h_draft[j : j + 1], f_rnn, base_sub[j : j + 1], cands[j],
                )
                toks_arr.append(prev)
                confs_arr.append(conf)
        else:
            for j in range(k):
                s, prev, conf = self._compiled_markov(s, prev, h_draft[j : j + 1], f_rnn, base_lg[j : j + 1])
                toks_arr.append(prev)
                confs_arr.append(conf)
        all_t = mx.concatenate(toks_arr, axis=0)
        all_c = mx.concatenate(confs_arr, axis=0)
        mx.eval(all_t, all_c)
        raw_t = [int(x) for x in all_t.tolist()]
        raw_c = [float(x) for x in all_c.tolist()]

        if use_dp:
            # Exact expected throughput maximizer: m* = argmax_m E[toks(m)] / (draft_ms + C(m+1))
            best_m = 0
            best_rate = 1.0 / (draft_ms + cost_table[0])
            exp_toks = 1.0
            prod_p = 1.0
            for j, c_val in enumerate(raw_c):
                p_j = c_val ** conf_power if conf_power != 1.0 else c_val
                prod_p *= p_j
                exp_toks += prod_p
                m = j + 1
                c_step = cost_table[m] if m < len(cost_table) else (cost_table[-1] + 6.5 * (m - len(cost_table) + 1))
                rate = exp_toks / (draft_ms + c_step)
                if rate > best_rate:
                    best_rate = rate
                    best_m = m
            return raw_t[:best_m], raw_c[:best_m]

        if gate0 <= 0.0 and gate <= 0.0:
            return raw_t, raw_c

        out_toks: list[int] = []
        out_confs: list[float] = []
        for j, (t_val, c_val) in enumerate(zip(raw_t, raw_c)):
            if j == 0 and c_val < gate0:
                return [], []
            if j >= min_draft and c_val < gate:
                break
            out_toks.append(t_val)
            out_confs.append(c_val)
        return out_toks, out_confs


# ---------------------------------------------------------------------------
# 0.01 ms N-gram / Suffix Drafter (scales draft length with match confidence!)
# ---------------------------------------------------------------------------
class SuffixDrafter:
    def __init__(self, min_ngram: int = 4, max_draft: int = 7):
        self.min_ngram = min_ngram
        self.max_draft = max_draft
        self.tokens: list[int] = []
        self.idx6: dict[tuple[int, ...], int] = {}
        self.idx5: dict[tuple[int, ...], int] = {}
        self.idx4: dict[tuple[int, ...], int] = {}

    def feed(self, toks: list[int]) -> None:
        for t in toks:
            pos = len(self.tokens)
            self.tokens.append(t)
            if pos >= 6:
                self.idx6[tuple(self.tokens[pos - 6 : pos])] = pos
            if pos >= 5:
                self.idx5[tuple(self.tokens[pos - 5 : pos])] = pos
            if pos >= 4:
                self.idx4[tuple(self.tokens[pos - 4 : pos])] = pos

    def draft(self, max_k: int) -> list[int]:
        L = len(self.tokens)
        for n, idx, cap_k in ((6, self.idx6, self.max_draft), (5, self.idx5, 5), (4, self.idx4, 4)):
            if n < self.min_ngram or L < n:
                continue
            mp = idx.get(tuple(self.tokens[-n:]))
            if mp is not None and mp < L:
                k = min(max_k, cap_k, L - mp)
                if k > 0:
                    return self.tokens[mp : mp + k]
        return []


# ---------------------------------------------------------------------------
# Speculative generation loop (exact greedy parity!)
# ---------------------------------------------------------------------------
def generate_speculative(
    target: FastInkling2Model,
    drafter: FastDSparkDrafter | None,
    prompt_tokens: list[int],
    *,
    max_tokens: int = 128,
    prefill_step: int = 256,
    max_draft: int = 5,
    gate0: float = 0.0,
    gate: float = 0.0,
    min_draft: int = 1,
    use_suffix: bool = True,
    suffix_ngram: int = 4,
    max_ctx: int | None = None,
    shortlist: int = 0,
    cost_table: tuple[float, ...] | None = None,
    draft_ms: float = 3.0,
) -> tuple[list[int], dict[str, Any]]:
    cap = max_ctx or max(2048, len(prompt_tokens) + max_tokens + max_draft + 32)
    cache = target.make_cache(batch_size=1, max_ctx=cap)
    dstate = drafter.make_state(max_ctx=cap) if drafter is not None else None
    suffix = SuffixDrafter(min_ngram=suffix_ngram, max_draft=max_draft) if use_suffix else None
    if suffix is not None:
        suffix.feed(prompt_tokens)

    t0 = time.perf_counter()
    last_lg, p_taps, _ = target.prefill(
        prompt_tokens, cache, step_size=prefill_step, return_taps=(drafter is not None),
    )
    first_tok = mx.argmax(last_lg[:, -1, :], axis=-1).astype(mx.int32)
    if drafter is not None:
        drafter.inject_taps(dstate, p_taps)
        mx.eval(first_tok, *dstate.ctx_k, *dstate.ctx_v, dstate.last_f_rnn)
    else:
        mx.eval(first_tok)
    prefill_s = time.perf_counter() - t0

    anchor = int(first_tok.item())
    out_ids: list[int] = [anchor]
    if suffix is not None:
        suffix.feed([anchor])

    t_dec0 = time.perf_counter()
    draft_s = 0.0
    verify_s = 0.0
    inject_s = 0.0
    n_verify_steps = 0
    n_plain_steps = 0
    n_suffix_hits = 0
    n_drafted = 0
    n_accepted = 0
    hist = [0] * (max_draft + 2)
    skip_dspark = 0
    zero_streak = 0

    while len(out_ids) < max_tokens:
        rem = max_tokens - len(out_ids)
        k_lim = min(max_draft, rem - 1) if rem > 1 else 0

        # 1. Propose draft tokens: try 0.01ms suffix match first, else DSpark (with adaptive backoff on high-entropy prose)
        drafts: list[int] = []
        used_suffix = False
        if k_lim > 0 and suffix is not None:
            drafts = suffix.draft(k_lim)
            if drafts:
                used_suffix = True
                n_suffix_hits += 1

        if k_lim > 0 and not drafts and drafter is not None:
            if skip_dspark > 0:
                skip_dspark -= 1
            else:
                td0 = time.perf_counter()
                draft_kw: dict[str, Any] = dict(
                    k=k_lim, gate0=gate0, gate=gate, min_draft=min_draft,
                    shortlist=shortlist, draft_ms=draft_ms,
                )
                if cost_table is not None:
                    draft_kw["cost_table"] = cost_table
                drafts, _ = drafter.draft(dstate, anchor, **draft_kw)
                draft_s += time.perf_counter() - td0
                if not drafts:
                    zero_streak += 1
                    skip_dspark = min((1 << zero_streak) - 1, 6)

        if not drafts:
            # Plain L=1 target step (also injects tap if drafter is active!)
            tv0 = time.perf_counter()
            need_taps = (drafter is not None) and (len(out_ids) + 1 < max_tokens)
            pred, tp, _ = target.decode_step(
                mx.array([[anchor]], dtype=mx.int32), cache,
                return_taps=need_taps, greedy_only=True, record_conv_hist=False,
            )
            if need_taps:
                drafter.inject_taps(dstate, tp)
                mx.async_eval(*dstate.ctx_k, *dstate.ctx_v, dstate.last_f_rnn)
            mx.eval(pred)
            verify_s += time.perf_counter() - tv0
            n_plain_steps += 1
            anchor = int(pred[0, 0].item())
            out_ids.append(anchor)
            if suffix is not None:
                suffix.feed([anchor])
            continue

        # 2. Target verifies [anchor, d_0, ..., d_{k-1}] in ONE batched decode_step!
        k = len(drafts)
        start_offset = cache.offset
        block_in = mx.array([[anchor] + drafts], dtype=mx.int32)
        tv0 = time.perf_counter()
        preds, tp, chists = target.decode_step(
            block_in, cache,
            return_taps=(drafter is not None), greedy_only=True, record_conv_hist=True,
        )
        mx.eval(preds)
        pred_list = [int(x) for x in preds[0].tolist()]
        verify_s += time.perf_counter() - tv0

        # Greedy accept: pred_list[j] is target's prediction AFTER block_in[j]
        acc = 0
        for j in range(k):
            if pred_list[j] == drafts[j]:
                acc += 1
            else:
                break
        if acc > 0:
            zero_streak = 0
        elif not used_suffix:
            zero_streak += 1
            skip_dspark = min((1 << zero_streak) - 1, 6)
        next_tok = pred_list[acc]
        committed_new = drafts[:acc] + [next_tok]
        n_commit = acc + 1  # number of input slots in block_in that are now committed in target cache!

        # Exact rollback of KV offset & conv states to start_offset + n_commit
        target.commit_verify_conv(cache, chists, n_commit, start_offset)
        del chists

        # Inject accepted target taps into DSpark cache asynchronously (zero CPU stall!)
        if drafter is not None and len(out_ids) + len(committed_new) < max_tokens:
            ti0 = time.perf_counter()
            drafter.inject_taps(dstate, tp[:, :, :n_commit, :])
            mx.async_eval(*dstate.ctx_k, *dstate.ctx_v, dstate.last_f_rnn)
            inject_s += time.perf_counter() - ti0

        out_ids.extend(committed_new)
        if suffix is not None:
            suffix.feed(committed_new)
        anchor = next_tok

        n_verify_steps += 1
        n_drafted += k
        n_accepted += acc
        hist[min(acc, len(hist) - 1)] += 1

    decode_s = time.perf_counter() - t_dec0
    out_ids = out_ids[:max_tokens]
    gen_n = max(len(out_ids) - 1, 0)
    return out_ids, {
        "prompt_tokens": len(prompt_tokens),
        "generated_tokens": len(out_ids),
        "prefill_s": prefill_s,
        "prefill_tps": len(prompt_tokens) / max(prefill_s, 1e-9),
        "decode_s": decode_s,
        "decode_tps": gen_n / max(decode_s, 1e-9),
        "draft_s": draft_s,
        "verify_s": verify_s,
        "inject_s": inject_s,
        "verify_steps": n_verify_steps,
        "plain_steps": n_plain_steps,
        "suffix_hits": n_suffix_hits,
        "drafted": n_drafted,
        "accepted": n_accepted,
        "mean_acc_len": (n_accepted + n_verify_steps) / max(n_verify_steps, 1),
        "hist": hist[: max_draft + 1],
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/mlx-models/Inkling-2-Mini-Base-3bit-mlx"))
    ap.add_argument("--dspark", default=os.path.expanduser("~/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf"))
    ap.add_argument("--attn-bits", type=int, default=None)
    ap.add_argument("--lm-head-bits", type=int, default=None)
    ap.add_argument("--dspark-bits", type=int, default=4)
    ap.add_argument("--markov-bits", type=int, default=4)
    ap.add_argument("--shortlist", type=int, default=0)
    ap.add_argument("--max-draft", type=int, default=7)
    ap.add_argument("--gate0", type=float, default=0.55)
    ap.add_argument("--gate", type=float, default=0.50)
    ap.add_argument("--no-suffix", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    eng = FastInkling2Model(args.model, attn_bits=args.attn_bits, lm_head_bits=args.lm_head_bits, compile_decode=True)
    print(f"Target loaded in {eng.load_s:.2f}s | active={mx.get_active_memory()/1e9:.3f} GB | wired={_wired_gib():.2f} GiB", flush=True)
    dsp = FastDSparkDrafter(args.dspark, eng, bits=args.dspark_bits, markov_bits=args.markov_bits)
    print(f"DSpark loaded in {dsp.load_s:.2f}s | active={mx.get_active_memory()/1e9:.3f} GB | wired={_wired_gib():.2f} GiB", flush=True)

    ids = np.load(os.path.expanduser("~/ink2b/work/eval_neutral.txt.tokens.npy"))
    code_prompt = eng.tokenizer.encode(
        "```python\ndef quicksort(arr: list[int]) -> list[int]:\n"
        "    \"\"\"Return a new sorted list using quicksort.\"\"\"\n"
    )
    rag_prompt = eng.tokenizer.encode(
        "Document: The Apollo 11 mission landed the first humans on the Moon on July 20, 1969. "
        "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle "
        "at Tranquility Base, while Michael Collins piloted the Command Module Columbia in lunar orbit.\n"
        "Summary: The Apollo 11 mission landed"
    )
    prompts = [
        ("short_fact", eng.tokenizer.encode("The capital of France is")),
        ("prose_512", ids[5000:5512].tolist()),
        ("python_code", code_prompt),
        ("rag_copy", rag_prompt),
    ]

    # Pre-compile all decode/verify shapes L=1..max_draft+1 AND measure true cost_table on this box!
    c_warm = eng.make_cache(batch_size=1, max_ctx=2048)
    # Use realistic distinct tokens for cost measurement so expert overlap reflects real prose
    meas_costs: list[float] = []
    for L_w in range(1, args.max_draft + 2):
        tok_w = mx.array([ids[1000 : 1000 + L_w].tolist()], dtype=mx.int32)
        for rep in range(4):
            c_warm.offset = 64
            t_m0 = time.perf_counter()
            if L_w == 1:
                o, tp, _ = eng.decode_step(tok_w, c_warm, return_taps=True, greedy_only=True, record_conv_hist=False)
                mx.eval(o, tp)
            else:
                o, tp, ch = eng.decode_step(tok_w, c_warm, return_taps=True, greedy_only=True, record_conv_hist=True)
                mx.eval(o, tp)
            dt_m = (time.perf_counter() - t_m0) * 1e3
            if rep == 3:
                meas_costs.append(dt_m)
        if L_w == 1:
            c_warm.offset = 64
            o, _, _ = eng.decode_step(tok_w, c_warm, return_taps=False, greedy_only=True, record_conv_hist=False)
            mx.eval(o)
    del c_warm
    mx.clear_cache()
    cost_table = tuple(round(c, 2) for c in meas_costs)
    print(f"Calibrated cost_table (L=1..{args.max_draft+1} ms): {cost_table}", flush=True)

    for name, p in prompts:
        # Plain reference (for exact greedy parity check!)
        ref_toks, st_ref = eng.generate_greedy(p, max_tokens=args.max_tokens, prefill_step=256)
        mx.clear_cache()

        # Warmup speculative
        generate_speculative(
            eng, dsp, p, max_tokens=16, max_draft=args.max_draft, prefill_step=256,
            gate0=args.gate0, gate=args.gate, use_suffix=not args.no_suffix,
            shortlist=args.shortlist, cost_table=cost_table,
        )
        mx.clear_cache()

        # Timed speculative
        spec_toks, st_sp = generate_speculative(
            eng, dsp, p, max_tokens=args.max_tokens, max_draft=args.max_draft, prefill_step=256,
            gate0=args.gate0, gate=args.gate, use_suffix=not args.no_suffix,
            shortlist=args.shortlist, cost_table=cost_table,
        )
        match = (spec_toks == ref_toks)
        mismatch_at = next((i for i, (a, b) in enumerate(zip(spec_toks, ref_toks)) if a != b), -1)
        print(
            f"{name:12s}: plain={st_ref['decode_tps']:5.2f}  spec={st_sp['decode_tps']:6.2f} tok/s "
            f"({st_sp['decode_tps']/max(st_ref['decode_tps'],1e-9):.2f}x plain, {st_sp['decode_tps']/20.13:.2f}x vs base) | "
            f"parity={'EXACT' if match else f'DIFF@{mismatch_at}'} | "
            f"mean_len={st_sp['mean_acc_len']:.2f} v={st_sp['verify_steps']} p={st_sp['plain_steps']} suf={st_sp['suffix_hits']} | "
            f"draft={st_sp['draft_s']*1e3:.0f}ms ver={st_sp['verify_s']*1e3:.0f}ms inj={st_sp['inject_s']*1e3:.0f}ms | "
            f"wired={_wired_gib():.2f} GiB",
            flush=True,
        )
        mx.clear_cache()


if __name__ == "__main__":
    main()
