"""Affine quantizers that write MLX's packed layout.

MLX stores an affine weight as codes in [0, 2^bits), one scale and one bias per
`group_size` inputs, and rebuilds it as scale * code + bias. `mx.quantize` picks
the scale and bias from the min and max of each group and rounds to nearest.
The two quantizers here keep that storage format and choose better numbers:

- `fit_affine` searches the clipping range and then alternates rounding with a
  least squares refit of scale and bias.
- `gptq` also feeds each column's rounding error forward into the columns not
  yet rounded, weighted by the second moments of the layer's real inputs
  (Frantar et al., GPTQ/OPTQ). The error that matters is the error of the
  layer's output, and this is the part that min/max rounding ignores.
"""

import math

import mlx.core as mx
import numpy as np

try:
    from scipy.linalg.lapack import dtrtri
except Exception:  # scipy is optional
    dtrtri = None


def pack_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """uint8 codes [..., n] to MLX's uint32 words [..., n * bits / 32]."""
    lead, n = codes.shape[:-1], codes.shape[-1]
    assert (n * bits) % 32 == 0
    b = np.unpackbits(codes[..., None], axis=-1, bitorder="little")[..., :bits]
    b = b.reshape(*lead, n * bits)
    packed = np.packbits(b, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view(np.uint32)


def pack_codes_mx(codes: mx.array, bits: int) -> mx.array:
    """The same packing on the GPU. Codes of `bits` bits fill a little-endian
    bit stream that is cut into uint32 words."""
    period = math.lcm(bits, 32) // bits
    lead, n = codes.shape[:-1], codes.shape[-1]
    assert n % period == 0
    q = codes.astype(mx.uint32).reshape(*lead, n // period, period)
    words = []
    for k in range(period * bits // 32):
        acc = None
        for i in range(period):
            lo = i * bits - 32 * k
            if lo <= -bits or lo >= 32:
                continue
            term = mx.left_shift(q[..., i], lo) if lo >= 0 else mx.right_shift(q[..., i], -lo)
            acc = term if acc is None else mx.bitwise_or(acc, term)
        words.append(acc)
    return mx.stack(words, axis=-1).reshape(*lead, n * bits // 32)


def _round_codes(w, s, b, levels):
    return mx.clip(mx.round((w - b) / s), 0, levels)


def _stored(x, dtype):
    """x as float32 after a round trip through the dtype it is saved in."""
    return x.astype(dtype).astype(mx.float32)


def fit_affine(w: mx.array, weight: mx.array | None, bits: int, iters: int = 3, store=mx.bfloat16):
    """Scale and bias per group for w [..., g]. `weight` scales each column's
    squared error and broadcasts against w. Returns s, b of shape [..., 1],
    already rounded to the `store` dtype a saved model holds them in."""
    levels = float(2**bits - 1)
    if weight is None:
        weight = mx.ones((1,) * (w.ndim - 1) + (w.shape[-1],))
    lo, hi = w.min(axis=-1, keepdims=True), w.max(axis=-1, keepdims=True)
    mid, half = (lo + hi) / 2, mx.maximum((hi - lo) / 2, 1e-12)

    def err(s, b):
        d = w - (_round_codes(w, s, b, levels) * s + b)
        return (weight * d * d).sum(axis=-1, keepdims=True)

    best = None
    for c in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        s = _stored(2 * half * c / levels, store)
        s = mx.maximum(s, 1e-7)
        b = _stored(mid - half * c, store)
        e = err(s, b)
        if best is None:
            best = (e, s, b)
        else:
            take = e < best[0]
            best = (mx.where(take, e, best[0]), mx.where(take, s, best[1]), mx.where(take, b, best[2]))
    e0, s, b = best
    sd = mx.broadcast_to(weight, w.shape).sum(axis=-1, keepdims=True)
    for _ in range(iters):
        q = _round_codes(w, s, b, levels)
        sq = (weight * q).sum(axis=-1, keepdims=True)
        sqq = (weight * q * q).sum(axis=-1, keepdims=True)
        sw = (weight * w).sum(axis=-1, keepdims=True)
        sqw = (weight * q * w).sum(axis=-1, keepdims=True)
        det = sd * sqq - sq * sq
        ok = det > 1e-9 * mx.maximum(sd * sqq, 1e-30)
        s2 = mx.where(ok, (sd * sqw - sq * sw) / mx.where(ok, det, 1.0), s)
        b2 = mx.where(ok, (sqq * sw - sq * sqw) / mx.where(ok, det, 1.0), b)
        s2, b2 = _stored(s2, store), _stored(b2, store)
        ok = ok & (s2 > 1e-7)
        s2, b2 = mx.where(ok, s2, s), mx.where(ok, b2, b)
        e2 = err(s2, b2)
        take = e2 < e0
        e0, s, b = mx.where(take, e2, e0), mx.where(take, s2, s), mx.where(take, b2, b)
    return s, b


def rtn(w: mx.array, bits: int, group: int, fit: bool = True, store=mx.bfloat16):
    """Round to nearest with fitted scale and bias. w [..., n]. Returns codes
    (uint8 [..., n]), scales and biases ([..., n / group], float32)."""
    lead, n = w.shape[:-1], w.shape[-1]
    wg = w.reshape(*lead, n // group, group)
    s, b = fit_affine(wg, None, bits, iters=3 if fit else 0, store=store)
    q = _round_codes(wg, s, b, float(2**bits - 1))
    return q.reshape(*lead, n).astype(mx.uint8), s[..., 0], b[..., 0]


def inverse_cholesky_upper(h: np.ndarray) -> np.ndarray:
    """R upper triangular with inv(h) = R^T R, for a stack of SPD matrices."""
    lr = np.linalg.cholesky(h[:, ::-1, ::-1])
    ut = np.ascontiguousarray(lr[:, ::-1, ::-1])  # upper, h = ut ut^T
    if dtrtri is None:
        return np.linalg.inv(ut)
    out = np.empty_like(ut)
    for i in range(ut.shape[0]):
        out[i], info = dtrtri(ut[i], lower=0)
        assert info == 0
    return out


def prepare_hessian(h: mx.array, prior: mx.array | None, prior_weight: float, damp: float) -> mx.array:
    """Mix each expert's second moments [E, n, n] with the layer average, add the
    usual diagonal damping and return the factor `gptq` needs."""
    hn = np.array(h.astype(mx.float32)).astype(np.float64)
    if prior is not None:
        hn += prior_weight * np.array(prior.astype(mx.float32)).astype(np.float64)[None]
    n = hn.shape[-1]
    diag = np.einsum("eii->ei", hn)
    scale = diag.mean(axis=-1)
    scale[scale <= 0] = 1.0
    hn /= scale[:, None, None]
    hn[:, np.arange(n), np.arange(n)] += damp
    return mx.array(inverse_cholesky_upper(hn).astype(np.float32))


def gptq(w: mx.array, u: mx.array, bits: int, group: int):
    """w [E, out, n] float32, u [E, n, n] from `prepare_hessian`. Returns codes
    (uint8 [E, out, n]), scales and biases ([E, out, n / group], float32)."""
    levels = float(2**bits - 1)
    n = w.shape[-1]
    rest = w
    codes, scales, biases = [], [], []
    for i1 in range(0, n, group):
        w1 = rest[:, :, :group]
        ublk = u[:, i1 : i1 + group, i1 : i1 + group]
        d = mx.diagonal(ublk, axis1=1, axis2=2)  # [E, group]
        s, b = fit_affine(w1, (1.0 / (d * d))[:, None, :], bits)
        s, b = s[..., 0], b[..., 0]
        errs, qs = [], []
        for j in range(group):
            col = w1[:, :, j]
            if j:
                done = mx.stack(errs, axis=-1)
                col = col - (done @ ublk[:, :j, j][:, :, None])[..., 0]
            q = mx.clip(mx.round((col - b) / s), 0, levels)
            errs.append((col - (q * s + b)) / d[:, j][:, None])
            qs.append(q)
            if j % 16 == 15:
                mx.eval(errs[-1], qs[-1])
        err = mx.stack(errs, axis=-1)
        if i1 + group < n:
            rest = rest[:, :, group:] - err @ u[:, i1 : i1 + group, i1 + group :]
        q = mx.stack(qs, axis=-1).astype(mx.uint8)
        mx.eval(rest, q, s, b)
        codes.append(q)
        scales.append(s)
        biases.append(b)
    return mx.concatenate(codes, axis=-1), mx.stack(scales, axis=-1), mx.stack(biases, axis=-1)


def gptq_static(w: mx.array, u: mx.array, s_cols: mx.array, b_cols: mx.array, bits: int, block: int = 128):
    """Error feedback with a given scale and bias for every column. All inputs
    are in processing order: w, s_cols, b_cols [E, out, n], u [E, n, n].
    Returns float codes [E, out, n] in the same order."""
    levels = float(2**bits - 1)
    n = w.shape[-1]
    rest, codes = w, []
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        w1 = rest[:, :, : i2 - i1]
        ublk = u[:, i1:i2, i1:i2]
        d = mx.diagonal(ublk, axis1=1, axis2=2)
        errs, qs = [], []
        for j in range(i2 - i1):
            col = w1[:, :, j]
            if j:
                col = col - (mx.stack(errs, axis=-1) @ ublk[:, :j, j][:, :, None])[..., 0]
            s, b = s_cols[:, :, i1 + j], b_cols[:, :, i1 + j]
            q = mx.clip(mx.round((col - b) / s), 0, levels)
            errs.append((col - (q * s + b)) / d[:, j][:, None])
            qs.append(q)
            if j % 16 == 15:
                mx.eval(errs[-1], qs[-1])
        if i2 < n:
            rest = rest[:, :, i2 - i1 :] - mx.stack(errs, axis=-1) @ u[:, i1:i2, i2:]
        q = mx.stack(qs, axis=-1)
        mx.eval(rest, q)
        codes.append(q)
    return mx.concatenate(codes, axis=-1)


def gptq_refit(w: mx.array, h: mx.array, bits: int, group: int, rounds: int = 2, damp: float = 0.01,
               act_order: bool = True):
    """Calibrated quantization of w [E, out, n] under second moments h [E, n, n].

    Each round runs error feedback with fixed scales and biases, taking the
    columns with the most input energy first, then refits the scales and biases
    in closed form for the codes it produced. Returns codes (uint8), scales,
    biases and the relative loss tr(dW h dW^T) / tr(W h W^T)."""
    e, o, n = w.shape
    hn = np.array(h).astype(np.float64)
    diag = np.einsum("eii->ei", hn)
    scale = diag.mean(axis=-1)
    scale[scale <= 0] = 1.0
    hn /= scale[:, None, None]
    perm = np.argsort(-diag, axis=-1, kind="stable") if act_order else np.tile(np.arange(n), (e, 1))
    hp = np.take_along_axis(np.take_along_axis(hn, perm[:, :, None], axis=1), perm[:, None, :], axis=2)
    hp[:, np.arange(n), np.arange(n)] += damp
    u = mx.array(inverse_cholesky_upper(hp).astype(np.float32))
    del hn, hp
    perm_mx = mx.array(perm)[:, None, :]
    inv_mx = mx.array(np.argsort(perm, axis=-1))[:, None, :]
    wp = mx.take_along_axis(w, mx.broadcast_to(perm_mx, w.shape), axis=-1)

    dw = mx.array((diag / scale[:, None]).astype(np.float32)).reshape(e, 1, n // group, group)
    s, b = fit_affine(w.reshape(e, o, n // group, group), mx.maximum(dw, 1e-6), bits)
    s, b = s[..., 0], b[..., 0]
    codes = None
    for _ in range(rounds):
        s_cols = mx.take_along_axis(mx.repeat(s, group, axis=-1), mx.broadcast_to(perm_mx, w.shape), axis=-1)
        b_cols = mx.take_along_axis(mx.repeat(b, group, axis=-1), mx.broadcast_to(perm_mx, w.shape), axis=-1)
        cp = gptq_static(wp, u, s_cols, b_cols, bits)
        codes = mx.take_along_axis(cp, mx.broadcast_to(inv_mx, w.shape), axis=-1).astype(mx.uint8)
        s, b, _, loss = refit_affine(w, codes, s, b, h, group)
        mx.eval(codes, s, b)
    ref = float(((w @ h) * w).sum())
    return codes, s, b, loss / ref if ref else 0.0


def refit_affine(w: mx.array, codes: mx.array, s: mx.array, b: mx.array, h: mx.array, group: int,
                 store=mx.bfloat16):
    """Least squares scale and bias for fixed codes, under the layer's second
    moments h [E, n, n]. With the codes fixed, the rebuilt row is linear in its
    scales and biases, so the output error has a closed form minimum. A row
    keeps its old values when the new ones do not lower its loss.

    w [E, out, n], codes uint8 [E, out, n], s and b [E, out, n / group]."""
    e, o, n = w.shape
    g = n // group
    q = codes.astype(mx.float32)
    qg = q.reshape(e, o, g, group)
    a_qq, a_q1, c_q = [], [], []
    for i in range(g):
        t = q[:, :, i * group : (i + 1) * group] @ h[:, i * group : (i + 1) * group, :]
        tg = t.reshape(e, o, g, group)
        a_qq.append((tg * qg).sum(axis=-1))
        a_q1.append(tg.sum(axis=-1))
        c_q.append((t * w).sum(axis=-1))
        mx.eval(a_qq[-1], a_q1[-1], c_q[-1])
    a_qq, a_q1, c_q = mx.stack(a_qq, axis=2), mx.stack(a_q1, axis=2), mx.stack(c_q, axis=-1)
    a_11 = h.reshape(e, g, group, g, group).sum(axis=(2, 4))
    c_1 = (w @ h).reshape(e, o, g, group).sum(axis=-1)
    a = np.zeros((e, o, 2 * g, 2 * g))
    a[:, :, :g, :g] = np.array(a_qq)
    a[:, :, :g, g:] = np.array(a_q1)
    a[:, :, g:, :g] = np.array(a_q1).swapaxes(-1, -2)
    a[:, :, g:, g:] = np.array(a_11)[:, None]
    c = np.concatenate([np.array(c_q), np.array(c_1)], axis=-1).astype(np.float64)
    ridge = 1e-7 * np.trace(a, axis1=-2, axis2=-1) / (2 * g)
    a[..., np.arange(2 * g), np.arange(2 * g)] += ridge[..., None]
    theta = np.linalg.solve(a, c[..., None])[..., 0]
    s2 = _stored(mx.array(theta[..., :g].astype(np.float32)), store)
    b2 = _stored(mx.array(theta[..., g:].astype(np.float32)), store)
    ok = mx.isfinite(s2) & mx.isfinite(b2) & (s2 > 1e-7)
    s2, b2 = mx.where(ok, s2, s), mx.where(ok, b2, b)

    def loss(ss, bb):
        dw = dequantize_codes(codes, ss, bb, group) - w
        return ((dw @ h) * dw).sum(axis=-1)

    old, new = loss(s, b), loss(s2, b2)
    take = (new < old)[..., None]
    s2, b2 = mx.where(take, s2, s), mx.where(take, b2, b)
    mx.eval(s2, b2)
    return s2, b2, float(old.sum()), float(mx.minimum(old, new).sum())


def dequantize_codes(codes: mx.array, scales: mx.array, biases: mx.array, group: int) -> mx.array:
    lead, n = codes.shape[:-1], codes.shape[-1]
    q = codes.astype(mx.float32).reshape(*lead, n // group, group)
    return (q * scales[..., None] + biases[..., None]).reshape(*lead, n)


def self_test() -> None:
    """The packer and the storage convention must match mx.quantize/dequantize."""
    w = mx.random.normal((3, 8, 256))
    for bits in (2, 3, 4, 5, 6, 8):
        for group in (64, 128):
            wq, s, b = mx.quantize(w, group, bits)
            d = mx.dequantize(wq, s, b, group, bits)
            q = mx.round((d.reshape(3, 8, -1, group) - b[..., None]) / s[..., None])
            q = np.array(q.reshape(3, 8, 256)).astype(np.uint8)
            assert np.array_equal(pack_codes(q, bits), np.array(wq)), (bits, group)
            assert np.array_equal(np.array(pack_codes_mx(mx.array(q), bits)), np.array(wq)), (bits, group)
            c, s2, b2 = rtn(w, bits, group)
            mine = mx.dequantize(mx.array(pack_codes(np.array(c), bits)), s2, b2, group, bits)
            want = dequantize_codes(c, s2, b2, group)
            assert float(mx.abs(mine - want).max()) < 1e-5, (bits, group)
            e_mlx = float(((d - w) ** 2).mean())
            e_fit = float(((want - w) ** 2).mean())
            print(f"bits {bits} group {group:3d} mse fitted / min-max {e_fit / e_mlx:.3f}")
    # With identity second moments, gptq has nothing to feed forward and must
    # agree with plain rounding.
    w = mx.random.normal((2, 6, 256))
    u = mx.broadcast_to(mx.eye(256), (2, 256, 256))
    c1, s1, b1 = gptq(w, u, 3, 128)
    c2, s2, b2 = rtn(w, 3, 128)
    assert np.array_equal(np.array(c1), np.array(c2)) and float(mx.abs(s1 - s2).max()) == 0
    print("quant self test ok")


if __name__ == "__main__":
    self_test()
