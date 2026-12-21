// Qwen4 non-weight kernels (owner: agent OPS). Compiled as COMMON + this file, without fast math.
// Contract: docs/qwen4_metal_port.md. Math: crates/loopy-core/src/qwen4_cpu_ref.rs.
//
// Rules every kernel here follows:
// - f32 activations and f32 accumulation. Element-wise formulas keep the operation order of the
//   CPU reference (`acc = 0; acc += w * x; ...`), and products are never fused into FMAs.
// - Reductions use a fixed tree that depends only on the row being reduced, never on the number
//   of tokens in the call, so token t of a T-token call is bitwise equal to the 1-token call.
// - Tokens of one call run in order inside a threadgroup wherever state carries across tokens.

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

inline float q4o_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float q4o_silu(float x) { return x * q4o_sigmoid(x); }

// log(1 + x) accurate for small x (Goldberg). Metal has no log1p.
inline float q4o_log1p(float x) {
    float u = 1.0f + x;
    if (u == 1.0f) {
        return x;
    }
    return log(u) * (x / (u - 1.0f));
}

inline float q4o_softplus(float x) { return x > 20.0f ? x : q4o_log1p(exp(x)); }

// Sum over the threadgroup: simd_sum per simdgroup, then the simdgroup totals in index order.
// Every thread gets the total. `scratch` needs n_sg floats.
inline float q4o_tg_sum(float v, uint sgid, uint lane, uint n_sg, threadgroup float* scratch) {
    v = simd_sum(v);
    if (lane == 0u) {
        scratch[sgid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = scratch[0];
    for (uint i = 1u; i < n_sg; ++i) {
        total += scratch[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float2 q4o_tg_sum2(float2 v, uint sgid, uint lane, uint n_sg, threadgroup float2* scratch) {
    v = simd_sum(v);
    if (lane == 0u) {
        scratch[sgid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 total = scratch[0];
    for (uint i = 1u; i < n_sg; ++i) {
        total += scratch[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Exclusive prefix sum over the threadgroup (n_sg <= 32). `scratch` needs 32 uints.
inline uint q4o_tg_excl_scan(uint v, uint sgid, uint lane, uint n_sg, threadgroup uint* scratch,
                             thread uint& total) {
    uint incl = simd_prefix_inclusive_sum(v);
    if (lane == 31u) {
        scratch[sgid] = incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint xi = 0u;
    if (sgid == 0u) {
        uint x = lane < n_sg ? scratch[lane] : 0u;
        xi = simd_prefix_inclusive_sum(x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane < n_sg) {
        scratch[lane] = xi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = sgid > 0u ? scratch[sgid - 1u] : 0u;
    total = scratch[n_sg - 1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + incl - v;
}

// Sequential 4-term dot product using explicit FMA.
inline float q4o_dot4(float4 a, float4 b) {
    float r = a.x * b.x;
    r = fma(a.y, b.y, r);
    r = fma(a.z, b.z, r);
    r = fma(a.w, b.w, r);
    return r;
}

// Q4_0 block (ggml block_q4_0, 18 bytes): half d, uchar qs[16]. Element j < 16 is
// ((qs[j] & 15) - 8) * d, element j + 16 is ((qs[j] >> 4) - 8) * d, exactly as ggml.
// Writes elements [sub*4, sub*4+4) to lo and [16+sub*4, 16+sub*4+4) to hi.
inline void q4o_q4_0_dequant8(device const uchar* blk, uint sub, thread float4& lo, thread float4& hi) {
    float d = float(*(device const half*)blk);
    device const uchar* qs = blk + 2u + sub * 4u;
    uchar b0 = qs[0], b1 = qs[1], b2 = qs[2], b3 = qs[3];
    lo = float4(float(int(b0 & 15u) - 8), float(int(b1 & 15u) - 8), float(int(b2 & 15u) - 8),
                float(int(b3 & 15u) - 8)) * d;
    hi = float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8), float(int(b2 >> 4) - 8),
                float(int(b3 >> 4) - 8)) * d;
}

// NeoX partial RoPE on a row staged in threadgroup memory. Thread i < half rotates the pair
// (x[i], x[i + half]) at `pos`, exactly as rope_neox_inplace: angle = pos * inv_freq[i],
// x0' = x0*cos - x1*sin, x1' = x0*sin + x1*cos. Returns the two outputs for the caller to store.
inline float2 q4o_rope_pair(float x0, float x1, uint pos, float inv_freq) {
    float angle = float(pos) * inv_freq;
    float c;
    float s = precise::sincos(angle, c);
    float a = x0 * c;
    a -= x1 * s;
    float b = x0 * s;
    b += x1 * c;
    return float2(a, b);
}

// ---------------------------------------------------------------------------
// Copy
// ---------------------------------------------------------------------------

struct Q4oCopyParams {
    uint n;  // floats
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void q4o_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Q4oCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        dst[gid] = src[gid];
    }
}

// ---------------------------------------------------------------------------
// Argmax over two sets of lm-head stage-1 partials `(f32 bits, row)`: `n1` pairs whose rows are
// vocabulary ids, then `n2` pairs whose rows index `ids` (rows copied out of the vocabulary).
// Ties go to the lower id. One threadgroup of 256 threads, one token.
// ---------------------------------------------------------------------------

struct Q4oArgmaxMergeParams {
    uint n1;
    uint n2;
    uint want_conf; // 1: also write the confidence of the pick to `conf`
    uint _pad1;
};

inline bool q4o_better(float v, uint i, float bv, uint bi) {
    return v > bv || (v == bv && i < bi);
}

// With `want_conf`, `conf[0..3]` gets the confidence of the pick, from the partials alone: the
// best logit, the best logit of any other partial, and sum(exp(v - best)) over the partials (a
// softmax over the partial maxima, so 1 / conf[2] bounds the top-1 probability from above).
kernel void q4o_argmax_merge(
    device const uint* part [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    constant Q4oArgmaxMergeParams& p [[buffer(3)]],
    device float* conf [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float bvs[256];
    threadgroup uint bis[256];
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n1 + p.n2; i += 256u) {
        float v = as_type<float>(part[2u * i]);
        uint id = part[2u * i + 1u];
        if (i >= p.n1) id = ids[id];
        if (q4o_better(v, id, bv, bi)) { bv = v; bi = id; }
    }
    bvs[tid] = bv;
    bis[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float v = bvs[tid + s];
            uint id = bis[tid + s];
            if (q4o_better(v, id, bvs[tid], bis[tid])) { bvs[tid] = v; bis[tid] = id; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_tok[0] = bis[0] == 0xFFFFFFFFu ? 0u : bis[0];
    if (p.want_conf == 0u) return;
    float best = bvs[0];
    uint best_id = bis[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sv = -INFINITY;
    float se = 0.0f;
    for (uint i = tid; i < p.n1 + p.n2; i += 256u) {
        float v = as_type<float>(part[2u * i]);
        uint id = part[2u * i + 1u];
        if (i >= p.n1) id = ids[id];
        se += exp(v - best);
        if (id != best_id) sv = max(sv, v);
    }
    threadgroup float ses[256];
    bvs[tid] = sv;
    ses[tid] = se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            bvs[tid] = max(bvs[tid], bvs[tid + s]);
            ses[tid] += ses[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        conf[0] = best;
        conf[1] = bvs[0];
        conf[2] = ses[0];
        conf[3] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Norms: RMSNorm (optionally grouped: weight row = row % w_rows) and L2 norm.
// RMS: out = (x * (1 / sqrt(sum(x^2) / dim + eps))) * w. L2: out = x * (1 / sqrt(sum(x^2) + eps)).
// One threadgroup of 256 threads per row.
// ---------------------------------------------------------------------------

struct Q4oNormParams {
    uint dim;
    uint n_rows;
    uint x_stride;
    uint out_stride;
    uint w_rows;   // 0: no weight
    uint mode;     // 0 RMS, 1 L2
    float eps;
    uint _pad;
};

kernel void q4o_norm_rows(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Q4oNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    if (row >= p.n_rows) {
        return;
    }
    device const float* xr = x + row * p.x_stride;
    device float* orow = out + row * p.out_stride;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = xr[i];
        ss += v * v;
    }
    ss = q4o_tg_sum(ss, sgid, lane, 8u, scratch);
    float inv = p.mode == 1u ? 1.0f / sqrt(ss + p.eps) : 1.0f / sqrt(ss / float(p.dim) + p.eps);
    device const float* wr = p.w_rows > 0u ? w + (row % p.w_rows) * p.dim : w;
    for (uint i = tid; i < p.dim; i += 256u) {
        float y = xr[i] * inv;
        if (p.w_rows > 0u) {
            y = y * wr[i];
        }
        orow[i] = y;
    }
}

// ---------------------------------------------------------------------------
// Hyper-connection pieces (for paths where a plain GEMM produced the projections).
// ---------------------------------------------------------------------------

struct Q4oHcScaleSiluParams {
    uint n_tok;
    uint n_cols;     // columns scaled into li (260, or 256 for the heads)
    uint n_lo;       // first n_lo columns also go through SiLU into lo (256)
    uint in_stride;
    uint li_stride;
    uint lo_stride;
    float scale;     // 1 / hc
    uint write_lo;
};

// li[t][r] = scale * raw[t][r]; lo[t][r] = SiLU(li[t][r]) for r < n_lo. li may alias raw.
kernel void q4o_hc_scale_silu(
    device const float* raw [[buffer(0)]],
    device float* li [[buffer(1)]],
    device float* lo [[buffer(2)]],
    constant Q4oHcScaleSiluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint r = gid.x, t = gid.y;
    if (r >= p.n_cols || t >= p.n_tok) {
        return;
    }
    float v = p.scale * raw[t * p.in_stride + r];
    li[t * p.li_stride + r] = v;
    if (p.write_lo != 0u && r < p.n_lo) {
        lo[t * p.lo_stride + r] = q4o_silu(v);
    }
}

struct Q4oHcCollapseParams {
    uint n_tok;
    uint d;           // 2048
    uint n_streams;   // 4
    uint xn_stride;   // floats per token of xn (8192)
    uint gate_stride; // floats per token of gate (8192)
    uint cur_stride;  // floats per token of cur (2048)
    float inv_hc;     // 0.25
    uint _pad;
};

// cur[t][j] = inv_hc * sum_s xn[t][s*d + j] * sigmoid(gate[t][s*d + j]), streams in order.
kernel void q4o_hc_collapse(
    device const float* xn [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* cur [[buffer(2)]],
    constant Q4oHcCollapseParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.n_tok) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0u; s < p.n_streams; ++s) {
        float g = gate[t * p.gate_stride + s * p.d + j];
        sum += xn[t * p.xn_stride + s * p.d + j] * q4o_sigmoid(g);
    }
    cur[t * p.cur_stride + j] = p.inv_hc * sum;
}

struct Q4oHcCombineParams {
    uint n_tok;
    uint d;
    uint n_streams;
    uint res_stride;   // 8192
    uint y_stride;     // 2048
    uint li_stride;    // 260
    uint inject_off;   // 256
    uint _pad;
};

// res[t][s][j] += (2 * sigmoid(li[t][inject_off + s])) * y[t][j].
kernel void q4o_hc_combine(
    device float* res [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* li [[buffer(2)]],
    constant Q4oHcCombineParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.n_tok) {
        return;
    }
    float yv = y[t * p.y_stride + j];
    for (uint s = 0u; s < p.n_streams; ++s) {
        float w = 2.0f * q4o_sigmoid(li[t * p.li_stride + p.inject_off + s]);
        device float* r = res + t * p.res_stride + s * p.d + j;
        *r = *r + w * yv;
    }
}

// ---------------------------------------------------------------------------
// Embedding: Q4_0 token_embd row of tok_ids[t], written to all streams of res_hc[t]. No scaling.
// Grid (n_tok), 256 threads.
// ---------------------------------------------------------------------------

struct Q4oEmbedParams {
    uint n_tok;
    uint d;           // 2048
    uint row_bytes;   // Q4_0 bytes per row (d / 32 * 18)
    uint out_stride;  // floats per token of res_hc (n_streams * d)
    uint n_streams;
    uint vocab;
    uint _pad0;
    uint _pad1;
};

kernel void q4o_embed(
    device const uchar* table [[buffer(0)]],
    device const uint* tok_ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Q4oEmbedParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (t >= p.n_tok) {
        return;
    }
    uint tok = min(tok_ids[t], p.vocab - 1u);
    device const uchar* row = table + ulong(tok) * ulong(p.row_bytes);
    uint n_units = p.d / 8u;
    for (uint e = tid; e < n_units; e += 256u) {
        uint blk = e >> 2, sub = e & 3u;
        float4 lo, hi;
        q4o_q4_0_dequant8(row + blk * 18u, sub, lo, hi);
        uint i0 = blk * 32u + sub * 4u;
        for (uint s = 0u; s < p.n_streams; ++s) {
            device float* o = out + t * p.out_stride + s * p.d;
            *(device float4*)(o + i0) = lo;
            *(device float4*)(o + i0 + 16u) = hi;
        }
    }
}

// ---------------------------------------------------------------------------
// MTP prep: eh_in[t][s] = [RMSNorm(embd(tok[t]), enorm) ; RMSNorm(h[t][s], hnorm[s])]
// as [T][n_streams][2d]. Grid (1 + n_streams, n_tok), 256 threads.
// ---------------------------------------------------------------------------

struct Q4oMtpPrepParams {
    uint n_tok;
    uint d;           // 2048
    uint row_bytes;   // Q4_0 bytes per token_embd row
    uint h_stride;    // floats per token of h_nextn (8192)
    uint out_stride;  // floats per token of eh_in (n_streams * 2d)
    uint n_streams;
    uint vocab;
    float eps;
};

kernel void q4o_mtp_prep(
    device const uchar* table [[buffer(0)]],
    device const uint* tok_ids [[buffer(1)]],
    device const float* enorm [[buffer(2)]],
    device const float* hnorm [[buffer(3)]],
    device const float* h [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Q4oMtpPrepParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    threadgroup float row_s[4096];
    uint t = tg.y;
    if (t >= p.n_tok) {
        return;
    }
    uint d = p.d;
    if (tg.x == 0u) {
        uint tok = min(tok_ids[t], p.vocab - 1u);
        device const uchar* row = p.row_bytes > 0u ? table + ulong(tok) * ulong(p.row_bytes) : table;
        float ss = 0.0f;
        for (uint e = tid; e < d / 8u; e += 256u) {
            uint blk = e >> 2, sub = e & 3u;
            float4 lo, hi;
            q4o_q4_0_dequant8(row + blk * 18u, sub, lo, hi);
            uint i0 = blk * 32u + sub * 4u;
            for (uint k = 0u; k < 4u; ++k) {
                row_s[i0 + k] = lo[k];
                row_s[i0 + 16u + k] = hi[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < d; i += 256u) {
            float v = row_s[i];
            ss += v * v;
        }
        ss = q4o_tg_sum(ss, sgid, lane, 8u, scratch);
        float inv = 1.0f / sqrt(ss / float(d) + p.eps);
        for (uint i = tid; i < d; i += 256u) {
            float y = (row_s[i] * inv) * enorm[i];
            for (uint s = 0u; s < p.n_streams; ++s) {
                out[t * p.out_stride + s * 2u * d + i] = y;
            }
        }
    } else {
        uint s = tg.x - 1u;
        device const float* hr = h + t * p.h_stride + s * d;
        float ss = 0.0f;
        for (uint i = tid; i < d; i += 256u) {
            float v = hr[i];
            ss += v * v;
        }
        ss = q4o_tg_sum(ss, sgid, lane, 8u, scratch);
        float inv = 1.0f / sqrt(ss / float(d) + p.eps);
        for (uint i = tid; i < d; i += 256u) {
            out[t * p.out_stride + s * 2u * d + d + i] = (hr[i] * inv) * hnorm[s * d + i];
        }
    }
}

// ---------------------------------------------------------------------------
// PLE fusion (layer 1), after the ple_key / ple_value projections. CPU: run_ple_fusion.
// Grid (4 streams), 256 threads; thread tid owns channels s*2048 + tid + 256*k.
// Keeping 256 threads and streaming the 9-slot conv history from conv_in / normed_save keeps
// register pressure low so every Apple Silicon GPU meets the pipeline threadgroup limit.
// Everything in a stream (norms, gate, conv) depends only on that stream, so one threadgroup
// per stream runs the tokens in order. Reads conv_in, writes conv_out (never its input).
// replay: rebuild the conv state from the saved normed rows without touching res_hc.
// ---------------------------------------------------------------------------

#define Q4O_PLE_D 2048u
#define Q4O_PLE_HCD 8192u
#define Q4O_PLE_HIST 9u
#define Q4O_PLE_KERN 4u
#define Q4O_PLE_DIL 3u

struct Q4oPleParams {
    uint n_tok;
    uint key_stride;   // 8192
    uint val_stride;   // 2048
    uint res_stride;   // 8192
    uint normed_stride;// 8192
    uint replay;
    float eps;
    float inv_sqrt_d;  // 1 / sqrt(2048) as f32
    float gate_eps;    // 1e-6
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void q4o_ple_fusion(
    device const float* key [[buffer(0)]],
    device const float* val [[buffer(1)]],
    device float* res [[buffer(2)]],
    device const float* norm_key [[buffer(3)]],
    device const float* norm_query [[buffer(4)]],
    device const float* norm_conv [[buffer(5)]],
    device const ushort* conv_w [[buffer(6)]],
    device const float* conv_in [[buffer(7)]],
    device float* conv_out [[buffer(8)]],
    device float* normed_save [[buffer(9)]],
    constant Q4oPleParams& p [[buffer(10)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    threadgroup float2 scratch2[8];
    const uint base_c = s * Q4O_PLE_D;

    if (p.replay == 0u) {
        for (uint t = 0u; t < p.n_tok; ++t) {
            device const float* kr = key + t * p.key_stride + base_c;
            device const float* vr = val + t * p.val_stride;
            device float* rr = res + t * p.res_stride + base_c;

            // Pass 1: RMS norms for key and query (residual).
            float ss_k = 0.0f, ss_r = 0.0f;
            for (uint i = tid; i < Q4O_PLE_D; i += 256u) {
                float k = kr[i];
                float r = rr[i];
                ss_k += k * k;
                ss_r += r * r;
            }
            float2 ss = q4o_tg_sum2(float2(ss_k, ss_r), sgid, lane, 8u, scratch2);
            float inv_k = 1.0f / sqrt(ss.x / float(Q4O_PLE_D) + p.eps);
            float inv_q = 1.0f / sqrt(ss.y / float(Q4O_PLE_D) + p.eps);

            // Pass 2: normalized key/query dot product and signed-sqrt gate.
            float dot = 0.0f;
            for (uint i = tid; i < Q4O_PLE_D; i += 256u) {
                uint c = base_c + i;
                float kn = (kr[i] * inv_k) * norm_key[c];
                float qn = (rr[i] * inv_q) * norm_query[c];
                dot += kn * qn;
            }
            dot = q4o_tg_sum(dot, sgid, lane, 8u, scratch);
            dot = dot * p.inv_sqrt_d;
            float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
            float gate = q4o_sigmoid(sgn * sqrt(max(fabs(dot), p.gate_eps)));

            // Pass 3: gated value RMS norm.
            float ssg = 0.0f;
            for (uint i = tid; i < Q4O_PLE_D; i += 256u) {
                float g = vr[i] * gate;
                ssg += g * g;
            }
            ssg = q4o_tg_sum(ssg, sgid, lane, 8u, scratch);
            float inv_g = 1.0f / sqrt(ssg / float(Q4O_PLE_D) + p.eps);

            // Pass 4: normalized gated value, causal depthwise conv (dilation 3), and residual update.
            for (uint i = tid; i < Q4O_PLE_D; i += 256u) {
                uint c = base_c + i;
                float r = rr[i];
                float g = vr[i] * gate;
                float nv = (g * inv_g) * norm_conv[c];
                normed_save[t * p.normed_stride + c] = nv;

                // Taps k*dil = 0, 3, 6 read virtual window indices t, t+3, t+6; tap 9 reads nv.
                uint idx0 = t;
                uint idx3 = t + Q4O_PLE_DIL;
                uint idx6 = t + 2u * Q4O_PLE_DIL;
                float h0 = idx0 < Q4O_PLE_HIST
                    ? conv_in[idx0 * Q4O_PLE_HCD + c]
                    : normed_save[(idx0 - Q4O_PLE_HIST) * p.normed_stride + c];
                float h3 = idx3 < Q4O_PLE_HIST
                    ? conv_in[idx3 * Q4O_PLE_HCD + c]
                    : normed_save[(idx3 - Q4O_PLE_HIST) * p.normed_stride + c];
                float h6 = idx6 < Q4O_PLE_HIST
                    ? conv_in[idx6 * Q4O_PLE_HCD + c]
                    : normed_save[(idx6 - Q4O_PLE_HIST) * p.normed_stride + c];

                float a = 0.0f;
                a += bf16_to_float(conv_w[c * Q4O_PLE_KERN + 0u]) * h0;
                a += bf16_to_float(conv_w[c * Q4O_PLE_KERN + 1u]) * h3;
                a += bf16_to_float(conv_w[c * Q4O_PLE_KERN + 2u]) * h6;
                a += bf16_to_float(conv_w[c * Q4O_PLE_KERN + 3u]) * nv;
                rr[i] = (r + g) + q4o_silu(a);
            }
        }
    }

    // Write final 9-slot conv state for both normal and replay modes.
    for (uint k = 0u; k < Q4O_PLE_HIST; ++k) {
        uint idx = p.n_tok + k;
        for (uint i = tid; i < Q4O_PLE_D; i += 256u) {
            uint c = base_c + i;
            conv_out[k * Q4O_PLE_HCD + c] = idx < Q4O_PLE_HIST
                ? conv_in[idx * Q4O_PLE_HCD + c]
                : normed_save[(idx - Q4O_PLE_HIST) * p.normed_stride + c];
        }
    }
}

// ---------------------------------------------------------------------------
// Gated DeltaNet (30 layers), after the qkvz / ba projections. CPU: run_gdn.
// Grid (32 v-heads), 512 threads = 16 simdgroups x 8 state rows. Lane l of a simdgroup holds
// S[j][4l .. 4l+4] of each of its rows j (state layout M[h][j][i] = S_h[i][j]).
// Tokens are processed in chunks of up to 8: conv + SiLU, L2 norms, beta and decay for the whole
// chunk in parallel, then the recurrence token by token, then the gated RMSNorm for the chunk.
// Per-token arithmetic does not depend on the chunking, so any n_tok gives the same bits per token.
// Reads conv_in / ssm_in, writes conv_out / ssm_out. replay: states only.
// ---------------------------------------------------------------------------

#define Q4O_GDN_HD 128u
#define Q4O_GDN_CHUNK 8u
#define Q4O_GDN_THREADS 512u
#define Q4O_GDN_ROWS 8u          // rows per simdgroup = 128 / 16
#define Q4O_GDN_CONV_HIST 3u

struct Q4oGdnParams {
    uint n_tok;
    uint qkvz_stride;  // 12288
    uint ba_stride;    // 64
    uint out_stride;   // 4096
    uint n_k_heads;    // 16
    uint n_v_heads;    // 32
    uint replay;
    float eps;
    float scale;       // 1 / sqrt(128)
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void q4o_gdn(
    device const float* qkvz [[buffer(0)]],
    device const float* ba [[buffer(1)]],
    device const float* conv_w [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* ssm_a [[buffer(4)]],
    device const float* ssm_norm [[buffer(5)]],
    device const float* conv_in [[buffer(6)]],
    device float* conv_out [[buffer(7)]],
    device const float* ssm_in [[buffer(8)]],
    device float* ssm_out [[buffer(9)]],
    device float* gdn_out [[buffer(10)]],
    constant Q4oGdnParams& p [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float q_s[Q4O_GDN_CHUNK * Q4O_GDN_HD];
    threadgroup float k_s[Q4O_GDN_CHUNK * Q4O_GDN_HD];
    threadgroup float v_s[Q4O_GDN_CHUNK * Q4O_GDN_HD];
    threadgroup float o_s[Q4O_GDN_CHUNK * Q4O_GDN_HD];
    threadgroup float beta_s[Q4O_GDN_CHUNK];
    threadgroup float decay_s[Q4O_GDN_CHUNK];

    const uint hk = h % p.n_k_heads;
    const uint key_dim = p.n_k_heads * Q4O_GDN_HD;       // 2048
    const uint value_dim = p.n_v_heads * Q4O_GDN_HD;     // 4096
    const uint conv_ch = 2u * key_dim + value_dim;       // 8192
    const uint n_ch = 3u * Q4O_GDN_HD;                   // channels this head reads

    // State rows of this simdgroup into registers.
    device const float* s_in = ssm_in + h * Q4O_GDN_HD * Q4O_GDN_HD;
    float4 S[Q4O_GDN_ROWS];
    for (uint r = 0u; r < Q4O_GDN_ROWS; ++r) {
        uint j = sgid * Q4O_GDN_ROWS + r;
        S[r] = *(device const float4*)(s_in + j * Q4O_GDN_HD + lane * 4u);
    }

    const bool write_out = p.replay == 0u;

    for (uint c0 = 0u; c0 < p.n_tok; c0 += Q4O_GDN_CHUNK) {
        const uint n = min(Q4O_GDN_CHUNK, p.n_tok - c0);

        // Phase 1: causal conv (kernel 4) + SiLU for q, k (head hk) and v (head h).
        for (uint idx = tid; idx < n * n_ch; idx += Q4O_GDN_THREADS) {
            uint tl = idx / n_ch, cc = idx % n_ch;
            uint ch;
            threadgroup float* dst;
            if (cc < Q4O_GDN_HD) {
                ch = hk * Q4O_GDN_HD + cc;
                dst = q_s + tl * Q4O_GDN_HD + cc;
            } else if (cc < 2u * Q4O_GDN_HD) {
                ch = key_dim + hk * Q4O_GDN_HD + (cc - Q4O_GDN_HD);
                dst = k_s + tl * Q4O_GDN_HD + (cc - Q4O_GDN_HD);
            } else {
                ch = 2u * key_dim + h * Q4O_GDN_HD + (cc - 2u * Q4O_GDN_HD);
                dst = v_s + tl * Q4O_GDN_HD + (cc - 2u * Q4O_GDN_HD);
            }
            int t = int(c0 + tl);
            float acc = 0.0f;
            for (int k = 0; k < 4; ++k) {
                int tau = t - 3 + k;
                float x = tau >= 0 ? qkvz[uint(tau) * p.qkvz_stride + ch]
                                   : conv_in[uint(3 + tau) * conv_ch + ch];
                acc = fma(conv_w[ch * 4u + uint(k)], x, acc);
            }
            *dst = q4o_silu(acc);
        }
        if (tid < n) {
            uint t = c0 + tid;
            float b_raw = ba[t * p.ba_stride + h];
            float a_raw = ba[t * p.ba_stride + p.n_v_heads + h];
            beta_s[tid] = q4o_sigmoid(b_raw);
            float g = q4o_softplus(a_raw + dt_bias[h]) * ssm_a[h];
            decay_s[tid] = exp(g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1b: L2 norm of q and k, one simdgroup per (token, q|k).
        if (sgid < 2u * n) {
            uint tl = sgid >> 1;
            threadgroup float* vec = ((sgid & 1u) == 0u ? q_s : k_s) + tl * Q4O_GDN_HD;
            float4 v4 = *(threadgroup float4*)(vec + lane * 4u);
            float ss = v4.x * v4.x;
            ss = fma(v4.y, v4.y, ss);
            ss = fma(v4.z, v4.z, ss);
            ss = fma(v4.w, v4.w, ss);
            ss = simd_sum(ss);
            float inv = 1.0f / sqrt(ss + p.eps);
            *(threadgroup float4*)(vec + lane * 4u) = v4 * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: recurrence, token by token.
        for (uint tl = 0u; tl < n; ++tl) {
            const float decay = decay_s[tl];
            const float beta = beta_s[tl];
            const float4 k4 = *(threadgroup const float4*)(k_s + tl * Q4O_GDN_HD + lane * 4u);
            const float4 q4 = *(threadgroup const float4*)(q_s + tl * Q4O_GDN_HD + lane * 4u);
            for (uint r = 0u; r < Q4O_GDN_ROWS; ++r) {
                uint j = sgid * Q4O_GDN_ROWS + r;
                float4 sd = S[r] * decay;
                float kv = simd_sum(q4o_dot4(sd, k4));
                float delta = (v_s[tl * Q4O_GDN_HD + j] - kv) * beta;
                float4 su = fma(k4, delta, sd);
                S[r] = su;
                if (write_out) {
                    float o = simd_sum(q4o_dot4(su, q4));
                    if (lane == 0u) {
                        o_s[tl * Q4O_GDN_HD + j] = p.scale * o;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: RMSNorm(out, ssm_norm) * sigmoid(z), one simdgroup per token.
        if (write_out && sgid < n) {
            uint tl = sgid;
            uint t = c0 + tl;
            float4 o4 = *(threadgroup const float4*)(o_s + tl * Q4O_GDN_HD + lane * 4u);
            float ss = o4.x * o4.x;
            ss = fma(o4.y, o4.y, ss);
            ss = fma(o4.z, o4.z, ss);
            ss = fma(o4.w, o4.w, ss);
            ss = simd_sum(ss);
            float inv = 1.0f / sqrt(ss / float(Q4O_GDN_HD) + p.eps);
            float4 w4 = *(device const float4*)(ssm_norm + lane * 4u);
            float4 z4 = *(device const float4*)(qkvz + t * p.qkvz_stride + conv_ch + h * Q4O_GDN_HD + lane * 4u);
            float4 y = (o4 * inv) * w4;
            float4 res4 = float4(y.x * q4o_sigmoid(z4.x), y.y * q4o_sigmoid(z4.y),
                                 y.z * q4o_sigmoid(z4.z), y.w * q4o_sigmoid(z4.w));
            *(device float4*)(gdn_out + t * p.out_stride + h * Q4O_GDN_HD + lane * 4u) = res4;
        }
        // The next chunk's phase 1 writes q_s/k_s/v_s (read only up to phase 2, already behind the
        // barrier above); phase 3 reads o_s, which the next chunk writes only after two barriers.
    }

    device float* s_out = ssm_out + h * Q4O_GDN_HD * Q4O_GDN_HD;
    for (uint r = 0u; r < Q4O_GDN_ROWS; ++r) {
        uint j = sgid * Q4O_GDN_ROWS + r;
        *(device float4*)(s_out + j * Q4O_GDN_HD + lane * 4u) = S[r];
    }

    // Conv state: the last 3 inputs, oldest first. q/k channels belong to heads h < n_k_heads.
    if (tid < n_ch) {
        uint cc = tid;
        bool own = cc >= 2u * Q4O_GDN_HD || h < p.n_k_heads;
        if (own) {
            uint ch;
            if (cc < Q4O_GDN_HD) {
                ch = hk * Q4O_GDN_HD + cc;
            } else if (cc < 2u * Q4O_GDN_HD) {
                ch = key_dim + hk * Q4O_GDN_HD + (cc - Q4O_GDN_HD);
            } else {
                ch = 2u * key_dim + h * Q4O_GDN_HD + (cc - 2u * Q4O_GDN_HD);
            }
            for (uint k = 0u; k < Q4O_GDN_CONV_HIST; ++k) {
                int tau = int(p.n_tok) - 3 + int(k);
                float x = tau >= 0 ? qkvz[uint(tau) * p.qkvz_stride + ch]
                                   : conv_in[uint(3 + tau) * conv_ch + ch];
                conv_out[k * conv_ch + ch] = x;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Chunkwise-parallel WY Gated DeltaNet (C = 64).
// Splits prefill/replay recurrence into 3 kernels across scratch buffers:
//   1. q4o_gdn_chunk_prep: conv4 + SiLU + L2(q, k) + G prefix sum + 64x64 WY inverse T -> W, U.
//      Grid (n_chunks, n_v_heads, 1), 256 threads. Only h < n_k_heads stores q_buf/k_buf.
//   2. q4o_gdn_chunk_scan: sequential over chunks, 1 TG per v-head. Saves entering S_chk,
//      computes U_new = U - W * S^T in-place into u_buf, updates S = exp(G_last)*S + U_new^T * K_tail.
//   3. q4o_gdn_chunk_norm_out: parallel across (n_chunks, n_v_heads). Computes
//      o = scale * (M_qk * U_new + Q_scaled * S_chk^T), RMSNorm(o) * sigmoid(z) -> gdn_out.
// ---------------------------------------------------------------------------

#define Q4O_GDN_C 64u

struct Q4oGdnChunkParams {
    uint n_tok;
    uint n_chunks;
    uint qkvz_stride;
    uint ba_stride;
    uint out_stride;
    uint n_k_heads;
    uint n_v_heads;
    uint tok_offset;
    float eps;
    float scale;
    uint write_conv_out;
    uint _pad0;
};

kernel void q4o_gdn_chunk_prep(
    device const float* qkvz [[buffer(0)]],
    device const float* ba [[buffer(1)]],
    device const float* conv_w [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* ssm_a [[buffer(4)]],
    device const float* conv_in [[buffer(5)]],
    device float* conv_out [[buffer(6)]],
    device float* q_buf [[buffer(7)]],
    device float* k_buf [[buffer(8)]],
    device float* w_buf [[buffer(9)]],
    device float* u_buf [[buffer(10)]],
    device float* g_buf [[buffer(11)]],
    constant Q4oGdnChunkParams& p [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // 6272 floats = 25,088 bytes: T_s[4096] + work_s[2048] + beta_s[64] + G_s[64].
    threadgroup float tg_buf[6272];
    threadgroup float* T_s = tg_buf;
    threadgroup float* work_s = tg_buf + 4096;
    threadgroup float* beta_s = tg_buf + 6144;
    threadgroup float* G_s = tg_buf + 6208;

    const uint c = tg.x;
    const uint h = tg.y;
    const uint hk = h % p.n_k_heads;
    const uint key_dim = p.n_k_heads * Q4O_GDN_HD;
    const uint value_dim = p.n_v_heads * Q4O_GDN_HD;
    const uint conv_ch = 2u * key_dim + value_dim;
    const uint c0 = c * Q4O_GDN_C;
    const uint n = min(Q4O_GDN_C, p.n_tok - c0);
    const ulong qk_base = (ulong(hk) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C * Q4O_GDN_HD;
    const ulong vu_base = (ulong(h) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C * Q4O_GDN_HD;
    const ulong g_base = (ulong(h) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C;

    // 1. Beta, g, and chunk prefix sum G_s[0..63].
    if (tid < Q4O_GDN_C) {
        float b = 0.0f;
        float g = 0.0f;
        if (tid < n) {
            uint t = p.tok_offset + c0 + tid;
            float b_raw = ba[t * p.ba_stride + h];
            float a_raw = ba[t * p.ba_stride + p.n_v_heads + h];
            b = q4o_sigmoid(b_raw);
            g = q4o_softplus(a_raw + dt_bias[h]) * ssm_a[h];
        }
        beta_s[tid] = b;
        float gp = simd_prefix_inclusive_sum(g);
        if (sgid == 0u && lane == 31u) {
            work_s[0] = gp;
        }
        T_s[tid] = gp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < Q4O_GDN_C) {
        float gp = T_s[tid] + (sgid == 1u ? work_s[0] : 0.0f);
        G_s[tid] = gp;
        g_buf[g_base + tid] = gp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Conv4 + SiLU + L2 norm for q (h < n_k_heads only), straight to q_buf.
    if (h < p.n_k_heads) {
        for (uint it = 0u; it < 8u; ++it) {
            uint tl = it * 8u + sgid;
            float4 q4 = float4(0.0f);
            if (tl < n) {
                int t_rel = int(c0 + tl);
                uint ch_base = hk * Q4O_GDN_HD + lane * 4u;
                for (uint d = 0u; d < 4u; ++d) {
                    uint ch = ch_base + d;
                    float acc = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        int tau = t_rel - 3 + k;
                        float x = tau >= 0 ? qkvz[(p.tok_offset + uint(tau)) * p.qkvz_stride + ch]
                                           : conv_in[uint(3 + tau) * conv_ch + ch];
                        acc = fma(conv_w[ch * 4u + uint(k)], x, acc);
                    }
                    q4[d] = q4o_silu(acc);
                }
                float ss = q4o_dot4(q4, q4);
                ss = simd_sum(ss);
                q4 *= (1.0f / sqrt(ss + p.eps));
            }
            *(device float4*)(q_buf + qk_base + ulong(tl) * Q4O_GDN_HD + lane * 4u) = q4;
        }
    }

    // 3. Conv4 + SiLU + L2 norm for k -> k_reg[8], stored to k_buf if h < n_k_heads.
    float4 k_reg[8];
    for (uint it = 0u; it < 8u; ++it) {
        uint tl = it * 8u + sgid;
        float4 k4 = float4(0.0f);
        if (tl < n) {
            int t_rel = int(c0 + tl);
            uint ch_base = key_dim + hk * Q4O_GDN_HD + lane * 4u;
            for (uint d = 0u; d < 4u; ++d) {
                uint ch = ch_base + d;
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    int tau = t_rel - 3 + k;
                    float x = tau >= 0 ? qkvz[(p.tok_offset + uint(tau)) * p.qkvz_stride + ch]
                                       : conv_in[uint(3 + tau) * conv_ch + ch];
                    acc = fma(conv_w[ch * 4u + uint(k)], x, acc);
                }
                k4[d] = q4o_silu(acc);
            }
            float ss = q4o_dot4(k4, k4);
            ss = simd_sum(ss);
            k4 *= (1.0f / sqrt(ss + p.eps));
        }
        k_reg[it] = k4;
        if (h < p.n_k_heads) {
            *(device float4*)(k_buf + qk_base + ulong(tl) * Q4O_GDN_HD + lane * 4u) = k4;
        }
    }

    // 4. Build Gram matrix K * K^T in T_s[64, 64] using 4 slices of 32 dims via MMA.
    simdgroup_float8x8 gram_acc[8];
    for (uint cb = 0u; cb < 8u; ++cb) {
        gram_acc[cb] = simdgroup_float8x8(0.0f);
    }
    for (uint s = 0u; s < 4u; ++s) {
        if ((lane >> 3) == s) {
            uint d_off = (lane & 7u) * 4u;
            for (uint it = 0u; it < 8u; ++it) {
                uint tl = it * 8u + sgid;
                *(threadgroup float4*)(work_s + tl * 32u + d_off) = k_reg[it];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 4u; ++k) {
            simdgroup_float8x8 a;
            simdgroup_load(a, work_s + (sgid * 8u) * 32u + k * 8u, 32u);
            for (uint cb = 0u; cb < 8u; ++cb) {
                simdgroup_float8x8 b;
                simdgroup_load(b, work_s + (cb * 8u) * 32u + k * 8u, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(gram_acc[cb], a, b, gram_acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb = 0u; cb < 8u; ++cb) {
        simdgroup_store(gram_acc[cb], T_s + (sgid * 8u) * 64u + cb * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mask A[64, 64] = I + tril(beta[i] * exp(G[i] - G[j]) * dot(k_i, k_j), -1).
    for (uint idx = tid; idx < 4096u; idx += 256u) {
        uint i = idx >> 6;
        uint j = idx & 63u;
        float val = 0.0f;
        if (i == j) {
            val = 1.0f;
        } else if (i > j && i < n) {
            val = T_s[idx] * beta_s[i] * exp(G_s[i] - G_s[j]);
        }
        T_s[idx] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Exact parallel inversion of lower unitriangular A -> T_wy in T_s[64, 64]:
    // Level 0: each simdgroup inverts its 8x8 diagonal block (lanes 0..7 = columns).
    float tcol[8];
    if (lane < 8u) {
        uint base = sgid * 8u;
        for (uint r = 0u; r < 8u; ++r) {
            float acc = (r == lane) ? 1.0f : 0.0f;
            if (lane < r) {
                acc = 0.0f;
                for (uint m = lane; m < r; ++m) {
                    acc -= T_s[(base + r) * 64u + (base + m)] * tcol[m];
                }
            }
            tcol[r] = acc;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8u) {
        uint base = sgid * 8u;
        for (uint r = 0u; r < 8u; ++r) {
            T_s[(base + r) * 64u + (base + lane)] = tcol[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Levels 1..3 (bs = 8, 16, 32): merge pairs via B <- -T_bot * B * T_top.
    for (uint bs = 8u; bs <= 32u; bs <<= 1u) {
        uint n_pairs = 32u / bs;
        uint bt = bs >> 3;
        uint total_tiles = n_pairs * bt * bt;
        for (uint t_idx = sgid; t_idx < total_tiles; t_idx += 8u) {
            uint p_idx = t_idx / (bt * bt);
            uint rem = t_idx % (bt * bt);
            uint tr = rem / bt;
            uint tc = rem % bt;
            uint top0 = p_idx * 2u * bs;
            uint bot0 = top0 + bs;
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint k = 0u; k < bt; ++k) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, T_s + (bot0 + tr * 8u) * 64u + (bot0 + k * 8u), 64u);
                simdgroup_load(b, T_s + (bot0 + k * 8u) * 64u + (top0 + tc * 8u), 64u);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, work_s + p_idx * bs * bs + (tr * 8u) * bs + tc * 8u, bs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < n_pairs * bs * bs; idx += 256u) {
            work_s[idx] = -work_s[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t_idx = sgid; t_idx < total_tiles; t_idx += 8u) {
            uint p_idx = t_idx / (bt * bt);
            uint rem = t_idx % (bt * bt);
            uint tr = rem / bt;
            uint tc = rem % bt;
            uint top0 = p_idx * 2u * bs;
            uint bot0 = top0 + bs;
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint k = 0u; k < bt; ++k) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, work_s + p_idx * bs * bs + (tr * 8u) * bs + k * 8u, bs);
                simdgroup_load(b, T_s + (top0 + k * 8u) * 64u + (top0 + tc * 8u), 64u);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, T_s + (bot0 + tr * 8u) * 64u + (top0 + tc * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Compute W = T_wy * (beta * exp(G) * K) into w_buf in 4 slices of 32 dims.
    for (uint s = 0u; s < 4u; ++s) {
        if ((lane >> 3) == s) {
            uint d_off = (lane & 7u) * 4u;
            for (uint it = 0u; it < 8u; ++it) {
                uint tl = it * 8u + sgid;
                float scale = (tl < n) ? (beta_s[tl] * exp(G_s[tl])) : 0.0f;
                *(threadgroup float4*)(work_s + tl * 32u + d_off) = k_reg[it] * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cb = 0u; cb < 4u; ++cb) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint k = 0u; k < 8u; ++k) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, T_s + (sgid * 8u) * 64u + k * 8u, 64u);
                simdgroup_load(b, work_s + (k * 8u) * 32u + cb * 8u, 32u);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, w_buf + vu_base + ulong(sgid * 8u) * Q4O_GDN_HD + s * 32u + cb * 8u, Q4O_GDN_HD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Compute v = silu(conv4(qkvz)) into v_reg (reusing k_reg registers), then U = T_wy * (beta * v).
    float4 v_reg[8];
    for (uint it = 0u; it < 8u; ++it) {
        uint tl = it * 8u + sgid;
        float4 v4 = float4(0.0f);
        if (tl < n) {
            int t_rel = int(c0 + tl);
            uint ch_base = 2u * key_dim + h * Q4O_GDN_HD + lane * 4u;
            for (uint d = 0u; d < 4u; ++d) {
                uint ch = ch_base + d;
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    int tau = t_rel - 3 + k;
                    float x = tau >= 0 ? qkvz[(p.tok_offset + uint(tau)) * p.qkvz_stride + ch]
                                       : conv_in[uint(3 + tau) * conv_ch + ch];
                    acc = fma(conv_w[ch * 4u + uint(k)], x, acc);
                }
                v4[d] = q4o_silu(acc);
            }
        }
        v_reg[it] = v4;
    }
    for (uint s = 0u; s < 4u; ++s) {
        if ((lane >> 3) == s) {
            uint d_off = (lane & 7u) * 4u;
            for (uint it = 0u; it < 8u; ++it) {
                uint tl = it * 8u + sgid;
                float b = (tl < n) ? beta_s[tl] : 0.0f;
                *(threadgroup float4*)(work_s + tl * 32u + d_off) = v_reg[it] * b;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cb = 0u; cb < 4u; ++cb) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint k = 0u; k < 8u; ++k) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, T_s + (sgid * 8u) * 64u + k * 8u, 64u);
                simdgroup_load(b, work_s + (k * 8u) * 32u + cb * 8u, 32u);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, u_buf + vu_base + ulong(sgid * 8u) * Q4O_GDN_HD + s * 32u + cb * 8u, Q4O_GDN_HD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 8. Last chunk saves conv_out tail (same ownership rule as q4o_gdn).
    if (p.write_conv_out != 0u && c + 1u == p.n_chunks) {
        const uint n_ch = 3u * Q4O_GDN_HD;
        for (uint cc = tid; cc < n_ch; cc += 256u) {
            bool own = cc >= 2u * Q4O_GDN_HD || h < p.n_k_heads;
            if (own) {
                uint ch;
                if (cc < Q4O_GDN_HD) {
                    ch = hk * Q4O_GDN_HD + cc;
                } else if (cc < 2u * Q4O_GDN_HD) {
                    ch = key_dim + hk * Q4O_GDN_HD + (cc - Q4O_GDN_HD);
                } else {
                    ch = 2u * key_dim + h * Q4O_GDN_HD + (cc - 2u * Q4O_GDN_HD);
                }
                for (uint k = 0u; k < Q4O_GDN_CONV_HIST; ++k) {
                    int tau = int(p.n_tok) - 3 + int(k);
                    float x = tau >= 0 ? qkvz[(p.tok_offset + uint(tau)) * p.qkvz_stride + ch]
                                       : conv_in[uint(3 + tau) * conv_ch + ch];
                    conv_out[k * conv_ch + ch] = x;
                }
            }
        }
    }
}

kernel void q4o_gdn_chunk_scan(
    device const float* ssm_in [[buffer(0)]],
    device float* ssm_out [[buffer(1)]],
    device float* s_chk [[buffer(2)]],
    device const float* k_buf [[buffer(3)]],
    device const float* w_buf [[buffer(4)]],
    device float* u_buf [[buffer(5)]],
    device const float* g_buf [[buffer(6)]],
    constant Q4oGdnChunkParams& p [[buffer(7)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    // 6272 floats = 25,088 bytes: S_stage[4096] + W_stage[2048] + G_s[64] + D_diag[64].
    threadgroup float tg_buf[6272];
    threadgroup float* S_stage = tg_buf;          // [128, 32] or [32, 128]
    threadgroup float* W_stage = tg_buf + 4096;   // [64, 32] or [32, 64]
    threadgroup float* G_s = tg_buf + 6144;       // [64]
    threadgroup float* D_diag = tg_buf + 6208;    // [8, 8] diagonal decay matrix

    const uint hk = h % p.n_k_heads;
    device const float* s_in = ssm_in + ulong(h) * Q4O_GDN_HD * Q4O_GDN_HD;

    // Each sgid holds 16 rows [sgid*16 .. sgid*16+15] x 128 cols of S in simdgroup_float8x8 tiles.
    simdgroup_float8x8 S_tile[2][16];
    for (uint rb = 0u; rb < 2u; ++rb) {
        for (uint cb = 0u; cb < 16u; ++cb) {
            simdgroup_load(S_tile[rb][cb], s_in + (sgid * 16u + rb * 8u) * Q4O_GDN_HD + cb * 8u, Q4O_GDN_HD);
        }
    }

    for (uint c = 0u; c < p.n_chunks; ++c) {
        const uint n = min(Q4O_GDN_C, p.n_tok - c * Q4O_GDN_C);
        const ulong s_chk_off = (ulong(h) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_HD * Q4O_GDN_HD;
        const ulong qk_base = (ulong(hk) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C * Q4O_GDN_HD;
        const ulong vu_base = (ulong(h) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C * Q4O_GDN_HD;
        const ulong g_base = (ulong(h) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C;

        // 1. Save entering state S_chk[h, c] and load chunk G_s[0..63].
        for (uint rb = 0u; rb < 2u; ++rb) {
            for (uint cb = 0u; cb < 16u; ++cb) {
                simdgroup_store(S_tile[rb][cb], s_chk + s_chk_off + (sgid * 16u + rb * 8u) * Q4O_GDN_HD + cb * 8u, Q4O_GDN_HD);
            }
        }
        if (tid < Q4O_GDN_C) {
            G_s[tid] = g_buf[g_base + tid];
        }

        // 2. Compute U_new = U - W * S^T into u_acc[8][2] (sgid owns 16 output cols [sgid*16..+15]).
        simdgroup_float8x8 u_acc[8][2];
        for (uint tb = 0u; tb < 8u; ++tb) {
            for (uint vb = 0u; vb < 2u; ++vb) {
                simdgroup_load(u_acc[tb][vb], u_buf + vu_base + ulong(tb * 8u) * Q4O_GDN_HD + (sgid * 16u + vb * 8u), Q4O_GDN_HD);
            }
        }
        for (uint s = 0u; s < 4u; ++s) {
            uint d0 = s * 32u;
            for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
                uint tl = idx4 >> 3;
                uint c4 = (idx4 & 7u) * 4u;
                float4 w4 = *(device const float4*)(w_buf + vu_base + ulong(tl) * Q4O_GDN_HD + d0 + c4);
                *(threadgroup float4*)(W_stage + tl * 32u + c4) = -w4;
            }
            for (uint rb = 0u; rb < 2u; ++rb) {
                for (uint kb = 0u; kb < 4u; ++kb) {
                    simdgroup_store(S_tile[rb][s * 4u + kb], S_stage + (sgid * 16u + rb * 8u) * 32u + kb * 8u, 32u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint tb = 0u; tb < 8u; ++tb) {
                for (uint kk = 0u; kk < 4u; ++kk) {
                    simdgroup_float8x8 a;
                    simdgroup_load(a, W_stage + (tb * 8u) * 32u + kk * 8u, 32u);
                    for (uint vb = 0u; vb < 2u; ++vb) {
                        simdgroup_float8x8 b;
                        simdgroup_load(b, S_stage + (sgid * 16u + vb * 8u) * 32u + kk * 8u, 32u, ulong2(0), true);
                        simdgroup_multiply_accumulate(u_acc[tb][vb], a, b, u_acc[tb][vb]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint tb = 0u; tb < 8u; ++tb) {
            for (uint vb = 0u; vb < 2u; ++vb) {
                simdgroup_store(u_acc[tb][vb], u_buf + vu_base + ulong(tb * 8u) * Q4O_GDN_HD + (sgid * 16u + vb * 8u), Q4O_GDN_HD);
            }
        }

        // 3. Update S = exp(G_last) * S + U_new^T * K_tail, processing 32 tokens per half.
        float g_last = G_s[n - 1u];
        float decay_chunk = exp(g_last);
        if (tid < 64u) {
            D_diag[tid] = ((tid >> 3) == (tid & 7u)) ? decay_chunk : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 D_mat;
        simdgroup_load(D_mat, D_diag, 8u);
        for (uint rb = 0u; rb < 2u; ++rb) {
            for (uint cb = 0u; cb < 16u; ++cb) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, D_mat, S_tile[rb][cb]);
                S_tile[rb][cb] = tmp;
            }
        }
        for (uint t_half = 0u; t_half < 2u; ++t_half) {
            uint t0 = t_half * 32u;
            if (t0 >= n) {
                break;
            }
            for (uint tb = 0u; tb < 4u; ++tb) {
                for (uint vb = 0u; vb < 2u; ++vb) {
                    simdgroup_store(u_acc[t_half * 4u + tb][vb], S_stage + (tb * 8u) * Q4O_GDN_HD + (sgid * 16u + vb * 8u), Q4O_GDN_HD);
                }
            }
            for (uint k_half = 0u; k_half < 2u; ++k_half) {
                uint d0 = k_half * 64u;
                for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
                    uint tk = idx4 >> 4;
                    uint c4 = (idx4 & 15u) * 4u;
                    uint tl = t0 + tk;
                    float4 k4 = float4(0.0f);
                    if (tl < n) {
                        k4 = *(device const float4*)(k_buf + qk_base + ulong(tl) * Q4O_GDN_HD + d0 + c4);
                        k4 *= exp(g_last - G_s[tl]);
                    }
                    *(threadgroup float4*)(W_stage + tk * 64u + c4) = k4;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint tk = 0u; tk < 4u; ++tk) {
                    for (uint rb = 0u; rb < 2u; ++rb) {
                        simdgroup_float8x8 a;
                        simdgroup_load(a, S_stage + (tk * 8u) * Q4O_GDN_HD + (sgid * 16u + rb * 8u), Q4O_GDN_HD, ulong2(0), true);
                        for (uint cb = 0u; cb < 8u; ++cb) {
                            simdgroup_float8x8 b;
                            simdgroup_load(b, W_stage + (tk * 8u) * 64u + cb * 8u, 64u);
                            simdgroup_multiply_accumulate(S_tile[rb][k_half * 8u + cb], a, b, S_tile[rb][k_half * 8u + cb]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    device float* s_out = ssm_out + ulong(h) * Q4O_GDN_HD * Q4O_GDN_HD;
    for (uint rb = 0u; rb < 2u; ++rb) {
        for (uint cb = 0u; cb < 16u; ++cb) {
            simdgroup_store(S_tile[rb][cb], s_out + (sgid * 16u + rb * 8u) * Q4O_GDN_HD + cb * 8u, Q4O_GDN_HD);
        }
    }
}

kernel void q4o_gdn_chunk_norm_out(
    device const float* qkvz [[buffer(0)]],
    device const float* ssm_norm [[buffer(1)]],
    device const float* s_chk [[buffer(2)]],
    device const float* q_buf [[buffer(3)]],
    device const float* k_buf [[buffer(4)]],
    device const float* u_buf [[buffer(5)]],
    device const float* g_buf [[buffer(6)]],
    device float* gdn_out [[buffer(7)]],
    constant Q4oGdnChunkParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // 6208 floats = 24,832 bytes:
    // Phase 1 (Q*K^T): Q_stage[2048] + K_stage[2048] + G_s[64] (or M_tg[4096] + B_stage[2048] + G_s[64]).
    threadgroup float tg_buf[6208];
    threadgroup float* M_tg = tg_buf;              // [64, 64] = 4096 (also holds Q_stage + K_stage or O_half[32,128])
    threadgroup float* Q_stage = tg_buf;           // [64, 32] = 2048
    threadgroup float* K_stage = tg_buf + 2048;    // [64, 32] = 2048
    threadgroup float* B_stage = tg_buf + 4096;    // [64, 32] = 2048 (U_stage / Q_scaled)
    threadgroup float* G_s = tg_buf + 6144;        // [64]

    const uint c = tg.x;
    const uint h = tg.y;
    const uint hk = h % p.n_k_heads;
    const uint key_dim = p.n_k_heads * Q4O_GDN_HD;
    const uint value_dim = p.n_v_heads * Q4O_GDN_HD;
    const uint conv_ch = 2u * key_dim + value_dim;
    const uint c0 = c * Q4O_GDN_C;
    const uint n = min(Q4O_GDN_C, p.n_tok - c0);
    const ulong s_chk_off = (ulong(h) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_HD * Q4O_GDN_HD;
    const ulong qk_base = (ulong(hk) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C * Q4O_GDN_HD;
    const ulong vu_base = (ulong(h) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C * Q4O_GDN_HD;
    const ulong g_base = (ulong(h) * ulong(p.n_chunks) + ulong(c)) * Q4O_GDN_C;

    if (tid < Q4O_GDN_C) {
        G_s[tid] = g_buf[g_base + tid];
    }

    // 1. Compute Q * K^T into qk_acc[8] (sgid owns 8 rows [sgid*8..+7] x 64 cols).
    simdgroup_float8x8 qk_acc[8];
    for (uint cb = 0u; cb < 8u; ++cb) {
        qk_acc[cb] = simdgroup_float8x8(0.0f);
    }
    for (uint s = 0u; s < 4u; ++s) {
        uint d0 = s * 32u;
        for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
            uint tl = idx4 >> 3;
            uint c4 = (idx4 & 7u) * 4u;
            *(threadgroup float4*)(Q_stage + tl * 32u + c4) = *(device const float4*)(q_buf + qk_base + ulong(tl) * Q4O_GDN_HD + d0 + c4);
            *(threadgroup float4*)(K_stage + tl * 32u + c4) = *(device const float4*)(k_buf + qk_base + ulong(tl) * Q4O_GDN_HD + d0 + c4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 4u; ++k) {
            simdgroup_float8x8 a;
            simdgroup_load(a, Q_stage + (sgid * 8u) * 32u + k * 8u, 32u);
            for (uint cb = 0u; cb < 8u; ++cb) {
                simdgroup_float8x8 b;
                simdgroup_load(b, K_stage + (cb * 8u) * 32u + k * 8u, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(qk_acc[cb], a, b, qk_acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb = 0u; cb < 8u; ++cb) {
        simdgroup_store(qk_acc[cb], M_tg + (sgid * 8u) * 64u + cb * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mask M_qk[i, j] = (i < n && j <= i) ? M_tg[i, j] * exp(G[i] - G[j]) : 0.
    for (uint idx = tid; idx < 4096u; idx += 256u) {
        uint i = idx >> 6;
        uint j = idx & 63u;
        M_tg[idx] = (i < n && j <= i) ? (M_tg[idx] * exp(G_s[i] - G_s[j])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Intra-chunk o_acc = M_qk * U_new (sgid owns 8 rows x 128 v-dims -> 16 tiles).
    simdgroup_float8x8 o_acc[16];
    for (uint cb = 0u; cb < 16u; ++cb) {
        o_acc[cb] = simdgroup_float8x8(0.0f);
    }
    for (uint s = 0u; s < 4u; ++s) {
        uint v0 = s * 32u;
        for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
            uint tl = idx4 >> 3;
            uint c4 = (idx4 & 7u) * 4u;
            *(threadgroup float4*)(B_stage + tl * 32u + c4) = *(device const float4*)(u_buf + vu_base + ulong(tl) * Q4O_GDN_HD + v0 + c4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 8u; ++k) {
            simdgroup_float8x8 a;
            simdgroup_load(a, M_tg + (sgid * 8u) * 64u + k * 8u, 64u);
            for (uint cb = 0u; cb < 4u; ++cb) {
                simdgroup_float8x8 b;
                simdgroup_load(b, B_stage + (k * 8u) * 32u + cb * 8u, 32u);
                simdgroup_multiply_accumulate(o_acc[s * 4u + cb], a, b, o_acc[s * 4u + cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Inter-chunk o_acc += (exp(G) * q) * S_chk^T (M_tg is dead now, reuse [4096] for S_stage[128,32]).
    for (uint s = 0u; s < 4u; ++s) {
        uint d0 = s * 32u;
        for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
            uint tl = idx4 >> 3;
            uint c4 = (idx4 & 7u) * 4u;
            float4 q4 = (tl < n) ? (*(device const float4*)(q_buf + qk_base + ulong(tl) * Q4O_GDN_HD + d0 + c4) * exp(G_s[tl])) : float4(0.0f);
            *(threadgroup float4*)(B_stage + tl * 32u + c4) = q4;
        }
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint mv = idx4 >> 3;
            uint c4 = (idx4 & 7u) * 4u;
            *(threadgroup float4*)(M_tg + mv * 32u + c4) = *(device const float4*)(s_chk + s_chk_off + ulong(mv) * Q4O_GDN_HD + d0 + c4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 4u; ++k) {
            simdgroup_float8x8 a;
            simdgroup_load(a, B_stage + (sgid * 8u) * 32u + k * 8u, 32u);
            for (uint cb = 0u; cb < 16u; ++cb) {
                simdgroup_float8x8 b;
                simdgroup_load(b, M_tg + (cb * 8u) * 32u + k * 8u, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(o_acc[cb], a, b, o_acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Scale by p.scale, RMSNorm(o, ssm_norm) * sigmoid(z) -> gdn_out in 2 halves of 32 tokens.
    for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
        uint t_half0 = half_idx * 32u;
        if (t_half0 >= n) {
            break;
        }
        if ((sgid >> 2) == half_idx) {
            uint r0 = (sgid & 3u) * 8u;
            for (uint cb = 0u; cb < 16u; ++cb) {
                simdgroup_store(o_acc[cb], M_tg + r0 * Q4O_GDN_HD + cb * 8u, Q4O_GDN_HD);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_half = min(32u, n - t_half0);
        for (uint tl_h = sgid; tl_h < n_half; tl_h += 8u) {
            uint t = p.tok_offset + c0 + t_half0 + tl_h;
            float4 o4 = *(threadgroup const float4*)(M_tg + tl_h * Q4O_GDN_HD + lane * 4u) * p.scale;
            float ss = o4.x * o4.x;
            ss = fma(o4.y, o4.y, ss);
            ss = fma(o4.z, o4.z, ss);
            ss = fma(o4.w, o4.w, ss);
            ss = simd_sum(ss);
            float inv = 1.0f / sqrt(ss / float(Q4O_GDN_HD) + p.eps);
            float4 w4 = *(device const float4*)(ssm_norm + lane * 4u);
            float4 z4 = *(device const float4*)(qkvz + ulong(t) * p.qkvz_stride + conv_ch + h * Q4O_GDN_HD + lane * 4u);
            float4 y = (o4 * inv) * w4;
            float4 res4 = float4(y.x * q4o_sigmoid(z4.x), y.y * q4o_sigmoid(z4.y),
                                 y.z * q4o_sigmoid(z4.z), y.w * q4o_sigmoid(z4.w));
            *(device float4*)(gdn_out + ulong(t) * p.out_stride + h * Q4O_GDN_HD + lane * 4u) = res4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// QSA prep: split [q|gate], RMSNorm q and k, RoPE at start_pos + t, f16 K/V append, k_raw store
// and k_pool for completed 4-token blocks. k_raw is a ring of raw_rows positions: a block's
// pooled key only reads the raw rows of its own block, at most kpool - 1 rows before start_pos. Grid (n_heads + n_kv + 1, n_tok), 256 threads.
// ---------------------------------------------------------------------------

#define Q4O_QSA_HD 256u
#define Q4O_IDX_HD 128u

struct Q4oQsaPrepParams {
    uint n_tok;
    uint start_pos;
    uint cap;
    uint n_heads;       // 16
    uint n_kv;          // 2
    uint rope_half;     // 32
    uint qg_stride;     // 8192
    uint k_stride;      // 512
    uint v_stride;      // 512
    uint idx_k_stride;  // 128
    uint has_indexer;
    uint kpool;         // 4
    float eps;
    uint kv_only;
    uint raw_rows;      // rows of k_raw, a ring over positions
    uint _pad2;
};

kernel void q4o_qsa_prep(
    device const float* qg [[buffer(0)]],
    device const float* kin [[buffer(1)]],
    device const float* vin [[buffer(2)]],
    device const float* idx_k [[buffer(3)]],
    device const float* q_norm [[buffer(4)]],
    device const float* k_norm [[buffer(5)]],
    device const float* idx_k_norm [[buffer(6)]],
    device const float* inv_freq [[buffer(7)]],
    device half* k_cache [[buffer(8)]],
    device half* v_cache [[buffer(9)]],
    device float* k_raw [[buffer(10)]],
    device float* k_pool [[buffer(11)]],
    device float* q_out [[buffer(12)]],
    constant Q4oQsaPrepParams& p [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    threadgroup float row_s[Q4O_QSA_HD];
    const uint t = tg.y;
    const uint which = p.kv_only != 0u ? (p.n_heads + tg.x) : tg.x;
    if (t >= p.n_tok) {
        return;
    }
    const uint pos = p.start_pos + t;

    if (which < p.n_heads + p.n_kv) {
        const bool is_q = which < p.n_heads;
        float x = is_q ? qg[t * p.qg_stride + which * 2u * Q4O_QSA_HD + tid]
                       : kin[t * p.k_stride + (which - p.n_heads) * Q4O_QSA_HD + tid];
        float ss = q4o_tg_sum(x * x, sgid, lane, 8u, scratch);
        float inv = 1.0f / sqrt(ss / float(Q4O_QSA_HD) + p.eps);
        float y = (x * inv) * (is_q ? q_norm[tid] : k_norm[tid]);
        row_s[tid] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_n = p.rope_half;
        if (tid < 2u * half_n) {
            uint i = tid < half_n ? tid : tid - half_n;
            float2 r = q4o_rope_pair(row_s[i], row_s[i + half_n], pos, inv_freq[i]);
            y = tid < half_n ? r.x : r.y;
        }
        if (is_q) {
            q_out[(t * p.n_heads + which) * Q4O_QSA_HD + tid] = y;
        } else {
            uint g = which - p.n_heads;
            ulong off = (ulong(g) * ulong(p.cap) + ulong(pos)) * Q4O_QSA_HD + tid;
            k_cache[off] = half(y);
            v_cache[off] = half(vin[t * p.v_stride + g * Q4O_QSA_HD + tid]);
        }
        return;
    }

    // Indexer keys.
    if (p.has_indexer == 0u) {
        return;
    }
    if (tid < Q4O_IDX_HD) {
        k_raw[ulong(pos % p.raw_rows) * Q4O_IDX_HD + tid] = idx_k[t * p.idx_k_stride + tid];
    }
    if ((pos + 1u) % p.kpool != 0u) {
        return;
    }
    const uint b = pos / p.kpool;
    const uint first = b * p.kpool;
    float mean = 0.0f;
    if (tid < Q4O_IDX_HD) {
        for (uint m = 0u; m < p.kpool; ++m) {
            uint q = first + m;
            float r = q >= p.start_pos ? idx_k[(q - p.start_pos) * p.idx_k_stride + tid]
                                       : k_raw[ulong(q % p.raw_rows) * Q4O_IDX_HD + tid];
            mean += r;
        }
        mean = mean * (1.0f / float(p.kpool));
    }
    float ss = q4o_tg_sum(tid < Q4O_IDX_HD ? mean * mean : 0.0f, sgid, lane, 8u, scratch);
    float inv = 1.0f / sqrt(ss / float(Q4O_IDX_HD) + p.eps);
    float y = 0.0f;
    if (tid < Q4O_IDX_HD) {
        y = (mean * inv) * idx_k_norm[tid];
        row_s[tid] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_n = p.rope_half;
    if (tid < 2u * half_n) {
        uint i = tid < half_n ? tid : tid - half_n;
        float2 r = q4o_rope_pair(row_s[i], row_s[i + half_n], first, inv_freq[i]);
        y = tid < half_n ? r.x : r.y;
    }
    if (tid < Q4O_IDX_HD) {
        k_pool[ulong(b) * Q4O_IDX_HD + tid] = y;
    }
}

// ---------------------------------------------------------------------------
// QSA attention. Token t attends to positions 0..=start_pos+t (dense) or, when use_sel and
// L = start_pos+t+1 >= sparse_min_len, to the indexer selection sel[t]. Keys are split into
// fixed ranges of split_keys (a multiple of 32) that depend only on L, so a verify token matches
// the decode of the same position bit for bit. Grid (max_splits, n_kv, n_tok), 256 threads: the
// 8 simdgroups are the 8 query heads of kv head g; lane l holds dims [8l, 8l+8).
// A token with a single split writes attn_out = (acc / l) * sigmoid(gate) directly; otherwise it
// writes (acc, m, l) partials for q4o_qsa_attn_merge.
//
// sel layout per token (sel_stride u32): [0] n_blocks, [1] tail_start, [2] tail_len, [3] unused,
// [4 .. 4 + n_blocks) selected block ids, ascending.
// ---------------------------------------------------------------------------

struct Q4oAttnParams {
    uint n_tok;
    uint start_pos;
    uint cap;
    uint split_keys;
    uint max_splits;
    uint n_heads;       // 16
    uint n_kv;          // 2
    uint qg_stride;     // 8192
    uint out_stride;    // 4096
    uint use_sel;
    uint sparse_min_len;// 2052
    uint sel_stride;
    uint kpool;         // 4
    float scale;        // 1/16
    uint only_sparse;   // q4o_qsa_attn: skip dense tokens (the tiled prefill kernel did them)
    uint _pad1;
};

inline uint q4o_attn_n_keys(constant Q4oAttnParams& p, device const uint* sel, uint t, thread bool& sparse) {
    uint L = p.start_pos + t + 1u;
    sparse = p.use_sel != 0u && L >= p.sparse_min_len;
    if (sparse) {
        device const uint* st = sel + t * p.sel_stride;
        return st[0] * p.kpool + st[2];
    }
    return L;
}

inline uint q4o_attn_key_pos(constant Q4oAttnParams& p, device const uint* st, bool sparse, uint vk) {
    if (!sparse) {
        return vk;
    }
    uint nb = st[0] * p.kpool;
    if (vk < nb) {
        return st[4u + vk / p.kpool] * p.kpool + vk % p.kpool;
    }
    return st[1] + (vk - nb);
}

// U keys per step: the K and V rows of U keys are loaded before any of them is used, so U
// loads are in flight instead of one. Every key's arithmetic and the key order are those of
// U = 1, so the result has the same bits for every U.
template <uint U>
inline void q4o_qsa_attn_body(
    device const float* q, device const float* qg, device const half* k_cache,
    device const half* v_cache, device const uint* sel, device float* part, device float* out,
    constant Q4oAttnParams& p, uint3 tg, uint sgid, uint lane)
{
    const uint split = tg.x, g = tg.y, t = tg.z;
    if (t >= p.n_tok) {
        return;
    }
    bool sparse;
    const uint n_keys = q4o_attn_n_keys(p, sel, t, sparse);
    const uint n_splits = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (split >= n_splits || (p.only_sparse != 0u && !sparse)) {
        return;
    }
    device const uint* st = sel + t * p.sel_stride;
    const uint group = p.n_heads / p.n_kv;
    const uint h = g * group + sgid;
    if (sgid >= group) {
        return;
    }

    float qv[8];
    {
        device const float* qr = q + (t * p.n_heads + h) * Q4O_QSA_HD + lane * 8u;
        float4 a = *(device const float4*)qr;
        float4 b = *(device const float4*)(qr + 4);
        qv[0] = a.x; qv[1] = a.y; qv[2] = a.z; qv[3] = a.w;
        qv[4] = b.x; qv[5] = b.y; qv[6] = b.z; qv[7] = b.w;
    }
    float acc[8];
    for (uint e = 0u; e < 8u; ++e) {
        acc[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    device const half* kbase = k_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;
    device const half* vbase = v_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;

    const uint k_begin = split * p.split_keys;
    const uint k_end = min(k_begin + p.split_keys, n_keys);
    for (uint kb = k_begin; kb < k_end; kb += 32u) {
        const uint nk = min(32u, k_end - kb);
        float my_s = -INFINITY;
        uint my_pos = 0u;
        for (uint k0u = 0u; k0u < nk; k0u += U) {
            half4 ka[U], kb2[U];
            uint pu[U];
            for (uint u = 0u; u < U; ++u) {
                uint kk = min(k0u + u, nk - 1u);
                pu[u] = q4o_attn_key_pos(p, st, sparse, kb + kk);
                device const half4* kr = (device const half4*)(kbase + ulong(pu[u]) * Q4O_QSA_HD);
                ka[u] = kr[0];
                kb2[u] = kr[1];
            }
            for (uint u = 0u; u < U; ++u) {
                uint kk = k0u + u;
                if (kk >= nk) {
                    break;
                }
                float4 k0 = float4(ka[u]);
                float4 k1 = float4(kb2[u]);
                float part_s = qv[0] * k0.x;
                part_s = fma(qv[1], k0.y, part_s);
                part_s = fma(qv[2], k0.z, part_s);
                part_s = fma(qv[3], k0.w, part_s);
                part_s = fma(qv[4], k1.x, part_s);
                part_s = fma(qv[5], k1.y, part_s);
                part_s = fma(qv[6], k1.z, part_s);
                part_s = fma(qv[7], k1.w, part_s);
                float s = simd_sum(part_s) * p.scale;
                if (lane == kk) {
                    my_s = s;
                    my_pos = pu[u];
                }
            }
        }
        float m_tile = simd_max(my_s);
        float m_new = max(m, m_tile);
        float pk = lane < nk ? exp(my_s - m_new) : 0.0f;
        float corr = exp(m - m_new);
        l = l * corr + simd_sum(pk);
        for (uint e = 0u; e < 8u; ++e) {
            acc[e] = acc[e] * corr;
        }
        for (uint k0u = 0u; k0u < nk; k0u += U) {
            half4 va[U], vb2[U];
            float wu[U];
            for (uint u = 0u; u < U; ++u) {
                uint kk = min(k0u + u, nk - 1u);
                wu[u] = simd_shuffle(pk, ushort(kk));
                uint pos = simd_shuffle(my_pos, ushort(kk));
                device const half4* vr = (device const half4*)(vbase + ulong(pos) * Q4O_QSA_HD);
                va[u] = vr[0];
                vb2[u] = vr[1];
            }
            for (uint u = 0u; u < U; ++u) {
            if (k0u + u >= nk) {
                break;
            }
            float w = wu[u];
            float4 v0 = float4(va[u]);
            float4 v1 = float4(vb2[u]);
            acc[0] = fma(w, v0.x, acc[0]);
            acc[1] = fma(w, v0.y, acc[1]);
            acc[2] = fma(w, v0.z, acc[2]);
            acc[3] = fma(w, v0.w, acc[3]);
            acc[4] = fma(w, v1.x, acc[4]);
            acc[5] = fma(w, v1.y, acc[5]);
            acc[6] = fma(w, v1.z, acc[6]);
            acc[7] = fma(w, v1.w, acc[7]);
            }
        }
        m = m_new;
    }

    if (n_splits == 1u) {
        device const float* gr = qg + t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + lane * 8u;
        device float* orow = out + t * p.out_stride + h * Q4O_QSA_HD + lane * 8u;
        for (uint e = 0u; e < 8u; ++e) {
            orow[e] = (acc[e] / l) * q4o_sigmoid(gr[e]);
        }
        return;
    }
    const ulong pidx = (ulong(t) * p.max_splits + split) * p.n_heads + h;
    device float* pa = part + pidx * Q4O_QSA_HD + lane * 8u;
    for (uint e = 0u; e < 8u; ++e) {
        pa[e] = acc[e];
    }
    if (lane == 0u) {
        device float* pml = part + ulong(p.n_tok) * p.max_splits * p.n_heads * Q4O_QSA_HD + pidx * 2u;
        pml[0] = m;
        pml[1] = l;
    }
}

#define Q4O_ATTN_KERNEL(NAME, U)                                                                   \
    kernel void NAME(                                                                              \
        device const float* q [[buffer(0)]], device const float* qg [[buffer(1)]],                 \
        device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],        \
        device const uint* sel [[buffer(4)]], device float* part [[buffer(5)]],                    \
        device float* out [[buffer(6)]], constant Q4oAttnParams& p [[buffer(7)]],                  \
        uint3 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],   \
        uint lane [[thread_index_in_simdgroup]])                                                   \
    {                                                                                              \
        q4o_qsa_attn_body<U>(q, qg, k_cache, v_cache, sel, part, out, p, tg, sgid, lane);          \
    }
Q4O_ATTN_KERNEL(q4o_qsa_attn, 1u)
Q4O_ATTN_KERNEL(q4o_qsa_attn_u4, 4u)

// Decode attention with one key per lane for the scores: lane j of a simdgroup (query head h)
// takes the full 256-dim dot of key kb + j against q (held in threadgroup memory), so a chunk of
// 32 keys needs no cross-lane reduction per key. The value pass keeps 8 dims per lane, reads each
// key's weight and position from threadgroup memory and loads the values of 8 keys before using
// any of them; the sums still run in key order. Same grid, splits and outputs as q4o_qsa_attn;
// the score sums run in another order, so the bits differ from it. Each token's result depends
// only on its own keys and split, so token t of an n-token window matches a 1-token call.
struct Q4oAttnFusedParams {
    Q4oAttnParams a;
    uint rope_half;
    float eps;
    uint sync_base;
    uint _pad;
};

template <bool FUSE_PREP, bool FUSE_MERGE>
inline void q4o_qsa_attn_lpk_impl(
    device const float* q,
    device const float* qg,
    device const half* k_cache,
    device const half* v_cache,
    device const uint* sel,
    device float* part,
    device float* out,
    constant Q4oAttnParams& p,
    uint rope_half,
    float eps,
    uint sync_base,
    device const float* q_norm,
    device const float* inv_freq,
    device atomic_uint* sync,
    threadgroup float4* q_s,
    threadgroup float* w_s,
    threadgroup uint* pos_s,
    threadgroup uint* last_split,
    uint3 tg,
    uint tid,
    uint sgid,
    uint lane)
{
    const uint split = tg.x, g = tg.y, t = tg.z;
    if (t >= p.n_tok) {
        return;
    }
    bool sparse;
    const uint n_keys = q4o_attn_n_keys(p, sel, t, sparse);
    const uint n_splits = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (split >= n_splits || (p.only_sparse != 0u && !sparse)) {
        return;
    }
    device const uint* st = sel + t * p.sel_stride;
    const uint group = p.n_heads / p.n_kv;
    const uint h = g * group + sgid;
    if (sgid >= group) {
        return;
    }
    threadgroup float4* q_sg = q_s + sgid * 64u;
    threadgroup float* w_sg = w_s + sgid * 32u;
    threadgroup uint* pos_sg = pos_s + sgid * 32u;
    if (FUSE_PREP) {
        device const float* qgr = qg + t * p.qg_stride + h * 2u * Q4O_QSA_HD;
        threadgroup float* row_s = (threadgroup float*)q_sg;
        float x[8];
        x[0] = qgr[lane];
        float ss = simd_sum(x[0] * x[0]);
        for (uint s = 1u; s < 8u; ++s) {
            float xv = qgr[s * 32u + lane];
            x[s] = xv;
            ss += simd_sum(xv * xv);
        }
        float inv = 1.0f / sqrt(ss / float(Q4O_QSA_HD) + eps);
        for (uint s = 0u; s < 8u; ++s) {
            row_s[s * 32u + lane] = (x[s] * inv) * q_norm[s * 32u + lane];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = p.start_pos + t;
        float y[8];
        for (uint s = 0u; s < 8u; ++s) {
            uint tid_eq = s * 32u + lane;
            float v = row_s[tid_eq];
            if (tid_eq < 2u * rope_half) {
                uint i = tid_eq < rope_half ? tid_eq : tid_eq - rope_half;
                float2 r = q4o_rope_pair(row_s[i], row_s[i + rope_half], pos, inv_freq[i]);
                v = tid_eq < rope_half ? r.x : r.y;
            }
            y[s] = v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < 8u; ++s) {
            row_s[s * 32u + lane] = y[s];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        device const float4* qr = (device const float4*)(q + (t * p.n_heads + h) * Q4O_QSA_HD);
        q_sg[lane] = qr[lane];
        q_sg[lane + 32u] = qr[lane + 32u];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float acc[8];
    for (uint e = 0u; e < 8u; ++e) {
        acc[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    device const half* kbase = k_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD;
    device const half* vbase = v_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;
    const uint k_begin = split * p.split_keys;
    const uint k_end = min(k_begin + p.split_keys, n_keys);
    for (uint kb = k_begin; kb < k_end; kb += 32u) {
        const uint nk = min(32u, k_end - kb);
        const bool valid = lane < nk;
        uint pos = q4o_attn_key_pos(p, st, sparse, kb + min(lane, nk - 1u));
        device const half4* kr = (device const half4*)(kbase + ulong(pos) * Q4O_QSA_HD);
        float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint i = 0u; i < 64u; i += 4u) {
            a0 = fma(float4(kr[i]), q_sg[i], a0);
            a1 = fma(float4(kr[i + 1u]), q_sg[i + 1u], a1);
            a2 = fma(float4(kr[i + 2u]), q_sg[i + 2u], a2);
            a3 = fma(float4(kr[i + 3u]), q_sg[i + 3u], a3);
        }
        float4 a = (a0 + a1) + (a2 + a3);
        float s = valid ? ((a.x + a.y) + (a.z + a.w)) * p.scale : -INFINITY;
        float m_tile = simd_max(s);
        float m_new = max(m, m_tile);
        float pk = valid ? exp(s - m_new) : 0.0f;
        float corr = exp(m - m_new);
        l = l * corr + simd_sum(pk);
        for (uint e = 0u; e < 8u; ++e) {
            acc[e] = acc[e] * corr;
        }
        w_sg[lane] = pk;
        pos_sg[lane] = pos;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u; k0 < nk; k0 += 8u) {
            half4 vh[8][2];
            for (uint u = 0u; u < 8u; ++u) {
                uint kk = min(k0 + u, nk - 1u);
                device const half4* vr = (device const half4*)(vbase + ulong(pos_sg[kk]) * Q4O_QSA_HD);
                vh[u][0] = vr[0];
                vh[u][1] = vr[1];
            }
            for (uint u = 0u; u < 8u; ++u) {
                if (k0 + u < nk) {
                    float w = w_sg[k0 + u];
                    float4 v0 = float4(vh[u][0]);
                    float4 v1 = float4(vh[u][1]);
                    acc[0] = fma(w, v0.x, acc[0]);
                    acc[1] = fma(w, v0.y, acc[1]);
                    acc[2] = fma(w, v0.z, acc[2]);
                    acc[3] = fma(w, v0.w, acc[3]);
                    acc[4] = fma(w, v1.x, acc[4]);
                    acc[5] = fma(w, v1.y, acc[5]);
                    acc[6] = fma(w, v1.z, acc[6]);
                    acc[7] = fma(w, v1.w, acc[7]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        m = m_new;
    }

    if (n_splits == 1u) {
        device const float* gr = qg + t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + lane * 8u;
        device float* orow = out + t * p.out_stride + h * Q4O_QSA_HD + lane * 8u;
        for (uint e = 0u; e < 8u; ++e) {
            orow[e] = (acc[e] / l) * q4o_sigmoid(gr[e]);
        }
        return;
    }
    const ulong pidx = (ulong(t) * p.max_splits + split) * p.n_heads + h;
    device float* pa = part + pidx * Q4O_QSA_HD + lane * 8u;
    if (FUSE_MERGE) {
        for (uint e = 0u; e < 8u; ++e) {
            atomic_store_explicit((device atomic_uint*)(pa + e), as_type<uint>(acc[e]), memory_order_relaxed);
        }
        if (lane == 0u) {
            device float* pml = part + ulong(p.n_tok) * p.max_splits * p.n_heads * Q4O_QSA_HD + pidx * 2u;
            atomic_store_explicit((device atomic_uint*)pml, as_type<uint>(m), memory_order_relaxed);
            atomic_store_explicit((device atomic_uint*)(pml + 1u), as_type<uint>(l), memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            device atomic_uint* cnt = sync + (sync_base + t * p.n_kv + g);
            uint prev = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
            uint is_last = (prev == n_splits - 1u) ? 1u : 0u;
            if (is_last != 0u) {
                atomic_store_explicit(cnt, 0u, memory_order_relaxed);
            }
            *last_split = is_last;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (*last_split == 0u) {
            return;
        }
        device float* pml_base = part + ulong(p.n_tok) * p.max_splits * p.n_heads * Q4O_QSA_HD;
        const ulong base = ulong(t) * p.max_splits * p.n_heads + h;
        float M = -INFINITY;
        for (uint s = 0u; s < n_splits; ++s) {
            ulong idx = base + s * p.n_heads;
            float ms = as_type<float>(atomic_load_explicit((device atomic_uint*)(pml_base + idx * 2u), memory_order_relaxed));
            M = max(M, ms);
        }
        float acc_m[8];
        float l_m = 0.0f;
        for (uint e = 0u; e < 8u; ++e) {
            acc_m[e] = 0.0f;
        }
        for (uint s = 0u; s < n_splits; ++s) {
            ulong idx = base + s * p.n_heads;
            float ms = as_type<float>(atomic_load_explicit((device atomic_uint*)(pml_base + idx * 2u), memory_order_relaxed));
            float ls = as_type<float>(atomic_load_explicit((device atomic_uint*)(pml_base + idx * 2u + 1u), memory_order_relaxed));
            float w = exp(ms - M);
            float lw = ls * w;
            device float* psa = part + idx * Q4O_QSA_HD + lane * 8u;
            for (uint e = 0u; e < 8u; ++e) {
                float pv = as_type<float>(atomic_load_explicit((device atomic_uint*)(psa + e), memory_order_relaxed));
                float a = pv * w;
                acc_m[e] = (s == 0u) ? a : (acc_m[e] + a);
            }
            l_m = (s == 0u) ? lw : (l_m + lw);
        }
        device const float* gr = qg + t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + lane * 8u;
        device float* orow = out + t * p.out_stride + h * Q4O_QSA_HD + lane * 8u;
        for (uint e = 0u; e < 8u; ++e) {
            orow[e] = (acc_m[e] / l_m) * q4o_sigmoid(gr[e]);
        }
        return;
    }
    for (uint e = 0u; e < 8u; ++e) {
        pa[e] = acc[e];
    }
    if (lane == 0u) {
        device float* pml = part + ulong(p.n_tok) * p.max_splits * p.n_heads * Q4O_QSA_HD + pidx * 2u;
        pml[0] = m;
        pml[1] = l;
    }
}

kernel void q4o_qsa_attn_lpk(
    device const float* q [[buffer(0)]],
    device const float* qg [[buffer(1)]],
    device const half* k_cache [[buffer(2)]],
    device const half* v_cache [[buffer(3)]],
    device const uint* sel [[buffer(4)]],
    device float* part [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Q4oAttnParams& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 q_s[8u * 64u];
    threadgroup float w_s[8u * 32u];
    threadgroup uint pos_s[8u * 32u];
    threadgroup uint last_split;
    q4o_qsa_attn_lpk_impl<false, false>(
        q, qg, k_cache, v_cache, sel, part, out, p, 0u, 0.0f, 0u,
        nullptr, nullptr, nullptr, q_s, w_s, pos_s, &last_split, tg, tid, sgid, lane);
}

#define Q4O_ATTN_LPK_FUSED(NAME, FPREP, FMERGE)                                                      \
    kernel void NAME(                                                                                \
        device const float* q [[buffer(0)]], device const float* qg [[buffer(1)]],                   \
        device const half* k_cache [[buffer(2)]], device const half* v_cache [[buffer(3)]],          \
        device const uint* sel [[buffer(4)]], device float* part [[buffer(5)]],                      \
        device float* out [[buffer(6)]], constant Q4oAttnFusedParams& fp [[buffer(7)]],              \
        device const float* q_norm [[buffer(8)]], device const float* inv_freq [[buffer(9)]],        \
        device atomic_uint* sync [[buffer(10)]],                                                     \
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],         \
        uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])       \
    {                                                                                                \
        threadgroup float4 q_s[8u * 64u];                                                            \
        threadgroup float w_s[8u * 32u];                                                             \
        threadgroup uint pos_s[8u * 32u];                                                            \
        threadgroup uint last_split;                                                                 \
        q4o_qsa_attn_lpk_impl<FPREP, FMERGE>(                                                        \
            q, qg, k_cache, v_cache, sel, part, out, fp.a, fp.rope_half, fp.eps, fp.sync_base,       \
            q_norm, inv_freq, sync, q_s, w_s, pos_s, &last_split, tg, tid, sgid, lane);              \
    }

Q4O_ATTN_LPK_FUSED(q4o_qsa_attn_lpk_m, false, true)
Q4O_ATTN_LPK_FUSED(q4o_qsa_attn_lpk_p, true, false)
Q4O_ATTN_LPK_FUSED(q4o_qsa_attn_lpk_pm, true, true)
#undef Q4O_ATTN_LPK_FUSED

// Dense causal prefill attention, 4 query tokens per threadgroup: each K/V row is loaded once
// for the 4 tokens. Tokens that use the indexer selection (L >= sparse_min_len when use_sel) are
// skipped here and done by q4o_qsa_attn with only_sparse. One split per token, so the result can
// differ in the last bits from the split decode form; prefill is never compared bitwise with it.
// Grid (ceil(n_tok / 4), n_kv), 256 threads (8 simdgroups = the 8 query heads of kv head g).
#define Q4O_PF_QT 4u

kernel void q4o_qsa_attn_prefill(
    device const float* q [[buffer(0)]],
    device const float* qg [[buffer(1)]],
    device const half* k_cache [[buffer(2)]],
    device const half* v_cache [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q4oAttnParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.y;
    const uint t0 = tg.x * Q4O_PF_QT;
    if (t0 >= p.n_tok) {
        return;
    }
    const uint group = p.n_heads / p.n_kv;
    if (sgid >= group) {
        return;
    }
    const uint h = g * group + sgid;
    const uint nt = min(Q4O_PF_QT, p.n_tok - t0);
    bool active[Q4O_PF_QT];
    uint pos_t[Q4O_PF_QT];
    uint key_end = 0u;
    float qv[Q4O_PF_QT][8];
    float acc[Q4O_PF_QT][8];
    float m[Q4O_PF_QT], l[Q4O_PF_QT];
    for (uint i = 0u; i < Q4O_PF_QT; ++i) {
        uint t = t0 + i;
        pos_t[i] = p.start_pos + t;
        uint L = pos_t[i] + 1u;
        active[i] = i < nt && !(p.use_sel != 0u && L >= p.sparse_min_len);
        if (active[i]) {
            key_end = max(key_end, L);
        }
        m[i] = -INFINITY;
        l[i] = 0.0f;
        for (uint e = 0u; e < 8u; ++e) {
            acc[i][e] = 0.0f;
            qv[i][e] = 0.0f;
        }
        if (active[i]) {
            device const float* qr = q + (t * p.n_heads + h) * Q4O_QSA_HD + lane * 8u;
            for (uint e = 0u; e < 8u; ++e) {
                qv[i][e] = qr[e];
            }
        }
    }
    if (key_end == 0u) {
        return;
    }
    device const half* kbase = k_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;
    device const half* vbase = v_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD + lane * 8u;

    for (uint kb = 0u; kb < key_end; kb += 32u) {
        const uint nk = min(32u, key_end - kb);
        float my_s[Q4O_PF_QT];
        for (uint i = 0u; i < Q4O_PF_QT; ++i) {
            my_s[i] = -INFINITY;
        }
        for (uint kk = 0u; kk < nk; ++kk) {
            const uint pos = kb + kk;
            device const half4* kr = (device const half4*)(kbase + ulong(pos) * Q4O_QSA_HD);
            float4 k0 = float4(kr[0]);
            float4 k1 = float4(kr[1]);
            for (uint i = 0u; i < Q4O_PF_QT; ++i) {
                float ps = qv[i][0] * k0.x;
                ps = fma(qv[i][1], k0.y, ps);
                ps = fma(qv[i][2], k0.z, ps);
                ps = fma(qv[i][3], k0.w, ps);
                ps = fma(qv[i][4], k1.x, ps);
                ps = fma(qv[i][5], k1.y, ps);
                ps = fma(qv[i][6], k1.z, ps);
                ps = fma(qv[i][7], k1.w, ps);
                float s = simd_sum(ps) * p.scale;
                if (lane == kk && active[i] && pos <= pos_t[i]) {
                    my_s[i] = s;
                }
            }
        }
        float pk[Q4O_PF_QT];
        for (uint i = 0u; i < Q4O_PF_QT; ++i) {
            float m_new = max(m[i], simd_max(my_s[i]));
            pk[i] = (lane < nk && my_s[i] != -INFINITY) ? exp(my_s[i] - m_new) : 0.0f;
            float corr = m_new == -INFINITY ? 1.0f : exp(m[i] - m_new);
            l[i] = l[i] * corr + simd_sum(pk[i]);
            for (uint e = 0u; e < 8u; ++e) {
                acc[i][e] = acc[i][e] * corr;
            }
            m[i] = m_new;
        }
        for (uint kk = 0u; kk < nk; ++kk) {
            device const half4* vr = (device const half4*)(vbase + ulong(kb + kk) * Q4O_QSA_HD);
            float4 v0 = float4(vr[0]);
            float4 v1 = float4(vr[1]);
            for (uint i = 0u; i < Q4O_PF_QT; ++i) {
                float w = simd_shuffle(pk[i], ushort(kk));
                acc[i][0] = fma(w, v0.x, acc[i][0]);
                acc[i][1] = fma(w, v0.y, acc[i][1]);
                acc[i][2] = fma(w, v0.z, acc[i][2]);
                acc[i][3] = fma(w, v0.w, acc[i][3]);
                acc[i][4] = fma(w, v1.x, acc[i][4]);
                acc[i][5] = fma(w, v1.y, acc[i][5]);
                acc[i][6] = fma(w, v1.z, acc[i][6]);
                acc[i][7] = fma(w, v1.w, acc[i][7]);
            }
        }
    }
    for (uint i = 0u; i < Q4O_PF_QT; ++i) {
        if (!active[i]) {
            continue;
        }
        uint t = t0 + i;
        device const float* gr = qg + t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + lane * 8u;
        device float* orow = out + t * p.out_stride + h * Q4O_QSA_HD + lane * 8u;
        for (uint e = 0u; e < 8u; ++e) {
            orow[e] = (acc[i][e] / l[i]) * q4o_sigmoid(gr[e]);
        }
    }
}

// Tiled simdgroup_float8x8 FlashAttention prefill (4 query tokens x 8 query heads = 32 Q rows
// per threadgroup, 16 key-value rows per tile, HD = 256 in FP32).
// Grid (ceil(n_tok / 4), n_kv, 1), 512 threads (16 simdgroups = 4 M-groups x 4 D-slices).
// Skips tokens handled by indexer sparse selection (L >= sparse_min_len when use_sel).
#define Q4O_MMA_TOK 4u
#define Q4O_MMA_BQ 32u
#define Q4O_MMA_BK 16u

kernel void q4o_qsa_attn_prefill_mma(
    device const float* q [[buffer(0)]],
    device const float* qg [[buffer(1)]],
    device const half* k_cache [[buffer(2)]],
    device const half* v_cache [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q4oAttnParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // 4928 floats = 19,712 bytes:
    // sKV[4096] (aliases sS_part[2048] and sOut_sg[4096]) + sP[512] + sDiag[256] + sAlpha[32] + sInvL[32].
    threadgroup float tg_buf[4928];
    threadgroup float* sKV = tg_buf;               // [16, 256]
    threadgroup float* sS_part = tg_buf;           // [4, 32, 16] = 2048
    threadgroup float* sP = tg_buf + 4096;         // [32, 16]
    threadgroup float* sDiag = tg_buf + 4608;      // [4, 8, 8]
    threadgroup float* sAlpha = tg_buf + 4864;     // [32]
    threadgroup float* sInvL = tg_buf + 4896;      // [32]

    const uint g = tg.y;
    const uint t_base = tg.x * Q4O_MMA_TOK;
    if (t_base >= p.n_tok) {
        return;
    }

    bool active_tok[Q4O_MMA_TOK];
    uint pos_tok[Q4O_MMA_TOK];
    uint key_end = 0u;
    for (uint i = 0u; i < Q4O_MMA_TOK; ++i) {
        uint t = t_base + i;
        uint pos = p.start_pos + t;
        uint L = pos + 1u;
        pos_tok[i] = pos;
        active_tok[i] = t < p.n_tok && !(p.use_sel != 0u && L >= p.sparse_min_len);
        if (active_tok[i]) {
            key_end = max(key_end, L);
        }
    }
    if (key_end == 0u) {
        return;
    }

    const uint gqa_ratio = p.n_heads / p.n_kv;
    const uint sg_m = sgid >> 2; // 0..3 -> 8 Q rows each (32 rows total)
    const uint sg_d = sgid & 3u; // 0..3 -> 64 D cols each (D_TILES = 8)

    // Two-phase Q prologue into registers Q_reg[8].
    simdgroup_float8x8 Q_reg[8];
    simdgroup_float8x8 O_reg[8];
    for (uint d = 0u; d < 8u; ++d) {
        O_reg[d] = simdgroup_float8x8(0.0f);
    }
    for (uint q_half = 0u; q_half < 2u; ++q_half) {
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 512u) {
            uint lr = idx4 >> 6;
            uint d4 = (idx4 & 63u) * 4u;
            uint qr = q_half * 16u + lr;
            uint local_t = qr / gqa_ratio;
            uint local_h = qr - local_t * gqa_ratio;
            uint t = t_base + local_t;
            float4 fq = float4(0.0f);
            if (t < p.n_tok) {
                uint h = g * gqa_ratio + local_h;
                fq = *(device const float4*)(q + (ulong(t) * p.n_heads + h) * Q4O_QSA_HD + d4);
            }
            *(threadgroup float4*)(sKV + lr * Q4O_QSA_HD + d4) = fq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg_m >> 1) == q_half) {
            uint local_m = sg_m & 1u;
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_load(Q_reg[d], sKV + (local_m * 8u) * Q4O_QSA_HD + sg_d * 64u + d * 8u, Q4O_QSA_HD);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float m_row0 = -INFINITY;
    float m_row1 = -INFINITY;
    float l_row0 = 0.0f;
    float l_row1 = 0.0f;

    device const half* kbase = k_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD;
    device const half* vbase = v_cache + ulong(g) * ulong(p.cap) * Q4O_QSA_HD;

    for (uint kb = 0u; kb < key_end; kb += Q4O_MMA_BK) {
        const uint count = min(Q4O_MMA_BK, key_end - kb);

        // 1. Load K[kb..kb+count-1, 0..255] into sKV[16, 256].
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 512u) {
            uint k_off = idx4 >> 6;
            uint d4 = (idx4 & 63u) * 4u;
            float4 hk = k_off < count ? float4(*(device const half4*)(kbase + ulong(kb + k_off) * Q4O_QSA_HD + d4)) : float4(0.0f);
            *(threadgroup float4*)(sKV + k_off * Q4O_QSA_HD + d4) = hk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute S_acc0, S_acc1 (each 8x8) = Q_reg * K^T.
        simdgroup_float8x8 S_acc0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 S_acc1 = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < 8u; ++d) {
            uint d_off = sg_d * 64u + d * 8u;
            simdgroup_float8x8 K0, K1;
            simdgroup_load(K0, sKV + 0u * Q4O_QSA_HD + d_off, Q4O_QSA_HD, ulong2(0), true);
            simdgroup_load(K1, sKV + 8u * Q4O_QSA_HD + d_off, Q4O_QSA_HD, ulong2(0), true);
            simdgroup_multiply_accumulate(S_acc0, Q_reg[d], K0, S_acc0);
            simdgroup_multiply_accumulate(S_acc1, Q_reg[d], K1, S_acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Store partials to sS_part[4][32][16] and barrier.
        simdgroup_store(S_acc0, sS_part + sg_d * 512u + (sg_m * 8u) * Q4O_MMA_BK + 0u, Q4O_MMA_BK);
        simdgroup_store(S_acc1, sS_part + sg_d * 512u + (sg_m * 8u) * Q4O_MMA_BK + 8u, Q4O_MMA_BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online softmax over rows [sgid*2, sgid*2+1], 16 keys in lanes 0..15.
        const bool active_k = (lane < count);
        const uint k_pos = kb + lane;
        for (uint r = 0u; r < 2u; ++r) {
            uint qr = sgid * 2u + r;
            uint local_t = qr / gqa_ratio;
            bool valid_q = active_tok[local_t];
            uint q_pos = pos_tok[local_t];

            float score = -INFINITY;
            if (active_k && valid_q && k_pos <= q_pos) {
                score = (sS_part[0u * 512u + qr * Q4O_MMA_BK + lane]
                       + sS_part[1u * 512u + qr * Q4O_MMA_BK + lane]
                       + sS_part[2u * 512u + qr * Q4O_MMA_BK + lane]
                       + sS_part[3u * 512u + qr * Q4O_MMA_BK + lane]) * p.scale;
            }

            float m_blk = simd_max(score);
            float m_old = (r == 0u) ? m_row0 : m_row1;
            float l_old = (r == 0u) ? l_row0 : l_row1;
            float alpha_o = 1.0f;
            float w = 0.0f;
            if (isfinite(m_blk)) {
                float m_new = max(m_old, m_blk);
                float alpha_l = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
                alpha_o = (l_old > 0.0f) ? alpha_l : 1.0f;
                w = isfinite(score) ? exp(score - m_new) : 0.0f;
                float row_sum = simd_sum(w);
                float l_new = l_old * alpha_l + row_sum;
                if (r == 0u) {
                    m_row0 = m_new;
                    l_row0 = l_new;
                } else {
                    m_row1 = m_new;
                    l_row1 = l_new;
                }
            }
            if (lane < Q4O_MMA_BK) {
                sP[qr * Q4O_MMA_BK + lane] = w;
            }
            if (lane == 0u) {
                sAlpha[qr] = alpha_o;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Build diagonal rescale matrices sDiag[4][8][8] and load V into sKV[16, 256].
        if (tid < 256u) {
            uint m = tid >> 6;
            uint cell = tid & 63u;
            sDiag[tid] = ((cell >> 3) == (cell & 7u)) ? sAlpha[m * 8u + (cell >> 3)] : 0.0f;
        }
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 512u) {
            uint k_off = idx4 >> 6;
            uint d4 = (idx4 & 63u) * 4u;
            float4 hv = k_off < count ? float4(*(device const half4*)(vbase + ulong(kb + k_off) * Q4O_QSA_HD + d4)) : float4(0.0f);
            *(threadgroup float4*)(sKV + k_off * Q4O_QSA_HD + d4) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Rescale O_reg when any row in this sg_m group needs it.
        float row_alpha = sAlpha[sg_m * 8u + (lane & 7u)];
        if (simd_any(row_alpha != 1.0f)) {
            simdgroup_float8x8 D_a;
            simdgroup_load(D_a, sDiag + sg_m * 64u, 8u);
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, D_a, O_reg[d]);
                O_reg[d] = tmp;
            }
        }

        // 7. Accumulate O_reg += P[32, 16] * V[16, 256].
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_float8x8 P_tile;
            simdgroup_load(P_tile, sP + (sg_m * 8u) * Q4O_MMA_BK + j * 8u, Q4O_MMA_BK);
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_float8x8 V_tile;
                simdgroup_load(V_tile, sKV + (j * 8u) * Q4O_QSA_HD + sg_d * 64u + d * 8u, Q4O_QSA_HD);
                simdgroup_multiply_accumulate(O_reg[d], P_tile, V_tile, O_reg[d]);
            }
        }
        if (kb + Q4O_MMA_BK < key_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 8. Final normalize + sigmoid(gate) store to out.
    if (lane == 0u) {
        sInvL[sgid * 2u + 0u] = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
        sInvL[sgid * 2u + 1u] = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sOut_sg = sKV + sgid * 256u;
    for (uint half_d = 0u; half_d < 2u; ++half_d) {
        for (uint sub = 0u; sub < 4u; ++sub) {
            simdgroup_store(O_reg[half_d * 4u + sub], sOut_sg + sub * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step4 = lane; step4 < 64u; step4 += 32u) {
            uint r_in_8 = step4 >> 3;
            uint c4 = (step4 & 7u) * 4u;
            uint qr = sg_m * 8u + r_in_8;
            uint local_t = qr / gqa_ratio;
            uint local_h = qr - local_t * gqa_ratio;
            if (active_tok[local_t]) {
                uint t = t_base + local_t;
                uint h = g * gqa_ratio + local_h;
                uint col = sg_d * 64u + half_d * 32u + c4;
                float4 ov = *(threadgroup float4*)(sOut_sg + r_in_8 * 32u + c4);
                float inv_l = sInvL[qr];
                float4 g4 = *(device const float4*)(qg + ulong(t) * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + col);
                float4 gated = float4(ov.x * inv_l * q4o_sigmoid(g4.x),
                                      ov.y * inv_l * q4o_sigmoid(g4.y),
                                      ov.z * inv_l * q4o_sigmoid(g4.z),
                                      ov.w * inv_l * q4o_sigmoid(g4.w));
                *(device float4*)(out + ulong(t) * p.out_stride + h * Q4O_QSA_HD + col) = gated;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Merge split partials in split order. Grid (n_heads, n_tok), 256 threads (one per dim).
kernel void q4o_qsa_attn_merge(
    device const float* qg [[buffer(0)]],
    device const uint* sel [[buffer(1)]],
    device const float* part [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Q4oAttnParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x, t = tg.y;
    if (t >= p.n_tok || h >= p.n_heads) {
        return;
    }
    bool sparse;
    const uint n_keys = q4o_attn_n_keys(p, sel, t, sparse);
    const uint n_splits = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (n_splits <= 1u) {
        return;
    }
    device const float* pml = part + ulong(p.n_tok) * p.max_splits * p.n_heads * Q4O_QSA_HD;
    const ulong base = ulong(t) * p.max_splits * p.n_heads + h;
    float M = -INFINITY;
    for (uint s = 0u; s < n_splits; ++s) {
        M = max(M, pml[(base + s * p.n_heads) * 2u]);
    }
    float acc = 0.0f, l = 0.0f;
    for (uint s = 0u; s < n_splits; ++s) {
        ulong idx = base + s * p.n_heads;
        float w = exp(pml[idx * 2u] - M);
        float a = part[idx * Q4O_QSA_HD + tid] * w;
        float lw = pml[idx * 2u + 1u] * w;
        if (s == 0u) {
            acc = a;
            l = lw;
        } else {
            acc += a;
            l += lw;
        }
    }
    float gate = qg[t * p.qg_stride + h * 2u * Q4O_QSA_HD + Q4O_QSA_HD + tid];
    out[t * p.out_stride + h * Q4O_QSA_HD + tid] = (acc / l) * q4o_sigmoid(gate);
}

// ---------------------------------------------------------------------------
// Lightning indexer. Active for token t only when L = start_pos + t + 1 >= sparse_min_len.
// Scores: score[b] = scale * sum_h max(0, q_h . k_pool[b]) for b < L / kpool, with q_h the
// RMSNorm'd and roped indexer query. Grid (ceil(max_blocks / 256), n_tok), 256 threads.
// ---------------------------------------------------------------------------

struct Q4oIndexerParams {
    uint n_tok;
    uint start_pos;
    uint n_heads;       // 4
    uint rope_half;     // 32
    uint idx_q_stride;  // 512
    uint score_stride;  // floats per token
    uint sel_stride;    // u32 per token
    uint sparse_min_len;// 2052
    uint top_blocks;    // 512
    uint kpool;         // 4
    float eps;
    float scale;        // 1 / sqrt(128)
};

kernel void q4o_indexer_score(
    device const float* idx_q [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const float* k_pool [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant Q4oIndexerParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float q_s[4 * Q4O_IDX_HD];
    const uint t = tg.y;
    if (t >= p.n_tok) {
        return;
    }
    const uint pos = p.start_pos + t;
    const uint L = pos + 1u;
    if (L < p.sparse_min_len) {
        return;
    }
    const uint n_blocks = L / p.kpool;
    if (tg.x * 256u >= n_blocks) {
        return;
    }
    if (sgid < p.n_heads) {
        float4 x = *(device const float4*)(idx_q + t * p.idx_q_stride + sgid * Q4O_IDX_HD + lane * 4u);
        float ss = x.x * x.x;
        ss += x.y * x.y;
        ss += x.z * x.z;
        ss += x.w * x.w;
        ss = simd_sum(ss);
        float inv = 1.0f / sqrt(ss / float(Q4O_IDX_HD) + p.eps);
        float4 w = *(device const float4*)(q_norm + lane * 4u);
        *(threadgroup float4*)(q_s + sgid * Q4O_IDX_HD + lane * 4u) = (x * inv) * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 rot = float2(0.0f);
    const uint hr = tid / p.rope_half, ir = tid % p.rope_half;
    const bool do_rope = hr < p.n_heads;
    if (do_rope) {
        threadgroup float* qh = q_s + hr * Q4O_IDX_HD;
        rot = q4o_rope_pair(qh[ir], qh[ir + p.rope_half], pos, inv_freq[ir]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (do_rope) {
        threadgroup float* qh = q_s + hr * Q4O_IDX_HD;
        qh[ir] = rot.x;
        qh[ir + p.rope_half] = rot.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tg.x * 256u + tid;
    if (b >= n_blocks) {
        return;
    }
    device const float4* kp = (device const float4*)(k_pool + ulong(b) * Q4O_IDX_HD);
    float sum_relu = 0.0f;
    for (uint hh = 0u; hh < p.n_heads; ++hh) {
        threadgroup const float4* qh = (threadgroup const float4*)(q_s + hh * Q4O_IDX_HD);
        float dot = 0.0f;
        for (uint i = 0u; i < Q4O_IDX_HD / 4u; ++i) {
            float4 kv = kp[i];
            float4 qv = qh[i];
            dot += qv.x * kv.x;
            dot += qv.y * kv.y;
            dot += qv.z * kv.z;
            dot += qv.w * kv.w;
        }
        if (dot > 0.0f) {
            sum_relu += dot;
        }
    }
    scores[ulong(t) * p.score_stride + b] = sum_relu * p.scale;
}

// Top-k blocks per token: radix select (4 passes of 8 bits over the f32 bits; scores are >= 0
// so the bits order like the values), then an ordered compaction that keeps every block above
// the threshold and the lowest-id blocks equal to it. Grid (n_tok), 1024 threads.
kernel void q4o_indexer_select(
    device const float* scores [[buffer(0)]],
    device uint* sel [[buffer(1)]],
    constant Q4oIndexerParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint n_threads [[threads_per_threadgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_state[2];
    threadgroup uint scan_scratch[32];
    if (t >= p.n_tok) {
        return;
    }
    const uint L = p.start_pos + t + 1u;
    if (L < p.sparse_min_len) {
        return;
    }
    const uint n = L / p.kpool;
    const uint n_sg = n_threads / 32u;
    device const uint* su = (device const uint*)(scores + ulong(t) * p.score_stride);
    device uint* st = sel + ulong(t) * p.sel_stride;
    const uint top = min(p.top_blocks, n);

    uint prefix = 0u, mask = 0u, krem = top;
    for (int pass = 3; pass >= 0; --pass) {
        const uint shift = uint(pass) * 8u;
        for (uint i = tid; i < 256u; i += n_threads) {
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < n; b += n_threads) {
            uint u = su[b];
            if ((u & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(u >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint above = 0u, dsel = 0u;
            for (int dg = 255; dg >= 0; --dg) {
                uint c = atomic_load_explicit(&hist[dg], memory_order_relaxed);
                if (above + c >= krem) {
                    dsel = uint(dg);
                    break;
                }
                above += c;
            }
            shared_state[0] = prefix | (dsel << shift);
            shared_state[1] = krem - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = shared_state[0];
        krem = shared_state[1];
        mask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint eq_base = 0u, out_base = 0u;
    for (uint c0 = 0u; c0 < n; c0 += n_threads) {
        const uint b = c0 + tid;
        const uint u = b < n ? su[b] : 0u;
        const bool gt = b < n && u > prefix;
        const bool eq = b < n && u == prefix;
        uint eq_total;
        uint eq_rank = q4o_tg_excl_scan(eq ? 1u : 0u, sgid, lane, n_sg, scan_scratch, eq_total);
        const bool take = gt || (eq && eq_base + eq_rank < krem);
        uint take_total;
        uint out_rank = q4o_tg_excl_scan(take ? 1u : 0u, sgid, lane, n_sg, scan_scratch, take_total);
        if (take) {
            st[4u + out_base + out_rank] = b;
        }
        eq_base += eq_total;
        out_base += take_total;
    }
    if (tid == 0u) {
        st[0] = out_base;
        st[1] = n * p.kpool;
        st[2] = L - n * p.kpool;
        st[3] = 0u;
    }
}

// ---------------------------------------------------------------------------
// MoE router from precomputed logits: softmax, top-k by probability (ties to the lower id),
// w = p / max(sum of the top-k p in rank order, renorm_eps). Grid (n_tok), 256 threads.
// ---------------------------------------------------------------------------

struct Q4oRouterParams {
    uint n_tok;
    uint n_exp;          // <= 256
    uint top_k;          // 8
    uint logit_stride;
    uint out_stride;     // ids / weights per token
    float renorm_eps;    // 2^-14
    uint _pad0;
    uint _pad1;
};

kernel void q4o_router_topk(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant Q4oRouterParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    threadgroup float best_v[8];
    threadgroup uint best_i[8];
    threadgroup uint win_i[1];
    threadgroup float top_p[32];
    threadgroup uint top_id[32];
    if (t >= p.n_tok) {
        return;
    }
    const bool valid = tid < p.n_exp;
    const float x = valid ? logits[t * p.logit_stride + tid] : -INFINITY;
    float mx = simd_max(x);
    if (lane == 0u) {
        scratch[sgid] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = scratch[0];
    for (uint i = 1u; i < 8u; ++i) {
        mx = max(mx, scratch[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = valid ? exp(x - mx) : 0.0f;
    float sum = q4o_tg_sum(e, sgid, lane, 8u, scratch);
    float pr = valid ? e * (1.0f / sum) : -1.0f;

    bool taken = !valid;
    for (uint k = 0u; k < p.top_k; ++k) {
        float v = taken ? -1.0f : pr;
        float sv = simd_max(v);
        uint si = simd_min(v == sv ? tid : 0xFFFFFFFFu);
        if (lane == 0u) {
            best_v[sgid] = sv;
            best_i[sgid] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = best_v[0];
            uint bi = best_i[0];
            for (uint i = 1u; i < 8u; ++i) {
                if (best_v[i] > bv || (best_v[i] == bv && best_i[i] < bi)) {
                    bv = best_v[i];
                    bi = best_i[i];
                }
            }
            win_i[0] = bi;
            top_p[k] = bv;
            top_id[k] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win_i[0]) {
            taken = true;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float s = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            s += top_p[k];
        }
        float denom = max(s, p.renorm_eps);
        for (uint k = 0u; k < p.top_k; ++k) {
            ids[t * p.out_stride + k] = top_id[k];
            weights[t * p.out_stride + k] = top_p[k] / denom;
        }
    }
}
