// Inkling 2 DSpark speculative drafter kernels (`ShaderSuite::Inkling2DSpark`), compiled as COMMON + this file.

#define DSPARK_QT_F32   0u
#define DSPARK_QT_F16   1u
#define DSPARK_QT_Q4_0  2u
#define DSPARK_QT_Q8_0  8u
#define DSPARK_QT_BF16 30u

#define DSPARK_MAX_GQA 8u

inline float dspark_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float dspark_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float dspark_safe_tanh(float x) {
    return tanh(clamp(x, -40.0f, 40.0f));
}

inline float dspark_red16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline bool dspark_better(float v, uint i, float bv, uint bi) {
    return v > bv || (v == bv && i < bi);
}

inline float dspark_tg_sum_256(float val, uint sgid, uint lane, threadgroup float* sg_sums) {
    float out = tg_sum_256(val, sgid, lane, sg_sums);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

inline float dspark_tg_sum_128(float val, uint sgid, uint lane, threadgroup float* sg_sums) {
    val = simd_sum(val);
    if (lane == 0u) sg_sums[sgid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float total = simd_sum((lane < 4u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) sg_sums[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg_sums[0];
}

// ============================================================================
// 1. Flat F32 copy (`dspark_copy_f32`) for target tap capture
// ============================================================================

struct DSparkCopyParams {
    uint n_elems;
    uint _pad[3];
};

kernel void dspark_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant DSparkCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n_elems) {
        dst[gid] = src[gid];
    }
}

// ============================================================================
// 2. Context mix + RMSNorm (`dspark_ctx_mix_norm`)
// ============================================================================

struct DSparkCtxMixParams {
    uint n_tok;
    uint d;
    uint n_feats;
    uint tap_feat_stride;
    uint tok_off;
    uint out_stride;
    uint pos0;
    uint out_ring_cap; // 0 = linear `t * out_stride`, >0 = `((pos0 + t) % out_ring_cap) * out_stride`
    float eps;
    uint _pad[3];
};

kernel void dspark_ctx_mix_norm(
    device const float* taps [[buffer(0)]],
    device const float* mix [[buffer(1)]],
    device const float* norm [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DSparkCtxMixParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    if (t >= p.n_tok) return;

    uint row_idx = p.tok_off + t;
    uint dst_row = (p.out_ring_cap > 0u) ? ((p.pos0 + t) % p.out_ring_cap) : t;
    device float* dst = out + size_t(dst_row) * p.out_stride;

    if (p.d <= 4096u) {
        float loc[16];
        float ss = 0.0f;
        for (uint k = 0u; k < 16u; ++k) {
            uint i = tid + k * 256u;
            if (i < p.d) {
                float acc = 0.0f;
                for (uint f = 0u; f < p.n_feats; ++f) {
                    float v = taps[size_t(f) * p.tap_feat_stride + size_t(row_idx) * p.d + i];
                    acc = fma(mix[f], v, acc);
                }
                loc[k] = acc;
                ss = fma(acc, acc, ss);
            }
        }
        ss = dspark_tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.d) + p.eps);
        for (uint k = 0u; k < 16u; ++k) {
            uint i = tid + k * 256u;
            if (i < p.d) {
                dst[i] = (loc[k] * inv) * norm[i];
            }
        }
    } else {
        float ss = 0.0f;
        for (uint i = tid; i < p.d; i += 256u) {
            float acc = 0.0f;
            for (uint f = 0u; f < p.n_feats; ++f) {
                float v = taps[size_t(f) * p.tap_feat_stride + size_t(row_idx) * p.d + i];
                acc = fma(mix[f], v, acc);
            }
            ss = fma(acc, acc, ss);
        }
        ss = dspark_tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.d) + p.eps);
        for (uint i = tid; i < p.d; i += 256u) {
            float acc = 0.0f;
            for (uint f = 0u; f < p.n_feats; ++f) {
                float v = taps[size_t(f) * p.tap_feat_stride + size_t(row_idx) * p.d + i];
                acc = fma(mix[f], v, acc);
            }
            dst[i] = (acc * inv) * norm[i];
        }
    }
}

// ============================================================================
// 3. Per-head RMSNorm + NEOX RoPE (+ optional F16 KV ring write)
//    Grid: (n_heads, n_tok, 1), TPG: 128
// ============================================================================

struct DSparkHeadNormRopeParams {
    uint n_tok;
    uint n_heads;
    uint hd;
    uint rope_dim;
    uint pos0;
    uint k_stride;
    uint v_stride;
    uint out_stride;
    uint kv_cap;
    uint kv_dim;
    uint dst_is_f16;
    uint copy_v;
    float rope_theta;
    float eps;
    uint _pad[2];
};

kernel void dspark_head_norm_rope(
    device const float* src_k [[buffer(0)]],
    device const float* src_v [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device uchar* dst_k [[buffer(3)]],
    device half* dst_v_f16 [[buffer(4)]],
    constant DSparkHeadNormRopeParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sbuf[256];
    threadgroup float sg_sums[4];

    uint h = tgpig.x;
    uint t = tgpig.y;
    if (h >= p.n_heads || t >= p.n_tok) return;

    device const float* sk = src_k + size_t(t) * p.k_stride + size_t(h) * p.hd;
    float ss = 0.0f;
    for (uint c = tid; c < p.hd; c += 128u) {
        float x = sk[c];
        sbuf[c] = x;
        ss = fma(x, x, ss);
    }
    ss = dspark_tg_sum_128(ss, sgid, lane, sg_sums);
    float inv = rsqrt(ss / float(p.hd) + p.eps);
    for (uint c = tid; c < p.hd; c += 128u) {
        sbuf[c] = (sbuf[c] * inv) * norm_w[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = p.pos0 + t;
    uint half_rope = p.rope_dim >> 1;
    for (uint c = tid; c < p.hd; c += 128u) {
        float val = sbuf[c];
        if (c < p.rope_dim) {
            bool first_half = c < half_rope;
            uint pair_i = first_half ? c : (c - half_rope);
            float inv_freq = 1.0f / pow(p.rope_theta, 2.0f * float(pair_i) / float(p.rope_dim));
            float angle = float(pos) * inv_freq;
            float sin_a = sin(angle);
            float cos_a = cos(angle);
            if (first_half) {
                float x1 = sbuf[c + half_rope];
                val = val * cos_a - x1 * sin_a;
            } else {
                float x0 = sbuf[c - half_rope];
                val = x0 * sin_a + val * cos_a;
            }
        }
        if (p.dst_is_f16 != 0u) {
            uint kv_row = pos % p.kv_cap;
            device half* dk = (device half*)dst_k + size_t(kv_row) * p.kv_dim + size_t(h) * p.hd;
            dk[c] = half(val);
            if (p.copy_v != 0u) {
                device const float* sv = src_v + size_t(t) * p.v_stride + size_t(h) * p.hd;
                device half* dv = dst_v_f16 + size_t(kv_row) * p.kv_dim + size_t(h) * p.hd;
                dv[c] = half(sv[c]);
            }
        } else {
            device float* dk = (device float*)dst_k + size_t(t) * p.out_stride + size_t(h) * p.hd;
            dk[c] = val;
        }
    }
}

// ============================================================================
// 4. Block embedding / elementwise helpers
// ============================================================================

struct DSparkFillMaskParams {
    uint len; // 1 + n_draft
    uint d;
    uint has_scale;
    float embedding_scale;
};

kernel void dspark_fill_mask_scale(
    device const float* mask_embd [[buffer(0)]],
    device float* x [[buffer(1)]],
    constant DSparkFillMaskParams& p [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint j = tgpig.y;
    uint c = tgpig.x * 256u + tid;
    if (j >= p.len || c >= p.d) return;
    float v = (j == 0u) ? x[c] : mask_embd[size_t(j - 1u) * p.d + c];
    if (p.has_scale != 0u) {
        v *= p.embedding_scale;
    }
    x[size_t(j) * p.d + c] = v;
}

struct DSparkAddNormParams {
    uint n_tok;
    uint d;
    uint x_stride;
    uint add_stride;
    uint out_stride;
    float eps;
    uint _pad[2];
};

kernel void dspark_add_rms_norm(
    device float* x [[buffer(0)]],
    device const float* add_in [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DSparkAddNormParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    if (t >= p.n_tok) return;
    device float* xr = x + size_t(t) * p.x_stride;
    device const float* ar = add_in + size_t(t) * p.add_stride;
    device float* yr = out + size_t(t) * p.out_stride;

    if (p.d <= 4096u) {
        float loc[16];
        float ss = 0.0f;
        for (uint k = 0u; k < 16u; ++k) {
            uint i = tid + k * 256u;
            if (i < p.d) {
                float v = xr[i] + ar[i];
                xr[i] = v;
                loc[k] = v;
                ss = fma(v, v, ss);
            }
        }
        ss = dspark_tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.d) + p.eps);
        for (uint k = 0u; k < 16u; ++k) {
            uint i = tid + k * 256u;
            if (i < p.d) {
                yr[i] = (loc[k] * inv) * norm_w[i];
            }
        }
    } else {
        float ss = 0.0f;
        for (uint i = tid; i < p.d; i += 256u) {
            float v = xr[i] + ar[i];
            xr[i] = v;
            ss = fma(v, v, ss);
        }
        ss = dspark_tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.d) + p.eps);
        for (uint i = tid; i < p.d; i += 256u) {
            yr[i] = (xr[i] * inv) * norm_w[i];
        }
    }
}

kernel void dspark_silu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DSparkCopyParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n_elems) {
        out[gid] = dspark_silu(gate[gid]) * up[gid];
    }
}

kernel void dspark_add_inplace(
    device float* dst [[buffer(0)]],
    device const float* rhs [[buffer(1)]],
    constant DSparkCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n_elems) {
        dst[gid] += rhs[gid];
    }
}

// ============================================================================
// 5. Non-causal split-K GQA block attention (`dspark_block_attn_*`)
// ============================================================================

struct DSparkBlockAttnParams {
    uint n_ctx;
    uint len;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint sliding_window;
    uint is_swa;
    uint kv_cap;
    uint split_keys;
    uint max_splits;
    uint part_stride; // hd + 2
    float attn_scale;
};

kernel void dspark_block_attn_split(
    device const float* q [[buffer(0)]],
    device const half* ctx_k [[buffer(1)]],
    device const half* ctx_v [[buffer(2)]],
    device const float* blk_k [[buffer(3)]],
    device const float* blk_v [[buffer(4)]],
    device float* part [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant DSparkBlockAttnParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint sp = tgpig.x;
    uint hk = tgpig.y;
    uint t = tgpig.z;
    if (t >= p.len || hk >= p.n_kv_heads) return;

    uint n_drop = (p.is_swa != 0u && p.sliding_window > 0u && p.n_ctx >= p.sliding_window)
        ? (p.n_ctx - (p.sliding_window - 1u))
        : 0u;
    uint n_ctx_vis = p.n_ctx - n_drop;
    uint n_keys = n_ctx_vis + p.len;
    uint n_splits = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (sp >= n_splits) return;

    uint ki0 = sp * p.split_keys;
    uint ki1 = min(n_keys, ki0 + p.split_keys);
    uint group = p.n_heads / p.n_kv_heads;
    uint h0 = hk * group;
    uint q_stride = p.n_heads * p.hd;
    uint kv_dim = p.n_kv_heads * p.hd;

    float q_reg[DSPARK_MAX_GQA][4];
    float m_sg[DSPARK_MAX_GQA];
    float l_sg[DSPARK_MAX_GQA];
    float acc[DSPARK_MAX_GQA][4];

    for (uint g = 0u; g < group; ++g) {
        uint h = h0 + g;
        device const float* qh = q + size_t(t) * q_stride + size_t(h) * p.hd;
        for (uint c = 0u; c < 4u; ++c) {
            uint ch = lane * 4u + c;
            q_reg[g][c] = (ch < p.hd) ? qh[ch] : 0.0f;
            acc[g][c] = 0.0f;
        }
        m_sg[g] = -INFINITY;
        l_sg[g] = 0.0f;
    }

    for (uint ki = ki0 + sgid; ki < ki1; ki += 4u) {
        float k_val[4], v_val[4];
        if (ki < n_ctx_vis) {
            uint kv_row = (n_drop + ki) % p.kv_cap;
            device const half* kh = ctx_k + size_t(kv_row) * kv_dim + size_t(hk) * p.hd;
            device const half* vh = ctx_v + size_t(kv_row) * kv_dim + size_t(hk) * p.hd;
            if ((p.hd & 3u) == 0u && lane * 4u < p.hd) {
                float4 hk4 = float4(*(device const half4*)(kh + lane * 4u));
                float4 hv4 = float4(*(device const half4*)(vh + lane * 4u));
                k_val[0] = hk4.x; k_val[1] = hk4.y; k_val[2] = hk4.z; k_val[3] = hk4.w;
                v_val[0] = hv4.x; v_val[1] = hv4.y; v_val[2] = hv4.z; v_val[3] = hv4.w;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    k_val[c] = (ch < p.hd) ? float(kh[ch]) : 0.0f;
                    v_val[c] = (ch < p.hd) ? float(vh[ch]) : 0.0f;
                }
            }
        } else {
            uint bi = ki - n_ctx_vis;
            device const float* kh = blk_k + size_t(bi) * kv_dim + size_t(hk) * p.hd;
            device const float* vh = blk_v + size_t(bi) * kv_dim + size_t(hk) * p.hd;
            if ((p.hd & 3u) == 0u && lane * 4u < p.hd) {
                float4 fk4 = *(device const float4*)(kh + lane * 4u);
                float4 fv4 = *(device const float4*)(vh + lane * 4u);
                k_val[0] = fk4.x; k_val[1] = fk4.y; k_val[2] = fk4.z; k_val[3] = fk4.w;
                v_val[0] = fv4.x; v_val[1] = fv4.y; v_val[2] = fv4.z; v_val[3] = fv4.w;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    k_val[c] = (ch < p.hd) ? kh[ch] : 0.0f;
                    v_val[c] = (ch < p.hd) ? vh[ch] : 0.0f;
                }
            }
        }

        for (uint g = 0u; g < group; ++g) {
            float kd = 0.0f;
            for (uint c = 0u; c < 4u; ++c) kd = fma(k_val[c], q_reg[g][c], kd);
            kd = simd_sum(kd);
            float lgt = kd * p.attn_scale;

            float m_new = max(m_sg[g], lgt);
            float alpha = (m_sg[g] == -INFINITY) ? 0.0f : exp(m_sg[g] - m_new);
            float beta = exp(lgt - m_new);
            l_sg[g] = l_sg[g] * alpha + beta;
            for (uint c = 0u; c < 4u; ++c) acc[g][c] = acc[g][c] * alpha + beta * v_val[c];
            m_sg[g] = m_new;
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4 * 128];

    for (uint g = 0u; g < group; ++g) {
        if (lane == 0u) {
            tg_m[sgid] = m_sg[g];
            tg_l[sgid] = l_sg[g];
        }
        for (uint c = 0u; c < 4u; ++c) {
            uint ch = lane * 4u + c;
            if (ch < p.hd) tg_acc[sgid * 128u + ch] = acc[g][c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            uint h = h0 + g;
            float mk = -INFINITY, lk = 0.0f;
            float ok[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint s = 0u; s < 4u; ++s) {
                float ms = tg_m[s];
                if (ms == -INFINITY) continue;
                float ls = tg_l[s];
                float m_new = max(mk, ms);
                float fa = (mk == -INFINITY) ? 0.0f : exp(mk - m_new);
                float fb = exp(ms - m_new);
                lk = lk * fa + ls * fb;
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < p.hd) ok[c] = ok[c] * fa + fb * tg_acc[s * 128u + ch];
                }
                mk = m_new;
            }
            if (n_splits == 1u) {
                float inv_l = (lk > 0.0f) ? (1.0f / lk) : 0.0f;
                device float* oh = out + size_t(t) * q_stride + size_t(h) * p.hd;
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < p.hd) oh[ch] = ok[c] * inv_l;
                }
            } else {
                device float* dst = part + (size_t(t * p.n_heads + h) * p.max_splits + sp) * p.part_stride;
                if (lane == 0u) {
                    dst[0] = mk;
                    dst[1] = lk;
                }
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < p.hd) dst[2u + ch] = ok[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dspark_block_attn_merge(
    device const float* part [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DSparkBlockAttnParams& p [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgpig.x;
    uint t = tgpig.y;
    if (h >= p.n_heads || t >= p.len) return;

    uint n_drop = (p.is_swa != 0u && p.sliding_window > 0u && p.n_ctx >= p.sliding_window)
        ? (p.n_ctx - (p.sliding_window - 1u))
        : 0u;
    uint n_keys = (p.n_ctx - n_drop) + p.len;
    uint n_splits = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (n_splits <= 1u) return;

    uint q_stride = p.n_heads * p.hd;
    device const float* pbase = part + size_t(t * p.n_heads + h) * p.max_splits * p.part_stride;
    device float* oh = out + size_t(t) * q_stride + size_t(h) * p.hd;
    for (uint ch = tid; ch < p.hd; ch += 128u) {
        float mk = -INFINITY, lk = 0.0f, ov = 0.0f;
        for (uint s = 0u; s < n_splits; ++s) {
            device const float* sp = pbase + size_t(s) * p.part_stride;
            float ms = sp[0];
            if (ms == -INFINITY) continue;
            float ls = sp[1];
            float m_new = max(mk, ms);
            float fa = (mk == -INFINITY) ? 0.0f : exp(mk - m_new);
            float fb = exp(ms - m_new);
            lk = lk * fa + ls * fb;
            ov = ov * fa + sp[2u + ch] * fb;
            mk = m_new;
        }
        oh[ch] = (lk > 0.0f) ? (ov / lk) : 0.0f;
    }
}

// ============================================================================
// 6. Markov RNN head (`dspark_markov_*`)
// ============================================================================

struct DSparkMarkovParams {
    uint r;
    uint d;
    uint vocab_size;
    uint n_tg;
    uint j_step;
    uint anchor;
    uint f_rnn_row;
    uint w1_row_bytes;
    uint w2_row_bytes;
    uint has_w2_b;
    uint write_logits;
    float softcap;
};

kernel void dspark_markov_init(
    device float* s_buf [[buffer(0)]],
    device uint* prev_tok [[buffer(1)]],
    constant DSparkMarkovParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    for (uint i = tid; i < p.r; i += 256u) {
        s_buf[i] = 0.0f;
    }
    if (tid == 0u) {
        prev_tok[0] = p.anchor;
    }
}

kernel void dspark_markov_joint_prep(
    device const float* s_buf [[buffer(0)]],
    device const uchar* markov_w1 [[buffer(1)]],
    device const uint* prev_tok [[buffer(2)]],
    device const float* hid [[buffer(3)]],
    device const float* f_rnn [[buffer(4)]],
    device float* joint [[buffer(5)]],
    constant DSparkMarkovParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint prev = prev_tok[0];
    uint total = 2u * p.r + 2u * p.d;
    device const float* h_row = hid + size_t(p.j_step + 1u) * p.d;
    device const float* f_row = f_rnn + size_t(p.f_rnn_row) * p.d;
    device const uchar* w1_row = markov_w1 + size_t(prev) * p.w1_row_bytes;

    for (uint idx = tid; idx < total; idx += 256u) {
        float val = 0.0f;
        if (idx < p.r) {
            val = s_buf[idx];
        } else if (idx < 2u * p.r) {
            uint k = idx - p.r;
            if (FC_QUANT_TYPE == DSPARK_QT_F32) {
                val = ((device const float*)w1_row)[k];
            } else if (FC_QUANT_TYPE == DSPARK_QT_F16) {
                val = float(((device const half*)w1_row)[k]);
            } else if (FC_QUANT_TYPE == DSPARK_QT_BF16) {
                val = bf16_to_float(((device const ushort*)w1_row)[k]);
            } else if (FC_QUANT_TYPE == DSPARK_QT_Q8_0) {
                uint b = k >> 5;
                uint sub = k & 31u;
                device const uchar* blk = w1_row + size_t(b) * 34u;
                float d = float(as_type<half>(*(device const ushort*)blk));
                int q = int(((device const char*)(blk + 2u))[sub]);
                val = d * float(q);
            }
        } else if (idx < 2u * p.r + p.d) {
            val = h_row[idx - 2u * p.r];
        } else {
            val = f_row[idx - (2u * p.r + p.d)];
        }
        joint[idx] = val;
    }
}

kernel void dspark_markov_gru_step(
    device float* s_buf [[buffer(0)]],
    device const float* j_raw [[buffer(1)]],
    device const float* joint_b [[buffer(2)]],
    device float* m_buf [[buffer(3)]],
    constant DSparkMarkovParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    for (uint i = tid; i < p.r; i += 256u) {
        float g = dspark_sigmoid(j_raw[i] + joint_b[i]);
        float c = dspark_safe_tanh(j_raw[p.r + i] + joint_b[p.r + i]);
        s_buf[i] = c + g * (s_buf[i] - c);
        m_buf[i] = dspark_safe_tanh(j_raw[2u * p.r + i] + joint_b[2u * p.r + i]);
    }
}

template <uint QT, typename MP>
inline void dspark_markov_vocab_s1_body(
    device const uchar* w2,
    device const float* w2_b,
    device const float* base_logits,
    MP m_buf,
    device uint* part_out,
    device float* debug_logits,
    constant DSparkMarkovParams& p,
    uint tg,
    uint tid,
    uint sgid,
    uint lane,
    threadgroup float* vals)
{
    if (tg * 16u >= p.vocab_size) return;

    uint hid = sgid * 2u + (lane >> 4);
    uint sub = lane & 15u;
    uint row0 = tg * 16u + hid * 2u;

    device const uchar* rp[2];
    bool valid_r[2];
    for (uint rr = 0u; rr < 2u; ++rr) {
        uint r_idx = row0 + rr;
        valid_r[rr] = r_idx < p.vocab_size;
        rp[rr] = valid_r[rr] ? (w2 + size_t(r_idx) * p.w2_row_bytes) : w2;
    }

    float acc[2] = {0.0f, 0.0f};
    if (QT == DSPARK_QT_Q8_0) {
        uint nblk = p.r >> 5;
        for (uint b = 0u; b < nblk; ++b) {
            uint kb = b << 5;
            uint ki = kb + 2u * sub;
            float2 xv = float2(m_buf[ki], m_buf[ki + 1u]);
            for (uint rr = 0u; rr < 2u; ++rr) {
                if (valid_r[rr]) {
                    device const uchar* blk = rp[rr] + size_t(b) * 34u;
                    float d = float(as_type<half>(*(device const ushort*)blk));
                    short q01 = *(device const short*)(blk + 2u + 2u * sub);
                    float w0 = float((int(q01) << 24) >> 24);
                    float w1 = float(int(q01) >> 8);
                    acc[rr] = fma(d, fma(w1, xv.y, w0 * xv.x), acc[rr]);
                }
            }
        }
    } else if (QT == DSPARK_QT_Q4_0) {
        uint nblk = p.r >> 5;
        for (uint b = 0u; b < nblk; ++b) {
            uint kb = b << 5;
            float x0 = m_buf[kb + sub];
            float x1 = m_buf[kb + 16u + sub];
            for (uint rr = 0u; rr < 2u; ++rr) {
                if (valid_r[rr]) {
                    device const uchar* blk = rp[rr] + size_t(b) * 18u;
                    float d = float(as_type<half>(*(device const ushort*)blk));
                    uchar qb = blk[2u + sub];
                    float w0 = float(int(qb & 0x0Fu) - 8);
                    float w1 = float(int(qb >> 4) - 8);
                    acc[rr] = fma(d, fma(w1, x1, w0 * x0), acc[rr]);
                }
            }
        }
    } else if ((p.r & 63u) == 0u) {
        uint nstep = p.r >> 6;
        for (uint st = 0u; st < nstep; ++st) {
            uint kb = st * 64u + sub * 4u;
            float4 xv = float4(m_buf[kb], m_buf[kb + 1u], m_buf[kb + 2u], m_buf[kb + 3u]);
            for (uint rr = 0u; rr < 2u; ++rr) {
                if (!valid_r[rr]) continue;
                float4 wv;
                if (QT == DSPARK_QT_F32) {
                    wv = *(device const float4*)(rp[rr] + kb * 4u);
                } else if (QT == DSPARK_QT_F16) {
                    wv = float4(*(device const half4*)(rp[rr] + kb * 2u));
                } else {
                    ushort4 uv = *(device const ushort4*)(rp[rr] + kb * 2u);
                    wv = float4(bf16_to_float(uv.x), bf16_to_float(uv.y), bf16_to_float(uv.z), bf16_to_float(uv.w));
                }
                acc[rr] = fma(wv.w, xv.w, fma(wv.z, xv.z, fma(wv.y, xv.y, fma(wv.x, xv.x, acc[rr]))));
            }
        }
    } else {
        uint nstep = (p.r + 15u) >> 4;
        for (uint st = 0u; st < nstep; ++st) {
            uint k = st * 16u + sub;
            float xv = (k < p.r) ? m_buf[k] : 0.0f;
            for (uint rr = 0u; rr < 2u; ++rr) {
                if (!valid_r[rr] || k >= p.r) continue;
                float wv;
                if (QT == DSPARK_QT_F32) {
                    wv = ((device const float*)rp[rr])[k];
                } else if (QT == DSPARK_QT_F16) {
                    wv = float(((device const half*)rp[rr])[k]);
                } else {
                    wv = bf16_to_float(((device const ushort*)rp[rr])[k]);
                }
                acc[rr] = fma(wv, xv, acc[rr]);
            }
        }
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        acc[rr] = dspark_red16(acc[rr]);
    }

    if (sub == 0u) {
        for (uint rr = 0u; rr < 2u; ++rr) {
            if (valid_r[rr]) {
                uint row = row0 + rr;
                float v = base_logits[size_t(p.j_step) * p.vocab_size + row] + acc[rr];
                if (p.has_w2_b != 0u) {
                    v += w2_b[row];
                }
                if (p.softcap > 0.0f) {
                    v = tanh(clamp(v / p.softcap, -40.0f, 40.0f)) * p.softcap;
                }
                if (p.write_logits != 0u) {
                    debug_logits[size_t(p.j_step) * p.vocab_size + row] = v;
                }
                vals[hid * 2u + rr] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint n_valid = min(16u, p.vocab_size - tg * 16u);
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = 0u; i < n_valid; ++i) {
            uint row = tg * 16u + i;
            float v = vals[i];
            if (dspark_better(v, row, bv, bi)) {
                bv = v;
                bi = row;
            }
        }
        float z = 0.0f;
        for (uint i = 0u; i < n_valid; ++i) {
            z += exp(vals[i] - bv);
        }
        part_out[size_t(tg) * 3u + 0u] = as_type<uint>(bv);
        part_out[size_t(tg) * 3u + 1u] = bi;
        part_out[size_t(tg) * 3u + 2u] = as_type<uint>(z);
    }
}

kernel void dspark_markov_vocab_s1(
    device const uchar* w2 [[buffer(0)]],
    device const float* w2_b [[buffer(1)]],
    device const float* base_logits [[buffer(2)]],
    device const float* m_buf [[buffer(3)]],
    device uint* part_out [[buffer(4)]],
    device float* debug_logits [[buffer(5)]],
    constant DSparkMarkovParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float vals[16];
    threadgroup float sm[256];
    if (p.r <= 256u) {
        for (uint i = tid; i < p.r; i += 128u) {
            sm[i] = m_buf[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (FC_QUANT_TYPE) {
            case DSPARK_QT_F32:  dspark_markov_vocab_s1_body<DSPARK_QT_F32>(w2, w2_b, base_logits, (threadgroup const float*)sm, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            case DSPARK_QT_F16:  dspark_markov_vocab_s1_body<DSPARK_QT_F16>(w2, w2_b, base_logits, (threadgroup const float*)sm, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            case DSPARK_QT_Q4_0: dspark_markov_vocab_s1_body<DSPARK_QT_Q4_0>(w2, w2_b, base_logits, (threadgroup const float*)sm, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            case DSPARK_QT_Q8_0: dspark_markov_vocab_s1_body<DSPARK_QT_Q8_0>(w2, w2_b, base_logits, (threadgroup const float*)sm, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            case DSPARK_QT_BF16: dspark_markov_vocab_s1_body<DSPARK_QT_BF16>(w2, w2_b, base_logits, (threadgroup const float*)sm, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            default: break;
        }
    } else {
        switch (FC_QUANT_TYPE) {
            case DSPARK_QT_F32:  dspark_markov_vocab_s1_body<DSPARK_QT_F32>(w2, w2_b, base_logits, m_buf, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            case DSPARK_QT_F16:  dspark_markov_vocab_s1_body<DSPARK_QT_F16>(w2, w2_b, base_logits, m_buf, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            case DSPARK_QT_Q4_0: dspark_markov_vocab_s1_body<DSPARK_QT_Q4_0>(w2, w2_b, base_logits, m_buf, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            case DSPARK_QT_Q8_0: dspark_markov_vocab_s1_body<DSPARK_QT_Q8_0>(w2, w2_b, base_logits, m_buf, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            case DSPARK_QT_BF16: dspark_markov_vocab_s1_body<DSPARK_QT_BF16>(w2, w2_b, base_logits, m_buf, part_out, debug_logits, p, tg, tid, sgid, lane, vals); break;
            default: break;
        }
    }
}

kernel void dspark_markov_vocab_s2(
    device const uint* part_in [[buffer(0)]],
    device uint* draft_toks [[buffer(1)]],
    device float* draft_conf [[buffer(2)]],
    device uint* prev_tok [[buffer(3)]],
    constant DSparkMarkovParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float bvs[256];
    threadgroup uint bis[256];
    threadgroup float sg_sums[8];

    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_tg; i += 256u) {
        float m_i = as_type<float>(part_in[size_t(i) * 3u + 0u]);
        uint id_i = part_in[size_t(i) * 3u + 1u];
        if (dspark_better(m_i, id_i, bv, bi)) {
            bv = m_i;
            bi = id_i;
        }
    }
    bvs[tid] = bv;
    bis[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float v = bvs[tid + s];
            uint id = bis[tid + s];
            if (dspark_better(v, id, bvs[tid], bis[tid])) {
                bvs[tid] = v;
                bis[tid] = id;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float gm = bvs[0];
    float z_acc = 0.0f;
    for (uint i = tid; i < p.n_tg; i += 256u) {
        float m_i = as_type<float>(part_in[size_t(i) * 3u + 0u]);
        float z_i = as_type<float>(part_in[size_t(i) * 3u + 2u]);
        z_acc = fma(z_i, exp(m_i - gm), z_acc);
    }
    float total_z = dspark_tg_sum_256(z_acc, sgid, lane, sg_sums);

    if (tid == 0u) {
        uint winner = (bis[0] == 0xFFFFFFFFu) ? 0u : bis[0];
        draft_toks[p.j_step] = winner;
        draft_conf[p.j_step] = (total_z > 0.0f) ? (1.0f / total_z) : 0.0f;
        prev_tok[0] = winner;
    }
}
