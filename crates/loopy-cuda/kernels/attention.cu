#include "common.cuh"

// ---------------------------------------------------------------------------
// Exact NEOX proportional RoPE matching crates/loopy-core/src/ops.rs
// ---------------------------------------------------------------------------

__device__ __forceinline__ void apply_neox_rope_head(
    float* __restrict__ qh_in_out,
    uint32_t pos,
    uint32_t rope_dim,
    float rope_theta,
    const float* __restrict__ rope_freqs,
    uint32_t lane,
    uint32_t stride
) {
    const uint32_t half = rope_dim >> 1;
    const float pos_f = static_cast<float>(pos);
    const float rope_dim_f = static_cast<float>(rope_dim);
    for (uint32_t i = lane; i < half; i += stride) {
        const float inv_freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / rope_dim_f);
        float freq = inv_freq;
        if (rope_freqs != nullptr) {
            float rf = __ldg(&rope_freqs[i]);
            freq = (isfinite(rf) && rf > 0.0f && rf < 1.0e10f) ? (inv_freq / rf) : 0.0f;
        }
        if (freq == 0.0f) continue;
        float s, c;
        sincosf(pos_f * freq, &s, &c);
        const float x0 = qh_in_out[i];
        const float x1 = qh_in_out[i + half];
        qh_in_out[i]        = x0 * c - x1 * s;
        qh_in_out[i + half] = x0 * s + x1 * c;
    }
}

// ---------------------------------------------------------------------------
// Fused Q/K-norm + proportional NEOX RoPE + weightless V-norm + KV write
// Handles single-token indirect (`state->cur_pos`), multi-token contiguous, and batched!
// Each block handles ONE head of ONE token:
//   blockIdx.x = head index `0 .. n_heads + n_kv` (Wait: `0..n_heads` = Q, `n_heads..n_heads+n_kv` = K + V)
//   blockIdx.y = token/slot index `0 .. n_tok - 1`
// ---------------------------------------------------------------------------

__global__ void fused_qknorm_rope_vnorm_kvwrite_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_freqs,
    __half* __restrict__ kv_k,
    __half* __restrict__ kv_v,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    int k_eq_v,
    int skip_kv_write,
    uint32_t swa_cap,           // >0 for SWA ring modulo, 0 for Full linear
    uint32_t kv_layer_cap,      // Full capacity per slot (used in batched mode)
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,  // nullptr unless batched mode
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets
) {
    __shared__ float smem_head[512];
    __shared__ float smem_warp[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t h_all = blockIdx.x;
    const uint32_t pos = (batch_pos != nullptr)
        ? batch_pos[tok]
        : (indirect_pos == 2
            ? (state->cur_pos + imm_start_pos + tok)
            : (indirect_pos ? (state->cur_pos + tok) : (imm_start_pos + tok)));

    if (h_all < n_heads) {
        // Q head: optional q_norm + RoPE in-place.
        float* qh = q + (static_cast<size_t>(tok) * n_heads + h_all) * hd;
        float sq = 0.0f;
        for (uint32_t i = tid; i < hd; i += blockDim.x) {
            float x = qh[i];
            smem_head[i] = x;
            sq = fmaf(x, x, sq);
        }
        if (q_norm != nullptr) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(hd)) + eps);
            for (uint32_t i = tid; i < hd; i += blockDim.x) {
                smem_head[i] = smem_head[i] * inv * __ldg(&q_norm[i]);
            }
        }
        __syncthreads();
        apply_neox_rope_head(smem_head, pos, rope_dim, rope_theta, rope_freqs, tid, blockDim.x);
        __syncthreads();
        for (uint32_t i = tid; i < hd; i += blockDim.x) {
            qh[i] = smem_head[i];
        }
    } else if (!skip_kv_write) {
        const uint32_t kvh = h_all - n_heads;
        if (kvh >= n_kv) return;

        const uint32_t kv_slot = (swa_cap > 0) ? (pos % swa_cap) : pos;
        const size_t kv_k_base = (batch_k_offsets != nullptr)
            ? static_cast<size_t>(batch_k_offsets[tok])
            : 0;
        const size_t kv_v_base = (batch_v_offsets != nullptr)
            ? static_cast<size_t>(batch_v_offsets[tok])
            : 0;
        const size_t k_dst_off = kv_k_base + (static_cast<size_t>(kv_slot) * n_kv + kvh) * hd;
        const size_t v_dst_off = kv_v_base + (static_cast<size_t>(kv_slot) * n_kv + kvh) * vd;

        float* kh = k + (static_cast<size_t>(tok) * n_kv + kvh) * hd;

        // 1. V FIRST if k_eq_v == 1 (must read raw K BEFORE K-norm/RoPE!), otherwise read v projection.
        const float* v_src = (k_eq_v || v == nullptr) ? kh : (v + (static_cast<size_t>(tok) * n_kv + kvh) * vd);
        float sq_v = 0.0f;
        for (uint32_t i = tid; i < vd; i += blockDim.x) {
            float xv = v_src[i];
            smem_head[i] = xv;
            sq_v = fmaf(xv, xv, sq_v);
        }
        sq_v = block_reduce_sum(sq_v, smem_warp);
        const float inv_v = rsqrtf((sq_v / static_cast<float>(vd)) + eps);
        for (uint32_t i = tid; i < vd; i += blockDim.x) {
            kv_v[v_dst_off + i] = __float2half_rn(smem_head[i] * inv_v);
        }
        __syncthreads();

        // 2. K-norm + RoPE -> write kv_k (we don't even overwrite k buffer unless needed).
        float sq_k = 0.0f;
        for (uint32_t i = tid; i < hd; i += blockDim.x) {
            float xk = kh[i];
            smem_head[i] = xk;
            sq_k = fmaf(xk, xk, sq_k);
        }
        if (k_norm != nullptr) {
            sq_k = block_reduce_sum(sq_k, smem_warp);
            const float inv_k = rsqrtf((sq_k / static_cast<float>(hd)) + eps);
            for (uint32_t i = tid; i < hd; i += blockDim.x) {
                smem_head[i] = smem_head[i] * inv_k * __ldg(&k_norm[i]);
            }
        }
        __syncthreads();
        apply_neox_rope_head(smem_head, pos, rope_dim, rope_theta, rope_freqs, tid, blockDim.x);
        __syncthreads();
        for (uint32_t i = tid; i < hd; i += blockDim.x) {
            kv_k[k_dst_off + i] = __float2half_rn(smem_head[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Split-K Flash-Decoding (Single-Token Direct/Indirect + MTP Assistant + Batched)
// Each CTA handles (head h, split s) -> partial_o / partial_ml!
// Each CTA uses 1 warp (32 threads) or `4` warps (`128` threads):
// With 4 warps = 128 threads, warp w processes timesteps `t_start + w, t_start + w + 4, ...`.
// ---------------------------------------------------------------------------

__global__ void flash_decoding_gemma4_splitk_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,              // 0.0f if disabled
    uint32_t swa_window,        // 0 for Full
    uint32_t swa_cap,           // 0 for Full linear indexing
    uint32_t n_splits,
    uint32_t imm_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    uint32_t kv_len_clamp,      // 0 unless assistant reading main KV (`kv_end = min(kv_len_clamp-1, pos)`)
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets,
    float* __restrict__ partial_o,   // [n_tok, n_heads, n_splits, vd]
    float* __restrict__ partial_ml,  // [n_tok, n_heads, n_splits, 2]
    float* __restrict__ direct_out,  // non-null iff n_splits == 1 -> writes normalized out directly
    const float* __restrict__ gate = nullptr // optional QSA sigmoid gate [n_tok, n_heads, vd]
) {
    LOOPY_PDL_ENTRY();
    const uint32_t b_idx = blockIdx.z;
    const uint32_t h = blockIdx.x;
    const uint32_t split = blockIdx.y;
    if (h >= n_heads || split >= n_splits) return;

    const uint32_t group_size = n_heads / n_kv;
    const uint32_t kvh = h / group_size;

    const uint32_t pos = (batch_pos != nullptr)
        ? loopy_ld_act(&batch_pos[b_idx])
        : (indirect_pos == 2
            ? (loopy_ld_act(&state->cur_pos) + imm_pos)
            : (indirect_pos ? (loopy_ld_act(&state->cur_pos) + b_idx) : (imm_pos + b_idx)));
    const uint32_t eff_clamp = (indirect_pos == 2) ? loopy_ld_act(&state->out_tok) : kv_len_clamp;
    const uint32_t t_end = (eff_clamp > 0) ? min(eff_clamp - 1, pos) : pos;
    const uint32_t t_start = (swa_window > 0 && (pos + 1) > swa_window)
        ? ((pos + 1) - swa_window)
        : 0;

    const size_t ml_idx = ((static_cast<size_t>(b_idx) * n_heads + h) * n_splits + split) * 2;
    const size_t po_off = ((static_cast<size_t>(b_idx) * n_heads + h) * n_splits + split) * vd;
    const size_t out_off = (static_cast<size_t>(b_idx) * n_heads + h) * vd;

    if (t_end < t_start) {
        if (direct_out != nullptr) {
            for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
                direct_out[out_off + d] = 0.0f;
            }
        } else {
            if (threadIdx.x == 0) {
                partial_ml[ml_idx] = -INFINITY;
                partial_ml[ml_idx + 1] = 0.0f;
            }
            for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
                partial_o[po_off + d] = 0.0f;
            }
        }
        return;
    }

    const uint32_t total_steps = t_end - t_start + 1;
    const uint32_t chunk = (total_steps + n_splits - 1) / n_splits;
    const uint32_t s_lo = t_start + split * chunk;
    const uint32_t s_hi = min(t_end + 1, s_lo + chunk);

    if (s_lo >= s_hi) {
        if (direct_out != nullptr) {
            for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
                direct_out[out_off + d] = 0.0f;
            }
        } else {
            if (threadIdx.x == 0) {
                partial_ml[ml_idx] = -INFINITY;
                partial_ml[ml_idx + 1] = 0.0f;
            }
            for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
                partial_o[po_off + d] = 0.0f;
            }
        }
        return;
    }

    __shared__ float smem_q[512];
    __shared__ float smem_warp_m[8];
    __shared__ float smem_warp_l[8];
    __shared__ float smem_warp_o[8 * 512];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t n_warps = blockDim.x >> 5;
    const float* qh = q + (static_cast<size_t>(b_idx) * n_heads + h) * hd;

    const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[b_idx])) : 0;
    const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[b_idx])) : 0;

    float m_w = -INFINITY;
    float l_w = 0.0f;

    const bool use_vec8 = (hd <= 512) && (vd <= 512)
        && ((hd & 7u) == 0u) && ((vd & 7u) == 0u)
        && ((k_base & 7u) == 0u) && ((v_base & 7u) == 0u);
    const bool same_kv = (kv_k == kv_v) && (k_base == v_base) && (hd == vd);

    if (use_vec8) {
        const uint32_t hd8 = hd >> 3;
        const uint32_t vd8 = vd >> 3;
        float q_reg[16];
        float o_reg[16];
        const float4* qh4 = reinterpret_cast<const float4*>(qh);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
            if (j8 < hd8) {
                const float4 q0 = loopy_ld_act(&qh4[j8 * 2]);
                const float4 q1 = loopy_ld_act(&qh4[j8 * 2 + 1]);
                q_reg[it * 8 + 0] = q0.x; q_reg[it * 8 + 1] = q0.y;
                q_reg[it * 8 + 2] = q0.z; q_reg[it * 8 + 3] = q0.w;
                q_reg[it * 8 + 4] = q1.x; q_reg[it * 8 + 5] = q1.y;
                q_reg[it * 8 + 6] = q1.z; q_reg[it * 8 + 7] = q1.w;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_reg[it * 8 + e] = 0.0f;
            }
        }

        uint32_t slot = (swa_cap > 0) ? ((s_lo + warp) % swa_cap) : (s_lo + warp);
        for (uint32_t t = s_lo + warp; t < s_hi; t += n_warps) {
            const uint4* kh4 = reinterpret_cast<const uint4*>(
                kv_k + k_base + (static_cast<size_t>(slot) * n_kv + kvh) * hd
            );

            uint4 kv_reg[2];
            float dot = 0.0f;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                if (j8 < hd8) {
                    const uint4 kv = loopy_ld_act(&kh4[j8]);
                    kv_reg[it] = kv;
                    const __half2* h2 = reinterpret_cast<const __half2*>(&kv);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 kf = __half22float2(h2[u]);
                        dot = fmaf(q_reg[it * 8 + u * 2],     kf.x, dot);
                        dot = fmaf(q_reg[it * 8 + u * 2 + 1], kf.y, dot);
                    }
                }
            }
            dot = warp_reduce_sum(dot);
            float s = dot * attn_scale;
            if (softcap > 0.0f) {
                s = softcap * tanhf(s / softcap);
            }

            const float m_new = fmaxf(m_w, s);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p = expf(s - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            if (same_kv) {
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                    if (j8 < vd8) {
                        const __half2* h2 = reinterpret_cast<const __half2*>(&kv_reg[it]);
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float2 vf = __half22float2(h2[u]);
                            o_reg[it * 8 + u * 2]     = fmaf(p, vf.x, o_reg[it * 8 + u * 2] * alpha);
                            o_reg[it * 8 + u * 2 + 1] = fmaf(p, vf.y, o_reg[it * 8 + u * 2 + 1] * alpha);
                        }
                    }
                }
            } else {
                const uint4* vh4 = reinterpret_cast<const uint4*>(
                    kv_v + v_base + (static_cast<size_t>(slot) * n_kv + kvh) * vd
                );
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                    if (j8 < vd8) {
                        const uint4 vv = loopy_ld_act(&vh4[j8]);
                        const __half2* h2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float2 vf = __half22float2(h2[u]);
                            o_reg[it * 8 + u * 2]     = fmaf(p, vf.x, o_reg[it * 8 + u * 2] * alpha);
                            o_reg[it * 8 + u * 2 + 1] = fmaf(p, vf.y, o_reg[it * 8 + u * 2 + 1] * alpha);
                        }
                    }
                }
            }

            slot += n_warps;
            if (swa_cap > 0) {
                while (slot >= swa_cap) slot -= swa_cap;
            }
        }

        float* wo = smem_warp_o + warp * 512;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
            if (j8 < vd8) {
                const uint32_t base = j8 * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    wo[base + e] = o_reg[it * 8 + e];
                }
            }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
            smem_q[i] = loopy_ld_act(&qh[i]);
        }
        for (uint32_t d = lane; d < vd; d += 32) {
            smem_warp_o[warp * 512 + d] = 0.0f;
        }
        __syncthreads();

        for (uint32_t t = s_lo + warp; t < s_hi; t += n_warps) {
            const uint32_t slot = (swa_cap > 0) ? (t % swa_cap) : t;
            const __half* kh = kv_k + k_base + (static_cast<size_t>(slot) * n_kv + kvh) * hd;
            const __half* vh = kv_v + v_base + (static_cast<size_t>(slot) * n_kv + kvh) * vd;

            float dot = 0.0f;
            for (uint32_t j = lane; j < hd; j += 32) {
                dot = fmaf(smem_q[j], __half2float(loopy_ld_act(&kh[j])), dot);
            }
            dot = warp_reduce_sum(dot);
            float s = dot * attn_scale;
            if (softcap > 0.0f) {
                s = softcap * tanhf(s / softcap);
            }

            const float m_new = fmaxf(m_w, s);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p = expf(s - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            float* wo = smem_warp_o + warp * 512;
            for (uint32_t j = lane; j < vd; j += 32) {
                wo[j] = fmaf(p, __half2float(loopy_ld_act(&vh[j])), wo[j] * alpha);
            }
        }
    }

    if (lane == 0) {
        smem_warp_m[warp] = m_w;
        smem_warp_l[warp] = l_w;
    }
    __syncthreads();

    // Combine across warps in this CTA into direct_out (n_splits==1) or partial_o / partial_ml.
    float m_cta = -INFINITY;
    for (uint32_t w = 0; w < n_warps; ++w) {
        m_cta = fmaxf(m_cta, smem_warp_m[w]);
    }
    float l_cta = 0.0f;
    float weights[8];
    for (uint32_t w = 0; w < n_warps; ++w) {
        float lw = smem_warp_l[w];
        float scale_w = (lw > 0.0f) ? expf(smem_warp_m[w] - m_cta) : 0.0f;
        weights[w] = scale_w;
        l_cta += lw * scale_w;
    }

    if (direct_out != nullptr) {
        const float inv_l = (l_cta > 0.0f) ? (1.0f / l_cta) : 0.0f;
        float* dst = direct_out + out_off;
        for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t w = 0; w < n_warps; ++w) {
                acc = fmaf(weights[w], smem_warp_o[w * 512 + d], acc);
            }
            float val = acc * inv_l;
            if (gate != nullptr) {
                val *= 1.0f / (1.0f + expf(-loopy_ld_act(&gate[out_off + d])));
            }
            dst[d] = val;
        }
    } else {
        if (threadIdx.x == 0) {
            partial_ml[ml_idx] = m_cta;
            partial_ml[ml_idx + 1] = l_cta;
        }
        for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t w = 0; w < n_warps; ++w) {
                acc = fmaf(weights[w], smem_warp_o[w * 512 + d], acc);
            }
            partial_o[po_off + d] = acc;
        }
    }
}

__global__ void flash_decoding_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    uint32_t n_heads,
    uint32_t vd,
    uint32_t n_splits,
    float* __restrict__ out,
    const float* __restrict__ gate = nullptr
) {
    LOOPY_PDL_ENTRY();
    const uint32_t b_idx = blockIdx.y;
    const uint32_t h = blockIdx.x;
    if (h >= n_heads) return;

    __shared__ float smem_scale[LOOPY_MAX_ATTN_SPLITS];
    __shared__ float smem_inv_l;

    const size_t ml_base = (static_cast<size_t>(b_idx) * n_heads + h) * n_splits * 2;
    if (threadIdx.x == 0) {
        float m_max = -INFINITY;
        for (uint32_t s = 0; s < n_splits; ++s) {
            if (loopy_ld_act(&partial_ml[ml_base + s * 2 + 1]) > 0.0f) {
                m_max = fmaxf(m_max, loopy_ld_act(&partial_ml[ml_base + s * 2]));
            }
        }
        float l_tot = 0.0f;
        for (uint32_t s = 0; s < n_splits; ++s) {
            float ls = loopy_ld_act(&partial_ml[ml_base + s * 2 + 1]);
            if (ls > 0.0f) {
                float w = expf(loopy_ld_act(&partial_ml[ml_base + s * 2]) - m_max);
                smem_scale[s] = w;
                l_tot += ls * w;
            } else {
                smem_scale[s] = 0.0f;
            }
        }
        smem_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    const float inv_l = smem_inv_l;
    const size_t po_base = (static_cast<size_t>(b_idx) * n_heads + h) * n_splits * vd;
    const size_t out_off = (static_cast<size_t>(b_idx) * n_heads + h) * vd;
    float* dst = out + out_off;

    for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_splits; ++s) {
            float sc = smem_scale[s];
            if (sc > 0.0f) {
                acc = fmaf(sc, loopy_ld_act(&partial_o[po_base + static_cast<size_t>(s) * vd + d]), acc);
            }
        }
        float val = acc * inv_l;
        if (gate != nullptr) {
            val *= 1.0f / (1.0f + expf(-loopy_ld_act(&gate[out_off + d])));
        }
        dst[d] = val;
    }
}

// ---------------------------------------------------------------------------
// Multi-token Causal / SWA FlashAttention (MTP verify & prefill chunk)
// 1) Small n_tok (< 8, e.g. MTP verify): 1 CTA per (q_tok, head), 4 warps
//    splitting KV history with vectorized uint4 loads + register Q/O.
// 2) Prefill (n_tok >= 8): Tiled multi-query FlashAttention (`BQ=4` or `BQ=8`
//    queries per CTA sharing SMEM K/V tiles of `BKV=8` loaded via uint4).
// ---------------------------------------------------------------------------

__global__ void flash_attention_prefill_gemma4_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    uint32_t n_tok,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint64_t k_slot_offset,
    uint64_t v_slot_offset,
    float* __restrict__ out
) {
    const uint32_t qi = blockIdx.y;
    const uint32_t h = blockIdx.x;
    if (qi >= n_tok || h >= n_heads) return;

    const uint32_t start_pos = indirect_pos ? state->cur_pos : imm_start_pos;
    const uint32_t pos = start_pos + qi;
    const uint32_t t_end = pos;
    const uint32_t t_start = (swa_window > 0 && (pos + 1) > swa_window)
        ? ((pos + 1) - swa_window)
        : 0;
    const uint32_t kvh = h / (n_heads / n_kv);

    __shared__ float smem_q[512];
    __shared__ float smem_warp_m[8];
    __shared__ float smem_warp_l[8];
    __shared__ float smem_warp_o[4 * 512];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t n_warps = blockDim.x >> 5;
    const float* qh = q + (static_cast<size_t>(qi) * n_heads + h) * hd;

    float m_w = -INFINITY;
    float l_w = 0.0f;

    const bool use_vec8 = (hd <= 512) && (vd <= 512)
        && ((hd & 7u) == 0u) && ((vd & 7u) == 0u)
        && ((k_slot_offset & 7u) == 0u) && ((v_slot_offset & 7u) == 0u);
    const bool same_kv = (kv_k == kv_v) && (k_slot_offset == v_slot_offset) && (hd == vd);

    if (use_vec8) {
        const uint32_t hd8 = hd >> 3;
        const uint32_t vd8 = vd >> 3;
        float q_reg[16];
        float o_reg[16];
        const float4* qh4 = reinterpret_cast<const float4*>(qh);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
            if (j8 < hd8) {
                const float4 q0 = loopy_ld_act(&qh4[j8 * 2]);
                const float4 q1 = loopy_ld_act(&qh4[j8 * 2 + 1]);
                q_reg[it * 8 + 0] = q0.x; q_reg[it * 8 + 1] = q0.y;
                q_reg[it * 8 + 2] = q0.z; q_reg[it * 8 + 3] = q0.w;
                q_reg[it * 8 + 4] = q1.x; q_reg[it * 8 + 5] = q1.y;
                q_reg[it * 8 + 6] = q1.z; q_reg[it * 8 + 7] = q1.w;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_reg[it * 8 + e] = 0.0f;
            }
        }

        uint32_t slot = (swa_cap > 0) ? ((t_start + warp) % swa_cap) : (t_start + warp);
        for (uint32_t t = t_start + warp; t <= t_end; t += n_warps) {
            const uint4* kh4 = reinterpret_cast<const uint4*>(
                kv_k + k_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * hd
            );

            uint4 kv_reg[2];
            float dot = 0.0f;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                if (j8 < hd8) {
                    const uint4 kv = loopy_ld_act(&kh4[j8]);
                    kv_reg[it] = kv;
                    const __half2* h2 = reinterpret_cast<const __half2*>(&kv);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 kf = __half22float2(h2[u]);
                        dot = fmaf(q_reg[it * 8 + u * 2],     kf.x, dot);
                        dot = fmaf(q_reg[it * 8 + u * 2 + 1], kf.y, dot);
                    }
                }
            }
            dot = warp_reduce_sum(dot);
            float s = dot * attn_scale;
            if (softcap > 0.0f) {
                s = softcap * tanhf(s / softcap);
            }
            const float m_new = fmaxf(m_w, s);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p = expf(s - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            if (same_kv) {
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                    if (j8 < vd8) {
                        const __half2* h2 = reinterpret_cast<const __half2*>(&kv_reg[it]);
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float2 vf = __half22float2(h2[u]);
                            o_reg[it * 8 + u * 2]     = fmaf(p, vf.x, o_reg[it * 8 + u * 2] * alpha);
                            o_reg[it * 8 + u * 2 + 1] = fmaf(p, vf.y, o_reg[it * 8 + u * 2 + 1] * alpha);
                        }
                    }
                }
            } else {
                const uint4* vh4 = reinterpret_cast<const uint4*>(
                    kv_v + v_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * vd
                );
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                    if (j8 < vd8) {
                        const uint4 vv = loopy_ld_act(&vh4[j8]);
                        const __half2* h2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float2 vf = __half22float2(h2[u]);
                            o_reg[it * 8 + u * 2]     = fmaf(p, vf.x, o_reg[it * 8 + u * 2] * alpha);
                            o_reg[it * 8 + u * 2 + 1] = fmaf(p, vf.y, o_reg[it * 8 + u * 2 + 1] * alpha);
                        }
                    }
                }
            }

            slot += n_warps;
            if (swa_cap > 0) {
                while (slot >= swa_cap) slot -= swa_cap;
            }
        }

        float* wo = smem_warp_o + warp * 512;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
            if (j8 < vd8) {
                const uint32_t base = j8 * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    wo[base + e] = o_reg[it * 8 + e];
                }
            }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
            smem_q[i] = loopy_ld_act(&qh[i]);
        }
        for (uint32_t d = lane; d < vd; d += 32) {
            smem_warp_o[warp * 512 + d] = 0.0f;
        }
        __syncthreads();

        for (uint32_t t = t_start + warp; t <= t_end; t += n_warps) {
            const uint32_t slot = (swa_cap > 0) ? (t % swa_cap) : t;
            const __half* kh = kv_k + k_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * hd;
            const __half* vh = kv_v + v_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * vd;

            float dot = 0.0f;
            for (uint32_t j = lane; j < hd; j += 32) {
                dot = fmaf(smem_q[j], __half2float(loopy_ld_act(&kh[j])), dot);
            }
            dot = warp_reduce_sum(dot);
            float s = dot * attn_scale;
            if (softcap > 0.0f) {
                s = softcap * tanhf(s / softcap);
            }
            const float m_new = fmaxf(m_w, s);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            const float p = expf(s - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            float* wo = smem_warp_o + warp * 512;
            for (uint32_t j = lane; j < vd; j += 32) {
                wo[j] = fmaf(p, __half2float(loopy_ld_act(&vh[j])), wo[j] * alpha);
            }
        }
    }

    if (lane == 0) {
        smem_warp_m[warp] = m_w;
        smem_warp_l[warp] = l_w;
    }
    __syncthreads();

    float m_cta = -INFINITY;
    for (uint32_t w = 0; w < n_warps; ++w) {
        m_cta = fmaxf(m_cta, smem_warp_m[w]);
    }
    float l_cta = 0.0f;
    float weights[4];
    for (uint32_t w = 0; w < n_warps; ++w) {
        float lw = smem_warp_l[w];
        float scale_w = (lw > 0.0f) ? expf(smem_warp_m[w] - m_cta) : 0.0f;
        weights[w] = scale_w;
        l_cta += lw * scale_w;
    }
    const float inv_l = (l_cta > 0.0f) ? (1.0f / l_cta) : 0.0f;
    float* dst = out + (static_cast<size_t>(qi) * n_heads + h) * vd;
    for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t w = 0; w < n_warps; ++w) {
            acc = fmaf(weights[w], smem_warp_o[w * 512 + d], acc);
        }
        dst[d] = acc * inv_l;
    }
}

template <int BQ, int BKV>
__global__ void flash_attention_prefill_tiled_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    uint32_t n_tok,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint64_t k_slot_offset,
    uint64_t v_slot_offset,
    float* __restrict__ out
) {
    const uint32_t h = blockIdx.x;
    const uint32_t qi_base = blockIdx.y * BQ;
    if (h >= n_heads || qi_base >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t qi = qi_base + warp;
    const bool valid_q = (qi < n_tok);

    const uint32_t start_pos = indirect_pos ? state->cur_pos : imm_start_pos;
    const uint32_t qi_last = min(qi_base + static_cast<uint32_t>(BQ) - 1u, n_tok - 1u);
    const uint32_t pos_first = start_pos + qi_base;
    const uint32_t t_end_cta = start_pos + qi_last;
    const uint32_t t_start_cta = (swa_window > 0 && (pos_first + 1u) > swa_window)
        ? ((pos_first + 1u) - swa_window)
        : 0u;

    const uint32_t pos_w = start_pos + qi;
    const uint32_t t_end_w = pos_w;
    const uint32_t t_start_w = (swa_window > 0 && (pos_w + 1u) > swa_window)
        ? ((pos_w + 1u) - swa_window)
        : 0u;

    const uint32_t kvh = h / (n_heads / n_kv);
    const uint32_t hd8 = hd >> 3;
    const uint32_t vd8 = vd >> 3;
    const bool same_kv = (kv_k == kv_v) && (k_slot_offset == v_slot_offset) && (hd == vd);

    // 16 KB SMEM: BKV x 512 halfs for K and BKV x 512 halfs for V, stored as uint4 (zero bank conflicts).
    __shared__ uint4 smem_k[BKV][64];
    __shared__ uint4 smem_v[BKV][64];

    float q_reg[16];
    float o_reg[16];
    if (valid_q) {
        const float4* qh4 = reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(qi) * n_heads + h) * hd
        );
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
            if (j8 < hd8) {
                const float4 q0 = loopy_ld_act(&qh4[j8 * 2]);
                const float4 q1 = loopy_ld_act(&qh4[j8 * 2 + 1]);
                q_reg[it * 8 + 0] = q0.x; q_reg[it * 8 + 1] = q0.y;
                q_reg[it * 8 + 2] = q0.z; q_reg[it * 8 + 3] = q0.w;
                q_reg[it * 8 + 4] = q1.x; q_reg[it * 8 + 5] = q1.y;
                q_reg[it * 8 + 6] = q1.z; q_reg[it * 8 + 7] = q1.w;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_reg[it * 8 + e] = 0.0f;
            }
        }
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (uint32_t t_tile = t_start_cta; t_tile <= t_end_cta; t_tile += BKV) {
        const uint32_t tile_len = min(static_cast<uint32_t>(BKV), t_end_cta - t_tile + 1u);

        // Cooperatively load K and V tiles into SMEM using 16-byte coalesced uint4 loads.
        for (uint32_t ti = warp; ti < tile_len; ti += BQ) {
            const uint32_t t = t_tile + ti;
            const uint32_t slot = (swa_cap > 0) ? (t % swa_cap) : t;
            const uint4* kh4 = reinterpret_cast<const uint4*>(
                kv_k + k_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * hd
            );
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                if (j8 < hd8) smem_k[ti][j8] = loopy_ld_act(&kh4[j8]);
            }
            if (!same_kv) {
                const uint4* vh4 = reinterpret_cast<const uint4*>(
                    kv_v + v_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * vd
                );
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                    if (j8 < vd8) smem_v[ti][j8] = loopy_ld_act(&vh4[j8]);
                }
            }
        }
        __syncthreads();

        if (valid_q) {
            const bool full_in_window = (t_tile >= t_start_w) && (t_tile + tile_len - 1u <= t_end_w);
            if (full_in_window) {
                for (uint32_t ti = 0; ti < tile_len; ++ti) {
                    float dot = 0.0f;
#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                        if (j8 < hd8) {
                            const uint4 kv = smem_k[ti][j8];
                            const __half2* h2 = reinterpret_cast<const __half2*>(&kv);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float2 kf = __half22float2(h2[u]);
                                dot = fmaf(q_reg[it * 8 + u * 2],     kf.x, dot);
                                dot = fmaf(q_reg[it * 8 + u * 2 + 1], kf.y, dot);
                            }
                        }
                    }
                    dot = warp_reduce_sum(dot);
                    float s = dot * attn_scale;
                    if (softcap > 0.0f) {
                        s = softcap * tanhf(s / softcap);
                    }
                    const float m_new = fmaxf(m_w, s);
                    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
                    const float p = expf(s - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                        if (j8 < vd8) {
                            const uint4 vv = same_kv ? smem_k[ti][j8] : smem_v[ti][j8];
                            const __half2* h2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float2 vf = __half22float2(h2[u]);
                                o_reg[it * 8 + u * 2]     = fmaf(p, vf.x, o_reg[it * 8 + u * 2] * alpha);
                                o_reg[it * 8 + u * 2 + 1] = fmaf(p, vf.y, o_reg[it * 8 + u * 2 + 1] * alpha);
                            }
                        }
                    }
                }
            } else {
                for (uint32_t ti = 0; ti < tile_len; ++ti) {
                    const uint32_t t = t_tile + ti;
                    if (t < t_start_w || t > t_end_w) continue;
                    float dot = 0.0f;
#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                        if (j8 < hd8) {
                            const uint4 kv = smem_k[ti][j8];
                            const __half2* h2 = reinterpret_cast<const __half2*>(&kv);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float2 kf = __half22float2(h2[u]);
                                dot = fmaf(q_reg[it * 8 + u * 2],     kf.x, dot);
                                dot = fmaf(q_reg[it * 8 + u * 2 + 1], kf.y, dot);
                            }
                        }
                    }
                    dot = warp_reduce_sum(dot);
                    float s = dot * attn_scale;
                    if (softcap > 0.0f) {
                        s = softcap * tanhf(s / softcap);
                    }
                    const float m_new = fmaxf(m_w, s);
                    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
                    const float p = expf(s - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                        if (j8 < vd8) {
                            const uint4 vv = same_kv ? smem_k[ti][j8] : smem_v[ti][j8];
                            const __half2* h2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float2 vf = __half22float2(h2[u]);
                                o_reg[it * 8 + u * 2]     = fmaf(p, vf.x, o_reg[it * 8 + u * 2] * alpha);
                                o_reg[it * 8 + u * 2 + 1] = fmaf(p, vf.y, o_reg[it * 8 + u * 2 + 1] * alpha);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        float4* dst4 = reinterpret_cast<float4*>(
            out + (static_cast<size_t>(qi) * n_heads + h) * vd
        );
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
            if (j8 < vd8) {
                dst4[j8 * 2] = make_float4(
                    o_reg[it * 8 + 0] * inv_l,
                    o_reg[it * 8 + 1] * inv_l,
                    o_reg[it * 8 + 2] * inv_l,
                    o_reg[it * 8 + 3] * inv_l
                );
                dst4[j8 * 2 + 1] = make_float4(
                    o_reg[it * 8 + 4] * inv_l,
                    o_reg[it * 8 + 5] * inv_l,
                    o_reg[it * 8 + 6] * inv_l,
                    o_reg[it * 8 + 7] * inv_l
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-Query Shared-KV Split-K FlashAttention for MTP / Suffix Verify (n_tok = 2..8)
// 1 CTA per (head h, split s) with 8 warps: all n_tok queries share SMEM K/V tiles
// loaded once via uint4 -> 7x less HBM traffic + 16x split-K across all 170 SMs!
// Uses static __device__ partial workspace (8 MB BSS) -> 100% CUDA-Graph-safe.
// ---------------------------------------------------------------------------

constexpr uint32_t kVerifySplitKMaxTok = 8;
constexpr uint32_t kVerifySplitKMaxHeads = 32;
constexpr uint32_t kVerifySplitKSplits = 16;
constexpr uint32_t kVerifySplitKMaxVd = 512;

__device__ float g_verify_splitk_o[kVerifySplitKMaxTok * kVerifySplitKMaxHeads * kVerifySplitKSplits * kVerifySplitKMaxVd];
__device__ float g_verify_splitk_ml[kVerifySplitKMaxTok * kVerifySplitKMaxHeads * kVerifySplitKSplits * 2];

__global__ void flash_attention_verify_splitk_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    uint32_t n_tok,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint64_t k_slot_offset,
    uint64_t v_slot_offset
) {
    const uint32_t h = blockIdx.x;
    const uint32_t split = blockIdx.y;
    if (h >= n_heads || split >= kVerifySplitKSplits) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qi = warp;
    const bool valid_q = (qi < n_tok);

    const uint32_t start_pos = indirect_pos ? state->cur_pos : imm_start_pos;
    const uint32_t pos_first = start_pos;
    const uint32_t pos_last = start_pos + n_tok - 1u;
    const uint32_t t_start_all = (swa_window > 0 && (pos_first + 1u) > swa_window)
        ? ((pos_first + 1u) - swa_window)
        : 0u;
    const uint32_t t_end_all = pos_last;

    const uint32_t total_steps = t_end_all - t_start_all + 1u;
    const uint32_t chunk = (total_steps + kVerifySplitKSplits - 1u) / kVerifySplitKSplits;
    const uint32_t s_lo = t_start_all + split * chunk;
    const uint32_t s_hi = min(t_end_all + 1u, s_lo + chunk);

    const size_t ml_idx = ((static_cast<size_t>(qi) * n_heads + h) * kVerifySplitKSplits + split) * 2u;
    const size_t po_off = ((static_cast<size_t>(qi) * n_heads + h) * kVerifySplitKSplits + split) * vd;

    if (s_lo >= s_hi) {
        if (valid_q) {
            if (lane == 0) {
                g_verify_splitk_ml[ml_idx] = -INFINITY;
                g_verify_splitk_ml[ml_idx + 1] = 0.0f;
            }
            for (uint32_t d = lane; d < vd; d += 32u) {
                g_verify_splitk_o[po_off + d] = 0.0f;
            }
        }
        return;
    }

    const uint32_t pos_w = start_pos + qi;
    const uint32_t t_end_w = pos_w;
    const uint32_t t_start_w = (swa_window > 0 && (pos_w + 1u) > swa_window)
        ? ((pos_w + 1u) - swa_window)
        : 0u;

    const uint32_t kvh = h / (n_heads / n_kv);
    const uint32_t hd8 = hd >> 3;
    const uint32_t vd8 = vd >> 3;
    const bool same_kv = (kv_k == kv_v) && (k_slot_offset == v_slot_offset) && (hd == vd);

    __shared__ uint4 smem_k[8][64];
    __shared__ uint4 smem_v[8][64];

    float q_reg[16];
    float o_reg[16];
    if (valid_q) {
        const float4* qh4 = reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(qi) * n_heads + h) * hd
        );
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
            if (j8 < hd8) {
                const float4 q0 = loopy_ld_act(&qh4[j8 * 2]);
                const float4 q1 = loopy_ld_act(&qh4[j8 * 2 + 1]);
                q_reg[it * 8 + 0] = q0.x; q_reg[it * 8 + 1] = q0.y;
                q_reg[it * 8 + 2] = q0.z; q_reg[it * 8 + 3] = q0.w;
                q_reg[it * 8 + 4] = q1.x; q_reg[it * 8 + 5] = q1.y;
                q_reg[it * 8 + 6] = q1.z; q_reg[it * 8 + 7] = q1.w;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_reg[it * 8 + e] = 0.0f;
            }
        }
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;

    uint32_t tile_slot = (swa_cap > 0) ? ((s_lo + warp) % swa_cap) : (s_lo + warp);
    for (uint32_t t_tile = s_lo; t_tile < s_hi; t_tile += 8u) {
        const uint32_t tile_len = min(8u, s_hi - t_tile);

        if (warp < tile_len) {
            const uint4* kh4 = reinterpret_cast<const uint4*>(
                kv_k + k_slot_offset + (static_cast<size_t>(tile_slot) * n_kv + kvh) * hd
            );
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                if (j8 < hd8) smem_k[warp][j8] = loopy_ld_act(&kh4[j8]);
            }
            if (!same_kv) {
                const uint4* vh4 = reinterpret_cast<const uint4*>(
                    kv_v + v_slot_offset + (static_cast<size_t>(tile_slot) * n_kv + kvh) * vd
                );
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                    if (j8 < vd8) smem_v[warp][j8] = loopy_ld_act(&vh4[j8]);
                }
            }
        }
        __syncthreads();

        if (valid_q) {
            const bool full_in_window = (t_tile >= t_start_w) && (t_tile + tile_len - 1u <= t_end_w);
            if (full_in_window) {
                for (uint32_t ti = 0; ti < tile_len; ++ti) {
                    float dot = 0.0f;
#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                        if (j8 < hd8) {
                            const uint4 kv = smem_k[ti][j8];
                            const __half2* h2 = reinterpret_cast<const __half2*>(&kv);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float2 kf = __half22float2(h2[u]);
                                dot = fmaf(q_reg[it * 8 + u * 2],     kf.x, dot);
                                dot = fmaf(q_reg[it * 8 + u * 2 + 1], kf.y, dot);
                            }
                        }
                    }
                    dot = warp_reduce_sum(dot);
                    float s = dot * attn_scale;
                    if (softcap > 0.0f) {
                        s = softcap * tanhf(s / softcap);
                    }
                    const float m_new = fmaxf(m_w, s);
                    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
                    const float p = expf(s - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                        if (j8 < vd8) {
                            const uint4 vv = same_kv ? smem_k[ti][j8] : smem_v[ti][j8];
                            const __half2* h2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float2 vf = __half22float2(h2[u]);
                                o_reg[it * 8 + u * 2]     = fmaf(p, vf.x, o_reg[it * 8 + u * 2] * alpha);
                                o_reg[it * 8 + u * 2 + 1] = fmaf(p, vf.y, o_reg[it * 8 + u * 2 + 1] * alpha);
                            }
                        }
                    }
                }
            } else {
                for (uint32_t ti = 0; ti < tile_len; ++ti) {
                    const uint32_t t = t_tile + ti;
                    if (t < t_start_w || t > t_end_w) continue;
                    float dot = 0.0f;
#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                        if (j8 < hd8) {
                            const uint4 kv = smem_k[ti][j8];
                            const __half2* h2 = reinterpret_cast<const __half2*>(&kv);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float2 kf = __half22float2(h2[u]);
                                dot = fmaf(q_reg[it * 8 + u * 2],     kf.x, dot);
                                dot = fmaf(q_reg[it * 8 + u * 2 + 1], kf.y, dot);
                            }
                        }
                    }
                    dot = warp_reduce_sum(dot);
                    float s = dot * attn_scale;
                    if (softcap > 0.0f) {
                        s = softcap * tanhf(s / softcap);
                    }
                    const float m_new = fmaxf(m_w, s);
                    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
                    const float p = expf(s - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

#pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
                        if (j8 < vd8) {
                            const uint4 vv = same_kv ? smem_k[ti][j8] : smem_v[ti][j8];
                            const __half2* h2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const float2 vf = __half22float2(h2[u]);
                                o_reg[it * 8 + u * 2]     = fmaf(p, vf.x, o_reg[it * 8 + u * 2] * alpha);
                                o_reg[it * 8 + u * 2 + 1] = fmaf(p, vf.y, o_reg[it * 8 + u * 2 + 1] * alpha);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        tile_slot += 8u;
        if (swa_cap > 0) {
            while (tile_slot >= swa_cap) tile_slot -= swa_cap;
        }
    }

    if (valid_q) {
        if (lane == 0) {
            g_verify_splitk_ml[ml_idx] = m_w;
            g_verify_splitk_ml[ml_idx + 1] = l_w;
        }
        float4* po4 = reinterpret_cast<float4*>(g_verify_splitk_o + po_off);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t j8 = lane + static_cast<uint32_t>(it) * 32u;
            if (j8 < vd8) {
                po4[j8 * 2] = make_float4(
                    o_reg[it * 8 + 0], o_reg[it * 8 + 1], o_reg[it * 8 + 2], o_reg[it * 8 + 3]
                );
                po4[j8 * 2 + 1] = make_float4(
                    o_reg[it * 8 + 4], o_reg[it * 8 + 5], o_reg[it * 8 + 6], o_reg[it * 8 + 7]
                );
            }
        }
    }
}

__global__ void flash_attention_verify_reduce_kernel(
    uint32_t n_heads,
    uint32_t vd,
    float* __restrict__ out
) {
    const uint32_t b_idx = blockIdx.y;
    const uint32_t h = blockIdx.x;
    if (h >= n_heads) return;

    __shared__ float smem_scale[kVerifySplitKSplits];
    __shared__ float smem_inv_l;

    const size_t ml_base = (static_cast<size_t>(b_idx) * n_heads + h) * kVerifySplitKSplits * 2u;
    if (threadIdx.x == 0) {
        float m_max = -INFINITY;
        for (uint32_t s = 0; s < kVerifySplitKSplits; ++s) {
            if (g_verify_splitk_ml[ml_base + s * 2u + 1u] > 0.0f) {
                m_max = fmaxf(m_max, g_verify_splitk_ml[ml_base + s * 2u]);
            }
        }
        float l_tot = 0.0f;
        for (uint32_t s = 0; s < kVerifySplitKSplits; ++s) {
            float ls = g_verify_splitk_ml[ml_base + s * 2u + 1u];
            if (ls > 0.0f) {
                float w = expf(g_verify_splitk_ml[ml_base + s * 2u] - m_max);
                smem_scale[s] = w;
                l_tot += ls * w;
            } else {
                smem_scale[s] = 0.0f;
            }
        }
        smem_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    const float inv_l = smem_inv_l;
    const size_t po_base = (static_cast<size_t>(b_idx) * n_heads + h) * kVerifySplitKSplits * vd;
    float* dst = out + (static_cast<size_t>(b_idx) * n_heads + h) * vd;

    for (uint32_t d = threadIdx.x; d < vd; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < kVerifySplitKSplits; ++s) {
            float sc = smem_scale[s];
            if (sc > 0.0f) {
                acc = fmaf(sc, g_verify_splitk_o[po_base + static_cast<size_t>(s) * vd + d], acc);
            }
        }
        dst[d] = acc * inv_l;
    }
}

// ---------------------------------------------------------------------------
// Blackwell Tensor Core FlashAttention-2 (`mma.sync.aligned.m16n8k16`)
// For prefill `n_tok >= 64` with `hd == vd` in {256, 512}:
// 1 CTA = 16 queries x 4 warps splitting head dim (`D_PER_WARP = hd / 4`).
// Both Q*K^T and P*V run on FP16->FP32 Tensor Cores with exact FP32 online softmax!
// ---------------------------------------------------------------------------

__device__ __forceinline__ void attn_mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

template <int HD>
__global__ void flash_attention_prefill_mma_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    uint32_t n_tok,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    uint32_t n_heads,
    uint32_t n_kv,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint64_t k_slot_offset,
    uint64_t v_slot_offset,
    float* __restrict__ out
) {
    constexpr int D_PER_WARP = HD / 4;
    constexpr int N_D_TILES = D_PER_WARP / 8;
    constexpr int K_STEPS = D_PER_WARP / 16;
    constexpr int KV_STRIDE = HD + 8;  // multiple of 8 halfs (16B aligned) + zero bank conflict stride
    constexpr int HD8 = HD / 8;
    constexpr int HD4 = HD / 4;

    const uint32_t h = blockIdx.x;
    const uint32_t qi_base = blockIdx.y * 16u;
    if (h >= n_heads || qi_base >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;   // 0..7
    const uint32_t tig = lane & 3u;   // 0..3

    const uint32_t start_pos = indirect_pos ? state->cur_pos : imm_start_pos;
    const uint32_t qi_last = min(qi_base + 15u, n_tok - 1u);
    const uint32_t pos_first = start_pos + qi_base;
    const uint32_t t_end_cta = start_pos + qi_last;
    const uint32_t t_start_cta = (swa_window > 0 && (pos_first + 1u) > swa_window)
        ? ((pos_first + 1u) - swa_window)
        : 0u;

    const uint32_t qi0 = qi_base + gid;
    const uint32_t qi1 = qi_base + gid + 8u;
    const uint32_t pos0 = start_pos + qi0;
    const uint32_t pos1 = start_pos + qi1;
    const uint32_t t_start_r0 = (swa_window > 0 && (pos0 + 1u) > swa_window) ? ((pos0 + 1u) - swa_window) : 0u;
    const uint32_t t_start_r1 = (swa_window > 0 && (pos1 + 1u) > swa_window) ? ((pos1 + 1u) - swa_window) : 0u;

    const uint32_t kvh = h / (n_heads / n_kv);
    const bool same_kv = (kv_k == kv_v) && (k_slot_offset == v_slot_offset);

    alignas(16) __shared__ __half smem_q[16][KV_STRIDE];
    alignas(16) __shared__ __half smem_kv[16][KV_STRIDE];
    __shared__ float smem_s[4][16][16];

    // 1. Load Q[qi_base..qi_base+15, 0..HD-1] as FP16 into smem_q once.
    for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(16 * HD4); idx += 128u) {
        const uint32_t r = idx / HD4;
        const uint32_t f4 = idx % HD4;
        const uint32_t gq = qi_base + r;
        if (gq < n_tok) {
            const float4* q4 = reinterpret_cast<const float4*>(
                q + (static_cast<size_t>(gq) * n_heads + h) * HD
            );
            const float4 v = loopy_ld_act(&q4[f4]);
            Half2U32 u0, u1;
            u0.h2 = __floats2half2_rn(v.x, v.y);
            u1.h2 = __floats2half2_rn(v.z, v.w);
            uint2* dst2 = reinterpret_cast<uint2*>(smem_q[r]);
            dst2[f4] = make_uint2(u0.u32, u1.u32);
        } else {
            uint2* dst2 = reinterpret_cast<uint2*>(smem_q[r]);
            dst2[f4] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float acc_o[N_D_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_D_TILES; ++nt) {
        acc_o[nt][0] = 0.0f;
        acc_o[nt][1] = 0.0f;
        acc_o[nt][2] = 0.0f;
        acc_o[nt][3] = 0.0f;
    }
    float m_r0 = -INFINITY;
    float l_r0 = 0.0f;
    float m_r1 = -INFINITY;
    float l_r1 = 0.0f;

    const uint32_t d_warp_base = warp * static_cast<uint32_t>(D_PER_WARP);

    for (uint32_t t_tile = t_start_cta; t_tile <= t_end_cta; t_tile += 16u) {
        const uint32_t tile_len = min(16u, t_end_cta - t_tile + 1u);

        // 2. Cooperatively load K[t_tile..t_tile+tile_len-1] into smem_kv via uint4.
        for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(16 * HD8); idx += 128u) {
            const uint32_t ti = idx / HD8;
            const uint32_t j8 = idx % HD8;
            uint4* dst4 = reinterpret_cast<uint4*>(smem_kv[ti]);
            if (ti < tile_len) {
                const uint32_t t = t_tile + ti;
                const uint32_t slot = (swa_cap > 0) ? (t % swa_cap) : t;
                const uint4* kh4 = reinterpret_cast<const uint4*>(
                    kv_k + k_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * HD
                );
                dst4[j8] = loopy_ld_act(&kh4[j8]);
            } else {
                dst4[j8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3. Tensor Core Q * K^T partial dot for this warp's D slice -> smem_s[warp][16][16].
        float s_part[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const uint32_t* q_r0_u32 = reinterpret_cast<const uint32_t*>(smem_q[gid]);
        const uint32_t* q_r1_u32 = reinterpret_cast<const uint32_t*>(smem_q[gid + 8u]);
        const uint32_t* k_n0_u32 = reinterpret_cast<const uint32_t*>(smem_kv[gid]);
        const uint32_t* k_n1_u32 = reinterpret_cast<const uint32_t*>(smem_kv[8u + gid]);

#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const uint32_t d_u32 = (d_warp_base >> 1) + static_cast<uint32_t>(ks) * 8u;
            const uint32_t a0 = q_r0_u32[d_u32 + tig];
            const uint32_t a1 = q_r1_u32[d_u32 + tig];
            const uint32_t a2 = q_r0_u32[d_u32 + 4u + tig];
            const uint32_t a3 = q_r1_u32[d_u32 + 4u + tig];

            const uint32_t b0_0 = k_n0_u32[d_u32 + tig];
            const uint32_t b1_0 = k_n0_u32[d_u32 + 4u + tig];
            attn_mma_m16n8k16_f32(
                s_part[0][0], s_part[0][1], s_part[0][2], s_part[0][3],
                a0, a1, a2, a3, b0_0, b1_0,
                s_part[0][0], s_part[0][1], s_part[0][2], s_part[0][3]
            );

            const uint32_t b0_1 = k_n1_u32[d_u32 + tig];
            const uint32_t b1_1 = k_n1_u32[d_u32 + 4u + tig];
            attn_mma_m16n8k16_f32(
                s_part[1][0], s_part[1][1], s_part[1][2], s_part[1][3],
                a0, a1, a2, a3, b0_1, b1_1,
                s_part[1][0], s_part[1][1], s_part[1][2], s_part[1][3]
            );
        }

        const uint32_t c0 = tig * 2u;
        const uint32_t c1 = c0 + 1u;
        const uint32_t c2 = 8u + c0;
        const uint32_t c3 = c2 + 1u;
        smem_s[warp][gid][c0]      = s_part[0][0];
        smem_s[warp][gid][c1]      = s_part[0][1];
        smem_s[warp][gid + 8u][c0] = s_part[0][2];
        smem_s[warp][gid + 8u][c1] = s_part[0][3];
        smem_s[warp][gid][c2]      = s_part[1][0];
        smem_s[warp][gid][c3]      = s_part[1][1];
        smem_s[warp][gid + 8u][c2] = s_part[1][2];
        smem_s[warp][gid + 8u][c3] = s_part[1][3];
        __syncthreads();

        // 4. Reduce S across all 4 warps + exact FP32 softcap & online softmax in registers.
        auto load_s = [&](uint32_t r_loc, uint32_t c_loc, uint32_t t_lo_w, uint32_t t_hi_w) -> float {
            const uint32_t t = t_tile + c_loc;
            if (c_loc >= tile_len || t < t_lo_w || t > t_hi_w) return -INFINITY;
            float s = (smem_s[0][r_loc][c_loc] + smem_s[1][r_loc][c_loc])
                    + (smem_s[2][r_loc][c_loc] + smem_s[3][r_loc][c_loc]);
            s *= attn_scale;
            if (softcap > 0.0f) {
                s = softcap * tanhf(s / softcap);
            }
            return s;
        };

        const float s00 = load_s(gid, c0, t_start_r0, pos0);
        const float s01 = load_s(gid, c1, t_start_r0, pos0);
        const float s02 = load_s(gid, c2, t_start_r0, pos0);
        const float s03 = load_s(gid, c3, t_start_r0, pos0);

        const float s10 = load_s(gid + 8u, c0, t_start_r1, pos1);
        const float s11 = load_s(gid + 8u, c1, t_start_r1, pos1);
        const float s12 = load_s(gid + 8u, c2, t_start_r1, pos1);
        const float s13 = load_s(gid + 8u, c3, t_start_r1, pos1);

        float mt0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));

        float mt1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

        const float mn0 = fmaxf(m_r0, mt0);
        const float mn1 = fmaxf(m_r1, mt1);

        const float alpha0 = (l_r0 > 0.0f && mn0 > -INFINITY) ? expf(m_r0 - mn0) : 0.0f;
        const float alpha1 = (l_r1 > 0.0f && mn1 > -INFINITY) ? expf(m_r1 - mn1) : 0.0f;

        const float p00 = (s00 > -INFINITY) ? expf(s00 - mn0) : 0.0f;
        const float p01 = (s01 > -INFINITY) ? expf(s01 - mn0) : 0.0f;
        const float p02 = (s02 > -INFINITY) ? expf(s02 - mn0) : 0.0f;
        const float p03 = (s03 > -INFINITY) ? expf(s03 - mn0) : 0.0f;

        const float p10 = (s10 > -INFINITY) ? expf(s10 - mn1) : 0.0f;
        const float p11 = (s11 > -INFINITY) ? expf(s11 - mn1) : 0.0f;
        const float p12 = (s12 > -INFINITY) ? expf(s12 - mn1) : 0.0f;
        const float p13 = (s13 > -INFINITY) ? expf(s13 - mn1) : 0.0f;

        float lt0 = (p00 + p01) + (p02 + p03);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
        l_r0 = l_r0 * alpha0 + lt0;
        m_r0 = mn0;

        float lt1 = (p10 + p11) + (p12 + p13);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
        l_r1 = l_r1 * alpha1 + lt1;
        m_r1 = mn1;

        // Rescale O accumulators.
#pragma unroll
        for (int nt = 0; nt < N_D_TILES; ++nt) {
            acc_o[nt][0] *= alpha0;
            acc_o[nt][1] *= alpha0;
            acc_o[nt][2] *= alpha1;
            acc_o[nt][3] *= alpha1;
        }

        // Pack P directly into m16n8k16 A fragment (zero transpose!).
        Half2U32 pa0, pa1, pa2, pa3;
        pa0.h2 = __floats2half2_rn(p00, p01);
        pa1.h2 = __floats2half2_rn(p10, p11);
        pa2.h2 = __floats2half2_rn(p02, p03);
        pa3.h2 = __floats2half2_rn(p12, p13);

        // 5. Load V into smem_kv (skipped completely when same_kv == true!).
        if (!same_kv) {
            for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(16 * HD8); idx += 128u) {
                const uint32_t ti = idx / HD8;
                const uint32_t j8 = idx % HD8;
                uint4* dst4 = reinterpret_cast<uint4*>(smem_kv[ti]);
                if (ti < tile_len) {
                    const uint32_t t = t_tile + ti;
                    const uint32_t slot = (swa_cap > 0) ? (t % swa_cap) : t;
                    const uint4* vh4 = reinterpret_cast<const uint4*>(
                        kv_v + v_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * HD
                    );
                    dst4[j8] = loopy_ld_act(&vh4[j8]);
                } else {
                    dst4[j8] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
        }

        // 6. Tensor Core O += P * V for this warp's D slice!
#pragma unroll
        for (int nt = 0; nt < N_D_TILES; ++nt) {
            const uint32_t col_d = d_warp_base + static_cast<uint32_t>(nt) * 8u + gid;
            Half2U32 vb0, vb1;
            vb0.h2 = __halves2half2(smem_kv[tig * 2u][col_d],      smem_kv[tig * 2u + 1u][col_d]);
            vb1.h2 = __halves2half2(smem_kv[8u + tig * 2u][col_d], smem_kv[8u + tig * 2u + 1u][col_d]);
            attn_mma_m16n8k16_f32(
                acc_o[nt][0], acc_o[nt][1], acc_o[nt][2], acc_o[nt][3],
                pa0.u32, pa1.u32, pa2.u32, pa3.u32,
                vb0.u32, vb1.u32,
                acc_o[nt][0], acc_o[nt][1], acc_o[nt][2], acc_o[nt][3]
            );
        }
        __syncthreads();
    }

    // 7. Normalize and write O[qi0/qi1, d_warp_base..+D_PER_WARP-1].
    const float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    const float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
    if (qi0 < n_tok) {
        float* dst0 = out + (static_cast<size_t>(qi0) * n_heads + h) * HD + d_warp_base;
#pragma unroll
        for (int nt = 0; nt < N_D_TILES; ++nt) {
            const uint32_t dc = static_cast<uint32_t>(nt) * 8u + tig * 2u;
            dst0[dc]      = acc_o[nt][0] * inv_l0;
            dst0[dc + 1u] = acc_o[nt][1] * inv_l0;
        }
    }
    if (qi1 < n_tok) {
        float* dst1 = out + (static_cast<size_t>(qi1) * n_heads + h) * HD + d_warp_base;
#pragma unroll
        for (int nt = 0; nt < N_D_TILES; ++nt) {
            const uint32_t dc = static_cast<uint32_t>(nt) * 8u + tig * 2u;
            dst1[dc]      = acc_o[nt][2] * inv_l1;
            dst1[dc + 1u] = acc_o[nt][3] * inv_l1;
        }
    }
}

// Split-Q Br=64, Bc=32 Tensor-Core FlashAttention-2 prefill for HD == 256.
// 8 warps = 4 Q-groups (16 queries each) x 2 D-groups (128 D-cols each).
template <int HD>
__global__ void __launch_bounds__(256) flash_attention_prefill_mma_br64_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    uint32_t n_tok,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    uint32_t n_heads,
    uint32_t n_kv,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint64_t k_slot_offset,
    uint64_t v_slot_offset,
    float* __restrict__ out
) {
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int D_PER_WARP = HD / 2;
    constexpr int N_D_TILES = D_PER_WARP / 8;
    constexpr int K_STEPS = D_PER_WARP / 16;
    constexpr int KV_STRIDE = HD + 8;
    constexpr int HD8 = HD / 8;
    constexpr int HD4 = HD / 4;

    const uint32_t h = blockIdx.x;
    const uint32_t qi_cta_base = blockIdx.y * static_cast<uint32_t>(BR);
    if (h >= n_heads || qi_cta_base >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t qg = warp >> 1;
    const uint32_t dg = warp & 1u;

    const uint32_t start_pos = indirect_pos ? loopy_ld_act(&state->cur_pos) : imm_start_pos;
    const uint32_t qi_cta_last = min(qi_cta_base + static_cast<uint32_t>(BR) - 1u, n_tok - 1u);
    const uint32_t pos_cta_first = start_pos + qi_cta_base;
    const uint32_t t_end_cta = start_pos + qi_cta_last;
    const uint32_t t_start_cta = (swa_window > 0 && (pos_cta_first + 1u) > swa_window)
        ? ((pos_cta_first + 1u) - swa_window)
        : 0u;

    const uint32_t qi_base = qi_cta_base + qg * 16u;
    const bool qg_has_tok = (qi_base < n_tok);
    const uint32_t qi0 = qi_base + gid;
    const uint32_t qi1 = qi_base + gid + 8u;
    const uint32_t pos0 = start_pos + qi0;
    const uint32_t pos1 = start_pos + qi1;
    const uint32_t t_start_r0 = (swa_window > 0 && (pos0 + 1u) > swa_window) ? ((pos0 + 1u) - swa_window) : 0u;
    const uint32_t t_start_r1 = (swa_window > 0 && (pos1 + 1u) > swa_window) ? ((pos1 + 1u) - swa_window) : 0u;

    const uint32_t pos_first_qg = start_pos + qi_base;
    const uint32_t qi_last_qg = qg_has_tok ? min(qi_base + 15u, n_tok - 1u) : 0u;
    const uint32_t pos_last_qg = start_pos + qi_last_qg;
    const uint32_t t_start_first_qg = (swa_window > 0 && (pos_first_qg + 1u) > swa_window)
        ? ((pos_first_qg + 1u) - swa_window)
        : 0u;

    const uint32_t kvh = h / (n_heads / n_kv);
    const bool same_kv = (kv_k == kv_v) && (k_slot_offset == v_slot_offset);

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half* smem_q = reinterpret_cast<__half*>(smem_raw);
    __half* smem_kv = smem_q + BR * KV_STRIDE;
    float* smem_s = reinterpret_cast<float*>(smem_kv + BC * KV_STRIDE);

    auto smem_q_row = [&](uint32_t r) -> __half* { return smem_q + static_cast<size_t>(r) * KV_STRIDE; };
    auto smem_kv_row = [&](uint32_t r) -> __half* { return smem_kv + static_cast<size_t>(r) * KV_STRIDE; };
    auto smem_s_at = [&](uint32_t q_g, uint32_t d_g, uint32_t r, uint32_t c) -> float& {
        return smem_s[(((q_g * 2u + d_g) * 16u + r) * 33u) + c];
    };

    // 1. Load Q[qi_cta_base..qi_cta_base+63, 0..HD-1] as FP16 into smem_q once.
    for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(BR * HD4); idx += 256u) {
        const uint32_t r = idx / HD4;
        const uint32_t f4 = idx % HD4;
        const uint32_t gq = qi_cta_base + r;
        uint2* dst2 = reinterpret_cast<uint2*>(smem_q_row(r));
        if (gq < n_tok) {
            const float4* q4 = reinterpret_cast<const float4*>(
                q + (static_cast<size_t>(gq) * n_heads + h) * HD
            );
            const float4 v = loopy_ld_act(&q4[f4]);
            Half2U32 u0, u1;
            u0.h2 = __floats2half2_rn(v.x, v.y);
            u1.h2 = __floats2half2_rn(v.z, v.w);
            dst2[f4] = make_uint2(u0.u32, u1.u32);
        } else {
            dst2[f4] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float acc_o[N_D_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_D_TILES; ++nt) {
        acc_o[nt][0] = 0.0f;
        acc_o[nt][1] = 0.0f;
        acc_o[nt][2] = 0.0f;
        acc_o[nt][3] = 0.0f;
    }
    float m_r0 = -INFINITY;
    float l_r0 = 0.0f;
    float m_r1 = -INFINITY;
    float l_r1 = 0.0f;

    const uint32_t d_warp_base = dg * static_cast<uint32_t>(D_PER_WARP);

    for (uint32_t t_tile = t_start_cta; t_tile <= t_end_cta; t_tile += static_cast<uint32_t>(BC)) {
        const uint32_t tile_len = min(static_cast<uint32_t>(BC), t_end_cta - t_tile + 1u);

        // 2. Cooperatively load K[t_tile..t_tile+tile_len-1] into smem_kv via uint4.
        for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(BC * HD8); idx += 256u) {
            const uint32_t ti = idx / HD8;
            const uint32_t j8 = idx % HD8;
            uint4* dst4 = reinterpret_cast<uint4*>(smem_kv_row(ti));
            if (ti < tile_len) {
                const uint32_t t = t_tile + ti;
                const uint32_t slot = (swa_cap > 0) ? (t % swa_cap) : t;
                const uint4* kh4 = reinterpret_cast<const uint4*>(
                    kv_k + k_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * HD
                );
                dst4[j8] = loopy_ld_act(&kh4[j8]);
            } else {
                dst4[j8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const bool qg_active = qg_has_tok
            && (t_tile <= pos_last_qg)
            && (t_tile + static_cast<uint32_t>(BC) - 1u >= t_start_first_qg);

        // 3. Tensor Core Q * K^T partial dot -> smem_s[qg][dg][16][33].
        if (qg_active) {
            float s_part[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_part[nt][0] = 0.0f;
                s_part[nt][1] = 0.0f;
                s_part[nt][2] = 0.0f;
                s_part[nt][3] = 0.0f;
            }
            const uint32_t q_row0 = qg * 16u + gid;
            const uint32_t q_row1 = q_row0 + 8u;
            const uint32_t* q_r0_u32 = reinterpret_cast<const uint32_t*>(smem_q_row(q_row0));
            const uint32_t* q_r1_u32 = reinterpret_cast<const uint32_t*>(smem_q_row(q_row1));

#pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                const uint32_t d_u32 = (d_warp_base >> 1) + static_cast<uint32_t>(ks) * 8u;
                const uint32_t a0 = q_r0_u32[d_u32 + tig];
                const uint32_t a1 = q_r1_u32[d_u32 + tig];
                const uint32_t a2 = q_r0_u32[d_u32 + 4u + tig];
                const uint32_t a3 = q_r1_u32[d_u32 + 4u + tig];

#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t* k_n_u32 = reinterpret_cast<const uint32_t*>(smem_kv_row(nt * 8u + gid));
                    const uint32_t b0 = k_n_u32[d_u32 + tig];
                    const uint32_t b1 = k_n_u32[d_u32 + 4u + tig];
                    attn_mma_m16n8k16_f32(
                        s_part[nt][0], s_part[nt][1], s_part[nt][2], s_part[nt][3],
                        a0, a1, a2, a3, b0, b1,
                        s_part[nt][0], s_part[nt][1], s_part[nt][2], s_part[nt][3]
                    );
                }
            }

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t c0 = static_cast<uint32_t>(nt) * 8u + tig * 2u;
                const uint32_t c1 = c0 + 1u;
                smem_s_at(qg, dg, gid, c0)      = s_part[nt][0];
                smem_s_at(qg, dg, gid, c1)      = s_part[nt][1];
                smem_s_at(qg, dg, gid + 8u, c0) = s_part[nt][2];
                smem_s_at(qg, dg, gid + 8u, c1) = s_part[nt][3];
            }
        }
        __syncthreads();

        // 4. Reduce S across dg=0,1 + exact FP32 softcap & online softmax in registers.
        Half2U32 pa_s0[4], pa_s1[4];
        if (qg_active) {
            auto load_s = [&](uint32_t r_loc, uint32_t c_loc, uint32_t t_lo_w, uint32_t t_hi_w) -> float {
                const uint32_t t = t_tile + c_loc;
                if (c_loc >= tile_len || t < t_lo_w || t > t_hi_w) return -INFINITY;
                float s = smem_s_at(qg, 0u, r_loc, c_loc) + smem_s_at(qg, 1u, r_loc, c_loc);
                s *= attn_scale;
                if (softcap > 0.0f) {
                    s = softcap * tanhf(s / softcap);
                }
                return s;
            };

            float s0[8], s1[8];
            float mt0 = -INFINITY;
            float mt1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t c0 = static_cast<uint32_t>(nt) * 8u + tig * 2u;
                const uint32_t c1 = c0 + 1u;
                s0[2 * nt]     = load_s(gid, c0, t_start_r0, pos0);
                s0[2 * nt + 1] = load_s(gid, c1, t_start_r0, pos0);
                s1[2 * nt]     = load_s(gid + 8u, c0, t_start_r1, pos1);
                s1[2 * nt + 1] = load_s(gid + 8u, c1, t_start_r1, pos1);
                mt0 = fmaxf(mt0, fmaxf(s0[2 * nt], s0[2 * nt + 1]));
                mt1 = fmaxf(mt1, fmaxf(s1[2 * nt], s1[2 * nt + 1]));
            }
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

            const float mn0 = fmaxf(m_r0, mt0);
            const float mn1 = fmaxf(m_r1, mt1);
            const float alpha0 = (l_r0 > 0.0f && mn0 > -INFINITY) ? expf(m_r0 - mn0) : 0.0f;
            const float alpha1 = (l_r1 > 0.0f && mn1 > -INFINITY) ? expf(m_r1 - mn1) : 0.0f;

            float p0[8], p1[8];
            float lt0 = 0.0f;
            float lt1 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                p0[e] = (s0[e] > -INFINITY) ? expf(s0[e] - mn0) : 0.0f;
                p1[e] = (s1[e] > -INFINITY) ? expf(s1[e] - mn1) : 0.0f;
                lt0 += p0[e];
                lt1 += p1[e];
            }
            lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
            lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
            l_r0 = l_r0 * alpha0 + lt0;
            m_r0 = mn0;

            lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
            lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
            l_r1 = l_r1 * alpha1 + lt1;
            m_r1 = mn1;

#pragma unroll
            for (int nt = 0; nt < N_D_TILES; ++nt) {
                acc_o[nt][0] *= alpha0;
                acc_o[nt][1] *= alpha0;
                acc_o[nt][2] *= alpha1;
                acc_o[nt][3] *= alpha1;
            }

            pa_s0[0].h2 = __floats2half2_rn(p0[0], p0[1]);
            pa_s0[1].h2 = __floats2half2_rn(p1[0], p1[1]);
            pa_s0[2].h2 = __floats2half2_rn(p0[2], p0[3]);
            pa_s0[3].h2 = __floats2half2_rn(p1[2], p1[3]);

            pa_s1[0].h2 = __floats2half2_rn(p0[4], p0[5]);
            pa_s1[1].h2 = __floats2half2_rn(p1[4], p1[5]);
            pa_s1[2].h2 = __floats2half2_rn(p0[6], p0[7]);
            pa_s1[3].h2 = __floats2half2_rn(p1[6], p1[7]);
        }

        // 5. Load V into smem_kv (skipped when same_kv == true).
        if (!same_kv) {
            for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(BC * HD8); idx += 256u) {
                const uint32_t ti = idx / HD8;
                const uint32_t j8 = idx % HD8;
                uint4* dst4 = reinterpret_cast<uint4*>(smem_kv_row(ti));
                if (ti < tile_len) {
                    const uint32_t t = t_tile + ti;
                    const uint32_t slot = (swa_cap > 0) ? (t % swa_cap) : t;
                    const uint4* vh4 = reinterpret_cast<const uint4*>(
                        kv_v + v_slot_offset + (static_cast<size_t>(slot) * n_kv + kvh) * HD
                    );
                    dst4[j8] = loopy_ld_act(&vh4[j8]);
                } else {
                    dst4[j8] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
        }

        // 6. Tensor Core O += P * V for this D-group across two k=16 slices.
        if (qg_active) {
#pragma unroll
            for (int nt = 0; nt < N_D_TILES; ++nt) {
                const uint32_t col_d = d_warp_base + static_cast<uint32_t>(nt) * 8u + gid;
                Half2U32 vb0, vb1, vb2, vb3;
                vb0.h2 = __halves2half2(smem_kv_row(tig * 2u)[col_d],       smem_kv_row(tig * 2u + 1u)[col_d]);
                vb1.h2 = __halves2half2(smem_kv_row(8u + tig * 2u)[col_d],  smem_kv_row(8u + tig * 2u + 1u)[col_d]);
                attn_mma_m16n8k16_f32(
                    acc_o[nt][0], acc_o[nt][1], acc_o[nt][2], acc_o[nt][3],
                    pa_s0[0].u32, pa_s0[1].u32, pa_s0[2].u32, pa_s0[3].u32,
                    vb0.u32, vb1.u32,
                    acc_o[nt][0], acc_o[nt][1], acc_o[nt][2], acc_o[nt][3]
                );
                vb2.h2 = __halves2half2(smem_kv_row(16u + tig * 2u)[col_d], smem_kv_row(16u + tig * 2u + 1u)[col_d]);
                vb3.h2 = __halves2half2(smem_kv_row(24u + tig * 2u)[col_d], smem_kv_row(24u + tig * 2u + 1u)[col_d]);
                attn_mma_m16n8k16_f32(
                    acc_o[nt][0], acc_o[nt][1], acc_o[nt][2], acc_o[nt][3],
                    pa_s1[0].u32, pa_s1[1].u32, pa_s1[2].u32, pa_s1[3].u32,
                    vb2.u32, vb3.u32,
                    acc_o[nt][0], acc_o[nt][1], acc_o[nt][2], acc_o[nt][3]
                );
            }
        }
        __syncthreads();
    }

    // 7. Normalize and write O[qi0/qi1, d_warp_base..+D_PER_WARP-1].
    if (!qg_has_tok) return;
    const float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    const float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
    if (qi0 < n_tok) {
        float* dst0 = out + (static_cast<size_t>(qi0) * n_heads + h) * HD + d_warp_base;
#pragma unroll
        for (int nt = 0; nt < N_D_TILES; ++nt) {
            const uint32_t dc = static_cast<uint32_t>(nt) * 8u + tig * 2u;
            dst0[dc]      = acc_o[nt][0] * inv_l0;
            dst0[dc + 1u] = acc_o[nt][1] * inv_l0;
        }
    }
    if (qi1 < n_tok) {
        float* dst1 = out + (static_cast<size_t>(qi1) * n_heads + h) * HD + d_warp_base;
#pragma unroll
        for (int nt = 0; nt < N_D_TILES; ++nt) {
            const uint32_t dc = static_cast<uint32_t>(nt) * 8u + tig * 2u;
            dst1[dc]      = acc_o[nt][2] * inv_l1;
            dst1[dc + 1u] = acc_o[nt][3] * inv_l1;
        }
    }
}

// ---------------------------------------------------------------------------
// Extern C launchers
// ---------------------------------------------------------------------------

extern "C" {

void launch_qk_v_norm_rope_kv_write(
    cudaStream_t stream,
    float* q,
    float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    const float* rope_freqs,
    __half* kv_k,
    __half* kv_v,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    int k_eq_v,
    int skip_kv_write,
    uint32_t swa_cap,
    uint32_t kv_layer_cap,
    uint32_t n_tok,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets
) {
    if (n_tok == 0) return;
    const uint32_t total_heads = skip_kv_write ? n_heads : (n_heads + n_kv);
    dim3 grid(total_heads, n_tok);
    const int threads = (hd <= 256 && vd <= 256) ? 128 : 256;
    fused_qknorm_rope_vnorm_kvwrite_kernel<<<grid, threads, 0, stream>>>(
        q, k, v, q_norm, k_norm, rope_freqs, kv_k, kv_v,
        n_heads, n_kv, hd, vd, rope_dim, rope_theta, eps,
        k_eq_v, skip_kv_write, swa_cap, kv_layer_cap,
        imm_start_pos, state, indirect_pos,
        batch_pos, batch_k_offsets, batch_v_offsets
    );
}

static void launch_flash_decoding_splitk_impl(
    int threads_override,
    cudaStream_t stream,
    const float* q,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint32_t n_splits,
    uint32_t n_tok,
    uint32_t imm_pos,
    const DeviceStepState* state,
    int indirect_pos,
    uint32_t kv_len_clamp,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* partial_o,
    float* partial_ml,
    float* out,
    const float* gate = nullptr
) {
    if (n_tok == 0 || n_heads == 0) return;
    const uint32_t splits = (n_splits < 1) ? 1 : ((n_splits > LOOPY_MAX_ATTN_SPLITS) ? LOOPY_MAX_ATTN_SPLITS : n_splits);
    const int threads = (threads_override > 0) ? threads_override : ((n_tok == 1) ? 256 : 128);
    if (splits == 1) {
        dim3 g_split(n_heads, 1, n_tok);
        loopy_launch_pdl(flash_decoding_gemma4_splitk_kernel, g_split, threads, 0, stream,
            q, kv_k, kv_v, n_heads, n_kv, hd, vd, attn_scale, softcap,
            swa_window, swa_cap, 1, imm_pos, state, indirect_pos, kv_len_clamp,
            batch_pos, batch_k_offsets, batch_v_offsets, partial_o, partial_ml, out, gate
        );
    } else {
        dim3 g_split(n_heads, splits, n_tok);
        loopy_launch_pdl(flash_decoding_gemma4_splitk_kernel, g_split, threads, 0, stream,
            q, kv_k, kv_v, n_heads, n_kv, hd, vd, attn_scale, softcap,
            swa_window, swa_cap, splits, imm_pos, state, indirect_pos, kv_len_clamp,
            batch_pos, batch_k_offsets, batch_v_offsets, partial_o, partial_ml, nullptr, nullptr
        );
        dim3 g_red(n_heads, n_tok);
        loopy_launch_pdl(flash_decoding_reduce_kernel, g_red, 128, 0, stream,
            partial_o, partial_ml, n_heads, vd, splits, out, gate
        );
    }
}

void launch_flash_decoding_splitk(
    cudaStream_t stream,
    const float* q,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint32_t n_splits,
    uint32_t n_tok,
    uint32_t imm_pos,
    const DeviceStepState* state,
    int indirect_pos,
    uint32_t kv_len_clamp,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* partial_o,
    float* partial_ml,
    float* out
) {
    launch_flash_decoding_splitk_impl(0, stream, q, kv_k, kv_v, n_heads, n_kv, hd, vd, attn_scale, softcap, swa_window, swa_cap,
        n_splits, n_tok, imm_pos, state, indirect_pos, kv_len_clamp, batch_pos,
        batch_k_offsets, batch_v_offsets, partial_o, partial_ml, out, nullptr);
}

void launch_flash_decoding_splitk_gated(
    cudaStream_t stream,
    const float* q,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint32_t n_splits,
    uint32_t n_tok,
    uint32_t imm_pos,
    const DeviceStepState* state,
    int indirect_pos,
    uint32_t kv_len_clamp,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* partial_o,
    float* partial_ml,
    float* out,
    const float* gate
) {
    launch_flash_decoding_splitk_impl(0, stream, q, kv_k, kv_v, n_heads, n_kv, hd, vd, attn_scale, softcap, swa_window, swa_cap,
        n_splits, n_tok, imm_pos, state, indirect_pos, kv_len_clamp, batch_pos,
        batch_k_offsets, batch_v_offsets, partial_o, partial_ml, out, gate);
}

// Same as launch_flash_decoding_splitk but always 256 threads, so an n_tok > 1 window does
// per-token arithmetic identical to the 1-token decode launch (Qwen4 MTP verify).
void launch_flash_decoding_splitk_wide(
    cudaStream_t stream,
    const float* q,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint32_t n_splits,
    uint32_t n_tok,
    uint32_t imm_pos,
    const DeviceStepState* state,
    int indirect_pos,
    uint32_t kv_len_clamp,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* partial_o,
    float* partial_ml,
    float* out
) {
    launch_flash_decoding_splitk_impl(256, stream, q, kv_k, kv_v, n_heads, n_kv, hd, vd, attn_scale, softcap, swa_window, swa_cap,
        n_splits, n_tok, imm_pos, state, indirect_pos, kv_len_clamp, batch_pos,
        batch_k_offsets, batch_v_offsets, partial_o, partial_ml, out, nullptr);
}

void launch_flash_decoding_splitk_wide_gated(
    cudaStream_t stream,
    const float* q,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint32_t n_splits,
    uint32_t n_tok,
    uint32_t imm_pos,
    const DeviceStepState* state,
    int indirect_pos,
    uint32_t kv_len_clamp,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* partial_o,
    float* partial_ml,
    float* out,
    const float* gate
) {
    launch_flash_decoding_splitk_impl(256, stream, q, kv_k, kv_v, n_heads, n_kv, hd, vd, attn_scale, softcap, swa_window, swa_cap,
        n_splits, n_tok, imm_pos, state, indirect_pos, kv_len_clamp, batch_pos,
        batch_k_offsets, batch_v_offsets, partial_o, partial_ml, out, gate);
}

void launch_flash_attention_prefill(
    cudaStream_t stream,
    const float* q,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_tok,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t hd,
    uint32_t vd,
    float attn_scale,
    float softcap,
    uint32_t swa_window,
    uint32_t swa_cap,
    uint64_t k_slot_offset,
    uint64_t v_slot_offset,
    float* out
) {
    if (n_tok == 0 || n_heads == 0) return;
    const bool aligned_vec8 = (hd <= 512) && (vd <= 512)
        && ((hd & 7u) == 0u) && ((vd & 7u) == 0u)
        && ((k_slot_offset & 7u) == 0u) && ((v_slot_offset & 7u) == 0u);
    if (aligned_vec8 && n_tok >= 64u && hd == vd && hd == 256u) {
        static const bool use_br64 = getenv("LOOPY_FA_BR64") == nullptr || getenv("LOOPY_FA_BR64")[0] != '0';
        static bool br64_ready[16] = {};
        static bool br64_failed[16] = {};
        constexpr size_t br64_smem = (64u + 32u) * (256u + 8u) * sizeof(__half) + 4u * 2u * 16u * 33u * sizeof(float);
        int dev = 0;
        if (use_br64 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !br64_failed[dev]) {
            if (!br64_ready[dev]) {
                if (cudaFuncSetAttribute(flash_attention_prefill_mma_br64_kernel<256>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(br64_smem)) == cudaSuccess) {
                    br64_ready[dev] = true;
                } else {
                    br64_failed[dev] = true;
                }
            }
            if (br64_ready[dev]) {
                dim3 grid(n_heads, (n_tok + 63u) / 64u);
                flash_attention_prefill_mma_br64_kernel<256><<<grid, 256, br64_smem, stream>>>(
                    q, kv_k, kv_v, n_tok, imm_start_pos, state, indirect_pos, n_heads, n_kv,
                    attn_scale, softcap, swa_window, swa_cap, k_slot_offset, v_slot_offset, out
                );
                return;
            }
        }
        dim3 grid(n_heads, (n_tok + 15u) / 16u);
        flash_attention_prefill_mma_kernel<256><<<grid, 128, 0, stream>>>(
            q, kv_k, kv_v, n_tok, imm_start_pos, state, indirect_pos, n_heads, n_kv,
            attn_scale, softcap, swa_window, swa_cap, k_slot_offset, v_slot_offset, out
        );
    } else if (aligned_vec8 && n_tok >= 64u && hd == vd && hd == 512u) {
        dim3 grid(n_heads, (n_tok + 15u) / 16u);
        flash_attention_prefill_mma_kernel<512><<<grid, 128, 0, stream>>>(
            q, kv_k, kv_v, n_tok, imm_start_pos, state, indirect_pos, n_heads, n_kv,
            attn_scale, softcap, swa_window, swa_cap, k_slot_offset, v_slot_offset, out
        );
    } else if (aligned_vec8 && n_tok >= 256u) {
        dim3 grid(n_heads, (n_tok + 7u) / 8u);
        flash_attention_prefill_tiled_kernel<8, 8><<<grid, 256, 0, stream>>>(
            q, kv_k, kv_v, n_tok, imm_start_pos, state, indirect_pos, n_heads, n_kv, hd, vd,
            attn_scale, softcap, swa_window, swa_cap, k_slot_offset, v_slot_offset, out
        );
    } else if (aligned_vec8 && n_tok >= 2u && n_tok <= kVerifySplitKMaxTok
               && n_heads <= kVerifySplitKMaxHeads && vd <= kVerifySplitKMaxVd
               && (indirect_pos != 0 || (imm_start_pos + n_tok) >= 128u)) {
        dim3 g_split(n_heads, kVerifySplitKSplits);
        flash_attention_verify_splitk_kernel<<<g_split, 256, 0, stream>>>(
            q, kv_k, kv_v, n_tok, imm_start_pos, state, indirect_pos, n_heads, n_kv, hd, vd,
            attn_scale, softcap, swa_window, swa_cap, k_slot_offset, v_slot_offset
        );
        dim3 g_red(n_heads, n_tok);
        flash_attention_verify_reduce_kernel<<<g_red, 128, 0, stream>>>(
            n_heads, vd, out
        );
    } else if (aligned_vec8 && n_tok >= 8) {
        dim3 grid(n_heads, (n_tok + 3u) / 4u);
        flash_attention_prefill_tiled_kernel<4, 8><<<grid, 128, 0, stream>>>(
            q, kv_k, kv_v, n_tok, imm_start_pos, state, indirect_pos, n_heads, n_kv, hd, vd,
            attn_scale, softcap, swa_window, swa_cap, k_slot_offset, v_slot_offset, out
        );
    } else {
        dim3 grid(n_heads, n_tok);
        flash_attention_prefill_gemma4_kernel<<<grid, 128, 0, stream>>>(
            q, kv_k, kv_v, n_tok, imm_start_pos, state, indirect_pos, n_heads, n_kv, hd, vd,
            attn_scale, softcap, swa_window, swa_cap, k_slot_offset, v_slot_offset, out
        );
    }
}

} // extern "C"
