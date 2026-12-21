#include "common.cuh"

// ---------------------------------------------------------------------------
// Two-Stage GPU Final Norm + Packed Q6_K LM Head + Argmax / Softmax Shortlist
// ---------------------------------------------------------------------------

__global__ void lm_head_final_norm_kernel(
    const float* __restrict__ inp_l,
    const float* __restrict__ output_norm,
    uint32_t d,
    uint32_t n_tok,
    float eps,
    float* __restrict__ h_final
) {
    __shared__ float smem_warp[8];
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;
    const size_t off = static_cast<size_t>(t) * d;

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(inp_l + off);
        const float4* w4 = (output_norm != nullptr) ? reinterpret_cast<const float4*>(output_norm) : nullptr;
        float4* out4 = reinterpret_cast<float4*>(h_final + off);
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 x = __ldg(&in4[i]);
            sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
        }
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 x = __ldg(&in4[i]);
            const float4 w = (w4 != nullptr) ? __ldg(&w4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            out4[i] = make_float4(x.x * inv * w.x, x.y * inv * w.y, x.z * inv * w.z, x.w * inv * w.w);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        float x = __ldg(&inp_l[off + i]);
        sq = fmaf(x, x, sq);
    }
    sq = block_reduce_sum(sq, smem_warp);
    const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        float w = (output_norm != nullptr) ? __ldg(&output_norm[i]) : 1.0f;
        h_final[off + i] = __ldg(&inp_l[off + i]) * inv * w;
    }
}

// Dedicated 1-token Q6_K LM-head argmax kernel:
// 8 warps/CTA, __half2 SMEM (5.6 KB for d=2816 -> 10+ CTAs/SM), 16 lanes/block uint32 loads
// + single-instruction __byte_perm FP16 unpack + __hfma2 -> FP32 accumulation.
__global__ void lm_head_q6k_1tok_argmax_stage1_kernel(
    CudaPackedQ6KViewD lm_head,
    const float* __restrict__ h_final,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    extern __shared__ __half2 smem_h2[];
    __shared__ float smem_wval[8];
    __shared__ uint32_t smem_widx[8];

    const uint32_t cols = lm_head.n_cols;
    const uint32_t rows = lm_head.n_rows;
    const uint32_t n_blocks = cols / 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t stride = gridDim.x * n_warps;

    const bool use_smem = (cols <= 23040u);
    if (use_smem) {
        const float4* h4 = reinterpret_cast<const float4*>(h_final);
        uint2* sx2 = reinterpret_cast<uint2*>(smem_h2);
        const uint32_t c4 = cols >> 2;
        for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) {
            const float4 v = __ldg(&h4[i]);
            Half2U32 a, b;
            a.h2 = __floats2half2_rn(v.x, v.y);
            b.h2 = __floats2half2_rn(v.z, v.w);
            sx2[i] = make_uint2(a.u32, b.u32);
        }
        __syncthreads();
    }

    const uint32_t blk_lane = lane >> 4;
    const uint32_t sub_lane = lane & 15u;

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;

    if (use_smem) {
        const uint2* x2_ptr = reinterpret_cast<const uint2*>(smem_h2);
        for (uint32_t r = blockIdx.x * n_warps + warp; r < rows; r += stride) {
            float acc = 0.0f;
            for (uint32_t b = blk_lane; b < n_blocks; b += 2u) {
                const size_t gi = static_cast<size_t>(r) * n_blocks + b;
                acc += dot_q6_k_h2_halfwarp(
                    lm_head.ql + gi * 128u,
                    lm_head.qh + gi * 64u,
                    lm_head.scales + gi * 16u,
                    __ldg(&lm_head.d[gi]),
                    x2_ptr + b * 64u,
                    sub_lane
                );
            }
            const float dot = warp_reduce_sum(acc);
            if (dot > best_v || (dot == best_v && r < best_i)) {
                best_v = dot;
                best_i = r;
            }
        }
    } else {
        const float4* x4_ptr = reinterpret_cast<const float4*>(h_final);
        for (uint32_t r = blockIdx.x * n_warps + warp; r < rows; r += stride) {
            float acc = 0.0f;
            for (uint32_t b = blk_lane; b < n_blocks; b += 2u) {
                const size_t gi = static_cast<size_t>(r) * n_blocks + b;
                acc += dot_q6_k_f32_halfwarp(
                    lm_head.ql + gi * 128u,
                    lm_head.qh + gi * 64u,
                    lm_head.scales + gi * 16u,
                    __ldg(&lm_head.d[gi]),
                    x4_ptr + b * 64u,
                    sub_lane
                );
            }
            const float dot = warp_reduce_sum(acc);
            if (dot > best_v || (dot == best_v && r < best_i)) {
                best_v = dot;
                best_i = r;
            }
        }
    }

    if (lane == 0u) {
        smem_wval[warp] = best_v;
        smem_widx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < n_warps) ? smem_wval[lane] : -INFINITY;
        uint32_t bi = (lane < n_warps) ? smem_widx[lane] : 0xFFFFFFFFu;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
        }
    }
}

// Tiled in groups of up to 4 tokens with 8 warps/CTA, __half2 SMEM (22 KB for 4 toks -> 4 CTAs/SM),
// single unpack per 4 tokens + __hfma2 -> FP32 accumulation.
__global__ void lm_head_q6k_ntok_argmax_stage1_kernel(
    CudaPackedQ6KViewD lm_head,
    const float* __restrict__ h_final,  // [n_tok, d]
    uint32_t n_tok,
    float* __restrict__ partial_vals,   // [n_tok, gridDim.x]
    uint32_t* __restrict__ partial_idxs // [n_tok, gridDim.x]
) {
    extern __shared__ __half2 smem_h2[];
    __shared__ float smem_wval[4 * 8];
    __shared__ uint32_t smem_widx[4 * 8];

    const uint32_t cols = lm_head.n_cols;
    const uint32_t cols4 = cols >> 2;
    const uint32_t rows = lm_head.n_rows;
    const uint32_t n_blocks = cols / 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t stride = gridDim.x * n_warps;

    const bool use_smem = (min(4u, n_tok) * cols <= 23040u);
    const uint32_t blk_lane = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const uint32_t half_idx_v = sub_lane >> 3;
    const uint32_t k_v = sub_lane & 7u;

    for (uint32_t t_base = 0; t_base < n_tok; t_base += 4u) {
        const uint32_t tc = min(4u, n_tok - t_base);
        if (use_smem) {
            const float4* src4 = reinterpret_cast<const float4*>(h_final + static_cast<size_t>(t_base) * cols);
            uint2* dst2 = reinterpret_cast<uint2*>(smem_h2);
            const uint32_t tot4 = tc * cols4;
            for (uint32_t i = threadIdx.x; i < tot4; i += blockDim.x) {
                const float4 v = __ldg(&src4[i]);
                Half2U32 a, b;
                a.h2 = __floats2half2_rn(v.x, v.y);
                b.h2 = __floats2half2_rn(v.z, v.w);
                dst2[i] = make_uint2(a.u32, b.u32);
            }
            __syncthreads();
        }

        float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
        uint32_t bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu, bi2 = 0xFFFFFFFFu, bi3 = 0xFFFFFFFFu;

        if (use_smem) {
            const uint2* x0 = reinterpret_cast<const uint2*>(smem_h2);
            const uint2* x1 = (tc > 1u) ? (x0 + cols4) : x0;
            const uint2* x2 = (tc > 2u) ? (x0 + 2u * cols4) : x0;
            const uint2* x3 = (tc > 3u) ? (x0 + 3u * cols4) : x0;

            for (uint32_t r = blockIdx.x * n_warps + warp; r < rows; r += stride) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                for (uint32_t b = blk_lane; b < n_blocks; b += 2u) {
                    const size_t gi = static_cast<size_t>(r) * n_blocks + b;
                    __half2 w[8];
                    float s0, s2, s4, s6;
                    unpack_q6_k_halfwarp_h2(
                        lm_head.ql + gi * 128u,
                        lm_head.qh + gi * 64u,
                        lm_head.scales + gi * 16u,
                        sub_lane,
                        w, s0, s2, s4, s6
                    );
                    const float d = __half2float(__ldg(&lm_head.d[gi]));
                    const uint32_t blk_off = b * 64u + half_idx_v * 32u;

                    a0 = fmaf(d, dot_q6_k_unpacked_h2(w, s0, s2, s4, s6, x0 + blk_off, k_v), a0);
                    if (tc > 1u) a1 = fmaf(d, dot_q6_k_unpacked_h2(w, s0, s2, s4, s6, x1 + blk_off, k_v), a1);
                    if (tc > 2u) a2 = fmaf(d, dot_q6_k_unpacked_h2(w, s0, s2, s4, s6, x2 + blk_off, k_v), a2);
                    if (tc > 3u) a3 = fmaf(d, dot_q6_k_unpacked_h2(w, s0, s2, s4, s6, x3 + blk_off, k_v), a3);
                }

                const float d0 = warp_reduce_sum(a0);
                if (d0 > bv0 || (d0 == bv0 && r < bi0)) { bv0 = d0; bi0 = r; }
                if (tc > 1u) { const float d1 = warp_reduce_sum(a1); if (d1 > bv1 || (d1 == bv1 && r < bi1)) { bv1 = d1; bi1 = r; } }
                if (tc > 2u) { const float d2 = warp_reduce_sum(a2); if (d2 > bv2 || (d2 == bv2 && r < bi2)) { bv2 = d2; bi2 = r; } }
                if (tc > 3u) { const float d3 = warp_reduce_sum(a3); if (d3 > bv3 || (d3 == bv3 && r < bi3)) { bv3 = d3; bi3 = r; } }
            }
        } else {
            const float4* x0 = reinterpret_cast<const float4*>(h_final + static_cast<size_t>(t_base) * cols);
            const float4* x1 = (tc > 1u) ? (x0 + cols4) : x0;
            const float4* x2 = (tc > 2u) ? (x0 + 2u * cols4) : x0;
            const float4* x3 = (tc > 3u) ? (x0 + 3u * cols4) : x0;

            for (uint32_t r = blockIdx.x * n_warps + warp; r < rows; r += stride) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t b = blk_lane; b < n_blocks; b += 2u) {
                    const size_t gi = static_cast<size_t>(r) * n_blocks + b;
                    int32_t q1, q2, q3, q4, s0, s2, s4, s6;
                    unpack_q6_k_halfwarp(
                        lm_head.ql + gi * 128u,
                        lm_head.qh + gi * 64u,
                        lm_head.scales + gi * 16u,
                        sub_lane,
                        q1, q2, q3, q4, s0, s2, s4, s6
                    );
                    const float d = __half2float(__ldg(&lm_head.d[gi]));
                    const uint32_t blk_off = b * 64u + half_idx_v * 32u;

                    a0 = fmaf(d, dot_q6_k_unpacked_f32(q1, q2, q3, q4, s0, s2, s4, s6, x0 + blk_off, k_v), a0);
                    if (tc > 1u) a1 = fmaf(d, dot_q6_k_unpacked_f32(q1, q2, q3, q4, s0, s2, s4, s6, x1 + blk_off, k_v), a1);
                    if (tc > 2u) a2 = fmaf(d, dot_q6_k_unpacked_f32(q1, q2, q3, q4, s0, s2, s4, s6, x2 + blk_off, k_v), a2);
                    if (tc > 3u) a3 = fmaf(d, dot_q6_k_unpacked_f32(q1, q2, q3, q4, s0, s2, s4, s6, x3 + blk_off, k_v), a3);
                }
                const float d0 = warp_reduce_sum(a0);
                if (d0 > bv0 || (d0 == bv0 && r < bi0)) { bv0 = d0; bi0 = r; }
                if (tc > 1u) { const float d1 = warp_reduce_sum(a1); if (d1 > bv1 || (d1 == bv1 && r < bi1)) { bv1 = d1; bi1 = r; } }
                if (tc > 2u) { const float d2 = warp_reduce_sum(a2); if (d2 > bv2 || (d2 == bv2 && r < bi2)) { bv2 = d2; bi2 = r; } }
                if (tc > 3u) { const float d3 = warp_reduce_sum(a3); if (d3 > bv3 || (d3 == bv3 && r < bi3)) { bv3 = d3; bi3 = r; } }
            }
        }

        if (lane == 0u) {
            smem_wval[0 * n_warps + warp] = bv0; smem_widx[0 * n_warps + warp] = bi0;
            if (tc > 1u) { smem_wval[1 * n_warps + warp] = bv1; smem_widx[1 * n_warps + warp] = bi1; }
            if (tc > 2u) { smem_wval[2 * n_warps + warp] = bv2; smem_widx[2 * n_warps + warp] = bi2; }
            if (tc > 3u) { smem_wval[3 * n_warps + warp] = bv3; smem_widx[3 * n_warps + warp] = bi3; }
        }
        __syncthreads();

        if (warp == 0u) {
            for (uint32_t ti = 0; ti < tc; ++ti) {
                float bv = (lane < n_warps) ? smem_wval[ti * n_warps + lane] : -INFINITY;
                uint32_t bi = (lane < n_warps) ? smem_widx[ti * n_warps + lane] : 0xFFFFFFFFu;
                warp_argmax(bv, bi);
                if (lane == 0u) {
                    partial_vals[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = bv;
                    partial_idxs[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = bi;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void lm_head_raw_ntok_argmax_stage1_kernel(
    int qtype,
    const uint8_t* __restrict__ data,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict__ h_final,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    __shared__ float smem_wval[8 * 4];
    __shared__ uint32_t smem_widx[8 * 4];

    const size_t row_bytes = raw_quant_row_bytes(qtype, cols);
    const uint32_t stride = gridDim.x * n_warps;

    for (uint32_t t_base = 0; t_base < n_tok; t_base += 8) {
        const uint32_t tc = min(8u, n_tok - t_base);
        float best_v[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint32_t best_i[8] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

        for (uint32_t r = blockIdx.x * n_warps + warp; r < rows; r += stride) {
            const uint8_t* row_ptr = data + static_cast<size_t>(r) * row_bytes;
            for (uint32_t ti = 0; ti < tc; ++ti) {
                const float* xptr = h_final + static_cast<size_t>(t_base + ti) * cols;
                float dot = dot_raw_quant_row_thread(qtype, row_ptr, xptr, cols, lane);
                dot = warp_reduce_sum(dot);
                if (dot > best_v[ti] || (dot == best_v[ti] && r < best_i[ti])) {
                    best_v[ti] = dot;
                    best_i[ti] = r;
                }
            }
        }

        if (lane == 0) {
            for (uint32_t ti = 0; ti < tc; ++ti) {
                smem_wval[ti * n_warps + warp] = best_v[ti];
                smem_widx[ti * n_warps + warp] = best_i[ti];
            }
        }
        __syncthreads();

        if (warp == 0) {
            for (uint32_t ti = 0; ti < tc; ++ti) {
                float bv = (lane < n_warps) ? smem_wval[ti * n_warps + lane] : -INFINITY;
                uint32_t bi = (lane < n_warps) ? smem_widx[ti * n_warps + lane] : 0xFFFFFFFFu;
                warp_argmax(bv, bi);
                if (lane == 0) {
                    partial_vals[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = bv;
                    partial_idxs[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = bi;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void lm_head_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,
    const uint32_t* __restrict__ partial_idxs,
    uint32_t n_groups,
    uint32_t n_tok,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    int update_state
) {
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    __shared__ float smem_val[16];
    __shared__ uint32_t smem_idx[16];

    const float* pvals = partial_vals + static_cast<size_t>(t) * n_groups;
    const uint32_t* pidxs = partial_idxs + static_cast<size_t>(t) * n_groups;

    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = threadIdx.x; i < n_groups; i += blockDim.x) {
        float v = pvals[i];
        uint32_t idx = pidxs[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    warp_argmax(bv, bi);
    if (lane == 0) {
        smem_val[warp] = bv;
        smem_idx[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
        float fbv = (lane < n_warps) ? smem_val[lane] : -INFINITY;
        uint32_t fbi = (lane < n_warps) ? smem_idx[lane] : 0xFFFFFFFFu;
        warp_argmax(fbv, fbi);
        if (lane == 0) {
            out_tokens[t] = fbi;
            if (update_state && t == 0 && state != nullptr) {
                state->out_tok = fbi;
                state->cur_tok = fbi;
                state->cur_pos += 1;
                if (state->chain_len < 64) {
                    state->chain_tokens[state->chain_len++] = fbi;
                }
            }
        }
    }
}

__global__ void lm_head_q6k_logits_kernel(
    CudaPackedQ6KViewD lm_head,
    const float* __restrict__ h_final,
    uint32_t n_tok,
    float softcap,
    float* __restrict__ logits
) {
    extern __shared__ __half2 smem_h2[];
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;

    const uint32_t cols = lm_head.n_cols;
    const uint32_t n_blocks = cols / 256u;
    const float* xptr = h_final + static_cast<size_t>(t) * cols;
    const bool use_smem = (cols <= 23040u);
    if (use_smem) {
        const float4* src4 = reinterpret_cast<const float4*>(xptr);
        uint2* dst2 = reinterpret_cast<uint2*>(smem_h2);
        const uint32_t c4 = cols >> 2;
        for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) {
            const float4 v = __ldg(&src4[i]);
            Half2U32 a, b;
            a.h2 = __floats2half2_rn(v.x, v.y);
            b.h2 = __floats2half2_rn(v.z, v.w);
            dst2[i] = make_uint2(a.u32, b.u32);
        }
        __syncthreads();
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    if (r >= lm_head.n_rows) return;

    const uint32_t blk_lane = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    float acc = 0.0f;
    if (use_smem) {
        const uint2* x2_ptr = reinterpret_cast<const uint2*>(smem_h2);
        for (uint32_t b = blk_lane; b < n_blocks; b += 2u) {
            const size_t gi = static_cast<size_t>(r) * n_blocks + b;
            acc += dot_q6_k_h2_halfwarp(
                lm_head.ql + gi * 128u,
                lm_head.qh + gi * 64u,
                lm_head.scales + gi * 16u,
                __ldg(&lm_head.d[gi]),
                x2_ptr + b * 64u,
                sub_lane
            );
        }
    } else {
        const float4* x4_ptr = reinterpret_cast<const float4*>(xptr);
        for (uint32_t b = blk_lane; b < n_blocks; b += 2u) {
            const size_t gi = static_cast<size_t>(r) * n_blocks + b;
            acc += dot_q6_k_f32_halfwarp(
                lm_head.ql + gi * 128u,
                lm_head.qh + gi * 64u,
                lm_head.scales + gi * 16u,
                __ldg(&lm_head.d[gi]),
                x4_ptr + b * 64u,
                sub_lane
            );
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (softcap > 0.0f) {
            acc = softcap * tanhf(acc / softcap);
        }
        logits[static_cast<size_t>(t) * lm_head.n_rows + r] = acc;
    }
}

__global__ void lm_head_raw_logits_kernel(
    int qtype,
    const uint8_t* __restrict__ data,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict__ h_final,
    uint32_t n_tok,
    float softcap,
    float* __restrict__ logits
) {
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = blockIdx.x * 4 + warp;
    if (t >= n_tok || r >= rows) return;

    const size_t row_bytes = raw_quant_row_bytes(qtype, cols);
    const uint8_t* row_ptr = data + static_cast<size_t>(r) * row_bytes;
    const float* xptr = h_final + static_cast<size_t>(t) * cols;
    float acc = dot_raw_quant_row_thread(qtype, row_ptr, xptr, cols, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (softcap > 0.0f) {
            acc = softcap * tanhf(acc / softcap);
        }
        logits[static_cast<size_t>(t) * rows + r] = acc;
    }
}

extern "C" {

void launch_lm_head_final_norm(
    cudaStream_t stream,
    const float* inp_l,
    const float* output_norm,
    uint32_t d,
    uint32_t n_tok,
    float eps,
    float* h_final
) {
    if (n_tok == 0 || d == 0) return;
    lm_head_final_norm_kernel<<<n_tok, 256, 0, stream>>>(
        inp_l, output_norm, d, n_tok, eps, h_final
    );
}

void launch_lm_head_q6k_argmax(
    cudaStream_t stream,
    CudaPackedQ6KViewD lm_head,
    const float* h_final,
    uint32_t n_tok,
    float* partial_vals,
    uint32_t* partial_idxs,
    uint32_t* out_tokens,
    DeviceStepState* state,
    int update_state
) {
    if (n_tok == 0 || lm_head.n_rows == 0) return;
    const uint32_t n_warps_per_cta = 8u;
    uint32_t n_groups = (lm_head.n_rows + n_warps_per_cta - 1u) / n_warps_per_cta;
    if (n_groups > 2048u) n_groups = 2048u;

    if (n_tok == 1u) {
        const size_t smem_bytes = (lm_head.n_cols <= 23040u)
            ? (static_cast<size_t>(lm_head.n_cols >> 1) * sizeof(__half2))
            : 0u;
        lm_head_q6k_1tok_argmax_stage1_kernel<<<n_groups, 256, smem_bytes, stream>>>(
            lm_head, h_final, partial_vals, partial_idxs
        );
        lm_head_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
            partial_vals, partial_idxs, n_groups, 1u, out_tokens, state, update_state
        );
        return;
    }

    const uint32_t tc = (n_tok < 4u) ? n_tok : 4u;
    const size_t smem_bytes = (tc * lm_head.n_cols <= 23040u)
        ? (static_cast<size_t>(tc) * (lm_head.n_cols >> 1) * sizeof(__half2))
        : 0u;

    lm_head_q6k_ntok_argmax_stage1_kernel<<<n_groups, 256, smem_bytes, stream>>>(
        lm_head, h_final, n_tok, partial_vals, partial_idxs
    );
    lm_head_argmax_stage2_kernel<<<n_tok, 256, 0, stream>>>(
        partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
    );
}

void launch_lm_head_raw_argmax(
    cudaStream_t stream,
    int qtype,
    const uint8_t* data,
    uint32_t rows,
    uint32_t cols,
    const float* h_final,
    uint32_t n_tok,
    float* partial_vals,
    uint32_t* partial_idxs,
    uint32_t* out_tokens,
    DeviceStepState* state,
    int update_state
) {
    if (n_tok == 0 || rows == 0) return;
    uint32_t n_groups = (rows + 3) / 4;
    if (n_groups > 2048) n_groups = 2048;
    lm_head_raw_ntok_argmax_stage1_kernel<<<n_groups, 128, 0, stream>>>(
        qtype, data, rows, cols, h_final, n_tok, partial_vals, partial_idxs
    );
    lm_head_argmax_stage2_kernel<<<n_tok, 256, 0, stream>>>(
        partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
    );
}

void launch_lm_head_q6k_logits(
    cudaStream_t stream,
    CudaPackedQ6KViewD lm_head,
    const float* h_final,
    uint32_t n_tok,
    float softcap,
    float* logits
) {
    if (n_tok == 0 || lm_head.n_rows == 0) return;
    dim3 grid((lm_head.n_rows + 7u) / 8u, n_tok);
    const size_t smem_bytes = (lm_head.n_cols <= 23040u)
        ? (static_cast<size_t>(lm_head.n_cols >> 1) * sizeof(__half2))
        : 0u;
    lm_head_q6k_logits_kernel<<<grid, 256, smem_bytes, stream>>>(lm_head, h_final, n_tok, softcap, logits);
}

void launch_lm_head_raw_logits(
    cudaStream_t stream,
    int qtype,
    const uint8_t* data,
    uint32_t rows,
    uint32_t cols,
    const float* h_final,
    uint32_t n_tok,
    float softcap,
    float* logits
) {
    if (n_tok == 0 || rows == 0) return;
    dim3 grid((rows + 3) / 4, n_tok);
    lm_head_raw_logits_kernel<<<grid, 128, 0, stream>>>(
        qtype, data, rows, cols, h_final, n_tok, softcap, logits
    );
}

} // extern "C"
