#include "common.cuh"

// ---------------------------------------------------------------------------
// Embedding lookup + sqrt(hidden_size) scaling (supports CUDA Graph indirect state)
// ---------------------------------------------------------------------------

__global__ void embed_lookup_scale_q6k_kernel(
    CudaPackedQ6KViewD embd,
    const uint32_t* __restrict__ tok_ids,
    const DeviceStepState* __restrict__ state,
    uint32_t imm_tok_id,
    int indirect,
    float scale,
    float* __restrict__ out
) {
    const uint32_t tok_idx = blockIdx.y;
    const uint32_t tok_id = indirect
        ? state->cur_tok
        : ((tok_ids != nullptr) ? tok_ids[tok_idx] : imm_tok_id);
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t blk_idx = blockIdx.x;
    const uint32_t n_blocks = embd.n_cols / 256;
    if (tok_id >= embd.n_rows || blk_idx >= n_blocks) return;

    float* dst = out + static_cast<size_t>(tok_idx) * embd.n_cols;
    const size_t gi = static_cast<size_t>(tok_id) * n_blocks + blk_idx;
    const uint8_t* ql = embd.ql + gi * 128;
    const uint8_t* qh = embd.qh + gi * 64;
    const int8_t* sc = embd.scales + gi * 16;
    const float d = __half2float(embd.d[gi]) * scale;
    const int is = lane >> 4;
    const uint32_t col_base = blk_idx * 256;

#pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int n = half_idx * 128;
        const uint8_t* ql_p = ql + half_idx * 64;
        const uint8_t* qh_p = qh + half_idx * 32;
        const int8_t* sc_p = sc + half_idx * 8;
        const uint8_t h = qh_p[lane];
        const uint8_t lo0 = ql_p[lane];
        const uint8_t lo1 = ql_p[lane + 32];
        const int q1 = static_cast<int>((lo0 & 0x0F) | ((h & 0x03) << 4)) - 32;
        const int q2 = static_cast<int>((lo1 & 0x0F) | (((h >> 2) & 0x03) << 4)) - 32;
        const int q3 = static_cast<int>((lo0 >> 4) | (((h >> 4) & 0x03) << 4)) - 32;
        const int q4 = static_cast<int>((lo1 >> 4) | (((h >> 6) & 0x03) << 4)) - 32;
        dst[col_base + n + lane]      = d * static_cast<float>(sc_p[is])     * static_cast<float>(q1);
        dst[col_base + n + lane + 32] = d * static_cast<float>(sc_p[is + 2]) * static_cast<float>(q2);
        dst[col_base + n + lane + 64] = d * static_cast<float>(sc_p[is + 4]) * static_cast<float>(q3);
        dst[col_base + n + lane + 96] = d * static_cast<float>(sc_p[is + 6]) * static_cast<float>(q4);
    }
}

__global__ void embed_lookup_scale_raw_kernel(
    int qtype,
    const uint8_t* __restrict__ raw_embd,
    uint32_t vocab_size,
    uint32_t d,
    const uint32_t* __restrict__ tok_ids,
    const DeviceStepState* __restrict__ state,
    int indirect,
    float scale,
    float* __restrict__ out
) {
    const uint32_t tok_idx = blockIdx.y;
    const uint32_t tok_id = indirect ? state->cur_tok : tok_ids[tok_idx];
    if (tok_id >= vocab_size) return;

    const size_t row_bytes = raw_quant_row_bytes(qtype, d);
    const uint8_t* row = raw_embd + static_cast<size_t>(tok_id) * row_bytes;
    float* dst = out + static_cast<size_t>(tok_idx) * d;
    const uint32_t elem = blockIdx.x * blockDim.x + threadIdx.x;

    if (qtype == LOOPY_QTYPE_F32) {
        if (elem < d) {
            const float* w = reinterpret_cast<const float*>(row);
            dst[elem] = w[elem] * scale;
        }
    } else if (qtype == LOOPY_QTYPE_F16) {
        if (elem < d) {
            const __half* w = reinterpret_cast<const __half*>(row);
            dst[elem] = __half2float(w[elem]) * scale;
        }
    } else if (qtype == LOOPY_QTYPE_BF16) {
        if (elem < d) {
            const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
            uint32_t bits = static_cast<uint32_t>(w[elem]) << 16;
            float wf;
            memcpy(&wf, &bits, sizeof(float));
            dst[elem] = wf * scale;
        }
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t blk = elem / 32;
        const uint32_t j = elem & 31;
        if (blk < d / 32) {
            const uint8_t* b = row + static_cast<size_t>(blk) * 18;
            __half dh;
            memcpy(&dh, b, 2);
            const float sc = __half2float(dh) * scale;
            const uint8_t byte = b[2 + (j & 15)];
            const int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
            dst[elem] = static_cast<float>(q - 8) * sc;
        }
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t blk = elem / 32;
        const uint32_t j = elem & 31;
        if (blk < d / 32) {
            const uint8_t* b = row + static_cast<size_t>(blk) * 34;
            __half dh;
            memcpy(&dh, b, 2);
            const float sc = __half2float(dh) * scale;
            const int8_t q = static_cast<int8_t>(b[2 + j]);
            dst[elem] = static_cast<float>(q) * sc;
        }
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        // 1 block of 256 per CUDA block with 32 threads.
        const uint32_t b = blockIdx.x;
        const uint32_t lane = threadIdx.x;
        if (b < d / 256 && lane < 32) {
            const uint8_t* blk = row + static_cast<size_t>(b) * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            __half dh;
            memcpy(&dh, blk + 208, 2);
            const float dv = __half2float(dh) * scale;
            const int is = lane >> 4;
            const uint32_t base = b * 256;
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const int n = half_idx * 128;
                const uint8_t* ql_p = ql + half_idx * 64;
                const uint8_t* qh_p = qh + half_idx * 32;
                const int8_t* sc_p = sc + half_idx * 8;
                uint8_t h = qh_p[lane];
                uint8_t lo0 = ql_p[lane];
                uint8_t lo1 = ql_p[lane + 32];
                int q1 = static_cast<int>((lo0 & 0x0F) | ((h & 0x03) << 4)) - 32;
                int q2 = static_cast<int>((lo1 & 0x0F) | (((h >> 2) & 0x03) << 4)) - 32;
                int q3 = static_cast<int>((lo0 >> 4) | (((h >> 4) & 0x03) << 4)) - 32;
                int q4 = static_cast<int>((lo1 >> 4) | (((h >> 6) & 0x03) << 4)) - 32;
                dst[base + n + lane]      = dv * static_cast<float>(sc_p[is])     * static_cast<float>(q1);
                dst[base + n + lane + 32] = dv * static_cast<float>(sc_p[is + 2]) * static_cast<float>(q2);
                dst[base + n + lane + 64] = dv * static_cast<float>(sc_p[is + 4]) * static_cast<float>(q3);
                dst[base + n + lane + 96] = dv * static_cast<float>(sc_p[is + 6]) * static_cast<float>(q4);
            }
        }
    } else if (qtype == LOOPY_QTYPE_Q2_K) {
        const uint32_t b = blockIdx.x;
        const uint32_t lane = threadIdx.x;
        if (b < d / 256 && lane < 32) {
            const uint8_t* blk = row + static_cast<size_t>(b) * 84;
            const uint8_t* scales = blk;
            const uint8_t* qs = blk + 16;
            __half dh, dmh;
            memcpy(&dh, blk + 80, 2);
            memcpy(&dmh, blk + 82, 2);
            const float dv = __half2float(dh);
            const float dmin = __half2float(dmh);
            const uint32_t base = b * 256;
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t* q = qs + half_idx * 32;
                int is = half_idx * 8;
                for (int g = 0; g < 4; ++g) {
                    int shift = g * 2;
                    uint8_t sc0 = scales[is++];
                    float dl0 = dv * static_cast<float>(sc0 & 0x0F);
                    float ml0 = dmin * static_cast<float>(sc0 >> 4);
                    uint8_t sc1 = scales[is++];
                    float dl1 = dv * static_cast<float>(sc1 & 0x0F);
                    float ml1 = dmin * static_cast<float>(sc1 >> 4);
                    uint32_t pos = base + half_idx * 128 + g * 32 + lane;
                    if (lane < 16) {
                        dst[pos] = (dl0 * static_cast<float>((q[lane] >> shift) & 3) - ml0) * scale;
                    } else {
                        dst[pos] = (dl1 * static_cast<float>((q[lane] >> shift) & 3) - ml1) * scale;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused RMSNorm + Packed QKV / QK GEMV (single-token bandwidth-saturated)
// ---------------------------------------------------------------------------

__global__ void fused_rmsnorm_qkv_q4_kernel(
    const float* __restrict__ inp_l,
    const float* __restrict__ attn_norm,
    float eps,
    CudaPackedQ4ViewD w_qkv,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out
) {
    extern __shared__ __half2 smem_h2[];
    __shared__ float smem_warp[8];
    const uint32_t d = w_qkv.n_cols;
    const uint32_t d4 = d >> 2;
    const uint32_t n_blocks = d / 32u;

    // 1. Cooperative exact IEEE FP32 RMSNorm into __half2 SMEM (5.6 KB for d=2816).
    const float4* inp4 = reinterpret_cast<const float4*>(inp_l);
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 x = __ldg(&inp4[i]);
        sum_sq = fmaf(x.x, x.x, sum_sq);
        sum_sq = fmaf(x.y, x.y, sum_sq);
        sum_sq = fmaf(x.z, x.z, sum_sq);
        sum_sq = fmaf(x.w, x.w, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq, smem_warp);
    const float inv_rms = rsqrtf((sum_sq / static_cast<float>(d)) + eps);
    const float4* norm4 = (attn_norm != nullptr) ? reinterpret_cast<const float4*>(attn_norm) : nullptr;
    uint2* smem_u2 = reinterpret_cast<uint2*>(smem_h2);
    for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 x = __ldg(&inp4[i]);
        const float4 w = (norm4 != nullptr) ? __ldg(&norm4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(x.x * inv_rms * w.x, x.y * inv_rms * w.y);
        h1.h2 = __floats2half2_rn(x.z * inv_rms * w.z, x.w * inv_rms * w.w);
        smem_u2[i] = make_uint2(h0.u32, h1.u32);
    }
    __syncthreads();

    // 2. GEMV: 1 warp per output row (4 or 8 warps per CTA), uint4 SMEM + 2-way __hfma2 -> FP32.
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t row = blockIdx.x * n_warps + warp;
    const uint32_t total_rows = q_dim + k_dim + v_dim;
    if (row >= total_rows) return;

    const size_t row_off = static_cast<size_t>(row) * n_blocks;
    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        const size_t bi = row_off + b;
        acc += dot_cuda_q4_block_smem_h2(__ldg(&w_qkv.qs[bi]), __ldg(&w_qkv.scales[bi]), smem_h2 + b * 16u);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (row < q_dim) {
            q_out[row] = acc;
        } else if (row < q_dim + k_dim) {
            k_out[row - q_dim] = acc;
        } else {
            v_out[row - q_dim - k_dim] = acc;
        }
    }
}

__device__ __forceinline__ float dot_cuda_q4_block_ldca_h2(
    uint4 qv,
    __half d_h,
    const float* x_blk
) {
    const float4* x4 = reinterpret_cast<const float4*>(x_blk);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w = ws[g];
        const float4 v0 = loopy_ld_act(&x4[g * 2]);
        const float4 v1 = loopy_ld_act(&x4[g * 2 + 1]);
        const float2 p0 = __half22float2(lop3_unpack_q4_pair_bias(w));
        const float2 p1 = __half22float2(lop3_unpack_q4_pair_bias(w >> 4));
        const float2 p2 = __half22float2(lop3_unpack_q4_pair_bias(w >> 8));
        const float2 p3 = __half22float2(lop3_unpack_q4_pair_bias(w >> 12));
        acc0 = fmaf(p0.x, v0.x, acc0);
        acc1 = fmaf(p0.y, v0.y, acc1);
        acc2 = fmaf(p1.x, v0.z, acc2);
        acc3 = fmaf(p1.y, v0.w, acc3);
        acc0 = fmaf(p2.x, v1.x, acc0);
        acc1 = fmaf(p2.y, v1.y, acc1);
        acc2 = fmaf(p3.x, v1.z, acc2);
        acc3 = fmaf(p3.y, v1.w, acc3);
    }
    return __half2float(d_h) * ((acc0 + acc1) + (acc2 + acc3));
}

// Generic Packed Q4_0 GEMV (4 or 8 warps/CTA, __half2 SMEM + 2-way __hfma2 -> FP32 when cols <= 23040).
__global__ void gemv_q4_packed_kernel(
    CudaPackedQ4ViewD w,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ __half2 smem_h2[];
    const uint32_t cols = w.n_cols;
    const uint32_t n_blocks = cols / 32u;
    const uint32_t use_smem = (cols <= 23040u) ? 1u : 0u;
    if (use_smem) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        uint2* smem_u2 = reinterpret_cast<uint2*>(smem_h2);
        const uint32_t c4 = cols >> 2;
        for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) {
            const float4 v = loopy_ld_act(&x4[i]);
            Half2U32 h0, h1;
            h0.h2 = __floats2half2_rn(v.x, v.y);
            h1.h2 = __floats2half2_rn(v.z, v.w);
            smem_u2[i] = make_uint2(h0.u32, h1.u32);
        }
        __syncthreads();
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t row = blockIdx.x * n_warps + warp;
    if (row >= w.n_rows) return;

    const size_t row_off = static_cast<size_t>(row) * n_blocks;
    const uint4* w_qs = w.qs;
    const __half* w_scales = w.scales;

    float acc = 0.0f;
    if (use_smem) {
        for (uint32_t b = lane; b < n_blocks; b += 32u) {
            const size_t bi = row_off + b;
            acc += dot_cuda_q4_block_smem_h2(__ldg(&w_qs[bi]), __ldg(&w_scales[bi]), smem_h2 + b * 16u);
        }
    } else {
        for (uint32_t b = lane; b < n_blocks; b += 32u) {
            const size_t bi = row_off + b;
            acc += dot_cuda_q4_block_ldca_h2(__ldg(&w_qs[bi]), __ldg(&w_scales[bi]), x + b * 32u);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        out[row] = acc;
    }
}

// Raw GGUF fallback GEMV (`4 warps/CTA`, works for all GGML types & `--no-pack`).
__global__ void gemv_raw_kernel(
    int qtype,
    const uint8_t* __restrict__ data,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    const uint32_t use_smem = (cols <= 8192) ? 1u : 0u;
    if (use_smem) {
        for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
            smem[i] = __ldg(&x[i]);
        }
        __syncthreads();
    }

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const size_t row_bytes = raw_quant_row_bytes(qtype, cols);
    const uint8_t* row_ptr = data + static_cast<size_t>(row) * row_bytes;
    const float* x_ptr = use_smem ? smem : x;

    float acc = dot_raw_quant_row_thread(qtype, row_ptr, x_ptr, cols, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

// ---------------------------------------------------------------------------
// Standalone RMSNorm kernels (supports multi-token gridDim.y = n_tok)
// ---------------------------------------------------------------------------

__global__ void rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    uint32_t d,
    float eps,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    const uint32_t t = blockIdx.y;
    const float* xr = x + static_cast<size_t>(t) * d;
    float* orow = out + static_cast<size_t>(t) * d;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        float v = __ldg(&xr[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf((sum_sq / static_cast<float>(d)) + eps);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        float w = (weight != nullptr) ? __ldg(&weight[i]) : 1.0f;
        orow[i] = __ldg(&xr[i]) * inv_rms * w;
    }
}

// ---------------------------------------------------------------------------
// Fused Post-Attention Preparation (attn_out, ffn_in, x_moe, tmp_router)
// Supports multi-token (`gridDim.x = n_tok`, 1 CTA per token).
// ---------------------------------------------------------------------------

__global__ void fused_post_attn_prep_kernel(
    const float* __restrict__ attn_proj_out,
    const float* __restrict__ inp_l,
    const float* __restrict__ post_attention_norm,
    const float* __restrict__ ffn_norm,
    const float* __restrict__ pre_ffw_norm_2,
    const float* __restrict__ gate_inp_scale,
    uint32_t d,
    float eps,
    int is_moe,
    float* __restrict__ attn_out,
    float* __restrict__ ffn_in,
    float* __restrict__ x_moe,
    float* __restrict__ tmp_router
) {
    extern __shared__ float smem[];
    const uint32_t t = blockIdx.x;
    const size_t off = static_cast<size_t>(t) * d;
    float* smem_a = smem;
    float* smem_warp = smem + d;

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const float4* proj4 = reinterpret_cast<const float4*>(attn_proj_out + off);
        const float4* inp4 = reinterpret_cast<const float4*>(inp_l + off);
        const float4* pan4 = (post_attention_norm != nullptr) ? reinterpret_cast<const float4*>(post_attention_norm) : nullptr;
        const float4* fn4 = (ffn_norm != nullptr) ? reinterpret_cast<const float4*>(ffn_norm) : nullptr;
        const float4* m2n4 = (pre_ffw_norm_2 != nullptr) ? reinterpret_cast<const float4*>(pre_ffw_norm_2) : nullptr;
        const float4* rsc4 = (gate_inp_scale != nullptr) ? reinterpret_cast<const float4*>(gate_inp_scale) : nullptr;
        float4* smem_a4 = reinterpret_cast<float4*>(smem_a);
        float4* ao4 = reinterpret_cast<float4*>(attn_out + off);
        float4* fi4 = reinterpret_cast<float4*>(ffn_in + off);
        float4* xm4 = is_moe ? reinterpret_cast<float4*>(x_moe + off) : nullptr;
        float4* tr4 = is_moe ? reinterpret_cast<float4*>(tmp_router + off) : nullptr;

        float sum_proj = 0.0f;
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 p = __ldg(&proj4[i]);
            sum_proj = fmaf(p.x, p.x, sum_proj);
            sum_proj = fmaf(p.y, p.y, sum_proj);
            sum_proj = fmaf(p.z, p.z, sum_proj);
            sum_proj = fmaf(p.w, p.w, sum_proj);
        }
        sum_proj = block_reduce_sum(sum_proj, smem_warp);
        const float inv_proj = rsqrtf((sum_proj / static_cast<float>(d)) + eps);

        float sum_a = 0.0f;
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 p = __ldg(&proj4[i]);
            const float4 pw = (pan4 != nullptr) ? __ldg(&pan4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 r = __ldg(&inp4[i]);
            const float4 a = make_float4(
                p.x * inv_proj * pw.x + r.x,
                p.y * inv_proj * pw.y + r.y,
                p.z * inv_proj * pw.z + r.z,
                p.w * inv_proj * pw.w + r.w
            );
            smem_a4[i] = a;
            ao4[i] = a;
            sum_a = fmaf(a.x, a.x, sum_a);
            sum_a = fmaf(a.y, a.y, sum_a);
            sum_a = fmaf(a.z, a.z, sum_a);
            sum_a = fmaf(a.w, a.w, sum_a);
        }
        sum_a = block_reduce_sum(sum_a, smem_warp);
        const float inv_a = rsqrtf((sum_a / static_cast<float>(d)) + eps);
        const float inv_sqrt_d = rsqrtf(static_cast<float>(d));

        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 a = smem_a4[i];
            const float4 nw = (fn4 != nullptr) ? __ldg(&fn4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            fi4[i] = make_float4(
                a.x * inv_a * nw.x,
                a.y * inv_a * nw.y,
                a.z * inv_a * nw.z,
                a.w * inv_a * nw.w
            );
            if (is_moe) {
                const float4 m2w = (m2n4 != nullptr) ? __ldg(&m2n4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                xm4[i] = make_float4(
                    a.x * inv_a * m2w.x,
                    a.y * inv_a * m2w.y,
                    a.z * inv_a * m2w.z,
                    a.w * inv_a * m2w.w
                );
                const float4 rsc = (rsc4 != nullptr) ? __ldg(&rsc4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                tr4[i] = make_float4(
                    a.x * inv_a * inv_sqrt_d * rsc.x,
                    a.y * inv_a * inv_sqrt_d * rsc.y,
                    a.z * inv_a * inv_sqrt_d * rsc.z,
                    a.w * inv_a * inv_sqrt_d * rsc.w
                );
            }
        }
        return;
    }

    // Scalar fallback when d % 4 != 0.
    float sum_proj = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        float p = __ldg(&attn_proj_out[off + i]);
        sum_proj = fmaf(p, p, sum_proj);
    }
    sum_proj = block_reduce_sum(sum_proj, smem_warp);
    const float inv_proj = rsqrtf((sum_proj / static_cast<float>(d)) + eps);

    float sum_a = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        float p = __ldg(&attn_proj_out[off + i]);
        float pw = (post_attention_norm != nullptr) ? __ldg(&post_attention_norm[i]) : 1.0f;
        float r = __ldg(&inp_l[off + i]);
        float a = p * inv_proj * pw + r;
        smem_a[i] = a;
        attn_out[off + i] = a;
        sum_a = fmaf(a, a, sum_a);
    }
    sum_a = block_reduce_sum(sum_a, smem_warp);
    const float inv_a = rsqrtf((sum_a / static_cast<float>(d)) + eps);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(d));

    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        float a = smem_a[i];
        float nw = (ffn_norm != nullptr) ? __ldg(&ffn_norm[i]) : 1.0f;
        ffn_in[off + i] = a * inv_a * nw;
        if (is_moe) {
            float m2w = (pre_ffw_norm_2 != nullptr) ? __ldg(&pre_ffw_norm_2[i]) : 1.0f;
            x_moe[off + i] = a * inv_a * m2w;
            float rsc = (gate_inp_scale != nullptr) ? __ldg(&gate_inp_scale[i]) : 1.0f;
            tmp_router[off + i] = a * inv_a * inv_sqrt_d * rsc;
        }
    }
}

// ---------------------------------------------------------------------------
// Router GEMV + Softmax + Top-K (supports multi-token gridDim.y = n_tok)
// ---------------------------------------------------------------------------

// Fused single-token Router GEMV (FP16) + Softmax + Top-K in ONE CTA (256 threads = 8 warps).
// Eliminates global router_logits roundtrip and second kernel launch!
__global__ void router_f16_gemv_softmax_topk_1tok_kernel(
    const __half* __restrict__ gate_inp_f16,
    const float* __restrict__ down_exps_scale,
    const float* __restrict__ tmp_router,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t d,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights
) {
    extern __shared__ __half2 smem_r_h2[];
    __shared__ float smem_logits[LOOPY_MOE_MAX_EXPERTS];
    __shared__ float smem_warp[8];
    __shared__ uint32_t smem_idx[8];
    __shared__ int32_t smem_sel_idx[LOOPY_MOE_MAX_TOP_K];
    __shared__ float smem_sel_prob[LOOPY_MOE_MAX_TOP_K];

    const uint32_t tid = threadIdx.x;
    const uint32_t d2 = d >> 1;
    const float2* x2 = reinterpret_cast<const float2*>(tmp_router);
    for (uint32_t i = tid; i < d2; i += blockDim.x) {
        float2 v = __ldg(&x2[i]);
        smem_r_h2[i] = __floats2half2_rn(v.x, v.y);
    }
    __syncthreads();

    const uint32_t lane = tid & 31;
    const uint32_t warp = tid >> 5;
    const uint32_t n_warps = blockDim.x >> 5;

    for (uint32_t e = warp; e < n_experts; e += n_warps) {
        const __half2* row2 = reinterpret_cast<const __half2*>(gate_inp_f16 + static_cast<size_t>(e) * d);
        float acc = 0.0f;
        for (uint32_t i = lane; i < d2; i += 32) {
            float2 w2 = __half22float2(__ldg(&row2[i]));
            float2 xv = __half22float2(smem_r_h2[i]);
            acc = fmaf(w2.x, xv.x, fmaf(w2.y, xv.y, acc));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            smem_logits[e] = acc;
        }
    }
    __syncthreads();

    float val = (tid < n_experts) ? smem_logits[tid] : -INFINITY;
    float max_v = block_reduce_max(val, smem_warp);
    float ev = (tid < n_experts) ? expf(val - max_v) : 0.0f;
    float sum_exp = block_reduce_sum(ev, smem_warp);
    float prob = (tid < n_experts && sum_exp > 0.0f) ? (ev / sum_exp) : 0.0f;
    if (tid < LOOPY_MOE_MAX_EXPERTS) {
        smem_logits[tid] = (tid < n_experts) ? prob : -1.0f;
    }
    __syncthreads();

    for (uint32_t s = 0; s < top_k; ++s) {
        float p_cur = (tid < n_experts) ? smem_logits[tid] : -1.0f;
        uint32_t i_cur = (tid < n_experts) ? tid : 0xFFFFFFFFu;
        warp_argmax(p_cur, i_cur);
        if (lane == 0) {
            smem_warp[warp] = p_cur;
            smem_idx[warp] = i_cur;
        }
        __syncthreads();
        if (warp == 0) {
            float bw = (lane < n_warps) ? smem_warp[lane] : -1.0f;
            uint32_t bi = (lane < n_warps) ? smem_idx[lane] : 0xFFFFFFFFu;
            warp_argmax(bw, bi);
            if (lane == 0) {
                smem_sel_idx[s] = static_cast<int32_t>(bi);
                smem_sel_prob[s] = bw;
                if (bi < LOOPY_MOE_MAX_EXPERTS) {
                    smem_logits[bi] = -1.0f;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_top = 0.0f;
        for (uint32_t s = 0; s < top_k; ++s) {
            sum_top += fmaxf(smem_sel_prob[s], 0.0f);
        }
        const float denom = fmaxf(sum_top, LOOPY_MOE_RENORM_EPS);
        for (uint32_t s = 0; s < top_k; ++s) {
            int32_t eid = smem_sel_idx[s];
            float p = fmaxf(smem_sel_prob[s], 0.0f);
            float sc = (down_exps_scale != nullptr && eid >= 0) ? down_exps_scale[eid] : 1.0f;
            topk_experts[s] = eid;
            topk_weights[s] = (p / denom) * sc;
        }
    }
}

__global__ void router_gemv_f16_kernel(
    const __half* __restrict__ gate_inp_f16,
    const float* __restrict__ tmp_router,
    uint32_t n_experts,
    uint32_t d,
    float* __restrict__ router_logits
) {
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t e = blockIdx.x * n_warps + warp;
    if (e >= n_experts) return;

    const __half* row = gate_inp_f16 + static_cast<size_t>(e) * d;
    const float* x = tmp_router + static_cast<size_t>(t) * d;
    float acc = 0.0f;
    if ((d & 7u) == 0u) {
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const uint32_t d8 = d >> 3;
        for (uint32_t i = lane; i < d8; i += 32u) {
            const uint4 wv = __ldg(&row8[i]);
            const float4 xa = __ldg(&x4[i * 2u]);
            const float4 xb = __ldg(&x4[i * 2u + 1u]);
            Half2U32 h0, h1, h2, h3;
            h0.u32 = wv.x;
            h1.u32 = wv.y;
            h2.u32 = wv.z;
            h3.u32 = wv.w;
            const float2 w0 = __half22float2(h0.h2);
            const float2 w1 = __half22float2(h1.h2);
            const float2 w2 = __half22float2(h2.h2);
            const float2 w3 = __half22float2(h3.h2);
            acc = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, acc));
            acc = fmaf(w1.x, xa.z, fmaf(w1.y, xa.w, acc));
            acc = fmaf(w2.x, xb.x, fmaf(w2.y, xb.y, acc));
            acc = fmaf(w3.x, xb.z, fmaf(w3.y, xb.w, acc));
        }
    } else {
        for (uint32_t i = lane; i < d; i += 32u) {
            acc = fmaf(__half2float(__ldg(&row[i])), __ldg(&x[i]), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        router_logits[static_cast<size_t>(t) * n_experts + e] = acc;
    }
}

__global__ void router_gemv_raw_kernel(
    int qtype,
    const uint8_t* __restrict__ gate_inp_raw,
    const float* __restrict__ tmp_router,
    uint32_t n_experts,
    uint32_t d,
    float* __restrict__ router_logits
) {
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t e = blockIdx.x * 4 + warp;
    if (e >= n_experts) return;

    const size_t row_bytes = raw_quant_row_bytes(qtype, d);
    const uint8_t* row_ptr = gate_inp_raw + static_cast<size_t>(e) * row_bytes;
    const float* x = tmp_router + static_cast<size_t>(t) * d;
    float acc = dot_raw_quant_row_thread(qtype, row_ptr, x, d, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        router_logits[static_cast<size_t>(t) * n_experts + e] = acc;
    }
}

__global__ void router_softmax_topk_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ down_exps_scale,
    uint32_t n_experts,
    uint32_t top_k,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights
) {
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ float smem_probs[LOOPY_MOE_MAX_EXPERTS];
    __shared__ float smem_warp[8];
    __shared__ uint32_t smem_idx[8];
    __shared__ int32_t smem_sel_idx[LOOPY_MOE_MAX_TOP_K];
    __shared__ float smem_sel_prob[LOOPY_MOE_MAX_TOP_K];

    const float* logits = router_logits + static_cast<size_t>(t) * n_experts;
    float val = (tid < n_experts) ? logits[tid] : -INFINITY;
    float max_v = block_reduce_max(val, smem_warp);

    float e = (tid < n_experts) ? expf(val - max_v) : 0.0f;
    float sum_exp = block_reduce_sum(e, smem_warp);
    float prob = (tid < n_experts && sum_exp > 0.0f) ? (e / sum_exp) : 0.0f;
    if (tid < LOOPY_MOE_MAX_EXPERTS) {
        smem_probs[tid] = (tid < n_experts) ? prob : -1.0f;
    }
    __syncthreads();

    const uint32_t lane = tid & 31;
    const uint32_t warp = tid >> 5;
    const uint32_t n_warps = (blockDim.x + 31) >> 5;

    for (uint32_t s = 0; s < top_k; ++s) {
        float p_cur = (tid < n_experts) ? smem_probs[tid] : -1.0f;
        uint32_t i_cur = (tid < n_experts) ? tid : 0xFFFFFFFFu;
        warp_argmax(p_cur, i_cur);
        if (lane == 0) {
            smem_warp[warp] = p_cur;
            smem_idx[warp] = i_cur;
        }
        __syncthreads();
        if (warp == 0) {
            float bw = (lane < n_warps) ? smem_warp[lane] : -1.0f;
            uint32_t bi = (lane < n_warps) ? smem_idx[lane] : 0xFFFFFFFFu;
            warp_argmax(bw, bi);
            if (lane == 0) {
                smem_sel_idx[s] = static_cast<int32_t>(bi);
                smem_sel_prob[s] = bw;
                if (bi < LOOPY_MOE_MAX_EXPERTS) {
                    smem_probs[bi] = -1.0f;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_top = 0.0f;
        for (uint32_t s = 0; s < top_k; ++s) {
            sum_top += fmaxf(smem_sel_prob[s], 0.0f);
        }
        const float denom = fmaxf(sum_top, LOOPY_MOE_RENORM_EPS);
        int32_t* out_e = topk_experts + static_cast<size_t>(t) * top_k;
        float* out_w = topk_weights + static_cast<size_t>(t) * top_k;
        for (uint32_t s = 0; s < top_k; ++s) {
            int32_t eid = smem_sel_idx[s];
            float p = fmaxf(smem_sel_prob[s], 0.0f);
            float sc = (down_exps_scale != nullptr && eid >= 0) ? down_exps_scale[eid] : 1.0f;
            out_e[s] = eid;
            out_w[s] = (p / denom) * sc;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Shared MLP + Top-K MoE Gate/Up/GeGLU (`single-token` packed Q4_0)
// ---------------------------------------------------------------------------

__global__ void fused_shared_and_moe_gate_up_geglu_q4_kernel(
    const float* __restrict__ ffn_in,
    const float* __restrict__ x_moe,
    CudaPackedQ4ViewD shared_gate_up,  // [2 * ff, d]
    uint32_t ff,
    const uint4* __restrict__ moe_gate_qs,
    const __half* __restrict__ moe_gate_scales,
    const uint4* __restrict__ moe_up_qs,
    const __half* __restrict__ moe_up_scales,
    uint32_t moe_ff,
    uint32_t d,
    uint32_t top_k,
    const int32_t* __restrict__ topk_experts,
    float* __restrict__ mlp_inter,
    float* __restrict__ moe_inter
) {
    extern __shared__ __half2 smem_h2[];
    const uint32_t shared_ctas = (ff + 7u) / 8u;
    const uint32_t is_shared = (blockIdx.x < shared_ctas) ? 1u : 0u;
    const uint32_t d_blocks = d / 32u;
    const uint32_t d4 = d >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(is_shared ? ffn_in : x_moe);
    uint2* smem_u2 = reinterpret_cast<uint2*>(smem_h2);
    for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 v = __ldg(&src4[i]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(v.x, v.y);
        h1.h2 = __floats2half2_rn(v.z, v.w);
        smem_u2[i] = make_uint2(h0.u32, h1.u32);
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;

    if (is_shared) {
        const uint32_t r = blockIdx.x * 8u + warp;
        if (r >= ff) return;
        const size_t gate_off = static_cast<size_t>(r) * d_blocks;
        const size_t up_off = static_cast<size_t>(ff + r) * d_blocks;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint32_t b = lane; b < d_blocks; b += 32u) {
            dot_cuda_q4_block_smem_h2_dual(
                __ldg(&shared_gate_up.qs[gate_off + b]), __ldg(&shared_gate_up.scales[gate_off + b]),
                __ldg(&shared_gate_up.qs[up_off + b]),   __ldg(&shared_gate_up.scales[up_off + b]),
                smem_h2 + b * 16u, acc_g, acc_u
            );
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            mlp_inter[r] = gelu_tanh_f32(acc_g) * acc_u;
        }
    } else {
        const uint32_t moe_r = (blockIdx.x - shared_ctas) * 8u + warp;
        if (moe_r >= top_k * moe_ff) return;
        const uint32_t slot = moe_r / moe_ff;
        const uint32_t local_r = moe_r - slot * moe_ff;
        const uint32_t exp_id = static_cast<uint32_t>(topk_experts[slot]);
        const size_t exp_stride = static_cast<size_t>(moe_ff) * d_blocks;
        const size_t row_off = static_cast<size_t>(exp_id) * exp_stride + static_cast<size_t>(local_r) * d_blocks;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint32_t b = lane; b < d_blocks; b += 32u) {
            dot_cuda_q4_block_smem_h2_dual(
                __ldg(&moe_gate_qs[row_off + b]), __ldg(&moe_gate_scales[row_off + b]),
                __ldg(&moe_up_qs[row_off + b]),   __ldg(&moe_up_scales[row_off + b]),
                smem_h2 + b * 16u, acc_g, acc_u
            );
        }
        acc_g = warp_reduce_sum(acc_g);
        acc_u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            moe_inter[moe_r] = gelu_tanh_f32(acc_g) * acc_u;
        }
    }
}

// Separate dense Gate/Up/GeGLU kernel (`8 warps/CTA`, __half2 SMEM + dual __hfma2 -> FP32).
__global__ void dense_mlp_gate_up_geglu_q4_kernel(
    const float* __restrict__ x,
    CudaPackedQ4ViewD gate,
    CudaPackedQ4ViewD up,
    uint32_t ff,
    uint32_t d,
    float* __restrict__ out
) {
    extern __shared__ __half2 smem_h2[];
    const uint32_t d_blocks = d / 32u;
    const uint32_t d4 = d >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint2* smem_u2 = reinterpret_cast<uint2*>(smem_h2);
    for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 v = __ldg(&x4[i]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(v.x, v.y);
        h1.h2 = __floats2half2_rn(v.z, v.w);
        smem_u2[i] = make_uint2(h0.u32, h1.u32);
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = blockIdx.x * 8u + warp;
    if (r >= ff) return;

    const size_t row_off = static_cast<size_t>(r) * d_blocks;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = lane; b < d_blocks; b += 32u) {
        dot_cuda_q4_block_smem_h2_dual(
            __ldg(&gate.qs[row_off + b]), __ldg(&gate.scales[row_off + b]),
            __ldg(&up.qs[row_off + b]),   __ldg(&up.scales[row_off + b]),
            smem_h2 + b * 16u, acc_g, acc_u
        );
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        out[r] = gelu_tanh_f32(acc_g) * acc_u;
    }
}

// ---------------------------------------------------------------------------
// Fused Shared MLP Down + Weighted Top-K Expert Down Reduction
// Launch with gridDim.x = (d + 3) / 4, blockDim.x = 256 (8 warps/CTA = 4 rows/CTA, 2 warps/row).
// Stages mlp_inter (4.2 KB) + moe_inter (11.3 KB) in 15.5 KB __half2 SMEM (6 CTAs/SM = 100%
// occupancy!) with exact power-of-2 pre-scale (0.25f / 4.0f -> overflow-proof up to |x|<16376)
// and per-group 2-term __hfma2 -> FP32 accumulation + flattened 64-thread loops per row.
// ---------------------------------------------------------------------------

__global__ void fused_shared_and_moe_down_q4_kernel(
    const float* __restrict__ mlp_inter,
    const float* __restrict__ moe_inter,
    CudaPackedQ4ViewD shared_down,
    const uint4* __restrict__ moe_down_qs,
    const __half* __restrict__ moe_down_scales,
    uint32_t d,
    uint32_t ff,
    uint32_t moe_ff,
    uint32_t top_k,
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    float* __restrict__ mlp_down,
    float* __restrict__ moe_acc
) {
    extern __shared__ __half2 smem_h2[];
    __shared__ int32_t smem_exp[LOOPY_MOE_MAX_TOP_K];
    __shared__ float smem_w[LOOPY_MOE_MAX_TOP_K];
    __shared__ float smem_sh_part[4][2];
    __shared__ float smem_moe_part[4][2];

    const uint32_t nb_shared = ff / 32u;
    const uint32_t nb_moe = moe_ff / 32u;
    const uint32_t total_moe_blocks = top_k * nb_moe;
    const uint32_t total_floats = ff + top_k * moe_ff;
    const bool use_smem = (total_floats <= 23040u);

    if (threadIdx.x < top_k) {
        smem_exp[threadIdx.x] = topk_experts[threadIdx.x];
        smem_w[threadIdx.x] = topk_weights[threadIdx.x];
    }
    if (use_smem) {
        const float4* mlp4 = reinterpret_cast<const float4*>(mlp_inter);
        uint2* smem_mlp_u2 = reinterpret_cast<uint2*>(smem_h2);
        const uint32_t ff4 = ff >> 2;
        for (uint32_t i = threadIdx.x; i < ff4; i += blockDim.x) {
            const float4 v = __ldg(&mlp4[i]);
            Half2U32 h0, h1;
            h0.h2 = __floats2half2_rn(v.x * 0.25f, v.y * 0.25f);
            h1.h2 = __floats2half2_rn(v.z * 0.25f, v.w * 0.25f);
            smem_mlp_u2[i] = make_uint2(h0.u32, h1.u32);
        }
        const uint32_t moe4_cnt = (top_k * moe_ff) >> 2;
        if (moe4_cnt > 0u) {
            const float4* moe4 = reinterpret_cast<const float4*>(moe_inter);
            uint2* smem_moe_u2 = reinterpret_cast<uint2*>(smem_h2 + (ff >> 1));
            for (uint32_t i = threadIdx.x; i < moe4_cnt; i += blockDim.x) {
                const float4 v = __ldg(&moe4[i]);
                Half2U32 h0, h1;
                h0.h2 = __floats2half2_rn(v.x * 0.25f, v.y * 0.25f);
                h1.h2 = __floats2half2_rn(v.z * 0.25f, v.w * 0.25f);
                smem_moe_u2[i] = make_uint2(h0.u32, h1.u32);
            }
        }
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t local_row = warp >> 1;  // 0..3
    const uint32_t sub = warp & 1u;        // 0..1
    const uint32_t row = blockIdx.x * 4u + local_row;
    const uint32_t tid_in_row = sub * 32u + lane;

    float acc_shared = 0.0f;
    float acc_moe = 0.0f;
    if (row < d) {
        const size_t shared_row_off = static_cast<size_t>(row) * nb_shared;
        const size_t exp_stride = static_cast<size_t>(d) * nb_moe;

        if (use_smem) {
            const __half2* smem_moe_h2 = smem_h2 + (ff >> 1);
            for (uint32_t b = tid_in_row; b < nb_shared; b += 64u) {
                acc_shared += dot_cuda_q4_block_smem_h2(
                    __ldg(&shared_down.qs[shared_row_off + b]),
                    __ldg(&shared_down.scales[shared_row_off + b]),
                    smem_h2 + static_cast<size_t>(b) * 16u
                );
            }
            if (total_moe_blocks > 0u) {
                for (uint32_t idx = tid_in_row; idx < total_moe_blocks; idx += 64u) {
                    const uint32_t s = idx / nb_moe;
                    const uint32_t b = idx - s * nb_moe;
                    const uint32_t exp_id = static_cast<uint32_t>(smem_exp[s]);
                    const float w_s = smem_w[s];
                    const size_t bi = static_cast<size_t>(exp_id) * exp_stride
                                    + static_cast<size_t>(row) * nb_moe + b;
                    acc_moe = fmaf(
                        w_s,
                        dot_cuda_q4_block_smem_h2(
                            __ldg(&moe_down_qs[bi]),
                            __ldg(&moe_down_scales[bi]),
                            smem_moe_h2 + static_cast<size_t>(idx) * 16u
                        ),
                        acc_moe
                    );
                }
            }
        } else {
            for (uint32_t b = tid_in_row; b < nb_shared; b += 64u) {
                acc_shared += dot_cuda_q4_block_ldg_h2(
                    __ldg(&shared_down.qs[shared_row_off + b]),
                    __ldg(&shared_down.scales[shared_row_off + b]),
                    mlp_inter + static_cast<size_t>(b) * 32u
                );
            }
            if (total_moe_blocks > 0u) {
                for (uint32_t idx = tid_in_row; idx < total_moe_blocks; idx += 64u) {
                    const uint32_t s = idx / nb_moe;
                    const uint32_t b = idx - s * nb_moe;
                    const uint32_t exp_id = static_cast<uint32_t>(smem_exp[s]);
                    const float w_s = smem_w[s];
                    const size_t bi = static_cast<size_t>(exp_id) * exp_stride
                                    + static_cast<size_t>(row) * nb_moe + b;
                    acc_moe = fmaf(
                        w_s,
                        dot_cuda_q4_block_ldg_h2(
                            __ldg(&moe_down_qs[bi]),
                            __ldg(&moe_down_scales[bi]),
                            moe_inter + static_cast<size_t>(idx) * 32u
                        ),
                        acc_moe
                    );
                }
            }
        }
    }
    acc_shared = warp_reduce_sum(acc_shared);
    acc_moe = warp_reduce_sum(acc_moe);
    if (lane == 0u) {
        smem_sh_part[local_row][sub] = acc_shared;
        smem_moe_part[local_row][sub] = acc_moe;
    }
    __syncthreads();

    if (row < d && sub == 0u && lane == 0u) {
        const float rescale = use_smem ? 4.0f : 1.0f;
        mlp_down[row] = (smem_sh_part[local_row][0] + smem_sh_part[local_row][1]) * rescale;
        moe_acc[row] = (smem_moe_part[local_row][0] + smem_moe_part[local_row][1]) * rescale;
    }
}

// ---------------------------------------------------------------------------
// Fused Post-FFN Combine + Residual + Layer Scale (supports multi-token)
// ---------------------------------------------------------------------------

__global__ void fused_post_ffn_combine_scale_kernel(
    const float* __restrict__ mlp_down,
    const float* __restrict__ moe_acc,
    const float* __restrict__ attn_out,
    const float* __restrict__ post_ffw_norm_1,
    const float* __restrict__ post_ffw_norm_2,
    const float* __restrict__ post_ffw_norm,
    uint32_t d,
    float eps,
    float layer_output_scale,
    int is_moe,
    float* __restrict__ inp_l
) {
    extern __shared__ float smem[];
    const uint32_t t = blockIdx.x;
    const size_t off = static_cast<size_t>(t) * d;
    float* smem_sum = smem;
    float* smem_warp = smem + d;

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const float4* m1_4 = reinterpret_cast<const float4*>(mlp_down + off);
        const float4* ao_4 = reinterpret_cast<const float4*>(attn_out + off);
        const float4* pf_4 = (post_ffw_norm != nullptr) ? reinterpret_cast<const float4*>(post_ffw_norm) : nullptr;
        float4* out_4 = reinterpret_cast<float4*>(inp_l + off);

        if (is_moe) {
            const float4* m2_4 = reinterpret_cast<const float4*>(moe_acc + off);
            const float4* p1_4 = (post_ffw_norm_1 != nullptr) ? reinterpret_cast<const float4*>(post_ffw_norm_1) : nullptr;
            const float4* p2_4 = (post_ffw_norm_2 != nullptr) ? reinterpret_cast<const float4*>(post_ffw_norm_2) : nullptr;
            float4* smem_sum4 = reinterpret_cast<float4*>(smem_sum);

            float sq1 = 0.0f;
            float sq2 = 0.0f;
            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 m1 = __ldg(&m1_4[i]);
                const float4 m2 = __ldg(&m2_4[i]);
                sq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, sq1))));
                sq2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, sq2))));
            }
            sq1 = block_reduce_sum(sq1, smem_warp);
            const float inv1 = rsqrtf((sq1 / static_cast<float>(d)) + eps);
            sq2 = block_reduce_sum(sq2, smem_warp);
            const float inv2 = rsqrtf((sq2 / static_cast<float>(d)) + eps);

            float sq_sum = 0.0f;
            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 w1 = (p1_4 != nullptr) ? __ldg(&p1_4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const float4 w2 = (p2_4 != nullptr) ? __ldg(&p2_4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const float4 m1 = __ldg(&m1_4[i]);
                const float4 m2 = __ldg(&m2_4[i]);
                const float4 s = make_float4(
                    m1.x * inv1 * w1.x + m2.x * inv2 * w2.x,
                    m1.y * inv1 * w1.y + m2.y * inv2 * w2.y,
                    m1.z * inv1 * w1.z + m2.z * inv2 * w2.z,
                    m1.w * inv1 * w1.w + m2.w * inv2 * w2.w
                );
                smem_sum4[i] = s;
                sq_sum = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, sq_sum))));
            }
            sq_sum = block_reduce_sum(sq_sum, smem_warp);
            const float inv_s = rsqrtf((sq_sum / static_cast<float>(d)) + eps);

            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 s = smem_sum4[i];
                const float4 nw = (pf_4 != nullptr) ? __ldg(&pf_4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const float4 res = __ldg(&ao_4[i]);
                out_4[i] = make_float4(
                    (s.x * inv_s * nw.x + res.x) * layer_output_scale,
                    (s.y * inv_s * nw.y + res.y) * layer_output_scale,
                    (s.z * inv_s * nw.z + res.z) * layer_output_scale,
                    (s.w * inv_s * nw.w + res.w) * layer_output_scale
                );
            }
        } else {
            float sq1 = 0.0f;
            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 m1 = __ldg(&m1_4[i]);
                sq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, sq1))));
            }
            sq1 = block_reduce_sum(sq1, smem_warp);
            const float inv1 = rsqrtf((sq1 / static_cast<float>(d)) + eps);
            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 m1 = __ldg(&m1_4[i]);
                const float4 nw = (pf_4 != nullptr) ? __ldg(&pf_4[i]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const float4 res = __ldg(&ao_4[i]);
                out_4[i] = make_float4(
                    (m1.x * inv1 * nw.x + res.x) * layer_output_scale,
                    (m1.y * inv1 * nw.y + res.y) * layer_output_scale,
                    (m1.z * inv1 * nw.z + res.z) * layer_output_scale,
                    (m1.w * inv1 * nw.w + res.w) * layer_output_scale
                );
            }
        }
        return;
    }

    if (is_moe) {
        float sq1 = 0.0f;
        float sq2 = 0.0f;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            float m1 = __ldg(&mlp_down[off + i]);
            float m2 = __ldg(&moe_acc[off + i]);
            sq1 = fmaf(m1, m1, sq1);
            sq2 = fmaf(m2, m2, sq2);
        }
        sq1 = block_reduce_sum(sq1, smem_warp);
        const float inv1 = rsqrtf((sq1 / static_cast<float>(d)) + eps);
        sq2 = block_reduce_sum(sq2, smem_warp);
        const float inv2 = rsqrtf((sq2 / static_cast<float>(d)) + eps);

        float sq_sum = 0.0f;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            float w1 = (post_ffw_norm_1 != nullptr) ? __ldg(&post_ffw_norm_1[i]) : 1.0f;
            float w2 = (post_ffw_norm_2 != nullptr) ? __ldg(&post_ffw_norm_2[i]) : 1.0f;
            float h1 = __ldg(&mlp_down[off + i]) * inv1 * w1;
            float h2 = __ldg(&moe_acc[off + i]) * inv2 * w2;
            float s = h1 + h2;
            smem_sum[i] = s;
            sq_sum = fmaf(s, s, sq_sum);
        }
        sq_sum = block_reduce_sum(sq_sum, smem_warp);
        const float inv_s = rsqrtf((sq_sum / static_cast<float>(d)) + eps);

        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            float nw = (post_ffw_norm != nullptr) ? __ldg(&post_ffw_norm[i]) : 1.0f;
            float res = __ldg(&attn_out[off + i]);
            inp_l[off + i] = (smem_sum[i] * inv_s * nw + res) * layer_output_scale;
        }
    } else {
        float sq1 = 0.0f;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            float m1 = __ldg(&mlp_down[off + i]);
            sq1 = fmaf(m1, m1, sq1);
        }
        sq1 = block_reduce_sum(sq1, smem_warp);
        const float inv1 = rsqrtf((sq1 / static_cast<float>(d)) + eps);
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            float nw = (post_ffw_norm != nullptr) ? __ldg(&post_ffw_norm[i]) : 1.0f;
            float res = __ldg(&attn_out[off + i]);
            inp_l[off + i] = (__ldg(&mlp_down[off + i]) * inv1 * nw + res) * layer_output_scale;
        }
    }
}

// Raw single-token GeGLU helper for unpacked fallback (`rows = ff`).
__global__ void mul_gelu_tanh_kernel(
    float* __restrict__ gate,
    const float* __restrict__ up,
    uint32_t count
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        gate[i] = gelu_tanh_f32(gate[i]) * up[i];
    }
}

// Raw single-token MoE down accumulation loop.
__global__ void moe_raw_down_reduce_kernel(
    int qtype,
    const uint8_t* __restrict__ down_exps_raw,
    uint32_t d,
    uint32_t moe_ff,
    uint32_t top_k,
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    const float* __restrict__ moe_inter,
    float* __restrict__ moe_acc
) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 4 + warp;
    if (row >= d) return;

    const size_t row_bytes = raw_quant_row_bytes(qtype, moe_ff);
    const size_t exp_bytes = row_bytes * d;
    float total = 0.0f;
    for (uint32_t s = 0; s < top_k; ++s) {
        const uint32_t exp_id = static_cast<uint32_t>(topk_experts[s]);
        const float w = topk_weights[s];
        const uint8_t* row_ptr = down_exps_raw + static_cast<size_t>(exp_id) * exp_bytes + static_cast<size_t>(row) * row_bytes;
        const float* xs = moe_inter + static_cast<size_t>(s) * moe_ff;
        float dot = dot_raw_quant_row_thread(qtype, row_ptr, xs, moe_ff, lane);
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            total = fmaf(w, dot, total);
        }
    }
    if (lane == 0) {
        moe_acc[row] = total;
    }
}

__global__ void moe_raw_gate_up_geglu_kernel(
    int qtype,
    const uint8_t* __restrict__ gate_raw,
    const uint8_t* __restrict__ up_raw,
    int is_fused_gate_up,
    const float* __restrict__ x_moe,
    uint32_t d,
    uint32_t moe_ff,
    uint32_t top_k,
    const int32_t* __restrict__ topk_experts,
    float* __restrict__ moe_inter
) {
    extern __shared__ float smem_x[];
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        smem_x[i] = __ldg(&x_moe[i]);
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t moe_r = blockIdx.x * 4 + warp;
    if (moe_r >= top_k * moe_ff) return;

    const uint32_t slot = moe_r / moe_ff;
    const uint32_t local_r = moe_r % moe_ff;
    const uint32_t exp_id = static_cast<uint32_t>(topk_experts[slot]);
    const size_t row_bytes = raw_quant_row_bytes(qtype, d);
    const size_t exp_single_bytes = row_bytes * moe_ff;

    const uint8_t* g_row;
    const uint8_t* u_row;
    if (is_fused_gate_up) {
        const uint8_t* base = gate_raw + static_cast<size_t>(exp_id) * (exp_single_bytes * 2);
        g_row = base + static_cast<size_t>(local_r) * row_bytes;
        u_row = base + exp_single_bytes + static_cast<size_t>(local_r) * row_bytes;
    } else {
        g_row = gate_raw + static_cast<size_t>(exp_id) * exp_single_bytes + static_cast<size_t>(local_r) * row_bytes;
        u_row = up_raw   + static_cast<size_t>(exp_id) * exp_single_bytes + static_cast<size_t>(local_r) * row_bytes;
    }

    float acc_g = dot_raw_quant_row_thread(qtype, g_row, smem_x, d, lane);
    float acc_u = dot_raw_quant_row_thread(qtype, u_row, smem_x, d, lane);
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        moe_inter[moe_r] = gelu_tanh_f32(acc_g) * acc_u;
    }
}

// ---------------------------------------------------------------------------
// Extern C launchers
// ---------------------------------------------------------------------------

extern "C" {

void launch_embed_lookup_scale_q6k(
    cudaStream_t stream,
    CudaPackedQ6KViewD embd,
    const uint32_t* tok_ids,
    uint32_t n_tok,
    const DeviceStepState* state,
    uint32_t imm_tok_id,
    int indirect,
    float scale,
    float* out
) {
    const uint32_t n_blocks = embd.n_cols / 256;
    if (n_blocks == 0 || n_tok == 0) return;
    dim3 grid(n_blocks, n_tok);
    embed_lookup_scale_q6k_kernel<<<grid, 32, 0, stream>>>(
        embd, tok_ids, state, imm_tok_id, indirect, scale, out
    );
}

void launch_embed_lookup_scale_raw(
    cudaStream_t stream,
    int qtype,
    const uint8_t* raw_embd,
    uint32_t vocab_size,
    uint32_t d,
    const uint32_t* tok_ids,
    uint32_t n_tok,
    const DeviceStepState* state,
    int indirect,
    float scale,
    float* out
) {
    if (n_tok == 0 || d == 0) return;
    if (qtype == LOOPY_QTYPE_Q6_K || qtype == LOOPY_QTYPE_Q2_K) {
        dim3 grid(d / 256, n_tok);
        embed_lookup_scale_raw_kernel<<<grid, 32, 0, stream>>>(
            qtype, raw_embd, vocab_size, d, tok_ids, state, indirect, scale, out
        );
    } else {
        const int threads = 256;
        dim3 grid((d + threads - 1) / threads, n_tok);
        embed_lookup_scale_raw_kernel<<<grid, threads, 0, stream>>>(
            qtype, raw_embd, vocab_size, d, tok_ids, state, indirect, scale, out
        );
    }
}

void launch_fused_rmsnorm_qkv_q4(
    cudaStream_t stream,
    const float* inp_l,
    const float* attn_norm,
    float eps,
    CudaPackedQ4ViewD w_qkv,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    float* q_out,
    float* k_out,
    float* v_out
) {
    const uint32_t total_rows = q_dim + k_dim + v_dim;
    if (total_rows == 0) return;
    const uint32_t n_warps = (total_rows <= 3072u) ? 4u : 8u;
    const uint32_t blocks = (total_rows + n_warps - 1u) / n_warps;
    const size_t smem_bytes = static_cast<size_t>(w_qkv.n_cols >> 1) * sizeof(__half2);
    fused_rmsnorm_qkv_q4_kernel<<<blocks, n_warps * 32u, smem_bytes, stream>>>(
        inp_l, attn_norm, eps, w_qkv, q_dim, k_dim, v_dim, q_out, k_out, v_out
    );
}

void launch_gemv_q4_packed(
    cudaStream_t stream,
    CudaPackedQ4ViewD w,
    const float* x,
    float* out
) {
    if (w.n_rows == 0) return;
    const uint32_t n_warps = (w.n_rows <= 3072u) ? 4u : 8u;
    const uint32_t blocks = (w.n_rows + n_warps - 1u) / n_warps;
    const size_t smem_bytes = (w.n_cols <= 23040u)
        ? (static_cast<size_t>(w.n_cols >> 1) * sizeof(__half2))
        : 0u;
    loopy_launch_pdl(gemv_q4_packed_kernel, blocks, n_warps * 32u, smem_bytes, stream, w, x, out);
}

void launch_gemv_raw(
    cudaStream_t stream,
    int qtype,
    const uint8_t* data,
    uint32_t rows,
    uint32_t cols,
    const float* x,
    float* out
) {
    if (rows == 0) return;
    const uint32_t blocks = (rows + 3) / 4;
    const size_t smem_bytes = (cols <= 8192) ? (static_cast<size_t>(cols) * sizeof(float)) : 0;
    gemv_raw_kernel<<<blocks, 128, smem_bytes, stream>>>(qtype, data, rows, cols, x, out);
}

void launch_rms_norm(
    cudaStream_t stream,
    const float* x,
    const float* weight,
    uint32_t d,
    uint32_t n_tok,
    float eps,
    float* out
) {
    if (n_tok == 0 || d == 0) return;
    dim3 grid(1, n_tok);
    rms_norm_kernel<<<grid, 256, 32 * sizeof(float), stream>>>(x, weight, d, eps, out);
}

void launch_fused_post_attn_prep(
    cudaStream_t stream,
    const float* attn_proj_out,
    const float* inp_l,
    const float* post_attention_norm,
    const float* ffn_norm,
    const float* pre_ffw_norm_2,
    const float* gate_inp_scale,
    uint32_t d,
    uint32_t n_tok,
    float eps,
    int is_moe,
    float* attn_out,
    float* ffn_in,
    float* x_moe,
    float* tmp_router
) {
    if (n_tok == 0 || d == 0) return;
    const size_t smem_bytes = static_cast<size_t>(d + 32) * sizeof(float);
    fused_post_attn_prep_kernel<<<n_tok, 512, smem_bytes, stream>>>(
        attn_proj_out, inp_l, post_attention_norm, ffn_norm, pre_ffw_norm_2,
        gate_inp_scale, d, eps, is_moe, attn_out, ffn_in, x_moe, tmp_router
    );
}

void launch_router_f16_softmax_topk(
    cudaStream_t stream,
    const __half* gate_inp_f16,
    const float* down_exps_scale,
    const float* tmp_router,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t d,
    uint32_t n_tok,
    float* router_logits,
    int32_t* topk_experts,
    float* topk_weights
) {
    if (n_tok == 0 || n_experts == 0) return;
    if (n_tok == 1u) {
        // 1 warp/CTA = n_experts CTAs (128 SMs busy in parallel on RTX 5090).
        dim3 g1(n_experts, 1u);
        router_gemv_f16_kernel<<<g1, 32, 0, stream>>>(
            gate_inp_f16, tmp_router, n_experts, d, router_logits
        );
    } else {
        dim3 g1((n_experts + 3u) / 4u, n_tok);
        router_gemv_f16_kernel<<<g1, 128, 0, stream>>>(
            gate_inp_f16, tmp_router, n_experts, d, router_logits
        );
    }
    router_softmax_topk_kernel<<<n_tok, 128, 0, stream>>>(
        router_logits, down_exps_scale, n_experts, top_k, topk_experts, topk_weights
    );
}

void launch_router_raw_softmax_topk(
    cudaStream_t stream,
    int qtype,
    const uint8_t* gate_inp_raw,
    const float* down_exps_scale,
    const float* tmp_router,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t d,
    uint32_t n_tok,
    float* router_logits,
    int32_t* topk_experts,
    float* topk_weights
) {
    if (n_tok == 0 || n_experts == 0) return;
    dim3 g1((n_experts + 3) / 4, n_tok);
    router_gemv_raw_kernel<<<g1, 128, 0, stream>>>(
        qtype, gate_inp_raw, tmp_router, n_experts, d, router_logits
    );
    router_softmax_topk_kernel<<<n_tok, 128, 0, stream>>>(
        router_logits, down_exps_scale, n_experts, top_k, topk_experts, topk_weights
    );
}

void launch_fused_shared_and_moe_gate_up_geglu_q4(
    cudaStream_t stream,
    const float* ffn_in,
    const float* x_moe,
    CudaPackedQ4ViewD shared_gate_up,
    uint32_t ff,
    const uint4* moe_gate_qs,
    const __half* moe_gate_scales,
    const uint4* moe_up_qs,
    const __half* moe_up_scales,
    uint32_t moe_ff,
    uint32_t d,
    uint32_t top_k,
    const int32_t* topk_experts,
    float* mlp_inter,
    float* moe_inter
) {
    const uint32_t shared_ctas = (ff + 7u) / 8u;
    const uint32_t moe_ctas = (top_k * moe_ff + 7u) / 8u;
    const uint32_t grid = shared_ctas + moe_ctas;
    if (grid == 0) return;
    const size_t smem_bytes = static_cast<size_t>(d >> 1) * sizeof(__half2);
    fused_shared_and_moe_gate_up_geglu_q4_kernel<<<grid, 256, smem_bytes, stream>>>(
        ffn_in, x_moe, shared_gate_up, ff, moe_gate_qs, moe_gate_scales,
        moe_up_qs, moe_up_scales, moe_ff, d, top_k, topk_experts, mlp_inter, moe_inter
    );
}

void launch_dense_mlp_gate_up_geglu_q4(
    cudaStream_t stream,
    const float* x,
    CudaPackedQ4ViewD gate,
    CudaPackedQ4ViewD up,
    uint32_t ff,
    uint32_t d,
    float* out
) {
    if (ff == 0) return;
    const uint32_t grid = (ff + 7u) / 8u;
    const size_t smem_bytes = static_cast<size_t>(d >> 1) * sizeof(__half2);
    dense_mlp_gate_up_geglu_q4_kernel<<<grid, 256, smem_bytes, stream>>>(
        x, gate, up, ff, d, out
    );
}

void launch_fused_shared_and_moe_down_q4(
    cudaStream_t stream,
    const float* mlp_inter,
    const float* moe_inter,
    CudaPackedQ4ViewD shared_down,
    const uint4* moe_down_qs,
    const __half* moe_down_scales,
    uint32_t d,
    uint32_t ff,
    uint32_t moe_ff,
    uint32_t top_k,
    const int32_t* topk_experts,
    const float* topk_weights,
    float* mlp_down,
    float* moe_acc
) {
    if (d == 0) return;
    const uint32_t grid = (d + 3u) / 4u;
    const uint32_t total_floats = ff + top_k * moe_ff;
    const size_t smem_bytes = (total_floats <= 23040u)
        ? (static_cast<size_t>(total_floats >> 1) * sizeof(__half2))
        : 0u;
    fused_shared_and_moe_down_q4_kernel<<<grid, 256, smem_bytes, stream>>>(
        mlp_inter, moe_inter, shared_down, moe_down_qs, moe_down_scales,
        d, ff, moe_ff, top_k, topk_experts, topk_weights, mlp_down, moe_acc
    );
}

void launch_fused_post_ffn_combine_scale(
    cudaStream_t stream,
    const float* mlp_down,
    const float* moe_acc,
    const float* attn_out,
    const float* post_ffw_norm_1,
    const float* post_ffw_norm_2,
    const float* post_ffw_norm,
    uint32_t d,
    uint32_t n_tok,
    float eps,
    float layer_output_scale,
    int is_moe,
    float* inp_l
) {
    if (n_tok == 0 || d == 0) return;
    const size_t smem_bytes = static_cast<size_t>(d + 32) * sizeof(float);
    fused_post_ffn_combine_scale_kernel<<<n_tok, 512, smem_bytes, stream>>>(
        mlp_down, moe_acc, attn_out, post_ffw_norm_1, post_ffw_norm_2, post_ffw_norm,
        d, eps, layer_output_scale, is_moe, inp_l
    );
}

void launch_mul_gelu_tanh(
    cudaStream_t stream,
    float* gate,
    const float* up,
    uint32_t count
) {
    if (count == 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    mul_gelu_tanh_kernel<<<blocks, threads, 0, stream>>>(gate, up, count);
}

void launch_moe_raw_single_token(
    cudaStream_t stream,
    int gate_up_qtype,
    int down_qtype,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    int is_fused_gate_up,
    const uint8_t* down_raw,
    const float* x_moe,
    uint32_t d,
    uint32_t moe_ff,
    uint32_t top_k,
    const int32_t* topk_experts,
    const float* topk_weights,
    float* moe_inter,
    float* moe_acc
) {
    if (top_k == 0 || moe_ff == 0 || d == 0) return;
    const uint32_t gu_blocks = (top_k * moe_ff + 3) / 4;
    const size_t smem_bytes = static_cast<size_t>(d) * sizeof(float);
    moe_raw_gate_up_geglu_kernel<<<gu_blocks, 128, smem_bytes, stream>>>(
        gate_up_qtype, gate_raw, up_raw, is_fused_gate_up, x_moe,
        d, moe_ff, top_k, topk_experts, moe_inter
    );
    const uint32_t d_blocks = (d + 3) / 4;
    moe_raw_down_reduce_kernel<<<d_blocks, 128, 0, stream>>>(
        down_qtype, down_raw, d, moe_ff, top_k, topk_experts, topk_weights, moe_inter, moe_acc
    );
}

} // extern "C"
