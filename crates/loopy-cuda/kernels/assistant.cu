#include "common.cuh"

// ---------------------------------------------------------------------------
// Gemma 4 MTP Assistant Kernels: pre-proj concat, Q-norm+RoPE, Shortlist Softmax Conf
// ---------------------------------------------------------------------------

__global__ void assistant_concat_embd_and_h_kernel(
    int embd_qtype,
    const uint8_t* __restrict__ embd_raw,
    CudaPackedQ4ViewD embd_q4,
    int embd_is_packed_q4,
    uint32_t vocab_size,
    uint32_t d_out,
    float scale,
    const uint32_t* __restrict__ draft_tokens,
    uint32_t step,
    const float* __restrict__ h_prev,
    float* __restrict__ xh
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tok_id = draft_tokens[step];
    if (tid >= d_out) return;

    float e = 0.0f;
    if (tok_id < vocab_size) {
        if (embd_is_packed_q4) {
            const uint32_t n_blocks = d_out / 32;
            const uint32_t b = tid / 32;
            const uint32_t j = tid & 31;
            const size_t bi = static_cast<size_t>(tok_id) * n_blocks + b;
            const float d_f = __half2float(embd_q4.scales[bi]);
            const uint4 qv = embd_q4.qs[bi];
            const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
            const uint32_t word = ws[j >> 3];
            const uint32_t pair_in_word = (j >> 1) & 3;
            const __half2 h2 = lop3_unpack_q4_pair_bias(word >> (4 * pair_in_word));
            const float2 f2 = __half22float2(h2);
            e = ((j & 1) ? f2.y : f2.x) * d_f * scale;
        } else {
            const size_t row_bytes = raw_quant_row_bytes(embd_qtype, d_out);
            const uint8_t* row = embd_raw + static_cast<size_t>(tok_id) * row_bytes;
            if (embd_qtype == LOOPY_QTYPE_Q8_0) {
                const uint32_t b = tid / 32;
                const uint32_t j = tid & 31;
                const uint8_t* blk = row + static_cast<size_t>(b) * 34;
                __half dh;
                memcpy(&dh, blk, 2);
                const float d_f = __half2float(dh);
                const int8_t q = static_cast<int8_t>(blk[2 + j]);
                e = static_cast<float>(q) * d_f * scale;
            } else if (embd_qtype == LOOPY_QTYPE_Q4_0) {
                const uint32_t b = tid / 32;
                const uint32_t j = tid & 31;
                const uint8_t* blk = row + static_cast<size_t>(b) * 18;
                __half dh;
                memcpy(&dh, blk, 2);
                const float d_f = __half2float(dh);
                const uint8_t byte = blk[2 + (j & 15)];
                const int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
                e = static_cast<float>(q - 8) * d_f * scale;
            } else if (embd_qtype == LOOPY_QTYPE_F16) {
                const __half* h = reinterpret_cast<const __half*>(row);
                e = __half2float(h[tid]) * scale;
            } else if (embd_qtype == LOOPY_QTYPE_F32) {
                const float* f = reinterpret_cast<const float*>(row);
                e = f[tid] * scale;
            }
        }
    }
    xh[tid] = e;
    xh[d_out + tid] = h_prev[tid];
}

// Residual add scaled (`out = (in_a + res) * scale`) for assistant layer tail.
__global__ void scale_add_res_kernel(
    const float* __restrict__ a,
    const float* __restrict__ res,
    float scale,
    uint32_t count,
    float* __restrict__ out
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = (a[i] + res[i]) * scale;
    }
}

// Shortlist LM head stage 1 (packed Q4_0): 8 warps/CTA, __half2 SMEM + 2-way __hfma2 -> FP32.
__global__ void assistant_shortlist_logits_q4_kernel(
    CudaPackedQ4ViewD embd_q4,
    const uint32_t* __restrict__ shortlist_ids,
    uint32_t shortlist_len,
    const float* __restrict__ out_norm,
    float* __restrict__ shortlist_logits
) {
    extern __shared__ __half2 smem_h2[];
    const uint32_t d = embd_q4.n_cols;
    const uint32_t d4 = d >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(out_norm);
    uint2* dst2 = reinterpret_cast<uint2*>(smem_h2);
    for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 v = __ldg(&src4[i]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(v.x, v.y);
        b.h2 = __floats2half2_rn(v.z, v.w);
        dst2[i] = make_uint2(a.u32, b.u32);
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t s_idx = blockIdx.x * 8u + warp;
    if (s_idx >= shortlist_len) return;

    const uint32_t vocab_id = shortlist_ids[s_idx];
    const uint32_t n_blocks = d / 32u;
    const size_t row_off = static_cast<size_t>(vocab_id) * n_blocks;
    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        const size_t bi = row_off + b;
        acc += dot_cuda_q4_block_smem_h2(__ldg(&embd_q4.qs[bi]), __ldg(&embd_q4.scales[bi]), smem_h2 + b * 16u);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        shortlist_logits[s_idx] = acc;
    }
}

// Shortlist LM head stage 1 (raw Q8_0): 8 warps/CTA, exact FP32 float4 SMEM.
__global__ void assistant_shortlist_logits_q8_0_kernel(
    const uint8_t* __restrict__ embd_raw,
    uint32_t d,
    const uint32_t* __restrict__ shortlist_ids,
    uint32_t shortlist_len,
    const float* __restrict__ out_norm,
    float* __restrict__ shortlist_logits
) {
    extern __shared__ float smem_x[];
    const uint32_t d4 = d >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(out_norm);
    float4* dst4 = reinterpret_cast<float4*>(smem_x);
    for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
        dst4[i] = __ldg(&src4[i]);
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t s_idx = blockIdx.x * 8u + warp;
    if (s_idx >= shortlist_len) return;

    const uint32_t n_blocks = d / 32u;
    const uint32_t vocab_id = shortlist_ids[s_idx];
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34u;
    const uint8_t* row_ptr = embd_raw + static_cast<size_t>(vocab_id) * row_bytes;
    const float4* smem4 = reinterpret_cast<const float4*>(smem_x);
    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(blk);
        const uint16_t d_bits = __ldg(&b16[0]);
        __half d_h;
        memcpy(&d_h, &d_bits, 2);
        const float4* xb4 = smem4 + b * 8u;
        float sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t lo = static_cast<uint32_t>(__ldg(&b16[1 + 2 * k]));
            const uint32_t hi = static_cast<uint32_t>(__ldg(&b16[2 + 2 * k]));
            const int32_t qw = static_cast<int32_t>(lo | (hi << 16));
            sq += dot_s8x4_f4(qw, xb4[k]);
        }
        acc = fmaf(__half2float(d_h), sq, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        shortlist_logits[s_idx] = acc;
    }
}

__global__ void assistant_shortlist_logits_raw_kernel(
    int embd_qtype,
    const uint8_t* __restrict__ embd_raw,
    uint32_t d,
    const uint32_t* __restrict__ shortlist_ids,
    uint32_t shortlist_len,
    const float* __restrict__ out_norm,
    float* __restrict__ shortlist_logits
) {
    extern __shared__ float smem_x[];
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        smem_x[i] = __ldg(&out_norm[i]);
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t s_idx = blockIdx.x * 4 + warp;
    if (s_idx >= shortlist_len) return;

    const uint32_t vocab_id = shortlist_ids[s_idx];
    const size_t row_bytes = raw_quant_row_bytes(embd_qtype, d);
    const uint8_t* row_ptr = embd_raw + static_cast<size_t>(vocab_id) * row_bytes;
    float acc = dot_raw_quant_row_thread(embd_qtype, row_ptr, smem_x, d, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        shortlist_logits[s_idx] = acc;
    }
}

// Stage 2 over shortlist_logits[0..shortlist_len]: finds best_vocab_id & exact softmax confidence `1/sum_exp`.
__global__ void assistant_shortlist_argmax_conf_stage2_kernel(
    const float* __restrict__ shortlist_logits,
    const uint32_t* __restrict__ shortlist_ids,
    uint32_t shortlist_len,
    uint32_t step,
    uint32_t* __restrict__ draft_tokens,
    float* __restrict__ draft_probs
) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    __shared__ float smem_val[16];
    __shared__ uint32_t smem_idx[16];
    __shared__ float smem_max;

    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t s = threadIdx.x; s < shortlist_len; s += blockDim.x) {
        float l = shortlist_logits[s];
        uint32_t vid = shortlist_ids[s];
        if (l > bv || (l == bv && vid < bi)) {
            bv = l;
            bi = vid;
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
            smem_max = fbv;
            draft_tokens[step + 1] = fbi;
        }
    }
    __syncthreads();

    const float max_v = smem_max;
    float sum_exp = 0.0f;
    for (uint32_t s = threadIdx.x; s < shortlist_len; s += blockDim.x) {
        sum_exp += expf(shortlist_logits[s] - max_v);
    }
    sum_exp = block_reduce_sum(sum_exp, smem_val);
    if (threadIdx.x == 0) {
        draft_probs[step] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    }
}

extern "C" {

void launch_assistant_concat_embd_and_h(
    cudaStream_t stream,
    int embd_qtype,
    const uint8_t* embd_raw,
    CudaPackedQ4ViewD embd_q4,
    int embd_is_packed_q4,
    uint32_t vocab_size,
    uint32_t d_out,
    float scale,
    const uint32_t* draft_tokens,
    uint32_t step,
    const float* h_prev,
    float* xh
) {
    if (d_out == 0) return;
    const int threads = 256;
    const int blocks = (d_out + threads - 1) / threads;
    assistant_concat_embd_and_h_kernel<<<blocks, threads, 0, stream>>>(
        embd_qtype, embd_raw, embd_q4, embd_is_packed_q4, vocab_size,
        d_out, scale, draft_tokens, step, h_prev, xh
    );
}

void launch_scale_add_res(
    cudaStream_t stream,
    const float* a,
    const float* res,
    float scale,
    uint32_t count,
    float* out
) {
    if (count == 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    scale_add_res_kernel<<<blocks, threads, 0, stream>>>(a, res, scale, count, out);
}

void launch_assistant_shortlist_argmax_conf(
    cudaStream_t stream,
    int embd_qtype,
    const uint8_t* embd_raw,
    CudaPackedQ4ViewD embd_q4,
    int embd_is_packed_q4,
    uint32_t d,
    const uint32_t* shortlist_ids,
    uint32_t shortlist_len,
    const float* out_norm,
    float* shortlist_logits,
    uint32_t step,
    uint32_t* draft_tokens,
    float* draft_probs
) {
    if (shortlist_len == 0 || d == 0) return;
    if (embd_is_packed_q4) {
        const uint32_t blocks = (shortlist_len + 7u) / 8u;
        const size_t smem_bytes = static_cast<size_t>(d >> 1) * sizeof(__half2);
        assistant_shortlist_logits_q4_kernel<<<blocks, 256, smem_bytes, stream>>>(
            embd_q4, shortlist_ids, shortlist_len, out_norm, shortlist_logits
        );
    } else if (embd_qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t blocks = (shortlist_len + 7u) / 8u;
        const size_t smem_bytes = static_cast<size_t>(d) * sizeof(float);
        assistant_shortlist_logits_q8_0_kernel<<<blocks, 256, smem_bytes, stream>>>(
            embd_raw, d, shortlist_ids, shortlist_len, out_norm, shortlist_logits
        );
    } else {
        const uint32_t blocks = (shortlist_len + 3u) / 4u;
        const size_t smem_bytes = static_cast<size_t>(d) * sizeof(float);
        assistant_shortlist_logits_raw_kernel<<<blocks, 128, smem_bytes, stream>>>(
            embd_qtype, embd_raw, d, shortlist_ids, shortlist_len, out_norm, shortlist_logits
        );
    }
    assistant_shortlist_argmax_conf_stage2_kernel<<<1, 512, 0, stream>>>(
        shortlist_logits, shortlist_ids, shortlist_len, step, draft_tokens, draft_probs
    );
}

} // extern "C"
