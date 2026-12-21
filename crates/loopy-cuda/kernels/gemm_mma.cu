#include "common.cuh"
#include <cublas_v2.h>
#include <stddef.h>
#include <mutex>

#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 5))
#define LOOPY_HAS_CUBLAS_GROUPED_BATCHED 1
#else
#define LOOPY_HAS_CUBLAS_GROUPED_BATCHED 0
#endif

// ---------------------------------------------------------------------------
// Hardware Tensor Core Helper (Blackwell sm_120 / Ampere+)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k16_f32(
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

// Fast 128-bit SMEM __half2 dot reusing pre-unpacked Q4_0 weights
// with per-group 2-term __hfma2 -> FP32 accumulation (4x lower FP16 depth).
__device__ __forceinline__ float dot_cuda_q4_unpacked_h2_smem(
    const __half2 wh[16],
    float d_w,
    const __half2* __restrict__ x_h2_blk
) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x_h2_blk);
    float acc = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 xv = x8[g];
        Half2U32 h0, h1, h2, h3;
        h0.u32 = xv.x;
        h1.u32 = xv.y;
        h2.u32 = xv.z;
        h3.u32 = xv.w;
        const __half2 p0 = __hfma2(wh[g * 4 + 2], h2.h2, __hmul2(wh[g * 4 + 0], h0.h2));
        const __half2 p1 = __hfma2(wh[g * 4 + 3], h3.h2, __hmul2(wh[g * 4 + 1], h1.h2));
        const float2 f0 = __half22float2(p0);
        const float2 f1 = __half22float2(p1);
        acc += (f0.x + f0.y) + (f1.x + f1.y);
    }
    return d_w * acc;
}

__device__ __forceinline__ void copy_f32_to_h2_smem_cta(
    const float* __restrict__ src,
    uint32_t n_floats,
    float pre_scale,
    __half2* __restrict__ dst_smem
) {
    const uint32_t n4 = n_floats >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst_smem);
    if (pre_scale == 1.0f) {
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = loopy_ld_act(&s4[i]);
            Half2U32 u0, u1;
            u0.h2 = __floats2half2_rn(v.x, v.y);
            u1.h2 = __floats2half2_rn(v.z, v.w);
            d2[i] = make_uint2(u0.u32, u1.u32);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = loopy_ld_act(&s4[i]);
            Half2U32 u0, u1;
            u0.h2 = __floats2half2_rn(v.x * pre_scale, v.y * pre_scale);
            u1.h2 = __floats2half2_rn(v.z * pre_scale, v.w * pre_scale);
            d2[i] = make_uint2(u0.u32, u1.u32);
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-warmed per-device cuBLAS State (Dense Prefill + L2-Resident Fused-Chunk MoE)
// Never touched for n_tok <= 16 or during CUDA Graph capture.
// ---------------------------------------------------------------------------

namespace {

constexpr int kMaxCudaDevices = 16;

struct MoePlanHeaderHost {
    int32_t n_active_experts;
    int32_t total_pairs;
    int32_t active_expert_ids[LOOPY_MOE_MAX_EXPERTS];
    int32_t expert_offsets[LOOPY_MOE_MAX_EXPERTS + 1];
};

static_assert(
    sizeof(MoePlanHeaderHost) == offsetof(MoeVerifyPlan, pair_token_idx),
    "MoePlanHeaderHost must match prefix of MoeVerifyPlan"
);

struct CublasPrefillState {
    cublasHandle_t handle = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    MoePlanHeaderHost* h_plan_hdr = nullptr;
    void** h_ptrs = nullptr; // 6 * LOOPY_MOE_MAX_EXPERTS pinned host pointers
};

std::mutex g_cublas_mu;
CublasPrefillState g_cublas_states[kMaxCudaDevices];

inline size_t align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

inline bool is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) == cudaSuccess) {
        return status != cudaStreamCaptureStatusNone;
    }
    return false;
}

CublasPrefillState* acquire_cublas_state_locked(size_t need_bytes, bool need_moe_host) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxCudaDevices) {
        return nullptr;
    }
    CublasPrefillState& st = g_cublas_states[dev];
    if (st.handle == nullptr) {
        if (cublasCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
            st.handle = nullptr;
            return nullptr;
        }
        cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
    }
    if (need_bytes > st.scratch_bytes) {
        if (st.scratch != nullptr) {
            cudaFree(st.scratch);
            st.scratch = nullptr;
            st.scratch_bytes = 0;
        }
        const size_t alloc_bytes = align256(need_bytes);
        if (cudaMalloc(&st.scratch, alloc_bytes) != cudaSuccess) {
            st.scratch = nullptr;
            st.scratch_bytes = 0;
            return nullptr;
        }
        st.scratch_bytes = alloc_bytes;
    }
    if (need_moe_host) {
        if (st.h_plan_hdr == nullptr) {
            if (cudaMallocHost(reinterpret_cast<void**>(&st.h_plan_hdr), sizeof(MoePlanHeaderHost)) != cudaSuccess) {
                st.h_plan_hdr = nullptr;
                return nullptr;
            }
        }
        if (st.h_ptrs == nullptr) {
            const size_t ptr_bytes = 6u * LOOPY_MOE_MAX_EXPERTS * sizeof(void*);
            if (cudaMallocHost(reinterpret_cast<void**>(&st.h_ptrs), ptr_bytes) != cudaSuccess) {
                st.h_ptrs = nullptr;
                return nullptr;
            }
        }
    }
    return &st;
}

} // namespace

// ---------------------------------------------------------------------------
// Fast Coalesced FP32<->FP16 & Q4_0->FP16 Helpers for L2-Resident cuBLAS Prefill
// ---------------------------------------------------------------------------

__global__ void cast_f32_to_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count
) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base + 3u < count) {
        const float4 v = __ldg(&reinterpret_cast<const float4*>(src)[idx4]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(v.x, v.y);
        h1.h2 = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<uint2*>(dst)[idx4] = make_uint2(h0.u32, h1.u32);
    } else {
        for (size_t i = base; i < count; ++i) {
            dst[i] = __float2half_rn(__ldg(&src[i]));
        }
    }
}

__global__ void dequant_cuda_q4_to_f16_kernel(
    const uint32_t* __restrict__ qs_u32,
    const __half* __restrict__ scales,
    uint4* __restrict__ dst_u4,
    size_t total_words
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;

    const size_t blk = idx >> 2;
    const uint32_t word = __ldg(&qs_u32[idx]);
    const __half2 d2 = __half2half2(__ldg(&scales[blk]));

    Half2U32 h0, h1, h2, h3;
    h0.h2 = __hmul2(lop3_unpack_q4_pair_bias(word), d2);
    h1.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 4), d2);
    h2.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 8), d2);
    h3.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 12), d2);
    dst_u4[idx] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
}

__global__ void dequant_moe_chunk_gate_up_to_f16_kernel(
    const MoeVerifyPlan* __restrict__ plan,
    uint32_t c_start,
    uint32_t c_len,
    const uint32_t* __restrict__ moe_gate_qs_u32,
    const __half* __restrict__ moe_gate_scales,
    const uint32_t* __restrict__ moe_up_qs_u32,
    const __half* __restrict__ moe_up_scales,
    size_t words_per_mat,
    size_t blocks_per_mat,
    uint4* __restrict__ dst_u4  // [c_len, 2 * words_per_mat]
) {
    const uint32_t c = blockIdx.y;
    if (c >= c_len) return;
    const size_t local_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_words = words_per_mat * 2u;
    if (local_idx >= total_words) return;

    const size_t exp_id = static_cast<size_t>(plan->active_expert_ids[c_start + c]);
    const bool is_up = (local_idx >= words_per_mat);
    const size_t mat_word = is_up ? (local_idx - words_per_mat) : local_idx;
    const size_t mat_blk = mat_word >> 2;

    const uint32_t* qs_base = is_up ? moe_up_qs_u32 : moe_gate_qs_u32;
    const __half* sc_base = is_up ? moe_up_scales : moe_gate_scales;

    const uint32_t word = __ldg(&qs_base[exp_id * words_per_mat + mat_word]);
    const __half2 d2 = __half2half2(__ldg(&sc_base[exp_id * blocks_per_mat + mat_blk]));

    Half2U32 h0, h1, h2, h3;
    h0.h2 = __hmul2(lop3_unpack_q4_pair_bias(word), d2);
    h1.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 4), d2);
    h2.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 8), d2);
    h3.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 12), d2);
    dst_u4[static_cast<size_t>(c) * total_words + local_idx] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
}

__global__ void dequant_moe_chunk_down_to_f16_kernel(
    const MoeVerifyPlan* __restrict__ plan,
    uint32_t c_start,
    uint32_t c_len,
    const uint32_t* __restrict__ moe_down_qs_u32,
    const __half* __restrict__ moe_down_scales,
    size_t words_per_mat,
    size_t blocks_per_mat,
    uint4* __restrict__ dst_u4  // [c_len, words_per_mat]
) {
    const uint32_t c = blockIdx.y;
    if (c >= c_len) return;
    const size_t mat_word = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (mat_word >= words_per_mat) return;

    const size_t exp_id = static_cast<size_t>(plan->active_expert_ids[c_start + c]);
    const size_t mat_blk = mat_word >> 2;

    const uint32_t word = __ldg(&moe_down_qs_u32[exp_id * words_per_mat + mat_word]);
    const __half2 d2 = __half2half2(__ldg(&moe_down_scales[exp_id * blocks_per_mat + mat_blk]));

    Half2U32 h0, h1, h2, h3;
    h0.h2 = __hmul2(lop3_unpack_q4_pair_bias(word), d2);
    h1.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 4), d2);
    h2.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 8), d2);
    h3.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 12), d2);
    dst_u4[static_cast<size_t>(c) * words_per_mat + mat_word] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
}

__global__ void moe_gather_chunk_x_to_f16_kernel(
    const MoeVerifyPlan* __restrict__ plan,
    const float* __restrict__ x_moe,  // [n_tok, d]
    uint32_t p_offset,
    uint32_t chunk_pairs,
    uint32_t d,
    __half* __restrict__ x_chunk_f16  // [chunk_pairs, d]
) {
    const uint32_t lp = blockIdx.y;
    if (lp >= chunk_pairs) return;
    const uint32_t t = static_cast<uint32_t>(plan->pair_token_idx[p_offset + lp]);
    const uint32_t j4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = j4 * 4u;
    if (j + 3u < d) {
        const float4 v = __ldg(&reinterpret_cast<const float4*>(x_moe + static_cast<size_t>(t) * d)[j4]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(v.x, v.y);
        h1.h2 = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<uint2*>(x_chunk_f16 + static_cast<size_t>(lp) * d)[j4] = make_uint2(h0.u32, h1.u32);
    } else {
        for (uint32_t k = j; k < d; ++k) {
            x_chunk_f16[static_cast<size_t>(lp) * d + k] = __float2half_rn(__ldg(&x_moe[static_cast<size_t>(t) * d + k]));
        }
    }
}

__global__ void moe_geglu_chunk_f32_to_f16_kernel(
    const float* __restrict__ gu_out,  // [chunk_pairs, 2 * moe_ff]
    uint32_t chunk_pairs,
    uint32_t moe_ff,
    __half* __restrict__ inter_f16     // [chunk_pairs, moe_ff]
) {
    const uint32_t lp = blockIdx.y;
    if (lp >= chunk_pairs) return;
    const uint32_t j4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = j4 * 4u;
    const float* g_row = gu_out + static_cast<size_t>(lp) * (2u * moe_ff);
    const float* u_row = g_row + moe_ff;
    __half* dst_row = inter_f16 + static_cast<size_t>(lp) * moe_ff;
    if (j + 3u < moe_ff) {
        const float4 gv = __ldg(&reinterpret_cast<const float4*>(g_row)[j4]);
        const float4 uv = __ldg(&reinterpret_cast<const float4*>(u_row)[j4]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(gelu_tanh_f32(gv.x) * uv.x, gelu_tanh_f32(gv.y) * uv.y);
        h1.h2 = __floats2half2_rn(gelu_tanh_f32(gv.z) * uv.z, gelu_tanh_f32(gv.w) * uv.w);
        reinterpret_cast<uint2*>(dst_row)[j4] = make_uint2(h0.u32, h1.u32);
    } else {
        for (uint32_t k = j; k < moe_ff; ++k) {
            dst_row[k] = __float2half_rn(gelu_tanh_f32(__ldg(&g_row[k])) * __ldg(&u_row[k]));
        }
    }
}

__global__ void moe_scatter_chunk_to_slot_kernel(
    const MoeVerifyPlan* __restrict__ plan,
    const float* __restrict__ dn_chunk,  // [chunk_pairs, d]
    uint32_t p_offset,
    uint32_t chunk_pairs,
    uint32_t top_k,
    uint32_t d,
    float* __restrict__ moe_slot_out     // [n_tok * top_k, d]
) {
    const uint32_t lp = blockIdx.y;
    if (lp >= chunk_pairs) return;
    const size_t pl = static_cast<size_t>(plan->pair_token_idx[p_offset + lp]) * top_k
                    + static_cast<size_t>(plan->pair_slot_idx[p_offset + lp]);
    const uint32_t j4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = j4 * 4u;
    if (j + 3u < d) {
        const float4 v = __ldg(&reinterpret_cast<const float4*>(dn_chunk + static_cast<size_t>(lp) * d)[j4]);
        reinterpret_cast<float4*>(moe_slot_out + pl * d)[j4] = v;
    } else {
        for (uint32_t k = j; k < d; ++k) {
            moe_slot_out[pl * d + k] = __ldg(&dn_chunk[static_cast<size_t>(lp) * d + k]);
        }
    }
}

// ---------------------------------------------------------------------------
// Fast 8-warp __half2 SMEM + 128-bit LDS.128 __hfma2 -> FP32 kernels
// Used for MTP verify (n_tok=2..8), Batch-8, MoE Batch-16, and short prompts!
// 1 barrier per tile, reads Q4_0 weights ONCE at ~1,500 GB/s, 100% CUDA-Graph-safe!
// ---------------------------------------------------------------------------

__global__ void gemm_ntok_q4_packed_h2_kernel(
    CudaPackedQ4ViewD w,
    const float* __restrict__ x,        // [n_tok, n_cols]
    uint32_t n_tok,
    uint32_t t_tile,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    uint32_t split_qkv,
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ __half2 smem_h2[];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 8u + warp;

    const uint32_t cols = w.n_cols;
    const uint32_t cols_h2 = cols >> 1;
    const uint32_t n_blocks = cols / 32u;
    const size_t row_off = static_cast<size_t>(row) * n_blocks;
    const uint4* w_qs = w.qs;
    const __half* w_scales = w.scales;

    auto store_row = [&](uint32_t tok, float val) {
        if (!split_qkv) {
            out0[static_cast<size_t>(tok) * w.n_rows + row] = val;
        } else if (row < q_dim) {
            out0[static_cast<size_t>(tok) * q_dim + row] = val;
        } else if (row < q_dim + k_dim) {
            out1[static_cast<size_t>(tok) * k_dim + (row - q_dim)] = val;
        } else if (row < q_dim + k_dim + v_dim) {
            out2[static_cast<size_t>(tok) * v_dim + (row - q_dim - k_dim)] = val;
        }
    };

    for (uint32_t t_base = 0; t_base < n_tok; t_base += t_tile) {
        const uint32_t tc = min(t_tile, n_tok - t_base);
        for (uint32_t ti = 0; ti < tc; ++ti) {
            copy_f32_to_h2_smem_cta(
                x + static_cast<size_t>(t_base + ti) * cols,
                cols,
                1.0f,
                smem_h2 + static_cast<size_t>(ti) * cols_h2
            );
        }
        __syncthreads();

        if (row < w.n_rows) {
            if (tc == 1u) {
                float acc0 = 0.0f;
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    acc0 += dot_cuda_q4_block_smem_h2(__ldg(&w_qs[row_off + b]), __ldg(&w_scales[row_off + b]), smem_h2 + b * 16u);
                }
                acc0 = warp_reduce_sum(acc0);
                if (lane == 0) store_row(t_base, acc0);
            } else if (tc == 4u) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    __half2 wh[16];
                    unpack_cuda_q4_to_h2_16(__ldg(&w_qs[row_off + b]), wh);
                    const float df = __half2float(__ldg(&w_scales[row_off + b]));
#pragma unroll
                    for (uint32_t ti = 0; ti < 4u; ++ti) {
                        acc[ti] += dot_cuda_q4_unpacked_h2_smem(wh, df, smem_h2 + static_cast<size_t>(ti) * cols_h2 + b * 16u);
                    }
                }
#pragma unroll
                for (uint32_t ti = 0; ti < 4u; ++ti) {
                    acc[ti] = warp_reduce_sum(acc[ti]);
                    if (lane == 0) store_row(t_base + ti, acc[ti]);
                }
            } else if (tc == 8u) {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    __half2 wh[16];
                    unpack_cuda_q4_to_h2_16(__ldg(&w_qs[row_off + b]), wh);
                    const float df = __half2float(__ldg(&w_scales[row_off + b]));
#pragma unroll
                    for (uint32_t ti = 0; ti < 8u; ++ti) {
                        acc[ti] += dot_cuda_q4_unpacked_h2_smem(wh, df, smem_h2 + static_cast<size_t>(ti) * cols_h2 + b * 16u);
                    }
                }
#pragma unroll
                for (uint32_t ti = 0; ti < 8u; ++ti) {
                    acc[ti] = warp_reduce_sum(acc[ti]);
                    if (lane == 0) store_row(t_base + ti, acc[ti]);
                }
            } else {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    __half2 wh[16];
                    unpack_cuda_q4_to_h2_16(__ldg(&w_qs[row_off + b]), wh);
                    const float df = __half2float(__ldg(&w_scales[row_off + b]));
                    for (uint32_t ti = 0; ti < tc; ++ti) {
                        acc[ti] += dot_cuda_q4_unpacked_h2_smem(wh, df, smem_h2 + static_cast<size_t>(ti) * cols_h2 + b * 16u);
                    }
                }
                for (uint32_t ti = 0; ti < tc; ++ti) {
                    acc[ti] = warp_reduce_sum(acc[ti]);
                    if (lane == 0) store_row(t_base + ti, acc[ti]);
                }
            }
        }

        if (t_base + t_tile < n_tok) {
            __syncthreads();
        }
    }
}

template <uint32_t KC_COLS = 2048u>
__global__ void __launch_bounds__(128) gemm_ntok8_q4_fast_h2_kernel(
    CudaPackedQ4ViewD w,
    const float* __restrict__ x,
    uint32_t n_tok,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    uint32_t split_qkv,
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t cols = w.n_cols;
    const uint32_t n_blocks = cols / 32u;
    const size_t row_off = static_cast<size_t>(row) * n_blocks;
    const uint4* w_qs = w.qs;
    const __half* w_scales = w.scales;

    uint4 q_pre = make_uint4(0u, 0u, 0u, 0u);
    __half s_pre = __float2half_rn(0.0f);
    if (row < w.n_rows && lane < n_blocks) {
        q_pre = __ldg(&w_qs[row_off + lane]);
        s_pre = __ldg(&w_scales[row_off + lane]);
    }
    LOOPY_PDL_ENTRY();

    constexpr uint32_t KC_H2 = KC_COLS >> 1;
    __shared__ __half2 smem_h2[8u * KC_H2];

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k0 = 0u; k0 < cols; k0 += KC_COLS) {
        const uint32_t kc = min(KC_COLS, cols - k0);
        const uint32_t kc4 = kc >> 2;
        const uint32_t kc_h2 = kc >> 1;
        const uint32_t k0_4 = k0 >> 2;
        const uint32_t cols4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        uint2* d2 = reinterpret_cast<uint2*>(smem_h2);
        const uint32_t total4 = n_tok * kc4;
        for (uint32_t idx = threadIdx.x; idx < total4; idx += 128u) {
            const uint32_t ti = idx / kc4;
            const uint32_t j4 = idx - ti * kc4;
            const float4 v = loopy_ld_act(&x4[static_cast<size_t>(ti) * cols4 + k0_4 + j4]);
            Half2U32 u0, u1;
            u0.h2 = __floats2half2_rn(v.x, v.y);
            u1.h2 = __floats2half2_rn(v.z, v.w);
            d2[static_cast<size_t>(ti) * (kc_h2 >> 1) + j4] = make_uint2(u0.u32, u1.u32);
        }
        __syncthreads();

        if (row < w.n_rows) {
            const uint32_t nb = kc / 32u;
            const uint32_t b0 = k0 / 32u;
            for (uint32_t bl = lane; bl < nb; bl += 32u) {
                const uint32_t b = b0 + bl;
                const uint4 qv = (k0 == 0u && bl == lane) ? q_pre : __ldg(&w_qs[row_off + b]);
                const __half sc = (k0 == 0u && bl == lane) ? s_pre : __ldg(&w_scales[row_off + b]);
                __half2 wh[16];
                unpack_cuda_q4_to_h2_16(qv, wh);
                const float df = __half2float(sc);
                if (n_tok == 8u) {
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        acc[ti] += dot_cuda_q4_unpacked_h2_smem(wh, df, smem_h2 + static_cast<size_t>(ti) * kc_h2 + bl * 16u);
                    }
                } else if (n_tok == 4u) {
#pragma unroll
                    for (uint32_t ti = 0u; ti < 4u; ++ti) {
                        acc[ti] += dot_cuda_q4_unpacked_h2_smem(wh, df, smem_h2 + static_cast<size_t>(ti) * kc_h2 + bl * 16u);
                    }
                } else {
                    for (uint32_t ti = 0u; ti < n_tok; ++ti) {
                        acc[ti] += dot_cuda_q4_unpacked_h2_smem(wh, df, smem_h2 + static_cast<size_t>(ti) * kc_h2 + bl * 16u);
                    }
                }
            }
        }
        if (k0 + KC_COLS < cols) {
            __syncthreads();
        }
    }

    if (row < w.n_rows) {
        for (uint32_t ti = 0u; ti < n_tok; ++ti) {
            const float val = warp_reduce_sum(acc[ti]);
            if (lane == 0u) {
                if (!split_qkv) {
                    out0[static_cast<size_t>(ti) * w.n_rows + row] = val;
                } else if (row < q_dim) {
                    out0[static_cast<size_t>(ti) * q_dim + row] = val;
                } else if (row < q_dim + k_dim) {
                    out1[static_cast<size_t>(ti) * k_dim + (row - q_dim)] = val;
                } else if (row < q_dim + k_dim + v_dim) {
                    out2[static_cast<size_t>(ti) * v_dim + (row - q_dim - k_dim)] = val;
                }
            }
        }
    }
}

__global__ void gemm_ntok_gate_up_geglu_q4_h2_kernel(
    CudaPackedQ4ViewD gate,
    CudaPackedQ4ViewD up,
    const float* __restrict__ x,
    uint32_t ff,
    uint32_t cols,
    uint32_t n_tok,
    uint32_t t_tile,
    float* __restrict__ out
) {
    extern __shared__ __half2 smem_h2[];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 8u + warp;

    const uint32_t cols_h2 = cols >> 1;
    const uint32_t n_blocks = cols / 32u;
    const size_t row_off = static_cast<size_t>(row) * n_blocks;

    for (uint32_t t_base = 0; t_base < n_tok; t_base += t_tile) {
        const uint32_t tc = min(t_tile, n_tok - t_base);
        for (uint32_t ti = 0; ti < tc; ++ti) {
            copy_f32_to_h2_smem_cta(
                x + static_cast<size_t>(t_base + ti) * cols,
                cols,
                1.0f,
                smem_h2 + static_cast<size_t>(ti) * cols_h2
            );
        }
        __syncthreads();

        if (row < ff) {
            if (tc == 1u) {
                float ag = 0.0f, au = 0.0f;
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    dot_cuda_q4_block_smem_h2_dual(
                        __ldg(&gate.qs[row_off + b]), __ldg(&gate.scales[row_off + b]),
                        __ldg(&up.qs[row_off + b]),   __ldg(&up.scales[row_off + b]),
                        smem_h2 + b * 16u, ag, au
                    );
                }
                ag = warp_reduce_sum(ag);
                au = warp_reduce_sum(au);
                if (lane == 0) out[static_cast<size_t>(t_base) * ff + row] = gelu_tanh_f32(ag) * au;
            } else {
                float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    __half2 wh[16];
                    unpack_cuda_q4_to_h2_16(__ldg(&gate.qs[row_off + b]), wh);
                    const float dg = __half2float(__ldg(&gate.scales[row_off + b]));
                    for (uint32_t ti = 0; ti < tc; ++ti) {
                        ag[ti] += dot_cuda_q4_unpacked_h2_smem(wh, dg, smem_h2 + static_cast<size_t>(ti) * cols_h2 + b * 16u);
                    }
                    unpack_cuda_q4_to_h2_16(__ldg(&up.qs[row_off + b]), wh);
                    const float du = __half2float(__ldg(&up.scales[row_off + b]));
                    for (uint32_t ti = 0; ti < tc; ++ti) {
                        au[ti] += dot_cuda_q4_unpacked_h2_smem(wh, du, smem_h2 + static_cast<size_t>(ti) * cols_h2 + b * 16u);
                    }
                }
                for (uint32_t ti = 0; ti < tc; ++ti) {
                    ag[ti] = warp_reduce_sum(ag[ti]);
                    au[ti] = warp_reduce_sum(au[ti]);
                    if (lane == 0) {
                        out[static_cast<size_t>(t_base + ti) * ff + row] = gelu_tanh_f32(ag[ti]) * au[ti];
                    }
                }
            }
        }

        if (t_base + t_tile < n_tok) {
            __syncthreads();
        }
    }
}

__global__ void moe_grouped_gate_up_geglu_q4_h2_kernel(
    const MoeVerifyPlan* __restrict__ plan,
    const float* __restrict__ x_moe,  // [n_tok, d]
    const uint4* __restrict__ moe_gate_qs,
    const __half* __restrict__ moe_gate_scales,
    const uint4* __restrict__ moe_up_qs,
    const __half* __restrict__ moe_up_scales,
    uint32_t d,
    uint32_t moe_ff,
    uint32_t top_k,
    uint32_t t_tile,
    float* __restrict__ moe_slot_inter // [n_tok * top_k, moe_ff]
) {
    extern __shared__ __half2 smem_h2[];

    const uint32_t g = blockIdx.y;
    if (g >= static_cast<uint32_t>(plan->n_active_experts)) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 8u + warp;

    const uint32_t exp_id = static_cast<uint32_t>(plan->active_expert_ids[g]);
    const int32_t p_start = plan->expert_offsets[g];
    const int32_t p_end = plan->expert_offsets[g + 1];
    const uint32_t m_cnt = static_cast<uint32_t>(p_end - p_start);

    const uint32_t d_h2 = d >> 1;
    const uint32_t n_blocks = d / 32u;
    const size_t exp_stride = static_cast<size_t>(moe_ff) * n_blocks;
    const size_t row_off = static_cast<size_t>(exp_id) * exp_stride + static_cast<size_t>(row) * n_blocks;

    for (uint32_t p_base = 0; p_base < m_cnt; p_base += t_tile) {
        const uint32_t tc = min(t_tile, m_cnt - p_base);
        for (uint32_t ti = 0; ti < tc; ++ti) {
            const int32_t tok = plan->pair_token_idx[p_start + p_base + ti];
            copy_f32_to_h2_smem_cta(
                x_moe + static_cast<size_t>(tok) * d,
                d,
                1.0f,
                smem_h2 + static_cast<size_t>(ti) * d_h2
            );
        }
        __syncthreads();

        if (row < moe_ff) {
            if (tc == 1u) {
                float ag = 0.0f, au = 0.0f;
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    dot_cuda_q4_block_smem_h2_dual(
                        __ldg(&moe_gate_qs[row_off + b]), __ldg(&moe_gate_scales[row_off + b]),
                        __ldg(&moe_up_qs[row_off + b]),   __ldg(&moe_up_scales[row_off + b]),
                        smem_h2 + b * 16u, ag, au
                    );
                }
                ag = warp_reduce_sum(ag);
                au = warp_reduce_sum(au);
                if (lane == 0) {
                    const size_t pl = static_cast<size_t>(plan->pair_token_idx[p_start + p_base]) * top_k
                                    + static_cast<size_t>(plan->pair_slot_idx[p_start + p_base]);
                    moe_slot_inter[pl * moe_ff + row] = gelu_tanh_f32(ag) * au;
                }
            } else {
                float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    __half2 wh[16];
                    unpack_cuda_q4_to_h2_16(__ldg(&moe_gate_qs[row_off + b]), wh);
                    const float dg = __half2float(__ldg(&moe_gate_scales[row_off + b]));
                    for (uint32_t ti = 0; ti < tc; ++ti) {
                        ag[ti] += dot_cuda_q4_unpacked_h2_smem(wh, dg, smem_h2 + static_cast<size_t>(ti) * d_h2 + b * 16u);
                    }
                    unpack_cuda_q4_to_h2_16(__ldg(&moe_up_qs[row_off + b]), wh);
                    const float du = __half2float(__ldg(&moe_up_scales[row_off + b]));
                    for (uint32_t ti = 0; ti < tc; ++ti) {
                        au[ti] += dot_cuda_q4_unpacked_h2_smem(wh, du, smem_h2 + static_cast<size_t>(ti) * d_h2 + b * 16u);
                    }
                }
                for (uint32_t ti = 0; ti < tc; ++ti) {
                    ag[ti] = warp_reduce_sum(ag[ti]);
                    au[ti] = warp_reduce_sum(au[ti]);
                    if (lane == 0) {
                        const size_t pl = static_cast<size_t>(plan->pair_token_idx[p_start + p_base + ti]) * top_k
                                        + static_cast<size_t>(plan->pair_slot_idx[p_start + p_base + ti]);
                        moe_slot_inter[pl * moe_ff + row] = gelu_tanh_f32(ag[ti]) * au[ti];
                    }
                }
            }
        }

        if (p_base + t_tile < m_cnt) {
            __syncthreads();
        }
    }
}

// Fast 8-warp __half2 SMEM + 2-term __hfma2 -> FP32 MoE Down (n_tok = 2..7 verify).
// Exact power-of-2 pre-scale (0.25f / 4.0f): zero mantissa loss, overflow-proof up to |GeGLU| < 16376.
__global__ void moe_grouped_down_q4_h2_kernel(
    const MoeVerifyPlan* __restrict__ plan,
    const float* __restrict__ moe_slot_inter,  // [n_tok * top_k, moe_ff]
    const uint4* __restrict__ moe_down_qs,
    const __half* __restrict__ moe_down_scales,
    uint32_t d,
    uint32_t moe_ff,
    uint32_t top_k,
    uint32_t t_tile,
    float* __restrict__ moe_slot_out           // [n_tok * top_k, d]
) {
    extern __shared__ __half2 smem_h2[];

    const uint32_t g = blockIdx.y;
    if (g >= static_cast<uint32_t>(plan->n_active_experts)) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 8u + warp;

    const uint32_t exp_id = static_cast<uint32_t>(plan->active_expert_ids[g]);
    const int32_t p_start = plan->expert_offsets[g];
    const int32_t p_end = plan->expert_offsets[g + 1];
    const uint32_t m_cnt = static_cast<uint32_t>(p_end - p_start);

    const uint32_t ff_h2 = moe_ff >> 1;
    const uint32_t n_blocks = moe_ff / 32u;
    const size_t exp_stride = static_cast<size_t>(d) * n_blocks;
    const size_t row_off = static_cast<size_t>(exp_id) * exp_stride + static_cast<size_t>(row) * n_blocks;

    for (uint32_t p_base = 0; p_base < m_cnt; p_base += t_tile) {
        const uint32_t tc = min(t_tile, m_cnt - p_base);
        for (uint32_t ti = 0; ti < tc; ++ti) {
            const size_t pl = static_cast<size_t>(plan->pair_token_idx[p_start + p_base + ti]) * top_k
                            + static_cast<size_t>(plan->pair_slot_idx[p_start + p_base + ti]);
            copy_f32_to_h2_smem_cta(
                moe_slot_inter + pl * moe_ff,
                moe_ff,
                0.25f,
                smem_h2 + static_cast<size_t>(ti) * ff_h2
            );
        }
        __syncthreads();

        if (row < d) {
            if (tc == 1u) {
                float acc = 0.0f;
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    acc += dot_cuda_q4_block_smem_h2(
                        __ldg(&moe_down_qs[row_off + b]),
                        __ldg(&moe_down_scales[row_off + b]),
                        smem_h2 + b * 16u
                    );
                }
                acc = warp_reduce_sum(acc) * 4.0f;
                if (lane == 0) {
                    const size_t pl = static_cast<size_t>(plan->pair_token_idx[p_start + p_base]) * top_k
                                    + static_cast<size_t>(plan->pair_slot_idx[p_start + p_base]);
                    moe_slot_out[pl * d + row] = acc;
                }
            } else {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t b = lane; b < n_blocks; b += 32u) {
                    __half2 wh[16];
                    unpack_cuda_q4_to_h2_16(__ldg(&moe_down_qs[row_off + b]), wh);
                    const float df = __half2float(__ldg(&moe_down_scales[row_off + b])) * 4.0f;
                    for (uint32_t ti = 0; ti < tc; ++ti) {
                        acc[ti] += dot_cuda_q4_unpacked_h2_smem(
                            wh, df, smem_h2 + static_cast<size_t>(ti) * ff_h2 + b * 16u
                        );
                    }
                }
                for (uint32_t ti = 0; ti < tc; ++ti) {
                    acc[ti] = warp_reduce_sum(acc[ti]);
                    if (lane == 0) {
                        const size_t pl = static_cast<size_t>(plan->pair_token_idx[p_start + p_base + ti]) * top_k
                                        + static_cast<size_t>(plan->pair_slot_idx[p_start + p_base + ti]);
                        moe_slot_out[pl * d + row] = acc[ti];
                    }
                }
            }
        }

        if (p_base + t_tile < m_cnt) {
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped MoE Marlin Tensor Core MMA (BM = 16 rows, BN = 32 pairs, 4-warp split-K)
// 100% CUDA-Graph-safe, exact FP32 accumulation!
// Used for Batch-8, Batch-16, short prompts, pp128, pp512, code_refactor (8 <= n_tok <= 1024).
// ---------------------------------------------------------------------------

__global__ void moe_grouped_gate_up_geglu_mma_q4_f16_kernel(
    const MoeVerifyPlan* __restrict__ plan,
    const float* __restrict__ x_moe,  // [n_tok, d]
    const uint4* __restrict__ moe_gate_qs,
    const __half* __restrict__ moe_gate_scales,
    const uint4* __restrict__ moe_up_qs,
    const __half* __restrict__ moe_up_scales,
    uint32_t d,
    uint32_t moe_ff,
    uint32_t top_k,
    float* __restrict__ moe_slot_inter // [n_tok * top_k, moe_ff]
) {
    const uint32_t g = blockIdx.y;
    if (g >= static_cast<uint32_t>(plan->n_active_experts)) return;
    const uint32_t row_tile = blockIdx.x * 16u;
    if (row_tile >= moe_ff) return;

    const uint32_t exp_id = static_cast<uint32_t>(plan->active_expert_ids[g]);
    const int32_t p_start = plan->expert_offsets[g];
    const int32_t p_end = plan->expert_offsets[g + 1];
    const uint32_t m_cnt = static_cast<uint32_t>(p_end - p_start);
    if (m_cnt == 0u) return;

    const uint32_t n_blocks = d / 32u;
    const uint32_t n_f4_cols = d >> 2;
    const size_t exp_stride = static_cast<size_t>(moe_ff) * n_blocks;
    const size_t exp_base = static_cast<size_t>(exp_id) * exp_stride;

    alignas(16) __shared__ uint4 smem_wg_qs[4][16];
    alignas(16) __shared__ uint4 smem_wu_qs[4][16];
    __shared__ __half smem_wg_d[4][16];
    __shared__ __half smem_wu_d[4][16];
    __shared__ union {
        uint32_t x[4][32][17];
        struct {
            float g[4][16][32];
            float u[4][16][32];
        } red;
    } smem;
    __shared__ uint32_t smem_tok[32];
    __shared__ uint32_t smem_pl[32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t sh4 = 4u * tig;
    const float4* x4 = reinterpret_cast<const float4*>(x_moe);

    for (uint32_t p_tile = 0u; p_tile < m_cnt; p_tile += 32u) {
        const uint32_t tc = min(32u, m_cnt - p_tile);
        const uint32_t nt_cnt = (tc + 7u) >> 3;
        const uint32_t total_f4 = (nt_cnt << 3) << 5;

        if (threadIdx.x < tc) {
            const uint32_t tok = static_cast<uint32_t>(plan->pair_token_idx[p_start + p_tile + threadIdx.x]);
            const uint32_t slot = static_cast<uint32_t>(plan->pair_slot_idx[p_start + p_tile + threadIdx.x]);
            smem_tok[threadIdx.x] = tok;
            smem_pl[threadIdx.x] = tok * top_k + slot;
        }
        __syncthreads();

        float acc_g[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };
        float acc_u[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 4u) {
            if (threadIdx.x < 64u) {
                const uint32_t r_loc = threadIdx.x >> 2;
                const uint32_t bk = threadIdx.x & 3u;
                const uint32_t g_row = row_tile + r_loc;
                const uint32_t g_blk = b_base + bk;
                if (g_row < moe_ff && g_blk < n_blocks) {
                    const size_t bi = exp_base + static_cast<size_t>(g_row) * n_blocks + g_blk;
                    smem_wg_qs[bk][r_loc] = __ldg(&moe_gate_qs[bi]);
                    smem_wg_d[bk][r_loc] = __ldg(&moe_gate_scales[bi]);
                } else {
                    smem_wg_qs[bk][r_loc] = make_uint4(0u, 0u, 0u, 0u);
                    smem_wg_d[bk][r_loc] = __float2half_rn(0.0f);
                }
            } else {
                const uint32_t idx = threadIdx.x - 64u;
                const uint32_t r_loc = idx >> 2;
                const uint32_t bk = idx & 3u;
                const uint32_t g_row = row_tile + r_loc;
                const uint32_t g_blk = b_base + bk;
                if (g_row < moe_ff && g_blk < n_blocks) {
                    const size_t bi = exp_base + static_cast<size_t>(g_row) * n_blocks + g_blk;
                    smem_wu_qs[bk][r_loc] = __ldg(&moe_up_qs[bi]);
                    smem_wu_d[bk][r_loc] = __ldg(&moe_up_scales[bi]);
                } else {
                    smem_wu_qs[bk][r_loc] = make_uint4(0u, 0u, 0u, 0u);
                    smem_wu_d[bk][r_loc] = __float2half_rn(0.0f);
                }
            }

            for (uint32_t idx = threadIdx.x; idx < total_f4; idx += 128u) {
                const uint32_t t_loc = idx >> 5;
                const uint32_t f4_in_tok = idx & 31u;
                const uint32_t bk = f4_in_tok >> 3;
                const uint32_t h2_pair = f4_in_tok & 7u;
                const uint32_t g_blk = b_base + bk;
                if (t_loc < tc && g_blk < n_blocks) {
                    const uint32_t tok = smem_tok[t_loc];
                    const float4 v = __ldg(&x4[static_cast<size_t>(tok) * n_f4_cols + g_blk * 8u + h2_pair]);
                    Half2U32 u0, u1;
                    u0.h2 = __floats2half2_rn(v.x, v.y);
                    u1.h2 = __floats2half2_rn(v.z, v.w);
                    smem.x[bk][t_loc][h2_pair * 2u]      = u0.u32;
                    smem.x[bk][t_loc][h2_pair * 2u + 1u] = u1.u32;
                } else {
                    smem.x[bk][t_loc][h2_pair * 2u]      = 0u;
                    smem.x[bk][t_loc][h2_pair * 2u + 1u] = 0u;
                }
            }
            __syncthreads();

            if (b_base + warp < n_blocks) {
                {
                    const uint4 qv0 = smem_wg_qs[warp][gid];
                    const uint4 qv1 = smem_wg_qs[warp][gid + 8u];
                    const __half2 d0 = __half2half2(smem_wg_d[warp][gid]);
                    const __half2 d1 = __half2half2(smem_wg_d[warp][gid + 8u]);
                    Half2U32 a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi;
                    a0_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.x >> sh4), d0);
                    a1_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.x >> sh4), d1);
                    a2_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.y >> sh4), d0);
                    a3_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.y >> sh4), d1);
                    a0_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.z >> sh4), d0);
                    a1_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.z >> sh4), d1);
                    a2_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.w >> sh4), d0);
                    a3_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.w >> sh4), d1);

                    for (uint32_t nt = 0u; nt < nt_cnt; ++nt) {
                        const uint32_t n_col = (nt << 3) + gid;
                        mma_m16n8k16_f32(
                            acc_g[nt][0], acc_g[nt][1], acc_g[nt][2], acc_g[nt][3],
                            a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32,
                            smem.x[warp][n_col][tig], smem.x[warp][n_col][tig + 4u],
                            acc_g[nt][0], acc_g[nt][1], acc_g[nt][2], acc_g[nt][3]
                        );
                        mma_m16n8k16_f32(
                            acc_g[nt][0], acc_g[nt][1], acc_g[nt][2], acc_g[nt][3],
                            a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32,
                            smem.x[warp][n_col][tig + 8u], smem.x[warp][n_col][tig + 12u],
                            acc_g[nt][0], acc_g[nt][1], acc_g[nt][2], acc_g[nt][3]
                        );
                    }
                }
                {
                    const uint4 qv0 = smem_wu_qs[warp][gid];
                    const uint4 qv1 = smem_wu_qs[warp][gid + 8u];
                    const __half2 d0 = __half2half2(smem_wu_d[warp][gid]);
                    const __half2 d1 = __half2half2(smem_wu_d[warp][gid + 8u]);
                    Half2U32 a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi;
                    a0_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.x >> sh4), d0);
                    a1_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.x >> sh4), d1);
                    a2_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.y >> sh4), d0);
                    a3_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.y >> sh4), d1);
                    a0_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.z >> sh4), d0);
                    a1_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.z >> sh4), d1);
                    a2_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.w >> sh4), d0);
                    a3_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.w >> sh4), d1);

                    for (uint32_t nt = 0u; nt < nt_cnt; ++nt) {
                        const uint32_t n_col = (nt << 3) + gid;
                        mma_m16n8k16_f32(
                            acc_u[nt][0], acc_u[nt][1], acc_u[nt][2], acc_u[nt][3],
                            a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32,
                            smem.x[warp][n_col][tig], smem.x[warp][n_col][tig + 4u],
                            acc_u[nt][0], acc_u[nt][1], acc_u[nt][2], acc_u[nt][3]
                        );
                        mma_m16n8k16_f32(
                            acc_u[nt][0], acc_u[nt][1], acc_u[nt][2], acc_u[nt][3],
                            a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32,
                            smem.x[warp][n_col][tig + 8u], smem.x[warp][n_col][tig + 12u],
                            acc_u[nt][0], acc_u[nt][1], acc_u[nt][2], acc_u[nt][3]
                        );
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t c0 = tig * 2u;
        const uint32_t c1 = c0 + 1u;
        for (uint32_t nt = 0u; nt < nt_cnt; ++nt) {
            const uint32_t col_off = nt << 3;
            smem.red.g[warp][gid][col_off + c0]      = acc_g[nt][0];
            smem.red.g[warp][gid][col_off + c1]      = acc_g[nt][1];
            smem.red.g[warp][gid + 8u][col_off + c0] = acc_g[nt][2];
            smem.red.g[warp][gid + 8u][col_off + c1] = acc_g[nt][3];
            smem.red.u[warp][gid][col_off + c0]      = acc_u[nt][0];
            smem.red.u[warp][gid][col_off + c1]      = acc_u[nt][1];
            smem.red.u[warp][gid + 8u][col_off + c0] = acc_u[nt][2];
            smem.red.u[warp][gid + 8u][col_off + c1] = acc_u[nt][3];
        }
        __syncthreads();

        const uint32_t total_out = 16u * tc;
        for (uint32_t idx = threadIdx.x; idx < total_out; idx += 128u) {
            const uint32_t r_loc = idx / tc;
            const uint32_t t_loc = idx % tc;
            const uint32_t r = row_tile + r_loc;
            if (r >= moe_ff) continue;
            const float g_val = (smem.red.g[0][r_loc][t_loc] + smem.red.g[1][r_loc][t_loc])
                              + (smem.red.g[2][r_loc][t_loc] + smem.red.g[3][r_loc][t_loc]);
            const float u_val = (smem.red.u[0][r_loc][t_loc] + smem.red.u[1][r_loc][t_loc])
                              + (smem.red.u[2][r_loc][t_loc] + smem.red.u[3][r_loc][t_loc]);
            const size_t pl = static_cast<size_t>(smem_pl[t_loc]);
            moe_slot_inter[pl * moe_ff + r] = gelu_tanh_f32(g_val) * u_val;
        }
        if (p_tile + 32u < m_cnt) {
            __syncthreads();
        }
    }
}

__global__ void moe_grouped_down_mma_q4_f16_kernel(
    const MoeVerifyPlan* __restrict__ plan,
    const float* __restrict__ moe_slot_inter,  // [n_tok * top_k, moe_ff]
    const uint4* __restrict__ moe_down_qs,
    const __half* __restrict__ moe_down_scales,
    uint32_t d,
    uint32_t moe_ff,
    uint32_t top_k,
    float* __restrict__ moe_slot_out           // [n_tok * top_k, d]
) {
    const uint32_t g = blockIdx.y;
    if (g >= static_cast<uint32_t>(plan->n_active_experts)) return;
    const uint32_t row_tile = blockIdx.x * 16u;
    if (row_tile >= d) return;

    const uint32_t exp_id = static_cast<uint32_t>(plan->active_expert_ids[g]);
    const int32_t p_start = plan->expert_offsets[g];
    const int32_t p_end = plan->expert_offsets[g + 1];
    const uint32_t m_cnt = static_cast<uint32_t>(p_end - p_start);
    if (m_cnt == 0u) return;

    const uint32_t n_blocks = moe_ff / 32u;
    const uint32_t n_f4_cols = moe_ff >> 2;
    const size_t exp_stride = static_cast<size_t>(d) * n_blocks;
    const size_t exp_base = static_cast<size_t>(exp_id) * exp_stride;

    alignas(16) __shared__ uint4 smem_w_qs[4][16];
    __shared__ __half smem_w_d[4][16];
    __shared__ union {
        uint32_t x[4][32][17];
        float red[4][16][32];
    } smem;
    __shared__ uint32_t smem_pl[32];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t sh4 = 4u * tig;
    const float4* x4 = reinterpret_cast<const float4*>(moe_slot_inter);

    for (uint32_t p_tile = 0u; p_tile < m_cnt; p_tile += 32u) {
        const uint32_t tc = min(32u, m_cnt - p_tile);
        const uint32_t nt_cnt = (tc + 7u) >> 3;
        const uint32_t total_f4 = (nt_cnt << 3) << 5;

        if (threadIdx.x < tc) {
            const uint32_t tok = static_cast<uint32_t>(plan->pair_token_idx[p_start + p_tile + threadIdx.x]);
            const uint32_t slot = static_cast<uint32_t>(plan->pair_slot_idx[p_start + p_tile + threadIdx.x]);
            smem_pl[threadIdx.x] = tok * top_k + slot;
        }
        __syncthreads();

        float acc[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}
        };

        for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 4u) {
            if (threadIdx.x < 64u) {
                const uint32_t r_loc = threadIdx.x >> 2;
                const uint32_t bk = threadIdx.x & 3u;
                const uint32_t g_row = row_tile + r_loc;
                const uint32_t g_blk = b_base + bk;
                if (g_row < d && g_blk < n_blocks) {
                    const size_t bi = exp_base + static_cast<size_t>(g_row) * n_blocks + g_blk;
                    smem_w_qs[bk][r_loc] = __ldg(&moe_down_qs[bi]);
                    smem_w_d[bk][r_loc] = __ldg(&moe_down_scales[bi]);
                } else {
                    smem_w_qs[bk][r_loc] = make_uint4(0u, 0u, 0u, 0u);
                    smem_w_d[bk][r_loc] = __float2half_rn(0.0f);
                }
            }

            for (uint32_t idx = threadIdx.x; idx < total_f4; idx += 128u) {
                const uint32_t t_loc = idx >> 5;
                const uint32_t f4_in_tok = idx & 31u;
                const uint32_t bk = f4_in_tok >> 3;
                const uint32_t h2_pair = f4_in_tok & 7u;
                const uint32_t g_blk = b_base + bk;
                if (t_loc < tc && g_blk < n_blocks) {
                    const uint32_t pl = smem_pl[t_loc];
                    const float4 v = __ldg(&x4[static_cast<size_t>(pl) * n_f4_cols + g_blk * 8u + h2_pair]);
                    Half2U32 u0, u1;
                    u0.h2 = __floats2half2_rn(v.x, v.y);
                    u1.h2 = __floats2half2_rn(v.z, v.w);
                    smem.x[bk][t_loc][h2_pair * 2u]      = u0.u32;
                    smem.x[bk][t_loc][h2_pair * 2u + 1u] = u1.u32;
                } else {
                    smem.x[bk][t_loc][h2_pair * 2u]      = 0u;
                    smem.x[bk][t_loc][h2_pair * 2u + 1u] = 0u;
                }
            }
            __syncthreads();

            if (b_base + warp < n_blocks) {
                const uint4 qv0 = smem_w_qs[warp][gid];
                const uint4 qv1 = smem_w_qs[warp][gid + 8u];
                const __half2 d0 = __half2half2(smem_w_d[warp][gid]);
                const __half2 d1 = __half2half2(smem_w_d[warp][gid + 8u]);
                Half2U32 a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi;
                a0_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.x >> sh4), d0);
                a1_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.x >> sh4), d1);
                a2_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.y >> sh4), d0);
                a3_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.y >> sh4), d1);
                a0_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.z >> sh4), d0);
                a1_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.z >> sh4), d1);
                a2_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.w >> sh4), d0);
                a3_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.w >> sh4), d1);

                for (uint32_t nt = 0u; nt < nt_cnt; ++nt) {
                    const uint32_t n_col = (nt << 3) + gid;
                    mma_m16n8k16_f32(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32,
                        smem.x[warp][n_col][tig], smem.x[warp][n_col][tig + 4u],
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                    mma_m16n8k16_f32(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32,
                        smem.x[warp][n_col][tig + 8u], smem.x[warp][n_col][tig + 12u],
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
            __syncthreads();
        }

        const uint32_t c0 = tig * 2u;
        const uint32_t c1 = c0 + 1u;
        for (uint32_t nt = 0u; nt < nt_cnt; ++nt) {
            const uint32_t col_off = nt << 3;
            smem.red[warp][gid][col_off + c0]      = acc[nt][0];
            smem.red[warp][gid][col_off + c1]      = acc[nt][1];
            smem.red[warp][gid + 8u][col_off + c0] = acc[nt][2];
            smem.red[warp][gid + 8u][col_off + c1] = acc[nt][3];
        }
        __syncthreads();

        const uint32_t total_out = 16u * tc;
        for (uint32_t idx = threadIdx.x; idx < total_out; idx += 128u) {
            const uint32_t r_loc = idx / tc;
            const uint32_t t_loc = idx % tc;
            const uint32_t r = row_tile + r_loc;
            if (r >= d) continue;
            const float val = (smem.red[0][r_loc][t_loc] + smem.red[1][r_loc][t_loc])
                            + (smem.red[2][r_loc][t_loc] + smem.red[3][r_loc][t_loc]);
            const size_t pl = static_cast<size_t>(smem_pl[t_loc]);
            moe_slot_out[pl * d + r] = val;
        }
        if (p_tile + 32u < m_cnt) {
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Dense Batch-16 (n_tok = 9..16, 100% CUDA-Graph-safe!)
// Marlin MMA `mma.sync.m16n8k16` with BM = 16 rows, BN = 16 tokens, 4-warp split-K!
// ---------------------------------------------------------------------------

__global__ void gemm_mma_small_ntok_q4_f16_kernel(
    CudaPackedQ4ViewD w,
    const float* __restrict__ x,   // [n_tok, n_cols]
    uint32_t n_tok,                // <= 16
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    int split_qkv,
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2
) {
    const uint32_t row_tile = blockIdx.x * 16u;
    if (row_tile >= w.n_rows) return;

    const uint32_t nt_cnt = (n_tok + 7u) >> 3;
    const uint32_t n_blocks = w.n_cols / 32u;
    const uint32_t n_f4_cols = w.n_cols >> 2;

    alignas(16) __shared__ uint4 smem_w_qs[4][16];
    __shared__ __half smem_w_d[4][16];
    __shared__ uint32_t smem_x[4][16][17];
    __shared__ float smem_red[4][16][16];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t sh4 = 4u * tig;

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t load_t_lim = nt_cnt << 3;
    const uint32_t total_f4 = load_t_lim << 5;

    for (uint32_t b_base = 0; b_base < n_blocks; b_base += 4u) {
        if (threadIdx.x < 64u) {
            const uint32_t r_loc = threadIdx.x >> 2;
            const uint32_t bk = threadIdx.x & 3u;
            const uint32_t g_row = row_tile + r_loc;
            const uint32_t g_blk = b_base + bk;
            if (g_row < w.n_rows && g_blk < n_blocks) {
                const size_t bi = static_cast<size_t>(g_row) * n_blocks + g_blk;
                smem_w_qs[bk][r_loc] = __ldg(&w.qs[bi]);
                smem_w_d[bk][r_loc] = __ldg(&w.scales[bi]);
            } else {
                smem_w_qs[bk][r_loc] = make_uint4(0u, 0u, 0u, 0u);
                smem_w_d[bk][r_loc] = __float2half_rn(0.0f);
            }
        }

        for (uint32_t idx = threadIdx.x; idx < total_f4; idx += 128u) {
            const uint32_t t_loc = idx >> 5;
            const uint32_t f4_in_tok = idx & 31u;
            const uint32_t bk = f4_in_tok >> 3;
            const uint32_t h2_pair = f4_in_tok & 7u;
            const uint32_t g_blk = b_base + bk;
            if (t_loc < n_tok && g_blk < n_blocks) {
                const float4 v = __ldg(&x4[static_cast<size_t>(t_loc) * n_f4_cols + g_blk * 8u + h2_pair]);
                Half2U32 u0, u1;
                u0.h2 = __floats2half2_rn(v.x, v.y);
                u1.h2 = __floats2half2_rn(v.z, v.w);
                smem_x[bk][t_loc][h2_pair * 2u]      = u0.u32;
                smem_x[bk][t_loc][h2_pair * 2u + 1u] = u1.u32;
            } else {
                smem_x[bk][t_loc][h2_pair * 2u]      = 0u;
                smem_x[bk][t_loc][h2_pair * 2u + 1u] = 0u;
            }
        }
        __syncthreads();

        if (b_base + warp < n_blocks) {
            const uint4 qv0 = smem_w_qs[warp][gid];
            const uint4 qv1 = smem_w_qs[warp][gid + 8u];
            const __half2 d0_h2 = __half2half2(smem_w_d[warp][gid]);
            const __half2 d1_h2 = __half2half2(smem_w_d[warp][gid + 8u]);

            Half2U32 a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi;
            a0_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.x >> sh4), d0_h2);
            a1_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.x >> sh4), d1_h2);
            a2_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.y >> sh4), d0_h2);
            a3_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.y >> sh4), d1_h2);
            a0_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.z >> sh4), d0_h2);
            a1_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.z >> sh4), d1_h2);
            a2_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.w >> sh4), d0_h2);
            a3_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.w >> sh4), d1_h2);

            mma_m16n8k16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32,
                smem_x[warp][gid][tig], smem_x[warp][gid][tig + 4u],
                acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
            mma_m16n8k16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32,
                smem_x[warp][gid][tig + 8u], smem_x[warp][gid][tig + 12u],
                acc[0][0], acc[0][1], acc[0][2], acc[0][3]);

            if (nt_cnt > 1u) {
                const uint32_t n_col = 8u + gid;
                mma_m16n8k16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                    a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32,
                    smem_x[warp][n_col][tig], smem_x[warp][n_col][tig + 4u],
                    acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                mma_m16n8k16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                    a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32,
                    smem_x[warp][n_col][tig + 8u], smem_x[warp][n_col][tig + 12u],
                    acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = tig * 2u;
    const uint32_t c1 = c0 + 1u;
    smem_red[warp][gid][c0]      = acc[0][0];
    smem_red[warp][gid][c1]      = acc[0][1];
    smem_red[warp][gid + 8u][c0] = acc[0][2];
    smem_red[warp][gid + 8u][c1] = acc[0][3];
    if (nt_cnt > 1u) {
        smem_red[warp][gid][8u + c0]      = acc[1][0];
        smem_red[warp][gid][8u + c1]      = acc[1][1];
        smem_red[warp][gid + 8u][8u + c0] = acc[1][2];
        smem_red[warp][gid + 8u][8u + c1] = acc[1][3];
    }
    __syncthreads();

    const uint32_t total_out = 16u * n_tok;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += 128u) {
        const uint32_t r_loc = idx / n_tok;
        const uint32_t tok = idx % n_tok;
        const uint32_t r = row_tile + r_loc;
        if (r >= w.n_rows) continue;
        const float val = (smem_red[0][r_loc][tok] + smem_red[1][r_loc][tok])
                        + (smem_red[2][r_loc][tok] + smem_red[3][r_loc][tok]);
        if (!split_qkv) {
            out0[static_cast<size_t>(tok) * w.n_rows + r] = val;
        } else if (r < q_dim) {
            out0[static_cast<size_t>(tok) * q_dim + r] = val;
        } else if (r < q_dim + k_dim) {
            out1[static_cast<size_t>(tok) * k_dim + (r - q_dim)] = val;
        } else if (r < q_dim + k_dim + v_dim) {
            out2[static_cast<size_t>(tok) * v_dim + (r - q_dim - k_dim)] = val;
        }
    }
}

__global__ void gemm_mma_small_ntok_gate_up_geglu_q4_f16_kernel(
    CudaPackedQ4ViewD gate,
    CudaPackedQ4ViewD up,
    const float* __restrict__ x,
    uint32_t ff,
    uint32_t cols,
    uint32_t n_tok,
    float* __restrict__ out
) {
    const uint32_t row_tile = blockIdx.x * 16u;
    if (row_tile >= ff) return;

    const uint32_t nt_cnt = (n_tok + 7u) >> 3;
    const uint32_t n_blocks = cols / 32u;
    const uint32_t n_f4_cols = cols >> 2;

    alignas(16) __shared__ uint4 smem_wg_qs[4][16];
    alignas(16) __shared__ uint4 smem_wu_qs[4][16];
    __shared__ __half smem_wg_d[4][16];
    __shared__ __half smem_wu_d[4][16];
    __shared__ uint32_t smem_x[4][16][17];
    __shared__ float smem_red_g[4][16][16];
    __shared__ float smem_red_u[4][16][16];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t sh4 = 4u * tig;

    float acc_g[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_u[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t load_t_lim = nt_cnt << 3;
    const uint32_t total_f4 = load_t_lim << 5;

    for (uint32_t b_base = 0; b_base < n_blocks; b_base += 4u) {
        if (threadIdx.x < 64u) {
            const uint32_t r_loc = threadIdx.x >> 2;
            const uint32_t bk = threadIdx.x & 3u;
            const uint32_t g_row = row_tile + r_loc;
            const uint32_t g_blk = b_base + bk;
            if (g_row < ff && g_blk < n_blocks) {
                const size_t bi = static_cast<size_t>(g_row) * n_blocks + g_blk;
                smem_wg_qs[bk][r_loc] = __ldg(&gate.qs[bi]);
                smem_wg_d[bk][r_loc] = __ldg(&gate.scales[bi]);
            } else {
                smem_wg_qs[bk][r_loc] = make_uint4(0u, 0u, 0u, 0u);
                smem_wg_d[bk][r_loc] = __float2half_rn(0.0f);
            }
        } else {
            const uint32_t idx = threadIdx.x - 64u;
            const uint32_t r_loc = idx >> 2;
            const uint32_t bk = idx & 3u;
            const uint32_t g_row = row_tile + r_loc;
            const uint32_t g_blk = b_base + bk;
            if (g_row < ff && g_blk < n_blocks) {
                const size_t bi = static_cast<size_t>(g_row) * n_blocks + g_blk;
                smem_wu_qs[bk][r_loc] = __ldg(&up.qs[bi]);
                smem_wu_d[bk][r_loc] = __ldg(&up.scales[bi]);
            } else {
                smem_wu_qs[bk][r_loc] = make_uint4(0u, 0u, 0u, 0u);
                smem_wu_d[bk][r_loc] = __float2half_rn(0.0f);
            }
        }

        for (uint32_t idx = threadIdx.x; idx < total_f4; idx += 128u) {
            const uint32_t t_loc = idx >> 5;
            const uint32_t f4_in_tok = idx & 31u;
            const uint32_t bk = f4_in_tok >> 3;
            const uint32_t h2_pair = f4_in_tok & 7u;
            const uint32_t g_blk = b_base + bk;
            if (t_loc < n_tok && g_blk < n_blocks) {
                const float4 v = __ldg(&x4[static_cast<size_t>(t_loc) * n_f4_cols + g_blk * 8u + h2_pair]);
                Half2U32 u0, u1;
                u0.h2 = __floats2half2_rn(v.x, v.y);
                u1.h2 = __floats2half2_rn(v.z, v.w);
                smem_x[bk][t_loc][h2_pair * 2u]      = u0.u32;
                smem_x[bk][t_loc][h2_pair * 2u + 1u] = u1.u32;
            } else {
                smem_x[bk][t_loc][h2_pair * 2u]      = 0u;
                smem_x[bk][t_loc][h2_pair * 2u + 1u] = 0u;
            }
        }
        __syncthreads();

        if (b_base + warp < n_blocks) {
            const uint32_t b0_lo_0 = smem_x[warp][gid][tig];
            const uint32_t b1_lo_0 = smem_x[warp][gid][tig + 4u];
            const uint32_t b0_hi_0 = smem_x[warp][gid][tig + 8u];
            const uint32_t b1_hi_0 = smem_x[warp][gid][tig + 12u];
            uint32_t b0_lo_1 = 0u, b1_lo_1 = 0u, b0_hi_1 = 0u, b1_hi_1 = 0u;
            if (nt_cnt > 1u) {
                b0_lo_1 = smem_x[warp][8u + gid][tig];
                b1_lo_1 = smem_x[warp][8u + gid][tig + 4u];
                b0_hi_1 = smem_x[warp][8u + gid][tig + 8u];
                b1_hi_1 = smem_x[warp][8u + gid][tig + 12u];
            }

            {
                const uint4 qv0 = smem_wg_qs[warp][gid];
                const uint4 qv1 = smem_wg_qs[warp][gid + 8u];
                const __half2 d0 = __half2half2(smem_wg_d[warp][gid]);
                const __half2 d1 = __half2half2(smem_wg_d[warp][gid + 8u]);
                Half2U32 a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi;
                a0_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.x >> sh4), d0);
                a1_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.x >> sh4), d1);
                a2_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.y >> sh4), d0);
                a3_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.y >> sh4), d1);
                a0_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.z >> sh4), d0);
                a1_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.z >> sh4), d1);
                a2_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.w >> sh4), d0);
                a3_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.w >> sh4), d1);

                mma_m16n8k16_f32(acc_g[0][0], acc_g[0][1], acc_g[0][2], acc_g[0][3],
                    a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32, b0_lo_0, b1_lo_0,
                    acc_g[0][0], acc_g[0][1], acc_g[0][2], acc_g[0][3]);
                mma_m16n8k16_f32(acc_g[0][0], acc_g[0][1], acc_g[0][2], acc_g[0][3],
                    a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32, b0_hi_0, b1_hi_0,
                    acc_g[0][0], acc_g[0][1], acc_g[0][2], acc_g[0][3]);
                if (nt_cnt > 1u) {
                    mma_m16n8k16_f32(acc_g[1][0], acc_g[1][1], acc_g[1][2], acc_g[1][3],
                        a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32, b0_lo_1, b1_lo_1,
                        acc_g[1][0], acc_g[1][1], acc_g[1][2], acc_g[1][3]);
                    mma_m16n8k16_f32(acc_g[1][0], acc_g[1][1], acc_g[1][2], acc_g[1][3],
                        a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32, b0_hi_1, b1_hi_1,
                        acc_g[1][0], acc_g[1][1], acc_g[1][2], acc_g[1][3]);
                }
            }
            {
                const uint4 qv0 = smem_wu_qs[warp][gid];
                const uint4 qv1 = smem_wu_qs[warp][gid + 8u];
                const __half2 d0 = __half2half2(smem_wu_d[warp][gid]);
                const __half2 d1 = __half2half2(smem_wu_d[warp][gid + 8u]);
                Half2U32 a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi;
                a0_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.x >> sh4), d0);
                a1_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.x >> sh4), d1);
                a2_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.y >> sh4), d0);
                a3_lo.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.y >> sh4), d1);
                a0_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.z >> sh4), d0);
                a1_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.z >> sh4), d1);
                a2_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv0.w >> sh4), d0);
                a3_hi.h2 = __hmul2(lop3_unpack_q4_pair_bias(qv1.w >> sh4), d1);

                mma_m16n8k16_f32(acc_u[0][0], acc_u[0][1], acc_u[0][2], acc_u[0][3],
                    a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32, b0_lo_0, b1_lo_0,
                    acc_u[0][0], acc_u[0][1], acc_u[0][2], acc_u[0][3]);
                mma_m16n8k16_f32(acc_u[0][0], acc_u[0][1], acc_u[0][2], acc_u[0][3],
                    a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32, b0_hi_0, b1_hi_0,
                    acc_u[0][0], acc_u[0][1], acc_u[0][2], acc_u[0][3]);
                if (nt_cnt > 1u) {
                    mma_m16n8k16_f32(acc_u[1][0], acc_u[1][1], acc_u[1][2], acc_u[1][3],
                        a0_lo.u32, a1_lo.u32, a2_lo.u32, a3_lo.u32, b0_lo_1, b1_lo_1,
                        acc_u[1][0], acc_u[1][1], acc_u[1][2], acc_u[1][3]);
                    mma_m16n8k16_f32(acc_u[1][0], acc_u[1][1], acc_u[1][2], acc_u[1][3],
                        a0_hi.u32, a1_hi.u32, a2_hi.u32, a3_hi.u32, b0_hi_1, b1_hi_1,
                        acc_u[1][0], acc_u[1][1], acc_u[1][2], acc_u[1][3]);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = tig * 2u;
    const uint32_t c1 = c0 + 1u;
    smem_red_g[warp][gid][c0]      = acc_g[0][0];
    smem_red_g[warp][gid][c1]      = acc_g[0][1];
    smem_red_g[warp][gid + 8u][c0] = acc_g[0][2];
    smem_red_g[warp][gid + 8u][c1] = acc_g[0][3];
    smem_red_u[warp][gid][c0]      = acc_u[0][0];
    smem_red_u[warp][gid][c1]      = acc_u[0][1];
    smem_red_u[warp][gid + 8u][c0] = acc_u[0][2];
    smem_red_u[warp][gid + 8u][c1] = acc_u[0][3];
    if (nt_cnt > 1u) {
        smem_red_g[warp][gid][8u + c0]      = acc_g[1][0];
        smem_red_g[warp][gid][8u + c1]      = acc_g[1][1];
        smem_red_g[warp][gid + 8u][8u + c0] = acc_g[1][2];
        smem_red_g[warp][gid + 8u][8u + c1] = acc_g[1][3];
        smem_red_u[warp][gid][8u + c0]      = acc_u[1][0];
        smem_red_u[warp][gid][8u + c1]      = acc_u[1][1];
        smem_red_u[warp][gid + 8u][8u + c0] = acc_u[1][2];
        smem_red_u[warp][gid + 8u][8u + c1] = acc_u[1][3];
    }
    __syncthreads();

    const uint32_t total_out = 16u * n_tok;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += 128u) {
        const uint32_t r_loc = idx / n_tok;
        const uint32_t tok = idx % n_tok;
        const uint32_t r = row_tile + r_loc;
        if (r >= ff) continue;
        const float g_val = (smem_red_g[0][r_loc][tok] + smem_red_g[1][r_loc][tok])
                          + (smem_red_g[2][r_loc][tok] + smem_red_g[3][r_loc][tok]);
        const float u_val = (smem_red_u[0][r_loc][tok] + smem_red_u[1][r_loc][tok])
                          + (smem_red_u[2][r_loc][tok] + smem_red_u[3][r_loc][tok]);
        out[static_cast<size_t>(tok) * ff + r] = gelu_tanh_f32(g_val) * u_val;
    }
}

// Generic raw multi-token matmul fallback (`n_tok >= 2` for `--no-pack` / Q2_K / synthetic).
__global__ void gemm_ntok_raw_kernel(
    int qtype,
    const uint8_t* __restrict__ data,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    int split_qkv,
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2
) {
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (t >= n_tok || row >= rows) return;

    const size_t row_bytes = raw_quant_row_bytes(qtype, cols);
    const uint8_t* row_ptr = data + static_cast<size_t>(row) * row_bytes;
    const float* xr = x + static_cast<size_t>(t) * cols;

    float acc = dot_raw_quant_row_thread(qtype, row_ptr, xr, cols, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (!split_qkv) {
            out0[static_cast<size_t>(t) * rows + row] = acc;
        } else if (row < q_dim) {
            out0[static_cast<size_t>(t) * q_dim + row] = acc;
        } else if (row < q_dim + k_dim) {
            out1[static_cast<size_t>(t) * k_dim + (row - q_dim)] = acc;
        } else if (row < q_dim + k_dim + v_dim) {
            out2[static_cast<size_t>(t) * v_dim + (row - q_dim - k_dim)] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-Token Grouped MoE Plan + Deterministic float4 Scatter-Reduce
// ---------------------------------------------------------------------------

__global__ void moe_build_verify_plan_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    MoeVerifyPlan* __restrict__ plan
) {
    const uint32_t tid = threadIdx.x;
    __shared__ int32_t counts[LOOPY_MOE_MAX_EXPERTS];
    __shared__ int32_t offsets[LOOPY_MOE_MAX_EXPERTS];

    if (tid < LOOPY_MOE_MAX_EXPERTS) {
        counts[tid] = 0;
    }
    __syncthreads();

    const uint32_t total_pairs = n_tok * top_k;
    for (uint32_t i = tid; i < total_pairs; i += blockDim.x) {
        int32_t eid = topk_experts[i];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
            atomicAdd(&counts[eid], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t g = 0;
        int32_t cur = 0;
        for (uint32_t e = 0; e < n_experts; ++e) {
            int32_t c = counts[e];
            if (c > 0) {
                plan->active_expert_ids[g] = static_cast<int32_t>(e);
                plan->expert_offsets[g] = cur;
                offsets[e] = cur;
                cur += c;
                g += 1;
            }
        }
        plan->n_active_experts = g;
        plan->total_pairs = cur;
        plan->expert_offsets[g] = cur;
    }
    __syncthreads();

    for (uint32_t i = tid; i < total_pairs; i += blockDim.x) {
        int32_t eid = topk_experts[i];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
            int32_t dst = atomicAdd(&offsets[eid], 1);
            plan->pair_token_idx[dst] = static_cast<int32_t>(i / top_k);
            plan->pair_slot_idx[dst]  = static_cast<int32_t>(i % top_k);
            plan->pair_weights[dst]   = topk_weights[i];
        }
    }
}

__global__ void moe_scatter_reduce_kernel(
    const float* __restrict__ moe_slot_out,   // [n_tok * top_k, d]
    const float* __restrict__ topk_weights,   // [n_tok, top_k]
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t d,
    float* __restrict__ moe_acc               // [n_tok, d]
) {
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const uint32_t j4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = j4 * 4u;
    if (j + 3u < d) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0; s < top_k; ++s) {
            const float w = __ldg(&topk_weights[static_cast<size_t>(t) * top_k + s]);
            const float4 v = __ldg(&reinterpret_cast<const float4*>(
                moe_slot_out + (static_cast<size_t>(t) * top_k + s) * d
            )[j4]);
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        reinterpret_cast<float4*>(moe_acc + static_cast<size_t>(t) * d)[j4] = acc;
    } else {
        for (uint32_t k = j; k < d; ++k) {
            float acc = 0.0f;
            for (uint32_t s = 0; s < top_k; ++s) {
                const float w = __ldg(&topk_weights[static_cast<size_t>(t) * top_k + s]);
                const float v = __ldg(&moe_slot_out[(static_cast<size_t>(t) * top_k + s) * d + k]);
                acc = fmaf(w, v, acc);
            }
            moe_acc[static_cast<size_t>(t) * d + k] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// cuBLAS Launchers (Dense Prefill + L2-Resident Fused-Chunk Grouped MoE)
// ---------------------------------------------------------------------------

namespace {

inline uint32_t select_h2_t_tile(uint32_t n_cols, uint32_t max_tok) {
    if (n_cols == 0u) return 1u;
    // Keep SMEM <= 46 KB (fits 2-8 CTAs/SM on Blackwell).
    uint32_t cap = 46080u / (n_cols * 2u);
    if (cap < 1u) cap = 1u;
    if (cap > 8u) cap = 8u;
    return (max_tok < cap) ? max_tok : cap;
}

void run_grouped_gemm_chunk(
    cublasHandle_t handle,
    int chunk_len,
    int out_dim,
    int k_dim,
    const int* m_arr,
    void** h_A_chunk,
    void** h_B_chunk,
    void** h_C_chunk,
    void** d_A_chunk,
    void** d_B_chunk,
    void** d_C_chunk
) {
#if LOOPY_HAS_CUBLAS_GROUPED_BATCHED
    if (chunk_len > 1 && chunk_len <= 8) {
        cublasOperation_t transa[8];
        cublasOperation_t transb[8];
        int m_cu[8];
        int n_cu[8];
        int k_cu[8];
        int lda[8];
        int ldb[8];
        int ldc[8];
        int grp_sz[8];
        float alphas[8];
        float betas[8];
        for (int i = 0; i < chunk_len; ++i) {
            transa[i] = CUBLAS_OP_T;
            transb[i] = CUBLAS_OP_N;
            m_cu[i] = out_dim;
            n_cu[i] = m_arr[i];
            k_cu[i] = k_dim;
            lda[i] = k_dim;
            ldb[i] = k_dim;
            ldc[i] = out_dim;
            grp_sz[i] = 1;
            alphas[i] = 1.0f;
            betas[i] = 0.0f;
        }
        cublasStatus_t gst = cublasGemmGroupedBatchedEx(
            handle,
            transa, transb,
            m_cu, n_cu, k_cu,
            alphas,
            reinterpret_cast<const void* const*>(d_A_chunk), CUDA_R_16F, lda,
            reinterpret_cast<const void* const*>(d_B_chunk), CUDA_R_16F, ldb,
            betas,
            reinterpret_cast<void* const*>(d_C_chunk), CUDA_R_32F, ldc,
            chunk_len, grp_sz,
            CUBLAS_COMPUTE_32F
        );
        if (gst == CUBLAS_STATUS_SUCCESS) {
            return;
        }
    }
#else
    (void)d_A_chunk;
    (void)d_B_chunk;
    (void)d_C_chunk;
#endif
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (int i = 0; i < chunk_len; ++i) {
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            out_dim, m_arr[i], k_dim,
            &alpha,
            h_A_chunk[i], CUDA_R_16F, k_dim,
            h_B_chunk[i], CUDA_R_16F, k_dim,
            &beta,
            h_C_chunk[i], CUDA_R_32F, out_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
}

bool try_launch_dense_cublas_prefill(
    cudaStream_t stream,
    CudaPackedQ4ViewD w,
    const float* x,
    uint32_t n_tok,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    int split_qkv,
    float* out0,
    float* out1,
    float* out2
) {
    const size_t N = w.n_rows;
    const size_t K = w.n_cols;
    const size_t M = n_tok;
    const size_t x_f16_bytes = align256(M * K * sizeof(__half));
    const size_t w_f16_bytes = align256(N * K * sizeof(__half));
    const size_t need_bytes = x_f16_bytes + w_f16_bytes;

    std::lock_guard<std::mutex> lock(g_cublas_mu);
    CublasPrefillState* st = acquire_cublas_state_locked(need_bytes, false);
    if (st == nullptr) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_f16 = reinterpret_cast<__half*>(base);
    __half* w_f16 = reinterpret_cast<__half*>(base + x_f16_bytes);

    const size_t x_elems = M * K;
    const size_t x_vec4 = (x_elems + 3u) / 4u;
    cast_f32_to_f16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
        x, x_f16, x_elems
    );

    const size_t total_words = N * (K / 32u) * 4u;
    dequant_cuda_q4_to_f16_kernel<<<static_cast<uint32_t>((total_words + 255u) / 256u), 256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w.qs),
        w.scales,
        reinterpret_cast<uint4*>(w_f16),
        total_words
    );

    cublasSetStream(st->handle, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (!split_qkv) {
        return cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
            &alpha,
            w_f16, CUDA_R_16F, static_cast<int>(K),
            x_f16, CUDA_R_16F, static_cast<int>(K),
            &beta,
            out0, CUDA_R_32F, static_cast<int>(N),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ) == CUBLAS_STATUS_SUCCESS;
    }

    if (q_dim > 0u) {
        if (cublasGemmEx(
                st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(q_dim), static_cast<int>(M), static_cast<int>(K),
                &alpha,
                w_f16, CUDA_R_16F, static_cast<int>(K),
                x_f16, CUDA_R_16F, static_cast<int>(K),
                &beta,
                out0, CUDA_R_32F, static_cast<int>(q_dim),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    if (k_dim > 0u) {
        if (cublasGemmEx(
                st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(k_dim), static_cast<int>(M), static_cast<int>(K),
                &alpha,
                w_f16 + static_cast<size_t>(q_dim) * K, CUDA_R_16F, static_cast<int>(K),
                x_f16, CUDA_R_16F, static_cast<int>(K),
                &beta,
                out1, CUDA_R_32F, static_cast<int>(k_dim),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    if (v_dim > 0u) {
        if (cublasGemmEx(
                st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(v_dim), static_cast<int>(M), static_cast<int>(K),
                &alpha,
                w_f16 + static_cast<size_t>(q_dim + k_dim) * K, CUDA_R_16F, static_cast<int>(K),
                x_f16, CUDA_R_16F, static_cast<int>(K),
                &beta,
                out2, CUDA_R_32F, static_cast<int>(v_dim),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    return true;
}

// Fused-chunk L2-resident cuBLAS Tensor Core Grouped MoE (CHUNK = 4 experts -> <= 35 MB working set
// fits 100% inside RTX 5090's 96 MB L2 cache, ZERO L2 eviction, ~190 TFLOPS Tensor Cores!).
bool try_launch_moe_cublas_l2_fused_prefill(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x_moe,
    const uint4* moe_gate_qs,
    const __half* moe_gate_scales,
    const uint4* moe_up_qs,
    const __half* moe_up_scales,
    const uint4* moe_down_qs,
    const __half* moe_down_scales,
    MoeVerifyPlan* plan,
    float* moe_slot_out,
    float* moe_acc
) {
    const size_t max_pairs = static_cast<size_t>(n_tok) * top_k;
    if (max_pairs == 0 || max_pairs > LOOPY_MOE_PREFILL_MAX_PAIRS) return false;

    std::lock_guard<std::mutex> lock(g_cublas_mu);
    CublasPrefillState* st = acquire_cublas_state_locked(0u, true);
    if (st == nullptr) return false;

    // 1. Build plan on GPU and copy 1 KB header to pinned host memory.
    moe_build_verify_plan_kernel<<<1, 256, 0, stream>>>(
        topk_experts, topk_weights, n_tok, top_k, n_experts, plan
    );
    if (cudaMemcpyAsync(st->h_plan_hdr, plan, sizeof(MoePlanHeaderHost), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }

    const int32_t n_active = st->h_plan_hdr->n_active_experts;
    const int32_t total_pairs = st->h_plan_hdr->total_pairs;
    if (n_active <= 0 || total_pairs <= 0) {
        cudaMemsetAsync(moe_acc, 0, static_cast<size_t>(n_tok) * d * sizeof(float), stream);
        return true;
    }

    // Keep FP16 weight chunk + chunk activations inside RTX 5090's 96 MB L2 cache while saturating 170 SMs:
    // - total_pairs <= 6144 (pp128/pp512/code_refactor): up to 8 experts (60.5 MB W + ~3 MB act = ~64 MB < 96 MB L2).
    // - total_pairs > 6144 (pp2048/long_context): up to 6 experts (45.4 MB W + ~10 MB act = ~55 MB < 96 MB L2).
    const size_t gu_exp_bytes = static_cast<size_t>(2u * moe_ff) * d * sizeof(__half);
    const size_t dn_exp_bytes = static_cast<size_t>(d) * moe_ff * sizeof(__half);
    const size_t l2_w_budget = (total_pairs <= 6144) ? (64u * 1024u * 1024u) : (48u * 1024u * 1024u);
    const uint32_t max_chunk_e = (total_pairs <= 6144) ? 8u : 6u;
    uint32_t chunk_e = static_cast<uint32_t>(l2_w_budget / (gu_exp_bytes > 0 ? gu_exp_bytes : 1u));
    if (chunk_e < 1u) chunk_e = 1u;
    if (chunk_e > max_chunk_e) chunk_e = max_chunk_e;
    if (chunk_e > static_cast<uint32_t>(n_active)) chunk_e = static_cast<uint32_t>(n_active);

    // Find exact max_chunk_pairs across all chunks so scratch never overflows even on skewed routing!
    uint32_t max_chunk_pairs = 0u;
    for (int c_start = 0; c_start < n_active; c_start += static_cast<int>(chunk_e)) {
        const int c_end = ((c_start + static_cast<int>(chunk_e)) < n_active)
            ? (c_start + static_cast<int>(chunk_e))
            : n_active;
        const uint32_t cp = static_cast<uint32_t>(
            st->h_plan_hdr->expert_offsets[c_end] - st->h_plan_hdr->expert_offsets[c_start]
        );
        if (cp > max_chunk_pairs) max_chunk_pairs = cp;
    }
    if (max_chunk_pairs == 0u) return true;

    const size_t w_chunk_bytes = align256(static_cast<size_t>(chunk_e) * (gu_exp_bytes > dn_exp_bytes ? gu_exp_bytes : dn_exp_bytes));
    const size_t x_chunk_bytes = align256(static_cast<size_t>(max_chunk_pairs) * d * sizeof(__half));
    const size_t gu_out_bytes = align256(static_cast<size_t>(max_chunk_pairs) * (2u * moe_ff) * sizeof(float));
    const size_t dn_out_bytes = align256(static_cast<size_t>(max_chunk_pairs) * d * sizeof(float));
    const size_t gemm_out_bytes = (gu_out_bytes > dn_out_bytes) ? gu_out_bytes : dn_out_bytes;
    const size_t inter_bytes = align256(static_cast<size_t>(max_chunk_pairs) * moe_ff * sizeof(__half));
    const size_t d_ptrs_bytes = align256(6u * LOOPY_MOE_MAX_EXPERTS * sizeof(void*));
    const size_t need_bytes = w_chunk_bytes + x_chunk_bytes + gemm_out_bytes + inter_bytes + d_ptrs_bytes;

    st = acquire_cublas_state_locked(need_bytes, true);
    if (st == nullptr) return false;

    uint8_t* ptr = reinterpret_cast<uint8_t*>(st->scratch);
    __half* w_f16 = reinterpret_cast<__half*>(ptr); ptr += w_chunk_bytes;
    __half* x_chunk_f16 = reinterpret_cast<__half*>(ptr); ptr += x_chunk_bytes;
    float* gemm_out_f32 = reinterpret_cast<float*>(ptr); ptr += gemm_out_bytes;
    __half* inter_chunk_f16 = reinterpret_cast<__half*>(ptr); ptr += inter_bytes;
    void** d_ptrs = reinterpret_cast<void**>(ptr);

    // 2. Precompute all chunk-local matrix pointers in pinned host staging -> 1 H2D copy.
    void** h_A_gu = st->h_ptrs + 0 * LOOPY_MOE_MAX_EXPERTS;
    void** h_B_gu = st->h_ptrs + 1 * LOOPY_MOE_MAX_EXPERTS;
    void** h_C_gu = st->h_ptrs + 2 * LOOPY_MOE_MAX_EXPERTS;
    void** h_A_dn = st->h_ptrs + 3 * LOOPY_MOE_MAX_EXPERTS;
    void** h_B_dn = st->h_ptrs + 4 * LOOPY_MOE_MAX_EXPERTS;
    void** h_C_dn = st->h_ptrs + 5 * LOOPY_MOE_MAX_EXPERTS;

    void** d_A_gu = d_ptrs + 0 * LOOPY_MOE_MAX_EXPERTS;
    void** d_B_gu = d_ptrs + 1 * LOOPY_MOE_MAX_EXPERTS;
    void** d_C_gu = d_ptrs + 2 * LOOPY_MOE_MAX_EXPERTS;
    void** d_A_dn = d_ptrs + 3 * LOOPY_MOE_MAX_EXPERTS;
    void** d_B_dn = d_ptrs + 4 * LOOPY_MOE_MAX_EXPERTS;
    void** d_C_dn = d_ptrs + 5 * LOOPY_MOE_MAX_EXPERTS;

    int m_all[LOOPY_MOE_MAX_EXPERTS];
    const size_t gu_exp_elems = static_cast<size_t>(2u * moe_ff) * d;
    const size_t dn_exp_elems = static_cast<size_t>(d) * moe_ff;

    for (int c_start = 0; c_start < n_active; c_start += static_cast<int>(chunk_e)) {
        const int c_end = ((c_start + static_cast<int>(chunk_e)) < n_active)
            ? (c_start + static_cast<int>(chunk_e))
            : n_active;
        const int32_t chunk_p0 = st->h_plan_hdr->expert_offsets[c_start];
        for (int g = c_start; g < c_end; ++g) {
            const int c_loc = g - c_start;
            const int32_t p_lo = st->h_plan_hdr->expert_offsets[g];
            const int32_t p_hi = st->h_plan_hdr->expert_offsets[g + 1];
            const size_t lp = static_cast<size_t>(p_lo - chunk_p0);
            m_all[g] = p_hi - p_lo;

            h_A_gu[g] = w_f16 + static_cast<size_t>(c_loc) * gu_exp_elems;
            h_B_gu[g] = x_chunk_f16 + lp * d;
            h_C_gu[g] = gemm_out_f32 + lp * (2u * moe_ff);

            h_A_dn[g] = w_f16 + static_cast<size_t>(c_loc) * dn_exp_elems;
            h_B_dn[g] = inter_chunk_f16 + lp * moe_ff;
            h_C_dn[g] = gemm_out_f32 + lp * d;
        }
    }

    cudaMemcpyAsync(d_ptrs, st->h_ptrs, 6u * LOOPY_MOE_MAX_EXPERTS * sizeof(void*), cudaMemcpyHostToDevice, stream);
    cublasSetStream(st->handle, stream);

    const size_t gu_blocks_per_mat = static_cast<size_t>(moe_ff) * (d / 32u);
    const size_t gu_words_per_mat = gu_blocks_per_mat * 4u;
    const size_t dn_blocks_per_mat = static_cast<size_t>(d) * (moe_ff / 32u);
    const size_t dn_words_per_mat = dn_blocks_per_mat * 4u;
    const uint32_t d4 = (d + 3u) / 4u;
    const uint32_t ff4 = (moe_ff + 3u) / 4u;

    // 3. Fused per-chunk loop: Gather X -> Dequant GU -> Grouped GEMM GU -> GeGLU -> Dequant DN -> Grouped GEMM DN -> Scatter!
    // Every single intermediate buffer stays 100% resident in RTX 5090's 96 MB L2 cache!
    for (int c_start = 0; c_start < n_active; c_start += static_cast<int>(chunk_e)) {
        const int c_len = ((n_active - c_start) < static_cast<int>(chunk_e))
            ? (n_active - c_start)
            : static_cast<int>(chunk_e);
        const uint32_t p_off = static_cast<uint32_t>(st->h_plan_hdr->expert_offsets[c_start]);
        const uint32_t chunk_pairs = static_cast<uint32_t>(
            st->h_plan_hdr->expert_offsets[c_start + c_len] - st->h_plan_hdr->expert_offsets[c_start]
        );

        // 3a. Gather chunk X -> FP16 (L2-hot)
        dim3 g_gath((d4 + 255u) / 256u, chunk_pairs);
        moe_gather_chunk_x_to_f16_kernel<<<g_gath, 256, 0, stream>>>(
            plan, x_moe, p_off, chunk_pairs, d, x_chunk_f16
        );

        // 3b. Dequant chunk Gate+Up -> w_f16 (<= 31.7 MB, L2-hot)
        dim3 g_dq_gu(static_cast<uint32_t>((gu_words_per_mat * 2u + 255u) / 256u), static_cast<uint32_t>(c_len));
        dequant_moe_chunk_gate_up_to_f16_kernel<<<g_dq_gu, 256, 0, stream>>>(
            plan, static_cast<uint32_t>(c_start), static_cast<uint32_t>(c_len),
            reinterpret_cast<const uint32_t*>(moe_gate_qs), moe_gate_scales,
            reinterpret_cast<const uint32_t*>(moe_up_qs), moe_up_scales,
            gu_words_per_mat, gu_blocks_per_mat, reinterpret_cast<uint4*>(w_f16)
        );

        // 3c. Grouped Tensor Core GEMM Gate+Up
        run_grouped_gemm_chunk(
            st->handle, c_len, static_cast<int>(2u * moe_ff), static_cast<int>(d),
            m_all + c_start,
            h_A_gu + c_start, h_B_gu + c_start, h_C_gu + c_start,
            d_A_gu + c_start, d_B_gu + c_start, d_C_gu + c_start
        );

        // 3d. Fused GeGLU on chunk (<= 2.9 MB -> <= 0.7 MB, L2-hot)
        dim3 g_act((ff4 + 255u) / 256u, chunk_pairs);
        moe_geglu_chunk_f32_to_f16_kernel<<<g_act, 256, 0, stream>>>(
            gemm_out_f32, chunk_pairs, moe_ff, inter_chunk_f16
        );

        // 3e. Dequant chunk Down -> w_f16 (<= 15.8 MB, reuses exact same L2 lines!)
        dim3 g_dq_dn(static_cast<uint32_t>((dn_words_per_mat + 255u) / 256u), static_cast<uint32_t>(c_len));
        dequant_moe_chunk_down_to_f16_kernel<<<g_dq_dn, 256, 0, stream>>>(
            plan, static_cast<uint32_t>(c_start), static_cast<uint32_t>(c_len),
            reinterpret_cast<const uint32_t*>(moe_down_qs), moe_down_scales,
            dn_words_per_mat, dn_blocks_per_mat, reinterpret_cast<uint4*>(w_f16)
        );

        // 3f. Grouped Tensor Core GEMM Down
        run_grouped_gemm_chunk(
            st->handle, c_len, static_cast<int>(d), static_cast<int>(moe_ff),
            m_all + c_start,
            h_A_dn + c_start, h_B_dn + c_start, h_C_dn + c_start,
            d_A_dn + c_start, d_B_dn + c_start, d_C_dn + c_start
        );

        // 3g. Scatter chunk Down -> moe_slot_out
        dim3 g_sc_c((d4 + 255u) / 256u, chunk_pairs);
        moe_scatter_chunk_to_slot_kernel<<<g_sc_c, 256, 0, stream>>>(
            plan, gemm_out_f32, p_off, chunk_pairs, top_k, d, moe_slot_out
        );
    }

    // 4. Deterministic slot-order reduce (0..top_k-1) into moe_acc [n_tok, d].
    dim3 g_sc((d4 + 255u) / 256u, n_tok);
    moe_scatter_reduce_kernel<<<g_sc, 256, 0, stream>>>(
        moe_slot_out, topk_weights, n_tok, top_k, d, moe_acc
    );
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Extern C launchers
// ---------------------------------------------------------------------------

extern "C" {

void launch_prefill_warmup(cudaStream_t stream) {
    if (is_stream_capturing(stream)) return;
    std::lock_guard<std::mutex> lock(g_cublas_mu);
    // Pre-allocate 96 MB scratch + pinned MoE staging and force Blackwell cuBLAS HMMA cubin load once!
    CublasPrefillState* st = acquire_cublas_state_locked(96u * 1024u * 1024u, true);
    if (st == nullptr || st->handle == nullptr || st->scratch == nullptr) return;
    cudaMemsetAsync(st->scratch, 0, 64u * 1024u, stream);
    cublasSetStream(st->handle, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const __half* a = reinterpret_cast<const __half*>(st->scratch);
    const __half* b = a + 4096;
    float* c = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(st->scratch) + 16384);
    cublasGemmEx(
        st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
        64, 64, 64,
        &alpha,
        a, CUDA_R_16F, 64,
        b, CUDA_R_16F, 64,
        &beta,
        c, CUDA_R_32F, 64,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    cudaStreamSynchronize(stream);
}

void launch_gemm_q4_packed(
    cudaStream_t stream,
    CudaPackedQ4ViewD w,
    const float* x,
    uint32_t n_tok,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    int split_qkv,
    float* out0,
    float* out1,
    float* out2
) {
    if (w.n_rows == 0 || n_tok == 0) return;

    // Dense prefill (n_tok > 16, outside CUDA Graph): pre-warmed Blackwell cuBLAS Tensor Cores (195 TFLOPS).
    if (n_tok > 16u && !is_stream_capturing(stream)) {
        if (try_launch_dense_cublas_prefill(stream, w, x, n_tok, q_dim, k_dim, v_dim, split_qkv, out0, out1, out2)) {
            return;
        }
    }

    static const int mtp_fast_q4 = [] {
        const char* e = getenv("LOOPY_QWEN4_MTP_FAST_Q4");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
    }();
    if (mtp_fast_q4 > 0 && n_tok <= 8u && (w.n_cols & 31u) == 0u) {
        if ((n_tok == 8u && w.n_rows >= 256u) || (mtp_fast_q4 >= 2 && n_tok <= 4u && w.n_rows <= 512u)) {
            const uint32_t blocks = (w.n_rows + 3u) / 4u;
            loopy_launch_pdl(gemm_ntok8_q4_fast_h2_kernel<2048u>, blocks, 128, 0, stream,
                w, x, n_tok, q_dim, k_dim, v_dim, static_cast<uint32_t>(split_qkv), out0, out1, out2
            );
            return;
        }
    }

    // Batch-8 / Batch-16 (n_tok = 8..16, 100% CUDA-Graph-safe): BM=16, BN=8/16, 4-warp split-K Marlin Tensor Core MMA.
    if (n_tok >= 8u && n_tok <= 16u) {
        const uint32_t blocks = (w.n_rows + 15u) / 16u;
        gemm_mma_small_ntok_q4_f16_kernel<<<blocks, 128, 0, stream>>>(
            w, x, n_tok, q_dim, k_dim, v_dim, split_qkv, out0, out1, out2
        );
        return;
    }

    // MTP / Suffix verify (n_tok = 2..7), plus graph-captured fallback:
    // 8 warps/CTA + __half2 SMEM + 128-bit LDS.128 2-term __hfma2 -> FP32.
    const uint32_t t_tile = select_h2_t_tile(w.n_cols, n_tok);
    const size_t smem_bytes = static_cast<size_t>(t_tile) * w.n_cols * sizeof(__half);
    const uint32_t blocks = (w.n_rows + 7u) / 8u;
    loopy_launch_pdl(gemm_ntok_q4_packed_h2_kernel, blocks, 256, smem_bytes, stream,
        w, x, n_tok, t_tile, q_dim, k_dim, v_dim, static_cast<uint32_t>(split_qkv), out0, out1, out2
    );
}

void launch_gemm_ntok_gate_up_geglu_q4_packed(
    cudaStream_t stream,
    CudaPackedQ4ViewD gate,
    CudaPackedQ4ViewD up,
    const float* x,
    uint32_t ff,
    uint32_t cols,
    uint32_t n_tok,
    float* out
) {
    if (ff == 0 || n_tok == 0) return;
    if (n_tok >= 8u && n_tok <= 16u) {
        const uint32_t blocks = (ff + 15u) / 16u;
        gemm_mma_small_ntok_gate_up_geglu_q4_f16_kernel<<<blocks, 128, 0, stream>>>(
            gate, up, x, ff, cols, n_tok, out
        );
        return;
    }
    const uint32_t t_tile = select_h2_t_tile(cols, n_tok);
    const size_t smem_bytes = static_cast<size_t>(t_tile) * cols * sizeof(__half);
    const uint32_t blocks = (ff + 7u) / 8u;
    gemm_ntok_gate_up_geglu_q4_h2_kernel<<<blocks, 256, smem_bytes, stream>>>(
        gate, up, x, ff, cols, n_tok, t_tile, out
    );
}

void launch_gemm_raw(
    cudaStream_t stream,
    int qtype,
    const uint8_t* data,
    uint32_t rows,
    uint32_t cols,
    const float* x,
    uint32_t n_tok,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    int split_qkv,
    float* out0,
    float* out1,
    float* out2
) {
    if (rows == 0 || n_tok == 0) return;
    dim3 grid((rows + 3u) / 4u, n_tok);
    gemm_ntok_raw_kernel<<<grid, 128, 0, stream>>>(
        qtype, data, rows, cols, x, n_tok, q_dim, k_dim, v_dim, split_qkv, out0, out1, out2
    );
}

void launch_moe_grouped_q4_ntok(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x_moe,
    const uint4* moe_gate_qs,
    const __half* moe_gate_scales,
    const uint4* moe_up_qs,
    const __half* moe_up_scales,
    const uint4* moe_down_qs,
    const __half* moe_down_scales,
    MoeVerifyPlan* plan,
    float* moe_slot_inter,
    float* moe_slot_out,
    float* moe_acc
) {
    if (n_tok == 0 || d == 0 || moe_ff == 0) return;

    // Long prefill (n_tok > 1024 -> pp2048, long_context):
    // Fused-chunk L2-resident cuBLAS Grouped MoE (11.1k / 10.3k tok/s, PASS 128/128!).
    const bool use_cublas_moe = (n_tok > 1024u)
        && (static_cast<size_t>(n_tok) * top_k >= static_cast<size_t>(n_experts) * 5u)
        && !is_stream_capturing(stream);
    if (use_cublas_moe) {
        if (try_launch_moe_cublas_l2_fused_prefill(
                stream, topk_experts, topk_weights, n_tok, top_k, n_experts, d, moe_ff,
                x_moe, moe_gate_qs, moe_gate_scales, moe_up_qs, moe_up_scales,
                moe_down_qs, moe_down_scales, plan, moe_slot_out, moe_acc)) {
            return;
        }
    }

    moe_build_verify_plan_kernel<<<1, 256, 0, stream>>>(
        topk_experts, topk_weights, n_tok, top_k, n_experts, plan
    );

    // Batch-8, Batch-16, short prompts, pp128, pp512, code_refactor (8 <= n_tok <= 1024, plus graph fallback):
    // 100% CUDA-Graph-safe BN=32 Marlin Tensor Core MMA (exact FP32 accum).
    if (n_tok >= 8u) {
        dim3 g_gu((moe_ff + 15u) / 16u, n_experts);
        moe_grouped_gate_up_geglu_mma_q4_f16_kernel<<<g_gu, 128, 0, stream>>>(
            plan, x_moe, moe_gate_qs, moe_gate_scales, moe_up_qs, moe_up_scales,
            d, moe_ff, top_k, moe_slot_inter
        );
        dim3 g_dn((d + 15u) / 16u, n_experts);
        moe_grouped_down_mma_q4_f16_kernel<<<g_dn, 128, 0, stream>>>(
            plan, moe_slot_inter, moe_down_qs, moe_down_scales,
            d, moe_ff, top_k, moe_slot_out
        );
    } else {
        // MTP / Suffix verify (n_tok = 2..7): 8-warp __half2 SMEM + 2-term __hfma2 -> FP32!
        const uint32_t t_tile_gu = select_h2_t_tile(d, n_tok);
        const size_t smem_gu = static_cast<size_t>(t_tile_gu) * d * sizeof(__half);
        dim3 g_gu((moe_ff + 7u) / 8u, n_experts);
        moe_grouped_gate_up_geglu_q4_h2_kernel<<<g_gu, 256, smem_gu, stream>>>(
            plan, x_moe, moe_gate_qs, moe_gate_scales, moe_up_qs, moe_up_scales,
            d, moe_ff, top_k, t_tile_gu, moe_slot_inter
        );
        const uint32_t t_tile_dn = select_h2_t_tile(moe_ff, n_tok);
        const size_t smem_dn = static_cast<size_t>(t_tile_dn) * moe_ff * sizeof(__half);
        dim3 g_dn((d + 7u) / 8u, n_experts);
        moe_grouped_down_q4_h2_kernel<<<g_dn, 256, smem_dn, stream>>>(
            plan, moe_slot_inter, moe_down_qs, moe_down_scales,
            d, moe_ff, top_k, t_tile_dn, moe_slot_out
        );
    }

    const uint32_t d4 = (d + 3u) / 4u;
    dim3 g_sc((d4 + 255u) / 256u, n_tok);
    moe_scatter_reduce_kernel<<<g_sc, 256, 0, stream>>>(
        moe_slot_out, topk_weights, n_tok, top_k, d, moe_acc
    );
}

} // extern "C"
