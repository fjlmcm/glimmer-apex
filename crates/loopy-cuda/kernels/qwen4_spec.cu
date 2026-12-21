// Speculative-decoding helpers for the Qwen4 MTP draft head.
//
// The draft LM head only proposes tokens. The verify pass recomputes every position with the
// exact decode kernels, so the draft head may use a vocabulary shortlist and its own
// arithmetic without changing the generated text. It reads rows [0, n_base) of the Q8_0
// output matrix (BPE ids are roughly frequency ordered) plus an optional device list of extra
// row ids (prompt and history tokens above n_base), and reports the argmax token together
// with its softmax probability over the rows it scanned. The probability drives the adaptive
// draft length on the host.
#include "common.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

struct Qwen4DraftTop2 {
    uint32_t tok0;
    uint32_t tok1;
    float p0;
    float p1;
};

namespace {

constexpr uint32_t kDraftHeadWarps = 8u;
constexpr uint32_t kDraftDp4aWarps = 16u;
constexpr uint32_t kDraftHeadMaxGroups = 2048u;

struct alignas(8) DraftQ8_1Blk {
    int32_t qs[8];
    float d;
    int32_t s;
};
static_assert(sizeof(DraftQ8_1Blk) == 40, "DraftQ8_1Blk must be 40 bytes");

static int draft_sm_count() {
    static int cached_sm = 0;
    if (cached_sm > 0) return cached_sm;
    int dev = 0;
    int sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sms > 0) {
        cached_sm = sms;
        return sms;
    }
    return 128;
}

static uint32_t draft_wave_mult() {
    static const uint32_t mult = [] {
        const char* e = getenv("LOOPY_QWEN4_DRAFT_WAVE");
        const int v = (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
        return static_cast<uint32_t>(v < 1 ? 1 : (v > 12 ? 12 : v));
    }();
    return mult;
}

static bool draft_legacy_enabled() {
    static const bool on = [] {
        const char* e = getenv("LOOPY_QWEN4_DRAFT_LEGACY");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

// Merges (v1, s1) into (v, s), where s is sum(exp(l - v)) over the rows seen so far.
__device__ __forceinline__ void lse_merge(float& v, float& s, float v1, float s1) {
    if (v1 == -INFINITY) return;
    if (v1 > v) {
        s = s * __expf(v - v1) + s1;
        v = v1;
    } else {
        s += s1 * __expf(v1 - v);
    }
}

__device__ __forceinline__ uint2 draft_s8x4_to_h2u2_scaled(uint32_t q, __half2 d2) {
    const uint32_t u = q ^ 0x80808080u;
    const __half2 bias = __floats2half2_rn(1152.0f, 1152.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(u, 0x64646464u, 0x4140u);
    w1.u32 = __byte_perm(u, 0x64646464u, 0x4342u);
#else
    w0.u32 = (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8) | 0x64006400u;
    w1.u32 = ((u >> 16) & 0x000000FFu) | (((u >> 16) & 0x0000FF00u) << 8) | 0x64006400u;
#endif
    w0.h2 = __hmul2(__hsub2(w0.h2, bias), d2);
    w1.h2 = __hmul2(__hsub2(w1.h2, bias), d2);
    return make_uint2(w0.u32, w1.u32);
}

__device__ __forceinline__ float draft_dot_h2x4_u4(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3, uint4 xv
) {
    Half2U32 x0, x1, x2, x3;
    x0.u32 = xv.x;
    x1.u32 = xv.y;
    x2.u32 = xv.z;
    x3.u32 = xv.w;
    const float2 wf0 = __half22float2(w0), xf0 = __half22float2(x0.h2);
    const float2 wf1 = __half22float2(w1), xf1 = __half22float2(x1.h2);
    const float2 wf2 = __half22float2(w2), xf2 = __half22float2(x2.h2);
    const float2 wf3 = __half22float2(w3), xf3 = __half22float2(x3.h2);
    float acc0 = fmaf(wf0.x, xf0.x, wf0.y * xf0.y);
    float acc1 = fmaf(wf1.x, xf1.x, wf1.y * xf1.y);
    acc0 = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc0));
    acc1 = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc1));
    return acc0 + acc1;
}

__device__ __forceinline__ float draft_dot_q8_x8_h2_u4(uint2 q, __half d_h, uint4 xv) {
    const __half2 d2 = __half2half2(d_h);
    const uint2 a = draft_s8x4_to_h2u2_scaled(q.x, d2);
    const uint2 b = draft_s8x4_to_h2u2_scaled(q.y, d2);
    Half2U32 w0, w1, w2, w3;
    w0.u32 = a.x;
    w1.u32 = a.y;
    w2.u32 = b.x;
    w3.u32 = b.y;
    return draft_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, xv);
}

// CTA-cooperative quantization of n_blocks*32 floats into 8B-aligned linear Q8_1 blocks in SMEM.
// Uses loopy_ld_act so PDL dependencies remain intact. Caller must __syncthreads() after.
__device__ __forceinline__ void draft_quantize_x_to_q8_1_smem(
    const float* __restrict__ x,
    uint32_t n_blocks,
    DraftQ8_1Blk* __restrict__ smem_q8
) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t blk_tid = threadIdx.x >> 3;
    const uint32_t blks_per_iter = blockDim.x >> 3;

    for (uint32_t b_base = 0u; b_base < n_blocks; b_base += blks_per_iter) {
        const uint32_t b = b_base + blk_tid;
        const bool valid = (b < n_blocks);
        const float4 v = valid
            ? loopy_ld_act(&x4[static_cast<size_t>(b) * 8u + sub_lane])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        const int32_t q0 = __float2int_rn(v.x * id);
        const int32_t q1 = __float2int_rn(v.y * id);
        const int32_t q2 = __float2int_rn(v.z * id);
        const int32_t q3 = __float2int_rn(v.w * id);
        int32_t sq = q0 + q1 + q2 + q3;
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);

        const uint32_t b0 = static_cast<uint32_t>(q0) & 0xFFu;
        const uint32_t b1 = static_cast<uint32_t>(q1) & 0xFFu;
        const uint32_t b2 = static_cast<uint32_t>(q2) & 0xFFu;
        const uint32_t b3 = static_cast<uint32_t>(q3) & 0xFFu;
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

        if (valid) {
            smem_q8[b].qs[sub_lane] = static_cast<int32_t>(packed);
            if (sub_lane == 0u) {
                smem_q8[b].d = d;
                smem_q8[b].s = sq;
            }
        }
    }
}

__device__ __forceinline__ int32_t draft_dp4a_s8x4(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    return dp4a_s8x4_fallback(a, b, c);
#endif
}

template <uint32_t R, uint32_t NPF, bool CALC_LSE, bool FUSED_S2 = false>
__global__ void __launch_bounds__(512) qwen4_draft_head_q8_0_dp4a_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_base,
    uint32_t n_cols,
    const float* __restrict__ x,
    const uint32_t* __restrict__ extra_ids,
    const uint32_t* __restrict__ n_extra_ptr,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    float* __restrict__ partial_sums,
    unsigned int* done_counter,
    uint32_t* out_tokens,
    DeviceStepState* state,
    float* probs,
    uint32_t* tok_window
) {
    extern __shared__ DraftQ8_1Blk s_q8[];
    __shared__ float s_v[kDraftDp4aWarps];
    __shared__ float s_s[kDraftDp4aWarps];
    __shared__ uint32_t s_i[kDraftDp4aWarps];
    __shared__ bool s_last;

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g0 = blockIdx.x * kDraftDp4aWarps + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const bool pf_ok = (NPF > 0u) && ((g0 * R + (R - 1u)) < n_base);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (pf_ok) {
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const size_t row_blk = static_cast<size_t>(g0 * R + rr) * n_blocks;
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                        pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    draft_quantize_x_to_q8_1_smem(x, n_blocks, s_q8);
    __syncthreads();

    const uint32_t n_extra = (extra_ids != nullptr && n_extra_ptr != nullptr) ? loopy_ld_act(n_extra_ptr) : 0u;
    const uint32_t n_total = n_base + n_extra;
    const uint32_t n_row_groups = (n_total + R - 1u) / R;

    float best_v = -INFINITY;
    float sum = 0.0f;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t g = g0; g < n_row_groups; g += gridDim.x * kDraftDp4aWarps) {
        const uint32_t base_idx = g * R;
        uint32_t r_id[R];
        float acc[R];
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t idx = base_idx + rr;
            r_id[rr] = (idx < n_total) ? ((idx < n_base) ? idx : loopy_ld_act(&extra_ids[idx - n_base])) : 0xFFFFFFFFu;
            acc[rr] = 0.0f;
        }
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0 && pf_ok) {
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                        const float xd = s_q8[b].d;
#pragma unroll
                        for (uint32_t rr = 0u; rr < R; ++rr) {
                            const int32_t dp = draft_dp4a_s8x4(
                                static_cast<int32_t>(pq[rr][i].y),
                                static_cast<int32_t>(xq.y),
                                draft_dp4a_s8x4(static_cast<int32_t>(pq[rr][i].x), static_cast<int32_t>(xq.x), 0));
                            acc[rr] = fmaf(__half2float(pd[rr][i]) * xd, static_cast<float>(dp), acc[rr]);
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
#pragma unroll 4
        for (uint32_t b = b0; b < n_blocks; b += 8u) {
            const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
            const float xd = s_q8[b].d;
            const uint32_t idx8 = b * 4u + sub;
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const uint32_t r = r_id[rr];
                if (r != 0xFFFFFFFFu) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    const uint2 qw = __ldg(&wq[row_blk * 4u + idx8]);
                    const float wd = __half2float(__ldg(&w_scales[row_blk + b]));
                    const int32_t dp = draft_dp4a_s8x4(
                        static_cast<int32_t>(qw.y),
                        static_cast<int32_t>(xq.y),
                        draft_dp4a_s8x4(static_cast<int32_t>(qw.x), static_cast<int32_t>(xq.x), 0));
                    acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t r = r_id[rr];
            const float dot = warp_reduce_sum(acc[rr]);
            if (r != 0xFFFFFFFFu) {
                if (dot > best_v || (dot == best_v && r < best_i)) {
                    if constexpr (CALC_LSE) {
                        sum = (best_v == -INFINITY) ? 1.0f : sum * __expf(best_v - dot) + 1.0f;
                    }
                    best_v = dot;
                    best_i = r;
                } else if constexpr (CALC_LSE) {
                    sum += __expf(dot - best_v);
                }
            }
        }
    }

    if (lane == 0u) {
        s_v[warp] = best_v;
        s_s[warp] = sum;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < kDraftDp4aWarps) ? s_v[lane] : -INFINITY;
        float bs = (lane < kDraftDp4aWarps) ? s_s[lane] : 0.0f;
        uint32_t bi = (lane < kDraftDp4aWarps) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) bi = oi;
            if constexpr (CALC_LSE) {
                lse_merge(bv, bs, ov, os);
            } else if (ov > bv) {
                bv = ov;
            }
        }
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
            if constexpr (CALC_LSE) {
                partial_sums[blockIdx.x] = bs;
            }
        }
    }
    if constexpr (FUSED_S2) {
        if (done_counter != nullptr) {
            __syncthreads();
            if (threadIdx.x == 0u) {
                __threadfence();
                s_last = (atomicInc(done_counter, gridDim.x - 1u) == gridDim.x - 1u);
            }
            __syncthreads();
            if (!s_last) return;
            __threadfence();

            const uint32_t n_groups = gridDim.x;
            float fbv = -INFINITY;
            float fbs = 0.0f;
            uint32_t fbi = 0xFFFFFFFFu;
            for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
                const float gv = __ldcg(&partial_vals[g]);
                const uint32_t gi = __ldcg(&partial_idxs[g]);
                if (gv > fbv || (gv == fbv && gi < fbi)) fbi = gi;
                if constexpr (CALC_LSE) {
                    lse_merge(fbv, fbs, gv, __ldcg(&partial_sums[g]));
                } else if (gv > fbv) {
                    fbv = gv;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, fbv, off);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, fbs, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fbi, off);
                if (ov > fbv || (ov == fbv && oi < fbi)) fbi = oi;
                if constexpr (CALC_LSE) {
                    lse_merge(fbv, fbs, ov, os);
                } else if (ov > fbv) {
                    fbv = ov;
                }
            }
            if (lane == 0u) {
                s_v[warp] = fbv;
                s_s[warp] = fbs;
                s_i[warp] = fbi;
            }
            __syncthreads();
            if (warp == 0u) {
                float rbv = (lane < kDraftDp4aWarps) ? s_v[lane] : -INFINITY;
                float rbs = (lane < kDraftDp4aWarps) ? s_s[lane] : 0.0f;
                uint32_t rbi = (lane < kDraftDp4aWarps) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, rbv, off);
                    const float os = __shfl_xor_sync(0xFFFFFFFFu, rbs, off);
                    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, rbi, off);
                    if (ov > rbv || (ov == rbv && oi < rbi)) rbi = oi;
                    if constexpr (CALC_LSE) {
                        lse_merge(rbv, rbs, ov, os);
                    } else if (ov > rbv) {
                        rbv = ov;
                    }
                }
                if (lane == 0u) {
                    const bool none = (rbi == 0xFFFFFFFFu);
                    if (none) rbi = 0u;
                    const float p = (CALC_LSE && !none && rbs > 0.0f) ? 1.0f / rbs : 0.0f;
                    out_tokens[0] = rbi;
                    if (state != nullptr) {
                        const uint32_t c = loopy_ld_act(&state->chain_len);
                        const uint32_t pos = loopy_ld_act(&state->cur_pos);
                        state->out_tok = rbi;
                        state->cur_tok = rbi;
                        state->cur_pos = pos + 1u;
                        if (c < 64u) {
                            state->chain_tokens[c] = rbi;
                            state->chain_len = c + 1u;
                            if (probs != nullptr) probs[c] = p;
                            if (tok_window != nullptr) tok_window[c + 1u] = rbi;
                        }
                    } else if (probs != nullptr) {
                        probs[0] = p;
                    }
                }
            }
        }
    }
}

__global__ void qwen4_draft_head_q8_0_stage1_kernel(
    const uint2* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_base,
    uint32_t n_cols,
    const float* __restrict__ x,
    const uint32_t* __restrict__ extra_ids,
    const uint32_t* __restrict__ n_extra_ptr,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    float* __restrict__ partial_sums
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ __half2 sx_h2[];
    __shared__ float s_v[kDraftHeadWarps];
    __shared__ float s_s[kDraftHeadWarps];
    __shared__ uint32_t s_i[kDraftHeadWarps];

    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint2* smem_u2 = reinterpret_cast<uint2*>(sx_h2);
    const uint32_t c4 = n_cols >> 2;
    for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) {
        const float4 xv4 = loopy_ld_act(&x4[i]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(xv4.x, xv4.y);
        h1.h2 = __floats2half2_rn(xv4.z, xv4.w);
        smem_u2[i] = make_uint2(h0.u32, h1.u32);
    }
    __syncthreads();

    const uint32_t n_extra = (extra_ids != nullptr && n_extra_ptr != nullptr) ? loopy_ld_act(n_extra_ptr) : 0u;
    const uint32_t n_total = n_base + n_extra;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t stride = gridDim.x * kDraftHeadWarps;
    const uint4* smem_u4 = reinterpret_cast<const uint4*>(sx_h2);

    float best_v = -INFINITY;
    float sum = 0.0f;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t j = blockIdx.x * kDraftHeadWarps + warp; j < n_total; j += 2u * stride) {
        const uint32_t j1 = j + stride;
        const uint32_t r0 = (j < n_base) ? j : loopy_ld_act(&extra_ids[j - n_base]);
        const size_t row_blk0 = static_cast<size_t>(r0) * n_blocks;
        const uint2* r_qs0 = w_qs + row_blk0 * 4u;
        const __half* r_sc0 = w_scales + row_blk0;
        if (j1 < n_total) {
            const uint32_t r1 = (j1 < n_base) ? j1 : loopy_ld_act(&extra_ids[j1 - n_base]);
            const size_t row_blk1 = static_cast<size_t>(r1) * n_blocks;
            const uint2* r_qs1 = w_qs + row_blk1 * 4u;
            const __half* r_sc1 = w_scales + row_blk1;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                const uint4 xv = smem_u4[idx8];
                acc0 += draft_dot_q8_x8_h2_u4(__ldg(&r_qs0[idx8]), __ldg(&r_sc0[b]), xv);
                acc1 += draft_dot_q8_x8_h2_u4(__ldg(&r_qs1[idx8]), __ldg(&r_sc1[b]), xv);
            }
            const float dot0 = warp_reduce_sum(acc0);
            const float dot1 = warp_reduce_sum(acc1);
            if (dot0 > best_v || (dot0 == best_v && r0 < best_i)) {
                sum = (best_v == -INFINITY) ? 1.0f : sum * __expf(best_v - dot0) + 1.0f;
                best_v = dot0;
                best_i = r0;
            } else {
                sum += __expf(dot0 - best_v);
            }
            if (dot1 > best_v || (dot1 == best_v && r1 < best_i)) {
                sum = sum * __expf(best_v - dot1) + 1.0f;
                best_v = dot1;
                best_i = r1;
            } else {
                sum += __expf(dot1 - best_v);
            }
        } else {
            float acc0 = 0.0f;
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc0 += draft_dot_q8_x8_h2_u4(__ldg(&r_qs0[idx8]), __ldg(&r_sc0[b]), smem_u4[idx8]);
            }
            const float dot0 = warp_reduce_sum(acc0);
            if (dot0 > best_v || (dot0 == best_v && r0 < best_i)) {
                sum = (best_v == -INFINITY) ? 1.0f : sum * __expf(best_v - dot0) + 1.0f;
                best_v = dot0;
                best_i = r0;
            } else {
                sum += __expf(dot0 - best_v);
            }
        }
    }
    if (lane == 0u) {
        s_v[warp] = best_v;
        s_s[warp] = sum;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float v = s_v[0], s = s_s[0];
        uint32_t bi = s_i[0];
        for (uint32_t w = 1; w < kDraftHeadWarps; ++w) {
            const float wv = s_v[w];
            if (wv > v || (wv == v && s_i[w] < bi)) bi = s_i[w];
            lse_merge(v, s, wv, s_s[w]);
        }
        partial_vals[blockIdx.x] = v;
        partial_idxs[blockIdx.x] = bi;
        partial_sums[blockIdx.x] = s;
    }
}

// Reduces stage-1 partials to the draft token and its probability. Updates the chained draft
// state exactly like the decode argmax stage 2 (cur_tok, cur_pos, chain_tokens), stores the
// probability in probs[chain index] and, when tok_window is set, the token in
// tok_window[chain index + 1] so a verify window can be built without a host round trip.
__global__ void qwen4_draft_head_stage2_kernel(
    const float* __restrict__ partial_vals,
    const uint32_t* __restrict__ partial_idxs,
    const float* __restrict__ partial_sums,
    uint32_t n_groups,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    float* __restrict__ probs,
    uint32_t* __restrict__ tok_window
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_v[32];
    __shared__ float s_s[32];
    __shared__ uint32_t s_i[32];
    const bool calc_lse = (partial_sums != nullptr);
    float v = -INFINITY, s = 0.0f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const float gv = loopy_ld_act(&partial_vals[g]);
        const uint32_t gi = loopy_ld_act(&partial_idxs[g]);
        if (gv > v || (gv == v && gi < bi)) bi = gi;
        if (calc_lse) {
            lse_merge(v, s, gv, loopy_ld_act(&partial_sums[g]));
        } else if (gv > v) {
            v = gv;
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > v || (ov == v && oi < bi)) bi = oi;
        if (calc_lse) {
            lse_merge(v, s, ov, os);
        } else if (ov > v) {
            v = ov;
        }
    }
    if (lane == 0u) {
        s_v[warp] = v;
        s_s[warp] = s;
        s_i[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t n_warps = (blockDim.x + 31u) >> 5;
        float fv = s_v[0], fs = s_s[0];
        uint32_t fi = s_i[0];
        for (uint32_t w = 1; w < n_warps; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) fi = s_i[w];
            if (calc_lse) {
                lse_merge(fv, fs, s_v[w], s_s[w]);
            } else if (s_v[w] > fv) {
                fv = s_v[w];
            }
        }
        // When every logit is NaN no comparison succeeds and fi keeps its 0xFFFFFFFF start value.
        // Clamp it to a valid id so the chained draft step and the verify window never read
        // embedding rows out of range; the draft gets probability 0 and verify rejects it.
        const bool none = (fi == 0xFFFFFFFFu);
        if (none) fi = 0u;
        const float p = (calc_lse && !none && fs > 0.0f) ? 1.0f / fs : 0.0f;
        out_tokens[0] = fi;
        if (state != nullptr) {
            const uint32_t c = loopy_ld_act(&state->chain_len);
            const uint32_t pos = loopy_ld_act(&state->cur_pos);
            state->out_tok = fi;
            state->cur_tok = fi;
            state->cur_pos = pos + 1u;
            if (c < 64u) {
                state->chain_tokens[c] = fi;
                state->chain_len = c + 1u;
                if (probs != nullptr) probs[c] = p;
                if (tok_window != nullptr) tok_window[c + 1u] = fi;
            }
        } else if (probs != nullptr) {
            probs[0] = p;
        }
    }
}

}  // namespace

extern "C" int32_t loopy_cuda_qwen4_draft_head_q8_0(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (n_cols % 32u != 0u || n_base == 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
    const uint32_t n_blocks = n_cols / 32u;
    const size_t dp4a_smem = static_cast<size_t>(n_blocks) * sizeof(DraftQ8_1Blk);
    uint32_t n_groups = 0u;
    uint64_t ps_ptr = partial_sums;
    if (!draft_legacy_enabled() && dp4a_smem + 2048u <= 48u * 1024u) {
        constexpr uint32_t R = 2u;
        constexpr uint32_t NPF = 2u;
        n_groups = static_cast<uint32_t>(draft_sm_count()) * draft_wave_mult();
        const uint32_t min_groups = (n_base + (R * kDraftDp4aWarps) - 1u) / (R * kDraftDp4aWarps);
        if (n_groups > min_groups) n_groups = min_groups;
        if (n_groups > kDraftHeadMaxGroups) n_groups = kDraftHeadMaxGroups;
        if (n_groups == 0u) n_groups = 1u;
        const bool calc_lse = (partial_sums != 0u && probs != 0u);
        if (!calc_lse) ps_ptr = 0u;
        auto k1 = calc_lse ? qwen4_draft_head_q8_0_dp4a_stage1_kernel<R, NPF, true>
                           : qwen4_draft_head_q8_0_dp4a_stage1_kernel<R, NPF, false>;
        loopy_launch_pdl(
            k1,
            n_groups, kDraftDp4aWarps * 32u, dp4a_smem, st,
            reinterpret_cast<const uint4*>(static_cast<uintptr_t>(w_qs)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales)),
            n_base, n_cols,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(partial_vals)),
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(ps_ptr)),
            static_cast<unsigned int*>(nullptr),
            static_cast<uint32_t*>(nullptr),
            static_cast<DeviceStepState*>(nullptr),
            static_cast<float*>(nullptr),
            static_cast<uint32_t*>(nullptr));
    } else {
        n_groups = (n_base + 2u * kDraftHeadWarps - 1u) / (2u * kDraftHeadWarps);
        if (n_groups > kDraftHeadMaxGroups) n_groups = kDraftHeadMaxGroups;
        const size_t smem = static_cast<size_t>(n_cols) * sizeof(__half);
        loopy_launch_pdl(
            qwen4_draft_head_q8_0_stage1_kernel,
            n_groups, kDraftHeadWarps * 32u, smem, st,
            reinterpret_cast<const uint2*>(static_cast<uintptr_t>(w_qs)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales)),
            n_base, n_cols,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(partial_vals)),
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(partial_sums)));
    }
    loopy_launch_pdl(
        qwen4_draft_head_stage2_kernel,
        1u, 256u, 0u, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(partial_vals)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ps_ptr)),
        n_groups,
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(probs)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window)));
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_qwen4_draft_head_q8_0_fused(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums, uint64_t done_counter,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (n_cols % 32u != 0u || n_base == 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
    const uint32_t n_blocks = n_cols / 32u;
    const size_t dp4a_smem = static_cast<size_t>(n_blocks) * sizeof(DraftQ8_1Blk);
    if (draft_legacy_enabled() || dp4a_smem + 2048u > 48u * 1024u || done_counter == 0u) {
        return loopy_cuda_qwen4_draft_head_q8_0(
            stream, w_qs, w_scales, n_base, n_cols, x, extra_ids, n_extra_ptr,
            partial_vals, partial_idxs, partial_sums, out_tokens, state, probs, tok_window);
    }
    constexpr uint32_t R = 2u;
    constexpr uint32_t NPF = 2u;
    uint32_t n_groups = static_cast<uint32_t>(draft_sm_count()) * draft_wave_mult();
    const uint32_t min_groups = (n_base + (R * kDraftDp4aWarps) - 1u) / (R * kDraftDp4aWarps);
    if (n_groups > min_groups) n_groups = min_groups;
    if (n_groups > kDraftHeadMaxGroups) n_groups = kDraftHeadMaxGroups;
    if (n_groups == 0u) n_groups = 1u;
    const bool calc_lse = (partial_sums != 0u && probs != 0u);
    const uint64_t ps_ptr = calc_lse ? partial_sums : 0u;
    auto kf = calc_lse ? qwen4_draft_head_q8_0_dp4a_stage1_kernel<R, NPF, true, true>
                       : qwen4_draft_head_q8_0_dp4a_stage1_kernel<R, NPF, false, true>;
    loopy_launch_pdl(
        kf,
        n_groups, kDraftDp4aWarps * 32u, dp4a_smem, st,
        reinterpret_cast<const uint4*>(static_cast<uintptr_t>(w_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales)),
        n_base, n_cols,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(partial_vals)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ps_ptr)),
        reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(done_counter)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(probs)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window)));
    return static_cast<int32_t>(cudaGetLastError());
}

namespace {

__global__ void qwen4_repack_q8_0_to_q4_0_kernel(
    const int8_t* __restrict__ q8_qs,
    const __half* __restrict__ q8_scales,
    uint64_t total_blocks,
    uint32_t* __restrict__ q4_qs_u32,
    __half* __restrict__ q4_scales
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (blk >= total_blocks) return;

    const float d8 = __half2float(q8_scales[blk]);
    const float v = static_cast<float>(q8_qs[blk * 32ULL + lane]) * d8;
    float amax = fabsf(v);
    float vmax = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, vmax, off);
        if (oa > amax) {
            amax = oa;
            vmax = ov;
        }
    }
    const __half d4_h = __float2half_rn(vmax / -8.0f);
    const float d4 = __half2float(d4_h);
    const float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
    int32_t q = __float2int_rz(v * id4 + 8.5f);
    if (q < 0) q = 0;
    if (q > 15) q = 15;

    const int32_t q_mate = __shfl_xor_sync(0xFFFFFFFFu, q, 4);
    const uint32_t pair_byte = (static_cast<uint32_t>(q) & 0xFu) | ((static_cast<uint32_t>(q_mate) & 0xFu) << 4);
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, pair_byte, 1);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, pair_byte, 2);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, pair_byte, 3);
    if ((lane & 7u) == 0u) {
        const uint32_t sub = lane >> 3;
        q4_qs_u32[blk * 4ULL + sub] = pair_byte | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (lane == 0u) {
        q4_scales[blk] = d4_h;
    }
}

template <uint32_t R, uint32_t NPF, bool CALC_LSE>
__global__ void __launch_bounds__(512) qwen4_draft_head_q4_0_dp4a_fused_kernel(
    const uint32_t* __restrict__ q4_qs,
    const __half* __restrict__ q4_scales,
    const uint4* __restrict__ q8_qs,
    const __half* __restrict__ q8_scales,
    uint32_t n_base,
    uint32_t n_cols,
    const float* __restrict__ x,
    const uint32_t* __restrict__ extra_ids,
    const uint32_t* __restrict__ n_extra_ptr,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    float* __restrict__ partial_sums,
    unsigned int* __restrict__ done_counter,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    float* __restrict__ probs,
    uint32_t* __restrict__ tok_window
) {
    extern __shared__ DraftQ8_1Blk s_q8[];
    __shared__ float s_v[kDraftDp4aWarps];
    __shared__ float s_s[kDraftDp4aWarps];
    __shared__ uint32_t s_i[kDraftDp4aWarps];
    __shared__ bool s_last;

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g0 = blockIdx.x * kDraftDp4aWarps + warp;
    const bool pf_ok = (NPF > 0u) && ((g0 * R + (R - 1u)) < n_base);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint32_t pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (pf_ok) {
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const size_t row_blk = static_cast<size_t>(g0 * R + rr) * n_blocks;
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        pq[rr][i] = __ldg(&q4_qs[row_blk * 4u + b * 4u + sub]);
                        pd[rr][i] = __ldg(&q4_scales[row_blk + b]);
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    draft_quantize_x_to_q8_1_smem(x, n_blocks, s_q8);
    __syncthreads();

    const uint32_t n_extra = (extra_ids != nullptr && n_extra_ptr != nullptr) ? loopy_ld_act(n_extra_ptr) : 0u;
    const uint32_t n_total = n_base + n_extra;
    const uint32_t n_row_groups = (n_total + R - 1u) / R;
    const uint2* q8_wq = reinterpret_cast<const uint2*>(q8_qs);

    float best_v = -INFINITY;
    float sum = 0.0f;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t g = g0; g < n_row_groups; g += gridDim.x * kDraftDp4aWarps) {
        const uint32_t base_idx = g * R;
        uint32_t r_id[R];
        float acc[R];
        bool all_base = true;
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t idx = base_idx + rr;
            const uint32_t id = (idx < n_total) ? ((idx < n_base) ? idx : loopy_ld_act(&extra_ids[idx - n_base])) : 0xFFFFFFFFu;
            r_id[rr] = id;
            if (id >= n_base) all_base = false;
            acc[rr] = 0.0f;
        }
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0 && pf_ok) {
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                        const float xd = s_q8[b].d;
                        const int32_t s_corr = (sub == 0u) ? (8 * s_q8[b].s) : 0;
#pragma unroll
                        for (uint32_t rr = 0u; rr < R; ++rr) {
                            const uint32_t qw = pq[rr][i];
                            const int32_t w0 = static_cast<int32_t>(qw & 0x0F0F0F0Fu);
                            const int32_t w1 = static_cast<int32_t>((qw >> 4) & 0x0F0F0F0Fu);
                            const int32_t dp = draft_dp4a_s8x4(
                                w1, static_cast<int32_t>(xq.y),
                                draft_dp4a_s8x4(w0, static_cast<int32_t>(xq.x), 0)) - s_corr;
                            acc[rr] = fmaf(__half2float(pd[rr][i]) * xd, static_cast<float>(dp), acc[rr]);
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
        if (all_base) {
#pragma unroll 4
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                const float xd = s_q8[b].d;
                const int32_t s_corr = (sub == 0u) ? (8 * s_q8[b].s) : 0;
                const uint32_t idx8 = b * 4u + sub;
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    const size_t row_blk = static_cast<size_t>(r_id[rr]) * n_blocks;
                    const uint32_t qw = __ldg(&q4_qs[row_blk * 4u + idx8]);
                    const float wd = __half2float(__ldg(&q4_scales[row_blk + b]));
                    const int32_t w0 = static_cast<int32_t>(qw & 0x0F0F0F0Fu);
                    const int32_t w1 = static_cast<int32_t>((qw >> 4) & 0x0F0F0F0Fu);
                    const int32_t dp = draft_dp4a_s8x4(
                        w1, static_cast<int32_t>(xq.y),
                        draft_dp4a_s8x4(w0, static_cast<int32_t>(xq.x), 0)) - s_corr;
                    acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                }
            }
        } else {
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                const float xd = s_q8[b].d;
                const int32_t s_corr = (sub == 0u) ? (8 * s_q8[b].s) : 0;
                const uint32_t idx8 = b * 4u + sub;
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    const uint32_t r = r_id[rr];
                    if (r < n_base) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        const uint32_t qw = __ldg(&q4_qs[row_blk * 4u + idx8]);
                        const float wd = __half2float(__ldg(&q4_scales[row_blk + b]));
                        const int32_t w0 = static_cast<int32_t>(qw & 0x0F0F0F0Fu);
                        const int32_t w1 = static_cast<int32_t>((qw >> 4) & 0x0F0F0F0Fu);
                        const int32_t dp = draft_dp4a_s8x4(
                            w1, static_cast<int32_t>(xq.y),
                            draft_dp4a_s8x4(w0, static_cast<int32_t>(xq.x), 0)) - s_corr;
                        acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                    } else if (r != 0xFFFFFFFFu) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        const uint2 qw = __ldg(&q8_wq[row_blk * 4u + idx8]);
                        const float wd = __half2float(__ldg(&q8_scales[row_blk + b]));
                        const int32_t dp = draft_dp4a_s8x4(
                            static_cast<int32_t>(qw.y), static_cast<int32_t>(xq.y),
                            draft_dp4a_s8x4(static_cast<int32_t>(qw.x), static_cast<int32_t>(xq.x), 0));
                        acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t r = r_id[rr];
            const float dot = warp_reduce_sum(acc[rr]);
            if (r != 0xFFFFFFFFu) {
                if (dot > best_v || (dot == best_v && r < best_i)) {
                    if constexpr (CALC_LSE) {
                        sum = (best_v == -INFINITY) ? 1.0f : sum * __expf(best_v - dot) + 1.0f;
                    }
                    best_v = dot;
                    best_i = r;
                } else if constexpr (CALC_LSE) {
                    sum += __expf(dot - best_v);
                }
            }
        }
    }

    if (lane == 0u) {
        s_v[warp] = best_v;
        s_s[warp] = sum;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < kDraftDp4aWarps) ? s_v[lane] : -INFINITY;
        float bs = (lane < kDraftDp4aWarps) ? s_s[lane] : 0.0f;
        uint32_t bi = (lane < kDraftDp4aWarps) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) bi = oi;
            if constexpr (CALC_LSE) {
                lse_merge(bv, bs, ov, os);
            } else if (ov > bv) {
                bv = ov;
            }
        }
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
            if constexpr (CALC_LSE) {
                partial_sums[blockIdx.x] = bs;
            }
        }
    }
    if (done_counter != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            s_last = (atomicInc(done_counter, gridDim.x - 1u) == gridDim.x - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        const uint32_t n_groups = gridDim.x;
        float bv = -INFINITY;
        float bs = 0.0f;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
            const float gv = __ldcg(&partial_vals[g]);
            const uint32_t gi = __ldcg(&partial_idxs[g]);
            if (gv > bv || (gv == bv && gi < bi)) bi = gi;
            if constexpr (CALC_LSE) {
                lse_merge(bv, bs, gv, __ldcg(&partial_sums[g]));
            } else if (gv > bv) {
                bv = gv;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) bi = oi;
            if constexpr (CALC_LSE) {
                lse_merge(bv, bs, ov, os);
            } else if (ov > bv) {
                bv = ov;
            }
        }
        if (lane == 0u) {
            s_v[warp] = bv;
            s_s[warp] = bs;
            s_i[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float fbv = (lane < kDraftDp4aWarps) ? s_v[lane] : -INFINITY;
            float fbs = (lane < kDraftDp4aWarps) ? s_s[lane] : 0.0f;
            uint32_t fbi = (lane < kDraftDp4aWarps) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, fbv, off);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, fbs, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fbi, off);
                if (ov > fbv || (ov == fbv && oi < fbi)) fbi = oi;
                if constexpr (CALC_LSE) {
                    lse_merge(fbv, fbs, ov, os);
                } else if (ov > fbv) {
                    fbv = ov;
                }
            }
            if (lane == 0u) {
                const bool none = (fbi == 0xFFFFFFFFu);
                if (none) fbi = 0u;
                const float p = (CALC_LSE && !none && fbs > 0.0f) ? 1.0f / fbs : 0.0f;
                out_tokens[0] = fbi;
                if (state != nullptr) {
                    const uint32_t c = loopy_ld_act(&state->chain_len);
                    const uint32_t pos = loopy_ld_act(&state->cur_pos);
                    state->out_tok = fbi;
                    state->cur_tok = fbi;
                    state->cur_pos = pos + 1u;
                    if (c < 64u) {
                        state->chain_tokens[c] = fbi;
                        state->chain_len = c + 1u;
                        if (probs != nullptr) probs[c] = p;
                        if (tok_window != nullptr) tok_window[c + 1u] = fbi;
                    }
                } else if (probs != nullptr) {
                    probs[0] = p;
                }
            }
        }
    }
}

}  // namespace

extern "C" int32_t loopy_cuda_qwen4_repack_q8_0_to_q4_0(
    uint64_t stream, uint64_t q8_qs, uint64_t q8_scales,
    uint32_t n_rows, uint32_t n_cols, uint64_t q4_qs, uint64_t q4_scales
) {
    if (n_rows == 0u || (n_cols % 32u) != 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
    const uint64_t total_blocks = static_cast<uint64_t>(n_rows) * (n_cols / 32u);
    constexpr uint32_t warps = 8u;
    const uint32_t grid = static_cast<uint32_t>((total_blocks + warps - 1ULL) / warps);
    qwen4_repack_q8_0_to_q4_0_kernel<<<grid, warps * 32u, 0u, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(q8_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(q8_scales)),
        total_blocks,
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(q4_qs)),
        reinterpret_cast<__half*>(static_cast<uintptr_t>(q4_scales)));
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_qwen4_draft_head_q4_0(
    uint64_t stream, uint64_t q4_qs, uint64_t q4_scales,
    uint64_t q8_qs, uint64_t q8_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums, uint64_t done_counter,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (n_cols % 32u != 0u || n_base == 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
    const uint32_t n_blocks = n_cols / 32u;
    const size_t dp4a_smem = static_cast<size_t>(n_blocks) * sizeof(DraftQ8_1Blk);
    if (dp4a_smem + 2048u > 48u * 1024u) {
        return loopy_cuda_qwen4_draft_head_q8_0(
            stream, q8_qs, q8_scales, n_base, n_cols, x, extra_ids, n_extra_ptr,
            partial_vals, partial_idxs, partial_sums, out_tokens, state, probs, tok_window);
    }
    constexpr uint32_t R = 2u;
    constexpr uint32_t NPF = 2u;
    static const uint32_t q4_wave = [] {
        const char* e = getenv("LOOPY_QWEN4_DRAFT_Q4_WAVE");
        const int v = (e != nullptr && e[0] != '\0') ? atoi(e) : 3;
        return static_cast<uint32_t>(v < 1 ? 1 : (v > 12 ? 12 : v));
    }();
    uint32_t n_groups = static_cast<uint32_t>(draft_sm_count()) * q4_wave;
    const uint32_t min_groups = (n_base + (R * kDraftDp4aWarps) - 1u) / (R * kDraftDp4aWarps);
    if (n_groups > min_groups) n_groups = min_groups;
    if (n_groups > kDraftHeadMaxGroups) n_groups = kDraftHeadMaxGroups;
    if (n_groups == 0u) n_groups = 1u;
    const bool calc_lse = (partial_sums != 0u && probs != 0u);
    const uint64_t ps_ptr = calc_lse ? partial_sums : 0u;
    auto k1 = calc_lse ? qwen4_draft_head_q4_0_dp4a_fused_kernel<R, NPF, true>
                       : qwen4_draft_head_q4_0_dp4a_fused_kernel<R, NPF, false>;
    loopy_launch_pdl(
        k1,
        n_groups, kDraftDp4aWarps * 32u, dp4a_smem, st,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(q4_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(q4_scales)),
        reinterpret_cast<const uint4*>(static_cast<uintptr_t>(q8_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(q8_scales)),
        n_base, n_cols,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(partial_vals)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ps_ptr)),
        reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(done_counter)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(probs)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window)));
    if (done_counter == 0u) {
        loopy_launch_pdl(
            qwen4_draft_head_stage2_kernel,
            1u, 256u, 0u, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(partial_vals)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(ps_ptr)),
            n_groups,
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens)),
            reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(probs)),
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window)));
    }
    return static_cast<int32_t>(cudaGetLastError());
}

namespace {

__global__ void qwen4_repack_q8_0_to_q5_0_kernel(
    const int8_t* __restrict__ q8_qs,
    const __half* __restrict__ q8_scales,
    uint64_t total_blocks,
    uint32_t* __restrict__ q5_qs_u32,
    uint32_t* __restrict__ q5_qh,
    __half* __restrict__ q5_scales
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (blk >= total_blocks) return;

    const float d8 = __half2float(q8_scales[blk]);
    const float v = static_cast<float>(q8_qs[blk * 32ULL + lane]) * d8;
    float amax = fabsf(v);
    float vmax = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, vmax, off);
        if (oa > amax) {
            amax = oa;
            vmax = ov;
        }
    }
    const __half d5_h = __float2half_rn(vmax / -16.0f);
    const float d5 = __half2float(d5_h);
    const float id5 = (d5 != 0.0f) ? (1.0f / d5) : 0.0f;
    int32_t q = __float2int_rz(v * id5 + 16.5f);
    if (q < 0) q = 0;
    if (q > 31) q = 31;

    const uint32_t qh = __ballot_sync(0xFFFFFFFFu, (q & 16) != 0);
    const int32_t q_mate = __shfl_xor_sync(0xFFFFFFFFu, q, 4);
    const uint32_t pair_byte = (static_cast<uint32_t>(q) & 0xFu) | ((static_cast<uint32_t>(q_mate) & 0xFu) << 4);
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, pair_byte, 1);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, pair_byte, 2);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, pair_byte, 3);
    if ((lane & 7u) == 0u) {
        const uint32_t sub = lane >> 3;
        q5_qs_u32[blk * 4ULL + sub] = pair_byte | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (lane == 0u) {
        q5_qh[blk] = qh;
        q5_scales[blk] = d5_h;
    }
}

__device__ __forceinline__ int32_t draft_q5_dp4a(uint32_t qw, uint32_t qh, uint32_t sub, uint2 xq, int32_t s_corr) {
    const uint32_t m0 = (qh >> (sub * 8u)) & 0xFu;
    const uint32_t m1 = (qh >> (sub * 8u + 4u)) & 0xFu;
    const uint32_t hi0 = ((m0 * 0x00204081u) & 0x01010101u) << 4;
    const uint32_t hi1 = ((m1 * 0x00204081u) & 0x01010101u) << 4;
    const int32_t w0 = static_cast<int32_t>((qw & 0x0F0F0F0Fu) | hi0);
    const int32_t w1 = static_cast<int32_t>(((qw >> 4) & 0x0F0F0F0Fu) | hi1);
    return draft_dp4a_s8x4(w1, static_cast<int32_t>(xq.y),
        draft_dp4a_s8x4(w0, static_cast<int32_t>(xq.x), 0)) - s_corr;
}

template <uint32_t R, uint32_t NPF, bool CALC_LSE>
__global__ void __launch_bounds__(512) qwen4_draft_head_q5_0_dp4a_fused_kernel(
    const uint32_t* __restrict__ q5_qs,
    const uint32_t* __restrict__ q5_qh,
    const __half* __restrict__ q5_scales,
    const uint4* __restrict__ q8_qs,
    const __half* __restrict__ q8_scales,
    uint32_t n_base,
    uint32_t n_cols,
    const float* __restrict__ x,
    const uint32_t* __restrict__ extra_ids,
    const uint32_t* __restrict__ n_extra_ptr,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    float* __restrict__ partial_sums,
    unsigned int* __restrict__ done_counter,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    float* __restrict__ probs,
    uint32_t* __restrict__ tok_window
) {
    extern __shared__ DraftQ8_1Blk s_q8[];
    __shared__ float s_v[kDraftDp4aWarps];
    __shared__ float s_s[kDraftDp4aWarps];
    __shared__ uint32_t s_i[kDraftDp4aWarps];
    __shared__ bool s_last;

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g0 = blockIdx.x * kDraftDp4aWarps + warp;
    const bool pf_ok = (NPF > 0u) && ((g0 * R + (R - 1u)) < n_base);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint32_t pq[R][NP];
    uint32_t ph[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (pf_ok) {
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const size_t row_blk = static_cast<size_t>(g0 * R + rr) * n_blocks;
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        pq[rr][i] = __ldg(&q5_qs[row_blk * 4u + b * 4u + sub]);
                        ph[rr][i] = __ldg(&q5_qh[row_blk + b]);
                        pd[rr][i] = __ldg(&q5_scales[row_blk + b]);
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    draft_quantize_x_to_q8_1_smem(x, n_blocks, s_q8);
    __syncthreads();

    const uint32_t n_extra = (extra_ids != nullptr && n_extra_ptr != nullptr) ? loopy_ld_act(n_extra_ptr) : 0u;
    const uint32_t n_total = n_base + n_extra;
    const uint32_t n_row_groups = (n_total + R - 1u) / R;
    const uint2* q8_wq = reinterpret_cast<const uint2*>(q8_qs);

    float best_v = -INFINITY;
    float sum = 0.0f;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t g = g0; g < n_row_groups; g += gridDim.x * kDraftDp4aWarps) {
        const uint32_t base_idx = g * R;
        uint32_t r_id[R];
        float acc[R];
        bool all_base = true;
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t idx = base_idx + rr;
            const uint32_t id = (idx < n_total) ? ((idx < n_base) ? idx : loopy_ld_act(&extra_ids[idx - n_base])) : 0xFFFFFFFFu;
            r_id[rr] = id;
            if (id >= n_base) all_base = false;
            acc[rr] = 0.0f;
        }
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0 && pf_ok) {
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                        const float xd = s_q8[b].d;
                        const int32_t s_corr = (sub == 0u) ? (16 * s_q8[b].s) : 0;
#pragma unroll
                        for (uint32_t rr = 0u; rr < R; ++rr) {
                            const int32_t dp = draft_q5_dp4a(pq[rr][i], ph[rr][i], sub, xq, s_corr);
                            acc[rr] = fmaf(__half2float(pd[rr][i]) * xd, static_cast<float>(dp), acc[rr]);
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
        if (all_base) {
#pragma unroll 4
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                const float xd = s_q8[b].d;
                const int32_t s_corr = (sub == 0u) ? (16 * s_q8[b].s) : 0;
                const uint32_t idx8 = b * 4u + sub;
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    const size_t row_blk = static_cast<size_t>(r_id[rr]) * n_blocks;
                    const uint32_t qw = __ldg(&q5_qs[row_blk * 4u + idx8]);
                    const uint32_t qh = __ldg(&q5_qh[row_blk + b]);
                    const float wd = __half2float(__ldg(&q5_scales[row_blk + b]));
                    const int32_t dp = draft_q5_dp4a(qw, qh, sub, xq, s_corr);
                    acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                }
            }
        } else {
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                const float xd = s_q8[b].d;
                const int32_t s_corr = (sub == 0u) ? (16 * s_q8[b].s) : 0;
                const uint32_t idx8 = b * 4u + sub;
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    const uint32_t r = r_id[rr];
                    if (r < n_base) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        const uint32_t qw = __ldg(&q5_qs[row_blk * 4u + idx8]);
                        const uint32_t qh = __ldg(&q5_qh[row_blk + b]);
                        const float wd = __half2float(__ldg(&q5_scales[row_blk + b]));
                        const int32_t dp = draft_q5_dp4a(qw, qh, sub, xq, s_corr);
                        acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                    } else if (r != 0xFFFFFFFFu) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        const uint2 qw = __ldg(&q8_wq[row_blk * 4u + idx8]);
                        const float wd = __half2float(__ldg(&q8_scales[row_blk + b]));
                        const int32_t dp = draft_dp4a_s8x4(
                            static_cast<int32_t>(qw.y), static_cast<int32_t>(xq.y),
                            draft_dp4a_s8x4(static_cast<int32_t>(qw.x), static_cast<int32_t>(xq.x), 0));
                        acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t r = r_id[rr];
            const float dot = warp_reduce_sum(acc[rr]);
            if (r != 0xFFFFFFFFu) {
                if (dot > best_v || (dot == best_v && r < best_i)) {
                    if constexpr (CALC_LSE) {
                        sum = (best_v == -INFINITY) ? 1.0f : sum * __expf(best_v - dot) + 1.0f;
                    }
                    best_v = dot;
                    best_i = r;
                } else if constexpr (CALC_LSE) {
                    sum += __expf(dot - best_v);
                }
            }
        }
    }

    if (lane == 0u) {
        s_v[warp] = best_v;
        s_s[warp] = sum;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < kDraftDp4aWarps) ? s_v[lane] : -INFINITY;
        float bs = (lane < kDraftDp4aWarps) ? s_s[lane] : 0.0f;
        uint32_t bi = (lane < kDraftDp4aWarps) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) bi = oi;
            if constexpr (CALC_LSE) {
                lse_merge(bv, bs, ov, os);
            } else if (ov > bv) {
                bv = ov;
            }
        }
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
            if constexpr (CALC_LSE) {
                partial_sums[blockIdx.x] = bs;
            }
        }
    }
    if (done_counter != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            s_last = (atomicInc(done_counter, gridDim.x - 1u) == gridDim.x - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        const uint32_t n_groups = gridDim.x;
        float bv = -INFINITY;
        float bs = 0.0f;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
            const float gv = __ldcg(&partial_vals[g]);
            const uint32_t gi = __ldcg(&partial_idxs[g]);
            if (gv > bv || (gv == bv && gi < bi)) bi = gi;
            if constexpr (CALC_LSE) {
                lse_merge(bv, bs, gv, __ldcg(&partial_sums[g]));
            } else if (gv > bv) {
                bv = gv;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) bi = oi;
            if constexpr (CALC_LSE) {
                lse_merge(bv, bs, ov, os);
            } else if (ov > bv) {
                bv = ov;
            }
        }
        if (lane == 0u) {
            s_v[warp] = bv;
            s_s[warp] = bs;
            s_i[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float fbv = (lane < kDraftDp4aWarps) ? s_v[lane] : -INFINITY;
            float fbs = (lane < kDraftDp4aWarps) ? s_s[lane] : 0.0f;
            uint32_t fbi = (lane < kDraftDp4aWarps) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, fbv, off);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, fbs, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fbi, off);
                if (ov > fbv || (ov == fbv && oi < fbi)) fbi = oi;
                if constexpr (CALC_LSE) {
                    lse_merge(fbv, fbs, ov, os);
                } else if (ov > fbv) {
                    fbv = ov;
                }
            }
            if (lane == 0u) {
                const bool none = (fbi == 0xFFFFFFFFu);
                if (none) fbi = 0u;
                const float p = (CALC_LSE && !none && fbs > 0.0f) ? 1.0f / fbs : 0.0f;
                out_tokens[0] = fbi;
                if (state != nullptr) {
                    const uint32_t c = loopy_ld_act(&state->chain_len);
                    const uint32_t pos = loopy_ld_act(&state->cur_pos);
                    state->out_tok = fbi;
                    state->cur_tok = fbi;
                    state->cur_pos = pos + 1u;
                    if (c < 64u) {
                        state->chain_tokens[c] = fbi;
                        state->chain_len = c + 1u;
                        if (probs != nullptr) probs[c] = p;
                        if (tok_window != nullptr) tok_window[c + 1u] = fbi;
                    }
                } else if (probs != nullptr) {
                    probs[0] = p;
                }
            }
        }
    }
}

}  // namespace

extern "C" int32_t loopy_cuda_qwen4_repack_q8_0_to_q5_0(
    uint64_t stream, uint64_t q8_qs, uint64_t q8_scales,
    uint32_t n_rows, uint32_t n_cols, uint64_t q5_qs, uint64_t q5_qh, uint64_t q5_scales
) {
    if (n_rows == 0u || (n_cols % 32u) != 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
    const uint64_t total_blocks = static_cast<uint64_t>(n_rows) * (n_cols / 32u);
    constexpr uint32_t warps = 8u;
    const uint32_t grid = static_cast<uint32_t>((total_blocks + warps - 1ULL) / warps);
    qwen4_repack_q8_0_to_q5_0_kernel<<<grid, warps * 32u, 0u, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(q8_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(q8_scales)),
        total_blocks,
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(q5_qs)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(q5_qh)),
        reinterpret_cast<__half*>(static_cast<uintptr_t>(q5_scales)));
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_qwen4_draft_head_q5_0(
    uint64_t stream, uint64_t q5_qs, uint64_t q5_qh, uint64_t q5_scales,
    uint64_t q8_qs, uint64_t q8_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums, uint64_t done_counter,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (n_cols % 32u != 0u || n_base == 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
    const uint32_t n_blocks = n_cols / 32u;
    const size_t dp4a_smem = static_cast<size_t>(n_blocks) * sizeof(DraftQ8_1Blk);
    if (dp4a_smem + 2048u > 48u * 1024u) {
        return loopy_cuda_qwen4_draft_head_q8_0(
            stream, q8_qs, q8_scales, n_base, n_cols, x, extra_ids, n_extra_ptr,
            partial_vals, partial_idxs, partial_sums, out_tokens, state, probs, tok_window);
    }
    constexpr uint32_t R = 2u;
    constexpr uint32_t NPF = 2u;
    static const uint32_t q5_wave = [] {
        const char* e = getenv("LOOPY_QWEN4_DRAFT_Q5_WAVE");
        const int v = (e != nullptr && e[0] != '\0') ? atoi(e) : 3;
        return static_cast<uint32_t>(v < 1 ? 1 : (v > 12 ? 12 : v));
    }();
    uint32_t n_groups = static_cast<uint32_t>(draft_sm_count()) * q5_wave;
    const uint32_t min_groups = (n_base + (R * kDraftDp4aWarps) - 1u) / (R * kDraftDp4aWarps);
    if (n_groups > min_groups) n_groups = min_groups;
    if (n_groups > kDraftHeadMaxGroups) n_groups = kDraftHeadMaxGroups;
    if (n_groups == 0u) n_groups = 1u;
    const bool calc_lse = (partial_sums != 0u && probs != 0u);
    const uint64_t ps_ptr = calc_lse ? partial_sums : 0u;
    auto k1 = calc_lse ? qwen4_draft_head_q5_0_dp4a_fused_kernel<R, NPF, true>
                       : qwen4_draft_head_q5_0_dp4a_fused_kernel<R, NPF, false>;
    loopy_launch_pdl(
        k1,
        n_groups, kDraftDp4aWarps * 32u, dp4a_smem, st,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(q5_qs)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(q5_qh)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(q5_scales)),
        reinterpret_cast<const uint4*>(static_cast<uintptr_t>(q8_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(q8_scales)),
        n_base, n_cols,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(partial_vals)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ps_ptr)),
        reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(done_counter)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(probs)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window)));
    if (done_counter == 0u) {
        loopy_launch_pdl(
            qwen4_draft_head_stage2_kernel,
            1u, 256u, 0u, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(partial_vals)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(ps_ptr)),
            n_groups,
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens)),
            reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(probs)),
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window)));
    }
    return static_cast<int32_t>(cudaGetLastError());
}

namespace {

struct alignas(16) DraftTop2State {
    float v0;
    float v1;
    float sum;
    uint32_t i0;
    uint32_t i1;
    uint32_t _pad[3];
};
static_assert(sizeof(DraftTop2State) == 32, "DraftTop2State must be 32 bytes");

__device__ __forceinline__ bool top2_better(float a, uint32_t ia, float b, uint32_t ib) {
    return a > b || (a == b && ia < ib);
}

__device__ __forceinline__ DraftTop2State top2_init() {
    DraftTop2State st;
    st.v0 = -INFINITY;
    st.v1 = -INFINITY;
    st.sum = 0.0f;
    st.i0 = 0xFFFFFFFFu;
    st.i1 = 0xFFFFFFFFu;
    st._pad[0] = 0u;
    st._pad[1] = 0u;
    st._pad[2] = 0u;
    return st;
}

__device__ __forceinline__ void top2_insert(DraftTop2State& st, float dot, uint32_t id) {
    if (!(dot == dot)) return;
    if (top2_better(dot, id, st.v0, st.i0)) {
        st.sum = (st.v0 == -INFINITY) ? 1.0f : (st.sum * __expf(st.v0 - dot) + 1.0f);
        st.v1 = st.v0;
        st.i1 = st.i0;
        st.v0 = dot;
        st.i0 = id;
    } else {
        st.sum += __expf(dot - st.v0);
        if (id != st.i0 && top2_better(dot, id, st.v1, st.i1)) {
            st.v1 = dot;
            st.i1 = id;
        }
    }
}

__device__ __forceinline__ void top2_merge(DraftTop2State& a, const DraftTop2State& b) {
    if (b.i0 == 0xFFFFFFFFu) return;
    if (a.i0 == 0xFFFFFFFFu) {
        a = b;
        return;
    }
    float m = a.v0;
    float s = a.sum;
    lse_merge(m, s, b.v0, b.sum);
    const float c_v[4] = {a.v0, a.v1, b.v0, b.v1};
    const uint32_t c_i[4] = {a.i0, a.i1, b.i0, b.i1};
    float b0_v = -INFINITY;
    float b1_v = -INFINITY;
    uint32_t b0_i = 0xFFFFFFFFu;
    uint32_t b1_i = 0xFFFFFFFFu;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (c_i[k] != 0xFFFFFFFFu && top2_better(c_v[k], c_i[k], b0_v, b0_i)) {
            b0_v = c_v[k];
            b0_i = c_i[k];
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (c_i[k] != 0xFFFFFFFFu && c_i[k] != b0_i && top2_better(c_v[k], c_i[k], b1_v, b1_i)) {
            b1_v = c_v[k];
            b1_i = c_i[k];
        }
    }
    a.v0 = b0_v;
    a.i0 = b0_i;
    a.v1 = b1_v;
    a.i1 = b1_i;
    a.sum = s;
}

template <uint32_t R, uint32_t NPF>
__global__ void __launch_bounds__(512) qwen4_draft_head_q8_0_dp4a_top2_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_base,
    uint32_t n_cols,
    const float* __restrict__ x,
    const uint32_t* __restrict__ extra_ids,
    const uint32_t* __restrict__ n_extra_ptr,
    DraftTop2State* __restrict__ partial_top2
) {
    extern __shared__ DraftQ8_1Blk s_q8[];
    __shared__ DraftTop2State s_st[kDraftDp4aWarps];

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g0 = blockIdx.x * kDraftDp4aWarps + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const bool pf_ok = (NPF > 0u) && ((g0 * R + (R - 1u)) < n_base);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (pf_ok) {
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const size_t row_blk = static_cast<size_t>(g0 * R + rr) * n_blocks;
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                        pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    draft_quantize_x_to_q8_1_smem(x, n_blocks, s_q8);
    __syncthreads();

    const uint32_t n_extra = (extra_ids != nullptr && n_extra_ptr != nullptr) ? loopy_ld_act(n_extra_ptr) : 0u;
    const uint32_t n_total = n_base + n_extra;
    const uint32_t n_row_groups = (n_total + R - 1u) / R;

    DraftTop2State st = top2_init();

    for (uint32_t g = g0; g < n_row_groups; g += gridDim.x * kDraftDp4aWarps) {
        const uint32_t base_idx = g * R;
        uint32_t r_id[R];
        float acc[R];
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t idx = base_idx + rr;
            r_id[rr] = (idx < n_total) ? ((idx < n_base) ? idx : loopy_ld_act(&extra_ids[idx - n_base])) : 0xFFFFFFFFu;
            acc[rr] = 0.0f;
        }
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0 && pf_ok) {
#pragma unroll
                for (uint32_t i = 0u; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
                        const float xd = s_q8[b].d;
#pragma unroll
                        for (uint32_t rr = 0u; rr < R; ++rr) {
                            const int32_t dp = draft_dp4a_s8x4(
                                static_cast<int32_t>(pq[rr][i].y),
                                static_cast<int32_t>(xq.y),
                                draft_dp4a_s8x4(static_cast<int32_t>(pq[rr][i].x), static_cast<int32_t>(xq.x), 0));
                            acc[rr] = fmaf(__half2float(pd[rr][i]) * xd, static_cast<float>(dp), acc[rr]);
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
#pragma unroll 4
        for (uint32_t b = b0; b < n_blocks; b += 8u) {
            const uint2 xq = reinterpret_cast<const uint2*>(s_q8[b].qs)[sub];
            const float xd = s_q8[b].d;
            const uint32_t idx8 = b * 4u + sub;
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const uint32_t r = r_id[rr];
                if (r != 0xFFFFFFFFu) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    const uint2 qw = __ldg(&wq[row_blk * 4u + idx8]);
                    const float wd = __half2float(__ldg(&w_scales[row_blk + b]));
                    const int32_t dp = draft_dp4a_s8x4(
                        static_cast<int32_t>(qw.y),
                        static_cast<int32_t>(xq.y),
                        draft_dp4a_s8x4(static_cast<int32_t>(qw.x), static_cast<int32_t>(xq.x), 0));
                    acc[rr] = fmaf(wd * xd, static_cast<float>(dp), acc[rr]);
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t r = r_id[rr];
            const float dot = warp_reduce_sum(acc[rr]);
            if (r != 0xFFFFFFFFu && lane == 0u) {
                top2_insert(st, dot, r);
            }
        }
    }

    if (lane == 0u) {
        s_st[warp] = st;
    }
    __syncthreads();

    if (warp == 0u) {
        DraftTop2State wst = (lane < kDraftDp4aWarps) ? s_st[lane] : top2_init();
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            DraftTop2State o;
            o.v0 = __shfl_xor_sync(0xFFFFFFFFu, wst.v0, off);
            o.v1 = __shfl_xor_sync(0xFFFFFFFFu, wst.v1, off);
            o.sum = __shfl_xor_sync(0xFFFFFFFFu, wst.sum, off);
            o.i0 = __shfl_xor_sync(0xFFFFFFFFu, wst.i0, off);
            o.i1 = __shfl_xor_sync(0xFFFFFFFFu, wst.i1, off);
            top2_merge(wst, o);
        }
        if (lane == 0u) {
            partial_top2[blockIdx.x] = wst;
        }
    }
}

__global__ void qwen4_draft_head_top2_stage2_kernel(
    const DraftTop2State* __restrict__ partial_top2,
    uint32_t n_groups,
    Qwen4DraftTop2* __restrict__ out_top2,
    DeviceStepState* __restrict__ state,
    uint32_t* __restrict__ tok_window
) {
    LOOPY_PDL_ENTRY();
    __shared__ DraftTop2State s_st[32];

    DraftTop2State st = top2_init();
    for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const DraftTop2State* p = &partial_top2[g];
        DraftTop2State g_st;
        g_st.v0 = loopy_ld_act(&p->v0);
        g_st.v1 = loopy_ld_act(&p->v1);
        g_st.sum = loopy_ld_act(&p->sum);
        g_st.i0 = loopy_ld_act(&p->i0);
        g_st.i1 = loopy_ld_act(&p->i1);
        g_st._pad[0] = 0u;
        g_st._pad[1] = 0u;
        g_st._pad[2] = 0u;
        top2_merge(st, g_st);
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        DraftTop2State o;
        o.v0 = __shfl_xor_sync(0xFFFFFFFFu, st.v0, off);
        o.v1 = __shfl_xor_sync(0xFFFFFFFFu, st.v1, off);
        o.sum = __shfl_xor_sync(0xFFFFFFFFu, st.sum, off);
        o.i0 = __shfl_xor_sync(0xFFFFFFFFu, st.i0, off);
        o.i1 = __shfl_xor_sync(0xFFFFFFFFu, st.i1, off);
        top2_merge(st, o);
    }
    if (lane == 0u) {
        s_st[warp] = st;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        const uint32_t n_warps = (blockDim.x + 31u) >> 5;
        DraftTop2State fst = s_st[0];
        for (uint32_t w = 1u; w < n_warps; ++w) {
            top2_merge(fst, s_st[w]);
        }
        const bool none = (fst.i0 == 0xFFFFFFFFu);
        uint32_t tok0 = 0u;
        uint32_t tok1 = 0u;
        float p0 = 0.0f;
        float p1 = 0.0f;
        if (!none) {
            tok0 = fst.i0;
            tok1 = (fst.i1 != 0xFFFFFFFFu) ? fst.i1 : fst.i0;
            if (fst.sum > 0.0f) {
                p0 = 1.0f / fst.sum;
                if (fst.i1 != 0xFFFFFFFFu) {
                    p1 = __expf(fst.v1 - fst.v0) / fst.sum;
                }
            }
        }
        if (out_top2 != nullptr) {
            out_top2[0].tok0 = tok0;
            out_top2[0].tok1 = tok1;
            out_top2[0].p0 = p0;
            out_top2[0].p1 = p1;
        }
        if (tok_window != nullptr) {
            tok_window[1] = tok0;
            tok_window[2] = tok1;
        }
        if (state != nullptr) {
            const uint32_t c = loopy_ld_act(&state->chain_len);
            const uint32_t pos = loopy_ld_act(&state->cur_pos);
            state->out_tok = tok0;
            state->cur_tok = tok0;
            state->cur_pos = pos + 1u;
            if (c < 64u) {
                state->chain_tokens[c] = tok0;
                state->chain_len = c + 1u;
            }
        }
    }
}

}  // namespace

extern "C" int32_t loopy_cuda_qwen4_draft_head_q8_0_top2(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_top2, uint64_t out_top2, uint64_t state, uint64_t tok_window
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (n_cols % 32u != 0u || n_base == 0u || partial_top2 == 0u || out_top2 == 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const uint32_t n_blocks = n_cols / 32u;
    const size_t dp4a_smem = static_cast<size_t>(n_blocks) * sizeof(DraftQ8_1Blk);
    if (draft_legacy_enabled() || dp4a_smem + 2048u > 48u * 1024u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    constexpr uint32_t R = 2u;
    constexpr uint32_t NPF = 2u;
    uint32_t n_groups = static_cast<uint32_t>(draft_sm_count()) * draft_wave_mult();
    const uint32_t min_groups = (n_base + (R * kDraftDp4aWarps) - 1u) / (R * kDraftDp4aWarps);
    if (n_groups > min_groups) n_groups = min_groups;
    if (n_groups > kDraftHeadMaxGroups) n_groups = kDraftHeadMaxGroups;
    if (n_groups == 0u) n_groups = 1u;

    loopy_launch_pdl(
        qwen4_draft_head_q8_0_dp4a_top2_stage1_kernel<R, NPF>,
        n_groups, kDraftDp4aWarps * 32u, dp4a_smem, st,
        reinterpret_cast<const uint4*>(static_cast<uintptr_t>(w_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales)),
        n_base, n_cols,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
        reinterpret_cast<DraftTop2State*>(static_cast<uintptr_t>(partial_top2)));
    loopy_launch_pdl(
        qwen4_draft_head_top2_stage2_kernel,
        1u, 256u, 0u, st,
        reinterpret_cast<const DraftTop2State*>(static_cast<uintptr_t>(partial_top2)),
        n_groups,
        reinterpret_cast<Qwen4DraftTop2*>(static_cast<uintptr_t>(out_top2)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window)));
    return static_cast<int32_t>(cudaGetLastError());
}

// Batched device-to-device copy: one launch for the per-layer replay snapshots (and restores)
// that verify and commit otherwise issue as ~60 separate memcpy nodes. Each descriptor is
// {dst, src, bytes}; all three are multiples of 16 bytes (cudaMalloc'd state buffers).
struct Qwen4CopyDesc {
    uint64_t dst;
    uint64_t src;
    uint64_t bytes;
};

namespace {
constexpr uint32_t kMultiCopyChunk = 64u * 1024u;

__global__ void qwen4_multi_copy_kernel(const Qwen4CopyDesc* __restrict__ descs) {
    const Qwen4CopyDesc d = descs[blockIdx.y];
    const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * kMultiCopyChunk;
    if (begin >= d.bytes) return;
    const uint64_t end = (begin + kMultiCopyChunk < d.bytes) ? begin + kMultiCopyChunk : d.bytes;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(d.src + begin));
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(static_cast<uintptr_t>(d.dst + begin));
    const uint32_t n16 = static_cast<uint32_t>((end - begin) >> 4);
    for (uint32_t i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = __ldcs(&src[i]);
}
}  // namespace

extern "C" int32_t loopy_cuda_qwen4_multi_copy(
    uint64_t stream, uint64_t descs, uint32_t n_desc, uint64_t max_bytes
) {
    if (n_desc == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint32_t chunks = static_cast<uint32_t>((max_bytes + kMultiCopyChunk - 1u) / kMultiCopyChunk);
    qwen4_multi_copy_kernel<<<dim3(chunks > 0u ? chunks : 1u, n_desc), 256, 0, st>>>(
        reinterpret_cast<const Qwen4CopyDesc*>(static_cast<uintptr_t>(descs)));
    return static_cast<int32_t>(cudaGetLastError());
}

struct Qwen4CondLoopState {
    uint32_t cur_tok;
    uint32_t cur_pos;
    uint32_t parity;
    uint32_t has_pending_refresh;
    uint32_t pending_refresh_tok;
    uint32_t steps_done;
    uint32_t max_steps;
    uint32_t max_emit;
    uint32_t emitted_len;
    uint32_t committed_len;
    uint32_t drafted_total;
    uint32_t accepted_total;
    uint32_t stopped;
    uint32_t stop_token;
    uint32_t n_stop_tokens;
    uint32_t _pad;
    uint32_t stop_tokens[8];
    uint32_t emitted_tokens[64];
    uint32_t committed_tokens[64];
};
static_assert(sizeof(Qwen4CondLoopState) == 608, "Qwen4CondLoopState must be 608 bytes");

struct Qwen4CondAdaptiveState {
    uint32_t cur_tok;
    uint32_t cur_pos;
    uint32_t active_bank;
    uint32_t has_pending_refresh;
    uint32_t pending_refresh_tok;
    uint32_t steps_done;
    uint32_t max_steps;
    uint32_t max_emit;
    uint32_t emitted_len;
    uint32_t committed_len;
    uint32_t drafted_total;
    uint32_t accepted_total;
    uint32_t stopped;
    uint32_t stop_token;
    uint32_t n_stop_tokens;
    uint32_t last_mode;
    uint32_t k2_pending_commit;
    uint32_t k2_n_keep;
    uint32_t k2_accepted;
    uint32_t k2_start_pos;
    uint32_t k2_d1;
    uint32_t k2_d2;
    uint32_t max_pos_in_bucket;
    uint32_t allow_tree3;
    uint32_t allow_k2;
    float mtp_accept_ema;
    float min_p_k1;
    float min_p_tree2;
    float min_p_multi;
    float min_ema_multi;
    uint32_t stop_tokens[8];
    uint32_t emitted_tokens[64];
    uint32_t committed_tokens[64];
};
static_assert(sizeof(Qwen4CondAdaptiveState) == 664, "Qwen4CondAdaptiveState must be 664 bytes");

struct Qwen4CondK2State {
    uint32_t cur_tok;
    uint32_t start_pos;
    uint32_t start_mtp_pos;
    uint32_t has_refresh;
    uint32_t refresh_tok;
    uint32_t refresh_tok2;
    float p1_min;
    float p2_min;
    uint32_t did_k2;
    uint32_t d1;
    uint32_t d2;
    float p1;
    float p2;
    uint32_t verify_tokens[3];
};
static_assert(sizeof(Qwen4CondK2State) == 64, "Qwen4CondK2State must be 64 bytes");

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
namespace {

__device__ __forceinline__ bool qwen4_cond_is_stop(
    uint32_t tok, const uint32_t* __restrict__ stop_tokens, uint32_t n_stop
) {
    for (uint32_t i = 0u; i < n_stop && i < 8u; ++i) {
        if (stop_tokens[i] == tok) return true;
    }
    return false;
}

__global__ void qwen4_cond_k1_init_kernel(
    const Qwen4CondLoopState* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids,
    uint32_t* __restrict__ mtp_tok_ids,
    cudaGraphConditionalHandle cond_while,
    cudaGraphConditionalHandle cond_refresh,
    cudaGraphConditionalHandle cond_parity
) {
    if (threadIdx.x != 0u) return;
    step_state->cur_tok = st->cur_tok;
    step_state->cur_pos = (st->cur_pos > 0u) ? (st->cur_pos - 1u) : 0u;
    step_state->chain_len = 0u;
    tok_ids[0] = st->cur_tok;
    if (st->has_pending_refresh != 0u && mtp_tok_ids != nullptr) {
        mtp_tok_ids[0] = st->pending_refresh_tok;
        mtp_tok_ids[1] = st->cur_tok;
    }
    const unsigned int can_run = (
        st->stopped == 0u
        && st->steps_done < st->max_steps
        && st->emitted_len + 2u <= st->max_emit
        && st->committed_len + 2u <= 64u
    ) ? 1u : 0u;
    cudaGraphSetConditional(cond_refresh, (st->has_pending_refresh != 0u) ? 1u : 0u);
    cudaGraphSetConditional(cond_parity, (st->parity != 0u) ? 1u : 0u);
    cudaGraphSetConditional(cond_while, can_run);
}

__global__ void qwen4_cond_k1_prep_verify_kernel(
    const Qwen4CondLoopState* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids
) {
    if (threadIdx.x != 0u) return;
    step_state->cur_tok = st->cur_tok;
    step_state->cur_pos = st->cur_pos;
    step_state->chain_len = 0u;
    tok_ids[0] = st->cur_tok;
}

__global__ void qwen4_cond_k1_commit_step_kernel(
    Qwen4CondLoopState* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids,
    uint32_t* __restrict__ mtp_tok_ids,
    const uint32_t* __restrict__ out_tokens,
    const float* __restrict__ mtp_h_saved,
    float* __restrict__ mtp_h_draft,
    uint32_t hc_dim,
    cudaGraphConditionalHandle cond_while,
    cudaGraphConditionalHandle cond_refresh,
    cudaGraphConditionalHandle cond_parity
) {
    __shared__ uint32_t s_acc;
    if (threadIdx.x == 0u) {
        const uint32_t d0 = tok_ids[1];
        const uint32_t v0 = out_tokens[0];
        s_acc = (v0 == d0) ? 1u : 0u;
    }
    __syncthreads();

    if (s_acc == 0u && mtp_h_saved != nullptr && mtp_h_draft != nullptr && hc_dim > 0u) {
        if ((hc_dim & 3u) == 0u && ((reinterpret_cast<uintptr_t>(mtp_h_saved) | reinterpret_cast<uintptr_t>(mtp_h_draft)) & 15u) == 0u) {
            const float4* s4 = reinterpret_cast<const float4*>(mtp_h_saved);
            float4* d4 = reinterpret_cast<float4*>(mtp_h_draft);
            const uint32_t n4 = hc_dim >> 2;
            for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
                d4[i] = s4[i];
            }
        } else {
            for (uint32_t i = threadIdx.x; i < hc_dim; i += blockDim.x) {
                mtp_h_draft[i] = mtp_h_saved[i];
            }
        }
    }

    if (threadIdx.x == 0u) {
        const uint32_t acc = s_acc;
        const uint32_t d0 = tok_ids[1];
        const uint32_t v0 = out_tokens[0];
        const uint32_t v1 = out_tokens[1];
        const uint32_t old_cur = st->cur_tok;

        if (st->committed_len < 64u) {
            st->committed_tokens[st->committed_len++] = old_cur;
        }
        if (acc != 0u && st->committed_len < 64u) {
            st->committed_tokens[st->committed_len++] = d0;
        }

        bool hit_stop = false;
        if (qwen4_cond_is_stop(v0, st->stop_tokens, st->n_stop_tokens)) {
            hit_stop = true;
            st->stopped = 1u;
            st->stop_token = v0;
        } else if (st->emitted_len < st->max_emit && st->emitted_len < 64u) {
            st->emitted_tokens[st->emitted_len++] = v0;
            if (acc != 0u && st->emitted_len < st->max_emit && st->emitted_len < 64u) {
                if (qwen4_cond_is_stop(v1, st->stop_tokens, st->n_stop_tokens)) {
                    hit_stop = true;
                    st->stopped = 1u;
                    st->stop_token = v1;
                } else {
                    st->emitted_tokens[st->emitted_len++] = v1;
                }
            }
        }

        if (acc != 0u) {
            st->cur_pos += 2u;
            st->cur_tok = v1;
            st->has_pending_refresh = 1u;
            st->pending_refresh_tok = d0;
            st->accepted_total += 1u;
        } else {
            st->cur_pos += 1u;
            st->cur_tok = v0;
            st->parity ^= 1u;
            st->has_pending_refresh = 0u;
        }
        st->steps_done += 1u;
        st->drafted_total += 1u;

        step_state->cur_tok = st->cur_tok;
        step_state->cur_pos = (st->cur_pos > 0u) ? (st->cur_pos - 1u) : 0u;
        step_state->chain_len = 0u;
        tok_ids[0] = st->cur_tok;
        if (st->has_pending_refresh != 0u && mtp_tok_ids != nullptr) {
            mtp_tok_ids[0] = st->pending_refresh_tok;
            mtp_tok_ids[1] = st->cur_tok;
        }

        const unsigned int keep_going = (
            !hit_stop
            && st->steps_done < st->max_steps
            && st->emitted_len + 2u <= st->max_emit
            && st->committed_len + 2u <= 64u
        ) ? 1u : 0u;
        cudaGraphSetConditional(cond_refresh, st->has_pending_refresh);
        cudaGraphSetConditional(cond_parity, st->parity);
        cudaGraphSetConditional(cond_while, keep_going);
    }
}

#if CUDART_VERSION >= 12080
__device__ __forceinline__ void qwen4_copy_f32_cta(
    float* __restrict__ dst, const float* __restrict__ src, uint32_t n
) {
    if (dst == nullptr || src == nullptr || n == 0u) return;
    if ((n & 3u) == 0u && ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        const uint32_t n4 = n >> 2;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__device__ __forceinline__ void qwen4_adaptive_stage_next_draft(
    const Qwen4CondAdaptiveState* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids,
    uint32_t* __restrict__ mtp_tok_ids
) {
    step_state->cur_tok = st->cur_tok;
    step_state->cur_pos = (st->cur_pos > 0u) ? (st->cur_pos - 1u) : 0u;
    step_state->chain_len = 0u;
    tok_ids[0] = st->cur_tok;
    if (st->has_pending_refresh != 0u && mtp_tok_ids != nullptr) {
        mtp_tok_ids[0] = st->pending_refresh_tok;
        mtp_tok_ids[1] = st->cur_tok;
    }
}

__device__ __forceinline__ bool qwen4_adaptive_try_emit(
    Qwen4CondAdaptiveState* __restrict__ st, uint32_t tok
) {
    if (st->stopped != 0u || st->emitted_len >= st->max_emit || st->emitted_len >= 64u) {
        return st->stopped != 0u;
    }
    if (qwen4_cond_is_stop(tok, st->stop_tokens, st->n_stop_tokens)) {
        st->stopped = 1u;
        st->stop_token = tok;
        return true;
    }
    st->emitted_tokens[st->emitted_len++] = tok;
    return false;
}

__global__ void qwen4_cond_adaptive_init_kernel(
    const Qwen4CondAdaptiveState* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids,
    uint32_t* __restrict__ mtp_tok_ids,
    cudaGraphConditionalHandle cond_while,
    cudaGraphConditionalHandle cond_refresh
) {
    if (threadIdx.x != 0u) return;
    qwen4_adaptive_stage_next_draft(st, step_state, tok_ids, mtp_tok_ids);
    const unsigned int can_run = (
        st->stopped == 0u
        && st->k2_pending_commit == 0u
        && st->steps_done < st->max_steps
        && st->emitted_len + 2u <= st->max_emit
        && st->committed_len + 2u <= 64u
    ) ? 1u : 0u;
    cudaGraphSetConditional(cond_refresh, (st->has_pending_refresh != 0u) ? 1u : 0u);
    cudaGraphSetConditional(cond_while, can_run);
}

__global__ void qwen4_cond_adaptive_prep_verify_kernel(
    Qwen4CondAdaptiveState* __restrict__ st,
    const Qwen4DraftTop2* __restrict__ draft_top2,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids,
    cudaGraphConditionalHandle cond_verify_case
) {
    if (threadIdx.x != 0u) return;
    const Qwen4DraftTop2 top2 = draft_top2[0];
    const uint32_t ab = st->active_bank % 3u;
    const bool k2_room = (st->emitted_len + 3u <= st->max_emit)
        && (st->committed_len + 3u <= 64u)
        && (st->cur_pos + 3u <= st->max_pos_in_bucket);
    const bool use_k2 = (st->allow_k2 != 0u)
        && (ab == 0u)
        && k2_room
        && (top2.p0 >= st->min_p_multi)
        && (st->mtp_accept_ema >= st->min_ema_multi);
    const bool use_tree3 = !use_k2
        && (st->allow_tree3 != 0u)
        && (top2.tok1 != top2.tok0)
        && (top2.p0 < st->min_p_multi)
        && ((top2.p0 + top2.p1) >= st->min_p_tree2);
    const uint32_t mode = use_k2 ? 2u : (use_tree3 ? 1u : 0u);
    const unsigned int sw_case = use_k2 ? 6u : ((use_tree3 ? 3u : 0u) + ab);
    st->last_mode = mode;
    if (mode != 2u) {
        step_state->cur_tok = st->cur_tok;
        step_state->cur_pos = st->cur_pos;
        step_state->chain_len = 0u;
        tok_ids[0] = st->cur_tok;
    }
    cudaGraphSetConditional(cond_verify_case, sw_case);
}

__global__ void qwen4_cond_adaptive_prep_k2_verify_kernel(
    const Qwen4CondAdaptiveState* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids
) {
    if (threadIdx.x != 0u) return;
    step_state->cur_tok = st->cur_tok;
    step_state->cur_pos = st->cur_pos;
    step_state->chain_len = 0u;
    tok_ids[0] = st->cur_tok;
}

__global__ void qwen4_cond_adaptive_commit_step_kernel(
    Qwen4CondAdaptiveState* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    DeviceStepState* __restrict__ commit_step_state,
    uint32_t* __restrict__ tok_ids,
    uint32_t* __restrict__ mtp_tok_ids,
    const uint32_t* __restrict__ out_tokens,
    float* __restrict__ mtp_h_saved,
    float* __restrict__ mtp_h_draft,
    uint32_t* __restrict__ ple_hist,
    uint32_t* __restrict__ branch_choice_dev,
    uint32_t hc_dim,
    cudaGraphConditionalHandle cond_while,
    cudaGraphConditionalHandle cond_refresh
) {
    __shared__ uint32_t s_copy_kind;

    if (threadIdx.x == 0u) {
        uint32_t copy_kind = 0u;
        const uint32_t old_cur = st->cur_tok;
        const uint32_t old_pos = st->cur_pos;
        const uint32_t ab = st->active_bank % 3u;
        if (commit_step_state != nullptr) {
            commit_step_state->cur_pos = old_pos;
        }
        if (branch_choice_dev != nullptr) {
            *branch_choice_dev = 0u;
        }

        if (st->last_mode == 2u) {
            const uint32_t d1 = tok_ids[1];
            const uint32_t d2 = tok_ids[2];
            const uint32_t v0 = out_tokens[0];
            const uint32_t v1 = out_tokens[1];
            const uint32_t v2 = out_tokens[2];
            uint32_t acc = 0u;
            if (v0 == d1) {
                acc = 1u;
                if (v1 == d2) acc = 2u;
            }
            const uint32_t bonus = (acc == 0u) ? v0 : ((acc == 1u) ? v1 : v2);
            if (st->committed_len < 64u) st->committed_tokens[st->committed_len++] = old_cur;
            if (acc >= 1u && st->committed_len < 64u) st->committed_tokens[st->committed_len++] = d1;
            if (acc >= 2u && st->committed_len < 64u) st->committed_tokens[st->committed_len++] = d2;

            bool hit_stop = false;
            if (acc >= 1u) hit_stop = qwen4_adaptive_try_emit(st, d1);
            if (!hit_stop && acc >= 2u) hit_stop = qwen4_adaptive_try_emit(st, d2);
            if (!hit_stop) hit_stop = qwen4_adaptive_try_emit(st, bonus);

            st->k2_pending_commit = 1u;
            st->k2_n_keep = acc + 1u;
            st->k2_accepted = acc;
            st->k2_start_pos = old_pos;
            st->k2_d1 = d1;
            st->k2_d2 = d2;
            st->cur_pos = old_pos + 3u;
            st->cur_tok = bonus;
            st->active_bank = 0u;
            st->has_pending_refresh = 0u;
            st->steps_done += 1u;
            st->drafted_total += 2u;
            st->accepted_total += acc;
            st->mtp_accept_ema = 0.9f * st->mtp_accept_ema + 0.1f * static_cast<float>(acc);
            cudaGraphSetConditional(cond_while, 0u);
        } else if (st->last_mode == 1u) {
            const uint32_t d1 = tok_ids[1];
            const uint32_t d2 = tok_ids[2];
            const uint32_t v0 = out_tokens[0];
            const uint32_t v1 = out_tokens[1];
            const uint32_t v2 = out_tokens[2];
            uint32_t branch = 0u;
            uint32_t bonus = v0;
            uint32_t acc_tok = 0u;
            if (v0 == d1) {
                branch = 1u;
                bonus = v1;
                acc_tok = d1;
            } else if (d2 != d1 && v0 == d2) {
                branch = 2u;
                bonus = v2;
                acc_tok = d2;
            }

            if (branch == 0u) {
                copy_kind = 1u;
            } else if (branch == 2u) {
                copy_kind = 2u;
                if (branch_choice_dev != nullptr) *branch_choice_dev = 2u;
                if (ple_hist != nullptr) ple_hist[old_pos + 1u] = d2;
            }

            if (st->committed_len < 64u) st->committed_tokens[st->committed_len++] = old_cur;
            if (branch != 0u && st->committed_len < 64u) st->committed_tokens[st->committed_len++] = acc_tok;

            bool hit_stop = qwen4_adaptive_try_emit(st, v0);
            if (!hit_stop && branch != 0u) hit_stop = qwen4_adaptive_try_emit(st, bonus);

            if (branch == 0u) {
                st->cur_pos = old_pos + 1u;
                st->cur_tok = v0;
                st->active_bank = (ab + 1u) % 3u;
                st->has_pending_refresh = 0u;
            } else if (branch == 1u) {
                st->cur_pos = old_pos + 2u;
                st->cur_tok = v1;
                st->has_pending_refresh = 1u;
                st->pending_refresh_tok = d1;
                st->accepted_total += 1u;
            } else {
                st->cur_pos = old_pos + 2u;
                st->cur_tok = v2;
                st->active_bank = (ab + 2u) % 3u;
                st->has_pending_refresh = 1u;
                st->pending_refresh_tok = d2;
                st->accepted_total += 1u;
            }
            st->steps_done += 1u;
            st->drafted_total += 1u;
            st->mtp_accept_ema = 0.9f * st->mtp_accept_ema + 0.1f * ((branch != 0u) ? 1.0f : 0.0f);

            qwen4_adaptive_stage_next_draft(st, step_state, tok_ids, mtp_tok_ids);
            const unsigned int keep_going = (
                !hit_stop
                && st->steps_done < st->max_steps
                && st->emitted_len + 2u <= st->max_emit
                && st->committed_len + 2u <= 64u
            ) ? 1u : 0u;
            cudaGraphSetConditional(cond_refresh, st->has_pending_refresh);
            cudaGraphSetConditional(cond_while, keep_going);
        } else {
            const uint32_t d0 = tok_ids[1];
            const uint32_t v0 = out_tokens[0];
            const uint32_t v1 = out_tokens[1];
            const uint32_t acc = (v0 == d0) ? 1u : 0u;
            if (acc == 0u) copy_kind = 1u;

            if (st->committed_len < 64u) st->committed_tokens[st->committed_len++] = old_cur;
            if (acc != 0u && st->committed_len < 64u) st->committed_tokens[st->committed_len++] = d0;

            bool hit_stop = qwen4_adaptive_try_emit(st, v0);
            if (!hit_stop && acc != 0u) hit_stop = qwen4_adaptive_try_emit(st, v1);

            if (acc != 0u) {
                st->cur_pos = old_pos + 2u;
                st->cur_tok = v1;
                st->has_pending_refresh = 1u;
                st->pending_refresh_tok = d0;
                st->accepted_total += 1u;
            } else {
                st->cur_pos = old_pos + 1u;
                st->cur_tok = v0;
                st->active_bank = (ab + 1u) % 3u;
                st->has_pending_refresh = 0u;
            }
            st->steps_done += 1u;
            st->drafted_total += 1u;
            st->mtp_accept_ema = 0.9f * st->mtp_accept_ema + 0.1f * static_cast<float>(acc);

            qwen4_adaptive_stage_next_draft(st, step_state, tok_ids, mtp_tok_ids);
            const unsigned int keep_going = (
                !hit_stop
                && st->steps_done < st->max_steps
                && st->emitted_len + 2u <= st->max_emit
                && st->committed_len + 2u <= 64u
            ) ? 1u : 0u;
            cudaGraphSetConditional(cond_refresh, st->has_pending_refresh);
            cudaGraphSetConditional(cond_while, keep_going);
        }
        s_copy_kind = copy_kind;
    }
    __syncthreads();

    if (s_copy_kind == 1u) {
        qwen4_copy_f32_cta(mtp_h_draft, mtp_h_saved, hc_dim);
    } else if (s_copy_kind == 2u && mtp_h_saved != nullptr) {
        qwen4_copy_f32_cta(mtp_h_saved + hc_dim, mtp_h_saved + static_cast<size_t>(2u) * hc_dim, hc_dim);
    }
}
#endif

__global__ void qwen4_cond_k2_init_kernel(
    Qwen4CondK2State* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids,
    uint32_t* __restrict__ mtp_tok_ids
) {
    if (threadIdx.x != 0u) return;
    step_state->cur_tok = st->cur_tok;
    step_state->cur_pos = st->start_mtp_pos;
    step_state->out_tok = 0u;
    step_state->chain_len = 0u;
    tok_ids[0] = st->cur_tok;
    if (mtp_tok_ids != nullptr) {
        if (st->has_refresh == 2u) {
            mtp_tok_ids[0] = st->refresh_tok;
            mtp_tok_ids[1] = st->refresh_tok2;
            mtp_tok_ids[2] = st->cur_tok;
        } else if (st->has_refresh != 0u) {
            mtp_tok_ids[0] = st->refresh_tok;
            mtp_tok_ids[1] = st->cur_tok;
        }
    }
    st->did_k2 = 0u;
    st->d1 = 0u;
    st->d2 = 0u;
    st->p1 = 0.0f;
    st->p2 = 0.0f;
}

__global__ void qwen4_cond_k2_check_p1_kernel(
    Qwen4CondK2State* __restrict__ st,
    const DeviceStepState* __restrict__ step_state,
    const float* __restrict__ probs,
    cudaGraphConditionalHandle cond_run_d2
) {
    if (threadIdx.x != 0u) return;
    const uint32_t d1 = step_state->chain_tokens[0];
    const float p1 = probs[0];
    st->d1 = d1;
    st->p1 = p1;
    cudaGraphSetConditional(cond_run_d2, (p1 >= st->p1_min) ? 1u : 0u);
}

__global__ void qwen4_cond_k2_prep_verify_kernel(
    Qwen4CondK2State* __restrict__ st,
    DeviceStepState* __restrict__ step_state,
    uint32_t* __restrict__ tok_ids,
    const float* __restrict__ probs,
    cudaGraphConditionalHandle cond_use_k2
) {
    if (threadIdx.x != 0u) return;
    bool take_k2 = false;
    if (st->p1 >= st->p1_min) {
        const uint32_t d2 = step_state->chain_tokens[1];
        const float p2 = probs[1];
        st->d2 = d2;
        st->p2 = p2;
        take_k2 = (st->p2_min <= 0.0f) || (st->p1 * p2 >= st->p2_min);
    }
    st->did_k2 = take_k2 ? 1u : 0u;
    step_state->cur_tok = st->cur_tok;
    step_state->cur_pos = st->start_pos;
    step_state->out_tok = 0u;
    step_state->chain_len = 0u;
    tok_ids[0] = st->cur_tok;
    tok_ids[1] = st->d1;
    if (take_k2) {
        tok_ids[2] = st->d2;
    }
    cudaGraphSetConditional(cond_use_k2, st->did_k2);
}

__global__ void qwen4_cond_k2_finish_kernel(
    Qwen4CondK2State* __restrict__ st,
    const uint32_t* __restrict__ out_tokens
) {
    if (threadIdx.x != 0u) return;
    st->verify_tokens[0] = out_tokens[0];
    st->verify_tokens[1] = out_tokens[1];
    st->verify_tokens[2] = (st->did_k2 != 0u) ? out_tokens[2] : 0u;
}

}  // namespace
#endif

extern "C" int32_t loopy_cuda_qwen4_cond_k1_init(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t mtp_tok_ids,
    uint64_t cond_while, uint64_t cond_refresh, uint64_t cond_parity
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    qwen4_cond_k1_init_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<const Qwen4CondLoopState*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mtp_tok_ids)),
        static_cast<cudaGraphConditionalHandle>(cond_while),
        static_cast<cudaGraphConditionalHandle>(cond_refresh),
        static_cast<cudaGraphConditionalHandle>(cond_parity)
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)tok_ids; (void)mtp_tok_ids;
    (void)cond_while; (void)cond_refresh; (void)cond_parity;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_k1_prep_verify(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    qwen4_cond_k1_prep_verify_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<const Qwen4CondLoopState*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids))
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)tok_ids;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_k1_commit_step(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t mtp_tok_ids,
    uint64_t out_tokens, uint64_t mtp_h_saved, uint64_t mtp_h_draft, uint32_t hc_dim,
    uint64_t cond_while, uint64_t cond_refresh, uint64_t cond_parity
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    qwen4_cond_k1_commit_step_kernel<<<1, 256, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<Qwen4CondLoopState*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mtp_tok_ids)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(out_tokens)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(mtp_h_saved)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(mtp_h_draft)),
        hc_dim,
        static_cast<cudaGraphConditionalHandle>(cond_while),
        static_cast<cudaGraphConditionalHandle>(cond_refresh),
        static_cast<cudaGraphConditionalHandle>(cond_parity)
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)tok_ids; (void)mtp_tok_ids;
    (void)out_tokens; (void)mtp_h_saved; (void)mtp_h_draft; (void)hc_dim;
    (void)cond_while; (void)cond_refresh; (void)cond_parity;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_adaptive_init(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t mtp_tok_ids,
    uint64_t cond_while, uint64_t cond_refresh
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    qwen4_cond_adaptive_init_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<const Qwen4CondAdaptiveState*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mtp_tok_ids)),
        static_cast<cudaGraphConditionalHandle>(cond_while),
        static_cast<cudaGraphConditionalHandle>(cond_refresh)
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)tok_ids; (void)mtp_tok_ids;
    (void)cond_while; (void)cond_refresh;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_adaptive_prep_verify(
    uint64_t stream, uint64_t cond_state, uint64_t draft_top2, uint64_t step_state, uint64_t tok_ids,
    uint64_t cond_verify_case
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    qwen4_cond_adaptive_prep_verify_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<Qwen4CondAdaptiveState*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<const Qwen4DraftTop2*>(static_cast<uintptr_t>(draft_top2)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids)),
        static_cast<cudaGraphConditionalHandle>(cond_verify_case)
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)draft_top2; (void)step_state; (void)tok_ids;
    (void)cond_verify_case;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_adaptive_prep_k2_verify(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    qwen4_cond_adaptive_prep_k2_verify_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<const Qwen4CondAdaptiveState*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids))
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)tok_ids;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_adaptive_commit_step(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t commit_step_state,
    uint64_t tok_ids, uint64_t mtp_tok_ids, uint64_t out_tokens,
    uint64_t mtp_h_saved, uint64_t mtp_h_draft, uint64_t ple_hist, uint64_t branch_choice_dev,
    uint32_t hc_dim, uint64_t cond_while, uint64_t cond_refresh
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    qwen4_cond_adaptive_commit_step_kernel<<<1, 256, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<Qwen4CondAdaptiveState*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(commit_step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mtp_tok_ids)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(out_tokens)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(mtp_h_saved)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(mtp_h_draft)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(ple_hist)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(branch_choice_dev)),
        hc_dim,
        static_cast<cudaGraphConditionalHandle>(cond_while),
        static_cast<cudaGraphConditionalHandle>(cond_refresh)
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)commit_step_state;
    (void)tok_ids; (void)mtp_tok_ids; (void)out_tokens;
    (void)mtp_h_saved; (void)mtp_h_draft; (void)ple_hist; (void)branch_choice_dev;
    (void)hc_dim; (void)cond_while; (void)cond_refresh;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_k2_init(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t mtp_tok_ids
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    qwen4_cond_k2_init_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<Qwen4CondK2State*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mtp_tok_ids))
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)tok_ids; (void)mtp_tok_ids;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_k2_check_p1(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t probs, uint64_t cond_run_d2
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    qwen4_cond_k2_check_p1_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<Qwen4CondK2State*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(probs)),
        static_cast<cudaGraphConditionalHandle>(cond_run_d2)
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)probs; (void)cond_run_d2;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_k2_prep_verify(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t probs,
    uint64_t cond_use_k2
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    qwen4_cond_k2_prep_verify_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<Qwen4CondK2State*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(step_state)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_ids)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(probs)),
        static_cast<cudaGraphConditionalHandle>(cond_use_k2)
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)step_state; (void)tok_ids; (void)probs; (void)cond_use_k2;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

extern "C" int32_t loopy_cuda_qwen4_cond_k2_finish(
    uint64_t stream, uint64_t cond_state, uint64_t out_tokens
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    qwen4_cond_k2_finish_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<Qwen4CondK2State*>(static_cast<uintptr_t>(cond_state)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(out_tokens))
    );
    return static_cast<int32_t>(cudaGetLastError());
#else
    (void)stream; (void)cond_state; (void)out_tokens;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

namespace {

__constant__ uint32_t kQwen4DraftCommonSeedRows[32] = {
    198u, 220u, 264u, 279u, 304u, 311u, 315u, 323u,
    358u, 369u, 374u, 387u, 389u, 419u, 429u, 438u,
    458u, 476u, 498u, 518u, 525u, 537u, 553u, 576u,
    582u, 594u, 624u, 659u, 678u, 700u, 714u, 773u
};

__device__ __forceinline__ uint32_t draft_f32_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ float draft_ordered_u32_to_f32(uint32_t u) {
    u ^= (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u);
}

#define DRAFT_PX_S8(u, sel) (__uint_as_float(__byte_perm((u), 0x4B000000u, (sel))) - 8388736.0f)

__device__ __forceinline__ void draft_px_w8(uint2 q, float (&w)[8]) {
    const uint32_t u0 = q.x ^ 0x80808080u;
    const uint32_t u1 = q.y ^ 0x80808080u;
    w[0] = DRAFT_PX_S8(u0, 0x7540u);
    w[1] = DRAFT_PX_S8(u0, 0x7541u);
    w[2] = DRAFT_PX_S8(u0, 0x7542u);
    w[3] = DRAFT_PX_S8(u0, 0x7543u);
    w[4] = DRAFT_PX_S8(u1, 0x7540u);
    w[5] = DRAFT_PX_S8(u1, 0x7541u);
    w[6] = DRAFT_PX_S8(u1, 0x7542u);
    w[7] = DRAFT_PX_S8(u1, 0x7543u);
}

__device__ __forceinline__ float draft_px_dot8(uint2 q, float4 x0, float4 x1) {
    float w[8];
    draft_px_w8(q, w);
    float a = __fmul_rn(w[0], x0.x);
    float b = __fmul_rn(w[1], x0.y);
    a = fmaf(w[2], x0.z, a);
    b = fmaf(w[3], x0.w, b);
    a = fmaf(w[4], x1.x, a);
    b = fmaf(w[5], x1.y, b);
    a = fmaf(w[6], x1.z, a);
    b = fmaf(w[7], x1.w, b);
    return __fadd_rn(a, b);
}

__device__ __forceinline__ float draft_px_nib(uint32_t w, uint32_t sh) {
    return __uint_as_float(0x4B000000u | ((w >> sh) & 0xFu)) - 8388608.0f;
}

__device__ __forceinline__ void draft_px_nib8(
    uint32_t w,
    float (&lo)[4],
    float (&hi)[4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    const uint32_t u_lo = w & 0x0F0F0F0Fu;
    const uint32_t u_hi = (w >> 4) & 0x0F0F0F0Fu;
    Half2U32 h_lo0, h_lo1, h_hi0, h_hi1;
    h_lo0.u32 = __byte_perm(u_lo, 0x64646464u, 0x4140u);
    h_lo1.u32 = __byte_perm(u_lo, 0x64646464u, 0x4342u);
    h_hi0.u32 = __byte_perm(u_hi, 0x64646464u, 0x4140u);
    h_hi1.u32 = __byte_perm(u_hi, 0x64646464u, 0x4342u);
    const __half2 bias = __floats2half2_rn(1024.0f, 1024.0f);
    const float2 l0 = __half22float2(__hsub2(h_lo0.h2, bias));
    const float2 l1 = __half22float2(__hsub2(h_lo1.h2, bias));
    const float2 r0 = __half22float2(__hsub2(h_hi0.h2, bias));
    const float2 r1 = __half22float2(__hsub2(h_hi1.h2, bias));
    lo[0] = l0.x; lo[1] = l0.y; lo[2] = l1.x; lo[3] = l1.y;
    hi[0] = r0.x; hi[1] = r0.y; hi[2] = r1.x; hi[3] = r1.y;
#else
    lo[0] = draft_px_nib(w, 0u);  hi[0] = draft_px_nib(w, 4u);
    lo[1] = draft_px_nib(w, 8u);  hi[1] = draft_px_nib(w, 12u);
    lo[2] = draft_px_nib(w, 16u); hi[2] = draft_px_nib(w, 20u);
    lo[3] = draft_px_nib(w, 24u); hi[3] = draft_px_nib(w, 28u);
#endif
}

__global__ void __launch_bounds__(256) qwen4_draft_head_prune4_seed_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_base,
    uint32_t n_rows_total,
    uint32_t n_cols,
    const float* __restrict__ x,
    const DeviceStepState* __restrict__ state,
    float* __restrict__ x_norm_out,
    uint32_t* __restrict__ g_lb_u32
) {
    LOOPY_PDL_ENTRY();
    __shared__ float sx[2048];
    __shared__ float s_xnorm_part[8];
    __shared__ float s_max[8];
    __shared__ uint32_t s_cur_tok;

    if (n_cols > 2048u) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;

    float sum_x2 = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_cols; i += 256u) {
        const float xv = loopy_ld_act(&x[i]);
        sx[i] = xv;
        sum_x2 = fmaf(xv, xv, sum_x2);
    }
    sum_x2 = warp_reduce_sum(sum_x2);
    if (lane == 0u) s_xnorm_part[warp] = sum_x2;
    if (threadIdx.x == 0u) {
        s_cur_tok = (state != nullptr) ? loopy_ld_act(&state->cur_tok) : 0xFFFFFFFFu;
    }
    __syncthreads();

    if (warp == 0u) {
        float bx2 = (lane < 8u) ? s_xnorm_part[lane] : 0.0f;
        bx2 = warp_reduce_sum(bx2);
        if (lane == 0u) {
            x_norm_out[0] = sqrtf(bx2) * 1.001f + 1e-5f;
        }
    }

    const uint32_t n_blocks = n_cols >> 5;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint32_t* vocab = kQwen4DraftCommonSeedRows;
    const uint32_t n_seeds = (s_cur_tok < n_rows_total) ? 65u : 64u;

    float max_dot = -INFINITY;
    for (uint32_t idx = warp; idx < n_seeds; idx += 8u) {
        uint32_t r;
        if (idx < 32u) {
            r = (idx < n_base) ? idx : 0xFFFFFFFFu;
        } else if (idx < 64u) {
            const uint32_t cv = vocab[idx - 32u];
            r = (cv < n_base) ? cv : 0xFFFFFFFFu;
        } else {
            r = s_cur_tok;
        }
        if (r < n_rows_total) {
            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
            float acc = 0.0f;
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t off = b * 32u + sub * 8u;
                const float4 xf0 = *reinterpret_cast<const float4*>(&sx[off]);
                const float4 xf1 = *reinterpret_cast<const float4*>(&sx[off + 4u]);
                acc = fmaf(__half2float(__ldg(&w_scales[row_blk + b])),
                           draft_px_dot8(__ldg(&wq[row_blk * 4u + b * 4u + sub]), xf0, xf1), acc);
            }
            const float dot = warp_reduce_sum(acc);
            if (lane == 0u && dot > max_dot) {
                max_dot = dot;
            }
        }
    }
    if (lane == 0u) s_max[warp] = max_dot;
    __syncthreads();

    if (warp == 0u) {
        float mv = (lane < 8u) ? s_max[lane] : -INFINITY;
        uint32_t dummy = 0u;
        warp_argmax(mv, dummy);
        if (lane == 0u) {
            g_lb_u32[0] = draft_f32_to_ordered_u32(mv);
        }
    }
}

template <bool CALC_LSE>
__global__ void __launch_bounds__(512) qwen4_draft_head_prune4_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_r_norm,
    uint32_t n_base,
    uint32_t n_rows_total,
    const float* __restrict__ x,
    const uint32_t* __restrict__ extra_ids,
    const uint32_t* __restrict__ n_extra_ptr,
    const float* __restrict__ x_norm_in,
    uint32_t* __restrict__ g_lb_u32,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    float* __restrict__ partial_sums,
    unsigned int* __restrict__ done_counter,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    float* __restrict__ probs,
    uint32_t* __restrict__ tok_window
) {
    __shared__ float4 sx4[544];
    __shared__ __align__(8) float s_xbias[64];
    __shared__ float s_val[16];
    __shared__ uint32_t s_idx[16];
    __shared__ float s_lse_v[16];
    __shared__ float s_lse_s[16];
    __shared__ float s_lb[16];
    __shared__ float s_xnorm;
    __shared__ float s_lb_init;
    __shared__ bool s_last;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r0 = blockIdx.x * 16u + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint2* w_hi_u2 = reinterpret_cast<const uint2*>(w_hi);
    const __half2* w_scales2 = reinterpret_cast<const __half2*>(w_scales);

    Qwen4U32x8 pre_hi;
    __half2 pre_d2 = __floats2half2_rn(0.0f, 0.0f);
    float pre_rnorm = 0.0f;
    if (r0 < n_base) {
        pre_hi = qwen4_ldg256_u2x4(&w_hi_u2[static_cast<size_t>(r0) * 128u + lane * 4u]);
        pre_d2 = __ldg(&w_scales2[static_cast<size_t>(r0) * 32u + lane]);
        pre_rnorm = __half2float(__ldg(&w_r_norm[r0]));
    }
    LOOPY_PDL_ENTRY();

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t b_st = threadIdx.x >> 3;
    const uint32_t c8_st = threadIdx.x & 7u;
    const uint32_t dst_st = (b_st >> 1) * 17u + (b_st & 1u) * 8u + c8_st;
    const float4 xv = loopy_ld_act(&x4[threadIdx.x]);
    sx4[dst_st] = xv;
    float s4 = (xv.x + xv.y) + (xv.z + xv.w);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 4u);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2u);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1u);
    if (c8_st == 0u) {
        s_xbias[b_st] = -120.5f * s4;
    }
    if (threadIdx.x == 0u) {
        s_xnorm = loopy_ld_act(&x_norm_in[0]);
        s_lb_init = draft_ordered_u32_to_f32(loopy_ld_act(&g_lb_u32[0]));
    }
    __syncthreads();

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    float lse_v = -INFINITY;
    float lse_s = 0.0f;
    if (lane == 0u) {
        s_lb[warp] = s_lb_init;
    }
    __syncwarp();

    const uint32_t n_extra = (extra_ids != nullptr && n_extra_ptr != nullptr) ? loopy_ld_act(n_extra_ptr) : 0u;
    const uint32_t n_total = n_base + n_extra;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t s4_ex_base = (blk_lane >> 1) * 17u + (blk_lane & 1u) * 8u + sub * 2u;

    uint32_t iter = 0u;
    for (uint32_t idx = r0; idx < n_total; idx += gridDim.x * 16u) {
        const uint32_t r = (idx < n_base) ? idx : loopy_ld_act(&extra_ids[idx - n_base]);
        const bool valid_r = (r < n_rows_total);
        const bool did_pre = (iter == 0u && idx < n_base);
        if (!did_pre && valid_r) {
            pre_hi = qwen4_ldg256_u2x4(&w_hi_u2[static_cast<size_t>(r) * 128u + lane * 4u]);
            pre_d2 = __ldg(&w_scales2[static_cast<size_t>(r) * 32u + lane]);
            pre_rnorm = __half2float(__ldg(&w_r_norm[r]));
        }

        float d0_sum = 0.0f;
        float d1_sum = 0.0f;
        if (valid_r) {
            const uint32_t b0_words[4] = { pre_hi.u[0].x, pre_hi.u[0].y, pre_hi.u[1].x, pre_hi.u[1].y };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                float w_lo[4], w_hi_f[4];
                draft_px_nib8(b0_words[s], w_lo, w_hi_f);
                const float4* bp = &sx4[lane * 17u + s * 2u];
                const float4 x0 = bp[0];
                const float4 x1 = bp[1];
                float acc_s = fmaf(w_lo[0], x0.x, d0_sum);
                acc_s = fmaf(w_lo[1], x0.y, acc_s);
                acc_s = fmaf(w_lo[2], x0.z, acc_s);
                acc_s = fmaf(w_lo[3], x0.w, acc_s);
                acc_s = fmaf(w_hi_f[0], x1.x, acc_s);
                acc_s = fmaf(w_hi_f[1], x1.y, acc_s);
                acc_s = fmaf(w_hi_f[2], x1.z, acc_s);
                d0_sum = fmaf(w_hi_f[3], x1.w, acc_s);
            }
            const uint32_t b1_words[4] = { pre_hi.u[2].x, pre_hi.u[2].y, pre_hi.u[3].x, pre_hi.u[3].y };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                float w_lo[4], w_hi_f[4];
                draft_px_nib8(b1_words[s], w_lo, w_hi_f);
                const float4* bp = &sx4[lane * 17u + 8u + s * 2u];
                const float4 x0 = bp[0];
                const float4 x1 = bp[1];
                float acc_s = fmaf(w_lo[0], x0.x, d1_sum);
                acc_s = fmaf(w_lo[1], x0.y, acc_s);
                acc_s = fmaf(w_lo[2], x0.z, acc_s);
                acc_s = fmaf(w_lo[3], x0.w, acc_s);
                acc_s = fmaf(w_hi_f[0], x1.x, acc_s);
                acc_s = fmaf(w_hi_f[1], x1.y, acc_s);
                acc_s = fmaf(w_hi_f[2], x1.z, acc_s);
                d1_sum = fmaf(w_hi_f[3], x1.w, acc_s);
            }
        }

        const float2 d2f = __half22float2(pre_d2);
        const float2 xb = *reinterpret_cast<const float2*>(&s_xbias[2u * lane]);
        const float lane_hi = fmaf(
            d2f.x, fmaf(16.0f, d0_sum, xb.x),
            fmaf(d2f.y, fmaf(16.0f, d1_sum, xb.y), 0.0f)
        );
        const float dot_hi = warp_reduce_sum(lane_hi);
        uint32_t survive = 0u;
        if (lane == 0u && valid_r) {
            const float xn = s_xnorm;
            const float ub = fmaf(pre_rnorm, xn, dot_hi) + 1e-4f * xn + 1e-4f;
            if (ub >= s_lb[warp]) {
                survive = 1u;
            }
        }
        survive = __shfl_sync(0xFFFFFFFFu, survive, 0);

        if (survive != 0u) {
            const size_t row_blk = static_cast<size_t>(r) * 64u;
            float acc_ex = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t b = blk_lane + k * 8u;
                const uint2 q = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                const float dsc = __half2float(__ldg(&w_scales[row_blk + b]));
                const uint32_t s4_off = s4_ex_base + k * 68u;
                acc_ex = fmaf(dsc, draft_px_dot8(q, sx4[s4_off], sx4[s4_off + 1u]), acc_ex);
            }
            const float dot_ex = warp_reduce_sum(acc_ex);
            if (lane == 0u) {
                if (dot_ex > best_v || (dot_ex == best_v && r < best_i)) {
                    best_v = dot_ex;
                    best_i = r;
                }
                if (dot_ex > s_lb[warp]) {
                    s_lb[warp] = dot_ex;
                    atomicMax(&g_lb_u32[0], draft_f32_to_ordered_u32(dot_ex));
                }
                if constexpr (CALC_LSE) {
                    lse_merge(lse_v, lse_s, dot_ex, 1.0f);
                }
            }
        } else if constexpr (CALC_LSE) {
            if (lane == 0u && valid_r) {
                lse_merge(lse_v, lse_s, dot_hi, 1.0f);
            }
        }

        if ((iter < 4u || (iter & 3u) == 3u) && lane == 0u) {
            const float glb = draft_ordered_u32_to_f32(__ldcg(&g_lb_u32[0]));
            if (glb > s_lb[warp]) s_lb[warp] = glb;
        }
        ++iter;
    }

    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        if constexpr (CALC_LSE) {
            s_lse_v[warp] = lse_v;
            s_lse_s[warp] = lse_s;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < 16u) ? s_val[lane] : -INFINITY;
        uint32_t bi = (lane < 16u) ? s_idx[lane] : 0xFFFFFFFFu;
        float lv = (CALC_LSE && lane < 16u) ? s_lse_v[lane] : -INFINITY;
        float ls = (CALC_LSE && lane < 16u) ? s_lse_s[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
            if constexpr (CALC_LSE) {
                const float olv = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
                const float ols = __shfl_xor_sync(0xFFFFFFFFu, ls, off);
                lse_merge(lv, ls, olv, ols);
            }
        }
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
            if constexpr (CALC_LSE) {
                partial_sums[blockIdx.x] = ls;
                partial_sums[gridDim.x + blockIdx.x] = lv;
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        s_last = (atomicInc(done_counter, gridDim.x - 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const uint32_t n_groups = gridDim.x;
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    float lv = -INFINITY;
    float ls = 0.0f;
    for (uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const float gv = __ldcg(&partial_vals[g]);
        const uint32_t gi = __ldcg(&partial_idxs[g]);
        if (gv > bv || (gv == bv && gi < bi)) {
            bv = gv;
            bi = gi;
        }
        if constexpr (CALC_LSE) {
            lse_merge(lv, ls, __ldcg(&partial_sums[n_groups + g]), __ldcg(&partial_sums[g]));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
        if constexpr (CALC_LSE) {
            const float olv = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
            const float ols = __shfl_xor_sync(0xFFFFFFFFu, ls, off);
            lse_merge(lv, ls, olv, ols);
        }
    }
    if (lane == 0u) {
        s_val[warp] = bv;
        s_idx[warp] = bi;
        if constexpr (CALC_LSE) {
            s_lse_v[warp] = lv;
            s_lse_s[warp] = ls;
        }
    }
    __syncthreads();
    if (warp == 0u) {
        float fbv = (lane < 16u) ? s_val[lane] : -INFINITY;
        uint32_t fbi = (lane < 16u) ? s_idx[lane] : 0xFFFFFFFFu;
        float flv = (CALC_LSE && lane < 16u) ? s_lse_v[lane] : -INFINITY;
        float fls = (CALC_LSE && lane < 16u) ? s_lse_s[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, fbv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fbi, off);
            if (ov > fbv || (ov == fbv && oi < fbi)) {
                fbv = ov;
                fbi = oi;
            }
            if constexpr (CALC_LSE) {
                const float olv = __shfl_xor_sync(0xFFFFFFFFu, flv, off);
                const float ols = __shfl_xor_sync(0xFFFFFFFFu, fls, off);
                lse_merge(flv, fls, olv, ols);
            }
        }
        if (lane == 0u) {
            const bool none = (fbi == 0xFFFFFFFFu);
            if (none) fbi = 0u;
            const float p = (CALC_LSE && !none && fls > 0.0f) ? (__expf(fbv - flv) / fls) : 0.0f;
            out_tokens[0] = fbi;
            if (state != nullptr) {
                const uint32_t c = loopy_ld_act(&state->chain_len);
                const uint32_t pos = loopy_ld_act(&state->cur_pos);
                state->out_tok = fbi;
                state->cur_tok = fbi;
                state->cur_pos = pos + 1u;
                if (c < 64u) {
                    state->chain_tokens[c] = fbi;
                    state->chain_len = c + 1u;
                    if (probs != nullptr) probs[c] = p;
                    if (tok_window != nullptr) tok_window[c + 1u] = fbi;
                }
            } else if (probs != nullptr) {
                probs[0] = p;
            }
        }
    }
}

}  // namespace

extern "C" int32_t loopy_cuda_qwen4_draft_head_prune4(
    uint64_t stream,
    uint64_t w_qs,
    uint64_t w_scales,
    uint64_t w_hi,
    uint64_t w_r_norm,
    uint32_t n_base,
    uint32_t n_rows_total,
    uint32_t n_cols,
    uint64_t x,
    uint64_t extra_ids,
    uint64_t n_extra_ptr,
    uint64_t x_norm_tmp,
    uint64_t lb_u32_tmp,
    uint64_t partial_vals,
    uint64_t partial_idxs,
    uint64_t partial_sums,
    uint64_t done_counter,
    uint64_t out_tokens,
    uint64_t state,
    uint64_t probs,
    uint64_t tok_window
) {
    if (n_cols != 2048u || n_base == 0u || n_base > n_rows_total
        || w_hi == 0u || w_r_norm == 0u || x_norm_tmp == 0u || lb_u32_tmp == 0u || done_counter == 0u
        || ((w_hi & 31ULL) != 0ULL) || ((x & 15ULL) != 0ULL)) {
        return -1;
    }
    static const uint32_t p4_mult = [] {
        const char* e = getenv("LOOPY_QWEN4_DRAFT_P4_MULT");
        const int v = (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
        return static_cast<uint32_t>(v < 1 ? 1 : (v > 8 ? 8 : v));
    }();
    uint32_t n_groups = static_cast<uint32_t>(draft_sm_count()) * p4_mult;
    const uint32_t min_groups = (n_base + 15u) / 16u;
    if (n_groups > min_groups) n_groups = min_groups;
    if (n_groups > 1024u) n_groups = 1024u;
    if (n_groups == 0u) n_groups = 1u;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    loopy_launch_pdl(
        qwen4_draft_head_prune4_seed_kernel,
        1u, 256u, 0u, st,
        reinterpret_cast<const uint4*>(static_cast<uintptr_t>(w_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales)),
        n_base, n_rows_total, n_cols,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(x_norm_tmp)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(lb_u32_tmp))
    );
    const bool calc_lse = (partial_sums != 0u && probs != 0u);
    auto k1 = calc_lse ? qwen4_draft_head_prune4_stage1_kernel<true>
                       : qwen4_draft_head_prune4_stage1_kernel<false>;
    loopy_launch_pdl(
        k1,
        n_groups, 512u, 0u, st,
        reinterpret_cast<const uint4*>(static_cast<uintptr_t>(w_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(w_hi)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_r_norm)),
        n_base, n_rows_total,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(extra_ids)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(n_extra_ptr)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x_norm_tmp)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(lb_u32_tmp)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(partial_vals)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(partial_idxs)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(partial_sums)),
        reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(done_counter)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens)),
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(probs)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(tok_window))
    );
    return static_cast<int32_t>(cudaGetLastError());
}
