// Inkling 2 prefill attention on tensor cores (mma.sync m16n8k16, f16 inputs, f32 accumulate).
//
// Replaces pf_attn_kernel for head_dim 128. One CTA = 64 query tokens of one query head, 4 warps
// with 16 query rows each. Keys stream through shared memory in tiles of 32 with cp.async:
// earlier keys from the f16 cache, chunk keys from kc and vc (pf_kv_prep wrote them). K tiles
// are double buffered. V has one buffer, refilled right after each P V step and waited for just
// before the next one, so its load overlaps that tile's QK and softmax. That keeps shared memory
// at 47.6 KB, so two CTAs fit on an SM (a 512-token chunk is 192 CTAs on 170 SMs).
// Key tiles are 32 wide, not 64: the Q hi + lo fragments take 64 registers and the 16 x 128
// output accumulator another 64, and a 64-key score tile on top of that would spill.
//
// Per tile and warp:
//   S = Q K^T. Q is the clipped, tau-scaled f32 query split into f16 hi + lo parts, so the
//     product keeps about 22 bits of the query (two MMAs per k-step). K is f16 already.
//   Relative bias. bias(row, key) = R[row] . rel_bias[dist] depends on the distance only through
//     a Toeplitz pattern: within a 16 x 32 block, dist = D + row - col takes 47 values. The CTA
//     stages those rel_bias rows (f16 hi + lo, zero past the extent), each warp computes
//     R . rel_bias for all 47 with MMAs (R split hi + lo too), writes the 16 x 48 result to
//     shared memory and gathers bias(row, col) from it.
//   logit = S * kq_scale + bias - sink, masked to the causal and sliding window range.
//   Online softmax with the sink as a key of logit zero: m starts at 0 and l at 1.
//   O += P V with P rounded to f16 and V fragments from ldmatrix.trans.
// The epilogue divides by l, multiplies by sigmoid(gate) and writes f32 rows. The output
// projection GEMM quantizes them itself (pf_quantize). A fused quantize epilogue can go here once
// the GEMM input format settles: the CTA owns 128 contiguous channels of 64 rows.
//
// Not a bitwise match of decode: prefill only promises a tolerance, like the rest of the fast
// prefill path. No PDL: prefill launches are prompt sized.
#include "inkling2_attn_api.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define FA_HD 128u
#define FA_BQ 64u
#define FA_GQA3_BQ 32u
#define FA_BKV 32u
#define FA_THREADS 128u
#define FA_GQA3_THREADS 192u
#define FA_KSTRIDE 136u                   // halves per staged K or V row (272 B, conflict-free)
#define FA_RSTRIDE 24u                    // halves per staged rel_bias row (48 B)
#define FA_RROWS (FA_BQ + FA_BKV)         // staged rel_bias rows per tile (95 used)
#define FA_GQA3_RROWS (FA_GQA3_BQ + FA_BKV) // staged rel_bias rows for GQA3 tile (63 used)
#define FA_BCOLS 48u                      // Toeplitz columns per warp (47 used)

static_assert(sizeof(Ink2PfFaArgs) == 304, "ABI drift");

template <typename T>
static __host__ __device__ __forceinline__ T* fa_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

static __device__ __forceinline__ uint32_t fa_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ void fa_mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void fa_ldsm_x4_trans(uint32_t* r, const void* smem_row) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

static __device__ __forceinline__ void fa_cp_async16(void* smem, const void* gmem, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(gmem), "r"(valid ? 16 : 0));
}

static __device__ __forceinline__ float fa_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float fa_exp2f(float x) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

// Splits x into an f16 hi part and an f16 lo part with hi + lo close to x (about 22 bits).
static __device__ __forceinline__ void fa_split(float x, float& hi, float& lo) {
    hi = __half2float(__float2half_rn(x));
    lo = x - hi;
}

template <int FUSE_QUANT>
static __device__ __forceinline__ void fa_epilogue(
    const Ink2PfFaArgs& fa,
    uint32_t h,
    uint32_t t0,
    uint32_t t1,
    bool v0_ok,
    bool v1_ok,
    float inv0,
    float inv1,
    const float o[16][4]
) {
    const Ink2PfAttnArgs& a = fa.base;
    const uint32_t tig = threadIdx.x & 3u;
    const uint32_t q_dim = a.n_heads * FA_HD;
    const float* gate = fa_p<const float>(a.gate_raw);

    if constexpr (FUSE_QUANT == 0) {
        float* out = fa_p<float>(a.out);
#pragma unroll
        for (uint32_t n = 0u; n < 16u; ++n) {
            const uint32_t col = h * FA_HD + n * 8u + 2u * tig;
            if (v0_ok) {
                const size_t base = static_cast<size_t>(t0) * q_dim + col;
                float2 r;
                r.x = o[n][0] * inv0 * fa_sigmoid(gate[base]);
                r.y = o[n][1] * inv0 * fa_sigmoid(gate[base + 1u]);
                *reinterpret_cast<float2*>(out + base) = r;
            }
            if (v1_ok) {
                const size_t base = static_cast<size_t>(t1) * q_dim + col;
                float2 r;
                r.x = o[n][2] * inv1 * fa_sigmoid(gate[base]);
                r.y = o[n][3] * inv1 * fa_sigmoid(gate[base + 1u]);
                *reinterpret_cast<float2*>(out + base) = r;
            }
        }
    } else {
        constexpr bool INT8_ONLY = (FUSE_QUANT == 1);
        constexpr float qmax = INT8_ONLY ? 127.0f : 32767.0f;
        constexpr int qimax = INT8_ONLY ? 127 : 32767;
        uint8_t* q_ptr = fa_p<uint8_t>(fa.act_out.q);
        uint8_t* q2_ptr = INT8_ONLY ? nullptr : fa_p<uint8_t>(fa.act_out.q2);
        float* sc_ptr = fa_p<float>(fa.act_out.scale);
        const uint32_t nb_row = q_dim / 32u;
#pragma unroll
        for (uint32_t blk = 0u; blk < 4u; ++blk) {
            float g0[8], g1[8];
            float amax0 = 0.0f;
            float amax1 = 0.0f;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t n = blk * 4u + m;
                const uint32_t col = h * FA_HD + n * 8u + 2u * tig;
                if (v0_ok) {
                    const size_t base = static_cast<size_t>(t0) * q_dim + col;
                    g0[2u * m] = o[n][0] * inv0 * fa_sigmoid(gate[base]);
                    g0[2u * m + 1u] = o[n][1] * inv0 * fa_sigmoid(gate[base + 1u]);
                    amax0 = fmaxf(amax0, fmaxf(fabsf(g0[2u * m]), fabsf(g0[2u * m + 1u])));
                }
                if (v1_ok) {
                    const size_t base = static_cast<size_t>(t1) * q_dim + col;
                    g1[2u * m] = o[n][2] * inv1 * fa_sigmoid(gate[base]);
                    g1[2u * m + 1u] = o[n][3] * inv1 * fa_sigmoid(gate[base + 1u]);
                    amax1 = fmaxf(amax1, fmaxf(fabsf(g1[2u * m]), fabsf(g1[2u * m + 1u])));
                }
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
            const float d0 = amax0 / qmax;
            const float id0 = amax0 > 0.0f ? qmax / amax0 : 0.0f;
            const float d1 = amax1 / qmax;
            const float id1 = amax1 > 0.0f ? qmax / amax1 : 0.0f;
            if (v0_ok && tig == 0u) sc_ptr[static_cast<size_t>(t0) * nb_row + h * 4u + blk] = d0;
            if (v1_ok && tig == 0u) sc_ptr[static_cast<size_t>(t1) * nb_row + h * 4u + blk] = d1;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t n = blk * 4u + m;
                const uint32_t col = h * FA_HD + n * 8u + 2u * tig;
                if (v0_ok) {
                    const size_t base = static_cast<size_t>(t0) * q_dim + col;
                    const int x0 = min(qimax, max(-qimax, __float2int_rn(g0[2u * m] * id0)));
                    const int x1 = min(qimax, max(-qimax, __float2int_rn(g0[2u * m + 1u] * id0)));
                    if constexpr (INT8_ONLY) {
                        *reinterpret_cast<uint16_t*>(q_ptr + base) = static_cast<uint16_t>(
                            (static_cast<uint32_t>(x0) & 0xFFu) | ((static_cast<uint32_t>(x1) & 0xFFu) << 8)
                        );
                    } else {
                        *reinterpret_cast<uint16_t*>(q_ptr + base) = static_cast<uint16_t>(
                            (static_cast<uint32_t>(x0 >> 8) & 0xFFu) | ((static_cast<uint32_t>(x1 >> 8) & 0xFFu) << 8)
                        );
                        *reinterpret_cast<uint16_t*>(q2_ptr + base) = static_cast<uint16_t>(
                            (static_cast<uint32_t>(x0) & 0xFFu) | ((static_cast<uint32_t>(x1) & 0xFFu) << 8)
                        );
                    }
                }
                if (v1_ok) {
                    const size_t base = static_cast<size_t>(t1) * q_dim + col;
                    const int x0 = min(qimax, max(-qimax, __float2int_rn(g1[2u * m] * id1)));
                    const int x1 = min(qimax, max(-qimax, __float2int_rn(g1[2u * m + 1u] * id1)));
                    if constexpr (INT8_ONLY) {
                        *reinterpret_cast<uint16_t*>(q_ptr + base) = static_cast<uint16_t>(
                            (static_cast<uint32_t>(x0) & 0xFFu) | ((static_cast<uint32_t>(x1) & 0xFFu) << 8)
                        );
                    } else {
                        *reinterpret_cast<uint16_t*>(q_ptr + base) = static_cast<uint16_t>(
                            (static_cast<uint32_t>(x0 >> 8) & 0xFFu) | ((static_cast<uint32_t>(x1 >> 8) & 0xFFu) << 8)
                        );
                        *reinterpret_cast<uint16_t*>(q2_ptr + base) = static_cast<uint16_t>(
                            (static_cast<uint32_t>(x0) & 0xFFu) | ((static_cast<uint32_t>(x1) & 0xFFu) << 8)
                        );
                    }
                }
            }
        }
    }
}

template <bool SPLIT_F16, int FUSE_QUANT>
__global__ void __launch_bounds__(FA_THREADS, 2) fa_attn_kernel(Ink2PfFaArgs fa) {
    const Ink2PfAttnArgs& a = fa.base;
    extern __shared__ __align__(16) unsigned char fa_smem[];
    __half* s_k = reinterpret_cast<__half*>(fa_smem);
    __half* s_v = s_k + 2u * FA_BKV * FA_KSTRIDE;
    __half* s_rb = s_v + FA_BKV * FA_KSTRIDE;
    __half* s_rbl = SPLIT_F16 ? (s_rb + FA_RROWS * FA_RSTRIDE) : nullptr;
    float* s_bm = reinterpret_cast<float*>(s_rb + (SPLIT_F16 ? 2u : 1u) * FA_RROWS * FA_RSTRIDE);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    const uint32_t h = blockIdx.x;
    const uint32_t hk = h / G;
    const uint32_t kv_dim = a.n_kv_heads * FA_HD;
    const uint32_t q_dim = a.n_heads * FA_HD;
    const uint32_t rel = a.rel_dim;
    const uint32_t qt = gridDim.y - 1u - blockIdx.y;
    const uint32_t q0 = qt * FA_BQ;
    const uint32_t t_last = min(q0 + FA_BQ, a.n_tok) - 1u;
    const uint32_t pos_first = a.pos0 + q0;
    const uint32_t pos_last = a.pos0 + t_last;

    const uint32_t r0 = warp * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const uint32_t t0 = min(q0 + r0, t_last);
    const uint32_t t1 = min(q0 + r1, t_last);
    const uint32_t p0 = a.pos0 + q0 + r0;
    const uint32_t p1 = a.pos0 + q0 + r1;

    const float* q_clip = fa_p<const float>(a.q_clip) + h * FA_HD;
    const float* qr0 = fa_p<const float>(a.q_raw) + static_cast<size_t>(t0) * q_dim + h * FA_HD;
    const float* qr1 = fa_p<const float>(a.q_raw) + static_cast<size_t>(t1) * q_dim + h * FA_HD;
    float qv0[32];
    float qv1[32];
    float ss0 = 0.0f;
    float ss1 = 0.0f;
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t col = ks * 16u + 2u * tig + (e & 1u) + (e >> 1) * 8u;
            const float c = q_clip[col];
            qv0[ks * 4u + e] = qr0[col] * c;
            qv1[ks * 4u + e] = qr1[col] * c;
            ss0 = fmaf(qv0[ks * 4u + e], qv0[ks * 4u + e], ss0);
            ss1 = fmaf(qv1[ks * 4u + e], qv1[ks * 4u + e], ss1);
        }
    }
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
    const auto tau_of = [&](uint32_t pos) {
        return a.is_full != 0u
            ? 1.0f + a.log_alpha * logf(fmaxf(1.0f, static_cast<float>(pos + 1u) * a.inv_log_floor))
            : 1.0f;
    };
    const float tau0 = tau_of(a.pos0 + t0);
    const float tau1 = tau_of(a.pos0 + t1);
    const float qs0 = a.qk_clip / fmaxf(sqrtf(ss0), a.qk_clip) * tau0;
    const float qs1 = a.qk_clip / fmaxf(sqrtf(ss1), a.qk_clip) * tau1;
    uint32_t qh[8][4];
    uint32_t ql[8][4];
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        if constexpr (SPLIT_F16) {
            float h00, l00, h01, l01, h10, l10, h11, l11;
            float h02, l02, h03, l03, h12, l12, h13, l13;
            fa_split(qv0[ks * 4u + 0u] * qs0, h00, l00);
            fa_split(qv0[ks * 4u + 1u] * qs0, h01, l01);
            fa_split(qv0[ks * 4u + 2u] * qs0, h02, l02);
            fa_split(qv0[ks * 4u + 3u] * qs0, h03, l03);
            fa_split(qv1[ks * 4u + 0u] * qs1, h10, l10);
            fa_split(qv1[ks * 4u + 1u] * qs1, h11, l11);
            fa_split(qv1[ks * 4u + 2u] * qs1, h12, l12);
            fa_split(qv1[ks * 4u + 3u] * qs1, h13, l13);
            qh[ks][0] = fa_pack_h2(h00, h01);
            qh[ks][1] = fa_pack_h2(h10, h11);
            qh[ks][2] = fa_pack_h2(h02, h03);
            qh[ks][3] = fa_pack_h2(h12, h13);
            ql[ks][0] = fa_pack_h2(l00, l01);
            ql[ks][1] = fa_pack_h2(l10, l11);
            ql[ks][2] = fa_pack_h2(l02, l03);
            ql[ks][3] = fa_pack_h2(l12, l13);
        } else {
            qh[ks][0] = fa_pack_h2(qv0[ks * 4u + 0u] * qs0, qv0[ks * 4u + 1u] * qs0);
            qh[ks][1] = fa_pack_h2(qv1[ks * 4u + 0u] * qs1, qv1[ks * 4u + 1u] * qs1);
            qh[ks][2] = fa_pack_h2(qv0[ks * 4u + 2u] * qs0, qv0[ks * 4u + 3u] * qs0);
            qh[ks][3] = fa_pack_h2(qv1[ks * 4u + 2u] * qs1, qv1[ks * 4u + 3u] * qs1);
        }
    }

    uint32_t rh[4];
    uint32_t rl[4];
    {
        const float* rc = fa_p<const float>(a.rel_clip) + h * rel;
        const float* rr0 = fa_p<const float>(a.r_raw) + static_cast<size_t>(t0) * a.n_heads * rel + h * rel;
        const float* rr1 = fa_p<const float>(a.r_raw) + static_cast<size_t>(t1) * a.n_heads * rel + h * rel;
        float rv0[4];
        float rv1[4];
        float sr0 = 0.0f;
        float sr1 = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t j = 2u * tig + (e & 1u) + (e >> 1) * 8u;
            rv0[e] = j < rel ? rr0[j] * rc[j] : 0.0f;
            rv1[e] = j < rel ? rr1[j] * rc[j] : 0.0f;
            sr0 = fmaf(rv0[e], rv0[e], sr0);
            sr1 = fmaf(rv1[e], rv1[e], sr1);
        }
        sr0 += __shfl_xor_sync(0xffffffffu, sr0, 1);
        sr0 += __shfl_xor_sync(0xffffffffu, sr0, 2);
        sr1 += __shfl_xor_sync(0xffffffffu, sr1, 1);
        sr1 += __shfl_xor_sync(0xffffffffu, sr1, 2);
        constexpr float M_LOG2E_F = 1.4426950408889634f;
        const float rs0 = a.rel_clip_t / fmaxf(sqrtf(sr0), a.rel_clip_t) * tau0 * M_LOG2E_F;
        const float rs1 = a.rel_clip_t / fmaxf(sqrtf(sr1), a.rel_clip_t) * tau1 * M_LOG2E_F;
        if constexpr (SPLIT_F16) {
            float hh[8];
            float ll[8];
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                fa_split(rv0[e] * rs0, hh[e], ll[e]);
                fa_split(rv1[e] * rs1, hh[4u + e], ll[4u + e]);
            }
            rh[0] = fa_pack_h2(hh[0], hh[1]);
            rh[1] = fa_pack_h2(hh[4], hh[5]);
            rh[2] = fa_pack_h2(hh[2], hh[3]);
            rh[3] = fa_pack_h2(hh[6], hh[7]);
            rl[0] = fa_pack_h2(ll[0], ll[1]);
            rl[1] = fa_pack_h2(ll[4], ll[5]);
            rl[2] = fa_pack_h2(ll[2], ll[3]);
            rl[3] = fa_pack_h2(ll[6], ll[7]);
        } else {
            rh[0] = fa_pack_h2(rv0[0] * rs0, rv0[1] * rs0);
            rh[1] = fa_pack_h2(rv1[0] * rs1, rv1[1] * rs1);
            rh[2] = fa_pack_h2(rv0[2] * rs0, rv0[3] * rs0);
            rh[3] = fa_pack_h2(rv1[2] * rs1, rv1[3] * rs1);
        }
    }
    constexpr float M_LOG2E_F = 1.4426950408889634f;
    const float sink0 = fa_p<const float>(a.sink)[static_cast<size_t>(t0) * a.n_heads + h] * M_LOG2E_F;
    const float sink1 = fa_p<const float>(a.sink)[static_cast<size_t>(t1) * a.n_heads + h] * M_LOG2E_F;

    float o[16][4];
#pragma unroll
    for (uint32_t n = 0u; n < 16u; ++n) {
        o[n][0] = 0.0f;
        o[n][1] = 0.0f;
        o[n][2] = 0.0f;
        o[n][3] = 0.0f;
    }
    float m0 = 0.0f, l0 = 1.0f, m1 = 0.0f, l1 = 1.0f;

    const uint32_t k_lo = (a.window != 0u && pos_first + 1u > a.window) ? pos_first + 1u - a.window : 0u;
    const uint32_t k_hi = pos_last;
    const uint32_t k_start = (k_lo / FA_BKV) * FA_BKV;
    const uint32_t n_tiles = (k_hi - k_start) / FA_BKV + 1u;
    const __half* kc = fa_p<const __half>(a.kc);
    const __half* vc = fa_p<const __half>(a.vc);
    const __half* kv_k = fa_p<const __half>(a.kv_k);
    const __half* kv_v = fa_p<const __half>(a.kv_v);

    auto load_rows = [&](__half* dst, const __half* cache, const __half* chunk, uint32_t k0) {
        if (k0 <= k_hi) {
            for (uint32_t idx = tid; idx < FA_BKV * 16u; idx += FA_THREADS) {
                const uint32_t row = idx >> 4;
                const uint32_t ch = idx & 15u;
                const uint32_t kp = k0 + row;
                const bool valid = kp <= k_hi;
                const __half* src = chunk;
                if (valid) {
                    src = kp < a.pos0
                        ? cache + static_cast<size_t>(kp % a.kv_cap) * kv_dim + hk * FA_HD + ch * 8u
                        : chunk + static_cast<size_t>(kp - a.pos0) * kv_dim + hk * FA_HD + ch * 8u;
                }
                fa_cp_async16(dst + row * FA_KSTRIDE + ch * 8u, src, valid);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const float* rel_bias = fa_p<const float>(a.rel_bias);
    float* bm = s_bm + warp * 16u * FA_BCOLS;
    const float kq = a.kq_scale * M_LOG2E_F;
    const uint32_t win = a.window;

    load_rows(s_k, kv_k, kc, k_start);
    load_rows(s_v, kv_v, vc, k_start);
    for (uint32_t it = 0u; it < n_tiles; ++it) {
        const uint32_t stage = it & 1u;
        const uint32_t k0 = k_start + it * FA_BKV;
        load_rows(s_k + (stage ^ 1u) * FA_BKV * FA_KSTRIDE, kv_k, kc, k0 + FA_BKV);
        asm volatile("cp.async.wait_group 2;\n" ::);
        const int dbase = static_cast<int>(pos_first) - static_cast<int>(k0) - static_cast<int>(FA_BKV - 1u);
        for (uint32_t idx = tid; idx < FA_RROWS * 16u; idx += FA_THREADS) {
            const uint32_t row = idx >> 4;
            const uint32_t j = idx & 15u;
            const int dist = dbase + static_cast<int>(row);
            float v = 0.0f;
            if (dist >= 0 && static_cast<uint32_t>(dist) < a.extent && j < rel) {
                v = __ldg(rel_bias + static_cast<size_t>(dist) * rel + j);
            }
            const __half hi = __float2half_rn(v);
            s_rb[row * FA_RSTRIDE + j] = hi;
            if constexpr (SPLIT_F16) {
                s_rbl[row * FA_RSTRIDE + j] = __float2half_rn(v - __half2float(hi));
            }
        }
        __syncthreads();

        const __half* sk = s_k + stage * FA_BKV * FA_KSTRIDE;
        float sacc[4][4];
#pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            sacc[n][0] = sacc[n][1] = sacc[n][2] = sacc[n][3] = 0.0f;
            const uint32_t* krow = reinterpret_cast<const uint32_t*>(sk + (n * 8u + gid) * FA_KSTRIDE);
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t b0 = krow[ks * 8u + tig];
                const uint32_t b1 = krow[ks * 8u + 4u + tig];
                fa_mma(sacc[n], qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], b0, b1);
                if constexpr (SPLIT_F16) {
                    fa_mma(sacc[n], ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], b0, b1);
                }
            }
        }

#pragma unroll
        for (uint32_t n = 0u; n < FA_BCOLS / 8u; ++n) {
            float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t roff = (warp * 16u + n * 8u + gid) * FA_RSTRIDE;
            const uint32_t* rrow = reinterpret_cast<const uint32_t*>(s_rb + roff);
            const uint32_t b0 = rrow[tig];
            const uint32_t b1 = rrow[4u + tig];
            fa_mma(bacc, rh[0], rh[1], rh[2], rh[3], b0, b1);
            if constexpr (SPLIT_F16) {
                const uint32_t* rrowl = reinterpret_cast<const uint32_t*>(s_rbl + roff);
                fa_mma(bacc, rl[0], rl[1], rl[2], rl[3], b0, b1);
                fa_mma(bacc, rh[0], rh[1], rh[2], rh[3], rrowl[tig], rrowl[4u + tig]);
            }
            bm[gid * FA_BCOLS + n * 8u + 2u * tig] = bacc[0];
            bm[gid * FA_BCOLS + n * 8u + 2u * tig + 1u] = bacc[1];
            bm[(gid + 8u) * FA_BCOLS + n * 8u + 2u * tig] = bacc[2];
            bm[(gid + 8u) * FA_BCOLS + n * 8u + 2u * tig + 1u] = bacc[3];
        }
        __syncwarp();

        float mx0 = m0;
        float mx1 = m1;
#pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t rloc = gid + (e >> 1) * 8u;
                const uint32_t col = n * 8u + 2u * tig + (e & 1u);
                const uint32_t kp = k0 + col;
                const uint32_t pr = (e >> 1) ? p1 : p0;
                const bool ok = kp <= pr && (win == 0u || pr - kp < win) && kp >= k_lo;
                const float sk_ = (e >> 1) ? sink1 : sink0;
                const float bias = bm[rloc * FA_BCOLS + (rloc + FA_BKV - 1u - col)];
                const float l = ok ? sacc[n][e] * kq + (bias - sk_) : -INFINITY;
                sacc[n][e] = l;
                if (e >> 1) {
                    mx1 = fmaxf(mx1, l);
                } else {
                    mx0 = fmaxf(mx0, l);
                }
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float al0 = fa_exp2f(m0 - mx0);
        const float al1 = fa_exp2f(m1 - mx1);
        float ps0 = 0.0f;
        float ps1 = 0.0f;
        uint32_t pa[4][2];
#pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const float e0 = fa_exp2f(sacc[n][0] - mx0);
            const float e1 = fa_exp2f(sacc[n][1] - mx0);
            const float e2 = fa_exp2f(sacc[n][2] - mx1);
            const float e3 = fa_exp2f(sacc[n][3] - mx1);
            ps0 += e0 + e1;
            ps1 += e2 + e3;
            pa[n][0] = fa_pack_h2(e0, e1);
            pa[n][1] = fa_pack_h2(e2, e3);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * al0 + ps0;
        l1 = l1 * al1 + ps1;
        m0 = mx0;
        m1 = mx1;
#pragma unroll
        for (uint32_t n = 0u; n < 16u; ++n) {
            o[n][0] *= al0;
            o[n][1] *= al0;
            o[n][2] *= al1;
            o[n][3] *= al1;
        }

        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; ++kk) {
            const uint32_t a0 = pa[2u * kk][0];
            const uint32_t a1 = pa[2u * kk][1];
            const uint32_t a2 = pa[2u * kk + 1u][0];
            const uint32_t a3 = pa[2u * kk + 1u][1];
            const uint32_t vrow = kk * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
#pragma unroll
            for (uint32_t np = 0u; np < 8u; ++np) {
                uint32_t b[4];
                fa_ldsm_x4_trans(b, s_v + vrow * FA_KSTRIDE + np * 16u + (lane >> 4) * 8u);
                fa_mma(o[2u * np], a0, a1, a2, a3, b[0], b[1]);
                fa_mma(o[2u * np + 1u], a0, a1, a2, a3, b[2], b[3]);
            }
        }
        __syncthreads();
        load_rows(s_v, kv_v, vc, k0 + FA_BKV);
    }

    const float inv0 = 1.0f / l0;
    const float inv1 = 1.0f / l1;
    const bool v0 = q0 + r0 <= t_last;
    const bool v1 = q0 + r1 <= t_last;
    fa_epilogue<FUSE_QUANT>(fa, h, t0, t1, v0, v1, inv0, inv1, o);
}

// GQA-3 specialized kernel: 1 CTA per KV head (3 Q heads x 32 query rows = 6 warps, 192 threads).
// Single-f16 Q/R/rel_bias keeps SMEM at 47.6 KB so 2 CTAs/SM remain resident while reading K/V
// once per 3 Q heads.
template <int FUSE_QUANT>
__global__ void __launch_bounds__(FA_GQA3_THREADS, 2) fa_attn_gqa3_kernel(Ink2PfFaArgs fa) {
    const Ink2PfAttnArgs& a = fa.base;
    extern __shared__ __align__(16) unsigned char fa_smem[];
    __half* s_k = reinterpret_cast<__half*>(fa_smem);
    __half* s_v = s_k + 2u * FA_BKV * FA_KSTRIDE;
    __half* s_rb = s_v + FA_BKV * FA_KSTRIDE;
    float* s_bm = reinterpret_cast<float*>(s_rb + FA_GQA3_RROWS * FA_RSTRIDE);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t hk = blockIdx.x;
    const uint32_t g = warp >> 1;
    const uint32_t w_loc = warp & 1u;
    const uint32_t h = hk * 3u + g;
    const uint32_t kv_dim = a.n_kv_heads * FA_HD;
    const uint32_t q_dim = a.n_heads * FA_HD;
    const uint32_t rel = a.rel_dim;
    const uint32_t qt = gridDim.y - 1u - blockIdx.y;
    const uint32_t q0 = qt * FA_GQA3_BQ;
    const uint32_t t_last = min(q0 + FA_GQA3_BQ, a.n_tok) - 1u;
    const uint32_t pos_first = a.pos0 + q0;
    const uint32_t pos_last = a.pos0 + t_last;

    const uint32_t r0 = w_loc * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const uint32_t t0 = min(q0 + r0, t_last);
    const uint32_t t1 = min(q0 + r1, t_last);
    const uint32_t p0 = a.pos0 + q0 + r0;
    const uint32_t p1 = a.pos0 + q0 + r1;

    const float* q_clip = fa_p<const float>(a.q_clip) + h * FA_HD;
    const float* qr0 = fa_p<const float>(a.q_raw) + static_cast<size_t>(t0) * q_dim + h * FA_HD;
    const float* qr1 = fa_p<const float>(a.q_raw) + static_cast<size_t>(t1) * q_dim + h * FA_HD;
    float qv0[32];
    float qv1[32];
    float ss0 = 0.0f;
    float ss1 = 0.0f;
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t col = ks * 16u + 2u * tig + (e & 1u) + (e >> 1) * 8u;
            const float c = q_clip[col];
            qv0[ks * 4u + e] = qr0[col] * c;
            qv1[ks * 4u + e] = qr1[col] * c;
            ss0 = fmaf(qv0[ks * 4u + e], qv0[ks * 4u + e], ss0);
            ss1 = fmaf(qv1[ks * 4u + e], qv1[ks * 4u + e], ss1);
        }
    }
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
    const auto tau_of = [&](uint32_t pos) {
        return a.is_full != 0u
            ? 1.0f + a.log_alpha * logf(fmaxf(1.0f, static_cast<float>(pos + 1u) * a.inv_log_floor))
            : 1.0f;
    };
    const float tau0 = tau_of(a.pos0 + t0);
    const float tau1 = tau_of(a.pos0 + t1);
    const float qs0 = a.qk_clip / fmaxf(sqrtf(ss0), a.qk_clip) * tau0;
    const float qs1 = a.qk_clip / fmaxf(sqrtf(ss1), a.qk_clip) * tau1;
    uint32_t qh[8][4];
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        qh[ks][0] = fa_pack_h2(qv0[ks * 4u + 0u] * qs0, qv0[ks * 4u + 1u] * qs0);
        qh[ks][1] = fa_pack_h2(qv1[ks * 4u + 0u] * qs1, qv1[ks * 4u + 1u] * qs1);
        qh[ks][2] = fa_pack_h2(qv0[ks * 4u + 2u] * qs0, qv0[ks * 4u + 3u] * qs0);
        qh[ks][3] = fa_pack_h2(qv1[ks * 4u + 2u] * qs1, qv1[ks * 4u + 3u] * qs1);
    }

    uint32_t rh[4];
    {
        const float* rc = fa_p<const float>(a.rel_clip) + h * rel;
        const float* rr0 = fa_p<const float>(a.r_raw) + static_cast<size_t>(t0) * a.n_heads * rel + h * rel;
        const float* rr1 = fa_p<const float>(a.r_raw) + static_cast<size_t>(t1) * a.n_heads * rel + h * rel;
        float rv0[4];
        float rv1[4];
        float sr0 = 0.0f;
        float sr1 = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t j = 2u * tig + (e & 1u) + (e >> 1) * 8u;
            rv0[e] = j < rel ? rr0[j] * rc[j] : 0.0f;
            rv1[e] = j < rel ? rr1[j] * rc[j] : 0.0f;
            sr0 = fmaf(rv0[e], rv0[e], sr0);
            sr1 = fmaf(rv1[e], rv1[e], sr1);
        }
        sr0 += __shfl_xor_sync(0xffffffffu, sr0, 1);
        sr0 += __shfl_xor_sync(0xffffffffu, sr0, 2);
        sr1 += __shfl_xor_sync(0xffffffffu, sr1, 1);
        sr1 += __shfl_xor_sync(0xffffffffu, sr1, 2);
        constexpr float M_LOG2E_F = 1.4426950408889634f;
        const float rs0 = a.rel_clip_t / fmaxf(sqrtf(sr0), a.rel_clip_t) * tau0 * M_LOG2E_F;
        const float rs1 = a.rel_clip_t / fmaxf(sqrtf(sr1), a.rel_clip_t) * tau1 * M_LOG2E_F;
        rh[0] = fa_pack_h2(rv0[0] * rs0, rv0[1] * rs0);
        rh[1] = fa_pack_h2(rv1[0] * rs1, rv1[1] * rs1);
        rh[2] = fa_pack_h2(rv0[2] * rs0, rv0[3] * rs0);
        rh[3] = fa_pack_h2(rv1[2] * rs1, rv1[3] * rs1);
    }
    constexpr float M_LOG2E_F = 1.4426950408889634f;
    const float sink0 = fa_p<const float>(a.sink)[static_cast<size_t>(t0) * a.n_heads + h] * M_LOG2E_F;
    const float sink1 = fa_p<const float>(a.sink)[static_cast<size_t>(t1) * a.n_heads + h] * M_LOG2E_F;

    float o[16][4];
#pragma unroll
    for (uint32_t n = 0u; n < 16u; ++n) {
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    }
    float m0 = 0.0f, l0 = 1.0f, m1 = 0.0f, l1 = 1.0f;

    const uint32_t k_lo = (a.window != 0u && pos_first + 1u > a.window) ? pos_first + 1u - a.window : 0u;
    const uint32_t k_hi = pos_last;
    const uint32_t k_start = (k_lo / FA_BKV) * FA_BKV;
    const uint32_t n_tiles = (k_hi - k_start) / FA_BKV + 1u;
    const __half* kc = fa_p<const __half>(a.kc);
    const __half* vc = fa_p<const __half>(a.vc);
    const __half* kv_k = fa_p<const __half>(a.kv_k);
    const __half* kv_v = fa_p<const __half>(a.kv_v);

    auto load_rows = [&](__half* dst, const __half* cache, const __half* chunk, uint32_t k0) {
        if (k0 <= k_hi) {
            for (uint32_t idx = tid; idx < FA_BKV * 16u; idx += FA_GQA3_THREADS) {
                const uint32_t row = idx >> 4;
                const uint32_t ch = idx & 15u;
                const uint32_t kp = k0 + row;
                const bool valid = kp <= k_hi;
                const __half* src = chunk;
                if (valid) {
                    src = kp < a.pos0
                        ? cache + static_cast<size_t>(kp % a.kv_cap) * kv_dim + hk * FA_HD + ch * 8u
                        : chunk + static_cast<size_t>(kp - a.pos0) * kv_dim + hk * FA_HD + ch * 8u;
                }
                fa_cp_async16(dst + row * FA_KSTRIDE + ch * 8u, src, valid);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const float* rel_bias = fa_p<const float>(a.rel_bias);
    float* bm = s_bm + warp * 16u * FA_BCOLS;
    const float kq = a.kq_scale * M_LOG2E_F;
    const uint32_t win = a.window;

    load_rows(s_k, kv_k, kc, k_start);
    load_rows(s_v, kv_v, vc, k_start);
    for (uint32_t it = 0u; it < n_tiles; ++it) {
        const uint32_t stage = it & 1u;
        const uint32_t k0 = k_start + it * FA_BKV;
        load_rows(s_k + (stage ^ 1u) * FA_BKV * FA_KSTRIDE, kv_k, kc, k0 + FA_BKV);
        asm volatile("cp.async.wait_group 2;\n" ::);
        const int dbase = static_cast<int>(pos_first) - static_cast<int>(k0) - static_cast<int>(FA_BKV - 1u);
        for (uint32_t idx = tid; idx < FA_GQA3_RROWS * 16u; idx += FA_GQA3_THREADS) {
            const uint32_t row = idx >> 4;
            const uint32_t j = idx & 15u;
            const int dist = dbase + static_cast<int>(row);
            float v = 0.0f;
            if (dist >= 0 && static_cast<uint32_t>(dist) < a.extent && j < rel) {
                v = __ldg(rel_bias + static_cast<size_t>(dist) * rel + j);
            }
            s_rb[row * FA_RSTRIDE + j] = __float2half_rn(v);
        }
        __syncthreads();

        const __half* sk = s_k + stage * FA_BKV * FA_KSTRIDE;
        float sacc[4][4];
#pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            sacc[n][0] = sacc[n][1] = sacc[n][2] = sacc[n][3] = 0.0f;
            const uint32_t* krow = reinterpret_cast<const uint32_t*>(sk + (n * 8u + gid) * FA_KSTRIDE);
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t b0 = krow[ks * 8u + tig];
                const uint32_t b1 = krow[ks * 8u + 4u + tig];
                fa_mma(sacc[n], qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], b0, b1);
            }
        }

#pragma unroll
        for (uint32_t n = 0u; n < FA_BCOLS / 8u; ++n) {
            float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t roff = (w_loc * 16u + n * 8u + gid) * FA_RSTRIDE;
            const uint32_t* rrow = reinterpret_cast<const uint32_t*>(s_rb + roff);
            fa_mma(bacc, rh[0], rh[1], rh[2], rh[3], rrow[tig], rrow[4u + tig]);
            bm[gid * FA_BCOLS + n * 8u + 2u * tig] = bacc[0];
            bm[gid * FA_BCOLS + n * 8u + 2u * tig + 1u] = bacc[1];
            bm[(gid + 8u) * FA_BCOLS + n * 8u + 2u * tig] = bacc[2];
            bm[(gid + 8u) * FA_BCOLS + n * 8u + 2u * tig + 1u] = bacc[3];
        }
        __syncwarp();

        float mx0 = m0;
        float mx1 = m1;
#pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t rloc = gid + (e >> 1) * 8u;
                const uint32_t col = n * 8u + 2u * tig + (e & 1u);
                const uint32_t kp = k0 + col;
                const uint32_t pr = (e >> 1) ? p1 : p0;
                const bool ok = kp <= pr && (win == 0u || pr - kp < win) && kp >= k_lo;
                const float sk_ = (e >> 1) ? sink1 : sink0;
                const float bias = bm[rloc * FA_BCOLS + (rloc + FA_BKV - 1u - col)];
                const float l = ok ? sacc[n][e] * kq + (bias - sk_) : -INFINITY;
                sacc[n][e] = l;
                if (e >> 1) {
                    mx1 = fmaxf(mx1, l);
                } else {
                    mx0 = fmaxf(mx0, l);
                }
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float al0 = fa_exp2f(m0 - mx0);
        const float al1 = fa_exp2f(m1 - mx1);
        float ps0 = 0.0f;
        float ps1 = 0.0f;
        uint32_t pa[4][2];
#pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const float e0 = fa_exp2f(sacc[n][0] - mx0);
            const float e1 = fa_exp2f(sacc[n][1] - mx0);
            const float e2 = fa_exp2f(sacc[n][2] - mx1);
            const float e3 = fa_exp2f(sacc[n][3] - mx1);
            ps0 += e0 + e1;
            ps1 += e2 + e3;
            pa[n][0] = fa_pack_h2(e0, e1);
            pa[n][1] = fa_pack_h2(e2, e3);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 = l0 * al0 + ps0;
        l1 = l1 * al1 + ps1;
        m0 = mx0;
        m1 = mx1;
#pragma unroll
        for (uint32_t n = 0u; n < 16u; ++n) {
            o[n][0] *= al0;
            o[n][1] *= al0;
            o[n][2] *= al1;
            o[n][3] *= al1;
        }

        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
#pragma unroll
        for (uint32_t kk = 0u; kk < 2u; ++kk) {
            const uint32_t a0 = pa[2u * kk][0];
            const uint32_t a1 = pa[2u * kk][1];
            const uint32_t a2 = pa[2u * kk + 1u][0];
            const uint32_t a3 = pa[2u * kk + 1u][1];
            const uint32_t vrow = kk * 16u + (lane & 7u) + ((lane >> 3) & 1u) * 8u;
#pragma unroll
            for (uint32_t np = 0u; np < 8u; ++np) {
                uint32_t b[4];
                fa_ldsm_x4_trans(b, s_v + vrow * FA_KSTRIDE + np * 16u + (lane >> 4) * 8u);
                fa_mma(o[2u * np], a0, a1, a2, a3, b[0], b[1]);
                fa_mma(o[2u * np + 1u], a0, a1, a2, a3, b[2], b[3]);
            }
        }
        __syncthreads();
        load_rows(s_v, kv_v, vc, k0 + FA_BKV);
    }

    const float inv0 = 1.0f / l0;
    const float inv1 = 1.0f / l1;
    const bool v0 = q0 + r0 <= t_last;
    const bool v1 = q0 + r1 <= t_last;
    fa_epilogue<FUSE_QUANT>(fa, h, t0, t1, v0, v1, inv0, inv1, o);
}

template <bool SPLIT_F16>
static constexpr size_t fa_smem_bytes() {
    return 3u * FA_BKV * FA_KSTRIDE * sizeof(__half)
        + (SPLIT_F16 ? 2u : 1u) * FA_RROWS * FA_RSTRIDE * sizeof(__half)
        + 4u * 16u * FA_BCOLS * sizeof(float);
}

static constexpr size_t fa_gqa3_smem_bytes() {
    return 3u * FA_BKV * FA_KSTRIDE * sizeof(__half)
        + FA_GQA3_RROWS * FA_RSTRIDE * sizeof(__half)
        + 6u * 16u * FA_BCOLS * sizeof(float);
}

extern "C" int32_t loopy_cuda_ink2pf_fa_supported(uint32_t head_dim, uint32_t rel_dim, uint32_t n_heads, uint32_t n_kv_heads) {
    if (head_dim != FA_HD || rel_dim == 0u || rel_dim > 16u || n_kv_heads == 0u) return 0;
    if (n_heads % n_kv_heads != 0u || n_heads / n_kv_heads > INK2PF_MAX_GQA) return 0;
    return 1;
}

template <bool SPLIT_F16, int FUSE_QUANT>
static int32_t fa_launch_std(cudaStream_t st, const Ink2PfFaArgs& fa) {
    constexpr size_t smem = fa_smem_bytes<SPLIT_F16>();
    static bool attr_set = false;
    if (!attr_set) {
        const cudaError_t e = cudaFuncSetAttribute(
            fa_attn_kernel<SPLIT_F16, FUSE_QUANT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)
        );
        if (e != cudaSuccess) return static_cast<int32_t>(e);
        attr_set = true;
    }
    const dim3 grid(fa.base.n_heads, (fa.base.n_tok + FA_BQ - 1u) / FA_BQ);
    fa_attn_kernel<SPLIT_F16, FUSE_QUANT><<<grid, FA_THREADS, smem, st>>>(fa);
    return static_cast<int32_t>(cudaGetLastError());
}

template <int FUSE_QUANT>
static int32_t fa_launch_gqa3(cudaStream_t st, const Ink2PfFaArgs& fa) {
    constexpr size_t smem = fa_gqa3_smem_bytes();
    static bool attr_set = false;
    if (!attr_set) {
        const cudaError_t e = cudaFuncSetAttribute(
            fa_attn_gqa3_kernel<FUSE_QUANT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)
        );
        if (e != cudaSuccess) return static_cast<int32_t>(e);
        attr_set = true;
    }
    const dim3 grid(fa.base.n_kv_heads, (fa.base.n_tok + FA_GQA3_BQ - 1u) / FA_GQA3_BQ);
    fa_attn_gqa3_kernel<FUSE_QUANT><<<grid, FA_GQA3_THREADS, smem, st>>>(fa);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_ink2pf_fa_prepare_attrs(void) {
    static bool done = false;
    if (done) return 0;
    const size_t s_split = fa_smem_bytes<true>();
    const size_t s_single = fa_smem_bytes<false>();
    const size_t s_gqa3 = fa_gqa3_smem_bytes();
    cudaFuncSetAttribute(fa_attn_kernel<true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_split));
    cudaFuncSetAttribute(fa_attn_kernel<true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_split));
    cudaFuncSetAttribute(fa_attn_kernel<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_split));
    cudaFuncSetAttribute(fa_attn_kernel<false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_single));
    cudaFuncSetAttribute(fa_attn_kernel<false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_single));
    cudaFuncSetAttribute(fa_attn_kernel<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_single));
    cudaFuncSetAttribute(fa_attn_gqa3_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_gqa3));
    cudaFuncSetAttribute(fa_attn_gqa3_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_gqa3));
    cudaFuncSetAttribute(fa_attn_gqa3_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s_gqa3));
    cudaGetLastError();
    done = true;
    return 0;
}

extern "C" int32_t loopy_cuda_ink2pf_fa_v2(uint64_t stream, const Ink2PfFaArgs* args) {
    const Ink2PfFaArgs fa = *args;
    const Ink2PfAttnArgs& a = fa.base;
    if (!loopy_cuda_ink2pf_fa_supported(a.head_dim, a.rel_dim, a.n_heads, a.n_kv_heads)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (a.n_tok == 0u || a.kv_cap == 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
    int fq = 0;
    if (fa.fuse_quant != 0u) {
        if (fa.act_out.kind == INK2PF_ACT_INT8) fq = 1;
        else if (fa.act_out.kind == INK2PF_ACT_INT16) fq = 2;
        else return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint32_t G = a.n_heads / a.n_kv_heads;
    const bool single = (fa.fa_flags & INK2PF_FA_SINGLE_F16) != 0u;
    const bool gqa3 = (fa.fa_flags & INK2PF_FA_GQA3) != 0u && single && G == 3u;
    if (gqa3) {
        if (fq == 0) return fa_launch_gqa3<0>(st, fa);
        if (fq == 1) return fa_launch_gqa3<1>(st, fa);
        return fa_launch_gqa3<2>(st, fa);
    }
    if (single) {
        if (fq == 0) return fa_launch_std<false, 0>(st, fa);
        if (fq == 1) return fa_launch_std<false, 1>(st, fa);
        return fa_launch_std<false, 2>(st, fa);
    }
    if (fq == 0) return fa_launch_std<true, 0>(st, fa);
    if (fq == 1) return fa_launch_std<true, 1>(st, fa);
    return fa_launch_std<true, 2>(st, fa);
}

extern "C" int32_t loopy_cuda_ink2pf_fa(uint64_t stream, const Ink2PfAttnArgs* args) {
    Ink2PfFaArgs fa = {};
    fa.base = *args;
    return loopy_cuda_ink2pf_fa_v2(stream, &fa);
}
