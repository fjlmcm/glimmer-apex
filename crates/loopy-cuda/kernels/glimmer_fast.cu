// High-throughput FMA-enabled CUDA kernels for Muse Glimmer 1.5 (glimmer-apex v0.2.0):
//   1. Direction 4: Multi-Query Causal Prefill FlashAttention-2 (8x-16x lower Global KV DRAM traffic,
//      zero `attn_part` round-trip, fused gated epilogue, supporting FP16 / FP8 / NF4_64 Global KV)
//      + FMA-contracted Tiled INT8 Tensor-Core GEMM.
//   2. Direction 1: Blackwell `sm_120a` Native Hardware `NVFP4` Block-Scaled Tensor-Core GEMM
//      (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`
//      + hardware `cvt.rn.satfinite.e2m1x2.f32`) reading G256 weight tiles directly with 0 extra weight VRAM.
//   3. Direction 6: Zero-NCCL Low-Latency CUDA P2P / Mapped-Ring `TP=2` AllReduce kernel.

#include "glimmer_internal.cuh"

#include <cmath>
#include <cstdio>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define GLM_HAS_SM120_FP4 1
#else
#define GLM_HAS_SM120_FP4 0
#endif

namespace {

constexpr uint32_t kTile = GLM_TILE_BYTES;

__global__ void glm_sm120a_probe_kernel(uint32_t* out) {
#if GLM_HAS_SM120_FP4
    *out = 1u;
#else
    *out = 0u;
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

__device__ __forceinline__ void mma_f16(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t spread4(uint32_t n16) {
    uint32_t v = n16 & 0xFFFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    return v;
}

__device__ __forceinline__ uint32_t expand2_to_4(uint32_t b16) {
    uint32_t v = b16 & 0xFFFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    v = (v | (v << 2)) & 0x33333333u;
    return v;
}

__device__ __forceinline__ uint32_t expand1_to_bit2(uint32_t b8) {
    uint32_t v = b8 & 0xFFu;
    v = (v | (v << 12)) & 0x000F000Fu;
    v = (v | (v << 6)) & 0x03030303u;
    v = ((v | (v << 3)) & 0x11111111u) << 2;
    return v;
}

__device__ __forceinline__ float2 unpack_h2_f2(uint32_t bits) {
    const __half2 h2 = *reinterpret_cast<const __half2*>(&bits);
    return __half22float2(h2);
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo)))
        | (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16);
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// ---------------------------------------------------------------------------------------------
// Direction 4A: Multi-Query Causal Prefill FlashAttention-2 (HD = 128, 16 tokens x 8 Q-heads/CTA)
// ---------------------------------------------------------------------------------------------
//
// Each CTA (`256` threads = `8` warps) processes `16` consecutive query tokens `t0 .. t0 + 15`
// across `8` GQA query heads of KV head `c`. All `256` threads cooperatively fetch and unpack
// each 16-key K/V tile ONCE into shared memory (`4 KB` K + `4 KB` V), so `128` `(token, head)`
// queries share a single Global KV DRAM read (8x lower DRAM traffic per CTA, 16x via L2 across the
// 2 head-subgroup CTAs), with 1-pass FP16 Tensor-Core MMA + FP32 accumulation and fused sigmoid
// output gate directly to `out`.

constexpr uint32_t kPfQfWords = 8u * 32u * 4u; // 1024 uint32_t words (4 KB) per warp

__device__ __forceinline__ void pf_head_norm_rope_128(
    float v[4], uint32_t lane, const float* gamma, float eps, const float* freq, uint32_t pos, uint32_t neox
) {
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    ss = glm_warp_sum(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    for (uint32_t j = 0; j < 4u; ++j) {
        v[j] = v[j] * inv * __ldg(gamma + lane * 4u + j);
    }
    if (freq == nullptr) {
        return;
    }
    const float pf = static_cast<float>(pos);
    if (neox == 0u) {
        for (uint32_t jj = 0; jj < 2u; ++jj) {
            float sn, cs;
            sincosf(pf * __ldg(freq + lane * 2u + jj), &sn, &cs);
            const float x0 = v[2u * jj];
            const float x1 = v[2u * jj + 1u];
            v[2u * jj] = x0 * cs - x1 * sn;
            v[2u * jj + 1u] = x0 * sn + x1 * cs;
        }
    } else {
        for (uint32_t j = 0; j < 4u; ++j) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[j], 16);
            float sn, cs;
            sincosf(pf * __ldg(freq + (lane & 15u) * 4u + j), &sn, &cs);
            v[j] = lane < 16u ? v[j] * cs - other * sn : other * sn + v[j] * cs;
        }
    }
}

__global__ void __launch_bounds__(256, 2) glm_prefill_attn_flash_kernel(GlmFastPrefillAttnArgs a) {
    // 32 KB union shared memory: prologue uses `qf_all` to scatter-transpose Q into register-resident
    // `qr[8]` (0 SMEM reads for Q inside the K/V loop!), then reuses the exact same 32 KB for BK=32
    // (2 x 16-key tiles = 8 KB K + 8 KB V = 16 KB), halving __syncthreads() & softmax rescaling!
    union PrefillSmem {
        uint32_t qf_all[8u * kPfQfWords];
        struct {
            unsigned long long sk_u64[2u][8u * 2u * 32u];
            unsigned long long sv_u64[2u][16u * 32u];
        } kv;
    };
    __shared__ __align__(16) PrefillSmem sm;

    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t n_split = a.n_split > 1u ? a.n_split : 1u;
    const uint32_t h_sub_idx = blockIdx.z / n_split;
    const uint32_t split_idx = blockIdx.z - h_sub_idx * n_split;
    const uint32_t h_sub0 = h_sub_idx * 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    constexpr uint32_t hd = 128u;
    constexpr float kLog2E = 1.4426950408889634f;
    const float kq_scale_log2 = a.kq_scale * kLog2E;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t h_local = h_sub0 + warp;
    const bool warp_live = h_local < group;
    const uint32_t h_abs = c * group + h_local;

    uint32_t slot = 0u;
    uint32_t t0 = 0u;
    uint32_t tile_pos0 = 0u;
    uint32_t n_valid = 0u;
    if (a.fa2_tiles != nullptr) {
        if (tg >= a.n_fa2_tiles) {
            return;
        }
        const GlmFa2Tile ft = a.fa2_tiles[tg];
        slot = ft.slot;
        t0 = ft.tok_off;
        tile_pos0 = ft.tile_pos0;
        n_valid = ft.n_valid;
    } else {
        t0 = tg * 16u;
        if (t0 >= a.n_tok) {
            return;
        }
        slot = loopy_ld_act(&a.st->slot0);
        tile_pos0 = loopy_ld_act(&a.st->pos0) + t0;
        n_valid = min(16u, a.n_tok - t0);
    }

    // Zero Q fragment slab for this warp, transpose up to 16 query tokens, and hoist into `qr[8]`.
    uint32_t* qf = sm.qf_all + warp * kPfQfWords;
    for (uint32_t i = lane; i < kPfQfWords; i += 32u) {
        qf[i] = 0u;
    }
    __syncwarp();
    if (warp_live) {
        for (uint32_t r = 0; r < n_valid; ++r) {
            const uint32_t t = t0 + r;
            const uint64_t q_at = static_cast<uint64_t>(t) * a.y_stride + a.q_off + h_abs * hd + lane * 4u;
            float qv[4];
            for (uint32_t j = 0; j < 4u; ++j) {
                qv[j] = glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, q_at + j);
            }
            pf_head_norm_rope_128(qv, lane, a.q_norm, a.eps, a.freq, tile_pos0 + r, a.neox);
            for (uint32_t jj = 0; jj < 4u; jj += 2u) {
                const uint32_t e = lane * 4u + jj;
                const uint32_t er = e & 15u;
                const uint32_t slot_q =
                    (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u + (r >> 3) + 2u * (er >> 3);
                qf[slot_q] = pack_h2(qv[jj], qv[jj + 1u]);
            }
        }
    }
    __syncwarp();
    uint4 qr[8];
    #pragma unroll
    for (uint32_t st = 0; st < 8u; ++st) {
        qr[st] = warp_live ? *reinterpret_cast<const uint4*>(qf + (st * 32u + lane) * 4u) : make_uint4(0u, 0u, 0u, 0u);
    }

    // Valid key ranges [fa, la] for row grp (token t0 + grp) and [fb, lb] for row grp + 8 (token t0 + grp + 8).
    uint32_t fa = 1u, la = 0u, fb = 1u, lb = 0u;
    if (grp < n_valid) {
        const uint32_t pa = tile_pos0 + grp;
        fa = (a.window != 0u && pa + 1u > a.window) ? (pa + 1u - a.window) : 0u;
        la = pa;
    }
    if (grp + 8u < n_valid) {
        const uint32_t pb = tile_pos0 + grp + 8u;
        fb = (a.window != 0u && pb + 1u > a.window) ? (pb + 1u - a.window) : 0u;
        lb = pb;
    }

    const uint32_t p_lo = tile_pos0;
    const uint32_t p_hi = tile_pos0 + n_valid - 1u;
    const uint32_t kmin = (a.window != 0u && p_lo + 1u > a.window) ? (p_lo + 1u - a.window) : 0u;
    const uint32_t kmax = p_hi;
    const uint32_t t_first = kmin / 16u;
    const uint32_t t_last = kmax / 16u;
    const uint32_t n_tiles_tot = (t_last >= t_first) ? (t_last - t_first + 1u) : 0u;
    const uint32_t s_t0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx) * n_tiles_tot / n_split);
    const uint32_t s_t1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx + 1u) * n_tiles_tot / n_split);
    const uint64_t k_oct = static_cast<uint64_t>(8u) * a.n_kv_heads * hd;

    float o[16][4];
    #pragma unroll
    for (uint32_t oc = 0; oc < 16u; ++oc) {
        o[oc][0] = 0.0f;
        o[oc][1] = 0.0f;
        o[oc][2] = 0.0f;
        o[oc][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    __syncthreads();

    for (uint32_t tile_base = s_t0; tile_base < s_t1; tile_base += 2u) {
        const uint32_t n_sub = (tile_base + 1u < s_t1) ? 2u : 1u;

        // Cooperative 256-thread load & unpack of up to BK=32 (2 x 16-key tiles) of K and V.
        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            const uint32_t tile = tile_base + sub;
            const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, tile);
            #pragma unroll
            for (uint32_t pass = 0; pass < 2u; ++pass) {
                const uint32_t u = tid + pass * 256u;
                const uint32_t ln = u & 31u;
                const uint32_t gk = ln >> 2;
                const uint32_t tk = ln & 3u;

                const uint32_t h_half = (u >> 5) & 1u;
                const uint32_t st = u >> 6;
                const uint32_t key_k = tile * 16u + gk + h_half * 8u;
                if (key_k > kmax) {
                    sm.kv.sk_u64[sub][u] = 0ull;
                } else if (a.kv_k4 != nullptr) {
                    const uint64_t pk = static_cast<uint64_t>(pt) * 16u + gk + h_half * 8u;
                    const uint64_t krow_idx = pk * a.n_kv_heads + c;
                    const uint32_t f_off = st * 16u + tk * 4u;
                    const uint32_t c16 = loopy_ld_act(
                        reinterpret_cast<const uint16_t*>(a.kv_k4 + krow_idx * 64u + (f_off >> 1)));
                    const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (st >> 2));
                    sm.kv.sk_u64[sub][u] = unpack_nf4x4_k(c16, sc);
                } else if (a.kv_k8 != nullptr) {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt * 16u + gk) * a.n_kv_heads + c) * hd + tk * 4u + h_half * k_oct + st * 16u;
                    sm.kv.sk_u64[sub][u] = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_k8 + off)));
                } else {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt * 16u + gk) * a.n_kv_heads + c) * hd + tk * 4u + h_half * k_oct + st * 16u;
                    sm.kv.sk_u64[sub][u] = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_k + off));
                }

                const uint32_t oc = u >> 5;
                unsigned long long v64 = 0ull;
                if (a.kv_v4 != nullptr) {
                    const uint32_t e = oc * 8u + gk;
                    const uint64_t v_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + (e >> 1)) * 16u + tk * 4u;
                    const uint32_t w32 = loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v4 + v_off));
                    const uint64_t s_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + (oc >> 3)) * 16u + tk * 4u;
                    const unsigned long long s4 =
                        loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_vs + s_off));
                    v64 = unpack_nf4x4_v(w32, (e & 1u) != 0u, s4);
                } else if (a.kv_v8 != nullptr) {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * hd * 16u + gk * 16u + tk * 4u + oc * 128u;
                    v64 = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v8 + off)));
                } else {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * hd * 16u + gk * 16u + tk * 4u + oc * 128u;
                    v64 = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_v + off));
                }
                if (tile * 16u + 15u > kmax) {
                    v64 = glm_mask_vtile_u64(v64, tk, kmax + 1u - tile * 16u);
                }
                sm.kv.sv_u64[sub][u] = v64;
            }
        }
        __syncthreads();

        if (warp_live) {
            float sc[4][4] = {
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
            };
            if (n_sub == 2u) {
                #pragma unroll
                for (uint32_t st = 0; st < 8u; ++st) {
                    const uint4 ah = qr[st];
                    const unsigned long long b0 = sm.kv.sk_u64[0][(st * 2u + 0u) * 32u + lane];
                    const unsigned long long b1 = sm.kv.sk_u64[0][(st * 2u + 1u) * 32u + lane];
                    const unsigned long long b2 = sm.kv.sk_u64[1][(st * 2u + 0u) * 32u + lane];
                    const unsigned long long b3 = sm.kv.sk_u64[1][(st * 2u + 1u) * 32u + lane];
                    mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                    mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
                    mma_f16(sc[2], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b2), static_cast<uint32_t>(b2 >> 32));
                    mma_f16(sc[3], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b3), static_cast<uint32_t>(b3 >> 32));
                }
            } else {
                #pragma unroll
                for (uint32_t st = 0; st < 8u; ++st) {
                    const uint4 ah = qr[st];
                    const unsigned long long b0 = sm.kv.sk_u64[0][(st * 2u + 0u) * 32u + lane];
                    const unsigned long long b1 = sm.kv.sk_u64[0][(st * 2u + 1u) * 32u + lane];
                    mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                    mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
                }
            }

            float t0m = -INFINITY;
            float t1m = -INFINITY;
            const uint32_t n_oc = n_sub * 2u;
            const uint32_t bk_k0 = tile_base * 16u;
            const bool full_in = (bk_k0 >= fa && bk_k0 + n_sub * 16u - 1u <= la
                && bk_k0 >= fb && bk_k0 + n_sub * 16u - 1u <= lb);
            for (uint32_t oc = 0; oc < n_oc; ++oc) {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    bool in = full_in;
                    if (!full_in) {
                        const uint32_t key = bk_k0 + oc * 8u + 2u * tig + (i & 1u);
                        in = (i < 2u) ? (key >= fa && key <= la) : (key >= fb && key <= lb);
                    }
                    const float v = in ? (sc[oc][i] * kq_scale_log2) : -INFINITY;
                    sc[oc][i] = v;
                    if (i < 2u) {
                        t0m = fmaxf(t0m, v);
                    } else {
                        t1m = fmaxf(t1m, v);
                    }
                }
            }
            t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 1));
            t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 2));
            t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 1));
            t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 2));
            const float n0 = fmaxf(m0, t0m);
            const float n1 = fmaxf(m1, t1m);
            if (n0 != m0 || n1 != m1) {
                const float f0 = (n0 != m0) ? (m0 == -INFINITY ? 0.0f : fast_exp2f(m0 - n0)) : 1.0f;
                const float f1 = (n1 != m1) ? (m1 == -INFINITY ? 0.0f : fast_exp2f(m1 - n1)) : 1.0f;
                #pragma unroll
                for (uint32_t oc = 0; oc < 16u; ++oc) {
                    o[oc][0] *= f0;
                    o[oc][1] *= f0;
                    o[oc][2] *= f1;
                    o[oc][3] *= f1;
                }
                l0 *= f0;
                l1 *= f1;
                m0 = n0;
                m1 = n1;
            }

            for (uint32_t sub = 0; sub < n_sub; ++sub) {
                uint32_t ph[4];
                #pragma unroll
                for (uint32_t k2 = 0; k2 < 2u; ++k2) {
                    const uint32_t sc_idx = sub * 2u + k2;
                    float pr[4];
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const float mx = (i < 2u) ? m0 : m1;
                        pr[i] = (sc[sc_idx][i] == -INFINITY) ? 0.0f : fast_exp2f(sc[sc_idx][i] - mx);
                    }
                    l0 += pr[0] + pr[1];
                    l1 += pr[2] + pr[3];
                    ph[k2 * 2u] = pack_h2(pr[0], pr[1]);
                    ph[k2 * 2u + 1u] = pack_h2(pr[2], pr[3]);
                }
                #pragma unroll
                for (uint32_t oc = 0; oc < 16u; ++oc) {
                    const unsigned long long bv = sm.kv.sv_u64[sub][oc * 32u + lane];
                    mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(bv), static_cast<uint32_t>(bv >> 32));
                }
            }
        }
        __syncthreads();
    }

    if (!warp_live) {
        return;
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);

    if (n_split > 1u) {
        constexpr uint32_t kPfPartRow = 132u;
        const uint32_t n_hsub = (group + 7u) / 8u;
        float* part_cta = a.part
            + (((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * n_hsub + h_sub_idx) * n_split + split_idx)
                * (128u * kPfPartRow);
        if (grp < n_valid) {
            float* prow = part_cta + (warp * 16u + grp) * kPfPartRow;
            #pragma unroll
            for (uint32_t oc = 0; oc < 16u; ++oc) {
                *reinterpret_cast<float2*>(prow + oc * 8u + 2u * tig) = make_float2(o[oc][0], o[oc][1]);
            }
            if (tig == 0u) {
                prow[128] = m0;
                prow[129] = l0;
            }
        }
        if (grp + 8u < n_valid) {
            float* prow = part_cta + (warp * 16u + grp + 8u) * kPfPartRow;
            #pragma unroll
            for (uint32_t oc = 0; oc < 16u; ++oc) {
                *reinterpret_cast<float2*>(prow + oc * 8u + 2u * tig) = make_float2(o[oc][2], o[oc][3]);
            }
            if (tig == 0u) {
                prow[128] = m1;
                prow[129] = l1;
            }
        }
        return;
    }

    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    const bool has_gate = a.gate_off != 0xFFFFFFFFu;

    if (grp < n_valid) {
        const uint32_t ta = t0 + grp;
        const uint64_t out_base = (static_cast<uint64_t>(ta) * a.n_heads + h_abs) * hd;
        const uint64_t g_base = static_cast<uint64_t>(ta) * a.y_stride + a.gate_off + h_abs * hd;
        #pragma unroll
        for (uint32_t oc = 0; oc < 16u; ++oc) {
            const uint32_t d0 = oc * 8u + 2u * tig;
            float r0 = o[oc][0] * inv_l0;
            float r1 = o[oc][1] * inv_l0;
            if (has_gate) {
                r0 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_base + d0));
                r1 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_base + d0 + 1u));
            }
            *reinterpret_cast<float2*>(a.out + out_base + d0) = make_float2(r0, r1);
        }
    }
    if (grp + 8u < n_valid) {
        const uint32_t tb = t0 + grp + 8u;
        const uint64_t out_base = (static_cast<uint64_t>(tb) * a.n_heads + h_abs) * hd;
        const uint64_t g_base = static_cast<uint64_t>(tb) * a.y_stride + a.gate_off + h_abs * hd;
        #pragma unroll
        for (uint32_t oc = 0; oc < 16u; ++oc) {
            const uint32_t d0 = oc * 8u + 2u * tig;
            float r0 = o[oc][2] * inv_l1;
            float r1 = o[oc][3] * inv_l1;
            if (has_gate) {
                r0 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_base + d0));
                r1 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_base + d0 + 1u));
            }
            *reinterpret_cast<float2*>(a.out + out_base + d0) = make_float2(r0, r1);
        }
    }
}

__global__ void __launch_bounds__(256) glm_prefill_flash_merge_kernel(GlmFastPrefillAttnArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y >> 4;
    const uint32_t r = blockIdx.y & 15u;
    const uint32_t h_sub_idx = blockIdx.z;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    constexpr uint32_t hd = 128u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t h_local = h_sub_idx * 8u + warp;
    if (h_local >= group) {
        return;
    }
    uint32_t t0 = 0u;
    uint32_t n_valid = 0u;
    if (a.fa2_tiles != nullptr) {
        if (tg >= a.n_fa2_tiles) {
            return;
        }
        const GlmFa2Tile ft = a.fa2_tiles[tg];
        t0 = ft.tok_off;
        n_valid = ft.n_valid;
    } else {
        t0 = tg * 16u;
        if (t0 >= a.n_tok) {
            return;
        }
        n_valid = min(16u, a.n_tok - t0);
    }
    if (r >= n_valid) {
        return;
    }
    const uint32_t h_abs = c * group + h_local;
    constexpr uint32_t kPfPartRow = 132u;
    const uint32_t n_hsub = (group + 7u) / 8u;
    const float* part_base = a.part
        + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * n_hsub + h_sub_idx) * a.n_split * (128u * kPfPartRow);
    const uint32_t d0 = lane * 4u;
    const bool has_gate = a.gate_off != 0xFFFFFFFFu;

    const uint32_t row_off = (warp * 16u + r) * kPfPartRow;
    float gm = -INFINITY;
    for (uint32_t s = 0; s < a.n_split; ++s) {
        gm = fmaxf(gm, loopy_ld_act(part_base + s * (128u * kPfPartRow) + row_off + 128u));
    }
    float lsum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < a.n_split; ++s) {
        const float* ps = part_base + s * (128u * kPfPartRow) + row_off;
        const float mw = loopy_ld_act(ps + 128u);
        const float lw = loopy_ld_act(ps + 129u);
        if (mw == -INFINITY || lw <= 0.0f) {
            continue;
        }
        const float f = (mw == gm) ? 1.0f : fast_exp2f(mw - gm);
        lsum += lw * f;
        const float4 xv = loopy_ld_act(reinterpret_cast<const float4*>(ps + d0));
        acc.x += xv.x * f;
        acc.y += xv.y * f;
        acc.z += xv.z * f;
        acc.w += xv.w * f;
    }
    const float inv_l = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
    acc.x *= inv_l;
    acc.y *= inv_l;
    acc.z *= inv_l;
    acc.w *= inv_l;
    const uint32_t t = t0 + r;
    if (has_gate) {
        const uint64_t g_at = static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h_abs * hd + d0;
        acc.x *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 0u));
        acc.y *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 1u));
        acc.z *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 2u));
        acc.w *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 3u));
    }
    const uint64_t out_at = (static_cast<uint64_t>(t) * a.n_heads + h_abs) * hd + d0;
    *reinterpret_cast<float4*>(a.out + out_at) = acc;
}

// ---------------------------------------------------------------------------------------------
// Multi-Node GQA-16 Tensor-Core Tree FlashAttention-2 / Flash-Decoding (16 nodes x 8 Q-heads/CTA)
// ---------------------------------------------------------------------------------------------
//
// Shares a single cooperative 16-key K/V load into 8 KB shared memory across up to 16 speculative
// tree nodes x 8 GQA query heads (16x-48x lower KV bandwidth than per-node attention), supports
// FP16 / FP8 / NF4_64 Paged Global KV + SWA Circular Ring + 64-bit `anc_mask` over uncommitted
// `node_k` / `node_v` buffers, and runs in 100% deterministic tile/split order (zero atomics).

__global__ void __launch_bounds__(256, 2) glm_tree_attn_flash_kernel(GlmFastTreeAttnArgs a) {
    union TreeSmem {
        uint32_t qf_all[8u * kPfQfWords];
        struct {
            unsigned long long sk_u64[2u][8u * 2u * 32u];
            unsigned long long sv_u64[2u][16u * 32u];
        } kv;
    };
    __shared__ __align__(16) TreeSmem sm;
    __shared__ uint8_t s_udep[16];

    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t h_sub_idx = blockIdx.z / a.n_split;
    const uint32_t split_idx = blockIdx.z - h_sub_idx * a.n_split;
    const uint32_t h_sub0 = h_sub_idx * 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    constexpr uint32_t hd = 128u;
    constexpr float kLog2E = 1.4426950408889634f;
    const float kq_scale_log2 = a.kq_scale * kLog2E;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t h_local = h_sub0 + warp;
    const bool warp_live = h_local < group;
    const uint32_t h_abs = c * group + h_local;

    const uint32_t t0 = tg * 16u;
    if (t0 >= a.n_tok) {
        return;
    }
    const uint32_t slot = loopy_ld_act(&a.st->slot0);
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const uint32_t n_valid = min(16u, a.n_tok - t0);

    uint32_t* qf = sm.qf_all + warp * kPfQfWords;
    for (uint32_t i = lane; i < kPfQfWords; i += 32u) {
        qf[i] = 0u;
    }
    __syncwarp();
    if (warp_live) {
        for (uint32_t r = 0; r < n_valid; ++r) {
            const uint32_t t = t0 + r;
            const uint32_t dep = loopy_ld_act(&a.tree->depth[t]);
            const uint64_t q_at = static_cast<uint64_t>(t) * a.y_stride + a.q_off + h_abs * hd + lane * 4u;
            float qv[4];
            for (uint32_t j = 0; j < 4u; ++j) {
                qv[j] = glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, q_at + j);
            }
            pf_head_norm_rope_128(qv, lane, a.q_norm, a.eps, a.freq, pos0 + dep, a.neox);
            for (uint32_t jj = 0; jj < 4u; jj += 2u) {
                const uint32_t e = lane * 4u + jj;
                const uint32_t er = e & 15u;
                const uint32_t slot_q =
                    (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u + (r >> 3) + 2u * (er >> 3);
                qf[slot_q] = pack_h2(qv[jj], qv[jj + 1u]);
            }
        }
    }
    __syncwarp();
    uint4 qr[8];
    #pragma unroll
    for (uint32_t st = 0; st < 8u; ++st) {
        qr[st] = warp_live ? *reinterpret_cast<const uint4*>(qf + (st * 32u + lane) * 4u) : make_uint4(0u, 0u, 0u, 0u);
    }

    uint32_t fa = 1u, fb = 1u;
    uint64_t mask_a = 0ull, mask_b = 0ull;
    if (grp < n_valid) {
        const uint32_t ta = t0 + grp;
        const uint32_t pa = pos0 + loopy_ld_act(&a.tree->depth[ta]);
        fa = (a.window != 0u && pa + 1u > a.window) ? (pa + 1u - a.window) : 0u;
        mask_a = loopy_ld_act(&a.tree->anc_mask[ta]);
    }
    if (grp + 8u < n_valid) {
        const uint32_t tb = t0 + grp + 8u;
        const uint32_t pb = pos0 + loopy_ld_act(&a.tree->depth[tb]);
        fb = (a.window != 0u && pb + 1u > a.window) ? (pb + 1u - a.window) : 0u;
        mask_b = loopy_ld_act(&a.tree->anc_mask[tb]);
    }

    const uint32_t kmin_g = (a.window != 0u && pos0 + 1u > a.window) ? (pos0 + 1u - a.window) : 0u;
    const uint32_t t_first = kmin_g / 16u;
    const uint32_t n_hist_tiles = (pos0 == 0u || pos0 <= kmin_g)
        ? 0u
        : ((pos0 - 1u) / 16u - t_first + 1u);
    const uint32_t s_tile0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx) * n_hist_tiles / a.n_split);
    const uint32_t s_tile1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx + 1u) * n_hist_tiles / a.n_split);
    const uint64_t k_oct = static_cast<uint64_t>(8u) * a.n_kv_heads * hd;

    float o[16][4];
    #pragma unroll
    for (uint32_t oc = 0; oc < 16u; ++oc) {
        o[oc][0] = 0.0f;
        o[oc][1] = 0.0f;
        o[oc][2] = 0.0f;
        o[oc][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    __syncthreads();

    // Phase 1: Committed KV history tiles `[0 .. pos0)` processed in BK=32 (2 x 16-key) double-tiles!
    for (uint32_t tile_base = s_tile0; tile_base < s_tile1; tile_base += 2u) {
        const uint32_t n_sub = (tile_base + 1u < s_tile1) ? 2u : 1u;

        for (uint32_t sub = 0; sub < n_sub; ++sub) {
            const uint32_t tile = tile_base + sub;
            const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, tile);
            #pragma unroll
            for (uint32_t pass = 0; pass < 2u; ++pass) {
                const uint32_t u = tid + pass * 256u;
                const uint32_t ln = u & 31u;
                const uint32_t gk = ln >> 2;
                const uint32_t tk = ln & 3u;

                const uint32_t h_half = (u >> 5) & 1u;
                const uint32_t st = u >> 6;
                const uint32_t key_k = tile * 16u + gk + h_half * 8u;
                if (key_k >= pos0) {
                    sm.kv.sk_u64[sub][u] = 0ull;
                } else if (a.kv_k4 != nullptr) {
                    const uint64_t pk = static_cast<uint64_t>(pt) * 16u + gk + h_half * 8u;
                    const uint64_t krow_idx = pk * a.n_kv_heads + c;
                    const uint32_t f_off = st * 16u + tk * 4u;
                    const uint32_t c16 = loopy_ld_act(
                        reinterpret_cast<const uint16_t*>(a.kv_k4 + krow_idx * 64u + (f_off >> 1)));
                    const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (st >> 2));
                    sm.kv.sk_u64[sub][u] = unpack_nf4x4_k(c16, sc);
                } else if (a.kv_k8 != nullptr) {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt * 16u + gk) * a.n_kv_heads + c) * hd + tk * 4u + h_half * k_oct + st * 16u;
                    sm.kv.sk_u64[sub][u] = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_k8 + off)));
                } else {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt * 16u + gk) * a.n_kv_heads + c) * hd + tk * 4u + h_half * k_oct + st * 16u;
                    sm.kv.sk_u64[sub][u] = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_k + off));
                }

                const uint32_t oc = u >> 5;
                unsigned long long v64 = 0ull;
                if (a.kv_v4 != nullptr) {
                    const uint32_t e = oc * 8u + gk;
                    const uint64_t v_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + (e >> 1)) * 16u + tk * 4u;
                    const uint32_t w32 = loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v4 + v_off));
                    const uint64_t s_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + (oc >> 3)) * 16u + tk * 4u;
                    const unsigned long long s4 =
                        loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_vs + s_off));
                    v64 = unpack_nf4x4_v(w32, (e & 1u) != 0u, s4);
                } else if (a.kv_v8 != nullptr) {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * hd * 16u + gk * 16u + tk * 4u + oc * 128u;
                    v64 = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v8 + off)));
                } else {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * hd * 16u + gk * 16u + tk * 4u + oc * 128u;
                    v64 = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_v + off));
                }
                if (tile * 16u + 16u > pos0) {
                    v64 = glm_mask_vtile_u64(v64, tk, pos0 - tile * 16u);
                }
                sm.kv.sv_u64[sub][u] = v64;
            }
        }
        __syncthreads();

        if (warp_live) {
            float sc[4][4] = {
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
            };
            if (n_sub == 2u) {
                #pragma unroll
                for (uint32_t st = 0; st < 8u; ++st) {
                    const uint4 ah = qr[st];
                    const unsigned long long b0 = sm.kv.sk_u64[0][(st * 2u + 0u) * 32u + lane];
                    const unsigned long long b1 = sm.kv.sk_u64[0][(st * 2u + 1u) * 32u + lane];
                    const unsigned long long b2 = sm.kv.sk_u64[1][(st * 2u + 0u) * 32u + lane];
                    const unsigned long long b3 = sm.kv.sk_u64[1][(st * 2u + 1u) * 32u + lane];
                    mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                    mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
                    mma_f16(sc[2], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b2), static_cast<uint32_t>(b2 >> 32));
                    mma_f16(sc[3], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b3), static_cast<uint32_t>(b3 >> 32));
                }
            } else {
                #pragma unroll
                for (uint32_t st = 0; st < 8u; ++st) {
                    const uint4 ah = qr[st];
                    const unsigned long long b0 = sm.kv.sk_u64[0][(st * 2u + 0u) * 32u + lane];
                    const unsigned long long b1 = sm.kv.sk_u64[0][(st * 2u + 1u) * 32u + lane];
                    mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                    mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
                }
            }

            const uint32_t bk_k0 = tile_base * 16u;
            const bool full_in = (n_valid == 16u) && (bk_k0 >= fa) && (bk_k0 >= fb) && (bk_k0 + n_sub * 16u <= pos0);
            float t0m = -INFINITY;
            float t1m = -INFINITY;
            const uint32_t n_oc = n_sub * 2u;
            for (uint32_t oc = 0; oc < n_oc; ++oc) {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    bool in = full_in;
                    if (!full_in) {
                        const uint32_t key = bk_k0 + oc * 8u + 2u * tig + (i & 1u);
                        in = (i < 2u)
                            ? (grp < n_valid && key >= fa && key < pos0)
                            : ((grp + 8u) < n_valid && key >= fb && key < pos0);
                    }
                    const float v = in ? (sc[oc][i] * kq_scale_log2) : -INFINITY;
                    sc[oc][i] = v;
                    if (i < 2u) {
                        t0m = fmaxf(t0m, v);
                    } else {
                        t1m = fmaxf(t1m, v);
                    }
                }
            }
            t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 1));
            t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 2));
            t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 1));
            t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 2));
            const float n0 = fmaxf(m0, t0m);
            const float n1 = fmaxf(m1, t1m);
            if (n0 != m0 || n1 != m1) {
                const float f0 = (n0 != m0) ? (m0 == -INFINITY ? 0.0f : fast_exp2f(m0 - n0)) : 1.0f;
                const float f1 = (n1 != m1) ? (m1 == -INFINITY ? 0.0f : fast_exp2f(m1 - n1)) : 1.0f;
                #pragma unroll
                for (uint32_t oc = 0; oc < 16u; ++oc) {
                    o[oc][0] *= f0;
                    o[oc][1] *= f0;
                    o[oc][2] *= f1;
                    o[oc][3] *= f1;
                }
                l0 *= f0;
                l1 *= f1;
                m0 = n0;
                m1 = n1;
            }
            for (uint32_t sub = 0; sub < n_sub; ++sub) {
                uint32_t ph[4];
                #pragma unroll
                for (uint32_t k2 = 0; k2 < 2u; ++k2) {
                    const uint32_t sc_idx = sub * 2u + k2;
                    float pr[4];
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const float mx = (i < 2u) ? m0 : m1;
                        pr[i] = (sc[sc_idx][i] == -INFINITY) ? 0.0f : fast_exp2f(sc[sc_idx][i] - mx);
                    }
                    l0 += pr[0] + pr[1];
                    l1 += pr[2] + pr[3];
                    ph[k2 * 2u] = pack_h2(pr[0], pr[1]);
                    ph[k2 * 2u + 1u] = pack_h2(pr[2], pr[3]);
                }
                #pragma unroll
                for (uint32_t oc = 0; oc < 16u; ++oc) {
                    const unsigned long long bv = sm.kv.sv_u64[sub][oc * 32u + lane];
                    mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(bv), static_cast<uint32_t>(bv >> 32));
                }
            }
        }
        __syncthreads();
    }

    // Phase 2: Uncommitted tree nodes `0 ..= tg * 16 + 15` (`node_k` / `node_v`), masked by `anc_mask`.
    // Only the last split executes Phase 2 so tree nodes are accumulated exactly once.
    if (split_idx + 1u == a.n_split) {
        for (uint32_t ntile = 0; ntile <= tg; ++ntile) {
            const uint32_t u_base = ntile * 16u;
            if (tid < 16u) {
                s_udep[tid] = (u_base + tid < a.n_tok) ? loopy_ld_act(&a.tree->depth[u_base + tid]) : 0u;
            }
            #pragma unroll
            for (uint32_t pass = 0; pass < 2u; ++pass) {
                const uint32_t u = tid + pass * 256u;
                const uint32_t ln = u & 31u;
                const uint32_t gk = ln >> 2;
                const uint32_t tk = ln & 3u;

                const uint32_t h_half = (u >> 5) & 1u;
                const uint32_t st = u >> 6;
                const uint32_t unode_k = u_base + gk + h_half * 8u;
                if (unode_k < a.n_tok) {
                    const uint64_t off =
                        (static_cast<uint64_t>(unode_k) * a.n_kv_heads + c) * hd + st * 16u + tk * 4u;
                    sm.kv.sk_u64[0][u] = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.node_k + off));
                } else {
                    sm.kv.sk_u64[0][u] = 0ull;
                }

                const uint32_t oc = u >> 5;
                const uint32_t e = oc * 8u + gk;
                const uint32_t lk0 = 2u * tk;
                const uint32_t lk1 = 2u * tk + 1u;
                const uint32_t lk2 = 8u + 2u * tk;
                const uint32_t lk3 = 8u + 2u * tk + 1u;
                const uint16_t v0 = (u_base + lk0 < a.n_tok)
                    ? __half_as_ushort(loopy_ld_act(a.node_v + ((static_cast<uint64_t>(u_base + lk0) * a.n_kv_heads + c) * hd + e)))
                    : 0u;
                const uint16_t v1 = (u_base + lk1 < a.n_tok)
                    ? __half_as_ushort(loopy_ld_act(a.node_v + ((static_cast<uint64_t>(u_base + lk1) * a.n_kv_heads + c) * hd + e)))
                    : 0u;
                const uint16_t v2 = (u_base + lk2 < a.n_tok)
                    ? __half_as_ushort(loopy_ld_act(a.node_v + ((static_cast<uint64_t>(u_base + lk2) * a.n_kv_heads + c) * hd + e)))
                    : 0u;
                const uint16_t v3 = (u_base + lk3 < a.n_tok)
                    ? __half_as_ushort(loopy_ld_act(a.node_v + ((static_cast<uint64_t>(u_base + lk3) * a.n_kv_heads + c) * hd + e)))
                    : 0u;
                sm.kv.sv_u64[0][u] = static_cast<unsigned long long>(static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16))
                    | (static_cast<unsigned long long>(static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16)) << 32);
            }
            __syncthreads();

            if (warp_live) {
                float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                #pragma unroll
                for (uint32_t st = 0; st < 8u; ++st) {
                    const uint4 ah = qr[st];
                    const unsigned long long b0 = sm.kv.sk_u64[0][(st * 2u + 0u) * 32u + lane];
                    const unsigned long long b1 = sm.kv.sk_u64[0][(st * 2u + 1u) * 32u + lane];
                    mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                    mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
                }

                float t0m = -INFINITY;
                float t1m = -INFINITY;
                #pragma unroll
                for (uint32_t oc = 0; oc < 2u; ++oc) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const uint32_t lk = oc * 8u + 2u * tig + (i & 1u);
                        const uint32_t unode = u_base + lk;
                        const uint32_t upos = pos0 + s_udep[lk];
                        const bool in = (unode < a.n_tok) && ((i < 2u)
                            ? (grp < n_valid && (((mask_a >> unode) & 1ull) != 0ull) && upos >= fa)
                            : ((grp + 8u) < n_valid && (((mask_b >> unode) & 1ull) != 0ull) && upos >= fb));
                        const float v = in ? (sc[oc][i] * kq_scale_log2) : -INFINITY;
                        sc[oc][i] = v;
                        if (i < 2u) {
                            t0m = fmaxf(t0m, v);
                        } else {
                            t1m = fmaxf(t1m, v);
                        }
                    }
                }
                t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 1));
                t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 2));
                t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 1));
                t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 2));
                const float n0 = fmaxf(m0, t0m);
                const float n1 = fmaxf(m1, t1m);
                if (n0 != m0 || n1 != m1) {
                    const float f0 = (n0 != m0) ? (m0 == -INFINITY ? 0.0f : fast_exp2f(m0 - n0)) : 1.0f;
                    const float f1 = (n1 != m1) ? (m1 == -INFINITY ? 0.0f : fast_exp2f(m1 - n1)) : 1.0f;
                    #pragma unroll
                    for (uint32_t oc = 0; oc < 16u; ++oc) {
                        o[oc][0] *= f0;
                        o[oc][1] *= f0;
                        o[oc][2] *= f1;
                        o[oc][3] *= f1;
                    }
                    l0 *= f0;
                    l1 *= f1;
                    m0 = n0;
                    m1 = n1;
                }
                uint32_t ph[4];
                #pragma unroll
                for (uint32_t oc = 0; oc < 2u; ++oc) {
                    float pr[4];
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const float mx = (i < 2u) ? m0 : m1;
                        pr[i] = (sc[oc][i] == -INFINITY) ? 0.0f : fast_exp2f(sc[oc][i] - mx);
                    }
                    l0 += pr[0] + pr[1];
                    l1 += pr[2] + pr[3];
                    ph[oc * 2u] = pack_h2(pr[0], pr[1]);
                    ph[oc * 2u + 1u] = pack_h2(pr[2], pr[3]);
                }
                #pragma unroll
                for (uint32_t oc = 0; oc < 16u; ++oc) {
                    const unsigned long long bv = sm.kv.sv_u64[0][oc * 32u + lane];
                    mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(bv), static_cast<uint32_t>(bv >> 32));
                }
            }
            __syncthreads();
        }
    }

    if (!warp_live) {
        return;
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);

    if (a.n_split > 1u) {
        constexpr uint32_t kTreePartRow = 132u; // 128 dims + max + sum + 2 pad = 528 B (16B aligned for float4!)
        const uint32_t n_hsub = (group + 7u) / 8u;
        float* part_cta = a.part
            + (((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * n_hsub + h_sub_idx) * a.n_split + split_idx)
                * (128u * kTreePartRow);
        if (grp < n_valid) {
            float* prow = part_cta + (warp * 16u + grp) * kTreePartRow;
            #pragma unroll
            for (uint32_t oc = 0; oc < 16u; ++oc) {
                *reinterpret_cast<float2*>(prow + oc * 8u + 2u * tig) = make_float2(o[oc][0], o[oc][1]);
            }
            if (tig == 0u) {
                prow[128] = m0;
                prow[129] = l0;
            }
        }
        if (grp + 8u < n_valid) {
            float* prow = part_cta + (warp * 16u + grp + 8u) * kTreePartRow;
            #pragma unroll
            for (uint32_t oc = 0; oc < 16u; ++oc) {
                *reinterpret_cast<float2*>(prow + oc * 8u + 2u * tig) = make_float2(o[oc][2], o[oc][3]);
            }
            if (tig == 0u) {
                prow[128] = m1;
                prow[129] = l1;
            }
        }
        return;
    }

    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    const bool has_gate = a.gate_off != 0xFFFFFFFFu;

    if (grp < n_valid) {
        const uint32_t ta = t0 + grp;
        const uint64_t out_base = (static_cast<uint64_t>(ta) * a.n_heads + h_abs) * hd;
        const uint64_t g_base = static_cast<uint64_t>(ta) * a.y_stride + a.gate_off + h_abs * hd;
        #pragma unroll
        for (uint32_t oc = 0; oc < 16u; ++oc) {
            const uint32_t d0 = oc * 8u + 2u * tig;
            float r0 = o[oc][0] * inv_l0;
            float r1 = o[oc][1] * inv_l0;
            if (has_gate) {
                r0 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_base + d0));
                r1 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_base + d0 + 1u));
            }
            *reinterpret_cast<float2*>(a.out + out_base + d0) = make_float2(r0, r1);
        }
    }
    if (grp + 8u < n_valid) {
        const uint32_t tb = t0 + grp + 8u;
        const uint64_t out_base = (static_cast<uint64_t>(tb) * a.n_heads + h_abs) * hd;
        const uint64_t g_base = static_cast<uint64_t>(tb) * a.y_stride + a.gate_off + h_abs * hd;
        #pragma unroll
        for (uint32_t oc = 0; oc < 16u; ++oc) {
            const uint32_t d0 = oc * 8u + 2u * tig;
            float r0 = o[oc][2] * inv_l1;
            float r1 = o[oc][3] * inv_l1;
            if (has_gate) {
                r0 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_base + d0));
                r1 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_base + d0 + 1u));
            }
            *reinterpret_cast<float2*>(a.out + out_base + d0) = make_float2(r0, r1);
        }
    }
}

__global__ void __launch_bounds__(256) glm_tree_flash_merge_kernel(GlmFastTreeAttnArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t h_sub_idx = blockIdx.z;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    constexpr uint32_t hd = 128u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t h_local = h_sub_idx * 8u + warp;
    if (h_local >= group || t >= a.n_tok) {
        return;
    }
    const uint32_t tg = t >> 4;
    const uint32_t r = t & 15u;
    const uint32_t h_abs = c * group + h_local;
    constexpr uint32_t kTreePartRow = 132u;
    const uint32_t n_hsub = (group + 7u) / 8u;
    const float* part_base = a.part
        + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * n_hsub + h_sub_idx) * a.n_split * (128u * kTreePartRow);
    const uint32_t d0 = lane * 4u;
    const bool has_gate = a.gate_off != 0xFFFFFFFFu;

    const uint32_t row_off = (warp * 16u + r) * kTreePartRow;
    float gm = -INFINITY;
    for (uint32_t s = 0; s < a.n_split; ++s) {
        gm = fmaxf(gm, loopy_ld_act(part_base + s * (128u * kTreePartRow) + row_off + 128u));
    }
    float lsum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < a.n_split; ++s) {
        const float* ps = part_base + s * (128u * kTreePartRow) + row_off;
        const float mw = loopy_ld_act(ps + 128u);
        const float f = (mw == -INFINITY) ? 0.0f : (mw == gm ? 1.0f : fast_exp2f(mw - gm));
        lsum += loopy_ld_act(ps + 129u) * f;
        const float4 xv = loopy_ld_act(reinterpret_cast<const float4*>(ps + d0));
        acc.x += xv.x * f;
        acc.y += xv.y * f;
        acc.z += xv.z * f;
        acc.w += xv.w * f;
    }
    const float inv_l = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
    acc.x *= inv_l;
    acc.y *= inv_l;
    acc.z *= inv_l;
    acc.w *= inv_l;
    if (has_gate) {
        const uint64_t g_at = static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h_abs * hd + d0;
        acc.x *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 0u));
        acc.y *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 1u));
        acc.z *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 2u));
        acc.w *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 3u));
    }
    const uint64_t out_at = (static_cast<uint64_t>(t) * a.n_heads + h_abs) * hd + d0;
    *reinterpret_cast<float4*>(a.out + out_at) = acc;
}

// ---------------------------------------------------------------------------------------------
// Direction 4B: FMA-enabled Tiled INT8 Tensor-Core GEMM (compiled without --fmad=false)
// ---------------------------------------------------------------------------------------------

#define GLM_FAST_SLAB(noct) ((noct) * 2080u)

template <int NOCT>
__global__ void __launch_bounds__(512, 1) glm_fast_gemm_tiled_kernel(GlmFastGemmArgs a) {
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = GLM_FAST_SLAB(NOCT);
    constexpr uint32_t kSums = NOCT * 2048u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * NOCT);
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t rt = rb * 16u + warp;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = rt < a.n_rt && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTile;

    uint4 wn[4];
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wn[i] = __ldg(wp + i);
        }
        gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    }
    LOOPY_PDL_ENTRY();
    if (g0 >= g1) {
        return;
    }

    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4;
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* src0 = a.codes + static_cast<uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
    const uint64_t src_step = static_cast<uint64_t>(a.code_stride) * 32u;
    const bool sum_live = threadIdx.x < 8u * NOCT && tok0 + threadIdx.x < a.n_tok;
    for (uint32_t b = 0; b < 2u; ++b) {
        for (uint32_t j = 0; j < NOCT / 4u; ++j) {
            if (tok0 + tl0 + j * 32u >= a.n_tok) {
                *reinterpret_cast<uint4*>(gsm + b * kSlab + dst0 + j * 8192u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (threadIdx.x < 8u * NOCT && !sum_live) {
            *reinterpret_cast<int32_t*>(gsm + b * kSlab + kSums + threadIdx.x * 4u) = 0;
        }
    }
    const auto fetch = [&](uint32_t g, uint32_t b) {
        for (uint32_t j = 0; j < NOCT / 4u; ++j) {
            if (tok0 + tl0 + j * 32u < a.n_tok) {
                cp_async16(gsm + b * kSlab + dst0 + j * 8192u, src0 + j * src_step + g * 256u);
            }
        }
        if (sum_live) {
            cp_async4(
                gsm + b * kSlab + kSums + threadIdx.x * 4u,
                a.gsum + static_cast<uint64_t>(tok0 + threadIdx.x) * a.gsum_stride + g);
        }
    };
    fetch(g0, 0u);
    cp_async_wait_all();
    __syncthreads();

    float acc[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    for (uint32_t g = g0; g < g1; ++g) {
        const uint32_t b = (g - g0) & 1u;
        uint32_t av[8][4];
        const float4 gt = gn;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint4 wv = wn[s >> 1];
            const uint32_t lo = (s & 1u) ? wv.z : wv.x;
            const uint32_t hi = (s & 1u) ? wv.w : wv.y;
            av[s][0] = spread4(lo);
            av[s][1] = spread4(lo >> 16);
            av[s][2] = spread4(hi);
            av[s][3] = spread4(hi >> 16);
        }
        const bool more = g + 1u < g1;
        if (more) {
            fetch(g + 1u, b ^ 1u);
        }
        if (live) {
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            const int32_t* sums = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
            #pragma unroll
            for (uint32_t o = 0; o < NOCT; o += 2u) {
                const int32_t sa0 = sums[o * 8u + 2u * tig];
                const int32_t sb0 = sums[o * 8u + 2u * tig + 1u];
                const int32_t sa1 = sums[o * 8u + 8u + 2u * tig];
                const int32_t sb1 = sums[o * 8u + 8u + 2u * tig + 1u];
                int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint4 x0 = cb[(o * 4u + i) * 32u + lane];
                    const uint4 x1 = cb[(o * 4u + 4u + i) * 32u + lane];
                    mma_s8(c0, av[2u * i], x0.x, x0.y);
                    mma_s8(c1, av[2u * i], x1.x, x1.y);
                    mma_s8(c0, av[2u * i + 1u], x0.z, x0.w);
                    mma_s8(c1, av[2u * i + 1u], x1.z, x1.w);
                }
                acc[o][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, static_cast<float>(sa0), acc[o][0]));
                acc[o][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, static_cast<float>(sb0), acc[o][1]));
                acc[o][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, static_cast<float>(sa0), acc[o][2]));
                acc[o][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, static_cast<float>(sb0), acc[o][3]));
                acc[o + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, static_cast<float>(sa1), acc[o + 1u][0]));
                acc[o + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, static_cast<float>(sb1), acc[o + 1u][1]));
                acc[o + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, static_cast<float>(sa1), acc[o + 1u][2]));
                acc[o + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, static_cast<float>(sb1), acc[o + 1u][3]));
            }
            if (more) {
                tp += kTile;
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wn[i] = __ldg(wp + i);
                }
                gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
            }
        }
        if (more) {
            cp_async_wait_all();
            __syncthreads();
        }
    }
    if (!live) {
        return;
    }
    float* out = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (uint32_t o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * loopy_ld_act(a.scale + tok);
            }
        }
    }
}

// 8-warp (256-thread) exact medium-M (`M = 17..64`, `NOCT in {4, 6, 8}`) G256 INT8 Tensor-Core GEMM:
// doubles CTA count (`208..624` CTAs saturating all 170 SMs), avoids 64-token padding at `M = 32` & `48`,
// fits in `16.6-25 KB` static shared memory for multi-CTA SM occupancy, and is 100% bit-identical!
template <int NOCT>
__global__ void __launch_bounds__(256, 2) glm_fast_gemm_tiled_med_kernel(GlmFastGemmArgs a) {
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = GLM_FAST_SLAB(NOCT);
    constexpr uint32_t kSums = NOCT * 2048u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * NOCT);
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t rt = rb * 8u + warp;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = rt < a.n_rt && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTile;

    uint4 wn[4];
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wn[i] = __ldg(wp + i);
        }
        gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    }
    LOOPY_PDL_ENTRY();
    if (g0 >= g1) {
        return;
    }

    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4; // 0..15 (16 tokens = 2 octets per j iteration)
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* src0 = a.codes + static_cast<uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
    const uint64_t src_step = static_cast<uint64_t>(a.code_stride) * 16u;
    const bool sum_live = threadIdx.x < 8u * NOCT && tok0 + threadIdx.x < a.n_tok;
    for (uint32_t b = 0; b < 2u; ++b) {
        for (uint32_t j = 0; j < NOCT / 2u; ++j) {
            if (tok0 + tl0 + j * 16u >= a.n_tok) {
                *reinterpret_cast<uint4*>(gsm + b * kSlab + dst0 + j * 4096u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (threadIdx.x < 8u * NOCT && !sum_live) {
            *reinterpret_cast<int32_t*>(gsm + b * kSlab + kSums + threadIdx.x * 4u) = 0;
        }
    }
    const auto fetch = [&](uint32_t g, uint32_t b) {
        for (uint32_t j = 0; j < NOCT / 2u; ++j) {
            if (tok0 + tl0 + j * 16u < a.n_tok) {
                cp_async16(gsm + b * kSlab + dst0 + j * 4096u, src0 + j * src_step + g * 256u);
            }
        }
        if (sum_live) {
            cp_async4(
                gsm + b * kSlab + kSums + threadIdx.x * 4u,
                a.gsum + static_cast<uint64_t>(tok0 + threadIdx.x) * a.gsum_stride + g);
        }
    };
    fetch(g0, 0u);
    cp_async_wait_all();
    __syncthreads();

    float acc[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    for (uint32_t g = g0; g < g1; ++g) {
        const uint32_t b = (g - g0) & 1u;
        uint32_t av[8][4];
        const float4 gt = gn;
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint4 wv = wn[s >> 1];
            const uint32_t lo = (s & 1u) ? wv.z : wv.x;
            const uint32_t hi = (s & 1u) ? wv.w : wv.y;
            av[s][0] = spread4(lo);
            av[s][1] = spread4(lo >> 16);
            av[s][2] = spread4(hi);
            av[s][3] = spread4(hi >> 16);
        }
        const bool more = g + 1u < g1;
        if (more) {
            fetch(g + 1u, b ^ 1u);
        }
        if (live) {
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            const int32_t* sums = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
            #pragma unroll
            for (uint32_t o = 0; o < NOCT; o += 2u) {
                const int32_t sa0 = sums[o * 8u + 2u * tig];
                const int32_t sb0 = sums[o * 8u + 2u * tig + 1u];
                const int32_t sa1 = sums[o * 8u + 8u + 2u * tig];
                const int32_t sb1 = sums[o * 8u + 8u + 2u * tig + 1u];
                int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint4 x0 = cb[(o * 4u + i) * 32u + lane];
                    const uint4 x1 = cb[(o * 4u + 4u + i) * 32u + lane];
                    mma_s8(c0, av[2u * i], x0.x, x0.y);
                    mma_s8(c1, av[2u * i], x1.x, x1.y);
                    mma_s8(c0, av[2u * i + 1u], x0.z, x0.w);
                    mma_s8(c1, av[2u * i + 1u], x1.z, x1.w);
                }
                acc[o][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, static_cast<float>(sa0), acc[o][0]));
                acc[o][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, static_cast<float>(sb0), acc[o][1]));
                acc[o][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, static_cast<float>(sa0), acc[o][2]));
                acc[o][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, static_cast<float>(sb0), acc[o][3]));
                acc[o + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, static_cast<float>(sa1), acc[o + 1u][0]));
                acc[o + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, static_cast<float>(sb1), acc[o + 1u][1]));
                acc[o + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, static_cast<float>(sa1), acc[o + 1u][2]));
                acc[o + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, static_cast<float>(sb1), acc[o + 1u][3]));
            }
            if (more) {
                tp += kTile;
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wn[i] = __ldg(wp + i);
                }
                gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
            }
        }
        if (more) {
            cp_async_wait_all();
            __syncthreads();
        }
    }
    if (!live) {
        return;
    }
    float* out = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (uint32_t o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * loopy_ld_act(a.scale + tok);
            }
        }
    }
}

// 64-column sub-block tiled INT8 Tensor-Core GEMM for mixed-precision dynamic GGUFs (BITS in {2, 3, 4}).
// Slab: `codes` [NOCT * 2048 B] + `gsum64` [NOCT * 8 * 4 * 4 = NOCT * 128 B] = NOCT * 2176 B.
#define GLM_FAST_G64_SLAB(noct) ((noct) * 2176u)

template <int NOCT, int BITS>
__global__ void __launch_bounds__(512, 1) glm_fast_g64_tiled_kernel(GlmFastGemmArgs a) {
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = GLM_FAST_G64_SLAB(NOCT);
    constexpr uint32_t kSums = NOCT * 2048u;
    constexpr uint32_t kCodeBytes = BITS == 4 ? 2048u : (BITS == 3 ? 1536u : 1024u);
    constexpr uint32_t kTileB = kCodeBytes + 256u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * NOCT);
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t rt = rb * 16u + warp;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = rt < a.n_rt && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTileB;

    uint4 wn[4];
    uint4 wh1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 gm01 = make_uint4(0u, 0u, 0u, 0u);
    uint4 gm23 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    const auto load_w = [&](const uint8_t* p) {
        if constexpr (BITS == 4) {
            const uint4* wp = reinterpret_cast<const uint4*>(p + lane * 64u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) wn[i] = __ldg(wp + i);
        } else {
            const uint4* wp = reinterpret_cast<const uint4*>(p + lane * 32u);
            wn[0] = __ldg(wp);
            wn[1] = __ldg(wp + 1);
            if constexpr (BITS == 3) {
                wh1 = __ldg(reinterpret_cast<const uint4*>(p + 1024u + lane * 16u));
            }
        }
        const uint4* mp = reinterpret_cast<const uint4*>(p + kCodeBytes + grp * 32u);
        gm01 = __ldg(mp);
        gm23 = __ldg(mp + 1);
    };
    if (live) {
        load_w(tp);
    }
    LOOPY_PDL_ENTRY();
    if (g0 >= g1) {
        return;
    }

    const uint32_t ch = tid & 15u;
    const uint32_t tl0 = tid >> 4;
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* src0 = a.codes + static_cast<uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
    const uint64_t src_step = static_cast<uint64_t>(a.code_stride) * 32u;
    const bool sum_live = tid < 8u * NOCT && tok0 + tid < a.n_tok;
    for (uint32_t b = 0; b < 2u; ++b) {
        for (uint32_t j = 0; j < NOCT / 4u; ++j) {
            if (tok0 + tl0 + j * 32u >= a.n_tok) {
                *reinterpret_cast<uint4*>(gsm + b * kSlab + dst0 + j * 8192u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 8u * NOCT && !sum_live) {
            *reinterpret_cast<uint4*>(gsm + b * kSlab + kSums + tid * 16u) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const auto fetch = [&](uint32_t g, uint32_t b) {
        for (uint32_t j = 0; j < NOCT / 4u; ++j) {
            if (tok0 + tl0 + j * 32u < a.n_tok) {
                cp_async16(gsm + b * kSlab + dst0 + j * 8192u, src0 + j * src_step + g * 256u);
            }
        }
        if (sum_live) {
            cp_async16(
                gsm + b * kSlab + kSums + tid * 16u,
                a.gsum64 + (static_cast<uint64_t>(tok0 + tid) * a.gsum_stride + g) * 4u);
        }
    };
    fetch(g0, 0u);
    cp_async_wait_all();
    __syncthreads();

    float acc[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[o][i] = 0.0f;
    }

    for (uint32_t g = g0; g < g1; ++g) {
        const uint32_t b = (g - g0) & 1u;
        uint32_t av[8][4];
        const uint32_t m_raw[4][2] = {
            {gm01.x, gm01.y}, {gm01.z, gm01.w}, {gm23.x, gm23.y}, {gm23.z, gm23.w}
        };
        if constexpr (BITS == 4) {
            #pragma unroll
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint4 wv = wn[s >> 1];
                const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                av[s][0] = spread4(lo);
                av[s][1] = spread4(lo >> 16);
                av[s][2] = spread4(hi);
                av[s][3] = spread4(hi >> 16);
            }
        } else {
            const uint32_t w2_arr[8] = {
                wn[0].x, wn[0].y, wn[0].z, wn[0].w, wn[1].x, wn[1].y, wn[1].z, wn[1].w
            };
            const uint32_t h1_arr[4] = {wh1.x, wh1.y, wh1.z, wh1.w};
            #pragma unroll
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint32_t w2 = w2_arr[s];
                uint32_t lo = expand2_to_4(w2);
                uint32_t hi = expand2_to_4(w2 >> 16);
                if constexpr (BITS == 3) {
                    const uint32_t h16 = (h1_arr[s >> 1] >> ((s & 1u) * 16u)) & 0xFFFFu;
                    lo |= expand1_to_bit2(h16);
                    hi |= expand1_to_bit2(h16 >> 8);
                }
                av[s][0] = spread4(lo);
                av[s][1] = spread4(lo >> 16);
                av[s][2] = spread4(hi);
                av[s][3] = spread4(hi >> 16);
            }
        }
        const bool more = g + 1u < g1;
        if (more) {
            fetch(g + 1u, b ^ 1u);
        }
        if (live) {
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            const int32_t* sums64 = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
            #pragma unroll
            for (uint32_t sub = 0; sub < 4u; ++sub) {
                const float2 sc_r0 = unpack_h2_f2(m_raw[sub][0]);
                const float2 sc_r8 = unpack_h2_f2(m_raw[sub][1]);
                #pragma unroll
                for (uint32_t o = 0; o < NOCT; o += 2u) {
                    const int32_t sa0 = sums64[(o * 8u + 2u * tig) * 4u + sub];
                    const int32_t sb0 = sums64[(o * 8u + 2u * tig + 1u) * 4u + sub];
                    const int32_t sa1 = sums64[(o * 8u + 8u + 2u * tig) * 4u + sub];
                    const int32_t sb1 = sums64[(o * 8u + 8u + 2u * tig + 1u) * 4u + sub];
                    int32_t c0[4] = {0, 0, 0, 0};
                    int32_t c1[4] = {0, 0, 0, 0};
                    const uint4 x0 = cb[(o * 4u + sub) * 32u + lane];
                    const uint4 x1 = cb[(o * 4u + 4u + sub) * 32u + lane];
                    mma_s8(c0, av[2u * sub], x0.x, x0.y);
                    mma_s8(c1, av[2u * sub], x1.x, x1.y);
                    mma_s8(c0, av[2u * sub + 1u], x0.z, x0.w);
                    mma_s8(c1, av[2u * sub + 1u], x1.z, x1.w);
                    acc[o][0] += sc_r0.x * static_cast<float>(c0[0]) + sc_r0.y * static_cast<float>(sa0);
                    acc[o][1] += sc_r0.x * static_cast<float>(c0[1]) + sc_r0.y * static_cast<float>(sb0);
                    acc[o][2] += sc_r8.x * static_cast<float>(c0[2]) + sc_r8.y * static_cast<float>(sa0);
                    acc[o][3] += sc_r8.x * static_cast<float>(c0[3]) + sc_r8.y * static_cast<float>(sb0);
                    acc[o + 1u][0] += sc_r0.x * static_cast<float>(c1[0]) + sc_r0.y * static_cast<float>(sa1);
                    acc[o + 1u][1] += sc_r0.x * static_cast<float>(c1[1]) + sc_r0.y * static_cast<float>(sb1);
                    acc[o + 1u][2] += sc_r8.x * static_cast<float>(c1[2]) + sc_r8.y * static_cast<float>(sa1);
                    acc[o + 1u][3] += sc_r8.x * static_cast<float>(c1[3]) + sc_r8.y * static_cast<float>(sb1);
                }
            }
            if (more) {
                tp += kTileB;
                load_w(tp);
            }
        }
        if (more) {
            cp_async_wait_all();
            __syncthreads();
        }
    }
    if (!live) {
        return;
    }
    float* out = a.out + seg * a.out_seg_stride;
    constexpr float kInv64 = 1.0f / 64.0f;
    #pragma unroll
    for (uint32_t o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] =
                    acc[o][i] * (loopy_ld_act(a.scale + tok) * kInv64);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Direction 1: Blackwell sm_120a Native Hardware NVFP4 (mxf4nvf4) Quantizer & Tensor-Core GEMM
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t fp4_e2m1_code(float v) {
    const float a = fabsf(v);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return (c != 0u && v < 0.0f) ? (c | 8u) : c;
}

__device__ __forceinline__ uint32_t fp4_e2m1x2_code(float v0, float v1) {
#if GLM_HAS_SM120_FP4
    unsigned short r;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; mov.b16 %0, {p, 0}; }"
        : "=h"(r)
        : "f"(v0), "f"(v1));
    uint32_t out = static_cast<uint32_t>(r) & 0xFFu;
    out &= 0x77u | (((out & 0x77u) + 0x77u) & 0x88u);
    return out;
#else
    return fp4_e2m1_code(v0) | (fp4_e2m1_code(v1) << 4);
#endif
}

__device__ __forceinline__ float fp4_e2m1_val(uint32_t c) {
    const uint32_t m = c & 7u;
    const float mag = m < 4u ? 0.5f * static_cast<float>(m)
                             : static_cast<float>(2u << ((m - 4u) >> 1)) * ((m & 1u) != 0u ? 1.5f : 1.0f);
    return (c & 8u) != 0u ? -mag : mag;
}

__device__ __forceinline__ uint32_t fp4_ue4m3_up(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) {
        return static_cast<uint32_t>(ceilf(s * 512.0f));
    }
    const uint32_t b = __float_as_uint(s);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127;
    uint32_t m = ((b & 0x7FFFFFu) + 0xFFFFFu) >> 20;
    if (m == 8u) {
        m = 0u;
        ++e;
    }
    const uint32_t c = (static_cast<uint32_t>(e + 7) << 3) | m;
    return c > 0x7Eu ? 0x7Eu : c;
}

__device__ __forceinline__ float fp4_ue4m3_val(uint32_t c) {
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 0u) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void mma_mxf4nvf4(
    float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
#if GLM_HAS_SM120_FP4
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)c; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

// Maps 8 G256 unsigned 4-bit codes `q in 0..15` (representing `u = q - 8 in [-8, +7]`) into the
// primary E2M1 nibbles `e1` such that `2.0 * (e1 + e2) == q - 8` for all 16 values!
__device__ __forceinline__ uint32_t g256_to_e2m1_hi8(uint32_t x) {
    // Low nibbles (bits 0..3 of each byte)
    const uint32_t lo = x & 0x0F0F0F0Fu;
    const uint32_t lo_m = lo & 0x07070707u;
    const uint32_t lo_neg = __byte_perm(0x0C0D0D0Eu, 0x090A0B0Cu,
        (lo_m & 7u) | (((lo_m >> 8) & 7u) << 4) | (((lo_m >> 16) & 7u) << 8) | (((lo_m >> 24) & 7u) << 12));
    const uint32_t lo_pos = __byte_perm(0x03020100u, 0x05050404u,
        (lo_m & 7u) | (((lo_m >> 8) & 7u) << 4) | (((lo_m >> 16) & 7u) << 8) | (((lo_m >> 24) & 7u) << 12));
    const uint32_t lo_sel = 0x3210u | ((((lo >> 3) & 1u)
        | (((lo >> 11) & 1u) << 4) | (((lo >> 19) & 1u) << 8) | (((lo >> 27) & 1u) << 12)) << 2);
    const uint32_t e_lo = __byte_perm(lo_neg, lo_pos, lo_sel);

    // High nibbles (bits 4..7 of each byte)
    const uint32_t hi = (x >> 4) & 0x0F0F0F0Fu;
    const uint32_t hi_m = hi & 0x07070707u;
    const uint32_t hi_neg = __byte_perm(0x0C0D0D0Eu, 0x090A0B0Cu,
        (hi_m & 7u) | (((hi_m >> 8) & 7u) << 4) | (((hi_m >> 16) & 7u) << 8) | (((hi_m >> 24) & 7u) << 12));
    const uint32_t hi_pos = __byte_perm(0x03020100u, 0x05050404u,
        (hi_m & 7u) | (((hi_m >> 8) & 7u) << 4) | (((hi_m >> 16) & 7u) << 8) | (((hi_m >> 24) & 7u) << 12));
    const uint32_t hi_sel = 0x3210u | ((((hi >> 3) & 1u)
        | (((hi >> 11) & 1u) << 4) | (((hi >> 19) & 1u) << 8) | (((hi >> 27) & 1u) << 12)) << 2);
    const uint32_t e_hi = __byte_perm(hi_neg, hi_pos, hi_sel);

    return (e_lo & 0x0F0F0F0Fu) | ((e_hi & 0x0F0F0F0Fu) << 4);
}

// Exact residual E2M1 nibbles `e2` (`q in {1,3} -> -0.5 (0x9)`, `q in {13,15} -> +0.5 (0x1)`, else `0`)
// across all 8 nibbles in 3 bitwise ops.
__device__ __forceinline__ uint32_t g256_to_e2m1_lo8(uint32_t x) {
    const uint32_t mask = (~((x >> 3) ^ (x >> 2))) & x & 0x11111111u;
    return mask | ((mask << 3) & (~x & 0x88888888u));
}

// Permutes one 32-column G256 step (`lo_s`, `hi_s` held by `lane = 4*grp + tig`) into canonical
// 8-column `m16n8k64` fragments (`row_g` and `row_g8` holding `cols 8*tig .. 8*tig + 7`).
__device__ __forceinline__ void g256_step32_to_k64_half(
    uint32_t lo_s, uint32_t hi_s, uint32_t grp, uint32_t tig, uint32_t& row_g, uint32_t& row_g8
) {
    const uint32_t base_l = 4u * grp + (tig & 1u) * 2u;
    const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, lo_s, base_l);
    const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, lo_s, base_l + 1u);
    const uint32_t q0 = __shfl_sync(0xFFFFFFFFu, hi_s, base_l);
    const uint32_t q1 = __shfl_sync(0xFFFFFFFFu, hi_s, base_l + 1u);
    if (tig < 2u) {
        row_g = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
        row_g8 = (p0 >> 16) | (p1 & 0xFFFF0000u);
    } else {
        row_g = (q0 & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
        row_g8 = (q0 >> 16) | (q1 & 0xFFFF0000u);
    }
}

// One CTA (`256` threads = `8` warps) per token `t`: quantizes `h_in[t, 0..k)` into 1-term or 2-term
// block-scaled NVFP4 (`E2M1` + `UE4M3` per 16 elements) directly in `m16n8k64` B-operand order.
__global__ void __launch_bounds__(256) glm_nvfp4_quant_kernel(GlmNvfp4QuantArgs a) {
    __shared__ float red[8];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* h = a.h_in + static_cast<uint64_t>(t) * a.k;

    float amax = 0.0f;
    for (uint32_t e = tid; e < a.k; e += 256u) {
        amax = fmaxf(amax, fabsf(loopy_ld_act(h + e)));
    }
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    if (lane == 0u) {
        red[warp] = amax;
    }
    __syncthreads();
    float row_max = red[0];
    for (uint32_t w = 1; w < 8u; ++w) {
        row_max = fmaxf(row_max, red[w]);
    }
    const float G = row_max > 0.0f ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float g6 = G * 6.0f;
    const float inv_G = G > 0.0f ? (1.0f / G) : 0.0f;
    if (tid == 0u) {
        a.gscale[t] = G;
    }

    // One warp (`32` lanes) processes one 256-column group `g` at a time (`8` elements per lane,
    // `2` consecutive lanes = `16` elements = 1 UE4M3 block; `8` consecutive lanes = `64` elements = 1 step64 `m`).
    const uint32_t m = lane >> 3;           // 0..3 (64-col step within 256-col group)
    const uint32_t sub_in_m = (lane >> 1) & 3u; // 0..3 (16-col sub-block within step64)
    const uint32_t half_sub = lane & 1u;    // 0 = cols 0..7 (`tig = 2*sub_in_m` or `b0`/`b1`), 1 = cols 8..15

    for (uint32_t g = warp; g < a.n_groups; g += 8u) {
        const uint32_t base = g * 256u + lane * 8u;
        float v[8];
        float gsum_f = 0.0f;
        float bmax = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const float x = loopy_ld_act(h + base + j);
            v[j] = x;
            gsum_f += x;
            bmax = fmaxf(bmax, fabsf(x));
        }
        gsum_f = glm_warp_sum(gsum_f);
        if (lane == 0u) {
            a.usum[static_cast<uint64_t>(t) * a.group_stride + g] = gsum_f * inv_G;
        }

        // 16-element sub-block max across adjacent pair of lanes `(lane ^ 1)`.
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        const uint32_t sc1 = G > 0.0f ? fp4_ue4m3_up(bmax / g6) : 0u;
        const float S1 = fp4_ue4m3_val(sc1) * G;
        const float inv_S1 = S1 > 0.0f ? (1.0f / S1) : 0.0f;

        uint32_t pack1 = 0u;
        float r[8];
        float rmax = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; j += 2u) {
            const uint32_t b8 = S1 > 0.0f ? fp4_e2m1x2_code(v[j] * inv_S1, v[j + 1u] * inv_S1) : 0u;
            pack1 |= b8 << (4u * j);
            if (a.two_term != 0u) {
                r[j] = v[j] - fp4_e2m1_val(b8 & 0xFu) * S1;
                r[j + 1u] = v[j + 1u] - fp4_e2m1_val((b8 >> 4) & 0xFu) * S1;
                rmax = fmaxf(rmax, fmaxf(fabsf(r[j]), fabsf(r[j + 1u])));
            }
        }

        uint32_t pack2 = 0u;
        uint32_t sc2 = 0u;
        if (a.two_term != 0u) {
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            sc2 = G > 0.0f ? fp4_ue4m3_up(rmax / g6) : 0u;
            const float S2 = fp4_ue4m3_val(sc2) * G;
            const float inv_S2 = S2 > 0.0f ? (1.0f / S2) : 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; j += 2u) {
                const uint32_t b8 = S2 > 0.0f ? fp4_e2m1x2_code(r[j] * inv_S2, r[j + 1u] * inv_S2) : 0u;
                pack2 |= b8 << (4u * j);
            }
        }

        // Within step64 `m`, the 8 lanes `(8*m + k)` (`k = 0..7`) hold 8-element chunks `cols 8*k .. 8*k+7`:
        //   k = 0..3 -> `b0` of `tig = 0..3`; k = 4..7 -> `b1` of `tig = 0..3`!
        const uint32_t k_in_m = lane & 7u;
        const uint32_t mate_p1 = __shfl_xor_sync(0xFFFFFFFFu, pack1, 4);
        const uint32_t mate_p2 = a.two_term != 0u ? __shfl_xor_sync(0xFFFFFFFFu, pack2, 4) : 0u;
        const uint64_t q_base = (static_cast<uint64_t>(t) * a.group_stride + g) * 16u + m * 4u;
        if (k_in_m < 4u) {
            a.q1[q_base + k_in_m] = make_uint2(pack1, mate_p1);
            if (a.two_term != 0u) {
                a.q2[q_base + k_in_m] = make_uint2(pack2, mate_p2);
            }
        }

        // Pack the 4 UE4M3 scales of `sub_in_m = 0..3` (`k_in_m = 0, 2, 4, 6`) into one uint32_t.
        const uint32_t s1_0 = __shfl_sync(0xFFFFFFFFu, sc1, m * 8u + 0u);
        const uint32_t s1_1 = __shfl_sync(0xFFFFFFFFu, sc1, m * 8u + 2u);
        const uint32_t s1_2 = __shfl_sync(0xFFFFFFFFu, sc1, m * 8u + 4u);
        const uint32_t s1_3 = __shfl_sync(0xFFFFFFFFu, sc1, m * 8u + 6u);
        if (k_in_m == 0u) {
            const uint64_t sf_idx = (static_cast<uint64_t>(t) * a.group_stride + g) * 4u + m;
            a.sf1[sf_idx] = s1_0 | (s1_1 << 8) | (s1_2 << 16) | (s1_3 << 24);
            if (a.two_term != 0u) {
                const uint32_t s2_0 = __shfl_sync(0xFFFFFFFFu, sc2, m * 8u + 0u);
                const uint32_t s2_1 = __shfl_sync(0xFFFFFFFFu, sc2, m * 8u + 2u);
                const uint32_t s2_2 = __shfl_sync(0xFFFFFFFFu, sc2, m * 8u + 4u);
                const uint32_t s2_3 = __shfl_sync(0xFFFFFFFFu, sc2, m * 8u + 6u);
                a.sf2[sf_idx] = s2_0 | (s2_1 << 8) | (s2_2 << 16) | (s2_3 << 24);
            }
        }
        (void)sub_in_m;
        (void)half_sub;
    }
}

// 1024-thread (32-warp) high-throughput NVFP4 quantizer (`0` loop iterations for `k <= 8192`, `3` for `k = 19968`).
__device__ __forceinline__ float fast_block_sum_1024(float v, float* red) {
    v = glm_warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red[0];
    #pragma unroll
    for (uint32_t w = 1; w < 32u; ++w) {
        s += red[w];
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ float fast_block_max_1024(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red[0];
    #pragma unroll
    for (uint32_t w = 1; w < 32u; ++w) {
        s = fmaxf(s, red[w]);
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ void fast_ld8_act(const float* p, float o[8]) {
    const float4 a = loopy_ld_act(reinterpret_cast<const float4*>(p));
    const float4 b = loopy_ld_act(reinterpret_cast<const float4*>(p) + 1);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

__device__ __forceinline__ void fast_ld8_w(const float* p, float o[8]) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p) + 1);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

__device__ __forceinline__ void fast_st8(float* p, const float v[8]) {
    reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ void fast_ld8_parts(
    const float* base, uint64_t seg_stride, uint32_t n_seg, uint64_t idx, float o[8]
) {
    fast_ld8_act(base + idx, o);
    for (uint32_t s = 1; s < n_seg; ++s) {
        float p[8];
        fast_ld8_act(base + s * seg_stride + idx, p);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            o[j] += p[j];
        }
    }
}

__device__ __forceinline__ float fast_conv_raw(const GlmFastVecNvfp4Args& a, uint32_t t, uint32_t e) {
    const uint32_t proj = 2u * a.conv_kernel * a.conv_groups;
    const uint32_t t_local = a.conv_block != 0u ? (t % a.conv_block) : t;
    float s = 0.0f;
    for (uint32_t tap = 0; tap < a.conv_kernel && tap <= t_local; ++tap) {
        const uint32_t slot = a.conv_side * a.conv_kernel + tap;
        const float w = loopy_ld_act(a.conv_dyn + static_cast<uint64_t>(t) * proj + slot * a.conv_groups + e / a.conv_gs)
            + __ldg(a.conv_base + static_cast<uint64_t>(slot) * a.k + e);
        const float x = glm_ld_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t - tap) * a.raw_stride + e);
        s += w * x;
    }
    return s;
}

__device__ __forceinline__ void fast_quant_group_nvfp4(
    const float v[8], uint32_t t, uint32_t g, uint32_t lane, float G, float g6, float inv_G,
    uint32_t group_stride, uint32_t two_term,
    uint2* q1, uint2* q2, uint32_t* sf1, uint32_t* sf2, float* usum
) {
    float gsum_f = 0.0f;
    float bmax = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        gsum_f += v[j];
        bmax = fmaxf(bmax, fabsf(v[j]));
    }
    gsum_f = glm_warp_sum(gsum_f);
    if (lane == 0u && usum != nullptr) {
        usum[static_cast<uint64_t>(t) * group_stride + g] = gsum_f * inv_G;
    }

    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    const uint32_t sc1 = G > 0.0f ? fp4_ue4m3_up(bmax / g6) : 0u;
    const float S1 = fp4_ue4m3_val(sc1) * G;
    const float inv_S1 = S1 > 0.0f ? (1.0f / S1) : 0.0f;

    uint32_t pack1 = 0u;
    float r[8];
    float rmax = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; j += 2u) {
        const uint32_t b8 = S1 > 0.0f ? fp4_e2m1x2_code(v[j] * inv_S1, v[j + 1u] * inv_S1) : 0u;
        pack1 |= b8 << (4u * j);
        if (two_term != 0u) {
            r[j] = v[j] - fp4_e2m1_val(b8 & 0xFu) * S1;
            r[j + 1u] = v[j + 1u] - fp4_e2m1_val((b8 >> 4) & 0xFu) * S1;
            rmax = fmaxf(rmax, fmaxf(fabsf(r[j]), fabsf(r[j + 1u])));
        }
    }

    uint32_t pack2 = 0u;
    uint32_t sc2 = 0u;
    if (two_term != 0u) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        sc2 = G > 0.0f ? fp4_ue4m3_up(rmax / g6) : 0u;
        const float S2 = fp4_ue4m3_val(sc2) * G;
        const float inv_S2 = S2 > 0.0f ? (1.0f / S2) : 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; j += 2u) {
            const uint32_t b8 = S2 > 0.0f ? fp4_e2m1x2_code(r[j] * inv_S2, r[j + 1u] * inv_S2) : 0u;
            pack2 |= b8 << (4u * j);
        }
    }

    const uint32_t m = lane >> 3;
    const uint32_t k_in_m = lane & 7u;
    const uint32_t mate_p1 = __shfl_xor_sync(0xFFFFFFFFu, pack1, 4);
    const uint32_t mate_p2 = two_term != 0u ? __shfl_xor_sync(0xFFFFFFFFu, pack2, 4) : 0u;
    const uint64_t q_base = (static_cast<uint64_t>(t) * group_stride + g) * 16u + m * 4u;
    if (k_in_m < 4u) {
        q1[q_base + k_in_m] = make_uint2(pack1, mate_p1);
        if (two_term != 0u) {
            q2[q_base + k_in_m] = make_uint2(pack2, mate_p2);
        }
    }

    const uint32_t s1_0 = __shfl_sync(0xFFFFFFFFu, sc1, m * 8u + 0u);
    const uint32_t s1_1 = __shfl_sync(0xFFFFFFFFu, sc1, m * 8u + 2u);
    const uint32_t s1_2 = __shfl_sync(0xFFFFFFFFu, sc1, m * 8u + 4u);
    const uint32_t s1_3 = __shfl_sync(0xFFFFFFFFu, sc1, m * 8u + 6u);
    if (k_in_m == 0u) {
        const uint64_t sf_idx = (static_cast<uint64_t>(t) * group_stride + g) * 4u + m;
        sf1[sf_idx] = s1_0 | (s1_1 << 8) | (s1_2 << 16) | (s1_3 << 24);
        if (two_term != 0u) {
            const uint32_t s2_0 = __shfl_sync(0xFFFFFFFFu, sc2, m * 8u + 0u);
            const uint32_t s2_1 = __shfl_sync(0xFFFFFFFFu, sc2, m * 8u + 2u);
            const uint32_t s2_2 = __shfl_sync(0xFFFFFFFFu, sc2, m * 8u + 4u);
            const uint32_t s2_3 = __shfl_sync(0xFFFFFFFFu, sc2, m * 8u + 6u);
            sf2[sf_idx] = s2_0 | (s2_1 << 8) | (s2_2 << 16) | (s2_3 << 24);
        }
    }
}

__global__ void __launch_bounds__(1024) glm_fast_quant_only_nvfp4_kernel(GlmNvfp4QuantArgs a) {
    __shared__ float red[32];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* h = a.h_in + static_cast<uint64_t>(t) * a.k;

    if (a.n_groups <= 96u) {
        float reg[3][8];
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t it = 0; it < 3u; ++it) {
            const uint32_t g = warp + it * 32u;
            if (g < a.n_groups) {
                fast_ld8_act(h + g * 256u + lane * 8u, reg[it]);
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    amax = fmaxf(amax, fabsf(reg[it][j]));
                }
            }
        }
        const float row_max = fast_block_max_1024(amax, red);
        const float G = row_max > 0.0f ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
        const float g6 = G * 6.0f;
        const float inv_G = G > 0.0f ? (1.0f / G) : 0.0f;
        if (tid == 0u) {
            a.gscale[t] = G;
        }
        #pragma unroll
        for (uint32_t it = 0; it < 3u; ++it) {
            const uint32_t g = warp + it * 32u;
            if (g < a.n_groups) {
                fast_quant_group_nvfp4(
                    reg[it], t, g, lane, G, g6, inv_G, a.group_stride, a.two_term,
                    a.q1, a.q2, a.sf1, a.sf2, a.usum);
            }
        }
        return;
    }

    float amax = 0.0f;
    for (uint32_t g = warp; g < a.n_groups; g += 32u) {
        float v[8];
        fast_ld8_act(h + g * 256u + lane * 8u, v);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            amax = fmaxf(amax, fabsf(v[j]));
        }
    }
    const float row_max = fast_block_max_1024(amax, red);
    const float G = row_max > 0.0f ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float g6 = G * 6.0f;
    const float inv_G = G > 0.0f ? (1.0f / G) : 0.0f;
    if (tid == 0u) {
        a.gscale[t] = G;
    }

    for (uint32_t g = warp; g < a.n_groups; g += 32u) {
        float v[8];
        fast_ld8_act(h + g * 256u + lane * 8u, v);
        fast_quant_group_nvfp4(
            v, t, g, lane, G, g6, inv_G, a.group_stride, a.two_term,
            a.q1, a.q2, a.sf1, a.sf2, a.usum);
    }
}

// Register-direct fused per-token vector ops (`k <= 24576`, i.e., up to 96 groups = 24 floats/thread,
// only 128 B shared memory vs 80 KB in `glm_vec_kernel`) + inline Blackwell sm_120a NVFP4 quantizer.
__global__ void __launch_bounds__(1024) glm_fast_vec_nvfp4_kernel(GlmFastVecNvfp4Args a) {
    __shared__ float red[32];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float kf = static_cast<float>(a.k);
    const bool conv = a.conv_dyn != nullptr;
    const bool post = a.mode == 0u && a.raw != nullptr && a.post_gamma != nullptr;
    const bool has_cvec = a.cvec != nullptr && a.cvec_scale != 0.0f;

    float reg[3][8];
    #pragma unroll
    for (uint32_t it = 0; it < 3u; ++it) {
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            reg[it][j] = 0.0f;
        }
    }

    float inv_raw = 1.0f;
    if (post) {
        float ss_raw = 0.0f;
        #pragma unroll
        for (uint32_t it = 0; it < 3u; ++it) {
            const uint32_t g = warp + it * 32u;
            if (g < a.n_groups) {
                const uint32_t e0 = g * 256u + lane * 8u;
                if (conv) {
                    #pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) {
                        reg[it][j] = fast_conv_raw(a, t, e0 + j);
                    }
                } else {
                    fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, reg[it]);
                }
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    ss_raw += reg[it][j] * reg[it][j];
                }
            }
        }
        ss_raw = fast_block_sum_1024(ss_raw, red);
        inv_raw = 1.0f / sqrtf(ss_raw / kf + a.post_eps);
    }

    float cvec_dot = 0.0f;
    float ss = 0.0f;
    #pragma unroll
    for (uint32_t it = 0; it < 3u; ++it) {
        const uint32_t g = warp + it * 32u;
        if (g < a.n_groups) {
            const uint32_t e0 = g * 256u + lane * 8u;
            if (a.mode == 1u) {
                const uint64_t base = static_cast<uint64_t>(t) * a.raw_stride + e0;
                float gate[8], up[8];
                fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, base, gate);
                fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, base + a.k, up);
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    reg[it][j] = gate[j] * glm_sigmoidf(gate[j]) * up[j];
                }
            } else {
                float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (a.res != nullptr) {
                    fast_ld8_act(a.res + static_cast<uint64_t>(t) * a.k + e0, v);
                }
                if (post) {
                    float pg[8];
                    fast_ld8_w(a.post_gamma + e0, pg);
                    #pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) {
                        v[j] += reg[it][j] * inv_raw * pg[j];
                    }
                } else if (a.raw != nullptr) {
                    float r[8];
                    if (conv) {
                        #pragma unroll
                        for (uint32_t j = 0; j < 8u; ++j) {
                            r[j] = fast_conv_raw(a, t, e0 + j);
                        }
                    } else {
                        fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, r);
                    }
                    #pragma unroll
                    for (uint32_t j = 0; j < 8u; ++j) {
                        v[j] += r[j];
                    }
                }
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    reg[it][j] = v[j];
                }
            }
            if (has_cvec) {
                float cu[8];
                fast_ld8_w(a.cvec + e0, cu);
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    cvec_dot += reg[it][j] * cu[j];
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    ss += reg[it][j] * reg[it][j];
                }
                if (a.x_out != nullptr) {
                    fast_st8(a.x_out + static_cast<uint64_t>(t) * a.k + e0, reg[it]);
                }
                if (a.tap_out != nullptr) {
                    fast_st8(a.tap_out + static_cast<uint64_t>(t) * a.tap_stride + e0, reg[it]);
                }
            }
        }
    }

    if (has_cvec) {
        const float proj = fast_block_sum_1024(cvec_dot, red) * a.cvec_scale;
        #pragma unroll
        for (uint32_t it = 0; it < 3u; ++it) {
            const uint32_t g = warp + it * 32u;
            if (g < a.n_groups) {
                const uint32_t e0 = g * 256u + lane * 8u;
                float cu[8];
                fast_ld8_w(a.cvec + e0, cu);
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    reg[it][j] -= proj * cu[j];
                    ss += reg[it][j] * reg[it][j];
                }
                if (a.x_out != nullptr) {
                    fast_st8(a.x_out + static_cast<uint64_t>(t) * a.k + e0, reg[it]);
                }
                if (a.tap_out != nullptr) {
                    fast_st8(a.tap_out + static_cast<uint64_t>(t) * a.tap_stride + e0, reg[it]);
                }
            }
        }
    }

    float inv_v = 1.0f;
    if (a.gamma != nullptr) {
        ss = fast_block_sum_1024(ss, red);
        inv_v = 1.0f / sqrtf(ss / kf + a.eps);
    }

    float amax = 0.0f;
    #pragma unroll
    for (uint32_t it = 0; it < 3u; ++it) {
        const uint32_t g = warp + it * 32u;
        if (g < a.n_groups) {
            const uint32_t e0 = g * 256u + lane * 8u;
            if (a.gamma != nullptr) {
                float gm[8];
                fast_ld8_w(a.gamma + e0, gm);
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    reg[it][j] = reg[it][j] * inv_v * gm[j];
                }
            }
            if (a.h_out != nullptr) {
                fast_st8(a.h_out + static_cast<uint64_t>(t) * a.k + e0, reg[it]);
            }
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                amax = fmaxf(amax, fabsf(reg[it][j]));
            }
        }
    }

    const float row_max = fast_block_max_1024(amax, red);
    const float G = row_max > 0.0f ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float g6 = G * 6.0f;
    const float inv_G = G > 0.0f ? (1.0f / G) : 0.0f;
    if (tid == 0u) {
        a.gscale[t] = G;
    }

    #pragma unroll
    for (uint32_t it = 0; it < 3u; ++it) {
        const uint32_t g = warp + it * 32u;
        if (g < a.n_groups) {
            fast_quant_group_nvfp4(
                reg[it], t, g, lane, G, g6, inv_G, a.group_stride, a.two_term,
                a.q1, a.q2, a.sf1, a.sf2, a.usum);
        }
    }
}

// Shared memory layout for one double-buffered slab of `NOCT` token-octets (`8 * NOCT` tokens) in NVFP4:
//   q1:   [NOCT][4][32] uint2    = NOCT * 1024 B
//   q2:   [NOCT][4][32] uint2    = NOCT * 1024 B
//   sf1:  [NOCT][4][8]  uint32_t = NOCT * 128 B
//   sf2:  [NOCT][4][8]  uint32_t = NOCT * 128 B
//   usum: [NOCT * 8]    float    = NOCT * 32 B
// Total per slab = NOCT * 2336 B (2 slabs @ NOCT=8 -> 37,376 B <= 48 KB; @ NOCT=16 -> 74,752 B).
#define GLM_NVFP4_SLAB(noct) ((noct) * 2336u)

template <int NOCT, bool TWO_W, bool TWO_A>
__global__ void __launch_bounds__(512, 1) glm_gemm_nvfp4_kernel(GlmNvfp4GemmArgs a) {
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = GLM_NVFP4_SLAB(NOCT);
    constexpr uint32_t kOffQ2 = NOCT * 1024u;
    constexpr uint32_t kOffSf1 = NOCT * 2048u;
    constexpr uint32_t kOffSf2 = NOCT * 2176u;
    constexpr uint32_t kOffSum = NOCT * 2304u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * NOCT);
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t rt = rb * 16u + warp;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = rt < a.n_rt && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTile;

    uint4 wn[4];
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wn[i] = __ldg(wp + i);
        }
        gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    }
    LOOPY_PDL_ENTRY();
    if (g0 >= g1) {
        return;
    }

    // Zero out-of-range token slots in both slabs once.
    for (uint32_t b = 0; b < 2u; ++b) {
        uint8_t* sb = gsm + b * kSlab;
        for (uint32_t idx = tid; idx < NOCT * 128u; idx += 512u) {
            const uint32_t o = idx >> 7;
            const uint32_t rem = idx & 127u;
            const uint32_t m = rem >> 5;
            const uint32_t ln = rem & 31u;
            const uint32_t tk = tok0 + o * 8u + (ln >> 2);
            if (tk >= a.n_tok) {
                reinterpret_cast<uint2*>(sb)[(o * 4u + m) * 32u + ln] = make_uint2(0u, 0u);
                if constexpr (TWO_A) {
                    reinterpret_cast<uint2*>(sb + kOffQ2)[(o * 4u + m) * 32u + ln] = make_uint2(0u, 0u);
                }
            }
        }
        for (uint32_t idx = tid; idx < NOCT * 32u; idx += 512u) {
            const uint32_t o = idx >> 5;
            const uint32_t tk = tok0 + o * 8u + (idx & 7u);
            if (tk >= a.n_tok) {
                reinterpret_cast<uint32_t*>(sb + kOffSf1)[idx] = 0u;
                if constexpr (TWO_A) {
                    reinterpret_cast<uint32_t*>(sb + kOffSf2)[idx] = 0u;
                }
            }
        }
        if (tid < 8u * NOCT && tok0 + tid >= a.n_tok) {
            reinterpret_cast<float*>(sb + kOffSum)[tid] = 0.0f;
        }
    }

    const auto fetch = [&](uint32_t g, uint32_t b) {
        uint8_t* sb = gsm + b * kSlab;
        // Each token has 16 uint2 (`128 B`) = 4 `m` steps x 4 `tig`. Copy 8B per `(token, m, tig)`.
        for (uint32_t idx = tid; idx < NOCT * 128u; idx += 512u) {
            const uint32_t o = idx >> 7;
            const uint32_t rem = idx & 127u;
            const uint32_t m = rem >> 5;
            const uint32_t ln = rem & 31u;
            const uint32_t g_tok = ln >> 2;
            const uint32_t t_sub = ln & 3u;
            const uint32_t tk = tok0 + o * 8u + g_tok;
            if (tk < a.n_tok) {
                const uint64_t src_idx = (static_cast<uint64_t>(tk) * a.group_stride + g) * 16u + m * 4u + t_sub;
                cp_async8(reinterpret_cast<uint2*>(sb) + (o * 4u + m) * 32u + ln, a.q1 + src_idx);
                if constexpr (TWO_A) {
                    cp_async8(reinterpret_cast<uint2*>(sb + kOffQ2) + (o * 4u + m) * 32u + ln, a.q2 + src_idx);
                }
            }
        }
        // Scales: `[NOCT][4][8]` -> index `(o * 4 + m) * 8 + g_tok`.
        for (uint32_t idx = tid; idx < NOCT * 32u; idx += 512u) {
            const uint32_t o = idx >> 5;
            const uint32_t m = (idx >> 3) & 3u;
            const uint32_t g_tok = idx & 7u;
            const uint32_t tk = tok0 + o * 8u + g_tok;
            if (tk < a.n_tok) {
                const uint64_t sf_src = (static_cast<uint64_t>(tk) * a.group_stride + g) * 4u + m;
                cp_async4(reinterpret_cast<uint32_t*>(sb + kOffSf1) + idx, a.sf1 + sf_src);
                if constexpr (TWO_A) {
                    cp_async4(reinterpret_cast<uint32_t*>(sb + kOffSf2) + idx, a.sf2 + sf_src);
                }
            }
        }
        if (tid < 8u * NOCT && tok0 + tid < a.n_tok) {
            cp_async4(
                reinterpret_cast<float*>(sb + kOffSum) + tid,
                a.usum + static_cast<uint64_t>(tok0 + tid) * a.group_stride + g);
        }
    };

    fetch(g0, 0u);
    cp_async_wait_all();
    __syncthreads();

    float acc[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    constexpr uint32_t kSfa2 = 0x40404040u; // UE4M3 = 2.0 across all 4 16-element K chunks

    for (uint32_t g = g0; g < g1; ++g) {
        const uint32_t b = (g - g0) & 1u;
        const float4 gt = gn;

        // Convert the 4 step64 chunks (`m = 0..3`, `K = 256`) of G256 nibbles into E2M1 A fragments.
        uint32_t a_hi[4][4];
        uint32_t a_lo[4][4];
        #pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) {
            const uint4 wv = wn[m];
            uint32_t rg0, rg8_0, rg1, rg8_1;
            g256_step32_to_k64_half(wv.x, wv.y, grp, tig, rg0, rg8_0);
            g256_step32_to_k64_half(wv.z, wv.w, grp, tig, rg1, rg8_1);
            a_hi[m][0] = g256_to_e2m1_hi8(rg0);
            a_hi[m][1] = g256_to_e2m1_hi8(rg8_0);
            a_hi[m][2] = g256_to_e2m1_hi8(rg1);
            a_hi[m][3] = g256_to_e2m1_hi8(rg8_1);
            if constexpr (TWO_W) {
                a_lo[m][0] = g256_to_e2m1_lo8(rg0);
                a_lo[m][1] = g256_to_e2m1_lo8(rg8_0);
                a_lo[m][2] = g256_to_e2m1_lo8(rg1);
                a_lo[m][3] = g256_to_e2m1_lo8(rg8_1);
            }
        }

        const bool more = g + 1u < g1;
        if (more) {
            fetch(g + 1u, b ^ 1u);
        }

        if (live) {
            const uint8_t* sb = gsm + b * kSlab;
            const uint2* bq1 = reinterpret_cast<const uint2*>(sb);
            const uint2* bq2 = reinterpret_cast<const uint2*>(sb + kOffQ2);
            const uint32_t* bsf1 = reinterpret_cast<const uint32_t*>(sb + kOffSf1);
            const uint32_t* bsf2 = reinterpret_cast<const uint32_t*>(sb + kOffSf2);
            const float* sums = reinterpret_cast<const float*>(sb + kOffSum);

            #pragma unroll
            for (uint32_t o = 0; o < NOCT; ++o) {
                float c_fp4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    const uint2 x1 = bq1[(o * 4u + m) * 32u + lane];
                    const uint32_t sfb1 = bsf1[(o * 4u + m) * 8u + grp];
                    mma_mxf4nvf4(c_fp4, a_hi[m], x1.x, x1.y, kSfa2, sfb1);
                    if constexpr (TWO_W) {
                        mma_mxf4nvf4(c_fp4, a_lo[m], x1.x, x1.y, kSfa2, sfb1);
                    }
                    if constexpr (TWO_A) {
                        const uint2 x2 = bq2[(o * 4u + m) * 32u + lane];
                        const uint32_t sfb2 = bsf2[(o * 4u + m) * 8u + grp];
                        mma_mxf4nvf4(c_fp4, a_hi[m], x2.x, x2.y, kSfa2, sfb2);
                        if constexpr (TWO_W) {
                            mma_mxf4nvf4(c_fp4, a_lo[m], x2.x, x2.y, kSfa2, sfb2);
                        }
                    }
                }
                const float ua = sums[o * 8u + 2u * tig];
                const float ub = sums[o * 8u + 2u * tig + 1u];
                acc[o][0] += gt.x * c_fp4[0] + gt.y * ua;
                acc[o][1] += gt.x * c_fp4[1] + gt.y * ub;
                acc[o][2] += gt.z * c_fp4[2] + gt.w * ua;
                acc[o][3] += gt.z * c_fp4[3] + gt.w * ub;
            }

            if (more) {
                tp += kTile;
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wn[i] = __ldg(wp + i);
                }
                gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
            }
        }
        if (more) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    if (!live) {
        return;
    }
    float* out = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (uint32_t o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * loopy_ld_act(a.gscale + tok);
            }
        }
    }
}

// Native QAT NVFP4 (`GLM_WMODE_NVFP4`, `2368` B/tile) Blackwell `sm_120a` Tensor-Core GEMM:
// reads pre-packed `m16n8k64` E2M1 fragments + raw UE4M3 block scales + per-row global F32 `.scale`
// directly from DRAM with zero conversion ALU, 1 weight plane, and zero `usum` zero-point term.
#define GLM_NATIVE_NVFP4_SLAB(noct) ((noct) * 2304u)

template <int NOCT, bool TWO_A>
__global__ void __launch_bounds__(512, 1) glm_gemm_native_nvfp4_kernel(GlmNvfp4GemmArgs a) {
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = GLM_NATIVE_NVFP4_SLAB(NOCT);
    constexpr uint32_t kOffQ2 = NOCT * 1024u;
    constexpr uint32_t kOffSf1 = NOCT * 2048u;
    constexpr uint32_t kOffSf2 = NOCT * 2176u;
    constexpr uint32_t kTileNv = GLM_NVFP4_TILE_BYTES;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * NOCT);
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t rt = rb * 16u + warp;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = rt < a.n_rt && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTileNv;

    uint4 wn[4];
    uint4 sfa4 = make_uint4(0u, 0u, 0u, 0u);
    float2 w_gs = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wn[i] = __ldg(wp + i);
        }
        sfa4 = __ldg(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u + (tig & 1u));
        w_gs = __ldg(reinterpret_cast<const float2*>(tp + 2304u) + grp);
    }
    LOOPY_PDL_ENTRY();
    if (g0 >= g1) {
        return;
    }

    for (uint32_t b = 0; b < 2u; ++b) {
        uint8_t* sb = gsm + b * kSlab;
        for (uint32_t idx = tid; idx < NOCT * 128u; idx += 512u) {
            const uint32_t o = idx >> 7;
            const uint32_t rem = idx & 127u;
            const uint32_t m = rem >> 5;
            const uint32_t ln = rem & 31u;
            const uint32_t tk = tok0 + o * 8u + (ln >> 2);
            if (tk >= a.n_tok) {
                reinterpret_cast<uint2*>(sb)[(o * 4u + m) * 32u + ln] = make_uint2(0u, 0u);
                if constexpr (TWO_A) {
                    reinterpret_cast<uint2*>(sb + kOffQ2)[(o * 4u + m) * 32u + ln] = make_uint2(0u, 0u);
                }
            }
        }
        for (uint32_t idx = tid; idx < NOCT * 32u; idx += 512u) {
            const uint32_t o = idx >> 5;
            const uint32_t tk = tok0 + o * 8u + (idx & 7u);
            if (tk >= a.n_tok) {
                reinterpret_cast<uint32_t*>(sb + kOffSf1)[idx] = 0u;
                if constexpr (TWO_A) {
                    reinterpret_cast<uint32_t*>(sb + kOffSf2)[idx] = 0u;
                }
            }
        }
    }

    const auto fetch = [&](uint32_t g, uint32_t b) {
        uint8_t* sb = gsm + b * kSlab;
        for (uint32_t idx = tid; idx < NOCT * 128u; idx += 512u) {
            const uint32_t o = idx >> 7;
            const uint32_t rem = idx & 127u;
            const uint32_t m = rem >> 5;
            const uint32_t ln = rem & 31u;
            const uint32_t g_tok = ln >> 2;
            const uint32_t t_sub = ln & 3u;
            const uint32_t tk = tok0 + o * 8u + g_tok;
            if (tk < a.n_tok) {
                const uint64_t src_idx = (static_cast<uint64_t>(tk) * a.group_stride + g) * 16u + m * 4u + t_sub;
                cp_async8(reinterpret_cast<uint2*>(sb) + (o * 4u + m) * 32u + ln, a.q1 + src_idx);
                if constexpr (TWO_A) {
                    cp_async8(reinterpret_cast<uint2*>(sb + kOffQ2) + (o * 4u + m) * 32u + ln, a.q2 + src_idx);
                }
            }
        }
        for (uint32_t idx = tid; idx < NOCT * 32u; idx += 512u) {
            const uint32_t o = idx >> 5;
            const uint32_t m = (idx >> 3) & 3u;
            const uint32_t g_tok = idx & 7u;
            const uint32_t tk = tok0 + o * 8u + g_tok;
            if (tk < a.n_tok) {
                const uint64_t sf_src = (static_cast<uint64_t>(tk) * a.group_stride + g) * 4u + m;
                cp_async4(reinterpret_cast<uint32_t*>(sb + kOffSf1) + idx, a.sf1 + sf_src);
                if constexpr (TWO_A) {
                    cp_async4(reinterpret_cast<uint32_t*>(sb + kOffSf2) + idx, a.sf2 + sf_src);
                }
            }
        }
    };

    fetch(g0, 0u);
    cp_async_wait_all();
    __syncthreads();

    float acc[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    for (uint32_t g = g0; g < g1; ++g) {
        const uint32_t b = (g - g0) & 1u;
        const uint32_t a_frags[4][4] = {
            {wn[0].x, wn[0].y, wn[0].z, wn[0].w},
            {wn[1].x, wn[1].y, wn[1].z, wn[1].w},
            {wn[2].x, wn[2].y, wn[2].z, wn[2].w},
            {wn[3].x, wn[3].y, wn[3].z, wn[3].w},
        };
        const uint32_t sfa_m[4] = {sfa4.x, sfa4.y, sfa4.z, sfa4.w};
        const float2 gs_cur = w_gs;

        const bool more = g + 1u < g1;
        if (more) {
            fetch(g + 1u, b ^ 1u);
        }

        if (live) {
            const uint8_t* sb = gsm + b * kSlab;
            const uint2* bq1 = reinterpret_cast<const uint2*>(sb);
            const uint2* bq2 = reinterpret_cast<const uint2*>(sb + kOffQ2);
            const uint32_t* bsf1 = reinterpret_cast<const uint32_t*>(sb + kOffSf1);
            const uint32_t* bsf2 = reinterpret_cast<const uint32_t*>(sb + kOffSf2);

            #pragma unroll
            for (uint32_t o = 0; o < NOCT; ++o) {
                float c_fp4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    const uint2 x1 = bq1[(o * 4u + m) * 32u + lane];
                    const uint32_t sfb1 = bsf1[(o * 4u + m) * 8u + grp];
                    mma_mxf4nvf4(c_fp4, a_frags[m], x1.x, x1.y, sfa_m[m], sfb1);
                    if constexpr (TWO_A) {
                        const uint2 x2 = bq2[(o * 4u + m) * 32u + lane];
                        const uint32_t sfb2 = bsf2[(o * 4u + m) * 8u + grp];
                        mma_mxf4nvf4(c_fp4, a_frags[m], x2.x, x2.y, sfa_m[m], sfb2);
                    }
                }
                acc[o][0] += gs_cur.x * c_fp4[0];
                acc[o][1] += gs_cur.x * c_fp4[1];
                acc[o][2] += gs_cur.y * c_fp4[2];
                acc[o][3] += gs_cur.y * c_fp4[3];
            }

            if (more) {
                tp += kTileNv;
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wn[i] = __ldg(wp + i);
                }
                sfa4 = __ldg(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u + (tig & 1u));
                w_gs = __ldg(reinterpret_cast<const float2*>(tp + 2304u) + grp);
            }
        }
        if (more) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    if (!live) {
        return;
    }
    float* out = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (uint32_t o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * loopy_ld_act(a.gscale + tok);
            }
        }
    }
}

// Small/Medium-M (`M = 1..64`, `NTG in {1, 2, 4, 6, 8}`) Register-Direct Blackwell `sm_120a` `mxf4nvf4` GEMM:
// `WARPS = 4` (128 threads, 0 shared memory, 0 barriers) generates `416..3,157` CTAs across all 170 SMs,
// streams read-only weight tiles via `__ldcs` so L2 cache is not polluted, and keeps the `4-500 KB`
// activation vectors hot in L1/L2 via PDL-coherent `loopy_ld_act`.
template <int NTG, int WARPS, bool NATIVE, bool TWO_W, bool TWO_A>
__global__ void __launch_bounds__(WARPS * 32) glm_gemm_nvfp4_small_kernel(GlmNvfp4GemmArgs a) {
    constexpr uint32_t kTileStep = NATIVE ? GLM_NVFP4_TILE_BYTES : GLM_TILE_BYTES;
    constexpr uint32_t kSfa2 = 0x40404040u;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t rt = rb * static_cast<uint32_t>(WARPS) + warp;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    if (rt >= a.n_rt || g0 >= g1) {
        LOOPY_PDL_ENTRY();
        return;
    }

    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTileStep;
    uint4 wn[4];
    uint4 sfa4 = make_uint4(0u, 0u, 0u, 0u);
    float2 w_gs = make_float2(0.0f, 0.0f);
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wn[i] = __ldcs(wp + i);
        }
        if constexpr (NATIVE) {
            sfa4 = __ldcs(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u + (tig & 1u));
            w_gs = __ldcs(reinterpret_cast<const float2*>(tp + 2304u) + grp);
        } else {
            gn = __ldcs(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
        }
    }
    LOOPY_PDL_ENTRY();

    float acc[NTG][4];
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        acc[o][0] = 0.0f;
        acc[o][1] = 0.0f;
        acc[o][2] = 0.0f;
        acc[o][3] = 0.0f;
    }

    for (uint32_t g = g0; g < g1; ++g) {
        uint32_t a_hi[4][4];
        uint32_t a_lo[4][4];
        uint32_t sfa_m[4];
        float2 gs_cur = w_gs;
        float4 gt = gn;

        if constexpr (NATIVE) {
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                a_hi[m][0] = wn[m].x;
                a_hi[m][1] = wn[m].y;
                a_hi[m][2] = wn[m].z;
                a_hi[m][3] = wn[m].w;
            }
            sfa_m[0] = sfa4.x;
            sfa_m[1] = sfa4.y;
            sfa_m[2] = sfa4.z;
            sfa_m[3] = sfa4.w;
        } else {
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                uint32_t rg0, rg8_0, rg1, rg8_1;
                g256_step32_to_k64_half(wn[m].x, wn[m].y, grp, tig, rg0, rg8_0);
                g256_step32_to_k64_half(wn[m].z, wn[m].w, grp, tig, rg1, rg8_1);
                a_hi[m][0] = g256_to_e2m1_hi8(rg0);
                a_hi[m][1] = g256_to_e2m1_hi8(rg8_0);
                a_hi[m][2] = g256_to_e2m1_hi8(rg1);
                a_hi[m][3] = g256_to_e2m1_hi8(rg8_1);
                if constexpr (TWO_W) {
                    a_lo[m][0] = g256_to_e2m1_lo8(rg0);
                    a_lo[m][1] = g256_to_e2m1_lo8(rg8_0);
                    a_lo[m][2] = g256_to_e2m1_lo8(rg1);
                    a_lo[m][3] = g256_to_e2m1_lo8(rg8_1);
                }
                sfa_m[m] = kSfa2;
            }
        }

        const bool more = g + 1u < g1;
        if (more) {
            tp += kTileStep;
            const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                wn[i] = __ldcs(wp + i);
            }
            if constexpr (NATIVE) {
                sfa4 = __ldcs(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u + (tig & 1u));
                w_gs = __ldcs(reinterpret_cast<const float2*>(tp + 2304u) + grp);
            } else {
                gn = __ldcs(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
            }
        }

        #pragma unroll
        for (int o = 0; o < NTG; ++o) {
            const uint32_t tk = static_cast<uint32_t>(o) * 8u + grp;
            const bool tk_ok = tk < a.n_tok;
            const uint64_t tg_off = static_cast<uint64_t>(tk) * a.group_stride + g;
            const uint4 sf1_v = tk_ok
                ? loopy_ld_act(reinterpret_cast<const uint4*>(a.sf1 + tg_off * 4u))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sfb1[4] = {sf1_v.x, sf1_v.y, sf1_v.z, sf1_v.w};
            uint32_t sfb2[4] = {0u, 0u, 0u, 0u};
            if constexpr (TWO_A) {
                const uint4 sf2_v = tk_ok
                    ? loopy_ld_act(reinterpret_cast<const uint4*>(a.sf2 + tg_off * 4u))
                    : make_uint4(0u, 0u, 0u, 0u);
                sfb2[0] = sf2_v.x;
                sfb2[1] = sf2_v.y;
                sfb2[2] = sf2_v.z;
                sfb2[3] = sf2_v.w;
            }

            float c_fp4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                const uint2 x1 = tk_ok
                    ? loopy_ld_act(a.q1 + tg_off * 16u + m * 4u + tig)
                    : make_uint2(0u, 0u);
                mma_mxf4nvf4(c_fp4, a_hi[m], x1.x, x1.y, sfa_m[m], sfb1[m]);
                if constexpr (!NATIVE && TWO_W) {
                    mma_mxf4nvf4(c_fp4, a_lo[m], x1.x, x1.y, kSfa2, sfb1[m]);
                }
                if constexpr (TWO_A) {
                    const uint2 x2 = tk_ok
                        ? loopy_ld_act(a.q2 + tg_off * 16u + m * 4u + tig)
                        : make_uint2(0u, 0u);
                    mma_mxf4nvf4(c_fp4, a_hi[m], x2.x, x2.y, sfa_m[m], sfb2[m]);
                    if constexpr (!NATIVE && TWO_W) {
                        mma_mxf4nvf4(c_fp4, a_lo[m], x2.x, x2.y, kSfa2, sfb2[m]);
                    }
                }
            }

            if constexpr (NATIVE) {
                acc[o][0] += gs_cur.x * c_fp4[0];
                acc[o][1] += gs_cur.x * c_fp4[1];
                acc[o][2] += gs_cur.y * c_fp4[2];
                acc[o][3] += gs_cur.y * c_fp4[3];
            } else {
                const uint32_t ta = static_cast<uint32_t>(o) * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float ua = ta < a.n_tok ? loopy_ld_act(a.usum + static_cast<uint64_t>(ta) * a.group_stride + g) : 0.0f;
                const float ub = tb < a.n_tok ? loopy_ld_act(a.usum + static_cast<uint64_t>(tb) * a.group_stride + g) : 0.0f;
                acc[o][0] += gt.x * c_fp4[0] + gt.y * ua;
                acc[o][1] += gt.x * c_fp4[1] + gt.y * ub;
                acc[o][2] += gt.z * c_fp4[2] + gt.w * ua;
                acc[o][3] += gt.z * c_fp4[3] + gt.w * ub;
            }
        }
    }

    float* out = a.out + seg * a.out_seg_stride;
    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        const uint32_t ta = static_cast<uint32_t>(o) * 8u + 2u * tig;
        const uint32_t tb = ta + 1u;
        if (ta < a.n_tok) {
            const float sc = loopy_ld_act(a.gscale + ta);
            out[static_cast<uint64_t>(ta) * a.out_stride + r0] = acc[o][0] * sc;
            out[static_cast<uint64_t>(ta) * a.out_stride + r1] = acc[o][2] * sc;
        }
        if (tb < a.n_tok) {
            const float sc = loopy_ld_act(a.gscale + tb);
            out[static_cast<uint64_t>(tb) * a.out_stride + r0] = acc[o][1] * sc;
            out[static_cast<uint64_t>(tb) * a.out_stride + r1] = acc[o][3] * sc;
        }
    }
}

// Fused Paired Gate+Up Blackwell `sm_120a` `mxf4nvf4` GEMM + Inline Register SwiGLU (`M = 1..64`):
// Computes Gate tile `rt` and Up tile `rt + n_ff_rt` in the same warp (sharing 100% of activation
// B-operand loads in registers!), applies `silu(gate) * up` inline, and writes `[n_tok, ff_dim]`
// (`80 KB/tok`, L2-resident) with zero intermediate `y_gu` DRAM write/read!
template <int NTG, int WARPS, bool NATIVE, bool TWO_W, bool TWO_A>
__global__ void __launch_bounds__(WARPS * 32) glm_gemm_nvfp4_swiglu_kernel(GlmNvfp4SwigluArgs a) {
    constexpr uint32_t kTileStep = NATIVE ? GLM_NVFP4_TILE_BYTES : GLM_TILE_BYTES;
    constexpr uint32_t kSfa2 = 0x40404040u;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t rt = blockIdx.x * static_cast<uint32_t>(WARPS) + warp;
    if (rt >= a.n_ff_rt) {
        LOOPY_PDL_ENTRY();
        return;
    }

    const uint8_t* tp_g = a.gu_tiles + static_cast<uint64_t>(rt) * a.n_groups * kTileStep;
    const uint8_t* tp_u = a.gu_tiles + static_cast<uint64_t>(rt + a.n_ff_rt) * a.n_groups * kTileStep;

    LOOPY_PDL_ENTRY();

    float ag[NTG][4];
    float au[NTG][4];
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        ag[o][0] = 0.0f; ag[o][1] = 0.0f; ag[o][2] = 0.0f; ag[o][3] = 0.0f;
        au[o][0] = 0.0f; au[o][1] = 0.0f; au[o][2] = 0.0f; au[o][3] = 0.0f;
    }

    for (uint32_t g = 0; g < a.n_groups; ++g) {
        uint4 wg[4], wu[4];
        const uint4* wgp = reinterpret_cast<const uint4*>(tp_g + lane * 64u);
        const uint4* wup = reinterpret_cast<const uint4*>(tp_u + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wg[i] = __ldcs(wgp + i);
            wu[i] = __ldcs(wup + i);
        }

        uint32_t ga_hi[4][4], ga_lo[4][4], ua_hi[4][4], ua_lo[4][4];
        uint32_t sfag[4], sfau[4];
        float2 gsg = make_float2(0.0f, 0.0f), gsu = make_float2(0.0f, 0.0f);
        float4 gtg = make_float4(0.0f, 0.0f, 0.0f, 0.0f), gtu = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if constexpr (NATIVE) {
            const uint4 sf4_g = __ldcs(reinterpret_cast<const uint4*>(tp_g + 2048u) + grp * 2u + (tig & 1u));
            const uint4 sf4_u = __ldcs(reinterpret_cast<const uint4*>(tp_u + 2048u) + grp * 2u + (tig & 1u));
            gsg = __ldcs(reinterpret_cast<const float2*>(tp_g + 2304u) + grp);
            gsu = __ldcs(reinterpret_cast<const float2*>(tp_u + 2304u) + grp);
            sfag[0] = sf4_g.x; sfag[1] = sf4_g.y; sfag[2] = sf4_g.z; sfag[3] = sf4_g.w;
            sfau[0] = sf4_u.x; sfau[1] = sf4_u.y; sfau[2] = sf4_u.z; sfau[3] = sf4_u.w;
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                ga_hi[m][0] = wg[m].x; ga_hi[m][1] = wg[m].y; ga_hi[m][2] = wg[m].z; ga_hi[m][3] = wg[m].w;
                ua_hi[m][0] = wu[m].x; ua_hi[m][1] = wu[m].y; ua_hi[m][2] = wu[m].z; ua_hi[m][3] = wu[m].w;
            }
        } else {
            gtg = __ldcs(reinterpret_cast<const float4*>(tp_g + 2048u + grp * 16u));
            gtu = __ldcs(reinterpret_cast<const float4*>(tp_u + 2048u + grp * 16u));
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                uint32_t rg0, rg8_0, rg1, rg8_1;
                g256_step32_to_k64_half(wg[m].x, wg[m].y, grp, tig, rg0, rg8_0);
                g256_step32_to_k64_half(wg[m].z, wg[m].w, grp, tig, rg1, rg8_1);
                ga_hi[m][0] = g256_to_e2m1_hi8(rg0);
                ga_hi[m][1] = g256_to_e2m1_hi8(rg8_0);
                ga_hi[m][2] = g256_to_e2m1_hi8(rg1);
                ga_hi[m][3] = g256_to_e2m1_hi8(rg8_1);
                if constexpr (TWO_W) {
                    ga_lo[m][0] = g256_to_e2m1_lo8(rg0);
                    ga_lo[m][1] = g256_to_e2m1_lo8(rg8_0);
                    ga_lo[m][2] = g256_to_e2m1_lo8(rg1);
                    ga_lo[m][3] = g256_to_e2m1_lo8(rg8_1);
                }
                g256_step32_to_k64_half(wu[m].x, wu[m].y, grp, tig, rg0, rg8_0);
                g256_step32_to_k64_half(wu[m].z, wu[m].w, grp, tig, rg1, rg8_1);
                ua_hi[m][0] = g256_to_e2m1_hi8(rg0);
                ua_hi[m][1] = g256_to_e2m1_hi8(rg8_0);
                ua_hi[m][2] = g256_to_e2m1_hi8(rg1);
                ua_hi[m][3] = g256_to_e2m1_hi8(rg8_1);
                if constexpr (TWO_W) {
                    ua_lo[m][0] = g256_to_e2m1_lo8(rg0);
                    ua_lo[m][1] = g256_to_e2m1_lo8(rg8_0);
                    ua_lo[m][2] = g256_to_e2m1_lo8(rg1);
                    ua_lo[m][3] = g256_to_e2m1_lo8(rg8_1);
                }
                sfag[m] = kSfa2;
                sfau[m] = kSfa2;
            }
        }

        tp_g += kTileStep;
        tp_u += kTileStep;

        #pragma unroll
        for (int o = 0; o < NTG; ++o) {
            const uint32_t tk = static_cast<uint32_t>(o) * 8u + grp;
            const bool tk_ok = tk < a.n_tok;
            const uint64_t tg_off = static_cast<uint64_t>(tk) * a.group_stride + g;
            const uint4 sf1_v = tk_ok
                ? loopy_ld_act(reinterpret_cast<const uint4*>(a.sf1 + tg_off * 4u))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sfb1[4] = {sf1_v.x, sf1_v.y, sf1_v.z, sf1_v.w};
            uint32_t sfb2[4] = {0u, 0u, 0u, 0u};
            if constexpr (TWO_A) {
                const uint4 sf2_v = tk_ok
                    ? loopy_ld_act(reinterpret_cast<const uint4*>(a.sf2 + tg_off * 4u))
                    : make_uint4(0u, 0u, 0u, 0u);
                sfb2[0] = sf2_v.x; sfb2[1] = sf2_v.y; sfb2[2] = sf2_v.z; sfb2[3] = sf2_v.w;
            }

            float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                const uint2 x1 = tk_ok
                    ? loopy_ld_act(a.q1 + tg_off * 16u + m * 4u + tig)
                    : make_uint2(0u, 0u);
                mma_mxf4nvf4(cg, ga_hi[m], x1.x, x1.y, sfag[m], sfb1[m]);
                mma_mxf4nvf4(cu, ua_hi[m], x1.x, x1.y, sfau[m], sfb1[m]);
                if constexpr (!NATIVE && TWO_W) {
                    mma_mxf4nvf4(cg, ga_lo[m], x1.x, x1.y, kSfa2, sfb1[m]);
                    mma_mxf4nvf4(cu, ua_lo[m], x1.x, x1.y, kSfa2, sfb1[m]);
                }
                if constexpr (TWO_A) {
                    const uint2 x2 = tk_ok
                        ? loopy_ld_act(a.q2 + tg_off * 16u + m * 4u + tig)
                        : make_uint2(0u, 0u);
                    mma_mxf4nvf4(cg, ga_hi[m], x2.x, x2.y, sfag[m], sfb2[m]);
                    mma_mxf4nvf4(cu, ua_hi[m], x2.x, x2.y, sfau[m], sfb2[m]);
                    if constexpr (!NATIVE && TWO_W) {
                        mma_mxf4nvf4(cg, ga_lo[m], x2.x, x2.y, kSfa2, sfb2[m]);
                        mma_mxf4nvf4(cu, ua_lo[m], x2.x, x2.y, kSfa2, sfb2[m]);
                    }
                }
            }

            if constexpr (NATIVE) {
                ag[o][0] += gsg.x * cg[0];
                ag[o][1] += gsg.x * cg[1];
                ag[o][2] += gsg.y * cg[2];
                ag[o][3] += gsg.y * cg[3];
                au[o][0] += gsu.x * cu[0];
                au[o][1] += gsu.x * cu[1];
                au[o][2] += gsu.y * cu[2];
                au[o][3] += gsu.y * cu[3];
            } else {
                const uint32_t ta = static_cast<uint32_t>(o) * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float ua = ta < a.n_tok ? loopy_ld_act(a.usum + static_cast<uint64_t>(ta) * a.group_stride + g) : 0.0f;
                const float ub = tb < a.n_tok ? loopy_ld_act(a.usum + static_cast<uint64_t>(tb) * a.group_stride + g) : 0.0f;
                ag[o][0] += gtg.x * cg[0] + gtg.y * ua;
                ag[o][1] += gtg.x * cg[1] + gtg.y * ub;
                ag[o][2] += gtg.z * cg[2] + gtg.w * ua;
                ag[o][3] += gtg.z * cg[3] + gtg.w * ub;
                au[o][0] += gtu.x * cu[0] + gtu.y * ua;
                au[o][1] += gtu.x * cu[1] + gtu.y * ub;
                au[o][2] += gtu.z * cu[2] + gtu.w * ua;
                au[o][3] += gtu.z * cu[3] + gtu.w * ub;
            }
        }
    }

    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        const uint32_t ta = static_cast<uint32_t>(o) * 8u + 2u * tig;
        const uint32_t tb = ta + 1u;
        if (ta < a.n_tok) {
            const float sc = loopy_ld_act(a.gscale + ta);
            const float g0 = ag[o][0] * sc, u0 = au[o][0] * sc;
            const float g2 = ag[o][2] * sc, u2 = au[o][2] * sc;
            a.out[static_cast<uint64_t>(ta) * a.ff_dim + r0] = g0 * glm_sigmoidf(g0) * u0;
            a.out[static_cast<uint64_t>(ta) * a.ff_dim + r1] = g2 * glm_sigmoidf(g2) * u2;
        }
        if (tb < a.n_tok) {
            const float sc = loopy_ld_act(a.gscale + tb);
            const float g1 = ag[o][1] * sc, u1 = au[o][1] * sc;
            const float g3 = ag[o][3] * sc, u3 = au[o][3] * sc;
            a.out[static_cast<uint64_t>(tb) * a.ff_dim + r0] = g1 * glm_sigmoidf(g1) * u1;
            a.out[static_cast<uint64_t>(tb) * a.ff_dim + r1] = g3 * glm_sigmoidf(g3) * u3;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Direction 6: Zero-NCCL Event-Synchronized CUDA P2P / Mapped-Ring TP=2 AllReduce Kernels
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256) glm_tp2_publish_kernel(
    const float* __restrict__ raw, float* __restrict__ my_comm, uint64_t seg_stride,
    uint32_t n_seg, uint32_t total_floats
) {
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const uint32_t n4 = total_floats >> 2;
    const float4* raw4 = reinterpret_cast<const float4*>(raw);
    float4* comm4 = reinterpret_cast<float4*>(my_comm);
    const uint64_t seg_stride4 = seg_stride >> 2;
    for (uint32_t i = gid; i < n4; i += stride) {
        float4 s = loopy_ld_act(raw4 + i);
        for (uint32_t seg = 1; seg < n_seg; ++seg) {
            const float4 p = loopy_ld_act(raw4 + seg * seg_stride4 + i);
            s.x += p.x;
            s.y += p.y;
            s.z += p.z;
            s.w += p.w;
        }
        asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};\n"
                     :: "l"(comm4 + i), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w));
    }
}

__global__ void __launch_bounds__(256) glm_tp2_reduce_kernel(
    const float* __restrict__ my_comm, const float* __restrict__ peer_comm,
    float* __restrict__ out, uint32_t total_floats
) {
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const uint32_t n4 = total_floats >> 2;
    const float4* comm4 = reinterpret_cast<const float4*>(my_comm);
    const float4* peer4 = reinterpret_cast<const float4*>(peer_comm);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (uint32_t i = gid; i < n4; i += stride) {
        float4 m, p;
        asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                     : "=f"(m.x), "=f"(m.y), "=f"(m.z), "=f"(m.w) : "l"(comm4 + i));
        asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                     : "=f"(p.x), "=f"(p.y), "=f"(p.z), "=f"(p.w) : "l"(peer4 + i));
        out4[i] = make_float4(m.x + p.x, m.y + p.y, m.z + p.z, m.w + p.w);
    }
}

cudaError_t allow_fast_smem(const void* kernel, size_t bytes) {
    if (bytes <= 48u * 1024u) {
        return cudaSuccess;
    }
    return cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
}

}  // namespace

bool glm_fast_sm120a_available() {
    static const bool ok = [] {
        int dev = 0;
        int maj = 0;
        int min_cc = 0;
        if (cudaGetDevice(&dev) != cudaSuccess
            || cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess
            || cudaDeviceGetAttribute(&min_cc, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess
            || maj != 12) {
            return false;
        }
        uint32_t* d_flag = nullptr;
        uint32_t h_flag = 0u;
        if (cudaMalloc(&d_flag, sizeof(uint32_t)) != cudaSuccess) {
            return false;
        }
        glm_sm120a_probe_kernel<<<1, 1>>>(d_flag);
        const bool launched = cudaDeviceSynchronize() == cudaSuccess
            && cudaMemcpy(&h_flag, d_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        cudaFree(d_flag);
        return launched && h_flag == 1u;
    }();
    return ok;
}

cudaError_t glm_fast_init_kernels() {
    cudaError_t e = allow_fast_smem(
        reinterpret_cast<const void*>(glm_fast_gemm_tiled_kernel<16>), 2u * GLM_FAST_SLAB(16u));
    if (e != cudaSuccess) return e;
    e = allow_fast_smem(
        reinterpret_cast<const void*>(glm_fast_g64_tiled_kernel<16, 4>), 2u * GLM_FAST_G64_SLAB(16u));
    if (e != cudaSuccess) return e;
    e = allow_fast_smem(
        reinterpret_cast<const void*>(glm_fast_g64_tiled_kernel<16, 3>), 2u * GLM_FAST_G64_SLAB(16u));
    if (e != cudaSuccess) return e;
    e = allow_fast_smem(
        reinterpret_cast<const void*>(glm_fast_g64_tiled_kernel<16, 2>), 2u * GLM_FAST_G64_SLAB(16u));
    if (e != cudaSuccess) return e;
    if (glm_fast_sm120a_available()) {
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_nvfp4_kernel<16, true, true>), 2u * GLM_NVFP4_SLAB(16u));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_nvfp4_kernel<16, false, true>), 2u * GLM_NVFP4_SLAB(16u));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_nvfp4_kernel<16, false, false>), 2u * GLM_NVFP4_SLAB(16u));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_native_nvfp4_kernel<16, true>), 2u * GLM_NATIVE_NVFP4_SLAB(16u));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_native_nvfp4_kernel<16, false>), 2u * GLM_NATIVE_NVFP4_SLAB(16u));
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t glm_launch_fast_prefill_attn(cudaStream_t stream, bool pdl, const GlmFastPrefillAttnArgs& a) {
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t n_tg = a.fa2_tiles != nullptr ? a.n_fa2_tiles : ((a.n_tok + 15u) / 16u);
    const uint32_t n_hsub = (group + 7u) / 8u;
    const uint32_t n_split = (a.n_split > 1u && a.part != nullptr) ? a.n_split : 1u;
    if (n_tg == 0u) {
        return cudaSuccess;
    }
    const dim3 grid(a.n_kv_heads, n_tg, n_hsub * n_split);
    const cudaError_t e = loopy_launch_pdl_if(pdl, glm_prefill_attn_flash_kernel, grid, dim3(256), 0, stream, a);
    if (e != cudaSuccess || n_split <= 1u) {
        return e;
    }
    return loopy_launch_pdl_if(pdl, glm_prefill_flash_merge_kernel, dim3(a.n_kv_heads, n_tg * 16u, n_hsub), dim3(256), 0, stream, a);
}

cudaError_t glm_launch_fast_tree_attn(cudaStream_t stream, bool pdl, const GlmFastTreeAttnArgs& a) {
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t n_tg = (a.n_tok + 15u) / 16u;
    const uint32_t n_hsub = (group + 7u) / 8u;
    if (n_tg == 0u || a.n_split == 0u) {
        return cudaSuccess;
    }
    const dim3 grid(a.n_kv_heads, n_tg, n_hsub * a.n_split);
    const cudaError_t e = loopy_launch_pdl_if(pdl, glm_tree_attn_flash_kernel, grid, dim3(256), 0, stream, a);
    if (e != cudaSuccess || a.n_split <= 1u) {
        return e;
    }
    return loopy_launch_pdl_if(pdl, glm_tree_flash_merge_kernel, dim3(a.n_kv_heads, a.n_tok, n_hsub), dim3(256), 0, stream, a);
}

cudaError_t glm_launch_fast_tiled_gemm(cudaStream_t stream, bool pdl, const GlmFastGemmArgs& a) {
    const uint32_t y_ctas16 = ((a.n_rt + 15u) / 16u) * a.k_split;
    if (a.wmode == GLM_WMODE_G256 && a.n_tok <= 64u && y_ctas16 < 80u) {
        const uint32_t noct = a.n_tok <= 32u ? 4u : (a.n_tok <= 48u ? 6u : 8u);
        const dim3 mgrid((a.n_tok + 8u * noct - 1u) / (8u * noct), ((a.n_rt + 7u) / 8u) * a.k_split);
        if (noct == 4u) {
            return loopy_launch_pdl_if(
                pdl, glm_fast_gemm_tiled_med_kernel<4>, mgrid, dim3(256), 2u * GLM_FAST_SLAB(4u), stream, a);
        }
        if (noct == 6u) {
            return loopy_launch_pdl_if(
                pdl, glm_fast_gemm_tiled_med_kernel<6>, mgrid, dim3(256), 2u * GLM_FAST_SLAB(6u), stream, a);
        }
        return loopy_launch_pdl_if(
            pdl, glm_fast_gemm_tiled_med_kernel<8>, mgrid, dim3(256), 2u * GLM_FAST_SLAB(8u), stream, a);
    }
    const uint32_t ctas16 = ((a.n_tok + 127u) / 128u) * ((a.n_rt + 15u) / 16u) * a.k_split;
    const uint32_t noct = (a.n_tok <= 64u || ctas16 < 160u) ? 8u : 16u;
    const dim3 grid((a.n_tok + 8u * noct - 1u) / (8u * noct), ((a.n_rt + 15u) / 16u) * a.k_split);
    if (a.wmode == GLM_WMODE_G64_4B) {
        const size_t sm = 2u * GLM_FAST_G64_SLAB(noct);
        return noct == 8u
            ? loopy_launch_pdl_if(pdl, glm_fast_g64_tiled_kernel<8, 4>, grid, dim3(512), sm, stream, a)
            : loopy_launch_pdl_if(pdl, glm_fast_g64_tiled_kernel<16, 4>, grid, dim3(512), sm, stream, a);
    }
    if (a.wmode == GLM_WMODE_G64_3B) {
        const size_t sm = 2u * GLM_FAST_G64_SLAB(noct);
        return noct == 8u
            ? loopy_launch_pdl_if(pdl, glm_fast_g64_tiled_kernel<8, 3>, grid, dim3(512), sm, stream, a)
            : loopy_launch_pdl_if(pdl, glm_fast_g64_tiled_kernel<16, 3>, grid, dim3(512), sm, stream, a);
    }
    if (a.wmode == GLM_WMODE_G64_2B) {
        const size_t sm = 2u * GLM_FAST_G64_SLAB(noct);
        return noct == 8u
            ? loopy_launch_pdl_if(pdl, glm_fast_g64_tiled_kernel<8, 2>, grid, dim3(512), sm, stream, a)
            : loopy_launch_pdl_if(pdl, glm_fast_g64_tiled_kernel<16, 2>, grid, dim3(512), sm, stream, a);
    }
    if (noct == 8u) {
        return loopy_launch_pdl_if(
            pdl, glm_fast_gemm_tiled_kernel<8>, grid, dim3(512), 2u * GLM_FAST_SLAB(8u), stream, a);
    }
    return loopy_launch_pdl_if(
        pdl, glm_fast_gemm_tiled_kernel<16>, grid, dim3(512), 2u * GLM_FAST_SLAB(16u), stream, a);
}

cudaError_t glm_launch_nvfp4_quant(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmNvfp4QuantArgs& a) {
    return loopy_launch_pdl_if(pdl, glm_fast_quant_only_nvfp4_kernel, dim3(n_tok), dim3(1024), 0, stream, a);
}

cudaError_t glm_launch_fast_quant_only_nvfp4(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmNvfp4QuantArgs& a) {
    return loopy_launch_pdl_if(pdl, glm_fast_quant_only_nvfp4_kernel, dim3(n_tok), dim3(1024), 0, stream, a);
}

cudaError_t glm_launch_fast_vec_nvfp4(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmFastVecNvfp4Args& a) {
    return loopy_launch_pdl_if(pdl, glm_fast_vec_nvfp4_kernel, dim3(n_tok), dim3(1024), 0, stream, a);
}

namespace {

template <bool NATIVE, bool TWO_W, bool TWO_A>
cudaError_t launch_nvfp4_small_dispatch(cudaStream_t stream, bool pdl, const GlmNvfp4GemmArgs& a) {
    constexpr int kWarps = 4;
    const dim3 grid(1u, ((a.n_rt + kWarps - 1u) / kWarps) * a.k_split);
    const dim3 block(kWarps * 32u);
    if (a.n_tok <= 8u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_small_kernel<1, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
    }
    if (a.n_tok <= 16u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_small_kernel<2, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
    }
    if (a.n_tok <= 32u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_small_kernel<4, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
    }
    if (a.n_tok <= 48u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_small_kernel<6, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
    }
    return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_small_kernel<8, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
}

template <bool NATIVE, bool TWO_W, bool TWO_A>
cudaError_t launch_nvfp4_swiglu_dispatch(cudaStream_t stream, bool pdl, const GlmNvfp4SwigluArgs& a) {
    constexpr int kWarps = 2;
    const dim3 grid((a.n_ff_rt + kWarps - 1u) / kWarps);
    const dim3 block(kWarps * 32u);
    if (a.n_tok <= 8u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_swiglu_kernel<1, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
    }
    if (a.n_tok <= 16u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_swiglu_kernel<2, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
    }
    if (a.n_tok <= 32u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_swiglu_kernel<4, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
    }
    if (a.n_tok <= 48u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_swiglu_kernel<6, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
    }
    return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_swiglu_kernel<8, kWarps, NATIVE, TWO_W, TWO_A>, grid, block, 0, stream, a);
}

}  // namespace

cudaError_t glm_launch_nvfp4_swiglu(cudaStream_t stream, bool pdl, const GlmNvfp4SwigluArgs& a) {
    if (a.native_nvfp4 != 0u) {
        return a.two_term_a != 0u
            ? launch_nvfp4_swiglu_dispatch<true, false, true>(stream, pdl, a)
            : launch_nvfp4_swiglu_dispatch<true, false, false>(stream, pdl, a);
    }
    if (a.two_term_w != 0u) {
        return launch_nvfp4_swiglu_dispatch<false, true, true>(stream, pdl, a);
    }
    return a.two_term_a != 0u
        ? launch_nvfp4_swiglu_dispatch<false, false, true>(stream, pdl, a)
        : launch_nvfp4_swiglu_dispatch<false, false, false>(stream, pdl, a);
}

cudaError_t glm_launch_nvfp4_gemm(cudaStream_t stream, bool pdl, const GlmNvfp4GemmArgs& a) {
    static const uint32_t small_max = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_NVFP4_SMALL_MAX");
        if (v == nullptr || v[0] == '\0') return 48u;
        const int x = atoi(v);
        return static_cast<uint32_t>(x < 0 ? 0 : (x > 64 ? 64 : x));
    }();
    if (a.n_tok <= small_max) {
        if (a.native_nvfp4 != 0u) {
            return a.two_term_a != 0u
                ? launch_nvfp4_small_dispatch<true, false, true>(stream, pdl, a)
                : launch_nvfp4_small_dispatch<true, false, false>(stream, pdl, a);
        }
        if (a.two_term_w != 0u) {
            return launch_nvfp4_small_dispatch<false, true, true>(stream, pdl, a);
        }
        return a.two_term_a != 0u
            ? launch_nvfp4_small_dispatch<false, false, true>(stream, pdl, a)
            : launch_nvfp4_small_dispatch<false, false, false>(stream, pdl, a);
    }
    const uint32_t ctas16 = ((a.n_tok + 127u) / 128u) * ((a.n_rt + 15u) / 16u) * a.k_split;
    if (a.native_nvfp4 != 0u) {
        const uint32_t noct = ctas16 < 160u ? 8u : 16u;
        const dim3 grid((a.n_tok + 8u * noct - 1u) / (8u * noct), ((a.n_rt + 15u) / 16u) * a.k_split);
        const size_t smem = 2u * GLM_NATIVE_NVFP4_SLAB(noct);
        if (noct == 8u) {
            return a.two_term_a != 0u
                ? loopy_launch_pdl_if(pdl, glm_gemm_native_nvfp4_kernel<8, true>, grid, dim3(512), smem, stream, a)
                : loopy_launch_pdl_if(pdl, glm_gemm_native_nvfp4_kernel<8, false>, grid, dim3(512), smem, stream, a);
        }
        return a.two_term_a != 0u
            ? loopy_launch_pdl_if(pdl, glm_gemm_native_nvfp4_kernel<16, true>, grid, dim3(512), smem, stream, a)
            : loopy_launch_pdl_if(pdl, glm_gemm_native_nvfp4_kernel<16, false>, grid, dim3(512), smem, stream, a);
    }
    const uint32_t noct = ctas16 < 160u ? 8u : 16u;
    const dim3 grid((a.n_tok + 8u * noct - 1u) / (8u * noct), ((a.n_rt + 15u) / 16u) * a.k_split);
    const size_t smem = 2u * GLM_NVFP4_SLAB(noct);
    if (noct == 8u) {
        if (a.two_term_w != 0u) {
            return loopy_launch_pdl_if(
                pdl, glm_gemm_nvfp4_kernel<8, true, true>, grid, dim3(512), smem, stream, a);
        }
        if (a.two_term_a != 0u) {
            return loopy_launch_pdl_if(
                pdl, glm_gemm_nvfp4_kernel<8, false, true>, grid, dim3(512), smem, stream, a);
        }
        return loopy_launch_pdl_if(
            pdl, glm_gemm_nvfp4_kernel<8, false, false>, grid, dim3(512), smem, stream, a);
    }
    if (a.two_term_w != 0u) {
        return loopy_launch_pdl_if(
            pdl, glm_gemm_nvfp4_kernel<16, true, true>, grid, dim3(512), smem, stream, a);
    }
    if (a.two_term_a != 0u) {
        return loopy_launch_pdl_if(
            pdl, glm_gemm_nvfp4_kernel<16, false, true>, grid, dim3(512), smem, stream, a);
    }
    return loopy_launch_pdl_if(
        pdl, glm_gemm_nvfp4_kernel<16, false, false>, grid, dim3(512), smem, stream, a);
}

cudaError_t glm_launch_tp2_publish(
    cudaStream_t stream, const float* raw, float* my_comm, uint64_t seg_stride, uint32_t n_seg,
    uint32_t total_floats
) {
    uint32_t blocks = ((total_floats >> 2) + 255u) / 256u;
    if (blocks < 1u) blocks = 1u;
    if (blocks > 64u) blocks = 64u;
    glm_tp2_publish_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(raw, my_comm, seg_stride, n_seg, total_floats);
    return cudaGetLastError();
}

cudaError_t glm_launch_tp2_reduce(
    cudaStream_t stream, const float* my_comm, const float* peer_comm, float* out,
    uint32_t total_floats
) {
    uint32_t blocks = ((total_floats >> 2) + 255u) / 256u;
    if (blocks < 1u) blocks = 1u;
    if (blocks > 64u) blocks = 64u;
    glm_tp2_reduce_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(my_comm, peer_comm, out, total_floats);
    return cudaGetLastError();
}
