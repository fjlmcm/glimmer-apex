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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src));
#else
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
#endif
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
#else
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_to_f32_fast(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void tma_mbar_init(uint64_t* mbar, uint32_t arrive_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(smem_u32(mbar)), "r"(arrive_cnt) : "memory");
#else
    (void)mbar;
    (void)arrive_cnt;
#endif
}

__device__ __forceinline__ void tma_mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32(mbar)), "r"(tx_bytes) : "memory");
#else
    (void)mbar;
    (void)tx_bytes;
#endif
}

__device__ __forceinline__ void tma_load_2d(
    void* dst_smem, const GlmCuTensorMap* tmap, int32_t c0, int32_t c1, uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(smem_u32(dst_smem)), "l"(tmap), "r"(c0), "r"(c1), "r"(smem_u32(mbar))
        : "memory");
#else
    (void)dst_smem;
    (void)tmap;
    (void)c0;
    (void)c1;
    (void)mbar;
#endif
}

__device__ __forceinline__ void tma_mbar_wait(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_TMA_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
        "@!P1 bra LAB_TMA_WAIT;\n\t"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
#else
    (void)mbar;
    (void)phase;
#endif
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
        const uint32_t eff_ntok = a.st != nullptr ? min(a.n_tok, loopy_ld_act(&a.st->n_tok)) : a.n_tok;
        if (t0 >= eff_ntok) {
            return;
        }
        slot = loopy_ld_act(&a.st->slot0);
        tile_pos0 = loopy_ld_act(&a.st->pos0) + t0;
        n_valid = min(16u, eff_ntok - t0);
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
                    if (a.kv_k_sf != nullptr) {
                        const uint8_t sf = loopy_ld_act(a.kv_k_sf + krow_idx * 8u + st);
                        sm.kv.sk_u64[sub][u] = unpack_nvfp4x4_k(c16, sf);
                    } else {
                        const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (st >> 2));
                        sm.kv.sk_u64[sub][u] = unpack_nf4x4_k(c16, sc);
                    }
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
                    if (a.kv_v_sf != nullptr) {
                        const uint64_t sf_off =
                            ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 8u + (e >> 4)) * 16u + tk * 4u;
                        const uint32_t sf4 =
                            loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v_sf + sf_off));
                        v64 = unpack_nvfp4x4_v(w32, (e & 1u) != 0u, sf4);
                    } else {
                        const uint64_t s_off =
                            ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + (oc >> 3)) * 16u + tk * 4u;
                        const unsigned long long s4 =
                            loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_vs + s_off));
                        v64 = unpack_nf4x4_v(w32, (e & 1u) != 0u, s4);
                    }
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
        const uint32_t eff_ntok = a.st != nullptr ? min(a.n_tok, loopy_ld_act(&a.st->n_tok)) : a.n_tok;
        if (t0 >= eff_ntok) {
            return;
        }
        n_valid = min(16u, eff_ntok - t0);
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
// GQA-16 Head-Packed Double-Buffered cp.async Causal Prefill FlashAttention-2 (HD = 128)
// ---------------------------------------------------------------------------------------------
//
// Packs 1 query token x all 16 GQA Q-heads sharing 1 KV head into the 16 rows of one `m16n8k16`
// Tensor-Core MMA tile (`100%` row occupancy even on single-token / short tails, zero cross-CTA
// `n_hsub` KV duplication), streams 16-key K/V tiles via double-buffered `cp.async` into bank-
// conflict-free shared memory (`sk_h[2][16][144]`, `sv_h[2][128][16]`), folds `kq_scale * log2(e)`
// into `ex2.approx.ftz.f32`, and fuses the sigmoid output gate directly into the epilogue.

template <int Q_WARPS>
__global__ void __launch_bounds__(Q_WARPS * 32, 3) glm_prefill_attn_gqa16_flash_kernel(GlmFastPrefillAttnArgs a) {
    union Gqa16PrefillSmem {
        uint32_t qf_all[Q_WARPS * kPfQfWords];
        struct {
            __half sk_h[2u][16u][144u];
            __half sv_h[2u][128u][16u];
        } kv;
    };
    __shared__ __align__(16) Gqa16PrefillSmem sm;

    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t q_blk = blockIdx.y;
    const uint32_t n_split = a.n_split > 1u ? a.n_split : 1u;
    const uint32_t split_idx = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    constexpr uint32_t hd = 128u;
    constexpr uint32_t kThreads = static_cast<uint32_t>(Q_WARPS) * 32u;
    constexpr float kLog2E = 1.4426950408889634f;
    const float kq_scale_log2 = a.kq_scale * kLog2E;

    const uint32_t eff_ntok = a.st != nullptr ? min(a.n_tok, loopy_ld_act(&a.st->n_tok)) : a.n_tok;
    const uint32_t t_base = q_blk * static_cast<uint32_t>(Q_WARPS);
    if (t_base >= eff_ntok) {
        return;
    }
    const uint32_t slot = loopy_ld_act(&a.st->slot0);
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const uint32_t n_q_valid = min(static_cast<uint32_t>(Q_WARPS), eff_ntok - t_base);
    const uint32_t my_t = t_base + warp;
    const bool warp_live = warp < n_q_valid;
    const uint32_t my_qpos = pos0 + my_t;

    // Pack all 16 GQA Q-heads (`r = 0..15`, `h_abs = c * 16 + r`) of token `my_t` into `qr[8]`.
    uint32_t* qf = sm.qf_all + warp * kPfQfWords;
    for (uint32_t i = lane; i < kPfQfWords; i += 32u) {
        qf[i] = 0u;
    }
    __syncwarp();
    if (warp_live) {
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t h_abs = c * 16u + r;
            const uint64_t q_at = static_cast<uint64_t>(my_t) * a.y_stride + a.q_off + h_abs * hd + lane * 4u;
            float qv[4];
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                qv[j] = glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, q_at + j);
            }
            pf_head_norm_rope_128(qv, lane, a.q_norm, a.eps, a.freq, my_qpos, a.neox);
            #pragma unroll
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

    const uint32_t my_kmin = (a.window != 0u && my_qpos + 1u > a.window) ? (my_qpos + 1u - a.window) : 0u;
    const uint32_t p_lo = pos0 + t_base;
    const uint32_t p_hi = pos0 + t_base + n_q_valid - 1u;
    const uint32_t kmin = (a.window != 0u && p_lo + 1u > a.window) ? (p_lo + 1u - a.window) : 0u;
    const uint32_t kmax = p_hi;
    const uint32_t t_first = kmin / 16u;
    const uint32_t t_last = kmax / 16u;
    const uint32_t n_tiles_tot = (t_last >= t_first) ? (t_last - t_first + 1u) : 0u;
    const uint32_t s_t0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx) * n_tiles_tot / n_split);
    const uint32_t s_t1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx + 1u) * n_tiles_tot / n_split);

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
    if (s_t0 >= s_t1) {
        if (n_split > 1u && warp_live) {
            constexpr uint32_t kPartRow = 132u;
            float* part_tok = a.part
                + ((static_cast<uint64_t>(my_t) * a.n_kv_heads + c) * n_split + split_idx) * (16u * kPartRow);
            if (tig == 0u) {
                part_tok[grp * kPartRow + 128u] = -INFINITY;
                part_tok[grp * kPartRow + 129u] = 0.0f;
                part_tok[(grp + 8u) * kPartRow + 128u] = -INFINITY;
                part_tok[(grp + 8u) * kPartRow + 129u] = 0.0f;
            }
        }
        return;
    }

    const auto stage_kv_tile = [&](uint32_t tile, uint32_t stg) {
        const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, tile);
        const bool full_tile = (tile * 16u + 15u <= kmax);
        if (a.kv_k != nullptr && a.kv_k8 == nullptr && a.kv_k4 == nullptr && full_tile) {
            // Pure hardware cp.async 16B DMA bypass from Global/Ring FP16 KV into 0-bank-conflict SMEM.
            for (uint32_t u = tid; u < 256u; u += kThreads) {
                const uint32_t lk = u >> 4;
                const uint32_t c8 = (u & 15u) * 8u;
                cp_async16(
                    &sm.kv.sk_h[stg][lk][c8],
                    a.kv_k + (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + c8);
                cp_async16(
                    &sm.kv.sv_h[stg][u >> 1][(u & 1u) * 8u],
                    a.kv_v + (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + u * 8u);
            }
            cp_async_commit();
            return;
        }
        // Unpack FP8 / NF4 / NVFP4 / boundary FP16 KV tile into the exact same 0-bank-conflict SMEM layout.
        for (uint32_t u = tid; u < 512u; u += kThreads) {
            const uint32_t lk = u >> 5;
            const uint32_t seg4 = u & 31u; // 32 x 4-half chunks = 128 dims
            const uint32_t f_off = seg4 * 4u;
            const uint32_t key_k = tile * 16u + lk;
            unsigned long long k64 = 0ull;
            if (key_k <= kmax) {
                if (a.kv_k4 != nullptr) {
                    const uint64_t pk = static_cast<uint64_t>(pt) * 16u + lk;
                    const uint64_t krow_idx = pk * a.n_kv_heads + c;
                    const uint32_t c16 = loopy_ld_act(
                        reinterpret_cast<const uint16_t*>(a.kv_k4 + krow_idx * 64u + (f_off >> 1)));
                    if (a.kv_k_sf != nullptr) {
                        const uint8_t sf = loopy_ld_act(a.kv_k_sf + krow_idx * 8u + (f_off >> 4));
                        k64 = unpack_nvfp4x4_k(c16, sf);
                    } else {
                        const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (f_off >> 6));
                        k64 = unpack_nf4x4_k(c16, sc);
                    }
                } else if (a.kv_k8 != nullptr) {
                    const uint64_t off = (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + f_off;
                    k64 = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_k8 + off)));
                } else {
                    const uint64_t off = (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + f_off;
                    k64 = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_k + off));
                }
            }
            *reinterpret_cast<unsigned long long*>(&sm.kv.sk_h[stg][lk][f_off]) = k64;

            const uint32_t e = u >> 2;
            const uint32_t tk = u & 3u;
            unsigned long long v64 = 0ull;
            if (a.kv_v4 != nullptr) {
                const uint64_t v_off =
                    ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + (e >> 1)) * 16u + tk * 4u;
                const uint32_t w32 = loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v4 + v_off));
                if (a.kv_v_sf != nullptr) {
                    const uint64_t sf_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 8u + (e >> 4)) * 16u + tk * 4u;
                    const uint32_t sf4 =
                        loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v_sf + sf_off));
                    v64 = unpack_nvfp4x4_v(w32, (e & 1u) != 0u, sf4);
                } else {
                    const uint64_t s_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + (e >> 6)) * 16u + tk * 4u;
                    const unsigned long long s4 =
                        loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_vs + s_off));
                    v64 = unpack_nf4x4_v(w32, (e & 1u) != 0u, s4);
                }
            } else if (a.kv_v8 != nullptr) {
                const uint64_t off =
                    (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + e * 16u + tk * 4u;
                v64 = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v8 + off)));
            } else {
                const uint64_t off =
                    (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + e * 16u + tk * 4u;
                v64 = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_v + off));
            }
            if (!full_tile) {
                v64 = glm_mask_vtile_u64(v64, tk, kmax + 1u - tile * 16u);
            }
            *reinterpret_cast<unsigned long long*>(&sm.kv.sv_h[stg][e][tk * 4u]) = v64;
        }
    };

    stage_kv_tile(s_t0, 0u);
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t tile = s_t0; tile < s_t1; ++tile) {
        const uint32_t cur = (tile - s_t0) & 1u;
        const bool more = (tile + 1u < s_t1);
        if (more) {
            stage_kv_tile(tile + 1u, cur ^ 1u);
        }

        const uint32_t tile_k0 = tile * 16u;
        if (warp_live && tile_k0 <= my_qpos && (tile_k0 + 15u >= my_kmin)) {
            float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (uint32_t st = 0; st < 8u; ++st) {
                const uint4 ah = qr[st];
                const unsigned long long b0 =
                    *reinterpret_cast<const unsigned long long*>(&sm.kv.sk_h[cur][grp][st * 16u + tig * 4u]);
                const unsigned long long b1 =
                    *reinterpret_cast<const unsigned long long*>(&sm.kv.sk_h[cur][grp + 8u][st * 16u + tig * 4u]);
                mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
            }

            float t0m = -INFINITY;
            float t1m = -INFINITY;
            const bool full_in = (tile_k0 >= my_kmin && tile_k0 + 15u <= my_qpos);
            #pragma unroll
            for (uint32_t k2 = 0; k2 < 2u; ++k2) {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    bool in = full_in;
                    if (!full_in) {
                        const uint32_t key = tile_k0 + k2 * 8u + 2u * tig + (i & 1u);
                        in = (key >= my_kmin && key <= my_qpos);
                    }
                    const float v = in ? (sc[k2][i] * kq_scale_log2) : -INFINITY;
                    sc[k2][i] = v;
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
            for (uint32_t k2 = 0; k2 < 2u; ++k2) {
                float pr[4];
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const float mx = (i < 2u) ? m0 : m1;
                    pr[i] = (sc[k2][i] == -INFINITY) ? 0.0f : fast_exp2f(sc[k2][i] - mx);
                }
                l0 += pr[0] + pr[1];
                l1 += pr[2] + pr[3];
                ph[k2 * 2u] = pack_h2(pr[0], pr[1]);
                ph[k2 * 2u + 1u] = pack_h2(pr[2], pr[3]);
            }
            #pragma unroll
            for (uint32_t oc = 0; oc < 16u; ++oc) {
                const unsigned long long bv =
                    *reinterpret_cast<const unsigned long long*>(&sm.kv.sv_h[cur][oc * 8u + grp][tig * 4u]);
                mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(bv), static_cast<uint32_t>(bv >> 32));
            }
        }

        if (more) {
            cp_async_wait_all();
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

    const uint32_t h0 = c * 16u + grp;
    const uint32_t h1 = c * 16u + grp + 8u;
    if (n_split > 1u) {
        constexpr uint32_t kPartRow = 132u;
        float* part_tok = a.part
            + ((static_cast<uint64_t>(my_t) * a.n_kv_heads + c) * n_split + split_idx) * (16u * kPartRow);
        float* p0 = part_tok + grp * kPartRow;
        float* p1 = part_tok + (grp + 8u) * kPartRow;
        #pragma unroll
        for (uint32_t oc = 0; oc < 16u; ++oc) {
            *reinterpret_cast<float2*>(p0 + oc * 8u + 2u * tig) = make_float2(o[oc][0], o[oc][1]);
            *reinterpret_cast<float2*>(p1 + oc * 8u + 2u * tig) = make_float2(o[oc][2], o[oc][3]);
        }
        if (tig == 0u) {
            p0[128] = m0;
            p0[129] = l0;
            p1[128] = m1;
            p1[129] = l1;
        }
        return;
    }

    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    const bool has_gate = a.gate_off != 0xFFFFFFFFu;
    const uint64_t out0 = (static_cast<uint64_t>(my_t) * a.n_heads + h0) * hd;
    const uint64_t out1 = (static_cast<uint64_t>(my_t) * a.n_heads + h1) * hd;
    const uint64_t g0 = static_cast<uint64_t>(my_t) * a.y_stride + a.gate_off + h0 * hd;
    const uint64_t g1 = static_cast<uint64_t>(my_t) * a.y_stride + a.gate_off + h1 * hd;
    #pragma unroll
    for (uint32_t oc = 0; oc < 16u; ++oc) {
        const uint32_t d0 = oc * 8u + 2u * tig;
        float r00 = o[oc][0] * inv_l0;
        float r01 = o[oc][1] * inv_l0;
        float r10 = o[oc][2] * inv_l1;
        float r11 = o[oc][3] * inv_l1;
        if (has_gate) {
            r00 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g0 + d0));
            r01 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g0 + d0 + 1u));
            r10 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g1 + d0));
            r11 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g1 + d0 + 1u));
        }
        *reinterpret_cast<float2*>(a.out + out0 + d0) = make_float2(r00, r01);
        *reinterpret_cast<float2*>(a.out + out1 + d0) = make_float2(r10, r11);
    }
}

__global__ void __launch_bounds__(256) glm_prefill_gqa16_merge_kernel(GlmFastPrefillAttnArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t h_half = blockIdx.z; // 0 = heads 0..7, 1 = heads 8..15
    const uint32_t eff_ntok = a.st != nullptr ? min(a.n_tok, loopy_ld_act(&a.st->n_tok)) : a.n_tok;
    if (t >= eff_ntok) {
        return;
    }
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h_local = h_half * 8u + warp;
    const uint32_t h_abs = c * 16u + h_local;
    constexpr uint32_t hd = 128u;
    constexpr uint32_t kPartRow = 132u;
    const float* part_base = a.part
        + (static_cast<uint64_t>(t) * a.n_kv_heads + c) * a.n_split * (16u * kPartRow);
    const uint32_t d0 = lane * 4u;
    const uint32_t row_off = h_local * kPartRow;

    float gm = -INFINITY;
    for (uint32_t s = 0; s < a.n_split; ++s) {
        gm = fmaxf(gm, loopy_ld_act(part_base + s * (16u * kPartRow) + row_off + 128u));
    }
    float lsum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < a.n_split; ++s) {
        const float* ps = part_base + s * (16u * kPartRow) + row_off;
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
    if (a.gate_off != 0xFFFFFFFFu) {
        const uint64_t g_at = static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h_abs * hd + d0;
        acc.x *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 0u));
        acc.y *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 1u));
        acc.z *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 2u));
        acc.w *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 3u));
    }
    *reinterpret_cast<float4*>(a.out + (static_cast<uint64_t>(t) * a.n_heads + h_abs) * hd + d0) = acc;
}

// ---------------------------------------------------------------------------------------------
// 4-Warp GQA-16 Batched Decode & DSpark Static-Graphed Ragged Verify Attention (HD = 128)
// ---------------------------------------------------------------------------------------------
//
// Each CTA `(kv_head c, token t, split_idx)` evaluates all 16 GQA query heads sharing KV head `c`
// for token `t` (`batch_mode == 1`). Padding slots in static DSpark CUDA Graphs (`tok_slot[t] == 0xFFFFFFFFu`)
// zero `a.out[t]` and exit immediately with zero KV/page-table reads. Live tokens cooperatively
// normalize+RoPE all 16 Q-heads (4 heads/warp), sweep 4 KV tiles per iteration across 4 warps in
// independent warp-private `sk_h[w]`/`sv_h[w]` SMEM buffers (`__syncwarp()`-only inner loop,
// 33.0 KiB total SMEM <= 48 KiB -> up to 3 CTAs/SM), merge across the 4 warps in SMEM, and fuse
// the sigmoid output gate directly into the single-pass (`n_split == 1`) epilogue.

__global__ void __launch_bounds__(128, 3) glm_batch_ragged_attn_gqa16_kernel(GlmFastBatchAttnArgs a) {
    union BatchGqa16Smem {
        uint32_t qf[kPfQfWords];
        struct {
            __half sk_h[4u][16u][136u];
            __half sv_h[4u][128u][16u];
        } kv;
        struct {
            float2 o[4u][32u][32u];
            float m[4u][16u];
            float l[4u][16u];
        } red;
    };
    __shared__ __align__(16) BatchGqa16Smem sm;

    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t n_split = a.n_split > 1u ? a.n_split : 1u;
    const uint32_t split_idx = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    constexpr uint32_t hd = 128u;
    constexpr uint32_t kPartRow = 132u;
    constexpr float kLog2E = 1.4426950408889634f;
    const float kq_scale_log2 = a.kq_scale * kLog2E;

    if (t >= a.n_tok) {
        return;
    }
    const uint32_t slot = loopy_ld_act(&a.st->tok_slot[t]);
    if (slot == 0xFFFFFFFFu) {
        if (n_split > 1u) {
            float* part_tok = a.part
                + ((static_cast<uint64_t>(t) * a.n_kv_heads + c) * n_split + split_idx) * (16u * kPartRow);
            if (tid < 16u) {
                part_tok[tid * kPartRow + 128u] = -INFINITY;
                part_tok[tid * kPartRow + 129u] = 0.0f;
            }
        } else {
            float4* out_base = reinterpret_cast<float4*>(
                a.out + (static_cast<uint64_t>(t) * a.n_heads + c * 16u) * hd);
            for (uint32_t i = tid; i < (16u * hd) / 4u; i += 128u) {
                out_base[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const uint32_t qpos = loopy_ld_act(&a.st->tok_pos[t]);
    const uint32_t kmin = (a.window != 0u && qpos + 1u > a.window) ? (qpos + 1u - a.window) : 0u;
    const uint32_t kmax = qpos;
    const uint32_t t_first = kmin / 16u;
    const uint32_t t_last = kmax / 16u;
    const uint32_t n_tiles_tot = (t_last >= t_first) ? (t_last - t_first + 1u) : 0u;
    const uint32_t s_t0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx) * n_tiles_tot / n_split);
    const uint32_t s_t1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx + 1u) * n_tiles_tot / n_split);

    // 1. All 4 warps cooperatively normalize + RoPE all 16 GQA Q-heads (4 heads per warp).
    for (uint32_t i = tid; i < kPfQfWords; i += 128u) {
        sm.qf[i] = 0u;
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t rh = 0; rh < 4u; ++rh) {
        const uint32_t r = warp * 4u + rh;
        const uint32_t h_abs = c * 16u + r;
        const uint64_t q_at = static_cast<uint64_t>(t) * a.y_stride + a.q_off + h_abs * hd + lane * 4u;
        float qv[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            qv[j] = glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, q_at + j);
        }
        pf_head_norm_rope_128(qv, lane, a.q_norm, a.eps, a.freq, qpos, a.neox);
        #pragma unroll
        for (uint32_t jj = 0; jj < 4u; jj += 2u) {
            const uint32_t e = lane * 4u + jj;
            const uint32_t er = e & 15u;
            const uint32_t slot_q =
                (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u + (r >> 3) + 2u * (er >> 3);
            sm.qf[slot_q] = pack_h2(qv[jj], qv[jj + 1u]);
        }
    }
    __syncthreads();

    uint4 qr[8];
    #pragma unroll
    for (uint32_t st = 0; st < 8u; ++st) {
        qr[st] = *reinterpret_cast<const uint4*>(sm.qf + (st * 32u + lane) * 4u);
    }
    __syncthreads();

    if (s_t0 >= s_t1) {
        if (n_split > 1u) {
            float* part_tok = a.part
                + ((static_cast<uint64_t>(t) * a.n_kv_heads + c) * n_split + split_idx) * (16u * kPartRow);
            if (tid < 16u) {
                part_tok[tid * kPartRow + 128u] = -INFINITY;
                part_tok[tid * kPartRow + 129u] = 0.0f;
            }
        }
        return;
    }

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

    // 2. Warp-parallel KV sweep: warp `warp` owns tiles `s_t0 + warp, s_t0 + warp + 4, ...` in
    //    its own private SMEM buffer `sm.kv.sk_h[warp]` / `sm.kv.sv_h[warp]` (`__syncwarp()`-only!).
    for (uint32_t tile = s_t0 + warp; tile < s_t1; tile += 4u) {
        const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, tile);
        const bool full_tile = (tile * 16u + 15u <= kmax);
        if (a.kv_k != nullptr && a.kv_k8 == nullptr && a.kv_k4 == nullptr && full_tile) {
            for (uint32_t u = lane; u < 256u; u += 32u) {
                const uint32_t lk = u >> 4;
                const uint32_t c8 = (u & 15u) * 8u;
                cp_async16(
                    &sm.kv.sk_h[warp][lk][c8],
                    a.kv_k + (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + c8);
                cp_async16(
                    &sm.kv.sv_h[warp][u >> 1][(u & 1u) * 8u],
                    a.kv_v + (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + u * 8u);
            }
            cp_async_commit();
            cp_async_wait_all();
        } else {
            for (uint32_t u = lane; u < 512u; u += 32u) {
                const uint32_t lk = u >> 5;
                const uint32_t f_off = (u & 31u) * 4u;
                const uint32_t key_k = tile * 16u + lk;
                unsigned long long k64 = 0ull;
                if (key_k <= kmax) {
                    if (a.kv_k4 != nullptr) {
                        const uint64_t pk = static_cast<uint64_t>(pt) * 16u + lk;
                        const uint64_t krow_idx = pk * a.n_kv_heads + c;
                        const uint32_t c16 = loopy_ld_act(
                            reinterpret_cast<const uint16_t*>(a.kv_k4 + krow_idx * 64u + (f_off >> 1)));
                        if (a.kv_k_sf != nullptr) {
                            const uint8_t sf = loopy_ld_act(a.kv_k_sf + krow_idx * 8u + (f_off >> 4));
                            k64 = unpack_nvfp4x4_k(c16, sf);
                        } else {
                            const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (f_off >> 6));
                            k64 = unpack_nf4x4_k(c16, sc);
                        }
                    } else if (a.kv_k8 != nullptr) {
                        const uint64_t off = (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + f_off;
                        k64 = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_k8 + off)));
                    } else {
                        const uint64_t off = (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + f_off;
                        k64 = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_k + off));
                    }
                }
                *reinterpret_cast<unsigned long long*>(&sm.kv.sk_h[warp][lk][f_off]) = k64;

                const uint32_t e = u >> 2;
                const uint32_t tk = u & 3u;
                unsigned long long v64 = 0ull;
                if (a.kv_v4 != nullptr) {
                    const uint64_t v_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + (e >> 1)) * 16u + tk * 4u;
                    const uint32_t w32 = loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v4 + v_off));
                    if (a.kv_v_sf != nullptr) {
                        const uint64_t sf_off =
                            ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 8u + (e >> 4)) * 16u + tk * 4u;
                        const uint32_t sf4 =
                            loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v_sf + sf_off));
                        v64 = unpack_nvfp4x4_v(w32, (e & 1u) != 0u, sf4);
                    } else {
                        const uint64_t s_off =
                            ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + (e >> 6)) * 16u + tk * 4u;
                        const unsigned long long s4 =
                            loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_vs + s_off));
                        v64 = unpack_nf4x4_v(w32, (e & 1u) != 0u, s4);
                    }
                } else if (a.kv_v8 != nullptr) {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + e * 16u + tk * 4u;
                    v64 = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v8 + off)));
                } else {
                    const uint64_t off =
                        (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + e * 16u + tk * 4u;
                    v64 = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_v + off));
                }
                if (!full_tile) {
                    v64 = glm_mask_vtile_u64(v64, tk, kmax + 1u - tile * 16u);
                }
                *reinterpret_cast<unsigned long long*>(&sm.kv.sv_h[warp][e][tk * 4u]) = v64;
            }
        }
        __syncwarp();

        const uint32_t tile_k0 = tile * 16u;
        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (uint32_t st = 0; st < 8u; ++st) {
            const uint4 ah = qr[st];
            const unsigned long long b0 =
                *reinterpret_cast<const unsigned long long*>(&sm.kv.sk_h[warp][grp][st * 16u + tig * 4u]);
            const unsigned long long b1 =
                *reinterpret_cast<const unsigned long long*>(&sm.kv.sk_h[warp][grp + 8u][st * 16u + tig * 4u]);
            mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
            mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
        }

        float t0m = -INFINITY;
        float t1m = -INFINITY;
        const bool full_in = (tile_k0 >= kmin && tile_k0 + 15u <= qpos);
        #pragma unroll
        for (uint32_t k2 = 0; k2 < 2u; ++k2) {
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                bool in = full_in;
                if (!full_in) {
                    const uint32_t key = tile_k0 + k2 * 8u + 2u * tig + (i & 1u);
                    in = (key >= kmin && key <= qpos);
                }
                const float v = in ? (sc[k2][i] * kq_scale_log2) : -INFINITY;
                sc[k2][i] = v;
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
            const float f1 = (n1 != m1) ? (n1 == m1 ? 1.0f : (m1 == -INFINITY ? 0.0f : fast_exp2f(m1 - n1))) : 1.0f;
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
        for (uint32_t k2 = 0; k2 < 2u; ++k2) {
            float pr[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const float mx = (i < 2u) ? m0 : m1;
                pr[i] = (sc[k2][i] == -INFINITY) ? 0.0f : fast_exp2f(sc[k2][i] - mx);
            }
            l0 += pr[0] + pr[1];
            l1 += pr[2] + pr[3];
            ph[k2 * 2u] = pack_h2(pr[0], pr[1]);
            ph[k2 * 2u + 1u] = pack_h2(pr[2], pr[3]);
        }
        #pragma unroll
        for (uint32_t oc = 0; oc < 16u; ++oc) {
            const unsigned long long bv =
                *reinterpret_cast<const unsigned long long*>(&sm.kv.sv_h[warp][oc * 8u + grp][tig * 4u]);
            mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(bv), static_cast<uint32_t>(bv >> 32));
        }
        __syncwarp();
    }

    // 3. 4-warp online-softmax log-sum-exp reduction in SMEM.
    __syncthreads();
    if (tig == 0u) {
        sm.red.m[warp][grp] = m0;
        sm.red.l[warp][grp] = l0;
        sm.red.m[warp][grp + 8u] = m1;
        sm.red.l[warp][grp + 8u] = l1;
    }
    #pragma unroll
    for (uint32_t oc = 0; oc < 16u; ++oc) {
        sm.red.o[warp][oc * 2u + 0u][lane] = make_float2(o[oc][0], o[oc][1]);
        sm.red.o[warp][oc * 2u + 1u][lane] = make_float2(o[oc][2], o[oc][3]);
    }
    __syncthreads();

    float* part_tok = (n_split > 1u)
        ? (a.part + ((static_cast<uint64_t>(t) * a.n_kv_heads + c) * n_split + split_idx) * (16u * kPartRow))
        : nullptr;
    const bool has_gate = (a.gate_off != 0xFFFFFFFFu);

    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t idx32 = warp * 8u + k;
        const uint32_t oc = idx32 >> 1;
        const uint32_t half_r = idx32 & 1u;
        const uint32_t r = grp + half_r * 8u;
        const uint32_t h_abs = c * 16u + r;
        const uint32_t d0 = oc * 8u + 2u * tig;

        float gm = -INFINITY;
        #pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            gm = fmaxf(gm, sm.red.m[u][r]);
        }
        float lsum = 0.0f;
        float2 acc = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const float mu = sm.red.m[u][r];
            const float lu = sm.red.l[u][r];
            if (mu != -INFINITY && lu > 0.0f) {
                const float f = (mu == gm) ? 1.0f : fast_exp2f(mu - gm);
                lsum += lu * f;
                const float2 ov = sm.red.o[u][idx32][lane];
                acc.x += ov.x * f;
                acc.y += ov.y * f;
            }
        }
        if (n_split > 1u) {
            *reinterpret_cast<float2*>(part_tok + r * kPartRow + d0) = acc;
            if (oc == 0u && tig == 0u) {
                part_tok[r * kPartRow + 128u] = gm;
                part_tok[r * kPartRow + 129u] = lsum;
            }
        } else {
            const float inv_l = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
            acc.x *= inv_l;
            acc.y *= inv_l;
            if (has_gate) {
                const uint64_t g_at = static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h_abs * hd + d0;
                acc.x *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at));
                acc.y *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 1u));
            }
            *reinterpret_cast<float2*>(a.out + (static_cast<uint64_t>(t) * a.n_heads + h_abs) * hd + d0) = acc;
        }
    }
}

__global__ void __launch_bounds__(256) glm_batch_gqa16_merge_kernel(GlmFastBatchAttnArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t h_half = blockIdx.z;
    if (t >= a.n_tok) {
        return;
    }
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h_local = h_half * 8u + warp;
    const uint32_t h_abs = c * 16u + h_local;
    const uint32_t d0 = lane * 4u;
    constexpr uint32_t hd = 128u;
    if (loopy_ld_act(&a.st->tok_slot[t]) == 0xFFFFFFFFu) {
        *reinterpret_cast<float4*>(a.out + (static_cast<uint64_t>(t) * a.n_heads + h_abs) * hd + d0) =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    constexpr uint32_t kPartRow = 132u;
    const float* part_base = a.part
        + (static_cast<uint64_t>(t) * a.n_kv_heads + c) * a.n_split * (16u * kPartRow);
    const uint32_t row_off = h_local * kPartRow;

    float gm = -INFINITY;
    for (uint32_t s = 0; s < a.n_split; ++s) {
        gm = fmaxf(gm, loopy_ld_act(part_base + s * (16u * kPartRow) + row_off + 128u));
    }
    float lsum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < a.n_split; ++s) {
        const float* ps = part_base + s * (16u * kPartRow) + row_off;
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
    if (a.gate_off != 0xFFFFFFFFu) {
        const uint64_t g_at = static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h_abs * hd + d0;
        acc.x *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 0u));
        acc.y *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 1u));
        acc.z *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 2u));
        acc.w *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 3u));
    }
    *reinterpret_cast<float4*>(a.out + (static_cast<uint64_t>(t) * a.n_heads + h_abs) * hd + d0) = acc;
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
                    if (a.kv_k_sf != nullptr) {
                        const uint8_t sf = loopy_ld_act(a.kv_k_sf + krow_idx * 8u + st);
                        sm.kv.sk_u64[sub][u] = unpack_nvfp4x4_k(c16, sf);
                    } else {
                        const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (st >> 2));
                        sm.kv.sk_u64[sub][u] = unpack_nf4x4_k(c16, sc);
                    }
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
                    if (a.kv_v_sf != nullptr) {
                        const uint64_t sf_off =
                            ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 8u + (e >> 4)) * 16u + tk * 4u;
                        const uint32_t sf4 =
                            loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v_sf + sf_off));
                        v64 = unpack_nvfp4x4_v(w32, (e & 1u) != 0u, sf4);
                    } else {
                        const uint64_t s_off =
                            ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + (oc >> 3)) * 16u + tk * 4u;
                        const unsigned long long s4 =
                            loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_vs + s_off));
                        v64 = unpack_nf4x4_v(w32, (e & 1u) != 0u, s4);
                    }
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
// GQA-16 Head-Packed Double-Buffered cp.async Causal Prefill FlashAttention-2 (HD = 128)
// ---------------------------------------------------------------------------------------------
//
// Packs 1 query token x all 16 GQA Q-heads sharing 1 KV head into the 16 rows of one `m16n8k16`
// Tensor-Core MMA tile (`100%` row occupancy even on single-token / short tails, zero cross-CTA
// `n_hsub` KV duplication), streams 16-key K/V tiles via double-buffered `cp.async` into bank-
// conflict-free shared memory (`sk_h[2][16][144]`, `sv_h[2][128][16]`), folds `kq_scale * log2(e)`
// into `ex2.approx.ftz.f32`, and fuses the sigmoid output gate directly into the epilogue.

template <int Q_WARPS>
__global__ void __launch_bounds__(Q_WARPS * 32, 3) glm_prefill_attn_gqa16_flash_kernel(GlmFastPrefillAttnArgs a) {
    union Gqa16PrefillSmem {
        uint32_t qf_all[Q_WARPS * kPfQfWords];
        struct {
            __half sk_h[2u][16u][144u];
            __half sv_h[2u][128u][16u];
        } kv;
    };
    __shared__ __align__(16) Gqa16PrefillSmem sm;

    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t q_blk = blockIdx.y;
    const uint32_t n_split = a.n_split > 1u ? a.n_split : 1u;
    const uint32_t split_idx = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    constexpr uint32_t hd = 128u;
    constexpr uint32_t kThreads = static_cast<uint32_t>(Q_WARPS) * 32u;
    constexpr float kLog2E = 1.4426950408889634f;
    const float kq_scale_log2 = a.kq_scale * kLog2E;

    const uint32_t eff_ntok = a.st != nullptr ? min(a.n_tok, loopy_ld_act(&a.st->n_tok)) : a.n_tok;
    const uint32_t t_base = q_blk * static_cast<uint32_t>(Q_WARPS);
    if (t_base >= eff_ntok) {
        return;
    }
    const uint32_t slot = loopy_ld_act(&a.st->slot0);
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const uint32_t n_q_valid = min(static_cast<uint32_t>(Q_WARPS), eff_ntok - t_base);
    const uint32_t my_t = t_base + warp;
    const bool warp_live = warp < n_q_valid;
    const uint32_t my_qpos = pos0 + my_t;

    // Pack all 16 GQA Q-heads (`r = 0..15`, `h_abs = c * 16 + r`) of token `my_t` into `qr[8]`.
    uint32_t* qf = sm.qf_all + warp * kPfQfWords;
    for (uint32_t i = lane; i < kPfQfWords; i += 32u) {
        qf[i] = 0u;
    }
    __syncwarp();
    if (warp_live) {
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t h_abs = c * 16u + r;
            const uint64_t q_at = static_cast<uint64_t>(my_t) * a.y_stride + a.q_off + h_abs * hd + lane * 4u;
            float qv[4];
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                qv[j] = glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, q_at + j);
            }
            pf_head_norm_rope_128(qv, lane, a.q_norm, a.eps, a.freq, my_qpos, a.neox);
            #pragma unroll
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

    const uint32_t my_kmin = (a.window != 0u && my_qpos + 1u > a.window) ? (my_qpos + 1u - a.window) : 0u;
    const uint32_t p_lo = pos0 + t_base;
    const uint32_t p_hi = pos0 + t_base + n_q_valid - 1u;
    const uint32_t kmin = (a.window != 0u && p_lo + 1u > a.window) ? (p_lo + 1u - a.window) : 0u;
    const uint32_t kmax = p_hi;
    const uint32_t t_first = kmin / 16u;
    const uint32_t t_last = kmax / 16u;
    const uint32_t n_tiles_tot = (t_last >= t_first) ? (t_last - t_first + 1u) : 0u;
    const uint32_t s_t0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx) * n_tiles_tot / n_split);
    const uint32_t s_t1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(split_idx + 1u) * n_tiles_tot / n_split);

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
    if (s_t0 >= s_t1) {
        if (n_split > 1u && warp_live) {
            constexpr uint32_t kPartRow = 132u;
            float* part_tok = a.part
                + ((static_cast<uint64_t>(my_t) * a.n_kv_heads + c) * n_split + split_idx) * (16u * kPartRow);
            if (tig == 0u) {
                part_tok[grp * kPartRow + 128u] = -INFINITY;
                part_tok[grp * kPartRow + 129u] = 0.0f;
                part_tok[(grp + 8u) * kPartRow + 128u] = -INFINITY;
                part_tok[(grp + 8u) * kPartRow + 129u] = 0.0f;
            }
        }
        return;
    }

    const auto stage_kv_tile = [&](uint32_t tile, uint32_t stg) {
        const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, tile);
        const bool full_tile = (tile * 16u + 15u <= kmax);
        if (a.kv_k != nullptr && a.kv_k8 == nullptr && a.kv_k4 == nullptr && full_tile) {
            // Pure hardware cp.async 16B DMA bypass from Global/Ring FP16 KV into 0-bank-conflict SMEM.
            for (uint32_t u = tid; u < 256u; u += kThreads) {
                const uint32_t lk = u >> 4;
                const uint32_t c8 = (u & 15u) * 8u;
                cp_async16(
                    &sm.kv.sk_h[stg][lk][c8],
                    a.kv_k + (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + c8);
                cp_async16(
                    &sm.kv.sv_h[stg][u >> 1][(u & 1u) * 8u],
                    a.kv_v + (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + u * 8u);
            }
            cp_async_commit();
            return;
        }
        // Unpack FP8 / NF4 / NVFP4 / boundary FP16 KV tile into the exact same 0-bank-conflict SMEM layout.
        for (uint32_t u = tid; u < 512u; u += kThreads) {
            const uint32_t lk = u >> 5;
            const uint32_t seg4 = u & 31u; // 32 x 4-half chunks = 128 dims
            const uint32_t f_off = seg4 * 4u;
            const uint32_t key_k = tile * 16u + lk;
            unsigned long long k64 = 0ull;
            if (key_k <= kmax) {
                if (a.kv_k4 != nullptr) {
                    const uint64_t pk = static_cast<uint64_t>(pt) * 16u + lk;
                    const uint64_t krow_idx = pk * a.n_kv_heads + c;
                    const uint32_t c16 = loopy_ld_act(
                        reinterpret_cast<const uint16_t*>(a.kv_k4 + krow_idx * 64u + (f_off >> 1)));
                    if (a.kv_k_sf != nullptr) {
                        const uint8_t sf = loopy_ld_act(a.kv_k_sf + krow_idx * 8u + (f_off >> 4));
                        k64 = unpack_nvfp4x4_k(c16, sf);
                    } else {
                        const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (f_off >> 6));
                        k64 = unpack_nf4x4_k(c16, sc);
                    }
                } else if (a.kv_k8 != nullptr) {
                    const uint64_t off = (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + f_off;
                    k64 = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_k8 + off)));
                } else {
                    const uint64_t off = (static_cast<uint64_t>(pt * 16u + lk) * a.n_kv_heads + c) * hd + f_off;
                    k64 = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_k + off));
                }
            }
            *reinterpret_cast<unsigned long long*>(&sm.kv.sk_h[stg][lk][f_off]) = k64;

            const uint32_t e = u >> 2;
            const uint32_t tk = u & 3u;
            unsigned long long v64 = 0ull;
            if (a.kv_v4 != nullptr) {
                const uint64_t v_off =
                    ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + (e >> 1)) * 16u + tk * 4u;
                const uint32_t w32 = loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v4 + v_off));
                if (a.kv_v_sf != nullptr) {
                    const uint64_t sf_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 8u + (e >> 4)) * 16u + tk * 4u;
                    const uint32_t sf4 =
                        loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v_sf + sf_off));
                    v64 = unpack_nvfp4x4_v(w32, (e & 1u) != 0u, sf4);
                } else {
                    const uint64_t s_off =
                        ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + (e >> 6)) * 16u + tk * 4u;
                    const unsigned long long s4 =
                        loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_vs + s_off));
                    v64 = unpack_nf4x4_v(w32, (e & 1u) != 0u, s4);
                }
            } else if (a.kv_v8 != nullptr) {
                const uint64_t off =
                    (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + e * 16u + tk * 4u;
                v64 = unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v8 + off)));
            } else {
                const uint64_t off =
                    (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * (hd * 16u) + e * 16u + tk * 4u;
                v64 = loopy_ld_act(reinterpret_cast<const unsigned long long*>(a.kv_v + off));
            }
            if (!full_tile) {
                v64 = glm_mask_vtile_u64(v64, tk, kmax + 1u - tile * 16u);
            }
            *reinterpret_cast<unsigned long long*>(&sm.kv.sv_h[stg][e][tk * 4u]) = v64;
        }
    };

    stage_kv_tile(s_t0, 0u);
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t tile = s_t0; tile < s_t1; ++tile) {
        const uint32_t cur = (tile - s_t0) & 1u;
        const bool more = (tile + 1u < s_t1);
        if (more) {
            stage_kv_tile(tile + 1u, cur ^ 1u);
        }

        const uint32_t tile_k0 = tile * 16u;
        if (warp_live && tile_k0 <= my_qpos && (tile_k0 + 15u >= my_kmin)) {
            float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (uint32_t st = 0; st < 8u; ++st) {
                const uint4 ah = qr[st];
                const unsigned long long b0 =
                    *reinterpret_cast<const unsigned long long*>(&sm.kv.sk_h[cur][grp][st * 16u + tig * 4u]);
                const unsigned long long b1 =
                    *reinterpret_cast<const unsigned long long*>(&sm.kv.sk_h[cur][grp + 8u][st * 16u + tig * 4u]);
                mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
            }

            float t0m = -INFINITY;
            float t1m = -INFINITY;
            const bool full_in = (tile_k0 >= my_kmin && tile_k0 + 15u <= my_qpos);
            #pragma unroll
            for (uint32_t k2 = 0; k2 < 2u; ++k2) {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    bool in = full_in;
                    if (!full_in) {
                        const uint32_t key = tile_k0 + k2 * 8u + 2u * tig + (i & 1u);
                        in = (key >= my_kmin && key <= my_qpos);
                    }
                    const float v = in ? (sc[k2][i] * kq_scale_log2) : -INFINITY;
                    sc[k2][i] = v;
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
            for (uint32_t k2 = 0; k2 < 2u; ++k2) {
                float pr[4];
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const float mx = (i < 2u) ? m0 : m1;
                    pr[i] = (sc[k2][i] == -INFINITY) ? 0.0f : fast_exp2f(sc[k2][i] - mx);
                }
                l0 += pr[0] + pr[1];
                l1 += pr[2] + pr[3];
                ph[k2 * 2u] = pack_h2(pr[0], pr[1]);
                ph[k2 * 2u + 1u] = pack_h2(pr[2], pr[3]);
            }
            #pragma unroll
            for (uint32_t oc = 0; oc < 16u; ++oc) {
                const unsigned long long bv =
                    *reinterpret_cast<const unsigned long long*>(&sm.kv.sv_h[cur][oc * 8u + grp][tig * 4u]);
                mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(bv), static_cast<uint32_t>(bv >> 32));
            }
        }

        if (more) {
            cp_async_wait_all();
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

    const uint32_t h0 = c * 16u + grp;
    const uint32_t h1 = c * 16u + grp + 8u;
    if (n_split > 1u) {
        constexpr uint32_t kPartRow = 132u;
        float* part_tok = a.part
            + ((static_cast<uint64_t>(my_t) * a.n_kv_heads + c) * n_split + split_idx) * (16u * kPartRow);
        float* p0 = part_tok + grp * kPartRow;
        float* p1 = part_tok + (grp + 8u) * kPartRow;
        #pragma unroll
        for (uint32_t oc = 0; oc < 16u; ++oc) {
            *reinterpret_cast<float2*>(p0 + oc * 8u + 2u * tig) = make_float2(o[oc][0], o[oc][1]);
            *reinterpret_cast<float2*>(p1 + oc * 8u + 2u * tig) = make_float2(o[oc][2], o[oc][3]);
        }
        if (tig == 0u) {
            p0[128] = m0;
            p0[129] = l0;
            p1[128] = m1;
            p1[129] = l1;
        }
        return;
    }

    const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    const bool has_gate = a.gate_off != 0xFFFFFFFFu;
    const uint64_t out0 = (static_cast<uint64_t>(my_t) * a.n_heads + h0) * hd;
    const uint64_t out1 = (static_cast<uint64_t>(my_t) * a.n_heads + h1) * hd;
    const uint64_t g0 = static_cast<uint64_t>(my_t) * a.y_stride + a.gate_off + h0 * hd;
    const uint64_t g1 = static_cast<uint64_t>(my_t) * a.y_stride + a.gate_off + h1 * hd;
    #pragma unroll
    for (uint32_t oc = 0; oc < 16u; ++oc) {
        const uint32_t d0 = oc * 8u + 2u * tig;
        float r00 = o[oc][0] * inv_l0;
        float r01 = o[oc][1] * inv_l0;
        float r10 = o[oc][2] * inv_l1;
        float r11 = o[oc][3] * inv_l1;
        if (has_gate) {
            r00 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g0 + d0));
            r01 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g0 + d0 + 1u));
            r10 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g1 + d0));
            r11 *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g1 + d0 + 1u));
        }
        *reinterpret_cast<float2*>(a.out + out0 + d0) = make_float2(r00, r01);
        *reinterpret_cast<float2*>(a.out + out1 + d0) = make_float2(r10, r11);
    }
}

__global__ void __launch_bounds__(256) glm_prefill_gqa16_merge_kernel(GlmFastPrefillAttnArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t h_half = blockIdx.z; // 0 = heads 0..7, 1 = heads 8..15
    const uint32_t eff_ntok = a.st != nullptr ? min(a.n_tok, loopy_ld_act(&a.st->n_tok)) : a.n_tok;
    if (t >= eff_ntok) {
        return;
    }
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h_local = h_half * 8u + warp;
    const uint32_t h_abs = c * 16u + h_local;
    constexpr uint32_t hd = 128u;
    constexpr uint32_t kPartRow = 132u;
    const float* part_base = a.part
        + (static_cast<uint64_t>(t) * a.n_kv_heads + c) * a.n_split * (16u * kPartRow);
    const uint32_t d0 = lane * 4u;
    const uint32_t row_off = h_local * kPartRow;

    float gm = -INFINITY;
    for (uint32_t s = 0; s < a.n_split; ++s) {
        gm = fmaxf(gm, loopy_ld_act(part_base + s * (16u * kPartRow) + row_off + 128u));
    }
    float lsum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < a.n_split; ++s) {
        const float* ps = part_base + s * (16u * kPartRow) + row_off;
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
    if (a.gate_off != 0xFFFFFFFFu) {
        const uint64_t g_at = static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h_abs * hd + d0;
        acc.x *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 0u));
        acc.y *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 1u));
        acc.z *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 2u));
        acc.w *= glm_sigmoidf(glm_ld_parts(a.y, a.y_seg_stride, a.y_seg, g_at + 3u));
    }
    *reinterpret_cast<float4*>(a.out + (static_cast<uint64_t>(t) * a.n_heads + h_abs) * hd + d0) = acc;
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
    GLM_PDL_GEMM_WAIT();
    if (g0 >= g1) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4;
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* codes_base = glm_pdl_barrier(a.codes);
    const int32_t* gsum_base = glm_pdl_barrier(a.gsum);
    const int8_t* src0 = codes_base + static_cast<uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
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
                gsum_base + static_cast<uint64_t>(tok0 + threadIdx.x) * a.gsum_stride + g);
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
    GLM_PDL_GEMM_EPILOGUE();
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
    GLM_PDL_GEMM_WAIT();
    if (g0 >= g1) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4; // 0..15 (16 tokens = 2 octets per j iteration)
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* codes_base = glm_pdl_barrier(a.codes);
    const int32_t* gsum_base = glm_pdl_barrier(a.gsum);
    const int8_t* src0 = codes_base + static_cast<uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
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
                gsum_base + static_cast<uint64_t>(tok0 + threadIdx.x) * a.gsum_stride + g);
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
    GLM_PDL_GEMM_EPILOGUE();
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

// 6-Warp Intra-CTA Split-K G256 W4A8 INT8 Tensor-Core GEMM (`M = 1..32`, `sm_80..sm_120`):
// Pre-seeds `-8 * gsum` directly into `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` accumulators,
// streams weights via `__ldcs` (`L2::evict_first`) with double-buffered register prefetch, reduces
// all `KWARPS = 6` K-splits inside 3..12 KiB shared memory (`0` global FP32 Split-K partials!),
// and saturates all SMs on RTX 3090 / 4090 / A800 / H800 / 5090 GGUF Q4_K decode & tree verification!
template <int NTG, int KWARPS>
__global__ void __launch_bounds__(KWARPS * 32, 2) glm_gemm_g256_intrak_s8_kernel(GlmFastGemmArgs a) {
    __shared__ float sm_red[KWARPS][16][8 * NTG];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t rt = blockIdx.y;

    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(warp) * a.n_groups / static_cast<uint32_t>(KWARPS));
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(warp + 1u) * a.n_groups / static_cast<uint32_t>(KWARPS));
    const bool live = rt < a.n_rt && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTile;

    // Prefetch first static weight tile before PDL wait so weight latency hides behind producer epilogue.
    uint4 wn[4] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wn[i] = __ldcs(wp + i);
        }
        gn = __ldcs(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    }
    GLM_PDL_GEMM_WAIT();
    if (rt >= a.n_rt) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const int8_t* codes_base = glm_pdl_barrier(a.codes);
    const int32_t* gsum_base = glm_pdl_barrier(a.gsum);
    const float* scale_base = glm_pdl_barrier(a.scale);

    float acc[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f;
        acc[tg][1] = 0.0f;
        acc[tg][2] = 0.0f;
        acc[tg][3] = 0.0f;
    }

    for (uint32_t g = g0; g < g1; ++g, tp += kTile) {
        const uint4 w[4] = {wn[0], wn[1], wn[2], wn[3]};
        const float4 gt = gn;
        if (g + 1u < g1) {
            const uint4* wp = reinterpret_cast<const uint4*>(tp + kTile + lane * 64u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                wn[i] = __ldcs(wp + i);
            }
            gn = __ldcs(reinterpret_cast<const float4*>(tp + kTile + 2048u + grp * 16u));
        }

        int32_t gs[NTG][2];
        int32_t c_tg[NTG][4];
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
            const int32_t sa = ta < a.n_tok ? loopy_ld_act(gsum_base + static_cast<uint64_t>(ta) * a.gsum_stride + g) : 0;
            const int32_t sb = (ta + 1u) < a.n_tok ? loopy_ld_act(gsum_base + static_cast<uint64_t>(ta + 1u) * a.gsum_stride + g) : 0;
            gs[tg][0] = sa;
            gs[tg][1] = sb;
            // Pre-seed `-8 * gsum` zero-point sum directly into Tensor Core s32 accumulators (`0` extra ALU ops)!
            c_tg[tg][0] = -8 * sa;
            c_tg[tg][1] = -8 * sb;
            c_tg[tg][2] = -8 * sa;
            c_tg[tg][3] = -8 * sb;
        }

        #pragma unroll
        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[NTG][2];
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t tok = static_cast<uint32_t>(tg) * 8u + grp;
                if (tok < a.n_tok) {
                    const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                    bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(codes_base + at));
                    bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(codes_base + at + 16u));
                } else {
                    bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                    bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                const uint32_t s = hb * 4u + s4;
                const uint4 wv = w[s >> 1];
                const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                const uint32_t av[4] = {spread4(lo), spread4(lo >> 16), spread4(hi), spread4(hi >> 16)};
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint4 bv = bq[tg][s4 >> 1];
                    mma_s8(c_tg[tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                }
            }
        }

        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            const float sa_f = static_cast<float>(gs[tg][0]);
            const float sb_f = static_cast<float>(gs[tg][1]);
            acc[tg][0] = fmaf(gt.x, static_cast<float>(c_tg[tg][0]), fmaf(gt.y, sa_f, acc[tg][0]));
            acc[tg][1] = fmaf(gt.x, static_cast<float>(c_tg[tg][1]), fmaf(gt.y, sb_f, acc[tg][1]));
            acc[tg][2] = fmaf(gt.z, static_cast<float>(c_tg[tg][2]), fmaf(gt.w, sa_f, acc[tg][2]));
            acc[tg][3] = fmaf(gt.z, static_cast<float>(c_tg[tg][3]), fmaf(gt.w, sb_f, acc[tg][3]));
        }
    }

    GLM_PDL_GEMM_EPILOGUE();
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        const uint32_t ta_l = static_cast<uint32_t>(tg) * 8u + 2u * tig;
        sm_red[warp][grp][ta_l] = acc[tg][0];
        sm_red[warp][grp][ta_l + 1u] = acc[tg][1];
        sm_red[warp][grp + 8u][ta_l] = acc[tg][2];
        sm_red[warp][grp + 8u][ta_l + 1u] = acc[tg][3];
    }
    __syncthreads();

    constexpr uint32_t kTotalOut = 16u * 8u * static_cast<uint32_t>(NTG);
    for (uint32_t idx = tid; idx < kTotalOut; idx += static_cast<uint32_t>(KWARPS) * 32u) {
        const uint32_t row = idx / (8u * static_cast<uint32_t>(NTG));
        const uint32_t tok = idx - row * (8u * static_cast<uint32_t>(NTG));
        if (tok < a.n_tok) {
            float sum = sm_red[0][row][tok];
            #pragma unroll
            for (int w = 1; w < KWARPS; ++w) {
                sum += sm_red[w][row][tok];
            }
            a.out[static_cast<uint64_t>(tok) * a.out_stride + rt * 16u + row] =
                sum * loopy_ld_act(scale_base + tok);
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
    GLM_PDL_GEMM_WAIT();
    if (g0 >= g1) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint32_t ch = tid & 15u;
    const uint32_t tl0 = tid >> 4;
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* codes_base = glm_pdl_barrier(a.codes);
    const int32_t* gsum64_base = glm_pdl_barrier(a.gsum64);
    const int8_t* src0 = codes_base + static_cast<uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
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
                gsum64_base + (static_cast<uint64_t>(tok0 + tid) * a.gsum_stride + g) * 4u);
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
    GLM_PDL_GEMM_EPILOGUE();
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

__device__ __forceinline__ void fast_st8_bf16(uint16_t* p, const float v[8]) {
    const uint32_t w0 = static_cast<uint32_t>(f32_to_bf16_rn(v[0])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[1])) << 16);
    const uint32_t w1 = static_cast<uint32_t>(f32_to_bf16_rn(v[2])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[3])) << 16);
    const uint32_t w2 = static_cast<uint32_t>(f32_to_bf16_rn(v[4])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[5])) << 16);
    const uint32_t w3 = static_cast<uint32_t>(f32_to_bf16_rn(v[6])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[7])) << 16);
    *reinterpret_cast<uint4*>(p) = make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ void fast_ld8_bf16_act(const uint16_t* p, float o[8]) {
    const uint4 w = loopy_ld_act(reinterpret_cast<const uint4*>(p));
    o[0] = bf16_to_f32_fast(static_cast<uint16_t>(w.x & 0xFFFFu));
    o[1] = bf16_to_f32_fast(static_cast<uint16_t>(w.x >> 16));
    o[2] = bf16_to_f32_fast(static_cast<uint16_t>(w.y & 0xFFFFu));
    o[3] = bf16_to_f32_fast(static_cast<uint16_t>(w.y >> 16));
    o[4] = bf16_to_f32_fast(static_cast<uint16_t>(w.z & 0xFFFFu));
    o[5] = bf16_to_f32_fast(static_cast<uint16_t>(w.z >> 16));
    o[6] = bf16_to_f32_fast(static_cast<uint16_t>(w.w & 0xFFFFu));
    o[7] = bf16_to_f32_fast(static_cast<uint16_t>(w.w >> 16));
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

    const uint32_t n_valid_tok = a.st != nullptr ? loopy_ld_act(&a.st->n_tok) : 0xFFFFFFFFu;
    const bool can_tap = (a.tap_out_bf16 != nullptr) && (t < n_valid_tok);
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
                if (can_tap) {
                    fast_st8_bf16(a.tap_out_bf16 + static_cast<uint64_t>(t) * a.tap_stride + e0, reg[it]);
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
                if (can_tap) {
                    fast_st8_bf16(a.tap_out_bf16 + static_cast<uint64_t>(t) * a.tap_stride + e0, reg[it]);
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

// 13-Warp (`416`-Thread, `6656 = 416 x 16`) 1-Pass Register-Resident Sandwich Post-Norm + Residual
// + BF16 Tap + Pre-Norm + 1-Block-Per-Thread NVFP4 Quantizer (`52 B` shared memory, up to 3 CTAs/SM).
__device__ __forceinline__ float block_sum_416(float v, float* red13) {
    v = glm_warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        red13[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red13[0];
    #pragma unroll
    for (uint32_t w = 1; w < 13u; ++w) {
        s += red13[w];
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max_416(float v, float* red13) {
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    if ((threadIdx.x & 31u) == 0u) {
        red13[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red13[0];
    #pragma unroll
    for (uint32_t w = 1; w < 13u; ++w) {
        s = fmaxf(s, red13[w]);
    }
    __syncthreads();
    return s;
}

template <bool TWO_A>
__global__ void __launch_bounds__(416, 3) glm_sandwich_6656_nvfp4_kernel(GlmFastVecNvfp4Args a) {
    __shared__ float red[13];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e0 = tid * 16u;
    constexpr float kInv6656 = 1.0f / 6656.0f;

    const bool has_raw = (a.raw != nullptr);
    const bool post = has_raw && (a.post_gamma != nullptr);
    float raw_v[16];
    float inv_raw = 1.0f;
    if (has_raw) {
        fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, raw_v);
        fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0 + 8u, raw_v + 8);
        if (post) {
            float ss_raw = 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) {
                ss_raw += raw_v[j] * raw_v[j];
            }
            ss_raw = block_sum_416(ss_raw, red);
            inv_raw = rsqrtf(ss_raw * kInv6656 + a.post_eps);
        }
    }

    float v[16];
    if (a.res != nullptr) {
        fast_ld8_act(a.res + static_cast<uint64_t>(t) * 6656ull + e0, v);
        fast_ld8_act(a.res + static_cast<uint64_t>(t) * 6656ull + e0 + 8u, v + 8);
    } else {
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] = 0.0f;
        }
    }
    if (post) {
        float pg[16];
        fast_ld8_w(a.post_gamma + e0, pg);
        fast_ld8_w(a.post_gamma + e0 + 8u, pg + 8);
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] = fmaf(raw_v[j] * inv_raw, pg[j], v[j]);
        }
    } else if (has_raw) {
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] += raw_v[j];
        }
    }

    if (a.x_out != nullptr) {
        fast_st8(a.x_out + static_cast<uint64_t>(t) * 6656ull + e0, v);
        fast_st8(a.x_out + static_cast<uint64_t>(t) * 6656ull + e0 + 8u, v + 8);
    }
    if (a.tap_out_bf16 != nullptr) {
        const uint32_t n_valid = a.st != nullptr ? loopy_ld_act(&a.st->n_tok) : 0xFFFFFFFFu;
        if (t < n_valid) {
            fast_st8_bf16(a.tap_out_bf16 + static_cast<uint64_t>(t) * a.tap_stride + e0, v);
            fast_st8_bf16(a.tap_out_bf16 + static_cast<uint64_t>(t) * a.tap_stride + e0 + 8u, v + 8);
        }
    }

    if (a.gamma != nullptr) {
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            ss += v[j] * v[j];
        }
        ss = block_sum_416(ss, red);
        const float inv_v = rsqrtf(ss * kInv6656 + a.eps);
        float gm[16];
        fast_ld8_w(a.gamma + e0, gm);
        fast_ld8_w(a.gamma + e0 + 8u, gm + 8);
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] = v[j] * inv_v * gm[j];
        }
    }
    if (a.h_out != nullptr) {
        fast_st8(a.h_out + static_cast<uint64_t>(t) * 6656ull + e0, v);
        fast_st8(a.h_out + static_cast<uint64_t>(t) * 6656ull + e0 + 8u, v + 8);
    }

    // Exact 16-element UE4M3 block max in registers (zero intra-block shuffle needed!).
    float bmax = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        bmax = fmaxf(bmax, fabsf(v[j]));
    }
    const float row_max = block_max_416(bmax, red);
    const float G = row_max > 0.0f ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float g6 = G * 6.0f;
    const float inv_G = G > 0.0f ? (1.0f / G) : 0.0f;
    if (tid == 0u) {
        a.gscale[t] = G;
    }

    const uint32_t g = 2u * warp + (lane >> 4);
    const uint32_t sub16 = lane & 15u;
    const uint32_t m = sub16 >> 2;
    const uint32_t q_sub = sub16 & 3u;

    if (a.usum != nullptr) {
        float gsum_f = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            gsum_f += v[j];
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            gsum_f += __shfl_xor_sync(0xFFFFFFFFu, gsum_f, o);
        }
        if (sub16 == 0u) {
            a.usum[static_cast<uint64_t>(t) * a.group_stride + g] = gsum_f * inv_G;
        }
    }

    const uint32_t sc1 = G > 0.0f ? fp4_ue4m3_up(bmax / g6) : 0u;
    const float S1 = fp4_ue4m3_val(sc1) * G;
    const float inv_S1 = S1 > 0.0f ? (1.0f / S1) : 0.0f;

    uint32_t lo8 = 0u, hi8 = 0u;
    float r[16];
    float rmax = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; j += 2u) {
        const uint32_t b_lo = S1 > 0.0f ? fp4_e2m1x2_code(v[j] * inv_S1, v[j + 1u] * inv_S1) : 0u;
        const uint32_t b_hi = S1 > 0.0f ? fp4_e2m1x2_code(v[8u + j] * inv_S1, v[9u + j] * inv_S1) : 0u;
        lo8 |= b_lo << (4u * j);
        hi8 |= b_hi << (4u * j);
        if constexpr (TWO_A) {
            r[j] = v[j] - fp4_e2m1_val(b_lo & 0xFu) * S1;
            r[j + 1u] = v[j + 1u] - fp4_e2m1_val((b_lo >> 4) & 0xFu) * S1;
            r[8u + j] = v[8u + j] - fp4_e2m1_val(b_hi & 0xFu) * S1;
            r[9u + j] = v[9u + j] - fp4_e2m1_val((b_hi >> 4) & 0xFu) * S1;
            rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(r[j]), fabsf(r[j + 1u])), fmaxf(fabsf(r[8u + j]), fabsf(r[9u + j]))));
        }
    }

    const uint64_t q_base = (static_cast<uint64_t>(t) * a.group_stride + g) * 16u + m * 4u;
    const uint32_t mate_lo1 = __shfl_xor_sync(0xFFFFFFFFu, lo8, 2);
    const uint32_t mate_hi1 = __shfl_xor_sync(0xFFFFFFFFu, hi8, 2);
    if (q_sub == 0u) a.q1[q_base + 0u] = make_uint2(lo8, mate_lo1);
    if (q_sub == 1u) a.q1[q_base + 2u] = make_uint2(lo8, mate_lo1);
    if (q_sub == 2u) a.q1[q_base + 1u] = make_uint2(mate_hi1, hi8);
    if (q_sub == 3u) a.q1[q_base + 3u] = make_uint2(mate_hi1, hi8);

    const uint32_t s1_01 = sc1 | (__shfl_xor_sync(0xFFFFFFFFu, sc1, 1) << 8);
    const uint32_t s1_all = s1_01 | (__shfl_xor_sync(0xFFFFFFFFu, s1_01, 2) << 16);
    if (q_sub == 0u) {
        a.sf1[(static_cast<uint64_t>(t) * a.group_stride + g) * 4u + m] = s1_all;
    }

    if constexpr (TWO_A) {
        const uint32_t sc2 = G > 0.0f ? fp4_ue4m3_up(rmax / g6) : 0u;
        const float S2 = fp4_ue4m3_val(sc2) * G;
        const float inv_S2 = S2 > 0.0f ? (1.0f / S2) : 0.0f;
        uint32_t lo8_2 = 0u, hi8_2 = 0u;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; j += 2u) {
            const uint32_t b_lo = S2 > 0.0f ? fp4_e2m1x2_code(r[j] * inv_S2, r[j + 1u] * inv_S2) : 0u;
            const uint32_t b_hi = S2 > 0.0f ? fp4_e2m1x2_code(r[8u + j] * inv_S2, r[9u + j] * inv_S2) : 0u;
            lo8_2 |= b_lo << (4u * j);
            hi8_2 |= b_hi << (4u * j);
        }
        const uint32_t mate_lo2 = __shfl_xor_sync(0xFFFFFFFFu, lo8_2, 2);
        const uint32_t mate_hi2 = __shfl_xor_sync(0xFFFFFFFFu, hi8_2, 2);
        if (q_sub == 0u) a.q2[q_base + 0u] = make_uint2(lo8_2, mate_lo2);
        if (q_sub == 1u) a.q2[q_base + 2u] = make_uint2(lo8_2, mate_lo2);
        if (q_sub == 2u) a.q2[q_base + 1u] = make_uint2(mate_hi2, hi8_2);
        if (q_sub == 3u) a.q2[q_base + 3u] = make_uint2(mate_hi2, hi8_2);

        const uint32_t s2_01 = sc2 | (__shfl_xor_sync(0xFFFFFFFFu, sc2, 1) << 8);
        const uint32_t s2_all = s2_01 | (__shfl_xor_sync(0xFFFFFFFFu, s2_01, 2) << 16);
        if (q_sub == 0u) {
            a.sf2[(static_cast<uint64_t>(t) * a.group_stride + g) * 4u + m] = s2_all;
        }
    }
}

// 13-Warp (`416`-Thread, `6656 = 416 x 16`) Fused Dynamic 2-Tap Block Conv + Residual + RMSNorm
// (+ Optional NVFP4 Quantizer & Dead-Row-0 Skip on final DFlash-2 layer 4 before LM head).
template <bool TWO_A, bool DO_QUANT>
__global__ void __launch_bounds__(416, 3) glm_sandwich_6656_conv_nvfp4_kernel(GlmFastVecNvfp4Args a) {
    __shared__ float red[13];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    if (t < a.skip_tok_below) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e0 = tid * 16u;
    constexpr float kInv6656 = 1.0f / 6656.0f;

    const bool has_raw = (a.raw != nullptr);
    const bool conv = has_raw && (a.conv_dyn != nullptr);
    const bool post = has_raw && !conv && (a.post_gamma != nullptr);

    float raw_v[16];
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        raw_v[j] = 0.0f;
    }
    float inv_raw = 1.0f;
    if (conv) {
        const uint32_t proj = 2u * a.conv_kernel * a.conv_groups;
        const uint32_t t_local = a.conv_block != 0u ? (t % a.conv_block) : t;
        const bool uniform_grp = (a.conv_gs >= 16u) && ((a.conv_gs & 15u) == 0u);
        for (uint32_t tap = 0; tap < a.conv_kernel && tap <= t_local; ++tap) {
            const uint32_t slot = a.conv_side * a.conv_kernel + tap;
            float x_tap[16];
            float b_tap[16];
            fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t - tap) * a.raw_stride + e0, x_tap);
            fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t - tap) * a.raw_stride + e0 + 8u, x_tap + 8);
            fast_ld8_w(a.conv_base + static_cast<uint64_t>(slot) * 6656ull + e0, b_tap);
            fast_ld8_w(a.conv_base + static_cast<uint64_t>(slot) * 6656ull + e0 + 8u, b_tap + 8);
            if (uniform_grp) {
                const float dyn_w = loopy_ld_act(
                    a.conv_dyn + static_cast<uint64_t>(t) * proj + slot * a.conv_groups + e0 / a.conv_gs);
                #pragma unroll
                for (uint32_t j = 0; j < 16u; ++j) {
                    raw_v[j] = fmaf(dyn_w + b_tap[j], x_tap[j], raw_v[j]);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < 16u; ++j) {
                    const float dyn_w = loopy_ld_act(
                        a.conv_dyn + static_cast<uint64_t>(t) * proj + slot * a.conv_groups + (e0 + j) / a.conv_gs);
                    raw_v[j] = fmaf(dyn_w + b_tap[j], x_tap[j], raw_v[j]);
                }
            }
        }
    } else if (has_raw) {
        fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, raw_v);
        fast_ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0 + 8u, raw_v + 8);
        if (post) {
            float ss_raw = 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) {
                ss_raw += raw_v[j] * raw_v[j];
            }
            ss_raw = block_sum_416(ss_raw, red);
            inv_raw = rsqrtf(ss_raw * kInv6656 + a.post_eps);
        }
    }

    float v[16];
    if (a.res != nullptr) {
        fast_ld8_act(a.res + static_cast<uint64_t>(t) * 6656ull + e0, v);
        fast_ld8_act(a.res + static_cast<uint64_t>(t) * 6656ull + e0 + 8u, v + 8);
    } else {
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] = 0.0f;
        }
    }
    if (post) {
        float pg[16];
        fast_ld8_w(a.post_gamma + e0, pg);
        fast_ld8_w(a.post_gamma + e0 + 8u, pg + 8);
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] = fmaf(raw_v[j] * inv_raw, pg[j], v[j]);
        }
    } else if (has_raw) {
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] += raw_v[j];
        }
    }

    if (a.x_out != nullptr) {
        fast_st8(a.x_out + static_cast<uint64_t>(t) * 6656ull + e0, v);
        fast_st8(a.x_out + static_cast<uint64_t>(t) * 6656ull + e0 + 8u, v + 8);
    }
    if (a.tap_out_bf16 != nullptr) {
        const uint32_t n_valid = a.st != nullptr ? loopy_ld_act(&a.st->n_tok) : 0xFFFFFFFFu;
        if (t < n_valid) {
            fast_st8_bf16(a.tap_out_bf16 + static_cast<uint64_t>(t) * a.tap_stride + e0, v);
            fast_st8_bf16(a.tap_out_bf16 + static_cast<uint64_t>(t) * a.tap_stride + e0 + 8u, v + 8);
        }
    }

    if (a.gamma != nullptr) {
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            ss += v[j] * v[j];
        }
        ss = block_sum_416(ss, red);
        const float inv_v = rsqrtf(ss * kInv6656 + a.eps);
        float gm[16];
        fast_ld8_w(a.gamma + e0, gm);
        fast_ld8_w(a.gamma + e0 + 8u, gm + 8);
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            v[j] = v[j] * inv_v * gm[j];
        }
    }
    if (a.h_out != nullptr) {
        fast_st8(a.h_out + static_cast<uint64_t>(t) * 6656ull + e0, v);
        fast_st8(a.h_out + static_cast<uint64_t>(t) * 6656ull + e0 + 8u, v + 8);
    }

    if constexpr (!DO_QUANT) {
        return;
    } else {
        if (t < a.quant_tok_off) {
            return;
        }
        const uint32_t tq = t - a.quant_tok_off;
        float bmax = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            bmax = fmaxf(bmax, fabsf(v[j]));
        }
        const float row_max = block_max_416(bmax, red);
        const float G = row_max > 0.0f ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
        const float g6 = G * 6.0f;
        const float inv_G = G > 0.0f ? (1.0f / G) : 0.0f;
        if (tid == 0u) {
            a.gscale[tq] = G;
        }

        const uint32_t g = 2u * warp + (lane >> 4);
        const uint32_t sub16 = lane & 15u;
        const uint32_t m = sub16 >> 2;
        const uint32_t q_sub = sub16 & 3u;

        if (a.usum != nullptr) {
            float gsum_f = 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) {
                gsum_f += v[j];
            }
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                gsum_f += __shfl_xor_sync(0xFFFFFFFFu, gsum_f, o);
            }
            if (sub16 == 0u) {
                a.usum[static_cast<uint64_t>(tq) * a.group_stride + g] = gsum_f * inv_G;
            }
        }

        const uint32_t sc1 = G > 0.0f ? fp4_ue4m3_up(bmax / g6) : 0u;
        const float S1 = fp4_ue4m3_val(sc1) * G;
        const float inv_S1 = S1 > 0.0f ? (1.0f / S1) : 0.0f;

        uint32_t lo8 = 0u, hi8 = 0u;
        float r[16];
        float rmax = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; j += 2u) {
            const uint32_t b_lo = S1 > 0.0f ? fp4_e2m1x2_code(v[j] * inv_S1, v[j + 1u] * inv_S1) : 0u;
            const uint32_t b_hi = S1 > 0.0f ? fp4_e2m1x2_code(v[8u + j] * inv_S1, v[9u + j] * inv_S1) : 0u;
            lo8 |= b_lo << (4u * j);
            hi8 |= b_hi << (4u * j);
            if constexpr (TWO_A) {
                r[j] = v[j] - fp4_e2m1_val(b_lo & 0xFu) * S1;
                r[j + 1u] = v[j + 1u] - fp4_e2m1_val((b_lo >> 4) & 0xFu) * S1;
                r[8u + j] = v[8u + j] - fp4_e2m1_val(b_hi & 0xFu) * S1;
                r[9u + j] = v[9u + j] - fp4_e2m1_val((b_hi >> 4) & 0xFu) * S1;
                rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(r[j]), fabsf(r[j + 1u])), fmaxf(fabsf(r[8u + j]), fabsf(r[9u + j]))));
            }
        }

        const uint64_t q_base = (static_cast<uint64_t>(tq) * a.group_stride + g) * 16u + m * 4u;
        const uint32_t mate_lo1 = __shfl_xor_sync(0xFFFFFFFFu, lo8, 2);
        const uint32_t mate_hi1 = __shfl_xor_sync(0xFFFFFFFFu, hi8, 2);
        if (q_sub == 0u) a.q1[q_base + 0u] = make_uint2(lo8, mate_lo1);
        if (q_sub == 1u) a.q1[q_base + 2u] = make_uint2(lo8, mate_lo1);
        if (q_sub == 2u) a.q1[q_base + 1u] = make_uint2(mate_hi1, hi8);
        if (q_sub == 3u) a.q1[q_base + 3u] = make_uint2(mate_hi1, hi8);

        const uint32_t s1_01 = sc1 | (__shfl_xor_sync(0xFFFFFFFFu, sc1, 1) << 8);
        const uint32_t s1_all = s1_01 | (__shfl_xor_sync(0xFFFFFFFFu, s1_01, 2) << 16);
        if (q_sub == 0u) {
            a.sf1[(static_cast<uint64_t>(tq) * a.group_stride + g) * 4u + m] = s1_all;
        }

        if constexpr (TWO_A) {
            const uint32_t sc2 = G > 0.0f ? fp4_ue4m3_up(rmax / g6) : 0u;
            const float S2 = fp4_ue4m3_val(sc2) * G;
            const float inv_S2 = S2 > 0.0f ? (1.0f / S2) : 0.0f;
            uint32_t lo8_2 = 0u, hi8_2 = 0u;
            #pragma unroll
            for (uint32_t j = 0; j < 8u; j += 2u) {
                const uint32_t b_lo = S2 > 0.0f ? fp4_e2m1x2_code(r[j] * inv_S2, r[j + 1u] * inv_S2) : 0u;
                const uint32_t b_hi = S2 > 0.0f ? fp4_e2m1x2_code(r[8u + j] * inv_S2, r[9u + j] * inv_S2) : 0u;
                lo8_2 |= b_lo << (4u * j);
                hi8_2 |= b_hi << (4u * j);
            }
            const uint32_t mate_lo2 = __shfl_xor_sync(0xFFFFFFFFu, lo8_2, 2);
            const uint32_t mate_hi2 = __shfl_xor_sync(0xFFFFFFFFu, hi8_2, 2);
            if (q_sub == 0u) a.q2[q_base + 0u] = make_uint2(lo8_2, mate_lo2);
            if (q_sub == 1u) a.q2[q_base + 2u] = make_uint2(lo8_2, mate_lo2);
            if (q_sub == 2u) a.q2[q_base + 1u] = make_uint2(mate_hi2, hi8_2);
            if (q_sub == 3u) a.q2[q_base + 3u] = make_uint2(mate_hi2, hi8_2);

            const uint32_t s2_01 = sc2 | (__shfl_xor_sync(0xFFFFFFFFu, sc2, 1) << 8);
            const uint32_t s2_all = s2_01 | (__shfl_xor_sync(0xFFFFFFFFu, s2_01, 2) << 16);
            if (q_sub == 0u) {
                a.sf2[(static_cast<uint64_t>(tq) * a.group_stride + g) * 4u + m] = s2_all;
            }
        }
    }
}

// High-throughput BF16 -> NVFP4 activation quantizer:
// - When `a.amax_u32 != nullptr` (after Fused Paired Gate+Up+SwiGLU): 1-pass L2-resident quantizer
//   reading pre-accumulated `amax_u32[t]` directly and resetting it to `0` for the next layer!
// - When `a.amax_u32 == nullptr` (BF16 DFlash-2 tap ingestion `fc_in = 33,280`): streaming BF16
//   quantizer with zero `f->wide` global staging!
__global__ void __launch_bounds__(1024) glm_quant_bf16_nvfp4_kernel(GlmNvfp4QuantBf16Args a) {
    __shared__ float red[32];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (a.st != nullptr && loopy_ld_act(&a.st->tok_slot[t]) == 0xFFFFFFFFu) {
        if (tid == 0u) {
            a.gscale[t] = 0.0f;
            if (a.amax_u32 != nullptr) {
                a.amax_u32[t] = 0u;
            }
        }
        const float zero_v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t g = warp; g < a.n_groups; g += 32u) {
            fast_quant_group_nvfp4(
                zero_v, t, g, lane, 0.0f, 0.0f, 0.0f, a.group_stride, a.two_term,
                a.q1, a.q2, a.sf1, a.sf2, a.usum);
        }
        return;
    }
    const uint32_t src_t = a.src_row_map != nullptr ? loopy_ld_act(a.src_row_map + t) : t;
    const uint16_t* h = a.h_bf16 + static_cast<uint64_t>(src_t) * a.k;

    if (a.amax_u32 != nullptr) {
        const float row_max = __uint_as_float(loopy_ld_act(a.amax_u32 + t));
        __syncthreads();
        if (tid == 0u) {
            a.amax_u32[t] = 0u;
            a.gscale[t] = row_max > 0.0f ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
        }
        const float G = row_max > 0.0f ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
        const float g6 = G * 6.0f;
        const float inv_G = G > 0.0f ? (1.0f / G) : 0.0f;
        for (uint32_t g = warp; g < a.n_groups; g += 32u) {
            float v[8];
            fast_ld8_bf16_act(h + g * 256u + lane * 8u, v);
            fast_quant_group_nvfp4(
                v, t, g, lane, G, g6, inv_G, a.group_stride, a.two_term,
                a.q1, a.q2, a.sf1, a.sf2, a.usum);
        }
        return;
    }

    float amax = 0.0f;
    for (uint32_t g = warp; g < a.n_groups; g += 32u) {
        float v[8];
        fast_ld8_bf16_act(h + g * 256u + lane * 8u, v);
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
        fast_ld8_bf16_act(h + g * 256u + lane * 8u, v);
        fast_quant_group_nvfp4(
            v, t, g, lane, G, g6, inv_G, a.group_stride, a.two_term,
            a.q1, a.q2, a.sf1, a.sf2, a.usum);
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
    GLM_PDL_GEMM_WAIT();
    if (g0 >= g1) {
        GLM_PDL_GEMM_EPILOGUE();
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

    GLM_PDL_GEMM_EPILOGUE();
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
    GLM_PDL_GEMM_WAIT();
    if (g0 >= g1) {
        GLM_PDL_GEMM_EPILOGUE();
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

    GLM_PDL_GEMM_EPILOGUE();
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
        GLM_PDL_GEMM_WAIT();
        GLM_PDL_GEMM_EPILOGUE();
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
    GLM_PDL_GEMM_WAIT();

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

    GLM_PDL_GEMM_EPILOGUE();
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

// 6-Warp Intra-CTA Split-K Small/Medium-M (`M = 1..48`, `NTG in {1, 2, 3, 4, 6}`) Blackwell `sm_120a`
// `m16n8k64` Tensor-Core GEMM:
// - 1 CTA (`192` threads = `6` warps) owns 1 single 16-row tile `rt`, generating `416..1,344` CTAs
//   across all 170 SMs in 1 pass without global Split-K!
// - Streams read-only weight tiles via `__ldcs` (L1 bypass / streaming L2 eviction policy) while
//   keeping hot activations in L1/L2 via `loopy_ld_act`.
// - Fires `GLM_PDL_GEMM_EPILOGUE()` immediately after the K-loop and deterministically reduces the
//   6 warps inside `3..18 KiB` static shared memory (`0` global Split-K partial-sum traffic!).
template <int NTG, int KWARPS, bool NATIVE, bool TWO_W, bool TWO_A>
__global__ void __launch_bounds__(KWARPS * 32) glm_gemm_nvfp4_intrak_kernel(GlmNvfp4GemmArgs a) {
    __shared__ float sm_red[KWARPS][16][8 * NTG];
    constexpr uint32_t kTileStep = NATIVE ? GLM_NVFP4_TILE_BYTES : GLM_TILE_BYTES;
    constexpr uint32_t kSfa2 = 0x40404040u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t rt = blockIdx.y;
    if (rt >= a.n_rt) {
        GLM_PDL_GEMM_WAIT();
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(warp) * a.n_groups / static_cast<uint32_t>(KWARPS));
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(warp + 1u) * a.n_groups / static_cast<uint32_t>(KWARPS));
    const bool has_k = (g0 < g1);

    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTileStep;
    uint4 wn[4];
    uint4 sfa4 = make_uint4(0u, 0u, 0u, 0u);
    float2 w_gs = make_float2(0.0f, 0.0f);
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (has_k) {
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
    GLM_PDL_GEMM_WAIT();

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
        const float2 gs_cur = w_gs;
        const float4 gt = gn;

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

    GLM_PDL_GEMM_EPILOGUE();
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        const uint32_t ta = static_cast<uint32_t>(o) * 8u + 2u * tig;
        const uint32_t tb = ta + 1u;
        sm_red[warp][grp][ta] = acc[o][0];
        sm_red[warp][grp][tb] = acc[o][1];
        sm_red[warp][grp + 8u][ta] = acc[o][2];
        sm_red[warp][grp + 8u][tb] = acc[o][3];
    }
    __syncthreads();

    constexpr uint32_t kTotalOut = 16u * 8u * static_cast<uint32_t>(NTG);
    for (uint32_t idx = tid; idx < kTotalOut; idx += static_cast<uint32_t>(KWARPS) * 32u) {
        const uint32_t row = idx / (8u * static_cast<uint32_t>(NTG));
        const uint32_t tok = idx - row * (8u * static_cast<uint32_t>(NTG));
        if (tok < a.n_tok) {
            float sum = sm_red[0][row][tok];
            #pragma unroll
            for (int w = 1; w < KWARPS; ++w) {
                sum += sm_red[w][row][tok];
            }
            a.out[static_cast<uint64_t>(tok) * a.out_stride + rt * 16u + row] =
                sum * loopy_ld_act(a.gscale + tok);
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
        GLM_PDL_GEMM_WAIT();
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint8_t* tp_g = a.gu_tiles + static_cast<uint64_t>(rt) * a.n_groups * kTileStep;
    const uint8_t* tp_u = a.gu_tiles + static_cast<uint64_t>(rt + a.n_ff_rt) * a.n_groups * kTileStep;

    GLM_PDL_GEMM_WAIT();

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

    GLM_PDL_GEMM_EPILOGUE();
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
            const float v0 = g0 * glm_sigmoidf(g0) * u0;
            const float v2 = g2 * glm_sigmoidf(g2) * u2;
            if (a.out_bf16 != nullptr) {
                a.out_bf16[static_cast<uint64_t>(ta) * a.ff_dim + r0] = f32_to_bf16_rn(v0);
                a.out_bf16[static_cast<uint64_t>(ta) * a.ff_dim + r1] = f32_to_bf16_rn(v2);
                if (a.amax_u32 != nullptr) {
                    const float m_ta = fmaxf(fabsf(v0), fabsf(v2));
                    atomicMax(a.amax_u32 + ta, __float_as_uint(m_ta));
                }
            } else {
                a.out[static_cast<uint64_t>(ta) * a.ff_dim + r0] = v0;
                a.out[static_cast<uint64_t>(ta) * a.ff_dim + r1] = v2;
            }
        }
        if (tb < a.n_tok) {
            const float sc = loopy_ld_act(a.gscale + tb);
            const float g1 = ag[o][1] * sc, u1 = au[o][1] * sc;
            const float g3 = ag[o][3] * sc, u3 = au[o][3] * sc;
            const float v1 = g1 * glm_sigmoidf(g1) * u1;
            const float v3 = g3 * glm_sigmoidf(g3) * u3;
            if (a.out_bf16 != nullptr) {
                a.out_bf16[static_cast<uint64_t>(tb) * a.ff_dim + r0] = f32_to_bf16_rn(v1);
                a.out_bf16[static_cast<uint64_t>(tb) * a.ff_dim + r1] = f32_to_bf16_rn(v3);
                if (a.amax_u32 != nullptr) {
                    const float m_tb = fmaxf(fabsf(v1), fabsf(v3));
                    atomicMax(a.amax_u32 + tb, __float_as_uint(m_tb));
                }
            } else {
                a.out[static_cast<uint64_t>(tb) * a.ff_dim + r0] = v1;
                a.out[static_cast<uint64_t>(tb) * a.ff_dim + r1] = v3;
            }
        }
    }
}

template <int WM_OCT, bool NATIVE, bool TWO_W, bool TWO_A>
__global__ void __launch_bounds__(256, 2) glm_gemm_nvfp4_swiglu_2d_kernel(GlmNvfp4SwigluArgs a) {
    extern __shared__ __align__(128) uint8_t gsm[];
    glm_gemm_nvfp4_swiglu_2d_body<WM_OCT, NATIVE, TWO_W, TWO_A, false>(a, nullptr, gsm);
}

template <int WM_OCT, bool TWO_A>
__global__ void __launch_bounds__(256, 2) glm_gemm_nvfp4_swiglu_2d_tma_kernel(
    GlmNvfp4SwigluArgs a, const GLM_GRID_CONSTANT GlmCuTensorMap tmap
) {
    extern __shared__ __align__(128) uint8_t gsm[];
    glm_gemm_nvfp4_swiglu_2d_body<WM_OCT, true, false, TWO_A, true>(a, &tmap, gsm);
}

// ---------------------------------------------------------------------------------------------
// Wave-Balanced 2D Warp-Tiled (+ Optional sm_120a TMA) Native NVFP4 GEMM & Fused Gate+Up+SwiGLU
// ---------------------------------------------------------------------------------------------
//
// `256` threads = `8` warps arranged in a `WM(2) x WN(4)` 2D Warp Tile:
// - `BN = 128` output rows (`8` row-tiles; each `wn` warp owns `2` row-tiles = `32` rows)
// - `BM = 16 * WM_OCT` tokens (`WM_OCT = 4 -> BM = 64`; `WM_OCT = 2 -> BM = 32`)
// - `STAGES = TWO_A ? 2 : 3` multi-stage `cp.async` activation pipeline + cooperative 1-load-per-CTA
//   weight sharing in `w_smem` (or hardware `cp.async.bulk.tensor.2d` TMA when `USE_TMA == true`)
// - `acc[2][WM_OCT][4]` = `16..32` FP32 registers/thread (zero register spill, 2 CTAs/SM co-resident,
//   `208..544` CTAs filling 100% of all 170 SMs on RTX 5090 across `M = 32..512`!).

constexpr uint32_t kNv2dTileStride = 2432u; // 19 * 128 B (128-byte aligned for TMA)
constexpr uint32_t kNv2dWeightBytes = 8u * kNv2dTileStride; // 19,456 B

#define GLM_NV2D_ACT_SLAB(noct, two_a) ((noct) * ((two_a) ? 2304u : 1152u))
#define GLM_NV2D_SMEM_BYTES(wm_oct, two_a) \
    (kNv2dWeightBytes + ((two_a) ? 2u : 3u) * GLM_NV2D_ACT_SLAB(2u * (wm_oct), (two_a)) + 128u)

template <int WM_OCT, bool TWO_A, bool USE_TMA>
__device__ __forceinline__ void glm_gemm_native_nvfp4_2d_body(
    const GlmNvfp4GemmArgs& a, const GlmCuTensorMap* tmap, uint8_t* gsm
) {
    constexpr uint32_t kNoct = 2u * static_cast<uint32_t>(WM_OCT);
    constexpr uint32_t kStages = TWO_A ? 2u : 3u;
    constexpr uint32_t kActSlab = GLM_NV2D_ACT_SLAB(kNoct, TWO_A);
    constexpr uint32_t kOffQ2 = TWO_A ? (kNoct * 1024u) : 0u;
    constexpr uint32_t kOffSf1 = kNoct * (TWO_A ? 2048u : 1024u);
    constexpr uint32_t kOffSf2 = TWO_A ? (kOffSf1 + kNoct * 128u) : 0u;
    constexpr uint32_t kTileNv = GLM_NVFP4_TILE_BYTES;

    uint8_t* w_smem = gsm;
    uint8_t* act_base = gsm + kNv2dWeightBytes;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(act_base + kStages * kActSlab);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;       // 0..7
    const uint32_t wm = warp >> 2;        // 0..1
    const uint32_t wn_idx = warp & 3u;    // 0..3
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;

    const uint32_t tok0 = blockIdx.x * (8u * kNoct);
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t rt_load = rb * 8u + warp;
    const bool load_live = rt_load < a.n_rt;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);

    // Prefetch first weight tile (`rt_load`, `g0`) before PDL wait when not using TMA.
    uint4 pre_w[4] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    uint4 pre_sfa = make_uint4(0u, 0u, 0u, 0u);
    float2 pre_gs = make_float2(0.0f, 0.0f);
    if constexpr (!USE_TMA) {
        if (load_live && g0 < g1) {
            const uint8_t* tp0 = a.tiles + (static_cast<uint64_t>(rt_load) * a.n_groups + g0) * kTileNv;
            const uint4* wp = reinterpret_cast<const uint4*>(tp0 + lane * 64u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pre_w[i] = __ldg(wp + i);
            }
            if (tig < 2u) {
                pre_sfa = __ldg(reinterpret_cast<const uint4*>(tp0 + 2048u) + grp * 2u + tig);
            }
            if (tig == 0u) {
                pre_gs = __ldg(reinterpret_cast<const float2*>(tp0 + 2304u) + grp);
            }
        }
    }

    GLM_PDL_GEMM_WAIT();
    if (g0 >= g1) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint2* q1_base = glm_pdl_barrier(a.q1);
    const uint2* q2_base = glm_pdl_barrier(a.q2);
    const uint32_t* sf1_base = glm_pdl_barrier(a.sf1);
    const uint32_t* sf2_base = glm_pdl_barrier(a.sf2);

    uint32_t valid_rts = 0u;
    if constexpr (USE_TMA) {
        const uint32_t rem_rt = (rb * 8u < a.n_rt) ? (a.n_rt - rb * 8u) : 0u;
        valid_rts = rem_rt < 8u ? rem_rt : 8u;
        if (tid == 0u) {
            tma_mbar_init(mbar, 1u);
        }
    }

    // Zero out-of-range token slots across all `kStages` activation slabs once.
    for (uint32_t s = 0; s < kStages; ++s) {
        uint8_t* sb = act_base + s * kActSlab;
        for (uint32_t idx = tid; idx < kNoct * 128u; idx += 256u) {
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
        for (uint32_t idx = tid; idx < kNoct * 32u; idx += 256u) {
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
    __syncthreads();

    const auto fetch_act = [&](uint32_t g, uint32_t stg) {
        uint8_t* sb = act_base + stg * kActSlab;
        for (uint32_t idx = tid; idx < kNoct * 128u; idx += 256u) {
            const uint32_t o = idx >> 7;
            const uint32_t rem = idx & 127u;
            const uint32_t m = rem >> 5;
            const uint32_t ln = rem & 31u;
            const uint32_t g_tok = ln >> 2;
            const uint32_t t_sub = ln & 3u;
            const uint32_t tk = tok0 + o * 8u + g_tok;
            if (tk < a.n_tok) {
                const uint64_t src_idx = (static_cast<uint64_t>(tk) * a.group_stride + g) * 16u + m * 4u + t_sub;
                cp_async8(reinterpret_cast<uint2*>(sb) + (o * 4u + m) * 32u + ln, q1_base + src_idx);
                if constexpr (TWO_A) {
                    cp_async8(reinterpret_cast<uint2*>(sb + kOffQ2) + (o * 4u + m) * 32u + ln, q2_base + src_idx);
                }
            }
        }
        for (uint32_t idx = tid; idx < kNoct * 32u; idx += 256u) {
            const uint32_t o = idx >> 5;
            const uint32_t m = (idx >> 3) & 3u;
            const uint32_t g_tok = idx & 7u;
            const uint32_t tk = tok0 + o * 8u + g_tok;
            if (tk < a.n_tok) {
                const uint64_t sf_src = (static_cast<uint64_t>(tk) * a.group_stride + g) * 4u + m;
                cp_async4(reinterpret_cast<uint32_t*>(sb + kOffSf1) + idx, sf1_base + sf_src);
                if constexpr (TWO_A) {
                    cp_async4(reinterpret_cast<uint32_t*>(sb + kOffSf2) + idx, sf2_base + sf_src);
                }
            }
        }
        cp_async_commit();
    };

    // Prime up to `kStages - 1` activation stages.
    const uint32_t n_iters = g1 - g0;
    for (uint32_t s = 0; s < kStages - 1u && s < n_iters; ++s) {
        fetch_act(g0 + s, s);
    }

    float acc[2][WM_OCT][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int o = 0; o < WM_OCT; ++o) {
            acc[ni][o][0] = 0.0f;
            acc[ni][o][1] = 0.0f;
            acc[ni][o][2] = 0.0f;
            acc[ni][o][3] = 0.0f;
        }
    }

    uint32_t tma_phase = 0u;
    for (uint32_t it = 0; it < n_iters; ++it) {
        const uint32_t g = g0 + it;
        const uint32_t cur_stg = it % kStages;
        const uint32_t pf_it = it + (kStages - 1u);
        if (pf_it < n_iters) {
            fetch_act(g0 + pf_it, pf_it % kStages);
        }

        if constexpr (USE_TMA) {
            if (tid == 0u && valid_rts > 0u) {
                tma_mbar_expect_tx(mbar, valid_rts * kTileNv);
            }
            if (lane == 0u && load_live) {
                const int32_t tile_row = static_cast<int32_t>((static_cast<uint64_t>(rt_load) * a.n_groups + g) * 37ull);
                tma_load_2d(w_smem + warp * kNv2dTileStride, tmap, 0, tile_row, mbar);
            }
            cp_async_wait_all();
            if (valid_rts > 0u) {
                tma_mbar_wait(mbar, tma_phase);
                tma_phase ^= 1u;
            }
            __syncthreads();
        } else {
            // Deposit prefetched weight tile for `g` into `w_smem + warp * kNv2dTileStride`.
            uint8_t* ws = w_smem + warp * kNv2dTileStride;
            if (load_live) {
                uint4* wp_dst = reinterpret_cast<uint4*>(ws + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wp_dst[i] = pre_w[i];
                }
                if (tig < 2u) {
                    reinterpret_cast<uint4*>(ws + 2048u)[grp * 2u + tig] = pre_sfa;
                }
                if (tig == 0u) {
                    reinterpret_cast<float2*>(ws + 2304u)[grp] = pre_gs;
                }
            }
            cp_async_wait_all();
            __syncthreads();

            // Issue global `__ldg` prefetch of weight tile `g + 1` to overlap with Tensor Core math!
            if (it + 1u < n_iters && load_live) {
                const uint8_t* tpn = a.tiles + (static_cast<uint64_t>(rt_load) * a.n_groups + g + 1u) * kTileNv;
                const uint4* wp = reinterpret_cast<const uint4*>(tpn + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pre_w[i] = __ldg(wp + i);
                }
                if (tig < 2u) {
                    pre_sfa = __ldg(reinterpret_cast<const uint4*>(tpn + 2048u) + grp * 2u + tig);
                }
                if (tig == 0u) {
                    pre_gs = __ldg(reinterpret_cast<const float2*>(tpn + 2304u) + grp);
                }
            }
        }

        // Load both row-tiles `ni = 0, 1` of this `wn_idx` from `w_smem` and multiply against `WM_OCT` octets!
        const uint32_t rt_base = rb * 8u + wn_idx * 2u;
        const uint8_t* sb = act_base + cur_stg * kActSlab;
        const uint2* bq1 = reinterpret_cast<const uint2*>(sb);
        const uint2* bq2 = reinterpret_cast<const uint2*>(sb + kOffQ2);
        const uint32_t* bsf1 = reinterpret_cast<const uint32_t*>(sb + kOffSf1);
        const uint32_t* bsf2 = reinterpret_cast<const uint32_t*>(sb + kOffSf2);

        uint32_t a_frags[2][4][4];
        uint32_t sfa_m[2][4];
        float2 gs_cur[2];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            if (rt_base + static_cast<uint32_t>(ni) < a.n_rt) {
                const uint8_t* ws = w_smem + (wn_idx * 2u + static_cast<uint32_t>(ni)) * kNv2dTileStride;
                const uint4* wp = reinterpret_cast<const uint4*>(ws + lane * 64u);
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    const uint4 wv = wp[m];
                    a_frags[ni][m][0] = wv.x;
                    a_frags[ni][m][1] = wv.y;
                    a_frags[ni][m][2] = wv.z;
                    a_frags[ni][m][3] = wv.w;
                }
                const uint4 sf4 = reinterpret_cast<const uint4*>(ws + 2048u)[grp * 2u + (tig & 1u)];
                sfa_m[ni][0] = sf4.x;
                sfa_m[ni][1] = sf4.y;
                sfa_m[ni][2] = sf4.z;
                sfa_m[ni][3] = sf4.w;
                gs_cur[ni] = reinterpret_cast<const float2*>(ws + 2304u)[grp];
            } else {
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    a_frags[ni][m][0] = 0u;
                    a_frags[ni][m][1] = 0u;
                    a_frags[ni][m][2] = 0u;
                    a_frags[ni][m][3] = 0u;
                    sfa_m[ni][m] = 0u;
                }
                gs_cur[ni] = make_float2(0.0f, 0.0f);
            }
        }

        const uint32_t o_base = wm * static_cast<uint32_t>(WM_OCT);
        #pragma unroll
        for (int o = 0; o < WM_OCT; ++o) {
            const uint32_t oct = o_base + static_cast<uint32_t>(o);
            float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                const uint2 x1 = bq1[(oct * 4u + m) * 32u + lane];
                const uint32_t sfb1 = bsf1[(oct * 4u + m) * 8u + grp];
                mma_mxf4nvf4(c0, a_frags[0][m], x1.x, x1.y, sfa_m[0][m], sfb1);
                mma_mxf4nvf4(c1, a_frags[1][m], x1.x, x1.y, sfa_m[1][m], sfb1);
                if constexpr (TWO_A) {
                    const uint2 x2 = bq2[(oct * 4u + m) * 32u + lane];
                    const uint32_t sfb2 = bsf2[(oct * 4u + m) * 8u + grp];
                    mma_mxf4nvf4(c0, a_frags[0][m], x2.x, x2.y, sfa_m[0][m], sfb2);
                    mma_mxf4nvf4(c1, a_frags[1][m], x2.x, x2.y, sfa_m[1][m], sfb2);
                }
            }
            acc[0][o][0] = fmaf(gs_cur[0].x, c0[0], acc[0][o][0]);
            acc[0][o][1] = fmaf(gs_cur[0].x, c0[1], acc[0][o][1]);
            acc[0][o][2] = fmaf(gs_cur[0].y, c0[2], acc[0][o][2]);
            acc[0][o][3] = fmaf(gs_cur[0].y, c0[3], acc[0][o][3]);
            acc[1][o][0] = fmaf(gs_cur[1].x, c1[0], acc[1][o][0]);
            acc[1][o][1] = fmaf(gs_cur[1].x, c1[1], acc[1][o][1]);
            acc[1][o][2] = fmaf(gs_cur[1].y, c1[2], acc[1][o][2]);
            acc[1][o][3] = fmaf(gs_cur[1].y, c1[3], acc[1][o][3]);
        }

        if (it + 1u < n_iters) {
            __syncthreads();
        }
    }

    GLM_PDL_GEMM_EPILOGUE();
    float* out = a.out + seg * a.out_seg_stride;
    const uint32_t rt_base = rb * 8u + wn_idx * 2u;
    const uint32_t o_base = wm * static_cast<uint32_t>(WM_OCT);
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t rt = rt_base + static_cast<uint32_t>(ni);
        if (rt < a.n_rt) {
            const uint32_t r0 = rt * 16u + grp;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (int o = 0; o < WM_OCT; ++o) {
                const uint32_t oct = o_base + static_cast<uint32_t>(o);
                const uint32_t ta = tok0 + oct * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                if (ta < a.n_tok) {
                    const float sc = loopy_ld_act(a.gscale + ta);
                    out[static_cast<uint64_t>(ta) * a.out_stride + r0] = acc[ni][o][0] * sc;
                    out[static_cast<uint64_t>(ta) * a.out_stride + r1] = acc[ni][o][2] * sc;
                }
                if (tb < a.n_tok) {
                    const float sc = loopy_ld_act(a.gscale + tb);
                    out[static_cast<uint64_t>(tb) * a.out_stride + r0] = acc[ni][o][1] * sc;
                    out[static_cast<uint64_t>(tb) * a.out_stride + r1] = acc[ni][o][3] * sc;
                }
            }
        }
    }
}

template <int WM_OCT, bool TWO_A>
__global__ void __launch_bounds__(256, 2) glm_gemm_native_nvfp4_2d_kernel(GlmNvfp4GemmArgs a) {
    extern __shared__ __align__(128) uint8_t gsm[];
    glm_gemm_native_nvfp4_2d_body<WM_OCT, TWO_A, false>(a, nullptr, gsm);
}

template <int WM_OCT, bool TWO_A>
__global__ void __launch_bounds__(256, 2) glm_gemm_native_nvfp4_2d_tma_kernel(
    GlmNvfp4GemmArgs a, const GLM_GRID_CONSTANT GlmCuTensorMap tmap
) {
    extern __shared__ __align__(128) uint8_t gsm[];
    glm_gemm_native_nvfp4_2d_body<WM_OCT, TWO_A, true>(a, &tmap, gsm);
}

// 2D Warp-Tiled Fused Paired Gate+Up+SwiGLU Kernel for Medium/Large M (`M = 25..512`):
// Eliminates the `83.9 MB` FP32 `y_gu` GDDR7 spill completely across all `M`!
#define GLM_NV2D_SWIGLU_SLAB(noct, two_a, native) \
    ((noct) * (((two_a) ? 2304u : 1152u) + ((native) ? 0u : 32u)))
#define GLM_NV2D_SWIGLU_SMEM(wm_oct, two_a, native) \
    (kNv2dWeightBytes + ((two_a) ? 2u : 3u) * GLM_NV2D_SWIGLU_SLAB(2u * (wm_oct), (two_a), (native)) + 128u)

template <int WM_OCT, bool NATIVE, bool TWO_W, bool TWO_A, bool USE_TMA>
__device__ __forceinline__ void glm_gemm_nvfp4_swiglu_2d_body(
    const GlmNvfp4SwigluArgs& a, const GlmCuTensorMap* tmap, uint8_t* gsm
) {
    constexpr uint32_t kNoct = 2u * static_cast<uint32_t>(WM_OCT);
    constexpr uint32_t kStages = TWO_A ? 2u : 3u;
    constexpr uint32_t kActSlab = GLM_NV2D_SWIGLU_SLAB(kNoct, TWO_A, NATIVE);
    constexpr uint32_t kOffQ2 = TWO_A ? (kNoct * 1024u) : 0u;
    constexpr uint32_t kOffSf1 = kNoct * (TWO_A ? 2048u : 1024u);
    constexpr uint32_t kOffSf2 = TWO_A ? (kOffSf1 + kNoct * 128u) : 0u;
    constexpr uint32_t kOffSum = kOffSf1 + kNoct * (TWO_A ? 256u : 128u);
    constexpr uint32_t kTileStep = NATIVE ? GLM_NVFP4_TILE_BYTES : GLM_TILE_BYTES;
    constexpr uint32_t kSfa2 = 0x40404040u;

    uint8_t* w_smem = gsm;
    uint8_t* act_base = gsm + kNv2dWeightBytes;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(act_base + kStages * kActSlab);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = warp >> 2;
    const uint32_t wn_idx = warp & 3u;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;

    const uint32_t tok0 = blockIdx.x * (8u * kNoct);
    const uint32_t rb = blockIdx.y; // 4 paired (Gate, Up) row-tiles per CTA (`BN_FF = 64`)
    const uint32_t pair_local = warp & 3u;
    const bool is_up_loader = (warp >= 4u);
    const uint32_t rt_ff_load = rb * 4u + pair_local;
    const bool load_live = rt_ff_load < a.n_ff_rt;
    const uint32_t rt_mat_load = is_up_loader ? (rt_ff_load + a.n_ff_rt) : rt_ff_load;

    uint4 pre_w[4] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    uint4 pre_sfa = make_uint4(0u, 0u, 0u, 0u);
    float2 pre_gs = make_float2(0.0f, 0.0f);
    float4 pre_gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (!(NATIVE && USE_TMA)) {
        if (load_live && a.n_groups > 0u) {
            const uint8_t* tp0 = a.gu_tiles + static_cast<uint64_t>(rt_mat_load) * a.n_groups * kTileStep;
            const uint4* wp = reinterpret_cast<const uint4*>(tp0 + lane * 64u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pre_w[i] = __ldg(wp + i);
            }
            if constexpr (NATIVE) {
                if (tig < 2u) pre_sfa = __ldg(reinterpret_cast<const uint4*>(tp0 + 2048u) + grp * 2u + tig);
                if (tig == 0u) pre_gs = __ldg(reinterpret_cast<const float2*>(tp0 + 2304u) + grp);
            } else {
                if (tig == 0u) pre_gt = __ldg(reinterpret_cast<const float4*>(tp0 + 2048u + grp * 16u));
            }
        }
    }

    GLM_PDL_GEMM_WAIT();
    if (a.n_groups == 0u) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint2* q1_base = glm_pdl_barrier(a.q1);
    const uint2* q2_base = glm_pdl_barrier(a.q2);
    const uint32_t* sf1_base = glm_pdl_barrier(a.sf1);
    const uint32_t* sf2_base = glm_pdl_barrier(a.sf2);
    const float* usum_base = glm_pdl_barrier(a.usum);

    uint32_t valid_tma_tiles = 0u;
    if constexpr (NATIVE && USE_TMA) {
        const uint32_t rem_ff = (rb * 4u < a.n_ff_rt) ? (a.n_ff_rt - rb * 4u) : 0u;
        valid_tma_tiles = 2u * (rem_ff < 4u ? rem_ff : 4u);
        if (tid == 0u) {
            tma_mbar_init(mbar, 1u);
        }
    }

    for (uint32_t s = 0; s < kStages; ++s) {
        uint8_t* sb = act_base + s * kActSlab;
        for (uint32_t idx = tid; idx < kNoct * 128u; idx += 256u) {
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
        for (uint32_t idx = tid; idx < kNoct * 32u; idx += 256u) {
            const uint32_t o = idx >> 5;
            const uint32_t tk = tok0 + o * 8u + (idx & 7u);
            if (tk >= a.n_tok) {
                reinterpret_cast<uint32_t*>(sb + kOffSf1)[idx] = 0u;
                if constexpr (TWO_A) {
                    reinterpret_cast<uint32_t*>(sb + kOffSf2)[idx] = 0u;
                }
            }
        }
        if constexpr (!NATIVE) {
            if (tid < 8u * kNoct && tok0 + tid >= a.n_tok) {
                reinterpret_cast<float*>(sb + kOffSum)[tid] = 0.0f;
            }
        }
    }
    __syncthreads();

    const auto fetch_act = [&](uint32_t g, uint32_t stg) {
        uint8_t* sb = act_base + stg * kActSlab;
        for (uint32_t idx = tid; idx < kNoct * 128u; idx += 256u) {
            const uint32_t o = idx >> 7;
            const uint32_t rem = idx & 127u;
            const uint32_t m = rem >> 5;
            const uint32_t ln = rem & 31u;
            const uint32_t g_tok = ln >> 2;
            const uint32_t t_sub = ln & 3u;
            const uint32_t tk = tok0 + o * 8u + g_tok;
            if (tk < a.n_tok) {
                const uint64_t src_idx = (static_cast<uint64_t>(tk) * a.group_stride + g) * 16u + m * 4u + t_sub;
                cp_async8(reinterpret_cast<uint2*>(sb) + (o * 4u + m) * 32u + ln, q1_base + src_idx);
                if constexpr (TWO_A) {
                    cp_async8(reinterpret_cast<uint2*>(sb + kOffQ2) + (o * 4u + m) * 32u + ln, q2_base + src_idx);
                }
            }
        }
        for (uint32_t idx = tid; idx < kNoct * 32u; idx += 256u) {
            const uint32_t o = idx >> 5;
            const uint32_t m = (idx >> 3) & 3u;
            const uint32_t g_tok = idx & 7u;
            const uint32_t tk = tok0 + o * 8u + g_tok;
            if (tk < a.n_tok) {
                const uint64_t sf_src = (static_cast<uint64_t>(tk) * a.group_stride + g) * 4u + m;
                cp_async4(reinterpret_cast<uint32_t*>(sb + kOffSf1) + idx, sf1_base + sf_src);
                if constexpr (TWO_A) {
                    cp_async4(reinterpret_cast<uint32_t*>(sb + kOffSf2) + idx, sf2_base + sf_src);
                }
            }
        }
        if constexpr (!NATIVE) {
            if (tid < 8u * kNoct && tok0 + tid < a.n_tok && usum_base != nullptr) {
                cp_async4(
                    reinterpret_cast<float*>(sb + kOffSum) + tid,
                    usum_base + static_cast<uint64_t>(tok0 + tid) * a.group_stride + g);
            }
        }
        cp_async_commit();
    };

    for (uint32_t s = 0; s < kStages - 1u && s < a.n_groups; ++s) {
        fetch_act(s, s);
    }

    float ag[WM_OCT][4];
    float au[WM_OCT][4];
    #pragma unroll
    for (int o = 0; o < WM_OCT; ++o) {
        ag[o][0] = 0.0f; ag[o][1] = 0.0f; ag[o][2] = 0.0f; ag[o][3] = 0.0f;
        au[o][0] = 0.0f; au[o][1] = 0.0f; au[o][2] = 0.0f; au[o][3] = 0.0f;
    }

    const uint32_t rt_my = rb * 4u + wn_idx;
    const bool pair_live = rt_my < a.n_ff_rt;

    uint32_t tma_phase = 0u;
    for (uint32_t g = 0; g < a.n_groups; ++g) {
        const uint32_t cur_stg = g % kStages;
        const uint32_t pf_g = g + (kStages - 1u);
        if (pf_g < a.n_groups) {
            fetch_act(pf_g, pf_g % kStages);
        }

        if constexpr (NATIVE && USE_TMA) {
            if (tid == 0u && valid_tma_tiles > 0u) {
                tma_mbar_expect_tx(mbar, valid_tma_tiles * GLM_NVFP4_TILE_BYTES);
            }
            if (lane == 0u && load_live) {
                const int32_t tile_row = static_cast<int32_t>((static_cast<uint64_t>(rt_mat_load) * a.n_groups + g) * 37ull);
                tma_load_2d(w_smem + warp * kNv2dTileStride, tmap, 0, tile_row, mbar);
            }
            cp_async_wait_all();
            if (valid_tma_tiles > 0u) {
                tma_mbar_wait(mbar, tma_phase);
                tma_phase ^= 1u;
            }
            __syncthreads();
        } else {
            uint8_t* ws_load = w_smem + warp * kNv2dTileStride;
            if (load_live) {
                uint4* wp_dst = reinterpret_cast<uint4*>(ws_load + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wp_dst[i] = pre_w[i];
                }
                if constexpr (NATIVE) {
                    if (tig < 2u) reinterpret_cast<uint4*>(ws_load + 2048u)[grp * 2u + tig] = pre_sfa;
                    if (tig == 0u) reinterpret_cast<float2*>(ws_load + 2304u)[grp] = pre_gs;
                } else {
                    if (tig == 0u) *reinterpret_cast<float4*>(ws_load + 2048u + grp * 16u) = pre_gt;
                }
            }
            cp_async_wait_all();
            __syncthreads();

            if (g + 1u < a.n_groups && load_live) {
                const uint8_t* tpn = a.gu_tiles
                    + (static_cast<uint64_t>(rt_mat_load) * a.n_groups + g + 1u) * kTileStep;
                const uint4* wp = reinterpret_cast<const uint4*>(tpn + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pre_w[i] = __ldg(wp + i);
                }
                if constexpr (NATIVE) {
                    if (tig < 2u) pre_sfa = __ldg(reinterpret_cast<const uint4*>(tpn + 2048u) + grp * 2u + tig);
                    if (tig == 0u) pre_gs = __ldg(reinterpret_cast<const float2*>(tpn + 2304u) + grp);
                } else {
                    if (tig == 0u) pre_gt = __ldg(reinterpret_cast<const float4*>(tpn + 2048u + grp * 16u));
                }
            }
        }

        if (pair_live) {
            const uint8_t* ws_g = w_smem + wn_idx * kNv2dTileStride;
            const uint8_t* ws_u = w_smem + (wn_idx + 4u) * kNv2dTileStride;
            const uint4* wgp = reinterpret_cast<const uint4*>(ws_g + lane * 64u);
            const uint4* wup = reinterpret_cast<const uint4*>(ws_u + lane * 64u);

            uint32_t ga_hi[4][4], ga_lo[4][4], ua_hi[4][4], ua_lo[4][4];
            uint32_t sfag[4], sfau[4];
            float2 gsg = make_float2(0.0f, 0.0f), gsu = make_float2(0.0f, 0.0f);
            float4 gtg = make_float4(0.0f, 0.0f, 0.0f, 0.0f), gtu = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            if constexpr (NATIVE) {
                const uint4 sf4_g = reinterpret_cast<const uint4*>(ws_g + 2048u)[grp * 2u + (tig & 1u)];
                const uint4 sf4_u = reinterpret_cast<const uint4*>(ws_u + 2048u)[grp * 2u + (tig & 1u)];
                gsg = reinterpret_cast<const float2*>(ws_g + 2304u)[grp];
                gsu = reinterpret_cast<const float2*>(ws_u + 2304u)[grp];
                sfag[0] = sf4_g.x; sfag[1] = sf4_g.y; sfag[2] = sf4_g.z; sfag[3] = sf4_g.w;
                sfau[0] = sf4_u.x; sfau[1] = sf4_u.y; sfau[2] = sf4_u.z; sfau[3] = sf4_u.w;
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    const uint4 wg = wgp[m];
                    const uint4 wu = wup[m];
                    ga_hi[m][0] = wg.x; ga_hi[m][1] = wg.y; ga_hi[m][2] = wg.z; ga_hi[m][3] = wg.w;
                    ua_hi[m][0] = wu.x; ua_hi[m][1] = wu.y; ua_hi[m][2] = wu.z; ua_hi[m][3] = wu.w;
                }
            } else {
                gtg = *reinterpret_cast<const float4*>(ws_g + 2048u + grp * 16u);
                gtu = *reinterpret_cast<const float4*>(ws_u + 2048u + grp * 16u);
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    const uint4 wg = wgp[m];
                    const uint4 wu = wup[m];
                    uint32_t rg0, rg8_0, rg1, rg8_1;
                    g256_step32_to_k64_half(wg.x, wg.y, grp, tig, rg0, rg8_0);
                    g256_step32_to_k64_half(wg.z, wg.w, grp, tig, rg1, rg8_1);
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
                    g256_step32_to_k64_half(wu.x, wu.y, grp, tig, rg0, rg8_0);
                    g256_step32_to_k64_half(wu.z, wu.w, grp, tig, rg1, rg8_1);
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

            const uint8_t* sb = act_base + cur_stg * kActSlab;
            const uint2* bq1 = reinterpret_cast<const uint2*>(sb);
            const uint2* bq2 = reinterpret_cast<const uint2*>(sb + kOffQ2);
            const uint32_t* bsf1 = reinterpret_cast<const uint32_t*>(sb + kOffSf1);
            const uint32_t* bsf2 = reinterpret_cast<const uint32_t*>(sb + kOffSf2);
            const float* sums = reinterpret_cast<const float*>(sb + kOffSum);
            const uint32_t o_base = wm * static_cast<uint32_t>(WM_OCT);

            #pragma unroll
            for (int o = 0; o < WM_OCT; ++o) {
                const uint32_t oct = o_base + static_cast<uint32_t>(o);
                float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m) {
                    const uint2 x1 = bq1[(oct * 4u + m) * 32u + lane];
                    const uint32_t sfb1 = bsf1[(oct * 4u + m) * 8u + grp];
                    mma_mxf4nvf4(cg, ga_hi[m], x1.x, x1.y, sfag[m], sfb1);
                    mma_mxf4nvf4(cu, ua_hi[m], x1.x, x1.y, sfau[m], sfb1);
                    if constexpr (!NATIVE && TWO_W) {
                        mma_mxf4nvf4(cg, ga_lo[m], x1.x, x1.y, kSfa2, sfb1);
                        mma_mxf4nvf4(cu, ua_lo[m], x1.x, x1.y, kSfa2, sfb1);
                    }
                    if constexpr (TWO_A) {
                        const uint2 x2 = bq2[(oct * 4u + m) * 32u + lane];
                        const uint32_t sfb2 = bsf2[(oct * 4u + m) * 8u + grp];
                        mma_mxf4nvf4(cg, ga_hi[m], x2.x, x2.y, sfag[m], sfb2);
                        mma_mxf4nvf4(cu, ua_hi[m], x2.x, x2.y, sfau[m], sfb2);
                        if constexpr (!NATIVE && TWO_W) {
                            mma_mxf4nvf4(cg, ga_lo[m], x2.x, x2.y, kSfa2, sfb2);
                            mma_mxf4nvf4(cu, ua_lo[m], x2.x, x2.y, kSfa2, sfb2);
                        }
                    }
                }
                if constexpr (NATIVE) {
                    ag[o][0] = fmaf(gsg.x, cg[0], ag[o][0]);
                    ag[o][1] = fmaf(gsg.x, cg[1], ag[o][1]);
                    ag[o][2] = fmaf(gsg.y, cg[2], ag[o][2]);
                    ag[o][3] = fmaf(gsg.y, cg[3], ag[o][3]);
                    au[o][0] = fmaf(gsu.x, cu[0], au[o][0]);
                    au[o][1] = fmaf(gsu.x, cu[1], au[o][1]);
                    au[o][2] = fmaf(gsu.y, cu[2], au[o][2]);
                    au[o][3] = fmaf(gsu.y, cu[3], au[o][3]);
                } else {
                    const float ua = sums[oct * 8u + 2u * tig];
                    const float ub = sums[oct * 8u + 2u * tig + 1u];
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
        if (g + 1u < a.n_groups) {
            __syncthreads();
        }
    }

    GLM_PDL_GEMM_EPILOGUE();
    if (!pair_live) {
        return;
    }
    const uint32_t r0 = rt_my * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    const uint32_t o_base = wm * static_cast<uint32_t>(WM_OCT);
    #pragma unroll
    for (int o = 0; o < WM_OCT; ++o) {
        const uint32_t oct = o_base + static_cast<uint32_t>(o);
        const uint32_t ta = tok0 + oct * 8u + 2u * tig;
        const uint32_t tb = ta + 1u;
        if (ta < a.n_tok) {
            const float sc = loopy_ld_act(a.gscale + ta);
            const float g0 = ag[o][0] * sc, u0 = au[o][0] * sc;
            const float g2 = ag[o][2] * sc, u2 = au[o][2] * sc;
            const float v0 = g0 * glm_sigmoidf(g0) * u0;
            const float v2 = g2 * glm_sigmoidf(g2) * u2;
            if (a.out_bf16 != nullptr) {
                a.out_bf16[static_cast<uint64_t>(ta) * a.ff_dim + r0] = f32_to_bf16_rn(v0);
                a.out_bf16[static_cast<uint64_t>(ta) * a.ff_dim + r1] = f32_to_bf16_rn(v2);
                if (a.amax_u32 != nullptr) {
                    atomicMax(a.amax_u32 + ta, __float_as_uint(fmaxf(fabsf(v0), fabsf(v2))));
                }
            } else {
                a.out[static_cast<uint64_t>(ta) * a.ff_dim + r0] = v0;
                a.out[static_cast<uint64_t>(ta) * a.ff_dim + r1] = v2;
            }
        }
        if (tb < a.n_tok) {
            const float sc = loopy_ld_act(a.gscale + tb);
            const float g1 = ag[o][1] * sc, u1 = au[o][1] * sc;
            const float g3 = ag[o][3] * sc, u3 = au[o][3] * sc;
            const float v1 = g1 * glm_sigmoidf(g1) * u1;
            const float v3 = g3 * glm_sigmoidf(g3) * u3;
            if (a.out_bf16 != nullptr) {
                a.out_bf16[static_cast<uint64_t>(tb) * a.ff_dim + r0] = f32_to_bf16_rn(v1);
                a.out_bf16[static_cast<uint64_t>(tb) * a.ff_dim + r1] = f32_to_bf16_rn(v3);
                if (a.amax_u32 != nullptr) {
                    atomicMax(a.amax_u32 + tb, __float_as_uint(fmaxf(fabsf(v1), fabsf(v3))));
                }
            } else {
                a.out[static_cast<uint64_t>(tb) * a.ff_dim + r0] = v1;
                a.out[static_cast<uint64_t>(tb) * a.ff_dim + r1] = v3;
            }
        }
    }
}

template <int WM_OCT, bool NATIVE, bool TWO_W, bool TWO_A>
__global__ void __launch_bounds__(256, 2) glm_gemm_nvfp4_swiglu_2d_kernel(GlmNvfp4SwigluArgs a) {
    extern __shared__ __align__(128) uint8_t gsm[];
    glm_gemm_nvfp4_swiglu_2d_body<WM_OCT, NATIVE, TWO_W, TWO_A, false>(a, nullptr, gsm);
}

template <int WM_OCT, bool TWO_A>
__global__ void __launch_bounds__(256, 2) glm_gemm_nvfp4_swiglu_2d_tma_kernel(
    GlmNvfp4SwigluArgs a, const GLM_GRID_CONSTANT GlmCuTensorMap tmap
) {
    extern __shared__ __align__(128) uint8_t gsm[];
    glm_gemm_nvfp4_swiglu_2d_body<WM_OCT, true, false, TWO_A, true>(a, &tmap, gsm);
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
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_native_nvfp4_2d_kernel<4, true>),
            GLM_NV2D_SMEM_BYTES(4u, true));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_native_nvfp4_2d_tma_kernel<4, true>),
            GLM_NV2D_SMEM_BYTES(4u, true));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_nvfp4_swiglu_2d_kernel<4, true, false, true>),
            GLM_NV2D_SWIGLU_SMEM(4u, true, true));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_nvfp4_swiglu_2d_tma_kernel<4, true>),
            GLM_NV2D_SWIGLU_SMEM(4u, true, true));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_nvfp4_swiglu_2d_kernel<4, false, true, true>),
            GLM_NV2D_SWIGLU_SMEM(4u, true, false));
        if (e != cudaSuccess) return e;
        e = allow_fast_smem(
            reinterpret_cast<const void*>(glm_gemm_nvfp4_swiglu_2d_kernel<4, false, false, true>),
            GLM_NV2D_SWIGLU_SMEM(4u, true, false));
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t glm_launch_fast_prefill_attn(cudaStream_t stream, bool pdl, const GlmFastPrefillAttnArgs& a) {
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t n_split = (a.n_split > 1u && a.part != nullptr) ? a.n_split : 1u;
    if (a.fa2_tiles == nullptr && group == 16u && a.head_dim == 128u && a.n_tok > 0u) {
        if (a.n_tok <= 256u) {
            const uint32_t n_qb = (a.n_tok + 1u) / 2u;
            const dim3 grid(a.n_kv_heads, n_qb, n_split);
            const cudaError_t e = loopy_launch_pdl_if(
                pdl, glm_prefill_attn_gqa16_flash_kernel<2>, grid, dim3(64), 0, stream, a);
            if (e != cudaSuccess || n_split <= 1u) {
                return e;
            }
            return loopy_launch_pdl_if(
                pdl, glm_prefill_gqa16_merge_kernel, dim3(a.n_kv_heads, a.n_tok, 2u), dim3(256), 0, stream, a);
        }
        const uint32_t n_qb = (a.n_tok + 3u) / 4u;
        const dim3 grid(a.n_kv_heads, n_qb, n_split);
        const cudaError_t e = loopy_launch_pdl_if(
            pdl, glm_prefill_attn_gqa16_flash_kernel<4>, grid, dim3(128), 0, stream, a);
        if (e != cudaSuccess || n_split <= 1u) {
            return e;
        }
        return loopy_launch_pdl_if(
            pdl, glm_prefill_gqa16_merge_kernel, dim3(a.n_kv_heads, a.n_tok, 2u), dim3(256), 0, stream, a);
    }
    const uint32_t n_tg = a.fa2_tiles != nullptr ? a.n_fa2_tiles : ((a.n_tok + 15u) / 16u);
    const uint32_t n_hsub = (group + 7u) / 8u;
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

cudaError_t glm_launch_fast_batch_attn(cudaStream_t stream, bool pdl, const GlmFastBatchAttnArgs& a) {
    if (a.n_tok == 0u || a.head_dim != 128u || (a.n_heads / a.n_kv_heads) != 16u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t n_split = (a.n_split > 1u && a.part != nullptr) ? a.n_split : 1u;
    const dim3 grid(a.n_kv_heads, a.n_tok, n_split);
    const cudaError_t e = loopy_launch_pdl_if(
        pdl, glm_batch_ragged_attn_gqa16_kernel, grid, dim3(128), 0, stream, a);
    if (e != cudaSuccess || n_split <= 1u) {
        return e;
    }
    return loopy_launch_pdl_if(
        pdl, glm_batch_gqa16_merge_kernel, dim3(a.n_kv_heads, a.n_tok, 2u), dim3(256), 0, stream, a);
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

cudaError_t glm_launch_fast_small_g256_gemm(cudaStream_t stream, bool pdl, const GlmFastGemmArgs& a) {
    if (a.n_tok == 0u || a.n_rt == 0u) {
        return cudaSuccess;
    }
    constexpr int kW = 6;
    const dim3 grid(1u, a.n_rt);
    const dim3 block(kW * 32u);
    if (a.n_tok <= 8u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_g256_intrak_s8_kernel<1, kW>, grid, block, 0, stream, a);
    }
    if (a.n_tok <= 16u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_g256_intrak_s8_kernel<2, kW>, grid, block, 0, stream, a);
    }
    if (a.n_tok <= 24u) {
        return loopy_launch_pdl_if(pdl, glm_gemm_g256_intrak_s8_kernel<3, kW>, grid, block, 0, stream, a);
    }
    return loopy_launch_pdl_if(pdl, glm_gemm_g256_intrak_s8_kernel<4, kW>, grid, block, 0, stream, a);
}

cudaError_t glm_launch_fast_tiled_gemm(cudaStream_t stream, bool pdl, const GlmFastGemmArgs& a) {
    const uint32_t y_ctas16 = ((a.n_rt + 15u) / 16u) * a.k_split;
    if (a.wmode == GLM_WMODE_G256 && a.n_tok <= 64u && y_ctas16 < 160u) {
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

cudaError_t glm_launch_quant_bf16_nvfp4(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmNvfp4QuantBf16Args& a) {
    return loopy_launch_pdl_if(pdl, glm_quant_bf16_nvfp4_kernel, dim3(n_tok), dim3(1024), 0, stream, a);
}

cudaError_t glm_launch_fast_vec_nvfp4(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmFastVecNvfp4Args& a) {
    if (a.k == 6656u && a.mode == 0u && a.cvec == nullptr) {
        if (a.conv_dyn == nullptr && a.q1 != nullptr && a.skip_tok_below == 0u && a.quant_tok_off == 0u) {
            return a.two_term != 0u
                ? loopy_launch_pdl_if(pdl, glm_sandwich_6656_nvfp4_kernel<true>, dim3(n_tok), dim3(416), 0, stream, a)
                : loopy_launch_pdl_if(pdl, glm_sandwich_6656_nvfp4_kernel<false>, dim3(n_tok), dim3(416), 0, stream, a);
        }
        if (a.q1 == nullptr) {
            return loopy_launch_pdl_if(pdl, glm_sandwich_6656_conv_nvfp4_kernel<false, false>, dim3(n_tok), dim3(416), 0, stream, a);
        }
        return a.two_term != 0u
            ? loopy_launch_pdl_if(pdl, glm_sandwich_6656_conv_nvfp4_kernel<true, true>, dim3(n_tok), dim3(416), 0, stream, a)
            : loopy_launch_pdl_if(pdl, glm_sandwich_6656_conv_nvfp4_kernel<false, true>, dim3(n_tok), dim3(416), 0, stream, a);
    }
    return loopy_launch_pdl_if(pdl, glm_fast_vec_nvfp4_kernel, dim3(n_tok), dim3(1024), 0, stream, a);
}

// ---------------------------------------------------------------------------------------------
// 2-Stage 1-Bit Sign-Screened LM Head (`NVFP4` & `G256`)
// ---------------------------------------------------------------------------------------------

namespace {

__device__ __forceinline__ void mma_s8_k16_fast(int32_t c[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint32_t fp4x4_to_s8x4_fast(uint32_t v16) {
    const uint32_t m = v16 & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, m);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m);
    return __byte_perm(pos, neg, 0x3210u | ((v16 & 0x8888u) >> 1));
}

__device__ __forceinline__ float ue4m3_half_f32_fast(uint32_t c) {
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    const float norm = __uint_as_float(((e + 119u) << 23) | (m << 20));
    return e == 0u ? (static_cast<float>(m) * 0.0009765625f) : norm;
}

// Branchless 4-bit sign nibble (`0 -> +1`, `1 -> -1`) expansion to four packed `int8_t`s in `{-1, +1}`.
__device__ __forceinline__ uint32_t expand_sign_nibble_s8x4(uint32_t bits4) {
    return (((bits4 * 0x00204081u) & 0x01010101u) * 254u) | 0x01010101u;
}

// One warp (`32` threads) per `(rt, g)` weight tile (`grid = dim3(n_groups, (n_rt + 7) / 8)`, `block = 256`):
// Unpacks exact `NVFP4` or `G256` weights into `512 B/tile` 1-bit sign fragments (`1` `uint4` per lane)
// plus `32 B/tile` optimal Lloyd-Max FP16 L1 group scales (`mean(|W|) * 256 = sum(|W|)`).
__global__ void __launch_bounds__(256) glm_build_head_sign_index_kernel(GlmHeadSignBuildArgs a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t g = blockIdx.x;
    const uint32_t rt = blockIdx.y * 8u + warp;
    if (rt >= a.n_rt || g >= a.n_groups) {
        return;
    }

    const uint64_t tile_idx = static_cast<uint64_t>(rt) * a.n_groups + g;
    uint16_t step_signs[8];
    float sum_abs_r0 = 0.0f;
    float sum_abs_r8 = 0.0f;

    if (a.wmode == GLM_WMODE_NVFP4) {
        const uint8_t* tp = a.tiles + tile_idx * GLM_NVFP4_TILE_BYTES;
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        const uint4 sfa_r0 = __ldg(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u);
        const uint4 sfa_r8 = __ldg(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u + 1u);
        const float2 w_gs = __ldg(reinterpret_cast<const float2*>(tp + 2304u) + grp);
        const uint32_t sfa0_m[4] = {sfa_r0.x, sfa_r0.y, sfa_r0.z, sfa_r0.w};
        const uint32_t sfa8_m[4] = {sfa_r8.x, sfa_r8.y, sfa_r8.z, sfa_r8.w};

        #pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) {
            const uint4 wm = __ldg(wp + m);
            #pragma unroll
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                const uint32_t s = 2u * m + sub;
                const uint32_t src_r0 = (sub == 0u) ? wm.x : wm.z;
                const uint32_t src_r8 = (sub == 0u) ? wm.y : wm.w;
                uint32_t w16_bits = 0u;
                #pragma unroll
                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint32_t q = 2u * sub + half;
                    const uint32_t src_lane = 4u * grp + half * 2u + (tig >> 1);
                    const uint32_t shift = (tig & 1u) * 16u;
                    const uint32_t nibs_r0 = (__shfl_sync(0xFFFFFFFFu, src_r0, src_lane) >> shift) & 0xFFFFu;
                    const uint32_t nibs_r8 = (__shfl_sync(0xFFFFFFFFu, src_r8, src_lane) >> shift) & 0xFFFFu;
                    const float sc0 = fp4_ue4m3_val((sfa0_m[m] >> (8u * q)) & 0xFFu) * w_gs.x;
                    const float sc8 = fp4_ue4m3_val((sfa8_m[m] >> (8u * q)) & 0xFFu) * w_gs.y;
                    uint32_t sbits0 = 0u;
                    uint32_t sbits8 = 0u;
                    #pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        const uint32_t c0 = (nibs_r0 >> (4u * j)) & 0xFu;
                        const uint32_t c8 = (nibs_r8 >> (4u * j)) & 0xFu;
                        const float v0 = fp4_e2m1_val(c0) * sc0;
                        const float v8 = fp4_e2m1_val(c8) * sc8;
                        if (v0 < 0.0f) sbits0 |= (1u << j);
                        if (v8 < 0.0f) sbits8 |= (1u << j);
                        sum_abs_r0 += fabsf(v0);
                        sum_abs_r8 += fabsf(v8);
                    }
                    w16_bits |= (sbits0 << (8u * half)) | (sbits8 << (8u * half + 4u));
                }
                step_signs[s] = static_cast<uint16_t>(w16_bits);
            }
        }
    } else {
        const uint8_t* tp = a.tiles + tile_idx * GLM_TILE_BYTES;
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        const float4 gt = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
        uint4 w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldg(wp + i);
        }
        #pragma unroll
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint4 wv = w[s >> 1];
            const uint32_t lo = (s & 1u) ? wv.z : wv.x;
            const uint32_t hi = (s & 1u) ? wv.w : wv.y;
            const uint32_t halves[2] = {lo, hi};
            uint32_t w16_bits = 0u;
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t h32 = halves[half];
                uint32_t sbits0 = 0u;
                uint32_t sbits8 = 0u;
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    const int32_t q0 = static_cast<int32_t>((h32 >> (4u * j)) & 0xFu);
                    const int32_t q8 = static_cast<int32_t>((h32 >> (16u + 4u * j)) & 0xFu);
                    const float v0 = gt.x * static_cast<float>(q0 - 8) + gt.y;
                    const float v8 = gt.z * static_cast<float>(q8 - 8) + gt.w;
                    if (v0 < 0.0f) sbits0 |= (1u << j);
                    if (v8 < 0.0f) sbits8 |= (1u << j);
                    sum_abs_r0 += fabsf(v0);
                    sum_abs_r8 += fabsf(v8);
                }
                w16_bits |= (sbits0 << (8u * half)) | (sbits8 << (8u * half + 4u));
            }
            step_signs[s] = static_cast<uint16_t>(w16_bits);
        }
    }

    sum_abs_r0 += __shfl_xor_sync(0xFFFFFFFFu, sum_abs_r0, 1);
    sum_abs_r0 += __shfl_xor_sync(0xFFFFFFFFu, sum_abs_r0, 2);
    sum_abs_r8 += __shfl_xor_sync(0xFFFFFFFFu, sum_abs_r8, 1);
    sum_abs_r8 += __shfl_xor_sync(0xFFFFFFFFu, sum_abs_r8, 2);

    uint4 packed;
    packed.x = static_cast<uint32_t>(step_signs[0]) | (static_cast<uint32_t>(step_signs[1]) << 16);
    packed.y = static_cast<uint32_t>(step_signs[2]) | (static_cast<uint32_t>(step_signs[3]) << 16);
    packed.z = static_cast<uint32_t>(step_signs[4]) | (static_cast<uint32_t>(step_signs[5]) << 16);
    packed.w = static_cast<uint32_t>(step_signs[6]) | (static_cast<uint32_t>(step_signs[7]) << 16);
    a.sign_bits[tile_idx * 32u + lane] = packed;

    if (tig == 0u) {
        const __half2 h2 = __floats2half2_rn(fminf(sum_abs_r0, 65500.0f), fminf(sum_abs_r8, 65500.0f));
        uint32_t hbits = 0u;
        __builtin_memcpy(&hbits, &h2, sizeof(uint32_t));
        a.sign_scales[tile_idx * 8u + grp] = hbits;
    }
}

// Fast 256-thread (8-warp, 32 B SMEM) FP32 -> INT8 `mma.m16n8k32` B-operand fragment quantizer for Stage 1 (+ G256 gsum).
__global__ void __launch_bounds__(256) glm_quant_s8_frag_kernel(
    const float* h_in, int8_t* codes, float* act_scale, int32_t* gsum,
    uint32_t k, uint32_t code_stride, uint32_t gsum_stride
) {
    __shared__ float red[8];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = k / 256u;
    const float* h = h_in + static_cast<uint64_t>(t) * k;

    float amax = 0.0f;
    for (uint32_t g = warp; g < n_groups; g += 8u) {
        float v[8];
        fast_ld8_act(h + g * 256u + lane * 8u, v);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            amax = fmaxf(amax, fabsf(v[j]));
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    if (lane == 0u) {
        red[warp] = amax;
    }
    __syncthreads();
    float row_max = red[0];
    #pragma unroll
    for (uint32_t w = 1; w < 8u; ++w) {
        row_max = fmaxf(row_max, red[w]);
    }
    const float scale = row_max > 0.0f ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_scale = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        act_scale[t] = scale;
    }

    const uint32_t q = lane & 3u;
    const uint32_t frag_off = (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
    for (uint32_t g = warp; g < n_groups; g += 8u) {
        float v[8];
        fast_ld8_act(h + g * 256u + lane * 8u, v);
        uint32_t lo32 = 0u;
        uint32_t hi32 = 0u;
        int32_t gs = 0;
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            int32_t c0 = __float2int_rn(v[j] * inv_scale);
            int32_t c1 = __float2int_rn(v[j + 4u] * inv_scale);
            c0 = max(-127, min(127, c0));
            c1 = max(-127, min(127, c1));
            gs += c0 + c1;
            lo32 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c0))) << (8u * j);
            hi32 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c1))) << (8u * j);
        }
        const uint64_t at = static_cast<uint64_t>(t) * code_stride + g * 256u + frag_off;
        *reinterpret_cast<uint32_t*>(codes + at) = lo32;
        *reinterpret_cast<uint32_t*>(codes + at + 64u) = hi32;
        if (gsum != nullptr) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                gs += __shfl_xor_sync(0xFFFFFFFFu, gs, o);
            }
            if (lane == 0u) {
                gsum[static_cast<uint64_t>(t) * gsum_stride + g] = gs;
            }
        }
    }
}

// Stage-1 1-Bit Sign-Matrix Tensor-Core Screen (`mma.m16n8k32.s32.s8.s8.s32`, 4 warps/CTA):
// Expands 1-bit sign nibbles into `+1/-1` `s8`, accumulates L1-scaled group inner products across
// all 16 rows of tile `rt`, reduces the 16-row tile max inside the warp in 3 shuffles (`0` SMEM),
// and writes compact `[n_tok][n_rt]` tile scores into L2 cache.
template <int NTG>
__global__ void __launch_bounds__(128) glm_head_sign_screen_kernel(GlmHeadSignScreenArgs a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * static_cast<uint32_t>(NTG));
    const uint32_t rt = blockIdx.y * 4u + warp;
    if (rt >= a.n_rt || tok0 >= a.n_tok) {
        GLM_PDL_GEMM_WAIT();
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint64_t tile_base = static_cast<uint64_t>(rt) * a.n_groups;
    uint4 sg = __ldcs(a.sign_bits + tile_base * 32u + lane);
    uint32_t sc_bits = __ldcs(a.sign_scales + tile_base * 8u + grp);
    GLM_PDL_GEMM_WAIT();

    float acc[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f;
        acc[tg][1] = 0.0f;
        acc[tg][2] = 0.0f;
        acc[tg][3] = 0.0f;
    }

    for (uint32_t g = 0; g < a.n_groups; ++g) {
        const uint4 cur_sg = sg;
        const float2 sc = unpack_h2_f2(sc_bits);
        if (g + 1u < a.n_groups) {
            sg = __ldcs(a.sign_bits + (tile_base + g + 1u) * 32u + lane);
            sc_bits = __ldcs(a.sign_scales + (tile_base + g + 1u) * 8u + grp);
        }

        const uint32_t sg_words[4] = {cur_sg.x, cur_sg.y, cur_sg.z, cur_sg.w};
        int32_t c_tg[NTG][4];
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            c_tg[tg][0] = 0;
            c_tg[tg][1] = 0;
            c_tg[tg][2] = 0;
            c_tg[tg][3] = 0;
        }

        #pragma unroll
        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[NTG][2];
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                if (tok < a.n_tok) {
                    const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                    bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                    bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                } else {
                    bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                    bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
            for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                const uint32_t s = hb * 4u + s4;
                const uint32_t w16 = (sg_words[s >> 1] >> ((s & 1u) * 16u)) & 0xFFFFu;
                const uint32_t av[4] = {
                    expand_sign_nibble_s8x4(w16 & 0xFu),
                    expand_sign_nibble_s8x4((w16 >> 4) & 0xFu),
                    expand_sign_nibble_s8x4((w16 >> 8) & 0xFu),
                    expand_sign_nibble_s8x4((w16 >> 12) & 0xFu),
                };
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint4 bv = bq[tg][s4 >> 1];
                    mma_s8(c_tg[tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                }
            }
        }

        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            acc[tg][0] = fmaf(sc.x, static_cast<float>(c_tg[tg][0]), acc[tg][0]);
            acc[tg][1] = fmaf(sc.x, static_cast<float>(c_tg[tg][1]), acc[tg][1]);
            acc[tg][2] = fmaf(sc.y, static_cast<float>(c_tg[tg][2]), acc[tg][2]);
            acc[tg][3] = fmaf(sc.y, static_cast<float>(c_tg[tg][3]), acc[tg][3]);
        }
    }

    GLM_PDL_GEMM_EPILOGUE();
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        float m_ta = fmaxf(acc[tg][0], acc[tg][2]);
        float m_tb = fmaxf(acc[tg][1], acc[tg][3]);
        #pragma unroll
        for (int mask = 16; mask >= 4; mask >>= 1) {
            m_ta = fmaxf(m_ta, __shfl_xor_sync(0xFFFFFFFFu, m_ta, mask));
            m_tb = fmaxf(m_tb, __shfl_xor_sync(0xFFFFFFFFu, m_tb, mask));
        }
        if (grp == 0u) {
            const uint32_t ta = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig;
            const uint32_t tb = ta + 1u;
            if (ta < a.n_tok) {
                a.tile_scores[static_cast<uint64_t>(ta) * a.n_rt + rt] = m_ta;
            }
            if (tb < a.n_tok) {
                a.tile_scores[static_cast<uint64_t>(tb) * a.n_rt + rt] = m_tb;
            }
        }
    }
}

// Single-CTA (`1024` threads) normalized cross-token Top-`K_tiles` (`512` drafter / `1024..2048` target)
// histogram selector + ascending 2048-way Bitonic Sort across `M = 1..256` tokens (preserving exact
// deterministic tie-breaking and monotonic GDDR7 address order in Stage 2).
__global__ void __launch_bounds__(1024) glm_head_screen_select_kernel(GlmHeadSignScreenArgs a) {
    __shared__ float s_mean[256];
    __shared__ float s_inv_span[256];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_red[32];
    __shared__ uint32_t s_sel[2048];
    __shared__ float s_lo;
    __shared__ float s_hi;
    __shared__ uint32_t s_out_cnt;

    LOOPY_PDL_ENTRY();
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_tok = a.n_tok <= 256u ? a.n_tok : 256u;
    const uint32_t k_tiles = a.k_tiles <= 2048u ? a.k_tiles : 2048u;

    if (a.n_rt <= k_tiles) {
        for (uint32_t dst_rt = tid; dst_rt < a.n_rt; dst_rt += 1024u) {
            a.sel_tiles[dst_rt] = dst_rt;
            for (uint32_t rr = 0; rr < 16u; ++rr) {
                const uint32_t raw_r = dst_rt * 16u + rr;
                a.sel_row_map[raw_r] = a.base_row_map != nullptr ? __ldg(a.base_row_map + raw_r) : raw_r;
            }
        }
        return;
    }

    if (tid < 256u) {
        s_hist[tid] = 0u;
    }
    if (tid == 0u) {
        s_out_cnt = 0u;
    }

    // 1. Parallel per-token `(mean_t, max_t)` reduction (`1` warp per token, `0` barriers in loop).
    for (uint32_t t = warp; t < n_tok; t += 32u) {
        const float* row = a.tile_scores + static_cast<uint64_t>(t) * a.n_rt;
        float tmax = -INFINITY;
        float tsum = 0.0f;
        for (uint32_t rt = lane; rt < a.n_rt; rt += 32u) {
            const float v = loopy_ld_act(row + rt);
            tmax = fmaxf(tmax, v);
            tsum += v;
        }
        for (int o = 16; o > 0; o >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, o));
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, o);
        }
        if (lane == 0u) {
            const float mu = tsum / static_cast<float>(a.n_rt);
            s_mean[t] = mu;
            s_inv_span[t] = 1.0f / fmaxf(tmax - mu, 1e-5f);
        }
    }
    __syncthreads();

    // 2. Compute cross-token normalized tile utility `U_rt` in registers (`<= 16` items/thread for vocab <= 262K)
    //    and populate 256-bin histogram over `[-3.0, 1.0]`.
    constexpr uint32_t kMaxReg = 16u;
    float reg_u[kMaxReg];
    const bool use_reg = (a.n_rt <= kMaxReg * 1024u);

    const auto eval_u = [&](uint32_t rt) -> float {
        float best_u = -1e30f;
        for (uint32_t t = 0; t < n_tok; ++t) {
            const float v = loopy_ld_act(a.tile_scores + static_cast<uint64_t>(t) * a.n_rt + rt);
            const float u = (v - s_mean[t]) * s_inv_span[t];
            best_u = fmaxf(best_u, u);
        }
        return best_u;
    };

    for (uint32_t it = 0; it * 1024u + tid < a.n_rt; ++it) {
        const uint32_t rt = it * 1024u + tid;
        const float u = eval_u(rt);
        if (use_reg && it < kMaxReg) {
            reg_u[it] = u;
        }
        const float clamped = fminf(fmaxf(u, -3.0f), 1.0f);
        const uint32_t bin = min(255u, static_cast<uint32_t>((1.0f - clamped) * 63.75f));
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    // 3. Locate cut bin in 256-bin histogram and refine threshold with 10-step register binary search.
    if (tid == 0u) {
        uint32_t cum = 0u;
        uint32_t cut_bin = 255u;
        for (uint32_t b = 0; b < 256u; ++b) {
            const uint32_t next_cum = cum + s_hist[b];
            if (next_cum >= k_tiles) {
                cut_bin = b;
                break;
            }
            cum = next_cum;
        }
        if (cut_bin == 255u) {
            s_lo = -1e6f;
            s_hi = 1.0f - 255.0f / 63.75f + 0.02f;
        } else {
            s_hi = 1.0f - static_cast<float>(cut_bin) / 63.75f + 1e-4f;
            s_lo = 1.0f - static_cast<float>(cut_bin + 1u) / 63.75f - 1e-4f;
        }
    }
    __syncthreads();

    float lo = s_lo;
    float hi = s_hi;
    for (int step = 0; step < 10; ++step) {
        const float mid = 0.5f * (lo + hi);
        uint32_t my_cnt = 0u;
        for (uint32_t it = 0; it * 1024u + tid < a.n_rt; ++it) {
            const float u = (use_reg && it < kMaxReg) ? reg_u[it] : eval_u(it * 1024u + tid);
            if (u >= mid) {
                ++my_cnt;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            my_cnt += __shfl_xor_sync(0xFFFFFFFFu, my_cnt, o);
        }
        if (lane == 0u) {
            s_red[warp] = my_cnt;
        }
        __syncthreads();
        if (warp == 0u) {
            uint32_t w = s_red[lane];
            for (int o = 16; o > 0; o >>= 1) {
                w += __shfl_xor_sync(0xFFFFFFFFu, w, o);
            }
            if (lane == 0u) {
                s_red[0] = w;
            }
        }
        __syncthreads();
        if (s_red[0] >= k_tiles) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // 4. Compact strictly-above-`hi` winners first, then boundary `[lo, hi]` ties up to `k_tiles`.
    s_sel[tid] = 0xFFFFFFFFu;
    s_sel[tid + 1024u] = 0xFFFFFFFFu;
    __syncthreads();

    for (uint32_t it = 0; it * 1024u + tid < a.n_rt; ++it) {
        const uint32_t rt = it * 1024u + tid;
        const float u = (use_reg && it < kMaxReg) ? reg_u[it] : eval_u(rt);
        if (u > hi) {
            const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < k_tiles) {
                s_sel[pos] = rt;
            }
        }
    }
    __syncthreads();

    for (uint32_t it = 0; it * 1024u + tid < a.n_rt; ++it) {
        if (s_out_cnt >= k_tiles) {
            break;
        }
        const uint32_t rt = it * 1024u + tid;
        const float u = (use_reg && it < kMaxReg) ? reg_u[it] : eval_u(rt);
        if (u >= lo && u <= hi) {
            const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < k_tiles) {
                s_sel[pos] = rt;
            }
        }
    }
    __syncthreads();

    for (uint32_t pos = tid; pos < k_tiles; pos += 1024u) {
        if (s_sel[pos] == 0xFFFFFFFFu) {
            s_sel[pos] = pos % a.n_rt;
        }
    }
    __syncthreads();

    // 5. Ascending 1024-thread (2-elements/thread) 2048-way Bitonic Sort (`0xFFFFFFFFu` padding sinks to `[k_tiles..2048)`).
    for (uint32_t k = 2u; k <= 2048u; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const uint32_t lo_idx = ((tid / j) * (2u * j)) + (tid & (j - 1u));
            const uint32_t hi_idx = lo_idx ^ j;
            const bool asc = ((lo_idx & k) == 0u);
            const uint32_t vi = s_sel[lo_idx];
            const uint32_t vj = s_sel[hi_idx];
            if ((vi > vj) == asc) {
                s_sel[lo_idx] = vj;
                s_sel[hi_idx] = vi;
            }
            __syncthreads();
        }
    }

    // 6. Write sorted winning tile indices and coherent `sel_row_map` (`[k_tiles * 16]`).
    for (uint32_t dst_rt = tid; dst_rt < k_tiles; dst_rt += 1024u) {
        const uint32_t src_rt = s_sel[dst_rt];
        a.sel_tiles[dst_rt] = src_rt;
        const uint32_t dst_base = dst_rt * 16u;
        const uint32_t src_base = src_rt * 16u;
        if (a.base_row_map != nullptr) {
            #pragma unroll
            for (uint32_t rr = 0; rr < 16u; ++rr) {
                a.sel_row_map[dst_base + rr] = __ldg(a.base_row_map + src_base + rr);
            }
        } else {
            #pragma unroll
            for (uint32_t rr = 0; rr < 16u; ++rr) {
                a.sel_row_map[dst_base + rr] = src_base + rr;
            }
        }
    }
}

// Stage-2 Sparse Exact 4-Bit LM Head GEMM (`6`-Warp Intra-CTA Split-K `mxf4nvf4`, `0` Split-K partials):
// Evaluates ONLY the `k_tiles` (`512` drafter / `1,024` target) winning 16-row tiles selected by Stage 1.
template <int NTG, int KWARPS, bool NATIVE, bool TWO_W, bool TWO_A>
__global__ void __launch_bounds__(KWARPS * 32) glm_head_indexed_nvfp4_kernel(GlmHeadIndexedGemmArgs a) {
    __shared__ float sm_red[KWARPS][16][8 * NTG];
    constexpr uint32_t kTileStep = NATIVE ? GLM_NVFP4_TILE_BYTES : GLM_TILE_BYTES;
    constexpr uint32_t kSfa2 = 0x40404040u;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * static_cast<uint32_t>(NTG));
    const uint32_t dst_rt = blockIdx.y;

    GLM_PDL_GEMM_WAIT();
    if (dst_rt >= a.k_tiles || tok0 >= a.n_tok) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint32_t src_rt = loopy_ld_act(a.sel_tiles + dst_rt);
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(warp) * a.n_groups / static_cast<uint32_t>(KWARPS));
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(warp + 1u) * a.n_groups / static_cast<uint32_t>(KWARPS));
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(src_rt) * a.n_groups + g0) * kTileStep;

    float acc[NTG][4];
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        acc[o][0] = 0.0f;
        acc[o][1] = 0.0f;
        acc[o][2] = 0.0f;
        acc[o][3] = 0.0f;
    }

    uint4 wn[4];
    uint4 sfa4 = make_uint4(0u, 0u, 0u, 0u);
    float2 w_gs = make_float2(0.0f, 0.0f);
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (g0 < g1) {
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

    for (uint32_t g = g0; g < g1; ++g) {
        uint32_t a_hi[4][4];
        uint32_t a_lo[4][4];
        uint32_t sfa_m[4];
        const float2 gs_cur = w_gs;
        const float4 gt = gn;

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

        if (g + 1u < g1) {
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
            const uint32_t tk = tok0 + static_cast<uint32_t>(o) * 8u + grp;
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
                const uint32_t ta = tok0 + static_cast<uint32_t>(o) * 8u + 2u * tig;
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

    GLM_PDL_GEMM_EPILOGUE();
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        const uint32_t ta_l = static_cast<uint32_t>(o) * 8u + 2u * tig;
        sm_red[warp][grp][ta_l] = acc[o][0];
        sm_red[warp][grp][ta_l + 1u] = acc[o][1];
        sm_red[warp][grp + 8u][ta_l] = acc[o][2];
        sm_red[warp][grp + 8u][ta_l + 1u] = acc[o][3];
    }
    __syncthreads();

    const uint32_t out_stride = a.k_tiles * 16u;
    constexpr uint32_t kTotalOut = 16u * 8u * static_cast<uint32_t>(NTG);
    for (uint32_t idx = tid; idx < kTotalOut; idx += static_cast<uint32_t>(KWARPS) * 32u) {
        const uint32_t row = idx / (8u * static_cast<uint32_t>(NTG));
        const uint32_t tl = idx - row * (8u * static_cast<uint32_t>(NTG));
        const uint32_t tok = tok0 + tl;
        if (tok < a.n_tok) {
            float sum = sm_red[0][row][tl];
            #pragma unroll
            for (int w = 1; w < KWARPS; ++w) {
                sum += sm_red[w][row][tl];
            }
            a.out[static_cast<uint64_t>(tok) * out_stride + dst_rt * 16u + row] =
                sum * loopy_ld_act(a.gscale + tok);
        }
    }
}

// Stage-2 Sparse Exact 4-Bit LM Head GEMM on INT8 Tensor Cores (`sm_80/86/89/90/120`, supporting
// both `GLM_WMODE_G256` with pre-seeded `-8 * gsum` zero-point accumulator and `GLM_WMODE_NVFP4`).
template <int NTG, int KWARPS, bool NATIVE_NVFP4>
__global__ void __launch_bounds__(KWARPS * 32) glm_head_indexed_s8_kernel(GlmHeadIndexedGemmArgs a) {
    __shared__ float sm_red[KWARPS][16][8 * NTG];
    constexpr uint32_t kTileStep = NATIVE_NVFP4 ? GLM_NVFP4_TILE_BYTES : GLM_TILE_BYTES;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * static_cast<uint32_t>(NTG));
    const uint32_t dst_rt = blockIdx.y;

    GLM_PDL_GEMM_WAIT();
    if (dst_rt >= a.k_tiles || tok0 >= a.n_tok) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    const uint32_t src_rt = loopy_ld_act(a.sel_tiles + dst_rt);
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(warp) * a.n_groups / static_cast<uint32_t>(KWARPS));
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(warp + 1u) * a.n_groups / static_cast<uint32_t>(KWARPS));
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(src_rt) * a.n_groups + g0) * kTileStep;

    float acc[NTG][4];
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        acc[o][0] = 0.0f;
        acc[o][1] = 0.0f;
        acc[o][2] = 0.0f;
        acc[o][3] = 0.0f;
    }

    for (uint32_t g = g0; g < g1; ++g, tp += kTileStep) {
        uint4 w[4];
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldcs(wp + i);
        }

        if constexpr (NATIVE_NVFP4) {
            const uint4 sfa_r0 = __ldcs(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u);
            const uint4 sfa_r8 = __ldcs(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u + 1u);
            const float2 gs_cur = __ldcs(reinterpret_cast<const float2*>(tp + 2304u) + grp);
            const uint32_t sfa0_m[4] = {sfa_r0.x, sfa_r0.y, sfa_r0.z, sfa_r0.w};
            const uint32_t sfa8_m[4] = {sfa_r8.x, sfa_r8.y, sfa_r8.z, sfa_r8.w};

            #pragma unroll
            for (uint32_t hb = 0; hb < 2u; ++hb) {
                uint4 bq[NTG][2];
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                    if (tok < a.n_tok) {
                        const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                        bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                        bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                    } else {
                        bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                        bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                #pragma unroll
                for (uint32_t m_local = 0; m_local < 2u; ++m_local) {
                    const uint32_t m = hb * 2u + m_local;
                    const uint4 wm = w[m];
                    #pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        const uint32_t src_r0 = (q < 2u) ? wm.x : wm.z;
                        const uint32_t src_r8 = (q < 2u) ? wm.y : wm.w;
                        const uint32_t src_lane = 4u * grp + (q & 1u) * 2u + (tig >> 1);
                        const uint32_t shift = (tig & 1u) * 16u;
                        const uint32_t ra0 = fp4x4_to_s8x4_fast((__shfl_sync(0xFFFFFFFFu, src_r0, src_lane) >> shift) & 0xFFFFu);
                        const uint32_t ra1 = fp4x4_to_s8x4_fast((__shfl_sync(0xFFFFFFFFu, src_r8, src_lane) >> shift) & 0xFFFFu);
                        const float sc0 = ue4m3_half_f32_fast((sfa0_m[m] >> (8u * q)) & 0xFFu) * gs_cur.x;
                        const float sc8 = ue4m3_half_f32_fast((sfa8_m[m] >> (8u * q)) & 0xFFu) * gs_cur.y;
                        const uint32_t s4 = m_local * 2u + (q >> 1);
                        #pragma unroll
                        for (int tg = 0; tg < NTG; ++tg) {
                            int32_t cq[4] = {0, 0, 0, 0};
                            const uint4 bv = bq[tg][s4 >> 1];
                            const uint32_t b_h0 = (s4 & 1u) ? bv.z : bv.x;
                            const uint32_t b_h1 = (s4 & 1u) ? bv.w : bv.y;
                            mma_s8_k16_fast(cq, ra0, ra1, (q & 1u) ? b_h1 : b_h0);
                            acc[tg][0] = fmaf(sc0, static_cast<float>(cq[0]), acc[tg][0]);
                            acc[tg][1] = fmaf(sc0, static_cast<float>(cq[1]), acc[tg][1]);
                            acc[tg][2] = fmaf(sc8, static_cast<float>(cq[2]), acc[tg][2]);
                            acc[tg][3] = fmaf(sc8, static_cast<float>(cq[3]), acc[tg][3]);
                        }
                    }
                }
            }
        } else {
            const float4 gt = __ldcs(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
            int32_t gs[NTG][2];
            int32_t c_tg[NTG][4];
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t ta = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig;
                const int32_t sa = ta < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta) * a.group_stride + g) : 0;
                const int32_t sb = (ta + 1u) < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta + 1u) * a.group_stride + g) : 0;
                gs[tg][0] = sa;
                gs[tg][1] = sb;
                // Pre-seed `-8 * gsum` zero-point offset directly into Tensor Core s32 accumulators!
                c_tg[tg][0] = -8 * sa;
                c_tg[tg][1] = -8 * sb;
                c_tg[tg][2] = -8 * sa;
                c_tg[tg][3] = -8 * sb;
            }
            #pragma unroll
            for (uint32_t hb = 0; hb < 2u; ++hb) {
                uint4 bq[NTG][2];
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                    if (tok < a.n_tok) {
                        const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                        bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                        bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                    } else {
                        bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                        bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                #pragma unroll
                for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                    const uint32_t s = hb * 4u + s4;
                    const uint4 wv = w[s >> 1];
                    const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                    const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                    const uint32_t av[4] = {spread4(lo), spread4(lo >> 16), spread4(hi), spread4(hi >> 16)};
                    #pragma unroll
                    for (int tg = 0; tg < NTG; ++tg) {
                        const uint4 bv = bq[tg][s4 >> 1];
                        mma_s8(c_tg[tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                    }
                }
            }
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const float sa_f = static_cast<float>(gs[tg][0]);
                const float sb_f = static_cast<float>(gs[tg][1]);
                acc[tg][0] = fmaf(gt.x, static_cast<float>(c_tg[tg][0]), fmaf(gt.y, sa_f, acc[tg][0]));
                acc[tg][1] = fmaf(gt.x, static_cast<float>(c_tg[tg][1]), fmaf(gt.y, sb_f, acc[tg][1]));
                acc[tg][2] = fmaf(gt.z, static_cast<float>(c_tg[tg][2]), fmaf(gt.w, sa_f, acc[tg][2]));
                acc[tg][3] = fmaf(gt.z, static_cast<float>(c_tg[tg][3]), fmaf(gt.w, sb_f, acc[tg][3]));
            }
        }
    }

    GLM_PDL_GEMM_EPILOGUE();
    #pragma unroll
    for (int o = 0; o < NTG; ++o) {
        const uint32_t ta_l = static_cast<uint32_t>(o) * 8u + 2u * tig;
        sm_red[warp][grp][ta_l] = acc[o][0];
        sm_red[warp][grp][ta_l + 1u] = acc[o][1];
        sm_red[warp][grp + 8u][ta_l] = acc[o][2];
        sm_red[warp][grp + 8u][ta_l + 1u] = acc[o][3];
    }
    __syncthreads();

    const uint32_t out_stride = a.k_tiles * 16u;
    constexpr uint32_t kTotalOut = 16u * 8u * static_cast<uint32_t>(NTG);
    for (uint32_t idx = tid; idx < kTotalOut; idx += static_cast<uint32_t>(KWARPS) * 32u) {
        const uint32_t row = idx / (8u * static_cast<uint32_t>(NTG));
        const uint32_t tl = idx - row * (8u * static_cast<uint32_t>(NTG));
        const uint32_t tok = tok0 + tl;
        if (tok < a.n_tok) {
            float sum = sm_red[0][row][tl];
            #pragma unroll
            for (int w = 1; w < KWARPS; ++w) {
                sum += sm_red[w][row][tl];
            }
            a.out[static_cast<uint64_t>(tok) * out_stride + dst_rt * 16u + row] =
                sum * loopy_ld_act(a.act_scale + tok);
        }
    }
}

}  // namespace

cudaError_t glm_launch_build_head_sign_index(cudaStream_t stream, const GlmHeadSignBuildArgs& a) {
    if (a.n_rt == 0u || a.n_groups == 0u) {
        return cudaSuccess;
    }
    const dim3 grid(a.n_groups, (a.n_rt + 7u) / 8u);
    glm_build_head_sign_index_kernel<<<grid, dim3(256), 0, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t glm_launch_head_sign_screen(cudaStream_t stream, bool pdl, const GlmHeadSignScreenArgs& a) {
    if (a.n_tok == 0u || a.n_rt == 0u) {
        return cudaSuccess;
    }
    if (a.codes_ready == 0u) {
        const cudaError_t qe = loopy_launch_pdl_if(
            pdl, glm_quant_s8_frag_kernel, dim3(a.n_tok), dim3(256), 0, stream,
            a.h_in, a.codes, a.act_scale, a.gsum, a.k, a.code_stride, a.gsum_stride);
        if (qe != cudaSuccess) return qe;
    }
    const uint32_t y_ctas = (a.n_rt + 3u) / 4u;
    cudaError_t se = cudaSuccess;
    if (a.n_tok <= 8u) {
        se = loopy_launch_pdl_if(pdl, glm_head_sign_screen_kernel<1>, dim3(1u, y_ctas), dim3(128), 0, stream, a);
    } else if (a.n_tok <= 16u) {
        se = loopy_launch_pdl_if(pdl, glm_head_sign_screen_kernel<2>, dim3(1u, y_ctas), dim3(128), 0, stream, a);
    } else {
        const uint32_t x_ctas = (a.n_tok + 31u) / 32u;
        se = loopy_launch_pdl_if(pdl, glm_head_sign_screen_kernel<4>, dim3(x_ctas, y_ctas), dim3(128), 0, stream, a);
    }
    if (se != cudaSuccess) return se;
    return loopy_launch_pdl_if(pdl, glm_head_screen_select_kernel, dim3(1), dim3(1024), 0, stream, a);
}

namespace {

template <bool NATIVE, bool TWO_W, bool TWO_A>
cudaError_t launch_head_indexed_nvfp4_dispatch(cudaStream_t stream, bool pdl, const GlmHeadIndexedGemmArgs& a) {
    constexpr int kW = 6;
    const dim3 block(kW * 32u);
    if (a.n_tok <= 8u) {
        return loopy_launch_pdl_if(pdl, glm_head_indexed_nvfp4_kernel<1, kW, NATIVE, TWO_W, TWO_A>, dim3(1u, a.k_tiles), block, 0, stream, a);
    }
    if (a.n_tok <= 16u) {
        return loopy_launch_pdl_if(pdl, glm_head_indexed_nvfp4_kernel<2, kW, NATIVE, TWO_W, TWO_A>, dim3(1u, a.k_tiles), block, 0, stream, a);
    }
    if (a.n_tok <= 24u) {
        return loopy_launch_pdl_if(pdl, glm_head_indexed_nvfp4_kernel<3, kW, NATIVE, TWO_W, TWO_A>, dim3(1u, a.k_tiles), block, 0, stream, a);
    }
    const uint32_t x_ctas = (a.n_tok + 31u) / 32u;
    return loopy_launch_pdl_if(pdl, glm_head_indexed_nvfp4_kernel<4, kW, NATIVE, TWO_W, TWO_A>, dim3(x_ctas, a.k_tiles), block, 0, stream, a);
}

template <bool NATIVE_NVFP4>
cudaError_t launch_head_indexed_s8_dispatch(cudaStream_t stream, bool pdl, const GlmHeadIndexedGemmArgs& a) {
    constexpr int kW = 6;
    const dim3 block(kW * 32u);
    if (a.n_tok <= 8u) {
        return loopy_launch_pdl_if(pdl, glm_head_indexed_s8_kernel<1, kW, NATIVE_NVFP4>, dim3(1u, a.k_tiles), block, 0, stream, a);
    }
    if (a.n_tok <= 16u) {
        return loopy_launch_pdl_if(pdl, glm_head_indexed_s8_kernel<2, kW, NATIVE_NVFP4>, dim3(1u, a.k_tiles), block, 0, stream, a);
    }
    if (a.n_tok <= 24u) {
        return loopy_launch_pdl_if(pdl, glm_head_indexed_s8_kernel<3, kW, NATIVE_NVFP4>, dim3(1u, a.k_tiles), block, 0, stream, a);
    }
    const uint32_t x_ctas = (a.n_tok + 31u) / 32u;
    return loopy_launch_pdl_if(pdl, glm_head_indexed_s8_kernel<4, kW, NATIVE_NVFP4>, dim3(x_ctas, a.k_tiles), block, 0, stream, a);
}

}  // namespace

cudaError_t glm_launch_head_indexed_gemm(cudaStream_t stream, bool pdl, const GlmHeadIndexedGemmArgs& a) {
    if (a.n_tok == 0u || a.k_tiles == 0u) {
        return cudaSuccess;
    }
    if (a.use_nvfp4_act != 0u) {
        if (a.wmode == GLM_WMODE_NVFP4) {
            return a.two_term_a != 0u
                ? launch_head_indexed_nvfp4_dispatch<true, false, true>(stream, pdl, a)
                : launch_head_indexed_nvfp4_dispatch<true, false, false>(stream, pdl, a);
        }
        if (a.two_term_w != 0u) {
            return launch_head_indexed_nvfp4_dispatch<false, true, true>(stream, pdl, a);
        }
        return a.two_term_a != 0u
            ? launch_head_indexed_nvfp4_dispatch<false, false, true>(stream, pdl, a)
            : launch_head_indexed_nvfp4_dispatch<false, false, false>(stream, pdl, a);
    }
    return a.wmode == GLM_WMODE_NVFP4
        ? launch_head_indexed_s8_dispatch<true>(stream, pdl, a)
        : launch_head_indexed_s8_dispatch<false>(stream, pdl, a);
}

namespace {

template <bool NATIVE, bool TWO_W, bool TWO_A>
cudaError_t launch_nvfp4_small_dispatch(cudaStream_t stream, bool pdl, const GlmNvfp4GemmArgs& a) {
    static const bool intrak_on = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_INTRAK");
        return v == nullptr || v[0] != '0';
    }();
    // Use 6-Warp Intra-CTA Split-K (`0` global Split-K partials, 100% 170-SM occupancy) whenever
    // `a.k_split == 1` and matrix dimensions are production-scale (`n_groups >= 6`, `n_rt >= 128`).
    if (intrak_on && a.k_split == 1u && a.n_groups >= 6u && a.n_rt >= 128u && a.n_tok <= 48u) {
        constexpr int kIntrakWarps = 6;
        const dim3 igrid(1u, a.n_rt);
        const dim3 iblock(kIntrakWarps * 32u);
        if (a.n_tok <= 8u) {
            return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_intrak_kernel<1, kIntrakWarps, NATIVE, TWO_W, TWO_A>, igrid, iblock, 0, stream, a);
        }
        if (a.n_tok <= 16u) {
            return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_intrak_kernel<2, kIntrakWarps, NATIVE, TWO_W, TWO_A>, igrid, iblock, 0, stream, a);
        }
        if (a.n_tok <= 24u) {
            return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_intrak_kernel<3, kIntrakWarps, NATIVE, TWO_W, TWO_A>, igrid, iblock, 0, stream, a);
        }
        if (a.n_tok <= 32u) {
            return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_intrak_kernel<4, kIntrakWarps, NATIVE, TWO_W, TWO_A>, igrid, iblock, 0, stream, a);
        }
        return loopy_launch_pdl_if(pdl, glm_gemm_nvfp4_intrak_kernel<6, kIntrakWarps, NATIVE, TWO_W, TWO_A>, igrid, iblock, 0, stream, a);
    }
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
    static const uint32_t small_swiglu_max = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_NVFP4_SWIGLU_MAX");
        if (v == nullptr || v[0] == '\0') return 24u;
        const int x = atoi(v);
        return static_cast<uint32_t>(x < 0 ? 0 : (x > 64 ? 64 : x));
    }();
    static const bool tma_on = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TMA");
        return v == nullptr || v[0] != '0';
    }();
    if (a.n_tok > small_swiglu_max) {
        const bool plain_pdl = pdl && a.n_tok <= 128u;
        const bool use_tma = NATIVE && tma_on && (a.host_tma_map != nullptr);
        if (a.n_tok <= 96u) {
            const dim3 grid((a.n_tok + 31u) / 32u, (a.n_ff_rt + 3u) / 4u);
            const size_t smem = GLM_NV2D_SWIGLU_SMEM(2u, TWO_A, NATIVE);
            if constexpr (NATIVE) {
                if (use_tma) {
                    return loopy_launch_pdl_if(
                        plain_pdl, glm_gemm_nvfp4_swiglu_2d_tma_kernel<2, TWO_A>,
                        grid, dim3(256), smem, stream, a, *a.host_tma_map);
                }
            }
            return loopy_launch_pdl_if(
                plain_pdl, glm_gemm_nvfp4_swiglu_2d_kernel<2, NATIVE, TWO_W, TWO_A>, grid, dim3(256), smem, stream, a);
        }
        const dim3 grid((a.n_tok + 63u) / 64u, (a.n_ff_rt + 3u) / 4u);
        const size_t smem = GLM_NV2D_SWIGLU_SMEM(4u, TWO_A, NATIVE);
        if constexpr (NATIVE) {
            if (use_tma) {
                return loopy_launch_pdl_if(
                    plain_pdl, glm_gemm_nvfp4_swiglu_2d_tma_kernel<4, TWO_A>,
                    grid, dim3(256), smem, stream, a, *a.host_tma_map);
                }
        }
        return loopy_launch_pdl_if(
            plain_pdl, glm_gemm_nvfp4_swiglu_2d_kernel<4, NATIVE, TWO_W, TWO_A>, grid, dim3(256), smem, stream, a);
    }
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
        if (v == nullptr || v[0] == '\0') return 32u;
        const int x = atoi(v);
        return static_cast<uint32_t>(x < 0 ? 0 : (x > 64 ? 64 : x));
    }();
    static const bool tma_on = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TMA");
        return v == nullptr || v[0] != '0';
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
    if (a.native_nvfp4 != 0u) {
        const bool plain_pdl = pdl && a.n_tok <= 128u;
        const bool use_tma = tma_on && (a.host_tma_map != nullptr);
        const uint32_t y_ctas = ((a.n_rt + 7u) / 8u) * a.k_split;
        // Wave-balanced 2D Warp-Tiled dispatch: use BM=32 (`WM_OCT=2`) when M<=128 so M=64..128
        // generates `2*52 = 104` to `4*52 = 208` CTAs, and BM=64 (`WM_OCT=4`) for M>128 (`208..544` CTAs).
        if (a.n_tok <= 128u || (a.n_tok <= 192u && y_ctas * ((a.n_tok + 63u) / 64u) < 170u)) {
            const dim3 grid((a.n_tok + 31u) / 32u, y_ctas);
            const size_t smem = GLM_NV2D_SMEM_BYTES(2u, a.two_term_a != 0u);
            if (use_tma) {
                return a.two_term_a != 0u
                    ? loopy_launch_pdl_if(plain_pdl, glm_gemm_native_nvfp4_2d_tma_kernel<2, true>, grid, dim3(256), smem, stream, a, *a.host_tma_map)
                    : loopy_launch_pdl_if(plain_pdl, glm_gemm_native_nvfp4_2d_tma_kernel<2, false>, grid, dim3(256), smem, stream, a, *a.host_tma_map);
            }
            return a.two_term_a != 0u
                ? loopy_launch_pdl_if(plain_pdl, glm_gemm_native_nvfp4_2d_kernel<2, true>, grid, dim3(256), smem, stream, a)
                : loopy_launch_pdl_if(plain_pdl, glm_gemm_native_nvfp4_2d_kernel<2, false>, grid, dim3(256), smem, stream, a);
        }
        const dim3 grid((a.n_tok + 63u) / 64u, y_ctas);
        const size_t smem = GLM_NV2D_SMEM_BYTES(4u, a.two_term_a != 0u);
        if (use_tma) {
            return a.two_term_a != 0u
                ? loopy_launch_pdl_if(plain_pdl, glm_gemm_native_nvfp4_2d_tma_kernel<4, true>, grid, dim3(256), smem, stream, a, *a.host_tma_map)
                : loopy_launch_pdl_if(plain_pdl, glm_gemm_native_nvfp4_2d_tma_kernel<4, false>, grid, dim3(256), smem, stream, a, *a.host_tma_map);
        }
        return a.two_term_a != 0u
            ? loopy_launch_pdl_if(plain_pdl, glm_gemm_native_nvfp4_2d_kernel<4, true>, grid, dim3(256), smem, stream, a)
            : loopy_launch_pdl_if(plain_pdl, glm_gemm_native_nvfp4_2d_kernel<4, false>, grid, dim3(256), smem, stream, a);
    }
    const uint32_t ctas16 = ((a.n_tok + 127u) / 128u) * ((a.n_rt + 15u) / 16u) * a.k_split;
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
