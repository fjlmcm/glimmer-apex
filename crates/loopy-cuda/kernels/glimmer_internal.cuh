// Internal device/host definitions shared between glimmer.cu and glimmer_fast.cu.
#pragma once

#include "common.cuh"
#include "glimmer_api.h"
#include "glimmer_driver.cuh"

#include <stdint.h>

struct GlmFa2Tile {
    uint32_t slot;
    uint32_t tok_off;
    uint32_t tile_pos0;
    uint32_t n_valid;
};

struct GlmTree {
    uint32_t n_keep;                          // commit: tokens of the accepted path
    uint32_t keep[GLM_TREE_DEPTH];            // commit: their pass indices, root first
    uint8_t depth[GLM_MAX_TREE];
    uint8_t anc[GLM_MAX_TREE][GLM_TREE_DEPTH];// anc[t][j]: the depth-j token on t's path
    uint64_t anc_mask[GLM_MAX_TREE];          // bit u == 1 iff node u is on t's root-to-t path
};

constexpr uint32_t GLM_MAX_FA2_TILES = GLM_MAX_SLOTS + (GLM_MAX_TOK / 16u);

struct GlmStep {
    uint32_t pos0;                 // position of pass token 0 (batch_mode == 0)
    uint32_t n_tok;
    uint32_t slot0;                // sequence slot (batch_mode == 0)
    uint32_t batch_mode;           // 0 = single-slot pass, 1 = multi-slot batched pass
    uint32_t has_embd_override;    // 1 = override masked token rows from embd_override
    uint32_t has_sampling;         // 1 = per-head-token GPU stochastic sampling enabled
    uint32_t has_logit_mask;       // 1 = per-head-token GPU vocabulary bitmask active
    uint32_t n_fa2_tiles;          // >0 = ragged multi-slot 16-query FlashAttention-2 tile count
    uint32_t tok_slot[GLM_MAX_TOK];
    uint32_t tok_pos[GLM_MAX_TOK];
    uint32_t tok_end_pos[GLM_MAX_TOK]; // inclusive last key position for non-causal batched drafter blocks
    uint8_t embd_mask[GLM_MAX_TOK];
    uint8_t sample_on[GLM_MAX_TOK];
    float sample_temp[GLM_MAX_TOK];
    float sample_top_p[GLM_MAX_TOK];
    float sample_min_p[GLM_MAX_TOK];
    uint32_t sample_top_k[GLM_MAX_TOK];
    float sample_u[GLM_MAX_TOK];
    int32_t mask_row[GLM_MAX_TOK];     // -1 = unconstrained, 0..GLM_MAX_TOK-1 = row in c->logit_masks
    uint16_t tok_lora_id[GLM_MAX_TOK]; // 0 = base model, 1..GLM_MAX_LORAS = adapter ID for token t
    uint16_t head_lora_id[GLM_MAX_TOK];// 0 = base model, 1..GLM_MAX_LORAS = adapter ID for head row r
    float tok_lora_scale[GLM_MAX_TOK];
    float head_lora_scale[GLM_MAX_TOK];
    uint32_t tok[GLM_MAX_TOK];
    uint32_t tap_src_idx[GLM_MAX_TOK]; // ragged tap row index for batched context KV scatter
    GlmFa2Tile fa2_tiles[GLM_MAX_FA2_TILES];
    uint32_t out_tok[GLM_MAX_TOK];
    float out_val[GLM_MAX_TOK];
};

__device__ __forceinline__ float glm_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Inline-asm pointer barrier preventing ptxas from hoisting dependent activation address loads above griddepcontrol.wait.
template <typename T>
__device__ __forceinline__ const T* glm_pdl_barrier(const T* ptr) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+l"(ptr));
#endif
    return ptr;
}

// Bandwidth-bound GEMM/GEMV PDL discipline: wait after static weight prefetch (never trigger at entry!),
// and trigger dependents only at epilogue once weight streaming is complete.
#define GLM_PDL_GEMM_WAIT() do { loopy_pdl_wait(); } while (0)
#define GLM_PDL_GEMM_EPILOGUE() do { loopy_pdl_trigger(); } while (0)

__device__ __forceinline__ float glm_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__device__ __forceinline__ float glm_ld_parts(
    const float* base, uint64_t seg_stride, uint32_t n_seg, uint64_t idx
) {
    float v = loopy_ld_act(base + idx);
    for (uint32_t s = 1; s < n_seg; ++s) {
        v += loopy_ld_act(base + s * seg_stride + idx);
    }
    return v;
}

// Extended-range finite 8-bit float (kv8, exact OCP FP8 E4M3 finite range [-448, 448]) encoders/decoders.
__device__ __forceinline__ uint8_t f32_to_kv8(float x) {
    if (!(x == x) || x == 0.0f) {
        return 0u;
    }
    x = fmaxf(-448.0f, fminf(448.0f, x));
    const uint32_t h = __half_as_ushort(__float2half_rn(x));
    const uint32_t sign = (h >> 8) & 0x80u;
    const uint32_t hmag = h & 0x7FFFu;
    const uint32_t exp5 = hmag >> 10;
    if (exp5 >= 9u) {
        const uint32_t r = hmag + 0x3Fu + ((hmag >> 7) & 1u);
        const uint32_t code = (r >> 7) - 0x40u;
        if ((r >> 10) > 23u || code >= 0x7Eu) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
        return static_cast<uint8_t>(sign | code);
    }
    const uint32_t sub = static_cast<uint32_t>(__float2int_rn(fabsf(x) * 512.0f));
    return sub == 0u ? 0u : static_cast<uint8_t>(sign | min(sub, 8u));
}

__device__ __forceinline__ uint16_t kv8_to_hbits(uint32_t b) {
    const uint32_t m = b & 0x7Fu;
    if (m >= 8u) {
        return static_cast<uint16_t>(((b & 0x80u) << 8) | ((m + 0x40u) << 7));
    }
    if (m == 0u) {
        return 0u;
    }
    const uint16_t h = __half_as_ushort(__float2half_rn(static_cast<float>(m) * (1.0f / 512.0f)));
    return static_cast<uint16_t>(h | ((b & 0x80u) << 8));
}

__device__ __forceinline__ unsigned long long unpack_kv8x4(uint32_t w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h01, h23;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(static_cast<uint16_t>(w & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(static_cast<uint16_t>(w >> 16)));
    return static_cast<unsigned long long>(h01) | (static_cast<unsigned long long>(h23) << 32);
#else
    const uint32_t h0 = kv8_to_hbits(w & 0xFFu);
    const uint32_t h1 = kv8_to_hbits((w >> 8) & 0xFFu);
    const uint32_t h2 = kv8_to_hbits((w >> 16) & 0xFFu);
    const uint32_t h3 = kv8_to_hbits((w >> 24) & 0xFFu);
    return static_cast<unsigned long long>(h0 | (h1 << 16))
        | (static_cast<unsigned long long>(h2 | (h3 << 16)) << 32);
#endif
}

// Non-linear sign-magnitude 4-bit NormalFloat (NF4_64) encoders/decoders for 4-bit Global KV.
// Magnitudes {0.0, 0.09106445, 0.18481445, 0.28442383, 0.39477539, 0.52490234, 0.69628906, 1.0};
// bit 3 is sign, code 0 is exact 0.0f so zero-initialized unused tile slots never produce NaN.
__device__ __forceinline__ uint32_t f32_to_nf4(float x, float inv_s) {
    const float a = fabsf(x) * inv_s;
    const uint32_t m = static_cast<uint32_t>(a > 0.04552502f)
        + static_cast<uint32_t>(a > 0.13791173f)
        + static_cast<uint32_t>(a > 0.23460741f)
        + static_cast<uint32_t>(a > 0.33967943f)
        + static_cast<uint32_t>(a > 0.45999527f)
        + static_cast<uint32_t>(a > 0.61063293f)
        + static_cast<uint32_t>(a > 0.84809640f);
    return (m != 0u && x < 0.0f) ? (m | 8u) : m;
}

__device__ __forceinline__ void nf4x4_to_h2_unit(uint32_t c16, __half2& h01, __half2& h23) {
    const uint32_t m4 = c16 & 0x7777u;
    const uint32_t lo4 = __byte_perm(0x8DEAA400u, 0x00923351u, m4);
    const uint32_t hi_pos = __byte_perm(0x34312D00u, 0x3C393836u, m4);
    const uint32_t hi_neg = __byte_perm(0xB4B1AD00u, 0xBCB9B8B6u, m4);
    const uint32_t hi4 = __byte_perm(hi_pos, hi_neg, 0x3210u | ((c16 & 0x8888u) >> 1));
    const uint32_t b01 = __byte_perm(lo4, hi4, 0x5140u);
    const uint32_t b23 = __byte_perm(lo4, hi4, 0x7362u);
    h01 = *reinterpret_cast<const __half2*>(&b01);
    h23 = *reinterpret_cast<const __half2*>(&b23);
}

__device__ __forceinline__ unsigned long long unpack_nf4x4_k(uint32_t c16, __half s) {
    __half2 h01, h23;
    nf4x4_to_h2_unit(c16, h01, h23);
    const __half2 s2 = __half2half2(s);
    const __half2 r01 = __hmul2(h01, s2);
    const __half2 r23 = __hmul2(h23, s2);
    uint32_t u01, u23;
    __builtin_memcpy(&u01, &r01, 4);
    __builtin_memcpy(&u23, &r23, 4);
    return static_cast<unsigned long long>(u01) | (static_cast<unsigned long long>(u23) << 32);
}

__device__ __forceinline__ unsigned long long unpack_nf4x4_v(uint32_t w32, bool hi_nib, unsigned long long s4_bits) {
    uint32_t x = (hi_nib ? (w32 >> 4) : w32) & 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    const uint32_t c16 = (x | (x >> 8)) & 0xFFFFu;
    __half2 h01, h23;
    nf4x4_to_h2_unit(c16, h01, h23);
    const uint32_t sb01 = static_cast<uint32_t>(s4_bits);
    const uint32_t sb23 = static_cast<uint32_t>(s4_bits >> 32);
    const __half2 r01 = __hmul2(h01, *reinterpret_cast<const __half2*>(&sb01));
    const __half2 r23 = __hmul2(h23, *reinterpret_cast<const __half2*>(&sb23));
    uint32_t u01, u23;
    __builtin_memcpy(&u01, &r01, 4);
    __builtin_memcpy(&u23, &r23, 4);
    return static_cast<unsigned long long>(u01) | (static_cast<unsigned long long>(u23) << 32);
}

// Unit-scale Block-16 NVFP4 Global KV (`E2M1` + `UE4M3` per 16 dims = 72 B/head/tok, 288 B/layer/tok).
__device__ __forceinline__ uint8_t glm_nvfp4_kv_ue4m3_up(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) {
        const uint32_t c = static_cast<uint32_t>(ceilf(s * 512.0f));
        return static_cast<uint8_t>(c > 8u ? 8u : c);
    }
    const uint32_t b = __float_as_uint(s);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127;
    uint32_t m = ((b & 0x7FFFFFu) + 0xFFFFFu) >> 20;
    if (m == 8u) {
        m = 0u;
        ++e;
    }
    const uint32_t c = (static_cast<uint32_t>(e + 7) << 3) | m;
    return static_cast<uint8_t>(c > 0x7Eu ? 0x7Eu : c);
}

__device__ __forceinline__ float glm_nvfp4_kv_ue4m3_val(uint32_t c) {
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 0u) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ uint32_t glm_nvfp4_kv_e2m1_1(float v) {
    const float a = fabsf(v);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return (c != 0u && v < 0.0f) ? (c | 8u) : c;
}

__device__ __forceinline__ uint8_t glm_nvfp4_kv_e2m1x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned short r;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; mov.b16 %0, {p, 0}; }"
        : "=h"(r)
        : "f"(v0), "f"(v1));
    uint32_t out = static_cast<uint32_t>(r) & 0xFFu;
    out &= 0x77u | (((out & 0x77u) + 0x77u) & 0x88u);
    return static_cast<uint8_t>(out);
#else
    return static_cast<uint8_t>(glm_nvfp4_kv_e2m1_1(v0) | (glm_nvfp4_kv_e2m1_1(v1) << 4));
#endif
}

__device__ __forceinline__ void e2m1x4_to_h2_unit(uint32_t c16, __half2& h01, __half2& h23) {
    const uint32_t m4 = c16 & 0x7777u;
    const uint32_t hi_pos = __byte_perm(0x3E3C3800u, 0x46444240u, m4);
    const uint32_t hi_neg = __byte_perm(0xBEBCB800u, 0xC6C4C2C0u, m4);
    const uint32_t hi4 = __byte_perm(hi_pos, hi_neg, 0x3210u | ((c16 & 0x8888u) >> 1));
    const uint32_t b01 = __byte_perm(0u, hi4, 0x5140u);
    const uint32_t b23 = __byte_perm(0u, hi4, 0x7362u);
    h01 = *reinterpret_cast<const __half2*>(&b01);
    h23 = *reinterpret_cast<const __half2*>(&b23);
}

__device__ __forceinline__ unsigned long long unpack_nvfp4x4_k(uint32_t c16, uint8_t sf_u8) {
    __half2 h01, h23;
    e2m1x4_to_h2_unit(c16, h01, h23);
    const __half s = __ushort_as_half(kv8_to_hbits(sf_u8));
    const __half2 s2 = __half2half2(s);
    const __half2 r01 = __hmul2(h01, s2);
    const __half2 r23 = __hmul2(h23, s2);
    uint32_t u01, u23;
    __builtin_memcpy(&u01, &r01, 4);
    __builtin_memcpy(&u23, &r23, 4);
    return static_cast<unsigned long long>(u01) | (static_cast<unsigned long long>(u23) << 32);
}

__device__ __forceinline__ unsigned long long unpack_nvfp4x4_v(uint32_t w32, bool hi_nib, uint32_t sf4_u32) {
    uint32_t x = (hi_nib ? (w32 >> 4) : w32) & 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    const uint32_t c16 = (x | (x >> 8)) & 0xFFFFu;
    __half2 h01, h23;
    e2m1x4_to_h2_unit(c16, h01, h23);
    const unsigned long long s4_bits = unpack_kv8x4(sf4_u32);
    const uint32_t sb01 = static_cast<uint32_t>(s4_bits);
    const uint32_t sb23 = static_cast<uint32_t>(s4_bits >> 32);
    const __half2 r01 = __hmul2(h01, *reinterpret_cast<const __half2*>(&sb01));
    const __half2 r23 = __hmul2(h23, *reinterpret_cast<const __half2*>(&sb23));
    uint32_t u01, u23;
    __builtin_memcpy(&u01, &r01, 4);
    __builtin_memcpy(&u23, &r23, 4);
    return static_cast<unsigned long long>(u01) | (static_cast<unsigned long long>(u23) << 32);
}

// Zeroes FP16 V-fragment lanes at key offsets >= `rem` (`0 <= rem < 16`) inside a 16-key V tile
// so Tensor Core `mma.m16n8k16` never sees stale future KV exponents multiplied by `0.0`.
__device__ __forceinline__ unsigned long long glm_mask_vtile_u64(
    unsigned long long v64, uint32_t tk, uint32_t rem
) {
    unsigned long long m = 0ull;
    if (2u * tk < rem)      m |= 0x000000000000FFFFull;
    if (2u * tk + 1u < rem) m |= 0x00000000FFFF0000ull;
    if (8u + 2u * tk < rem) m |= 0x0000FFFF00000000ull;
    if (9u + 2u * tk < rem) m |= 0xFFFF000000000000ull;
    return v64 & m;
}

__device__ __forceinline__ uint32_t glm_resolve_phys_tile(
    const uint32_t* page_table, uint32_t max_pages, uint32_t ring_tiles, uint32_t slot, uint32_t lt
) {
    if (page_table != nullptr) {
        const uint32_t pg = loopy_ld_act(page_table + static_cast<uint64_t>(slot) * max_pages + (lt >> 4));
        return pg * GLM_PAGE_TILES + (lt & 15u);
    }
    if (ring_tiles != 0u) {
        return slot * ring_tiles + (lt % ring_tiles);
    }
    return lt;
}

// Fast multi-query causal FlashAttention-2 prefill arguments (glimmer_fast.cu).
struct GlmFastPrefillAttnArgs {
    const GlmStep* st;
    const float* y;
    const float* q_norm;
    const float* freq;
    const __half* kv_k;
    const __half* kv_v;
    const uint8_t* kv_k8;
    const uint8_t* kv_v8;
    const uint8_t* kv_k4;
    const uint8_t* kv_v4;
    const __half* kv_ks;
    const __half* kv_vs;
    const uint8_t* kv_k_sf;
    const uint8_t* kv_v_sf;
    const uint32_t* page_table;
    uint32_t max_pages;
    uint32_t ring_tiles;
    const GlmFa2Tile* fa2_tiles;
    uint32_t n_fa2_tiles;
    float* part;
    float* out;
    uint32_t n_split;
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t q_off;
    uint32_t gate_off;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t neox;
    float eps;
    float kq_scale;
};

// Fast FMA tiled INT8 GEMM arguments (glimmer_fast.cu).
struct GlmFastGemmArgs {
    const uint8_t* tiles;
    const int8_t* codes;
    const float* scale;
    const int32_t* gsum;
    const int32_t* gsum64; // [n_tok][gsum_stride * 4] (non-null for WMODE_G64_{4B,3B,2B})
    float* out;
    uint64_t out_seg_stride;
    uint32_t n_rt;
    uint32_t n_groups;
    uint32_t k_split;
    uint32_t n_tok;
    uint32_t code_stride;
    uint32_t gsum_stride;
    uint32_t out_stride;
    uint32_t wmode;        // GLM_WMODE_G256 or GLM_WMODE_G64_{4B,3B,2B}
};

// Blackwell sm_120a native NVFP4 (mxf4nvf4) activation quantizer & GEMM arguments (glimmer_fast.cu).
struct GlmNvfp4QuantArgs {
    const float* h_in;     // [n_tok][k]
    uint2* q1;             // [n_tok][n_groups][4][4] (step64 m in 0..3, tig in 0..3 -> {b0, b1})
    uint2* q2;             // second E2M1 plane (when two_term != 0)
    uint32_t* sf1;         // [n_tok][n_groups][4] packed 4x UE4M3 scales per 64-element step
    uint32_t* sf2;         // second scale plane (when two_term != 0)
    float* gscale;         // [n_tok] per-token global FP4 scale G
    float* usum;           // [n_tok][gsum_stride] sum(h_g) / G for G256 offset correction
    uint32_t k;
    uint32_t n_groups;
    uint32_t group_stride; // kmax / 256
    uint32_t two_term;
};

struct GlmNvfp4GemmArgs {
    const uint8_t* tiles;  // G256 weight tiles or native GLM_NVFP4_TILE_BYTES (2368 B) tiles
    const GlmCuTensorMap* host_tma_map; // optional host 128-byte TMA descriptor passed via __grid_constant__
    const uint2* q1;
    const uint2* q2;
    const uint32_t* sf1;
    const uint32_t* sf2;
    const float* gscale;
    const float* usum;
    float* out;
    uint64_t out_seg_stride;
    uint32_t n_rt;
    uint32_t n_groups;
    uint32_t group_stride;
    uint32_t k_split;
    uint32_t n_tok;
    uint32_t out_stride;
    uint32_t two_term_w;
    uint32_t two_term_a;
    uint32_t native_nvfp4; // 1 = tiles are GLM_WMODE_NVFP4 (2368 B/tile), 0 = GLM_WMODE_G256
};

// Fast multi-node GQA-16 Tensor-Core Tree FlashAttention-2 / Flash-Decoding arguments (glimmer_fast.cu).
struct GlmFastTreeAttnArgs {
    const GlmStep* st;
    const GlmTree* tree;
    const float* y;
    const float* q_norm;
    const float* freq;
    const __half* kv_k;
    const __half* kv_v;
    const uint8_t* kv_k8;
    const uint8_t* kv_v8;
    const uint8_t* kv_k4;
    const uint8_t* kv_v4;
    const __half* kv_ks;
    const __half* kv_vs;
    const uint8_t* kv_k_sf;
    const uint8_t* kv_v_sf;
    const __half* node_k;
    const __half* node_v;
    const uint32_t* page_table;
    uint32_t max_pages;
    uint32_t ring_tiles;
    float* part;           // used when n_split > 1
    float* out;
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t q_off;
    uint32_t gate_off;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t neox;
    uint32_t n_split;      // 1 = single-launch direct gated output; >1 = Flash-Decoding split-KV + deterministic merge
    float eps;
    float kq_scale;
};

// Register-direct fused per-token vector ops + Blackwell sm_120a NVFP4 quantizer (glimmer_fast.cu).
struct GlmFastVecNvfp4Args {
    const GlmStep* st;     // optional step pointer to clamp tap_out_bf16 writes to t < st->n_tok
    const float* res;
    const float* raw;
    const float* post_gamma;
    const float* gamma;
    const float* cvec;
    const float* conv_dyn;
    const float* conv_base;
    float* x_out;
    uint16_t* tap_out_bf16;
    float* h_out;
    uint2* q1;
    uint2* q2;
    uint32_t* sf1;
    uint32_t* sf2;
    float* gscale;
    float* usum;
    uint64_t raw_seg_stride;
    uint32_t raw_seg;
    uint32_t raw_stride;
    uint32_t k;
    uint32_t n_groups;
    uint32_t group_stride;
    uint32_t mode;         // 0 = residual/postnorm/prenorm, 1 = SwiGLU
    uint32_t tap_stride;
    uint32_t conv_kernel;
    uint32_t conv_groups;
    uint32_t conv_gs;
    uint32_t conv_side;
    uint32_t conv_block;
    uint32_t two_term;
    uint32_t skip_tok_below; // skip all work for blockIdx.x < skip_tok_below (e.g. dead row 0 on final DFlash-2 layer)
    uint32_t quant_tok_off;  // write quantized q1/sf1/gscale at (t - quant_tok_off) when t >= quant_tok_off
    float eps;
    float post_eps;
    float cvec_scale;
};

// Fused paired Gate+Up Blackwell sm_120a mxf4nvf4 GEMM + inline register SwiGLU (glimmer_fast.cu).
struct GlmNvfp4SwigluArgs {
    const uint8_t* gu_tiles; // [2 * n_ff_rt][n_groups] tiles (first half Gate, second half Up)
    const GlmCuTensorMap* host_tma_map; // optional host TMA descriptor passed via __grid_constant__
    const uint2* q1;
    const uint2* q2;
    const uint32_t* sf1;
    const uint32_t* sf2;
    const float* gscale;
    const float* usum;
    float* out;              // [n_tok][ff_dim] FP32 fallback (when out_bf16 == nullptr)
    uint16_t* out_bf16;      // [n_tok][ff_dim] L2-resident BF16 output (eliminates y_gu GDDR7 spill)
    uint32_t* amax_u32;      // [n_tok] IEEE-754 float abs bits accumulated via atomicMax
    uint32_t n_ff_rt;        // ff_dim / 16
    uint32_t n_groups;       // d / 256
    uint32_t group_stride;
    uint32_t n_tok;
    uint32_t ff_dim;
    uint32_t two_term_w;
    uint32_t two_term_a;
    uint32_t native_nvfp4;
};

// BF16 -> NVFP4 activation quantizer arguments (for pre-reduced SwiGLU BF16 or BF16 DFlash-2 taps).
struct GlmNvfp4QuantBf16Args {
    const GlmStep* st;          // optional step pointer (`tok_slot[t] == 0xFFFFFFFFu` -> zero-pad ragged slot)
    const uint32_t* src_row_map;// optional ragged tap source row index `src_t = src_row_map[t]`
    const uint16_t* h_bf16;     // [n_tok][k]
    uint32_t* amax_u32;         // optional pre-computed row max bits (read & reset to 0 when non-null)
    uint2* q1;
    uint2* q2;
    uint32_t* sf1;
    uint32_t* sf2;
    float* gscale;
    float* usum;
    uint32_t k;
    uint32_t n_groups;
    uint32_t group_stride;
    uint32_t two_term;
};

// Fast 4-Warp GQA-16 Double-Buffered cp.async Batched Decode & DSpark Ragged Verify Attention (HD = 128).
struct GlmFastBatchAttnArgs {
    const GlmStep* st;
    const float* y;
    const float* q_norm;
    const float* freq;
    const __half* kv_k;
    const __half* kv_v;
    const uint8_t* kv_k8;
    const uint8_t* kv_v8;
    const uint8_t* kv_k4;
    const uint8_t* kv_v4;
    const __half* kv_ks;
    const __half* kv_vs;
    const uint8_t* kv_k_sf;
    const uint8_t* kv_v_sf;
    const uint32_t* page_table;
    uint32_t max_pages;
    uint32_t ring_tiles;
    float* part;           // used only when n_split > 1
    float* out;
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t q_off;
    uint32_t gate_off;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t neox;
    uint32_t n_split;      // 1 = single-pass direct gated output; >1 = split-KV + deterministic merge
    float eps;
    float kq_scale;
};

// 2-Stage 1-Bit Sign-Screened LM Head arguments (glimmer_fast.cu).
struct GlmHeadSignBuildArgs {
    const uint8_t* tiles;
    uint4* sign_bits;       // [n_rt * n_groups][32] (512 B/tile, 1 uint4 per lane)
    uint32_t* sign_scales;  // [n_rt * n_groups][8]  (32 B/tile, __half2 L1 sum(|W|) per (row_grp, row_grp8))
    uint32_t n_rt;
    uint32_t n_groups;
    uint32_t wmode;         // GLM_WMODE_NVFP4 or GLM_WMODE_G256
};

struct GlmHeadSignScreenArgs {
    const float* h_in;            // [n_tok][k] FP32 normalized hidden states (when codes_ready == 0)
    int8_t* codes;                // [n_tok][code_stride] INT8 fragment codes scratch
    float* act_scale;             // [n_tok] INT8 scale scratch
    int32_t* gsum;                // optional [n_tok][gsum_stride] INT8 group code sums (for G256 Stage 2)
    const uint4* sign_bits;       // [n_rt * n_groups][32]
    const uint32_t* sign_scales;  // [n_rt * n_groups][8]
    const uint32_t* base_row_map; // optional base shortlist map (null = identity 0..16*n_rt-1)
    float* tile_scores;           // [n_tok][n_rt] L2-resident Stage-1 max-per-tile scores
    uint32_t* sel_tiles;          // [k_tiles] sorted winning tile indices
    uint32_t* sel_row_map;        // [k_tiles * 16] winning full-vocab row IDs
    uint32_t n_tok;
    uint32_t k;
    uint32_t code_stride;
    uint32_t gsum_stride;
    uint32_t n_rt;
    uint32_t n_groups;
    uint32_t k_tiles;             // 512 (drafter) or 1024 (target)
    uint32_t codes_ready;         // 1 = `codes` already quantized by caller, 0 = quantize `h_in`
};

struct GlmHeadIndexedGemmArgs {
    const uint8_t* tiles;         // full LM head tiles (NVFP4 or G256)
    const uint32_t* sel_tiles;    // [k_tiles] tile indices selected by Stage 1
    // NVFP4 activation inputs (used when use_nvfp4_act != 0):
    const uint2* q1;
    const uint2* q2;
    const uint32_t* sf1;
    const uint32_t* sf2;
    const float* gscale;
    const float* usum;
    // INT8 activation inputs (used when use_nvfp4_act == 0):
    const int8_t* codes;
    const float* act_scale;
    const int32_t* gsum;
    float* out;                   // [n_tok][k_tiles * 16] compact L2-resident logits
    uint32_t n_tok;
    uint32_t k_tiles;
    uint32_t n_groups;
    uint32_t group_stride;
    uint32_t code_stride;
    uint32_t wmode;               // GLM_WMODE_NVFP4 or GLM_WMODE_G256
    uint32_t use_nvfp4_act;       // 1 = mxf4nvf4 Tensor Core, 0 = INT8 s8 Tensor Core
    uint32_t two_term_w;
    uint32_t two_term_a;
};

bool glm_fast_sm120a_available();
cudaError_t glm_fast_init_kernels();
cudaError_t glm_launch_build_head_sign_index(cudaStream_t stream, const GlmHeadSignBuildArgs& a);
cudaError_t glm_launch_head_sign_screen(cudaStream_t stream, bool pdl, const GlmHeadSignScreenArgs& a);
cudaError_t glm_launch_head_indexed_gemm(cudaStream_t stream, bool pdl, const GlmHeadIndexedGemmArgs& a);
cudaError_t glm_launch_fast_prefill_attn(cudaStream_t stream, bool pdl, const GlmFastPrefillAttnArgs& a);
cudaError_t glm_launch_fast_batch_attn(cudaStream_t stream, bool pdl, const GlmFastBatchAttnArgs& a);
cudaError_t glm_launch_fast_tree_attn(cudaStream_t stream, bool pdl, const GlmFastTreeAttnArgs& a);
cudaError_t glm_launch_fast_tiled_gemm(cudaStream_t stream, bool pdl, const GlmFastGemmArgs& a);
cudaError_t glm_launch_fast_small_g256_gemm(cudaStream_t stream, bool pdl, const GlmFastGemmArgs& a);
cudaError_t glm_launch_nvfp4_quant(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmNvfp4QuantArgs& a);
cudaError_t glm_launch_fast_quant_only_nvfp4(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmNvfp4QuantArgs& a);
cudaError_t glm_launch_quant_bf16_nvfp4(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmNvfp4QuantBf16Args& a);
cudaError_t glm_launch_fast_vec_nvfp4(cudaStream_t stream, bool pdl, uint32_t n_tok, const GlmFastVecNvfp4Args& a);
cudaError_t glm_launch_nvfp4_gemm(cudaStream_t stream, bool pdl, const GlmNvfp4GemmArgs& a);
cudaError_t glm_launch_nvfp4_swiglu(cudaStream_t stream, bool pdl, const GlmNvfp4SwigluArgs& a);
cudaError_t glm_launch_tp2_publish(
    cudaStream_t stream, const float* raw, float* my_comm, uint64_t seg_stride, uint32_t n_seg,
    uint32_t total_floats
);
cudaError_t glm_launch_tp2_reduce(
    cudaStream_t stream, const float* my_comm, const float* peer_comm, float* out,
    uint32_t total_floats
);
