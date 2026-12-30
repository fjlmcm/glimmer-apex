// Muse Glimmer CUDA engine: the dense target model and its DFlash-2 drafter.
//
// The INT4 checkpoints are trained with 4-bit weights (one scale and offset per row and 256
// columns) and integer activation codes in front of every linear layer. Every matmul here is
// therefore an integer product: weights stay 4-bit, activations are int8 (or int16 as two int8
// planes), and the s32 tensor-core MMA sums them exactly. One float multiply-add per weight
// group and one multiply by the activation scale turn the sums into the layer output. Because
// the integer part is exact and the float part runs in a fixed order per token, a token gets the
// same bits whether it is decoded alone, checked inside a draft window or run in a prefill pass.
//
// Kernels:
//   glm_embed_kernel   embedding rows, optional weightless RMS norm
//   glm_vec_kernel     per-token vector work between matmuls: residual add, post norm, block
//                      convolution, SwiGLU, pre norm, activation quantization
//   glm_gemm_kernel    G256 integer matmul for 1 to GLM_MAX_TOK tokens
//   glm_kv_kernel      QK norm and RoPE of the keys, f16 K/V cache rows
//   glm_gemm_tiled_kernel  the same matmul for passes of more than 16 tokens (int8 codes)
//   glm_attn_mma_kernel, glm_attn_merge_kernel  QK norm and RoPE of the query, attention over
//                      the cache on tensor cores, output gate
//   glm_argmax_kernel  greedy token per pass token
//   glm_tree_commit_kernel, glm_tree_rows_kernel  after a draft-tree pass: the accepted path's
//                      K/V rows into the cache and its tap rows to the front
//   glm_gemv_bf16_kernel, glm_topk_kernel, glm_selector_kernel  drafter only
//
// PDL: every kernel starts with LOOPY_PDL_ENTRY() and reads activations with loopy_ld_act()
// after it. Only weights are read with __ldg, and only weights are touched before the entry.
#include "glimmer_internal.cuh"

#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kTile = GLM_TILE_BYTES;
constexpr uint32_t kVecThreads = 256;
constexpr uint32_t kVecWarps = 8;
// The per-token vector kernel runs 1024 threads, so a thread owns one run of 8 elements of a
// 6656-wide vector and issues few loads in a row (a single token's latency is all load latency).
constexpr uint32_t kVThreads = 1024;
constexpr uint32_t kVWarps = 32;
// Longest vector the vector kernel keeps in shared memory (80 KB; consumer GPUs allow 99 KB).
constexpr uint32_t kVecSmemMax = 20480;
constexpr uint32_t kNone = 0xFFFFFFFFu;
constexpr uint32_t kMaxBatchDraft = 256u;

// A draft tree checked in one pass: pass token 0 is the anchor (the root), every other token
// names an earlier token as its parent and stands at position pos0 + depth. A token attends to
// the committed keys and to its own ancestors, so each node gets the bits plain decoding along
// its path would give it. Nothing of the pass is committed until loopy_glm_tree_commit names
// the accepted path. (`struct GlmTree` is defined in `glimmer_internal.cuh`.)
constexpr uint32_t kTreeDepth = GLM_TREE_DEPTH;  // nodes on a root path, the anchor included

// ---------------------------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i(int32_t v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    return v;
}

// Block reductions for CTAs of `nw` warps. `red` is `nw` floats of shared memory. Every thread
// must call them, and every thread gets the same value.
__device__ __forceinline__ float block_sum(float v, float* red, uint32_t nw = kVecWarps) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red[0];
    for (uint32_t w = 1; w < nw; ++w) {
        s += red[w];
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max(float v, float* red, uint32_t nw = kVecWarps) {
    v = warp_max(v);
    if ((threadIdx.x & 31u) == 0) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red[0];
    for (uint32_t w = 1; w < nw; ++w) {
        s = fmaxf(s, red[w]);
    }
    __syncthreads();
    return s;
}

// A matmul output is stored as `n_seg` partial sums (one per column split). Readers add them in
// split order.
__device__ __forceinline__ float ld_parts(const float* base, uint64_t seg_stride, uint32_t n_seg, uint64_t idx) {
    float v = loopy_ld_act(base + idx);
    for (uint32_t s = 1; s < n_seg; ++s) {
        v += loopy_ld_act(base + s * seg_stride + idx);
    }
    return v;
}

// Eight consecutive floats at a 16-byte aligned address, as two vector loads.
__device__ __forceinline__ void ld8_act(const float* p, float o[8]) {
    const float4 a = loopy_ld_act(reinterpret_cast<const float4*>(p));
    const float4 b = loopy_ld_act(reinterpret_cast<const float4*>(p) + 1);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

__device__ __forceinline__ void ld8_w(const float* p, float o[8]) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p) + 1);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

__device__ __forceinline__ void st8(float* p, const float v[8]) {
    reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

// ld_parts for eight consecutive elements: the same sums in the same order.
__device__ __forceinline__ void ld8_parts(const float* base, uint64_t seg_stride, uint32_t n_seg, uint64_t idx, float o[8]) {
    ld8_act(base + idx, o);
    for (uint32_t s = 1; s < n_seg; ++s) {
        float p[8];
        ld8_act(base + s * seg_stride + idx, p);
        for (uint32_t j = 0; j < 8u; ++j) {
            o[j] += p[j];
        }
    }
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__host__ __device__ __forceinline__ float host_bf16_to_f32(uint16_t v) {
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

__device__ __forceinline__ void st8_bf16(uint16_t* p, const float v[8]) {
    uint4 out;
    out.x = static_cast<uint32_t>(f32_to_bf16_rn(v[0])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[1])) << 16);
    out.y = static_cast<uint32_t>(f32_to_bf16_rn(v[2])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[3])) << 16);
    out.z = static_cast<uint32_t>(f32_to_bf16_rn(v[4])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[5])) << 16);
    out.w = static_cast<uint32_t>(f32_to_bf16_rn(v[6])) | (static_cast<uint32_t>(f32_to_bf16_rn(v[7])) << 16);
    *reinterpret_cast<uint4*>(p) = out;
}

__device__ __forceinline__ void ld8_bf16_act(const uint16_t* p, float o[8]) {
    const uint4 u = loopy_ld_act(reinterpret_cast<const uint4*>(p));
    o[0] = bf16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
    o[1] = bf16_to_f32(static_cast<uint16_t>(u.x >> 16));
    o[2] = bf16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
    o[3] = bf16_to_f32(static_cast<uint16_t>(u.y >> 16));
    o[4] = bf16_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
    o[5] = bf16_to_f32(static_cast<uint16_t>(u.z >> 16));
    o[6] = bf16_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
    o[7] = bf16_to_f32(static_cast<uint16_t>(u.w >> 16));
}

// ---------------------------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------------------------

struct EmbedArgs {
    const GlmStep* st;
    const uint8_t* embd;  // embedding layout (mode 0 = G256 4-bit, mode 1 = Q8_0, mode 2 = G64 4-bit)
    float* out;           // [n_tok][d]
    uint64_t row_bytes;
    uint32_t d;
    uint32_t norm;        // 1 = weightless RMS norm
    uint32_t mode;        // 0 = G256, 1 = Q8_0, 2 = G64_4B
    float eps;
};

__global__ void __launch_bounds__(kVecThreads) glm_embed_kernel(EmbedArgs a) {
    extern __shared__ __align__(16) float sm[];
    float* red = sm;
    float* vals = sm + kVecWarps;
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_groups = a.d / 256u;
    const uint32_t tok = loopy_ld_act(&a.st->tok[t]);
    const uint8_t* row = a.embd + static_cast<uint64_t>(tok) * a.row_bytes;

    float ss = 0.0f;
    if (a.mode == 1u) {
        // Raw GGML Q8_0 row: 34 bytes per 32 elements (2-byte FP16 scale `d` + 32 int8 `qs`).
        const uint32_t n_blk = a.d / 32u;
        for (uint32_t b = warp; b < n_blk; b += kVecWarps) {
            const uint8_t* blk = row + b * 34u;
            const uint16_t dh = static_cast<uint16_t>(__ldg(blk)) | (static_cast<uint16_t>(__ldg(blk + 1u)) << 8);
            const float d_f = __half2float(*reinterpret_cast<const __half*>(&dh));
            const int8_t q = static_cast<int8_t>(__ldg(blk + 2u + lane));
            const float v = d_f * static_cast<float>(q);
            vals[b * 32u + lane] = v;
            ss += v * v;
        }
    } else if (a.mode == 2u) {
        // Compact G64 4-bit row: `(d / 64)` __half2(scale, offset) pairs + `d / 2` packed nibble bytes.
        const uint32_t n_sub = a.d / 64u;
        const uint32_t* table = reinterpret_cast<const uint32_t*>(row);
        const uint8_t* nib = row + n_sub * 4u;
        for (uint32_t g = warp; g < n_groups; g += kVecWarps) {
            const uint32_t sub = g * 4u + (lane >> 3);
            const uint32_t hbits = __ldg(table + sub);
            const float2 so = __half22float2(*reinterpret_cast<const __half2*>(&hbits));
            const uint32_t e0 = g * 256u + lane * 8u;
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(nib + e0 / 2u));
            for (uint32_t j = 0; j < 8u; ++j) {
                const float q = static_cast<float>((w >> (4u * j)) & 15u);
                const float v = so.x * q - so.y;
                vals[e0 + j] = v;
                ss += v * v;
            }
        }
    } else {
        const float* table = reinterpret_cast<const float*>(row);
        const uint8_t* nib = row + n_groups * 8u;
        for (uint32_t g = warp; g < n_groups; g += kVecWarps) {
            const float sc = __ldg(table + 2u * g);
            const float off = __ldg(table + 2u * g + 1u);
            const uint32_t e0 = g * 256u + lane * 8u;
            const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(nib + e0 / 2u));
            for (uint32_t j = 0; j < 8u; ++j) {
                const float q = static_cast<float>((w >> (4u * j)) & 15u);
                const float v = sc * q - off;
                vals[e0 + j] = v;
                ss += v * v;
            }
        }
    }
    float inv = 1.0f;
    if (a.norm != 0u) {
        ss = block_sum(ss, red);
        inv = 1.0f / sqrtf(ss / static_cast<float>(a.d) + a.eps);
    } else {
        // Mode 1 (Q8_0) writes 32-wide blocks per warp and reads 256-wide groups across warps.
        __syncthreads();
    }
    for (uint32_t g = warp; g < n_groups; g += kVecWarps) {
        const uint32_t e0 = g * 256u + lane * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            a.out[static_cast<uint64_t>(t) * a.d + e0 + j] = vals[e0 + j] * inv;
        }
    }
}

struct EmbedOverrideArgs {
    const GlmStep* st;
    const float* src;  // [n_tok][d]
    float* dst;        // [n_tok][d]
    uint32_t d;
};

__global__ void __launch_bounds__(256) glm_embed_override_kernel(EmbedOverrideArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    if (loopy_ld_act(&a.st->has_embd_override) == 0u || loopy_ld_act(&a.st->embd_mask[t]) == 0u) {
        return;
    }
    const uint64_t base = static_cast<uint64_t>(t) * a.d;
    for (uint32_t e = threadIdx.x; e < a.d; e += 256u) {
        a.dst[base + e] = loopy_ld_act(a.src + base + e);
    }
}

// ---------------------------------------------------------------------------------------------
// Per-token vector kernel
// ---------------------------------------------------------------------------------------------

// For token t and element e, with all stages optional:
//   r = raw[t][e] (sum of its parts), or the block convolution of raw around slot t
//   mode 0: v = res[t][e] + (post_gamma ? rms_norm(r, post_eps) * post_gamma : r)
//   mode 1: v = silu(raw[t][e]) * raw[t][k + e]                       (SwiGLU)
//   x_out, tap_out <- v
//   h = gamma ? rms_norm(v, eps) * gamma : v
//   h_out <- h
//   codes, scale, gsum <- activation quantization of h (int8, or int16 as two planes)
struct VecArgs {
    const GlmStep* st;        // optional step state to clamp tap writes on padded tail prefill
    const float* res;         // [n_tok][k] or null
    const float* raw;         // [raw_seg][..][raw_stride] or null
    const float* post_gamma;  // [k] or null
    const float* gamma;       // [k] or null
    const float* cvec;        // [k] unit control vector or null
    const float* conv_dyn;    // [n_tok][2 * conv_kernel * conv_groups] or null (no convolution)
    const float* conv_base;   // [2][conv_kernel][k]
    float* x_out;             // [n_tok][k] or null
    float* tap_out;           // [n_tok][tap_stride], already offset to the tap slot, or null
    uint16_t* tap_out_bf16;   // [n_tok][tap_stride] BF16 tap output, or null
    float* h_out;             // [n_tok][k] or null
    int8_t* codes;            // [n_tok][code_stride] or null (no quantization)
    int8_t* codes_hi;         // high plane, int16 mode
    float* scale;             // [n_tok]
    int32_t* gsum;            // [n_tok][gsum_stride] code sums per 256 columns
    int32_t* gsum64;          // [n_tok][gsum_stride * 4] code sums per 64 columns (or null)
    float* wide;              // [n_tok][k] working values when k floats do not fit in shared memory, else null
    uint64_t raw_seg_stride;
    uint32_t raw_seg;
    uint32_t raw_stride;
    uint32_t k;
    uint32_t mode;
    uint32_t act16;
    uint32_t tap_stride;
    uint32_t code_stride;
    uint32_t gsum_stride;
    uint32_t conv_kernel;
    uint32_t conv_groups;
    uint32_t conv_gs;         // channels per convolution group
    uint32_t conv_side;
    uint32_t conv_block;      // 0 = single block, >0 = tokens per independent slot block
    float eps;
    float post_eps;
    float cvec_scale;
};

__device__ __forceinline__ float vec_raw(const VecArgs& a, uint32_t t, uint32_t e) {
    if (a.conv_dyn == nullptr) {
        return ld_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e);
    }
    // sum_tap (dyn[t][side][tap][e / gs] + base[side][tap][e]) * raw[t - tap][e], slots before
    // the block read zero.
    const uint32_t proj = 2u * a.conv_kernel * a.conv_groups;
    const uint32_t t_local = a.conv_block != 0u ? (t % a.conv_block) : t;
    float s = 0.0f;
    for (uint32_t tap = 0; tap < a.conv_kernel && tap <= t_local; ++tap) {
        const uint32_t slot = a.conv_side * a.conv_kernel + tap;
        const float w = loopy_ld_act(a.conv_dyn + static_cast<uint64_t>(t) * proj + slot * a.conv_groups + e / a.conv_gs)
            + __ldg(a.conv_base + static_cast<uint64_t>(slot) * a.k + e);
        const float x = ld_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t - tap) * a.raw_stride + e);
        s += w * x;
    }
    return s;
}

__global__ void __launch_bounds__(kVThreads) glm_vec_kernel(VecArgs a) {
    extern __shared__ __align__(16) float sm[];
    float* red = sm;
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    // Each thread only reads back the elements it wrote, so the working values can live in
    // global memory when the vector is too long for shared memory.
    float* vals = a.wide != nullptr ? a.wide + static_cast<uint64_t>(t) * a.k : sm + kVWarps;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_groups = a.k / 256u;
    const float kf = static_cast<float>(a.k);
    const bool conv = a.conv_dyn != nullptr;

    // Post norm of the raw input.
    const bool post = a.mode == 0u && a.raw != nullptr && a.post_gamma != nullptr;
    float inv_raw = 1.0f;
    if (post) {
        float ss = 0.0f;
        for (uint32_t g = warp; g < n_groups; g += kVWarps) {
            const uint32_t e0 = g * 256u + lane * 8u;
            float r[8];
            if (conv) {
                for (uint32_t j = 0; j < 8u; ++j) {
                    r[j] = vec_raw(a, t, e0 + j);
                }
            } else {
                ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, r);
            }
            for (uint32_t j = 0; j < 8u; ++j) {
                vals[e0 + j] = r[j];
                ss += r[j] * r[j];
            }
        }
        ss = block_sum(ss, red, kVWarps);
        inv_raw = 1.0f / sqrtf(ss / kf + a.post_eps);
    }

    // The value v.
    const bool has_cvec = a.cvec != nullptr && a.cvec_scale != 0.0f;
    const bool tap_valid = (a.st == nullptr || t < loopy_ld_act(&a.st->n_tok));
    float cvec_dot = 0.0f;
    float ss = 0.0f;
    for (uint32_t g = warp; g < n_groups; g += kVWarps) {
        const uint32_t e0 = g * 256u + lane * 8u;
        float v[8];
        if (a.mode == 1u) {
            const uint64_t base = static_cast<uint64_t>(t) * a.raw_stride + e0;
            float gate[8];
            float up[8];
            ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, base, gate);
            ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, base + a.k, up);
            for (uint32_t j = 0; j < 8u; ++j) {
                v[j] = gate[j] * sigmoidf(gate[j]) * up[j];
            }
        } else {
            if (a.res != nullptr) {
                ld8_act(a.res + static_cast<uint64_t>(t) * a.k + e0, v);
            } else {
                for (uint32_t j = 0; j < 8u; ++j) {
                    v[j] = 0.0f;
                }
            }
            if (post) {
                float pg[8];
                ld8_w(a.post_gamma + e0, pg);
                for (uint32_t j = 0; j < 8u; ++j) {
                    v[j] = v[j] + vals[e0 + j] * inv_raw * pg[j];
                }
            } else if (a.raw != nullptr) {
                float r[8];
                if (conv) {
                    for (uint32_t j = 0; j < 8u; ++j) {
                        r[j] = vec_raw(a, t, e0 + j);
                    }
                } else {
                    ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, r);
                }
                for (uint32_t j = 0; j < 8u; ++j) {
                    v[j] = v[j] + r[j];
                }
            }
        }
        if (has_cvec) {
            float cu[8];
            ld8_w(a.cvec + e0, cu);
            for (uint32_t j = 0; j < 8u; ++j) {
                vals[e0 + j] = v[j];
                cvec_dot += v[j] * cu[j];
            }
        } else {
            for (uint32_t j = 0; j < 8u; ++j) {
                vals[e0 + j] = v[j];
                ss += v[j] * v[j];
            }
            if (a.x_out != nullptr) {
                st8(a.x_out + static_cast<uint64_t>(t) * a.k + e0, v);
            }
            if (tap_valid && a.tap_out != nullptr) {
                st8(a.tap_out + static_cast<uint64_t>(t) * a.tap_stride + e0, v);
            }
            if (tap_valid && a.tap_out_bf16 != nullptr) {
                st8_bf16(a.tap_out_bf16 + static_cast<uint64_t>(t) * a.tap_stride + e0, v);
            }
        }
    }
    if (has_cvec) {
        const float proj = block_sum(cvec_dot, red, kVWarps) * a.cvec_scale;
        for (uint32_t g = warp; g < n_groups; g += kVWarps) {
            const uint32_t e0 = g * 256u + lane * 8u;
            float cu[8];
            float v[8];
            ld8_w(a.cvec + e0, cu);
            for (uint32_t j = 0; j < 8u; ++j) {
                const float vj = vals[e0 + j] - proj * cu[j];
                v[j] = vj;
                vals[e0 + j] = vj;
                ss += vj * vj;
            }
            if (a.x_out != nullptr) {
                st8(a.x_out + static_cast<uint64_t>(t) * a.k + e0, v);
            }
            if (tap_valid && a.tap_out != nullptr) {
                st8(a.tap_out + static_cast<uint64_t>(t) * a.tap_stride + e0, v);
            }
            if (tap_valid && a.tap_out_bf16 != nullptr) {
                st8_bf16(a.tap_out_bf16 + static_cast<uint64_t>(t) * a.tap_stride + e0, v);
            }
        }
    }

    // Pre norm.
    float inv_v = 1.0f;
    if (a.gamma != nullptr) {
        ss = block_sum(ss, red, kVWarps);
        inv_v = 1.0f / sqrtf(ss / kf + a.eps);
    }
    float amax = 0.0f;
    for (uint32_t g = warp; g < n_groups; g += kVWarps) {
        const uint32_t e0 = g * 256u + lane * 8u;
        float h[8];
        for (uint32_t j = 0; j < 8u; ++j) {
            h[j] = vals[e0 + j];
        }
        if (a.gamma != nullptr) {
            float gm[8];
            ld8_w(a.gamma + e0, gm);
            for (uint32_t j = 0; j < 8u; ++j) {
                h[j] = h[j] * inv_v * gm[j];
                vals[e0 + j] = h[j];
            }
        }
        if (a.h_out != nullptr) {
            st8(a.h_out + static_cast<uint64_t>(t) * a.k + e0, h);
        }
        for (uint32_t j = 0; j < 8u; ++j) {
            amax = fmaxf(amax, fabsf(h[j]));
        }
    }
    if (a.codes == nullptr) {
        return;
    }

    // Activation codes: q = rtne(h / scale), clamped. int8 uses an f16 scale.
    amax = block_max(amax, red, kVWarps);
    const float lim = a.act16 != 0u ? 32639.0f : 127.0f;
    float scale = fmaxf(amax / lim, 5.9604645e-8f);
    if (a.act16 == 0u) {
        scale = __half2float(__float2half_rn(scale));
        if (isinf(scale)) {
            scale = 65504.0f;
        }
    }
    if (threadIdx.x == 0) {
        a.scale[t] = scale;
    }
    const int32_t ilim = static_cast<int32_t>(lim);
    for (uint32_t g = warp; g < n_groups; g += kVWarps) {
        const uint32_t e0 = g * 256u + lane * 8u;
        unsigned long long lo = 0ull;
        unsigned long long hi = 0ull;
        int32_t gs = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            int32_t c = __float2int_rn(vals[e0 + j] / scale);
            c = max(-ilim, min(ilim, c));
            gs += c;
            const int32_t l = static_cast<int32_t>(static_cast<int8_t>(c & 0xFF));
            lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
            hi |= static_cast<unsigned long long>(static_cast<uint8_t>((c - l) >> 8)) << (8u * j);
        }
        // Fragment order inside the group of 256 columns, see glm_gemm_kernel: column
        // 32 s + r goes to byte (r % 16 / 4) * 64 + s * 8 + (r / 16) * 4 + r % 4.
        const uint32_t q = lane & 3u;
        const uint64_t at = static_cast<uint64_t>(t) * a.code_stride + g * 256u
            + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
        *reinterpret_cast<uint32_t*>(a.codes + at) = static_cast<uint32_t>(lo);
        *reinterpret_cast<uint32_t*>(a.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
        if (a.act16 != 0u) {
            *reinterpret_cast<uint32_t*>(a.codes_hi + at) = static_cast<uint32_t>(hi);
            *reinterpret_cast<uint32_t*>(a.codes_hi + at + 64u) = static_cast<uint32_t>(hi >> 32);
        }
        int32_t gs64 = gs;
        gs64 += __shfl_xor_sync(0xFFFFFFFFu, gs64, 1);
        gs64 += __shfl_xor_sync(0xFFFFFFFFu, gs64, 2);
        gs64 += __shfl_xor_sync(0xFFFFFFFFu, gs64, 4);
        if (a.gsum64 != nullptr && (lane & 7u) == 0u) {
            a.gsum64[(static_cast<uint64_t>(t) * a.gsum_stride + g) * 4u + (lane >> 3)] = gs64;
        }
        gs = gs64 + __shfl_xor_sync(0xFFFFFFFFu, gs64, 8);
        gs += __shfl_xor_sync(0xFFFFFFFFu, gs, 16);
        if (lane == 0) {
            a.gsum[static_cast<uint64_t>(t) * a.gsum_stride + g] = gs;
        }
    }
}

// Zero-`f->wide` streaming INT8/INT16 tap quantizer for non-NVFP4 DFlash-2 context injection:
// reads `taps_bf16` (or `taps_f32`) directly across `fc_in = n_taps * d` (`33,280` dims) with
// 32 floats of static SMEM, eliminating the 68.2 MB `f->wide` global staging buffer!
struct TapQuantIntArgs {
    const GlmStep* st;
    const uint32_t* src_row_map;
    const uint16_t* taps_bf16;
    const float* taps_f32;
    int8_t* codes;
    int8_t* codes_hi;
    float* scale;
    int32_t* gsum;
    int32_t* gsum64;
    uint32_t k;
    uint32_t act16;
    uint32_t code_stride;
    uint32_t gsum_stride;
};

__global__ void __launch_bounds__(kVThreads) glm_quant_taps_int_kernel(TapQuantIntArgs a) {
    __shared__ float red[kVWarps];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_groups = a.k / 256u;
    const bool pad_tok = (a.st != nullptr && loopy_ld_act(&a.st->tok_slot[t]) == kNone);
    const uint32_t src_t = (!pad_tok && a.src_row_map != nullptr) ? loopy_ld_act(a.src_row_map + t) : t;

    float amax = 0.0f;
    if (!pad_tok) {
        for (uint32_t g = warp; g < n_groups; g += kVWarps) {
            const uint32_t e0 = g * 256u + lane * 8u;
            float v[8];
            if (a.taps_bf16 != nullptr) {
                ld8_bf16_act(a.taps_bf16 + static_cast<uint64_t>(src_t) * a.k + e0, v);
            } else {
                ld8_act(a.taps_f32 + static_cast<uint64_t>(src_t) * a.k + e0, v);
            }
            for (uint32_t j = 0; j < 8u; ++j) {
                amax = fmaxf(amax, fabsf(v[j]));
            }
        }
    }
    amax = block_max(amax, red, kVWarps);
    const float lim = a.act16 != 0u ? 32639.0f : 127.0f;
    float scale = fmaxf(amax / lim, 5.9604645e-8f);
    if (a.act16 == 0u) {
        scale = __half2float(__float2half_rn(scale));
        if (isinf(scale)) {
            scale = 65504.0f;
        }
    }
    if (threadIdx.x == 0u) {
        a.scale[t] = pad_tok ? 0.0f : scale;
    }
    const int32_t ilim = static_cast<int32_t>(lim);
    const float inv_scale = pad_tok ? 0.0f : (1.0f / scale);
    for (uint32_t g = warp; g < n_groups; g += kVWarps) {
        const uint32_t e0 = g * 256u + lane * 8u;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (!pad_tok) {
            if (a.taps_bf16 != nullptr) {
                ld8_bf16_act(a.taps_bf16 + static_cast<uint64_t>(src_t) * a.k + e0, v);
            } else {
                ld8_act(a.taps_f32 + static_cast<uint64_t>(src_t) * a.k + e0, v);
            }
        }
        unsigned long long lo = 0ull;
        unsigned long long hi = 0ull;
        int32_t gs = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            int32_t c = __float2int_rn(v[j] * inv_scale);
            c = max(-ilim, min(ilim, c));
            gs += c;
            const int32_t l = static_cast<int32_t>(static_cast<int8_t>(c & 0xFF));
            lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
            hi |= static_cast<unsigned long long>(static_cast<uint8_t>((c - l) >> 8)) << (8u * j);
        }
        const uint32_t q = lane & 3u;
        const uint64_t at = static_cast<uint64_t>(t) * a.code_stride + g * 256u
            + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
        *reinterpret_cast<uint32_t*>(a.codes + at) = static_cast<uint32_t>(lo);
        *reinterpret_cast<uint32_t*>(a.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
        if (a.act16 != 0u) {
            *reinterpret_cast<uint32_t*>(a.codes_hi + at) = static_cast<uint32_t>(hi);
            *reinterpret_cast<uint32_t*>(a.codes_hi + at + 64u) = static_cast<uint32_t>(hi >> 32);
        }
        int32_t gs64 = gs;
        gs64 += __shfl_xor_sync(0xFFFFFFFFu, gs64, 1);
        gs64 += __shfl_xor_sync(0xFFFFFFFFu, gs64, 2);
        gs64 += __shfl_xor_sync(0xFFFFFFFFu, gs64, 4);
        if (a.gsum64 != nullptr && (lane & 7u) == 0u) {
            a.gsum64[(static_cast<uint64_t>(t) * a.gsum_stride + g) * 4u + (lane >> 3)] = gs64;
        }
        gs = gs64 + __shfl_xor_sync(0xFFFFFFFFu, gs64, 8);
        gs += __shfl_xor_sync(0xFFFFFFFFu, gs, 16);
        if (lane == 0u) {
            a.gsum[static_cast<uint64_t>(t) * a.gsum_stride + g] = gs;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// G256 integer matmul
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void mma_s8(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_k16(int32_t c[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Four nibbles in the low 16 bits to four bytes.
__device__ __forceinline__ uint32_t spread4(uint32_t n16) {
    uint32_t v = n16 & 0xFFFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    return v;
}

__device__ __forceinline__ uint32_t expand2_to_4_s8(uint32_t b16) {
    uint32_t v = b16 & 0xFFFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    v = (v | (v << 2)) & 0x33333333u;
    return v;
}

__device__ __forceinline__ uint32_t expand1_to_bit2_s8(uint32_t b8) {
    uint32_t v = b8 & 0xFFu;
    v = (v | (v << 12)) & 0x000F000Fu;
    v = (v | (v << 6)) & 0x03030303u;
    v = ((v | (v << 3)) & 0x11111111u) << 2;
    return v;
}

// Four E2M1 nibbles in bits 0..15 -> four signed int8 values in doubled E2M1 {-12..-1, 0, 1..12}.
__device__ __forceinline__ uint32_t fp4x4_to_s8x4(uint32_t v16) {
    const uint32_t m = v16 & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, m);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m);
    return __byte_perm(pos, neg, 0x3210u | ((v16 & 0x8888u) >> 1));
}

// Half of hardware UE4M3 value (branchless SEL; pairs with doubled E2M1 in `fp4x4_to_s8x4`).
__device__ __forceinline__ float ue4m3_half_f32(uint32_t c) {
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    const float norm = __uint_as_float(((e + 119u) << 23) | (m << 20));
    return e == 0u ? (static_cast<float>(m) * 0.0009765625f) : norm;
}

struct GemmArgs {
    const uint8_t* tiles;
    const int8_t* codes;     // [n_tok][code_stride]
    const int8_t* codes_hi;  // high plane (PL == 2)
    const float* scale;      // [n_tok]
    const int32_t* gsum;     // [n_tok][gsum_stride]
    const int32_t* gsum64;   // [n_tok][gsum_stride * 4]
    float* out;              // [k_split][..][out_stride]
    uint64_t out_seg_stride;
    uint32_t n_rt;           // row tiles
    uint32_t n_groups;       // column groups of 256
    uint32_t k_split;
    uint32_t n_tok;
    uint32_t code_stride;
    uint32_t gsum_stride;
    uint32_t out_stride;
    uint32_t upc;            // (row tile, split) units per CTA
    uint32_t tcc;            // token chunks per CTA
};

// One warp owns a (row tile, column split, token chunk): 16 rows, a run of column groups and
// 8 * NTG tokens. The row tile's weights are the A operand (16 rows by 32 columns per MMA), the
// activation codes of 8 tokens are the B operand. Per group of 256 columns the integer sums of
// 8 MMAs become one fmaf per (row, token). Warps of a CTA that differ only in the token chunk
// read the same tile, so a tile is fetched from DRAM once per CTA.
template <int NTG, int PL>
__global__ void __launch_bounds__(256) glm_gemm_kernel(GemmArgs a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t unit = blockIdx.x * a.upc + warp / a.tcc;
    const uint32_t chunk = warp % a.tcc;
    const uint32_t rt = unit / a.k_split;
    const uint32_t seg = unit - rt * a.k_split;
    const uint32_t tok0 = chunk * (8u * NTG);
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = warp < a.upc * a.tcc && rt < a.n_rt && tok0 < a.n_tok && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTile;

    // The first tiles are read before the PDL entry: weights never change. A tile is asked for
    // one group before its use, or two in the int8 kernel of 9 to 16 tokens (the verify pass
    // of speculative decoding), where that measured faster; elsewhere it measured slower.
    constexpr bool kAhead2 = NTG == 2 && PL == 1;
    uint4 w[4];
    uint4 w1[4];
    float4 gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 gt1 = gt;
    for (int i = 0; i < 4; ++i) {
        w[i] = make_uint4(0u, 0u, 0u, 0u);
        w1[i] = w[i];
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldg(wp + i);
        }
        gt = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
        if (kAhead2 && g0 + 1u < g1) {
            const uint4* wq = reinterpret_cast<const uint4*>(tp + kTile + lane * 64u);
            for (int i = 0; i < 4; ++i) {
                w1[i] = __ldg(wq + i);
            }
            gt1 = __ldg(reinterpret_cast<const float4*>(tp + kTile + 2048u + grp * 16u));
        }
    }
    GLM_PDL_GEMM_WAIT();
    if (!live) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    float acc[NTG][4];
    for (int tg = 0; tg < NTG; ++tg) {
        for (int i = 0; i < 4; ++i) {
            acc[tg][i] = 0.0f;
        }
    }

    for (uint32_t g = g0; g < g1; ++g) {
        // Fetch a later tile while this one is multiplied.
        uint4 w2[4];
        float4 gt2 = gt1;
        for (int i = 0; i < 4; ++i) {
            w2[i] = w1[i];
        }
        if (g + (kAhead2 ? 2u : 1u) < g1) {
            const uint8_t* np = tp + (kAhead2 ? 2u : 1u) * kTile;
            const uint4* wp = reinterpret_cast<const uint4*>(np + lane * 64u);
            for (int i = 0; i < 4; ++i) {
                w2[i] = __ldg(wp + i);
            }
            gt2 = __ldg(reinterpret_cast<const float4*>(np + 2048u + grp * 16u));
        }

        // Code sums of this lane's two output tokens, asked for before the MMAs and pre-seeded
        // directly into `c[0][tg]` (`-8 * gsum` zero-point offset at 0 extra ALU ops).
        int32_t gs[NTG][2];
        int32_t c[PL][NTG][4];
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t ta = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig;
            const int32_t sa = ta < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta) * a.gsum_stride + g) : 0;
            const int32_t sb = ta + 1u < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta + 1u) * a.gsum_stride + g) : 0;
            gs[tg][0] = sa;
            gs[tg][1] = sb;
            c[0][tg][0] = -8 * sa;
            c[0][tg][1] = -8 * sb;
            c[0][tg][2] = -8 * sa;
            c[0][tg][3] = -8 * sb;
            if (PL == 2) {
                for (int i = 0; i < 4; ++i) {
                    c[PL - 1][tg][i] = 0;
                }
            }
        }
        // The codes of a token and group are stored in fragment order: this lane's B operands
        // of the 8 steps are 64 consecutive bytes at tig * 64. Half a group (4 steps) is read
        // in one burst of loads before its MMAs, so the loads overlap instead of each MMA
        // waiting for its own.
        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[PL][NTG][2];
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                for (int p = 0; p < PL; ++p) {
                    bq[p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
                    bq[p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tok < a.n_tok) {
                    bq[0][tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                    bq[0][tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                    if (PL == 2) {
                        bq[PL - 1][tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes_hi + at));
                        bq[PL - 1][tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes_hi + at + 16u));
                    }
                }
            }
            for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                const uint32_t s = hb * 4u + s4;
                const uint4 wv = w[s >> 1];
                const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                const uint32_t av[4] = {spread4(lo), spread4(lo >> 16), spread4(hi), spread4(hi >> 16)};
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint4 bv = bq[0][tg][s4 >> 1];
                    mma_s8(c[0][tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                    if (PL == 2) {
                        const uint4 hv = bq[PL - 1][tg][s4 >> 1];
                        mma_s8(c[PL - 1][tg], av, (s4 & 1u) ? hv.z : hv.x, (s4 & 1u) ? hv.w : hv.y);
                    }
                }
            }
        }

        // c[i]: i < 2 is row grp, i >= 2 is row grp + 8. Even i is token 2 tig, odd is 2 tig + 1.
        for (int tg = 0; tg < NTG; ++tg) {
            const int32_t sa = gs[tg][0];
            const int32_t sb = gs[tg][1];
            for (int i = 0; i < 4; ++i) {
                int32_t dot = c[0][tg][i];
                if (PL == 2) {
                    dot += c[PL - 1][tg][i] * 256;
                }
                const int32_t sg = (i & 1) ? sb : sa;
                const float sc = i < 2 ? gt.x : gt.z;
                const float cc = i < 2 ? gt.y : gt.w;
                acc[tg][i] = fmaf(sc, static_cast<float>(dot), fmaf(cc, static_cast<float>(sg), acc[tg][i]));
            }
        }

        for (int i = 0; i < 4; ++i) {
            w[i] = kAhead2 ? w1[i] : w2[i];
            w1[i] = w2[i];
        }
        gt = kAhead2 ? gt1 : gt2;
        gt1 = gt2;
        tp += kTile;
    }

    GLM_PDL_GEMM_EPILOGUE();
    float* out = a.out + seg * a.out_seg_stride;
    for (int tg = 0; tg < NTG; ++tg) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[tg][i] * loopy_ld_act(a.scale + tok);
            }
        }
    }
}

// Warp-scheduled small-M (`M = 1..128`, `PL = 1` INT8 or `PL = 2` INT16) Tensor-Core GEMM for
// 64-column sub-block mixed-precision tiles (`GLM_WMODE_G64_{4B,3B,2B}`).
template <int NTG, int PL, int BITS>
__global__ void __launch_bounds__(256) glm_gemm_g64_kernel(GemmArgs a) {
    constexpr uint32_t kCodeBytes = BITS == 4 ? 2048u : (BITS == 3 ? 1536u : 1024u);
    constexpr uint32_t kTileB = kCodeBytes + 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t unit = blockIdx.x * a.upc + warp / a.tcc;
    const uint32_t chunk = warp % a.tcc;
    const uint32_t rt = unit / a.k_split;
    const uint32_t seg = unit - rt * a.k_split;
    const uint32_t tok0 = chunk * (8u * NTG);
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = warp < a.upc * a.tcc && rt < a.n_rt && tok0 < a.n_tok && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTileB;

    uint4 w[4];
    uint4 wh1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 gm01 = make_uint4(0u, 0u, 0u, 0u);
    uint4 gm23 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = 0; i < 4; ++i) w[i] = make_uint4(0u, 0u, 0u, 0u);

    const auto load_tile = [&](const uint8_t* p, uint4 out_w[4], uint4& out_h1, uint4& out_m01, uint4& out_m23) {
        if constexpr (BITS == 4) {
            const uint4* wp = reinterpret_cast<const uint4*>(p + lane * 64u);
            for (int i = 0; i < 4; ++i) out_w[i] = __ldg(wp + i);
        } else {
            const uint4* wp = reinterpret_cast<const uint4*>(p + lane * 32u);
            out_w[0] = __ldg(wp);
            out_w[1] = __ldg(wp + 1);
            if constexpr (BITS == 3) {
                out_h1 = __ldg(reinterpret_cast<const uint4*>(p + 1024u + lane * 16u));
            }
        }
        const uint4* mp = reinterpret_cast<const uint4*>(p + kCodeBytes + grp * 32u);
        out_m01 = __ldg(mp);
        out_m23 = __ldg(mp + 1);
    };

    if (live) {
        load_tile(tp, w, wh1, gm01, gm23);
    }
    GLM_PDL_GEMM_WAIT();
    if (!live) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    float acc[NTG][4];
    for (int tg = 0; tg < NTG; ++tg) {
        for (int i = 0; i < 4; ++i) acc[tg][i] = 0.0f;
    }

    for (uint32_t g = g0; g < g1; ++g) {
        uint4 nw[4] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        uint4 nh1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nm01 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nm23 = make_uint4(0u, 0u, 0u, 0u);
        if (g + 1u < g1) {
            load_tile(tp + kTileB, nw, nh1, nm01, nm23);
        }

        const uint32_t m_raw[4][2] = {
            {gm01.x, gm01.y}, {gm01.z, gm01.w}, {gm23.x, gm23.y}, {gm23.z, gm23.w}
        };
        const uint32_t w2_arr[8] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w};
        const uint32_t h1_arr[4] = {wh1.x, wh1.y, wh1.z, wh1.w};

        uint4 gs64[NTG][2];
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t ta = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig;
            gs64[tg][0] = ta < a.n_tok
                ? loopy_ld_act(reinterpret_cast<const uint4*>(a.gsum64 + (static_cast<uint64_t>(ta) * a.gsum_stride + g) * 4u))
                : make_uint4(0u, 0u, 0u, 0u);
            gs64[tg][1] = ta + 1u < a.n_tok
                ? loopy_ld_act(reinterpret_cast<const uint4*>(a.gsum64 + (static_cast<uint64_t>(ta + 1u) * a.gsum_stride + g) * 4u))
                : make_uint4(0u, 0u, 0u, 0u);
        }

        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[PL][NTG][2];
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                for (int p = 0; p < PL; ++p) {
                    bq[p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
                    bq[p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tok < a.n_tok) {
                    bq[0][tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                    bq[0][tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                    if (PL == 2) {
                        bq[PL - 1][tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes_hi + at));
                        bq[PL - 1][tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes_hi + at + 16u));
                    }
                }
            }
            for (uint32_t sub_in_hb = 0; sub_in_hb < 2u; ++sub_in_hb) {
                const uint32_t sub = hb * 2u + sub_in_hb;
                int32_t c_sub[PL][NTG][4];
                for (int p = 0; p < PL; ++p) {
                    for (int tg = 0; tg < NTG; ++tg) {
                        for (int i = 0; i < 4; ++i) c_sub[p][tg][i] = 0;
                    }
                }
                for (uint32_t ds = 0; ds < 2u; ++ds) {
                    const uint32_t s = sub * 2u + ds;
                    const uint32_t s4 = sub_in_hb * 2u + ds;
                    uint32_t lo = 0u, hi = 0u;
                    if constexpr (BITS == 4) {
                        const uint4 wv = w[s >> 1];
                        lo = (s & 1u) ? wv.z : wv.x;
                        hi = (s & 1u) ? wv.w : wv.y;
                    } else {
                        const uint32_t w2 = w2_arr[s];
                        lo = expand2_to_4_s8(w2);
                        hi = expand2_to_4_s8(w2 >> 16);
                        if constexpr (BITS == 3) {
                            const uint32_t h16 = (h1_arr[s >> 1] >> ((s & 1u) * 16u)) & 0xFFFFu;
                            lo |= expand1_to_bit2_s8(h16);
                            hi |= expand1_to_bit2_s8(h16 >> 8);
                        }
                    }
                    const uint32_t av[4] = {spread4(lo), spread4(lo >> 16), spread4(hi), spread4(hi >> 16)};
                    for (int tg = 0; tg < NTG; ++tg) {
                        const uint4 bv = bq[0][tg][s4 >> 1];
                        mma_s8(c_sub[0][tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                        if (PL == 2) {
                            const uint4 hv = bq[PL - 1][tg][s4 >> 1];
                            mma_s8(c_sub[PL - 1][tg], av, (s4 & 1u) ? hv.z : hv.x, (s4 & 1u) ? hv.w : hv.y);
                        }
                    }
                }
                const float2 sc_r0 = __half22float2(*reinterpret_cast<const __half2*>(&m_raw[sub][0]));
                const float2 sc_r8 = __half22float2(*reinterpret_cast<const __half2*>(&m_raw[sub][1]));
                for (int tg = 0; tg < NTG; ++tg) {
                    const int32_t sa = reinterpret_cast<const int32_t*>(&gs64[tg][0])[sub];
                    const int32_t sb = reinterpret_cast<const int32_t*>(&gs64[tg][1])[sub];
                    for (int i = 0; i < 4; ++i) {
                        int32_t dot = c_sub[0][tg][i];
                        if (PL == 2) dot += c_sub[PL - 1][tg][i] * 256;
                        const int32_t sg = (i & 1) ? sb : sa;
                        const float sc = i < 2 ? sc_r0.x : sc_r8.x;
                        const float cc = i < 2 ? sc_r0.y : sc_r8.y;
                        acc[tg][i] = fmaf(sc, static_cast<float>(dot), fmaf(cc, static_cast<float>(sg), acc[tg][i]));
                    }
                }
            }
        }

        for (int i = 0; i < 4; ++i) w[i] = nw[i];
        wh1 = nh1;
        gm01 = nm01;
        gm23 = nm23;
        tp += kTileB;
    }

    GLM_PDL_GEMM_EPILOGUE();
    float* out = a.out + seg * a.out_seg_stride;
    constexpr float kInv64 = 1.0f / 64.0f;
    for (int tg = 0; tg < NTG; ++tg) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] =
                    acc[tg][i] * (loopy_ld_act(a.scale + tok) * kInv64);
            }
        }
    }
}

// Warp-scheduled exact INT8/INT16-activation x Native QAT NVFP4-weight (`GLM_WMODE_NVFP4`, 2368 B/tile)
// Tensor-Core GEMM (`m16n8k16.s32.s8.s8.s32`) for low-latency decode (`M=1..31`), speculative tree verify,
// DFlash-2 drafter (`PL=2`), and non-sm_120a GPUs.
template <int NTG, int PL>
__global__ void __launch_bounds__(256) glm_gemm_nvfp4_s8_kernel(GemmArgs a) {
    constexpr uint32_t kTileNv = GLM_NVFP4_TILE_BYTES;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t unit = blockIdx.x * a.upc + warp / a.tcc;
    const uint32_t chunk = warp % a.tcc;
    const uint32_t rt = unit / a.k_split;
    const uint32_t seg = unit - rt * a.k_split;
    const uint32_t tok0 = chunk * (8u * NTG);
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = warp < a.upc * a.tcc && rt < a.n_rt && tok0 < a.n_tok && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTileNv;

    uint4 w[4];
    uint4 sfa_r0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_r8 = make_uint4(0u, 0u, 0u, 0u);
    float2 w_gs = make_float2(0.0f, 0.0f);
    for (int i = 0; i < 4; ++i) w[i] = make_uint4(0u, 0u, 0u, 0u);

    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        for (int i = 0; i < 4; ++i) w[i] = __ldg(wp + i);
        sfa_r0 = __ldg(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u);
        sfa_r8 = __ldg(reinterpret_cast<const uint4*>(tp + 2048u) + grp * 2u + 1u);
        w_gs = __ldg(reinterpret_cast<const float2*>(tp + 2304u) + grp);
    }
    GLM_PDL_GEMM_WAIT();
    if (!live) {
        GLM_PDL_GEMM_EPILOGUE();
        return;
    }

    float acc[NTG][4];
    for (int tg = 0; tg < NTG; ++tg) {
        for (int i = 0; i < 4; ++i) acc[tg][i] = 0.0f;
    }

    for (uint32_t g = g0; g < g1; ++g) {
        uint4 nw[4] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        uint4 nsfa0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nsfa8 = make_uint4(0u, 0u, 0u, 0u);
        float2 ngs = make_float2(0.0f, 0.0f);
        if (g + 1u < g1) {
            const uint8_t* np = tp + kTileNv;
            const uint4* wp = reinterpret_cast<const uint4*>(np + lane * 64u);
            for (int i = 0; i < 4; ++i) nw[i] = __ldg(wp + i);
            nsfa0 = __ldg(reinterpret_cast<const uint4*>(np + 2048u) + grp * 2u);
            nsfa8 = __ldg(reinterpret_cast<const uint4*>(np + 2048u) + grp * 2u + 1u);
            ngs = __ldg(reinterpret_cast<const float2*>(np + 2304u) + grp);
        }

        const uint32_t sfa0_m[4] = {sfa_r0.x, sfa_r0.y, sfa_r0.z, sfa_r0.w};
        const uint32_t sfa8_m[4] = {sfa_r8.x, sfa_r8.y, sfa_r8.z, sfa_r8.w};
        const float2 gs_cur = w_gs;

        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[PL][NTG][2];
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                for (int p = 0; p < PL; ++p) {
                    bq[p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
                    bq[p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tok < a.n_tok) {
                    bq[0][tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                    bq[0][tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                    if (PL == 2) {
                        bq[PL - 1][tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes_hi + at));
                        bq[PL - 1][tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes_hi + at + 16u));
                    }
                }
            }
            for (uint32_t m_local = 0; m_local < 2u; ++m_local) {
                const uint32_t m = hb * 2u + m_local;
                const uint4 wm = w[m];
                for (uint32_t q = 0; q < 4u; ++q) {
                    const uint32_t src_r0 = (q < 2u) ? wm.x : wm.z;
                    const uint32_t src_r8 = (q < 2u) ? wm.y : wm.w;
                    const uint32_t src_lane = 4u * grp + (q & 1u) * 2u + (tig >> 1);
                    const uint32_t shift = (tig & 1u) * 16u;
                    const uint32_t sh_r0 = __shfl_sync(0xFFFFFFFFu, src_r0, src_lane);
                    const uint32_t sh_r8 = __shfl_sync(0xFFFFFFFFu, src_r8, src_lane);
                    const uint32_t ra0 = fp4x4_to_s8x4((sh_r0 >> shift) & 0xFFFFu);
                    const uint32_t ra1 = fp4x4_to_s8x4((sh_r8 >> shift) & 0xFFFFu);

                    const float sc0 = ue4m3_half_f32((sfa0_m[m] >> (8u * q)) & 0xFFu) * gs_cur.x;
                    const float sc8 = ue4m3_half_f32((sfa8_m[m] >> (8u * q)) & 0xFFu) * gs_cur.y;

                    const uint32_t s4 = m_local * 2u + (q >> 1);
                    for (int tg = 0; tg < NTG; ++tg) {
                        int32_t cq[PL][4];
                        for (int p = 0; p < PL; ++p) {
                            cq[p][0] = 0; cq[p][1] = 0; cq[p][2] = 0; cq[p][3] = 0;
                        }
                        const uint4 bv = bq[0][tg][s4 >> 1];
                        const uint32_t b_half0 = (s4 & 1u) ? bv.z : bv.x;
                        const uint32_t b_half1 = (s4 & 1u) ? bv.w : bv.y;
                        mma_s8_k16(cq[0], ra0, ra1, (q & 1u) ? b_half1 : b_half0);
                        if (PL == 2) {
                            const uint4 hv = bq[PL - 1][tg][s4 >> 1];
                            const uint32_t h_half0 = (s4 & 1u) ? hv.z : hv.x;
                            const uint32_t h_half1 = (s4 & 1u) ? hv.w : hv.y;
                            mma_s8_k16(cq[PL - 1], ra0, ra1, (q & 1u) ? h_half1 : h_half0);
                        }
                        for (int i = 0; i < 4; ++i) {
                            int32_t dot = cq[0][i];
                            if (PL == 2) dot += cq[PL - 1][i] * 256;
                            acc[tg][i] = fmaf(i < 2 ? sc0 : sc8, static_cast<float>(dot), acc[tg][i]);
                        }
                    }
                }
            }
        }

        for (int i = 0; i < 4; ++i) w[i] = nw[i];
        sfa_r0 = nsfa0;
        sfa_r8 = nsfa8;
        w_gs = ngs;
        tp += kTileNv;
    }

    GLM_PDL_GEMM_EPILOGUE();
    float* out = a.out + seg * a.out_seg_stride;
    for (int tg = 0; tg < NTG; ++tg) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[tg][i] * loopy_ld_act(a.scale + tok);
            }
        }
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

// Bytes of shared memory of glm_gemm_tiled_kernel<NOCT>: two slabs.
#define GLM_TILED_SLAB(noct) ((noct) * 2080u)

// The matmul of passes with many tokens (int8 codes). glm_gemm_kernel reads a token's codes
// again for every row tile, which for a long pass is far more traffic than the weights. Here a
// CTA owns 256 rows (a row tile per warp), 8 * NOCT tokens and a run of column groups, and
// keeps the codes of its tokens for one group in shared memory: a slab holds them as the B
// operands the warps read ([octet of tokens][quarter of the group][lane], 16 bytes each),
// followed by the tokens' code sums. The slab of the next group arrives by cp.async while this
// one is multiplied. The kernel is bound by how many instructions its warps issue, so it runs
// 16 warps on an SM and keeps a thread below 128 registers. Sums and float steps per
// (row, token) are those of glm_gemm_kernel, so both give the same bits.
template <int NOCT>
__global__ void __launch_bounds__(512, 1) glm_gemm_tiled_kernel(GemmArgs a) {
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = GLM_TILED_SLAB(NOCT);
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

    // The first tile is read before the PDL entry: weights never change.
    uint4 wn[4];
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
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

    // Moving a slab: the 16 chunks of 16 bytes of a token's group go to 16 neighbouring lanes,
    // so a warp asks for whole cache lines. Chunk `ch` holds quarter ch % 4 of the B operands
    // of lanes with tig = ch / 4. A thread also moves the code sum of one token.
    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4;
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* codes_base = glm_pdl_barrier(a.codes);
    const int32_t* gsum_base = glm_pdl_barrier(a.gsum);
    const int8_t* src0 = codes_base + static_cast<uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
    const uint64_t src_step = static_cast<uint64_t>(a.code_stride) * 32u;
    const bool sum_live = threadIdx.x < 8u * NOCT && tok0 + threadIdx.x < a.n_tok;
    // Tokens past the end multiply by zero.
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
    for (int o = 0; o < NOCT; ++o) {
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    for (uint32_t g = g0; g < g1; ++g) {
        const uint32_t b = (g - g0) & 1u;
        // This tile's A operands of the 8 steps.
        uint32_t av[8][4];
        const float4 gt = gn;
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
            for (uint32_t o = 0; o < NOCT; o += 2u) {
                // c[h][i]: i < 2 is row grp, i >= 2 is row grp + 8. Even i is token 2 tig of
                // octet o + h, odd i is 2 tig + 1. Starting at -8 * sum gives dot - 8 * sum, as
                // in glm_gemm_kernel. Two octets are interleaved: an MMA waits for the one
                // before it on the same accumulators.
                const int32_t sa0 = sums[o * 8u + 2u * tig];
                const int32_t sb0 = sums[o * 8u + 2u * tig + 1u];
                const int32_t sa1 = sums[o * 8u + 8u + 2u * tig];
                const int32_t sb1 = sums[o * 8u + 8u + 2u * tig + 1u];
                int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint4 x0 = cb[(o * 4u + i) * 32u + lane];
                    const uint4 x1 = cb[(o * 4u + 4u + i) * 32u + lane];
                    mma_s8(c0, av[2u * i], x0.x, x0.y);
                    mma_s8(c1, av[2u * i], x1.x, x1.y);
                    mma_s8(c0, av[2u * i + 1u], x0.z, x0.w);
                    mma_s8(c1, av[2u * i + 1u], x1.z, x1.w);
                }
                const float fa0 = static_cast<float>(sa0);
                const float fb0 = static_cast<float>(sb0);
                const float fa1 = static_cast<float>(sa1);
                const float fb1 = static_cast<float>(sb1);
                acc[o][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[o][0]));
                acc[o][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[o][1]));
                acc[o][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[o][2]));
                acc[o][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[o][3]));
                acc[o + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, fa1, acc[o + 1u][0]));
                acc[o + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, fb1, acc[o + 1u][1]));
                acc[o + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, fa1, acc[o + 1u][2]));
                acc[o + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, fb1, acc[o + 1u][3]));
            }
            // The next tile is asked for only now, when the registers of this one are free.
            if (more) {
                tp += kTile;
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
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
    for (uint32_t o = 0; o < NOCT; ++o) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * loopy_ld_act(a.scale + tok);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------------------------

// Loads `epl` elements of a head vector for one lane.
__device__ __forceinline__ void head_load(
    const float* y, uint64_t seg_stride, uint32_t n_seg, uint64_t at, uint32_t epl, float v[4]
) {
    for (uint32_t j = 0; j < 4u; ++j) {
        v[j] = j < epl ? ld_parts(y, seg_stride, n_seg, at + j) : 0.0f;
    }
}

// Per-head RMS norm with weights, then RoPE at `pos`. Runs on a whole warp: lane L holds
// elements L * epl .. L * epl + epl - 1 of the head. `freq` null skips RoPE. neox 0 rotates
// pairs (2 i, 2 i + 1), neox 1 rotates pairs (i, i + head_dim / 2).
__device__ __forceinline__ void head_norm_rope(
    float v[4], uint32_t epl, uint32_t lane, uint32_t head_dim, const float* gamma, float eps,
    const float* freq, uint32_t pos, uint32_t neox
) {
    float ss = 0.0f;
    for (uint32_t j = 0; j < epl; ++j) {
        ss += v[j] * v[j];
    }
    ss = warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss / static_cast<float>(head_dim) + eps);
    for (uint32_t j = 0; j < epl; ++j) {
        v[j] = v[j] * inv * __ldg(gamma + lane * epl + j);
    }
    if (freq == nullptr) {
        return;
    }
    const float pf = static_cast<float>(pos);
    if (neox == 0u) {
        for (uint32_t jj = 0; jj < epl / 2u; ++jj) {
            float sn;
            float cs;
            sincosf(pf * __ldg(freq + lane * (epl / 2u) + jj), &sn, &cs);
            const float x0 = v[2u * jj];
            const float x1 = v[2u * jj + 1u];
            v[2u * jj] = x0 * cs - x1 * sn;
            v[2u * jj + 1u] = x0 * sn + x1 * cs;
        }
    } else {
        for (uint32_t j = 0; j < epl; ++j) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[j], 16);
            float sn;
            float cs;
            sincosf(pf * __ldg(freq + (lane & 15u) * epl + j), &sn, &cs);
            v[j] = lane < 16u ? v[j] * cs - other * sn : other * sn + v[j] * cs;
        }
    }
}

struct KvArgs {
    const GlmStep* st;
    const float* y;        // matmul output holding the K and V rows
    const float* k_norm;   // [head_dim]
    const float* freq;     // [head_dim / 2] or null
    __half* kv_k;          // [cap][n_kv_heads * head_dim] (FP16 mode)
    __half* kv_v;
    uint8_t* kv_k8;        // [cap][n_kv_heads * head_dim] (FP8 mode)
    uint8_t* kv_v8;
    uint8_t* kv_k4;        // [cap][n_kv_heads * 64] (NF4_64 or NVFP4 4-bit Global KV mode)
    uint8_t* kv_v4;        // [cap_tiles][n_kv_heads][64][16]
    __half* kv_ks;         // [cap][n_kv_heads * 2] (NF4_64 mode)
    __half* kv_vs;         // [cap_tiles][n_kv_heads][2][16]
    uint8_t* kv_k_sf;      // [cap][n_kv_heads * 8] (Unit-scale Block-16 NVFP4 UE4M3 scales)
    uint8_t* kv_v_sf;      // [cap_tiles][n_kv_heads][8][16]
    const uint32_t* page_table;
    uint32_t max_pages;
    uint32_t ring_tiles;
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t k_off;
    uint32_t v_off;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t neox;
    uint32_t mma;          // 1 = the fragment layout glm_attn_mma_kernel reads
    float eps;
    // Tree pass: rows go to the node buffers instead of the cache, see GlmTree.
    const GlmTree* tree;
    __half* node_k;        // [node][n_kv_heads][head_dim], dims in the cache's K order
    __half* node_v;        // [node][n_kv_heads][head_dim], dims in order
};

// Fragment layout of the target's cache (mma = 1). It holds the same f16 values as the plain
// rows, placed where the tensor-core attention loads them with one 8-byte read per MMA:
//   K, key j: dims of every block of 16 in the order 0 1 8 9 2 3 10 11 4 5 12 13 6 7 14 15.
//   V, tile of 16 keys j / 16: [dim][16 keys], the keys of a dim in that same order.
__device__ __forceinline__ uint32_t frag16(uint32_t r) {
    return ((r & 7u) >> 1) * 4u + (r >> 3) * 2u + (r & 1u);
}

__device__ __forceinline__ __half f32_to_half_finite(float x) {
    if (!(x == x)) {
        return __float2half_rn(0.0f);
    }
    return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

// One warp per (KV head, token): normalized, rotated K and raw V as f16, kv8, or NF4_64 cache rows.
__global__ void __launch_bounds__(32) glm_kv_kernel(KvArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t epl = hd / 32u;
    const bool bmode = a.tree == nullptr && loopy_ld_act(&a.st->batch_mode) != 0u;
    if (a.tree == nullptr && !bmode && t >= loopy_ld_act(&a.st->n_tok)) {
        return;
    }
    const uint32_t slot = bmode ? loopy_ld_act(&a.st->tok_slot[t]) : loopy_ld_act(&a.st->slot0);
    if (slot == kNone) {
        return;
    }
    const uint32_t pos = bmode
        ? loopy_ld_act(&a.st->tok_pos[t])
        : (loopy_ld_act(&a.st->pos0) + (a.tree != nullptr ? loopy_ld_act(&a.tree->depth[t]) : t));
    const uint64_t at = static_cast<uint64_t>(t) * a.y_stride + c * hd + lane * epl;
    float k[4];
    float v[4];
    head_load(a.y, a.y_seg_stride, a.y_seg, at + a.k_off, epl, k);
    head_norm_rope(k, epl, lane, hd, a.k_norm, a.eps, a.freq, pos, a.neox);
    head_load(a.y, a.y_seg_stride, a.y_seg, at + a.v_off, epl, v);
    if (a.tree != nullptr) {
        const uint64_t nrow = (static_cast<uint64_t>(t) * a.n_kv_heads + c) * hd;
        if (a.kv_k_sf != nullptr) {
            float km = fmaxf(fmaxf(fabsf(k[0]), fabsf(k[1])), fmaxf(fabsf(k[2]), fabsf(k[3])));
            float vm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            for (int o = 2; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, o));
                vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, o));
            }
            const uint8_t ks_u8 = glm_nvfp4_kv_ue4m3_up(km * (1.0f / 6.0f));
            const uint8_t vs_u8 = glm_nvfp4_kv_ue4m3_up(vm * (1.0f / 6.0f));
            const float ks_f = glm_nvfp4_kv_ue4m3_val(ks_u8);
            const float vs_f = glm_nvfp4_kv_ue4m3_val(vs_u8);
            const float inv_ks = ks_f > 0.0f ? (1.0f / ks_f) : 0.0f;
            const float inv_vs = vs_f > 0.0f ? (1.0f / vs_f) : 0.0f;
            const __half ks_h = __ushort_as_half(kv8_to_hbits(ks_u8));
            const __half vs_h = __ushort_as_half(kv8_to_hbits(vs_u8));
            for (uint32_t pair = 0; pair < 2u; ++pair) {
                const uint32_t j0 = pair * 2u;
                const uint8_t pk2 = glm_nvfp4_kv_e2m1x2(k[j0] * inv_ks, k[j0 + 1u] * inv_ks);
                const uint8_t pv2 = glm_nvfp4_kv_e2m1x2(v[j0] * inv_vs, v[j0 + 1u] * inv_vs);
                __half2 hk01, hk23, hv01, hv23;
                e2m1x4_to_h2_unit(static_cast<uint32_t>(pk2), hk01, hk23);
                e2m1x4_to_h2_unit(static_cast<uint32_t>(pv2), hv01, hv23);
                const uint32_t e0 = lane * 4u + j0;
                const uint32_t e1 = e0 + 1u;
                a.node_k[nrow + (e0 & ~15u) + frag16(e0 & 15u)] = __hmul(__low2half(hk01), ks_h);
                a.node_k[nrow + (e1 & ~15u) + frag16(e1 & 15u)] = __hmul(__high2half(hk01), ks_h);
                a.node_v[nrow + e0] = __hmul(__low2half(hv01), vs_h);
                a.node_v[nrow + e1] = __hmul(__high2half(hv01), vs_h);
            }
        } else if (a.kv_k4 != nullptr) {
            float km = fmaxf(fmaxf(fabsf(k[0]), fabsf(k[1])), fmaxf(fabsf(k[2]), fabsf(k[3])));
            float vm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            for (int o = 8; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, o));
                vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, o));
            }
            const __half ks_h = f32_to_half_finite(km);
            const __half vs_h = f32_to_half_finite(vm);
            const float ks_f = __half2float(ks_h);
            const float vs_f = __half2float(vs_h);
            const float inv_ks = ks_f > 0.0f ? (1.0f / ks_f) : 0.0f;
            const float inv_vs = vs_f > 0.0f ? (1.0f / vs_f) : 0.0f;
            for (uint32_t j = 0; j < epl; ++j) {
                const uint32_t e = lane * epl + j;
                __half2 hk01, hk23, hv01, hv23;
                nf4x4_to_h2_unit(f32_to_nf4(k[j], inv_ks), hk01, hk23);
                nf4x4_to_h2_unit(f32_to_nf4(v[j], inv_vs), hv01, hv23);
                a.node_k[nrow + (e & ~15u) + frag16(e & 15u)] = __hmul(__low2half(hk01), ks_h);
                a.node_v[nrow + e] = __hmul(__low2half(hv01), vs_h);
            }
        } else if (a.kv_k8 != nullptr) {
            for (uint32_t j = 0; j < epl; ++j) {
                const uint32_t e = lane * epl + j;
                a.node_k[nrow + (e & ~15u) + frag16(e & 15u)] =
                    __ushort_as_half(kv8_to_hbits(f32_to_kv8(k[j])));
                a.node_v[nrow + e] =
                    __ushort_as_half(kv8_to_hbits(f32_to_kv8(v[j])));
            }
        } else {
            for (uint32_t j = 0; j < epl; ++j) {
                const uint32_t e = lane * epl + j;
                a.node_k[nrow + (e & ~15u) + frag16(e & 15u)] = f32_to_half_finite(k[j]);
                a.node_v[nrow + e] = f32_to_half_finite(v[j]);
            }
        }
        return;
    }
    const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, pos / 16u);
    const uint64_t pk = static_cast<uint64_t>(pt) * 16u + (pos & 15u);
    if (a.mma != 0u) {
        const uint32_t vslot = frag16(pos & 15u);
        if (a.kv_k_sf != nullptr) {
            // Unit-scale Block-16 NVFP4 Global KV (`head_dim == 128`, `epl == 4`): 4-lane subwarp covers 16 dims.
            float km = fmaxf(fmaxf(fabsf(k[0]), fabsf(k[1])), fmaxf(fabsf(k[2]), fabsf(k[3])));
            float vm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            for (int o = 2; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, o));
                vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, o));
            }
            const uint8_t ks_u8 = glm_nvfp4_kv_ue4m3_up(km * (1.0f / 6.0f));
            const uint8_t vs_u8 = glm_nvfp4_kv_ue4m3_up(vm * (1.0f / 6.0f));
            const float ks_f = glm_nvfp4_kv_ue4m3_val(ks_u8);
            const float vs_f = glm_nvfp4_kv_ue4m3_val(vs_u8);
            const float inv_ks = ks_f > 0.0f ? (1.0f / ks_f) : 0.0f;
            const float inv_vs = vs_f > 0.0f ? (1.0f / vs_f) : 0.0f;
            const uint32_t blk16 = lane >> 2;
            const uint64_t krow_idx = pk * a.n_kv_heads + c;
            if ((lane & 3u) == 0u) {
                a.kv_k_sf[krow_idx * 8u + blk16] = ks_u8;
                a.kv_v_sf[((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 8u + blk16) * 16u + vslot] = vs_u8;
            }
            for (uint32_t pair = 0; pair < 2u; ++pair) {
                const uint32_t j0 = pair * 2u;
                const uint32_t e0 = lane * 4u + j0;
                const uint32_t f0 = (e0 & ~15u) + frag16(e0 & 15u);
                a.kv_k4[krow_idx * 64u + (f0 >> 1)] = glm_nvfp4_kv_e2m1x2(k[j0] * inv_ks, k[j0 + 1u] * inv_ks);
                a.kv_v4[((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + (e0 >> 1)) * 16u + vslot] =
                    glm_nvfp4_kv_e2m1x2(v[j0] * inv_vs, v[j0 + 1u] * inv_vs);
            }
            return;
        }
        if (a.kv_k4 != nullptr) {
            // NF4_64 4-bit Global KV (`head_dim == 128`, `epl == 4`): half-warp `lane & 15` covers 64 dims.
            float km = fmaxf(fmaxf(fabsf(k[0]), fabsf(k[1])), fmaxf(fabsf(k[2]), fabsf(k[3])));
            float vm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            for (int o = 8; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, o));
                vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, o));
            }
            const __half ks_h = f32_to_half_finite(km);
            const __half vs_h = f32_to_half_finite(vm);
            const float ks_f = __half2float(ks_h);
            const float vs_f = __half2float(vs_h);
            const float inv_ks = ks_f > 0.0f ? (1.0f / ks_f) : 0.0f;
            const float inv_vs = vs_f > 0.0f ? (1.0f / vs_f) : 0.0f;
            const uint32_t blk = lane >> 4;
            const uint64_t krow_idx = pk * a.n_kv_heads + c;
            if ((lane & 15u) == 0u) {
                a.kv_ks[krow_idx * 2u + blk] = ks_h;
                a.kv_vs[((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + blk) * 16u + vslot] = vs_h;
            }
            for (uint32_t pair = 0; pair < 2u; ++pair) {
                const uint32_t j0 = pair * 2u;
                const uint32_t e0 = lane * 4u + j0;
                const uint32_t f0 = (e0 & ~15u) + frag16(e0 & 15u);
                const uint32_t nk0 = f32_to_nf4(k[j0], inv_ks);
                const uint32_t nk1 = f32_to_nf4(k[j0 + 1u], inv_ks);
                a.kv_k4[krow_idx * 64u + (f0 >> 1)] = static_cast<uint8_t>(nk0 | (nk1 << 4));
                const uint32_t nv0 = f32_to_nf4(v[j0], inv_vs);
                const uint32_t nv1 = f32_to_nf4(v[j0 + 1u], inv_vs);
                a.kv_v4[((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + (e0 >> 1)) * 16u + vslot] =
                    static_cast<uint8_t>(nv0 | (nv1 << 4));
            }
            return;
        }
        const uint64_t krow = (pk * a.n_kv_heads + c) * hd;
        const uint64_t vtile = (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * hd * 16u;
        if (a.kv_k8 != nullptr) {
            for (uint32_t j = 0; j < epl; ++j) {
                const uint32_t e = lane * epl + j;
                a.kv_k8[krow + (e & ~15u) + frag16(e & 15u)] = f32_to_kv8(k[j]);
                a.kv_v8[vtile + e * 16u + vslot] = f32_to_kv8(v[j]);
            }
        } else {
            for (uint32_t j = 0; j < epl; ++j) {
                const uint32_t e = lane * epl + j;
                a.kv_k[krow + (e & ~15u) + frag16(e & 15u)] = f32_to_half_finite(k[j]);
                a.kv_v[vtile + e * 16u + vslot] = f32_to_half_finite(v[j]);
            }
        }
        return;
    }
    const uint64_t row = pk * a.n_kv_heads * hd + c * hd + lane * epl;
    if (a.kv_k8 != nullptr) {
        for (uint32_t j = 0; j < epl; ++j) {
            a.kv_k8[row + j] = f32_to_kv8(k[j]);
            a.kv_v8[row + j] = f32_to_kv8(v[j]);
        }
    } else {
        for (uint32_t j = 0; j < epl; ++j) {
            a.kv_k[row + j] = f32_to_half_finite(k[j]);
            a.kv_v[row + j] = f32_to_half_finite(v[j]);
        }
    }
}

// ---- tensor-core attention of the target ----

__device__ __forceinline__ void mma_f16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo)))
        | (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16);
}

// x as an f16 high part and an f16 low part: hi + lo keeps about 22 bits of x.
__device__ __forceinline__ void split_h(float x, float& hi, float& lo) {
    hi = __half2float(__float2half_rn(x));
    lo = x - hi;
}

struct AttnMmaArgs {
    const GlmStep* st;
    const float* y;         // matmul output holding the Q rows
    const float* q_norm;    // [head_dim]
    const float* freq;      // [head_dim / 2] or null
    const __half* kv_k;     // fragment layout, see glm_kv_kernel
    const __half* kv_v;
    const uint8_t* kv_k8;   // 1-byte kv8 fragment layout (when non-null)
    const uint8_t* kv_v8;
    const uint8_t* kv_k4;   // NF4_64 or NVFP4 4-bit Global KV fragment layout (when non-null)
    const uint8_t* kv_v4;
    const __half* kv_ks;
    const __half* kv_vs;
    const uint8_t* kv_k_sf;
    const uint8_t* kv_v_sf;
    const uint32_t* page_table;
    uint32_t max_pages;
    uint32_t ring_tiles;
    float* part;            // [token group][KV head][slice][16 * head_dim + 32]
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t q_off;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;      // 64 or 128
    uint32_t window;        // 0 = every key, else keys at distance < window
    uint32_t causal;        // 1 = keys up to the query, 0 = keys up to the end of the pass
    uint32_t neox;
    uint32_t tpc;           // tokens per CTA
    uint32_t n_slice;
    uint32_t spc;           // slices per CTA
    float eps;
    float kq_scale;
    // Tree pass (tpc must be 1), see GlmTree and glm_kv_kernel.
    const GlmTree* tree;
    const __half* node_k;
    const __half* node_v;
};

constexpr uint32_t kAttnWarps = 8;
constexpr uint32_t kAttnQf = 8u * 32u * 4u;  // words of one Q fragment plane
constexpr size_t kAttnSmem = (2u * kAttnQf) * sizeof(uint32_t) + (16u * 128u + 2u * kAttnWarps * 16u) * sizeof(float);

// Extra shared memory of a tree pass: the three key tiles (48 keys, supporting GLM_TREE_DEPTH = 32
// 2-block DFlash-2 chaining across arbitrary pos0 & 15 alignment), K and V (`24 KiB`, total `41.0 KiB <= 48 KiB`).
__host__ __forceinline__ size_t attn_tree_smem(uint32_t head_dim) {
    return 6u * 16u * head_dim * sizeof(__half);
}

// Key slot of a V tile back to the key's index in the tile (inverse of frag16).
__device__ __forceinline__ uint32_t frag16_inv(uint32_t s) {
    return ((s >> 1) & 1u) * 8u + (s >> 2) * 2u + (s & 1u);
}

// Floats of one slice's partial result: the 16 x head_dim weighted value sums, then the 16 row
// maxima and the 16 row sums.
__device__ __host__ __forceinline__ uint32_t attn_part_stride(uint32_t head_dim) {
    return 16u * head_dim + 32u;
}

// Attention on tensor cores. A CTA owns one KV head, `tpc` tokens and one slice of their keys;
// the 16 rows of its MMAs are (token, query head of the KV head) pairs: the heads of one token
// for the target, 4 heads of 4 tokens for the drafter. Keys are read in tiles of 16. The tiles
// of the CTA's tokens are cut into n_slice * 8 contiguous runs, one per warp of every slice.
// A warp keeps a running softmax over its run (max m, sum l and the 16 x head_dim weighted
// value sum in registers), the eight runs of a slice are merged in warp order and written to
// `part`; glm_attn_merge_kernel then merges the slices in order. With one token per CTA the
// cut depends only on the token's position, so it gets the same bits in every pass shape.
//   S = Q K^T: Q is split in f16 hi + lo parts, K is f16, f32 accumulate.
//   O += P V: P is split in f16 hi + lo parts, V is f16, f32 accumulate.
// A CTA runs `spc` slices one after the other. With few CTAs (STAGE) the kernel is all memory
// latency, so a tile's V and the next tile's K are asked for before the tile's scores are
// computed; with many CTAs that costs registers and the second CTA of an SM instead.
//
// Tree pass: the token stands at pos0 + depth and its keys from pos0 on are its ancestors. The
// (at most two) tiles that hold those positions are built in shared memory: the committed keys
// of the first tile from the cache, the ancestors from the node buffers, each in the slot its
// position has. The tile loop reads these two tiles from shared memory and is otherwise
// unchanged, so the sums run in the order plain decoding at that position uses.
template <int HD, bool STAGE>
__global__ void __launch_bounds__(256, STAGE ? 1 : 2) glm_attn_mma_kernel(AttnMmaArgs a) {
    extern __shared__ __align__(16) uint32_t smu[];
    uint32_t* qf = smu;                                              // [hi, lo][step][lane][4]
    float* tot = reinterpret_cast<float*>(smu + 2u * kAttnQf);       // [16][128]
    float* mrow = tot + 16u * 128u;                                  // [warp][16]
    float* lrow = mrow + kAttnWarps * 16u;                           // [warp][16]
    __half* sk = reinterpret_cast<__half*>(lrow + kAttnWarps * 16u); // tree: [48 keys][HD]
    __half* sv = sk + 48u * HD;                                      // tree: [3 tiles][HD][16]
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    constexpr uint32_t hd = HD;
    constexpr uint32_t epl = HD / 32u;
    constexpr uint32_t n_step = HD / 16u;
    constexpr uint32_t n_oct = HD / 8u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t rows = group * a.tpc;
    const uint32_t t0 = tg * a.tpc;
    const uint32_t t_hi = min(t0 + a.tpc, a.n_tok) - 1u;
    const bool tree = a.tree != nullptr;
    const bool bmode = !tree && a.tpc == 1u && loopy_ld_act(&a.st->batch_mode) != 0u;
    const uint32_t slot = bmode ? loopy_ld_act(&a.st->tok_slot[t0]) : loopy_ld_act(&a.st->slot0);
    if (bmode && slot == kNone) {
        const uint32_t stride = attn_part_stride(hd);
        const uint32_t sl_lo = blockIdx.z * a.spc;
        const uint32_t sl_hi = min(sl_lo + a.spc, a.n_slice);
        for (uint32_t sl = sl_lo; sl < sl_hi; ++sl) {
            float* part_out = a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice + sl) * stride;
            for (uint32_t i = threadIdx.x; i < 16u * hd; i += 256u) {
                part_out[i] = 0.0f;
            }
            if (threadIdx.x < 16u) {
                part_out[16u * hd + threadIdx.x] = -INFINITY;
                part_out[16u * hd + 16u + threadIdx.x] = 0.0f;
            }
        }
        return;
    }
    const uint32_t pos0 = bmode ? loopy_ld_act(&a.st->tok_pos[t0]) : loopy_ld_act(&a.st->pos0);
    const uint32_t p_end = bmode ? loopy_ld_act(&a.st->tok_end_pos[t0]) : (pos0 + a.n_tok - 1u);
    const uint32_t dep = tree ? loopy_ld_act(&a.tree->depth[t0]) : 0u;
    // First tile read from shared memory.
    const uint32_t tile_sm = tree ? pos0 / 16u : 0xFFFFFFFFu;

    // Keys [first, last] of a row; a row without a token gets none.
    const auto range = [&](uint32_t r, uint32_t& first, uint32_t& last) {
        const uint32_t t = t0 + r / group;
        if (r >= rows || t >= a.n_tok) {
            first = 1u;
            last = 0u;
            return;
        }
        const uint32_t p = bmode ? pos0 : (tree ? pos0 + dep : pos0 + t);
        first = a.window != 0u && p + 1u > a.window ? p + 1u - a.window : 0u;
        last = a.causal != 0u ? p : p_end;
    };
    uint32_t fa, la, fb, lb;
    range(grp, fa, la);
    range(grp + 8u, fb, lb);

    // The CTA's tiles, from the first key of its first token to the last key of its last.
    const uint32_t p_lo = bmode ? pos0 : (tree ? pos0 + dep : pos0 + t0);
    const uint32_t kmin = a.window != 0u && p_lo + 1u > a.window ? p_lo + 1u - a.window : 0u;
    const uint32_t kmax = bmode ? (a.causal != 0u ? pos0 : p_end) : (tree ? p_lo : (a.causal != 0u ? pos0 + t_hi : p_end));
    const uint32_t t_first = kmin / 16u;
    const uint32_t n_tiles = kmax / 16u - t_first + 1u;
    const uint32_t n_runs = a.n_slice * kAttnWarps;
    typedef unsigned long long u64;
    const uint64_t k_oct = static_cast<uint64_t>(8u) * a.n_kv_heads * hd;
    // Query fragments. Rows without a token stay zero.
    for (uint32_t i = threadIdx.x; i < 2u * kAttnQf; i += 256u) {
        qf[i] = 0u;
    }
    if (tree) {
        // Committed keys of the first tile; every other slot is zero.
        const uint32_t n_old = pos0 & 15u;
        const uint32_t pt_sm = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, tile_sm);
        const __half zero = __float2half_rn(0.0f);
        for (uint32_t i = threadIdx.x; i < 48u * HD; i += 256u) {
            const uint32_t lk = i / HD;
            const uint32_t e = i - lk * HD;
            if (lk < n_old) {
                if (HD == 128 && a.kv_k4 != nullptr) {
                    const uint64_t krow_idx = static_cast<uint64_t>(pt_sm * 16u + lk) * a.n_kv_heads + c;
                    const uint8_t b8 = loopy_ld_act(a.kv_k4 + krow_idx * 64u + (e >> 1));
                    const uint32_t nib = (e & 1u) ? (b8 >> 4) : (b8 & 0xFu);
                    __half2 h01, h23;
                    if (a.kv_k_sf != nullptr) {
                        e2m1x4_to_h2_unit(nib, h01, h23);
                        const __half sc = __ushort_as_half(kv8_to_hbits(loopy_ld_act(a.kv_k_sf + krow_idx * 8u + (e >> 4))));
                        sk[i] = __hmul(__low2half(h01), sc);
                    } else {
                        nf4x4_to_h2_unit(nib, h01, h23);
                        const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (e >> 6));
                        sk[i] = __hmul(__low2half(h01), sc);
                    }
                } else {
                    const uint64_t idx = (static_cast<uint64_t>(pt_sm * 16u + lk) * a.n_kv_heads + c) * hd + e;
                    sk[i] = a.kv_k8 != nullptr
                        ? __ushort_as_half(kv8_to_hbits(loopy_ld_act(a.kv_k8 + idx)))
                        : loopy_ld_act(a.kv_k + idx);
                }
            } else {
                sk[i] = zero;
            }
        }
        for (uint32_t i = threadIdx.x; i < 48u * HD; i += 256u) {
            if (i < 16u * HD && frag16_inv(i & 15u) < n_old) {
                if (HD == 128 && a.kv_v4 != nullptr) {
                    const uint32_t e = i >> 4;
                    const uint32_t vs = i & 15u;
                    const uint8_t b8 = loopy_ld_act(
                        a.kv_v4 + ((static_cast<uint64_t>(pt_sm) * a.n_kv_heads + c) * 64u + (e >> 1)) * 16u + vs);
                    const uint32_t nib = (e & 1u) ? (b8 >> 4) : (b8 & 0xFu);
                    __half2 h01, h23;
                    if (a.kv_v_sf != nullptr) {
                        e2m1x4_to_h2_unit(nib, h01, h23);
                        const uint8_t sfu = loopy_ld_act(
                            a.kv_v_sf + ((static_cast<uint64_t>(pt_sm) * a.n_kv_heads + c) * 8u + (e >> 4)) * 16u + vs);
                        const __half sc = __ushort_as_half(kv8_to_hbits(sfu));
                        sv[i] = __hmul(__low2half(h01), sc);
                    } else {
                        nf4x4_to_h2_unit(nib, h01, h23);
                        const __half sc = loopy_ld_act(
                            a.kv_vs + ((static_cast<uint64_t>(pt_sm) * a.n_kv_heads + c) * 2u + (e >> 6)) * 16u + vs);
                        sv[i] = __hmul(__low2half(h01), sc);
                    }
                } else {
                    const uint64_t idx = (static_cast<uint64_t>(pt_sm) * a.n_kv_heads + c) * hd * 16u + i;
                    sv[i] = a.kv_v8 != nullptr
                        ? __ushort_as_half(kv8_to_hbits(loopy_ld_act(a.kv_v8 + idx)))
                        : loopy_ld_act(a.kv_v + idx);
                }
            } else {
                sv[i] = zero;
            }
        }
    }
    __syncthreads();
    if (tree) {
        // The token's ancestors and itself, each at the slot of its position.
        for (uint32_t i = threadIdx.x; i < (dep + 1u) * HD; i += 256u) {
            const uint32_t j = i / HD;
            const uint32_t e = i - j * HD;
            const uint32_t node = loopy_ld_act(&a.tree->anc[t0][j]);
            const uint64_t nrow = (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd;
            const uint32_t lk = (pos0 & 15u) + j;
            sk[lk * HD + e] = loopy_ld_act(a.node_k + nrow + e);
            sv[(lk / 16u) * 16u * HD + e * 16u + frag16(lk & 15u)] = loopy_ld_act(a.node_v + nrow + e);
        }
    }
    for (uint32_t r = warp; r < rows; r += kAttnWarps) {
        const uint32_t t = t0 + r / group;
        if (t >= a.n_tok) {
            continue;
        }
        float qv[4];
        head_load(a.y, a.y_seg_stride, a.y_seg,
                  static_cast<uint64_t>(t) * a.y_stride + a.q_off + (c * group + r % group) * hd + lane * epl, epl, qv);
        const uint32_t qpos = bmode ? pos0 : (tree ? pos0 + dep : pos0 + t);
        head_norm_rope(qv, epl, lane, hd, a.q_norm, a.eps, a.freq, qpos, a.neox);
        for (uint32_t jj = 0; jj < epl; jj += 2u) {
            const uint32_t e = lane * epl + jj;
            const uint32_t er = e & 15u;
            const uint32_t slot_q = (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u + (r >> 3) + 2u * (er >> 3);
            float h0, l0, h1, l1;
            split_h(qv[jj], h0, l0);
            split_h(qv[jj + 1u], h1, l1);
            qf[slot_q] = pack_h2(h0, h1);
            qf[kAttnQf + slot_q] = pack_h2(l0, l1);
        }
    }
    __syncthreads();

    // K of step `st`: keys grp (h = 0) and grp + 8 (h = 1) of the tile.
    const auto k_at = [&](uint32_t tile, uint32_t st, uint32_t h) -> u64 {
        if (tile >= tile_sm) {
            return *reinterpret_cast<const u64*>(sk + ((tile - tile_sm) * 16u + grp + h * 8u) * HD + tig * 4u + st * 16u);
        }
        if (tile * 16u + grp + h * 8u > kmax) {
            return 0ull;
        }
        const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, tile);
        if (HD == 128 && a.kv_k4 != nullptr) {
            const uint64_t pk = static_cast<uint64_t>(pt) * 16u + grp + h * 8u;
            const uint64_t krow_idx = pk * a.n_kv_heads + c;
            const uint32_t f_off = st * 16u + tig * 4u;
            const uint32_t c16 = loopy_ld_act(
                reinterpret_cast<const uint16_t*>(a.kv_k4 + krow_idx * 64u + (f_off >> 1)));
            if (a.kv_k_sf != nullptr) {
                const uint8_t sf = loopy_ld_act(a.kv_k_sf + krow_idx * 8u + st);
                return unpack_nvfp4x4_k(c16, sf);
            }
            const __half sc = loopy_ld_act(a.kv_ks + krow_idx * 2u + (st >> 2));
            return unpack_nf4x4_k(c16, sc);
        }
        const uint64_t off = (static_cast<uint64_t>(pt * 16u + grp) * a.n_kv_heads + c) * hd + tig * 4u + h * k_oct + st * 16u;
        if (a.kv_k8 != nullptr) {
            return unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_k8 + off)));
        }
        return loopy_ld_act(reinterpret_cast<const u64*>(a.kv_k + off));
    };
    const auto load_k = [&](uint32_t tile, u64 k[HD / 16][2]) {
        for (uint32_t st = 0; st < n_step; ++st) {
            k[st][0] = k_at(tile, st, 0u);
            k[st][1] = k_at(tile, st, 1u);
        }
    };
    const auto load_v = [&](uint32_t tile, uint32_t oc) -> u64 {
        if (tile >= tile_sm) {
            return *reinterpret_cast<const u64*>(sv + (tile - tile_sm) * 16u * HD + grp * 16u + tig * 4u + oc * 128u);
        }
        const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, tile);
        u64 v64 = 0ull;
        if (HD == 128 && a.kv_v4 != nullptr) {
            const uint32_t e = oc * 8u + grp;
            const uint64_t v_off =
                ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + (e >> 1)) * 16u + tig * 4u;
            const uint32_t w32 = loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v4 + v_off));
            if (a.kv_v_sf != nullptr) {
                const uint64_t sf_off =
                    ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 8u + (e >> 4)) * 16u + tig * 4u;
                const uint32_t sf4 = loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v_sf + sf_off));
                v64 = unpack_nvfp4x4_v(w32, (e & 1u) != 0u, sf4);
            } else {
                const uint64_t s_off =
                    ((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + (oc >> 3)) * 16u + tig * 4u;
                const u64 s4 = loopy_ld_act(reinterpret_cast<const u64*>(a.kv_vs + s_off));
                v64 = unpack_nf4x4_v(w32, (e & 1u) != 0u, s4);
            }
        } else {
            const uint64_t off = (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * hd * 16u + grp * 16u + tig * 4u + oc * 128u;
            v64 = a.kv_v8 != nullptr
                ? unpack_kv8x4(loopy_ld_act(reinterpret_cast<const uint32_t*>(a.kv_v8 + off)))
                : loopy_ld_act(reinterpret_cast<const u64*>(a.kv_v + off));
        }
        if (tile * 16u + 15u > kmax) {
            v64 = glm_mask_vtile_u64(v64, tig, kmax + 1u - tile * 16u);
        }
        return v64;
    };

    const uint32_t sl_end = min(a.n_slice, (blockIdx.z + 1u) * a.spc);
    for (uint32_t sl = blockIdx.z * a.spc; sl < sl_end; ++sl) {
    const uint32_t ri = sl * kAttnWarps + warp;
    const uint32_t run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri) * n_tiles / n_runs);
    const uint32_t run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri + 1u) * n_tiles / n_runs);
    float o[HD / 8][4];
    for (uint32_t i = 0; i < n_oct; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m0 = -INFINITY;  // running max of row grp
    float m1 = -INFINITY;  // running max of row grp + 8
    float l0 = 0.0f;       // this lane's part of the row sums
    float l1 = 0.0f;
    u64 kc[HD / 16][2];
    if (STAGE && run0 < run1) {
        load_k(run0, kc);
    }
    for (uint32_t tile = run0; tile < run1; ++tile) {
        u64 vv[HD / 8];
        u64 kn[HD / 16][2];
        if (STAGE) {
            for (uint32_t oc = 0; oc < n_oct; ++oc) {
                vv[oc] = load_v(tile, oc);
            }
            if (tile + 1u < run1) {
                load_k(tile + 1u, kn);
            }
        }
        // Scores of 16 rows against 16 keys: sc[octet][i], i < 2 is row grp, i >= 2 is row
        // grp + 8, even i is key 2 tig of the octet, odd i is key 2 tig + 1.
        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint32_t st = 0; st < n_step; ++st) {
            const uint4 ah = *reinterpret_cast<const uint4*>(qf + (st * 32u + lane) * 4u);
            const uint4 al = *reinterpret_cast<const uint4*>(qf + kAttnQf + (st * 32u + lane) * 4u);
            const u64 b0 = STAGE ? kc[st][0] : k_at(tile, st, 0u);
            const u64 b1 = STAGE ? kc[st][1] : k_at(tile, st, 1u);
            mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
            mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
            mma_f16(sc[0], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
            mma_f16(sc[1], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
        }
        float t0m = -INFINITY;
        float t1m = -INFINITY;
        for (uint32_t oc = 0; oc < 2u; ++oc) {
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t key = tile * 16u + oc * 8u + 2u * tig + (i & 1u);
                const bool in = i < 2u ? key >= fa && key <= la : key >= fb && key <= lb;
                const float v = in ? sc[oc][i] * a.kq_scale : -INFINITY;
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
        // A larger maximum rescales what the run has summed so far.
        if (n0 != m0 || n1 != m1) {
            const float f0 = n0 != m0 ? expf(m0 - n0) : 1.0f;
            const float f1 = n1 != m1 ? expf(m1 - n1) : 1.0f;
            for (uint32_t oc = 0; oc < n_oct; ++oc) {
                o[oc][0] *= f0; o[oc][1] *= f0; o[oc][2] *= f1; o[oc][3] *= f1;
            }
            l0 *= f0;
            l1 *= f1;
            m0 = n0;
            m1 = n1;
        }
        uint32_t ph[4];
        uint32_t pl[4];
        for (uint32_t oc = 0; oc < 2u; ++oc) {
            float pr[4];
            for (uint32_t i = 0; i < 4u; ++i) {
                const float mx = i < 2u ? m0 : m1;
                pr[i] = sc[oc][i] == -INFINITY ? 0.0f : expf(sc[oc][i] - mx);
            }
            l0 += pr[0];
            l0 += pr[1];
            l1 += pr[2];
            l1 += pr[3];
            float h[4];
            float lw[4];
            for (uint32_t i = 0; i < 4u; ++i) {
                split_h(pr[i], h[i], lw[i]);
            }
            ph[oc * 2u] = pack_h2(h[0], h[1]);
            ph[oc * 2u + 1u] = pack_h2(h[2], h[3]);
            pl[oc * 2u] = pack_h2(lw[0], lw[1]);
            pl[oc * 2u + 1u] = pack_h2(lw[2], lw[3]);
        }
        for (uint32_t oc = 0; oc < n_oct; ++oc) {
            const u64 b = STAGE ? vv[oc] : load_v(tile, oc);
            mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
            mma_f16(o[oc], pl[0], pl[1], pl[2], pl[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
        }
        if (STAGE) {
            for (uint32_t st = 0; st < n_step; ++st) {
                kc[st][0] = kn[st][0];
                kc[st][1] = kn[st][1];
            }
        }
    }

    // Row sums of the run: the four lanes of a row add up.
    l0 = l0 + __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 = l0 + __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 = l1 + __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 = l1 + __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    if (tig == 0u) {
        mrow[warp * 16u + grp] = m0;
        mrow[warp * 16u + grp + 8u] = m1;
        lrow[warp * 16u + grp] = l0;
        lrow[warp * 16u + grp + 8u] = l1;
    }
    __syncthreads();

    // Merge the runs in warp order: weights exp(m_w - m).
    float g0 = -INFINITY;
    float g1 = -INFINITY;
    for (uint32_t w = 0; w < kAttnWarps; ++w) {
        g0 = fmaxf(g0, mrow[w * 16u + grp]);
        g1 = fmaxf(g1, mrow[w * 16u + grp + 8u]);
    }
    const float f0 = m0 == g0 ? 1.0f : expf(m0 - g0);
    const float f1 = m1 == g1 ? 1.0f : expf(m1 - g1);
    for (uint32_t w = 0; w < kAttnWarps; ++w) {
        if (warp == w) {
            for (uint32_t oc = 0; oc < n_oct; ++oc) {
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint32_t at = (grp + (i >> 1) * 8u) * 128u + oc * 8u + 2u * tig + (i & 1u);
                    const float v = o[oc][i] * (i < 2u ? f0 : f1);
                    tot[at] = w == 0u ? v : tot[at] + v;
                }
            }
        }
        __syncthreads();
    }

    // The slice's partial result: a thread owns 8 consecutive dims of one row.
    float* part = a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice + sl) * attn_part_stride(hd);
    for (uint32_t i = threadIdx.x; i < 16u * n_oct; i += 256u) {
        const uint32_t row = i / n_oct;
        const uint32_t d0 = (i - row * n_oct) * 8u;
        st8(part + row * hd + d0, tot + row * 128u + d0);
    }
    if (threadIdx.x < 16u) {
        const uint32_t row = threadIdx.x;
        float gm = -INFINITY;
        for (uint32_t w = 0; w < kAttnWarps; ++w) {
            gm = fmaxf(gm, mrow[w * 16u + row]);
        }
        float lsum = 0.0f;
        for (uint32_t w = 0; w < kAttnWarps; ++w) {
            const float mw = mrow[w * 16u + row];
            lsum += lrow[w * 16u + row] * (mw == gm ? 1.0f : expf(mw - gm));
        }
        part[16u * hd + row] = gm;
        part[16u * hd + 16u + row] = lsum;
    }
    __syncthreads();
    }
}

struct TreeCommitArgs {
    const GlmStep* st;
    const GlmTree* tree;
    const __half* node_k;
    const __half* node_v;
    __half* kv_k;
    __half* kv_v;
    uint8_t* kv_k8;
    uint8_t* kv_v8;
    uint8_t* kv_k4;
    uint8_t* kv_v4;
    __half* kv_ks;
    __half* kv_vs;
    uint8_t* kv_k_sf;
    uint8_t* kv_v_sf;
    const uint32_t* page_table;
    uint32_t max_pages;
    uint32_t ring_tiles;
    uint32_t n_kv_heads;
    uint32_t head_dim;
};

// Cache rows of the accepted path of a tree pass: token keep[j] becomes position pos0 + j.
// One CTA per KV head.
__global__ void __launch_bounds__(256) glm_tree_commit_kernel(TreeCommitArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t slot = loopy_ld_act(&a.st->slot0);
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const uint32_t n_keep = loopy_ld_act(&a.tree->n_keep);
    if (a.kv_k_sf != nullptr) {
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t blk16 = lane >> 2;
        for (uint32_t j = warp; j < n_keep; j += 8u) {
            const uint32_t node = loopy_ld_act(&a.tree->keep[j]);
            const uint32_t pos = pos0 + j;
            const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, pos / 16u);
            const uint64_t pk = static_cast<uint64_t>(pt) * 16u + (pos & 15u);
            const uint32_t vslot = frag16(pos & 15u);
            const uint64_t nrow = (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd;
            float kf[4], vf[4];
            float km = 0.0f, vm = 0.0f;
            for (uint32_t u = 0; u < 4u; ++u) {
                kf[u] = __half2float(loopy_ld_act(a.node_k + nrow + lane * 4u + u));
                vf[u] = __half2float(loopy_ld_act(a.node_v + nrow + lane * 4u + u));
                km = fmaxf(km, fabsf(kf[u]));
                vm = fmaxf(vm, fabsf(vf[u]));
            }
            for (int o = 2; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, o));
                vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, o));
            }
            const uint8_t ks_u8 = glm_nvfp4_kv_ue4m3_up(km * (1.0f / 6.0f));
            const uint8_t vs_u8 = glm_nvfp4_kv_ue4m3_up(vm * (1.0f / 6.0f));
            const float ks_f = glm_nvfp4_kv_ue4m3_val(ks_u8);
            const float vs_f = glm_nvfp4_kv_ue4m3_val(vs_u8);
            const float inv_ks = ks_f > 0.0f ? (1.0f / ks_f) : 0.0f;
            const float inv_vs = vs_f > 0.0f ? (1.0f / vs_f) : 0.0f;
            const uint64_t krow_idx = pk * a.n_kv_heads + c;
            if ((lane & 3u) == 0u) {
                a.kv_k_sf[krow_idx * 8u + blk16] = ks_u8;
                a.kv_v_sf[((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 8u + blk16) * 16u + vslot] = vs_u8;
            }
            for (uint32_t pair = 0; pair < 2u; ++pair) {
                const uint32_t u0 = pair * 2u;
                a.kv_k4[krow_idx * 64u + lane * 2u + pair] =
                    glm_nvfp4_kv_e2m1x2(kf[u0] * inv_ks, kf[u0 + 1u] * inv_ks);
                a.kv_v4[((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + lane * 2u + pair) * 16u + vslot] =
                    glm_nvfp4_kv_e2m1x2(vf[u0] * inv_vs, vf[u0 + 1u] * inv_vs);
            }
        }
        return;
    }
    if (a.kv_k4 != nullptr) {
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t blk = lane >> 4;
        for (uint32_t j = warp; j < n_keep; j += 8u) {
            const uint32_t node = loopy_ld_act(&a.tree->keep[j]);
            const uint32_t pos = pos0 + j;
            const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, pos / 16u);
            const uint64_t pk = static_cast<uint64_t>(pt) * 16u + (pos & 15u);
            const uint32_t vslot = frag16(pos & 15u);
            const uint64_t nrow = (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd;
            float kf[4], vf[4];
            float km = 0.0f, vm = 0.0f;
            for (uint32_t u = 0; u < 4u; ++u) {
                kf[u] = __half2float(loopy_ld_act(a.node_k + nrow + lane * 4u + u));
                vf[u] = __half2float(loopy_ld_act(a.node_v + nrow + lane * 4u + u));
                km = fmaxf(km, fabsf(kf[u]));
                vm = fmaxf(vm, fabsf(vf[u]));
            }
            for (int o = 8; o > 0; o >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, o));
                vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, o));
            }
            const __half ks_h = f32_to_half_finite(km);
            const __half vs_h = f32_to_half_finite(vm);
            const float inv_ks = __half2float(ks_h) > 0.0f ? (1.0f / __half2float(ks_h)) : 0.0f;
            const float inv_vs = __half2float(vs_h) > 0.0f ? (1.0f / __half2float(vs_h)) : 0.0f;
            const uint64_t krow_idx = pk * a.n_kv_heads + c;
            if ((lane & 15u) == 0u) {
                a.kv_ks[krow_idx * 2u + blk] = ks_h;
                a.kv_vs[((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 2u + blk) * 16u + vslot] = vs_h;
            }
            for (uint32_t pair = 0; pair < 2u; ++pair) {
                const uint32_t u0 = pair * 2u;
                const uint32_t nk0 = f32_to_nf4(kf[u0], inv_ks);
                const uint32_t nk1 = f32_to_nf4(kf[u0 + 1u], inv_ks);
                a.kv_k4[krow_idx * 64u + lane * 2u + pair] = static_cast<uint8_t>(nk0 | (nk1 << 4));
                const uint32_t nv0 = f32_to_nf4(vf[u0], inv_vs);
                const uint32_t nv1 = f32_to_nf4(vf[u0 + 1u], inv_vs);
                a.kv_v4[((static_cast<uint64_t>(pt) * a.n_kv_heads + c) * 64u + lane * 2u + pair) * 16u + vslot] =
                    static_cast<uint8_t>(nv0 | (nv1 << 4));
            }
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < n_keep * hd; i += 256u) {
        const uint32_t j = i / hd;
        const uint32_t e = i - j * hd;
        const uint32_t node = loopy_ld_act(&a.tree->keep[j]);
        const uint32_t pos = pos0 + j;
        const uint32_t pt = glm_resolve_phys_tile(a.page_table, a.max_pages, a.ring_tiles, slot, pos / 16u);
        const uint64_t pk = static_cast<uint64_t>(pt) * 16u + (pos & 15u);
        const uint64_t nrow = (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd;
        const __half nk = loopy_ld_act(a.node_k + nrow + e);
        const __half nv = loopy_ld_act(a.node_v + nrow + e);
        const uint64_t kidx = (pk * a.n_kv_heads + c) * hd + e;
        const uint64_t vidx = (static_cast<uint64_t>(pt) * a.n_kv_heads + c) * hd * 16u + e * 16u + frag16(pos & 15u);
        if (a.kv_k8 != nullptr) {
            a.kv_k8[kidx] = f32_to_kv8(__half2float(nk));
            a.kv_v8[vidx] = f32_to_kv8(__half2float(nv));
        } else {
            a.kv_k[kidx] = nk;
            a.kv_v[vidx] = nv;
        }
    }
}

struct TreeRowsArgs {
    const GlmTree* tree;
    float* rows;           // [token][stride] FP32 taps (or null)
    uint16_t* rows_bf16;   // [token][stride] BF16 taps (or null)
    uint32_t stride;
};

// Moves the rows of the accepted path to the front: row keep[j] becomes row j. keep[j] >= j
// and the path is walked root first, so a row is read before anything overwrites it.
__global__ void __launch_bounds__(1024) glm_tree_rows_kernel(TreeRowsArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t n_keep = loopy_ld_act(&a.tree->n_keep);
    for (uint32_t j = 0; j < n_keep; ++j) {
        const uint32_t node = loopy_ld_act(&a.tree->keep[j]);
        if (node != j) {
            if (a.rows_bf16 != nullptr) {
                const uint16_t* src = a.rows_bf16 + static_cast<uint64_t>(node) * a.stride;
                uint16_t* dst = a.rows_bf16 + static_cast<uint64_t>(j) * a.stride;
                for (uint32_t i = threadIdx.x; i < a.stride; i += 1024u) {
                    dst[i] = loopy_ld_act(src + i);
                }
            } else {
                const float* src = a.rows + static_cast<uint64_t>(node) * a.stride;
                float* dst = a.rows + static_cast<uint64_t>(j) * a.stride;
                for (uint32_t i = threadIdx.x; i < a.stride; i += 1024u) {
                    dst[i] = loopy_ld_act(src + i);
                }
            }
        }
        __syncthreads();
    }
}

struct AttnMergeArgs {
    const float* part;      // see glm_attn_mma_kernel
    const float* y;         // matmul output holding the gate rows
    float* out;             // [n_tok][n_heads * head_dim]
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t gate_off;      // kNone = no output gate
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t tpc;
    uint32_t n_slice;
};

// Merges the slices of glm_attn_mma_kernel in order, normalizes and applies the output gate.
// One CTA per (KV head, token group); a thread owns 8 consecutive dims of one row.
__global__ void __launch_bounds__(256) glm_attn_merge_kernel(AttnMergeArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t hd = a.head_dim;
    const uint32_t n_oct = hd / 8u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t stride = attn_part_stride(hd);
    const float* part = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice * stride;
    for (uint32_t i = threadIdx.x; i < group * a.tpc * n_oct; i += 256u) {
        const uint32_t row = i / n_oct;
        const uint32_t d0 = (i - row * n_oct) * 8u;
        const uint32_t t = tg * a.tpc + row / group;
        if (t >= a.n_tok) {
            continue;
        }
        float gm = -INFINITY;
        for (uint32_t s = 0; s < a.n_slice; ++s) {
            gm = fmaxf(gm, loopy_ld_act(part + static_cast<uint64_t>(s) * stride + 16u * hd + row));
        }
        float lsum = 0.0f;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0; s < a.n_slice; ++s) {
            const float* ps = part + static_cast<uint64_t>(s) * stride;
            const float mw = loopy_ld_act(ps + 16u * hd + row);
            const float f = mw == gm ? 1.0f : expf(mw - gm);
            lsum += loopy_ld_act(ps + 16u * hd + 16u + row) * f;
            float x[8];
            ld8_act(ps + row * hd + d0, x);
            for (uint32_t j = 0; j < 8u; ++j) {
                v[j] += x[j] * f;
            }
        }
        const uint32_t h = c * group + row % group;
        const float inv_lsum = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        float r[8];
        if (a.gate_off != kNone) {
            float gate[8];
            ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h * hd + d0, gate);
            for (uint32_t j = 0; j < 8u; ++j) {
                r[j] = v[j] * inv_lsum * sigmoidf(gate[j]);
            }
        } else {
            for (uint32_t j = 0; j < 8u; ++j) {
                r[j] = v[j] * inv_lsum;
            }
        }
        st8(a.out + static_cast<uint64_t>(t) * a.n_heads * hd + h * hd + d0, r);
    }
}

// ---------------------------------------------------------------------------------------------
// Greedy head
// ---------------------------------------------------------------------------------------------

struct ArgmaxArgs {
    GlmStep* st;
    const float* y;             // [n_tok][y_stride] raw LM head rows
    const uint32_t* row_map;    // optional [n_rows] winning-row -> full vocab ID map (null = identity)
    const uint32_t* logit_masks;// [GLM_MAX_TOK][mask_stride] optional bitmasks
    uint32_t mask_stride;
    uint32_t n_rows;
    uint32_t y_stride;
    float logit_scale;
    float softcap;
};

__device__ __forceinline__ float apply_head_cap(float raw, float logit_scale, float softcap) {
    float v = logit_scale != 0.0f ? raw * logit_scale : raw;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    return v;
}

// Exact monotonic inverse of `apply_head_cap` for Deferred Softcap threshold pre-filtering
// (replaces millions of per-row `tanhf` evaluations with 1 scalar `atanhf` per binary-search step!).
__device__ __forceinline__ float invert_head_cap(float capped_val, float logit_scale, float softcap) {
    const float sc = logit_scale != 0.0f ? logit_scale : 1.0f;
    if (softcap > 0.0f) {
        const float lim = softcap * 0.999999f;
        if (capped_val <= -lim) return -INFINITY;
        if (capped_val >= lim) return INFINITY;
        const float u = capped_val / softcap;
        return (softcap / sc) * 0.5f * logf((1.0f + u) / (1.0f - u));
    }
    return capped_val / sc;
}

__device__ __forceinline__ float block_reduce_sum_1024(float val, float* sm32) {
    for (int o = 16; o > 0; o >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, o);
    }
    if ((threadIdx.x & 31u) == 0u) {
        sm32[threadIdx.x >> 5] = val;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        float w = sm32[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) {
            w += __shfl_xor_sync(0xFFFFFFFFu, w, o);
        }
        if (threadIdx.x == 0u) {
            sm32[0] = w;
        }
    }
    __syncthreads();
    const float out = sm32[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t block_reduce_count_1024(uint32_t val, uint32_t* sm32) {
    for (int o = 16; o > 0; o >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, o);
    }
    if ((threadIdx.x & 31u) == 0u) {
        sm32[threadIdx.x >> 5] = val;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        uint32_t w = sm32[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) {
            w += __shfl_xor_sync(0xFFFFFFFFu, w, o);
        }
        if (threadIdx.x == 0u) {
            sm32[0] = w;
        }
    }
    __syncthreads();
    const uint32_t out = sm32[0];
    __syncthreads();
    return out;
}

// One CTA per head token. Runs fast single-pass argmax when greedy (`has_sampling == 0` or
// `sample_on[t] == 0`), or exact CUDA-graph-fused temperature + top_k + min_p + top_p multinomial
// sampling directly in L2 without transferring 202K logits over PCIe.
__global__ void __launch_bounds__(1024) glm_argmax_kernel(ArgmaxArgs a) {
    __shared__ float rv[32];
    __shared__ uint32_t ri[32];
    __shared__ float wsum[32];
    __shared__ float s_max_raw;
    __shared__ uint32_t s_argmax;
    __shared__ uint32_t s_chosen;

    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const float* y = a.y + static_cast<uint64_t>(t) * a.y_stride;
    const int32_t mrow = (loopy_ld_act(&a.st->has_logit_mask) != 0u) ? loopy_ld_act(&a.st->mask_row[t]) : -1;
    const uint32_t* mptr = (mrow >= 0 && a.logit_masks != nullptr)
        ? (a.logit_masks + static_cast<uint64_t>(mrow) * a.mask_stride)
        : nullptr;
    const auto map_vocab_id = [&](uint32_t r) -> uint32_t {
        return a.row_map != nullptr ? loopy_ld_act(a.row_map + r) : r;
    };
    const auto tok_allowed = [&](uint32_t r) -> bool {
        if (mptr == nullptr) return true;
        const uint32_t vid = map_vocab_id(r);
        return ((__ldg(mptr + (vid >> 5)) >> (vid & 31u)) & 1u) != 0u;
    };
    float best = -INFINITY;
    uint32_t bi = kNone;
    for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
        if (!tok_allowed(r)) continue;
        const float v = loopy_ld_act(y + r);
        if (v > best || bi == kNone) {
            best = v;
            bi = r;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (oi != kNone && (bi == kNone || ov > best || (ov == best && oi < bi))) {
            best = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0) {
        rv[threadIdx.x >> 5] = best;
        ri[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (uint32_t w = 1; w < 32u; ++w) {
            if (ri[w] != kNone && (bi == kNone || rv[w] > best || (rv[w] == best && ri[w] < bi))) {
                best = rv[w];
                bi = ri[w];
            }
        }
        const uint32_t safe_bi = (bi == kNone) ? 0u : bi;
        s_max_raw = best;
        s_argmax = safe_bi;
        s_chosen = safe_bi;
    }
    __syncthreads();

    const float cap_best = apply_head_cap(s_max_raw, a.logit_scale, a.softcap);
    const bool do_sample = loopy_ld_act(&a.st->has_sampling) != 0u && loopy_ld_act(&a.st->sample_on[t]) != 0u;
    if (!do_sample || !isfinite(cap_best)) {
        if (threadIdx.x == 0) {
            a.st->out_tok[t] = map_vocab_id(s_argmax);
            a.st->out_val[t] = cap_best;
        }
        return;
    }

    const float temp = loopy_ld_act(&a.st->sample_temp[t]);
    const uint32_t top_k = loopy_ld_act(&a.st->sample_top_k[t]);
    if (temp <= 0.0f || top_k == 1u) {
        if (threadIdx.x == 0) {
            a.st->out_tok[t] = map_vocab_id(s_argmax);
            a.st->out_val[t] = cap_best;
        }
        return;
    }

    const float inv_temp = 1.0f / temp;
    const float max_l = cap_best * inv_temp;
    const float top_p = loopy_ld_act(&a.st->sample_top_p[t]);
    const float min_p = loopy_ld_act(&a.st->sample_min_p[t]);
    const bool defer_cap = (a.logit_scale >= 0.0f);
    float cut_l = max_l - 25.0f;

    // 1. Optional Top-K logit threshold via parallel 18-step binary search (Deferred Softcap: 1 scalar atanhf/step, 0 per-row tanhf!).
    if (top_k > 1u && top_k < a.n_rows) {
        float lo = max_l - 30.0f;
        float hi = max_l;
        for (int it = 0; it < 18; ++it) {
            const float mid = 0.5f * (lo + hi);
            const float raw_mid = defer_cap ? invert_head_cap(mid * temp, a.logit_scale, a.softcap) : 0.0f;
            uint32_t my_cnt = 0u;
            for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
                if (!tok_allowed(r)) continue;
                const float rv_y = loopy_ld_act(y + r);
                if (defer_cap) {
                    if (rv_y >= raw_mid) ++my_cnt;
                } else {
                    const float l = apply_head_cap(rv_y, a.logit_scale, a.softcap) * inv_temp;
                    if (l >= mid) ++my_cnt;
                }
            }
            const uint32_t tot_cnt = block_reduce_count_1024(my_cnt, ri);
            if (tot_cnt >= top_k) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (lo > cut_l) cut_l = lo;
    }

    // 2. Optional Min-P relative to top token probability: p(r) >= min_p * p_max <=> l >= max_l + log(min_p).
    if (min_p > 0.0f && min_p < 1.0f) {
        const float mp_cut = max_l + logf(min_p);
        if (mp_cut > cut_l) cut_l = mp_cut;
    }

    float raw_cut_guard = defer_cap
        ? (invert_head_cap(cut_l * temp, a.logit_scale, a.softcap) - 1e-4f)
        : -INFINITY;

    // 3. Optional Top-P nucleus threshold via parallel 16-step binary search (tanhf evaluated ONLY on surviving candidates >= raw_cut_guard!).
    if (top_p > 0.0f && top_p < 1.0f) {
        float my_base = 0.0f;
        for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
            if (!tok_allowed(r)) continue;
            const float rv_y = loopy_ld_act(y + r);
            if (rv_y < raw_cut_guard) continue;
            const float l = apply_head_cap(rv_y, a.logit_scale, a.softcap) * inv_temp;
            if (l >= cut_l) {
                my_base += expf(l - max_l);
            }
        }
        const float z_base = block_reduce_sum_1024(my_base, rv);
        const float target_mass = top_p * z_base;
        if (1.0f >= target_mass) {
            if (threadIdx.x == 0) {
                a.st->out_tok[t] = map_vocab_id(s_argmax);
                a.st->out_val[t] = cap_best;
            }
            return;
        }
        float lo = cut_l;
        float hi = max_l;
        for (int it = 0; it < 16; ++it) {
            const float mid = 0.5f * (lo + hi);
            const float raw_mid_guard = defer_cap
                ? (invert_head_cap(mid * temp, a.logit_scale, a.softcap) - 1e-4f)
                : -INFINITY;
            float my_mass = 0.0f;
            for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
                if (!tok_allowed(r)) continue;
                const float rv_y = loopy_ld_act(y + r);
                if (rv_y < raw_mid_guard) continue;
                const float l = apply_head_cap(rv_y, a.logit_scale, a.softcap) * inv_temp;
                if (l >= mid) {
                    my_mass += expf(l - max_l);
                }
            }
            const float tot_mass = block_reduce_sum_1024(my_mass, rv);
            if (tot_mass >= target_mass) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (lo > cut_l) {
            cut_l = lo;
            raw_cut_guard = defer_cap
                ? (invert_head_cap(cut_l * temp, a.logit_scale, a.softcap) - 1e-4f)
                : -INFINITY;
        }
    }

    // 4. Exact block-wide CDF prefix sum and multinomial draw.
    float my_sum = 0.0f;
    for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
        if (!tok_allowed(r)) continue;
        const float rv_y = loopy_ld_act(y + r);
        if (rv_y < raw_cut_guard) continue;
        const float l = apply_head_cap(rv_y, a.logit_scale, a.softcap) * inv_temp;
        if (l >= cut_l) {
            my_sum += expf(l - max_l);
        }
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    float p = my_sum;
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const float n = __shfl_up_sync(0xFFFFFFFFu, p, d);
        if (lane >= d) p += n;
    }
    if (lane == 31u) {
        wsum[warp] = p;
    }
    __syncthreads();
    if (warp == 0u) {
        float wp = wsum[lane];
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            const float n = __shfl_up_sync(0xFFFFFFFFu, wp, d);
            if (lane >= d) wp += n;
        }
        wsum[lane] = wp;
    }
    __syncthreads();

    const float warp_excl = (warp == 0u) ? 0.0f : wsum[warp - 1u];
    const float excl = warp_excl + (p - my_sum);
    const float total = wsum[31];
    if (total > 0.0f) {
        float u = loopy_ld_act(&a.st->sample_u[t]);
        u = fminf(fmaxf(u, 0.0f), 0.99999994f);
        const float target = u * total;
        if (my_sum > 0.0f && excl <= target && target < excl + my_sum) {
            float acc = 0.0f;
            uint32_t chosen = s_argmax;
            for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
                if (!tok_allowed(r)) continue;
                const float rv_y = loopy_ld_act(y + r);
                if (rv_y < raw_cut_guard) continue;
                const float l = apply_head_cap(rv_y, a.logit_scale, a.softcap) * inv_temp;
                if (l >= cut_l) {
                    acc += expf(l - max_l);
                    chosen = r;
                    if (excl + acc > target) {
                        break;
                    }
                }
            }
            s_chosen = chosen;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        a.st->out_tok[t] = map_vocab_id(s_chosen);
        a.st->out_val[t] = cap_best;
    }
}

struct GatherRowsArgs {
    const float* src;
    const uint32_t* row_idx;
    float* dst;
    uint32_t d;
};

__global__ void __launch_bounds__(256) glm_gather_rows_f32_kernel(GatherRowsArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t req = blockIdx.x;
    const uint32_t src_row = loopy_ld_act(a.row_idx + req);
    const float* s = a.src + static_cast<uint64_t>(src_row) * a.d;
    float* dst = a.dst + static_cast<uint64_t>(req) * a.d;
    for (uint32_t i = threadIdx.x; i < a.d; i += 256u) {
        dst[i] = loopy_ld_act(s + i);
    }
}

struct GatherLastHiddenArgs {
    const GlmStep* st;
    const float* src;
    float* dst;
    uint32_t d;
};

__global__ void __launch_bounds__(256) glm_gather_last_hidden_kernel(GatherLastHiddenArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t nt = loopy_ld_act(&a.st->n_tok);
    if (nt == 0u) {
        return;
    }
    const float* s = a.src + static_cast<uint64_t>(nt - 1u) * a.d;
    for (uint32_t i = threadIdx.x; i < a.d; i += 256u) {
        a.dst[i] = loopy_ld_act(s + i);
    }
}

// ---- Per-Token Heterogeneous Multi-LoRA BF16 Side-Branch Kernels (CUDA-Graph Compatible) ----

struct GlmLoraDevProj {
    const uint16_t* a_bf16;
    const uint16_t* b_bf16;
    uint32_t rank;
    float alpha_over_r;
};

struct LoraDownArgs {
    const GlmStep* st;
    const GlmLoraDevProj* table;
    const float* x;
    float* tmp;
    uint32_t layer_stride;
    uint32_t layer_slot;
    uint32_t proj_slot;
    uint32_t in_cols;
    uint32_t use_head_ids;
};

struct LoraUpAddArgs {
    const GlmStep* st;
    const GlmLoraDevProj* table;
    const float* tmp;
    float* y;
    uint32_t layer_stride;
    uint32_t layer_slot;
    uint32_t proj_slot;
    uint32_t out_rows;
    uint32_t out_off;
    uint32_t out_stride;
    uint32_t use_head_ids;
};

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void __launch_bounds__(256) glm_lora_down_bf16_kernel(LoraDownArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const uint32_t lid = a.use_head_ids != 0u
        ? static_cast<uint32_t>(loopy_ld_act(&a.st->head_lora_id[t]))
        : static_cast<uint32_t>(loopy_ld_act(&a.st->tok_lora_id[t]));
    if (lid == 0u || lid > GLM_MAX_LORAS) {
        return;
    }
    const float lsc = a.use_head_ids != 0u
        ? loopy_ld_act(&a.st->head_lora_scale[t])
        : loopy_ld_act(&a.st->tok_lora_scale[t]);
    if (lsc == 0.0f) {
        return;
    }
    const GlmLoraDevProj p = a.table[(lid * a.layer_stride + a.layer_slot) * GLM_LORA_PROJ_COUNT + a.proj_slot];
    if (p.a_bf16 == nullptr || r >= p.rank) {
        return;
    }
    const float* x_row = a.x + static_cast<uint64_t>(t) * a.in_cols;
    const uint16_t* w_row = p.a_bf16 + static_cast<uint64_t>(r) * a.in_cols;
    float sum = 0.0f;
    const uint32_t n4 = a.in_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
    for (uint32_t i = lane; i < n4; i += 32u) {
        const float4 xv = loopy_ld_act(x4 + i);
        const uint2 wv = __ldg(w4 + i);
        sum = fmaf(xv.x, bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), sum);
        sum = fmaf(xv.y, bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16)), sum);
        sum = fmaf(xv.z, bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), sum);
        sum = fmaf(xv.w, bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16)), sum);
    }
    for (uint32_t c = (n4 << 2) + lane; c < a.in_cols; c += 32u) {
        sum = fmaf(loopy_ld_act(x_row + c), bf16_bits_to_f32(__ldg(w_row + c)), sum);
    }
    sum = glm_warp_sum(sum);
    if (lane == 0u) {
        a.tmp[static_cast<uint64_t>(t) * GLM_MAX_LORA_RANK + r] = sum * (p.alpha_over_r * lsc);
    }
}

__global__ void __launch_bounds__(256) glm_lora_up_add_bf16_kernel(LoraUpAddArgs a) {
    __shared__ GlmLoraDevProj s_proj;
    __shared__ float s_tmp[GLM_MAX_LORA_RANK];
    __shared__ uint32_t s_active;

    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.y;
    if (threadIdx.x == 0u) {
        const uint32_t lid = a.use_head_ids != 0u
            ? static_cast<uint32_t>(loopy_ld_act(&a.st->head_lora_id[t]))
            : static_cast<uint32_t>(loopy_ld_act(&a.st->tok_lora_id[t]));
        const float lsc = a.use_head_ids != 0u
            ? loopy_ld_act(&a.st->head_lora_scale[t])
            : loopy_ld_act(&a.st->tok_lora_scale[t]);
        if (lid > 0u && lid <= GLM_MAX_LORAS && lsc != 0.0f) {
            s_proj = a.table[(lid * a.layer_stride + a.layer_slot) * GLM_LORA_PROJ_COUNT + a.proj_slot];
            s_active = (s_proj.b_bf16 != nullptr && s_proj.rank > 0u) ? 1u : 0u;
        } else {
            s_active = 0u;
        }
    }
    __syncthreads();
    if (s_active == 0u) {
        return;
    }
    const uint32_t rank = s_proj.rank <= GLM_MAX_LORA_RANK ? s_proj.rank : GLM_MAX_LORA_RANK;
    if (threadIdx.x < rank) {
        s_tmp[threadIdx.x] = loopy_ld_act(a.tmp + static_cast<uint64_t>(t) * GLM_MAX_LORA_RANK + threadIdx.x);
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= a.out_rows) {
        return;
    }
    const uint16_t* b_row = s_proj.b_bf16 + static_cast<uint64_t>(row) * rank;
    float acc = 0.0f;
    uint32_t r = 0u;
    if ((reinterpret_cast<uintptr_t>(b_row) & 7u) == 0u) {
        const uint2* b4 = reinterpret_cast<const uint2*>(b_row);
        const uint32_t r4 = rank >> 2;
        for (uint32_t i = 0u; i < r4; ++i) {
            const uint2 bv = __ldg(b4 + i);
            acc = fmaf(s_tmp[i * 4u + 0u], bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)), acc);
            acc = fmaf(s_tmp[i * 4u + 1u], bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16)), acc);
            acc = fmaf(s_tmp[i * 4u + 2u], bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)), acc);
            acc = fmaf(s_tmp[i * 4u + 3u], bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16)), acc);
        }
        r = r4 << 2;
    }
    for (; r < rank; ++r) {
        acc = fmaf(s_tmp[r], bf16_bits_to_f32(__ldg(b_row + r)), acc);
    }
    float* dst = a.y + static_cast<uint64_t>(t) * a.out_stride + a.out_off + row;
    *dst = loopy_ld_act(dst) + acc;
}

struct DecideProbsArgs {
    const float* y;
    const GlmDecideSpec* specs;
    GlmDecideResult* out;
    uint32_t n_rows;
    uint32_t y_stride;
    float logit_scale;
    float softcap;
};

// One CTA (1024 threads) per request row in `y` (`[n_req][y_stride]`).
// Computes exact full-vocabulary LogSumExp, exact 202K-vocab Shannon entropy `H = ln(Z) + W/Z`,
// disjoint single-token codebook probability sums `raw_probs[k]`, normalized `norm_probs[k]`,
// and codebook entropy `label_entropy` directly in GPU L2 cache without transferring 202K logits.
__global__ void __launch_bounds__(1024) glm_decide_probs_kernel(DecideProbsArgs a) {
    __shared__ float rv[32];
    __shared__ uint32_t ri[32];
    __shared__ float s_max_raw;
    __shared__ uint32_t s_argmax;
    __shared__ float s_raw_probs[GLM_MAX_DECIDE_LABELS];

    LOOPY_PDL_ENTRY();
    const uint32_t req = blockIdx.x;
    const float* y = a.y + static_cast<uint64_t>(req) * a.y_stride;
    const GlmDecideSpec sp = a.specs[req];
    const float inv_temp = (sp.temperature > 1e-4f) ? (1.0f / sp.temperature) : 1.0f;

    float best = -INFINITY;
    uint32_t bi = kNone;
    for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
        const float v = loopy_ld_act(y + r);
        if (v > best || bi == kNone) {
            best = v;
            bi = r;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (oi != kNone && (bi == kNone || ov > best || (ov == best && oi < bi))) {
            best = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        rv[threadIdx.x >> 5] = best;
        ri[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (uint32_t w = 1; w < 32u; ++w) {
            if (ri[w] != kNone && (bi == kNone || rv[w] > best || (rv[w] == best && ri[w] < bi))) {
                best = rv[w];
                bi = ri[w];
            }
        }
        s_max_raw = best;
        s_argmax = bi == kNone ? 0u : bi;
    }
    __syncthreads();

    const float max_l = apply_head_cap(s_max_raw, a.logit_scale, a.softcap) * inv_temp;
    float my_z = 0.0f;
    float my_w = 0.0f;
    if (isfinite(max_l)) {
        for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
            const float l = apply_head_cap(loopy_ld_act(y + r), a.logit_scale, a.softcap) * inv_temp;
            const float diff = l - max_l;
            const float e = expf(diff);
            my_z += e;
            if (e > 0.0f) {
                my_w += e * (-diff);
            }
        }
    }
    const float z = fmaxf(block_reduce_sum_1024(my_z, rv), 1e-20f);
    const float w = block_reduce_sum_1024(my_w, rv);
    const float inv_z = 1.0f / z;

    const uint32_t n_lab = sp.n_labels > GLM_MAX_DECIDE_LABELS ? GLM_MAX_DECIDE_LABELS : sp.n_labels;
    if (threadIdx.x < GLM_MAX_DECIDE_LABELS) {
        float rp = 0.0f;
        if (threadIdx.x < n_lab && isfinite(max_l)) {
            const uint32_t cnt = sp.cand_counts[threadIdx.x] > GLM_MAX_LABEL_VARS
                ? GLM_MAX_LABEL_VARS
                : sp.cand_counts[threadIdx.x];
            const uint32_t base = threadIdx.x * GLM_MAX_LABEL_VARS;
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t tid = sp.cand_ids[base + j];
                if (tid < a.n_rows) {
                    const float l = apply_head_cap(loopy_ld_act(y + tid), a.logit_scale, a.softcap) * inv_temp;
                    rp += expf(l - max_l) * inv_z;
                }
            }
        }
        s_raw_probs[threadIdx.x] = rp;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        GlmDecideResult res = {};
        float mass = 0.0f;
        for (uint32_t k = 0; k < n_lab; ++k) {
            res.raw_probs[k] = s_raw_probs[k];
            mass += s_raw_probs[k];
        }
        const float inv_mass = mass > 1e-20f ? (1.0f / mass) : 0.0f;
        const float uni = n_lab > 0u ? (1.0f / static_cast<float>(n_lab)) : 0.0f;
        uint32_t best_k = 0u;
        float best_p = -1.0f;
        float h_lab = 0.0f;
        for (uint32_t k = 0; k < n_lab; ++k) {
            const float np = inv_mass > 0.0f ? (res.raw_probs[k] * inv_mass) : uni;
            res.norm_probs[k] = np;
            if (np > best_p) {
                best_p = np;
                best_k = k;
            }
            if (np > 1e-20f) {
                h_lab -= np * logf(np);
            }
        }
        res.best_label = best_k;
        res.top_vocab_token = s_argmax;
        res.top_vocab_prob = inv_z;
        res.label_mass = mass;
        res.vocab_entropy = fmaxf(0.0f, logf(z) + w * inv_z);
        res.label_entropy = fmaxf(0.0f, h_lab);
        a.out[req] = res;
    }
}

// ---------------------------------------------------------------------------------------------
// Drafter kernels
// ---------------------------------------------------------------------------------------------

struct GemvArgs {
    const uint16_t* w; // bf16 [n_rows][k]
    const float* x;    // [n_tok][k]
    float* out;        // [n_tok][n_rows]
    uint32_t n_rows;
    uint32_t k;
    uint32_t n_tok;    // at most GLM_MAX_BLOCK
};

constexpr uint32_t kGemvWarps = 16;
constexpr uint32_t kGemvBatch = 6;

// out[t][r] = sum over k of w[r][k] x[t][k] on tensor cores: one CTA per 16 rows, every token
// at once, so the inputs are read once per 16 rows. The bf16 weights are the f16 A operand, an
// input is split in f16 hi + lo parts (about 22 bits). Each warp sums a contiguous run of
// 16-column steps and the partial sums are added in warp order. The kernel is all memory
// latency, so a warp asks for the operands of several steps at once. k is a multiple of 16.
__global__ void __launch_bounds__(kGemvWarps * 32) glm_gemv_bf16_kernel(GemvArgs a) {
    __shared__ float part[kGemvWarps][16][GLM_MAX_BLOCK];
    GLM_PDL_GEMM_WAIT();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0 = blockIdx.x * 16u;
    const uint32_t n_step = a.k / 16u;
    const uint32_t s0 = static_cast<uint32_t>(static_cast<uint64_t>(warp) * n_step / kGemvWarps);
    const uint32_t s1 = static_cast<uint32_t>(static_cast<uint64_t>(warp + 1u) * n_step / kGemvWarps);
    const bool row_a = r0 + grp < a.n_rows;
    const bool row_b = r0 + grp + 8u < a.n_rows;
    const uint16_t* wa = a.w + static_cast<uint64_t>(r0 + grp) * a.k + tig * 2u;
    const uint16_t* wb = wa + static_cast<uint64_t>(8u) * a.k;
    const float* xa = a.x + static_cast<uint64_t>(grp) * a.k + tig * 2u;
    const float* xb = xa + static_cast<uint64_t>(8u) * a.k;
    const bool tok_a = grp < a.n_tok;
    const bool tok_b = grp + 8u < a.n_tok;
    // c[octet][i]: i < 2 is row grp, i >= 2 is row grp + 8; even i is token 2 tig of the
    // octet, odd i is token 2 tig + 1.
    float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const auto h2 = [](uint32_t v) {
        return pack_h2(bf16_to_f32(static_cast<uint16_t>(v)), bf16_to_f32(static_cast<uint16_t>(v >> 16)));
    };
    for (uint32_t sb = s0; sb < s1; sb += kGemvBatch) {
        uint32_t w[kGemvBatch][4];
        float2 x[kGemvBatch][2][2];
        for (uint32_t j = 0; j < kGemvBatch; ++j) {
            const uint32_t k = (sb + j) * 16u;
            const bool on = sb + j < s1;
            w[j][0] = on && row_a ? __ldg(reinterpret_cast<const uint32_t*>(wa + k)) : 0u;
            w[j][2] = on && row_a ? __ldg(reinterpret_cast<const uint32_t*>(wa + k + 8u)) : 0u;
            w[j][1] = on && row_b ? __ldg(reinterpret_cast<const uint32_t*>(wb + k)) : 0u;
            w[j][3] = on && row_b ? __ldg(reinterpret_cast<const uint32_t*>(wb + k + 8u)) : 0u;
            const float2 z = make_float2(0.0f, 0.0f);
            x[j][0][0] = on && tok_a ? loopy_ld_act(reinterpret_cast<const float2*>(xa + k)) : z;
            x[j][0][1] = on && tok_a ? loopy_ld_act(reinterpret_cast<const float2*>(xa + k + 8u)) : z;
            x[j][1][0] = on && tok_b ? loopy_ld_act(reinterpret_cast<const float2*>(xb + k)) : z;
            x[j][1][1] = on && tok_b ? loopy_ld_act(reinterpret_cast<const float2*>(xb + k + 8u)) : z;
        }
        for (uint32_t j = 0; j < kGemvBatch; ++j) {
            const uint32_t a0 = h2(w[j][0]);
            const uint32_t a1 = h2(w[j][1]);
            const uint32_t a2 = h2(w[j][2]);
            const uint32_t a3 = h2(w[j][3]);
            for (uint32_t oc = 0; oc < 2u; ++oc) {
                float h[4];
                float l[4];
                split_h(x[j][oc][0].x, h[0], l[0]);
                split_h(x[j][oc][0].y, h[1], l[1]);
                split_h(x[j][oc][1].x, h[2], l[2]);
                split_h(x[j][oc][1].y, h[3], l[3]);
                mma_f16(c[oc], a0, a1, a2, a3, pack_h2(h[0], h[1]), pack_h2(h[2], h[3]));
                mma_f16(c[oc], a0, a1, a2, a3, pack_h2(l[0], l[1]), pack_h2(l[2], l[3]));
            }
        }
    }
    GLM_PDL_GEMM_EPILOGUE();
    for (uint32_t oc = 0; oc < 2u; ++oc) {
        for (uint32_t i = 0; i < 4u; ++i) {
            part[warp][grp + (i >> 1) * 8u][oc * 8u + 2u * tig + (i & 1u)] = c[oc][i];
        }
    }
    __syncthreads();
    const uint32_t row = threadIdx.x >> 4;
    const uint32_t tok = threadIdx.x & 15u;
    if (threadIdx.x < 256u && r0 + row < a.n_rows && tok < a.n_tok) {
        float sum = part[0][row][tok];
        for (uint32_t ww = 1; ww < kGemvWarps; ++ww) {
            sum += part[ww][row][tok];
        }
        a.out[static_cast<uint64_t>(tok) * a.n_rows + r0 + row] = sum;
    }
}

// Block-wide top `n_out` of `val[0 .. n)` in shared memory, ties to the lower `key`. Winners are
// written to out_slot / out_val and removed from `val`. Every thread of a 1024-thread CTA calls
// it. `rv`, `ri` and `rs` are 32 entries of shared memory each.
__device__ __forceinline__ void block_top(
    float* val, const uint32_t* key, uint32_t n, uint32_t n_out, uint32_t* out_slot, float* out_val,
    float* rv, uint32_t* ri, uint32_t* rs
) {
    for (uint32_t round = 0; round < n_out; ++round) {
        float best = -INFINITY;
        uint32_t bk = kNone;
        uint32_t bs = kNone;
        for (uint32_t s = threadIdx.x; s < n; s += 1024u) {
            const float v = val[s];
            const uint32_t kk = key[s];
            if (bs == kNone || v > best || (v == best && kk < bk)) {
                best = v;
                bk = kk;
                bs = s;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
            const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
            if (os != kNone && (bs == kNone || ov > best || (ov == best && ok < bk))) {
                best = ov;
                bk = ok;
                bs = os;
            }
        }
        if ((threadIdx.x & 31u) == 0) {
            rv[threadIdx.x >> 5] = best;
            ri[threadIdx.x >> 5] = bk;
            rs[threadIdx.x >> 5] = bs;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (uint32_t w = 1; w < 32u; ++w) {
                if (rs[w] != kNone && (bs == kNone || rv[w] > best || (rv[w] == best && ri[w] < bk))) {
                    best = rv[w];
                    bk = ri[w];
                    bs = rs[w];
                }
            }
            out_slot[round] = bs;
            out_val[round] = best;
            if (bs != kNone) {
                val[bs] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

struct TopkArgs {
    const float* y;          // [n_tok][y_stride] block logits before scale and cap
    const uint32_t* row_map; // optional [n_rows] shortlist -> full vocab ID map (null = identity)
    uint32_t* cand;          // [n_tok][GLM_MAX_TOPK]
    float* unary;            // [n_tok][GLM_MAX_TOPK]
    uint32_t n_rows;
    uint32_t y_stride;
    uint32_t top_k;
    float logit_scale;       // 0 = none
    float softcap;           // 0 = none
};

// Top-k rows of one token, ordered by value and then by lower row. Thread i takes the best of
// rows i, i + 1024, ... as its bucket. The top-k rows all lie in the top_k buckets with the best
// leaders, so only those are ranked.
__global__ void __launch_bounds__(1024) glm_topk_kernel(TopkArgs a) {
    extern __shared__ __align__(16) uint32_t smu[];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t bucket = (a.n_rows + 1023u) / 1024u;
    const uint32_t n_cand = a.top_k * bucket;
    float* rv = reinterpret_cast<float*>(smu);
    uint32_t* ri = smu + 32;
    uint32_t* rs = smu + 64;
    uint32_t* sel = smu + 96;
    float* sel_v = reinterpret_cast<float*>(smu + 96 + GLM_MAX_TOPK);
    float* bmax = reinterpret_cast<float*>(smu + 96 + 2 * GLM_MAX_TOPK);
    uint32_t* bkey = smu + 96 + 2 * GLM_MAX_TOPK + 1024;
    float* cval = reinterpret_cast<float*>(bkey + 1024);
    uint32_t* ckey = reinterpret_cast<uint32_t*>(cval) + n_cand;
    const float* y = a.y + static_cast<uint64_t>(t) * a.y_stride;

    float best = -INFINITY;
    uint32_t brow = kNone;
    for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
        const float v = loopy_ld_act(y + r);
        if (brow == kNone || v > best) {
            best = v;
            brow = r;
        }
    }
    bmax[threadIdx.x] = best;
    bkey[threadIdx.x] = brow;
    __syncthreads();
    block_top(bmax, bkey, 1024u, a.top_k, sel, sel_v, rv, ri, rs);

    for (uint32_t s = threadIdx.x; s < n_cand; s += 1024u) {
        const uint32_t b = sel[s / bucket];
        const uint32_t row = b + (s % bucket) * 1024u;
        const bool ok = b != kNone && row < a.n_rows;
        cval[s] = ok ? loopy_ld_act(y + row) : -INFINITY;
        ckey[s] = ok ? row : kNone;
    }
    __syncthreads();
    block_top(cval, ckey, n_cand, a.top_k, sel, sel_v, rv, ri, rs);
    if (threadIdx.x < a.top_k) {
        float v = sel_v[threadIdx.x];
        if (a.logit_scale != 0.0f) {
            v *= a.logit_scale;
        }
        if (a.softcap > 0.0f) {
            v = a.softcap * tanhf(v / a.softcap);
        }
        const uint32_t raw_row = ckey[sel[threadIdx.x]];
        a.cand[t * GLM_MAX_TOPK + threadIdx.x] = a.row_map != nullptr ? loopy_ld_act(a.row_map + raw_row) : raw_row;
        a.unary[t * GLM_MAX_TOPK + threadIdx.x] = v;
    }
}

struct ShortlistRepackArgs {
    const uint8_t* src_tiles;
    uint8_t* dst_tiles;
    const uint32_t* row_map;
    uint32_t n_groups;
    uint32_t wmode;
};

__global__ void __launch_bounds__(256) glm_repack_head_shortlist_kernel(ShortlistRepackArgs a) {
    const uint32_t dst_rt = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t dst_rr = threadIdx.x >> 4;
    const uint32_t sub = threadIdx.x & 15u;
    const uint32_t full_row = __ldg(a.row_map + dst_rt * 16u + dst_rr);
    const uint32_t src_rt = full_row >> 4;
    const uint32_t src_rr = full_row & 15u;
    const uint32_t src_grp = src_rr & 7u;
    const uint32_t src_half = src_rr >> 3;
    const uint32_t dst_grp = dst_rr & 7u;
    const uint32_t dst_half = dst_rr >> 3;

    if (a.wmode == GLM_WMODE_NVFP4) {
        const uint8_t* st = a.src_tiles + (static_cast<uint64_t>(src_rt) * a.n_groups + g) * GLM_NVFP4_TILE_BYTES;
        uint8_t* dt = a.dst_tiles + (static_cast<uint64_t>(dst_rt) * a.n_groups + g) * GLM_NVFP4_TILE_BYTES;
        const uint32_t tig = sub >> 2;
        const uint32_t m = sub & 3u;
        const uint32_t s_base = ((src_grp * 4u + tig) * 4u + m) * 4u + src_half;
        const uint32_t d_base = ((dst_grp * 4u + tig) * 4u + m) * 4u + dst_half;
        const uint32_t* sw32 = reinterpret_cast<const uint32_t*>(st);
        uint32_t* dw32 = reinterpret_cast<uint32_t*>(dt);
        dw32[d_base] = __ldg(sw32 + s_base);
        dw32[d_base + 2u] = __ldg(sw32 + s_base + 2u);
        if (sub < 4u) {
            const uint32_t s_sf = 512u + (src_grp * 2u + src_half) * 4u + sub;
            const uint32_t d_sf = 512u + (dst_grp * 2u + dst_half) * 4u + sub;
            dw32[d_sf] = __ldg(sw32 + s_sf);
        }
        if (sub == 0u) {
            dw32[576u + dst_grp * 2u + dst_half] = __ldg(sw32 + 576u + src_grp * 2u + src_half);
        }
    } else {
        const uint8_t* st = a.src_tiles + (static_cast<uint64_t>(src_rt) * a.n_groups + g) * GLM_TILE_BYTES;
        uint8_t* dt = a.dst_tiles + (static_cast<uint64_t>(dst_rt) * a.n_groups + g) * GLM_TILE_BYTES;
        const uint16_t* sw16 = reinterpret_cast<const uint16_t*>(st);
        uint16_t* dw16 = reinterpret_cast<uint16_t*>(dt);
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t u = sub * 4u + j;
            const uint32_t step = u >> 3;
            const uint32_t h = (u >> 2) & 1u;
            const uint32_t tig = u & 3u;
            const uint32_t s_idx = ((src_grp * 4u + tig) * 64u + step * 8u + (2u * h + src_half) * 2u) >> 1;
            const uint32_t d_idx = ((dst_grp * 4u + tig) * 64u + step * 8u + (2u * h + dst_half) * 2u) >> 1;
            dw16[d_idx] = __ldg(sw16 + s_idx);
        }
        if (sub == 0u) {
            const uint2 sc_pair = __ldg(reinterpret_cast<const uint2*>(st + 2048u + src_grp * 16u + src_half * 8u));
            *reinterpret_cast<uint2*>(dt + 2048u + dst_grp * 16u + dst_half * 8u) = sc_pair;
        }
    }
}

struct SelectorArgs {
    const GlmStep* st;
    const uint32_t* cand;   // [n_slots][GLM_MAX_TOPK], slot s is block token s + 1
    const float* unary;     // [n_slots][GLM_MAX_TOPK]
    const float* gate;      // [n_slots][rank]
    const uint16_t* prev;   // bf16 [vocab][rank]
    const uint16_t* next;   // bf16 [vocab][rank]
    float* scores;          // [n_slots][GLM_MAX_TOPK * GLM_MAX_TOPK], index i + top_k * j
    uint32_t rank;
    uint32_t top_k;
    uint32_t slots_per_seq; // 0 = single sequence, >0 = draft slots per sequence (`k_blk - 1`)
    uint32_t block_stride;  // tokens per sequence block (`k_blk`)
    float softcap;          // applied after the correction when > 0
};

// scores[i + top_k * j] = unary[i] + sum_r next[cand_i][r] * (prev[pred_j][r] * gate[r]). The
// predecessor of the first slot of each sequence is that sequence's anchor token for every j.
__global__ void __launch_bounds__(256) glm_selector_kernel(SelectorArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t s = blockIdx.x;
    const uint32_t i = threadIdx.x % GLM_MAX_TOPK;
    const uint32_t j = threadIdx.x / GLM_MAX_TOPK;
    if (i >= a.top_k || j >= a.top_k) {
        return;
    }
    const uint32_t s_local = a.slots_per_seq != 0u ? (s % a.slots_per_seq) : s;
    const uint32_t seq_idx = a.slots_per_seq != 0u ? (s / a.slots_per_seq) : 0u;
    const uint32_t cand_row = a.slots_per_seq != 0u ? (seq_idx * a.block_stride + 1u + s_local) : s;
    const uint32_t tok = loopy_ld_act(a.cand + cand_row * GLM_MAX_TOPK + i);
    const uint32_t pred = s_local == 0u
        ? loopy_ld_act(&a.st->tok[seq_idx * a.block_stride])
        : loopy_ld_act(a.cand + (cand_row - 1u) * GLM_MAX_TOPK + j);
    const uint16_t* nx = a.next + static_cast<uint64_t>(tok) * a.rank;
    const uint16_t* pv = a.prev + static_cast<uint64_t>(pred) * a.rank;
    const float* gate = a.gate + static_cast<uint64_t>(cand_row) * a.rank;
    float acc = 0.0f;
    for (uint32_t r = 0; r < a.rank; ++r) {
        acc = fmaf(bf16_to_f32(__ldg(nx + r)), bf16_to_f32(__ldg(pv + r)) * loopy_ld_act(gate + r), acc);
    }
    float v = loopy_ld_act(a.unary + cand_row * GLM_MAX_TOPK + i) + acc;
    if (a.softcap > 0.0f) {
        v = a.softcap * tanhf(v / a.softcap);
    }
    a.scores[static_cast<uint64_t>(s) * GLM_MAX_TOPK * GLM_MAX_TOPK + i + a.top_k * j] = v;
}

struct DSparkSelectorWalkArgs {
    const GlmStep* st;
    const uint32_t* cand;
    const float* scores;
    uint32_t* out_ids;   // [n_seq][k_blk]: [anchor, d_0, ..., d_{k_draft-1}]
    float* out_surv;     // [n_seq][k_blk]: [2.0f, s_1, ..., s_{k_draft}]
    uint32_t k_blk;
    uint32_t top_k;
};

// 1-warp-per-sequence GPU Top-16 conditional softmax selector walk for DSpark batched drafting:
// computes conditional softmax confidence `conf` and monotonic cumulative prefix survival `s_surv *= conf`
// (`Slot 0` anchor = `2.0f`), reducing PCIe D2H payload from `482 KiB` down to `< 4.5 KiB`!
__global__ void __launch_bounds__(32) dflash2_selector_walk_dspark_batched_kernel(DSparkSelectorWalkArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t seq_idx = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t k_blk = a.k_blk;
    const uint32_t k_draft = k_blk - 1u;
    const uint32_t top_k = a.top_k;

    if (lane == 0u) {
        a.out_ids[seq_idx * k_blk] = loopy_ld_act(&a.st->tok[seq_idx * k_blk]);
        a.out_surv[seq_idx * k_blk] = 2.0f;
    }

    uint32_t pred = 0u;
    float s_surv = 1.0f;
    for (uint32_t j = 0; j < k_draft; ++j) {
        const uint32_t s_idx = seq_idx * k_draft + j;
        const float* col = a.scores + static_cast<uint64_t>(s_idx) * GLM_MAX_TOPK * GLM_MAX_TOPK + pred * top_k;
        const float val = (lane < top_k) ? loopy_ld_act(col + lane) : -INFINITY;

        float best_val = val;
        uint32_t best_idx = lane;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, o);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, o);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        const float ev = (lane < top_k && best_val > -INFINITY) ? expf(val - best_val) : 0.0f;
        const float sum_e = warp_sum(ev);
        const float conf = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
        s_surv *= conf;
        pred = best_idx;
        if (lane == 0u) {
            const uint32_t cand_row = seq_idx * k_blk + 1u + j;
            a.out_ids[seq_idx * k_blk + 1u + j] = loopy_ld_act(a.cand + cand_row * GLM_MAX_TOPK + best_idx);
            a.out_surv[seq_idx * k_blk + 1u + j] = s_surv;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------

#define GLM_TRY(expr)                               \
    do {                                            \
        const cudaError_t glm_e_ = (expr);          \
        if (glm_e_ != cudaSuccess) {                \
            return glm_e_;                          \
        }                                           \
    } while (0)

struct Mat {
    uint8_t* tiles = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t n_rt = 0;
    uint32_t n_groups = 0;
    uint32_t split = 1;
    uint32_t wmode = GLM_WMODE_G256;
    uint32_t tile_bytes = GLM_TILE_BYTES;
    bool has_tma = false;
    GlmCuTensorMap tma_map = {};
};

// Device allocations of one context, freed together.
struct Arena {
    std::vector<void*> ptrs;
    uint64_t bytes = 0;

    template <typename T>
    cudaError_t alloc(T** out, uint64_t n) {
        void* p = nullptr;
        const uint64_t nb = (n == 0 ? 1 : n) * sizeof(T);
        GLM_TRY(cudaMalloc(&p, nb));
        ptrs.push_back(p);
        bytes += nb;
        *out = static_cast<T*>(p);
        return cudaSuccess;
    }

    template <typename T>
    cudaError_t upload(T** out, const T* src, uint64_t n) {
        GLM_TRY(alloc(out, n));
        return cudaMemcpy(*out, src, n * sizeof(T), cudaMemcpyHostToDevice);
    }

    void release() {
        for (void* p : ptrs) {
            cudaFree(p);
        }
        ptrs.clear();
        bytes = 0;
    }
};

// Mapped portable pinned host memory boxes/arrays eliminating OS page-lock bounce-buffer stalls
// across `host_step`, `host_tree`, `host_cand`, and `host_scores` async H2D/D2H transfers.
template <typename T>
struct PinnedBox {
    T* ptr = nullptr;
    bool pinned = false;

    PinnedBox() {
        void* p = nullptr;
        if (cudaHostAlloc(&p, sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
            ptr = static_cast<T*>(p);
            pinned = true;
        } else {
            cudaGetLastError();
            ptr = static_cast<T*>(calloc(1, sizeof(T)));
            pinned = false;
        }
        if (ptr != nullptr) {
            memset(ptr, 0, sizeof(T));
        }
    }

    void release() {
        if (ptr != nullptr) {
            if (pinned) cudaFreeHost(ptr);
            else free(ptr);
            ptr = nullptr;
            pinned = false;
        }
    }

    ~PinnedBox() { release(); }
    PinnedBox(const PinnedBox&) = delete;
    PinnedBox& operator=(const PinnedBox&) = delete;
};

template <typename T>
struct PinnedArray {
    T* ptr = nullptr;
    bool pinned = false;
    size_t count = 0;

    explicit PinnedArray(size_t n) : count(n == 0 ? 1 : n) {
        const size_t bytes = count * sizeof(T);
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
            ptr = static_cast<T*>(p);
            pinned = true;
        } else {
            cudaGetLastError();
            ptr = static_cast<T*>(calloc(count, sizeof(T)));
            pinned = false;
        }
        if (ptr != nullptr) {
            memset(ptr, 0, bytes);
        }
    }

    void release() {
        if (ptr != nullptr) {
            if (pinned) cudaFreeHost(ptr);
            else free(ptr);
            ptr = nullptr;
            pinned = false;
            count = 0;
        }
    }

    ~PinnedArray() { release(); }
    PinnedArray(const PinnedArray&) = delete;
    PinnedArray& operator=(const PinnedArray&) = delete;
};

// 512 KiB mapped-pinned circular staging slab for async Host->Device control transfers (`GlmStep`
// and `GlmTree`), preventing CPU overwrites of in-flight pinned structs across back-to-back stream
// launches (`tree_commit` -> `dfl_inject` -> `dfl_draft`, multi-slot `dfl_inject_slot` loops, TP=2).
struct PinnedByteRing {
    PinnedArray<uint8_t> buf;
    size_t cap = 0;
    size_t head = 0;

    explicit PinnedByteRing(size_t capacity_bytes = 512u * 1024u)
        : buf(capacity_bytes), cap(capacity_bytes), head(0) {}

    cudaError_t upload(void* d_dst, const void* h_src, size_t n_bytes, cudaStream_t s) {
        if (n_bytes == 0u) {
            return cudaSuccess;
        }
        if (buf.ptr == nullptr || n_bytes > cap) {
            return cudaMemcpyAsync(d_dst, h_src, n_bytes, cudaMemcpyHostToDevice, s);
        }
        const size_t aligned = (n_bytes + 15u) & ~static_cast<size_t>(15u);
        if (head + aligned > cap) {
            head = 0u;
        }
        uint8_t* slot = buf.ptr + head;
        head += aligned;
        memcpy(slot, h_src, n_bytes);
        return cudaMemcpyAsync(d_dst, slot, n_bytes, cudaMemcpyHostToDevice, s);
    }

    void release() {
        buf.release();
        cap = 0;
        head = 0;
    }
};

// Move-constructible mapped-pinned host byte slab for `< 80 ms` PCIe DDR5 DMA Prefix Cache snapshots.
struct PinnedHostSlab {
    uint8_t* ptr = nullptr;
    uint8_t* dev_ptr = nullptr;
    size_t len = 0;
    size_t cap = 0;
    bool pinned = false;

    PinnedHostSlab() = default;
    ~PinnedHostSlab() { release(); }

    PinnedHostSlab(const PinnedHostSlab&) = delete;
    PinnedHostSlab& operator=(const PinnedHostSlab&) = delete;

    PinnedHostSlab(PinnedHostSlab&& o) noexcept
        : ptr(o.ptr), dev_ptr(o.dev_ptr), len(o.len), cap(o.cap), pinned(o.pinned) {
        o.ptr = nullptr;
        o.dev_ptr = nullptr;
        o.len = 0;
        o.cap = 0;
        o.pinned = false;
    }

    PinnedHostSlab& operator=(PinnedHostSlab&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr;
            dev_ptr = o.dev_ptr;
            len = o.len;
            cap = o.cap;
            pinned = o.pinned;
            o.ptr = nullptr;
            o.dev_ptr = nullptr;
            o.len = 0;
            o.cap = 0;
            o.pinned = false;
        }
        return *this;
    }

    bool empty() const { return len == 0; }
    size_t size() const { return len; }
    uint8_t* data() { return ptr; }
    const uint8_t* data() const { return ptr; }

    bool resize(size_t want) {
        if (want <= cap) {
            len = want;
            return true;
        }
        release();
        void* p = nullptr;
        if (cudaHostAlloc(&p, want, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
            ptr = static_cast<uint8_t*>(p);
            pinned = true;
            void* dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess) {
                dev_ptr = static_cast<uint8_t*>(dp);
            } else {
                cudaGetLastError();
                dev_ptr = nullptr;
            }
        } else {
            cudaGetLastError();
            if (posix_memalign(&p, 256u, want) != 0 || p == nullptr) {
                return false;
            }
            ptr = static_cast<uint8_t*>(p);
            dev_ptr = nullptr;
            pinned = false;
        }
        cap = want;
        len = want;
        return true;
    }

    void release() {
        if (ptr != nullptr) {
            if (pinned) cudaFreeHost(ptr);
            else free(ptr);
            ptr = nullptr;
            dev_ptr = nullptr;
            len = 0;
            cap = 0;
            pinned = false;
        }
    }
};

struct GlmGlobalKvLayerPtrs {
    uint8_t* k_main;
    uint8_t* v_main;
    uint8_t* k_scale;
    uint8_t* v_scale;
};

struct GlmRingKvLayerPtrs {
    uint8_t* k_ring;
    uint8_t* v_ring;
};

// Single-launch coalesced 128-bit (`uint4`) PCIe UVA DMA kernel migrating `N_pages` Global KV pages
// across all `N_glob` layers in 1 GPU launch (~18 ms for 262K NVFP4 tokens on PCIe 5.0 x16, vs 53,248 cudaMemcpyAsync calls!).
__global__ void __launch_bounds__(256) glm_host_kv_batch_dma_kernel(
    const GlmGlobalKvLayerPtrs* __restrict__ layers,
    uint8_t* __restrict__ host_dev_pool,
    const uint2* __restrict__ page_pairs, // .x = phys_pg, .y = hslot
    uint64_t host_page_stride,
    uint64_t layer_page_bytes,
    uint64_t main_bytes,
    uint64_t scale_bytes,
    uint32_t to_host
) {
    const uint2 pr = page_pairs[blockIdx.x];
    const uint32_t phys_pg = pr.x;
    const uint32_t hslot = pr.y;
    const GlmGlobalKvLayerPtrs lp = layers[blockIdx.y];
    uint8_t* h_layer = host_dev_pool + static_cast<uint64_t>(hslot) * host_page_stride
        + static_cast<uint64_t>(blockIdx.y) * layer_page_bytes;

    auto copy_u4 = [&](uint8_t* dst, const uint8_t* src, uint64_t n_bytes) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        const uint64_t n4 = n_bytes >> 4;
        for (uint64_t i = threadIdx.x; i < n4; i += 256ull) {
            d4[i] = s4[i];
        }
    };

    if (scale_bytes > 0ull) {
        uint8_t* dk = lp.k_main + static_cast<uint64_t>(phys_pg) * main_bytes;
        uint8_t* dks = lp.k_scale + static_cast<uint64_t>(phys_pg) * scale_bytes;
        uint8_t* dv = lp.v_main + static_cast<uint64_t>(phys_pg) * main_bytes;
        uint8_t* dvs = lp.v_scale + static_cast<uint64_t>(phys_pg) * scale_bytes;
        uint8_t* hk = h_layer;
        uint8_t* hks = hk + main_bytes;
        uint8_t* hv = hks + scale_bytes;
        uint8_t* hvs = hv + main_bytes;
        if (to_host != 0u) {
            copy_u4(hk, dk, main_bytes);
            copy_u4(hks, dks, scale_bytes);
            copy_u4(hv, dv, main_bytes);
            copy_u4(hvs, dvs, scale_bytes);
        } else {
            copy_u4(dk, hk, main_bytes);
            copy_u4(dks, hks, scale_bytes);
            copy_u4(dv, hv, main_bytes);
            copy_u4(dvs, hvs, scale_bytes);
        }
    } else {
        uint8_t* dk = lp.k_main + static_cast<uint64_t>(phys_pg) * main_bytes;
        uint8_t* dv = lp.v_main + static_cast<uint64_t>(phys_pg) * main_bytes;
        uint8_t* hk = h_layer;
        uint8_t* hv = hk + main_bytes;
        if (to_host != 0u) {
            copy_u4(hk, dk, main_bytes);
            copy_u4(hv, dv, main_bytes);
        } else {
            copy_u4(dk, hk, main_bytes);
            copy_u4(dv, hv, main_bytes);
        }
    }
}

// Single-launch coalesced 128-bit (`uint4`) SWA / DFlash circular ring tail snapshot & restore kernel.
__global__ void __launch_bounds__(256) glm_ring_tail_dma_kernel(
    const GlmRingKvLayerPtrs* __restrict__ layers,
    uint8_t* __restrict__ host_dev_buf,
    uint32_t slot,
    uint32_t first_lt,
    uint32_t n_tiles,
    uint32_t ring_tiles,
    uint64_t tile_bytes,
    uint32_t to_host
) {
    const uint32_t ti = blockIdx.x;
    const uint32_t l_kv = blockIdx.y; // 0 .. 2 * n_layers - 1
    const uint32_t li = l_kv >> 1;
    const uint32_t is_v = l_kv & 1u;
    const GlmRingKvLayerPtrs lp = layers[li];
    uint8_t* ring_base = (is_v != 0u ? lp.v_ring : lp.k_ring)
        + static_cast<uint64_t>(slot) * ring_tiles * tile_bytes;
    const uint32_t phys_rt = (first_lt + ti) % ring_tiles;
    uint8_t* d_tile = ring_base + static_cast<uint64_t>(phys_rt) * tile_bytes;
    uint8_t* h_tile = host_dev_buf + (static_cast<uint64_t>(l_kv) * n_tiles + ti) * tile_bytes;

    const uint64_t n4 = tile_bytes >> 4;
    if (to_host != 0u) {
        uint4* dst = reinterpret_cast<uint4*>(h_tile);
        const uint4* src = reinterpret_cast<const uint4*>(d_tile);
        for (uint64_t i = threadIdx.x; i < n4; i += 256ull) dst[i] = src[i];
    } else {
        uint4* dst = reinterpret_cast<uint4*>(d_tile);
        const uint4* src = reinterpret_cast<const uint4*>(h_tile);
        for (uint64_t i = threadIdx.x; i < n4; i += 256ull) dst[i] = src[i];
    }
}

// Activation buffers a chain of matmuls shares.
struct ActBufs {
    int8_t* codes = nullptr;
    int8_t* codes_hi = nullptr;
    float* scale = nullptr;
    int32_t* gsum = nullptr;
    int32_t* gsum64 = nullptr;
    uint32_t code_stride = 0;
    uint32_t gsum_stride = 0;
};

// LOOPY_GLIMMER_PROFILE=1: every launch runs alone between two stream syncs (no graphs, no
// overlap) and its time is summed by pass and tag. The table goes to stderr when the target
// context is destroyed.
struct Prof {
    bool on = false;
    std::map<std::string, std::pair<double, uint64_t>> t;
};

Prof& prof() {
    static Prof p = [] {
        Prof q;
        const char* e = getenv("LOOPY_GLIMMER_PROFILE");
        q.on = e != nullptr && e[0] == '1';
        return q;
    }();
    return p;
}

void prof_dump() {
    Prof& p = prof();
    if (!p.on || p.t.empty()) {
        return;
    }
    std::vector<std::pair<std::string, std::pair<double, uint64_t>>> rows(p.t.begin(), p.t.end());
    std::map<std::string, double> pass_ms;
    for (const auto& r : rows) {
        pass_ms[r.first.substr(0, r.first.find(' '))] += r.second.first;
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    fprintf(stderr, "[glimmer profile] pass tag: total ms, launches, us per launch, share of the pass\n");
    for (const auto& r : rows) {
        const double tot = pass_ms[r.first.substr(0, r.first.find(' '))];
        fprintf(stderr, "[glimmer profile] %-28s %10.2f ms %8llu  %9.1f us  %5.1f%%\n", r.first.c_str(), r.second.first,
                static_cast<unsigned long long>(r.second.second), 1000.0 * r.second.first / static_cast<double>(r.second.second),
                100.0 * r.second.first / tot);
    }
    p.t.clear();
}

template <typename Fn>
cudaError_t prof_call(cudaStream_t stream, const char* pass, const char* tag, Fn&& fn) {
    if (!prof().on) {
        return fn();
    }
    GLM_TRY(cudaStreamSynchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    const cudaError_t err = fn();
    if (err != cudaSuccess) {
        return err;
    }
    GLM_TRY(cudaStreamSynchronize(stream));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto& e = prof().t[std::string(pass) + " " + (tag != nullptr ? tag : "fast")];
    e.first += ms;
    e.second += 1;
    return cudaSuccess;
}

uint32_t sm_count() {
    static const uint32_t n = [] {
        int dev = 0;
        int sm = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
            return 128u;
        }
        return static_cast<uint32_t>(sm);
    }();
    return n;
}

bool gemm_tiled_on() {
    static const bool on = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TILED");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Largest pass that still takes glm_gemm_kernel (LOOPY_GLIMMER_TILED_MIN, 16 to 128).
uint32_t gemm_tiled_min() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TILED_MIN");
        const int x = v != nullptr ? atoi(v) : 16;
        return static_cast<uint32_t>(x < 16 ? 16 : (x > 128 ? 128 : x));
    }();
    return n;
}

uint32_t nvfp4_min_tok(bool native_nvfp4 = false) {
    static const int env_override = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_NVFP4_MIN");
        if (v == nullptr || v[0] == '\0') return -1;
        const int x = atoi(v);
        return x < 1 ? 1 : (x > 512 ? 512 : x);
    }();
    if (env_override > 0) {
        return static_cast<uint32_t>(env_override);
    }
    return native_nvfp4 ? 1u : 128u;
}

struct Launcher {
    cudaStream_t stream = nullptr;
    bool pdl = true;
    bool act16 = false;
    bool fast_fma = false;
    // Passes of more than 16 tokens use glm_gemm_tiled_kernel (LOOPY_GLIMMER_TILED=0: never).
    bool tiled = gemm_tiled_on();
    uint32_t n_sm = sm_count();
    // Profile labels: the pass ("T016" is a target pass of 16 tokens) and the next launch.
    mutable char pass[16] = "?";
    mutable const char* tag = nullptr;

    template <typename K, typename A>
    cudaError_t run_pdl(bool use_pdl, K kernel, dim3 grid, dim3 block, size_t smem, const A& args) const {
        Prof& p = prof();
        if (!p.on) {
            return loopy_launch_pdl_if(use_pdl, kernel, grid, block, smem, stream, args);
        }
        cudaStreamSynchronize(stream);
        const auto t0 = std::chrono::steady_clock::now();
        const cudaError_t err = loopy_launch_pdl_if(false, kernel, grid, block, smem, stream, args);
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        const cudaError_t final_err = err != cudaSuccess ? err : sync_err;
        if (final_err != cudaSuccess) {
            fprintf(
                stderr,
                "[glimmer-fault] pass=%s tag=%s grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu err=%d (%s)\n",
                pass,
                tag != nullptr ? tag : "other",
                grid.x, grid.y, grid.z,
                block.x, block.y, block.z,
                smem,
                static_cast<int>(final_err),
                cudaGetErrorString(final_err));
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto& e = p.t[std::string(pass) + " " + (tag != nullptr ? tag : "other")];
        e.first += ms;
        e.second += 1;
        tag = nullptr;
        return final_err;
    }

    template <typename K, typename A>
    cudaError_t run(K kernel, dim3 grid, dim3 block, size_t smem, const A& args) const {
        return run_pdl(pdl, kernel, grid, block, smem, args);
    }

    cudaError_t vec(const VecArgs& a, uint32_t n_tok) const {
        if (tag == nullptr) {
            tag = "vec";
        }
        const uint32_t in_smem = a.wide != nullptr ? 0u : a.k;
        return run(glm_vec_kernel, dim3(n_tok), dim3(kVThreads), (kVWarps + in_smem) * sizeof(float), a);
    }

    // out[split][..][m.rows] = m . codes for tokens tok_off .. tok_off + n_tok of the buffers.
    cudaError_t gemm(const Mat& m, const ActBufs& b, uint32_t tok_off, uint32_t n_tok, float* out, uint64_t out_seg_stride, uint32_t split_ovr = 0u) const {
        const uint32_t eff_split = split_ovr != 0u ? split_ovr : m.split;
        const char* label = tag != nullptr ? tag : "gemm";
        const auto args = [&](uint32_t off, uint32_t n) {
            GemmArgs a = {};
            a.tiles = m.tiles;
            a.codes = b.codes + static_cast<uint64_t>(tok_off + off) * b.code_stride;
            a.codes_hi = b.codes_hi != nullptr ? b.codes_hi + static_cast<uint64_t>(tok_off + off) * b.code_stride : nullptr;
            a.scale = b.scale + tok_off + off;
            a.gsum = b.gsum + static_cast<uint64_t>(tok_off + off) * b.gsum_stride;
            a.gsum64 = b.gsum64 != nullptr
                ? b.gsum64 + static_cast<uint64_t>(tok_off + off) * b.gsum_stride * 4u
                : nullptr;
            a.out = out + static_cast<uint64_t>(off) * m.rows;
            a.out_seg_stride = out_seg_stride;
            a.n_rt = m.n_rt;
            a.n_groups = m.n_groups;
            a.k_split = eff_split;
            a.n_tok = n;
            a.code_stride = b.code_stride;
            a.gsum_stride = b.gsum_stride;
            a.out_stride = m.rows;
            return a;
        };
        if (!act16 && fast_fma && m.wmode == GLM_WMODE_G256 && eff_split == 1u
            && n_tok <= 32u && m.n_rt >= 64u) {
            static const bool g256_intrak = [] {
                const char* v = std::getenv("LOOPY_GLIMMER_INTRAK");
                return v == nullptr || v[0] != '0';
            }();
            if (g256_intrak) {
                GlmFastGemmArgs fa = {};
                fa.tiles = m.tiles;
                fa.codes = b.codes + static_cast<uint64_t>(tok_off) * b.code_stride;
                fa.scale = b.scale + tok_off;
                fa.gsum = b.gsum + static_cast<uint64_t>(tok_off) * b.gsum_stride;
                fa.gsum64 = nullptr;
                fa.out = out;
                fa.out_seg_stride = out_seg_stride;
                fa.n_rt = m.n_rt;
                fa.n_groups = m.n_groups;
                fa.k_split = 1u;
                fa.n_tok = n_tok;
                fa.code_stride = b.code_stride;
                fa.gsum_stride = b.gsum_stride;
                fa.out_stride = m.rows;
                fa.wmode = m.wmode;
                tag = nullptr;
                return prof_call(stream, pass, label, [&] {
                    return glm_launch_fast_small_g256_gemm(stream, pdl, fa);
                });
            }
        }
        if (!act16 && tiled && n_tok > gemm_tiled_min() && m.wmode != GLM_WMODE_NVFP4) {
            if (fast_fma) {
                GlmFastGemmArgs fa = {};
                fa.tiles = m.tiles;
                fa.codes = b.codes + static_cast<uint64_t>(tok_off) * b.code_stride;
                fa.scale = b.scale + tok_off;
                fa.gsum = b.gsum + static_cast<uint64_t>(tok_off) * b.gsum_stride;
                fa.gsum64 = b.gsum64 != nullptr
                    ? b.gsum64 + static_cast<uint64_t>(tok_off) * b.gsum_stride * 4u
                    : nullptr;
                fa.out = out;
                fa.out_seg_stride = out_seg_stride;
                fa.n_rt = m.n_rt;
                fa.n_groups = m.n_groups;
                fa.k_split = eff_split;
                fa.n_tok = n_tok;
                fa.code_stride = b.code_stride;
                fa.gsum_stride = b.gsum_stride;
                fa.out_stride = m.rows;
                fa.wmode = m.wmode;
                tag = nullptr;
                return prof_call(stream, pass, label, [&] { return glm_launch_fast_tiled_gemm(stream, pdl, fa); });
            }
            if (m.wmode == GLM_WMODE_G256) {
                const GemmArgs a = args(0u, n_tok);
                const uint32_t noct = n_tok <= 64u ? 8u : 16u;
                const dim3 tgrid((n_tok + 8u * noct - 1u) / (8u * noct), ((m.n_rt + 15u) / 16u) * eff_split);
                tag = label;
                if (noct == 8u) {
                    return run(glm_gemm_tiled_kernel<8>, tgrid, dim3(512), 2u * GLM_TILED_SLAB(8u), a);
                }
                return run(glm_gemm_tiled_kernel<16>, tgrid, dim3(512), 2u * GLM_TILED_SLAB(16u), a);
            }
        }
        // Warp-scheduled small-M / act16 / non-fast kernels (up to 128 tokens per chunk).
        // Disable PDL across multi-chunk (`n_tok > 128`) prefill launches so back-to-back chunk grids
        // never race multi-wave producer vector kernels.
        const bool chunk_pdl = pdl && n_tok <= 128u;
        for (uint32_t off = 0; off < n_tok; off += 128u) {
            const uint32_t n = n_tok - off < 128u ? n_tok - off : 128u;
            GemmArgs a = args(off, n);
            const uint32_t ntg = n <= 8u ? 1u : (n <= 16u ? 2u : 4u);
            const uint32_t chunks = (n + 8u * ntg - 1u) / (8u * ntg);
            a.tcc = chunks;
            a.upc = 8u / chunks;
            const uint32_t units = m.n_rt * eff_split;
            const dim3 grid((units + a.upc - 1u) / a.upc);
            const dim3 block(256);
            tag = label;
            if (m.wmode == GLM_WMODE_NVFP4) {
                if (act16) {
                    switch (ntg) {
                        case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_nvfp4_s8_kernel<1, 2>, grid, block, 0, a)); break;
                        case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_nvfp4_s8_kernel<2, 2>, grid, block, 0, a)); break;
                        default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_nvfp4_s8_kernel<4, 2>, grid, block, 0, a)); break;
                    }
                } else {
                    switch (ntg) {
                        case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_nvfp4_s8_kernel<1, 1>, grid, block, 0, a)); break;
                        case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_nvfp4_s8_kernel<2, 1>, grid, block, 0, a)); break;
                        default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_nvfp4_s8_kernel<4, 1>, grid, block, 0, a)); break;
                    }
                }
            } else if (m.wmode == GLM_WMODE_G64_4B) {
                if (act16) {
                    switch (ntg) {
                        case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<1, 2, 4>, grid, block, 0, a)); break;
                        case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<2, 2, 4>, grid, block, 0, a)); break;
                        default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<4, 2, 4>, grid, block, 0, a)); break;
                    }
                } else {
                    switch (ntg) {
                        case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<1, 1, 4>, grid, block, 0, a)); break;
                        case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<2, 1, 4>, grid, block, 0, a)); break;
                        default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<4, 1, 4>, grid, block, 0, a)); break;
                    }
                }
            } else if (m.wmode == GLM_WMODE_G64_3B) {
                if (act16) {
                    switch (ntg) {
                        case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<1, 2, 3>, grid, block, 0, a)); break;
                        case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<2, 2, 3>, grid, block, 0, a)); break;
                        default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<4, 2, 3>, grid, block, 0, a)); break;
                    }
                } else {
                    switch (ntg) {
                        case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<1, 1, 3>, grid, block, 0, a)); break;
                        case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<2, 1, 3>, grid, block, 0, a)); break;
                        default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<4, 1, 3>, grid, block, 0, a)); break;
                    }
                }
            } else if (m.wmode == GLM_WMODE_G64_2B) {
                if (act16) {
                    switch (ntg) {
                        case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<1, 2, 2>, grid, block, 0, a)); break;
                        case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<2, 2, 2>, grid, block, 0, a)); break;
                        default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<4, 2, 2>, grid, block, 0, a)); break;
                    }
                } else {
                    switch (ntg) {
                        case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<1, 1, 2>, grid, block, 0, a)); break;
                        case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<2, 1, 2>, grid, block, 0, a)); break;
                        default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_g64_kernel<4, 1, 2>, grid, block, 0, a)); break;
                    }
                }
            } else if (act16) {
                switch (ntg) {
                    case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_kernel<1, 2>, grid, block, 0, a)); break;
                    case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_kernel<2, 2>, grid, block, 0, a)); break;
                    default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_kernel<4, 2>, grid, block, 0, a)); break;
                }
            } else {
                switch (ntg) {
                    case 1: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_kernel<1, 1>, grid, block, 0, a)); break;
                    case 2: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_kernel<2, 1>, grid, block, 0, a)); break;
                    default: GLM_TRY(run_pdl(chunk_pdl, glm_gemm_kernel<4, 1>, grid, block, 0, a)); break;
                }
            }
        }
        tag = nullptr;
        return cudaSuccess;
    }
};

// Attention slices of every (KV head, token group): LOOPY_GLIMMER_ATTN_SLICES, 1 to 16.
uint32_t attn_slices() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_ATTN_SLICES");
        const int x = v != nullptr ? atoi(v) : 4;
        return static_cast<uint32_t>(x < 1 ? 1 : (x > 16 ? 16 : x));
    }();
    return n;
}

// High-parallelism deterministic Split-KV slices for Global NoPE layers (window == 0, n_kv_heads == 2)
// when `n_tg` is small (`M = 1..16` at 32K-1M context), reusing already-allocated `attn_part` headroom.
uint32_t global_attn_slices() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_GLOBAL_ATTN_SLICES");
        if (v == nullptr || v[0] == '\0') return 32u;
        const int x = atoi(v);
        return static_cast<uint32_t>(x < 1 ? 1 : (x > 64 ? 64 : x));
    }();
    return n;
}

uint32_t tree_global_splits() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TREE_GLOBAL_SPLITS");
        if (v == nullptr || v[0] == '\0') return 16u;
        const int x = atoi(v);
        return static_cast<uint32_t>(x < 1 ? 1 : (x > 32 ? 32 : x));
    }();
    return n;
}

uint32_t tree_short_splits() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TREE_SHORT_SPLITS");
        if (v == nullptr || v[0] == '\0') return 1u;
        const int x = atoi(v);
        return static_cast<uint32_t>(x < 1 ? 1 : (x > 16 ? 16 : x));
    }();
    return n;
}

uint32_t nvfp4_swiglu_max() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_NVFP4_SWIGLU_MAX");
        if (v == nullptr || v[0] == '\0') return 24u;
        const int x = atoi(v);
        return static_cast<uint32_t>(x < 0 ? 0 : (x > 64 ? 64 : x));
    }();
    return n;
}

// Tokens per CTA of glm_attn_mma_kernel: its 16 rows hold whole groups of query heads.
uint32_t attn_tpc(uint32_t n_heads, uint32_t n_kv_heads) {
    const uint32_t group = n_heads / n_kv_heads;
    return group >= 16u ? 1u : 16u / group;
}

// `tpc` tokens share a CTA. The target passes 1: the runs of a token's keys must not depend
// on the tokens next to it in the pass.
cudaError_t launch_attn(
    const Launcher& ln, const char* tag, AttnMmaArgs at, uint32_t tpc, float* out, uint32_t gate_off,
    uint64_t part_cap_elems = 0ull
) {
    at.tpc = tpc;
    const uint32_t n_tg = (at.n_tok + at.tpc - 1u) / at.tpc;
    uint32_t n_sl = attn_slices();
    if (at.tree == nullptr && at.window != 0u && at.n_kv_heads * n_tg >= ln.n_sm) {
        n_sl = 1u;
    } else if (at.window == 0u && at.tree == nullptr && part_cap_elems > 0ull) {
        const uint64_t per_slice =
            static_cast<uint64_t>(n_tg) * at.n_kv_heads * attn_part_stride(at.head_dim);
        const uint32_t cap_sl = per_slice > 0ull
            ? static_cast<uint32_t>(part_cap_elems / per_slice)
            : n_sl;
        const uint32_t base_ctas = at.n_kv_heads * n_tg;
        const uint32_t sm_sl = base_ctas > 0u ? (ln.n_sm + base_ctas - 1u) / base_ctas : n_sl;
        uint32_t want = global_attn_slices();
        if (want > sm_sl) want = sm_sl;
        if (want > cap_sl) want = cap_sl;
        if (want > n_sl) {
            n_sl = want;
        }
    }
    at.n_slice = n_sl;
    at.spc = 1u;
    while (at.spc < at.n_slice && at.n_kv_heads * n_tg * ((at.n_slice + at.spc - 1u) / at.spc) > ln.n_sm) {
        at.spc *= 2u;
    }
    const uint32_t nz = (at.n_slice + at.spc - 1u) / at.spc;
    // Non-tree passes use only 17.0 KiB SMEM, so STAGE=true always fits multiple CTAs/SM with full prefetch!
    const bool stage = (at.tree == nullptr) || (at.n_kv_heads * n_tg * nz <= ln.n_sm);
    const dim3 grid(at.n_kv_heads, n_tg, nz);
    ln.tag = tag;
    if (at.tree != nullptr && tpc != 1u) {
        return cudaErrorInvalidValue;
    }
    const size_t smem = kAttnSmem + (at.tree != nullptr ? attn_tree_smem(at.head_dim) : 0u);
    if (at.head_dim == 64u) {
        GLM_TRY(stage ? ln.run(glm_attn_mma_kernel<64, true>, grid, dim3(256), smem, at)
                      : ln.run(glm_attn_mma_kernel<64, false>, grid, dim3(256), smem, at));
    } else {
        GLM_TRY(stage ? ln.run(glm_attn_mma_kernel<128, true>, grid, dim3(256), smem, at)
                      : ln.run(glm_attn_mma_kernel<128, false>, grid, dim3(256), smem, at));
    }
    AttnMergeArgs mg = {};
    mg.part = at.part;
    mg.y = at.y;
    mg.out = out;
    mg.y_seg_stride = at.y_seg_stride;
    mg.y_seg = at.y_seg;
    mg.y_stride = at.y_stride;
    mg.gate_off = gate_off;
    mg.n_tok = at.n_tok;
    mg.n_heads = at.n_heads;
    mg.n_kv_heads = at.n_kv_heads;
    mg.head_dim = at.head_dim;
    mg.tpc = at.tpc;
    mg.n_slice = at.n_slice;
    ln.tag = "attn_merge";
    return ln.run(glm_attn_merge_kernel, dim3(at.n_kv_heads, n_tg), dim3(256), 0, mg);
}

cudaError_t set_mat(Arena& arena, Mat& m, const uint8_t* tiles, uint64_t n_bytes, uint32_t rows, uint32_t cols, uint32_t want_rows, uint32_t want_cols, uint32_t split) {
    if (tiles == nullptr || rows != want_rows || cols != want_cols || rows % 16u != 0u || cols % 256u != 0u || m.tiles != nullptr) {
        return cudaErrorInvalidValue;
    }
    const uint64_t n_tiles = static_cast<uint64_t>(rows / 16u) * (cols / 256u);
    if (n_tiles == 0 || n_bytes % n_tiles != 0u) {
        return cudaErrorInvalidValue;
    }
    const uint64_t tb = n_bytes / n_tiles;
    uint32_t wmode = GLM_WMODE_G256;
    if (tb == GLM_TILE_BYTES) {
        wmode = GLM_WMODE_G256;
    } else if (tb == GLM_NVFP4_TILE_BYTES) {
        wmode = GLM_WMODE_NVFP4;
    } else if (tb == GLM_G64_4B_TILE_BYTES) {
        wmode = GLM_WMODE_G64_4B;
    } else if (tb == GLM_G64_3B_TILE_BYTES) {
        wmode = GLM_WMODE_G64_3B;
    } else if (tb == GLM_G64_2B_TILE_BYTES) {
        wmode = GLM_WMODE_G64_2B;
    } else {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(arena.upload(&m.tiles, tiles, n_bytes));
    m.rows = rows;
    m.cols = cols;
    m.n_rt = rows / 16u;
    m.n_groups = cols / 256u;
    m.wmode = wmode;
    m.tile_bytes = static_cast<uint32_t>(tb);
    m.split = split == 0u ? 1u : split;
    if (m.split > m.n_groups) {
        m.split = m.n_groups;
    }
    if (m.split > GLM_MAX_SPLIT) {
        m.split = GLM_MAX_SPLIT;
    }
    if (wmode == GLM_WMODE_NVFP4 && glm_fast_sm120a_available()) {
        m.has_tma = glm_encode_nvfp4_tma_map(
            &m.tma_map, m.tiles, static_cast<uint64_t>(m.n_rt) * m.n_groups);
    }
    return cudaSuccess;
}

// Runs `record` directly, or through a captured graph keyed by `key`.
template <typename F>
cudaError_t run_pass(cudaStream_t stream, bool use_graph, std::map<uint64_t, cudaGraphExec_t>& graphs, uint64_t key, F&& record) {
    if (!use_graph || prof().on) {
        return record();
    }
    auto it = graphs.find(key);
    if (it == graphs.end()) {
        cudaGraph_t graph = nullptr;
        GLM_TRY(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        const cudaError_t rec = record();
        const cudaError_t end = cudaStreamEndCapture(stream, &graph);
        if (rec != cudaSuccess) {
            if (graph != nullptr) {
                cudaGraphDestroy(graph);
            }
            return rec;
        }
        GLM_TRY(end);
        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        cudaGraphDestroy(graph);
        GLM_TRY(inst);
        it = graphs.emplace(key, exec).first;
    }
    return cudaGraphLaunch(it->second, stream);
}

struct Layer {
    Mat qkvg, o, gu, down;
    float* attn_norm = nullptr;
    float* post_attn = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffn = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* cvec = nullptr;
    __half* kv_k = nullptr;
    __half* kv_v = nullptr;
    uint8_t* kv_k8 = nullptr;
    uint8_t* kv_v8 = nullptr;
    uint8_t* kv_k4 = nullptr;
    uint8_t* kv_v4 = nullptr;
    __half* kv_ks = nullptr;
    __half* kv_vs = nullptr;
    uint8_t* kv_k_sf = nullptr;
    uint8_t* kv_v_sf = nullptr;
    // K and V rows of the tokens of a tree pass, see glm_kv_kernel.
    __half* node_k = nullptr;
    __half* node_v = nullptr;
    bool swa = false;
};

struct RadixBlock {
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    uint32_t block_idx = 0;
    uint32_t block_len = GLM_PAGE_TOKENS;
    uint32_t phys_page = 0;
    uint32_t pin_children = 0;
    uint64_t last_tick = 0;
};

struct Tier2RadixBlock {
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    uint32_t block_idx = 0;
    uint32_t block_len = GLM_PAGE_TOKENS;
    uint32_t host_slot = 0;
    uint64_t last_tick = 0;
};

struct RadixSwaSnap {
    uint64_t hash = 0;
    uint32_t seq_len = 0;
    uint32_t first_lt = 0;
    uint32_t n_tiles = 0;
    uint64_t last_tick = 0;
    // Per-shard mapped-pinned SWA ring tail bytes (`[shard][n_swa_layers * 2 * n_tiles * tile_bytes]`)
    PinnedHostSlab swa_host[2];
    // Optional mapped-pinned DFlash-2 SWA ring tail bytes (`[n_dfl_layers * 2 * dfl_n_tiles * dfl_tile_bytes]`)
    uint32_t dfl_first_lt = 0;
    uint32_t dfl_n_tiles = 0;
    PinnedHostSlab dfl_host;
};

struct Ctx;
struct Dfl;

constexpr uint32_t kMaxTp2Steps = 256u;

struct Tp2Coord {
    Ctx* c0 = nullptr;
    Ctx* c1 = nullptr;
    bool p2p_ok = false;
    bool host_mapped_ring = false;
    float* ring_host[2][4] = {};
    float* ring_dev[2][4] = {};
    float* ring_view[2][2][4] = {}; // [viewer_rank][owner_rank][slot]
    cudaEvent_t ev_pub[2][kMaxTp2Steps] = {};
    cudaEvent_t ev_done[2][kMaxTp2Steps] = {};
};

uint32_t env_u32(const char* name, uint32_t fallback) {
    const char* e = getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return fallback;
    }
    return static_cast<uint32_t>(strtoul(e, nullptr, 10));
}

void destroy_graphs(std::map<uint64_t, cudaGraphExec_t>& graphs) {
    for (auto& kv : graphs) {
        cudaGraphExecDestroy(kv.second);
    }
    graphs.clear();
}

cudaError_t allow_smem(const void* kernel, size_t bytes) {
    if (bytes <= 48u * 1024u) {
        return cudaSuccess;
    }
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
}

struct Ctx {
    GlmDesc d = {};
    int cuda_dev = 0;
    int tp_rank = 0;
    Tp2Coord* tp = nullptr;
    bool owns_tp = false;
    Arena arena;
    Launcher ln;
    bool use_graph = true;
    bool fp8_kv = false;
    bool q4_kv = false;
    bool nvfp4_kv = false;
    bool paged_swa = false;
    bool fast_prefill = false;
    bool use_nvfp4 = false;
    uint32_t nvfp4_mode = 2u; // 1 = fast (1-term W x 2-term A), 2 = exact (2-term W x 2-term A), 3 = ultra (1-term W x 1-term A)
    bool finalized = false;
    Dfl* attached_dfl = nullptr;
    uint32_t max_tap_layer = 0;
    bool bf16_taps = false;
    bool skip_next_taps = false;
    bool pass_skip_taps = false;
    bool pass_async_dfl = false;
    uint32_t max_slots = 1;
    uint32_t swa_ring_tiles = 0;
    uint32_t max_pages = 0;
    uint32_t total_pages = 0;
    uint32_t* page_table = nullptr;
    std::vector<uint32_t> host_page_table;
    std::vector<uint32_t> free_pages;
    std::vector<uint32_t> page_ref;
    std::vector<std::vector<uint32_t>> slot_pages;
    uint32_t slot_len[GLM_MAX_SLOTS] = {};

    // 256-token block-hashed Paged Radix Prefix Cache (L1 VRAM Copy-on-Write + L2 Pinned Host DRAM).
    uint64_t radix_tick = 1;
    std::unordered_map<uint64_t, RadixBlock> radix_blocks;
    std::vector<RadixSwaSnap> radix_snaps;
    uint8_t* host_kv_pool = nullptr;
    uint8_t* host_kv_dev_pool = nullptr;
    bool host_kv_pinned = false;
    size_t host_page_stride = 0;
    uint32_t host_kv_max_pages = 0;
    std::vector<uint32_t> host_free_slots;
    std::unordered_map<uint64_t, Tier2RadixBlock> tier2_blocks;
    uint64_t host_kv_evicted_pages = 0;
    uint64_t host_kv_promoted_pages = 0;
    cudaStream_t dma_stream = nullptr;
    cudaEvent_t ev_main_ready = nullptr;
    cudaEvent_t ev_dma_done = nullptr;
    GlmGlobalKvLayerPtrs* d_glob_kv_ptrs = nullptr;
    uint32_t n_glob_layers = 0;
    GlmRingKvLayerPtrs* d_swa_kv_ptrs = nullptr;
    uint32_t n_swa_layers = 0;
    uint64_t work_slab_bytes = 0;

    // GPU Token-Bitmask Constrained Decoding (`[GLM_MAX_TOK][mask_stride]` uint32 words).
    uint32_t* logit_masks = nullptr;
    uint32_t mask_stride = 0;

    // Per-Slot / Per-Token Hot-Swappable Multi-LoRA (`1 ..= n_loras`, `0` = base model).
    Arena lora_arena;
    uint32_t n_loras = 0;
    uint32_t max_lora_rank = 0;
    float lora_alpha_over_r[GLM_MAX_LORAS + 1] = {};
    bool lora_proj_present[GLM_LORA_PROJ_COUNT] = {};
    std::vector<GlmLoraDevProj> host_lora_table;
    GlmLoraDevProj* d_lora_table = nullptr;
    float* lora_tmp = nullptr;
    uint32_t kmax_cached = 0;
    uint16_t slot_lora_id[GLM_MAX_SLOTS] = {};
    float slot_lora_scale[GLM_MAX_SLOTS] = {};
    bool pass_has_lora = false;

    std::vector<Layer> layers;
    uint8_t* embd = nullptr;
    uint64_t embd_row_bytes = 0;
    uint32_t embd_mode = 0;
    bool all_fp4_capable = true;
    bool has_native_nvfp4 = false;
    Mat head;
    float* out_norm = nullptr;
    float* freq = nullptr;  // interleaved RoPE frequencies [head_dim / 2]
    // Activations.
    ActBufs act;
    float* h_fp4_in = nullptr;
    uint2* fp4_q1 = nullptr;
    uint2* fp4_q2 = nullptr;
    uint32_t* fp4_sf1 = nullptr;
    uint32_t* fp4_sf2 = nullptr;
    float* fp4_gscale = nullptr;
    float* fp4_usum = nullptr;
    uint16_t* swiglu_bf16 = nullptr;
    uint32_t* fp4_amax = nullptr;

    float* x = nullptr;
    float* embd_override = nullptr;
    float* f = nullptr;
    float* attn_out = nullptr;
    float* attn_part = nullptr;
    uint64_t attn_part_elems = 0ull;
    bool ragged_long_ctx = false;
    float* hidden = nullptr;
    float* y_qkvg = nullptr;
    float* y_o = nullptr;
    float* y_gu = nullptr;
    float* y_dn = nullptr;
    float* y_head = nullptr;
    float* taps = nullptr;
    uint16_t* taps_bf16 = nullptr;
    float* decide_hidden = nullptr;
    uint32_t* decide_qidx = nullptr;
    GlmDecideSpec* decide_specs = nullptr;
    GlmDecideResult* decide_out = nullptr;
    uint4* head_sign_bits = nullptr;
    uint32_t* head_sign_scales = nullptr;
    float* head_tile_scores = nullptr;
    uint32_t* head_sel_tiles = nullptr;
    uint32_t* head_sel_row_map = nullptr;
    bool pass_screen_head = false;
    bool last_head_screened = false;
    GlmStep* step = nullptr;
    PinnedBox<GlmStep> pinned_step_box;
    GlmStep& host_step = *pinned_step_box.ptr;
    GlmTree* tree = nullptr;
    PinnedBox<GlmTree> pinned_tree_box;
    GlmTree& host_tree = *pinned_tree_box.ptr;
    PinnedByteRing h2d_ring{512u * 1024u};
    uint8_t tree_parent[GLM_MAX_TREE] = {};
    // Tokens of a tree pass that waits for loopy_glm_tree_commit(_slot), else 0.
    uint32_t tree_pending = 0;
    uint32_t tree_slot = 0;
    uint32_t last_n = 0;
    uint32_t last_head = GLM_HEAD_NONE;
    std::map<uint64_t, cudaGraphExec_t> graphs;

    uint32_t q_dim() const { return d.n_heads * d.head_dim; }
    uint32_t kv_dim() const { return d.n_kv_heads * d.head_dim; }
    uint32_t qkvg_rows() const { return 2u * q_dim() + 2u * kv_dim(); }
    int tap_slot(uint32_t layer) const {
        for (uint32_t i = 0; i < d.n_taps; ++i) {
            if (d.tap_layers[i] == layer) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    uint32_t evictable_radix_pages() const {
        uint32_t n = 0;
        for (const auto& kv : radix_blocks) {
            if (kv.second.phys_page < page_ref.size() && page_ref[kv.second.phys_page] == 1u) {
                ++n;
            }
        }
        return n;
    }

    uint32_t effective_free_pages() const {
        return static_cast<uint32_t>(free_pages.size()) + evictable_radix_pages();
    }

    void remove_radix_snap(uint64_t h) {
        for (size_t i = 0; i < radix_snaps.size(); ++i) {
            if (radix_snaps[i].hash == h) {
                radix_snaps.erase(radix_snaps.begin() + static_cast<ptrdiff_t>(i));
                return;
            }
        }
    }

    uint64_t slot_lora_radix_seed(uint32_t slot) const {
        if (slot >= GLM_MAX_SLOTS) return 0ull;
        const uint16_t lid = slot_lora_id[slot];
        const float lsc = slot_lora_scale[slot];
        if (lid == 0u || lsc == 0.0f) {
            return 0ull;
        }
        uint32_t sc_bits = 0u;
        memcpy(&sc_bits, &lsc, sizeof(uint32_t));
        uint64_t h = (static_cast<uint64_t>(lid) << 40) ^ static_cast<uint64_t>(sc_bits) ^ 0xA5A5F0F05A5A0F0Full;
        h *= 0x100000001B3ull;
        return h == 0ull ? 1ull : h;
    }

    bool prepare_pass_lora_for_single_slot(uint32_t slot, uint32_t n_tok, uint32_t head_rows) {
        const uint16_t lid = (n_loras > 0u && slot < GLM_MAX_SLOTS) ? slot_lora_id[slot] : 0u;
        const float lsc = (lid != 0u) ? slot_lora_scale[slot] : 0.0f;
        const bool active = (lid != 0u && lsc != 0.0f);
        if (active || pass_has_lora) {
            for (uint32_t t = 0; t < n_tok; ++t) {
                host_step.tok_lora_id[t] = active ? lid : 0u;
                host_step.tok_lora_scale[t] = active ? lsc : 0.0f;
            }
            for (uint32_t r = 0; r < head_rows; ++r) {
                host_step.head_lora_id[r] = active ? lid : 0u;
                host_step.head_lora_scale[r] = active ? lsc : 0.0f;
            }
        }
        pass_has_lora = active;
        if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
            tp->c1->pass_has_lora = active;
        }
        return active;
    }

    bool has_tier2_child(uint64_t h) const {
        for (const auto& kv : tier2_blocks) {
            if (kv.second.parent_hash == h) {
                return true;
            }
        }
        return false;
    }

    size_t compute_global_page_bytes() const {
        uint32_t n_glob = 0u;
        for (const Layer& l : layers) {
            if (!l.swa) ++n_glob;
        }
        if (n_glob == 0u) return 0u;
        const uint32_t kvd = kv_dim();
        if (nvfp4_kv) {
            const size_t k4_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 64u;
            const size_t ksf_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 8u;
            const size_t v4_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 64u * 16u;
            const size_t vsf_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 8u * 16u;
            return static_cast<size_t>(n_glob) * (k4_b + ksf_b + v4_b + vsf_b);
        }
        if (q4_kv) {
            const size_t k4_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 64u;
            const size_t ks_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 2u * sizeof(__half);
            const size_t v4_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 64u * 16u;
            const size_t vs_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 2u * 16u * sizeof(__half);
            return static_cast<size_t>(n_glob) * (k4_b + ks_b + v4_b + vs_b);
        }
        if (fp8_kv) {
            return static_cast<size_t>(n_glob) * 2u * GLM_PAGE_TOKENS * kvd;
        }
        return static_cast<size_t>(n_glob) * 2u * GLM_PAGE_TOKENS * kvd * sizeof(__half);
    }

    cudaError_t copy_global_pages_host_dma_batch(const uint2* pairs, uint32_t n_pages, bool to_host) {
        if (n_pages == 0u) {
            return cudaSuccess;
        }
        if (host_kv_pool == nullptr || host_page_stride == 0u) {
            return cudaErrorInvalidValue;
        }
        for (uint32_t i = 0; i < n_pages; ++i) {
            if (pairs[i].y >= host_kv_max_pages) {
                return cudaErrorInvalidValue;
            }
        }
        if (host_kv_dev_pool != nullptr && d_glob_kv_ptrs != nullptr && n_glob_layers > 0u) {
            GLM_TRY(cudaSetDevice(cuda_dev));
            const size_t pairs_bytes = static_cast<size_t>(n_pages) * sizeof(uint2);
            // Stage `(phys_pg, hslot)` pairs via `h2d_ring` (`<= 8 KiB` for 1024 pages) or temporary device alloc.
            uint2* d_pairs = nullptr;
            bool free_dpairs = false;
            if (pairs_bytes <= h2d_ring.cap && h2d_ring.buf.pinned) {
                const size_t aligned = (pairs_bytes + 15u) & ~static_cast<size_t>(15u);
                if (h2d_ring.head + aligned > h2d_ring.cap) {
                    h2d_ring.head = 0u;
                }
                uint8_t* hslot_ptr = h2d_ring.buf.ptr + h2d_ring.head;
                h2d_ring.head += aligned;
                memcpy(hslot_ptr, pairs, pairs_bytes);
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, hslot_ptr, 0) == cudaSuccess && dp != nullptr) {
                    d_pairs = static_cast<uint2*>(dp);
                } else {
                    cudaGetLastError();
                }
            }
            if (d_pairs == nullptr) {
                GLM_TRY(cudaMalloc(reinterpret_cast<void**>(&d_pairs), pairs_bytes));
                free_dpairs = true;
                GLM_TRY(cudaMemcpyAsync(d_pairs, pairs, pairs_bytes, cudaMemcpyHostToDevice, ln.stream));
            }

            const uint64_t layer_b = host_page_stride / n_glob_layers;
            uint64_t main_b = 0ull;
            uint64_t scale_b = 0ull;
            if (nvfp4_kv) {
                main_b = static_cast<uint64_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 64ull;
                scale_b = static_cast<uint64_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 8ull;
            } else if (q4_kv) {
                main_b = static_cast<uint64_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 64ull;
                scale_b = static_cast<uint64_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 2ull * sizeof(__half);
            } else if (fp8_kv) {
                main_b = static_cast<uint64_t>(GLM_PAGE_TOKENS) * kv_dim();
                scale_b = 0ull;
            } else {
                main_b = static_cast<uint64_t>(GLM_PAGE_TOKENS) * kv_dim() * sizeof(__half);
                scale_b = 0ull;
            }

            const bool use_async_dma = (dma_stream != nullptr && ev_main_ready != nullptr
                && ev_dma_done != nullptr && !free_dpairs);
            cudaStream_t xfer_s = use_async_dma ? dma_stream : ln.stream;
            if (use_async_dma) {
                GLM_TRY(cudaEventRecord(ev_main_ready, ln.stream));
                GLM_TRY(cudaStreamWaitEvent(dma_stream, ev_main_ready, 0));
            }
            glm_host_kv_batch_dma_kernel<<<dim3(n_pages, n_glob_layers), dim3(256), 0, xfer_s>>>(
                d_glob_kv_ptrs, host_kv_dev_pool, d_pairs, host_page_stride,
                layer_b, main_b, scale_b, to_host ? 1u : 0u);
            GLM_TRY(cudaGetLastError());
            if (use_async_dma) {
                GLM_TRY(cudaEventRecord(ev_dma_done, dma_stream));
                GLM_TRY(cudaStreamWaitEvent(ln.stream, ev_dma_done, 0));
            }
            if (free_dpairs) {
                GLM_TRY(cudaStreamSynchronize(ln.stream));
                cudaFree(d_pairs);
            }
            return cudaSuccess;
        }
        for (uint32_t i = 0; i < n_pages; ++i) {
            GLM_TRY(copy_global_page_host_dma_fallback(pairs[i].x, pairs[i].y, to_host));
        }
        return cudaSuccess;
    }

    cudaError_t copy_global_page_host_dma(uint32_t phys_pg, uint32_t hslot, bool to_host) {
        const uint2 pr = make_uint2(phys_pg, hslot);
        return copy_global_pages_host_dma_batch(&pr, 1u, to_host);
    }

    cudaError_t copy_global_page_host_dma_fallback(uint32_t phys_pg, uint32_t hslot, bool to_host) {
        if (host_kv_pool == nullptr || host_page_stride == 0u || hslot >= host_kv_max_pages) {
            return cudaErrorInvalidValue;
        }
        GLM_TRY(cudaSetDevice(cuda_dev));
        uint8_t* hbase = host_kv_pool + static_cast<size_t>(hslot) * host_page_stride;
        size_t cur = 0u;
        const uint32_t kvd = kv_dim();
        const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        for (Layer& l : layers) {
            if (l.swa) continue;
            if (nvfp4_kv) {
                const size_t k4_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 64u;
                const size_t ksf_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 8u;
                const size_t v4_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 64u * 16u;
                const size_t vsf_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 8u * 16u;
                const auto xfer = [&](uint8_t* dptr, size_t nb) -> cudaError_t {
                    cudaError_t err = to_host
                        ? cudaMemcpyAsync(hbase + cur, dptr, nb, kind, ln.stream)
                        : cudaMemcpyAsync(dptr, hbase + cur, nb, kind, ln.stream);
                    cur += nb;
                    return err;
                };
                GLM_TRY(xfer(l.kv_k4 + phys_pg * k4_b, k4_b));
                GLM_TRY(xfer(l.kv_k_sf + phys_pg * ksf_b, ksf_b));
                GLM_TRY(xfer(l.kv_v4 + phys_pg * v4_b, v4_b));
                GLM_TRY(xfer(l.kv_v_sf + phys_pg * vsf_b, vsf_b));
            } else if (q4_kv) {
                const size_t k4_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 64u;
                const size_t ks_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 2u * sizeof(__half);
                const size_t v4_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 64u * 16u;
                const size_t vs_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 2u * 16u * sizeof(__half);
                const auto xfer = [&](uint8_t* dptr, size_t nb) -> cudaError_t {
                    cudaError_t err = to_host
                        ? cudaMemcpyAsync(hbase + cur, dptr, nb, kind, ln.stream)
                        : cudaMemcpyAsync(dptr, hbase + cur, nb, kind, ln.stream);
                    cur += nb;
                    return err;
                };
                GLM_TRY(xfer(l.kv_k4 + phys_pg * k4_b, k4_b));
                GLM_TRY(xfer(reinterpret_cast<uint8_t*>(l.kv_ks) + phys_pg * ks_b, ks_b));
                GLM_TRY(xfer(l.kv_v4 + phys_pg * v4_b, v4_b));
                GLM_TRY(xfer(reinterpret_cast<uint8_t*>(l.kv_vs) + phys_pg * vs_b, vs_b));
            } else if (fp8_kv) {
                const size_t b = static_cast<size_t>(GLM_PAGE_TOKENS) * kvd;
                if (to_host) {
                    GLM_TRY(cudaMemcpyAsync(hbase + cur, l.kv_k8 + phys_pg * b, b, kind, ln.stream));
                    cur += b;
                    GLM_TRY(cudaMemcpyAsync(hbase + cur, l.kv_v8 + phys_pg * b, b, kind, ln.stream));
                    cur += b;
                } else {
                    GLM_TRY(cudaMemcpyAsync(l.kv_k8 + phys_pg * b, hbase + cur, b, kind, ln.stream));
                    cur += b;
                    GLM_TRY(cudaMemcpyAsync(l.kv_v8 + phys_pg * b, hbase + cur, b, kind, ln.stream));
                    cur += b;
                }
            } else {
                const size_t b = static_cast<size_t>(GLM_PAGE_TOKENS) * kvd * sizeof(__half);
                uint8_t* dk = reinterpret_cast<uint8_t*>(l.kv_k + static_cast<size_t>(phys_pg) * GLM_PAGE_TOKENS * kvd);
                uint8_t* dv = reinterpret_cast<uint8_t*>(l.kv_v + static_cast<size_t>(phys_pg) * GLM_PAGE_TOKENS * kvd);
                if (to_host) {
                    GLM_TRY(cudaMemcpyAsync(hbase + cur, dk, b, kind, ln.stream));
                    cur += b;
                    GLM_TRY(cudaMemcpyAsync(hbase + cur, dv, b, kind, ln.stream));
                    cur += b;
                } else {
                    GLM_TRY(cudaMemcpyAsync(dk, hbase + cur, b, kind, ln.stream));
                    cur += b;
                    GLM_TRY(cudaMemcpyAsync(dv, hbase + cur, b, kind, ln.stream));
                    cur += b;
                }
            }
        }
        if (!host_kv_pinned) {
            GLM_TRY(cudaStreamSynchronize(ln.stream));
        }
        return cudaSuccess;
    }

    bool alloc_host_kv_slot(uint32_t& out_hslot) {
        if (host_kv_max_pages == 0u || host_kv_pool == nullptr) {
            return false;
        }
        if (!host_free_slots.empty()) {
            out_hslot = host_free_slots.back();
            host_free_slots.pop_back();
            return true;
        }
        // Evict oldest Tier-2 leaf (no Tier-2 children; Tier-1 cannot have children of a Tier-2 block).
        uint64_t best_h = 0;
        uint64_t best_t = UINT64_MAX;
        bool found = false;
        for (const auto& kv : tier2_blocks) {
            const Tier2RadixBlock& tb = kv.second;
            if (!has_tier2_child(tb.hash)) {
                if (!found || tb.last_tick < best_t) {
                    found = true;
                    best_t = tb.last_tick;
                    best_h = tb.hash;
                }
            }
        }
        if (!found) {
            return false;
        }
        out_hslot = tier2_blocks[best_h].host_slot;
        remove_radix_snap(best_h);
        tier2_blocks.erase(best_h);
        return true;
    }

    bool evict_one_radix_leaf(uint32_t& out_pg) {
        uint64_t best_hash = 0;
        uint64_t best_tick = UINT64_MAX;
        bool found = false;
        for (const auto& kv : radix_blocks) {
            const RadixBlock& b = kv.second;
            if (b.pin_children == 0u && b.phys_page < page_ref.size() && page_ref[b.phys_page] == 1u) {
                if (!found || b.last_tick < best_tick) {
                    found = true;
                    best_tick = b.last_tick;
                    best_hash = b.hash;
                }
            }
        }
        if (!found) {
            return false;
        }
        const RadixBlock victim = radix_blocks[best_hash];
        bool demoted_to_tier2 = false;
        if (host_kv_max_pages > 0u && host_kv_pool != nullptr
            && (tp == nullptr || tp->c1 == nullptr || tp->c1->host_kv_pool != nullptr)) {
            uint32_t hslot = 0u;
            if (alloc_host_kv_slot(hslot)) {
                if (copy_global_page_host_dma(victim.phys_page, hslot, true) == cudaSuccess) {
                    bool ok_tp = true;
                    if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
                        ok_tp = (tp->c1->copy_global_page_host_dma(victim.phys_page, hslot, true) == cudaSuccess);
                        cudaSetDevice(cuda_dev);
                    }
                    if (ok_tp) {
                        Tier2RadixBlock tb = {};
                        tb.hash = victim.hash;
                        tb.parent_hash = victim.parent_hash;
                        tb.block_idx = victim.block_idx;
                        tb.block_len = victim.block_len;
                        tb.host_slot = hslot;
                        tb.last_tick = victim.last_tick;
                        tier2_blocks[best_hash] = tb;
                        ++host_kv_evicted_pages;
                        demoted_to_tier2 = true;
                    } else {
                        host_free_slots.push_back(hslot);
                    }
                } else {
                    host_free_slots.push_back(hslot);
                }
            }
        }
        if (!demoted_to_tier2) {
            remove_radix_snap(best_hash);
        }
        if (victim.block_idx > 0u) {
            auto pit = radix_blocks.find(victim.parent_hash);
            if (pit != radix_blocks.end() && pit->second.pin_children > 0u) {
                pit->second.pin_children -= 1u;
            }
        }
        radix_blocks.erase(best_hash);
        out_pg = victim.phys_page;
        page_ref[out_pg] = 1u;
        if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
            tp->c1->page_ref[out_pg] = 1u;
        }
        return true;
    }

    bool alloc_phys_page(uint32_t& out_pg) {
        if (!free_pages.empty()) {
            out_pg = free_pages.back();
            free_pages.pop_back();
            page_ref[out_pg] = 1u;
            if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
                tp->c1->free_pages.pop_back();
                tp->c1->page_ref[out_pg] = 1u;
            }
            return true;
        }
        return evict_one_radix_leaf(out_pg);
    }

    void release_phys_page(uint32_t pg) {
        if (pg >= page_ref.size() || page_ref[pg] == 0u) {
            return;
        }
        page_ref[pg] -= 1u;
        if (tp != nullptr && tp->c1 != nullptr && this == tp->c0 && tp->c1->page_ref[pg] > 0u) {
            tp->c1->page_ref[pg] -= 1u;
        }
        if (page_ref[pg] == 0u) {
            free_pages.push_back(pg);
            if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
                tp->c1->free_pages.push_back(pg);
            }
        }
    }

    cudaError_t copy_global_page_on_shard(uint32_t dst_pg, uint32_t src_pg) {
        GLM_TRY(cudaSetDevice(cuda_dev));
        const uint32_t kvd = kv_dim();
        for (Layer& l : layers) {
            if (l.swa) continue;
            if (nvfp4_kv) {
                const size_t k4_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 64u;
                const size_t ksf_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 8u;
                const size_t v4_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 64u * 16u;
                const size_t vsf_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 8u * 16u;
                GLM_TRY(cudaMemcpyAsync(l.kv_k4 + dst_pg * k4_b, l.kv_k4 + src_pg * k4_b, k4_b, cudaMemcpyDeviceToDevice, ln.stream));
                GLM_TRY(cudaMemcpyAsync(l.kv_k_sf + dst_pg * ksf_b, l.kv_k_sf + src_pg * ksf_b, ksf_b, cudaMemcpyDeviceToDevice, ln.stream));
                GLM_TRY(cudaMemcpyAsync(l.kv_v4 + dst_pg * v4_b, l.kv_v4 + src_pg * v4_b, v4_b, cudaMemcpyDeviceToDevice, ln.stream));
                GLM_TRY(cudaMemcpyAsync(l.kv_v_sf + dst_pg * vsf_b, l.kv_v_sf + src_pg * vsf_b, vsf_b, cudaMemcpyDeviceToDevice, ln.stream));
            } else if (q4_kv) {
                const size_t k4_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 64u;
                const size_t ks_b = static_cast<size_t>(GLM_PAGE_TOKENS) * d.n_kv_heads * 2u * sizeof(__half);
                const size_t v4_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 64u * 16u;
                const size_t vs_b = static_cast<size_t>(GLM_PAGE_TILES) * d.n_kv_heads * 2u * 16u * sizeof(__half);
                GLM_TRY(cudaMemcpyAsync(l.kv_k4 + dst_pg * k4_b, l.kv_k4 + src_pg * k4_b, k4_b, cudaMemcpyDeviceToDevice, ln.stream));
                GLM_TRY(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(l.kv_ks) + dst_pg * ks_b, reinterpret_cast<const uint8_t*>(l.kv_ks) + src_pg * ks_b, ks_b, cudaMemcpyDeviceToDevice, ln.stream));
                GLM_TRY(cudaMemcpyAsync(l.kv_v4 + dst_pg * v4_b, l.kv_v4 + src_pg * v4_b, v4_b, cudaMemcpyDeviceToDevice, ln.stream));
                GLM_TRY(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(l.kv_vs) + dst_pg * vs_b, reinterpret_cast<const uint8_t*>(l.kv_vs) + src_pg * vs_b, vs_b, cudaMemcpyDeviceToDevice, ln.stream));
            } else if (fp8_kv) {
                const size_t b = static_cast<size_t>(GLM_PAGE_TOKENS) * kvd;
                GLM_TRY(cudaMemcpyAsync(l.kv_k8 + dst_pg * b, l.kv_k8 + src_pg * b, b, cudaMemcpyDeviceToDevice, ln.stream));
                GLM_TRY(cudaMemcpyAsync(l.kv_v8 + dst_pg * b, l.kv_v8 + src_pg * b, b, cudaMemcpyDeviceToDevice, ln.stream));
            } else {
                const size_t b = static_cast<size_t>(GLM_PAGE_TOKENS) * kvd * sizeof(__half);
                GLM_TRY(cudaMemcpyAsync(l.kv_k + dst_pg * GLM_PAGE_TOKENS * kvd, l.kv_k + src_pg * GLM_PAGE_TOKENS * kvd, b, cudaMemcpyDeviceToDevice, ln.stream));
                GLM_TRY(cudaMemcpyAsync(l.kv_v + dst_pg * GLM_PAGE_TOKENS * kvd, l.kv_v + src_pg * GLM_PAGE_TOKENS * kvd, b, cudaMemcpyDeviceToDevice, ln.stream));
            }
        }
        return cudaSuccess;
    }

    cudaError_t sync_page_table_span(uint32_t slot, uint32_t first_pg, uint32_t count) {
        if (count == 0u) return cudaSuccess;
        GLM_TRY(cudaSetDevice(cuda_dev));
        GLM_TRY(cudaMemcpyAsync(
            page_table + static_cast<uint64_t>(slot) * max_pages + first_pg,
            host_page_table.data() + static_cast<size_t>(slot) * max_pages + first_pg,
            static_cast<size_t>(count) * sizeof(uint32_t),
            cudaMemcpyHostToDevice,
            ln.stream));
        if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
            Ctx* w = tp->c1;
            memcpy(
                w->host_page_table.data() + static_cast<size_t>(slot) * max_pages + first_pg,
                host_page_table.data() + static_cast<size_t>(slot) * max_pages + first_pg,
                static_cast<size_t>(count) * sizeof(uint32_t));
            w->slot_pages[slot] = slot_pages[slot];
            GLM_TRY(cudaSetDevice(w->cuda_dev));
            GLM_TRY(cudaMemcpyAsync(
                w->page_table + static_cast<uint64_t>(slot) * max_pages + first_pg,
                w->host_page_table.data() + static_cast<size_t>(slot) * max_pages + first_pg,
                static_cast<size_t>(count) * sizeof(uint32_t),
                cudaMemcpyHostToDevice,
                w->ln.stream));
            GLM_TRY(cudaSetDevice(cuda_dev));
        }
        return cudaSuccess;
    }

    cudaError_t ensure_slot_pages(uint32_t slot, uint32_t needed_len) {
        if (!paged_swa) {
            return cudaSuccess;
        }
        const uint32_t needed_pages = (needed_len + GLM_PAGE_TOKENS - 1u) / GLM_PAGE_TOKENS;
        if (needed_pages > max_pages) {
            return cudaErrorInvalidValue;
        }
        std::vector<uint32_t>& sp = slot_pages[slot];
        // Copy-on-Write if upcoming writes land inside an already-mapped shared page (including exact 256-token rollback boundaries).
        const uint32_t write_pg_idx = slot_len[slot] / GLM_PAGE_TOKENS;
        if (write_pg_idx < sp.size()) {
            const uint32_t old_pg = sp[write_pg_idx];
            if (old_pg < page_ref.size() && page_ref[old_pg] > 1u) {
                uint32_t new_pg = 0u;
                if (!alloc_phys_page(new_pg)) {
                    return cudaErrorMemoryAllocation;
                }
                GLM_TRY(copy_global_page_on_shard(new_pg, old_pg));
                if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
                    GLM_TRY(tp->c1->copy_global_page_on_shard(new_pg, old_pg));
                    GLM_TRY(cudaSetDevice(cuda_dev));
                }
                release_phys_page(old_pg);
                sp[write_pg_idx] = new_pg;
                host_page_table[static_cast<size_t>(slot) * max_pages + write_pg_idx] = new_pg;
                GLM_TRY(sync_page_table_span(slot, write_pg_idx, 1u));
            }
        }
        if (needed_pages <= sp.size()) {
            return cudaSuccess;
        }
        const uint32_t add = needed_pages - static_cast<uint32_t>(sp.size());
        if (effective_free_pages() < add) {
            return cudaErrorMemoryAllocation;
        }
        const uint32_t first_new = static_cast<uint32_t>(sp.size());
        for (uint32_t i = 0; i < add; ++i) {
            uint32_t pg = 0u;
            if (!alloc_phys_page(pg)) {
                return cudaErrorMemoryAllocation;
            }
            sp.push_back(pg);
            host_page_table[static_cast<size_t>(slot) * max_pages + first_new + i] = pg;
        }
        return sync_page_table_span(slot, first_new, add);
    }

    void trim_slot_pages(uint32_t slot) {
        if (!paged_swa) {
            return;
        }
        const uint32_t keep_pages = (slot_len[slot] + GLM_PAGE_TOKENS - 1u) / GLM_PAGE_TOKENS;
        std::vector<uint32_t>& sp = slot_pages[slot];
        while (sp.size() > keep_pages) {
            const uint32_t pg = sp.back();
            sp.pop_back();
            release_phys_page(pg);
        }
        if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
            tp->c1->slot_pages[slot] = sp;
        }
    }

    void truncate_slot(uint32_t slot, uint32_t len) {
        if (len < slot_len[slot]) {
            slot_len[slot] = len;
        }
        trim_slot_pages(slot);
        if (slot == tree_slot) {
            tree_pending = 0;
        }
        if (tp != nullptr && tp->c1 != nullptr && this == tp->c0) {
            tp->c1->slot_len[slot] = slot_len[slot];
            if (slot == tree_slot) tp->c1->tree_pending = 0;
        }
    }
};

Ctx* as_ctx(uint64_t h) {
    return reinterpret_cast<Ctx*>(h);
}

VecArgs vec_base(const Ctx* c, const ActBufs& b, uint32_t k, bool act16) {
    VecArgs a = {};
    a.st = c->step;
    a.k = k;
    a.codes = b.codes;
    a.codes_hi = b.codes_hi;
    a.scale = b.scale;
    a.gsum = b.gsum;
    a.gsum64 = b.gsum64;
    a.code_stride = b.code_stride;
    a.gsum_stride = b.gsum_stride;
    a.act16 = act16 ? 1u : 0u;
    a.eps = c->d.eps;
    a.post_eps = c->d.post_eps;
    a.raw_seg = 1;
    return a;
}

uint32_t eff_mat_split(const Ctx* c, const Mat& m, uint32_t n_tok, bool fp4_pass) {
    // On Blackwell `mxf4nvf4`, `n_tok >= 48` 2D Warp-Tiled / TMA GEMM and `M <= 48` 6-Warp Intra-CTA
    // Split-K (`GLM_WMODE_NVFP4`) saturate all SMs with `k_split = 1`.
    // On non-Blackwell `G256` (`W4A8` INT8 Tensor Core across `sm_80..sm_90` and GGUF Q4_K),
    // 6-Warp Intra-CTA Split-K (`M <= 32`) + FMA SMEM-tiled GEMM (`M > 32`) ALSO run with `k_split = 1`,
    // eliminating 100% of global FP32 Split-K partial-sum writes and reads across decode, verify, batch, and prefill!
    static const bool intrak_on = env_u32("LOOPY_GLIMMER_INTRAK", 1u) != 0u;
    if (fp4_pass && c->d.d >= 2048u && (n_tok >= 48u || (intrak_on && m.wmode == GLM_WMODE_NVFP4))) {
        return 1u;
    }
    if (!fp4_pass && c->d.act16 == 0u && c->ln.fast_fma && c->d.d >= 2048u
        && m.wmode == GLM_WMODE_G256 && m.n_rt >= 64u
        && (intrak_on || (c->ln.tiled && n_tok > gemm_tiled_min()))) {
        return 1u;
    }
    return m.split;
}

bool can_screen_target_head(const Ctx* c, uint32_t hn_final) {
    if (c->head_sign_bits == nullptr || c->tp != nullptr || hn_final == 0u || hn_final > 256u || prof().on) {
        return false;
    }
    if (c->host_step.has_logit_mask != 0u) {
        return false;
    }
    if (c->pass_has_lora && c->lora_proj_present[GLM_LORA_HEAD]) {
        return false;
    }
    if (c->host_step.has_sampling != 0u) {
        for (uint32_t t = 0; t < hn_final; ++t) {
            if (c->host_step.sample_on[t] != 0u && c->host_step.sample_temp[t] > 0.0f) {
                const uint32_t tk = c->host_step.sample_top_k[t];
                const float mp = c->host_step.sample_min_p[t];
                if ((tk == 0u || tk > 2048u) && mp < 1e-3f) {
                    return false;
                }
            }
        }
    }
    return true;
}

cudaError_t launch_nvfp4_gemm_prequant(
    Ctx* c, const Mat& m, uint32_t n_t, float* out, uint64_t seg_stride, uint32_t split_ovr = 0u,
    int two_a_ovr = -1
) {
    const uint32_t fp4_two_w = (c->nvfp4_mode == 2u) ? 1u : 0u;
    const uint32_t fp4_two_a = two_a_ovr >= 0
        ? static_cast<uint32_t>(two_a_ovr)
        : ((c->nvfp4_mode == 3u) ? 0u : 1u);
    GlmNvfp4GemmArgs ga = {};
    ga.tiles = m.tiles;
    ga.host_tma_map = m.has_tma ? &m.tma_map : nullptr;
    ga.q1 = c->fp4_q1;
    ga.q2 = c->fp4_q2;
    ga.sf1 = c->fp4_sf1;
    ga.sf2 = c->fp4_sf2;
    ga.gscale = c->fp4_gscale;
    ga.usum = c->fp4_usum;
    ga.out = out;
    ga.out_seg_stride = seg_stride;
    ga.n_rt = m.n_rt;
    ga.n_groups = m.n_groups;
    ga.group_stride = c->act.gsum_stride;
    ga.k_split = split_ovr != 0u ? split_ovr : m.split;
    ga.n_tok = n_t;
    ga.out_stride = m.rows;
    ga.two_term_w = (m.wmode == GLM_WMODE_NVFP4) ? 0u : fp4_two_w;
    ga.two_term_a = fp4_two_a;
    ga.native_nvfp4 = (m.wmode == GLM_WMODE_NVFP4) ? 1u : 0u;
    const char* label = c->ln.tag != nullptr ? c->ln.tag : "nvfp4_gemm";
    c->ln.tag = nullptr;
    return prof_call(c->ln.stream, c->ln.pass, label, [&] { return glm_launch_nvfp4_gemm(c->ln.stream, c->ln.pdl, ga); });
}

cudaError_t run_nvfp4_mm(
    Ctx* c, const float* h_src, uint32_t k, const Mat& m, uint32_t n_t, float* out,
    uint64_t seg_stride, uint32_t split_ovr = 0u, int two_a_ovr = -1
) {
    const char* gemm_label = c->ln.tag != nullptr ? c->ln.tag : "nvfp4_mm";
    c->ln.tag = nullptr;
    const uint32_t fp4_two_a = two_a_ovr >= 0
        ? static_cast<uint32_t>(two_a_ovr)
        : ((c->nvfp4_mode == 3u) ? 0u : 1u);
    GlmNvfp4QuantArgs qa = {};
    qa.h_in = h_src;
    qa.q1 = c->fp4_q1;
    qa.q2 = c->fp4_q2;
    qa.sf1 = c->fp4_sf1;
    qa.sf2 = c->fp4_sf2;
    qa.gscale = c->fp4_gscale;
    qa.usum = (m.wmode == GLM_WMODE_NVFP4) ? nullptr : c->fp4_usum;
    qa.k = k;
    qa.n_groups = k / 256u;
    qa.group_stride = c->act.gsum_stride;
    qa.two_term = fp4_two_a;
    GLM_TRY(prof_call(c->ln.stream, c->ln.pass, "nvfp4_quant", [&] {
        return glm_launch_fast_quant_only_nvfp4(c->ln.stream, c->ln.pdl, n_t, qa);
    }));
    c->ln.tag = gemm_label;
    return launch_nvfp4_gemm_prequant(c, m, n_t, out, seg_stride, split_ovr, static_cast<int>(fp4_two_a));
}

cudaError_t run_fast_vec_nvfp4_ctx(
    Ctx* c, const VecArgs& v, uint32_t n_t, bool need_usum, int two_a_ovr = -1
) {
    const uint32_t fp4_two_a = two_a_ovr >= 0
        ? static_cast<uint32_t>(two_a_ovr)
        : ((c->nvfp4_mode == 3u) ? 0u : 1u);
    GlmFastVecNvfp4Args fa = {};
    fa.st = v.st;
    fa.res = v.res;
    fa.raw = v.raw;
    fa.post_gamma = v.post_gamma;
    fa.gamma = v.gamma;
    fa.cvec = v.cvec;
    fa.conv_dyn = v.conv_dyn;
    fa.conv_base = v.conv_base;
    fa.x_out = v.x_out;
    fa.tap_out_bf16 = v.tap_out_bf16;
    fa.h_out = v.h_out;
    fa.q1 = c->fp4_q1;
    fa.q2 = c->fp4_q2;
    fa.sf1 = c->fp4_sf1;
    fa.sf2 = c->fp4_sf2;
    fa.gscale = c->fp4_gscale;
    fa.usum = need_usum ? c->fp4_usum : nullptr;
    fa.raw_seg_stride = v.raw_seg_stride;
    fa.raw_seg = v.raw_seg;
    fa.raw_stride = v.raw_stride;
    fa.k = v.k;
    fa.n_groups = v.k / 256u;
    fa.group_stride = c->act.gsum_stride;
    fa.mode = v.mode;
    fa.tap_stride = v.tap_stride;
    fa.conv_kernel = v.conv_kernel;
    fa.conv_groups = v.conv_groups;
    fa.conv_gs = v.conv_gs;
    fa.conv_side = v.conv_side;
    fa.conv_block = v.conv_block;
    fa.two_term = fp4_two_a;
    fa.eps = v.eps;
    fa.post_eps = v.post_eps;
    fa.cvec_scale = v.cvec_scale;
    const char* label = c->ln.tag != nullptr ? c->ln.tag : "vec_nvfp4";
    c->ln.tag = nullptr;
    return prof_call(c->ln.stream, c->ln.pass, label, [&] {
        return glm_launch_fast_vec_nvfp4(c->ln.stream, c->ln.pdl, n_t, fa);
    });
}

cudaError_t enqueue_embed_stage(Ctx* c, uint32_t n, bool tree) {
    const GlmDesc& d = c->d;
    const Launcher& ln = c->ln;
    EmbedArgs e = {};
    e.st = c->step;
    e.embd = c->embd;
    e.out = c->x;
    e.row_bytes = c->embd_row_bytes;
    e.d = d.d;
    e.norm = 1;
    e.mode = c->embd_mode;
    e.eps = d.eps;
    snprintf(ln.pass, sizeof(ln.pass), tree ? "R%03u" : "T%03u", n);
    ln.tag = "embed";
    GLM_TRY(ln.run(glm_embed_kernel, dim3(n), dim3(kVecThreads), (kVecWarps + d.d) * sizeof(float), e));
    if (!tree) {
        EmbedOverrideArgs eo = {};
        eo.st = c->step;
        eo.src = c->embd_override;
        eo.dst = c->x;
        eo.d = d.d;
        ln.tag = "embed_ovr";
        GLM_TRY(ln.run(glm_embed_override_kernel, dim3(n), dim3(256), 0, eo));
    }
    return cudaSuccess;
}

cudaError_t enqueue_lora_proj(
    Ctx* c, uint32_t layer_slot, uint32_t proj_slot, const float* x_in, uint32_t in_cols,
    float* y_out, uint32_t out_rows, uint32_t out_off, uint32_t out_stride, uint32_t n_tok,
    bool use_head_ids = false
) {
    if (!c->pass_has_lora || c->n_loras == 0u || c->max_lora_rank == 0u
        || !c->lora_proj_present[proj_slot] || c->d_lora_table == nullptr
        || c->lora_tmp == nullptr || x_in == nullptr || n_tok == 0u) {
        return cudaSuccess;
    }
    const uint32_t layer_stride = c->d.n_layers + 1u;
    LoraDownArgs da = {};
    da.st = c->step;
    da.table = c->d_lora_table;
    da.x = x_in;
    da.tmp = c->lora_tmp;
    da.layer_stride = layer_stride;
    da.layer_slot = layer_slot;
    da.proj_slot = proj_slot;
    da.in_cols = in_cols;
    da.use_head_ids = use_head_ids ? 1u : 0u;
    c->ln.tag = "lora_dn";
    GLM_TRY(c->ln.run(
        glm_lora_down_bf16_kernel,
        dim3((c->max_lora_rank + 7u) / 8u, n_tok),
        dim3(256),
        0,
        da));

    LoraUpAddArgs ua = {};
    ua.st = c->step;
    ua.table = c->d_lora_table;
    ua.tmp = c->lora_tmp;
    ua.y = y_out;
    ua.layer_stride = layer_stride;
    ua.layer_slot = layer_slot;
    ua.proj_slot = proj_slot;
    ua.out_rows = out_rows;
    ua.out_off = out_off;
    ua.out_stride = out_stride;
    ua.use_head_ids = use_head_ids ? 1u : 0u;
    c->ln.tag = "lora_up";
    return c->ln.run(
        glm_lora_up_add_bf16_kernel,
        dim3((out_rows + 255u) / 256u, n_tok),
        dim3(256),
        0,
        ua);
}

cudaError_t enqueue_layer_pre_o(Ctx* c, uint32_t il, uint32_t n, bool tree, bool is_batch, bool fp4_pass) {
    const GlmDesc& d = c->d;
    const Launcher& ln = c->ln;
    const uint32_t q_dim = c->q_dim();
    const uint32_t kv_dim = c->kv_dim();
    const uint64_t mt = d.max_tok;
    const bool a16 = d.act16 != 0u;
    const bool need_lora_h = c->pass_has_lora && c->h_fp4_in != nullptr;
    const Layer& l = c->layers[il];
    const uint32_t qkvg_split = eff_mat_split(c, l.qkvg, n, fp4_pass);
    const uint32_t o_split = eff_mat_split(c, l.o, n, fp4_pass);

    VecArgs v = vec_base(c, c->act, d.d, a16);
    if (il == 0u) {
        v.res = c->x;
    } else {
        const Layer& pl = c->layers[il - 1u];
        v.res = c->f;
        v.raw = c->y_dn;
        v.raw_seg = c->tp != nullptr ? 1u : eff_mat_split(c, pl.down, n, fp4_pass);
        v.raw_seg_stride = mt * pl.down.rows;
        v.raw_stride = pl.down.rows;
        v.post_gamma = pl.post_ffn;
        v.cvec = pl.cvec;
        v.cvec_scale = d.cvec_scale;
        v.x_out = c->x;
    }
    const int slot = c->tap_slot(il);
    if (!c->pass_skip_taps && slot >= 0) {
        if (c->bf16_taps) {
            v.tap_out_bf16 = c->taps_bf16 + static_cast<uint64_t>(slot) * d.d;
        } else {
            v.tap_out = c->taps + static_cast<uint64_t>(slot) * d.d;
        }
        v.tap_stride = d.n_taps * d.d;
    }
    v.gamma = l.attn_norm;
    static const bool prefill_w4a8_on = env_u32("LOOPY_GLIMMER_PREFILL_W4A4", 0u) == 0u;
    const int attn_two_a = (c->nvfp4_mode != 3u || (!tree && !is_batch && n >= 32u && prefill_w4a8_on)) ? 1 : 0;
    ln.tag = "vec_in";
    if (fp4_pass && d.d <= 24576u && v.tap_out == nullptr) {
        v.h_out = need_lora_h ? c->h_fp4_in : nullptr;
        GLM_TRY(run_fast_vec_nvfp4_ctx(c, v, n, l.qkvg.wmode != GLM_WMODE_NVFP4, attn_two_a));
        ln.tag = "gemm_qkvg";
        GLM_TRY(launch_nvfp4_gemm_prequant(c, l.qkvg, n, c->y_qkvg, mt * l.qkvg.rows, qkvg_split, attn_two_a));
    } else {
        if (fp4_pass) {
            v.codes = nullptr;
            v.h_out = c->h_fp4_in;
        } else if (need_lora_h) {
            v.h_out = c->h_fp4_in;
        }
        GLM_TRY(ln.vec(v, n));
        ln.tag = "gemm_qkvg";
        if (fp4_pass) {
            GLM_TRY(run_nvfp4_mm(c, c->h_fp4_in, d.d, l.qkvg, n, c->y_qkvg, mt * l.qkvg.rows, qkvg_split, attn_two_a));
        } else {
            GLM_TRY(ln.gemm(l.qkvg, c->act, 0, n, c->y_qkvg, mt * l.qkvg.rows, qkvg_split));
        }
    }
    if (c->pass_has_lora) {
        GLM_TRY(enqueue_lora_proj(c, il, GLM_LORA_ATTN_Q, c->h_fp4_in, d.d, c->y_qkvg, q_dim, 0u, l.qkvg.rows, n));
        GLM_TRY(enqueue_lora_proj(c, il, GLM_LORA_ATTN_K, c->h_fp4_in, d.d, c->y_qkvg, kv_dim, q_dim, l.qkvg.rows, n));
        GLM_TRY(enqueue_lora_proj(c, il, GLM_LORA_ATTN_V, c->h_fp4_in, d.d, c->y_qkvg, kv_dim, q_dim + kv_dim, l.qkvg.rows, n));
        GLM_TRY(enqueue_lora_proj(c, il, GLM_LORA_ATTN_GATE, c->h_fp4_in, d.d, c->y_qkvg, q_dim, q_dim + 2u * kv_dim, l.qkvg.rows, n));
    }

    KvArgs kv = {};
    kv.st = c->step;
    kv.y = c->y_qkvg;
    kv.k_norm = l.k_norm;
    kv.freq = l.swa ? c->freq : nullptr;
    kv.kv_k = l.kv_k;
    kv.kv_v = l.kv_v;
    kv.kv_k8 = l.kv_k8;
    kv.kv_v8 = l.kv_v8;
    kv.kv_k4 = l.kv_k4;
    kv.kv_v4 = l.kv_v4;
    kv.kv_ks = l.kv_ks;
    kv.kv_vs = l.kv_vs;
    kv.kv_k_sf = l.kv_k_sf;
    kv.kv_v_sf = l.kv_v_sf;
    kv.page_table = (!c->paged_swa || l.swa) ? nullptr : c->page_table;
    kv.max_pages = (!c->paged_swa || l.swa) ? 0u : c->max_pages;
    kv.ring_tiles = (c->paged_swa && l.swa) ? c->swa_ring_tiles : 0u;
    kv.y_seg_stride = mt * l.qkvg.rows;
    kv.y_seg = qkvg_split;
    kv.y_stride = l.qkvg.rows;
    kv.k_off = q_dim;
    kv.v_off = q_dim + kv_dim;
    kv.n_kv_heads = d.n_kv_heads;
    kv.head_dim = d.head_dim;
    kv.neox = 0;
    kv.mma = 1;
    kv.eps = d.eps;
    if (tree) {
        kv.tree = c->tree;
        kv.node_k = l.node_k;
        kv.node_v = l.node_v;
    }
    ln.tag = "kv";
    GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, n), dim3(32), 0, kv));

    const bool has_ragged_fa2 = is_batch && c->host_step.n_fa2_tiles > 0u;
    const bool use_fast_tree_attn = c->fast_prefill && tree
        && n > 16u && d.head_dim == 128u && (d.n_heads / d.n_kv_heads) >= 8u;
    const bool use_fast_attn = c->fast_prefill && !tree && (!is_batch || has_ragged_fa2)
        && n >= 16u && d.head_dim == 128u && (d.n_heads / d.n_kv_heads) >= 8u;
    const bool use_fast_batch_attn = c->fast_prefill && !tree && is_batch && !has_ragged_fa2
        && d.head_dim == 128u && (d.n_heads / d.n_kv_heads) == 16u;
    if (use_fast_tree_attn) {
        // Keep `tree_splits` constant within each 4-state CUDA-Graph context bucket (`bits 46..47`):
        // - `< 512` (`bucket 0`): `tree_short_splits()` (`1` -> `0` `attn_part` writes, `0` merge launches!)
        // - `512 .. 4095` (`bucket 1`): `2` splits
        // - `4096 .. 8191` (`bucket 2`): `2` splits on SWA-2048, `4` splits on Global NoPE
        // - `>= 8192` (`bucket 3`): `2` splits on SWA-2048, `tree_global_splits()` (`16`) on Global NoPE
        const uint32_t n_tg_tree = (n + 15u) / 16u;
        const uint32_t n_hsub = ((d.n_heads / d.n_kv_heads) + 7u) / 8u;
        const uint64_t per_sp = static_cast<uint64_t>(n_tg_tree) * d.n_kv_heads * n_hsub * (128ull * 132ull);
        const uint32_t cap_sp = (c->attn_part_elems > 0ull && per_sp > 0ull)
            ? static_cast<uint32_t>(c->attn_part_elems / per_sp)
            : 8u;
        uint32_t want_sp = 2u;
        if (c->host_step.pos0 < 512u) {
            want_sp = tree_short_splits();
        } else if (c->host_step.pos0 < 4096u) {
            want_sp = 2u;
        } else if (c->host_step.pos0 < 8192u) {
            want_sp = l.swa ? 2u : 4u;
        } else {
            want_sp = l.swa ? 2u : tree_global_splits();
        }
        if (want_sp > cap_sp) want_sp = cap_sp;
        const uint32_t tree_splits = want_sp >= 1u ? want_sp : 1u;
        GlmFastTreeAttnArgs ta = {};
        ta.st = c->step;
        ta.tree = c->tree;
        ta.y = c->y_qkvg;
        ta.q_norm = l.q_norm;
        ta.freq = kv.freq;
        ta.kv_k = l.kv_k;
        ta.kv_v = l.kv_v;
        ta.kv_k8 = l.kv_k8;
        ta.kv_v8 = l.kv_v8;
        ta.kv_k4 = l.kv_k4;
        ta.kv_v4 = l.kv_v4;
        ta.kv_ks = l.kv_ks;
        ta.kv_vs = l.kv_vs;
        ta.kv_k_sf = l.kv_k_sf;
        ta.kv_v_sf = l.kv_v_sf;
        ta.node_k = l.node_k;
        ta.node_v = l.node_v;
        ta.page_table = kv.page_table;
        ta.max_pages = kv.max_pages;
        ta.ring_tiles = kv.ring_tiles;
        ta.part = c->attn_part;
        ta.out = c->attn_out;
        ta.y_seg_stride = kv.y_seg_stride;
        ta.y_seg = kv.y_seg;
        ta.y_stride = kv.y_stride;
        ta.q_off = 0;
        ta.gate_off = q_dim + 2u * kv_dim;
        ta.n_tok = n;
        ta.n_heads = d.n_heads;
        ta.n_kv_heads = d.n_kv_heads;
        ta.head_dim = d.head_dim;
        ta.window = l.swa ? d.window : 0u;
        ta.neox = 0;
        ta.n_split = tree_splits;
        ta.eps = d.eps;
        ta.kq_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
        GLM_TRY(prof_call(ln.stream, ln.pass, l.swa ? "tree_attn_swa" : "tree_attn_glob", [&] {
            return glm_launch_fast_tree_attn(ln.stream, ln.pdl, ta);
        }));
    } else if (use_fast_attn) {
        GlmFastPrefillAttnArgs fa = {};
        fa.st = c->step;
        fa.y = c->y_qkvg;
        fa.q_norm = l.q_norm;
        fa.freq = kv.freq;
        fa.kv_k = l.kv_k;
        fa.kv_v = l.kv_v;
        fa.kv_k8 = l.kv_k8;
        fa.kv_v8 = l.kv_v8;
        fa.kv_k4 = l.kv_k4;
        fa.kv_v4 = l.kv_v4;
        fa.kv_ks = l.kv_ks;
        fa.kv_vs = l.kv_vs;
        fa.kv_k_sf = l.kv_k_sf;
        fa.kv_v_sf = l.kv_v_sf;
        fa.page_table = kv.page_table;
        fa.max_pages = kv.max_pages;
        fa.ring_tiles = kv.ring_tiles;
        fa.fa2_tiles = has_ragged_fa2 ? c->step->fa2_tiles : nullptr;
        fa.n_fa2_tiles = has_ragged_fa2 ? c->host_step.n_fa2_tiles : 0u;
        uint32_t fa_splits = 1u;
        if (!l.swa && c->attn_part_elems > 0ull) {
            const uint32_t n_tg_fa = has_ragged_fa2 ? c->host_step.n_fa2_tiles : ((n + 15u) / 16u);
            const uint32_t n_hsub = ((d.n_heads / d.n_kv_heads) + 7u) / 8u;
            const uint32_t base_ctas = d.n_kv_heads * n_tg_fa * n_hsub;
            const bool long_prefill = !has_ragged_fa2 && c->host_step.pos0 >= 4096u;
            const bool ragged_split = has_ragged_fa2 && c->ragged_long_ctx && base_ctas < ln.n_sm;
            if (long_prefill || ragged_split) {
                const uint64_t per_sp =
                    static_cast<uint64_t>(n_tg_fa) * d.n_kv_heads * n_hsub * (128ull * 132ull);
                const uint32_t cap_sp = per_sp > 0ull
                    ? static_cast<uint32_t>(c->attn_part_elems / per_sp)
                    : 1u;
                const uint32_t target_ctas = ln.n_sm * 2u;
                uint32_t want_sp = base_ctas > 0u ? (target_ctas + base_ctas - 1u) / base_ctas : 1u;
                if (want_sp > 16u) want_sp = 16u;
                if (want_sp > cap_sp) want_sp = cap_sp;
                if (want_sp > 1u) fa_splits = want_sp;
            }
        }
        fa.part = fa_splits > 1u ? c->attn_part : nullptr;
        fa.n_split = fa_splits;
        fa.out = c->attn_out;
        fa.y_seg_stride = kv.y_seg_stride;
        fa.y_seg = kv.y_seg;
        fa.y_stride = kv.y_stride;
        fa.q_off = 0;
        fa.gate_off = q_dim + 2u * kv_dim;
        fa.n_tok = n;
        fa.n_heads = d.n_heads;
        fa.n_kv_heads = d.n_kv_heads;
        fa.head_dim = d.head_dim;
        fa.window = l.swa ? d.window : 0u;
        fa.neox = 0;
        fa.eps = d.eps;
        fa.kq_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
        GLM_TRY(prof_call(ln.stream, ln.pass, l.swa ? "fa2_swa" : "fa2_glob", [&] {
            return glm_launch_fast_prefill_attn(ln.stream, ln.pdl, fa);
        }));
    } else if (use_fast_batch_attn) {
        uint32_t ba_splits = 1u;
        if (!l.swa && c->ragged_long_ctx && c->attn_part_elems > 0ull) {
            const uint32_t base_ctas = d.n_kv_heads * n;
            if (base_ctas < ln.n_sm * 2u) {
                const uint64_t per_sp = static_cast<uint64_t>(n) * d.n_kv_heads * (16ull * 132ull);
                const uint32_t cap_sp = per_sp > 0ull
                    ? static_cast<uint32_t>(c->attn_part_elems / per_sp)
                    : 1u;
                uint32_t want_sp = base_ctas > 0u ? (ln.n_sm * 2u + base_ctas - 1u) / base_ctas : 1u;
                if (want_sp > 8u) want_sp = 8u;
                if (want_sp > cap_sp) want_sp = cap_sp;
                if (want_sp > 1u) ba_splits = want_sp;
            }
        }
        GlmFastBatchAttnArgs ba = {};
        ba.st = c->step;
        ba.y = c->y_qkvg;
        ba.q_norm = l.q_norm;
        ba.freq = kv.freq;
        ba.kv_k = l.kv_k;
        ba.kv_v = l.kv_v;
        ba.kv_k8 = l.kv_k8;
        ba.kv_v8 = l.kv_v8;
        ba.kv_k4 = l.kv_k4;
        ba.kv_v4 = l.kv_v4;
        ba.kv_ks = l.kv_ks;
        ba.kv_vs = l.kv_vs;
        ba.kv_k_sf = l.kv_k_sf;
        ba.kv_v_sf = l.kv_v_sf;
        ba.page_table = kv.page_table;
        ba.max_pages = kv.max_pages;
        ba.ring_tiles = kv.ring_tiles;
        ba.part = ba_splits > 1u ? c->attn_part : nullptr;
        ba.out = c->attn_out;
        ba.y_seg_stride = kv.y_seg_stride;
        ba.y_seg = kv.y_seg;
        ba.y_stride = kv.y_stride;
        ba.q_off = 0;
        ba.gate_off = q_dim + 2u * kv_dim;
        ba.n_tok = n;
        ba.n_heads = d.n_heads;
        ba.n_kv_heads = d.n_kv_heads;
        ba.head_dim = d.head_dim;
        ba.window = l.swa ? d.window : 0u;
        ba.neox = 0;
        ba.n_split = ba_splits;
        ba.eps = d.eps;
        ba.kq_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
        GLM_TRY(prof_call(ln.stream, ln.pass, l.swa ? "b_attn_swa" : "b_attn_glob", [&] {
            return glm_launch_fast_batch_attn(ln.stream, ln.pdl, ba);
        }));
    } else {
        AttnMmaArgs at = {};
        at.st = c->step;
        at.y = c->y_qkvg;
        at.q_norm = l.q_norm;
        at.freq = kv.freq;
        at.kv_k = l.kv_k;
        at.kv_v = l.kv_v;
        at.kv_k8 = l.kv_k8;
        at.kv_v8 = l.kv_v8;
        at.kv_k4 = l.kv_k4;
        at.kv_v4 = l.kv_v4;
        at.kv_ks = l.kv_ks;
        at.kv_vs = l.kv_vs;
        at.kv_k_sf = l.kv_k_sf;
        at.kv_v_sf = l.kv_v_sf;
        at.page_table = kv.page_table;
        at.max_pages = kv.max_pages;
        at.ring_tiles = kv.ring_tiles;
        at.part = c->attn_part;
        at.y_seg_stride = kv.y_seg_stride;
        at.y_seg = kv.y_seg;
        at.y_stride = kv.y_stride;
        at.q_off = 0;
        at.n_tok = n;
        at.causal = 1;
        at.neox = 0;
        at.n_heads = d.n_heads;
        at.n_kv_heads = d.n_kv_heads;
        at.head_dim = d.head_dim;
        at.window = l.swa ? d.window : 0u;
        at.eps = d.eps;
        at.kq_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
        if (tree) {
            at.tree = c->tree;
            at.node_k = l.node_k;
            at.node_v = l.node_v;
        }
        const uint64_t global_part_cap = (c->fast_prefill && d.kv_cap >= 4096u) ? c->attn_part_elems : 0ull;
        GLM_TRY(launch_attn(ln, l.swa ? "attn_local" : "attn_global", at, 1u, c->attn_out, q_dim + 2u * kv_dim, global_part_cap));
    }

    if (fp4_pass) {
        ln.tag = "gemm_o";
        GLM_TRY(run_nvfp4_mm(c, c->attn_out, q_dim, l.o, n, c->y_o, mt * l.o.rows, o_split, attn_two_a));
    } else {
        VecArgs vq = vec_base(c, c->act, q_dim, a16);
        vq.res = c->attn_out;
        ln.tag = "vec_attn";
        GLM_TRY(ln.vec(vq, n));
        ln.tag = "gemm_o";
        GLM_TRY(ln.gemm(l.o, c->act, 0, n, c->y_o, mt * l.o.rows, o_split));
    }
    if (c->pass_has_lora) {
        GLM_TRY(enqueue_lora_proj(c, il, GLM_LORA_ATTN_O, c->attn_out, q_dim, c->y_o, d.d, 0u, l.o.rows, n));
    }
    return cudaSuccess;
}

cudaError_t enqueue_layer_ffn_pre_down(Ctx* c, uint32_t il, uint32_t n, bool fp4_pass) {
    const GlmDesc& d = c->d;
    const Launcher& ln = c->ln;
    const uint64_t mt = d.max_tok;
    const bool a16 = d.act16 != 0u;
    const Layer& l = c->layers[il];
    const bool need_lora_h = c->pass_has_lora && c->h_fp4_in != nullptr;
    const uint32_t o_split = eff_mat_split(c, l.o, n, fp4_pass);
    const uint32_t gu_split = eff_mat_split(c, l.gu, n, fp4_pass);
    const uint32_t dn_split = eff_mat_split(c, l.down, n, fp4_pass);

    VecArgs vf = vec_base(c, c->act, d.d, a16);
    vf.res = c->x;
    vf.raw = c->y_o;
    vf.raw_seg = c->tp != nullptr ? 1u : o_split;
    vf.raw_seg_stride = mt * l.o.rows;
    vf.raw_stride = l.o.rows;
    vf.post_gamma = l.post_attn;
    vf.x_out = c->f;
    vf.gamma = l.ffn_norm;

    // Fused Paired Gate+Up+SwiGLU fast path across ALL `M = 1..512` on Blackwell sm_120a:
    // completely eliminates the 83.9 MB FP32 `y_gu` GDDR7 spill via L2-resident BF16 + 1-pass `amax_u32` quant!
    const int ffn_two_a = (c->nvfp4_mode == 3u) ? 0 : 1;
    if (fp4_pass && !c->pass_has_lora && d.d <= 24576u && d.ff <= 24576u
        && c->swiglu_bf16 != nullptr && c->fp4_amax != nullptr) {
        vf.h_out = nullptr;
        ln.tag = "vec_ffn_in";
        GLM_TRY(run_fast_vec_nvfp4_ctx(c, vf, n, l.gu.wmode != GLM_WMODE_NVFP4, ffn_two_a));
        const uint32_t fp4_two_w = (c->nvfp4_mode == 2u) ? 1u : 0u;
        GlmNvfp4SwigluArgs sa = {};
        sa.gu_tiles = l.gu.tiles;
        sa.host_tma_map = l.gu.has_tma ? &l.gu.tma_map : nullptr;
        sa.q1 = c->fp4_q1;
        sa.q2 = c->fp4_q2;
        sa.sf1 = c->fp4_sf1;
        sa.sf2 = c->fp4_sf2;
        sa.gscale = c->fp4_gscale;
        sa.usum = c->fp4_usum;
        sa.out = nullptr;
        sa.out_bf16 = c->swiglu_bf16;
        sa.amax_u32 = c->fp4_amax;
        sa.n_ff_rt = d.ff / 16u;
        sa.n_groups = l.gu.n_groups;
        sa.group_stride = c->act.gsum_stride;
        sa.n_tok = n;
        sa.ff_dim = d.ff;
        sa.two_term_w = (l.gu.wmode == GLM_WMODE_NVFP4) ? 0u : fp4_two_w;
        sa.two_term_a = static_cast<uint32_t>(ffn_two_a);
        sa.native_nvfp4 = (l.gu.wmode == GLM_WMODE_NVFP4) ? 1u : 0u;
        GLM_TRY(prof_call(ln.stream, ln.pass, "nvfp4_swiglu", [&] {
            return glm_launch_nvfp4_swiglu(ln.stream, ln.pdl, sa);
        }));
        GlmNvfp4QuantBf16Args qa = {};
        qa.h_bf16 = c->swiglu_bf16;
        qa.amax_u32 = c->fp4_amax;
        qa.q1 = c->fp4_q1;
        qa.q2 = c->fp4_q2;
        qa.sf1 = c->fp4_sf1;
        qa.sf2 = c->fp4_sf2;
        qa.gscale = c->fp4_gscale;
        qa.usum = (l.down.wmode == GLM_WMODE_NVFP4) ? nullptr : c->fp4_usum;
        qa.k = d.ff;
        qa.n_groups = d.ff / 256u;
        qa.group_stride = c->act.gsum_stride;
        qa.two_term = static_cast<uint32_t>(ffn_two_a);
        GLM_TRY(prof_call(ln.stream, ln.pass, "nvfp4_q_bf16", [&] {
            return glm_launch_quant_bf16_nvfp4(ln.stream, ln.pdl, n, qa);
        }));
        ln.tag = "gemm_down";
        GLM_TRY(launch_nvfp4_gemm_prequant(c, l.down, n, c->y_dn, mt * l.down.rows, dn_split, ffn_two_a));
        return cudaSuccess;
    }

    ln.tag = "vec_ffn_in";
    if (fp4_pass && d.d <= 24576u) {
        vf.h_out = need_lora_h ? c->h_fp4_in : nullptr;
        GLM_TRY(run_fast_vec_nvfp4_ctx(c, vf, n, l.gu.wmode != GLM_WMODE_NVFP4));
        ln.tag = "gemm_gu";
        GLM_TRY(launch_nvfp4_gemm_prequant(c, l.gu, n, c->y_gu, mt * l.gu.rows, gu_split));
    } else {
        if (fp4_pass) {
            vf.codes = nullptr;
            vf.h_out = c->h_fp4_in;
        } else if (need_lora_h) {
            vf.h_out = c->h_fp4_in;
        }
        GLM_TRY(ln.vec(vf, n));
        ln.tag = "gemm_gu";
        if (fp4_pass) {
            GLM_TRY(run_nvfp4_mm(c, c->h_fp4_in, d.d, l.gu, n, c->y_gu, mt * l.gu.rows, gu_split));
        } else {
            GLM_TRY(ln.gemm(l.gu, c->act, 0, n, c->y_gu, mt * l.gu.rows, gu_split));
        }
    }
    if (c->pass_has_lora) {
        GLM_TRY(enqueue_lora_proj(c, il, GLM_LORA_FFN_GATE, c->h_fp4_in, d.d, c->y_gu, d.ff, 0u, l.gu.rows, n));
        GLM_TRY(enqueue_lora_proj(c, il, GLM_LORA_FFN_UP, c->h_fp4_in, d.d, c->y_gu, d.ff, d.ff, l.gu.rows, n));
    }

    VecArgs vs = vec_base(c, c->act, d.ff, a16);
    vs.mode = 1;
    vs.raw = c->y_gu;
    vs.raw_seg = gu_split;
    vs.raw_seg_stride = mt * l.gu.rows;
    vs.raw_stride = l.gu.rows;
    ln.tag = "vec_swiglu";
    if (fp4_pass && d.ff <= 24576u) {
        vs.h_out = need_lora_h ? c->h_fp4_in : nullptr;
        GLM_TRY(run_fast_vec_nvfp4_ctx(c, vs, n, l.down.wmode != GLM_WMODE_NVFP4));
        ln.tag = "gemm_down";
        GLM_TRY(launch_nvfp4_gemm_prequant(c, l.down, n, c->y_dn, mt * l.down.rows, dn_split));
    } else {
        if (fp4_pass) {
            vs.codes = nullptr;
            vs.h_out = c->h_fp4_in;
        } else if (need_lora_h) {
            vs.h_out = c->h_fp4_in;
        }
        GLM_TRY(ln.vec(vs, n));
        ln.tag = "gemm_down";
        if (fp4_pass) {
            GLM_TRY(run_nvfp4_mm(c, c->h_fp4_in, d.ff, l.down, n, c->y_dn, mt * l.down.rows, dn_split));
        } else {
            GLM_TRY(ln.gemm(l.down, c->act, 0, n, c->y_dn, mt * l.down.rows, dn_split));
        }
    }
    if (c->pass_has_lora) {
        GLM_TRY(enqueue_lora_proj(c, il, GLM_LORA_FFN_DOWN, c->h_fp4_in, d.ff, c->y_dn, d.d, 0u, l.down.rows, n));
    }
    return cudaSuccess;
}

cudaError_t enqueue_final_norm_and_head(Ctx* c, uint32_t n, uint32_t head_mode, bool tree, bool fp4_pass) {
    const GlmDesc& d = c->d;
    const Launcher& ln = c->ln;
    const uint64_t mt = d.max_tok;
    const bool a16 = d.act16 != 0u;
    const uint32_t hn_final = (head_mode == GLM_HEAD_NONE || c->head.tiles == nullptr)
        ? 0u
        : (head_mode == GLM_HEAD_LAST ? 1u : n);
    const bool head_fp4_ok = c->head.wmode == GLM_WMODE_G256 || c->head.wmode == GLM_WMODE_NVFP4;
    const bool head_tree_ok = !tree || c->head.wmode == GLM_WMODE_NVFP4;
    const bool fp4_head = c->use_nvfp4 && head_fp4_ok && head_tree_ok && !a16
        && hn_final >= nvfp4_min_tok(c->head.wmode == GLM_WMODE_NVFP4);
    const uint32_t off = head_mode == GLM_HEAD_LAST ? n - 1u : 0u;

    VecArgs v = vec_base(c, c->act, d.d, a16);
    if (d.n_layers == 0u) {
        v.res = c->x;
    } else {
        const Layer& pl = c->layers[d.n_layers - 1u];
        v.res = c->f;
        v.raw = c->y_dn;
        v.raw_seg = c->tp != nullptr ? 1u : eff_mat_split(c, pl.down, n, fp4_pass);
        v.raw_seg_stride = mt * pl.down.rows;
        v.raw_stride = pl.down.rows;
        v.post_gamma = pl.post_ffn;
        v.cvec = pl.cvec;
        v.cvec_scale = d.cvec_scale;
        v.x_out = c->x;
    }
    const int slot = c->tap_slot(d.n_layers);
    if (!c->pass_skip_taps && slot >= 0) {
        if (c->bf16_taps) {
            v.tap_out_bf16 = c->taps_bf16 + static_cast<uint64_t>(slot) * d.d;
        } else {
            v.tap_out = c->taps + static_cast<uint64_t>(slot) * d.d;
        }
        v.tap_stride = d.n_taps * d.d;
    }
    v.gamma = c->out_norm;
    v.h_out = c->hidden;

    const bool dynamic_last = (head_mode == GLM_HEAD_LAST && n > 1u && c->decide_hidden != nullptr);
    const bool fused_head_q = fp4_head && !dynamic_last && hn_final == n && off == 0u
        && d.d <= 24576u && v.tap_out == nullptr;
    if (fused_head_q) {
        GLM_TRY(run_fast_vec_nvfp4_ctx(c, v, n, c->head.wmode != GLM_WMODE_NVFP4));
    } else {
        if (hn_final == 0u || fp4_head || dynamic_last) {
            v.codes = nullptr;
        }
        ln.tag = "vec_in";
        GLM_TRY(ln.vec(v, n));
    }

    if (hn_final == 0u) {
        return cudaSuccess;
    }
    const float* head_h_src = c->hidden + static_cast<uint64_t>(off) * d.d;
    if (dynamic_last) {
        GatherLastHiddenArgs gh = {};
        gh.st = c->step;
        gh.src = c->hidden;
        gh.dst = c->decide_hidden;
        gh.d = d.d;
        ln.tag = "gather_last";
        GLM_TRY(ln.run(glm_gather_last_hidden_kernel, dim3(1), dim3(256), 0, gh));
        head_h_src = c->decide_hidden;
    }
    ln.tag = "gemm_head";
    if (c->pass_screen_head) {
        const uint32_t want_kt = hn_final <= 64u ? 1024u : (hn_final <= 128u ? 1536u : 2048u);
        const uint32_t k_tiles = c->head.n_rt < want_kt ? c->head.n_rt : want_kt;
        if (fp4_head && !fused_head_q) {
            GlmNvfp4QuantArgs qa = {};
            qa.h_in = head_h_src;
            qa.q1 = c->fp4_q1;
            qa.q2 = c->fp4_q2;
            qa.sf1 = c->fp4_sf1;
            qa.sf2 = c->fp4_sf2;
            qa.gscale = c->fp4_gscale;
            qa.usum = (c->head.wmode == GLM_WMODE_NVFP4) ? nullptr : c->fp4_usum;
            qa.k = d.d;
            qa.n_groups = d.d / 256u;
            qa.group_stride = c->act.gsum_stride;
            qa.two_term = (c->nvfp4_mode == 3u) ? 0u : 1u;
            GLM_TRY(prof_call(ln.stream, ln.pass, "head_fp4_q", [&] {
                return glm_launch_fast_quant_only_nvfp4(ln.stream, ln.pdl, hn_final, qa);
            }));
        }
        const uint32_t s8_off = (!fp4_head && !dynamic_last) ? off : 0u;
        GlmHeadSignScreenArgs sc = {};
        sc.h_in = head_h_src;
        sc.codes = c->act.codes + static_cast<uint64_t>(s8_off) * c->act.code_stride;
        sc.act_scale = c->act.scale + s8_off;
        sc.gsum = fp4_head ? nullptr : (c->act.gsum + static_cast<uint64_t>(s8_off) * c->act.gsum_stride);
        sc.sign_bits = c->head_sign_bits;
        sc.sign_scales = c->head_sign_scales;
        sc.base_row_map = nullptr;
        sc.tile_scores = c->head_tile_scores;
        sc.sel_tiles = c->head_sel_tiles;
        sc.sel_row_map = c->head_sel_row_map;
        sc.n_tok = hn_final;
        sc.k = d.d;
        sc.code_stride = c->act.code_stride;
        sc.gsum_stride = c->act.gsum_stride;
        sc.n_rt = c->head.n_rt;
        sc.n_groups = c->head.n_groups;
        sc.k_tiles = k_tiles;
        sc.codes_ready = (!fp4_head && !dynamic_last) ? 1u : 0u;
        GLM_TRY(prof_call(ln.stream, ln.pass, "head_screen", [&] {
            return glm_launch_head_sign_screen(ln.stream, ln.pdl, sc);
        }));

        GlmHeadIndexedGemmArgs ig = {};
        ig.tiles = c->head.tiles;
        ig.sel_tiles = c->head_sel_tiles;
        ig.q1 = c->fp4_q1;
        ig.q2 = c->fp4_q2;
        ig.sf1 = c->fp4_sf1;
        ig.sf2 = c->fp4_sf2;
        ig.gscale = c->fp4_gscale;
        ig.usum = c->fp4_usum;
        ig.codes = sc.codes;
        ig.act_scale = sc.act_scale;
        ig.gsum = sc.gsum;
        ig.out = c->y_head;
        ig.n_tok = hn_final;
        ig.k_tiles = k_tiles;
        ig.n_groups = c->head.n_groups;
        ig.group_stride = c->act.gsum_stride;
        ig.code_stride = c->act.code_stride;
        ig.wmode = c->head.wmode;
        ig.use_nvfp4_act = fp4_head ? 1u : 0u;
        ig.two_term_w = (c->head.wmode == GLM_WMODE_NVFP4) ? 0u : ((c->nvfp4_mode == 2u) ? 1u : 0u);
        ig.two_term_a = (c->nvfp4_mode == 3u) ? 0u : 1u;
        GLM_TRY(prof_call(ln.stream, ln.pass, "head_idx_gemm", [&] {
            return glm_launch_head_indexed_gemm(ln.stream, ln.pdl, ig);
        }));

        ln.tag = "argmax";
        ArgmaxArgs am = {};
        am.st = c->step;
        am.y = c->y_head;
        am.row_map = c->head_sel_row_map;
        am.logit_masks = c->logit_masks;
        am.mask_stride = c->mask_stride;
        am.n_rows = k_tiles * 16u;
        am.y_stride = k_tiles * 16u;
        am.logit_scale = d.logit_scale;
        am.softcap = d.softcap;
        return ln.run(glm_argmax_kernel, dim3(hn_final), dim3(1024), 0, am);
    }
    if (fused_head_q) {
        GLM_TRY(launch_nvfp4_gemm_prequant(c, c->head, hn_final, c->y_head, mt * c->head.rows));
    } else if (fp4_head) {
        GLM_TRY(run_nvfp4_mm(c, head_h_src, d.d, c->head, hn_final, c->y_head, mt * c->head.rows));
    } else if (dynamic_last) {
        VecArgs vh = vec_base(c, c->act, d.d, a16);
        vh.res = head_h_src;
        ln.tag = "head_vec";
        GLM_TRY(ln.vec(vh, 1u));
        ln.tag = "gemm_head";
        GLM_TRY(ln.gemm(c->head, c->act, 0u, 1u, c->y_head, mt * c->head.rows));
    } else {
        GLM_TRY(ln.gemm(c->head, c->act, off, hn_final, c->y_head, mt * c->head.rows));
    }
    if (c->pass_has_lora) {
        GLM_TRY(enqueue_lora_proj(
            c, d.n_layers, GLM_LORA_HEAD, head_h_src,
            d.d, c->y_head, d.vocab, 0u, c->head.rows, hn_final, true));
    }
    ln.tag = "argmax";
    ArgmaxArgs am = {};
    am.st = c->step;
    am.y = c->y_head;
    am.row_map = nullptr;
    am.logit_masks = c->logit_masks;
    am.mask_stride = c->mask_stride;
    am.n_rows = d.vocab;
    am.y_stride = c->head.rows;
    am.logit_scale = d.logit_scale;
    am.softcap = d.softcap;
    return ln.run(glm_argmax_kernel, dim3(hn_final), dim3(1024), 0, am);
}

cudaError_t fork_async_dfl_inject(Ctx* c, uint32_t n);
cudaError_t join_async_dfl_inject(Ctx* c);

// Single-GPU forward pass of `n` tokens.
cudaError_t record_forward(Ctx* c, uint32_t n, uint32_t head_mode, bool tree = false, bool is_batch = false) {
    const bool tree_fp4_ok = !tree || c->has_native_nvfp4;
    const bool fp4_pass = c->use_nvfp4 && c->all_fp4_capable && tree_fp4_ok && c->d.act16 == 0u
        && n >= nvfp4_min_tok(c->has_native_nvfp4);
    const bool fork_dfl = c->pass_async_dfl && !tree && !is_batch && c->attached_dfl != nullptr
        && c->d.n_taps > 0u && c->max_tap_layer < c->d.n_layers;
    GLM_TRY(enqueue_embed_stage(c, n, tree));
    for (uint32_t il = 0; il < c->d.n_layers; ++il) {
        GLM_TRY(enqueue_layer_pre_o(c, il, n, tree, is_batch, fp4_pass));
        if (fork_dfl && il == c->max_tap_layer) {
            // All 5 tap slots [0, 12, 24, 36, 48] are written at Layer 48's `vec_in`;
            // fork `dflash.fc + norm + 5L kv_proj` onto Stream 2 concurrently with Layer 48 FFN + Layers 49..51!
            GLM_TRY(fork_async_dfl_inject(c, n));
        }
        GLM_TRY(enqueue_layer_ffn_pre_down(c, il, n, fp4_pass));
    }
    GLM_TRY(enqueue_final_norm_and_head(c, n, head_mode, tree, fp4_pass));
    if (fork_dfl) {
        GLM_TRY(join_async_dfl_inject(c));
    }
    return cudaSuccess;
}

// Event-driven Dual-GPU Zero-NCCL TP=2 forward pass (zero spinlocks, zero worker-thread races).
cudaError_t run_forward_tp2(Ctx* c0, uint32_t n, uint32_t head_mode, bool tree, bool is_batch) {
    Tp2Coord* tp = c0->tp;
    Ctx* c1 = tp->c1;
    memcpy(&c1->host_step, &c0->host_step, offsetof(GlmStep, out_tok));
    if (tree) {
        memcpy(&c1->host_tree, &c0->host_tree, sizeof(GlmTree));
    }

    GLM_TRY(cudaSetDevice(c0->cuda_dev));
    GLM_TRY(c0->h2d_ring.upload(c0->step, &c0->host_step, offsetof(GlmStep, out_tok), c0->ln.stream));
    if (tree) {
        GLM_TRY(c0->h2d_ring.upload(c0->tree, &c0->host_tree, sizeof(GlmTree), c0->ln.stream));
    }
    GLM_TRY(enqueue_embed_stage(c0, n, tree));

    GLM_TRY(cudaSetDevice(c1->cuda_dev));
    GLM_TRY(c1->h2d_ring.upload(c1->step, &c1->host_step, offsetof(GlmStep, out_tok), c1->ln.stream));
    if (tree) {
        GLM_TRY(c1->h2d_ring.upload(c1->tree, &c1->host_tree, sizeof(GlmTree), c1->ln.stream));
    }
    GLM_TRY(enqueue_embed_stage(c1, n, tree));

    const bool fp4_0 = c0->use_nvfp4 && c0->all_fp4_capable && (!tree || c0->has_native_nvfp4)
        && c0->d.act16 == 0u && !prof().on && n >= nvfp4_min_tok(c0->has_native_nvfp4);
    const bool fp4_1 = c1->use_nvfp4 && c1->all_fp4_capable && (!tree || c1->has_native_nvfp4)
        && c1->d.act16 == 0u && !prof().on && n >= nvfp4_min_tok(c1->has_native_nvfp4);
    const uint32_t total_floats = n * c0->d.d;
    const uint64_t seg_stride = static_cast<uint64_t>(c0->d.max_tok) * c0->d.d;
    uint32_t ar_step = 0u;

    const auto do_allreduce = [&](float* raw0, uint32_t seg0, float* raw1, uint32_t seg1) -> cudaError_t {
        const uint32_t slot = ar_step & 3u;
        if (ar_step >= 4u) {
            GLM_TRY(cudaSetDevice(c0->cuda_dev));
            GLM_TRY(cudaStreamWaitEvent(c0->ln.stream, tp->ev_done[1][ar_step - 4u], 0));
            GLM_TRY(cudaSetDevice(c1->cuda_dev));
            GLM_TRY(cudaStreamWaitEvent(c1->ln.stream, tp->ev_done[0][ar_step - 4u], 0));
        }
        GLM_TRY(cudaSetDevice(c0->cuda_dev));
        GLM_TRY(glm_launch_tp2_publish(c0->ln.stream, raw0, tp->ring_view[0][0][slot], seg_stride, seg0, total_floats));
        GLM_TRY(cudaEventRecord(tp->ev_pub[0][ar_step], c0->ln.stream));

        GLM_TRY(cudaSetDevice(c1->cuda_dev));
        GLM_TRY(glm_launch_tp2_publish(c1->ln.stream, raw1, tp->ring_view[1][1][slot], seg_stride, seg1, total_floats));
        GLM_TRY(cudaEventRecord(tp->ev_pub[1][ar_step], c1->ln.stream));

        GLM_TRY(cudaSetDevice(c0->cuda_dev));
        GLM_TRY(cudaStreamWaitEvent(c0->ln.stream, tp->ev_pub[1][ar_step], 0));
        GLM_TRY(glm_launch_tp2_reduce(c0->ln.stream, tp->ring_view[0][0][slot], tp->ring_view[0][1][slot], raw0, total_floats));
        GLM_TRY(cudaEventRecord(tp->ev_done[0][ar_step], c0->ln.stream));

        GLM_TRY(cudaSetDevice(c1->cuda_dev));
        GLM_TRY(cudaStreamWaitEvent(c1->ln.stream, tp->ev_pub[0][ar_step], 0));
        GLM_TRY(glm_launch_tp2_reduce(c1->ln.stream, tp->ring_view[1][1][slot], tp->ring_view[1][0][slot], raw1, total_floats));
        GLM_TRY(cudaEventRecord(tp->ev_done[1][ar_step], c1->ln.stream));

        ++ar_step;
        return cudaSuccess;
    };

    for (uint32_t il = 0; il < c0->d.n_layers; ++il) {
        GLM_TRY(cudaSetDevice(c0->cuda_dev));
        GLM_TRY(enqueue_layer_pre_o(c0, il, n, tree, is_batch, fp4_0));
        GLM_TRY(cudaSetDevice(c1->cuda_dev));
        GLM_TRY(enqueue_layer_pre_o(c1, il, n, tree, is_batch, fp4_1));
        GLM_TRY(do_allreduce(
            c0->y_o, eff_mat_split(c0, c0->layers[il].o, n, fp4_0),
            c1->y_o, eff_mat_split(c1, c1->layers[il].o, n, fp4_1)));

        GLM_TRY(cudaSetDevice(c0->cuda_dev));
        GLM_TRY(enqueue_layer_ffn_pre_down(c0, il, n, fp4_0));
        GLM_TRY(cudaSetDevice(c1->cuda_dev));
        GLM_TRY(enqueue_layer_ffn_pre_down(c1, il, n, fp4_1));
        GLM_TRY(do_allreduce(
            c0->y_dn, eff_mat_split(c0, c0->layers[il].down, n, fp4_0),
            c1->y_dn, eff_mat_split(c1, c1->layers[il].down, n, fp4_1)));
    }

    GLM_TRY(cudaSetDevice(c0->cuda_dev));
    GLM_TRY(enqueue_final_norm_and_head(c0, n, head_mode, tree, fp4_0));

    GLM_TRY(cudaSetDevice(c1->cuda_dev));
    GLM_TRY(enqueue_final_norm_and_head(c1, n, GLM_HEAD_NONE, tree, fp4_1));
    GLM_TRY(cudaEventRecord(tp->ev_done[1][ar_step], c1->ln.stream));

    GLM_TRY(cudaSetDevice(c0->cuda_dev));
    GLM_TRY(cudaStreamWaitEvent(c0->ln.stream, tp->ev_done[1][ar_step], 0));
    return cudaSuccess;
}

// Commits the accepted path of the last tree pass: cache rows of every layer and the tap rows.
cudaError_t record_tree_commit(Ctx* c) {
    const GlmDesc& d = c->d;
    const Launcher& ln = c->ln;
    snprintf(ln.pass, sizeof(ln.pass), "C%03u", 0u);
    for (const Layer& l : c->layers) {
        TreeCommitArgs a = {};
        a.st = c->step;
        a.tree = c->tree;
        a.node_k = l.node_k;
        a.node_v = l.node_v;
        a.kv_k = l.kv_k;
        a.kv_v = l.kv_v;
        a.kv_k8 = l.kv_k8;
        a.kv_v8 = l.kv_v8;
        a.kv_k4 = l.kv_k4;
        a.kv_v4 = l.kv_v4;
        a.kv_ks = l.kv_ks;
        a.kv_vs = l.kv_vs;
        a.kv_k_sf = l.kv_k_sf;
        a.kv_v_sf = l.kv_v_sf;
        a.page_table = (!c->paged_swa || l.swa) ? nullptr : c->page_table;
        a.max_pages = (!c->paged_swa || l.swa) ? 0u : c->max_pages;
        a.ring_tiles = (c->paged_swa && l.swa) ? c->swa_ring_tiles : 0u;
        a.n_kv_heads = d.n_kv_heads;
        a.head_dim = d.head_dim;
        ln.tag = "tree_commit";
        GLM_TRY(ln.run(glm_tree_commit_kernel, dim3(d.n_kv_heads), dim3(256), 0, a));
    }
    if (d.n_taps != 0u) {
        TreeRowsArgs r = {};
        r.tree = c->tree;
        r.rows = c->bf16_taps ? nullptr : c->taps;
        r.rows_bf16 = c->bf16_taps ? c->taps_bf16 : nullptr;
        r.stride = d.n_taps * d.d;
        ln.tag = "tree_taps";
        GLM_TRY(ln.run(glm_tree_rows_kernel, dim3(1), dim3(1024), 0, r));
    }
    return cudaSuccess;
}

void destroy_tp2(Tp2Coord* tp) {
    if (tp == nullptr) return;
    for (int r = 0; r < 2; ++r) {
        const int dev = r == 0 ? tp->c0->cuda_dev : tp->c1->cuda_dev;
        cudaSetDevice(dev);
        for (uint32_t st = 0; st < kMaxTp2Steps; ++st) {
            if (tp->ev_pub[r][st] != nullptr) cudaEventDestroy(tp->ev_pub[r][st]);
            if (tp->ev_done[r][st] != nullptr) cudaEventDestroy(tp->ev_done[r][st]);
        }
        for (int s = 0; s < 4; ++s) {
            if (tp->host_mapped_ring) {
                if (tp->ring_host[r][s] != nullptr) cudaFreeHost(tp->ring_host[r][s]);
            } else {
                if (tp->ring_dev[r][s] != nullptr) cudaFree(tp->ring_dev[r][s]);
            }
        }
    }
    cudaSetDevice(tp->c0->cuda_dev);
    if (tp->c1 != nullptr) {
        tp->c1->tp = nullptr;
    }
    delete tp;
}

// ---- drafter ----

struct DflLayer {
    Mat qkv, o, gu, down;
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* attn_conv_base = nullptr;
    float* ffn_conv_base = nullptr;
    uint16_t* attn_conv_proj = nullptr;
    uint16_t* ffn_conv_proj = nullptr;
    __half* ctx_k = nullptr;
    __half* ctx_v = nullptr;
    uint8_t* ctx_k8 = nullptr;
    uint8_t* ctx_v8 = nullptr;
};

struct Dfl {
    GlmDflDesc d = {};
    Ctx* target = nullptr;
    Arena arena;
    Arena shortlist_arena;
    Launcher ln;
    cudaStream_t inject_stream = nullptr;
    cudaEvent_t ev_tap_ready = nullptr;
    cudaEvent_t ev_inject_done = nullptr;
    bool async_injected_valid = false;
    uint32_t async_injected_slot = 0;
    uint32_t async_injected_pos0 = 0;
    uint32_t async_injected_n = 0;
    bool finalized = false;
    bool all_fp4_capable = true;
    bool has_native_nvfp4 = false;
    bool use_nvfp4 = false;
    bool fp8_ctx_kv = false;
    std::vector<DflLayer> layers;
    Mat fc, kv_all;
    Mat short_head = {};
    uint32_t* short_map = nullptr;
    uint2* fp4_q1 = nullptr;
    uint2* fp4_q2 = nullptr;
    uint32_t* fp4_sf1 = nullptr;
    uint32_t* fp4_sf2 = nullptr;
    float* fp4_gscale = nullptr;
    float* fp4_usum = nullptr;
    float* swiglu_buf = nullptr;
    uint16_t* swiglu_bf16 = nullptr;
    uint32_t* fp4_amax = nullptr;
    float* enc_norm = nullptr;
    float* out_norm = nullptr;
    float* wide = nullptr;  // [max_tok][n_taps * d] vector kernel working values
    uint32_t smem_max = kVecSmemMax;  // longest vector kept in shared memory
    uint16_t* sel_hidden = nullptr;
    uint16_t* sel_prev = nullptr;
    uint16_t* sel_next = nullptr;
    float* freq = nullptr;  // rotate-half RoPE frequencies [head_dim / 2]
    ActBufs act;
    float* x = nullptr;
    float* f = nullptr;
    float* hbuf_a = nullptr;
    float* hbuf_b = nullptr;
    float* dyn_a = nullptr;
    float* dyn_f = nullptr;
    float* attn_out = nullptr;
    float* attn_part = nullptr;
    uint64_t attn_part_elems = 0ull;
    bool ragged_long_ctx = false;
    float* hidden = nullptr;
    float* y_fc = nullptr;
    float* y_kv = nullptr;
    float* y_qkv = nullptr;
    float* y_o = nullptr;
    float* y_gu = nullptr;
    float* y_dn = nullptr;
    float* y_head = nullptr;
    float* gate = nullptr;
    uint32_t* cand = nullptr;
    float* unary = nullptr;
    float* scores = nullptr;
    uint32_t* dspark_ids = nullptr;
    float* dspark_surv = nullptr;
    float* head_tile_scores = nullptr;
    uint32_t* head_sel_tiles = nullptr;
    uint32_t* head_sel_row_map = nullptr;
    bool last_skipped_row0 = false;
    GlmStep* step = nullptr;
    PinnedBox<GlmStep> pinned_step_box;
    GlmStep& host_step = *pinned_step_box.ptr;
    PinnedByteRing h2d_ring{512u * 1024u};
    uint32_t max_slots = 1;
    uint32_t ring_tiles = 0;
    uint32_t slot_ctx[GLM_MAX_SLOTS] = {};
    uint32_t max_tok = 0;   // largest inject pass (the target's max_tok)
    uint32_t last_block = 0;
    // Mapped portable pinned host copy of the last draft's candidates, selector scores, and DSpark prefix survival.
    GlmRingKvLayerPtrs* d_dfl_kv_ptrs = nullptr;
    PinnedArray<uint32_t> pinned_cand_box{kMaxBatchDraft * GLM_MAX_TOPK};
    uint32_t* host_cand = pinned_cand_box.ptr;
    PinnedArray<float> pinned_scores_box{kMaxBatchDraft * GLM_MAX_TOPK * GLM_MAX_TOPK};
    float* host_scores = pinned_scores_box.ptr;
    PinnedArray<uint32_t> pinned_dspark_ids_box{GLM_MAX_SLOTS * GLM_MAX_BLOCK};
    uint32_t* host_dspark_ids = pinned_dspark_ids_box.ptr;
    PinnedArray<float> pinned_dspark_surv_box{GLM_MAX_SLOTS * GLM_MAX_BLOCK};
    float* host_dspark_surv = pinned_dspark_surv_box.ptr;
    std::map<uint64_t, cudaGraphExec_t> graphs;

    uint32_t q_dim() const { return d.n_heads * d.head_dim; }
    uint32_t kv_dim() const { return d.n_kv_heads * d.head_dim; }
    uint32_t proj() const { return 2u * d.conv_kernel * (d.d / d.conv_group); }
};

Dfl* as_dfl(uint64_t h) {
    return reinterpret_cast<Dfl*>(h);
}

VecArgs dfl_vec(const Dfl* f, uint32_t k) {
    VecArgs a = {};
    a.k = k;
    a.codes = f->act.codes;
    a.codes_hi = f->act.codes_hi;
    a.scale = f->act.scale;
    a.gsum = f->act.gsum;
    a.gsum64 = f->act.gsum64;
    a.code_stride = f->act.code_stride;
    a.gsum_stride = f->act.gsum_stride;
    a.act16 = f->d.act16;
    a.eps = f->d.eps;
    a.post_eps = f->d.eps;
    a.raw_seg = 1;
    a.wide = k > f->smem_max ? f->wide : nullptr;
    return a;
}

void dfl_conv(const Dfl* f, VecArgs& a, const float* dyn, const float* base, uint32_t side, uint32_t conv_block = 0u) {
    a.conv_dyn = dyn;
    a.conv_base = base;
    a.conv_kernel = f->d.conv_kernel;
    a.conv_groups = f->d.d / f->d.conv_group;
    a.conv_gs = f->d.conv_group;
    a.conv_side = side;
    a.conv_block = conv_block;
}

KvArgs dfl_kv(const Dfl* f, const DflLayer& l, const float* y, const Mat& m, uint32_t k_off, uint32_t v_off) {
    KvArgs kv = {};
    kv.st = f->step;
    kv.y = y;
    kv.k_norm = l.k_norm;
    kv.freq = f->freq;
    kv.kv_k = l.ctx_k;
    kv.kv_v = l.ctx_v;
    kv.kv_k8 = l.ctx_k8;
    kv.kv_v8 = l.ctx_v8;
    kv.ring_tiles = f->ring_tiles;
    kv.y_seg_stride = static_cast<uint64_t>(f->max_tok) * m.rows;
    kv.y_seg = m.split;
    kv.y_stride = m.rows;
    kv.k_off = k_off;
    kv.v_off = v_off;
    kv.n_kv_heads = f->d.n_kv_heads;
    kv.head_dim = f->d.head_dim;
    kv.neox = 1;
    kv.mma = 1;
    kv.eps = f->d.eps;
    return kv;
}

cudaError_t launch_gemv_chunked(const Launcher& ln, const uint16_t* w, const float* x, float* out, uint32_t n_rows, uint32_t k, uint32_t total_tok) {
    const bool chunk_pdl = ln.pdl && total_tok <= GLM_MAX_BLOCK;
    for (uint32_t off = 0; off < total_tok; off += GLM_MAX_BLOCK) {
        const uint32_t ch = (total_tok - off) < GLM_MAX_BLOCK ? (total_tok - off) : GLM_MAX_BLOCK;
        GemvArgs pa = {};
        pa.w = w;
        pa.x = x + static_cast<uint64_t>(off) * k;
        pa.out = out + static_cast<uint64_t>(off) * n_rows;
        pa.n_rows = n_rows;
        pa.k = k;
        pa.n_tok = ch;
        ln.tag = "gemv";
        GLM_TRY(ln.run_pdl(chunk_pdl, glm_gemv_bf16_kernel, dim3((n_rows + 15u) / 16u), dim3(kGemvWarps * 32u), 0, pa));
    }
    return cudaSuccess;
}

cudaError_t dfl_launch_nvfp4_prequant_on(
    Dfl* f, const Launcher& ln, const Mat& m, uint32_t n_t, float* out, uint64_t seg_stride,
    uint32_t split_ovr = 0u, uint32_t two_a = 1u
) {
    const uint32_t fp4_two_w = (f->target->nvfp4_mode == 2u) ? 1u : 0u;
    GlmNvfp4GemmArgs ga = {};
    ga.tiles = m.tiles;
    ga.host_tma_map = m.has_tma ? &m.tma_map : nullptr;
    ga.q1 = f->fp4_q1;
    ga.q2 = f->fp4_q2;
    ga.sf1 = f->fp4_sf1;
    ga.sf2 = f->fp4_sf2;
    ga.gscale = f->fp4_gscale;
    ga.usum = f->fp4_usum;
    ga.out = out;
    ga.out_seg_stride = seg_stride;
    ga.n_rt = m.n_rt;
    ga.n_groups = m.n_groups;
    ga.group_stride = f->act.gsum_stride;
    ga.k_split = split_ovr != 0u ? split_ovr : m.split;
    ga.n_tok = n_t;
    ga.out_stride = m.rows;
    ga.two_term_w = (m.wmode == GLM_WMODE_NVFP4) ? 0u : fp4_two_w;
    ga.two_term_a = two_a;
    ga.native_nvfp4 = (m.wmode == GLM_WMODE_NVFP4) ? 1u : 0u;
    return glm_launch_nvfp4_gemm(ln.stream, ln.pdl, ga);
}

cudaError_t dfl_launch_nvfp4_prequant(
    Dfl* f, const Mat& m, uint32_t n_t, float* out, uint64_t seg_stride, uint32_t split_ovr = 0u
) {
    return dfl_launch_nvfp4_prequant_on(f, f->ln, m, n_t, out, seg_stride, split_ovr, 1u);
}

cudaError_t dfl_run_nvfp4_mm_on(
    Dfl* f, const Launcher& ln, const float* h_src, uint32_t k, const Mat& m, uint32_t n_t,
    float* out, uint64_t seg_stride, uint32_t split_ovr = 0u, uint32_t two_a = 1u
) {
    GlmNvfp4QuantArgs qa = {};
    qa.h_in = h_src;
    qa.q1 = f->fp4_q1;
    qa.q2 = f->fp4_q2;
    qa.sf1 = f->fp4_sf1;
    qa.sf2 = f->fp4_sf2;
    qa.gscale = f->fp4_gscale;
    qa.usum = (m.wmode == GLM_WMODE_NVFP4) ? nullptr : f->fp4_usum;
    qa.k = k;
    qa.n_groups = k / 256u;
    qa.group_stride = f->act.gsum_stride;
    qa.two_term = two_a;
    GLM_TRY(glm_launch_fast_quant_only_nvfp4(ln.stream, ln.pdl, n_t, qa));
    return dfl_launch_nvfp4_prequant_on(f, ln, m, n_t, out, seg_stride, split_ovr, two_a);
}

cudaError_t dfl_run_nvfp4_mm(
    Dfl* f, const float* h_src, uint32_t k, const Mat& m, uint32_t n_t, float* out,
    uint64_t seg_stride, uint32_t split_ovr = 0u
) {
    return dfl_run_nvfp4_mm_on(f, f->ln, h_src, k, m, n_t, out, seg_stride, split_ovr, 1u);
}

uint32_t dfl_eff_split(const Dfl* f, const Mat& m, uint32_t n_tok, bool fp4) {
    static const bool intrak_on = env_u32("LOOPY_GLIMMER_INTRAK", 1u) != 0u;
    if (fp4 && f->d.d >= 2048u && (n_tok >= 48u || (intrak_on && m.wmode == GLM_WMODE_NVFP4))) {
        return 1u;
    }
    if (!fp4 && f->d.act16 == 0u && f->ln.fast_fma && f->d.d >= 2048u
        && m.wmode == GLM_WMODE_G256 && m.n_rt >= 64u
        && (intrak_on || (f->ln.tiled && n_tok > gemm_tiled_min()))) {
        return 1u;
    }
    return m.split;
}

cudaError_t dfl_run_fast_vec_nvfp4_on(
    Dfl* f, const Launcher& ln, const VecArgs& v, uint32_t n_t, bool need_usum, uint32_t two_a = 1u,
    bool do_quant = true, uint32_t skip_tok_below = 0u, uint32_t quant_tok_off = 0u
) {
    GlmFastVecNvfp4Args fa = {};
    fa.st = v.st;
    fa.res = v.res;
    fa.raw = v.raw;
    fa.post_gamma = v.post_gamma;
    fa.gamma = v.gamma;
    fa.cvec = v.cvec;
    fa.conv_dyn = v.conv_dyn;
    fa.conv_base = v.conv_base;
    fa.x_out = v.x_out;
    fa.tap_out_bf16 = v.tap_out_bf16;
    fa.h_out = v.h_out;
    fa.q1 = do_quant ? f->fp4_q1 : nullptr;
    fa.q2 = do_quant ? f->fp4_q2 : nullptr;
    fa.sf1 = do_quant ? f->fp4_sf1 : nullptr;
    fa.sf2 = do_quant ? f->fp4_sf2 : nullptr;
    fa.gscale = do_quant ? f->fp4_gscale : nullptr;
    fa.usum = (do_quant && need_usum) ? f->fp4_usum : nullptr;
    fa.raw_seg_stride = v.raw_seg_stride;
    fa.raw_seg = v.raw_seg;
    fa.raw_stride = v.raw_stride;
    fa.k = v.k;
    fa.n_groups = v.k / 256u;
    fa.group_stride = f->act.gsum_stride;
    fa.mode = v.mode;
    fa.tap_stride = v.tap_stride;
    fa.conv_kernel = v.conv_kernel;
    fa.conv_groups = v.conv_groups;
    fa.conv_gs = v.conv_gs;
    fa.conv_side = v.conv_side;
    fa.conv_block = v.conv_block;
    fa.two_term = two_a;
    fa.skip_tok_below = skip_tok_below;
    fa.quant_tok_off = quant_tok_off;
    fa.eps = v.eps;
    fa.post_eps = v.post_eps;
    fa.cvec_scale = v.cvec_scale;
    return glm_launch_fast_vec_nvfp4(ln.stream, ln.pdl, n_t, fa);
}

cudaError_t dfl_run_fast_vec_nvfp4(Dfl* f, const VecArgs& v, uint32_t n_t, bool need_usum) {
    return dfl_run_fast_vec_nvfp4_on(f, f->ln, v, n_t, need_usum, 1u);
}

// Context rows of `n` tokens starting at `tok_off` of the target's last pass, executed on `stream`
// with zero `f->wide` global staging (reading BF16 or FP32 taps directly).
cudaError_t record_inject_on_stream(Dfl* f, cudaStream_t stream, uint32_t tok_off, uint32_t n) {
    const GlmDflDesc& d = f->d;
    Launcher ln = f->ln;
    ln.stream = stream;
    snprintf(ln.pass, sizeof(ln.pass), "I%03u", n);
    const uint64_t mt = f->max_tok;
    const uint32_t fc_in = d.n_taps * d.d;
    const bool fp4 = f->use_nvfp4 && !prof().on;
    const uint32_t fc_split = dfl_eff_split(f, f->fc, n, fp4);
    const uint32_t kv_split = dfl_eff_split(f, f->kv_all, n, fp4);
    const bool use_bf16_taps = f->target->bf16_taps;
    const uint16_t* taps_bf16 = use_bf16_taps
        ? (f->target->taps_bf16 + static_cast<uint64_t>(tok_off) * fc_in)
        : nullptr;
    const float* taps_f32 = use_bf16_taps
        ? nullptr
        : (f->target->taps + static_cast<uint64_t>(tok_off) * fc_in);

    if (fp4) {
        const uint32_t fc_two_a = (f->fc.wmode == GLM_WMODE_NVFP4 && n >= 32u) ? 0u : 1u;
        if (use_bf16_taps) {
            GlmNvfp4QuantBf16Args qa = {};
            qa.h_bf16 = taps_bf16;
            qa.amax_u32 = nullptr;
            qa.q1 = f->fp4_q1;
            qa.q2 = f->fp4_q2;
            qa.sf1 = f->fp4_sf1;
            qa.sf2 = f->fp4_sf2;
            qa.gscale = f->fp4_gscale;
            qa.usum = (f->fc.wmode == GLM_WMODE_NVFP4) ? nullptr : f->fp4_usum;
            qa.k = fc_in;
            qa.n_groups = fc_in / 256u;
            qa.group_stride = f->act.gsum_stride;
            qa.two_term = fc_two_a;
            GLM_TRY(glm_launch_quant_bf16_nvfp4(ln.stream, ln.pdl, n, qa));
            GLM_TRY(dfl_launch_nvfp4_prequant_on(f, ln, f->fc, n, f->y_fc, mt * f->fc.rows, fc_split, fc_two_a));
        } else {
            GLM_TRY(dfl_run_nvfp4_mm_on(f, ln, taps_f32, fc_in, f->fc, n, f->y_fc, mt * f->fc.rows, fc_split, fc_two_a));
        }
        VecArgs g = dfl_vec(f, d.d);
        g.raw = f->y_fc;
        g.raw_seg = fc_split;
        g.raw_seg_stride = mt * f->fc.rows;
        g.raw_stride = f->fc.rows;
        g.gamma = f->enc_norm;
        if (d.d <= 24576u) {
            const uint32_t kv_two_a = (f->kv_all.wmode == GLM_WMODE_NVFP4 && n >= 32u) ? 0u : 1u;
            GLM_TRY(dfl_run_fast_vec_nvfp4_on(f, ln, g, n, f->kv_all.wmode != GLM_WMODE_NVFP4, kv_two_a));
            GLM_TRY(dfl_launch_nvfp4_prequant_on(f, ln, f->kv_all, n, f->y_kv, mt * f->kv_all.rows, kv_split, kv_two_a));
        } else {
            g.codes = nullptr;
            g.h_out = f->hbuf_a;
            GLM_TRY(ln.vec(g, n));
            GLM_TRY(dfl_run_nvfp4_mm_on(f, ln, f->hbuf_a, d.d, f->kv_all, n, f->y_kv, mt * f->kv_all.rows, kv_split, 1u));
        }
    } else {
        TapQuantIntArgs tq = {};
        tq.taps_bf16 = taps_bf16;
        tq.taps_f32 = taps_f32;
        tq.codes = f->act.codes;
        tq.codes_hi = f->act.codes_hi;
        tq.scale = f->act.scale;
        tq.gsum = f->act.gsum;
        tq.gsum64 = f->act.gsum64;
        tq.k = fc_in;
        tq.act16 = d.act16;
        tq.code_stride = f->act.code_stride;
        tq.gsum_stride = f->act.gsum_stride;
        ln.tag = "vec_taps";
        GLM_TRY(ln.run(glm_quant_taps_int_kernel, dim3(n), dim3(kVThreads), 0, tq));
        GLM_TRY(ln.gemm(f->fc, f->act, 0, n, f->y_fc, mt * f->fc.rows, fc_split));

        VecArgs g = dfl_vec(f, d.d);
        g.raw = f->y_fc;
        g.raw_seg = fc_split;
        g.raw_seg_stride = mt * f->fc.rows;
        g.raw_stride = f->fc.rows;
        g.gamma = f->enc_norm;
        GLM_TRY(ln.vec(g, n));
        GLM_TRY(ln.gemm(f->kv_all, f->act, 0, n, f->y_kv, mt * f->kv_all.rows, kv_split));
    }

    const uint32_t kv_dim = f->kv_dim();
    for (uint32_t il = 0; il < d.n_layers; ++il) {
        KvArgs kv = dfl_kv(f, f->layers[il], f->y_kv, f->kv_all, il * 2u * kv_dim, il * 2u * kv_dim + kv_dim);
        kv.y_seg = kv_split;
        GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, n), dim3(32), 0, kv));
    }
    return cudaSuccess;
}

cudaError_t record_inject(Dfl* f, uint32_t tok_off, uint32_t n) {
    return record_inject_on_stream(f, f->ln.stream, tok_off, n);
}

// Static CUDA-Graphed Ragged Context KV Scatter (`t_ctx` in `{16, 32, 64, 128, 256}`):
// gathers accepted tap rows `tap_src_idx[0..n_scatter]` across all active slots in 1 pass (~0.23 ms),
// padding `[n_scatter..t_ctx)` with `tok_slot = kNone` to short-circuit tap reads and KV ring writes.
cudaError_t record_inject_ragged(Dfl* f, uint32_t t_ctx) {
    const GlmDflDesc& d = f->d;
    const Launcher& ln = f->ln;
    snprintf(ln.pass, sizeof(ln.pass), "R%03u", t_ctx);
    const uint64_t mt = f->max_tok;
    const uint32_t fc_in = d.n_taps * d.d;
    const bool fp4 = f->use_nvfp4 && f->target->bf16_taps && !prof().on;
    const uint32_t fc_split = dfl_eff_split(f, f->fc, t_ctx, fp4);
    const uint32_t kv_split = dfl_eff_split(f, f->kv_all, t_ctx, fp4);
    const bool use_bf16_taps = f->target->bf16_taps;

    if (fp4) {
        const uint32_t fc_two_a = (f->fc.wmode == GLM_WMODE_NVFP4 && t_ctx >= 32u) ? 0u : 1u;
        GlmNvfp4QuantBf16Args qa = {};
        qa.st = f->step;
        qa.src_row_map = f->step->tap_src_idx;
        qa.h_bf16 = f->target->taps_bf16;
        qa.amax_u32 = nullptr;
        qa.q1 = f->fp4_q1;
        qa.q2 = f->fp4_q2;
        qa.sf1 = f->fp4_sf1;
        qa.sf2 = f->fp4_sf2;
        qa.gscale = f->fp4_gscale;
        qa.usum = (f->fc.wmode == GLM_WMODE_NVFP4) ? nullptr : f->fp4_usum;
        qa.k = fc_in;
        qa.n_groups = fc_in / 256u;
        qa.group_stride = f->act.gsum_stride;
        qa.two_term = fc_two_a;
        GLM_TRY(glm_launch_quant_bf16_nvfp4(ln.stream, ln.pdl, t_ctx, qa));
        GLM_TRY(dfl_launch_nvfp4_prequant_on(f, ln, f->fc, t_ctx, f->y_fc, mt * f->fc.rows, fc_split, fc_two_a));

        VecArgs g = dfl_vec(f, d.d);
        g.raw = f->y_fc;
        g.raw_seg = fc_split;
        g.raw_seg_stride = mt * f->fc.rows;
        g.raw_stride = f->fc.rows;
        g.gamma = f->enc_norm;
        if (d.d <= 24576u) {
            const uint32_t kv_two_a = (f->kv_all.wmode == GLM_WMODE_NVFP4 && t_ctx >= 32u) ? 0u : 1u;
            GLM_TRY(dfl_run_fast_vec_nvfp4_on(f, ln, g, t_ctx, f->kv_all.wmode != GLM_WMODE_NVFP4, kv_two_a));
            GLM_TRY(dfl_launch_nvfp4_prequant_on(f, ln, f->kv_all, t_ctx, f->y_kv, mt * f->kv_all.rows, kv_split, kv_two_a));
        } else {
            g.codes = nullptr;
            g.h_out = f->hbuf_a;
            GLM_TRY(ln.vec(g, t_ctx));
            GLM_TRY(dfl_run_nvfp4_mm_on(f, ln, f->hbuf_a, d.d, f->kv_all, t_ctx, f->y_kv, mt * f->kv_all.rows, kv_split, 1u));
        }
    } else {
        TapQuantIntArgs tq = {};
        tq.st = f->step;
        tq.src_row_map = f->step->tap_src_idx;
        tq.taps_bf16 = use_bf16_taps ? f->target->taps_bf16 : nullptr;
        tq.taps_f32 = use_bf16_taps ? nullptr : f->target->taps;
        tq.codes = f->act.codes;
        tq.codes_hi = f->act.codes_hi;
        tq.scale = f->act.scale;
        tq.gsum = f->act.gsum;
        tq.gsum64 = f->act.gsum64;
        tq.k = fc_in;
        tq.act16 = d.act16;
        tq.code_stride = f->act.code_stride;
        tq.gsum_stride = f->act.gsum_stride;
        ln.tag = "vec_taps_rag";
        GLM_TRY(ln.run(glm_quant_taps_int_kernel, dim3(t_ctx), dim3(kVThreads), 0, tq));
        GLM_TRY(ln.gemm(f->fc, f->act, 0, t_ctx, f->y_fc, mt * f->fc.rows, fc_split));

        VecArgs g = dfl_vec(f, d.d);
        g.raw = f->y_fc;
        g.raw_seg = fc_split;
        g.raw_seg_stride = mt * f->fc.rows;
        g.raw_stride = f->fc.rows;
        g.gamma = f->enc_norm;
        GLM_TRY(ln.vec(g, t_ctx));
        GLM_TRY(ln.gemm(f->kv_all, f->act, 0, t_ctx, f->y_kv, mt * f->kv_all.rows, kv_split));
    }

    const uint32_t kv_dim = f->kv_dim();
    for (uint32_t il = 0; il < d.n_layers; ++il) {
        KvArgs kv = dfl_kv(f, f->layers[il], f->y_kv, f->kv_all, il * 2u * kv_dim, il * 2u * kv_dim + kv_dim);
        kv.y_seg = kv_split;
        GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, t_ctx), dim3(32), 0, kv));
    }
    return cudaSuccess;
}

cudaError_t fork_async_dfl_inject(Ctx* c, uint32_t n) {
    Dfl* f = c->attached_dfl;
    if (f == nullptr || f->inject_stream == nullptr || f->ev_tap_ready == nullptr || f->ev_inject_done == nullptr) {
        return cudaSuccess;
    }
    GLM_TRY(cudaEventRecord(f->ev_tap_ready, c->ln.stream));
    GLM_TRY(cudaStreamWaitEvent(f->inject_stream, f->ev_tap_ready, 0));
    GLM_TRY(record_inject_on_stream(f, f->inject_stream, 0u, n));
    return cudaEventRecord(f->ev_inject_done, f->inject_stream);
}

cudaError_t join_async_dfl_inject(Ctx* c) {
    Dfl* f = c->attached_dfl;
    if (f == nullptr || f->inject_stream == nullptr || f->ev_inject_done == nullptr) {
        return cudaSuccess;
    }
    return cudaStreamWaitEvent(c->ln.stream, f->ev_inject_done, 0);
}

// One draft pass over `n_seq` sequences of `k_blk` tokens each (`n_seq == 1`: standard single-slot draft).
cudaError_t record_draft(Dfl* f, uint32_t k_blk, uint32_t n_seq = 1u) {
    const GlmDflDesc& d = f->d;
    const Launcher& ln = f->ln;
    const uint32_t total_tok = n_seq * k_blk;
    const uint32_t cblk = n_seq > 1u ? k_blk : 0u;
    snprintf(ln.pass, sizeof(ln.pass), "D%03u", total_tok);
    const Ctx* tg = f->target;
    const uint64_t mt = f->max_tok;
    const uint32_t q_dim = f->q_dim();
    const uint32_t kv_dim = f->kv_dim();
    const uint32_t proj = f->proj();
    const bool fp4 = f->use_nvfp4 && !prof().on;
    const bool fast_6656 = fp4 && (d.d == 6656u);
    const uint32_t ns_each = k_blk - 1u;
    const uint32_t head_off = n_seq > 1u ? 0u : 1u;
    const uint32_t head_n = n_seq > 1u ? total_tok : ns_each;
    const bool screen_dhead = (tg->head_sign_bits != nullptr && f->head_tile_scores != nullptr
        && f->short_head.tiles == nullptr && head_n >= 1u && head_n <= kMaxBatchDraft
        && d.act16 == 0u && !prof().on);
    const Mat& dhead = screen_dhead
        ? tg->head
        : (f->short_head.tiles != nullptr ? f->short_head : tg->head);
    const bool dhead_fp4 = fp4 && (dhead.wmode == GLM_WMODE_NVFP4 || dhead.wmode == GLM_WMODE_G256);
    f->last_skipped_row0 = false;

    EmbedArgs e = {};
    e.st = f->step;
    e.embd = tg->embd;
    e.out = f->x;
    e.row_bytes = tg->embd_row_bytes;
    e.d = d.d;
    e.norm = 0;
    e.mode = tg->embd_mode;
    e.eps = d.eps;
    ln.tag = "embed";
    GLM_TRY(ln.run(glm_embed_kernel, dim3(total_tok), dim3(kVecThreads), (kVecWarps + d.d) * sizeof(float), e));

    VecArgs h0 = dfl_vec(f, d.d);
    h0.codes = nullptr;
    h0.res = f->x;
    h0.gamma = f->layers[0].attn_norm;
    h0.h_out = f->hbuf_a;
    if (fast_6656) {
        GLM_TRY(dfl_run_fast_vec_nvfp4_on(f, ln, h0, total_tok, false, 0u, false));
    } else {
        GLM_TRY(ln.vec(h0, total_tok));
    }

    bool head_fp4_prequant_done = false;
    for (uint32_t il = 0; il < d.n_layers; ++il) {
        const DflLayer& l = f->layers[il];
        const uint32_t qkv_split = dfl_eff_split(f, l.qkv, total_tok, fp4);
        const uint32_t o_split = dfl_eff_split(f, l.o, total_tok, fp4);
        const uint32_t dn_split = dfl_eff_split(f, l.down, total_tok, fp4);
        GLM_TRY(launch_gemv_chunked(ln, l.attn_conv_proj, f->hbuf_a, f->dyn_a, proj, d.d, total_tok));

        VecArgs ci = dfl_vec(f, d.d);
        ci.raw = f->hbuf_a;
        ci.raw_stride = d.d;
        dfl_conv(f, ci, f->dyn_a, l.attn_conv_base, 0, cblk);
        if (fp4 && d.d <= 24576u) {
            GLM_TRY(dfl_run_fast_vec_nvfp4(f, ci, total_tok, l.qkv.wmode != GLM_WMODE_NVFP4));
            GLM_TRY(dfl_launch_nvfp4_prequant(f, l.qkv, total_tok, f->y_qkv, mt * l.qkv.rows, qkv_split));
        } else {
            GLM_TRY(ln.vec(ci, total_tok));
            ln.tag = "gemm_qkv";
            GLM_TRY(ln.gemm(l.qkv, f->act, 0, total_tok, f->y_qkv, mt * l.qkv.rows, qkv_split));
        }

        KvArgs kv = dfl_kv(f, l, f->y_qkv, l.qkv, q_dim, q_dim + kv_dim);
        kv.y_seg = qkv_split;
        ln.tag = "kv";
        GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, total_tok), dim3(32), 0, kv));

        AttnMmaArgs at = {};
        at.st = f->step;
        at.y = f->y_qkv;
        at.q_norm = l.q_norm;
        at.freq = f->freq;
        at.kv_k = l.ctx_k;
        at.kv_v = l.ctx_v;
        at.kv_k8 = l.ctx_k8;
        at.kv_v8 = l.ctx_v8;
        at.ring_tiles = f->ring_tiles;
        at.part = f->attn_part;
        at.y_seg_stride = kv.y_seg_stride;
        at.y_seg = kv.y_seg;
        at.y_stride = kv.y_stride;
        at.q_off = 0;
        at.n_tok = total_tok;
        at.n_heads = d.n_heads;
        at.n_kv_heads = d.n_kv_heads;
        at.head_dim = d.head_dim;
        at.window = d.window;
        at.causal = 0;
        at.neox = 1;
        at.eps = d.eps;
        at.kq_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
        const uint32_t tpc = n_seq > 1u ? 1u : attn_tpc(d.n_heads, d.n_kv_heads);
        GLM_TRY(launch_attn(ln, "attn", at, tpc, f->attn_out, kNone));

        if (fp4) {
            GLM_TRY(dfl_run_nvfp4_mm(f, f->attn_out, q_dim, l.o, total_tok, f->y_o, mt * l.o.rows, o_split));
        } else {
            VecArgs vq = dfl_vec(f, q_dim);
            vq.res = f->attn_out;
            GLM_TRY(ln.vec(vq, total_tok));
            ln.tag = "gemm_o";
            GLM_TRY(ln.gemm(l.o, f->act, 0, total_tok, f->y_o, mt * l.o.rows, o_split));
        }

        // f = x + conv(attn_output), FFN pre norm.
        VecArgs co = dfl_vec(f, d.d);
        co.codes = nullptr;
        co.res = f->x;
        co.raw = f->y_o;
        co.raw_seg = o_split;
        co.raw_seg_stride = mt * l.o.rows;
        co.raw_stride = l.o.rows;
        dfl_conv(f, co, f->dyn_a, l.attn_conv_base, 1, cblk);
        co.x_out = f->f;
        co.gamma = l.ffn_norm;
        co.h_out = f->hbuf_b;
        if (fast_6656) {
            GLM_TRY(dfl_run_fast_vec_nvfp4_on(f, ln, co, total_tok, false, 0u, false));
        } else {
            GLM_TRY(ln.vec(co, total_tok));
        }

        GLM_TRY(launch_gemv_chunked(ln, l.ffn_conv_proj, f->hbuf_b, f->dyn_f, proj, d.d, total_tok));

        VecArgs fi = dfl_vec(f, d.d);
        fi.raw = f->hbuf_b;
        fi.raw_stride = d.d;
        dfl_conv(f, fi, f->dyn_f, l.ffn_conv_base, 0, cblk);
        if (fp4 && d.d <= 24576u && d.ff <= 24576u && f->swiglu_bf16 != nullptr && f->fp4_amax != nullptr) {
            GLM_TRY(dfl_run_fast_vec_nvfp4(f, fi, total_tok, l.gu.wmode != GLM_WMODE_NVFP4));
            GlmNvfp4SwigluArgs sa = {};
            sa.gu_tiles = l.gu.tiles;
            sa.host_tma_map = l.gu.has_tma ? &l.gu.tma_map : nullptr;
            sa.q1 = f->fp4_q1;
            sa.q2 = f->fp4_q2;
            sa.sf1 = f->fp4_sf1;
            sa.sf2 = f->fp4_sf2;
            sa.gscale = f->fp4_gscale;
            sa.usum = f->fp4_usum;
            sa.out = nullptr;
            sa.out_bf16 = f->swiglu_bf16;
            sa.amax_u32 = f->fp4_amax;
            sa.n_ff_rt = d.ff / 16u;
            sa.n_groups = l.gu.n_groups;
            sa.group_stride = f->act.gsum_stride;
            sa.n_tok = total_tok;
            sa.ff_dim = d.ff;
            sa.two_term_w = (l.gu.wmode == GLM_WMODE_NVFP4) ? 0u : ((tg->nvfp4_mode == 2u) ? 1u : 0u);
            sa.two_term_a = 1u;
            sa.native_nvfp4 = (l.gu.wmode == GLM_WMODE_NVFP4) ? 1u : 0u;
            GLM_TRY(glm_launch_nvfp4_swiglu(ln.stream, ln.pdl, sa));
            GlmNvfp4QuantBf16Args qa = {};
            qa.h_bf16 = f->swiglu_bf16;
            qa.amax_u32 = f->fp4_amax;
            qa.q1 = f->fp4_q1;
            qa.q2 = f->fp4_q2;
            qa.sf1 = f->fp4_sf1;
            qa.sf2 = f->fp4_sf2;
            qa.gscale = f->fp4_gscale;
            qa.usum = (l.down.wmode == GLM_WMODE_NVFP4) ? nullptr : f->fp4_usum;
            qa.k = d.ff;
            qa.n_groups = d.ff / 256u;
            qa.group_stride = f->act.gsum_stride;
            qa.two_term = 1u;
            GLM_TRY(glm_launch_quant_bf16_nvfp4(ln.stream, ln.pdl, total_tok, qa));
            GLM_TRY(dfl_launch_nvfp4_prequant(f, l.down, total_tok, f->y_dn, mt * l.down.rows, dn_split));
        } else if (fp4 && d.d <= 24576u && d.ff <= 24576u) {
            const uint32_t gu_split = dfl_eff_split(f, l.gu, total_tok, fp4);
            GLM_TRY(dfl_run_fast_vec_nvfp4(f, fi, total_tok, l.gu.wmode != GLM_WMODE_NVFP4));
            GLM_TRY(dfl_launch_nvfp4_prequant(f, l.gu, total_tok, f->y_gu, mt * l.gu.rows, gu_split));
            VecArgs vs = dfl_vec(f, d.ff);
            vs.mode = 1;
            vs.raw = f->y_gu;
            vs.raw_seg = gu_split;
            vs.raw_seg_stride = mt * l.gu.rows;
            vs.raw_stride = l.gu.rows;
            GLM_TRY(dfl_run_fast_vec_nvfp4(f, vs, total_tok, l.down.wmode != GLM_WMODE_NVFP4));
            GLM_TRY(dfl_launch_nvfp4_prequant(f, l.down, total_tok, f->y_dn, mt * l.down.rows, dn_split));
        } else {
            const uint32_t gu_split = dfl_eff_split(f, l.gu, total_tok, fp4);
            GLM_TRY(ln.vec(fi, total_tok));
            ln.tag = "gemm_gu";
            GLM_TRY(ln.gemm(l.gu, f->act, 0, total_tok, f->y_gu, mt * l.gu.rows, gu_split));

            VecArgs vs = dfl_vec(f, d.ff);
            vs.mode = 1;
            vs.raw = f->y_gu;
            vs.raw_seg = gu_split;
            vs.raw_seg_stride = mt * l.gu.rows;
            vs.raw_stride = l.gu.rows;
            GLM_TRY(ln.vec(vs, total_tok));
            ln.tag = "gemm_down";
            GLM_TRY(ln.gemm(l.down, f->act, 0, total_tok, f->y_dn, mt * l.down.rows, dn_split));
        }

        // x = f + conv(ffn_down), then the next layer's pre norm or the final norm.
        const bool last = il + 1u == d.n_layers;
        VecArgs fo = dfl_vec(f, d.d);
        fo.res = f->f;
        fo.raw = f->y_dn;
        fo.raw_seg = dn_split;
        fo.raw_seg_stride = mt * l.down.rows;
        fo.raw_stride = l.down.rows;
        dfl_conv(f, fo, f->dyn_f, l.ffn_conv_base, 1, cblk);
        fo.x_out = last ? nullptr : f->x;
        if (last) {
            fo.gamma = f->out_norm;
            fo.h_out = f->hidden;
            if (fast_6656 && dhead_fp4) {
                const uint32_t skip_below = (n_seq == 1u) ? 1u : 0u;
                GLM_TRY(dfl_run_fast_vec_nvfp4_on(
                    f, ln, fo, total_tok, dhead.wmode != GLM_WMODE_NVFP4, 1u, true, skip_below, head_off));
                head_fp4_prequant_done = true;
                f->last_skipped_row0 = (skip_below != 0u);
            } else {
                if (dhead_fp4) {
                    fo.codes = nullptr;
                }
                GLM_TRY(ln.vec(fo, total_tok));
            }
        } else {
            fo.codes = nullptr;
            fo.gamma = f->layers[il + 1u].attn_norm;
            fo.h_out = f->hbuf_a;
            if (fast_6656) {
                GLM_TRY(dfl_run_fast_vec_nvfp4_on(f, ln, fo, total_tok, false, 0u, false));
            } else {
                GLM_TRY(ln.vec(fo, total_tok));
            }
        }
    }

    ln.tag = "gemm_head";
    uint32_t topk_rows = dhead.rows;
    const uint32_t* topk_row_map = f->short_head.tiles != nullptr ? f->short_map : nullptr;
    if (screen_dhead) {
        const uint32_t want_kt = head_n <= 64u ? 512u : 1024u;
        const uint32_t k_tiles = tg->head.n_rt < want_kt ? tg->head.n_rt : want_kt;
        if (dhead_fp4 && !head_fp4_prequant_done) {
            GlmNvfp4QuantArgs qa = {};
            qa.h_in = f->hidden + static_cast<uint64_t>(head_off) * d.d;
            qa.q1 = f->fp4_q1;
            qa.q2 = f->fp4_q2;
            qa.sf1 = f->fp4_sf1;
            qa.sf2 = f->fp4_sf2;
            qa.gscale = f->fp4_gscale;
            qa.usum = (dhead.wmode == GLM_WMODE_NVFP4) ? nullptr : f->fp4_usum;
            qa.k = d.d;
            qa.n_groups = d.d / 256u;
            qa.group_stride = f->act.gsum_stride;
            qa.two_term = 1u;
            GLM_TRY(glm_launch_fast_quant_only_nvfp4(ln.stream, ln.pdl, head_n, qa));
        }
        const uint32_t s8_off = (!dhead_fp4) ? head_off : 0u;
        GlmHeadSignScreenArgs sc = {};
        sc.h_in = f->hidden + static_cast<uint64_t>(head_off) * d.d;
        sc.codes = f->act.codes + static_cast<uint64_t>(s8_off) * f->act.code_stride;
        sc.act_scale = f->act.scale + s8_off;
        sc.gsum = dhead_fp4 ? nullptr : (f->act.gsum + static_cast<uint64_t>(s8_off) * f->act.gsum_stride);
        sc.sign_bits = tg->head_sign_bits;
        sc.sign_scales = tg->head_sign_scales;
        sc.base_row_map = nullptr;
        sc.tile_scores = f->head_tile_scores;
        sc.sel_tiles = f->head_sel_tiles;
        sc.sel_row_map = f->head_sel_row_map;
        sc.n_tok = head_n;
        sc.k = d.d;
        sc.code_stride = f->act.code_stride;
        sc.gsum_stride = f->act.gsum_stride;
        sc.n_rt = tg->head.n_rt;
        sc.n_groups = tg->head.n_groups;
        sc.k_tiles = k_tiles;
        sc.codes_ready = (!dhead_fp4) ? 1u : 0u;
        GLM_TRY(glm_launch_head_sign_screen(ln.stream, ln.pdl, sc));

        GlmHeadIndexedGemmArgs ig = {};
        ig.tiles = tg->head.tiles;
        ig.sel_tiles = f->head_sel_tiles;
        ig.q1 = f->fp4_q1;
        ig.q2 = f->fp4_q2;
        ig.sf1 = f->fp4_sf1;
        ig.sf2 = f->fp4_sf2;
        ig.gscale = f->fp4_gscale;
        ig.usum = f->fp4_usum;
        ig.codes = sc.codes;
        ig.act_scale = sc.act_scale;
        ig.gsum = sc.gsum;
        ig.out = f->y_head;
        ig.n_tok = head_n;
        ig.k_tiles = k_tiles;
        ig.n_groups = tg->head.n_groups;
        ig.group_stride = f->act.gsum_stride;
        ig.code_stride = f->act.code_stride;
        ig.wmode = tg->head.wmode;
        ig.use_nvfp4_act = dhead_fp4 ? 1u : 0u;
        ig.two_term_w = (tg->head.wmode == GLM_WMODE_NVFP4) ? 0u : ((tg->nvfp4_mode == 2u) ? 1u : 0u);
        ig.two_term_a = 1u;
        GLM_TRY(glm_launch_head_indexed_gemm(ln.stream, ln.pdl, ig));
        topk_rows = k_tiles * 16u;
        topk_row_map = f->head_sel_row_map;
    } else if (dhead_fp4 && head_fp4_prequant_done) {
        GLM_TRY(dfl_launch_nvfp4_prequant(
            f, dhead, head_n, f->y_head, static_cast<uint64_t>(kMaxBatchDraft) * dhead.rows, 1u));
    } else if (dhead_fp4) {
        GLM_TRY(dfl_run_nvfp4_mm(
            f, f->hidden + static_cast<uint64_t>(head_off) * d.d, d.d, dhead, head_n,
            f->y_head, static_cast<uint64_t>(kMaxBatchDraft) * dhead.rows,
            dfl_eff_split(f, dhead, head_n, fp4)));
    } else {
        GLM_TRY(ln.gemm(dhead, f->act, head_off, head_n, f->y_head, static_cast<uint64_t>(kMaxBatchDraft) * dhead.rows));
    }
    const bool post = d.softcap_post != 0u;
    TopkArgs tk = {};
    tk.y = f->y_head;
    tk.row_map = topk_row_map;
    tk.cand = f->cand;
    tk.unary = f->unary;
    tk.n_rows = topk_rows;
    tk.y_stride = topk_rows;
    tk.top_k = d.top_k;
    tk.logit_scale = d.logit_scale;
    tk.softcap = post ? 0.0f : d.softcap;
    const uint32_t bucket = (topk_rows + 1023u) / 1024u;
    const size_t tk_smem = (96u + 2u * GLM_MAX_TOPK + 2048u + 2u * d.top_k * bucket) * sizeof(uint32_t);
    ln.tag = "topk";
    GLM_TRY(ln.run(glm_topk_kernel, dim3(head_n), dim3(1024), tk_smem, tk));

    GLM_TRY(launch_gemv_chunked(
        ln, f->sel_hidden, f->hidden + static_cast<uint64_t>(head_off) * d.d, f->gate, d.rank, d.d, head_n));

    SelectorArgs se = {};
    se.st = f->step;
    se.cand = f->cand;
    se.unary = f->unary;
    se.gate = f->gate;
    se.prev = f->sel_prev;
    se.next = f->sel_next;
    se.scores = f->scores;
    se.rank = d.rank;
    se.top_k = d.top_k;
    se.slots_per_seq = n_seq > 1u ? ns_each : 0u;
    se.block_stride = n_seq > 1u ? k_blk : 0u;
    se.softcap = post ? d.softcap : 0.0f;
    ln.tag = "selector";
    return ln.run(glm_selector_kernel, dim3(n_seq * ns_each), dim3(256), 0, se);
}

uint64_t hash_tokens_span(uint64_t parent_hash, const uint32_t* toks, uint32_t n) {
    uint64_t h = parent_hash ^ 0xCBF29CE484222325ull ^ (static_cast<uint64_t>(n) << 32);
    for (uint32_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(toks[i]) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0x100000001B3ull;
    }
    return h == 0ull ? 1ull : h;
}

cudaError_t save_or_restore_swa_tail(
    Ctx* c, uint32_t slot, uint32_t first_lt, uint32_t n_tiles, PinnedHostSlab& buf, bool to_host
) {
    if (n_tiles == 0u || !c->paged_swa || c->swa_ring_tiles == 0u) {
        return cudaSuccess;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    const uint32_t kvd = c->kv_dim();
    const bool use_kv8 = c->fp8_kv || c->q4_kv;
    const size_t tile_b = static_cast<size_t>(16u) * kvd * (use_kv8 ? 1u : sizeof(__half));
    uint32_t n_swa = 0;
    for (const Layer& l : c->layers) {
        if (l.swa) ++n_swa;
    }
    const size_t total_b = static_cast<size_t>(n_swa) * 2u * n_tiles * tile_b;
    if (to_host) {
        if (!buf.resize(total_b)) {
            return cudaErrorMemoryAllocation;
        }
    } else if (buf.size() != total_b) {
        return cudaErrorInvalidValue;
    }
    if (buf.dev_ptr != nullptr && c->d_swa_kv_ptrs != nullptr && c->n_swa_layers == n_swa) {
        glm_ring_tail_dma_kernel<<<dim3(n_tiles, n_swa * 2u), dim3(256), 0, c->ln.stream>>>(
            c->d_swa_kv_ptrs, buf.dev_ptr, slot, first_lt, n_tiles,
            c->swa_ring_tiles, tile_b, to_host ? 1u : 0u);
        return cudaGetLastError();
    }
    const uint32_t rt = c->swa_ring_tiles;
    const uint32_t rem0 = first_lt % rt;
    const uint32_t span0 = (rem0 + n_tiles <= rt) ? n_tiles : (rt - rem0);
    const uint32_t span1 = n_tiles - span0;
    const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    size_t cursor = 0;
    for (Layer& l : c->layers) {
        if (!l.swa) continue;
        uint8_t* dk = use_kv8 ? l.kv_k8 : reinterpret_cast<uint8_t*>(l.kv_k);
        uint8_t* dv = use_kv8 ? l.kv_v8 : reinterpret_cast<uint8_t*>(l.kv_v);
        uint8_t* base_k = dk + static_cast<size_t>(slot) * rt * tile_b;
        uint8_t* base_v = dv + static_cast<size_t>(slot) * rt * tile_b;
        for (int kv_idx = 0; kv_idx < 2; ++kv_idx) {
            uint8_t* dptr = (kv_idx == 0) ? base_k : base_v;
            if (span0 > 0u) {
                const size_t b0 = static_cast<size_t>(span0) * tile_b;
                if (to_host) {
                    GLM_TRY(cudaMemcpyAsync(buf.data() + cursor, dptr + rem0 * tile_b, b0, kind, c->ln.stream));
                } else {
                    GLM_TRY(cudaMemcpyAsync(dptr + rem0 * tile_b, buf.data() + cursor, b0, kind, c->ln.stream));
                }
                cursor += b0;
            }
            if (span1 > 0u) {
                const size_t b1 = static_cast<size_t>(span1) * tile_b;
                if (to_host) {
                    GLM_TRY(cudaMemcpyAsync(buf.data() + cursor, dptr, b1, kind, c->ln.stream));
                } else {
                    GLM_TRY(cudaMemcpyAsync(dptr, buf.data() + cursor, b1, kind, c->ln.stream));
                }
                cursor += b1;
            }
        }
    }
    if (!buf.pinned) {
        return cudaStreamSynchronize(c->ln.stream);
    }
    return cudaSuccess;
}

cudaError_t save_or_restore_dfl_tail(
    Dfl* f, uint32_t slot, uint32_t first_lt, uint32_t n_tiles, PinnedHostSlab& buf, bool to_host
) {
    if (f == nullptr || n_tiles == 0u || f->ring_tiles == 0u || slot >= f->max_slots) {
        return cudaSuccess;
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const size_t elem_b = f->fp8_ctx_kv ? 1u : sizeof(__half);
    const size_t tile_b = static_cast<size_t>(16u) * f->kv_dim() * elem_b;
    const size_t total_b = f->layers.size() * 2u * n_tiles * tile_b;
    if (to_host) {
        if (!buf.resize(total_b)) {
            return cudaErrorMemoryAllocation;
        }
    } else if (buf.size() != total_b) {
        return cudaErrorInvalidValue;
    }
    if (buf.dev_ptr != nullptr && f->d_dfl_kv_ptrs != nullptr && !f->layers.empty()) {
        glm_ring_tail_dma_kernel<<<dim3(n_tiles, static_cast<uint32_t>(f->layers.size()) * 2u), dim3(256), 0, f->ln.stream>>>(
            f->d_dfl_kv_ptrs, buf.dev_ptr, slot, first_lt, n_tiles,
            f->ring_tiles, tile_b, to_host ? 1u : 0u);
        return cudaGetLastError();
    }
    const uint32_t rt = f->ring_tiles;
    const uint32_t rem0 = first_lt % rt;
    const uint32_t span0 = (rem0 + n_tiles <= rt) ? n_tiles : (rt - rem0);
    const uint32_t span1 = n_tiles - span0;
    const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    size_t cursor = 0;
    for (DflLayer& l : f->layers) {
        uint8_t* raw_k = f->fp8_ctx_kv ? l.ctx_k8 : reinterpret_cast<uint8_t*>(l.ctx_k);
        uint8_t* raw_v = f->fp8_ctx_kv ? l.ctx_v8 : reinterpret_cast<uint8_t*>(l.ctx_v);
        uint8_t* base_k = raw_k + static_cast<size_t>(slot) * rt * tile_b;
        uint8_t* base_v = raw_v + static_cast<size_t>(slot) * rt * tile_b;
        for (int kv_idx = 0; kv_idx < 2; ++kv_idx) {
            uint8_t* dptr = (kv_idx == 0) ? base_k : base_v;
            if (span0 > 0u) {
                const size_t b0 = static_cast<size_t>(span0) * tile_b;
                if (to_host) {
                    GLM_TRY(cudaMemcpyAsync(buf.data() + cursor, dptr + rem0 * tile_b, b0, kind, f->ln.stream));
                } else {
                    GLM_TRY(cudaMemcpyAsync(dptr + rem0 * tile_b, buf.data() + cursor, b0, kind, f->ln.stream));
                }
                cursor += b0;
            }
            if (span1 > 0u) {
                const size_t b1 = static_cast<size_t>(span1) * tile_b;
                if (to_host) {
                    GLM_TRY(cudaMemcpyAsync(buf.data() + cursor, dptr, b1, kind, f->ln.stream));
                } else {
                    GLM_TRY(cudaMemcpyAsync(dptr, buf.data() + cursor, b1, kind, f->ln.stream));
                }
                cursor += b1;
            }
        }
    }
    if (!buf.pinned) {
        return cudaStreamSynchronize(f->ln.stream);
    }
    return cudaSuccess;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// C ABI: target
// ---------------------------------------------------------------------------------------------

extern "C" {

int32_t loopy_glm_create(const GlmDesc* desc, const uint8_t* layer_is_swa, uint64_t* out_handle) {
    if (desc == nullptr || layer_is_swa == nullptr || out_handle == nullptr) {
        return cudaErrorInvalidValue;
    }
    const GlmDesc& d = *desc;
    const uint32_t q_dim = d.n_heads * d.head_dim;
    if (d.n_layers == 0 || d.d % 256u != 0u || d.ff % 256u != 0u || q_dim % 256u != 0u
        || d.head_dim % 64u != 0u || d.head_dim > 128u || d.n_kv_heads == 0
        || d.n_heads % d.n_kv_heads != 0u || (d.n_kv_heads * d.head_dim) % 16u != 0u
        || d.n_heads / d.n_kv_heads > 16u || d.vocab % 16u != 0u || d.max_tok == 0 || d.max_tok > GLM_MAX_TOK || d.kv_cap == 0
        || d.n_taps > GLM_MAX_TAPS || d.window == 0) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(static_cast<int>(d.cuda_device)));
    Ctx* c = new (std::nothrow) Ctx();
    if (c == nullptr || c->pinned_step_box.ptr == nullptr || c->pinned_tree_box.ptr == nullptr) {
        delete c;
        return cudaErrorMemoryAllocation;
    }
    c->d = d;
    c->cuda_dev = static_cast<int>(d.cuda_device);
    c->layers.resize(d.n_layers);
    for (uint32_t i = 0; i < d.n_layers; ++i) {
        c->layers[i].swa = layer_is_swa[i] != 0;
    }
    c->use_graph = (d.flags & GLM_FLAG_GRAPH) != 0u;
    c->fast_prefill = (d.flags & GLM_FLAG_FAST_PREFILL) != 0u;
    c->ln.pdl = (d.flags & GLM_FLAG_PDL) != 0u;
    c->ln.act16 = d.act16 != 0u;
    c->ln.fast_fma = c->fast_prefill;
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, c->cuda_dev) == cudaSuccess && sm > 0) {
        c->ln.n_sm = static_cast<uint32_t>(sm);
    }
    const cudaError_t e = cudaStreamCreateWithFlags(&c->ln.stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        delete c;
        return e;
    }
    *out_handle = reinterpret_cast<uint64_t>(c);
    return cudaSuccess;
}

void loopy_glm_destroy(uint64_t handle) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr) {
        return;
    }
    if (c->owns_tp && c->tp != nullptr) {
        destroy_tp2(c->tp);
        c->tp = nullptr;
        c->owns_tp = false;
    }
    cudaSetDevice(c->cuda_dev);
    cudaStreamSynchronize(c->ln.stream);
    if (c->dma_stream != nullptr) {
        cudaStreamSynchronize(c->dma_stream);
    }
    prof_dump();
    destroy_graphs(c->graphs);
    if (c->ev_main_ready != nullptr) cudaEventDestroy(c->ev_main_ready);
    if (c->ev_dma_done != nullptr) cudaEventDestroy(c->ev_dma_done);
    if (c->dma_stream != nullptr) cudaStreamDestroy(c->dma_stream);
    c->radix_snaps.clear();
    c->lora_arena.release();
    c->arena.release();
    if (c->host_kv_pool != nullptr) {
        if (c->host_kv_pinned) {
            cudaFreeHost(c->host_kv_pool);
        } else {
            free(c->host_kv_pool);
        }
        c->host_kv_pool = nullptr;
        c->host_kv_dev_pool = nullptr;
    }
    c->pinned_step_box.release();
    c->pinned_tree_box.release();
    c->h2d_ring.release();
    cudaStreamDestroy(c->ln.stream);
    delete c;
}

int32_t loopy_glm_set_embd(uint64_t handle, const uint8_t* rows, uint64_t n_bytes) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || rows == nullptr || c->embd != nullptr) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    const uint64_t rb_g256 = (c->d.d / 256u) * 8u + c->d.d / 2u;
    const uint64_t rb_q8_0 = (c->d.d / 32u) * 34u;
    const uint64_t rb_g64  = (c->d.d / 64u) * 4u + c->d.d / 2u;
    uint64_t row_bytes = 0;
    uint32_t mode = 0;
    if (n_bytes == rb_g256 * c->d.vocab) {
        row_bytes = rb_g256;
        mode = 0u;
    } else if (n_bytes == rb_q8_0 * c->d.vocab) {
        row_bytes = rb_q8_0;
        mode = 1u;
    } else if (n_bytes == rb_g64 * c->d.vocab) {
        row_bytes = rb_g64;
        mode = 2u;
    } else {
        return cudaErrorInvalidValue;
    }
    c->embd_row_bytes = row_bytes;
    c->embd_mode = mode;
    return c->arena.upload(&c->embd, rows, n_bytes);
}

int32_t loopy_glm_set_matrix(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint8_t* tiles, uint64_t n_bytes,
    uint32_t n_rows, uint32_t n_cols
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || slot > GLM_MAT_HEAD || (slot != GLM_MAT_HEAD && layer >= c->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    const GlmDesc& d = c->d;
    static const uint32_t kDefaultSplit[5] = {4, 4, 2, 6, 1};
    static const char* const kEnv[5] = {
        "LOOPY_GLIMMER_SPLIT_QKVG", "LOOPY_GLIMMER_SPLIT_O", "LOOPY_GLIMMER_SPLIT_GU",
        "LOOPY_GLIMMER_SPLIT_DOWN", "LOOPY_GLIMMER_SPLIT_HEAD",
    };
    const uint32_t split = env_u32(kEnv[slot], d.split[slot] != 0u ? d.split[slot] : kDefaultSplit[slot]);
    switch (slot) {
        case GLM_MAT_QKVG:
            return set_mat(c->arena, c->layers[layer].qkvg, tiles, n_bytes, n_rows, n_cols, c->qkvg_rows(), d.d, split);
        case GLM_MAT_O:
            return set_mat(c->arena, c->layers[layer].o, tiles, n_bytes, n_rows, n_cols, d.d, c->q_dim(), split);
        case GLM_MAT_GU:
            return set_mat(c->arena, c->layers[layer].gu, tiles, n_bytes, n_rows, n_cols, 2u * d.ff, d.d, split);
        case GLM_MAT_DOWN:
            return set_mat(c->arena, c->layers[layer].down, tiles, n_bytes, n_rows, n_cols, d.d, d.ff, split);
        default:
            return set_mat(c->arena, c->head, tiles, n_bytes, n_rows, n_cols, d.vocab, d.d, split);
    }
}

int32_t loopy_glm_set_vector(uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint32_t n) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || values == nullptr || slot > GLM_VEC_CVEC
        || (slot != GLM_VEC_OUT_NORM && layer >= c->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    float** dst = nullptr;
    uint32_t want = c->d.d;
    switch (slot) {
        case GLM_VEC_ATTN_NORM: dst = &c->layers[layer].attn_norm; break;
        case GLM_VEC_POST_ATTN: dst = &c->layers[layer].post_attn; break;
        case GLM_VEC_FFN_NORM: dst = &c->layers[layer].ffn_norm; break;
        case GLM_VEC_POST_FFN: dst = &c->layers[layer].post_ffn; break;
        case GLM_VEC_Q_NORM: dst = &c->layers[layer].q_norm; want = c->d.head_dim; break;
        case GLM_VEC_K_NORM: dst = &c->layers[layer].k_norm; want = c->d.head_dim; break;
        case GLM_VEC_CVEC: dst = &c->layers[layer].cvec; break;
        default: dst = &c->out_norm; break;
    }
    if (n != want || *dst != nullptr) {
        return cudaErrorInvalidValue;
    }
    return c->arena.upload(dst, values, n);
}

int32_t loopy_glm_finalize(uint64_t handle) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || c->finalized) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    const GlmDesc& d = c->d;
    const bool allow_no_head = d.cuda_device > 0u;
    if (c->embd == nullptr || (!allow_no_head && c->head.tiles == nullptr) || c->out_norm == nullptr) {
        return cudaErrorInvalidValue;
    }
    for (const Layer& l : c->layers) {
        if (l.qkvg.tiles == nullptr || l.o.tiles == nullptr || l.gu.tiles == nullptr || l.down.tiles == nullptr
            || l.attn_norm == nullptr || l.post_attn == nullptr || l.ffn_norm == nullptr || l.post_ffn == nullptr
            || l.q_norm == nullptr || l.k_norm == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    const uint64_t mt = d.max_tok;
    const uint32_t q_dim = c->q_dim();
    const uint32_t kv_dim = c->kv_dim();
    Arena& ar = c->arena;

    std::vector<float> freq(d.head_dim / 2u);
    for (uint32_t i = 0; i < d.head_dim / 2u; ++i) {
        freq[i] = powf(d.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(d.head_dim));
    }
    GLM_TRY(ar.upload(&c->freq, freq.data(), freq.size()));

    uint32_t kmax = d.d;
    if (q_dim > kmax) kmax = q_dim;
    if (d.ff > kmax) kmax = d.ff;
    c->kmax_cached = kmax;
    c->act.code_stride = kmax;
    c->act.gsum_stride = kmax / 256u;
    GLM_TRY(ar.alloc(&c->act.codes, mt * kmax));
    if (d.act16 != 0u) {
        GLM_TRY(ar.alloc(&c->act.codes_hi, mt * kmax));
    }
    GLM_TRY(ar.alloc(&c->act.scale, mt));
    GLM_TRY(ar.alloc(&c->act.gsum, mt * (kmax / 256u)));
    GLM_TRY(ar.alloc(&c->act.gsum64, mt * 4u * (kmax / 256u)));

    c->all_fp4_capable = true;
    c->has_native_nvfp4 = false;
    for (const Layer& l : c->layers) {
        for (const Mat* mp : {&l.qkvg, &l.o, &l.gu, &l.down}) {
            if (mp->wmode != GLM_WMODE_G256 && mp->wmode != GLM_WMODE_NVFP4) {
                c->all_fp4_capable = false;
            }
            if (mp->wmode == GLM_WMODE_NVFP4) {
                c->has_native_nvfp4 = true;
            }
        }
    }
    c->use_nvfp4 = (d.flags & GLM_FLAG_NVFP4) != 0u && c->all_fp4_capable
        && (c->has_native_nvfp4 || d.d >= 2048u) && d.act16 == 0u && glm_fast_sm120a_available();
    c->nvfp4_mode = d.nvfp4_mode == 0u ? 3u : d.nvfp4_mode;
    if (c->use_nvfp4) {
        if (c->cuda_dev == 0) {
            fprintf(
                stderr,
                "[glimmer] Blackwell sm_120a %s NVFP4 (mxf4nvf4) Tensor Core GEMM active (mode=%u, min_tok=%u)\n",
                c->has_native_nvfp4 ? "direct QAT-checkpoint" : "G256-converted",
                c->nvfp4_mode,
                nvfp4_min_tok(c->has_native_nvfp4));
        }
        const uint64_t n_grp_max = kmax / 256u;
        GLM_TRY(ar.alloc(&c->h_fp4_in, mt * kmax));
        GLM_TRY(ar.alloc(&c->fp4_q1, mt * n_grp_max * 16u));
        GLM_TRY(ar.alloc(&c->fp4_q2, mt * n_grp_max * 16u));
        GLM_TRY(ar.alloc(&c->fp4_sf1, mt * n_grp_max * 4u));
        GLM_TRY(ar.alloc(&c->fp4_sf2, mt * n_grp_max * 4u));
        GLM_TRY(ar.alloc(&c->fp4_gscale, mt));
        GLM_TRY(ar.alloc(&c->fp4_usum, mt * n_grp_max));
        GLM_TRY(ar.alloc(&c->swiglu_bf16, mt * d.ff));
        GLM_TRY(ar.alloc(&c->fp4_amax, mt));
        GLM_TRY(cudaMemset(c->fp4_amax, 0, mt * sizeof(uint32_t)));
    }

    GLM_TRY(ar.alloc(&c->x, mt * d.d));
    GLM_TRY(ar.alloc(&c->embd_override, mt * d.d));
    GLM_TRY(ar.alloc(&c->f, mt * d.d));
    GLM_TRY(ar.alloc(&c->hidden, mt * d.d));
    GLM_TRY(ar.alloc(&c->attn_out, mt * q_dim));
    uint32_t s_qkvg = 1, s_o = 1, s_gu = 1, s_dn = 1;
    for (const Layer& l : c->layers) {
        if (l.qkvg.split > s_qkvg) s_qkvg = l.qkvg.split;
        if (l.o.split > s_o) s_o = l.o.split;
        if (l.gu.split > s_gu) s_gu = l.gu.split;
        if (l.down.split > s_dn) s_dn = l.down.split;
    }
    // Non-overlapping intra-pass float scratch slab:
    //   Stage A: y_qkvg + attn_part (Attention)
    //   Stage B: y_o                (Attention Output Proj -> vec_ffn_in)
    //   Stage C: y_gu               (FFN Gate/Up Proj -> vec_swiglu)
    //   Stage D: y_head             (Final LM Head after all layers complete)
    const uint64_t qkvg_elems = ((static_cast<uint64_t>(s_qkvg) * mt * c->qkvg_rows() + 63ull) & ~63ull);
    uint64_t part_elems = mt * d.n_kv_heads * attn_slices() * attn_part_stride(d.head_dim);
    if (d.head_dim == 128u && (d.n_heads / d.n_kv_heads) >= 8u) {
        const uint64_t n_tg_tree = (GLM_MAX_TREE + 15u) / 16u;
        const uint64_t n_hsub = ((d.n_heads / d.n_kv_heads) + 7u) / 8u;
        const uint64_t max_sp = attn_slices() * 2u;
        const uint64_t tree_sp = max_sp >= 8u ? 8u : (max_sp >= 1u ? max_sp : 1u);
        const uint64_t tree_part_elems = n_tg_tree * d.n_kv_heads * n_hsub * tree_sp * (128ull * 132ull);
        if (tree_part_elems > part_elems) {
            part_elems = tree_part_elems;
        }
    }
    const uint64_t stage_a = qkvg_elems + part_elems;
    const uint64_t stage_b = static_cast<uint64_t>(s_o) * mt * d.d;
    const uint64_t stage_c = static_cast<uint64_t>(s_gu) * mt * 2u * d.ff;
    const uint64_t stage_d = c->head.tiles != nullptr
        ? (static_cast<uint64_t>(c->head.split) * mt * d.vocab)
        : 0ull;
    uint64_t work_elems = stage_a;
    if (stage_b > work_elems) work_elems = stage_b;
    if (stage_c > work_elems) work_elems = stage_c;
    if (stage_d > work_elems) work_elems = stage_d;
    float* work_slab = nullptr;
    GLM_TRY(ar.alloc(&work_slab, work_elems));
    c->work_slab_bytes = work_elems * sizeof(float);
    c->y_qkvg = work_slab;
    c->attn_part = work_slab + qkvg_elems;
    c->attn_part_elems = work_elems - qkvg_elems;
    c->y_o = work_slab;
    c->y_gu = work_slab;
    if (c->head.tiles != nullptr) {
        c->y_head = work_slab;
        GLM_TRY(ar.alloc(&c->decide_hidden, static_cast<uint64_t>(GLM_MAX_SLOTS) * d.d));
        GLM_TRY(ar.alloc(&c->decide_qidx, GLM_MAX_SLOTS));
        GLM_TRY(ar.alloc(&c->decide_specs, GLM_MAX_SLOTS));
        GLM_TRY(ar.alloc(&c->decide_out, GLM_MAX_SLOTS));
        c->mask_stride = (d.vocab + 31u) / 32u;
        GLM_TRY(ar.alloc(&c->logit_masks, static_cast<uint64_t>(GLM_MAX_TOK) * c->mask_stride));
        GLM_TRY(cudaMemset(c->logit_masks, 0xFF, static_cast<size_t>(GLM_MAX_TOK) * c->mask_stride * sizeof(uint32_t)));
    }
    {
        const size_t lora_tbl_elems =
            static_cast<size_t>(GLM_MAX_LORAS + 1u) * (d.n_layers + 1u) * GLM_LORA_PROJ_COUNT;
        c->host_lora_table.resize(lora_tbl_elems, GlmLoraDevProj{nullptr, nullptr, 0u, 0.0f});
        GLM_TRY(ar.upload(&c->d_lora_table, c->host_lora_table.data(), lora_tbl_elems));
        GLM_TRY(ar.alloc(&c->lora_tmp, static_cast<uint64_t>(mt) * GLM_MAX_LORA_RANK));
        if (c->n_loras > 0u && c->h_fp4_in == nullptr) {
            GLM_TRY(ar.alloc(&c->h_fp4_in, mt * kmax));
        }
    }
    GLM_TRY(ar.alloc(&c->y_dn, s_dn * mt * d.d));
    c->max_tap_layer = 0u;
    for (uint32_t i = 0; i < d.n_taps; ++i) {
        if (d.tap_layers[i] > c->max_tap_layer) {
            c->max_tap_layer = d.tap_layers[i];
        }
    }
    const uint64_t tap_elems = mt * (d.n_taps == 0 ? 1u : d.n_taps) * d.d;
    c->bf16_taps = (c->fast_prefill || c->use_nvfp4) && (d.n_taps * d.d >= 4096u);
    if (c->bf16_taps) {
        GLM_TRY(ar.alloc(&c->taps_bf16, tap_elems));
        GLM_TRY(cudaMemset(c->taps_bf16, 0, tap_elems * sizeof(uint16_t)));
    } else {
        GLM_TRY(ar.alloc(&c->taps, tap_elems));
        GLM_TRY(cudaMemset(c->taps, 0, tap_elems * sizeof(float)));
    }
    GLM_TRY(ar.alloc(&c->step, 1));
    GLM_TRY(cudaMemset(c->step, 0, sizeof(GlmStep)));
    GLM_TRY(ar.alloc(&c->tree, 1));
    for (Layer& l : c->layers) {
        GLM_TRY(ar.alloc(&l.node_k, static_cast<uint64_t>(GLM_MAX_TREE) * kv_dim));
        GLM_TRY(ar.alloc(&l.node_v, static_cast<uint64_t>(GLM_MAX_TREE) * kv_dim));
    }

    c->nvfp4_kv = (d.flags & GLM_FLAG_NVFP4_KV) != 0u && d.head_dim == 128u;
    c->q4_kv = ((d.flags & GLM_FLAG_Q4_KV) != 0u && d.head_dim == 128u) || c->nvfp4_kv;
    c->fp8_kv = (d.flags & GLM_FLAG_FP8_KV) != 0u || c->q4_kv;
    c->paged_swa = (d.flags & GLM_FLAG_PAGED_SWA) != 0u;
    c->max_slots = c->paged_swa
        ? (d.max_slots == 0u ? 1u : (d.max_slots > GLM_MAX_SLOTS ? GLM_MAX_SLOTS : d.max_slots))
        : 1u;
    uint64_t swa_cap16 = 0;
    uint64_t glob_cap16 = 0;
    if (c->paged_swa) {
        // Exact non-power-of-two circular ring tile count saves 34%-41% SWA ring VRAM per slot
        // while guaranteeing `ring_tiles >= ceil((window + max_tok + 31) / 16) + 2` (`168 >= 161` tiles)
        // so a full `max_tok`-token prefill chunk's `glm_kv_kernel` never clobbers the prior 2,048-key SWA window!
        uint32_t ring_tiles = (d.window + d.max_tok + GLM_MAX_TREE + 15u) / 16u + 4u;
        const uint32_t min_safe_tiles = (d.window + d.max_tok + 31u) / 16u + 2u;
        if (ring_tiles < min_safe_tiles) {
            ring_tiles = min_safe_tiles;
        }
        c->swa_ring_tiles = ring_tiles;
        c->max_pages = (d.kv_cap + GLM_PAGE_TOKENS - 1u) / GLM_PAGE_TOKENS;
        size_t free_b = 0;
        size_t total_b = 0;
        const bool have_mem = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        uint32_t n_glob = 0;
        for (const Layer& l : c->layers) {
            if (!l.swa) ++n_glob;
        }
        const uint64_t swa_elem_b = c->fp8_kv ? 1ull : sizeof(__half);
        const uint64_t swa_per_slot_b =
            static_cast<uint64_t>(c->layers.size() - n_glob) * 2ull * ring_tiles * 16ull * kv_dim * swa_elem_b;
        const uint64_t page_b = c->nvfp4_kv
            ? (static_cast<uint64_t>(n_glob) * GLM_PAGE_TILES * d.n_kv_heads * (18ull * d.head_dim))
            : (c->q4_kv
                ? (static_cast<uint64_t>(n_glob) * GLM_PAGE_TILES * d.n_kv_heads * (17ull * d.head_dim))
                : (static_cast<uint64_t>(n_glob) * 2ull * GLM_PAGE_TOKENS * kv_dim * (c->fp8_kv ? 1ull : sizeof(__half))));
        const bool tiny_vram = have_mem && total_b < (20ull << 30);
        const bool small_vram = have_mem && total_b < (28ull << 30);
        const uint32_t default_reserve_mb = (d.n_taps > 0u && d.cuda_device == 0u)
            ? (small_vram ? 1824u : (c->has_native_nvfp4 ? 2880u : 2688u))
            : (tiny_vram ? 352u : 512u);
        const uint64_t reserve_b =
            static_cast<uint64_t>(env_u32("LOOPY_GLIMMER_VRAM_RESERVE_MB", default_reserve_mb)) * 1024ull * 1024ull;
        const uint32_t min_pages = c->max_pages < 128u ? c->max_pages : 128u;
        if (have_mem && swa_per_slot_b > 0 && c->max_slots > 1u) {
            const uint64_t min_need = min_pages * page_b + reserve_b;
            if (free_b <= min_need + swa_per_slot_b) {
                c->max_slots = 1u;
            } else {
                const uint32_t fit_slots = static_cast<uint32_t>((free_b - min_need) / swa_per_slot_b);
                if (fit_slots < c->max_slots) {
                    c->max_slots = fit_slots < 1u ? 1u : fit_slots;
                }
            }
        }
        swa_cap16 = static_cast<uint64_t>(c->max_slots) * ring_tiles * 16u;
        if (d.total_pages != 0u) {
            c->total_pages = d.total_pages;
        } else {
            const bool mega_pool = (d.flags & GLM_FLAG_MEGA_POOL) != 0u
                || env_u32("LOOPY_GLIMMER_MEGA_POOL", 0u) != 0u;
            const bool want_head_screen = c->head.tiles != nullptr && c->tp == nullptr
                && (c->head.wmode == GLM_WMODE_NVFP4 || c->head.wmode == GLM_WMODE_G256)
                && d.vocab >= 32768u && d.d >= 2048u && d.act16 == 0u
                && env_u32("LOOPY_GLIMMER_HEAD_SCREEN", 0u) != 0u;
            const uint64_t screen_reserve_b = want_head_screen ? (216ull * 1024ull * 1024ull) : 0ull;
            const uint64_t dfl_extra_slots_b = (d.n_taps > 0u && d.cuda_device == 0u && c->max_slots > 16u)
                ? (static_cast<uint64_t>(c->max_slots - 16u) * 6ull * 1024ull * 1024ull)
                : 0ull;
            const uint64_t eff_reserve_b = reserve_b
                + (mega_pool ? (384ull * 1024ull * 1024ull) : 0ull)
                + screen_reserve_b
                + dfl_extra_slots_b;
            const uint64_t upper_pages = mega_pool
                ? 262144ull
                : static_cast<uint64_t>(c->max_pages);
            c->total_pages = upper_pages > 262144ull ? 262144u : static_cast<uint32_t>(upper_pages);
            if (have_mem && page_b > 0) {
                const uint64_t swa_b = static_cast<uint64_t>(c->max_slots) * swa_per_slot_b;
                if (swa_b + static_cast<uint64_t>(c->total_pages) * page_b + eff_reserve_b > free_b) {
                    const uint64_t avail = free_b > (swa_b + eff_reserve_b) ? (free_b - swa_b - eff_reserve_b) : 0ull;
                    uint32_t fit_pages = static_cast<uint32_t>(avail / page_b);
                    if (fit_pages < min_pages) fit_pages = min_pages;
                    if (fit_pages < c->total_pages) c->total_pages = fit_pages;
                }
            }
            if (mega_pool && c->max_slots == 1u && c->total_pages > c->max_pages) {
                c->max_pages = c->total_pages;
            }
        }
        const uint64_t pt_elems = static_cast<uint64_t>(c->max_slots) * c->max_pages;
        c->host_page_table.assign(static_cast<size_t>(pt_elems), 0u);
        GLM_TRY(ar.upload(&c->page_table, c->host_page_table.data(), pt_elems));
        c->slot_pages.resize(c->max_slots);
        c->page_ref.assign(c->total_pages, 0u);
        c->free_pages.reserve(c->total_pages);
        for (uint32_t p = c->total_pages; p > 0u; --p) {
            c->free_pages.push_back(p - 1u);
        }
        glob_cap16 = static_cast<uint64_t>(c->total_pages) * GLM_PAGE_TOKENS;
    } else {
        swa_cap16 = (static_cast<uint64_t>(d.kv_cap) + 15u) / 16u * 16u;
        glob_cap16 = swa_cap16;
    }
    for (Layer& l : c->layers) {
        const uint64_t cap16 = l.swa ? swa_cap16 : glob_cap16;
        if (!l.swa && c->nvfp4_kv) {
            const uint64_t cap_tiles = cap16 / 16u;
            const uint64_t k4_len = cap16 * d.n_kv_heads * 64u;
            const uint64_t ksf_len = cap16 * d.n_kv_heads * 8u;
            const uint64_t v4_len = cap_tiles * d.n_kv_heads * 64u * 16u;
            const uint64_t vsf_len = cap_tiles * d.n_kv_heads * 8u * 16u;
            GLM_TRY(ar.alloc(&l.kv_k4, k4_len));
            GLM_TRY(ar.alloc(&l.kv_v4, v4_len));
            GLM_TRY(ar.alloc(&l.kv_k_sf, ksf_len));
            GLM_TRY(ar.alloc(&l.kv_v_sf, vsf_len));
            GLM_TRY(cudaMemset(l.kv_k4, 0, k4_len));
            GLM_TRY(cudaMemset(l.kv_v4, 0, v4_len));
            GLM_TRY(cudaMemset(l.kv_k_sf, 0, ksf_len));
            GLM_TRY(cudaMemset(l.kv_v_sf, 0, vsf_len));
        } else if (!l.swa && c->q4_kv) {
            const uint64_t cap_tiles = cap16 / 16u;
            const uint64_t k4_len = cap16 * d.n_kv_heads * 64u;
            const uint64_t ks_len = cap16 * d.n_kv_heads * 2u;
            const uint64_t v4_len = cap_tiles * d.n_kv_heads * 64u * 16u;
            const uint64_t vs_len = cap_tiles * d.n_kv_heads * 2u * 16u;
            GLM_TRY(ar.alloc(&l.kv_k4, k4_len));
            GLM_TRY(ar.alloc(&l.kv_v4, v4_len));
            GLM_TRY(ar.alloc(&l.kv_ks, ks_len));
            GLM_TRY(ar.alloc(&l.kv_vs, vs_len));
            GLM_TRY(cudaMemset(l.kv_k4, 0, k4_len));
            GLM_TRY(cudaMemset(l.kv_v4, 0, v4_len));
            GLM_TRY(cudaMemset(l.kv_ks, 0, ks_len * sizeof(__half)));
            GLM_TRY(cudaMemset(l.kv_vs, 0, vs_len * sizeof(__half)));
        } else if (c->fp8_kv) {
            GLM_TRY(ar.alloc(&l.kv_k8, cap16 * kv_dim));
            GLM_TRY(ar.alloc(&l.kv_v8, cap16 * kv_dim));
            GLM_TRY(cudaMemset(l.kv_k8, 0, cap16 * kv_dim));
            GLM_TRY(cudaMemset(l.kv_v8, 0, cap16 * kv_dim));
        } else {
            GLM_TRY(ar.alloc(&l.kv_k, cap16 * kv_dim));
            GLM_TRY(ar.alloc(&l.kv_v, cap16 * kv_dim));
            GLM_TRY(cudaMemset(l.kv_k, 0, cap16 * kv_dim * sizeof(__half)));
            GLM_TRY(cudaMemset(l.kv_v, 0, cap16 * kv_dim * sizeof(__half)));
        }
    }
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_vec_kernel), (kVWarps + kmax) * sizeof(float)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16>), 2u * GLM_TILED_SLAB(16u)));
    GLM_TRY(glm_fast_init_kernels());

    // Build 2-Stage 1-Bit Sign-Screened LM Head index (`~170.3 MiB` for `202,048 x 6,656`) when VRAM headroom permits.
    if (c->head.tiles != nullptr && c->tp == nullptr
        && (c->head.wmode == GLM_WMODE_NVFP4 || c->head.wmode == GLM_WMODE_G256)
        && d.vocab >= 32768u && d.d >= 2048u && d.act16 == 0u
        && env_u32("LOOPY_GLIMMER_HEAD_SCREEN", 0u) != 0u) {
        const uint64_t n_tiles_head = static_cast<uint64_t>(c->head.n_rt) * c->head.n_groups;
        const uint64_t sign_bytes = n_tiles_head * (32ull * sizeof(uint4) + 8ull * sizeof(uint32_t));
        const uint64_t scratch_bytes = static_cast<uint64_t>(256u) * c->head.n_rt * sizeof(float)
            + 2048ull * sizeof(uint32_t) + 32768ull * sizeof(uint32_t);
        size_t free_hs = 0, total_hs = 0;
        if (cudaMemGetInfo(&free_hs, &total_hs) == cudaSuccess
            && free_hs >= sign_bytes + scratch_bytes + (384ull * 1024ull * 1024ull)) {
            if (ar.alloc(&c->head_sign_bits, n_tiles_head * 32ull) == cudaSuccess
                && ar.alloc(&c->head_sign_scales, n_tiles_head * 8ull) == cudaSuccess
                && ar.alloc(&c->head_tile_scores, static_cast<uint64_t>(256u) * c->head.n_rt) == cudaSuccess
                && ar.alloc(&c->head_sel_tiles, 2048ull) == cudaSuccess
                && ar.alloc(&c->head_sel_row_map, 32768ull) == cudaSuccess) {
                GlmHeadSignBuildArgs ba = {};
                ba.tiles = c->head.tiles;
                ba.sign_bits = c->head_sign_bits;
                ba.sign_scales = c->head_sign_scales;
                ba.n_rt = c->head.n_rt;
                ba.n_groups = c->head.n_groups;
                ba.wmode = c->head.wmode;
                if (glm_launch_build_head_sign_index(c->ln.stream, ba) == cudaSuccess
                    && cudaStreamSynchronize(c->ln.stream) == cudaSuccess) {
                    if (c->cuda_dev == 0) {
                        fprintf(
                            stderr,
                            "[glimmer] 2-Stage 1-Bit Sign-Screened LM Head active: %u tiles (%.1f MiB, Draft top-512 / Target top-1024)\n",
                            c->head.n_rt,
                            static_cast<double>(sign_bytes) / (1024.0 * 1024.0));
                    }
                } else {
                    c->head_sign_bits = nullptr;
                    c->head_sign_scales = nullptr;
                    cudaGetLastError();
                }
            } else {
                c->head_sign_bits = nullptr;
                c->head_sign_scales = nullptr;
                cudaGetLastError();
            }
        }
    }

    if (c->paged_swa) {
        std::vector<GlmGlobalKvLayerPtrs> glob_ptrs;
        std::vector<GlmRingKvLayerPtrs> swa_ptrs;
        const bool use_kv8 = c->fp8_kv || c->q4_kv;
        for (const Layer& l : c->layers) {
            if (l.swa) {
                GlmRingKvLayerPtrs rp = {};
                rp.k_ring = use_kv8 ? l.kv_k8 : reinterpret_cast<uint8_t*>(l.kv_k);
                rp.v_ring = use_kv8 ? l.kv_v8 : reinterpret_cast<uint8_t*>(l.kv_v);
                swa_ptrs.push_back(rp);
            } else {
                GlmGlobalKvLayerPtrs gp = {};
                if (c->nvfp4_kv) {
                    gp.k_main = l.kv_k4;
                    gp.v_main = l.kv_v4;
                    gp.k_scale = l.kv_k_sf;
                    gp.v_scale = l.kv_v_sf;
                } else if (c->q4_kv) {
                    gp.k_main = l.kv_k4;
                    gp.v_main = l.kv_v4;
                    gp.k_scale = reinterpret_cast<uint8_t*>(l.kv_ks);
                    gp.v_scale = reinterpret_cast<uint8_t*>(l.kv_vs);
                } else if (c->fp8_kv) {
                    gp.k_main = l.kv_k8;
                    gp.v_main = l.kv_v8;
                } else {
                    gp.k_main = reinterpret_cast<uint8_t*>(l.kv_k);
                    gp.v_main = reinterpret_cast<uint8_t*>(l.kv_v);
                }
                glob_ptrs.push_back(gp);
            }
        }
        c->n_glob_layers = static_cast<uint32_t>(glob_ptrs.size());
        c->n_swa_layers = static_cast<uint32_t>(swa_ptrs.size());
        if (!glob_ptrs.empty()) {
            GLM_TRY(ar.upload(&c->d_glob_kv_ptrs, glob_ptrs.data(), glob_ptrs.size()));
        }
        if (!swa_ptrs.empty()) {
            GLM_TRY(ar.upload(&c->d_swa_kv_ptrs, swa_ptrs.data(), swa_ptrs.size()));
        }
    }

    // Optional Tier-2 Pinned Host DRAM Radix KV Cache (`--kv-host-cache-gib` / `LOOPY_GLIMMER_HOST_KV_GB`).
    float host_kv_gb = d.host_kv_cache_gb;
    if (host_kv_gb <= 0.0f) {
        if (const char* e = getenv("LOOPY_GLIMMER_HOST_KV_GIB")) {
            const float parsed = strtof(e, nullptr);
            if (parsed > 0.0f) host_kv_gb = parsed;
        }
    }
    if (host_kv_gb <= 0.0f) {
        if (const char* e = getenv("LOOPY_GLIMMER_HOST_KV_GB")) {
            const float parsed = strtof(e, nullptr);
            if (parsed > 0.0f) host_kv_gb = parsed;
        }
    }
    if (c->paged_swa && host_kv_gb > 0.0f) {
        c->host_page_stride = c->compute_global_page_bytes();
        if (c->host_page_stride > 0u) {
            const double target_b = static_cast<double>(host_kv_gb) * (1024.0 * 1024.0 * 1024.0);
            uint32_t want_pages = static_cast<uint32_t>(target_b / static_cast<double>(c->host_page_stride));
            if (want_pages < 4u) want_pages = 4u;
            uint8_t* hptr = nullptr;
            uint8_t* hdev_ptr = nullptr;
            bool pinned = false;
            uint32_t got_pages = want_pages;
            for (int attempt = 0; attempt < 3 && got_pages >= 4u; ++attempt) {
                const size_t bytes = static_cast<size_t>(got_pages) * c->host_page_stride;
                if (cudaHostAlloc(
                        reinterpret_cast<void**>(&hptr),
                        bytes,
                        cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                    pinned = true;
                    void* dp = nullptr;
                    if (cudaHostGetDevicePointer(&dp, hptr, 0) == cudaSuccess) {
                        hdev_ptr = static_cast<uint8_t*>(dp);
                    } else {
                        cudaGetLastError();
                    }
                    break;
                }
                cudaGetLastError();
                got_pages /= 2u;
            }
            if (hptr == nullptr) {
                got_pages = want_pages;
                void* mptr = nullptr;
                const size_t bytes = static_cast<size_t>(got_pages) * c->host_page_stride;
                if (posix_memalign(&mptr, 4096u, bytes) == 0 && mptr != nullptr) {
                    hptr = static_cast<uint8_t*>(mptr);
                    pinned = false;
                }
            }
            if (hptr != nullptr) {
                c->host_kv_pool = hptr;
                c->host_kv_dev_pool = hdev_ptr;
                c->host_kv_pinned = pinned;
                c->host_kv_max_pages = got_pages;
                c->host_free_slots.reserve(got_pages);
                for (uint32_t hs = got_pages; hs > 0u; --hs) {
                    c->host_free_slots.push_back(hs - 1u);
                }
                if (pinned) {
                    if (cudaStreamCreateWithFlags(&c->dma_stream, cudaStreamNonBlocking) != cudaSuccess
                        || cudaEventCreateWithFlags(&c->ev_main_ready, cudaEventDisableTiming) != cudaSuccess
                        || cudaEventCreateWithFlags(&c->ev_dma_done, cudaEventDisableTiming) != cudaSuccess) {
                        if (c->ev_main_ready != nullptr) { cudaEventDestroy(c->ev_main_ready); c->ev_main_ready = nullptr; }
                        if (c->ev_dma_done != nullptr) { cudaEventDestroy(c->ev_dma_done); c->ev_dma_done = nullptr; }
                        if (c->dma_stream != nullptr) { cudaStreamDestroy(c->dma_stream); c->dma_stream = nullptr; }
                        cudaGetLastError();
                    }
                }
                if (c->cuda_dev == 0) {
                    const double actual_gib =
                        (static_cast<double>(got_pages) * static_cast<double>(c->host_page_stride))
                        / (1024.0 * 1024.0 * 1024.0);
                    fprintf(
                        stderr,
                        "[glimmer] Tier-2 Host %s Radix KV Cache active: %.2f GiB (%u pages, %llu tokens capacity)\n",
                        pinned ? "Pinned-DMA" : "DRAM",
                        actual_gib,
                        got_pages,
                        static_cast<unsigned long long>(got_pages) * GLM_PAGE_TOKENS);
                }
            }
        }
    }

    c->finalized = true;
    return cudaSuccess;
}

int32_t loopy_glm_enable_tp2(uint64_t handle0, uint64_t handle1) {
    Ctx* c0 = as_ctx(handle0);
    Ctx* c1 = as_ctx(handle1);
    if (c0 == nullptr || c1 == nullptr || !c0->finalized || !c1->finalized
        || c0->tp != nullptr || c1->tp != nullptr || c0->cuda_dev == c1->cuda_dev
        || c0->d.d != c1->d.d || c0->d.n_layers != c1->d.n_layers || c0->d.max_tok != c1->d.max_tok
        || c0->d.n_layers * 2u + 2u > kMaxTp2Steps) {
        return cudaErrorInvalidValue;
    }

    // Align shared capacity across both shards so page-table IDs match 1-to-1.
    const uint32_t common_slots = c0->max_slots < c1->max_slots ? c0->max_slots : c1->max_slots;
    c0->max_slots = common_slots;
    c1->max_slots = common_slots;
    if (c0->paged_swa && c1->paged_swa) {
        const uint32_t common_pages = c0->total_pages < c1->total_pages ? c0->total_pages : c1->total_pages;
        c0->total_pages = common_pages;
        c1->total_pages = common_pages;
        c0->page_ref.assign(common_pages, 0u);
        c1->page_ref.assign(common_pages, 0u);
        c0->free_pages.clear();
        c1->free_pages.clear();
        for (uint32_t p = common_pages; p > 0u; --p) {
            c0->free_pages.push_back(p - 1u);
            c1->free_pages.push_back(p - 1u);
        }
    }

    Tp2Coord* tp = new (std::nothrow) Tp2Coord();
    if (tp == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    tp->c0 = c0;
    tp->c1 = c1;

    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, c0->cuda_dev, c1->cuda_dev) == cudaSuccess
        && cudaDeviceCanAccessPeer(&can10, c1->cuda_dev, c0->cuda_dev) == cudaSuccess
        && can01 != 0 && can10 != 0) {
        cudaSetDevice(c0->cuda_dev);
        const cudaError_t e0 = cudaDeviceEnablePeerAccess(c1->cuda_dev, 0);
        if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        cudaSetDevice(c1->cuda_dev);
        const cudaError_t e1 = cudaDeviceEnablePeerAccess(c0->cuda_dev, 0);
        if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        tp->p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled)
                  && (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
    }
    tp->host_mapped_ring = !tp->p2p_ok;
    fprintf(
        stderr,
        "[glimmer] zero-NCCL TP=2 transport (GPU %d <-> GPU %d): %s\n",
        c0->cuda_dev,
        c1->cuda_dev,
        tp->p2p_ok ? "direct PCIe P2P BAR" : "portable UVA zero-copy mapped ring");

    const size_t ring_bytes = static_cast<size_t>(c0->d.max_tok) * c0->d.d * sizeof(float);
    cudaError_t err = cudaSuccess;
    for (int r = 0; r < 2; ++r) {
        const int dev = (r == 0) ? c0->cuda_dev : c1->cuda_dev;
        cudaSetDevice(dev);
        for (uint32_t st = 0; st < kMaxTp2Steps; ++st) {
            err = cudaEventCreateWithFlags(&tp->ev_pub[r][st], cudaEventDisableTiming);
            if (err != cudaSuccess) { destroy_tp2(tp); return err; }
            err = cudaEventCreateWithFlags(&tp->ev_done[r][st], cudaEventDisableTiming);
            if (err != cudaSuccess) { destroy_tp2(tp); return err; }
        }
        for (int s = 0; s < 4; ++s) {
            if (tp->host_mapped_ring) {
                err = cudaHostAlloc(&tp->ring_host[r][s], ring_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
                if (err != cudaSuccess) { destroy_tp2(tp); return err; }
            } else {
                err = cudaMalloc(&tp->ring_dev[r][s], ring_bytes);
                if (err != cudaSuccess) { destroy_tp2(tp); return err; }
            }
        }
    }
    for (int v = 0; v < 2; ++v) {
        const int dev_v = (v == 0) ? c0->cuda_dev : c1->cuda_dev;
        cudaSetDevice(dev_v);
        for (int owner = 0; owner < 2; ++owner) {
            for (int s = 0; s < 4; ++s) {
                if (tp->host_mapped_ring) {
                    err = cudaHostGetDevicePointer(&tp->ring_view[v][owner][s], tp->ring_host[owner][s], 0);
                    if (err != cudaSuccess) { destroy_tp2(tp); return err; }
                } else {
                    tp->ring_view[v][owner][s] = tp->ring_dev[owner][s];
                }
            }
        }
    }
    cudaSetDevice(c0->cuda_dev);

    // Cross-device stream events run outside single-device CUDA Graph capture.
    c0->use_graph = false;
    c1->use_graph = false;
    c0->ln.pdl = false;
    c1->ln.pdl = false;
    destroy_graphs(c0->graphs);
    destroy_graphs(c1->graphs);

    c0->tp_rank = 0;
    c1->tp_rank = 1;
    c0->tp = tp;
    c1->tp = tp;
    c0->owns_tp = true;
    fprintf(
        stderr,
        "[glimmer] enabled zero-NCCL CUDA TP=2 across GPU %d + GPU %d (transport=%s)\n",
        c0->cuda_dev,
        c1->cuda_dev,
        tp->p2p_ok ? "direct-P2P-BAR-events" : "mapped-zero-copy-ring-events");
    return cudaSuccess;
}

int32_t loopy_glm_seq_len_slot(uint64_t handle, uint32_t slot, uint32_t* out) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out == nullptr || slot >= c->max_slots) {
        return cudaErrorInvalidValue;
    }
    *out = c->slot_len[slot];
    return cudaSuccess;
}

int32_t loopy_glm_seq_len(uint64_t handle, uint32_t* out) {
    return loopy_glm_seq_len_slot(handle, 0u, out);
}

int32_t loopy_glm_free_pages(uint64_t handle, uint32_t* out) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = c->paged_swa ? c->effective_free_pages() : 0u;
    return cudaSuccess;
}

int32_t loopy_glm_total_pages(uint64_t handle, uint32_t* out) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = c->paged_swa ? c->total_pages : 0u;
    return cudaSuccess;
}

int32_t loopy_glm_max_slots(uint64_t handle, uint32_t* out) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = c->max_slots;
    return cudaSuccess;
}

int32_t loopy_glm_truncate_slot(uint64_t handle, uint32_t slot, uint32_t len) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || slot >= c->max_slots) {
        return cudaErrorInvalidValue;
    }
    c->truncate_slot(slot, len);
    return cudaSuccess;
}

int32_t loopy_glm_truncate(uint64_t handle, uint32_t len) {
    return loopy_glm_truncate_slot(handle, 0u, len);
}

int32_t loopy_glm_radix_match_and_load(
    uint64_t handle, uint64_t dfl_handle, uint32_t slot, const uint32_t* tokens,
    uint32_t max_match_tokens, uint32_t* out_matched
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || out_matched == nullptr || slot >= c->max_slots) {
        return cudaErrorInvalidValue;
    }
    *out_matched = 0u;
    if (!c->paged_swa || tokens == nullptr || max_match_tokens < 16u) {
        return cudaSuccess;
    }
    const uint32_t max_aligned = (max_match_tokens / 16u) * 16u;
    const uint32_t n_full_blocks = max_aligned / GLM_PAGE_TOKENS;
    struct MatchedEntry {
        uint64_t hash;
        uint64_t parent_hash;
        uint32_t block_idx;
        uint32_t block_len;
        uint32_t phys_or_hslot;
        uint32_t cum_len;
        bool from_tier2;
    };
    std::vector<MatchedEntry> matched;
    matched.reserve(n_full_blocks + 1u);

    uint64_t ph = c->slot_lora_radix_seed(slot);
    uint32_t full_matched = 0u;
    for (uint32_t b = 0; b < n_full_blocks; ++b) {
        const uint64_t h = hash_tokens_span(ph, tokens + b * GLM_PAGE_TOKENS, GLM_PAGE_TOKENS);
        auto it = c->radix_blocks.find(h);
        if (it != c->radix_blocks.end() && it->second.block_idx == b && it->second.block_len == GLM_PAGE_TOKENS) {
            matched.push_back(MatchedEntry{h, ph, b, GLM_PAGE_TOKENS, it->second.phys_page, (b + 1u) * GLM_PAGE_TOKENS, false});
            ph = h;
            full_matched = b + 1u;
            continue;
        }
        auto t2 = c->tier2_blocks.find(h);
        if (t2 != c->tier2_blocks.end() && t2->second.block_idx == b && t2->second.block_len == GLM_PAGE_TOKENS) {
            matched.push_back(MatchedEntry{h, ph, b, GLM_PAGE_TOKENS, t2->second.host_slot, (b + 1u) * GLM_PAGE_TOKENS, true});
            ph = h;
            full_matched = b + 1u;
            continue;
        }
        break;
    }
    // Probe 16-token sub-page tail block on the frontier page (`full_matched * 256 .. + rem16`).
    const uint32_t rem_max = max_aligned - full_matched * GLM_PAGE_TOKENS;
    const uint32_t probe_cap = rem_max < (GLM_PAGE_TOKENS - 16u) ? rem_max : (GLM_PAGE_TOKENS - 16u);
    for (uint32_t sub = probe_cap; sub >= 16u; sub -= 16u) {
        const uint64_t h = hash_tokens_span(ph, tokens + full_matched * GLM_PAGE_TOKENS, sub);
        auto it = c->radix_blocks.find(h);
        if (it != c->radix_blocks.end() && it->second.block_idx == full_matched && it->second.block_len == sub) {
            matched.push_back(MatchedEntry{h, ph, full_matched, sub, it->second.phys_page, full_matched * GLM_PAGE_TOKENS + sub, false});
            break;
        }
        auto t2 = c->tier2_blocks.find(h);
        if (t2 != c->tier2_blocks.end() && t2->second.block_idx == full_matched && t2->second.block_len == sub) {
            matched.push_back(MatchedEntry{h, ph, full_matched, sub, t2->second.host_slot, full_matched * GLM_PAGE_TOKENS + sub, true});
            break;
        }
        if (sub == 16u) break;
    }
    const uint32_t valid_entries = static_cast<uint32_t>(matched.size());
    if (valid_entries == 0u) {
        return cudaSuccess;
    }

    // Find the longest matched prefix entry that also has an intact SWA ring tail snapshot.
    Dfl* dfl = as_dfl(dfl_handle);
    const bool need_dfl = (dfl != nullptr && slot < dfl->max_slots && dfl->ring_tiles != 0u);
    uint32_t chosen_entries = 0u;
    RadixSwaSnap* chosen_snap = nullptr;
    for (uint32_t ne = valid_entries; ne > 0u; --ne) {
        const uint64_t eh = matched[ne - 1u].hash;
        const uint32_t want_len = matched[ne - 1u].cum_len;
        for (RadixSwaSnap& sn : c->radix_snaps) {
            if (sn.hash == eh && sn.seq_len == want_len
                && (!need_dfl || !sn.dfl_host.empty())) {
                chosen_entries = ne;
                chosen_snap = &sn;
                break;
            }
        }
        if (chosen_snap != nullptr) break;
    }
    if (chosen_snap == nullptr || chosen_entries == 0u) {
        return cudaSuccess;
    }

    uint32_t needed_t2_pages = 0u;
    for (uint32_t b = 0; b < chosen_entries; ++b) {
        if (matched[b].from_tier2) ++needed_t2_pages;
    }

    c->truncate_slot(slot, 0u);
    // Guard all matched Tier-1 VRAM pages by bumping `page_ref` before allocating VRAM pages for Tier-2 DMA promotion!
    const uint64_t tick = ++c->radix_tick;
    std::vector<uint32_t> resolved_pages(chosen_entries, 0u);
    for (uint32_t b = 0; b < chosen_entries; ++b) {
        if (!matched[b].from_tier2) {
            const uint32_t pg = matched[b].phys_or_hslot;
            resolved_pages[b] = pg;
            c->radix_blocks[matched[b].hash].last_tick = tick;
            c->page_ref[pg] += 1u;
            if (c->tp != nullptr && c->tp->c1 != nullptr) {
                c->tp->c1->page_ref[pg] += 1u;
            }
        }
    }

    if (needed_t2_pages > 0u) {
        if (c->effective_free_pages() < needed_t2_pages) {
            // Roll back guarded refs if VRAM is completely pinned by active running slots
            for (uint32_t b = 0; b < chosen_entries; ++b) {
                if (!matched[b].from_tier2) {
                    c->release_phys_page(resolved_pages[b]);
                }
            }
            return cudaSuccess;
        }
        std::vector<uint2> dma_pairs;
        dma_pairs.reserve(needed_t2_pages);
        for (uint32_t b = 0; b < chosen_entries; ++b) {
            if (!matched[b].from_tier2) continue;
            uint32_t new_pg = 0u;
            if (!c->alloc_phys_page(new_pg)) {
                for (uint32_t k = 0; k < chosen_entries; ++k) {
                    if (!matched[k].from_tier2 || k < b) {
                        c->release_phys_page(resolved_pages[k]);
                    }
                }
                return cudaSuccess;
            }
            const uint32_t hslot = matched[b].phys_or_hslot;
            dma_pairs.push_back(make_uint2(new_pg, hslot));
            resolved_pages[b] = new_pg;
        }
        GLM_TRY(c->copy_global_pages_host_dma_batch(dma_pairs.data(), static_cast<uint32_t>(dma_pairs.size()), false));
        if (c->tp != nullptr && c->tp->c1 != nullptr) {
            GLM_TRY(c->tp->c1->copy_global_pages_host_dma_batch(dma_pairs.data(), static_cast<uint32_t>(dma_pairs.size()), false));
            GLM_TRY(cudaSetDevice(c->cuda_dev));
        }
        for (uint32_t b = 0; b < chosen_entries; ++b) {
            if (!matched[b].from_tier2) continue;
            const uint32_t new_pg = resolved_pages[b];
            const uint32_t hslot = matched[b].phys_or_hslot;
            // Promote block from Tier-2 Host Pinned DRAM back to Tier-1 VRAM (`1` ref for radix_blocks + `1` ref for `slot` = `2`).
            c->page_ref[new_pg] = 2u;
            if (c->tp != nullptr && c->tp->c1 != nullptr) {
                c->tp->c1->page_ref[new_pg] = 2u;
            }
            RadixBlock rb = {};
            rb.hash = matched[b].hash;
            rb.parent_hash = matched[b].parent_hash;
            rb.block_idx = matched[b].block_idx;
            rb.block_len = matched[b].block_len;
            rb.phys_page = new_pg;
            rb.pin_children = 0u;
            rb.last_tick = tick;
            for (const auto& kv : c->radix_blocks) {
                if (kv.second.parent_hash == rb.hash) {
                    rb.pin_children += 1u;
                }
            }
            c->radix_blocks[rb.hash] = rb;
            if (rb.block_idx > 0u) {
                auto pit = c->radix_blocks.find(rb.parent_hash);
                if (pit != c->radix_blocks.end()) {
                    pit->second.pin_children += 1u;
                }
            }
            c->tier2_blocks.erase(rb.hash);
            c->host_free_slots.push_back(hslot);
            ++c->host_kv_promoted_pages;
        }
    }

    std::vector<uint32_t>& sp = c->slot_pages[slot];
    sp.reserve(chosen_entries);
    for (uint32_t b = 0; b < chosen_entries; ++b) {
        const uint32_t pg = resolved_pages[b];
        sp.push_back(pg);
        c->host_page_table[static_cast<size_t>(slot) * c->max_pages + b] = pg;
    }
    GLM_TRY(c->sync_page_table_span(slot, 0u, chosen_entries));

    // Restore SWA ring tail onto Shard 0 (and Shard 1 if TP=2) + optional DFlash-2 SWA tail.
    chosen_snap->last_tick = tick;
    GLM_TRY(save_or_restore_swa_tail(
        c, slot, chosen_snap->first_lt, chosen_snap->n_tiles, chosen_snap->swa_host[0], false));
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(save_or_restore_swa_tail(
            c->tp->c1, slot, chosen_snap->first_lt, chosen_snap->n_tiles, chosen_snap->swa_host[1], false));
        GLM_TRY(cudaSetDevice(c->cuda_dev));
    }
    const uint32_t matched_len = matched[chosen_entries - 1u].cum_len;
    c->slot_len[slot] = matched_len;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->slot_len[slot] = matched_len;
    }
    if (need_dfl) {
        GLM_TRY(save_or_restore_dfl_tail(
            dfl, slot, chosen_snap->dfl_first_lt, chosen_snap->dfl_n_tiles, chosen_snap->dfl_host, false));
        dfl->slot_ctx[slot] = matched_len;
        dfl->async_injected_valid = false;
    }
    *out_matched = matched_len;
    return cudaSuccess;
}

int32_t loopy_glm_radix_insert(
    uint64_t handle, uint64_t dfl_handle, uint32_t slot, const uint32_t* tokens,
    uint32_t n_valid_tokens
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || slot >= c->max_slots) {
        return cudaErrorInvalidValue;
    }
    if (!c->paged_swa || tokens == nullptr) {
        return cudaSuccess;
    }
    const uint32_t raw_avail = n_valid_tokens < c->slot_len[slot] ? n_valid_tokens : c->slot_len[slot];
    const uint32_t l_end = (raw_avail / 16u) * 16u;
    if (l_end < 16u) {
        return cudaSuccess;
    }
    const uint32_t n_pages = (l_end + GLM_PAGE_TOKENS - 1u) / GLM_PAGE_TOKENS;
    if (n_pages == 0u || c->slot_pages[slot].size() < n_pages) {
        return cudaSuccess;
    }
    // Only cache a partial tail page when `c->slot_len[slot] == l_end` so subsequent tokens beyond `l_end`
    // have not overwritten later slots of that physical page without CoW separation.
    if ((l_end % GLM_PAGE_TOKENS) != 0u && c->slot_len[slot] != l_end) {
        return cudaSuccess;
    }

    const uint64_t tick = ++c->radix_tick;
    uint64_t ph = c->slot_lora_radix_seed(slot);
    for (uint32_t b = 0; b < n_pages; ++b) {
        const uint32_t chunk_len = (b + 1u == n_pages && (l_end % GLM_PAGE_TOKENS) != 0u)
            ? (l_end % GLM_PAGE_TOKENS)
            : GLM_PAGE_TOKENS;
        const uint64_t h = hash_tokens_span(ph, tokens + b * GLM_PAGE_TOKENS, chunk_len);
        auto it = c->radix_blocks.find(h);
        if (it == c->radix_blocks.end()) {
            // If a stale copy also existed in Tier-2, drop the Tier-2 copy so L1/L2 stay exclusive.
            auto t2 = c->tier2_blocks.find(h);
            if (t2 != c->tier2_blocks.end()) {
                c->host_free_slots.push_back(t2->second.host_slot);
                c->tier2_blocks.erase(t2);
            }
            const uint32_t pg = c->slot_pages[slot][b];
            RadixBlock rb = {};
            rb.hash = h;
            rb.parent_hash = ph;
            rb.block_idx = b;
            rb.block_len = chunk_len;
            rb.phys_page = pg;
            rb.pin_children = 0u;
            rb.last_tick = tick;
            for (const auto& kv : c->radix_blocks) {
                if (kv.second.parent_hash == h) {
                    rb.pin_children += 1u;
                }
            }
            c->radix_blocks.emplace(h, rb);
            c->page_ref[pg] += 1u;
            if (c->tp != nullptr && c->tp->c1 != nullptr) {
                c->tp->c1->page_ref[pg] += 1u;
            }
            if (b > 0u) {
                auto pit = c->radix_blocks.find(ph);
                if (pit != c->radix_blocks.end()) {
                    pit->second.pin_children += 1u;
                }
            }
        } else {
            it->second.last_tick = tick;
        }
        ph = h;
    }

    // Snapshot SWA ring tail at `l_end` (`16`-token tile aligned) if those tiles are still intact in the ring.
    const uint32_t end_tiles = l_end / 16u;
    const uint32_t win_tiles = (c->d.window + 15u) / 16u;
    const uint32_t snap_tiles = end_tiles < win_tiles ? end_tiles : win_tiles;
    const uint32_t first_lt = end_tiles - snap_tiles;
    const uint32_t cur_newest_lt = (c->slot_len[slot] + 15u) / 16u;
    if (cur_newest_lt - first_lt >= c->swa_ring_tiles) {
        // SWA ring has wrapped past `first_lt`; cannot snapshot this boundary anymore.
        return cudaSuccess;
    }
    Dfl* dfl = as_dfl(dfl_handle);
    const bool has_dfl = (dfl != nullptr && slot < dfl->max_slots && dfl->ring_tiles != 0u
                          && dfl->slot_ctx[slot] >= l_end);
    for (RadixSwaSnap& sn : c->radix_snaps) {
        if (sn.hash == ph && sn.seq_len == l_end) {
            sn.last_tick = tick;
            if (has_dfl && sn.dfl_host.empty()) {
                const uint32_t dw_tiles = (dfl->d.window + 15u) / 16u;
                sn.dfl_n_tiles = end_tiles < dw_tiles ? end_tiles : dw_tiles;
                sn.dfl_first_lt = end_tiles - sn.dfl_n_tiles;
                if (((dfl->slot_ctx[slot] + 15u) / 16u) - sn.dfl_first_lt < dfl->ring_tiles) {
                    GLM_TRY(save_or_restore_dfl_tail(dfl, slot, sn.dfl_first_lt, sn.dfl_n_tiles, sn.dfl_host, true));
                }
            }
            return cudaSuccess;
        }
    }

    const size_t max_radix_snaps = c->host_kv_max_pages > 0u
        ? (c->host_kv_max_pages > 128u ? static_cast<size_t>(c->host_kv_max_pages) : 128u)
        : 32u;
    if (c->radix_snaps.size() >= max_radix_snaps) {
        size_t victim = 0;
        for (size_t i = 1; i < c->radix_snaps.size(); ++i) {
            if (c->radix_snaps[i].last_tick < c->radix_snaps[victim].last_tick) {
                victim = i;
            }
        }
        GLM_TRY(cudaStreamSynchronize(c->ln.stream));
        if (has_dfl) {
            GLM_TRY(cudaStreamSynchronize(dfl->ln.stream));
        }
        c->radix_snaps.erase(c->radix_snaps.begin() + static_cast<ptrdiff_t>(victim));
    }

    RadixSwaSnap sn = {};
    sn.hash = ph;
    sn.seq_len = l_end;
    sn.first_lt = first_lt;
    sn.n_tiles = snap_tiles;
    sn.last_tick = tick;
    GLM_TRY(save_or_restore_swa_tail(c, slot, first_lt, snap_tiles, sn.swa_host[0], true));
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(save_or_restore_swa_tail(c->tp->c1, slot, first_lt, snap_tiles, sn.swa_host[1], true));
        GLM_TRY(cudaSetDevice(c->cuda_dev));
    }
    if (has_dfl) {
        const uint32_t dw_tiles = (dfl->d.window + 15u) / 16u;
        sn.dfl_n_tiles = end_tiles < dw_tiles ? end_tiles : dw_tiles;
        sn.dfl_first_lt = end_tiles - sn.dfl_n_tiles;
        if (((dfl->slot_ctx[slot] + 15u) / 16u) - sn.dfl_first_lt < dfl->ring_tiles) {
            GLM_TRY(save_or_restore_dfl_tail(dfl, slot, sn.dfl_first_lt, sn.dfl_n_tiles, sn.dfl_host, true));
        }
    }
    c->radix_snaps.push_back(std::move(sn));
    return cudaSuccess;
}

int32_t loopy_glm_host_kv_stats(
    uint64_t handle, uint32_t* out_used_pages, uint32_t* out_max_pages,
    uint64_t* out_evicted_pages, uint64_t* out_promoted_pages
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (out_used_pages != nullptr) *out_used_pages = static_cast<uint32_t>(c->tier2_blocks.size());
    if (out_max_pages != nullptr) *out_max_pages = c->host_kv_max_pages;
    if (out_evicted_pages != nullptr) *out_evicted_pages = c->host_kv_evicted_pages;
    if (out_promoted_pages != nullptr) *out_promoted_pages = c->host_kv_promoted_pages;
    return cudaSuccess;
}

int32_t loopy_glm_set_logit_mask(
    uint64_t handle, uint32_t mask_slot, const uint32_t* mask_words, uint32_t n_words
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || c->logit_masks == nullptr || mask_words == nullptr
        || mask_slot >= GLM_MAX_TOK || n_words == 0u || n_words > c->mask_stride) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    return cudaMemcpyAsync(
        c->logit_masks + static_cast<uint64_t>(mask_slot) * c->mask_stride,
        mask_words,
        static_cast<size_t>(n_words) * sizeof(uint32_t),
        cudaMemcpyHostToDevice,
        c->ln.stream);
}

int32_t loopy_glm_set_skip_taps(uint64_t handle, uint32_t skip) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr) {
        return cudaErrorInvalidValue;
    }
    c->skip_next_taps = (skip != 0u);
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->skip_next_taps = c->skip_next_taps;
    }
    return cudaSuccess;
}

int32_t loopy_glm_lora_add(uint64_t handle, float alpha_over_rank, uint32_t* out_lora_id) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out_lora_id == nullptr || c->n_loras >= GLM_MAX_LORAS) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    if (c->finalized && c->h_fp4_in == nullptr && c->kmax_cached > 0u) {
        GLM_TRY(c->lora_arena.alloc(&c->h_fp4_in, static_cast<uint64_t>(c->d.max_tok) * c->kmax_cached));
    }
    const uint32_t lid = ++c->n_loras;
    c->lora_alpha_over_r[lid] = alpha_over_rank;
    *out_lora_id = lid;
    return cudaSuccess;
}

int32_t loopy_glm_lora_set_proj(
    uint64_t handle, uint32_t lora_id, uint32_t layer, uint32_t proj_slot, uint32_t rank,
    const uint16_t* a_bf16, uint32_t in_cols, const uint16_t* b_bf16, uint32_t out_rows
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || lora_id == 0u || lora_id > c->n_loras || proj_slot >= GLM_LORA_PROJ_COUNT
        || rank == 0u || rank > GLM_MAX_LORA_RANK || a_bf16 == nullptr || b_bf16 == nullptr) {
        return cudaErrorInvalidValue;
    }
    const uint32_t layer_slot = (proj_slot == GLM_LORA_HEAD) ? c->d.n_layers : layer;
    if (proj_slot != GLM_LORA_HEAD && layer >= c->d.n_layers) {
        return cudaErrorInvalidValue;
    }
    uint32_t want_in = c->d.d;
    uint32_t want_out = c->d.d;
    switch (proj_slot) {
        case GLM_LORA_ATTN_Q:
        case GLM_LORA_ATTN_GATE:
            want_in = c->d.d;
            want_out = c->q_dim();
            break;
        case GLM_LORA_ATTN_K:
        case GLM_LORA_ATTN_V:
            want_in = c->d.d;
            want_out = c->kv_dim();
            break;
        case GLM_LORA_ATTN_O:
            want_in = c->q_dim();
            want_out = c->d.d;
            break;
        case GLM_LORA_FFN_GATE:
        case GLM_LORA_FFN_UP:
            want_in = c->d.d;
            want_out = c->d.ff;
            break;
        case GLM_LORA_FFN_DOWN:
            want_in = c->d.ff;
            want_out = c->d.d;
            break;
        case GLM_LORA_HEAD:
            want_in = c->d.d;
            want_out = c->d.vocab;
            break;
        default:
            return cudaErrorInvalidValue;
    }
    if (in_cols != want_in || out_rows != want_out) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    uint16_t* d_a = nullptr;
    uint16_t* d_b = nullptr;
    GLM_TRY(c->lora_arena.upload(&d_a, a_bf16, static_cast<uint64_t>(rank) * in_cols));
    GLM_TRY(c->lora_arena.upload(&d_b, b_bf16, static_cast<uint64_t>(out_rows) * rank));
    if (rank > c->max_lora_rank) {
        // If max_lora_rank grew after graphs were already captured with LoRA, invalidate graphs once.
        if (c->finalized && !c->graphs.empty()) {
            destroy_graphs(c->graphs);
        }
        c->max_lora_rank = rank;
    }
    if (c->finalized && !c->lora_proj_present[proj_slot] && !c->graphs.empty()) {
        destroy_graphs(c->graphs);
    }
    c->lora_proj_present[proj_slot] = true;

    const size_t layer_stride = static_cast<size_t>(c->d.n_layers + 1u);
    if (c->host_lora_table.empty()) {
        c->host_lora_table.resize(
            static_cast<size_t>(GLM_MAX_LORAS + 1u) * layer_stride * GLM_LORA_PROJ_COUNT,
            GlmLoraDevProj{nullptr, nullptr, 0u, 0.0f});
    }
    const size_t idx = (static_cast<size_t>(lora_id) * layer_stride + layer_slot) * GLM_LORA_PROJ_COUNT + proj_slot;
    GlmLoraDevProj entry = {d_a, d_b, rank, c->lora_alpha_over_r[lora_id]};
    c->host_lora_table[idx] = entry;
    if (c->d_lora_table != nullptr) {
        GLM_TRY(cudaMemcpyAsync(
            c->d_lora_table + idx,
            &entry,
            sizeof(GlmLoraDevProj),
            cudaMemcpyHostToDevice,
            c->ln.stream));
        GLM_TRY(cudaStreamSynchronize(c->ln.stream));
    }
    return cudaSuccess;
}

int32_t loopy_glm_set_slot_lora(uint64_t handle, uint32_t slot, uint32_t lora_id, float scale) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || slot >= GLM_MAX_SLOTS || lora_id > c->n_loras) {
        return cudaErrorInvalidValue;
    }
    c->slot_lora_id[slot] = static_cast<uint16_t>(lora_id);
    c->slot_lora_scale[slot] = (lora_id == 0u) ? 0.0f : scale;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->slot_lora_id[slot] = c->slot_lora_id[slot];
        c->tp->c1->slot_lora_scale[slot] = c->slot_lora_scale[slot];
    }
    return cudaSuccess;
}

int32_t loopy_glm_forward_slot_sampled(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, const float* embd_override,
    const uint8_t* embd_mask, uint32_t n, uint32_t head_mode, const GlmSampleParam* sample_last,
    uint32_t* out_tok, float* out_val
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || tokens == nullptr || n == 0 || n > c->d.max_tok
        || slot >= c->max_slots || head_mode > GLM_HEAD_LAST
        || static_cast<uint64_t>(c->slot_len[slot]) + n > c->d.kv_cap) {
        return cudaErrorInvalidValue;
    }
    if ((embd_override != nullptr) != (embd_mask != nullptr)) {
        return cudaErrorInvalidValue;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (tokens[i] >= c->d.vocab) {
            return cudaErrorInvalidValue;
        }
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    GLM_TRY(c->ensure_slot_pages(slot, c->slot_len[slot] + n));
    const cudaStream_t s = c->ln.stream;
    const bool skip_taps = c->skip_next_taps;
    c->skip_next_taps = false;
    c->pass_skip_taps = skip_taps;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->skip_next_taps = false;
        c->tp->c1->pass_skip_taps = skip_taps;
    }

    // Padded `{128, 256, 384, 512}` Single-Pass Tail Prefill:
    // Rounds `32 < n <= max_tok` single-GPU prefill tails up to one of 4 static CUDA-graphed buckets
    // (`m_pad in {128, 256, 384, 512}` capped to `max_tok`), clamping KV/tap writes to `t < n` (`st->n_tok`).
    static const bool pad_prefill_on = env_u32("LOOPY_GLIMMER_PAD_PREFILL", 1u) != 0u;
    uint32_t m_pad = n;
    if (pad_prefill_on && c->fast_prefill && c->tp == nullptr && head_mode != GLM_HEAD_ALL
        && n > 32u && c->d.head_dim == 128u && (c->d.n_heads / c->d.n_kv_heads) >= 8u) {
        const uint32_t raw_b = n <= 128u ? 128u : (n <= 256u ? 256u : (n <= 384u ? 384u : 512u));
        m_pad = raw_b < c->d.max_tok ? raw_b : c->d.max_tok;
        if (m_pad < n) m_pad = n;
    }

    Dfl* af = c->attached_dfl;
    if (af != nullptr) {
        af->async_injected_valid = false;
    }
    static const bool async_dfl_on = env_u32("LOOPY_GLIMMER_ASYNC_TAPS", 1u) != 0u;
    const bool async_dfl = async_dfl_on && c->tp == nullptr && !skip_taps
        && head_mode != GLM_HEAD_ALL && af != nullptr && af->finalized
        && af->inject_stream != nullptr && slot < af->max_slots
        && af->slot_ctx[slot] == c->slot_len[slot]
        && m_pad <= af->max_tok
        && static_cast<uint64_t>(af->slot_ctx[slot]) + n + GLM_MAX_BLOCK <= af->d.ctx_cap
        && c->d.n_taps > 0u && c->max_tap_layer < c->d.n_layers;
    c->pass_async_dfl = async_dfl;
    if (async_dfl) {
        af->host_step.pos0 = af->slot_ctx[slot];
        af->host_step.n_tok = n;
        af->host_step.slot0 = slot;
        af->host_step.batch_mode = 0u;
        af->host_step.has_embd_override = 0u;
        GLM_TRY(af->h2d_ring.upload(af->step, &af->host_step, offsetof(GlmStep, tok_slot), s));
    }

    c->host_step.pos0 = c->slot_len[slot];
    c->host_step.n_tok = n;
    c->host_step.slot0 = slot;
    c->host_step.batch_mode = 0u;
    c->host_step.n_fa2_tiles = 0u;
    c->ragged_long_ctx = false;
    c->host_step.has_embd_override = embd_override != nullptr ? 1u : 0u;
    const uint32_t hn = head_mode == GLM_HEAD_NONE ? 0u : (head_mode == GLM_HEAD_LAST ? 1u : m_pad);
    c->prepare_pass_lora_for_single_slot(slot, m_pad, hn);
    if (sample_last != nullptr && head_mode == GLM_HEAD_LAST && sample_last->temp > 0.0f && sample_last->top_k != 1u) {
        c->host_step.has_sampling = 1u;
        c->host_step.sample_on[0] = 1u;
        c->host_step.sample_temp[0] = sample_last->temp;
        c->host_step.sample_top_p[0] = sample_last->top_p;
        c->host_step.sample_min_p[0] = sample_last->min_p;
        c->host_step.sample_top_k[0] = sample_last->top_k;
        c->host_step.sample_u[0] = sample_last->rng_u;
    } else {
        c->host_step.has_sampling = 0u;
    }
    if (sample_last != nullptr && head_mode == GLM_HEAD_LAST && sample_last->has_mask != 0u
        && sample_last->mask_slot < GLM_MAX_TOK) {
        c->host_step.has_logit_mask = 1u;
        c->host_step.mask_row[0] = static_cast<int32_t>(sample_last->mask_slot);
    } else {
        c->host_step.has_logit_mask = 0u;
    }
    if (embd_mask != nullptr) {
        memcpy(c->host_step.embd_mask, embd_mask, n * sizeof(uint8_t));
        if (m_pad > n) {
            memset(c->host_step.embd_mask + n, 0, (m_pad - n) * sizeof(uint8_t));
        }
        GLM_TRY(cudaMemcpyAsync(
            c->embd_override,
            embd_override,
            static_cast<size_t>(n) * c->d.d * sizeof(float),
            cudaMemcpyHostToDevice,
            s));
        if (c->tp != nullptr && c->tp->c1 != nullptr) {
            GLM_TRY(cudaSetDevice(c->tp->c1->cuda_dev));
            GLM_TRY(cudaMemcpyAsync(
                c->tp->c1->embd_override,
                embd_override,
                static_cast<size_t>(n) * c->d.d * sizeof(float),
                cudaMemcpyHostToDevice,
                c->tp->c1->ln.stream));
            GLM_TRY(cudaSetDevice(c->cuda_dev));
        }
    }
    memcpy(c->host_step.tok, tokens, n * sizeof(uint32_t));
    if (m_pad > n) {
        memset(c->host_step.tok + n, 0, (m_pad - n) * sizeof(uint32_t));
    }
    const bool screen_head = can_screen_target_head(c, hn);
    c->pass_screen_head = screen_head;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(run_forward_tp2(c, m_pad, head_mode, false, false));
    } else {
        GLM_TRY(c->h2d_ring.upload(c->step, &c->host_step, offsetof(GlmStep, out_tok), s));
        const uint64_t key = static_cast<uint64_t>(m_pad)
            | (static_cast<uint64_t>(head_mode) << 32)
            | (c->pass_has_lora ? (1ull << 45) : 0ull)
            | (c->host_step.pos0 >= 4096u ? (1ull << 47) : 0ull)
            | (skip_taps ? (1ull << 55) : 0ull)
            | (async_dfl ? (1ull << 56) : 0ull)
            | (screen_head ? (1ull << 57) : 0ull);
        const bool graph_ok = c->use_graph
            && (m_pad <= 32u || m_pad == 128u || m_pad == 256u || m_pad == 384u || m_pad == c->d.max_tok);
        GLM_TRY(run_pass(s, graph_ok, c->graphs, key, [&] {
            return record_forward(c, m_pad, head_mode, false, false);
        }));
    }
    c->pass_screen_head = false;
    c->last_head_screened = screen_head;
    c->pass_skip_taps = false;
    c->pass_async_dfl = false;
    if (hn != 0u) {
        GLM_TRY(cudaMemcpyAsync(c->host_step.out_tok, c->step->out_tok, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        GLM_TRY(cudaMemcpyAsync(c->host_step.out_val, c->step->out_val, hn * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    GLM_TRY(cudaStreamSynchronize(s));
    if (out_tok != nullptr) {
        memcpy(out_tok, c->host_step.out_tok, hn * sizeof(uint32_t));
    }
    if (out_val != nullptr) {
        memcpy(out_val, c->host_step.out_val, hn * sizeof(float));
    }
    if (async_dfl && af != nullptr) {
        af->async_injected_valid = true;
        af->async_injected_slot = slot;
        af->async_injected_pos0 = af->slot_ctx[slot];
        af->async_injected_n = n;
    }
    c->slot_len[slot] += n;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->slot_len[slot] = c->slot_len[slot];
    }
    c->last_n = n;
    c->last_head = head_mode;
    c->tree_pending = 0;
    return cudaSuccess;
}

int32_t loopy_glm_forward_slot(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, const float* embd_override,
    const uint8_t* embd_mask, uint32_t n, uint32_t head_mode, uint32_t* out_tok, float* out_val
) {
    return loopy_glm_forward_slot_sampled(
        handle, slot, tokens, embd_override, embd_mask, n, head_mode, nullptr, out_tok, out_val);
}

int32_t loopy_glm_forward(
    uint64_t handle, const uint32_t* tokens, uint32_t n, uint32_t head_mode, uint32_t* out_tok,
    float* out_val
) {
    return loopy_glm_forward_slot(handle, 0u, tokens, nullptr, nullptr, n, head_mode, out_tok, out_val);
}

int32_t loopy_glm_step_batch_sampled(
    uint64_t handle, uint32_t n_active, const uint32_t* slots, const uint32_t* tokens,
    const GlmSampleParam* sample_params, uint32_t* out_tok, float* out_val
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || slots == nullptr || tokens == nullptr || n_active == 0u
        || n_active > c->max_slots || n_active > c->d.max_tok) {
        return cudaErrorInvalidValue;
    }
    uint8_t seen[GLM_MAX_SLOTS] = {};
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t sl = slots[i];
        if (sl >= c->max_slots || tokens[i] >= c->d.vocab || seen[sl] != 0u
            || static_cast<uint64_t>(c->slot_len[sl]) + 1u > c->d.kv_cap) {
            return cudaErrorInvalidValue;
        }
        seen[sl] = 1u;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    uint32_t any_sample = 0u;
    uint32_t any_mask = 0u;
    bool any_lora = false;
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t sl = slots[i];
        GLM_TRY(c->ensure_slot_pages(sl, c->slot_len[sl] + 1u));
        c->host_step.tok_slot[i] = sl;
        c->host_step.tok_pos[i] = c->slot_len[sl];
        c->host_step.tok_end_pos[i] = c->slot_len[sl];
        c->host_step.tok[i] = tokens[i];
        const uint16_t lid = (c->n_loras > 0u) ? c->slot_lora_id[sl] : 0u;
        const float lsc = (lid != 0u) ? c->slot_lora_scale[sl] : 0.0f;
        if (lid != 0u && lsc != 0.0f) any_lora = true;
        c->host_step.tok_lora_id[i] = lid;
        c->host_step.tok_lora_scale[i] = lsc;
        c->host_step.head_lora_id[i] = lid;
        c->host_step.head_lora_scale[i] = lsc;
        if (sample_params != nullptr && sample_params[i].temp > 0.0f && sample_params[i].top_k != 1u) {
            any_sample = 1u;
            c->host_step.sample_on[i] = 1u;
            c->host_step.sample_temp[i] = sample_params[i].temp;
            c->host_step.sample_top_p[i] = sample_params[i].top_p;
            c->host_step.sample_min_p[i] = sample_params[i].min_p;
            c->host_step.sample_top_k[i] = sample_params[i].top_k;
            c->host_step.sample_u[i] = sample_params[i].rng_u;
        } else {
            c->host_step.sample_on[i] = 0u;
        }
        if (sample_params != nullptr && sample_params[i].has_mask != 0u && sample_params[i].mask_slot < GLM_MAX_TOK) {
            any_mask = 1u;
            c->host_step.mask_row[i] = static_cast<int32_t>(sample_params[i].mask_slot);
        } else {
            c->host_step.mask_row[i] = -1;
        }
    }
    c->pass_has_lora = any_lora;
    c->ragged_long_ctx = false;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->pass_has_lora = any_lora;
        c->tp->c1->ragged_long_ctx = false;
    }
    const cudaStream_t s = c->ln.stream;
    c->host_step.pos0 = 0u;
    c->host_step.n_tok = n_active;
    c->host_step.slot0 = 0u;
    c->host_step.batch_mode = 1u;
    c->host_step.n_fa2_tiles = 0u;
    c->host_step.has_embd_override = 0u;
    c->host_step.has_sampling = any_sample;
    c->host_step.has_logit_mask = any_mask;
    const bool screen_head = can_screen_target_head(c, n_active);
    c->pass_screen_head = screen_head;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(run_forward_tp2(c, n_active, GLM_HEAD_ALL, false, true));
    } else {
        GLM_TRY(c->h2d_ring.upload(c->step, &c->host_step, offsetof(GlmStep, out_tok), s));
        const uint64_t key = static_cast<uint64_t>(n_active)
            | (static_cast<uint64_t>(GLM_HEAD_ALL) << 32)
            | (1ull << 42)
            | (c->pass_has_lora ? (1ull << 45) : 0ull)
            | (screen_head ? (1ull << 57) : 0ull);
        const bool graph_ok = c->use_graph
            && (n_active <= 32u || (n_active <= c->max_slots && (n_active % 8u == 0u)));
        GLM_TRY(run_pass(s, graph_ok, c->graphs, key, [&] { return record_forward(c, n_active, GLM_HEAD_ALL, false, true); }));
    }
    c->pass_screen_head = false;
    c->last_head_screened = screen_head;
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_tok, c->step->out_tok, n_active * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_val, c->step->out_val, n_active * sizeof(float), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));
    if (out_tok != nullptr) {
        memcpy(out_tok, c->host_step.out_tok, n_active * sizeof(uint32_t));
    }
    if (out_val != nullptr) {
        memcpy(out_val, c->host_step.out_val, n_active * sizeof(float));
    }
    for (uint32_t i = 0; i < n_active; ++i) {
        c->slot_len[slots[i]] += 1u;
        if (c->tp != nullptr && c->tp->c1 != nullptr) {
            c->tp->c1->slot_len[slots[i]] = c->slot_len[slots[i]];
        }
    }
    c->tree_pending = 0;
    c->last_n = n_active;
    c->last_head = GLM_HEAD_ALL;
    return cudaSuccess;
}

int32_t loopy_glm_step_batch(
    uint64_t handle, uint32_t n_active, const uint32_t* slots, const uint32_t* tokens,
    uint32_t* out_tok, float* out_val
) {
    return loopy_glm_step_batch_sampled(handle, n_active, slots, tokens, nullptr, out_tok, out_val);
}

int32_t loopy_glm_step_batch_spec_masked(
    uint64_t handle, uint64_t dfl_handle, uint32_t n_active, const uint32_t* slots,
    const uint32_t* cand_tokens, const uint32_t* cand_offsets, const uint32_t* cand_counts,
    const GlmSampleParam* sample_params, const int32_t* cand_mask_slots,
    uint32_t* out_emitted, uint32_t* out_counts
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || slots == nullptr || cand_tokens == nullptr
        || cand_offsets == nullptr || cand_counts == nullptr || out_emitted == nullptr
        || out_counts == nullptr || n_active == 0u || n_active > c->max_slots) {
        return cudaErrorInvalidValue;
    }
    uint8_t seen[GLM_MAX_SLOTS] = {};
    uint32_t total_m = 0u;
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t sl = slots[i];
        const uint32_t off = cand_offsets[i];
        const uint32_t cnt = cand_counts[i];
        if (sl >= c->max_slots || seen[sl] != 0u || cnt == 0u || off != total_m
            || total_m + cnt > c->d.max_tok
            || static_cast<uint64_t>(c->slot_len[sl]) + cnt > c->d.kv_cap) {
            return cudaErrorInvalidValue;
        }
        for (uint32_t j = 0; j < cnt; ++j) {
            if (cand_tokens[off + j] >= c->d.vocab) {
                return cudaErrorInvalidValue;
            }
        }
        seen[sl] = 1u;
        total_m += cnt;
    }

    GLM_TRY(cudaSetDevice(c->cuda_dev));
    uint32_t any_sample = 0u;
    uint32_t any_mask = 0u;
    uint32_t n_fa2 = 0u;
    uint32_t max_slot_pos = 0u;
    bool any_lora = false;
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t sl = slots[i];
        const uint32_t off = cand_offsets[i];
        const uint32_t cnt = cand_counts[i];
        const uint32_t base_pos = c->slot_len[sl];
        if (base_pos > max_slot_pos) max_slot_pos = base_pos;
        GLM_TRY(c->ensure_slot_pages(sl, base_pos + cnt));
        for (uint32_t j = 0; j < cnt; j += 16u) {
            if (n_fa2 < GLM_MAX_FA2_TILES) {
                GlmFa2Tile& ft = c->host_step.fa2_tiles[n_fa2++];
                ft.slot = sl;
                ft.tok_off = off + j;
                ft.tile_pos0 = base_pos + j;
                ft.n_valid = (cnt - j) < 16u ? (cnt - j) : 16u;
            }
        }
        const bool do_sp = sample_params != nullptr && sample_params[i].temp > 0.0f && sample_params[i].top_k != 1u;
        const uint16_t lid = (c->n_loras > 0u) ? c->slot_lora_id[sl] : 0u;
        const float lsc = (lid != 0u) ? c->slot_lora_scale[sl] : 0.0f;
        if (lid != 0u && lsc != 0.0f) any_lora = true;
        uint32_t rng_bits = 0u;
        if (do_sp) {
            memcpy(&rng_bits, &sample_params[i].rng_u, sizeof(uint32_t));
        }
        uint32_t rng_state = do_sp ? (rng_bits ^ (0x9E3779B9u * (i + 1u))) : 0u;
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t t = off + j;
            c->host_step.tok_slot[t] = sl;
            c->host_step.tok_pos[t] = base_pos + j;
            c->host_step.tok_end_pos[t] = base_pos + j;
            c->host_step.tok[t] = cand_tokens[t];
            c->host_step.tok_lora_id[t] = lid;
            c->host_step.tok_lora_scale[t] = lsc;
            c->host_step.head_lora_id[t] = lid;
            c->host_step.head_lora_scale[t] = lsc;
            if (do_sp) {
                any_sample = 1u;
                c->host_step.sample_on[t] = 1u;
                c->host_step.sample_temp[t] = sample_params[i].temp;
                c->host_step.sample_top_p[t] = sample_params[i].top_p;
                c->host_step.sample_min_p[t] = sample_params[i].min_p;
                c->host_step.sample_top_k[t] = sample_params[i].top_k;
                if (j == 0u) {
                    c->host_step.sample_u[t] = sample_params[i].rng_u;
                } else {
                    rng_state += 0x9E3779B9u;
                    uint32_t z = rng_state;
                    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
                    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
                    z = z ^ (z >> 16);
                    c->host_step.sample_u[t] = static_cast<float>(z >> 8) * (1.0f / 16777216.0f);
                }
            } else {
                c->host_step.sample_on[t] = 0u;
            }
            if (cand_mask_slots != nullptr && cand_mask_slots[t] >= 0
                && static_cast<uint32_t>(cand_mask_slots[t]) < GLM_MAX_TOK) {
                any_mask = 1u;
                c->host_step.mask_row[t] = cand_mask_slots[t];
            } else {
                c->host_step.mask_row[t] = -1;
            }
        }
    }
    c->pass_has_lora = any_lora;
    c->ragged_long_ctx = false;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->pass_has_lora = any_lora;
        c->tp->c1->ragged_long_ctx = false;
    }

    const cudaStream_t s = c->ln.stream;
    const uint32_t use_fa2_tiles = (c->fast_prefill && total_m >= 16u && n_fa2 > 0u) ? n_fa2 : 0u;
    c->ragged_long_ctx = (max_slot_pos >= 2048u);
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->ragged_long_ctx = c->ragged_long_ctx;
    }
    c->host_step.pos0 = 0u;
    c->host_step.n_tok = total_m;
    c->host_step.slot0 = 0u;
    c->host_step.batch_mode = 1u;
    c->host_step.n_fa2_tiles = use_fa2_tiles;
    c->host_step.has_embd_override = 0u;
    c->host_step.has_sampling = any_sample;
    c->host_step.has_logit_mask = any_mask;
    const bool screen_head = can_screen_target_head(c, total_m);
    c->pass_screen_head = screen_head;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(run_forward_tp2(c, total_m, GLM_HEAD_ALL, false, true));
    } else {
        GLM_TRY(c->h2d_ring.upload(c->step, &c->host_step, offsetof(GlmStep, out_tok), s));
        const uint64_t key = static_cast<uint64_t>(total_m)
            | (static_cast<uint64_t>(GLM_HEAD_ALL) << 32)
            | (1ull << 42)
            | (c->pass_has_lora ? (1ull << 45) : 0ull)
            | (static_cast<uint64_t>(use_fa2_tiles & 0xFFu) << 46)
            | (c->ragged_long_ctx ? (1ull << 54) : 0ull)
            | (screen_head ? (1ull << 57) : 0ull);
        const bool graph_ok = c->use_graph
            && (total_m <= 128u || total_m == c->d.max_tok)
            && (c->graphs.size() < 64u || c->graphs.count(key) > 0u);
        GLM_TRY(run_pass(s, graph_ok, c->graphs, key, [&] { return record_forward(c, total_m, GLM_HEAD_ALL, false, true); }));
    }
    c->pass_screen_head = false;
    c->last_head_screened = screen_head;
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_tok, c->step->out_tok, total_m * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_val, c->step->out_val, total_m * sizeof(float), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));

    c->last_n = total_m;
    c->last_head = GLM_HEAD_ALL;

    Dfl* dfl = as_dfl(dfl_handle);
    uint32_t n_scatter = 0u;
    if (dfl != nullptr && n_active > 1u && c->tp == nullptr && dfl->ring_tiles != 0u) {
        for (uint32_t i = 0; i < n_active; ++i) {
            const uint32_t sl = slots[i];
            const uint32_t off = cand_offsets[i];
            const uint32_t cnt = cand_counts[i];
            uint32_t n_emit = 0u;
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t g = c->host_step.out_tok[off + j];
                out_emitted[off + n_emit] = g;
                ++n_emit;
                if (j + 1u < cnt && g == cand_tokens[off + j + 1u]) {
                    continue;
                }
                break;
            }
            out_counts[i] = n_emit;
            c->slot_len[sl] += n_emit;
            c->trim_slot_pages(sl);
            c->tree_pending = 0;
            if (sl < dfl->max_slots) {
                dfl->async_injected_valid = false;
                for (uint32_t j = 0; j < n_emit; ++j) {
                    if (n_scatter < dfl->max_tok) {
                        dfl->host_step.tok_slot[n_scatter] = sl;
                        dfl->host_step.tok_pos[n_scatter] = dfl->slot_ctx[sl] + j;
                        dfl->host_step.tap_src_idx[n_scatter] = off + j;
                        ++n_scatter;
                    }
                }
                dfl->slot_ctx[sl] += n_emit;
            }
        }
        if (n_scatter > 0u) {
            const uint32_t raw_b = n_scatter <= 16u ? 16u
                : (n_scatter <= 32u ? 32u : (n_scatter <= 64u ? 64u : (n_scatter <= 128u ? 128u : (n_scatter <= 256u ? 256u : dfl->max_tok))));
            const uint32_t t_ctx = raw_b <= dfl->max_tok ? raw_b : dfl->max_tok;
            for (uint32_t k = n_scatter; k < t_ctx; ++k) {
                dfl->host_step.tok_slot[k] = kNone;
                dfl->host_step.tok_pos[k] = 0u;
                dfl->host_step.tap_src_idx[k] = 0u;
            }
            dfl->host_step.pos0 = 0u;
            dfl->host_step.n_tok = t_ctx;
            dfl->host_step.slot0 = 0u;
            dfl->host_step.batch_mode = 1u;
            dfl->host_step.has_embd_override = 0u;
            GLM_TRY(dfl->h2d_ring.upload(dfl->step, &dfl->host_step, offsetof(GlmStep, out_tok), dfl->ln.stream));
            const uint64_t rkey = (1ull << 35) | t_ctx;
            GLM_TRY(run_pass(dfl->ln.stream, c->use_graph, dfl->graphs, rkey, [&] {
                return record_inject_ragged(dfl, t_ctx);
            }));
        }
        return cudaSuccess;
    }

    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t sl = slots[i];
        const uint32_t off = cand_offsets[i];
        const uint32_t cnt = cand_counts[i];
        uint32_t n_emit = 0u;
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t g = c->host_step.out_tok[off + j];
            out_emitted[off + n_emit] = g;
            ++n_emit;
            if (j + 1u < cnt && g == cand_tokens[off + j + 1u]) {
                continue;
            }
            break;
        }
        out_counts[i] = n_emit;
        c->slot_len[sl] += n_emit;
        c->trim_slot_pages(sl);
        if (c->tp != nullptr && c->tp->c1 != nullptr) {
            c->tp->c1->slot_len[sl] = c->slot_len[sl];
        }
        c->tree_pending = 0;
        if (dfl != nullptr && sl < dfl->max_slots) {
            GLM_TRY(static_cast<cudaError_t>(loopy_glm_dfl_inject_slot(dfl_handle, sl, off, n_emit)));
        }
    }
    return cudaSuccess;
}

int32_t loopy_glm_step_batch_dspark(
    uint64_t handle, uint64_t dfl_handle, uint32_t n_active, const uint32_t* slots,
    const uint32_t* cand_tokens, const uint32_t* cand_offsets, const uint32_t* cand_counts,
    uint32_t t_verify, const GlmSampleParam* sample_params, const int32_t* cand_mask_slots,
    uint32_t* out_emitted, uint32_t* out_counts
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || slots == nullptr || cand_tokens == nullptr
        || cand_offsets == nullptr || cand_counts == nullptr || out_emitted == nullptr
        || out_counts == nullptr || n_active == 0u || n_active > c->max_slots) {
        return cudaErrorInvalidValue;
    }
    uint8_t seen[GLM_MAX_SLOTS] = {};
    uint32_t total_m = 0u;
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t sl = slots[i];
        const uint32_t off = cand_offsets[i];
        const uint32_t cnt = cand_counts[i];
        if (sl >= c->max_slots || seen[sl] != 0u || cnt == 0u || off != total_m
            || total_m + cnt > c->d.max_tok
            || static_cast<uint64_t>(c->slot_len[sl]) + cnt > c->d.kv_cap) {
            return cudaErrorInvalidValue;
        }
        for (uint32_t j = 0; j < cnt; ++j) {
            if (cand_tokens[off + j] >= c->d.vocab) {
                return cudaErrorInvalidValue;
            }
        }
        seen[sl] = 1u;
        total_m += cnt;
    }
    if (t_verify < total_m) {
        t_verify = total_m;
    }
    if (t_verify > c->d.max_tok) {
        t_verify = c->d.max_tok;
    }

    GLM_TRY(cudaSetDevice(c->cuda_dev));
    uint32_t any_sample = 0u;
    uint32_t any_mask = 0u;
    uint32_t max_slot_pos = 0u;
    bool any_lora = false;
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t sl = slots[i];
        const uint32_t off = cand_offsets[i];
        const uint32_t cnt = cand_counts[i];
        const uint32_t base_pos = c->slot_len[sl];
        if (base_pos > max_slot_pos) max_slot_pos = base_pos;
        GLM_TRY(c->ensure_slot_pages(sl, base_pos + cnt));

        const bool do_sp = sample_params != nullptr && sample_params[i].temp > 0.0f && sample_params[i].top_k != 1u;
        const uint16_t lid = (c->n_loras > 0u) ? c->slot_lora_id[sl] : 0u;
        const float lsc = (lid != 0u) ? c->slot_lora_scale[sl] : 0.0f;
        if (lid != 0u && lsc != 0.0f) any_lora = true;
        uint32_t rng_bits = 0u;
        if (do_sp) {
            memcpy(&rng_bits, &sample_params[i].rng_u, sizeof(uint32_t));
        }
        uint32_t rng_state = do_sp ? (rng_bits ^ (0x9E3779B9u * (i + 1u))) : 0u;
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t t = off + j;
            c->host_step.tok_slot[t] = sl;
            c->host_step.tok_pos[t] = base_pos + j;
            c->host_step.tok_end_pos[t] = base_pos + j;
            c->host_step.tok[t] = cand_tokens[t];
            c->host_step.tok_lora_id[t] = lid;
            c->host_step.tok_lora_scale[t] = lsc;
            c->host_step.head_lora_id[t] = lid;
            c->host_step.head_lora_scale[t] = lsc;
            if (do_sp) {
                any_sample = 1u;
                c->host_step.sample_on[t] = 1u;
                c->host_step.sample_temp[t] = sample_params[i].temp;
                c->host_step.sample_top_p[t] = sample_params[i].top_p;
                c->host_step.sample_min_p[t] = sample_params[i].min_p;
                c->host_step.sample_top_k[t] = sample_params[i].top_k;
                if (j == 0u) {
                    c->host_step.sample_u[t] = sample_params[i].rng_u;
                } else {
                    rng_state += 0x9E3779B9u;
                    uint32_t z = rng_state;
                    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
                    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
                    z = z ^ (z >> 16);
                    c->host_step.sample_u[t] = static_cast<float>(z >> 8) * (1.0f / 16777216.0f);
                }
            } else {
                c->host_step.sample_on[t] = 0u;
            }
            if (cand_mask_slots != nullptr && cand_mask_slots[t] >= 0
                && static_cast<uint32_t>(cand_mask_slots[t]) < GLM_MAX_TOK) {
                any_mask = 1u;
                c->host_step.mask_row[t] = cand_mask_slots[t];
            } else {
                c->host_step.mask_row[t] = -1;
            }
        }
    }
    // Pad `[total_m .. t_verify)` with `tok_slot = kNone` so static CUDA Graphs (`t_verify in {64, 128, 256}`)
    // short-circuit KV writes and attention reads on unused ragged slots!
    for (uint32_t t = total_m; t < t_verify; ++t) {
        c->host_step.tok_slot[t] = kNone;
        c->host_step.tok_pos[t] = 0u;
        c->host_step.tok_end_pos[t] = 0u;
        c->host_step.tok[t] = 0u;
        c->host_step.sample_on[t] = 0u;
        c->host_step.mask_row[t] = -1;
        c->host_step.tok_lora_id[t] = 0u;
        c->host_step.tok_lora_scale[t] = 0.0f;
        c->host_step.head_lora_id[t] = 0u;
        c->host_step.head_lora_scale[t] = 0.0f;
    }

    c->pass_has_lora = any_lora;
    c->ragged_long_ctx = (max_slot_pos >= 2048u);
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->pass_has_lora = any_lora;
        c->tp->c1->ragged_long_ctx = c->ragged_long_ctx;
    }

    const cudaStream_t s = c->ln.stream;
    c->host_step.pos0 = 0u;
    c->host_step.n_tok = t_verify;
    c->host_step.slot0 = 0u;
    c->host_step.batch_mode = 1u;
    c->host_step.n_fa2_tiles = 0u;
    c->host_step.has_embd_override = 0u;
    c->host_step.has_sampling = any_sample;
    c->host_step.has_logit_mask = any_mask;
    const bool screen_head = can_screen_target_head(c, t_verify);
    c->pass_screen_head = screen_head;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(run_forward_tp2(c, t_verify, GLM_HEAD_ALL, false, true));
    } else {
        GLM_TRY(c->h2d_ring.upload(c->step, &c->host_step, offsetof(GlmStep, out_tok), s));
        const uint64_t key = static_cast<uint64_t>(t_verify)
            | (static_cast<uint64_t>(GLM_HEAD_ALL) << 32)
            | (1ull << 42)
            | (c->pass_has_lora ? (1ull << 45) : 0ull)
            | (c->ragged_long_ctx ? (1ull << 54) : 0ull)
            | (screen_head ? (1ull << 57) : 0ull)
            | (1ull << 58);
        const bool graph_ok = c->use_graph
            && (t_verify == 64u || t_verify == 128u || t_verify == 256u || t_verify <= 32u || t_verify == c->d.max_tok);
        GLM_TRY(run_pass(s, graph_ok, c->graphs, key, [&] {
            return record_forward(c, t_verify, GLM_HEAD_ALL, false, true);
        }));
    }
    c->pass_screen_head = false;
    c->last_head_screened = screen_head;
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_tok, c->step->out_tok, total_m * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_val, c->step->out_val, total_m * sizeof(float), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));

    c->last_n = t_verify;
    c->last_head = GLM_HEAD_ALL;

    Dfl* dfl = as_dfl(dfl_handle);
    uint32_t n_scatter = 0u;
    const bool use_ragged_scatter = (dfl != nullptr && c->tp == nullptr && dfl->ring_tiles != 0u);
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint32_t sl = slots[i];
        const uint32_t off = cand_offsets[i];
        const uint32_t cnt = cand_counts[i];
        uint32_t n_emit = 0u;
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t g = c->host_step.out_tok[off + j];
            out_emitted[off + n_emit] = g;
            ++n_emit;
            if (j + 1u < cnt && g == cand_tokens[off + j + 1u]) {
                continue;
            }
            break;
        }
        out_counts[i] = n_emit;
        c->slot_len[sl] += n_emit;
        c->trim_slot_pages(sl);
        if (c->tp != nullptr && c->tp->c1 != nullptr) {
            c->tp->c1->slot_len[sl] = c->slot_len[sl];
        }
        c->tree_pending = 0;
        if (dfl != nullptr && sl < dfl->max_slots) {
            if (use_ragged_scatter) {
                dfl->async_injected_valid = false;
                for (uint32_t j = 0; j < n_emit; ++j) {
                    if (n_scatter < dfl->max_tok) {
                        dfl->host_step.tok_slot[n_scatter] = sl;
                        dfl->host_step.tok_pos[n_scatter] = dfl->slot_ctx[sl] + j;
                        dfl->host_step.tap_src_idx[n_scatter] = off + j;
                        ++n_scatter;
                    }
                }
                dfl->slot_ctx[sl] += n_emit;
            } else {
                GLM_TRY(static_cast<cudaError_t>(loopy_glm_dfl_inject_slot(dfl_handle, sl, off, n_emit)));
            }
        }
    }
    if (use_ragged_scatter && n_scatter > 0u) {
        const uint32_t raw_b = n_scatter <= 16u ? 16u
            : (n_scatter <= 32u ? 32u : (n_scatter <= 64u ? 64u : (n_scatter <= 128u ? 128u : (n_scatter <= 256u ? 256u : dfl->max_tok))));
        const uint32_t t_ctx = raw_b <= dfl->max_tok ? raw_b : dfl->max_tok;
        for (uint32_t k = n_scatter; k < t_ctx; ++k) {
            dfl->host_step.tok_slot[k] = kNone;
            dfl->host_step.tok_pos[k] = 0u;
            dfl->host_step.tap_src_idx[k] = 0u;
        }
        dfl->host_step.pos0 = 0u;
        dfl->host_step.n_tok = t_ctx;
        dfl->host_step.slot0 = 0u;
        dfl->host_step.batch_mode = 1u;
        dfl->host_step.has_embd_override = 0u;
        GLM_TRY(dfl->h2d_ring.upload(dfl->step, &dfl->host_step, offsetof(GlmStep, out_tok), dfl->ln.stream));
        const uint64_t rkey = (1ull << 35) | t_ctx;
        GLM_TRY(run_pass(dfl->ln.stream, c->use_graph, dfl->graphs, rkey, [&] {
            return record_inject_ragged(dfl, t_ctx);
        }));
    }
    return cudaSuccess;
}

int32_t loopy_glm_step_batch_spec(
    uint64_t handle, uint64_t dfl_handle, uint32_t n_active, const uint32_t* slots,
    const uint32_t* cand_tokens, const uint32_t* cand_offsets, const uint32_t* cand_counts,
    const GlmSampleParam* sample_params, uint32_t* out_emitted, uint32_t* out_counts
) {
    return loopy_glm_step_batch_spec_masked(
        handle, dfl_handle, n_active, slots, cand_tokens, cand_offsets, cand_counts,
        sample_params, nullptr, out_emitted, out_counts);
}

int32_t loopy_glm_decide_batch(
    uint64_t handle, uint32_t n_req, const uint32_t* slots,
    const uint32_t* tokens, const uint32_t* offsets, const uint32_t* counts,
    const float* embd_override, const uint8_t* embd_mask,
    const GlmDecideSpec* specs, GlmDecideResult* out_results
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || c->head.tiles == nullptr
        || slots == nullptr || tokens == nullptr || offsets == nullptr || counts == nullptr
        || specs == nullptr || out_results == nullptr
        || n_req == 0u || n_req > c->max_slots || n_req > GLM_MAX_SLOTS) {
        return cudaErrorInvalidValue;
    }
    if ((embd_override != nullptr) != (embd_mask != nullptr)) {
        return cudaErrorInvalidValue;
    }
    uint8_t seen[GLM_MAX_SLOTS] = {};
    uint32_t q_idx_host[GLM_MAX_SLOTS] = {};
    uint32_t total_tok = 0u;
    for (uint32_t i = 0; i < n_req; ++i) {
        const uint32_t sl = slots[i];
        const uint32_t off = offsets[i];
        const uint32_t cnt = counts[i];
        if (sl >= c->max_slots || seen[sl] != 0u || cnt == 0u || off != total_tok
            || total_tok + cnt > c->d.max_tok
            || static_cast<uint64_t>(c->slot_len[sl]) + cnt > c->d.kv_cap
            || specs[i].n_labels < 2u || specs[i].n_labels > GLM_MAX_DECIDE_LABELS) {
            return cudaErrorInvalidValue;
        }
        for (uint32_t j = 0; j < cnt; ++j) {
            if (tokens[off + j] >= c->d.vocab) {
                return cudaErrorInvalidValue;
            }
        }
        seen[sl] = 1u;
        q_idx_host[i] = off + cnt - 1u;
        total_tok += cnt;
    }

    GLM_TRY(cudaSetDevice(c->cuda_dev));
    const bool is_multi = n_req > 1u;
    uint32_t n_fa2 = 0u;
    bool any_lora = false;
    for (uint32_t i = 0; i < n_req; ++i) {
        const uint32_t sl = slots[i];
        const uint32_t off = offsets[i];
        const uint32_t cnt = counts[i];
        const uint32_t base_pos = c->slot_len[sl];
        GLM_TRY(c->ensure_slot_pages(sl, base_pos + cnt));
        const uint16_t lid = (c->n_loras > 0u) ? c->slot_lora_id[sl] : 0u;
        const float lsc = (lid != 0u) ? c->slot_lora_scale[sl] : 0.0f;
        if (lid != 0u && lsc != 0.0f) any_lora = true;
        c->host_step.head_lora_id[i] = lid;
        c->host_step.head_lora_scale[i] = lsc;
        for (uint32_t j = 0; j < cnt; ++j) {
            const uint32_t t = off + j;
            c->host_step.tok_lora_id[t] = lid;
            c->host_step.tok_lora_scale[t] = lsc;
        }
        if (is_multi) {
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t t = off + j;
                c->host_step.tok_slot[t] = sl;
                c->host_step.tok_pos[t] = base_pos + j;
                c->host_step.tok_end_pos[t] = base_pos + cnt - 1u;
                c->host_step.tok[t] = tokens[t];
            }
            for (uint32_t j = 0; j < cnt; j += 16u) {
                if (n_fa2 < GLM_MAX_FA2_TILES) {
                    GlmFa2Tile& ft = c->host_step.fa2_tiles[n_fa2++];
                    ft.slot = sl;
                    ft.tok_off = off + j;
                    ft.tile_pos0 = base_pos + j;
                    ft.n_valid = (cnt - j) < 16u ? (cnt - j) : 16u;
                }
            }
        }
    }
    c->pass_has_lora = any_lora;
    c->ragged_long_ctx = false;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->pass_has_lora = any_lora;
        c->tp->c1->ragged_long_ctx = false;
    }

    const cudaStream_t s = c->ln.stream;
    if (!is_multi) {
        c->host_step.pos0 = c->slot_len[slots[0]];
        c->host_step.n_tok = total_tok;
        c->host_step.slot0 = slots[0];
        c->host_step.batch_mode = 0u;
        c->host_step.n_fa2_tiles = 0u;
        memcpy(c->host_step.tok, tokens, total_tok * sizeof(uint32_t));
    } else {
        c->host_step.pos0 = 0u;
        c->host_step.n_tok = total_tok;
        c->host_step.slot0 = 0u;
        c->host_step.batch_mode = 1u;
        c->host_step.n_fa2_tiles = total_tok >= 16u ? n_fa2 : 0u;
    }
    c->host_step.has_embd_override = embd_override != nullptr ? 1u : 0u;
    c->host_step.has_sampling = 0u;
    c->host_step.has_logit_mask = 0u;
    if (embd_mask != nullptr) {
        memcpy(c->host_step.embd_mask, embd_mask, total_tok * sizeof(uint8_t));
        GLM_TRY(cudaMemcpyAsync(
            c->embd_override,
            embd_override,
            static_cast<size_t>(total_tok) * c->d.d * sizeof(float),
            cudaMemcpyHostToDevice,
            s));
        if (c->tp != nullptr && c->tp->c1 != nullptr) {
            GLM_TRY(cudaSetDevice(c->tp->c1->cuda_dev));
            GLM_TRY(cudaMemcpyAsync(
                c->tp->c1->embd_override,
                embd_override,
                static_cast<size_t>(total_tok) * c->d.d * sizeof(float),
                cudaMemcpyHostToDevice,
                c->tp->c1->ln.stream));
            GLM_TRY(cudaSetDevice(c->cuda_dev));
        }
    }

    // 1. Run 52-layer backbone + final RMSNorm (`GLM_HEAD_NONE`) so `c->hidden[0 .. total_tok * d]` is populated.
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(run_forward_tp2(c, total_tok, GLM_HEAD_NONE, false, is_multi));
    } else {
        GLM_TRY(c->h2d_ring.upload(c->step, &c->host_step, offsetof(GlmStep, out_tok), s));
        const uint64_t key = static_cast<uint64_t>(total_tok)
            | (static_cast<uint64_t>(GLM_HEAD_NONE) << 32)
            | (is_multi ? (1ull << 42) : 0ull)
            | (c->pass_has_lora ? (1ull << 45) : 0ull);
        const bool graph_ok = c->use_graph && (total_tok <= 32u || total_tok == c->d.max_tok);
        GLM_TRY(run_pass(s, graph_ok, c->graphs, key, [&] {
            return record_forward(c, total_tok, GLM_HEAD_NONE, false, is_multi);
        }));
    }

    // 2. Gather only the `n_req` final hidden vectors (`q_idx_host[0..n_req]`) and run sparse `n_req`-row LM Head.
    GLM_TRY(cudaMemcpyAsync(c->decide_qidx, q_idx_host, n_req * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    GLM_TRY(cudaMemcpyAsync(c->decide_specs, specs, n_req * sizeof(GlmDecideSpec), cudaMemcpyHostToDevice, s));

    GatherRowsArgs gr = {};
    gr.src = c->hidden;
    gr.row_idx = c->decide_qidx;
    gr.dst = c->decide_hidden;
    gr.d = c->d.d;
    c->ln.tag = "decide_gather";
    GLM_TRY(c->ln.run(glm_gather_rows_f32_kernel, dim3(n_req), dim3(256), 0, gr));

    const bool a16 = c->d.act16 != 0u;
    const bool head_fp4_ok = c->head.wmode == GLM_WMODE_G256 || c->head.wmode == GLM_WMODE_NVFP4;
    const bool fp4_head = c->use_nvfp4 && head_fp4_ok && !a16 && !prof().on
        && n_req >= nvfp4_min_tok(c->head.wmode == GLM_WMODE_NVFP4);
    const uint64_t head_seg_stride = static_cast<uint64_t>(c->d.max_tok) * c->head.rows;
    if (fp4_head) {
        c->ln.tag = "decide_head";
        GLM_TRY(run_nvfp4_mm(c, c->decide_hidden, c->d.d, c->head, n_req, c->y_head, head_seg_stride));
    } else {
        VecArgs vh = vec_base(c, c->act, c->d.d, a16);
        vh.res = c->decide_hidden;
        c->ln.tag = "decide_vec";
        GLM_TRY(c->ln.vec(vh, n_req));
        c->ln.tag = "decide_head";
        GLM_TRY(c->ln.gemm(c->head, c->act, 0u, n_req, c->y_head, head_seg_stride));
    }
    if (c->pass_has_lora) {
        GLM_TRY(enqueue_lora_proj(
            c, c->d.n_layers, GLM_LORA_HEAD, c->decide_hidden,
            c->d.d, c->y_head, c->d.vocab, 0u, c->head.rows, n_req, true));
    }

    // 3. Exact 202K-vocab Softmax, Shannon Entropy, and Codebook Probabilities in GPU L2 cache.
    DecideProbsArgs dp = {};
    dp.y = c->y_head;
    dp.specs = c->decide_specs;
    dp.out = c->decide_out;
    dp.n_rows = c->d.vocab;
    dp.y_stride = c->head.rows;
    dp.logit_scale = c->d.logit_scale;
    dp.softcap = c->d.softcap;
    c->ln.tag = "decide_probs";
    GLM_TRY(c->ln.run(glm_decide_probs_kernel, dim3(n_req), dim3(1024), 0, dp));

    GLM_TRY(cudaMemcpyAsync(
        out_results,
        c->decide_out,
        n_req * sizeof(GlmDecideResult),
        cudaMemcpyDeviceToHost,
        s));
    GLM_TRY(cudaStreamSynchronize(s));

    for (uint32_t i = 0; i < n_req; ++i) {
        const uint32_t sl = slots[i];
        c->slot_len[sl] += counts[i];
        if (c->tp != nullptr && c->tp->c1 != nullptr) {
            c->tp->c1->slot_len[sl] = c->slot_len[sl];
        }
        c->tree_pending = 0;
    }
    c->last_n = total_tok;
    c->last_head = GLM_HEAD_NONE;
    c->last_head_screened = false;
    return cudaSuccess;
}

int32_t loopy_glm_forward_tree_slot_sampled(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, const uint8_t* parent, uint32_t n,
    const GlmSampleParam* sample_param, uint32_t* out_tok, float* out_val
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || tokens == nullptr || parent == nullptr || out_tok == nullptr
        || slot >= c->max_slots || n == 0 || n > GLM_MAX_TREE || n > c->d.max_tok) {
        return cudaErrorInvalidValue;
    }
    GlmTree& tr = c->host_tree;
    uint32_t max_depth = 0;
    tr.depth[0] = 0;
    tr.anc[0][0] = 0;
    tr.anc_mask[0] = 1ull;
    for (uint32_t i = 0; i < n; ++i) {
        if (tokens[i] >= c->d.vocab) {
            return cudaErrorInvalidValue;
        }
        if (i == 0u) {
            continue;
        }
        const uint32_t p = parent[i];
        if (p >= i || tr.depth[p] + 1u >= kTreeDepth) {
            return cudaErrorInvalidValue;
        }
        tr.depth[i] = static_cast<uint8_t>(tr.depth[p] + 1u);
        memcpy(tr.anc[i], tr.anc[p], tr.depth[i]);
        tr.anc[i][tr.depth[i]] = static_cast<uint8_t>(i);
        tr.anc_mask[i] = tr.anc_mask[p] | (1ull << i);
        c->tree_parent[i] = static_cast<uint8_t>(p);
        if (tr.depth[i] > max_depth) {
            max_depth = tr.depth[i];
        }
    }
    if (static_cast<uint64_t>(c->slot_len[slot]) + max_depth + 1u > c->d.kv_cap) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    GLM_TRY(c->ensure_slot_pages(slot, c->slot_len[slot] + max_depth + 1u));
    const cudaStream_t s = c->ln.stream;
    c->host_step.pos0 = c->slot_len[slot];
    c->host_step.n_tok = n;
    c->host_step.slot0 = slot;
    c->host_step.batch_mode = 0u;
    c->host_step.n_fa2_tiles = 0u;
    c->ragged_long_ctx = false;
    c->host_step.has_embd_override = 0u;
    const bool do_sp = sample_param != nullptr && sample_param->temp > 0.0f && sample_param->top_k != 1u;
    c->host_step.has_sampling = do_sp ? 1u : 0u;
    if (do_sp) {
        uint32_t rng_bits = 0u;
        memcpy(&rng_bits, &sample_param->rng_u, sizeof(uint32_t));
        uint32_t rng_state = rng_bits ^ 0x9E3779B9u;
        for (uint32_t i = 0; i < n; ++i) {
            c->host_step.sample_on[i] = 1u;
            c->host_step.sample_temp[i] = sample_param->temp;
            c->host_step.sample_top_p[i] = sample_param->top_p;
            c->host_step.sample_min_p[i] = sample_param->min_p;
            c->host_step.sample_top_k[i] = sample_param->top_k;
            if (i == 0u) {
                c->host_step.sample_u[i] = sample_param->rng_u;
            } else {
                rng_state += 0x9E3779B9u;
                uint32_t z = rng_state;
                z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
                z = (z ^ (z >> 13)) * 0xC2B2AE35u;
                z = z ^ (z >> 16);
                c->host_step.sample_u[i] = static_cast<float>(z >> 8) * (1.0f / 16777216.0f);
            }
        }
    }
    c->host_step.has_logit_mask = 0u;
    c->prepare_pass_lora_for_single_slot(slot, n, n);
    memcpy(c->host_step.tok, tokens, n * sizeof(uint32_t));
    const bool screen_head = can_screen_target_head(c, n);
    c->pass_screen_head = screen_head;
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(run_forward_tp2(c, n, GLM_HEAD_ALL, true, false));
    } else {
        GLM_TRY(c->h2d_ring.upload(c->step, &c->host_step, offsetof(GlmStep, out_tok), s));
        GLM_TRY(c->h2d_ring.upload(c->tree, &tr, sizeof(GlmTree), s));
        const uint64_t ctx_bucket = static_cast<uint64_t>(c->host_step.pos0 >= 512u)
            + static_cast<uint64_t>(c->host_step.pos0 >= 4096u)
            + static_cast<uint64_t>(c->host_step.pos0 >= 8192u);
        const uint64_t key = static_cast<uint64_t>(n)
            | (static_cast<uint64_t>(GLM_HEAD_ALL) << 32)
            | (1ull << 40)
            | (c->pass_has_lora ? (1ull << 45) : 0ull)
            | (ctx_bucket << 46)
            | (screen_head ? (1ull << 57) : 0ull);
        GLM_TRY(run_pass(s, c->use_graph, c->graphs, key, [&] { return record_forward(c, n, GLM_HEAD_ALL, true, false); }));
    }
    c->pass_screen_head = false;
    c->last_head_screened = screen_head;
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_tok, c->step->out_tok, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_val, c->step->out_val, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));
    memcpy(out_tok, c->host_step.out_tok, n * sizeof(uint32_t));
    if (out_val != nullptr) {
        memcpy(out_val, c->host_step.out_val, n * sizeof(float));
    }
    c->last_n = n;
    c->last_head = GLM_HEAD_ALL;
    c->tree_pending = n;
    c->tree_slot = slot;
    return cudaSuccess;
}

int32_t loopy_glm_forward_tree_slot(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, const uint8_t* parent, uint32_t n,
    uint32_t* out_tok, float* out_val
) {
    return loopy_glm_forward_tree_slot_sampled(handle, slot, tokens, parent, n, nullptr, out_tok, out_val);
}

int32_t loopy_glm_forward_tree(
    uint64_t handle, const uint32_t* tokens, const uint8_t* parent, uint32_t n, uint32_t* out_tok,
    float* out_val
) {
    return loopy_glm_forward_tree_slot(handle, 0u, tokens, parent, n, out_tok, out_val);
}

int32_t loopy_glm_tree_commit_slot(uint64_t handle, uint32_t slot, const uint32_t* keep, uint32_t n_keep) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || keep == nullptr || c->tree_pending == 0u || c->tree_slot != slot
        || slot >= c->max_slots || n_keep == 0u || n_keep > kTreeDepth || keep[0] != 0u) {
        return cudaErrorInvalidValue;
    }
    GlmTree& tr = c->host_tree;
    for (uint32_t j = 1; j < n_keep; ++j) {
        if (keep[j] >= c->tree_pending || c->tree_parent[keep[j]] != keep[j - 1u]) {
            return cudaErrorInvalidValue;
        }
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    tr.n_keep = n_keep;
    memcpy(tr.keep, keep, n_keep * sizeof(uint32_t));
    const cudaStream_t s = c->ln.stream;
    if (c->host_step.slot0 != slot || c->host_step.pos0 != c->slot_len[slot]) {
        c->host_step.slot0 = slot;
        c->host_step.pos0 = c->slot_len[slot];
        GLM_TRY(c->h2d_ring.upload(c->step, &c->host_step, offsetof(GlmStep, tok_slot), s));
    }
    GLM_TRY(c->h2d_ring.upload(c->tree, &tr, offsetof(GlmTree, depth), s));
    GLM_TRY(run_pass(s, c->use_graph, c->graphs, 1ull << 41, [&] { return record_tree_commit(c); }));
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        Ctx* c1 = c->tp->c1;
        memcpy(&c1->host_tree, &tr, offsetof(GlmTree, depth));
        c1->host_step.slot0 = slot;
        c1->host_step.pos0 = c->slot_len[slot];
        GLM_TRY(cudaSetDevice(c1->cuda_dev));
        GLM_TRY(c1->h2d_ring.upload(c1->step, &c1->host_step, offsetof(GlmStep, tok_slot), c1->ln.stream));
        GLM_TRY(c1->h2d_ring.upload(c1->tree, &c1->host_tree, offsetof(GlmTree, depth), c1->ln.stream));
        GLM_TRY(record_tree_commit(c1));
        GLM_TRY(cudaEventRecord(c->tp->ev_done[1][0], c1->ln.stream));
        GLM_TRY(cudaSetDevice(c->cuda_dev));
        GLM_TRY(cudaStreamWaitEvent(s, c->tp->ev_done[1][0], 0));
    }
    c->slot_len[slot] += n_keep;
    c->trim_slot_pages(slot);
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        c->tp->c1->slot_len[slot] = c->slot_len[slot];
    }
    c->tree_pending = 0;
    return cudaSuccess;
}

int32_t loopy_glm_tree_commit(uint64_t handle, const uint32_t* keep, uint32_t n_keep) {
    return loopy_glm_tree_commit_slot(handle, 0u, keep, n_keep);
}

int32_t loopy_glm_tree_commit_inject_draft_slot(
    uint64_t handle, uint64_t dfl_handle, uint32_t slot,
    const uint32_t* keep, uint32_t n_keep,
    uint32_t next_anchor, uint32_t next_n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out
) {
    Ctx* c = as_ctx(handle);
    Dfl* f = as_dfl(dfl_handle);
    if (c == nullptr || f == nullptr || !f->finalized || f->target != c
        || keep == nullptr || out_tok == nullptr || n_out == nullptr
        || c->tree_pending == 0u || c->tree_slot != slot || slot >= c->max_slots || slot >= f->max_slots
        || n_keep == 0u || n_keep > kTreeDepth || keep[0] != 0u
        || next_n_block < 2u || next_n_block > f->d.block_size || next_anchor >= c->d.vocab
        || static_cast<uint64_t>(f->slot_ctx[slot]) + n_keep + GLM_MAX_BLOCK > f->d.ctx_cap) {
        return cudaErrorInvalidValue;
    }
    if (c->tp != nullptr && c->tp->c1 != nullptr) {
        GLM_TRY(static_cast<cudaError_t>(loopy_glm_tree_commit_slot(handle, slot, keep, n_keep)));
        GLM_TRY(static_cast<cudaError_t>(loopy_glm_dfl_inject_slot(dfl_handle, slot, 0u, n_keep)));
        return loopy_glm_dfl_draft_slot(dfl_handle, slot, next_anchor, next_n_block, p_min, out_tok, out_conf, n_out);
    }

    GlmTree& tr = c->host_tree;
    for (uint32_t j = 1; j < n_keep; ++j) {
        if (keep[j] >= c->tree_pending || c->tree_parent[keep[j]] != keep[j - 1u]) {
            return cudaErrorInvalidValue;
        }
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    const cudaStream_t s = c->ln.stream;

    // 1. Enqueue Target `tree_commit` (KV + tap row compaction).
    tr.n_keep = n_keep;
    memcpy(tr.keep, keep, n_keep * sizeof(uint32_t));
    if (c->host_step.slot0 != slot || c->host_step.pos0 != c->slot_len[slot]) {
        c->host_step.slot0 = slot;
        c->host_step.pos0 = c->slot_len[slot];
        GLM_TRY(c->h2d_ring.upload(c->step, &c->host_step, offsetof(GlmStep, tok_slot), s));
    }
    GLM_TRY(c->h2d_ring.upload(c->tree, &tr, offsetof(GlmTree, depth), s));
    GLM_TRY(run_pass(s, c->use_graph, c->graphs, 1ull << 41, [&] { return record_tree_commit(c); }));
    c->slot_len[slot] += n_keep;
    c->trim_slot_pages(slot);
    c->tree_pending = 0;

    // 2. Enqueue DFlash-2 `inject` (`n_keep` newly accepted tap rows) on the same stream with 0 sync gap!
    f->async_injected_valid = false;
    f->host_step.pos0 = f->slot_ctx[slot];
    f->host_step.n_tok = n_keep;
    f->host_step.slot0 = slot;
    f->host_step.batch_mode = 0u;
    f->host_step.has_embd_override = 0u;
    GLM_TRY(f->h2d_ring.upload(f->step, &f->host_step, offsetof(GlmStep, tok_slot), s));
    const bool inj_graph_ok = c->use_graph
        && (n_keep <= 32u || n_keep == 128u || n_keep == 256u || n_keep == 384u || n_keep == f->max_tok);
    GLM_TRY(run_pass(s, inj_graph_ok, f->graphs, static_cast<uint64_t>(n_keep), [&] { return record_inject(f, 0u, n_keep); }));
    f->slot_ctx[slot] += n_keep;

    // 3. Immediately enqueue next DFlash-2 `draft` + pinned async D2H before the single stream sync!
    const uint32_t ns = next_n_block - 1u;
    const uint32_t top_k = f->d.top_k;
    f->host_step.pos0 = f->slot_ctx[slot];
    f->host_step.n_tok = next_n_block;
    f->host_step.slot0 = slot;
    f->host_step.batch_mode = 0u;
    f->host_step.has_embd_override = 0u;
    f->host_step.tok[0] = next_anchor;
    for (uint32_t i = 1; i < next_n_block; ++i) {
        f->host_step.tok[i] = f->d.mask_token;
    }
    GLM_TRY(f->h2d_ring.upload(f->step, &f->host_step, offsetof(GlmStep, out_tok), s));
    const uint64_t dkey = (1ull << 32) | next_n_block;
    GLM_TRY(run_pass(s, c->use_graph, f->graphs, dkey, [&] { return record_draft(f, next_n_block, 1u); }));
    uint32_t* cand = f->host_cand;
    float* scores = f->host_scores;
    GLM_TRY(cudaMemcpyAsync(cand, f->cand, ns * GLM_MAX_TOPK * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaMemcpyAsync(scores, f->scores, static_cast<size_t>(ns) * GLM_MAX_TOPK * GLM_MAX_TOPK * sizeof(float), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));
    f->last_block = next_n_block;

    uint32_t pred = 0u;
    uint32_t count = 0u;
    for (uint32_t i = 0; i < ns; ++i) {
        const float* col = scores + static_cast<size_t>(i) * GLM_MAX_TOPK * GLM_MAX_TOPK + pred * top_k;
        uint32_t best = 0u;
        for (uint32_t k = 1; k < top_k; ++k) {
            if (col[k] > col[best]) {
                best = k;
            }
        }
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            sum += expf(col[k] - col[best]);
        }
        const float p = 1.0f / sum;
        if (p < p_min) {
            break;
        }
        pred = best;
        out_tok[count] = cand[i * GLM_MAX_TOPK + best];
        if (out_conf != nullptr) {
            out_conf[count] = p;
        }
        ++count;
    }
    *n_out = count;
    return cudaSuccess;
}

int32_t loopy_glm_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || out == nullptr || tok >= c->last_n) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    const GlmDesc& d = c->d;
    GLM_TRY(cudaStreamSynchronize(c->ln.stream));
    switch (what) {
        case GLM_READ_LOGITS: {
            if (n != d.vocab || c->last_head == GLM_HEAD_NONE || c->head.split != 1u || c->y_head == nullptr) {
                return cudaErrorInvalidValue;
            }
            if (c->last_head_screened) {
                if (c->last_head == GLM_HEAD_LAST && tok + 1u != c->last_n) {
                    return cudaErrorInvalidValue;
                }
                const float* h_row = c->hidden + static_cast<uint64_t>(tok) * d.d;
                const bool a16 = d.act16 != 0u;
                const bool head_fp4_ok = c->head.wmode == GLM_WMODE_G256 || c->head.wmode == GLM_WMODE_NVFP4;
                if (c->use_nvfp4 && head_fp4_ok && !a16) {
                    GLM_TRY(run_nvfp4_mm(c, h_row, d.d, c->head, 1u, c->y_head, static_cast<uint64_t>(d.max_tok) * c->head.rows));
                } else {
                    VecArgs vh = vec_base(c, c->act, d.d, a16);
                    vh.res = h_row;
                    GLM_TRY(c->ln.vec(vh, 1u));
                    GLM_TRY(c->ln.gemm(c->head, c->act, 0u, 1u, c->y_head, static_cast<uint64_t>(d.max_tok) * c->head.rows));
                }
                GLM_TRY(cudaStreamSynchronize(c->ln.stream));
                return cudaMemcpy(out, c->y_head, n * sizeof(float), cudaMemcpyDeviceToHost);
            }
            uint32_t row = tok;
            if (c->last_head == GLM_HEAD_LAST) {
                if (tok + 1u != c->last_n) {
                    return cudaErrorInvalidValue;
                }
                row = 0;
            }
            return cudaMemcpy(out, c->y_head + static_cast<uint64_t>(row) * d.vocab, n * sizeof(float), cudaMemcpyDeviceToHost);
        }
        case GLM_READ_HIDDEN:
            if (n != d.d) {
                return cudaErrorInvalidValue;
            }
            return cudaMemcpy(out, c->hidden + static_cast<uint64_t>(tok) * d.d, n * sizeof(float), cudaMemcpyDeviceToHost);
        case GLM_READ_TAPS:
            if (n != d.n_taps * d.d || d.n_taps == 0) {
                return cudaErrorInvalidValue;
            }
            if (c->bf16_taps) {
                std::vector<uint16_t> tmp(n);
                GLM_TRY(cudaMemcpy(
                    tmp.data(), c->taps_bf16 + static_cast<uint64_t>(tok) * n,
                    n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (uint32_t i = 0; i < n; ++i) {
                    out[i] = host_bf16_to_f32(tmp[i]);
                }
                return cudaSuccess;
            }
            return cudaMemcpy(out, c->taps + static_cast<uint64_t>(tok) * n, n * sizeof(float), cudaMemcpyDeviceToHost);
        default:
            return cudaErrorInvalidValue;
    }
}

int32_t loopy_glm_device_bytes(uint64_t handle, uint64_t* out) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = c->arena.bytes;
    return cudaSuccess;
}

int32_t loopy_glm_borrow_scratch(uint64_t handle, void** out_ptr, uint64_t* out_bytes) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || out_ptr == nullptr || out_bytes == nullptr) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(c->cuda_dev));
    GLM_TRY(cudaStreamSynchronize(c->ln.stream));
    *out_ptr = reinterpret_cast<void*>(c->y_qkvg);
    *out_bytes = c->work_slab_bytes;
    return cudaSuccess;
}

// ---------------------------------------------------------------------------------------------
// C ABI: drafter
// ---------------------------------------------------------------------------------------------

int32_t loopy_glm_dfl_create(uint64_t target, const GlmDflDesc* desc, uint64_t* out_handle) {
    Ctx* tg = as_ctx(target);
    if (tg == nullptr || desc == nullptr || out_handle == nullptr || !tg->finalized) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(tg->cuda_dev));
    const GlmDflDesc& d = *desc;
    const uint32_t q_dim = d.n_heads * d.head_dim;
    const uint32_t kv_dim = d.n_kv_heads * d.head_dim;
    if (d.n_layers == 0 || d.d != tg->d.d || d.n_taps != tg->d.n_taps || d.n_taps == 0
        || d.ff % 256u != 0u || q_dim % 256u != 0u || d.head_dim % 64u != 0u || d.head_dim > 128u
        || d.n_kv_heads == 0 || d.n_heads % d.n_kv_heads != 0u || kv_dim % 16u != 0u
        || d.n_heads / d.n_kv_heads > 16u || d.block_size < 2u || d.block_size > GLM_MAX_BLOCK || d.conv_kernel == 0
        || d.conv_group == 0 || d.d % d.conv_group != 0u || d.rank == 0 || d.top_k == 0
        || d.top_k > GLM_MAX_TOPK || d.top_k > tg->d.vocab || d.mask_token >= tg->d.vocab
        || d.ctx_cap <= GLM_MAX_BLOCK || tg->head.split != 1u || tg->head.tiles == nullptr) {
        return cudaErrorInvalidValue;
    }
    Dfl* f = new (std::nothrow) Dfl();
    if (f == nullptr || f->pinned_step_box.ptr == nullptr
        || f->pinned_cand_box.ptr == nullptr || f->pinned_scores_box.ptr == nullptr
        || f->pinned_dspark_ids_box.ptr == nullptr || f->pinned_dspark_surv_box.ptr == nullptr) {
        delete f;
        return cudaErrorMemoryAllocation;
    }
    f->d = d;
    f->target = tg;
    f->layers.resize(d.n_layers);
    f->ln = tg->ln;
    f->ln.act16 = d.act16 != 0u;
    f->max_tok = tg->d.max_tok < kMaxBatchDraft ? kMaxBatchDraft : tg->d.max_tok;
    *out_handle = reinterpret_cast<uint64_t>(f);
    return cudaSuccess;
}

void loopy_glm_dfl_destroy(uint64_t handle) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr) {
        return;
    }
    if (f->target != nullptr && f->target->attached_dfl == f) {
        f->target->attached_dfl = nullptr;
    }
    cudaSetDevice(f->target->cuda_dev);
    cudaStreamSynchronize(f->ln.stream);
    if (f->inject_stream != nullptr) {
        cudaStreamSynchronize(f->inject_stream);
    }
    destroy_graphs(f->graphs);
    if (f->ev_tap_ready != nullptr) cudaEventDestroy(f->ev_tap_ready);
    if (f->ev_inject_done != nullptr) cudaEventDestroy(f->ev_inject_done);
    if (f->inject_stream != nullptr) cudaStreamDestroy(f->inject_stream);
    f->shortlist_arena.release();
    f->arena.release();
    f->pinned_step_box.release();
    f->h2d_ring.release();
    f->pinned_cand_box.release();
    f->pinned_scores_box.release();
    f->pinned_dspark_ids_box.release();
    f->pinned_dspark_surv_box.release();
    delete f;
}

int32_t loopy_glm_dfl_set_matrix(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint8_t* tiles, uint64_t n_bytes,
    uint32_t n_rows, uint32_t n_cols
) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || slot > GLM_DFL_MAT_DOWN || (slot >= GLM_DFL_MAT_QKV && layer >= f->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const GlmDflDesc& d = f->d;
    static const uint32_t kDefaultSplit[6] = {8, 2, 4, 4, 2, 8};
    const uint32_t split = d.split[slot] != 0u ? d.split[slot] : kDefaultSplit[slot];
    const uint32_t q_dim = f->q_dim();
    const uint32_t kv_dim = f->kv_dim();
    switch (slot) {
        case GLM_DFL_MAT_FC:
            return set_mat(f->arena, f->fc, tiles, n_bytes, n_rows, n_cols, d.d, d.n_taps * d.d, split);
        case GLM_DFL_MAT_KV_ALL:
            return set_mat(f->arena, f->kv_all, tiles, n_bytes, n_rows, n_cols, d.n_layers * 2u * kv_dim, d.d, split);
        case GLM_DFL_MAT_QKV:
            return set_mat(f->arena, f->layers[layer].qkv, tiles, n_bytes, n_rows, n_cols, q_dim + 2u * kv_dim, d.d, split);
        case GLM_DFL_MAT_O:
            return set_mat(f->arena, f->layers[layer].o, tiles, n_bytes, n_rows, n_cols, d.d, q_dim, split);
        case GLM_DFL_MAT_GU:
            return set_mat(f->arena, f->layers[layer].gu, tiles, n_bytes, n_rows, n_cols, 2u * d.ff, d.d, split);
        default:
            return set_mat(f->arena, f->layers[layer].down, tiles, n_bytes, n_rows, n_cols, d.d, d.ff, split);
    }
}

int32_t loopy_glm_dfl_set_f32(uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint64_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || values == nullptr || slot > GLM_DFL_F32_OUT_NORM
        || (slot < GLM_DFL_F32_ENC_NORM && layer >= f->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const GlmDflDesc& d = f->d;
    float** dst = nullptr;
    uint64_t want = d.d;
    switch (slot) {
        case GLM_DFL_F32_ATTN_NORM: dst = &f->layers[layer].attn_norm; break;
        case GLM_DFL_F32_FFN_NORM: dst = &f->layers[layer].ffn_norm; break;
        case GLM_DFL_F32_Q_NORM: dst = &f->layers[layer].q_norm; want = d.head_dim; break;
        case GLM_DFL_F32_K_NORM: dst = &f->layers[layer].k_norm; want = d.head_dim; break;
        case GLM_DFL_F32_ATTN_CONV_BASE: dst = &f->layers[layer].attn_conv_base; want = 2ull * d.conv_kernel * d.d; break;
        case GLM_DFL_F32_FFN_CONV_BASE: dst = &f->layers[layer].ffn_conv_base; want = 2ull * d.conv_kernel * d.d; break;
        case GLM_DFL_F32_ENC_NORM: dst = &f->enc_norm; break;
        default: dst = &f->out_norm; break;
    }
    if (n != want || *dst != nullptr) {
        return cudaErrorInvalidValue;
    }
    return f->arena.upload(dst, values, n);
}

int32_t loopy_glm_dfl_set_bf16(uint64_t handle, uint32_t layer, uint32_t slot, const uint16_t* values, uint64_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || values == nullptr || slot > GLM_DFL_BF16_FFN_CONV_PROJ
        || (slot >= GLM_DFL_BF16_ATTN_CONV_PROJ && layer >= f->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const GlmDflDesc& d = f->d;
    uint16_t** dst = nullptr;
    uint64_t want = static_cast<uint64_t>(f->target->d.vocab) * d.rank;
    switch (slot) {
        case GLM_DFL_BF16_SEL_PREV: dst = &f->sel_prev; break;
        case GLM_DFL_BF16_SEL_NEXT: dst = &f->sel_next; break;
        case GLM_DFL_BF16_SEL_HIDDEN: dst = &f->sel_hidden; want = static_cast<uint64_t>(d.rank) * d.d; break;
        case GLM_DFL_BF16_ATTN_CONV_PROJ: dst = &f->layers[layer].attn_conv_proj; want = static_cast<uint64_t>(f->proj()) * d.d; break;
        default: dst = &f->layers[layer].ffn_conv_proj; want = static_cast<uint64_t>(f->proj()) * d.d; break;
    }
    if (n != want || *dst != nullptr) {
        return cudaErrorInvalidValue;
    }
    return f->arena.upload(dst, values, n);
}

int32_t loopy_glm_dfl_finalize(uint64_t handle) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || f->finalized) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const GlmDflDesc& d = f->d;
    if (f->fc.tiles == nullptr || f->kv_all.tiles == nullptr || f->enc_norm == nullptr || f->out_norm == nullptr
        || f->sel_hidden == nullptr || f->sel_prev == nullptr || f->sel_next == nullptr) {
        return cudaErrorInvalidValue;
    }
    for (const DflLayer& l : f->layers) {
        if (l.qkv.tiles == nullptr || l.o.tiles == nullptr || l.gu.tiles == nullptr || l.down.tiles == nullptr
            || l.attn_norm == nullptr || l.ffn_norm == nullptr || l.q_norm == nullptr || l.k_norm == nullptr
            || l.attn_conv_base == nullptr || l.ffn_conv_base == nullptr || l.attn_conv_proj == nullptr
            || l.ffn_conv_proj == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    const uint64_t mt = f->max_tok;
    const uint64_t nb = kMaxBatchDraft;
    const uint32_t q_dim = f->q_dim();
    const uint32_t kv_dim = f->kv_dim();
    const uint32_t vocab = f->target->d.vocab;
    Arena& ar = f->arena;

    std::vector<float> freq(d.head_dim / 2u);
    for (uint32_t i = 0; i < d.head_dim / 2u; ++i) {
        freq[i] = 1.0f / powf(d.rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(d.head_dim));
    }
    GLM_TRY(ar.upload(&f->freq, freq.data(), freq.size()));

    uint32_t kmax = d.n_taps * d.d;
    if (q_dim > kmax) kmax = q_dim;
    if (d.ff > kmax) kmax = d.ff;
    f->act.code_stride = kmax;
    f->act.gsum_stride = kmax / 256u;
    GLM_TRY(ar.alloc(&f->act.codes, mt * kmax));
    if (d.act16 != 0u) {
        GLM_TRY(ar.alloc(&f->act.codes_hi, mt * kmax));
    }
    GLM_TRY(ar.alloc(&f->act.scale, mt));
    GLM_TRY(ar.alloc(&f->act.gsum, mt * (kmax / 256u)));
    GLM_TRY(ar.alloc(&f->act.gsum64, mt * 4u * (kmax / 256u)));
    f->all_fp4_capable = true;
    f->has_native_nvfp4 = false;
    for (const Mat* mp : {&f->fc, &f->kv_all}) {
        if (mp->wmode != GLM_WMODE_G256 && mp->wmode != GLM_WMODE_NVFP4) f->all_fp4_capable = false;
        if (mp->wmode == GLM_WMODE_NVFP4) f->has_native_nvfp4 = true;
    }
    for (const DflLayer& l : f->layers) {
        for (const Mat* mp : {&l.qkv, &l.o, &l.gu, &l.down}) {
            if (mp->wmode != GLM_WMODE_G256 && mp->wmode != GLM_WMODE_NVFP4) f->all_fp4_capable = false;
            if (mp->wmode == GLM_WMODE_NVFP4) f->has_native_nvfp4 = true;
        }
    }
    // Unlock native Blackwell `sm_120a` `mxf4nvf4` drafter GEMM on native NVFP4 checkpoints
    // (unless `LOOPY_GLIMMER_DRAFT_ACT` explicitly requested `int16`), keeping full `Int16` fallback
    // on non-Blackwell GPUs (`sm_80..sm_90`) and non-NVFP4 models.
    const bool draft_act_forced_i16 = [&] {
        const char* e = getenv("LOOPY_GLIMMER_DRAFT_ACT");
        return e != nullptr && (strstr(e, "16") != nullptr);
    }();
    const bool dfl_fp4_act_ok = (d.act16 == 0u) || (f->has_native_nvfp4 && !draft_act_forced_i16);
    f->use_nvfp4 = (f->target->d.flags & GLM_FLAG_NVFP4) != 0u && dfl_fp4_act_ok && f->all_fp4_capable
        && (f->has_native_nvfp4 || d.d >= 2048u) && glm_fast_sm120a_available()
        && env_u32("LOOPY_GLIMMER_DFL_NVFP4", 0u) != 0u;
    if (f->use_nvfp4) {
        f->ln.act16 = false;
        const uint64_t n_grp_max = kmax / 256u;
        GLM_TRY(ar.alloc(&f->fp4_q1, mt * n_grp_max * 16u));
        GLM_TRY(ar.alloc(&f->fp4_q2, mt * n_grp_max * 16u));
        GLM_TRY(ar.alloc(&f->fp4_sf1, mt * n_grp_max * 4u));
        GLM_TRY(ar.alloc(&f->fp4_sf2, mt * n_grp_max * 4u));
        GLM_TRY(ar.alloc(&f->fp4_gscale, mt));
        GLM_TRY(ar.alloc(&f->fp4_usum, mt * n_grp_max));
        GLM_TRY(ar.alloc(&f->swiglu_bf16, nb * d.ff));
        GLM_TRY(ar.alloc(&f->fp4_amax, nb));
        GLM_TRY(cudaMemset(f->fp4_amax, 0, nb * sizeof(uint32_t)));
    }
    if (const char* e = getenv("LOOPY_GLIMMER_VEC_SMEM")) {
        const long v = atol(e);
        if (v >= 256 && v < static_cast<long>(kVecSmemMax)) {
            f->smem_max = static_cast<uint32_t>(v);
        }
    }
    // `fc_in = n_taps * d` (`33,280`) streams directly via `glm_quant_bf16_nvfp4_kernel` or
    // `glm_quant_taps_int_kernel` with 0 global `f->wide` staging (`68.2 MB` saved!).
    uint32_t max_non_tap_k = d.d;
    if (q_dim > max_non_tap_k) max_non_tap_k = q_dim;
    if (d.ff > max_non_tap_k) max_non_tap_k = d.ff;
    if (max_non_tap_k > f->smem_max) {
        if (max_non_tap_k > kVecSmemMax) {
            return cudaErrorInvalidValue;
        }
        GLM_TRY(ar.alloc(&f->wide, nb * max_non_tap_k));
    }
    GLM_TRY(ar.alloc(&f->x, nb * d.d));
    GLM_TRY(ar.alloc(&f->f, nb * d.d));
    GLM_TRY(ar.alloc(&f->hbuf_a, nb * d.d));
    GLM_TRY(ar.alloc(&f->hbuf_b, nb * d.d));
    GLM_TRY(ar.alloc(&f->hidden, nb * d.d));
    GLM_TRY(ar.alloc(&f->dyn_a, nb * f->proj()));
    GLM_TRY(ar.alloc(&f->dyn_f, nb * f->proj()));
    GLM_TRY(ar.alloc(&f->attn_out, nb * q_dim));
    GLM_TRY(ar.alloc(&f->attn_part, nb * d.n_kv_heads * attn_slices() * attn_part_stride(d.head_dim)));
    uint32_t s_qkv = 1, s_o = 1, s_gu = 1, s_dn = 1;
    for (const DflLayer& l : f->layers) {
        if (l.qkv.split > s_qkv) s_qkv = l.qkv.split;
        if (l.o.split > s_o) s_o = l.o.split;
        if (l.gu.split > s_gu) s_gu = l.gu.split;
        if (l.down.split > s_dn) s_dn = l.down.split;
    }
    // Non-overlapping drafter float scratch slab:
    //   Inject: y_fc -> y_kv
    //   Draft : y_qkv -> y_o -> y_gu -> (y_dn separate) -> y_head
    const uint64_t df_fc = static_cast<uint64_t>(f->fc.split) * mt * d.d;
    const uint64_t df_kv = static_cast<uint64_t>(f->kv_all.split) * mt * f->kv_all.rows;
    const uint64_t df_qkv = static_cast<uint64_t>(s_qkv) * mt * (q_dim + 2u * kv_dim);
    const uint64_t df_o = static_cast<uint64_t>(s_o) * mt * d.d;
    const uint64_t df_gu = static_cast<uint64_t>(s_gu) * mt * 2u * d.ff;
    const bool has_dfl_sign_screen = (f->target->head_sign_bits != nullptr && d.act16 == 0u);
    const uint64_t df_head = has_dfl_sign_screen
        ? (static_cast<uint64_t>(f->target->head.split) * 128ull * vocab)
        : (static_cast<uint64_t>(f->target->head.split) * nb * vocab);
    uint64_t df_work = df_fc;
    if (df_kv > df_work) df_work = df_kv;
    if (df_qkv > df_work) df_work = df_qkv;
    if (df_o > df_work) df_work = df_o;
    if (df_gu > df_work) df_work = df_gu;
    if (df_head > df_work) df_work = df_head;
    float* df_slab = nullptr;
    GLM_TRY(ar.alloc(&df_slab, df_work));
    f->y_fc = df_slab;
    f->y_kv = df_slab;
    f->y_qkv = df_slab;
    f->y_o = df_slab;
    f->y_gu = df_slab;
    f->y_head = df_slab;
    GLM_TRY(ar.alloc(&f->y_dn, s_dn * mt * d.d));
    GLM_TRY(ar.alloc(&f->gate, nb * d.rank));
    GLM_TRY(ar.alloc(&f->cand, nb * GLM_MAX_TOPK));
    GLM_TRY(ar.alloc(&f->unary, nb * GLM_MAX_TOPK));
    GLM_TRY(ar.alloc(&f->scores, nb * GLM_MAX_TOPK * GLM_MAX_TOPK));
    GLM_TRY(ar.alloc(&f->dspark_ids, nb));
    GLM_TRY(ar.alloc(&f->dspark_surv, nb));
    GLM_TRY(cudaMemset(f->cand, 0, nb * GLM_MAX_TOPK * sizeof(uint32_t)));
    GLM_TRY(cudaMemset(f->unary, 0, nb * GLM_MAX_TOPK * sizeof(float)));
    GLM_TRY(cudaMemset(f->scores, 0, nb * GLM_MAX_TOPK * GLM_MAX_TOPK * sizeof(float)));
    GLM_TRY(ar.alloc(&f->step, 1));
    GLM_TRY(cudaMemset(f->step, 0, sizeof(GlmStep)));
    uint64_t cap16 = (static_cast<uint64_t>(d.ctx_cap) + 15u) / 16u * 16u;
    if (d.window != 0u && (f->target->d.flags & GLM_FLAG_PAGED_SWA) != 0u) {
        // Compact per-slot SWA ring allocation for multi-slot serving (`max_slots` up to 128):
        // single-slot keeps `max_tok` slack for Stream-2 async prefill tap overlap, while multi-slot
        // uses compact `(window + 2 * GLM_MAX_BLOCK)` ring tiles + FP8 `kv8` rings above 16 slots
        // (`~5.49 MB/slot` -> all 80..128 DFlash-2 slots fit in `< 705 MB` on 32 GB RTX 5090!).
        const uint32_t extra_slack = (f->target->max_slots > 1u) ? 0u : f->max_tok;
        const uint32_t ring_tiles = (d.window + extra_slack + 2u * GLM_MAX_BLOCK + 15u) / 16u + 4u;
        if (static_cast<uint64_t>(ring_tiles) * 16u < cap16) {
            f->ring_tiles = ring_tiles;
            size_t free_b = 0, total_b = 0;
            const bool have_mem = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            uint32_t want_slots = f->target->max_slots <= GLM_MAX_SLOTS ? f->target->max_slots : GLM_MAX_SLOTS;
            if (have_mem && total_b < (28ull << 30) && f->target->tp == nullptr && want_slots > 4u) {
                want_slots = 4u;
            }
            f->fp8_ctx_kv = (f->target->fp8_kv && want_slots > 16u);
            const uint64_t elem_b = f->fp8_ctx_kv ? 1ull : sizeof(__half);
            const uint64_t per_slot_b =
                static_cast<uint64_t>(f->layers.size()) * 2ull * ring_tiles * 16ull * kv_dim * elem_b;
            if (have_mem && per_slot_b > 0 && want_slots > 1u) {
                const uint64_t safety = 512ull * 1024ull * 1024ull;
                if (free_b <= per_slot_b + safety) {
                    want_slots = 1u;
                } else {
                    const uint32_t fit = static_cast<uint32_t>((free_b - safety) / per_slot_b);
                    if (fit < want_slots) want_slots = fit < 1u ? 1u : fit;
                }
            }
            if (want_slots <= 16u) {
                f->fp8_ctx_kv = false;
            }
            f->max_slots = want_slots;
            cap16 = static_cast<uint64_t>(f->max_slots) * ring_tiles * 16u;
        }
    }
    for (DflLayer& l : f->layers) {
        if (f->fp8_ctx_kv) {
            GLM_TRY(ar.alloc(&l.ctx_k8, cap16 * kv_dim));
            GLM_TRY(ar.alloc(&l.ctx_v8, cap16 * kv_dim));
            GLM_TRY(cudaMemset(l.ctx_k8, 0, cap16 * kv_dim));
            GLM_TRY(cudaMemset(l.ctx_v8, 0, cap16 * kv_dim));
        } else {
            GLM_TRY(ar.alloc(&l.ctx_k, cap16 * kv_dim));
            GLM_TRY(ar.alloc(&l.ctx_v, cap16 * kv_dim));
            GLM_TRY(cudaMemset(l.ctx_k, 0, cap16 * kv_dim * sizeof(__half)));
            GLM_TRY(cudaMemset(l.ctx_v, 0, cap16 * kv_dim * sizeof(__half)));
        }
    }
    if (!f->layers.empty()) {
        std::vector<GlmRingKvLayerPtrs> dfl_ptrs;
        dfl_ptrs.reserve(f->layers.size());
        for (const DflLayer& l : f->layers) {
            GlmRingKvLayerPtrs rp = {};
            rp.k_ring = f->fp8_ctx_kv ? l.ctx_k8 : reinterpret_cast<uint8_t*>(l.ctx_k);
            rp.v_ring = f->fp8_ctx_kv ? l.ctx_v8 : reinterpret_cast<uint8_t*>(l.ctx_v);
            dfl_ptrs.push_back(rp);
        }
        GLM_TRY(ar.upload(&f->d_dfl_kv_ptrs, dfl_ptrs.data(), dfl_ptrs.size()));
    }
    uint32_t tk = f->target->act.code_stride <= kVecSmemMax ? f->target->act.code_stride : 0u;
    const uint32_t dfl_vec_dims[4] = {d.d, q_dim, d.ff, d.n_taps * d.d};
    for (uint32_t cand_k : dfl_vec_dims) {
        if (cand_k <= f->smem_max && cand_k > tk) {
            tk = cand_k;
        }
    }
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_vec_kernel), (kVWarps + tk) * sizeof(float)));
    const uint32_t bucket = (vocab + 1023u) / 1024u;
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_topk_kernel), (96u + 2u * GLM_MAX_TOPK + 2048u + 2u * d.top_k * bucket) * sizeof(uint32_t)));
    if (f->target->head_sign_bits != nullptr && d.act16 == 0u) {
        GLM_TRY(ar.alloc(&f->head_tile_scores, static_cast<uint64_t>(nb) * f->target->head.n_rt));
        GLM_TRY(ar.alloc(&f->head_sel_tiles, 1024ull));
        GLM_TRY(ar.alloc(&f->head_sel_row_map, 16384ull));
    }
    if (f->target->tp == nullptr) {
        if (cudaStreamCreateWithFlags(&f->inject_stream, cudaStreamNonBlocking) == cudaSuccess
            && cudaEventCreateWithFlags(&f->ev_tap_ready, cudaEventDisableTiming) == cudaSuccess
            && cudaEventCreateWithFlags(&f->ev_inject_done, cudaEventDisableTiming) == cudaSuccess) {
            f->target->attached_dfl = f;
        } else {
            if (f->ev_tap_ready != nullptr) { cudaEventDestroy(f->ev_tap_ready); f->ev_tap_ready = nullptr; }
            if (f->ev_inject_done != nullptr) { cudaEventDestroy(f->ev_inject_done); f->ev_inject_done = nullptr; }
            if (f->inject_stream != nullptr) { cudaStreamDestroy(f->inject_stream); f->inject_stream = nullptr; }
            cudaGetLastError();
        }
    }
    f->finalized = true;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_set_shortlist(uint64_t handle, const uint32_t* token_ids, uint32_t n_tokens) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized) {
        return cudaErrorInvalidValue;
    }
    if (token_ids == nullptr || n_tokens == 0u || n_tokens % 16u != 0u
        || n_tokens >= f->target->d.vocab || env_u32("LOOPY_GLIMMER_SHORTLIST", 1u) == 0u) {
        return cudaSuccess;
    }
    // When 2-Stage 1-Bit Sign-Screened LM Head is active on the target head, DFlash-2 screens all
    // 202,048 rows down to 8,192 rows (`512` tiles) at 2.4x less DRAM bandwidth than a 131,072-row
    // shortlist, saving 477 MiB of GPU VRAM while keeping 100% full-vocabulary recall.
    if (f->target->head_sign_bits != nullptr && f->head_tile_scores != nullptr) {
        return cudaSuccess;
    }
    const Mat& full_head = f->target->head;
    if (full_head.tiles == nullptr
        || (full_head.wmode != GLM_WMODE_NVFP4 && full_head.wmode != GLM_WMODE_G256)) {
        return cudaSuccess;
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (token_ids[i] >= f->target->d.vocab || (i > 0u && token_ids[i] <= token_ids[i - 1u])) {
            return cudaErrorInvalidValue;
        }
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const uint32_t n_rt = n_tokens / 16u;
    const uint64_t tile_bytes_total = static_cast<uint64_t>(n_rt) * full_head.n_groups * full_head.tile_bytes;
    const uint64_t map_bytes = static_cast<uint64_t>(n_tokens) * sizeof(uint32_t);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return cudaSuccess;
    }
    // Preserve flagship 1M-context + ViT tight VRAM envelope while activating automatically when headroom permits.
    const uint64_t safety_b = (f->target->d.kv_cap >= 524288u)
        ? (3584ull * 1024ull * 1024ull)
        : (512ull * 1024ull * 1024ull);
    if (free_b < tile_bytes_total + map_bytes + safety_b) {
        return cudaSuccess;
    }
    destroy_graphs(f->graphs);
    f->shortlist_arena.release();
    f->short_head = {};
    f->short_map = nullptr;

    uint8_t* d_tiles = nullptr;
    if (f->shortlist_arena.alloc(&d_tiles, tile_bytes_total) != cudaSuccess
        || f->shortlist_arena.upload(&f->short_map, token_ids, n_tokens) != cudaSuccess) {
        f->shortlist_arena.release();
        f->short_map = nullptr;
        cudaGetLastError();
        return cudaSuccess;
    }
    ShortlistRepackArgs ra = {};
    ra.src_tiles = full_head.tiles;
    ra.dst_tiles = d_tiles;
    ra.row_map = f->short_map;
    ra.n_groups = full_head.n_groups;
    ra.wmode = full_head.wmode;
    glm_repack_head_shortlist_kernel<<<dim3(n_rt, full_head.n_groups), dim3(256), 0, f->ln.stream>>>(ra);
    if (cudaStreamSynchronize(f->ln.stream) != cudaSuccess) {
        f->shortlist_arena.release();
        f->short_map = nullptr;
        cudaGetLastError();
        return cudaSuccess;
    }
    f->short_head = full_head;
    f->short_head.tiles = d_tiles;
    f->short_head.rows = n_tokens;
    f->short_head.n_rt = n_rt;
    f->short_head.split = 1u;
    if (f->target->cuda_dev == 0) {
        fprintf(
            stderr,
            "[glimmer] Lossless GPU-repacked DFlash-2 Shortlist Head active: %u / %u tokens (%.1f%% smaller, %.1f MiB)\n",
            n_tokens,
            f->target->d.vocab,
            100.0 * (1.0 - static_cast<double>(n_tokens) / static_cast<double>(f->target->d.vocab)),
            static_cast<double>(tile_bytes_total + map_bytes) / (1024.0 * 1024.0));
    }
    return cudaSuccess;
}

int32_t loopy_glm_dfl_ctx_len_slot(uint64_t handle, uint32_t slot, uint32_t* out) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || out == nullptr || slot >= f->max_slots) {
        return cudaErrorInvalidValue;
    }
    *out = f->slot_ctx[slot];
    return cudaSuccess;
}

int32_t loopy_glm_dfl_ctx_len(uint64_t handle, uint32_t* out) {
    return loopy_glm_dfl_ctx_len_slot(handle, 0u, out);
}

int32_t loopy_glm_dfl_max_slots(uint64_t handle, uint32_t* out) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = f->max_slots;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_truncate_slot(uint64_t handle, uint32_t slot, uint32_t len) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (f->async_injected_valid && f->async_injected_slot == slot) {
        f->async_injected_valid = false;
    }
    if (slot < f->max_slots && len < f->slot_ctx[slot]) {
        const uint32_t prev = f->slot_ctx[slot];
        f->slot_ctx[slot] = len;
        if (len == 0u && prev > 0u && f->finalized) {
            GLM_TRY(cudaSetDevice(f->target->cuda_dev));
            const uint32_t kvd = f->kv_dim();
            uint64_t slot_off = 0ull;
            uint64_t slot_elems = 0ull;
            if (f->ring_tiles != 0u) {
                slot_off = static_cast<uint64_t>(slot) * f->ring_tiles * 16ull * kvd;
                slot_elems = static_cast<uint64_t>(f->ring_tiles) * 16ull * kvd;
            } else {
                const uint64_t cap16 = (static_cast<uint64_t>(f->d.ctx_cap) + 15ull) / 16ull * 16ull;
                uint64_t used16 = (static_cast<uint64_t>(prev) + GLM_MAX_BLOCK + 15ull) / 16ull * 16ull;
                if (used16 > cap16) used16 = cap16;
                slot_elems = used16 * kvd;
            }
            for (DflLayer& l : f->layers) {
                if (l.ctx_k != nullptr) {
                    GLM_TRY(cudaMemsetAsync(l.ctx_k + slot_off, 0, slot_elems * sizeof(__half), f->ln.stream));
                }
                if (l.ctx_v != nullptr) {
                    GLM_TRY(cudaMemsetAsync(l.ctx_v + slot_off, 0, slot_elems * sizeof(__half), f->ln.stream));
                }
                if (l.ctx_k8 != nullptr) {
                    GLM_TRY(cudaMemsetAsync(l.ctx_k8 + slot_off, 0, slot_elems, f->ln.stream));
                }
                if (l.ctx_v8 != nullptr) {
                    GLM_TRY(cudaMemsetAsync(l.ctx_v8 + slot_off, 0, slot_elems, f->ln.stream));
                }
            }
        }
    }
    return cudaSuccess;
}

int32_t loopy_glm_dfl_truncate(uint64_t handle, uint32_t len) {
    return loopy_glm_dfl_truncate_slot(handle, 0u, len);
}

int32_t loopy_glm_dfl_advance_slot(uint64_t handle, uint32_t slot, uint32_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || slot >= f->max_slots
        || static_cast<uint64_t>(f->slot_ctx[slot]) + n + GLM_MAX_BLOCK > f->d.ctx_cap) {
        return cudaErrorInvalidValue;
    }
    if (f->async_injected_valid && f->async_injected_slot == slot) {
        f->async_injected_valid = false;
    }
    f->slot_ctx[slot] += n;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_inject_slot(uint64_t handle, uint32_t slot, uint32_t tok_off, uint32_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || slot >= f->max_slots || n == 0
        || tok_off + n > f->target->last_n
        || static_cast<uint64_t>(f->slot_ctx[slot]) + n + GLM_MAX_BLOCK > f->d.ctx_cap) {
        return cudaErrorInvalidValue;
    }
    if (tok_off == 0u && f->async_injected_valid && f->async_injected_slot == slot
        && f->async_injected_pos0 == f->slot_ctx[slot] && f->async_injected_n == n) {
        f->async_injected_valid = false;
        f->slot_ctx[slot] += n;
        return cudaSuccess;
    }
    f->async_injected_valid = false;
    if (f->ring_tiles != 0u && f->d.window != 0u && n > f->d.window
        && n + 2u * GLM_MAX_BLOCK > f->ring_tiles * 16u) {
        const uint32_t skip = n - f->d.window;
        f->slot_ctx[slot] += skip;
        tok_off += skip;
        n = f->d.window;
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const cudaStream_t s = f->ln.stream;
    f->host_step.pos0 = f->slot_ctx[slot];
    f->host_step.n_tok = n;
    f->host_step.slot0 = slot;
    f->host_step.batch_mode = 0u;
    f->host_step.has_embd_override = 0u;
    GLM_TRY(f->h2d_ring.upload(f->step, &f->host_step, offsetof(GlmStep, tok_slot), s));
    if (tok_off == 0u) {
        const bool graph_ok = f->target->use_graph
            && (n <= 32u || n == 128u || n == 256u || n == 384u || n == f->max_tok);
        GLM_TRY(run_pass(s, graph_ok, f->graphs, static_cast<uint64_t>(n), [&] { return record_inject(f, 0u, n); }));
    } else {
        GLM_TRY(record_inject(f, tok_off, n));
    }
    f->slot_ctx[slot] += n;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_inject(uint64_t handle, uint32_t n) {
    return loopy_glm_dfl_inject_slot(handle, 0u, 0u, n);
}

int32_t loopy_glm_dfl_lattice(uint64_t handle, uint32_t* cand, float* scores, uint32_t n_slots) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || cand == nullptr || scores == nullptr || f->last_block < 2u || n_slots > f->last_block - 1u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t top_k = f->d.top_k;
    for (uint32_t i = 0; i < n_slots; ++i) {
        memcpy(cand + i * top_k, f->host_cand + i * GLM_MAX_TOPK, top_k * sizeof(uint32_t));
        memcpy(scores + static_cast<size_t>(i) * top_k * top_k,
               f->host_scores + static_cast<size_t>(i) * GLM_MAX_TOPK * GLM_MAX_TOPK, static_cast<size_t>(top_k) * top_k * sizeof(float));
    }
    return cudaSuccess;
}

int32_t loopy_glm_dfl_draft_chained_slot(
    uint64_t handle, uint32_t slot, uint32_t ctx_offset,
    uint32_t anchor, uint32_t n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out
) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || out_tok == nullptr || n_out == nullptr
        || slot >= f->max_slots || n_block < 2u || n_block > f->d.block_size
        || anchor >= f->target->d.vocab
        || static_cast<uint64_t>(f->slot_ctx[slot]) + ctx_offset + n_block > f->d.ctx_cap) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const cudaStream_t s = f->ln.stream;
    const uint32_t ns = n_block - 1u;
    const uint32_t top_k = f->d.top_k;
    f->host_step.pos0 = f->slot_ctx[slot] + ctx_offset;
    f->host_step.n_tok = n_block;
    f->host_step.slot0 = slot;
    f->host_step.batch_mode = 0u;
    f->host_step.has_embd_override = 0u;
    f->host_step.tok[0] = anchor;
    for (uint32_t i = 1; i < n_block; ++i) {
        f->host_step.tok[i] = f->d.mask_token;
    }
    GLM_TRY(f->h2d_ring.upload(f->step, &f->host_step, offsetof(GlmStep, out_tok), s));
    const uint64_t key = (1ull << 32) | n_block;
    GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key, [&] { return record_draft(f, n_block, 1u); }));
    uint32_t* cand = f->host_cand;
    float* scores = f->host_scores;
    GLM_TRY(cudaMemcpyAsync(cand, f->cand, ns * GLM_MAX_TOPK * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaMemcpyAsync(scores, f->scores, static_cast<size_t>(ns) * GLM_MAX_TOPK * GLM_MAX_TOPK * sizeof(float), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));
    f->last_block = n_block;

    uint32_t pred = 0;
    uint32_t count = 0;
    for (uint32_t i = 0; i < ns; ++i) {
        const float* col = scores + static_cast<size_t>(i) * GLM_MAX_TOPK * GLM_MAX_TOPK + pred * top_k;
        uint32_t best = 0;
        for (uint32_t k = 1; k < top_k; ++k) {
            if (col[k] > col[best]) {
                best = k;
            }
        }
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            sum += expf(col[k] - col[best]);
        }
        const float p = 1.0f / sum;
        if (p < p_min) {
            break;
        }
        pred = best;
        out_tok[count] = cand[i * GLM_MAX_TOPK + best];
        if (out_conf != nullptr) {
            out_conf[count] = p;
        }
        ++count;
    }
    *n_out = count;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_draft_slot(
    uint64_t handle, uint32_t slot, uint32_t anchor, uint32_t n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out
) {
    return loopy_glm_dfl_draft_chained_slot(handle, slot, 0u, anchor, n_block, p_min, out_tok, out_conf, n_out);
}

int32_t loopy_glm_dfl_draft(
    uint64_t handle, uint32_t anchor, uint32_t n_block, float p_min, uint32_t* out_tok,
    float* out_conf, uint32_t* n_out
) {
    return loopy_glm_dfl_draft_slot(handle, 0u, anchor, n_block, p_min, out_tok, out_conf, n_out);
}

int32_t loopy_glm_dfl_draft_batch(
    uint64_t handle, uint32_t n_active, const uint32_t* slots, const uint32_t* anchors,
    uint32_t k_draft, uint32_t* out_drafts
) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || slots == nullptr || anchors == nullptr || out_drafts == nullptr
        || n_active == 0u || k_draft == 0u || k_draft + 1u > f->d.block_size) {
        return cudaErrorInvalidValue;
    }
    const uint32_t k_blk = k_draft + 1u;
    const bool unscreened_narrow = (f->target->head_sign_bits == nullptr || f->d.act16 != 0u);
    const uint32_t eff_tok_cap = unscreened_narrow && f->target->d.vocab >= 32768u ? 128u : kMaxBatchDraft;
    const uint32_t max_seq_per_pass = eff_tok_cap / k_blk;
    if (max_seq_per_pass == 0u) {
        return cudaErrorInvalidValue;
    }
    for (uint32_t i = 0; i < n_active; ++i) {
        if (slots[i] >= f->max_slots || anchors[i] >= f->target->d.vocab) {
            return cudaErrorInvalidValue;
        }
    }

    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const cudaStream_t s = f->ln.stream;
    const uint32_t top_k = f->d.top_k;

    for (uint32_t base = 0; base < n_active; base += max_seq_per_pass) {
        const uint32_t sub_n = (n_active - base) < max_seq_per_pass ? (n_active - base) : max_seq_per_pass;
        const uint32_t total_tok = sub_n * k_blk;
        for (uint32_t i = 0; i < sub_n; ++i) {
            const uint32_t sl = slots[base + i];
            const uint32_t base_ctx = f->slot_ctx[sl];
            const uint32_t end_ctx = base_ctx + k_blk - 1u;
            for (uint32_t j = 0; j < k_blk; ++j) {
                const uint32_t t = i * k_blk + j;
                f->host_step.tok_slot[t] = sl;
                f->host_step.tok_pos[t] = base_ctx + j;
                f->host_step.tok_end_pos[t] = end_ctx;
                f->host_step.tok[t] = (j == 0u) ? anchors[base + i] : f->d.mask_token;
            }
        }
        f->host_step.pos0 = 0u;
        f->host_step.n_tok = total_tok;
        f->host_step.slot0 = 0u;
        f->host_step.batch_mode = 1u;
        f->host_step.has_embd_override = 0u;
        GLM_TRY(f->h2d_ring.upload(f->step, &f->host_step, offsetof(GlmStep, out_tok), s));
        const uint64_t key = (1ull << 34) | (static_cast<uint64_t>(sub_n) << 16) | k_blk;
        GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key, [&] { return record_draft(f, k_blk, sub_n); }));

        const uint32_t total_ns = sub_n * k_draft;
        GLM_TRY(cudaMemcpyAsync(f->host_cand, f->cand, total_tok * GLM_MAX_TOPK * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        GLM_TRY(cudaMemcpyAsync(f->host_scores, f->scores, static_cast<size_t>(total_ns) * GLM_MAX_TOPK * GLM_MAX_TOPK * sizeof(float), cudaMemcpyDeviceToHost, s));
        GLM_TRY(cudaStreamSynchronize(s));

        for (uint32_t i = 0; i < sub_n; ++i) {
            uint32_t pred = 0u;
            for (uint32_t j = 0; j < k_draft; ++j) {
                const uint32_t s_idx = i * k_draft + j;
                const uint32_t cand_row = i * k_blk + 1u + j;
                const float* col = f->host_scores + static_cast<size_t>(s_idx) * GLM_MAX_TOPK * GLM_MAX_TOPK + pred * top_k;
                uint32_t best = 0u;
                for (uint32_t k = 1; k < top_k; ++k) {
                    if (col[k] > col[best]) {
                        best = k;
                    }
                }
                pred = best;
                out_drafts[(base + i) * k_draft + j] = f->host_cand[cand_row * GLM_MAX_TOPK + best];
            }
        }
    }
    return cudaSuccess;
}

int32_t loopy_glm_dfl_draft_batch_dspark(
    uint64_t handle, uint32_t n_active, const uint32_t* slots, const uint32_t* anchors,
    uint32_t k_draft, uint32_t* out_draft_ids, float* out_surv_probs
) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || slots == nullptr || anchors == nullptr
        || out_draft_ids == nullptr || out_surv_probs == nullptr
        || n_active == 0u || n_active > GLM_MAX_SLOTS
        || k_draft == 0u || k_draft + 1u > f->d.block_size) {
        return cudaErrorInvalidValue;
    }
    const uint32_t k_blk = k_draft + 1u;
    const bool unscreened_narrow = (f->target->head_sign_bits == nullptr || f->d.act16 != 0u);
    const uint32_t eff_tok_cap = unscreened_narrow && f->target->d.vocab >= 32768u ? 128u : kMaxBatchDraft;
    const uint32_t max_seq_per_pass = eff_tok_cap / k_blk;
    if (max_seq_per_pass == 0u) {
        return cudaErrorInvalidValue;
    }
    for (uint32_t i = 0; i < n_active; ++i) {
        if (slots[i] >= f->max_slots || anchors[i] >= f->target->d.vocab) {
            return cudaErrorInvalidValue;
        }
    }

    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const cudaStream_t s = f->ln.stream;

    for (uint32_t base = 0; base < n_active; base += max_seq_per_pass) {
        const uint32_t sub_n = (n_active - base) < max_seq_per_pass ? (n_active - base) : max_seq_per_pass;
        const uint32_t total_tok = sub_n * k_blk;
        for (uint32_t i = 0; i < sub_n; ++i) {
            const uint32_t sl = slots[base + i];
            const uint32_t base_ctx = f->slot_ctx[sl];
            const uint32_t end_ctx = base_ctx + k_blk - 1u;
            for (uint32_t j = 0; j < k_blk; ++j) {
                const uint32_t t = i * k_blk + j;
                f->host_step.tok_slot[t] = sl;
                f->host_step.tok_pos[t] = base_ctx + j;
                f->host_step.tok_end_pos[t] = end_ctx;
                f->host_step.tok[t] = (j == 0u) ? anchors[base + i] : f->d.mask_token;
            }
        }
        f->host_step.pos0 = 0u;
        f->host_step.n_tok = total_tok;
        f->host_step.slot0 = 0u;
        f->host_step.batch_mode = 1u;
        f->host_step.has_embd_override = 0u;
        GLM_TRY(f->h2d_ring.upload(f->step, &f->host_step, offsetof(GlmStep, out_tok), s));
        const uint64_t key = (1ull << 36) | (static_cast<uint64_t>(sub_n) << 16) | k_blk;
        GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key, [&] {
            GLM_TRY(record_draft(f, k_blk, sub_n));
            DSparkSelectorWalkArgs sw = {};
            sw.st = f->step;
            sw.cand = f->cand;
            sw.scores = f->scores;
            sw.out_ids = f->dspark_ids;
            sw.out_surv = f->dspark_surv;
            sw.k_blk = k_blk;
            sw.top_k = f->d.top_k;
            f->ln.tag = "dspark_walk";
            return f->ln.run(dflash2_selector_walk_dspark_batched_kernel, dim3(sub_n), dim3(32), 0, sw);
        }));

        const size_t out_off = static_cast<size_t>(base) * k_blk;
        GLM_TRY(cudaMemcpyAsync(
            f->host_dspark_ids + out_off,
            f->dspark_ids,
            total_tok * sizeof(uint32_t),
            cudaMemcpyDeviceToHost,
            s));
        GLM_TRY(cudaMemcpyAsync(
            f->host_dspark_surv + out_off,
            f->dspark_surv,
            total_tok * sizeof(float),
            cudaMemcpyDeviceToHost,
            s));
    }
    GLM_TRY(cudaStreamSynchronize(s));
    const size_t total_all = static_cast<size_t>(n_active) * k_blk;
    memcpy(out_draft_ids, f->host_dspark_ids, total_all * sizeof(uint32_t));
    memcpy(out_surv_probs, f->host_dspark_surv, total_all * sizeof(float));
    return cudaSuccess;
}

int32_t loopy_glm_dfl_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || out == nullptr || tok >= f->last_block) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(cudaSetDevice(f->target->cuda_dev));
    const GlmDflDesc& d = f->d;
    GLM_TRY(cudaStreamSynchronize(f->ln.stream));
    switch (what) {
        case GLM_DFL_READ_HIDDEN:
            if (n != d.d) {
                return cudaErrorInvalidValue;
            }
            if (tok == 0u && f->last_skipped_row0 && !f->layers.empty()) {
                const DflLayer& ll = f->layers.back();
                const bool fp4 = f->use_nvfp4 && !prof().on;
                VecArgs fo = dfl_vec(f, d.d);
                fo.codes = nullptr;
                fo.res = f->f;
                fo.raw = f->y_dn;
                fo.raw_seg = dfl_eff_split(f, ll.down, f->last_block, fp4);
                fo.raw_seg_stride = static_cast<uint64_t>(f->max_tok) * ll.down.rows;
                fo.raw_stride = ll.down.rows;
                dfl_conv(f, fo, f->dyn_f, ll.ffn_conv_base, 1, 0u);
                fo.gamma = f->out_norm;
                fo.h_out = f->hidden;
                GLM_TRY(f->ln.vec(fo, 1u));
                GLM_TRY(cudaStreamSynchronize(f->ln.stream));
                f->last_skipped_row0 = false;
            }
            return cudaMemcpy(out, f->hidden + static_cast<uint64_t>(tok) * d.d, n * sizeof(float), cudaMemcpyDeviceToHost);
        case GLM_DFL_READ_CANDS: {
            if (n != d.top_k || tok == 0) {
                return cudaErrorInvalidValue;
            }
            uint32_t ids[GLM_MAX_TOPK];
            GLM_TRY(cudaMemcpy(ids, f->cand + (tok - 1u) * GLM_MAX_TOPK, sizeof(ids), cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < n; ++i) {
                out[i] = static_cast<float>(ids[i]);
            }
            return cudaSuccess;
        }
        case GLM_DFL_READ_SCORES:
            if (n != d.top_k * d.top_k || tok == 0) {
                return cudaErrorInvalidValue;
            }
            return cudaMemcpy(out, f->scores + static_cast<uint64_t>(tok - 1u) * GLM_MAX_TOPK * GLM_MAX_TOPK, n * sizeof(float), cudaMemcpyDeviceToHost);
        default:
            return cudaErrorInvalidValue;
    }
}

int32_t loopy_glm_dfl_device_bytes(uint64_t handle, uint64_t* out) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = f->arena.bytes + f->shortlist_arena.bytes;
    return cudaSuccess;
}

}  // extern "C"
