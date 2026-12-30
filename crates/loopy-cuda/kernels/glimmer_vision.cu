// Muse Glimmer 1.5 Multimodal Vision Encoder & Projector (ViT-50 + 2D RoPE + Sparse Window Attn).
// Targets sm_80+ using native BF16 Tensor Core MMA (m16n8k16.row.col.f32.bf16.bf16.f32).

#include "glimmer_api.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <new>
#include <vector>

#define VIS_TRY(expr)                        \
    do {                                     \
        const cudaError_t _e = (expr);       \
        if (_e != cudaSuccess) {             \
            return _e;                       \
        }                                    \
    } while (0)

namespace {

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = 0.0f;
    for (uint32_t w = 0; w < 8u; ++w) {
        s += red[w];
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ void mma_bf16(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct VisArena {
    std::vector<void*> ptrs;
    uint64_t bytes = 0;

    template <typename T>
    cudaError_t alloc(T** out, uint64_t count) {
        if (count == 0) {
            *out = nullptr;
            return cudaSuccess;
        }
        void* p = nullptr;
        const uint64_t nb = count * sizeof(T);
        const cudaError_t e = cudaMalloc(&p, static_cast<size_t>(nb));
        if (e != cudaSuccess) {
            return e;
        }
        ptrs.push_back(p);
        bytes += nb;
        *out = static_cast<T*>(p);
        return cudaSuccess;
    }

    template <typename T>
    cudaError_t upload(T** out, const T* host, uint64_t count) {
        VIS_TRY(alloc(out, count));
        if (count == 0) {
            return cudaSuccess;
        }
        return cudaMemcpy(*out, host, static_cast<size_t>(count * sizeof(T)), cudaMemcpyHostToDevice);
    }

    void release() {
        for (void* p : ptrs) {
            cudaFree(p);
        }
        ptrs.clear();
        bytes = 0;
    }
};

// BF16 Tensor-Core GEMM: C[M, N] = epilogue(A[M, K] * B[N, K]^T + bias[N], res[M, N]).
// Supports both Q8_32 block-scaled INT8 weights (B_q8 + B_s, 1.0625 B/weight, exact BF16 mantissa unpack
// into shared memory at ~50% global memory bandwidth) and raw BF16 weights (B).
// Requires N % 64 == 0 and K % 32 == 0; M may be any positive integer.
// epilogue: 0 = linear, 1 = exact erf GELU, 2 = residual add (+ res[m, n]).
struct VisGemmArgs {
    const uint16_t* A;
    const uint16_t* B;
    const int8_t* B_q8;
    const uint16_t* B_s;
    const float* bias;
    const float* res;
    float* out_f32;
    uint16_t* out_bf16;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t epilogue;
};

__global__ void __launch_bounds__(256) vis_gemm_bf16_kernel(VisGemmArgs a) {
    __shared__ __align__(16) uint16_t As[64][40];
    __shared__ __align__(16) uint16_t Bs[64][40];

    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t wm = (warp >> 2) * 32u;
    const uint32_t wn = (warp & 3u) * 16u;

    const uint32_t ld_r = threadIdx.x >> 2;
    const uint32_t ld_c = (threadIdx.x & 3u) * 8u;

    float acc[2][2][4];
    for (int im = 0; im < 2; ++im) {
        for (int in = 0; in < 2; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

    for (uint32_t k0 = 0; k0 < a.K; k0 += 32u) {
        if (m0 + ld_r < a.M) {
            *reinterpret_cast<uint4*>(&As[ld_r][ld_c]) = *reinterpret_cast<const uint4*>(
                a.A + static_cast<uint64_t>(m0 + ld_r) * a.K + k0 + ld_c);
        } else {
            *reinterpret_cast<uint4*>(&As[ld_r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (n0 + ld_r < a.N) {
            const uint64_t r = n0 + ld_r;
            if (a.B_q8 != nullptr) {
                const float s = bf16_to_f32(a.B_s[r * (a.K >> 5) + (k0 >> 5)]);
                const uint2 qv = *reinterpret_cast<const uint2*>(a.B_q8 + r * a.K + k0 + ld_c);
                const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
                uint16_t dst[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst[i] = f32_to_bf16(static_cast<float>(qb[i]) * s);
                }
                *reinterpret_cast<uint4*>(&Bs[ld_r][ld_c]) = *reinterpret_cast<const uint4*>(dst);
            } else {
                *reinterpret_cast<uint4*>(&Bs[ld_r][ld_c]) = *reinterpret_cast<const uint4*>(
                    a.B + r * a.K + k0 + ld_c);
            }
        } else {
            *reinterpret_cast<uint4*>(&Bs[ld_r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        for (uint32_t ks = 0; ks < 32u; ks += 16u) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            for (int im = 0; im < 2; ++im) {
                const uint32_t mr = wm + static_cast<uint32_t>(im) * 16u;
                a0[im] = *reinterpret_cast<const uint32_t*>(&As[mr + grp][ks + 2u * tig]);
                a1[im] = *reinterpret_cast<const uint32_t*>(&As[mr + grp + 8u][ks + 2u * tig]);
                a2[im] = *reinterpret_cast<const uint32_t*>(&As[mr + grp][ks + 2u * tig + 8u]);
                a3[im] = *reinterpret_cast<const uint32_t*>(&As[mr + grp + 8u][ks + 2u * tig + 8u]);
            }
            for (int in = 0; in < 2; ++in) {
                const uint32_t nr = wn + static_cast<uint32_t>(in) * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Bs[nr + grp][ks + 2u * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Bs[nr + grp][ks + 2u * tig + 8u]);
                mma_bf16(acc[0][in], a0[0], a1[0], a2[0], a3[0], b0, b1);
                mma_bf16(acc[1][in], a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
        }
        __syncthreads();
    }

    for (int im = 0; im < 2; ++im) {
        for (int in = 0; in < 2; ++in) {
            for (int i = 0; i < 4; ++i) {
                const uint32_t r = m0 + wm + static_cast<uint32_t>(im) * 16u + grp + (i >= 2 ? 8u : 0u);
                const uint32_t c = n0 + wn + static_cast<uint32_t>(in) * 8u + 2u * tig + (i & 1);
                if (r < a.M && c < a.N) {
                    const uint64_t idx = static_cast<uint64_t>(r) * a.N + c;
                    float v = acc[im][in][i];
                    if (a.bias != nullptr) {
                        v += a.bias[c];
                    }
                    if (a.epilogue == 1u) {
                        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
                    } else if (a.epilogue == 2u && a.res != nullptr) {
                        v += a.res[idx];
                    }
                    if (a.out_f32 != nullptr) {
                        a.out_f32[idx] = v;
                    }
                    if (a.out_bf16 != nullptr) {
                        a.out_bf16[idx] = f32_to_bf16(v);
                    }
                }
            }
        }
    }
}

// Standard LayerNorm over D channels per row, with optional inv_perm gather on input.
__global__ void __launch_bounds__(256) vis_ln_kernel(
    const float* x, const uint32_t* inv_perm, const float* w, const float* b,
    float* out_f32, uint16_t* out_bf16, uint32_t D, float eps
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    const uint32_t src_row = inv_perm != nullptr ? inv_perm[row] : row;
    const float* xr = x + static_cast<uint64_t>(src_row) * D;

    float sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < D; c += 256u) {
        sum += xr[c];
    }
    const float mean = block_sum256(sum, red) / static_cast<float>(D);

    float sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < D; c += 256u) {
        const float d = xr[c] - mean;
        sq += d * d;
    }
    const float inv_std = rsqrtf(block_sum256(sq, red) / static_cast<float>(D) + eps);

    const uint64_t dst_base = static_cast<uint64_t>(row) * D;
    for (uint32_t c = threadIdx.x; c < D; c += 256u) {
        // Match HF/vLLM BF16 LayerNorm boundary before linear projection.
        const float y = (xr[c] - mean) * inv_std * w[c] + b[c];
        const uint16_t yb = f32_to_bf16(y);
        if (out_bf16 != nullptr) {
            out_bf16[dst_base + c] = yb;
        }
        if (out_f32 != nullptr) {
            out_f32[dst_base + c] = bf16_to_f32(yb);
        }
    }
}

// Applies 2D interleaved-pair RoPE matching ggml build_rope_2d (mode=0) on mmproj Q/K weights:
// dims [0, hd/2) rotate adjacent pairs (2*k, 2*k+1) by width angles rope_cos/sin[0..hd/4);
// dims [hd/2, hd) rotate adjacent pairs (hd/2 + 2*k, hd/2 + 2*k+1) by height angles rope_cos/sin[hd/4..hd/2).
__global__ void __launch_bounds__(64) vis_apply_rope_bf16_kernel(
    const float* qkv, const float* rope_cos, const float* rope_sin,
    uint16_t* Q_out, uint16_t* K_out, uint16_t* V_out,
    uint32_t n_patches, uint32_t n_heads, uint32_t hd
) {
    const uint32_t h = blockIdx.x;
    const uint32_t p = blockIdx.y;
    const uint32_t hidden = n_heads * hd;
    const uint32_t half_hd = hd >> 1;
    const uint64_t src_base = static_cast<uint64_t>(p) * (3u * hidden);
    const uint64_t cs_base = static_cast<uint64_t>(p) * half_hd;
    const uint64_t dst_base = (static_cast<uint64_t>(h) * n_patches + p) * hd;

    for (uint32_t d = threadIdx.x; d < half_hd; d += 64u) {
        const float cs = rope_cos[cs_base + d];
        const float sn = rope_sin[cs_base + d];
        const uint32_t i0 = 2u * d;
        const uint32_t i1 = 2u * d + 1u;

        const float q0 = qkv[src_base + h * hd + i0];
        const float q1 = qkv[src_base + h * hd + i1];
        const float k0 = qkv[src_base + hidden + h * hd + i0];
        const float k1 = qkv[src_base + hidden + h * hd + i1];
        const float v0 = qkv[src_base + 2u * hidden + h * hd + i0];
        const float v1 = qkv[src_base + 2u * hidden + h * hd + i1];

        Q_out[dst_base + i0] = f32_to_bf16(q0 * cs - q1 * sn);
        Q_out[dst_base + i1] = f32_to_bf16(q0 * sn + q1 * cs);
        K_out[dst_base + i0] = f32_to_bf16(k0 * cs - k1 * sn);
        K_out[dst_base + i1] = f32_to_bf16(k0 * sn + k1 * cs);
        V_out[dst_base + i0] = f32_to_bf16(v0);
        V_out[dst_base + i1] = f32_to_bf16(v1);
    }
}

struct VisAttnTile {
    uint32_t w0;
    uint32_t w1;
    uint32_t q0;
};

// BF16 Tensor-Core FlashAttention-2 for Muse Glimmer 1.5 ViT (`head_dim == 96`, `sm_80+`):
// 128 threads (4 warps) compute 64 queries x 32 keys per iteration using `m16n8k16.row.col.f32.bf16.bf16.f32`
// for BOTH `Q * K^T` and `P * V` directly in registers (zero shared-memory round-trip for `P`).
__global__ void __launch_bounds__(128) vis_attn_flash96_bf16_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const VisAttnTile* __restrict__ tiles, uint16_t* __restrict__ out_bf16,
    uint32_t n_patches, uint32_t n_heads, float scale
) {
    __shared__ __align__(16) uint16_t sm_qk[64][104];
    __shared__ __align__(16) uint16_t Vt[96][36];

    const VisAttnTile tile = tiles[blockIdx.x];
    const uint32_t h = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t mr = warp * 16u;

    const uint64_t h_off = static_cast<uint64_t>(h) * n_patches * 96ull;
    const uint16_t* Qh = Q + h_off;
    const uint16_t* Kh = K + h_off;
    const uint16_t* Vh = V + h_off;

    const uint32_t nq = (tile.w1 - tile.q0) < 64u ? (tile.w1 - tile.q0) : 64u;
    for (uint32_t u = tid; u < 768u; u += 128u) {
        const uint32_t qr = u / 12u;
        const uint32_t c8 = (u - qr * 12u) * 8u;
        *reinterpret_cast<uint4*>(&sm_qk[qr][c8]) = (qr < nq)
            ? *reinterpret_cast<const uint4*>(Qh + static_cast<uint64_t>(tile.q0 + qr) * 96ull + c8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    uint32_t q_frag[6][4];
    #pragma unroll
    for (uint32_t kd = 0; kd < 6u; ++kd) {
        const uint32_t ks = kd * 16u;
        q_frag[kd][0] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp][ks + 2u * tig]);
        q_frag[kd][1] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp + 8u][ks + 2u * tig]);
        q_frag[kd][2] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp][ks + 2u * tig + 8u]);
        q_frag[kd][3] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp + 8u][ks + 2u * tig + 8u]);
    }
    __syncthreads();

    float o_acc[12][4];
    #pragma unroll
    for (int dt = 0; dt < 12; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (uint32_t k0 = tile.w0; k0 < tile.w1; k0 += 32u) {
        const uint32_t nk = (tile.w1 - k0) < 32u ? (tile.w1 - k0) : 32u;
        for (uint32_t u = tid; u < 384u; u += 128u) {
            const uint32_t kj = u / 12u;
            const uint32_t c8 = (u - kj * 12u) * 8u;
            const uint4 kv = (kj < nk)
                ? *reinterpret_cast<const uint4*>(Kh + static_cast<uint64_t>(k0 + kj) * 96ull + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_qk[kj][c8]) = kv;

            const uint4 vv = (kj < nk)
                ? *reinterpret_cast<const uint4*>(Vh + static_cast<uint64_t>(k0 + kj) * 96ull + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint16_t* vb = reinterpret_cast<const uint16_t*>(&vv);
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                Vt[c8 + j][kj] = vb[j];
            }
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t kd = 0; kd < 6u; ++kd) {
            const uint32_t ks = kd * 16u;
            #pragma unroll
            for (uint32_t nt = 0; nt < 4u; ++nt) {
                const uint32_t kn = nt * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_qk[kn + grp][ks + 2u * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_qk[kn + grp][ks + 2u * tig + 8u]);
                mma_bf16(s_acc[nt], q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3], b0, b1);
            }
        }

        float rmax0 = -INFINITY;
        float rmax1 = -INFINITY;
        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t kc0 = nt * 8u + 2u * tig;
            const uint32_t kc1 = kc0 + 1u;
            s_acc[nt][0] = (kc0 < nk) ? (s_acc[nt][0] * scale) : -INFINITY;
            s_acc[nt][1] = (kc1 < nk) ? (s_acc[nt][1] * scale) : -INFINITY;
            s_acc[nt][2] = (kc0 < nk) ? (s_acc[nt][2] * scale) : -INFINITY;
            s_acc[nt][3] = (kc1 < nk) ? (s_acc[nt][3] * scale) : -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float m_new0 = fmaxf(m0, rmax0);
        const float m_new1 = fmaxf(m1, rmax1);
        const float alpha0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - m_new0);
        const float alpha1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - m_new1);
        m0 = m_new0;
        m1 = m_new1;
        l0 *= alpha0;
        l1 *= alpha1;

        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        uint32_t p_frag[4][2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p00 = (s_acc[nt][0] == -INFINITY) ? 0.0f : __expf(s_acc[nt][0] - m_new0);
            const float p01 = (s_acc[nt][1] == -INFINITY) ? 0.0f : __expf(s_acc[nt][1] - m_new0);
            const float p10 = (s_acc[nt][2] == -INFINITY) ? 0.0f : __expf(s_acc[nt][2] - m_new1);
            const float p11 = (s_acc[nt][3] == -INFINITY) ? 0.0f : __expf(s_acc[nt][3] - m_new1);
            const uint16_t b00 = f32_to_bf16(p00);
            const uint16_t b01 = f32_to_bf16(p01);
            const uint16_t b10 = f32_to_bf16(p10);
            const uint16_t b11 = f32_to_bf16(p11);
            l0 += bf16_to_f32(b00) + bf16_to_f32(b01);
            l1 += bf16_to_f32(b10) + bf16_to_f32(b11);
            p_frag[nt][0] = static_cast<uint32_t>(b00) | (static_cast<uint32_t>(b01) << 16);
            p_frag[nt][1] = static_cast<uint32_t>(b10) | (static_cast<uint32_t>(b11) << 16);
        }

        #pragma unroll
        for (uint32_t dt = 0; dt < 12u; ++dt) {
            const uint32_t d_row = dt * 8u + grp;
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&Vt[d_row][2u * tig]);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&Vt[d_row][8u + 2u * tig]);
            mma_bf16(o_acc[dt], p_frag[0][0], p_frag[0][1], p_frag[1][0], p_frag[1][1], vb0, vb1);
        }
        if (nk > 16u) {
            #pragma unroll
            for (uint32_t dt = 0; dt < 12u; ++dt) {
                const uint32_t d_row = dt * 8u + grp;
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&Vt[d_row][16u + 2u * tig]);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&Vt[d_row][24u + 2u * tig]);
                mma_bf16(o_acc[dt], p_frag[2][0], p_frag[2][1], p_frag[3][0], p_frag[3][1], vb0, vb1);
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    const float inv0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float inv1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;

    const uint32_t qr0 = tile.q0 + mr + grp;
    const uint32_t qr1 = qr0 + 8u;
    if (qr0 < tile.w1) {
        uint16_t* dst0 = out_bf16 + (static_cast<uint64_t>(qr0) * n_heads + h) * 96ull;
        #pragma unroll
        for (uint32_t dt = 0; dt < 12u; ++dt) {
            const uint16_t y0 = f32_to_bf16(o_acc[dt][0] * inv0);
            const uint16_t y1 = f32_to_bf16(o_acc[dt][1] * inv0);
            *reinterpret_cast<uint32_t*>(dst0 + dt * 8u + 2u * tig) =
                static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
        }
    }
    if (qr1 < tile.w1) {
        uint16_t* dst1 = out_bf16 + (static_cast<uint64_t>(qr1) * n_heads + h) * 96ull;
        #pragma unroll
        for (uint32_t dt = 0; dt < 12u; ++dt) {
            const uint16_t y0 = f32_to_bf16(o_acc[dt][2] * inv1);
            const uint16_t y1 = f32_to_bf16(o_acc[dt][3] * inv1);
            *reinterpret_cast<uint32_t*>(dst1 + dt * 8u + 2u * tig) =
                static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
        }
    }
}

// Shared-memory tiled bidirectional FlashAttention fallback for non-96 head_dim.
__global__ void __launch_bounds__(256, 2) vis_attn_window_kernel(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    const VisAttnTile* tiles, uint16_t* out_bf16,
    uint32_t n_patches, uint32_t n_heads, uint32_t hd, float scale
) {
    __shared__ float Ks[32][132];
    __shared__ float Vs[32][132];

    const VisAttnTile tile = tiles[blockIdx.x];
    const uint32_t h = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t epl = hd >> 5;
    const uint32_t q_idx = tile.q0 + warp;
    const bool q_live = q_idx < tile.w1;

    const uint64_t h_off = static_cast<uint64_t>(h) * n_patches * hd;
    const uint16_t* Qh = Q + h_off;
    const uint16_t* Kh = K + h_off;
    const uint16_t* Vh = V + h_off;

    float q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_live) {
        for (uint32_t j = 0; j < epl; ++j) {
            q[j] = bf16_to_f32(Qh[static_cast<uint64_t>(q_idx) * hd + lane + j * 32u]);
        }
    }

    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;

    for (uint32_t k0 = tile.w0; k0 < tile.w1; k0 += 32u) {
        const uint32_t nk = (tile.w1 - k0) < 32u ? (tile.w1 - k0) : 32u;
        const uint32_t total = nk * hd;
        for (uint32_t idx = threadIdx.x; idx < total; idx += 256u) {
            const uint32_t kj = idx / hd;
            const uint32_t kd = idx - kj * hd;
            const uint64_t gidx = static_cast<uint64_t>(k0 + kj) * hd + kd;
            Ks[kj][kd] = bf16_to_f32(Kh[gidx]);
            Vs[kj][kd] = bf16_to_f32(Vh[gidx]);
        }
        __syncthreads();

        if (q_live) {
            for (uint32_t kj = 0; kj < nk; ++kj) {
                float dot = 0.0f;
                for (uint32_t j = 0; j < epl; ++j) {
                    dot += q[j] * Ks[kj][lane + j * 32u];
                }
                dot = warp_sum(dot) * scale;
                const float m_new = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float p = expf(dot - m_new);
                l = l * alpha + p;
                for (uint32_t j = 0; j < epl; ++j) {
                    o[j] = o[j] * alpha + p * Vs[kj][lane + j * 32u];
                }
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (q_live) {
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        const uint64_t out_base = (static_cast<uint64_t>(q_idx) * n_heads + h) * hd;
        for (uint32_t j = 0; j < epl; ++j) {
            out_bf16[out_base + lane + j * 32u] = f32_to_bf16(o[j] * inv_l);
        }
    }
}

// 2x2 interleaved pixel shuffle (with optional pre-shuffle `pool_factor x pool_factor` video spatial
// average pooling): [grid_h, grid_w, hidden] -> [n_merged, hidden * merge_sq]
// matching `_pool_video_features` + `.view(-1, merge_sq, hidden).permute(0, 2, 1).reshape(-1, hidden * merge_sq)`.
// When `merge_desc != nullptr`, `merge_desc[m_idx] = {patch_offset, local_m_idx, grid_w, pool_factor}`
// supports mixed multi-image and multi-video-group batched shuffling in a single kernel launch.
__global__ void __launch_bounds__(256) vis_pixel_shuffle_kernel(
    const float* post_f32, const uint4* merge_desc, uint16_t* shuf_bf16,
    uint32_t single_grid_w, uint32_t merge_size, uint32_t hidden
) {
    const uint32_t m_idx = blockIdx.x;
    uint32_t p_off = 0u;
    uint32_t local_m = m_idx;
    uint32_t grid_w = single_grid_w;
    uint32_t pool_factor = 1u;
    if (merge_desc != nullptr) {
        const uint4 md = merge_desc[m_idx];
        p_off = md.x;
        local_m = md.y;
        grid_w = md.z;
        if (md.w > 1u) {
            pool_factor = md.w;
        }
    }
    const uint32_t post_grid_w = grid_w / pool_factor;
    const uint32_t mw = post_grid_w / merge_size;
    const uint32_t mr = local_m / mw;
    const uint32_t mc = local_m - mr * mw;
    const uint32_t merge_sq = merge_size * merge_size;
    const uint64_t dst_base = static_cast<uint64_t>(m_idx) * hidden * merge_sq;
    const float inv_pool_sq = 1.0f / static_cast<float>(pool_factor * pool_factor);

    for (uint32_t c = threadIdx.x; c < hidden; c += 256u) {
        for (uint32_t dy = 0; dy < merge_size; ++dy) {
            for (uint32_t dx = 0; dx < merge_size; ++dx) {
                const uint32_t sub = dy * merge_size + dx;
                const uint32_t pr = (mr * merge_size + dy) * pool_factor;
                const uint32_t pc = (mc * merge_size + dx) * pool_factor;
                float acc = 0.0f;
                for (uint32_t sr = 0; sr < pool_factor; ++sr) {
                    for (uint32_t sc = 0; sc < pool_factor; ++sc) {
                        const uint32_t p_idx = p_off + (pr + sr) * grid_w + (pc + sc);
                        acc += post_f32[static_cast<uint64_t>(p_idx) * hidden + c];
                    }
                }
                shuf_bf16[dst_base + c * merge_sq + sub] = f32_to_bf16(acc * inv_pool_sq);
            }
        }
    }
}

__device__ __forceinline__ float vis_lanczos3(float x) {
    const float ax = fabsf(x);
    if (ax < 1e-6f) {
        return 1.0f;
    }
    if (ax >= 3.0f) {
        return 0.0f;
    }
    constexpr float kPi = 3.14159265358979323846f;
    const float px = kPi * x;
    const float px3 = px * (1.0f / 3.0f);
    return (sinf(px) * sinf(px3)) / (px * px3);
}

// Separable anti-aliased Lanczos3 horizontal pass: RGB8 [src_h, src_w, 3] -> F32 [src_h, dst_w, 3].
__global__ void __launch_bounds__(256) vis_lanczos3_h_kernel(
    const uint8_t* __restrict__ src_rgb, float* __restrict__ tmp_f32,
    uint32_t src_h, uint32_t src_w, uint32_t dst_w
) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = src_h * dst_w;
    if (idx >= total) {
        return;
    }
    const uint32_t y = idx / dst_w;
    const uint32_t dx = idx - y * dst_w;
    const float ratio = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float center = (static_cast<float>(dx) + 0.5f) * ratio - 0.5f;
    const float fscale = fmaxf(ratio, 1.0f);
    const float inv_fscale = 1.0f / fscale;
    const float support = 3.0f * fscale;
    int left = static_cast<int>(ceilf(center - support));
    int right = static_cast<int>(floorf(center + support));
    if (left < 0) left = 0;
    if (right >= static_cast<int>(src_w)) right = static_cast<int>(src_w) - 1;

    const uint8_t* row = src_rgb + static_cast<uint64_t>(y) * src_w * 3u;
    float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f, w_sum = 0.0f;
    for (int sx = left; sx <= right; ++sx) {
        const float w = vis_lanczos3((static_cast<float>(sx) - center) * inv_fscale);
        const uint32_t p = static_cast<uint32_t>(sx) * 3u;
        r_acc += static_cast<float>(row[p]) * w;
        g_acc += static_cast<float>(row[p + 1u]) * w;
        b_acc += static_cast<float>(row[p + 2u]) * w;
        w_sum += w;
    }
    const float inv_w = w_sum != 0.0f ? (1.0f / w_sum) : 0.0f;
    const uint64_t out_p = static_cast<uint64_t>(idx) * 3u;
    tmp_f32[out_p] = r_acc * inv_w;
    tmp_f32[out_p + 1u] = g_acc * inv_w;
    tmp_f32[out_p + 2u] = b_acc * inv_w;
}

// Separable anti-aliased Lanczos3 vertical pass: F32 [src_h, dst_w, 3] -> RGB8 [dst_h, dst_w, 3].
__global__ void __launch_bounds__(256) vis_lanczos3_v_kernel(
    const float* __restrict__ tmp_f32, uint8_t* __restrict__ dst_rgb,
    uint32_t src_h, uint32_t dst_h, uint32_t dst_w
) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = dst_h * dst_w;
    if (idx >= total) {
        return;
    }
    const uint32_t dy = idx / dst_w;
    const uint32_t dx = idx - dy * dst_w;
    const float ratio = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float center = (static_cast<float>(dy) + 0.5f) * ratio - 0.5f;
    const float fscale = fmaxf(ratio, 1.0f);
    const float inv_fscale = 1.0f / fscale;
    const float support = 3.0f * fscale;
    int top = static_cast<int>(ceilf(center - support));
    int bot = static_cast<int>(floorf(center + support));
    if (top < 0) top = 0;
    if (bot >= static_cast<int>(src_h)) bot = static_cast<int>(src_h) - 1;

    float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f, w_sum = 0.0f;
    for (int sy = top; sy <= bot; ++sy) {
        const float w = vis_lanczos3((static_cast<float>(sy) - center) * inv_fscale);
        const uint64_t p = (static_cast<uint64_t>(sy) * dst_w + dx) * 3u;
        r_acc += tmp_f32[p] * w;
        g_acc += tmp_f32[p + 1u] * w;
        b_acc += tmp_f32[p + 2u] * w;
        w_sum += w;
    }
    const float inv_w = w_sum != 0.0f ? (1.0f / w_sum) : 0.0f;
    auto to_u8 = [](float v) -> uint8_t {
        const float c = fminf(fmaxf(v, 0.0f), 255.0f);
        return static_cast<uint8_t>(__float2int_rn(c));
    };
    const uint64_t out_p = static_cast<uint64_t>(idx) * 3u;
    dst_rgb[out_p] = to_u8(r_acc * inv_w);
    dst_rgb[out_p + 1u] = to_u8(g_acc * inv_w);
    dst_rgb[out_p + 2u] = to_u8(b_acc * inv_w);
}

// One CTA (256 threads) per 14x14 patch of an image: computes closed-form 32x32 sparse-window
// index, writes normalized CHW BF16 patch (padded to `patch_in_pad=640`), bilinearly interpolates
// `pos_table` [32, 32, hidden] (rounded through BF16), builds 1-indexed 2D RoPE cos/sin, and
// records `inv_perm[p_off + orig_idx] = p_off + sparse_idx`.
__global__ void __launch_bounds__(256) vis_prep_patches_kernel(
    const uint8_t* __restrict__ rgb, const float* __restrict__ pos_table,
    uint16_t* __restrict__ out_patches, float* __restrict__ out_pos_emb,
    float* __restrict__ out_cos, float* __restrict__ out_sin, uint32_t* __restrict__ out_inv_perm,
    uint32_t p_off, uint32_t grid_h, uint32_t grid_w, uint32_t patch_in_pad,
    uint32_t hidden, uint32_t head_dim
) {
    const uint32_t orig_idx = blockIdx.x;
    const uint32_t pr = orig_idx / grid_w;
    const uint32_t pc = orig_idx - pr * grid_w;

    const uint32_t bh = pr >> 5;
    const uint32_t bw = pc >> 5;
    const uint32_t lr = pr & 31u;
    const uint32_t lc = pc & 31u;
    const uint32_t bh_rem = grid_h - (bh << 5);
    const uint32_t bw_rem = grid_w - (bw << 5);
    const uint32_t bh_h = bh_rem < 32u ? bh_rem : 32u;
    const uint32_t bw_w = bw_rem < 32u ? bw_rem : 32u;
    const uint32_t sparse_idx = (bh << 5) * grid_w + (bw << 5) * bh_h + lr * bw_w + lc;
    const uint32_t g_sparse = p_off + sparse_idx;

    if (threadIdx.x == 0u) {
        out_inv_perm[p_off + orig_idx] = g_sparse;
    }

    // 1. CHW normalized BF16 14x14 patch extraction + zero pad [588..patch_in_pad).
    const uint32_t target_w = grid_w * 14u;
    uint16_t* p_dst = out_patches + static_cast<uint64_t>(g_sparse) * patch_in_pad;
    constexpr float kNormScale = 2.0f / 255.0f;
    if (threadIdx.x < 196u) {
        const uint32_t dy = threadIdx.x / 14u;
        const uint32_t dx = threadIdx.x - dy * 14u;
        const uint64_t px = (static_cast<uint64_t>(pr * 14u + dy) * target_w + (pc * 14u + dx)) * 3u;
        p_dst[threadIdx.x] = f32_to_bf16(static_cast<float>(rgb[px]) * kNormScale - 1.0f);
        p_dst[196u + threadIdx.x] = f32_to_bf16(static_cast<float>(rgb[px + 1u]) * kNormScale - 1.0f);
        p_dst[392u + threadIdx.x] = f32_to_bf16(static_cast<float>(rgb[px + 2u]) * kNormScale - 1.0f);
    }
    for (uint32_t z = 588u + threadIdx.x; z < patch_in_pad; z += 256u) {
        p_dst[z] = 0u;
    }

    // 2. Bilinear 32x32 position embedding interpolation (rounded through BF16).
    const float gh = (static_cast<float>(pr) + 0.5f) * (32.0f / static_cast<float>(grid_h)) - 0.5f;
    const float gw = (static_cast<float>(pc) + 0.5f) * (32.0f / static_cast<float>(grid_w)) - 0.5f;
    const int hf_raw = static_cast<int>(floorf(gh));
    const int wf_raw = static_cast<int>(floorf(gw));
    const int hc_raw = hf_raw + 1;
    const int wc_raw = wf_raw + 1;
    const float fh = gh - static_cast<float>(hf_raw);
    const float fw = gw - static_cast<float>(wf_raw);
    const float wh0 = 1.0f - fh, wh1 = fh;
    const float ww0 = 1.0f - fw, ww1 = fw;
    const bool hf_ok = (hf_raw >= 0 && hf_raw < 32);
    const bool hc_ok = (hc_raw >= 0 && hc_raw < 32);
    const bool wf_ok = (wf_raw >= 0 && wf_raw < 32);
    const bool wc_ok = (wc_raw >= 0 && wc_raw < 32);
    const uint32_t hf = static_cast<uint32_t>(hf_raw < 0 ? 0 : (hf_raw > 31 ? 31 : hf_raw));
    const uint32_t hc = static_cast<uint32_t>(hc_raw < 0 ? 0 : (hc_raw > 31 ? 31 : hc_raw));
    const uint32_t wf = static_cast<uint32_t>(wf_raw < 0 ? 0 : (wf_raw > 31 ? 31 : wf_raw));
    const uint32_t wc = static_cast<uint32_t>(wc_raw < 0 ? 0 : (wc_raw > 31 ? 31 : wc_raw));
    const float w00 = (hf_ok && wf_ok) ? (wh0 * ww0) : 0.0f;
    const float w01 = (hf_ok && wc_ok) ? (wh0 * ww1) : 0.0f;
    const float w10 = (hc_ok && wf_ok) ? (wh1 * ww0) : 0.0f;
    const float w11 = (hc_ok && wc_ok) ? (wh1 * ww1) : 0.0f;

    const float* r00 = pos_table + static_cast<uint64_t>(hf * 32u + wf) * hidden;
    const float* r01 = pos_table + static_cast<uint64_t>(hf * 32u + wc) * hidden;
    const float* r10 = pos_table + static_cast<uint64_t>(hc * 32u + wf) * hidden;
    const float* r11 = pos_table + static_cast<uint64_t>(hc * 32u + wc) * hidden;
    float* pe_dst = out_pos_emb + static_cast<uint64_t>(g_sparse) * hidden;
    for (uint32_t d = threadIdx.x; d < hidden; d += 256u) {
        const float v = r00[d] * w00 + r01[d] * w01 + r10[d] * w10 + r11[d] * w11;
        pe_dst[d] = bf16_to_f32(f32_to_bf16(v));
    }

    // 3. 1-indexed 2D RoPE cos/sin.
    const uint32_t half_hd = head_dim >> 1;
    const uint32_t quarter = half_hd >> 1;
    if (threadIdx.x < quarter) {
        const uint32_t k = threadIdx.x;
        const float inv_freq = powf(10000.0f, -static_cast<float>(2u * k) / static_cast<float>(half_hd));
        float sn_w = 0.0f, cs_w = 1.0f, sn_h = 0.0f, cs_h = 1.0f;
        sincosf(static_cast<float>(pc + 1u) * inv_freq, &sn_w, &cs_w);
        sincosf(static_cast<float>(pr + 1u) * inv_freq, &sn_h, &cs_h);
        float* cs_dst = out_cos + static_cast<uint64_t>(g_sparse) * half_hd;
        float* sn_dst = out_sin + static_cast<uint64_t>(g_sparse) * half_hd;
        cs_dst[k] = cs_w;
        sn_dst[k] = sn_w;
        cs_dst[quarter + k] = cs_h;
        sn_dst[quarter + k] = sn_h;
    }
}

// Fast patch-only extractor for temporal t=1 frames (`pos_emb`, `cos/sin`, `inv_perm` already filled at t=0).
__global__ void __launch_bounds__(256) vis_extract_patches_only_kernel(
    const uint8_t* __restrict__ rgb, uint16_t* __restrict__ out_patches,
    uint32_t p_off, uint32_t grid_h, uint32_t grid_w, uint32_t patch_in_pad
) {
    const uint32_t orig_idx = blockIdx.x;
    const uint32_t pr = orig_idx / grid_w;
    const uint32_t pc = orig_idx - pr * grid_w;

    const uint32_t bh = pr >> 5;
    const uint32_t bw = pc >> 5;
    const uint32_t lr = pr & 31u;
    const uint32_t lc = pc & 31u;
    const uint32_t bh_rem = grid_h - (bh << 5);
    const uint32_t bw_rem = grid_w - (bw << 5);
    const uint32_t bh_h = bh_rem < 32u ? bh_rem : 32u;
    const uint32_t bw_w = bw_rem < 32u ? bw_rem : 32u;
    const uint32_t sparse_idx = (bh << 5) * grid_w + (bw << 5) * bh_h + lr * bw_w + lc;
    const uint32_t g_sparse = p_off + sparse_idx;

    const uint32_t target_w = grid_w * 14u;
    uint16_t* p_dst = out_patches + static_cast<uint64_t>(g_sparse) * patch_in_pad;
    constexpr float kNormScale = 2.0f / 255.0f;
    if (threadIdx.x < 196u) {
        const uint32_t dy = threadIdx.x / 14u;
        const uint32_t dx = threadIdx.x - dy * 14u;
        const uint64_t px = (static_cast<uint64_t>(pr * 14u + dy) * target_w + (pc * 14u + dx)) * 3u;
        p_dst[threadIdx.x] = f32_to_bf16(static_cast<float>(rgb[px]) * kNormScale - 1.0f);
        p_dst[196u + threadIdx.x] = f32_to_bf16(static_cast<float>(rgb[px + 1u]) * kNormScale - 1.0f);
        p_dst[392u + threadIdx.x] = f32_to_bf16(static_cast<float>(rgb[px + 2u]) * kNormScale - 1.0f);
    }
    for (uint32_t z = 588u + threadIdx.x; z < patch_in_pad; z += 256u) {
        p_dst[z] = 0u;
    }
}

// Weightless RMSNorm (perception_emb_norm) over llm_dim in F32.
__global__ void __launch_bounds__(256) vis_rms_norm_kernel(float* x, uint32_t D, float eps) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    float* xr = x + static_cast<uint64_t>(row) * D;
    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < D; c += 256u) {
        const float v = xr[c];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum256(ss, red) / static_cast<float>(D) + eps);
    for (uint32_t c = threadIdx.x; c < D; c += 256u) {
        xr[c] *= inv;
    }
}

struct VisMat {
    uint16_t* w = nullptr;
    int8_t* w_q8 = nullptr;
    uint16_t* w_s = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;

    bool ready() const {
        return w != nullptr || (w_q8 != nullptr && w_s != nullptr);
    }
};

struct VisLayer {
    VisMat qkv, out, ffn_up, ffn_dn;
    float* ln1_w = nullptr;
    float* ln1_b = nullptr;
    float* ln2_w = nullptr;
    float* ln2_b = nullptr;
    float* qkv_b = nullptr;
    float* out_b = nullptr;
    float* ffn_up_b = nullptr;
    float* ffn_dn_b = nullptr;
    bool is_full = false;
};

// Pinned host arena for `--vision-dynamic` (0 GiB idle GPU VRAM; 2-layer ping-pong H2D streaming).
struct VisHostArena {
    std::vector<std::pair<void*, bool>> ptrs;
    uint64_t bytes = 0;

    cudaError_t alloc_bytes(uint8_t** out, uint64_t nb) {
        if (nb == 0) {
            *out = nullptr;
            return cudaSuccess;
        }
        void* p = nullptr;
        bool pinned = false;
        if (cudaHostAlloc(&p, static_cast<size_t>(nb), cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
            pinned = true;
        } else {
            cudaGetLastError();
            if (posix_memalign(&p, 256u, static_cast<size_t>(nb)) != 0 || p == nullptr) {
                return cudaErrorMemoryAllocation;
            }
            pinned = false;
        }
        ptrs.push_back({p, pinned});
        bytes += nb;
        *out = static_cast<uint8_t*>(p);
        return cudaSuccess;
    }

    template <typename T>
    cudaError_t upload(T** out, const T* host, uint64_t count) {
        if (count == 0) {
            *out = nullptr;
            return cudaSuccess;
        }
        uint8_t* raw = nullptr;
        const uint64_t nb = count * sizeof(T);
        VIS_TRY(alloc_bytes(&raw, nb));
        memcpy(raw, host, static_cast<size_t>(nb));
        *out = reinterpret_cast<T*>(raw);
        return cudaSuccess;
    }

    void release() {
        for (const auto& entry : ptrs) {
            if (entry.first != nullptr) {
                if (entry.second) cudaFreeHost(entry.first);
                else free(entry.first);
            }
        }
        ptrs.clear();
        bytes = 0;
    }
};

struct VisMatOffset {
    uint64_t off_w = UINT64_MAX;
    uint64_t off_q8 = UINT64_MAX;
    uint64_t off_s = UINT64_MAX;
    uint32_t rows = 0;
    uint32_t cols = 0;

    VisMat bind(uint8_t* base) const {
        VisMat m = {};
        if (off_w != UINT64_MAX) m.w = reinterpret_cast<uint16_t*>(base + off_w);
        if (off_q8 != UINT64_MAX) m.w_q8 = reinterpret_cast<int8_t*>(base + off_q8);
        if (off_s != UINT64_MAX) m.w_s = reinterpret_cast<uint16_t*>(base + off_s);
        m.rows = rows;
        m.cols = cols;
        return m;
    }
};

struct VisDynLayerLayout {
    VisMatOffset qkv, out, ffn_up, ffn_dn;
    uint64_t off_ln1_w = 0, off_ln1_b = 0, off_ln2_w = 0, off_ln2_b = 0;
    uint64_t off_qkv_b = 0, off_out_b = 0, off_ffn_up_b = 0, off_ffn_dn_b = 0;
    uint64_t total_bytes = 0;

    VisLayer bind(uint8_t* base, bool is_full) const {
        VisLayer l = {};
        l.qkv = qkv.bind(base);
        l.out = out.bind(base);
        l.ffn_up = ffn_up.bind(base);
        l.ffn_dn = ffn_dn.bind(base);
        l.ln1_w = reinterpret_cast<float*>(base + off_ln1_w);
        l.ln1_b = reinterpret_cast<float*>(base + off_ln1_b);
        l.ln2_w = reinterpret_cast<float*>(base + off_ln2_w);
        l.ln2_b = reinterpret_cast<float*>(base + off_ln2_b);
        l.qkv_b = reinterpret_cast<float*>(base + off_qkv_b);
        l.out_b = reinterpret_cast<float*>(base + off_out_b);
        l.ffn_up_b = reinterpret_cast<float*>(base + off_ffn_up_b);
        l.ffn_dn_b = reinterpret_cast<float*>(base + off_ffn_dn_b);
        l.is_full = is_full;
        return l;
    }
};

struct VisDynStemLayout {
    VisMatOffset patch, patch_t0, patch_t1;
    uint64_t off_pre_ln_w = 0, off_pre_ln_b = 0;
    uint64_t off_pos_table = UINT64_MAX;
    uint64_t total_bytes = 0;
};

struct VisDynProjLayout {
    VisMatOffset mm0, mm1, mm2;
    uint64_t off_post_ln_w = 0, off_post_ln_b = 0;
    uint64_t total_bytes = 0;
};

struct VisCtx {
    GlmVisDesc d = {};
    VisArena arena;
    VisHostArena stage_host_arena;
    VisHostArena packed_host_arena;
    cudaStream_t stream = nullptr;
    cudaStream_t xfer_stream = nullptr;
    cudaEvent_t ev_xfer[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp[2] = {nullptr, nullptr};
    bool dynamic_mode = false;
    bool finalized = false;
    uint8_t* ext_scratch = nullptr;
    uint64_t ext_scratch_bytes = 0;

    VisMat patch, patch_t0, patch_t1, mm0, mm1, mm2;
    float* pre_ln_w = nullptr;
    float* pre_ln_b = nullptr;
    float* post_ln_w = nullptr;
    float* post_ln_b = nullptr;
    float* pos_table = nullptr;
    std::vector<VisLayer> layers;

    // Contiguous packed pinned-host blobs for `--vision-dynamic` single-DMA streaming.
    VisDynStemLayout dyn_stem_layout;
    VisDynLayerLayout dyn_layer_layout;
    VisDynProjLayout dyn_proj_layout;
    uint8_t* dyn_stem_host = nullptr;
    std::vector<uint8_t*> dyn_layer_host;
    uint8_t* dyn_proj_host = nullptr;

    // Scratch buffers for up to max_patches.
    uint16_t* d_patches = nullptr;
    float* d_pos_emb = nullptr;
    uint8_t* d_stage0_tail = nullptr;
    uint64_t stage0_tail_bytes = 0;
    float* d_cos = nullptr;
    float* d_sin = nullptr;
    uint32_t* d_inv_perm = nullptr;
    VisAttnTile* d_tiles_win = nullptr;
    VisAttnTile* d_tiles_full = nullptr;
    uint4* d_merge_desc = nullptr;
    uint32_t max_tiles = 0;

    float* d_x = nullptr;
    uint16_t* d_ln = nullptr;
    float* d_qkv = nullptr;
    uint16_t* d_q = nullptr;
    uint16_t* d_k = nullptr;
    uint16_t* d_v = nullptr;
    uint16_t* d_attn = nullptr;
    uint16_t* d_ffn = nullptr;
    float* d_post = nullptr;
    uint16_t* d_shuf = nullptr;
    uint16_t* d_mm0 = nullptr;
    uint16_t* d_mm1 = nullptr;
    float* d_mm2 = nullptr;
};

VisCtx* as_vis(uint64_t h) {
    return reinterpret_cast<VisCtx*>(h);
}

inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint64_t align256(uint64_t bytes) {
    return (bytes + 255ull) & ~255ull;
}

inline bool vis_force_bf16() {
    const char* e = getenv("LOOPY_GLIMMER_VIS_BF16");
    return e != nullptr && (e[0] == '1' || e[0] == 't' || e[0] == 'T');
}

inline bool vis_env_dynamic() {
    const char* e = getenv("LOOPY_GLIMMER_VISION_DYNAMIC");
    return e != nullptr && (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'o' || e[0] == 'O');
}

template <typename ArenaT>
cudaError_t upload_vis_mat_into(
    ArenaT& ar, VisMat& m, const uint16_t* src, uint32_t rows, uint32_t cols,
    uint32_t want_rows, uint32_t want_cols
) {
    if (src == nullptr || rows != want_rows || cols != want_cols || m.ready()
        || rows % 64u != 0u || cols % 32u != 0u) {
        return cudaErrorInvalidValue;
    }
    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    if (vis_force_bf16()) {
        VIS_TRY(ar.upload(&m.w, src, total));
    } else {
        const uint32_t n_blocks_per_row = cols >> 5;
        const uint64_t total_blocks = static_cast<uint64_t>(rows) * n_blocks_per_row;
        std::vector<int8_t> q_buf(total);
        std::vector<uint16_t> s_buf(total_blocks);
        for (uint64_t b = 0; b < total_blocks; ++b) {
            const uint16_t* blk = src + (b << 5);
            int8_t* q_out = q_buf.data() + (b << 5);
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = host_bf16_to_f32(blk[i]);
                vals[i] = v;
                const float av = fabsf(v);
                if (av > amax) amax = av;
            }
            const uint16_t sb = amax > 0.0f ? host_f32_to_bf16(amax / 127.0f) : 0u;
            s_buf[b] = sb;
            const float s_exact = host_bf16_to_f32(sb);
            const float inv_s = s_exact > 0.0f ? (1.0f / s_exact) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(lrintf(vals[i] * inv_s));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                q_out[i] = static_cast<int8_t>(q);
            }
        }
        VIS_TRY(ar.upload(&m.w_q8, q_buf.data(), total));
        VIS_TRY(ar.upload(&m.w_s, s_buf.data(), total_blocks));
    }
    m.rows = rows;
    m.cols = cols;
    return cudaSuccess;
}

cudaError_t upload_vis_mat(
    VisCtx* c, VisMat& m, const uint16_t* src, uint32_t rows, uint32_t cols,
    uint32_t want_rows, uint32_t want_cols
) {
    if (c->dynamic_mode) {
        return upload_vis_mat_into(c->stage_host_arena, m, src, rows, cols, want_rows, want_cols);
    }
    return upload_vis_mat_into(c->arena, m, src, rows, cols, want_rows, want_cols);
}

void pack_host_mat(const VisMat& src, uint8_t* dst_base, uint64_t& cursor, VisMatOffset* out_off) {
    VisMatOffset mo = {};
    mo.rows = src.rows;
    mo.cols = src.cols;
    const uint64_t total = static_cast<uint64_t>(src.rows) * src.cols;
    if (src.w != nullptr) {
        mo.off_w = cursor;
        const uint64_t nb = total * sizeof(uint16_t);
        if (dst_base != nullptr) memcpy(dst_base + cursor, src.w, static_cast<size_t>(nb));
        cursor += align256(nb);
    } else if (src.w_q8 != nullptr && src.w_s != nullptr) {
        mo.off_q8 = cursor;
        const uint64_t nb_q = total * sizeof(int8_t);
        if (dst_base != nullptr) memcpy(dst_base + cursor, src.w_q8, static_cast<size_t>(nb_q));
        cursor += align256(nb_q);
        mo.off_s = cursor;
        const uint64_t nb_s = static_cast<uint64_t>(src.rows) * (src.cols >> 5) * sizeof(uint16_t);
        if (dst_base != nullptr) memcpy(dst_base + cursor, src.w_s, static_cast<size_t>(nb_s));
        cursor += align256(nb_s);
    }
    if (out_off != nullptr) *out_off = mo;
}

void pack_host_f32(const float* src, uint64_t count, uint8_t* dst_base, uint64_t& cursor, uint64_t* out_off) {
    if (out_off != nullptr) *out_off = cursor;
    const uint64_t nb = count * sizeof(float);
    if (dst_base != nullptr && src != nullptr) {
        memcpy(dst_base + cursor, src, static_cast<size_t>(nb));
    }
    cursor += align256(nb);
}

// Temporary per-call GPU activation + 2-layer ping-pong workspace for `--vision-dynamic`
// (borrows `c->ext_scratch` from the target LLM's `work_slab` when large enough, else `cudaMalloc`/`cudaFree`).
struct VisDynWorkspace {
    VisCtx* ctx = nullptr;
    uint8_t* owned_gpu = nullptr;
    uint8_t* weight_base = nullptr;
    uint8_t* ping_pong[2] = {nullptr, nullptr};
    VisMat patch = {}, patch_t0 = {}, patch_t1 = {};
    VisMat mm0 = {}, mm1 = {}, mm2 = {};
    float* pre_ln_w = nullptr;
    float* pre_ln_b = nullptr;
    float* post_ln_w = nullptr;
    float* post_ln_b = nullptr;
    float* pos_table = nullptr;

    // Saved resident pointers (restored on destruction)
    uint32_t saved_max_tiles = 0;

    ~VisDynWorkspace() {
        if (ctx != nullptr && ctx->dynamic_mode) {
            ctx->d_patches = nullptr;
            ctx->d_pos_emb = nullptr;
            ctx->d_stage0_tail = nullptr;
            ctx->stage0_tail_bytes = 0;
            ctx->d_cos = nullptr;
            ctx->d_sin = nullptr;
            ctx->d_inv_perm = nullptr;
            ctx->d_tiles_win = nullptr;
            ctx->d_tiles_full = nullptr;
            ctx->d_merge_desc = nullptr;
            ctx->d_x = nullptr;
            ctx->d_ln = nullptr;
            ctx->d_qkv = nullptr;
            ctx->d_q = nullptr;
            ctx->d_k = nullptr;
            ctx->d_v = nullptr;
            ctx->d_attn = nullptr;
            ctx->d_ffn = nullptr;
            ctx->d_post = nullptr;
            ctx->d_shuf = nullptr;
            ctx->d_mm0 = nullptr;
            ctx->d_mm1 = nullptr;
            ctx->d_mm2 = nullptr;
            ctx->max_tiles = saved_max_tiles;
        }
        if (owned_gpu != nullptr) {
            cudaFree(owned_gpu);
            owned_gpu = nullptr;
        }
    }

    cudaError_t init(VisCtx* c, uint32_t n_patches) {
        ctx = c;
        if (!c->dynamic_mode) {
            patch = c->patch;
            patch_t0 = c->patch_t0;
            patch_t1 = c->patch_t1;
            mm0 = c->mm0;
            mm1 = c->mm1;
            mm2 = c->mm2;
            pre_ln_w = c->pre_ln_w;
            pre_ln_b = c->pre_ln_b;
            post_ln_w = c->post_ln_w;
            post_ln_b = c->post_ln_b;
            pos_table = c->pos_table;
            return cudaSuccess;
        }

        const GlmVisDesc& d = c->d;
        const uint64_t mp = n_patches;
        const uint32_t merge_sq = d.merge_size * d.merge_size;
        const uint64_t mm = (mp + merge_sq - 1u) / merge_sq;
        saved_max_tiles = c->max_tiles;
        const uint64_t mtiles = mp > 64ull ? mp : 64ull;

        const uint64_t b_cos = align256(mp * (d.head_dim / 2u) * sizeof(float));
        const uint64_t b_sin = align256(mp * (d.head_dim / 2u) * sizeof(float));
        const uint64_t b_perm = align256(mp * sizeof(uint32_t));
        const uint64_t b_twin = align256(mtiles * sizeof(VisAttnTile));
        const uint64_t b_tfull = align256(mtiles * sizeof(VisAttnTile));
        const uint64_t b_mdesc = align256(mm * sizeof(uint4));
        const uint64_t b_x = align256(mp * d.hidden * sizeof(float));
        const uint64_t b_ln = align256(mp * d.hidden * sizeof(uint16_t));
        const uint64_t persist_b = b_cos + b_sin + b_perm + b_twin + b_tfull + b_mdesc + b_x + b_ln;

        const uint64_t s0_patches = align256(mp * d.patch_in_pad * sizeof(uint16_t));
        const uint64_t s0_posemb = align256(mp * d.hidden * sizeof(float));
        const uint64_t stage0_b = s0_patches + s0_posemb;

        const uint64_t s1_qkv = align256(mp * 3u * d.hidden * sizeof(float));
        const uint64_t s1_q = align256(mp * d.hidden * sizeof(uint16_t));
        const uint64_t s1_k = align256(mp * d.hidden * sizeof(uint16_t));
        const uint64_t s1_v = align256(mp * d.hidden * sizeof(uint16_t));
        const uint64_t s1_attn = align256(mp * d.hidden * sizeof(uint16_t));
        const uint64_t stage1a_b = s1_qkv + s1_q + s1_k + s1_v + s1_attn;
        const uint64_t stage1b_b = align256(mp * d.ff * sizeof(uint16_t));

        const uint64_t s2_post = align256(mp * d.hidden * sizeof(float));
        const uint64_t s2_shuf = align256(mm * d.hidden * merge_sq * sizeof(uint16_t));
        const uint64_t s2_mm0 = align256(mm * d.proj_dim * sizeof(uint16_t));
        const uint64_t s2_mm1 = align256(mm * d.proj_dim * sizeof(uint16_t));
        const uint64_t s2_mm2 = align256(mm * d.llm_dim * sizeof(float));
        const uint64_t stage2_b = s2_post + s2_shuf + s2_mm0 + s2_mm1 + s2_mm2;

        uint64_t scratch_b = stage0_b;
        if (stage1a_b > scratch_b) scratch_b = stage1a_b;
        if (stage1b_b > scratch_b) scratch_b = stage1b_b;
        if (stage2_b > scratch_b) scratch_b = stage2_b;

        const uint64_t stem_plus_pingpong = c->dyn_stem_layout.total_bytes + 2ull * c->dyn_layer_layout.total_bytes;
        const uint64_t weight_region_b = stem_plus_pingpong > c->dyn_proj_layout.total_bytes
            ? stem_plus_pingpong
            : c->dyn_proj_layout.total_bytes;
        const uint64_t total_need = persist_b + scratch_b + weight_region_b;

        uint8_t* base = nullptr;
        if (c->ext_scratch != nullptr && c->ext_scratch_bytes >= total_need) {
            base = c->ext_scratch;
        } else {
            VIS_TRY(cudaMalloc(reinterpret_cast<void**>(&owned_gpu), static_cast<size_t>(total_need)));
            base = owned_gpu;
        }

        uint64_t cur = 0;
        c->d_cos = reinterpret_cast<float*>(base + cur); cur += b_cos;
        c->d_sin = reinterpret_cast<float*>(base + cur); cur += b_sin;
        c->d_inv_perm = reinterpret_cast<uint32_t*>(base + cur); cur += b_perm;
        c->d_tiles_win = reinterpret_cast<VisAttnTile*>(base + cur); cur += b_twin;
        c->d_tiles_full = reinterpret_cast<VisAttnTile*>(base + cur); cur += b_tfull;
        c->d_merge_desc = reinterpret_cast<uint4*>(base + cur); cur += b_mdesc;
        c->d_x = reinterpret_cast<float*>(base + cur); cur += b_x;
        c->d_ln = reinterpret_cast<uint16_t*>(base + cur); cur += b_ln;
        c->max_tiles = static_cast<uint32_t>(mtiles);

        uint8_t* slab = base + cur;
        cur += scratch_b;
        c->d_patches = reinterpret_cast<uint16_t*>(slab);
        c->d_pos_emb = reinterpret_cast<float*>(slab + s0_patches);
        c->d_stage0_tail = slab + stage0_b;
        c->stage0_tail_bytes = scratch_b > stage0_b ? (scratch_b - stage0_b) : 0ull;
        c->d_qkv = reinterpret_cast<float*>(slab);
        c->d_q = reinterpret_cast<uint16_t*>(slab + s1_qkv);
        c->d_k = reinterpret_cast<uint16_t*>(slab + s1_qkv + s1_q);
        c->d_v = reinterpret_cast<uint16_t*>(slab + s1_qkv + s1_q + s1_k);
        c->d_attn = reinterpret_cast<uint16_t*>(slab + s1_qkv + s1_q + s1_k + s1_v);
        c->d_ffn = reinterpret_cast<uint16_t*>(slab);
        c->d_post = reinterpret_cast<float*>(slab);
        c->d_shuf = reinterpret_cast<uint16_t*>(slab + s2_post);
        c->d_mm0 = reinterpret_cast<uint16_t*>(slab + s2_post + s2_shuf);
        c->d_mm1 = reinterpret_cast<uint16_t*>(slab + s2_post + s2_shuf + s2_mm0);
        c->d_mm2 = reinterpret_cast<float*>(slab + s2_post + s2_shuf + s2_mm0 + s2_mm1);

        weight_base = base + cur;
        ping_pong[0] = weight_base + c->dyn_stem_layout.total_bytes;
        ping_pong[1] = ping_pong[0] + c->dyn_layer_layout.total_bytes;

        // Stream stem weights onto `c->stream` and preload Layer 0 onto `c->xfer_stream` concurrently!
        VIS_TRY(cudaMemcpyAsync(
            weight_base, c->dyn_stem_host, static_cast<size_t>(c->dyn_stem_layout.total_bytes),
            cudaMemcpyHostToDevice, c->stream));
        patch = c->dyn_stem_layout.patch.bind(weight_base);
        patch_t0 = c->dyn_stem_layout.patch_t0.bind(weight_base);
        patch_t1 = c->dyn_stem_layout.patch_t1.bind(weight_base);
        pre_ln_w = reinterpret_cast<float*>(weight_base + c->dyn_stem_layout.off_pre_ln_w);
        pre_ln_b = reinterpret_cast<float*>(weight_base + c->dyn_stem_layout.off_pre_ln_b);
        if (c->dyn_stem_layout.off_pos_table != UINT64_MAX) {
            pos_table = reinterpret_cast<float*>(weight_base + c->dyn_stem_layout.off_pos_table);
        }

        if (d.n_layers > 0u) {
            VIS_TRY(cudaMemcpyAsync(
                ping_pong[0], c->dyn_layer_host[0], static_cast<size_t>(c->dyn_layer_layout.total_bytes),
                cudaMemcpyHostToDevice, c->xfer_stream));
            VIS_TRY(cudaEventRecord(c->ev_xfer[0], c->xfer_stream));
        }
        return cudaSuccess;
    }

    cudaError_t prepare_layer(uint32_t il, VisLayer& out_layer) {
        if (!ctx->dynamic_mode) {
            out_layer = ctx->layers[il];
            return cudaSuccess;
        }
        const uint32_t slot = il & 1u;
        if (il + 1u < ctx->d.n_layers) {
            const uint32_t next_slot = (il + 1u) & 1u;
            if (il + 1u >= 2u) {
                VIS_TRY(cudaStreamWaitEvent(ctx->xfer_stream, ctx->ev_comp[next_slot], 0));
            }
            VIS_TRY(cudaMemcpyAsync(
                ping_pong[next_slot],
                ctx->dyn_layer_host[il + 1u],
                static_cast<size_t>(ctx->dyn_layer_layout.total_bytes),
                cudaMemcpyHostToDevice,
                ctx->xfer_stream));
            VIS_TRY(cudaEventRecord(ctx->ev_xfer[next_slot], ctx->xfer_stream));
        }
        VIS_TRY(cudaStreamWaitEvent(ctx->stream, ctx->ev_xfer[slot], 0));
        out_layer = ctx->dyn_layer_layout.bind(ping_pong[slot], ctx->layers[il].is_full);
        return cudaSuccess;
    }

    cudaError_t finish_layer(uint32_t il) {
        if (!ctx->dynamic_mode) {
            return cudaSuccess;
        }
        return cudaEventRecord(ctx->ev_comp[il & 1u], ctx->stream);
    }

    cudaError_t load_projector() {
        if (!ctx->dynamic_mode) {
            return cudaSuccess;
        }
        VIS_TRY(cudaMemcpyAsync(
            weight_base, ctx->dyn_proj_host, static_cast<size_t>(ctx->dyn_proj_layout.total_bytes),
            cudaMemcpyHostToDevice, ctx->stream));
        mm0 = ctx->dyn_proj_layout.mm0.bind(weight_base);
        mm1 = ctx->dyn_proj_layout.mm1.bind(weight_base);
        mm2 = ctx->dyn_proj_layout.mm2.bind(weight_base);
        post_ln_w = reinterpret_cast<float*>(weight_base + ctx->dyn_proj_layout.off_post_ln_w);
        post_ln_b = reinterpret_cast<float*>(weight_base + ctx->dyn_proj_layout.off_post_ln_b);
        return cudaSuccess;
    }
};

void launch_vis_gemm(
    cudaStream_t stream, const VisMat& W, const uint16_t* A, uint32_t M,
    const float* bias, const float* res, uint32_t epilogue,
    float* out_f32, uint16_t* out_bf16
) {
    VisGemmArgs a = {};
    a.A = A;
    a.B = W.w;
    a.B_q8 = W.w_q8;
    a.B_s = W.w_s;
    a.bias = bias;
    a.res = res;
    a.out_f32 = out_f32;
    a.out_bf16 = out_bf16;
    a.M = M;
    a.N = W.rows;
    a.K = W.cols;
    a.epilogue = epilogue;
    const dim3 grid((W.rows + 63u) / 64u, (M + 63u) / 64u);
    vis_gemm_bf16_kernel<<<grid, dim3(256), 0, stream>>>(a);
}

}  // namespace

extern "C" {

int32_t loopy_glm_vis_create(const GlmVisDesc* desc, const uint8_t* layer_is_full, uint64_t* out_handle) {
    if (desc == nullptr || layer_is_full == nullptr || out_handle == nullptr) {
        return cudaErrorInvalidValue;
    }
    const GlmVisDesc& d = *desc;
    if (d.n_layers == 0 || d.hidden == 0 || d.n_heads == 0 || d.hidden != d.n_heads * d.head_dim
        || d.head_dim == 0 || d.head_dim > 128u || d.head_dim % 32u != 0u
        || d.hidden % 64u != 0u || d.ff % 64u != 0u || d.patch_in_pad % 32u != 0u
        || d.proj_dim % 64u != 0u || d.llm_dim % 64u != 0u || d.merge_size == 0
        || d.max_patches == 0 || d.max_patches % (d.merge_size * d.merge_size) != 0u) {
        return cudaErrorInvalidValue;
    }
    VisCtx* c = new (std::nothrow) VisCtx();
    if (c == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    c->d = d;
    c->dynamic_mode = (d.flags & GLM_VIS_FLAG_DYNAMIC) != 0u || vis_env_dynamic();
    c->layers.resize(d.n_layers);
    for (uint32_t i = 0; i < d.n_layers; ++i) {
        c->layers[i].is_full = layer_is_full[i] != 0;
    }
    const cudaError_t e = cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        delete c;
        return e;
    }
    if (c->dynamic_mode) {
        if (cudaStreamCreateWithFlags(&c->xfer_stream, cudaStreamNonBlocking) != cudaSuccess
            || cudaEventCreateWithFlags(&c->ev_xfer[0], cudaEventDisableTiming) != cudaSuccess
            || cudaEventCreateWithFlags(&c->ev_xfer[1], cudaEventDisableTiming) != cudaSuccess
            || cudaEventCreateWithFlags(&c->ev_comp[0], cudaEventDisableTiming) != cudaSuccess
            || cudaEventCreateWithFlags(&c->ev_comp[1], cudaEventDisableTiming) != cudaSuccess) {
            loopy_glm_vis_destroy(reinterpret_cast<uint64_t>(c));
            return cudaErrorInitializationError;
        }
    }
    *out_handle = reinterpret_cast<uint64_t>(c);
    return cudaSuccess;
}

void loopy_glm_vis_destroy(uint64_t handle) {
    VisCtx* c = as_vis(handle);
    if (c == nullptr) {
        return;
    }
    if (c->stream != nullptr) {
        cudaStreamSynchronize(c->stream);
    }
    if (c->xfer_stream != nullptr) {
        cudaStreamSynchronize(c->xfer_stream);
    }
    for (int i = 0; i < 2; ++i) {
        if (c->ev_xfer[i] != nullptr) cudaEventDestroy(c->ev_xfer[i]);
        if (c->ev_comp[i] != nullptr) cudaEventDestroy(c->ev_comp[i]);
    }
    if (c->xfer_stream != nullptr) {
        cudaStreamDestroy(c->xfer_stream);
    }
    if (c->stream != nullptr) {
        cudaStreamDestroy(c->stream);
    }
    c->stage_host_arena.release();
    c->packed_host_arena.release();
    c->arena.release();
    delete c;
}

int32_t loopy_glm_vis_set_bf16_mat(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint16_t* row_major_bf16,
    uint32_t rows, uint32_t cols
) {
    VisCtx* c = as_vis(handle);
    if (c == nullptr || c->finalized) {
        return cudaErrorInvalidValue;
    }
    const GlmVisDesc& d = c->d;
    const uint32_t merge_sq = d.merge_size * d.merge_size;
    switch (slot) {
        case GLM_VIS_MAT_PATCH:
            return upload_vis_mat(c, c->patch, row_major_bf16, rows, cols, d.hidden, d.patch_in_pad);
        case GLM_VIS_MAT_PATCH_T0:
            return upload_vis_mat(c, c->patch_t0, row_major_bf16, rows, cols, d.hidden, d.patch_in_pad);
        case GLM_VIS_MAT_PATCH_T1:
            return upload_vis_mat(c, c->patch_t1, row_major_bf16, rows, cols, d.hidden, d.patch_in_pad);
        case GLM_VIS_MAT_QKV:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            return upload_vis_mat(c, c->layers[layer].qkv, row_major_bf16, rows, cols, 3u * d.hidden, d.hidden);
        case GLM_VIS_MAT_OUT:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            return upload_vis_mat(c, c->layers[layer].out, row_major_bf16, rows, cols, d.hidden, d.hidden);
        case GLM_VIS_MAT_FFN_UP:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            return upload_vis_mat(c, c->layers[layer].ffn_up, row_major_bf16, rows, cols, d.ff, d.hidden);
        case GLM_VIS_MAT_FFN_DN:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            return upload_vis_mat(c, c->layers[layer].ffn_dn, row_major_bf16, rows, cols, d.hidden, d.ff);
        case GLM_VIS_MAT_MM0:
            return upload_vis_mat(c, c->mm0, row_major_bf16, rows, cols, d.proj_dim, d.hidden * merge_sq);
        case GLM_VIS_MAT_MM1:
            return upload_vis_mat(c, c->mm1, row_major_bf16, rows, cols, d.proj_dim, d.proj_dim);
        case GLM_VIS_MAT_MM2:
            return upload_vis_mat(c, c->mm2, row_major_bf16, rows, cols, d.llm_dim, d.proj_dim);
        default:
            return cudaErrorInvalidValue;
    }
}

int32_t loopy_glm_vis_set_f32_vec(
    uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint32_t n
) {
    VisCtx* c = as_vis(handle);
    if (c == nullptr || c->finalized || values == nullptr) {
        return cudaErrorInvalidValue;
    }
    const GlmVisDesc& d = c->d;
    float** dst = nullptr;
    uint32_t want = d.hidden;
    switch (slot) {
        case GLM_VIS_F32_PRE_LN_W: dst = &c->pre_ln_w; break;
        case GLM_VIS_F32_PRE_LN_B: dst = &c->pre_ln_b; break;
        case GLM_VIS_F32_POST_LN_W: dst = &c->post_ln_w; break;
        case GLM_VIS_F32_POST_LN_B: dst = &c->post_ln_b; break;
        case GLM_VIS_F32_LN1_W:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            dst = &c->layers[layer].ln1_w;
            break;
        case GLM_VIS_F32_LN1_B:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            dst = &c->layers[layer].ln1_b;
            break;
        case GLM_VIS_F32_LN2_W:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            dst = &c->layers[layer].ln2_w;
            break;
        case GLM_VIS_F32_LN2_B:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            dst = &c->layers[layer].ln2_b;
            break;
        case GLM_VIS_F32_QKV_B:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            dst = &c->layers[layer].qkv_b;
            want = 3u * d.hidden;
            break;
        case GLM_VIS_F32_OUT_B:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            dst = &c->layers[layer].out_b;
            break;
        case GLM_VIS_F32_FFN_UP_B:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            dst = &c->layers[layer].ffn_up_b;
            want = d.ff;
            break;
        case GLM_VIS_F32_FFN_DN_B:
            if (layer >= d.n_layers) return cudaErrorInvalidValue;
            dst = &c->layers[layer].ffn_dn_b;
            break;
        case GLM_VIS_F32_POS_TABLE:
            dst = &c->pos_table;
            want = 32u * 32u * d.hidden;
            break;
        default:
            return cudaErrorInvalidValue;
    }
    if (n != want || *dst != nullptr) {
        return cudaErrorInvalidValue;
    }
    if (c->dynamic_mode) {
        return c->stage_host_arena.upload(dst, values, n);
    }
    return c->arena.upload(dst, values, n);
}

int32_t loopy_glm_vis_finalize(uint64_t handle) {
    VisCtx* c = as_vis(handle);
    if (c == nullptr || c->finalized) {
        return cudaErrorInvalidValue;
    }
    const GlmVisDesc& d = c->d;
    if (!c->patch.ready() || !c->mm0.ready() || !c->mm1.ready() || !c->mm2.ready()
        || c->pre_ln_w == nullptr || c->pre_ln_b == nullptr
        || c->post_ln_w == nullptr || c->post_ln_b == nullptr) {
        return cudaErrorInvalidValue;
    }
    for (const VisLayer& l : c->layers) {
        if (!l.qkv.ready() || !l.out.ready() || !l.ffn_up.ready() || !l.ffn_dn.ready()
            || l.ln1_w == nullptr || l.ln1_b == nullptr || l.ln2_w == nullptr || l.ln2_b == nullptr
            || l.qkv_b == nullptr || l.out_b == nullptr || l.ffn_up_b == nullptr || l.ffn_dn_b == nullptr) {
            return cudaErrorInvalidValue;
        }
    }

    if (c->dynamic_mode) {
        // Pack stem, each of the 50 ViT blocks, and the projector MLP into contiguous 256B-aligned
        // pinned host slabs so each layer streams H2D in a single async DMA transaction at 0 GiB idle VRAM!
        {
            uint64_t cur = 0;
            pack_host_mat(c->patch, nullptr, cur, &c->dyn_stem_layout.patch);
            if (c->patch_t0.ready()) pack_host_mat(c->patch_t0, nullptr, cur, &c->dyn_stem_layout.patch_t0);
            if (c->patch_t1.ready()) pack_host_mat(c->patch_t1, nullptr, cur, &c->dyn_stem_layout.patch_t1);
            pack_host_f32(c->pre_ln_w, d.hidden, nullptr, cur, &c->dyn_stem_layout.off_pre_ln_w);
            pack_host_f32(c->pre_ln_b, d.hidden, nullptr, cur, &c->dyn_stem_layout.off_pre_ln_b);
            if (c->pos_table != nullptr) {
                pack_host_f32(c->pos_table, 32ull * 32ull * d.hidden, nullptr, cur, &c->dyn_stem_layout.off_pos_table);
            }
            c->dyn_stem_layout.total_bytes = cur;
            VIS_TRY(c->packed_host_arena.alloc_bytes(&c->dyn_stem_host, cur));
            cur = 0;
            pack_host_mat(c->patch, c->dyn_stem_host, cur, nullptr);
            if (c->patch_t0.ready()) pack_host_mat(c->patch_t0, c->dyn_stem_host, cur, nullptr);
            if (c->patch_t1.ready()) pack_host_mat(c->patch_t1, c->dyn_stem_host, cur, nullptr);
            pack_host_f32(c->pre_ln_w, d.hidden, c->dyn_stem_host, cur, nullptr);
            pack_host_f32(c->pre_ln_b, d.hidden, c->dyn_stem_host, cur, nullptr);
            if (c->pos_table != nullptr) {
                pack_host_f32(c->pos_table, 32ull * 32ull * d.hidden, c->dyn_stem_host, cur, nullptr);
            }
        }

        c->dyn_layer_host.resize(d.n_layers, nullptr);
        for (uint32_t il = 0; il < d.n_layers; ++il) {
            const VisLayer& l = c->layers[il];
            uint64_t cur = 0;
            VisDynLayerLayout& ly = c->dyn_layer_layout;
            pack_host_mat(l.qkv, nullptr, cur, il == 0u ? &ly.qkv : nullptr);
            pack_host_mat(l.out, nullptr, cur, il == 0u ? &ly.out : nullptr);
            pack_host_mat(l.ffn_up, nullptr, cur, il == 0u ? &ly.ffn_up : nullptr);
            pack_host_mat(l.ffn_dn, nullptr, cur, il == 0u ? &ly.ffn_dn : nullptr);
            pack_host_f32(l.ln1_w, d.hidden, nullptr, cur, il == 0u ? &ly.off_ln1_w : nullptr);
            pack_host_f32(l.ln1_b, d.hidden, nullptr, cur, il == 0u ? &ly.off_ln1_b : nullptr);
            pack_host_f32(l.ln2_w, d.hidden, nullptr, cur, il == 0u ? &ly.off_ln2_w : nullptr);
            pack_host_f32(l.ln2_b, d.hidden, nullptr, cur, il == 0u ? &ly.off_ln2_b : nullptr);
            pack_host_f32(l.qkv_b, 3u * d.hidden, nullptr, cur, il == 0u ? &ly.off_qkv_b : nullptr);
            pack_host_f32(l.out_b, d.hidden, nullptr, cur, il == 0u ? &ly.off_out_b : nullptr);
            pack_host_f32(l.ffn_up_b, d.ff, nullptr, cur, il == 0u ? &ly.off_ffn_up_b : nullptr);
            pack_host_f32(l.ffn_dn_b, d.hidden, nullptr, cur, il == 0u ? &ly.off_ffn_dn_b : nullptr);
            if (il == 0u) {
                ly.total_bytes = cur;
            }
            VIS_TRY(c->packed_host_arena.alloc_bytes(&c->dyn_layer_host[il], cur));
            cur = 0;
            uint8_t* dst = c->dyn_layer_host[il];
            pack_host_mat(l.qkv, dst, cur, nullptr);
            pack_host_mat(l.out, dst, cur, nullptr);
            pack_host_mat(l.ffn_up, dst, cur, nullptr);
            pack_host_mat(l.ffn_dn, dst, cur, nullptr);
            pack_host_f32(l.ln1_w, d.hidden, dst, cur, nullptr);
            pack_host_f32(l.ln1_b, d.hidden, dst, cur, nullptr);
            pack_host_f32(l.ln2_w, d.hidden, dst, cur, nullptr);
            pack_host_f32(l.ln2_b, d.hidden, dst, cur, nullptr);
            pack_host_f32(l.qkv_b, 3u * d.hidden, dst, cur, nullptr);
            pack_host_f32(l.out_b, d.hidden, dst, cur, nullptr);
            pack_host_f32(l.ffn_up_b, d.ff, dst, cur, nullptr);
            pack_host_f32(l.ffn_dn_b, d.hidden, dst, cur, nullptr);
        }

        {
            uint64_t cur = 0;
            pack_host_mat(c->mm0, nullptr, cur, &c->dyn_proj_layout.mm0);
            pack_host_mat(c->mm1, nullptr, cur, &c->dyn_proj_layout.mm1);
            pack_host_mat(c->mm2, nullptr, cur, &c->dyn_proj_layout.mm2);
            pack_host_f32(c->post_ln_w, d.hidden, nullptr, cur, &c->dyn_proj_layout.off_post_ln_w);
            pack_host_f32(c->post_ln_b, d.hidden, nullptr, cur, &c->dyn_proj_layout.off_post_ln_b);
            c->dyn_proj_layout.total_bytes = cur;
            VIS_TRY(c->packed_host_arena.alloc_bytes(&c->dyn_proj_host, cur));
            cur = 0;
            pack_host_mat(c->mm0, c->dyn_proj_host, cur, nullptr);
            pack_host_mat(c->mm1, c->dyn_proj_host, cur, nullptr);
            pack_host_mat(c->mm2, c->dyn_proj_host, cur, nullptr);
            pack_host_f32(c->post_ln_w, d.hidden, c->dyn_proj_host, cur, nullptr);
            pack_host_f32(c->post_ln_b, d.hidden, c->dyn_proj_host, cur, nullptr);
        }

        const bool had_pos_table = (c->pos_table != nullptr);
        const bool had_temporal = (c->patch_t0.ready() && c->patch_t1.ready());
        c->stage_host_arena.release();
        // Keep non-null markers for validation checks while freeing staging copies.
        c->pos_table = had_pos_table ? reinterpret_cast<float*>(c->dyn_stem_host + c->dyn_stem_layout.off_pos_table) : nullptr;
        if (!had_temporal) {
            c->patch_t0 = {};
            c->patch_t1 = {};
        }
        c->max_tiles = d.max_patches;
        c->finalized = true;
        return cudaSuccess;
    }

    const uint64_t mp = d.max_patches;
    const uint32_t merge_sq = d.merge_size * d.merge_size;
    const uint64_t mm = mp / merge_sq;
    c->max_tiles = d.max_patches;  // conservative upper bound even if every window had 1 patch
    VisArena& ar = c->arena;

    // Persistent buffers live across the full 50-layer ViT pass.
    VIS_TRY(ar.alloc(&c->d_cos, mp * (d.head_dim / 2u)));
    VIS_TRY(ar.alloc(&c->d_sin, mp * (d.head_dim / 2u)));
    VIS_TRY(ar.alloc(&c->d_inv_perm, mp));
    VIS_TRY(ar.alloc(&c->d_tiles_win, c->max_tiles));
    VIS_TRY(ar.alloc(&c->d_tiles_full, c->max_tiles));
    VIS_TRY(ar.alloc(&c->d_merge_desc, mm));
    VIS_TRY(ar.alloc(&c->d_x, mp * d.hidden));
    VIS_TRY(ar.alloc(&c->d_ln, mp * d.hidden));

    // Unified 4-stage non-overlapping scratch slab (PatchEmbed | Attn | FFN | Projector).
    const uint64_t s0_patches = align256(mp * d.patch_in_pad * sizeof(uint16_t));
    const uint64_t s0_posemb = align256(mp * d.hidden * sizeof(float));
    const uint64_t stage0_b = s0_patches + s0_posemb;

    const uint64_t s1_qkv = align256(mp * 3u * d.hidden * sizeof(float));
    const uint64_t s1_q = align256(mp * d.hidden * sizeof(uint16_t));
    const uint64_t s1_k = align256(mp * d.hidden * sizeof(uint16_t));
    const uint64_t s1_v = align256(mp * d.hidden * sizeof(uint16_t));
    const uint64_t s1_attn = align256(mp * d.hidden * sizeof(uint16_t));
    const uint64_t stage1a_b = s1_qkv + s1_q + s1_k + s1_v + s1_attn;

    const uint64_t stage1b_b = align256(mp * d.ff * sizeof(uint16_t));

    const uint64_t s2_post = align256(mp * d.hidden * sizeof(float));
    const uint64_t s2_shuf = align256(mm * d.hidden * merge_sq * sizeof(uint16_t));
    const uint64_t s2_mm0 = align256(mm * d.proj_dim * sizeof(uint16_t));
    const uint64_t s2_mm1 = align256(mm * d.proj_dim * sizeof(uint16_t));
    const uint64_t s2_mm2 = align256(mm * d.llm_dim * sizeof(float));
    const uint64_t stage2_b = s2_post + s2_shuf + s2_mm0 + s2_mm1 + s2_mm2;

    uint64_t scratch_b = stage0_b;
    if (stage1a_b > scratch_b) scratch_b = stage1a_b;
    if (stage1b_b > scratch_b) scratch_b = stage1b_b;
    if (stage2_b > scratch_b) scratch_b = stage2_b;

    uint8_t* slab = nullptr;
    VIS_TRY(ar.alloc(&slab, scratch_b));

    // Stage 0 pointers (Patch Embed -> d_x), plus unused Stage 1/2 tail for 0-extra-VRAM RGB Lanczos3 prep.
    c->d_patches = reinterpret_cast<uint16_t*>(slab);
    c->d_pos_emb = reinterpret_cast<float*>(slab + s0_patches);
    c->d_stage0_tail = slab + stage0_b;
    c->stage0_tail_bytes = scratch_b > stage0_b ? (scratch_b - stage0_b) : 0ull;

    // Stage 1A pointers (Attention sub-block)
    c->d_qkv = reinterpret_cast<float*>(slab);
    c->d_q = reinterpret_cast<uint16_t*>(slab + s1_qkv);
    c->d_k = reinterpret_cast<uint16_t*>(slab + s1_qkv + s1_q);
    c->d_v = reinterpret_cast<uint16_t*>(slab + s1_qkv + s1_q + s1_k);
    c->d_attn = reinterpret_cast<uint16_t*>(slab + s1_qkv + s1_q + s1_k + s1_v);

    // Stage 1B pointer (FFN sub-block)
    c->d_ffn = reinterpret_cast<uint16_t*>(slab);

    // Stage 2 pointers (Post-LN -> PixelShuffle -> mm0 -> mm1 -> mm2)
    c->d_post = reinterpret_cast<float*>(slab);
    c->d_shuf = reinterpret_cast<uint16_t*>(slab + s2_post);
    c->d_mm0 = reinterpret_cast<uint16_t*>(slab + s2_post + s2_shuf);
    c->d_mm1 = reinterpret_cast<uint16_t*>(slab + s2_post + s2_shuf + s2_mm0);
    c->d_mm2 = reinterpret_cast<float*>(slab + s2_post + s2_shuf + s2_mm0 + s2_mm1);

    c->finalized = true;
    return cudaSuccess;
}

int32_t loopy_glm_vis_encode(
    uint64_t handle, uint32_t n_patches, uint32_t grid_h, uint32_t grid_w,
    uint32_t n_windows, const uint32_t* win_offsets, const uint32_t* inv_perm,
    const uint16_t* patches_bf16, const float* pos_emb_f32,
    const float* rope_cos, const float* rope_sin, float* out_embeds_f32
) {
    VisCtx* c = as_vis(handle);
    if (c == nullptr || !c->finalized || win_offsets == nullptr || inv_perm == nullptr
        || patches_bf16 == nullptr || pos_emb_f32 == nullptr
        || rope_cos == nullptr || rope_sin == nullptr || out_embeds_f32 == nullptr) {
        return cudaErrorInvalidValue;
    }
    const GlmVisDesc& d = c->d;
    if (n_patches == 0 || n_patches > d.max_patches || n_windows == 0
        || grid_h % d.merge_size != 0u || grid_w % d.merge_size != 0u
        || static_cast<uint64_t>(grid_h) * grid_w != n_patches
        || win_offsets[0] != 0u || win_offsets[n_windows] != n_patches) {
        return cudaErrorInvalidValue;
    }

    // Build window and full attention CTA tile lists.
    const uint32_t q_step = (d.head_dim == 96u) ? 64u : 8u;
    std::vector<VisAttnTile> win_tiles;
    win_tiles.reserve((n_patches + q_step - 1u) / q_step + n_windows);
    for (uint32_t w = 0; w < n_windows; ++w) {
        const uint32_t w0 = win_offsets[w];
        const uint32_t w1 = win_offsets[w + 1u];
        if (w1 < w0 || w1 > n_patches) {
            return cudaErrorInvalidValue;
        }
        for (uint32_t q0 = w0; q0 < w1; q0 += q_step) {
            win_tiles.push_back(VisAttnTile{w0, w1, q0});
        }
    }
    if (win_tiles.empty() || win_tiles.size() > c->max_tiles) {
        return cudaErrorInvalidValue;
    }

    std::vector<VisAttnTile> full_tiles;
    full_tiles.reserve((n_patches + q_step - 1u) / q_step);
    for (uint32_t q0 = 0; q0 < n_patches; q0 += q_step) {
        full_tiles.push_back(VisAttnTile{0u, n_patches, q0});
    }

    VisDynWorkspace ws;
    VIS_TRY(ws.init(c, n_patches));
    if (win_tiles.size() > c->max_tiles) {
        return cudaErrorInvalidValue;
    }

    const cudaStream_t s = c->stream;
    const uint32_t half_hd = d.head_dim / 2u;
    VIS_TRY(cudaMemcpyAsync(
        c->d_patches, patches_bf16,
        static_cast<size_t>(n_patches) * d.patch_in_pad * sizeof(uint16_t),
        cudaMemcpyHostToDevice, s));
    VIS_TRY(cudaMemcpyAsync(
        c->d_pos_emb, pos_emb_f32,
        static_cast<size_t>(n_patches) * d.hidden * sizeof(float),
        cudaMemcpyHostToDevice, s));
    VIS_TRY(cudaMemcpyAsync(
        c->d_cos, rope_cos,
        static_cast<size_t>(n_patches) * half_hd * sizeof(float),
        cudaMemcpyHostToDevice, s));
    VIS_TRY(cudaMemcpyAsync(
        c->d_sin, rope_sin,
        static_cast<size_t>(n_patches) * half_hd * sizeof(float),
        cudaMemcpyHostToDevice, s));
    VIS_TRY(cudaMemcpyAsync(
        c->d_inv_perm, inv_perm,
        static_cast<size_t>(n_patches) * sizeof(uint32_t),
        cudaMemcpyHostToDevice, s));
    VIS_TRY(cudaMemcpyAsync(
        c->d_tiles_win, win_tiles.data(),
        win_tiles.size() * sizeof(VisAttnTile),
        cudaMemcpyHostToDevice, s));
    VIS_TRY(cudaMemcpyAsync(
        c->d_tiles_full, full_tiles.data(),
        full_tiles.size() * sizeof(VisAttnTile),
        cudaMemcpyHostToDevice, s));

    // 1. Patch linear projection + position embedding -> pre_ln -> d_x (in sparse order).
    launch_vis_gemm(s, ws.patch, c->d_patches, n_patches, nullptr, c->d_pos_emb, 2u, c->d_x, nullptr);
    vis_ln_kernel<<<dim3(n_patches), dim3(256), 0, s>>>(
        c->d_x, nullptr, ws.pre_ln_w, ws.pre_ln_b, c->d_x, nullptr, d.hidden, d.ln_eps);

    // 2. 50 ViT transformer blocks (window_attention and full_attention).
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
    const uint32_t n_win_tiles = static_cast<uint32_t>(win_tiles.size());
    const uint32_t n_full_tiles = static_cast<uint32_t>(full_tiles.size());
    for (uint32_t il = 0; il < d.n_layers; ++il) {
        VisLayer l = {};
        VIS_TRY(ws.prepare_layer(il, l));

        // ln_1 -> QKV -> 2D RoPE -> Attention -> Out Proj (+ residual into d_x)
        vis_ln_kernel<<<dim3(n_patches), dim3(256), 0, s>>>(
            c->d_x, nullptr, l.ln1_w, l.ln1_b, nullptr, c->d_ln, d.hidden, d.ln_eps);
        launch_vis_gemm(s, l.qkv, c->d_ln, n_patches, l.qkv_b, nullptr, 0u, c->d_qkv, nullptr);
        vis_apply_rope_bf16_kernel<<<dim3(d.n_heads, n_patches), dim3(64), 0, s>>>(
            c->d_qkv, c->d_cos, c->d_sin, c->d_q, c->d_k, c->d_v, n_patches, d.n_heads, d.head_dim);

        const VisAttnTile* tiles = l.is_full ? c->d_tiles_full : c->d_tiles_win;
        const uint32_t n_tiles = l.is_full ? n_full_tiles : n_win_tiles;
        if (d.head_dim == 96u) {
            vis_attn_flash96_bf16_kernel<<<dim3(n_tiles, d.n_heads), dim3(128), 0, s>>>(
                c->d_q, c->d_k, c->d_v, tiles, c->d_attn, n_patches, d.n_heads, attn_scale);
        } else {
            vis_attn_window_kernel<<<dim3(n_tiles, d.n_heads), dim3(256), 0, s>>>(
                c->d_q, c->d_k, c->d_v, tiles, c->d_attn, n_patches, d.n_heads, d.head_dim, attn_scale);
        }
        launch_vis_gemm(s, l.out, c->d_attn, n_patches, l.out_b, c->d_x, 2u, c->d_x, nullptr);

        // ln_2 -> FFN_UP (GELU) -> FFN_DN (+ residual into d_x)
        vis_ln_kernel<<<dim3(n_patches), dim3(256), 0, s>>>(
            c->d_x, nullptr, l.ln2_w, l.ln2_b, nullptr, c->d_ln, d.hidden, d.ln_eps);
        launch_vis_gemm(s, l.ffn_up, c->d_ln, n_patches, l.ffn_up_b, nullptr, 1u, nullptr, c->d_ffn);
        launch_vis_gemm(s, l.ffn_dn, c->d_ffn, n_patches, l.ffn_dn_b, c->d_x, 2u, c->d_x, nullptr);
        VIS_TRY(ws.finish_layer(il));
    }

    VIS_TRY(ws.load_projector());

    // 3. Unpermute back to raster grid + post_ln + 2x2 interleaved pixel shuffle.
    vis_ln_kernel<<<dim3(n_patches), dim3(256), 0, s>>>(
        c->d_x, c->d_inv_perm, ws.post_ln_w, ws.post_ln_b, c->d_post, nullptr, d.hidden, d.ln_eps);

    const uint32_t merge_sq = d.merge_size * d.merge_size;
    const uint32_t n_merged = n_patches / merge_sq;
    vis_pixel_shuffle_kernel<<<dim3(n_merged), dim3(256), 0, s>>>(
        c->d_post, nullptr, c->d_shuf, grid_w, d.merge_size, d.hidden);

    // 4. Vision adapter (mm.0 + GELU -> mm.1 + GELU) -> vision projection (mm.2) -> perception_emb_norm.
    launch_vis_gemm(s, ws.mm0, c->d_shuf, n_merged, nullptr, nullptr, 1u, nullptr, c->d_mm0);
    launch_vis_gemm(s, ws.mm1, c->d_mm0, n_merged, nullptr, nullptr, 1u, nullptr, c->d_mm1);
    launch_vis_gemm(s, ws.mm2, c->d_mm1, n_merged, nullptr, nullptr, 0u, c->d_mm2, nullptr);
    vis_rms_norm_kernel<<<dim3(n_merged), dim3(256), 0, s>>>(c->d_mm2, d.llm_dim, d.rms_eps);

    VIS_TRY(cudaMemcpyAsync(
        out_embeds_f32, c->d_mm2,
        static_cast<size_t>(n_merged) * d.llm_dim * sizeof(float),
        cudaMemcpyDeviceToHost, s));
    VIS_TRY(cudaStreamSynchronize(s));
    if (c->xfer_stream != nullptr) {
        VIS_TRY(cudaStreamSynchronize(c->xfer_stream));
    }
    return cudaSuccess;
}

int32_t loopy_glm_vis_encode_rgb_batch(
    uint64_t handle, uint32_t n_images, const GlmVisRgbItem* items, float* out_embeds_f32
) {
    VisCtx* c = as_vis(handle);
    if (c == nullptr || !c->finalized || c->pos_table == nullptr || n_images == 0
        || items == nullptr || out_embeds_f32 == nullptr) {
        return cudaErrorInvalidValue;
    }
    const GlmVisDesc& d = c->d;
    const uint32_t merge_sq = d.merge_size * d.merge_size;

    uint32_t total_patches = 0u;
    uint32_t total_merged = 0u;
    uint64_t max_img_scratch = 0ull;
    bool any_temporal = false;
    for (uint32_t i = 0; i < n_images; ++i) {
        const GlmVisRgbItem& it = items[i];
        const uint32_t pf = it.pool_factor > 0u ? it.pool_factor : 1u;
        const uint32_t eff_merge = d.merge_size * pf;
        if (it.rgb == nullptr || it.orig_h == 0 || it.orig_w == 0
            || it.grid_h == 0 || it.grid_w == 0
            || it.grid_h % eff_merge != 0u || it.grid_w % eff_merge != 0u) {
            return cudaErrorInvalidValue;
        }
        if (it.rgb_t1 != nullptr && it.rgb_t1 != it.rgb) {
            any_temporal = true;
        }
        const uint64_t np64 = static_cast<uint64_t>(it.grid_h) * it.grid_w;
        if (np64 == 0 || total_patches + np64 > d.max_patches) {
            return cudaErrorInvalidValue;
        }
        total_patches += static_cast<uint32_t>(np64);
        total_merged += static_cast<uint32_t>(np64 / (merge_sq * pf * pf));

        const uint32_t th = it.grid_h * 14u;
        const uint32_t tw = it.grid_w * 14u;
        const uint64_t raw_b = align256(static_cast<uint64_t>(it.orig_h) * it.orig_w * 3ull);
        uint64_t need_b = raw_b;
        if (it.orig_h != th || it.orig_w != tw) {
            const uint64_t tmp_b = align256(static_cast<uint64_t>(it.orig_h) * tw * 3ull * sizeof(float));
            const uint64_t dst_b = align256(static_cast<uint64_t>(th) * tw * 3ull);
            need_b += tmp_b + dst_b;
        }
        if (need_b > max_img_scratch) {
            max_img_scratch = need_b;
        }
    }

    if (any_temporal && (!c->patch_t0.ready() || !c->patch_t1.ready())) {
        return cudaErrorInvalidValue;
    }

    VisDynWorkspace ws;
    VIS_TRY(ws.init(c, total_patches));

    uint8_t* dyn_scratch = nullptr;
    uint8_t* img_scratch = c->d_stage0_tail;
    if (max_img_scratch > c->stage0_tail_bytes) {
        VIS_TRY(cudaMalloc(reinterpret_cast<void**>(&dyn_scratch), static_cast<size_t>(max_img_scratch)));
        img_scratch = dyn_scratch;
    }

    auto cleanup_and_ret = [&](cudaError_t err) -> int32_t {
        cudaStreamSynchronize(c->stream);
        if (c->xfer_stream != nullptr) {
            cudaStreamSynchronize(c->xfer_stream);
        }
        if (dyn_scratch != nullptr) {
            cudaFree(dyn_scratch);
        }
        return err;
    };

    const uint32_t q_step = (d.head_dim == 96u) ? 64u : 8u;
    std::vector<VisAttnTile> win_tiles;
    std::vector<VisAttnTile> full_tiles;
    std::vector<uint4> merge_desc;
    win_tiles.reserve((total_patches + q_step - 1u) / q_step + n_images * 16u);
    full_tiles.reserve((total_patches + q_step - 1u) / q_step + n_images);
    merge_desc.reserve(total_merged);

    const cudaStream_t s = c->stream;
    uint32_t p_off = 0u;
    for (uint32_t i = 0; i < n_images; ++i) {
        const GlmVisRgbItem& it = items[i];
        const uint32_t pf = it.pool_factor > 0u ? it.pool_factor : 1u;
        const uint32_t np = it.grid_h * it.grid_w;
        const uint32_t nm = np / (merge_sq * pf * pf);
        const uint32_t th = it.grid_h * 14u;
        const uint32_t tw = it.grid_w * 14u;
        const uint64_t raw_len = static_cast<uint64_t>(it.orig_h) * it.orig_w * 3ull;
        const uint64_t raw_b = align256(raw_len);

        uint8_t* d_raw = img_scratch;
        const cudaError_t ce = cudaMemcpyAsync(
            d_raw, it.rgb, static_cast<size_t>(raw_len), cudaMemcpyHostToDevice, s);
        if (ce != cudaSuccess) {
            return cleanup_and_ret(ce);
        }

        const uint8_t* d_resized = d_raw;
        if (it.orig_h != th || it.orig_w != tw) {
            float* d_tmp = reinterpret_cast<float*>(img_scratch + raw_b);
            const uint64_t tmp_b = align256(static_cast<uint64_t>(it.orig_h) * tw * 3ull * sizeof(float));
            uint8_t* d_dst = img_scratch + raw_b + tmp_b;
            const uint32_t n_h = it.orig_h * tw;
            const uint32_t n_v = th * tw;
            vis_lanczos3_h_kernel<<<dim3((n_h + 255u) / 256u), dim3(256), 0, s>>>(
                d_raw, d_tmp, it.orig_h, it.orig_w, tw);
            vis_lanczos3_v_kernel<<<dim3((n_v + 255u) / 256u), dim3(256), 0, s>>>(
                d_tmp, d_dst, it.orig_h, th, tw);
            d_resized = d_dst;
        }

        vis_prep_patches_kernel<<<dim3(np), dim3(256), 0, s>>>(
            d_resized, ws.pos_table, c->d_patches, c->d_pos_emb,
            c->d_cos, c->d_sin, c->d_inv_perm,
            p_off, it.grid_h, it.grid_w, d.patch_in_pad, d.hidden, d.head_dim);

        // Append 32x32 sparse windows for image `i` shifted by `p_off`.
        const uint32_t nb_h = (it.grid_h + 31u) >> 5;
        const uint32_t nb_w = (it.grid_w + 31u) >> 5;
        uint32_t w_cursor = p_off;
        for (uint32_t bh = 0; bh < nb_h; ++bh) {
            const uint32_t bh_rem = it.grid_h - (bh << 5);
            const uint32_t bh_h = bh_rem < 32u ? bh_rem : 32u;
            for (uint32_t bw = 0; bw < nb_w; ++bw) {
                const uint32_t bw_rem = it.grid_w - (bw << 5);
                const uint32_t bw_w = bw_rem < 32u ? bw_rem : 32u;
                const uint32_t w0 = w_cursor;
                const uint32_t w1 = w0 + bh_h * bw_w;
                for (uint32_t q0 = w0; q0 < w1; q0 += q_step) {
                    win_tiles.push_back(VisAttnTile{w0, w1, q0});
                }
                w_cursor = w1;
            }
        }
        // Append per-image full-attention tiles isolated to `[p_off, p_off + np)`.
        for (uint32_t q0 = p_off; q0 < p_off + np; q0 += q_step) {
            full_tiles.push_back(VisAttnTile{p_off, p_off + np, q0});
        }
        for (uint32_t lm = 0; lm < nm; ++lm) {
            merge_desc.push_back(make_uint4(p_off, lm, it.grid_w, pf));
        }
        p_off += np;
    }

    if (win_tiles.empty() || win_tiles.size() > c->max_tiles || full_tiles.size() > c->max_tiles) {
        return cleanup_and_ret(cudaErrorInvalidValue);
    }

    {
        const cudaError_t e1 = cudaMemcpyAsync(
            c->d_tiles_win, win_tiles.data(), win_tiles.size() * sizeof(VisAttnTile),
            cudaMemcpyHostToDevice, s);
        if (e1 != cudaSuccess) return cleanup_and_ret(e1);
        const cudaError_t e2 = cudaMemcpyAsync(
            c->d_tiles_full, full_tiles.data(), full_tiles.size() * sizeof(VisAttnTile),
            cudaMemcpyHostToDevice, s);
        if (e2 != cudaSuccess) return cleanup_and_ret(e2);
        const cudaError_t e3 = cudaMemcpyAsync(
            c->d_merge_desc, merge_desc.data(), merge_desc.size() * sizeof(uint4),
            cudaMemcpyHostToDevice, s);
        if (e3 != cudaSuccess) return cleanup_and_ret(e3);
    }

    // 1. Single batched Patch linear projection (temporal `W0 * p_t0 + W1 * p_t1` for video pairs,
    //    or fused `(W0 + W1) * p` for static images) + position embedding -> pre_ln -> d_x.
    if (!any_temporal) {
        launch_vis_gemm(s, ws.patch, c->d_patches, total_patches, nullptr, c->d_pos_emb, 2u, c->d_x, nullptr);
    } else {
        launch_vis_gemm(s, ws.patch_t0, c->d_patches, total_patches, nullptr, c->d_pos_emb, 2u, c->d_x, nullptr);
        uint32_t p_off1 = 0u;
        for (uint32_t i = 0; i < n_images; ++i) {
            const GlmVisRgbItem& it = items[i];
            const uint8_t* src_t1 = it.rgb_t1 != nullptr ? it.rgb_t1 : it.rgb;
            const uint32_t np = it.grid_h * it.grid_w;
            const uint32_t th = it.grid_h * 14u;
            const uint32_t tw = it.grid_w * 14u;
            const uint64_t raw_len = static_cast<uint64_t>(it.orig_h) * it.orig_w * 3ull;
            const uint64_t raw_b = align256(raw_len);

            uint8_t* d_raw = img_scratch;
            const cudaError_t ce = cudaMemcpyAsync(
                d_raw, src_t1, static_cast<size_t>(raw_len), cudaMemcpyHostToDevice, s);
            if (ce != cudaSuccess) {
                return cleanup_and_ret(ce);
            }
            const uint8_t* d_resized = d_raw;
            if (it.orig_h != th || it.orig_w != tw) {
                float* d_tmp = reinterpret_cast<float*>(img_scratch + raw_b);
                const uint64_t tmp_b = align256(static_cast<uint64_t>(it.orig_h) * tw * 3ull * sizeof(float));
                uint8_t* d_dst = img_scratch + raw_b + tmp_b;
                const uint32_t n_h = it.orig_h * tw;
                const uint32_t n_v = th * tw;
                vis_lanczos3_h_kernel<<<dim3((n_h + 255u) / 256u), dim3(256), 0, s>>>(
                    d_raw, d_tmp, it.orig_h, it.orig_w, tw);
                vis_lanczos3_v_kernel<<<dim3((n_v + 255u) / 256u), dim3(256), 0, s>>>(
                    d_tmp, d_dst, it.orig_h, th, tw);
                d_resized = d_dst;
            }
            vis_extract_patches_only_kernel<<<dim3(np), dim3(256), 0, s>>>(
                d_resized, c->d_patches, p_off1, it.grid_h, it.grid_w, d.patch_in_pad);
            p_off1 += np;
        }
        launch_vis_gemm(s, ws.patch_t1, c->d_patches, total_patches, nullptr, c->d_x, 2u, c->d_x, nullptr);
    }
    vis_ln_kernel<<<dim3(total_patches), dim3(256), 0, s>>>(
        c->d_x, nullptr, ws.pre_ln_w, ws.pre_ln_b, c->d_x, nullptr, d.hidden, d.ln_eps);

    // 2. Single batched 50-layer ViT pass reading the 2.06 GiB ViT weights ONCE across all `n_images`.
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
    const uint32_t n_win_tiles = static_cast<uint32_t>(win_tiles.size());
    const uint32_t n_full_tiles = static_cast<uint32_t>(full_tiles.size());
    for (uint32_t il = 0; il < d.n_layers; ++il) {
        VisLayer l = {};
        {
            const cudaError_t ep = ws.prepare_layer(il, l);
            if (ep != cudaSuccess) return cleanup_and_ret(ep);
        }

        vis_ln_kernel<<<dim3(total_patches), dim3(256), 0, s>>>(
            c->d_x, nullptr, l.ln1_w, l.ln1_b, nullptr, c->d_ln, d.hidden, d.ln_eps);
        launch_vis_gemm(s, l.qkv, c->d_ln, total_patches, l.qkv_b, nullptr, 0u, c->d_qkv, nullptr);
        vis_apply_rope_bf16_kernel<<<dim3(d.n_heads, total_patches), dim3(64), 0, s>>>(
            c->d_qkv, c->d_cos, c->d_sin, c->d_q, c->d_k, c->d_v, total_patches, d.n_heads, d.head_dim);

        const VisAttnTile* tiles = l.is_full ? c->d_tiles_full : c->d_tiles_win;
        const uint32_t n_tiles = l.is_full ? n_full_tiles : n_win_tiles;
        if (d.head_dim == 96u) {
            vis_attn_flash96_bf16_kernel<<<dim3(n_tiles, d.n_heads), dim3(128), 0, s>>>(
                c->d_q, c->d_k, c->d_v, tiles, c->d_attn, total_patches, d.n_heads, attn_scale);
        } else {
            vis_attn_window_kernel<<<dim3(n_tiles, d.n_heads), dim3(256), 0, s>>>(
                c->d_q, c->d_k, c->d_v, tiles, c->d_attn, total_patches, d.n_heads, d.head_dim, attn_scale);
        }
        launch_vis_gemm(s, l.out, c->d_attn, total_patches, l.out_b, c->d_x, 2u, c->d_x, nullptr);

        vis_ln_kernel<<<dim3(total_patches), dim3(256), 0, s>>>(
            c->d_x, nullptr, l.ln2_w, l.ln2_b, nullptr, c->d_ln, d.hidden, d.ln_eps);
        launch_vis_gemm(s, l.ffn_up, c->d_ln, total_patches, l.ffn_up_b, nullptr, 1u, nullptr, c->d_ffn);
        launch_vis_gemm(s, l.ffn_dn, c->d_ffn, total_patches, l.ffn_dn_b, c->d_x, 2u, c->d_x, nullptr);
        {
            const cudaError_t ef = ws.finish_layer(il);
            if (ef != cudaSuccess) return cleanup_and_ret(ef);
        }
    }

    {
        const cudaError_t el = ws.load_projector();
        if (el != cudaSuccess) return cleanup_and_ret(el);
    }

    // 3. Unpermute all images back to per-image raster order + post_ln + multi-image 2x2 pixel shuffle.
    vis_ln_kernel<<<dim3(total_patches), dim3(256), 0, s>>>(
        c->d_x, c->d_inv_perm, ws.post_ln_w, ws.post_ln_b, c->d_post, nullptr, d.hidden, d.ln_eps);
    vis_pixel_shuffle_kernel<<<dim3(total_merged), dim3(256), 0, s>>>(
        c->d_post, c->d_merge_desc, c->d_shuf, 0u, d.merge_size, d.hidden);

    // 4. Single batched MLP adapter (mm.0 -> mm.1 -> mm.2) + perception_emb_norm.
    launch_vis_gemm(s, ws.mm0, c->d_shuf, total_merged, nullptr, nullptr, 1u, nullptr, c->d_mm0);
    launch_vis_gemm(s, ws.mm1, c->d_mm0, n_images > 0 ? total_merged : 0u, nullptr, nullptr, 1u, nullptr, c->d_mm1);
    launch_vis_gemm(s, ws.mm2, c->d_mm1, total_merged, nullptr, nullptr, 0u, c->d_mm2, nullptr);
    vis_rms_norm_kernel<<<dim3(total_merged), dim3(256), 0, s>>>(c->d_mm2, d.llm_dim, d.rms_eps);

    {
        const cudaError_t e4 = cudaMemcpyAsync(
            out_embeds_f32, c->d_mm2,
            static_cast<size_t>(total_merged) * d.llm_dim * sizeof(float),
            cudaMemcpyDeviceToHost, s);
        if (e4 != cudaSuccess) return cleanup_and_ret(e4);
    }
    const cudaError_t es = cudaStreamSynchronize(s);
    if (c->xfer_stream != nullptr) {
        cudaStreamSynchronize(c->xfer_stream);
    }
    if (dyn_scratch != nullptr) {
        cudaFree(dyn_scratch);
    }
    return es;
}

int32_t loopy_glm_vis_device_bytes(uint64_t handle, uint64_t* out) {
    VisCtx* c = as_vis(handle);
    if (c == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = c->arena.bytes;
    return cudaSuccess;
}

int32_t loopy_glm_vis_set_scratch(uint64_t handle, void* ptr, uint64_t n_bytes) {
    VisCtx* c = as_vis(handle);
    if (c == nullptr) {
        return cudaErrorInvalidValue;
    }
    c->ext_scratch = static_cast<uint8_t*>(ptr);
    c->ext_scratch_bytes = (ptr != nullptr) ? n_bytes : 0ull;
    return cudaSuccess;
}

}  // extern "C"
