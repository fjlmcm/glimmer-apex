// Qwen4 full-precision tensor-core GEMM for Q8_0 weights in prefill (n_tok > 16).
//
// Activations are quantized per 32-element block to 16-bit integers (symmetric, f32 scale
// amax / 32767) and stored as two byte planes: hi = q >> 8 (s8) and lo = q & 0xFF (u8), so
// q = 256 * hi + lo exactly. The raw Q8_0 weight bytes go straight into two integer MMAs per
// 32-wide k block (s8 x s8 for hi, s8 x u8 for lo). Both integer dot products are exact; they
// are converted to f32 exactly, combined as 256 * hi + lo and rescaled in f32 by
// weight_scale[row] * act_scale[token] per block.
//
// Precision: the activation error per element is at most amax / 65534 of its 32-element block
// (f16 rounds each element to 11 significant bits, which is coarser for every element above
// amax / 32 in magnitude), and the weights are used exactly (no f16 rounding of q * d). Per
// block the only rounding is the final f32 combine and the f32 accumulation across blocks.
// Speed: integer MMAs run at the int8 tensor rate, so two of them cost about what one
// f16 MMA with f32 accumulation costs.
//
// Included from qwen4_quant.cu after qwen4_mmq_i8.cuh (reuses its cp.async / MMA helpers).

#pragma once

namespace qwen4_mmq_x16 {

using qwen4_mmq_i8::BK;
using qwen4_mmq_i8::LDS;

template <uint32_t BM, uint32_t BN, uint32_t NS>
struct Smem {
    int8_t a[NS][BM][LDS];
    int8_t bh[NS][BN][LDS];
    int8_t bl[NS][BN][LDS];
    __half as[NS][BM][2];
    float bs[NS][BN][2];
};

__device__ __forceinline__ void mma_s8u8(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact int32 -> f32 for |c| < 2^22 with one integer add and one f32 add (no I2F).
__device__ __forceinline__ float small_i2f(int32_t c) {
    return __int_as_float(c + 0x4B400000) - 12582912.0f;
}

// out[t * ldo + r] = sum_k W[r, k] * x[t, k]
// W: Q8_0 packed as int8 qs [n_rows][K] + half scales [n_rows][K / 32].
// x: hi plane s8 [n_tok][K], lo plane u8 [n_tok][K], f32 scales xd [n_tok][K / 32].
// CTA tile BM rows x BN tokens, WM x WN warps. Per 32-wide k block and m16n8 tile:
//   EPI 1: ch = A.hi (s8 x s8); ch <<= 8; ch += A.lo (s8 x u8); v = float(ch)   (|ch| < 2^27)
//   EPI 0: v = 256 * small_i2f(A.hi) + small_i2f(A.lo)
// then acc += v * (w_scale[row] * x_scale[tok]) in f32.
// Split-K: blockIdx.z covers K tiles [kt_begin, kt_begin + KT). With gridDim.z > 1 the CTA
// writes its partial sums to partial[z][t][r]; reduce_splits_kernel adds them in z order.
template <uint32_t BM, uint32_t BN, uint32_t WM, uint32_t WN, int EPI, uint32_t NS>
__global__ void __launch_bounds__(WM * WN * 32) q8_0_gemm_x16_kernel(
    const int8_t* __restrict__ wq, const __half* __restrict__ wd,
    const int8_t* __restrict__ xh, const int8_t* __restrict__ xl, const float* __restrict__ xd,
    uint32_t n_rows, uint32_t K, uint32_t n_tok, uint32_t ldo, float* __restrict__ out,
    uint32_t kt_per_split, float* __restrict__ partial
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    Smem<BM, BN, NS>& sm = *reinterpret_cast<Smem<BM, BN, NS>*>(smem_raw);

    constexpr uint32_t THREADS = WM * WN * 32u;
    constexpr uint32_t WTM = BM / WM;      // rows per warp
    constexpr uint32_t WTN = BN / WN;      // tokens per warp
    constexpr uint32_t MT = WTM / 16u;     // m16 tiles per warp
    constexpr uint32_t NT = WTN / 8u;      // n8 tiles per warp
    static_assert(MT >= 1 && NT >= 2 && (NT % 2u) == 0u, "bad warp tiling");
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = warp % WM;
    const uint32_t wn = warp / WM;
    const uint32_t r0 = blockIdx.x * BM;
    const uint32_t t0 = blockIdx.y * BN;
    const uint32_t nkb = K / 32u;
    const uint32_t kt_begin = blockIdx.z * kt_per_split;
    const uint32_t KT = min(K / BK - kt_begin, kt_per_split);
    if (gridDim.z > 1u) {
        out = partial + static_cast<size_t>(blockIdx.z) * n_tok * n_rows;
        ldo = n_rows;
    }

    auto load_stage = [&](uint32_t st, uint32_t kt) {
        const uint32_t k0 = (kt_begin + kt) * BK;
#pragma unroll
        for (uint32_t c = tid; c < BM * 4u; c += THREADS) {
            const uint32_t row = c >> 2, part = c & 3u;
            const uint32_t gr = r0 + row;
            const bool ok = gr < n_rows;
            const int8_t* src = wq + static_cast<size_t>(ok ? gr : 0u) * K + k0 + part * 16u;
            qwen4_mmq::cp_async_16(&sm.a[st][row][part * 16u], src, ok);
        }
#pragma unroll
        for (uint32_t c = tid; c < BN * 4u; c += THREADS) {
            const uint32_t row = c >> 2, part = c & 3u;
            const uint32_t gt = t0 + row;
            const bool ok = gt < n_tok;
            const size_t off = static_cast<size_t>(ok ? gt : 0u) * K + k0 + part * 16u;
            qwen4_mmq::cp_async_16(&sm.bh[st][row][part * 16u], xh + off, ok);
            qwen4_mmq::cp_async_16(&sm.bl[st][row][part * 16u], xl + off, ok);
        }
        if (tid < BM) {
            const uint32_t gr = r0 + tid;
            const bool ok = gr < n_rows;
            qwen4_mmq_i8::cp_async_4(&sm.as[st][tid][0], wd + static_cast<size_t>(ok ? gr : 0u) * nkb + k0 / 32u, ok);
        }
        if (tid < BN) {
            const uint32_t gt = t0 + tid;
            const bool ok = gt < n_tok;
            qwen4_mmq_i8::cp_async_8(&sm.bs[st][tid][0], xd + static_cast<size_t>(ok ? gt : 0u) * nkb + k0 / 32u, ok);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < (int)MT; ++i)
#pragma unroll
        for (int j = 0; j < (int)NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (uint32_t s = 0; s < NS - 1u; ++s) {
        if (s < KT) load_stage(s, s);
        qwen4_mmq_i8::cp_async_commit();
    }

    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;

    for (uint32_t kt = 0; kt < KT; ++kt) {
        qwen4_mmq_i8::cp_async_wait<NS - 2>();
        __syncthreads();
        {
            const uint32_t nk = kt + NS - 1u;
            if (nk < KT) load_stage(nk % NS, nk);
            qwen4_mmq_i8::cp_async_commit();
        }
        const uint32_t st = kt % NS;

#pragma unroll
        for (uint32_t s = 0; s < 2u; ++s) {
            uint32_t a[MT][4];
#pragma unroll
            for (uint32_t i = 0; i < MT; ++i) {
                const uint32_t row = wm * WTM + i * 16u + (lane & 15u);
                qwen4_mmq::ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                                       &sm.a[st][row][s * 32u + (lane >> 4) * 16u]);
            }
            float ws[MT][2];
#pragma unroll
            for (uint32_t i = 0; i < MT; ++i) {
                ws[i][0] = __half2float(sm.as[st][wm * WTM + i * 16u + g][s]);
                ws[i][1] = __half2float(sm.as[st][wm * WTM + i * 16u + g + 8u][s]);
            }
#pragma unroll
            for (uint32_t j = 0; j < NT; j += 2u) {
                uint32_t bh[2][2], bl[2][2];
                const uint32_t tok = wn * WTN + j * 8u + (lane >> 4) * 8u + (lane & 7u);
                const uint32_t col = s * 32u + ((lane >> 3) & 1u) * 16u;
                qwen4_mmq::ldmatrix_x4(bh[0][0], bh[0][1], bh[1][0], bh[1][1], &sm.bh[st][tok][col]);
                qwen4_mmq::ldmatrix_x4(bl[0][0], bl[0][1], bl[1][0], bl[1][1], &sm.bl[st][tok][col]);
#pragma unroll
                for (uint32_t jj = 0; jj < 2u; ++jj) {
                    const uint32_t jn = j + jj;
                    const uint32_t tk = wn * WTN + jn * 8u + tig * 2u;
                    const float xs0 = sm.bs[st][tk][s];
                    const float xs1 = sm.bs[st][tk + 1u][s];
#pragma unroll
                    for (uint32_t i = 0; i < MT; ++i) {
                        int32_t ch[4] = {0, 0, 0, 0};
                        qwen4_mmq_i8::mma_s8(ch, a[i], bh[jj][0], bh[jj][1]);
                        float v[4];
                        if constexpr (EPI == 0) {
                            int32_t cl[4] = {0, 0, 0, 0};
                            mma_s8u8(cl, a[i], bl[jj][0], bl[jj][1]);
#pragma unroll
                            for (int e = 0; e < 4; ++e) v[e] = fmaf(small_i2f(ch[e]), 256.0f, small_i2f(cl[e]));
                        } else {
#pragma unroll
                            for (int e = 0; e < 4; ++e) ch[e] = static_cast<int32_t>(static_cast<uint32_t>(ch[e]) << 8);
                            mma_s8u8(ch, a[i], bl[jj][0], bl[jj][1]);
#pragma unroll
                            for (int e = 0; e < 4; ++e) v[e] = static_cast<float>(ch[e]);
                        }
                        acc[i][jn][0] = fmaf(v[0], ws[i][0] * xs0, acc[i][jn][0]);
                        acc[i][jn][1] = fmaf(v[1], ws[i][0] * xs1, acc[i][jn][1]);
                        acc[i][jn][2] = fmaf(v[2], ws[i][1] * xs0, acc[i][jn][2]);
                        acc[i][jn][3] = fmaf(v[3], ws[i][1] * xs1, acc[i][jn][3]);
                    }
                }
            }
        }
    }
    qwen4_mmq_i8::cp_async_wait<0>();

#pragma unroll
    for (uint32_t i = 0; i < MT; ++i) {
        const uint32_t ra = r0 + wm * WTM + i * 16u + g;
        const uint32_t rb = ra + 8u;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const uint32_t ta = t0 + wn * WTN + j * 8u + tig * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < n_tok) {
                if (ra < n_rows) out[static_cast<size_t>(ta) * ldo + ra] = acc[i][j][0];
                if (rb < n_rows) out[static_cast<size_t>(ta) * ldo + rb] = acc[i][j][2];
            }
            if (tb < n_tok) {
                if (ra < n_rows) out[static_cast<size_t>(tb) * ldo + ra] = acc[i][j][1];
                if (rb < n_rows) out[static_cast<size_t>(tb) * ldo + rb] = acc[i][j][3];
            }
        }
    }
}

// out[t * ldo + r] = sum_z partial[z][t][r], summed in z order (deterministic).
__global__ void reduce_splits_kernel(
    const float* __restrict__ partial, uint32_t splits, uint32_t n_rows, uint32_t n_tok, uint32_t ldo,
    float* __restrict__ out
) {
    const size_t n = static_cast<size_t>(n_rows) * n_tok;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = loopy_ld_act(&partial[i]);
    for (uint32_t z = 1; z < splits; ++z) acc += loopy_ld_act(&partial[static_cast<size_t>(z) * n + i]);
    const size_t t = i / n_rows;
    out[t * ldo + (i - t * n_rows)] = acc;
}

__global__ void reduce_splits_vec4_kernel(
    const float4* __restrict__ partial, uint32_t splits, uint32_t n_rows4, uint32_t n_tok, uint32_t ldo4,
    float4* __restrict__ out
) {
    const size_t n4 = static_cast<size_t>(n_rows4) * n_tok;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 acc = loopy_ld_act(&partial[i]);
    for (uint32_t z = 1; z < splits; ++z) {
        const float4 p = loopy_ld_act(&partial[static_cast<size_t>(z) * n4 + i]);
        acc.x += p.x;
        acc.y += p.y;
        acc.z += p.z;
        acc.w += p.w;
    }
    const size_t t = i / n_rows4;
    out[t * ldo4 + (i - t * n_rows4)] = acc;
}

// Per-32 block symmetric 16-bit quantization of x [n_tok][K] (K % 32 == 0) into hi/lo byte planes.
// One thread per 4 elements; 8 lanes cover one 32-element block.
__global__ void quantize_x16_kernel(
    const float* __restrict__ x, size_t n_vec4, uint32_t* __restrict__ xh, uint32_t* __restrict__ xl,
    float* __restrict__ xd
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = i < n_vec4;
    const float4 v = valid ? loopy_ld_act(&reinterpret_cast<const float4*>(x)[i]) : make_float4(0.f, 0.f, 0.f, 0.f);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    if (!valid) return;
    const float d = amax / 32767.0f;
    const float id = (amax > 0.0f) ? 32767.0f / amax : 0.0f;
    const float vv[4] = {v.x, v.y, v.z, v.w};
    uint32_t hi = 0u, lo = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q = min(32767, max(-32767, __float2int_rn(vv[k] * id)));
        hi |= (static_cast<uint32_t>(q >> 8) & 0xFFu) << (8 * k);
        lo |= (static_cast<uint32_t>(q) & 0xFFu) << (8 * k);
    }
    xh[i] = hi;
    xl[i] = lo;
    if ((i & 7u) == 0u) xd[i >> 3] = d;
}

template <uint32_t BM, uint32_t BN, uint32_t WM, uint32_t WN, uint32_t NS = 3>
inline bool launch(
    cudaStream_t stream, const int8_t* wq, const __half* wd, const int8_t* xh, const int8_t* xl,
    const float* xd, uint32_t n_rows, uint32_t K, uint32_t n_tok, uint32_t ldo, float* out,
    uint32_t splits = 1u, float* partial = nullptr
) {
    const size_t smem = sizeof(Smem<BM, BN, NS>);
    constexpr uint32_t threads = WM * WN * 32u;
    static bool configured[kQwen4MaxDevices] = {};
    // LOOPY_QWEN4_X16_EPI=0 selects the small_i2f epilogue (default 1: int32 combine + I2F).
    static const int epi = getenv("LOOPY_QWEN4_X16_EPI") ? atoi(getenv("LOOPY_QWEN4_X16_EPI")) : 1;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < kQwen4MaxDevices && !configured[dev]) {
        constexpr auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
        if (cudaFuncSetAttribute(q8_0_gemm_x16_kernel<BM, BN, WM, WN, 0, NS>, attr, static_cast<int>(smem)) != cudaSuccess
            || cudaFuncSetAttribute(q8_0_gemm_x16_kernel<BM, BN, WM, WN, 1, NS>, attr, static_cast<int>(smem)) != cudaSuccess) {
            return false;
        }
        configured[dev] = true;
    }
    const uint32_t KT = K / BK;
    if (splits < 1u || partial == nullptr) splits = 1u;
    const uint32_t kps = (KT + splits - 1u) / splits;
    splits = (KT + kps - 1u) / kps;
    const dim3 grid((n_rows + BM - 1u) / BM, (n_tok + BN - 1u) / BN, splits);
    if (epi == 0) {
        q8_0_gemm_x16_kernel<BM, BN, WM, WN, 0, NS><<<grid, threads, smem, stream>>>(
            wq, wd, xh, xl, xd, n_rows, K, n_tok, ldo, out, kps, partial);
    } else {
        q8_0_gemm_x16_kernel<BM, BN, WM, WN, 1, NS><<<grid, threads, smem, stream>>>(
            wq, wd, xh, xl, xd, n_rows, K, n_tok, ldo, out, kps, partial);
    }
    if (splits > 1u) {
        if ((n_rows & 3u) == 0u && (ldo & 3u) == 0u
            && ((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(partial)) & 15u) == 0u) {
            const size_t n4 = static_cast<size_t>(n_rows >> 2) * n_tok;
            reduce_splits_vec4_kernel<<<static_cast<uint32_t>((n4 + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const float4*>(partial), splits, n_rows >> 2, n_tok, ldo >> 2,
                reinterpret_cast<float4*>(out));
        } else {
            const size_t n = static_cast<size_t>(n_rows) * n_tok;
            reduce_splits_kernel<<<static_cast<uint32_t>((n + 255u) / 256u), 256, 0, stream>>>(
                partial, splits, n_rows, n_tok, ldo, out);
        }
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

// Tile configs: 0 = 64 x 32 (n_tok in 17..63), 1 = 64 x 64, 2 = 128 x 64, 3 = 128 x 128, 4 = 64 x 128,
// 5 = 64 x 16 (n_tok <= 16), 6 = 128 x 64 NS=2 (2 CTAs/SM for small-M matrices).
struct TileCfg {
    uint32_t bm, bn, ctas_per_sm;
};

inline int tile_id_for(uint32_t n_tok, uint32_t n_rows) {
    // LOOPY_QWEN4_X16_TILE=<id> forces a config for n_tok >= 64 (debug / tuning).
    static const int forced = getenv("LOOPY_QWEN4_X16_TILE") ? atoi(getenv("LOOPY_QWEN4_X16_TILE")) : -1;
    static const bool smallm_ns2 = getenv("LOOPY_QWEN4_X16_SMALLM_NS2") != nullptr
        && getenv("LOOPY_QWEN4_X16_SMALLM_NS2")[0] == '1';
    if (n_tok <= 16u) return 5;
    if (n_tok < 64u) return 0;
    if (forced >= 1 && forced <= 6) return forced;
    if (smallm_ns2 && n_rows <= 2048u) return 6;
    // Larger tiles cut L2 -> SM traffic (the activation tile is 2 bytes per element here).
    return n_tok >= 1024u ? 3 : 2;
}

inline int tile_id(uint32_t n_tok) {
    return tile_id_for(n_tok, 4096u);
}

inline TileCfg tile_cfg(int id) {
    switch (id) {
        case 0: return {64u, 32u, 3u};
        case 2: return {128u, 64u, 1u};
        case 3: return {128u, 128u, 1u};
        case 4: return {64u, 128u, 1u};
        case 5: return {64u, 16u, 4u};
        case 6: return {128u, 64u, 2u};
        default: return {64u, 64u, 2u};
    }
}

inline uint32_t num_sms() {
    static int n = 0;
    if (n == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) n = 1;
    }
    return static_cast<uint32_t>(n);
}

// Split-K factor for grids of less than two full waves (slots = CTAs per SM x SMs). Picks the split
// count s that minimizes waves(ctas * s) * ceil(K_tiles / s), keeping at least 8 K tiles (512
// elements) per split and at most 16 MB of f32 partials. LOOPY_QWEN4_X16_SPLITK=0 disables it.
inline uint32_t choose_splits(uint32_t n_rows, uint32_t K, uint32_t n_tok) {
    static const bool on = getenv("LOOPY_QWEN4_X16_SPLITK") == nullptr || getenv("LOOPY_QWEN4_X16_SPLITK")[0] != '0';
    if (!on) return 1u;
    const TileCfg tc = tile_cfg(tile_id_for(n_tok, n_rows));
    const uint32_t ctas = ((n_rows + tc.bm - 1u) / tc.bm) * ((n_tok + tc.bn - 1u) / tc.bn);
    const uint32_t slots = tc.ctas_per_sm * num_sms();
    const uint32_t kt = K / BK;
    static const bool simple = getenv("LOOPY_QWEN4_X16_SPLITK") != nullptr && getenv("LOOPY_QWEN4_X16_SPLITK")[0] == '2';
    if (simple) {
        // Previous rule (A/B only): split grids under one wave up to one wave, >= 8 K tiles per split.
        if (ctas >= slots) return 1u;
        uint32_t sp = (slots + ctas - 1u) / ctas;
        if (sp > kt / 8u) sp = kt / 8u;
        if (sp > 16u) sp = 16u;
        return sp < 1u ? 1u : sp;
    }
    if (ctas >= 2u * slots) return 1u;
    uint32_t max_splits = kt / 8u;
    if (max_splits > 16u) max_splits = 16u;
    const size_t out_floats = static_cast<size_t>(n_tok) * n_rows;
    uint32_t best = 1u;
    uint64_t best_cost = static_cast<uint64_t>((ctas + slots - 1u) / slots) * kt;
    for (uint32_t sp = 2u; sp <= max_splits; ++sp) {
        if (out_floats * sp * sizeof(float) > (16u << 20)) break;
        const uint64_t waves = (static_cast<uint64_t>(ctas) * sp + slots - 1u) / slots;
        const uint64_t cost = waves * ((kt + sp - 1u) / sp) + 1u;  // +1: reduce kernel
        if (cost < best_cost) {
            best_cost = cost;
            best = sp;
        }
    }
    return best;
}

inline size_t act_bytes(uint32_t n_tok, uint32_t K) {
    const size_t plane = qwen4_align256(static_cast<size_t>(n_tok) * K);
    return 2u * plane + qwen4_align256(static_cast<size_t>(n_tok) * (K / 32u) * sizeof(float));
}

inline size_t partial_bytes(uint32_t n_rows, uint32_t K, uint32_t n_tok) {
    const uint32_t splits = choose_splits(n_rows, K, n_tok);
    return splits > 1u ? qwen4_align256(static_cast<size_t>(splits) * n_tok * n_rows * sizeof(float)) : 0u;
}

// Bytes of scratch `dense()` needs (quantized activations + split-K partials).
inline size_t scratch_bytes(uint32_t n_tok, uint32_t K, uint32_t n_rows) {
    return act_bytes(n_tok, K) + partial_bytes(n_rows, K, n_tok);
}

// Quantized activations laid out in `scratch` (act_bytes() long).
struct Act {
    int8_t* xh;
    int8_t* xl;
    float* xd;
};

inline Act act_view(void* scratch, uint32_t n_tok, uint32_t K) {
    const size_t plane = qwen4_align256(static_cast<size_t>(n_tok) * K);
    Act a;
    a.xh = reinterpret_cast<int8_t*>(scratch);
    a.xl = a.xh + plane;
    a.xd = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + 2u * plane);
    return a;
}

inline Act quantize(cudaStream_t stream, const float* x, uint32_t n_tok, uint32_t K, void* scratch) {
    const Act a = act_view(scratch, n_tok, K);
    const size_t n_vec4 = static_cast<size_t>(n_tok) * K / 4u;
    quantize_x16_kernel<<<static_cast<uint32_t>((n_vec4 + 255u) / 256u), 256, 0, stream>>>(
        x, n_vec4, reinterpret_cast<uint32_t*>(a.xh), reinterpret_cast<uint32_t*>(a.xl), a.xd);
    return a;
}

// GEMM on already-quantized activations. `partial` holds partial_bytes() (may be null if 0).
inline bool gemm(
    cudaStream_t stream, const void* w_qs, const void* w_scales, uint32_t n_rows, uint32_t K,
    const Act& a, uint32_t n_tok, float* out, uint32_t ldo, float* partial
) {
    if (ldo == 0u) ldo = n_rows;
    const int8_t* wq = reinterpret_cast<const int8_t*>(w_qs);
    const __half* wd = reinterpret_cast<const __half*>(w_scales);
    const uint32_t splits = partial != nullptr ? choose_splits(n_rows, K, n_tok) : 1u;
    switch (tile_id_for(n_tok, n_rows)) {
        case 0: return launch<64, 32, 2, 2>(stream, wq, wd, a.xh, a.xl, a.xd, n_rows, K, n_tok, ldo, out, splits, partial);
        case 2: return launch<128, 64, 4, 2>(stream, wq, wd, a.xh, a.xl, a.xd, n_rows, K, n_tok, ldo, out, splits, partial);
        case 3: return launch<128, 128, 4, 2>(stream, wq, wd, a.xh, a.xl, a.xd, n_rows, K, n_tok, ldo, out, splits, partial);
        case 4: return launch<64, 128, 2, 2>(stream, wq, wd, a.xh, a.xl, a.xd, n_rows, K, n_tok, ldo, out, splits, partial);
        case 5: return launch<64, 16, 4, 1>(stream, wq, wd, a.xh, a.xl, a.xd, n_rows, K, n_tok, ldo, out, splits, partial);
        case 6: return launch<128, 64, 4, 2, 2>(stream, wq, wd, a.xh, a.xl, a.xd, n_rows, K, n_tok, ldo, out, splits, partial);
        default: return launch<64, 64, 2, 2>(stream, wq, wd, a.xh, a.xl, a.xd, n_rows, K, n_tok, ldo, out, splits, partial);
    }
}

inline bool supported(int qtype, uint32_t K) {
    return qtype == LOOPY_QTYPE_Q8_0 && K > 0u && (K % BK) == 0u;
}

// out[t * ldo + r] = W[r, :] . x[t, :] for Q8_0 W and f32 x. `scratch` holds scratch_bytes().
inline bool dense(
    cudaStream_t stream, const void* w_qs, const void* w_scales, uint32_t n_rows, uint32_t K,
    const float* x, uint32_t n_tok, float* out, uint32_t ldo, void* scratch
) {
    const Act a = quantize(stream, x, n_tok, K, scratch);
    float* partial = partial_bytes(n_rows, K, n_tok) > 0u
        ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + act_bytes(n_tok, K)) : nullptr;
    return gemm(stream, w_qs, w_scales, n_rows, K, a, n_tok, out, ldo, partial);
}

// LOOPY_QWEN4_MMQ_X16=0 disables this path (falls back to the int8-activation path, or the
// fp16 dequant MMQ when LOOPY_QWEN4_MMQ_I8=0 too).
inline bool enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("LOOPY_QWEN4_MMQ_X16");
        cached = (v != nullptr && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

// Debug reference: exact Q8_0 x f32 product (f32 within a 32 block, f64 across blocks).
__global__ void ref_kernel(
    const int8_t* __restrict__ wq, const __half* __restrict__ wd, const float* __restrict__ x,
    uint32_t n_rows, uint32_t K, uint32_t n_tok, float* __restrict__ out
) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (r >= n_rows || t >= n_tok) return;
    const int8_t* w = wq + static_cast<size_t>(r) * K;
    const float* xr = x + static_cast<size_t>(t) * K;
    double acc = 0.0;
    for (uint32_t b = 0; b < K / 32u; ++b) {
        float s = 0.0f;
        for (uint32_t k = 0; k < 32u; ++k) s = fmaf(static_cast<float>(w[b * 32u + k]), xr[b * 32u + k], s);
        acc += static_cast<double>(s) * static_cast<double>(__half2float(wd[static_cast<size_t>(r) * (K / 32u) + b]));
    }
    out[static_cast<size_t>(t) * n_rows + r] = static_cast<float>(acc);
}

} // namespace qwen4_mmq_x16
