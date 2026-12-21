// Qwen4 int8 tensor-core GEMM for Q8_0 weights in prefill (n_tok > 16).
//
// Activations are quantized per 32-element block to int8 with an f32 scale (the same trade
// llama.cpp's MMQ makes with q8_1). The raw Q8_0 weight bytes then go straight into
// mma.m16n8k32.s8 with no dequantization; each 32-wide k block is rescaled in f32 by
// weight_scale[row] * act_scale[token] after its integer MMA.
//
// Included from qwen4_quant.cu after qwen4_mmq.cuh (reuses its cp.async / ldmatrix helpers).

#pragma once

namespace qwen4_mmq_i8 {

constexpr uint32_t BM = 64;        // weight rows per CTA
constexpr uint32_t BK = 64;        // K bytes (= elements) per pipeline stage: two Q8_0 blocks
constexpr uint32_t LDS = BK + 16;  // padded smem row stride in bytes (80 B -> conflict-free ldmatrix)
constexpr uint32_t STAGES = 3;
constexpr uint32_t THREADS = 128;

template <uint32_t BN>
struct Smem {
    int8_t a[STAGES][BM][LDS];
    int8_t b[STAGES][BN][LDS];
    __half as[STAGES][BM][2];
    float bs[STAGES][BN][2];
};

__device__ __forceinline__ void cp_async_4(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t s = qwen4_mmq::smem_u32(smem_dst);
    const int n = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem_src), "r"(n));
}

__device__ __forceinline__ void cp_async_8(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t s = qwen4_mmq::smem_u32(smem_dst);
    const int n = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s), "l"(gmem_src), "r"(n));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_s8(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// out[t * ldo + r] = sum_k W[r, k] * x[t, k]
// W: Q8_0 packed as int8 qs [n_rows][K] + half scales [n_rows][K / 32].
// x: int8 xq [n_tok][K] + f32 scales xd [n_tok][K / 32].
template <uint32_t BN>
__global__ void __launch_bounds__(THREADS) q8_0_gemm_kernel(
    const int8_t* __restrict__ wq, const __half* __restrict__ wd,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    uint32_t n_rows, uint32_t K, uint32_t n_tok, uint32_t ldo, float* __restrict__ out
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    Smem<BN>& sm = *reinterpret_cast<Smem<BN>*>(smem_raw);

    constexpr uint32_t WN = BN / 2;        // tokens per warp
    constexpr uint32_t NT = WN / 8;        // n8 tiles per warp
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = warp & 1u;         // 32-row half of the CTA tile
    const uint32_t wn = warp >> 1;         // token half of the CTA tile
    const uint32_t r0 = blockIdx.x * BM;
    const uint32_t t0 = blockIdx.y * BN;
    const uint32_t nkb = K / 32u;
    const uint32_t KT = K / BK;

    auto load_stage = [&](uint32_t st, uint32_t kt) {
        const uint32_t k0 = kt * BK;
        for (uint32_t c = tid; c < BM * 4u; c += THREADS) {
            const uint32_t row = c >> 2, part = c & 3u;
            const uint32_t gr = r0 + row;
            const bool ok = gr < n_rows;
            const int8_t* src = wq + static_cast<size_t>(ok ? gr : 0u) * K + k0 + part * 16u;
            qwen4_mmq::cp_async_16(&sm.a[st][row][part * 16u], src, ok);
        }
        for (uint32_t c = tid; c < BN * 4u; c += THREADS) {
            const uint32_t row = c >> 2, part = c & 3u;
            const uint32_t gt = t0 + row;
            const bool ok = gt < n_tok;
            const int8_t* src = xq + static_cast<size_t>(ok ? gt : 0u) * K + k0 + part * 16u;
            qwen4_mmq::cp_async_16(&sm.b[st][row][part * 16u], src, ok);
        }
        if (tid < BM) {
            const uint32_t gr = r0 + tid;
            const bool ok = gr < n_rows;
            cp_async_4(&sm.as[st][tid][0], wd + static_cast<size_t>(ok ? gr : 0u) * nkb + k0 / 32u, ok);
        }
        if (tid < BN) {
            const uint32_t gt = t0 + tid;
            const bool ok = gt < n_tok;
            cp_async_8(&sm.bs[st][tid][0], xd + static_cast<size_t>(ok ? gt : 0u) * nkb + k0 / 32u, ok);
        }
    };

    float acc[2][NT][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < (int)NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (uint32_t s = 0; s < STAGES - 1u; ++s) {
        if (s < KT) load_stage(s, s);
        cp_async_commit();
    }

    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;

    for (uint32_t kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        {
            const uint32_t nk = kt + STAGES - 1u;
            if (nk < KT) load_stage(nk % STAGES, nk);
            cp_async_commit();
        }
        const uint32_t st = kt % STAGES;

#pragma unroll
        for (uint32_t s = 0; s < 2u; ++s) {
            uint32_t a[2][4];
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t row = wm * 32u + i * 16u + (lane & 15u);
                qwen4_mmq::ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                                       &sm.a[st][row][s * 32u + (lane >> 4) * 16u]);
            }
            uint32_t b[NT][2];
#pragma unroll
            for (uint32_t j = 0; j < NT; j += 2u) {
                const uint32_t tok = wn * WN + j * 8u + (lane >> 4) * 8u + (lane & 7u);
                qwen4_mmq::ldmatrix_x4(b[j][0], b[j][1], b[j + 1][0], b[j + 1][1],
                                       &sm.b[st][tok][s * 32u + ((lane >> 3) & 1u) * 16u]);
            }
            float ws[2][2];
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                ws[i][0] = __half2float(sm.as[st][wm * 32u + i * 16u + g][s]);
                ws[i][1] = __half2float(sm.as[st][wm * 32u + i * 16u + g + 8u][s]);
            }
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
                const uint32_t tk = wn * WN + j * 8u + tig * 2u;
                const float xs0 = sm.bs[st][tk][s];
                const float xs1 = sm.bs[st][tk + 1u][s];
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
                    int32_t c[4] = {0, 0, 0, 0};
                    mma_s8(c, a[i], b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(static_cast<float>(c[0]), ws[i][0] * xs0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(static_cast<float>(c[1]), ws[i][0] * xs1, acc[i][j][1]);
                    acc[i][j][2] = fmaf(static_cast<float>(c[2]), ws[i][1] * xs0, acc[i][j][2]);
                    acc[i][j][3] = fmaf(static_cast<float>(c[3]), ws[i][1] * xs1, acc[i][j][3]);
                }
            }
        }
    }
    cp_async_wait<0>();

#pragma unroll
    for (uint32_t i = 0; i < 2u; ++i) {
        const uint32_t ra = r0 + wm * 32u + i * 16u + g;
        const uint32_t rb = ra + 8u;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const uint32_t ta = t0 + wn * WN + j * 8u + tig * 2u;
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

// Per-32 block symmetric int8 quantization of x [n_tok][K] (K % 32 == 0).
// One thread per 4 elements; 8 lanes cover one 32-element block.
__global__ void quantize_x_kernel(
    const float* __restrict__ x, size_t n_vec4, int8_t* __restrict__ xq, float* __restrict__ xd
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool valid = i < n_vec4;
    const float4 v = valid ? loopy_ld_act(&reinterpret_cast<const float4*>(x)[i]) : make_float4(0.f, 0.f, 0.f, 0.f);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    if (!valid) return;
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? 127.0f / amax : 0.0f;
    const int q0 = __float2int_rn(v.x * id);
    const int q1 = __float2int_rn(v.y * id);
    const int q2 = __float2int_rn(v.z * id);
    const int q3 = __float2int_rn(v.w * id);
    const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8)
        | ((static_cast<uint32_t>(q2) & 0xFFu) << 16) | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    reinterpret_cast<uint32_t*>(xq)[i] = packed;
    if ((i & 7u) == 0u) xd[i >> 3] = d;
}

template <uint32_t BN>
inline bool launch(
    cudaStream_t stream, const int8_t* wq, const __half* wd, const int8_t* xq, const float* xd,
    uint32_t n_rows, uint32_t K, uint32_t n_tok, uint32_t ldo, float* out
) {
    const size_t smem = sizeof(Smem<BN>);
    static bool configured[kQwen4MaxDevices] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < kQwen4MaxDevices && !configured[dev]) {
        if (cudaFuncSetAttribute(q8_0_gemm_kernel<BN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem)) != cudaSuccess) {
            return false;
        }
        configured[dev] = true;
    }
    const dim3 grid((n_rows + BM - 1u) / BM, (n_tok + BN - 1u) / BN);
    q8_0_gemm_kernel<BN><<<grid, THREADS, smem, stream>>>(wq, wd, xq, xd, n_rows, K, n_tok, ldo, out);
    return cudaPeekAtLastError() == cudaSuccess;
}

// Bytes of scratch `dense()` needs for the quantized activations.
inline size_t scratch_bytes(uint32_t n_tok, uint32_t K) {
    return qwen4_align256(static_cast<size_t>(n_tok) * K) + qwen4_align256(static_cast<size_t>(n_tok) * (K / 32u) * sizeof(float));
}

inline bool supported(int qtype, uint32_t K) {
    return qtype == LOOPY_QTYPE_Q8_0 && K > 0u && (K % BK) == 0u;
}

// out[t * ldo + r] = W[r, :] . x[t, :] for Q8_0 W and f32 x. `scratch` holds scratch_bytes().
inline bool dense(
    cudaStream_t stream, const void* w_qs, const void* w_scales, uint32_t n_rows, uint32_t K,
    const float* x, uint32_t n_tok, float* out, uint32_t ldo, void* scratch
) {
    if (ldo == 0u) ldo = n_rows;
    int8_t* xq = reinterpret_cast<int8_t*>(scratch);
    float* xd = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + qwen4_align256(static_cast<size_t>(n_tok) * K));
    const size_t n_vec4 = static_cast<size_t>(n_tok) * K / 4u;
    quantize_x_kernel<<<static_cast<uint32_t>((n_vec4 + 255u) / 256u), 256, 0, stream>>>(x, n_vec4, xq, xd);
    const int8_t* wq = reinterpret_cast<const int8_t*>(w_qs);
    const __half* wd = reinterpret_cast<const __half*>(w_scales);
    if (n_tok >= 64u) return launch<64>(stream, wq, wd, xq, xd, n_rows, K, n_tok, ldo, out);
    return launch<32>(stream, wq, wd, xq, xd, n_rows, K, n_tok, ldo, out);
}

// LOOPY_QWEN4_MMQ_I8=0 disables the int8 path (falls back to the fp16 dequant MMQ).
inline bool enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("LOOPY_QWEN4_MMQ_I8");
        cached = (v != nullptr && v[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

} // namespace qwen4_mmq_i8
