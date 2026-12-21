// Tensor-core GEMMs of the Inkling 2 fast prefill. Included once by inkling2_prefill.cu, after
// its helpers (pf_p, pf_ue4m3_half, pf_launch).
//
// pfx::mm_kernel: Q8_0 and NVFP4 weights, 128 weight rows per tile, BN of 16, 32, 64 or 128
// columns, 3-stage cp.async pipeline over 64-element K steps (weights, weight scales,
// activations and activation scales all move by cp.async). Four modes:
//   M_Q8    Q8_0 weights, INT16 activations. One m16n8k32 s8 pair (hi, lo) per 32 elements,
//           an exact int32 per block, one f32 fma applies both scales.
//   M_F4I   NVFP4 weights, INT16 activations. Raw nibbles go to shared memory, warps expand
//           them to int8 (GGML's doubled E2M1 values) with three byte permutes per 4 elements,
//           then one m16n8k16 pair per 16-element sub-block, because every sub-block has its
//           own weight scale. Exact per block like M_Q8. This is the default `int` tier.
//   M_F4F   NVFP4 weights, FP4 activations, the native Blackwell block-scaled MMA
//           (mma.m16n8k64 kind::mxf4nvf4 scale_vec::4X, UE4M3 scales). sm_120a only.
//   M_F4F2  as M_F4F with a two-term activation (x = q1 + q2): two MMAs per step.
// Epilogues: EPI_STORE writes f32 rows (or split-K partials), EPI_SITU applies SiTU to the 64
// gate rows and 64 up rows of the tile and writes the down GEMM's activation encoding, so the
// gate/up result never goes to memory.
//
// pfb::bgemm_kernel: BF16 tensor-core GEMM for the router and the loop controllers. See
// Ink2PfBgemmArgs in the header.
#pragma once

#include <cuda_bf16.h>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define PF_HAS_FP4_MMA 1
#else
#define PF_HAS_FP4_MMA 0
#endif

// ---------------------------------------------------------------------------
// Encoders. crates/loopy-cuda/src/inkling2_prefill_host.rs mirrors them operation for
// operation, and its tests check them against f64 references.
// ---------------------------------------------------------------------------

// E2M1 code of v (sign in bit 3), rounded to nearest with ties to the even code. Values past 6
// saturate to 6. Zero is always code 0.
__device__ __forceinline__ uint32_t pf_e2m1_code(float v) {
    const float a = fabsf(v);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return (c != 0u && v < 0.0f) ? (c | 8u) : c;
}

// Converts two floats (v0 low nibble, v1 high nibble) to packed e2m1x2 byte.
// On sm_120a this uses cvt.rn.satfinite.e2m1x2.f32 (v1 first, v0 second per PTX ISA / cuda_fp4.h).
__device__ __forceinline__ uint32_t pf_e2m1x2_code(float v0, float v1) {
#if PF_HAS_FP4_MMA
    unsigned short r;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; mov.b16 %0, {p, 0}; }"
        : "=h"(r)
        : "f"(v0), "f"(v1));
    uint32_t out = static_cast<uint32_t>(r) & 0xFFu;
    out &= 0x77u | (((out & 0x77u) + 0x77u) & 0x88u);
    return out;
#else
    return pf_e2m1_code(v0) | (pf_e2m1_code(v1) << 4);
#endif
}

// Value of an E2M1 code: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
__device__ __forceinline__ float pf_e2m1_val(uint32_t c) {
    const uint32_t m = c & 7u;
    const float mag = m < 4u ? 0.5f * static_cast<float>(m)
                             : static_cast<float>(2u << ((m - 4u) >> 1)) * ((m & 1u) != 0u ? 1.5f : 1.0f);
    return (c & 8u) != 0u ? -mag : mag;
}

// Smallest UE4M3 code whose value is >= s (s > 0), capped at 448 (code 0x7E). 0 for s <= 0.
__device__ __forceinline__ uint32_t pf_ue4m3_up(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) {
        // Subnormal codes hold m * 2^-9. s * 512 is exact.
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

// Value of a UE4M3 code (the hardware decoding, twice GGML's).
__device__ __forceinline__ float pf_ue4m3_val(uint32_t c) {
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 0u) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// One FP4 term of a 16-element block. g6 = G * 6. Returns the E2M1 code of v and sets the
// block's scale code and the effective scale S = ue4m3 * G (0 when the block is all zero).
__device__ __forceinline__ uint32_t pf_fp4_term(float v, float amax, float G, float g6, uint32_t& sc, float& S) {
    sc = pf_ue4m3_up(__fdiv_rn(amax, g6));
    S = __fmul_rn(pf_ue4m3_val(sc), G);
    return S > 0.0f ? pf_e2m1_code(__fdiv_rn(v, S)) : 0u;
}

// Four NVFP4 nibbles in bits 0..15 (element i in bits 4i..4i+3) to four int8 values of GGML's
// doubled E2M1 table {0, 1, 2, 3, 4, 6, 8, 12} with sign: one lookup permute per sign, one
// permute to pick.
__device__ __forceinline__ uint32_t pf_fp4x4_s8(uint32_t v16) {
    const uint32_t m = v16 & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, m);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m);
    return __byte_perm(pos, neg, 0x3210u | ((v16 & 0x8888u) >> 1));
}

__device__ __forceinline__ float pf_situ(float gv, float uv, float beta, float inv_beta, float lb, float inv_lb) {
    const float av = tanhf(gv * inv_beta) * beta * (1.0f / (1.0f + expf(-gv)));
    const float up = lb > 0.0f ? tanhf(uv * inv_lb) * lb : uv;
    return av * up;
}

// ---------------------------------------------------------------------------
// PTX wrappers
// ---------------------------------------------------------------------------

namespace pfa {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Copies 16, 8 or 4 bytes, or zero-fills them when `valid` is false.
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(valid ? 8 : 0));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}

// c += A (16 x 32, s8) B (32 x 8, s8 or u8).
__device__ __forceinline__ void imma32_ss(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void imma32_su(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// c += A (16 x 16, s8) B (16 x 8, s8 or u8).
__device__ __forceinline__ void imma16_ss(int32_t c[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void imma16_su(int32_t c[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// c += (A * SF_A) (16 x 64, e2m1) (B * SF_B) (64 x 8, e2m1), f32 accumulate. Fragments (PTX ISA,
// m16n8k64 figures): a[0] row g bytes 4t..4t+3 of the 32-byte K chunk, a[1] row g + 8, a[2] row
// g bytes 16 + 4t, a[3] row g + 8 bytes 16 + 4t. b0 column g bytes 4t..4t+3, b1 bytes 16 + 4t.
// That is the s8 m16n8k32 byte layout, so the same ldmatrix addressing loads it. Scales:
// scale_vec::4X takes one UE4M3 byte per 16-element K chunk, byte i for chunk i, with byte-id 0.
// With thread-id-a 0 the lanes with lane % 4 == 0 and 1 supply SF_A for rows g and g + 8, with
// thread-id-b 0 the lane with lane % 4 == 0 supplies SF_B for column g.
__device__ __forceinline__ void omma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if PF_HAS_FP4_MMA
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

// c += A (16 x 16, bf16) B (16 x 8, bf16), f32 accumulate.
__device__ __forceinline__ void hmma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

} // namespace pfa

// ---------------------------------------------------------------------------
// Quantized GEMM (Q8_0 and NVFP4 weights)
// ---------------------------------------------------------------------------

namespace pfx {

constexpr uint32_t BM = INK2PF_BM;
constexpr uint32_t BK = 64;
constexpr uint32_t BK128 = 128;
constexpr uint32_t STAGES = 3;
constexpr uint32_t BN128_STAGES = 3;
constexpr int M_Q8 = 0;
constexpr int M_F4I = 1;
constexpr int M_F4F = 2;
constexpr int M_F4F2 = 3;
constexpr int M_Q8I8 = 4;

template <uint32_t BN, int MODE>
__host__ __device__ constexpr uint32_t stages_for() {
    return (BN == 128u && (MODE == M_Q8I8 || MODE == M_F4F)) ? BN128_STAGES : STAGES;
}

template <uint32_t BN>
__host__ __device__ constexpr uint32_t stages_for_f4_k128() {
    return (BN == 16u) ? 2u : ((BN == 128u) ? BN128_STAGES : STAGES);
}

constexpr uint32_t NONE = 0xFFFFFFFFu;

template <int MODE>
struct Tr {
    static constexpr bool kF4W = MODE != M_Q8 && MODE != M_Q8I8; // NVFP4 weights
    static constexpr bool kF4A = MODE == M_F4F || MODE == M_F4F2; // FP4 activations
    static constexpr uint32_t A_ROW = kF4W ? 32u : 64u;           // weight bytes of one row per stage
    static constexpr uint32_t A_LD = A_ROW + 16u;                 // padded so ldmatrix and LDS.128 are conflict free
    static constexpr uint32_t B_ROW = kF4A ? 32u : 64u;
    static constexpr uint32_t B_LD = B_ROW + 16u;
    static constexpr uint32_t B_PLANES = (MODE == M_F4F || MODE == M_Q8I8) ? 1u : 2u;
    // M_Q8 and M_Q8I8 both load two f32 activation scales (blocks 0..31 and 32..63) via cp8.
    static constexpr uint32_t BS_W = MODE == M_F4F ? 1u : 2u;
};

template <uint32_t BN, int MODE>
struct Smem {
    uint8_t a[stages_for<BN, MODE>()][BM][Tr<MODE>::A_LD];
    uint8_t b[stages_for<BN, MODE>()][Tr<MODE>::B_PLANES][BN][Tr<MODE>::B_LD];
    uint32_t as[stages_for<BN, MODE>()][BM];                  // 2 f16 (Q8_0) or 4 UE4M3 (NVFP4) weight scales
    uint32_t bs[stages_for<BN, MODE>()][BN][Tr<MODE>::BS_W];  // 2 f32 (INT16) or 4 UE4M3 per term (FP4)
    uint32_t col_row[BN];                     // activation row of each tile column
    float col_g[BN];                          // FP4: global scale of each column
    uint32_t a_row[BM];                       // absolute weight row of each tile row, or NONE
};

template <uint32_t BN>
struct SmemF4K128 {
    uint8_t a[stages_for_f4_k128<BN>()][BM][64];     // 128 E2M1 weights = 64 bytes/row, XOR-swizzled
    uint8_t b[stages_for_f4_k128<BN>()][BN][64];     // 128 E2M1 activations = 64 bytes/col, XOR-swizzled
    uint32_t as[stages_for_f4_k128<BN>()][BM][2];    // 8 UE4M3 weight scales loaded via cp8
    uint32_t bs[stages_for_f4_k128<BN>()][BN][2];    // 8 UE4M3 activation scales loaded via cp8
    uint32_t col_row[BN];
    float col_g[BN];
    uint32_t a_row[BM];
};

template <uint32_t BN>
__host__ __device__ constexpr uint32_t threads_for() {
    return BN >= 32u ? 256u : 128u;
}

template <uint32_t BN>
constexpr size_t situ_tile_bytes() {
    constexpr uint32_t TILE_BN = (BN == 128u) ? 64u : BN;
    return static_cast<size_t>(BM) * (TILE_BN + 4u) * sizeof(float);
}

template <uint32_t BN, int MODE, int EPI>
constexpr size_t smem_bytes() {
    const size_t pipe = sizeof(Smem<BN, MODE>);
    const size_t tile = situ_tile_bytes<BN>();
    return (EPI == static_cast<int>(INK2PF_EPI_SITU) && tile > pipe) ? tile : pipe;
}

template <uint32_t BN, int EPI>
constexpr size_t smem_bytes_f4_k128() {
    const size_t pipe = sizeof(SmemF4K128<BN>);
    const size_t tile = situ_tile_bytes<BN>();
    return (EPI == static_cast<int>(INK2PF_EPI_SITU) && tile > pipe) ? tile : pipe;
}

constexpr uint32_t BK_BF16 = 32;
constexpr uint32_t STAGES_BF16 = 2;

template <uint32_t BN, bool SPLIT_X>
struct SmemBf16 {
    __nv_bfloat16 a[STAGES_BF16][BM][32];
    __nv_bfloat16 b[STAGES_BF16][SPLIT_X ? 2 : 1][BN][32];
    uint32_t col_row[BN];
    uint32_t a_row[BM];
};

template <uint32_t BN, int EPI, bool SPLIT_X>
constexpr size_t smem_bytes_bf16() {
    const size_t pipe = sizeof(SmemBf16<BN, SPLIT_X>);
    const size_t tile = situ_tile_bytes<BN>();
    return (EPI == static_cast<int>(INK2PF_EPI_SITU) && tile > pipe) ? tile : pipe;
}

__device__ __forceinline__ float h_lo(uint32_t u) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(u & 0xFFFFu)));
}
__device__ __forceinline__ float h_hi(uint32_t u) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(u >> 16)));
}

template <uint32_t BN, uint32_t THREADS>
__device__ __forceinline__ void situ_quantize_tile(
    uint64_t o_q, uint64_t o_q2, uint64_t o_scale, uint64_t o_scale2,
    uint32_t o_kind, float o_gconst, float* __restrict__ tile,
    uint32_t rb, uint32_t ff, uint32_t col0, uint32_t n_col, float beta, float lb
) {
    constexpr uint32_t LDT = BN + 4u;
    const uint32_t tid = threadIdx.x;
    const float inv_beta = 1.0f / beta;
    const float inv_lb = lb > 0.0f ? 1.0f / lb : 0.0f;
    const uint32_t chan0 = rb * INK2PF_SITU_ROWS;
    if (o_kind == INK2PF_ACT_INT16 || o_kind == INK2PF_ACT_INT8) {
        const bool int8_only = o_kind == INK2PF_ACT_INT8;
        const float qmax = int8_only ? 127.0f : 32767.0f;
        const int qimax = int8_only ? 127 : 32767;
        for (uint32_t u = tid; u < 2u * BN; u += THREADS) {
            const uint32_t c = u % BN;
            const uint32_t blk = u / BN;
            if (c >= n_col) continue;
            float amax = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 32u; ++k) {
                const float gv = tile[(blk * 32u + k) * LDT + c];
                const float uv = tile[(INK2PF_SITU_ROWS + blk * 32u + k) * LDT + c];
                const float sv = pf_situ(gv, uv, beta, inv_beta, lb, inv_lb);
                tile[(blk * 32u + k) * LDT + c] = sv;
                amax = fmaxf(amax, fabsf(sv));
            }
            const float d = amax / qmax;
            const float id = amax > 0.0f ? qmax / amax : 0.0f;
            const size_t p = col0 + c;
            const size_t ch = chan0 + blk * 32u;
            uint32_t* hd32 = reinterpret_cast<uint32_t*>(pf_p<uint8_t>(o_q) + p * ff + ch);
            uint32_t* ld32 = int8_only ? nullptr : reinterpret_cast<uint32_t*>(pf_p<uint8_t>(o_q2) + p * ff + ch);
#pragma unroll
            for (uint32_t kw = 0u; kw < 8u; ++kw) {
                uint32_t hw = 0u;
                uint32_t lw = 0u;
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float sv = tile[(blk * 32u + kw * 4u + s) * LDT + c];
                    const int q = min(qimax, max(-qimax, __float2int_rn(__fmul_rn(sv, id))));
                    if (int8_only) {
                        hw |= (static_cast<uint32_t>(q) & 0xFFu) << (8u * s);
                    } else {
                        hw |= (static_cast<uint32_t>(q >> 8) & 0xFFu) << (8u * s);
                        lw |= (static_cast<uint32_t>(q) & 0xFFu) << (8u * s);
                    }
                }
                hd32[kw] = hw;
                if (!int8_only) ld32[kw] = lw;
            }
            pf_p<float>(o_scale)[p * (ff / 32u) + ch / 32u] = d;
        }
    } else if (o_kind == INK2PF_ACT_BF16 || o_kind == INK2PF_ACT_BF16_SPLIT) {
        const bool split = (o_kind == INK2PF_ACT_BF16_SPLIT) && (o_q2 != 0u);
        __nv_bfloat16* qhi = pf_p<__nv_bfloat16>(o_q);
        __nv_bfloat16* qlo = split ? pf_p<__nv_bfloat16>(o_q2) : nullptr;
        for (uint32_t u = tid; u < INK2PF_SITU_ROWS * BN; u += THREADS) {
            const uint32_t k = u & (INK2PF_SITU_ROWS - 1u);
            const uint32_t c = u / INK2PF_SITU_ROWS;
            if (c >= n_col) continue;
            const float gv = tile[k * LDT + c];
            const float uv = tile[(INK2PF_SITU_ROWS + k) * LDT + c];
            const float sv = pf_situ(gv, uv, beta, inv_beta, lb, inv_lb);
            const size_t idx = static_cast<size_t>(col0 + c) * ff + (chan0 + k);
            const __nv_bfloat16 hi = __float2bfloat16_rn(sv);
            qhi[idx] = hi;
            if (split) {
                qlo[idx] = __float2bfloat16_rn(__fsub_rn(sv, __bfloat162float(hi)));
            }
        }
    } else {
        const float G = o_gconst;
        const float g6 = G * 6.0f;
        const bool two = o_kind == INK2PF_ACT_FP4X2;
        for (uint32_t u = tid; u < 4u * BN; u += THREADS) {
            const uint32_t c = u % BN;
            const uint32_t blk = u / BN;
            if (c >= n_col) continue;
            float amax = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float gv = tile[(blk * 16u + k) * LDT + c];
                const float uv = tile[(INK2PF_SITU_ROWS + blk * 16u + k) * LDT + c];
                const float sv = pf_situ(gv, uv, beta, inv_beta, lb, inv_lb);
                tile[(blk * 16u + k) * LDT + c] = sv;
                amax = fmaxf(amax, fabsf(sv));
            }
            const size_t p = col0 + c;
            const size_t ch = chan0 + blk * 16u;
#pragma unroll
            for (uint32_t term = 0u; term < 2u; ++term) {
                if (term == 1u && !two) break;
                uint32_t sc = pf_ue4m3_up(__fdiv_rn(amax, g6));
                const float S = __fmul_rn(pf_ue4m3_val(sc), G);
                const float inv_S = S > 0.0f ? __fdiv_rn(1.0f, S) : 0.0f;
                uint32_t qw[2] = {0u, 0u};
                float ramax = 0.0f;
#pragma unroll
                for (uint32_t k = 0u; k < 16u; k += 2u) {
                    const float vk0 = tile[(blk * 16u + k) * LDT + c];
                    const float vk1 = tile[(blk * 16u + k + 1u) * LDT + c];
                    const uint32_t b8 = S > 0.0f ? pf_e2m1x2_code(__fmul_rn(vk0, inv_S), __fmul_rn(vk1, inv_S)) : 0u;
                    const uint32_t q0 = b8 & 0xFu;
                    const uint32_t q1 = (b8 >> 4) & 0xFu;
                    qw[k >> 3] |= b8 << (4u * (k & 7u));
                    if (two && term == 0u) {
                        const float r0 = __fsub_rn(vk0, __fmul_rn(pf_e2m1_val(q0), S));
                        const float r1 = __fsub_rn(vk1, __fmul_rn(pf_e2m1_val(q1), S));
                        tile[(blk * 16u + k) * LDT + c] = r0;
                        tile[(blk * 16u + k + 1u) * LDT + c] = r1;
                        ramax = fmaxf(ramax, fmaxf(fabsf(r0), fabsf(r1)));
                    }
                }
                amax = ramax;
                uint8_t* qd = pf_p<uint8_t>(term == 0u ? o_q : o_q2) + p * (ff / 2u) + ch / 2u;
                *reinterpret_cast<uint2*>(qd) = make_uint2(qw[0], qw[1]);
                pf_p<uint8_t>(term == 0u ? o_scale : o_scale2)[p * (ff / 16u) + ch / 16u] = static_cast<uint8_t>(sc);
            }
        }
    }
}

template <uint32_t BN, bool PERSIST, bool SITU>
__device__ __forceinline__ bool mm_pick_task(
    const Ink2PfMmArgs& a, const Ink2PfPlan* pl, bool moe, uint32_t ff, uint32_t rblocks,
    uint32_t total_tasks, uint32_t& pf_mm_task, uint32_t& rb, uint32_t& row_off,
    uint32_t& col0, uint32_t& n_col, uint32_t& row_base, uint32_t& n_rows,
    Ink2PfMat& w, uint64_t& out_ptr, uint32_t& ldo
) {
    const uint32_t tid = threadIdx.x;
    rb = blockIdx.x;
    uint32_t seg = 0u;
    row_off = 0u;
    col0 = 0u;
    n_col = 0u;
    row_base = 0u;
    n_rows = 0u;
    if constexpr (PERSIST) {
        if (tid == 0u) {
            const uint32_t cidx = (a.fp4_flags & INK2PF_MM_CURSOR1) != 0u ? 1u : 0u;
            pf_mm_task = atomicAdd(&const_cast<Ink2PfPlan*>(pl)->cursor[cidx], 1u);
        }
        __syncthreads();
        const uint32_t task = pf_mm_task;
        if (task >= total_tasks) return false;
        const uint32_t tile_idx = task / rblocks;
        rb = task - tile_idx * rblocks;
        const uint32_t* arr = reinterpret_cast<const uint32_t*>(pl + 1);
        const uint32_t total_arr = loopy_ld_act(&pl->total);
        const uint32_t idx = loopy_ld_act(&pl->off[0]) + tile_idx;
        row_base = loopy_ld_act(&arr[idx]) * a.rows_per_expert;
        col0 = loopy_ld_act(&arr[total_arr + idx]);
        n_col = min(loopy_ld_act(&arr[2u * total_arr + idx]), BN);
        n_rows = a.rows_per_expert;
    } else if (moe) {
        constexpr uint32_t cls = BN == 16u ? 0u : BN == 32u ? 1u : BN == 64u ? 2u : 3u;
        if (blockIdx.y >= loopy_ld_act(&pl->n_tiles[cls])) return false;
        const uint32_t* arr = reinterpret_cast<const uint32_t*>(pl + 1);
        const uint32_t total_arr = loopy_ld_act(&pl->total);
        const uint32_t idx = loopy_ld_act(&pl->off[cls]) + blockIdx.y;
        row_base = loopy_ld_act(&arr[idx]) * a.rows_per_expert;
        col0 = loopy_ld_act(&arr[total_arr + idx]);
        n_col = min(loopy_ld_act(&arr[2u * total_arr + idx]), BN);
        n_rows = a.rows_per_expert;
    } else {
        bool found = false;
#pragma unroll
        for (uint32_t i = 0u; i < INK2PF_MAX_SEGS; ++i) {
            if (!found && i < a.n_seg) {
                const uint32_t nb = (a.seg[i].w.n_rows + BM - 1u) / BM;
                if (rb < nb) {
                    seg = i;
                    found = true;
                } else {
                    rb -= nb;
                    row_off += a.seg[i].w.n_rows;
                }
            }
        }
        if (!found) return false;
        col0 = blockIdx.y * BN;
        if (col0 >= a.n_tok) return false;
        n_col = min(BN, a.n_tok - col0);
    }
    w = a.seg[0].w;
    out_ptr = a.seg[0].out;
    ldo = a.seg[0].ldo;
    if constexpr (!PERSIST) {
#pragma unroll
        for (uint32_t i = 1u; i < INK2PF_MAX_SEGS; ++i) {
            if (i == seg) {
                w = a.seg[i].w;
                out_ptr = a.seg[i].out;
                ldo = a.seg[i].ldo;
            }
        }
    }
    if (!moe) n_rows = w.n_rows;
    return true;
}

template <uint32_t BN, bool K_F4A, int EPI, uint32_t NT>
__device__ __forceinline__ void mm_epilogue(
    const Ink2PfMmArgs& a, uint8_t* pf_mm_smem, const uint32_t* sm_a_row, const float* sm_col_g,
    const float acc[2][NT][4], const Ink2PfMat& w, uint64_t out_ptr, uint32_t ldo,
    bool moe, uint32_t rb, uint32_t row_base, uint32_t row_off, uint32_t n_rows,
    uint32_t col0, uint32_t n_col, uint32_t ff
) {
    constexpr uint32_t THREADS = threads_for<BN>();
    constexpr uint32_t WARPS_N = THREADS / 128u;
    constexpr uint32_t WN = BN / WARPS_N;
    constexpr bool SITU = EPI == static_cast<int>(INK2PF_EPI_SITU);
    constexpr bool ARGMAX = EPI == static_cast<int>(INK2PF_EPI_ARGMAX);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = warp & 3u;
    const uint32_t wn = warp >> 2;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const float* rsc = pf_p<const float>(w.row_scale);

    if constexpr (ARGMAX) {
        float rs[2][2];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t row = rb * BM + wm * 32u + i * 16u + g + 8u * h;
                rs[i][h] = (row < n_rows && rsc != nullptr) ? pf_ldw(&rsc[row_base + row]) : 1.0f;
            }
        }
        float cs[NT][2];
        if constexpr (K_F4A) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint32_t c = wn * WN + j * 8u + tig * 2u + e;
                    cs[j][e] = c < n_col ? sm_col_g[c] : 1.0f;
                }
            }
        }
        const float softcap = a.situ_beta;
        const float inv_cap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
        float bval[NT][2];
        uint32_t bidx[NT][2];
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 2u; ++e) {
                const uint32_t c = wn * WN + j * 8u + tig * 2u + e;
                float bv = -3.402823466e+38f;
                uint32_t bi = 0xFFFFFFFFu;
                if (c < n_col) {
                    const float cg = K_F4A ? cs[j][e] : 1.0f;
#pragma unroll
                    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
                        for (uint32_t h = 0u; h < 2u; ++h) {
                            const uint32_t row = rb * BM + wm * 32u + i * 16u + g + 8u * h;
                            if (row < n_rows) {
                                float v = acc[i][j][2u * h + e] * rs[i][h] * cg;
                                if (softcap > 0.0f) v = softcap * tanhf(v * inv_cap);
                                if (v > bv || (v == bv && row < bi)) {
                                    bv = v;
                                    bi = row;
                                }
                            }
                        }
                    }
                }
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                bval[j][e] = bv;
                bidx[j][e] = bi;
            }
        }
        __syncthreads();
        float* s_val = reinterpret_cast<float*>(pf_mm_smem);
        uint32_t* s_idx = reinterpret_cast<uint32_t*>(s_val + 4u * BN);
        if (g == 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint32_t c = wn * WN + j * 8u + tig * 2u + e;
                    if (c < n_col) {
                        s_val[wm * BN + c] = bval[j][e];
                        s_idx[wm * BN + c] = bidx[j][e];
                    }
                }
            }
        }
        __syncthreads();
        float* pval = pf_p<float>(out_ptr);
        uint32_t* pidx = pf_p<uint32_t>(a.act_out.q);
        for (uint32_t c = tid; c < n_col; c += THREADS) {
            float bv = s_val[c];
            uint32_t bi = s_idx[c];
#pragma unroll
            for (uint32_t w_m = 1u; w_m < 4u; ++w_m) {
                const float ov = s_val[w_m * BN + c];
                const uint32_t oi = s_idx[w_m * BN + c];
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const size_t dst = static_cast<size_t>(col0 + c) * ldo + rb;
            pval[dst] = bv;
            pidx[dst] = bi;
        }
    } else if constexpr (!SITU) {
        const bool split = !moe && gridDim.z > 1u;
        float* out = pf_p<float>(out_ptr);
        float* part = pf_p<float>(a.part);
        uint32_t r_tot = 0u;
        if (split) {
#pragma unroll
            for (uint32_t i = 0u; i < INK2PF_MAX_SEGS; ++i) {
                if (i < a.n_seg) r_tot += a.seg[i].w.n_rows;
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t row = rb * BM + wm * 32u + i * 16u + g + 8u * h;
                if (row >= n_rows) continue;
                const float rs = (!split && rsc != nullptr) ? pf_ldw(&rsc[row_base + row]) : 1.0f;
#pragma unroll
                for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
                    for (uint32_t e = 0u; e < 2u; ++e) {
                        const uint32_t c = wn * WN + j * 8u + tig * 2u + e;
                        if (c >= n_col) continue;
                        float v = acc[i][j][2u * h + e] * rs;
                        if constexpr (K_F4A) v *= sm_col_g[c];
                        if (split) {
                            part[(static_cast<size_t>(blockIdx.z) * a.n_tok + col0 + c) * r_tot + row_off + row] = v;
                        } else {
                            out[static_cast<size_t>(col0 + c) * ldo + row] = v;
                        }
                    }
                }
            }
        }
    } else {
        float rs[2][2];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t wr = sm_a_row[wm * 32u + i * 16u + g + 8u * h];
                rs[i][h] = rsc != nullptr ? pf_ldw(&rsc[wr]) : 1.0f;
            }
        }
        float cs[NT][2];
        if constexpr (K_F4A) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    cs[j][e] = sm_col_g[wn * WN + j * 8u + tig * 2u + e];
                }
            }
        }
        __syncthreads();
        if constexpr (BN == 128u) {
            constexpr uint32_t LDT64 = 64u + 4u;
            float* tile = reinterpret_cast<float*>(pf_mm_smem);
            auto store_half = [&](uint32_t target_wn) {
                if (wn == target_wn) {
#pragma unroll
                    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
                        for (uint32_t h = 0u; h < 2u; ++h) {
                            const uint32_t r = wm * 32u + i * 16u + g + 8u * h;
#pragma unroll
                            for (uint32_t j = 0u; j < NT; ++j) {
                                const uint32_t c = j * 8u + tig * 2u;
                                if constexpr (K_F4A) {
                                    tile[r * LDT64 + c] = acc[i][j][2u * h] * rs[i][h] * cs[j][0];
                                    tile[r * LDT64 + c + 1u] = acc[i][j][2u * h + 1u] * rs[i][h] * cs[j][1];
                                } else {
                                    tile[r * LDT64 + c] = acc[i][j][2u * h] * rs[i][h];
                                    tile[r * LDT64 + c + 1u] = acc[i][j][2u * h + 1u] * rs[i][h];
                                }
                            }
                        }
                    }
                }
            };
            store_half(0u);
            __syncthreads();
            situ_quantize_tile<64u, THREADS>(
                a.act_out.q, a.act_out.q2, a.act_out.scale, a.act_out.scale2,
                a.act_out.kind, a.act_out.gconst, tile, rb, ff, col0, n_col < 64u ? n_col : 64u,
                a.situ_beta, a.situ_lb
            );
            if (n_col > 64u) {
                __syncthreads();
                store_half(1u);
                __syncthreads();
                situ_quantize_tile<64u, THREADS>(
                    a.act_out.q, a.act_out.q2, a.act_out.scale, a.act_out.scale2,
                    a.act_out.kind, a.act_out.gconst, tile, rb, ff, col0 + 64u, n_col - 64u,
                    a.situ_beta, a.situ_lb
                );
            }
        } else {
            constexpr uint32_t LDT = BN + 4u;
            float* tile = reinterpret_cast<float*>(pf_mm_smem);
#pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t r = wm * 32u + i * 16u + g + 8u * h;
#pragma unroll
                    for (uint32_t j = 0u; j < NT; ++j) {
                        const uint32_t c = wn * WN + j * 8u + tig * 2u;
                        if constexpr (K_F4A) {
                            tile[r * LDT + c] = acc[i][j][2u * h] * rs[i][h] * cs[j][0];
                            tile[r * LDT + c + 1u] = acc[i][j][2u * h + 1u] * rs[i][h] * cs[j][1];
                        } else {
                            tile[r * LDT + c] = acc[i][j][2u * h] * rs[i][h];
                            tile[r * LDT + c + 1u] = acc[i][j][2u * h + 1u] * rs[i][h];
                        }
                    }
                }
            }
            __syncthreads();
            situ_quantize_tile<BN, THREADS>(
                a.act_out.q, a.act_out.q2, a.act_out.scale, a.act_out.scale2,
                a.act_out.kind, a.act_out.gconst, tile, rb, ff, col0, n_col,
                a.situ_beta, a.situ_lb
            );
        }
    }
}

template <uint32_t BN, int MODE, int EPI, bool PERSIST = false>
__global__ void __launch_bounds__(threads_for<BN>()) mm_kernel(const Ink2PfMmArgs a) {
    using T = Tr<MODE>;
    constexpr uint32_t THREADS = threads_for<BN>();
    constexpr uint32_t WARPS_N = THREADS / 128u; // 4 warps along M, each 32 rows
    constexpr uint32_t WN = BN / WARPS_N;        // columns per warp
    constexpr uint32_t NT = WN / 8u;             // n8 tiles per warp
    static_assert(NT >= 2u && (NT % 2u) == 0u, "warp tiling");
    constexpr bool SITU = EPI == static_cast<int>(INK2PF_EPI_SITU);

    LOOPY_PDL_ENTRY();
    extern __shared__ __align__(16) uint8_t pf_mm_smem[];
    __shared__ uint32_t pf_mm_task;
    Smem<BN, MODE>& sm = *reinterpret_cast<Smem<BN, MODE>*>(pf_mm_smem);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = warp & 3u;
    const uint32_t wn = warp >> 2;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;

    const bool moe = a.plan != 0u;
    const uint32_t ff = a.rows_per_expert / 2u; // SITU: expert width
    const uint32_t rblocks = SITU ? ff / INK2PF_SITU_ROWS : (a.rows_per_expert + BM - 1u) / BM;
    const Ink2PfPlan* pl = moe ? pf_p<const Ink2PfPlan>(a.plan) : nullptr;
    const uint32_t total_tasks = PERSIST ? loopy_ld_act(&pl->n_tiles[0]) * rblocks : 1u;
    const uint32_t fp4_swap = a.fp4_flags & INK2PF_MM_SF_SWAP;

    while (true) {
        uint32_t rb, row_off, col0, n_col, row_base, n_rows, ldo;
        Ink2PfMat w;
        uint64_t out_ptr;
        if (!mm_pick_task<BN, PERSIST, SITU>(a, pl, moe, ff, rblocks, total_tasks, pf_mm_task,
                rb, row_off, col0, n_col, row_base, n_rows, w, out_ptr, ldo)) {
            if constexpr (PERSIST) break;
            return;
        }
        const uint32_t K = w.n_cols;

        if (tid < BM) {
            uint32_t row;
            bool ok;
            if constexpr (SITU) {
                row = tid < INK2PF_SITU_ROWS ? rb * INK2PF_SITU_ROWS + tid : ff + rb * INK2PF_SITU_ROWS + (tid - INK2PF_SITU_ROWS);
                ok = true;
            } else {
                row = rb * BM + tid;
                ok = row < n_rows;
            }
            sm.a_row[tid] = ok ? row_base + row : NONE;
        }
        if (tid < BN) {
            uint32_t row = NONE;
            if (tid < n_col) {
                row = a.gather != 0u ? loopy_ld_act(&pf_p<const uint32_t>(a.gather)[col0 + tid]) : col0 + tid;
            }
            sm.col_row[tid] = row;
            if constexpr (T::kF4A) {
                float gs = 0.0f;
                if (row != NONE) gs = a.act.gscale != 0u ? loopy_ld_act(&pf_p<const float>(a.act.gscale)[row]) : a.act.gconst;
                sm.col_g[tid] = gs;
            }
        }
        __syncthreads();

        const uint8_t* wq = pf_p<const uint8_t>(w.qs);
        const uint8_t* wsc = pf_p<const uint8_t>(w.scales);
        const size_t a_stride = T::kF4W ? K / 2u : K;
        const size_t b_stride = T::kF4A ? K / 2u : K;
        const uint8_t* xb0 = pf_p<const uint8_t>(a.act.q);
        const uint8_t* xb1 = pf_p<const uint8_t>(a.act.q2);
        const uint8_t* xs0 = pf_p<const uint8_t>(a.act.scale);
        const uint8_t* xs1 = pf_p<const uint8_t>(a.act.scale2);

        auto load = [&](uint32_t st, uint32_t kt) {
            const uint32_t k0 = kt * BK;
            constexpr uint32_t A_CH = T::A_ROW / 16u;
            const uint32_t a_k0 = T::kF4W ? k0 / 2u : k0;
#pragma unroll
            for (uint32_t it = 0u; it < (BM * A_CH + THREADS - 1u) / THREADS; ++it) {
                const uint32_t c = tid + it * THREADS;
                if ((BM * A_CH) % THREADS == 0u || c < BM * A_CH) {
                    const uint32_t r = c / A_CH;
                    const uint32_t part = c % A_CH;
                    const uint32_t wr = sm.a_row[r];
                    const bool ok = wr != NONE;
                    const uint8_t* src = ok ? wq + static_cast<size_t>(wr) * a_stride + a_k0 + part * 16u : wq;
                    pfa::cp16(&sm.a[st][r][part * 16u], src, ok);
                }
            }
            if (tid < BM) {
                const uint32_t wr = sm.a_row[tid];
                const bool ok = wr != NONE;
                const uint8_t* src = ok ? wsc + static_cast<size_t>(wr) * (K / 16u) + k0 / 16u : wsc;
                pfa::cp4(&sm.as[st][tid], src, ok);
            }
            constexpr uint32_t B_CH = T::B_ROW / 16u;
            const uint32_t b_k0 = T::kF4A ? k0 / 2u : k0;
#pragma unroll
            for (uint32_t p = 0u; p < T::B_PLANES; ++p) {
                const uint8_t* xb = p == 0u ? xb0 : xb1;
#pragma unroll
                for (uint32_t it = 0u; it < (BN * B_CH + THREADS - 1u) / THREADS; ++it) {
                    const uint32_t c = tid + it * THREADS;
                    if ((BN * B_CH) % THREADS == 0u || c < BN * B_CH) {
                        const uint32_t r = c / B_CH;
                        const uint32_t part = c % B_CH;
                        const uint32_t row = sm.col_row[r];
                        const bool ok = row != NONE;
                        const uint8_t* src = ok ? xb + static_cast<size_t>(row) * b_stride + b_k0 + part * 16u : xb;
                        pfa::cp16(&sm.b[st][p][r][part * 16u], src, ok);
                    }
                }
            }
            if (tid < BN) {
                const uint32_t row = sm.col_row[tid];
                const bool ok = row != NONE;
                if constexpr (T::kF4A) {
                    const size_t off = static_cast<size_t>(row) * (K / 16u) + k0 / 16u;
                    pfa::cp4(&sm.bs[st][tid][0], ok ? xs0 + off : xs0, ok);
                    if constexpr (MODE == M_F4F2) {
                        pfa::cp4(&sm.bs[st][tid][1], ok ? xs1 + off : xs1, ok);
                    }
                } else {
                    const size_t off = (static_cast<size_t>(row) * (K / 32u) + k0 / 32u) * 4u;
                    pfa::cp8(&sm.bs[st][tid][0], ok ? xs0 + off : xs0, ok);
                }
            }
        };

        float acc[2][NT][4];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) acc[i][j][e] = 0.0f;
            }
        }

        const uint32_t KT = K / BK;
        uint32_t kt0 = 0u;
        uint32_t kt1 = KT;
        if (!moe && gridDim.z > 1u) {
            const uint32_t per = (KT + gridDim.z - 1u) / gridDim.z;
            kt0 = min(KT, blockIdx.z * per);
            kt1 = min(KT, kt0 + per);
        }
        const uint32_t nk = kt1 - kt0;

        auto compute = [&](uint32_t st) {
            if constexpr (MODE == M_Q8 || MODE == M_Q8I8) {
                constexpr bool HAS_LO = (MODE == M_Q8);
#pragma unroll
                for (uint32_t s = 0u; s < 2u; ++s) {
                    uint32_t af[2][4];
                    float ws[2][2];
#pragma unroll
                    for (uint32_t i = 0u; i < 2u; ++i) {
                        const uint32_t ra = wm * 32u + i * 16u;
                        pfa::ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm.a[st][ra + (lane & 15u)][s * 32u + (lane >> 4) * 16u]);
                        const uint32_t u0 = sm.as[st][ra + g];
                        const uint32_t u1 = sm.as[st][ra + g + 8u];
                        ws[i][0] = s == 0u ? h_lo(u0) : h_hi(u0);
                        ws[i][1] = s == 0u ? h_lo(u1) : h_hi(u1);
                    }
#pragma unroll
                    for (uint32_t jb = 0u; jb < NT; jb += 2u) {
                        uint32_t bh[2][2];
                        uint32_t bl[2][2];
                        const uint32_t col = wn * WN + jb * 8u + (lane >> 4) * 8u + (lane & 7u);
                        const uint32_t off = s * 32u + ((lane >> 3) & 1u) * 16u;
                        pfa::ldsm4(bh[0][0], bh[0][1], bh[1][0], bh[1][1], &sm.b[st][0][col][off]);
                        if constexpr (HAS_LO) {
                            pfa::ldsm4(bl[0][0], bl[0][1], bl[1][0], bl[1][1], &sm.b[st][1][col][off]);
                        }
#pragma unroll
                        for (uint32_t jj = 0u; jj < 2u; ++jj) {
                            const uint32_t j = jb + jj;
                            const uint32_t tk = wn * WN + j * 8u + tig * 2u;
                            const float x0 = __uint_as_float(sm.bs[st][tk][s]);
                            const float x1 = __uint_as_float(sm.bs[st][tk + 1u][s]);
#pragma unroll
                            for (uint32_t i = 0u; i < 2u; ++i) {
                                int32_t ch[4] = {0, 0, 0, 0};
                                pfa::imma32_ss(ch, af[i], bh[jj][0], bh[jj][1]);
                                if constexpr (HAS_LO) {
#pragma unroll
                                    for (int e = 0; e < 4; ++e) ch[e] <<= 8;
                                    pfa::imma32_su(ch, af[i], bl[jj][0], bl[jj][1]);
                                }
                                acc[i][j][0] = fmaf(static_cast<float>(ch[0]), ws[i][0] * x0, acc[i][j][0]);
                                acc[i][j][1] = fmaf(static_cast<float>(ch[1]), ws[i][0] * x1, acc[i][j][1]);
                                acc[i][j][2] = fmaf(static_cast<float>(ch[2]), ws[i][1] * x0, acc[i][j][2]);
                                acc[i][j][3] = fmaf(static_cast<float>(ch[3]), ws[i][1] * x1, acc[i][j][3]);
                            }
                        }
                    }
                }
            } else if constexpr (MODE == M_F4I) {
                uint32_t wsr[2][2];
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    wsr[i][0] = sm.as[st][wm * 32u + i * 16u + g];
                    wsr[i][1] = sm.as[st][wm * 32u + i * 16u + g + 8u];
                }
#pragma unroll
                for (uint32_t s = 0u; s < 2u; ++s) {
                    uint4 wa[2][2];
#pragma unroll
                    for (uint32_t i = 0u; i < 2u; ++i) {
                        const uint32_t ra = wm * 32u + i * 16u + g;
                        wa[i][0] = *reinterpret_cast<const uint4*>(&sm.a[st][ra][s * 16u]);
                        wa[i][1] = *reinterpret_cast<const uint4*>(&sm.a[st][ra + 8u][s * 16u]);
                    }
                    uint32_t bh[NT][2];
                    uint32_t bl[NT][2];
#pragma unroll
                    for (uint32_t j = 0u; j < NT; j += 2u) {
                        const uint32_t col = wn * WN + j * 8u + (lane >> 4) * 8u + (lane & 7u);
                        const uint32_t off = s * 32u + ((lane >> 3) & 1u) * 16u;
                        pfa::ldsm4(bh[j][0], bh[j][1], bh[j + 1u][0], bh[j + 1u][1], &sm.b[st][0][col][off]);
                        pfa::ldsm4(bl[j][0], bl[j][1], bl[j + 1u][0], bl[j + 1u][1], &sm.b[st][1][col][off]);
                    }
#pragma unroll
                    for (uint32_t qq = 0u; qq < 2u; ++qq) {
                        const uint32_t q = 2u * s + qq;
                        uint32_t a0[2];
                        uint32_t a1[2];
                        float wsf[2][2];
#pragma unroll
                        for (uint32_t i = 0u; i < 2u; ++i) {
                            const uint32_t sh = 16u * (tig & 1u);
                            const uint32_t wi = 2u * qq + (tig >> 1);
                            const uint32_t w0 = wi == 0u ? wa[i][0].x : wi == 1u ? wa[i][0].y : wi == 2u ? wa[i][0].z : wa[i][0].w;
                            const uint32_t w1 = wi == 0u ? wa[i][1].x : wi == 1u ? wa[i][1].y : wi == 2u ? wa[i][1].z : wa[i][1].w;
                            a0[i] = pf_fp4x4_s8((w0 >> sh) & 0xFFFFu);
                            a1[i] = pf_fp4x4_s8((w1 >> sh) & 0xFFFFu);
                            wsf[i][0] = pf_ue4m3_half((wsr[i][0] >> (8u * q)) & 0xFFu);
                            wsf[i][1] = pf_ue4m3_half((wsr[i][1] >> (8u * q)) & 0xFFu);
                        }
#pragma unroll
                        for (uint32_t j = 0u; j < NT; ++j) {
                            const uint32_t tk = wn * WN + j * 8u + tig * 2u;
                            const float x0 = __uint_as_float(sm.bs[st][tk][s]);
                            const float x1 = __uint_as_float(sm.bs[st][tk + 1u][s]);
#pragma unroll
                            for (uint32_t i = 0u; i < 2u; ++i) {
                                int32_t ch[4] = {0, 0, 0, 0};
                                pfa::imma16_ss(ch, a0[i], a1[i], bh[j][qq]);
#pragma unroll
                                for (int e = 0; e < 4; ++e) ch[e] <<= 8;
                                pfa::imma16_su(ch, a0[i], a1[i], bl[j][qq]);
                                acc[i][j][0] = fmaf(static_cast<float>(ch[0]), wsf[i][0] * x0, acc[i][j][0]);
                                acc[i][j][1] = fmaf(static_cast<float>(ch[1]), wsf[i][0] * x1, acc[i][j][1]);
                                acc[i][j][2] = fmaf(static_cast<float>(ch[2]), wsf[i][1] * x0, acc[i][j][2]);
                                acc[i][j][3] = fmaf(static_cast<float>(ch[3]), wsf[i][1] * x1, acc[i][j][3]);
                            }
                        }
                    }
                }
            } else {
                uint32_t af[2][4];
                uint32_t sfa[2];
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    const uint32_t ra = wm * 32u + i * 16u;
                    pfa::ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm.a[st][ra + (lane & 15u)][(lane >> 4) * 16u]);
                    sfa[i] = sm.as[st][ra + g + (((lane ^ fp4_swap) & 1u) << 3)];
                }
#pragma unroll
                for (uint32_t p = 0u; p < T::B_PLANES; ++p) {
                    uint32_t bf[NT][2];
#pragma unroll
                    for (uint32_t j = 0u; j < NT; j += 2u) {
                        const uint32_t col = wn * WN + j * 8u + (lane >> 4) * 8u + (lane & 7u);
                        pfa::ldsm4(bf[j][0], bf[j][1], bf[j + 1u][0], bf[j + 1u][1], &sm.b[st][p][col][((lane >> 3) & 1u) * 16u]);
                    }
#pragma unroll
                    for (uint32_t j = 0u; j < NT; ++j) {
                        const uint32_t sfb = sm.bs[st][wn * WN + j * 8u + g][p];
#pragma unroll
                        for (uint32_t i = 0u; i < 2u; ++i) {
                            pfa::omma(acc[i][j], af[i], bf[j][0], bf[j][1], sfa[i], sfb);
                        }
                    }
                }
            }
        };

        constexpr uint32_t S = stages_for<BN, MODE>();
#pragma unroll
        for (uint32_t s = 0u; s < S - 1u; ++s) {
            if (s < nk) load(s, kt0 + s);
            pfa::commit();
        }
        for (uint32_t i = 0u; i < nk; ++i) {
            pfa::wait<S - 2>();
            __syncthreads();
            const uint32_t nx = i + S - 1u;
            if (nx < nk) load(nx % S, kt0 + nx);
            pfa::commit();
            compute(i % S);
        }
        pfa::wait<0>();

        mm_epilogue<BN, T::kF4A, EPI, NT>(
            a, pf_mm_smem, sm.a_row, sm.col_g, acc, w, out_ptr, ldo,
            moe, rb, row_base, row_off, n_rows, col0, n_col, ff
        );
        if constexpr (!PERSIST) break;
        __syncthreads();
    }
}

template <uint32_t BN, int EPI, bool PERSIST = false>
__global__ void __launch_bounds__(threads_for<BN>()) mm_kernel_f4f_k128(const Ink2PfMmArgs a) {
    constexpr uint32_t THREADS = threads_for<BN>();
    constexpr uint32_t WARPS_N = THREADS / 128u;
    constexpr uint32_t WN = BN / WARPS_N;
    constexpr uint32_t NT = WN / 8u;
    static_assert(NT >= 2u && (NT % 2u) == 0u, "warp tiling");
    constexpr bool SITU = EPI == static_cast<int>(INK2PF_EPI_SITU);

    LOOPY_PDL_ENTRY();
    extern __shared__ __align__(16) uint8_t pf_mm_smem[];
    __shared__ uint32_t pf_mm_task;
    SmemF4K128<BN>& sm = *reinterpret_cast<SmemF4K128<BN>*>(pf_mm_smem);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = warp & 3u;
    const uint32_t wn = warp >> 2;
    const uint32_t g = lane >> 2;

    const bool moe = a.plan != 0u;
    const uint32_t ff = a.rows_per_expert / 2u;
    const uint32_t rblocks = SITU ? ff / INK2PF_SITU_ROWS : (a.rows_per_expert + BM - 1u) / BM;
    const Ink2PfPlan* pl = moe ? pf_p<const Ink2PfPlan>(a.plan) : nullptr;
    const uint32_t total_tasks = PERSIST ? loopy_ld_act(&pl->n_tiles[0]) * rblocks : 1u;
    const uint32_t fp4_swap = a.fp4_flags & INK2PF_MM_SF_SWAP;
    const bool direct_col = a.gather == 0u;

    while (true) {
        uint32_t rb, row_off, col0, n_col, row_base, n_rows, ldo;
        Ink2PfMat w;
        uint64_t out_ptr;
        if (!mm_pick_task<BN, PERSIST, SITU>(a, pl, moe, ff, rblocks, total_tasks, pf_mm_task,
                rb, row_off, col0, n_col, row_base, n_rows, w, out_ptr, ldo)) {
            if constexpr (PERSIST) break;
            return;
        }
        const uint32_t K = w.n_cols;

        if (tid < BM) {
            uint32_t row;
            bool ok;
            if constexpr (SITU) {
                row = tid < INK2PF_SITU_ROWS ? rb * INK2PF_SITU_ROWS + tid : ff + rb * INK2PF_SITU_ROWS + (tid - INK2PF_SITU_ROWS);
                ok = true;
            } else {
                row = rb * BM + tid;
                ok = row < n_rows;
            }
            sm.a_row[tid] = ok ? row_base + row : NONE;
        }
        if (tid < BN) {
            uint32_t row = NONE;
            if (tid < n_col) {
                row = direct_col ? (col0 + tid) : loopy_ld_act(&pf_p<const uint32_t>(a.gather)[col0 + tid]);
            }
            sm.col_row[tid] = row;
            float gs = 0.0f;
            if (row != NONE) gs = a.act.gscale != 0u ? loopy_ld_act(&pf_p<const float>(a.act.gscale)[row]) : a.act.gconst;
            sm.col_g[tid] = gs;
        }
        __syncthreads();

        const uint8_t* wq = pf_p<const uint8_t>(w.qs);
        const uint8_t* wsc = pf_p<const uint8_t>(w.scales);
        const size_t stride = K / 2u;
        const size_t sc_stride = K / 16u;
        const uint8_t* xb0 = pf_p<const uint8_t>(a.act.q);
        const uint8_t* xs0 = pf_p<const uint8_t>(a.act.scale);
        constexpr uint32_t CH = 4u; // 64 bytes / 16 bytes
        constexpr uint32_t NA_IT = (BM * CH) / THREADS;
        const uint8_t* wq_row[NA_IT];
        bool wq_ok[NA_IT];
#pragma unroll
        for (uint32_t it = 0u; it < NA_IT; ++it) {
            const uint32_t c = tid + it * THREADS;
            const uint32_t r = c >> 2;
            const uint32_t part = c & 3u;
            const uint32_t wr = sm.a_row[r];
            wq_ok[it] = wr != NONE;
            wq_row[it] = wq_ok[it] ? (wq + static_cast<size_t>(wr) * stride + part * 16u) : wq;
        }
        const uint32_t wsc_wr = tid < BM ? sm.a_row[tid] : NONE;
        const bool wsc_ok = wsc_wr != NONE;
        const uint8_t* wsc_row = wsc_ok ? (wsc + static_cast<size_t>(wsc_wr) * sc_stride) : wsc;
        constexpr uint32_t NB_IT = (BN * CH + THREADS - 1u) / THREADS;
        const uint8_t* xb_row[NB_IT];
        bool xb_ok[NB_IT];
#pragma unroll
        for (uint32_t it = 0u; it < NB_IT; ++it) {
            const uint32_t c = tid + it * THREADS;
            if ((BN * CH) % THREADS == 0u || c < BN * CH) {
                const uint32_t r = c >> 2;
                const uint32_t part = c & 3u;
                const uint32_t row = direct_col ? (r < n_col ? col0 + r : NONE) : sm.col_row[r];
                xb_ok[it] = row != NONE;
                xb_row[it] = xb_ok[it] ? (xb0 + static_cast<size_t>(row) * stride + part * 16u) : xb0;
            } else {
                xb_ok[it] = false;
                xb_row[it] = xb0;
            }
        }
        const uint32_t xs_raw = tid < BN ? (direct_col ? (tid < n_col ? col0 + tid : NONE) : sm.col_row[tid]) : NONE;
        const bool xs_ok = xs_raw != NONE;
        const uint8_t* xs_row = xs_ok ? (xs0 + static_cast<size_t>(xs_raw) * sc_stride) : xs0;

        auto load = [&](uint32_t st, uint32_t kt) {
            const uint32_t k0 = kt * BK128;
            const uint32_t k0_b = k0 / 2u;
            const uint32_t k0_s = k0 / 16u;
#pragma unroll
            for (uint32_t it = 0u; it < NA_IT; ++it) {
                const uint32_t c = tid + it * THREADS;
                const uint32_t r = c >> 2;
                const uint32_t part = c & 3u;
                const bool ok = wq_ok[it];
                const uint8_t* src = ok ? wq_row[it] + k0_b : wq;
                pfa::cp16(&sm.a[st][r][(part ^ ((r >> 1) & 3u)) * 16u], src, ok);
            }
            if (tid < BM) {
                const uint8_t* src = wsc_ok ? wsc_row + k0_s : wsc;
                pfa::cp8(&sm.as[st][tid][0], src, wsc_ok);
            }
#pragma unroll
            for (uint32_t it = 0u; it < NB_IT; ++it) {
                const uint32_t c = tid + it * THREADS;
                if ((BN * CH) % THREADS == 0u || c < BN * CH) {
                    const uint32_t r = c >> 2;
                    const uint32_t part = c & 3u;
                    const bool ok = xb_ok[it];
                    const uint8_t* src = ok ? xb_row[it] + k0_b : xb0;
                    pfa::cp16(&sm.b[st][r][(part ^ ((r >> 1) & 3u)) * 16u], src, ok);
                }
            }
            if (tid < BN) {
                const uint8_t* src = xs_ok ? xs_row + k0_s : xs0;
                pfa::cp8(&sm.bs[st][tid][0], src, xs_ok);
            }
        };

        float acc[2][NT][4];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) acc[i][j][e] = 0.0f;
            }
        }

        const uint32_t KT = K / BK128;
        uint32_t kt0 = 0u;
        uint32_t kt1 = KT;
        if (!moe && gridDim.z > 1u) {
            const uint32_t per = (KT + gridDim.z - 1u) / gridDim.z;
            kt0 = min(KT, blockIdx.z * per);
            kt1 = min(KT, kt0 + per);
        }
        const uint32_t nk = kt1 - kt0;

        auto compute = [&](uint32_t st) {
#pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t af[2][4];
                uint32_t sfa[2];
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    const uint32_t ra = wm * 32u + i * 16u;
                    const uint32_t r = ra + (lane & 15u);
                    const uint32_t ch = (ks * 2u + (lane >> 4)) ^ ((r >> 1) & 3u);
                    pfa::ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm.a[st][r][ch * 16u]);
                    sfa[i] = sm.as[st][ra + g + (((lane ^ fp4_swap) & 1u) << 3)][ks];
                }
                uint32_t bf[NT][2];
#pragma unroll
                for (uint32_t j = 0u; j < NT; j += 2u) {
                    const uint32_t col = wn * WN + j * 8u + (lane >> 4) * 8u + (lane & 7u);
                    const uint32_t ch = (ks * 2u + ((lane >> 3) & 1u)) ^ ((col >> 1) & 3u);
                    pfa::ldsm4(bf[j][0], bf[j][1], bf[j + 1u][0], bf[j + 1u][1], &sm.b[st][col][ch * 16u]);
                }
#pragma unroll
                for (uint32_t j = 0u; j < NT; ++j) {
                    const uint32_t sfb = sm.bs[st][wn * WN + j * 8u + g][ks];
#pragma unroll
                    for (uint32_t i = 0u; i < 2u; ++i) {
                        pfa::omma(acc[i][j], af[i], bf[j][0], bf[j][1], sfa[i], sfb);
                    }
                }
            }
        };

        constexpr uint32_t S = stages_for_f4_k128<BN>();
#pragma unroll
        for (uint32_t s = 0u; s < S - 1u; ++s) {
            if (s < nk) load(s, kt0 + s);
            pfa::commit();
        }
        for (uint32_t i = 0u; i < nk; ++i) {
            pfa::wait<S - 2>();
            __syncthreads();
            const uint32_t nx = i + S - 1u;
            if (nx < nk) load(nx % S, kt0 + nx);
            pfa::commit();
            compute(i % S);
        }
        pfa::wait<0>();

        mm_epilogue<BN, true, EPI, NT>(
            a, pf_mm_smem, sm.a_row, sm.col_g, acc, w, out_ptr, ldo,
            moe, rb, row_base, row_off, n_rows, col0, n_col, ff
        );
        if constexpr (!PERSIST) break;
        __syncthreads();
    }
}

template <uint32_t BN, int EPI, bool PERSIST = false, bool SPLIT_X = true>
__global__ void __launch_bounds__(threads_for<BN>(), (!SPLIT_X && BN == 128u) ? 2 : 1) mm_kernel_bf16(const Ink2PfMmArgs a) {
    constexpr uint32_t THREADS = threads_for<BN>();
    constexpr uint32_t WARPS_N = THREADS / 128u;
    constexpr uint32_t WN = BN / WARPS_N;
    constexpr uint32_t NT = WN / 8u;
    static_assert(NT >= 2u && (NT % 2u) == 0u, "warp tiling");
    constexpr bool SITU = EPI == static_cast<int>(INK2PF_EPI_SITU);

    LOOPY_PDL_ENTRY();
    extern __shared__ __align__(16) uint8_t pf_mm_smem[];
    __shared__ uint32_t pf_mm_task;
    SmemBf16<BN, SPLIT_X>& sm = *reinterpret_cast<SmemBf16<BN, SPLIT_X>*>(pf_mm_smem);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = warp & 3u;
    const uint32_t wn = warp >> 2;

    const bool moe = a.plan != 0u;
    const uint32_t ff = a.rows_per_expert / 2u;
    const uint32_t rblocks = SITU ? ff / INK2PF_SITU_ROWS : (a.rows_per_expert + BM - 1u) / BM;
    const Ink2PfPlan* pl = moe ? pf_p<const Ink2PfPlan>(a.plan) : nullptr;
    const uint32_t total_tasks = PERSIST ? loopy_ld_act(&pl->n_tiles[0]) * rblocks : 1u;
    const bool direct_col = a.gather == 0u;

    while (true) {
        uint32_t rb, row_off, col0, n_col, row_base, n_rows, ldo;
        Ink2PfMat w;
        uint64_t out_ptr;
        if (!mm_pick_task<BN, PERSIST, SITU>(a, pl, moe, ff, rblocks, total_tasks, pf_mm_task,
                rb, row_off, col0, n_col, row_base, n_rows, w, out_ptr, ldo)) {
            if constexpr (PERSIST) break;
            return;
        }
        const uint32_t K = w.n_cols;

        if (tid < BM) {
            uint32_t row;
            bool ok;
            if constexpr (SITU) {
                row = tid < INK2PF_SITU_ROWS ? rb * INK2PF_SITU_ROWS + tid : ff + rb * INK2PF_SITU_ROWS + (tid - INK2PF_SITU_ROWS);
                ok = true;
            } else {
                row = rb * BM + tid;
                ok = row < n_rows;
            }
            sm.a_row[tid] = ok ? row_base + row : NONE;
        }
        if (!direct_col && tid < BN) {
            uint32_t row = NONE;
            if (tid < n_col) {
                row = loopy_ld_act(&pf_p<const uint32_t>(a.gather)[col0 + tid]);
            }
            sm.col_row[tid] = row;
        }
        __syncthreads();

        const __nv_bfloat16* wq = pf_p<const __nv_bfloat16>(w.qs);
        const __nv_bfloat16* xb0 = pf_p<const __nv_bfloat16>(a.act.q);
        const __nv_bfloat16* xb1 = pf_p<const __nv_bfloat16>(a.act.q2);

        auto load = [&](uint32_t st, uint32_t kt) {
            const uint32_t k0 = kt * BK_BF16;
            constexpr uint32_t CH = 4u; // 32 bf16 / 8 bf16 per cp16
#pragma unroll
            for (uint32_t it = 0u; it < (BM * CH) / THREADS; ++it) {
                const uint32_t c = tid + it * THREADS;
                const uint32_t r = c >> 2;
                const uint32_t part = c & 3u;
                const uint32_t wr = sm.a_row[r];
                const bool ok = wr != NONE;
                const __nv_bfloat16* src = ok ? wq + static_cast<size_t>(wr) * K + k0 + part * 8u : wq;
                pfa::cp16(&sm.a[st][r][(part ^ ((r >> 1) & 3u)) * 8u], src, ok);
            }
#pragma unroll
            for (uint32_t p = 0u; p < (SPLIT_X ? 2u : 1u); ++p) {
                const __nv_bfloat16* xb = (p == 0u) ? xb0 : xb1;
#pragma unroll
                for (uint32_t it = 0u; it < (BN * CH + THREADS - 1u) / THREADS; ++it) {
                    const uint32_t c = tid + it * THREADS;
                    if ((BN * CH) % THREADS == 0u || c < BN * CH) {
                        const uint32_t r = c >> 2;
                        const uint32_t part = c & 3u;
                        const uint32_t row = direct_col ? (r < n_col ? col0 + r : NONE) : sm.col_row[r];
                        const bool ok = row != NONE;
                        const __nv_bfloat16* src = ok ? xb + static_cast<size_t>(row) * K + k0 + part * 8u : xb;
                        pfa::cp16(&sm.b[st][p][r][(part ^ ((r >> 1) & 3u)) * 8u], src, ok);
                    }
                }
            }
        };

        float acc[2][NT][4];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) acc[i][j][e] = 0.0f;
            }
        }

        const uint32_t KT = K / BK_BF16;
        uint32_t kt0 = 0u;
        uint32_t kt1 = KT;
        if (!moe && gridDim.z > 1u) {
            const uint32_t per = (KT + gridDim.z - 1u) / gridDim.z;
            kt0 = min(KT, blockIdx.z * per);
            kt1 = min(KT, kt0 + per);
        }
        const uint32_t nk = kt1 - kt0;

        auto compute = [&](uint32_t st) {
#pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t af[2][4];
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    const uint32_t ra = wm * 32u + i * 16u;
                    const uint32_t r = ra + (lane & 15u);
                    const uint32_t ch = (ks * 2u + (lane >> 4)) ^ ((r >> 1) & 3u);
                    pfa::ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm.a[st][r][ch * 8u]);
                }
                uint32_t bh[NT][2];
                uint32_t bl[NT][2];
#pragma unroll
                for (uint32_t j = 0u; j < NT; j += 2u) {
                    const uint32_t col = wn * WN + j * 8u + (lane >> 4) * 8u + (lane & 7u);
                    const uint32_t ch = (ks * 2u + ((lane >> 3) & 1u)) ^ ((col >> 1) & 3u);
                    pfa::ldsm4(bh[j][0], bh[j][1], bh[j + 1u][0], bh[j + 1u][1], &sm.b[st][0][col][ch * 8u]);
                    if constexpr (SPLIT_X) {
                        pfa::ldsm4(bl[j][0], bl[j][1], bl[j + 1u][0], bl[j + 1u][1], &sm.b[st][1][col][ch * 8u]);
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < NT; ++j) {
#pragma unroll
                    for (uint32_t i = 0u; i < 2u; ++i) {
                        pfa::hmma_bf16(acc[i][j], af[i], bh[j][0], bh[j][1]);
                        if constexpr (SPLIT_X) {
                            pfa::hmma_bf16(acc[i][j], af[i], bl[j][0], bl[j][1]);
                        }
                    }
                }
            }
        };

#pragma unroll
        for (uint32_t s = 0u; s < STAGES_BF16 - 1u; ++s) {
            if (s < nk) load(s, kt0 + s);
            pfa::commit();
        }
        for (uint32_t i = 0u; i < nk; ++i) {
            pfa::wait<STAGES_BF16 - 2>();
            __syncthreads();
            const uint32_t nx = i + STAGES_BF16 - 1u;
            if (nx < nk) load(nx % STAGES_BF16, kt0 + nx);
            pfa::commit();
            compute(i % STAGES_BF16);
        }
        pfa::wait<0>();

        mm_epilogue<BN, false, EPI, NT>(
            a, pf_mm_smem, sm.a_row, nullptr, acc, w, out_ptr, ldo,
            moe, rb, row_base, row_off, n_rows, col0, n_col, ff
        );
        if constexpr (!PERSIST) break;
        __syncthreads();
    }
}

// Sums the split-K partials of a dense GEMM in split order and applies the row scales.
__global__ void __launch_bounds__(256) splitk_reduce_kernel(const Ink2PfMmArgs a, uint32_t splits, uint32_t r_tot) {
    LOOPY_PDL_ENTRY();
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(a.n_tok) * r_tot) return;
    const uint32_t col = static_cast<uint32_t>(idx / r_tot);
    const uint32_t gr = static_cast<uint32_t>(idx - static_cast<size_t>(col) * r_tot);
    const float* part = pf_p<const float>(a.part);
    float s = 0.0f;
    for (uint32_t z = 0u; z < splits; ++z) {
        s += loopy_ld_act(&part[(static_cast<size_t>(z) * a.n_tok + col) * r_tot + gr]);
    }
    uint32_t r = gr;
    bool done = false;
#pragma unroll
    for (uint32_t i = 0u; i < INK2PF_MAX_SEGS; ++i) {
        if (!done && i < a.n_seg) {
            const uint32_t nr = a.seg[i].w.n_rows;
            if (r < nr) {
                const float* rsc = pf_p<const float>(a.seg[i].w.row_scale);
                const float rs = rsc != nullptr ? pf_ldw(&rsc[r]) : 1.0f;
                pf_p<float>(a.seg[i].out)[static_cast<size_t>(col) * a.seg[i].ldo + r] = s * rs;
                done = true;
            } else {
                r -= nr;
            }
        }
    }
}

} // namespace pfx

// ---------------------------------------------------------------------------
// BF16 GEMM (router, loop controllers)
// ---------------------------------------------------------------------------

namespace pfb {

constexpr uint32_t BM = 64;
constexpr uint32_t BN = 64;
constexpr uint32_t BK = 32;
constexpr uint32_t STAGES = 2;
constexpr uint32_t THREADS = 128;
constexpr uint32_t LDR = BK + 8u; // [m][k] or [n][k] rows, 80 bytes
constexpr uint32_t LDT = BM + 8u; // [k][m] rows, 144 bytes
constexpr uint32_t A_ELEMS = (BM * LDR > BK * LDT) ? BM * LDR : BK * LDT;

template <bool DUAL, bool F32W, bool SPLIT_X, uint32_t BN_T = BN>
struct Smem {
    __nv_bfloat16 a[STAGES][DUAL ? 2 : 1][F32W ? 2 : 1][A_ELEMS]; // [matrix][hi, lo]
    __nv_bfloat16 x[STAGES][SPLIT_X ? 2 : 1][BN_T * LDR];          // [hi, lo]
};

__device__ __forceinline__ void split_bf16(float v, __nv_bfloat16& hi, __nv_bfloat16& lo) {
    hi = __float2bfloat16_rn(v);
    lo = __float2bfloat16_rn(__fsub_rn(v, __bfloat162float(hi)));
}

template <bool TRANS, bool F32W, uint32_t EPI, bool SPLIT_X, uint32_t BN_T = BN>
__device__ __forceinline__ void bgemm_body(const Ink2PfBgemmArgs& a, uint32_t z_split, uint32_t n_splits) {
    static_assert(BN_T == 16u || BN_T == 32u || BN_T == 64u, "BN_T");
    constexpr bool DUAL = EPI == INK2PF_BEPI_CTRL;
    constexpr uint32_t NMAT = DUAL ? 2u : 1u;
    constexpr uint32_t WARPS_N = (BN_T == 64u) ? 2u : 1u;
    constexpr uint32_t WARPS_M = 4u / WARPS_N;
    constexpr uint32_t MI = 4u / WARPS_M;
    constexpr uint32_t NJ = (BN_T / WARPS_N) / 8u;
    extern __shared__ __align__(16) uint8_t pf_bg_smem[];
    Smem<DUAL, F32W, SPLIT_X, BN_T>& sm = *reinterpret_cast<Smem<DUAL, F32W, SPLIT_X, BN_T>*>(pf_bg_smem);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = (WARPS_N == 1u) ? warp : (warp & 1u);
    const uint32_t wn = (WARPS_N == 1u) ? 0u : (warp >> 1);
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t M = a.m;
    const uint32_t K = a.k;
    const uint32_t N = a.n_tok;
    const uint32_t LDX = a.ldx != 0u ? a.ldx : K;
    const uint32_t m0 = blockIdx.x * BM;
    const uint32_t n0 = blockIdx.y * BN_T;
    const uint64_t wsrc[2] = {a.w.qs, a.w2.qs};

    auto load = [&](uint32_t st, uint32_t kt) {
        const uint32_t k0 = kt * BK;
#pragma unroll
        for (uint32_t mat = 0u; mat < NMAT; ++mat) {
            if constexpr (!F32W) {
                const __nv_bfloat16* w = pf_p<const __nv_bfloat16>(wsrc[mat]);
#pragma unroll
                for (uint32_t it = 0u; it < 2u; ++it) {
                    const uint32_t c = tid + it * THREADS;
                    if constexpr (!TRANS) {
                        const uint32_t r = c >> 2;
                        const uint32_t part = c & 3u;
                        const uint32_t m = m0 + r;
                        const bool ok = m < M && k0 + part * 8u + 8u <= K;
                        const __nv_bfloat16* src = ok ? w + static_cast<size_t>(m) * K + k0 + part * 8u : w;
                        pfa::cp16(&sm.a[st][mat][0][r * LDR + part * 8u], src, ok);
                    } else {
                        const uint32_t kr = c >> 3;
                        const uint32_t part = c & 7u;
                        const uint32_t m = m0 + part * 8u;
                        const bool ok = m < M && k0 + kr < K;
                        const __nv_bfloat16* src = ok ? w + static_cast<size_t>(k0 + kr) * M + m : w;
                        pfa::cp16(&sm.a[st][mat][0][kr * LDT + part * 8u], src, ok);
                    }
                }
            } else {
                const float* w = pf_p<const float>(wsrc[mat]);
#pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    const uint32_t c = tid + it * THREADS;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    uint32_t dst;
                    if constexpr (!TRANS) {
                        const uint32_t r = c >> 3;
                        const uint32_t part = c & 7u;
                        const uint32_t m = m0 + r;
                        if (m < M && k0 + part * 4u + 4u <= K) {
                            v = pf_ldw(reinterpret_cast<const float4*>(w + static_cast<size_t>(m) * K + k0 + part * 4u));
                        }
                        dst = r * LDR + part * 4u;
                    } else {
                        const uint32_t kr = c >> 4;
                        const uint32_t part = c & 15u;
                        const uint32_t m = m0 + part * 4u;
                        if (m < M && k0 + kr < K) v = pf_ldw(reinterpret_cast<const float4*>(w + static_cast<size_t>(k0 + kr) * M + m));
                        dst = kr * LDT + part * 4u;
                    }
                    const float vs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        split_bf16(vs[e], sm.a[st][mat][0][dst + e], sm.a[st][mat][1][dst + e]);
                    }
                }
            }
        }
        const __nv_bfloat16* xp[2] = {pf_p<const __nv_bfloat16>(a.x_hi), pf_p<const __nv_bfloat16>(a.x_lo)};
        constexpr uint32_t X_CHUNKS = BN_T * 4u;
        constexpr uint32_t TOTAL_X = (SPLIT_X ? 2u : 1u) * X_CHUNKS;
        constexpr uint32_t NX_IT = (TOTAL_X + THREADS - 1u) / THREADS;
#pragma unroll
        for (uint32_t it = 0u; it < NX_IT; ++it) {
            const uint32_t c = tid + it * THREADS;
            if ((TOTAL_X % THREADS) == 0u || c < TOTAL_X) {
                const uint32_t p = SPLIT_X ? (c / X_CHUNKS) : 0u;
                const uint32_t cc = c % X_CHUNKS;
                const uint32_t r = cc >> 2;
                const uint32_t part = cc & 3u;
                const uint32_t n = n0 + r;
                const bool ok = n < N && k0 + part * 8u < LDX;
                const __nv_bfloat16* src = ok ? xp[p] + static_cast<size_t>(n) * LDX + k0 + part * 8u : xp[p];
                pfa::cp16(&sm.x[st][p][r * LDR + part * 8u], src, ok);
            }
        }
    };

    float acc[NMAT][MI][NJ][4];
#pragma unroll
    for (uint32_t mat = 0u; mat < NMAT; ++mat) {
#pragma unroll
        for (uint32_t i = 0u; i < MI; ++i) {
#pragma unroll
            for (uint32_t j = 0u; j < NJ; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) acc[mat][i][j][e] = 0.0f;
            }
        }
    }

    const uint32_t KT = (K + BK - 1u) / BK;
    uint32_t kt0 = 0u;
    uint32_t kt1 = KT;
    if (n_splits > 1u) {
        const uint32_t per = (KT + n_splits - 1u) / n_splits;
        kt0 = min(KT, z_split * per);
        kt1 = min(KT, kt0 + per);
    }
    const uint32_t nk = kt1 - kt0;

    auto compute = [&](uint32_t st) {
#pragma unroll
        for (uint32_t kk = 0u; kk < BK; kk += 16u) {
            uint32_t bh[NJ][2];
            uint32_t bl[NJ][2];
#pragma unroll
            for (uint32_t j = 0u; j < NJ; j += 2u) {
                const uint32_t n = wn * (NJ * 8u) + j * 8u + (lane & 7u) + (lane >> 4) * 8u;
                const uint32_t k = kk + ((lane >> 3) & 1u) * 8u;
                pfa::ldsm4(bh[j][0], bh[j][1], bh[j + 1u][0], bh[j + 1u][1], &sm.x[st][0][n * LDR + k]);
                if constexpr (SPLIT_X) {
                    pfa::ldsm4(bl[j][0], bl[j][1], bl[j + 1u][0], bl[j + 1u][1], &sm.x[st][1][n * LDR + k]);
                }
            }
#pragma unroll
            for (uint32_t mat = 0u; mat < NMAT; ++mat) {
#pragma unroll
                for (uint32_t i = 0u; i < MI; ++i) {
                    uint32_t ah[4];
                    uint32_t al[4];
                    const uint32_t mb = wm * (MI * 16u) + i * 16u;
                    if constexpr (!TRANS) {
                        const uint32_t off = (mb + (lane & 15u)) * LDR + kk + (lane >> 4) * 8u;
                        pfa::ldsm4(ah[0], ah[1], ah[2], ah[3], &sm.a[st][mat][0][off]);
                        if constexpr (F32W) pfa::ldsm4(al[0], al[1], al[2], al[3], &sm.a[st][mat][1][off]);
                    } else {
                        const uint32_t q = lane >> 3;
                        const uint32_t off = (kk + (lane & 7u) + ((q >> 1) & 1u) * 8u) * LDT + mb + (q & 1u) * 8u;
                        pfa::ldsm4t(ah[0], ah[1], ah[2], ah[3], &sm.a[st][mat][0][off]);
                        if constexpr (F32W) pfa::ldsm4t(al[0], al[1], al[2], al[3], &sm.a[st][mat][1][off]);
                    }
#pragma unroll
                    for (uint32_t j = 0u; j < NJ; ++j) {
                        pfa::hmma_bf16(acc[mat][i][j], ah, bh[j][0], bh[j][1]);
                        if constexpr (SPLIT_X) {
                            pfa::hmma_bf16(acc[mat][i][j], ah, bl[j][0], bl[j][1]);
                        }
                        if constexpr (F32W) pfa::hmma_bf16(acc[mat][i][j], al, bh[j][0], bh[j][1]);
                    }
                }
            }
        }
    };

    if (nk > 0u) load(0u, kt0);
    pfa::commit();
    for (uint32_t i = 0u; i < nk; ++i) {
        pfa::wait<0>();
        __syncthreads();
        if (i + 1u < nk) load((i + 1u) & 1u, kt0 + i + 1u);
        pfa::commit();
        compute(i & 1u);
    }

    const bool split = n_splits > 1u;
    const float* rs0 = pf_p<const float>(a.w.row_scale);
    const float* rs1 = pf_p<const float>(a.w2.row_scale);
#pragma unroll
    for (uint32_t i = 0u; i < MI; ++i) {
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t m = m0 + wm * (MI * 16u) + i * 16u + g + 8u * h;
            if (m >= M) continue;
            const float r0 = rs0 != nullptr ? pf_ldw(&rs0[m]) : 1.0f;
#pragma unroll
            for (uint32_t j = 0u; j < NJ; ++j) {
#pragma unroll
                for (uint32_t e = 0u; e < 2u; ++e) {
                    const uint32_t n = n0 + wn * (NJ * 8u) + j * 8u + tig * 2u + e;
                    if (n >= N) continue;
                    const float v = acc[0][i][j][2u * h + e];
                    const size_t o = static_cast<size_t>(n) * M + m;
                    if (split) {
                        pf_p<float>(a.part)[static_cast<size_t>(z_split) * N * M + o] = v;
                    } else if constexpr (EPI == INK2PF_BEPI_STORE) {
                        pf_p<float>(a.out)[static_cast<size_t>(n) * a.ldo + m] = v * r0;
                    } else if constexpr (EPI == INK2PF_BEPI_SPLIT) {
                        const uint32_t os = n * a.ldo + m;
                        if (a.out_lo != 0u) {
                            split_bf16(v * r0, pf_p<__nv_bfloat16>(a.out)[os], pf_p<__nv_bfloat16>(a.out_lo)[os]);
                        } else {
                            pf_p<__nv_bfloat16>(a.out)[os] = __float2bfloat16_rn(v * r0);
                        }
                    } else {
                        const float r1 = rs1 != nullptr ? pf_ldw(&rs1[m]) : 1.0f;
                        const float ag = v * r0;
                        const float af = acc[DUAL ? 1 : 0][i][j][2u * h + e] * r1;
                        const float cv = loopy_ld_act(&pf_p<const float>(a.cur)[o]);
                        const float mv = loopy_ld_act(&pf_p<const float>(a.msg)[o]);
                        pf_p<float>(a.out)[o] = (cv - tanhf(af) * cv) + tanhf(ag) * mv;
                    }
                }
            }
        }
    }
}

template <bool TRANS, bool F32W, uint32_t EPI, bool SPLIT_X = true, uint32_t BN_T = BN>
__global__ void __launch_bounds__(THREADS) bgemm_kernel(const Ink2PfBgemmArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t z = (EPI == INK2PF_BEPI_CTRL) ? 0u : blockIdx.z;
    const uint32_t nz = (EPI == INK2PF_BEPI_CTRL) ? 1u : gridDim.z;
    bgemm_body<TRANS, F32W, EPI, SPLIT_X, BN_T>(a, z, nz);
}

__device__ __forceinline__ Ink2PfBgemmArgs ctrl_down_args(const Ink2PfCtrlBatchArgs& b, uint32_t c, uint32_t splits) {
    Ink2PfBgemmArgs a = {};
    const size_t in_stride = static_cast<size_t>(b.n_tok) * (2u * b.d) * sizeof(__nv_bfloat16);
    const size_t g_stride = static_cast<size_t>(b.n_tok) * b.ldx * sizeof(__nv_bfloat16);
    const size_t part_stride = static_cast<size_t>(splits) * b.n_tok * b.m_rank * sizeof(float);
    a.w = b.down[c];
    a.x_hi = b.bf_ctrl_hi + static_cast<uint64_t>(c) * in_stride;
    a.x_lo = b.bf_ctrl_lo != 0u ? (b.bf_ctrl_lo + static_cast<uint64_t>(c) * in_stride) : 0u;
    a.out = b.bf_g_hi + static_cast<uint64_t>(c) * g_stride;
    a.out_lo = b.bf_g_lo != 0u ? (b.bf_g_lo + static_cast<uint64_t>(c) * g_stride) : 0u;
    a.part = b.part + static_cast<uint64_t>(c) * part_stride;
    a.part_cap = b.part_cap;
    a.trans = 0u;
    a.m = b.m_rank;
    a.k = 2u * b.d;
    a.n_tok = b.n_tok;
    a.ldo = b.ldx;
    a.epi = INK2PF_BEPI_SPLIT;
    a.sm_count = b.sm_count;
    a.ldx = 0u;
    return a;
}

template <bool F32W, bool SPLIT_X, uint32_t BN_T = BN>
__global__ void __launch_bounds__(THREADS) bgemm_batch_down_kernel(const Ink2PfCtrlBatchArgs b, uint32_t splits) {
    LOOPY_PDL_ENTRY();
    const uint32_t split_idx = blockIdx.z / b.n_ctrl;
    const uint32_t c = blockIdx.z - split_idx * b.n_ctrl;
    const Ink2PfBgemmArgs a = ctrl_down_args(b, c, splits);
    bgemm_body<false, F32W, INK2PF_BEPI_SPLIT, SPLIT_X, BN_T>(a, split_idx, splits);
}

template <bool F32W, bool SPLIT_X, uint32_t BN_T = BN>
__global__ void __launch_bounds__(THREADS) bgemm_batch_apply_kernel(const Ink2PfCtrlBatchArgs b) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.z;
    const size_t g_stride = static_cast<size_t>(b.n_tok) * b.ldx * sizeof(__nv_bfloat16);
    Ink2PfBgemmArgs a = {};
    a.w = b.gain_t[c];
    a.w2 = b.forget_t[c];
    a.x_hi = b.bf_g_hi + static_cast<uint64_t>(c) * g_stride;
    a.x_lo = b.bf_g_lo != 0u ? (b.bf_g_lo + static_cast<uint64_t>(c) * g_stride) : 0u;
    a.out = b.out[c];
    a.cur = b.cur[c];
    a.msg = b.msg[c];
    a.trans = 1u;
    a.m = b.d;
    a.k = b.m_rank;
    a.n_tok = b.n_tok;
    a.ldo = b.d;
    a.epi = INK2PF_BEPI_CTRL;
    a.sm_count = b.sm_count;
    a.ldx = b.ldx;
    bgemm_body<true, F32W, INK2PF_BEPI_CTRL, SPLIT_X, BN_T>(a, 0u, 1u);
}

// Sums split-K partials in split order, then the STORE or SPLIT epilogue.
__global__ void __launch_bounds__(256) bgemm_reduce_kernel(const Ink2PfBgemmArgs a, uint32_t splits) {
    LOOPY_PDL_ENTRY();
    const size_t total = static_cast<size_t>(a.n_tok) * a.m;
    const size_t o = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (o >= total) return;
    const float* part = pf_p<const float>(a.part);
    float s = 0.0f;
    for (uint32_t z = 0u; z < splits; ++z) s += loopy_ld_act(&part[z * total + o]);
    const uint32_t n = static_cast<uint32_t>(o / a.m);
    const uint32_t m = static_cast<uint32_t>(o - static_cast<size_t>(n) * a.m);
    const float* rs0 = pf_p<const float>(a.w.row_scale);
    const float v = s * (rs0 != nullptr ? pf_ldw(&rs0[m]) : 1.0f);
    const size_t od = static_cast<size_t>(n) * a.ldo + m;
    if (a.epi == INK2PF_BEPI_STORE) {
        pf_p<float>(a.out)[od] = v;
    } else if (a.out_lo != 0u) {
        split_bf16(v, pf_p<__nv_bfloat16>(a.out)[od], pf_p<__nv_bfloat16>(a.out_lo)[od]);
    } else {
        pf_p<__nv_bfloat16>(a.out)[od] = __float2bfloat16_rn(v);
    }
}

__global__ void __launch_bounds__(256) bgemm_batch_down_reduce_kernel(const Ink2PfCtrlBatchArgs b, uint32_t splits) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.y;
    const size_t total = static_cast<size_t>(b.n_tok) * b.m_rank;
    const size_t o = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (o >= total) return;
    const Ink2PfBgemmArgs a = ctrl_down_args(b, c, splits);
    const float* part = pf_p<const float>(a.part);
    float s = 0.0f;
    for (uint32_t z = 0u; z < splits; ++z) s += loopy_ld_act(&part[z * total + o]);
    const uint32_t n = static_cast<uint32_t>(o / a.m);
    const uint32_t m = static_cast<uint32_t>(o - static_cast<size_t>(n) * a.m);
    const float* rs0 = pf_p<const float>(a.w.row_scale);
    const float v = s * (rs0 != nullptr ? pf_ldw(&rs0[m]) : 1.0f);
    const size_t od = static_cast<size_t>(n) * a.ldo + m;
    if (a.out_lo != 0u) {
        split_bf16(v, pf_p<__nv_bfloat16>(a.out)[od], pf_p<__nv_bfloat16>(a.out_lo)[od]);
    } else {
        pf_p<__nv_bfloat16>(a.out)[od] = __float2bfloat16_rn(v);
    }
}

} // namespace pfb
