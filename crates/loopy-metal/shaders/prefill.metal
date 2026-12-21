// Batched prompt prefill kernels using simdgroup_half8x8 hardware matrix multiply
// + grouped MoE prefill kernels for Gemma 4.
// Expects common.metal and quant.metal prepended at compile time.

struct PrefillGemmParams {
    uint n_tok;
    uint n_rows;
    uint n_cols;
    uint _pad;
};

// Dequantize 8 elements for sub-lane `sub` (0..3) of one quantized row at `k_base` into `dst` (32-elem block start).
inline void dequant_one_row_sub8(
    uint qtype,
    device const uchar* row_ptr,
    uint n_cols,
    uint k_base,
    uint sub,
    threadgroup half* dst)
{
    if (k_base >= n_cols) {
        *(threadgroup half4*)(dst + sub * 8u)      = half4(0.0h);
        *(threadgroup half4*)(dst + sub * 8u + 4u) = half4(0.0h);
        return;
    }

    if (qtype == GGML_TYPE_Q4_0) {
        uint b = k_base >> 5;
        device const ushort* u = (device const ushort*)(row_ptr + b * 18u);
        half d = as_type<half>(u[0]);
        uint v = uint(u[1u + 2u * sub]) | (uint(u[2u + 2u * sub]) << 16);
        half4 lo = (half4(v & 0xFu, (v >> 8) & 0xFu, (v >> 16) & 0xFu, (v >> 24) & 0xFu) - 8.0h) * d;
        half4 hi = (half4((v >> 4) & 0xFu, (v >> 12) & 0xFu, (v >> 20) & 0xFu, (v >> 28) & 0xFu) - 8.0h) * d;
        *(threadgroup half4*)(dst + sub * 4u)       = lo;
        *(threadgroup half4*)(dst + 16u + sub * 4u) = hi;
    } else if (qtype == GGML_TYPE_Q8_0) {
        uint b = k_base >> 5;
        device const ushort* u = (device const ushort*)(row_ptr + b * 34u);
        half d = as_type<half>(u[0]);
        uint qoff = 1u + 4u * sub;
        char2 c0 = as_type<char2>(u[qoff + 0u]);
        char2 c1 = as_type<char2>(u[qoff + 1u]);
        char2 c2 = as_type<char2>(u[qoff + 2u]);
        char2 c3 = as_type<char2>(u[qoff + 3u]);
        *(threadgroup half4*)(dst + sub * 8u)      = half4(c0.x, c0.y, c1.x, c1.y) * d;
        *(threadgroup half4*)(dst + sub * 8u + 4u) = half4(c2.x, c2.y, c3.x, c3.y) * d;
    } else if (qtype == GGML_TYPE_Q4_K) {
        uint b = k_base >> 8;
        uint k_in_blk = k_base & 255u;
        uint chunk = k_in_blk >> 6;
        uint is = k_in_blk >> 5;
        uint is_hi = is & 1u;
        device const uchar* blk = row_ptr + b * 144u;
        float d = float(as_type<half>(*(device const ushort*)(blk)));
        float dmin = float(as_type<half>(*(device const ushort*)(blk + 2u)));
        uchar sc_u, m_u;
        get_scale_min_k4(is, blk + 4u, sc_u, m_u);
        float d_sc = d * float(sc_u);
        float d_m  = dmin * float(m_u);
        device const ushort* qsp = (device const ushort*)(blk + 16u + chunk * 32u + sub * 8u);
        uint v0 = uint(qsp[0]) | (uint(qsp[1]) << 16);
        uint v1 = uint(qsp[2]) | (uint(qsp[3]) << 16);
        uint sh = is_hi ? 4u : 0u;
        half4 h0 = half4(
            half(d_sc * float((v0 >> (0u  + sh)) & 0xFu) - d_m),
            half(d_sc * float((v0 >> (8u  + sh)) & 0xFu) - d_m),
            half(d_sc * float((v0 >> (16u + sh)) & 0xFu) - d_m),
            half(d_sc * float((v0 >> (24u + sh)) & 0xFu) - d_m));
        half4 h1 = half4(
            half(d_sc * float((v1 >> (0u  + sh)) & 0xFu) - d_m),
            half(d_sc * float((v1 >> (8u  + sh)) & 0xFu) - d_m),
            half(d_sc * float((v1 >> (16u + sh)) & 0xFu) - d_m),
            half(d_sc * float((v1 >> (24u + sh)) & 0xFu) - d_m));
        *(threadgroup half4*)(dst + sub * 8u)      = h0;
        *(threadgroup half4*)(dst + sub * 8u + 4u) = h1;
    } else if (qtype == GGML_TYPE_Q2_K) {
        uint b = k_base >> 8;
        uint k_in_blk = k_base & 255u;
        uint h = k_in_blk >> 7;
        uint g = (k_in_blk >> 5) & 3u;
        uint is_hi = sub >> 1;
        device const uchar* blk = row_ptr + b * 84u;
        float d = float(as_type<half>(*(device const ushort*)(blk + 80u)));
        float dmin = float(as_type<half>(*(device const ushort*)(blk + 82u)));
        uchar sc = blk[h * 8u + g * 2u + is_hi];
        float dl = d * float(sc & 0x0Fu);
        float ml = dmin * float(sc >> 4);
        uint sh = g * 2u;
        uint l_off = sub * 8u;
        device const uchar* qp = blk + 16u + h * 32u + l_off;
        for (uint j = 0u; j < 8u; ++j) {
            dst[l_off + j] = half(dl * float((qp[j] >> sh) & 3u) - ml);
        }
    } else if (qtype == GGML_TYPE_Q3_K) {
        uint b = k_base >> 8;
        uint k_in_blk = k_base & 255u;
        uint h = k_in_blk >> 7;
        uint g = (k_in_blk >> 5) & 3u;
        uint is_hi = sub >> 1;
        device const uchar* blk = row_ptr + b * 110u;
        uint a_word = load_u32_from_u16((device const ushort*)(blk + 96u + ((g >= 2u) ? 4u : 0u)));
        uint tmp_w  = load_u32_from_u16((device const ushort*)(blk + 104u));
        uint word = ((a_word >> (h * 4u)) & 0x0F0F0F0Fu)
                  | (((tmp_w >> (h * 4u + ((g >= 2u) ? 2u : 0u))) & 0x03030303u) << 4);
        int sc = int((word >> (((g & 1u) * 2u + is_hi) * 8u)) & 0x3Fu) - 32;
        float dl = float(as_type<half>(*(device const ushort*)(blk + 108u))) * float(sc);
        uint sh = g * 2u;
        uchar m = uchar(1u << (h * 4u + g));
        uint l_off = sub * 8u;
        device const uchar* hmp = blk + l_off;
        device const uchar* qp  = blk + 32u + h * 32u + l_off;
        for (uint j = 0u; j < 8u; ++j) {
            int v = int((qp[j] >> sh) & 3u) - (((hmp[j] & m) != 0u) ? 0 : 4);
            dst[l_off + j] = half(dl * float(v));
        }
    } else if (qtype == GGML_TYPE_Q6_K) {
        uint b = k_base >> 8;
        uint k_in_blk = k_base & 255u;
        uint h_idx = k_in_blk >> 7;
        uint q_quad = (k_in_blk >> 5) & 3u;
        uint l_base = sub * 8u;
        uint is = sub >> 1;
        device const uchar* blk = row_ptr + b * 210u;
        float d = float(as_type<half>(*(device const ushort*)(blk + 208u)));
        float sc = float(as_type<char>(blk[192u + h_idx * 8u + is + q_quad * 2u]));
        float ds = d * sc;
        device const uchar* qlp = blk + h_idx * 64u + (q_quad & 1u) * 32u + l_base;
        device const uchar* qhp = blk + 128u + h_idx * 32u + l_base;
        uint nib_sh = (q_quad >= 2u) ? 4u : 0u;
        uint qh_sh  = q_quad * 2u;
        for (uint j = 0u; j < 8u; ++j) {
            int qv = int(((qlp[j] >> nib_sh) & 0x0Fu) | (((qhp[j] >> qh_sh) & 3u) << 4)) - 32;
            dst[l_base + j] = half(ds * float(qv));
        }
    } else if (qtype == GGML_TYPE_F16) {
        device const half* hp = (device const half*)row_ptr;
        for (uint j = 0u; j < 8u; ++j) {
            uint col = k_base + sub * 8u + j;
            dst[sub * 8u + j] = (col < n_cols) ? hp[col] : 0.0h;
        }
    } else if (qtype == GGML_TYPE_BF16) {
        device const ushort* bp = (device const ushort*)row_ptr;
        for (uint j = 0u; j < 8u; ++j) {
            uint col = k_base + sub * 8u + j;
            dst[sub * 8u + j] = (col < n_cols) ? half(bf16_to_float(bp[col])) : 0.0h;
        }
    } else {
        device const float* fp = (device const float*)row_ptr;
        for (uint j = 0u; j < 8u; ++j) {
            uint col = k_base + sub * 8u + j;
            dst[sub * 8u + j] = (col < n_cols) ? half(fp[col]) : 0.0h;
        }
    }
}

// Dequantize one 32-element K-tile slice [k_base .. k_base + 32) of 32 weight rows into sW[32 * 32].
// Executed by 128 threads: row_in_tile = tid >> 2 (0..31), sub = tid & 3 (0..3, 8 elems each).
inline void dequant_tile_row32_k32(
    uint qtype,
    device const uchar* W,
    uint n_rows,
    uint n_cols,
    uint row_stride,
    uint rBase,
    uint k_base,
    threadgroup half* sW,
    uint tid)
{
    uint row_in_tile = tid >> 2;
    uint sub = tid & 3u;
    uint r = rBase + row_in_tile;
    threadgroup half* dst = sW + row_in_tile * 32u;

    if (r >= n_rows) {
        *(threadgroup half4*)(dst + sub * 8u)      = half4(0.0h);
        *(threadgroup half4*)(dst + sub * 8u + 4u) = half4(0.0h);
        return;
    }
    dequant_one_row_sub8(qtype, W + r * row_stride, n_cols, k_base, sub, dst);
}

// Dequantize one 64-element K-tile slice [k_base .. k_base + 64) of 64 weight rows into sW[64 * sw_stride].
// Executed by 256 threads: row_in_tile = tid >> 2 (0..63), sub = tid & 3 (0..3, 8 elems per 32-half block).
inline void dequant_tile_row64_k64_stride(
    uint qtype,
    device const uchar* W,
    uint n_rows,
    uint n_cols,
    uint row_stride,
    uint rBase,
    uint k_base,
    threadgroup half* sW,
    uint sw_stride,
    uint tid)
{
    uint row_in_tile = tid >> 2;
    uint sub = tid & 3u;
    uint r = rBase + row_in_tile;
    threadgroup half* dst = sW + row_in_tile * sw_stride;

    if (r >= n_rows) {
        *(threadgroup half4*)(dst + sub * 8u)       = half4(0.0h);
        *(threadgroup half4*)(dst + sub * 8u + 4u)  = half4(0.0h);
        *(threadgroup half4*)(dst + 32u + sub * 8u)      = half4(0.0h);
        *(threadgroup half4*)(dst + 32u + sub * 8u + 4u) = half4(0.0h);
        return;
    }

    device const uchar* row_ptr = W + r * row_stride;
    if (qtype == GGML_TYPE_Q4_0 && (k_base + 64u <= n_cols)) {
        uint b0 = k_base >> 5;
        device const ushort* u0 = (device const ushort*)(row_ptr + b0 * 18u);
        device const ushort* u1 = u0 + 9u;
        half d0 = as_type<half>(u0[0]);
        half d1 = as_type<half>(u1[0]);
        uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
        uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16);
        *(threadgroup half4*)(dst + sub * 4u)       = (half4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu) - 8.0h) * d0;
        *(threadgroup half4*)(dst + 16u + sub * 4u) = (half4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu) - 8.0h) * d0;
        *(threadgroup half4*)(dst + 32u + sub * 4u) = (half4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu) - 8.0h) * d1;
        *(threadgroup half4*)(dst + 48u + sub * 4u) = (half4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu) - 8.0h) * d1;
        return;
    }
    dequant_one_row_sub8(qtype, row_ptr, n_cols, k_base, sub, dst);
    dequant_one_row_sub8(qtype, row_ptr, n_cols, k_base + 32u, sub, dst + 32u);
}

inline void dequant_tile_row64_k64(
    uint qtype,
    device const uchar* W,
    uint n_rows,
    uint n_cols,
    uint row_stride,
    uint rBase,
    uint k_base,
    threadgroup half* sW,
    uint tid)
{
    dequant_tile_row64_k64_stride(qtype, W, n_rows, n_cols, row_stride, rBase, k_base, sW, 64u, tid);
}

// Batched GEMM using simdgroup_half8x8 -> simdgroup_float8x8: Y[n_tok, n_rows] = X[n_tok, n_cols] @ W^T.
// Tile: BM=32, BN=32, BK=32. Grid: (ceil(n_rows/32), ceil(n_tok/32), 1), Threads/TG: (128, 1, 1).
kernel void prefill_gemm(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant PrefillGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid.x * 32u;
    uint tBase = tgid.y * 32u;
    if (rBase >= p.n_rows || tBase >= p.n_tok) return;

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);

    threadgroup half sX[32 * 32];
    threadgroup half sW[32 * 32];
    threadgroup float outTile[32 * 32];

    uint sg_m = sgid >> 1; // 0 or 1 -> M rows [0..16) or [16..32)
    uint sg_n = sgid & 1u; // 0 or 1 -> N cols [0..16) or [16..32)

    simdgroup_float8x8 C[2][2];
    C[0][0] = simdgroup_float8x8(0);
    C[0][1] = simdgroup_float8x8(0);
    C[1][0] = simdgroup_float8x8(0);
    C[1][1] = simdgroup_float8x8(0);

    for (uint k_base = 0u; k_base < p.n_cols; k_base += 32u) {
        // Load X[tBase..+32, k_base..+32] -> sX[32 * 32] (1024 halfs = 8 per thread)
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint tm = idx >> 5;
            uint tk = idx & 31u;
            uint tg_t = tBase + tm;
            uint tg_k = k_base + tk;
            sX[idx] = (tg_t < p.n_tok && tg_k < p.n_cols) ? half(X[tg_t * p.n_cols + tg_k]) : 0.0h;
        }
        dequant_tile_row32_k32(FC_QUANT_TYPE, W, p.n_rows, p.n_cols, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 32u + ks * 8u, 32);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 32u + ks * 8u, 32);
            simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 32u + ks * 8u, 32, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
        }
        if (k_base + 32u < p.n_cols) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(C[0][0], outTile + (sg_m * 16u + 0u) * 32u + sg_n * 16u + 0u, 32);
    simdgroup_store(C[0][1], outTile + (sg_m * 16u + 0u) * 32u + sg_n * 16u + 8u, 32);
    simdgroup_store(C[1][0], outTile + (sg_m * 16u + 8u) * 32u + sg_n * 16u + 0u, 32);
    simdgroup_store(C[1][1], outTile + (sg_m * 16u + 8u) * 32u + sg_n * 16u + 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint tm = idx >> 5;
        uint rn = idx & 31u;
        uint tg_t = tBase + tm;
        uint tg_r = rBase + rn;
        if (tg_t < p.n_tok && tg_r < p.n_rows) {
            Y[tg_t * p.n_rows + tg_r] = outTile[idx];
        }
    }
}

// High-reuse batched GEMM: BM=64, BN=64, BK=64 using 256 threads (8 sgs) & 16 KB aliased TG mem.
// Halves barriers vs BK=32 and loads X/stores Y with coalesced float4! Grid: (ceil(n_rows/64), ceil(n_tok/64), 1).
kernel void prefill_gemm_64x64(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant PrefillGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid.x * 64u;
    uint tBase = tgid.y * 64u;
    if (rBase >= p.n_rows || tBase >= p.n_tok) return;

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);

    threadgroup half sMem[8192]; // 16 KB: holds sX(8KB)+sW(8KB), then aliased to outTile(16KB)
    threadgroup half*  sX = sMem;
    threadgroup half*  sW = sMem + 4096u;
    threadgroup float* outTile = (threadgroup float*)sMem;

    uint sg_m = sgid >> 1; // 0..3 -> 16 M rows each
    uint sg_n = sgid & 1u; // 0..1 -> 32 N cols each

    simdgroup_float8x8 C[2][4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            C[i][j] = simdgroup_float8x8(0);
        }
    }

    for (uint k_base = 0u; k_base < p.n_cols; k_base += 64u) {
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint tk4 = (idx4 & 15u) << 2;
            uint tg_t = tBase + tm;
            uint tg_k = k_base + tk4;
            half4 hx = half4(0.0h);
            if (tg_t < p.n_tok && tg_k < p.n_cols) {
                hx = half4(*(device const float4*)(X + tg_t * p.n_cols + tg_k));
            }
            *(threadgroup half4*)(sX + (tm << 6) + tk4) = hx;
        }
        dequant_tile_row64_k64(FC_QUANT_TYPE, W, p.n_rows, p.n_cols, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[0][2], A0, B2, C[0][2]);
            simdgroup_multiply_accumulate(C[0][3], A0, B3, C[0][3]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_multiply_accumulate(C[1][2], A1, B2, C[1][2]);
            simdgroup_multiply_accumulate(C[1][3], A1, B3, C[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(C[i][j], outTile + (sg_m * 16u + uint(i) * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool aligned_out = ((p.n_rows & 3u) == 0u);
    for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
        uint tm = idx4 >> 4;
        uint rn4 = (idx4 & 15u) << 2;
        uint tg_t = tBase + tm;
        uint tg_r = rBase + rn4;
        if (tg_t < p.n_tok) {
            float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4);
            if (aligned_out && tg_r + 3u < p.n_rows) {
                *(device float4*)(Y + tg_t * p.n_rows + tg_r) = ov;
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    if (tg_r + j < p.n_rows) Y[tg_t * p.n_rows + tg_r + j] = ov[j];
                }
            }
        }
    }
}

// Fast 8-row batched verify GEMM using simdgroup_half8x8 (zero wasted M=8..31 rows for n_tok <= 8).
// Grid: (ceil(n_rows/32), 1, 1), Threads/TG: (128, 1, 1).
kernel void verify_gemm_ntok8(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant PrefillGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid * 32u;
    if (rBase >= p.n_rows) return;
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);

    threadgroup half sX[8 * 32];
    threadgroup half sW[32 * 32];
    threadgroup float outTile[8 * 32];

    simdgroup_float8x8 C = simdgroup_float8x8(0);

    for (uint k_base = 0u; k_base < p.n_cols; k_base += 32u) {
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint tm = idx >> 5;
            uint tk = idx & 31u;
            uint tg_k = k_base + tk;
            sX[idx] = (tm < p.n_tok && tg_k < p.n_cols) ? half(X[tm * p.n_cols + tg_k]) : 0.0h;
        }
        dequant_tile_row32_k32(FC_QUANT_TYPE, W, p.n_rows, p.n_cols, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 A, B;
            simdgroup_load(A, sX + ks * 8u, 32);
            simdgroup_load(B, sW + (sgid * 8u) * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        if (k_base + 32u < p.n_cols) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(C, outTile + sgid * 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < p.n_tok * 32u; idx += 128u) {
        uint tm = idx >> 5;
        uint rn = idx & 31u;
        if (rBase + rn < p.n_rows) {
            Y[tm * p.n_rows + rBase + rn] = outTile[idx];
        }
    }
}

// Fused prefill Gate + Up GEMM + gelu_pytorch_tanh(gate) * up!
// Reuses sX[32 * 32] across both W_gate and W_up.
kernel void prefill_gemm_gu_gelu_mul(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up   [[buffer(1)]],
    device const float* X      [[buffer(2)]],
    device float* inter_out    [[buffer(3)]],
    constant PrefillGemmParams& p [[buffer(4)]], // n_rows = ff_size
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid.x * 32u;
    uint tBase = tgid.y * 32u;
    if (rBase >= p.n_rows || tBase >= p.n_tok) return;
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);

    threadgroup half sX[32 * 32];
    threadgroup half sW[32 * 32];
    threadgroup float outG[32 * 32];
    threadgroup float outU[32 * 32];

    uint sg_m = sgid >> 1;
    uint sg_n = sgid & 1u;

    simdgroup_float8x8 CG[2][2];
    simdgroup_float8x8 CU[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            CG[i][j] = simdgroup_float8x8(0);
            CU[i][j] = simdgroup_float8x8(0);
        }
    }

    for (uint k_base = 0u; k_base < p.n_cols; k_base += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint tm = idx >> 5;
            uint tk = idx & 31u;
            uint tg_t = tBase + tm;
            uint tg_k = k_base + tk;
            sX[idx] = (tg_t < p.n_tok && tg_k < p.n_cols) ? half(X[tg_t * p.n_cols + tg_k]) : 0.0h;
        }
        dequant_tile_row32_k32(FC_QUANT_TYPE, W_gate, p.n_rows, p.n_cols, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 32u + ks * 8u, 32);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 32u + ks * 8u, 32);
            simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CG[0][0], A0, B0, CG[0][0]);
            simdgroup_multiply_accumulate(CG[0][1], A0, B1, CG[0][1]);
            simdgroup_multiply_accumulate(CG[1][0], A1, B0, CG[1][0]);
            simdgroup_multiply_accumulate(CG[1][1], A1, B1, CG[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_tile_row32_k32(FC_QUANT_TYPE, W_up, p.n_rows, p.n_cols, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 32u + ks * 8u, 32);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 32u + ks * 8u, 32);
            simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CU[0][0], A0, B0, CU[0][0]);
            simdgroup_multiply_accumulate(CU[0][1], A0, B1, CU[0][1]);
            simdgroup_multiply_accumulate(CU[1][0], A1, B0, CU[1][0]);
            simdgroup_multiply_accumulate(CU[1][1], A1, B1, CU[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(CG[0][0], outG + (sg_m * 16u + 0u) * 32u + sg_n * 16u + 0u, 32);
    simdgroup_store(CG[0][1], outG + (sg_m * 16u + 0u) * 32u + sg_n * 16u + 8u, 32);
    simdgroup_store(CG[1][0], outG + (sg_m * 16u + 8u) * 32u + sg_n * 16u + 0u, 32);
    simdgroup_store(CG[1][1], outG + (sg_m * 16u + 8u) * 32u + sg_n * 16u + 8u, 32);

    simdgroup_store(CU[0][0], outU + (sg_m * 16u + 0u) * 32u + sg_n * 16u + 0u, 32);
    simdgroup_store(CU[0][1], outU + (sg_m * 16u + 0u) * 32u + sg_n * 16u + 8u, 32);
    simdgroup_store(CU[1][0], outU + (sg_m * 16u + 8u) * 32u + sg_n * 16u + 0u, 32);
    simdgroup_store(CU[1][1], outU + (sg_m * 16u + 8u) * 32u + sg_n * 16u + 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint tm = idx >> 5;
        uint rn = idx & 31u;
        uint tg_t = tBase + tm;
        uint tg_r = rBase + rn;
        if (tg_t < p.n_tok && tg_r < p.n_rows) {
            inter_out[tg_t * p.n_rows + tg_r] = gelu_pytorch_tanh(outG[idx]) * outU[idx];
        }
    }
}

// High-reuse Gate+Up GEMM: BM=64, BN=64, BK=64, 256 threads, 16 KB aliased TG mem (two-phase writeback).
// Grid: (ceil(n_rows/64), ceil(n_tok/64), 1), Threads: (256, 1, 1).
kernel void prefill_gemm_gu_gelu_mul_64x64(
    device const uchar* W_gate [[buffer(0)]],
    device const uchar* W_up   [[buffer(1)]],
    device const float* X      [[buffer(2)]],
    device float* inter_out    [[buffer(3)]],
    constant PrefillGemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid.x * 64u;
    uint tBase = tgid.y * 64u;
    if (rBase >= p.n_rows || tBase >= p.n_tok) return;
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);

    threadgroup half sMem[8192]; // 16 KB: sX(8KB)+sW(8KB), then two-phase outG(8KB)+outU(8KB)
    threadgroup half*  sX   = sMem;
    threadgroup half*  sW   = sMem + 4096u;
    threadgroup float* outG = (threadgroup float*)sMem;
    threadgroup float* outU = outG + 2048u;

    uint sg_m = sgid >> 1; // 0..3 -> 16 M rows
    uint sg_n = sgid & 1u; // 0..1 -> 32 N cols

    simdgroup_float8x8 CG[2][4];
    simdgroup_float8x8 CU[2][4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            CG[i][j] = simdgroup_float8x8(0);
            CU[i][j] = simdgroup_float8x8(0);
        }
    }

    for (uint k_base = 0u; k_base < p.n_cols; k_base += 64u) {
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint tk4 = (idx4 & 15u) << 2;
            uint tg_t = tBase + tm;
            uint tg_k = k_base + tk4;
            half4 hx = half4(0.0h);
            if (tg_t < p.n_tok && tg_k < p.n_cols) {
                hx = half4(*(device const float4*)(X + tg_t * p.n_cols + tg_k));
            }
            *(threadgroup half4*)(sX + (tm << 6) + tk4) = hx;
        }
        dequant_tile_row64_k64(FC_QUANT_TYPE, W_gate, p.n_rows, p.n_cols, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CG[0][0], A0, B0, CG[0][0]);
            simdgroup_multiply_accumulate(CG[0][1], A0, B1, CG[0][1]);
            simdgroup_multiply_accumulate(CG[0][2], A0, B2, CG[0][2]);
            simdgroup_multiply_accumulate(CG[0][3], A0, B3, CG[0][3]);
            simdgroup_multiply_accumulate(CG[1][0], A1, B0, CG[1][0]);
            simdgroup_multiply_accumulate(CG[1][1], A1, B1, CG[1][1]);
            simdgroup_multiply_accumulate(CG[1][2], A1, B2, CG[1][2]);
            simdgroup_multiply_accumulate(CG[1][3], A1, B3, CG[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_tile_row64_k64(FC_QUANT_TYPE, W_up, p.n_rows, p.n_cols, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CU[0][0], A0, B0, CU[0][0]);
            simdgroup_multiply_accumulate(CU[0][1], A0, B1, CU[0][1]);
            simdgroup_multiply_accumulate(CU[0][2], A0, B2, CU[0][2]);
            simdgroup_multiply_accumulate(CU[0][3], A0, B3, CU[0][3]);
            simdgroup_multiply_accumulate(CU[1][0], A1, B0, CU[1][0]);
            simdgroup_multiply_accumulate(CU[1][1], A1, B1, CU[1][1]);
            simdgroup_multiply_accumulate(CU[1][2], A1, B2, CU[1][2]);
            simdgroup_multiply_accumulate(CU[1][3], A1, B3, CU[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool aligned_out = ((p.n_rows & 3u) == 0u);
    for (uint i = 0u; i < 2u; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(CG[i][j], outG + (sg_m * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
            simdgroup_store(CU[i][j], outU + (sg_m * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
            uint row32 = idx4 >> 4;
            uint rn4 = (idx4 & 15u) << 2;
            uint tm = (row32 >> 3) * 16u + i * 8u + (row32 & 7u);
            uint tg_t = tBase + tm;
            uint tg_r = rBase + rn4;
            if (tg_t < p.n_tok) {
                float4 g4 = *(threadgroup float4*)(outG + (row32 << 6) + rn4);
                float4 u4 = *(threadgroup float4*)(outU + (row32 << 6) + rn4);
                float4 ov = float4(
                    gelu_pytorch_tanh(g4.x) * u4.x,
                    gelu_pytorch_tanh(g4.y) * u4.y,
                    gelu_pytorch_tanh(g4.z) * u4.z,
                    gelu_pytorch_tanh(g4.w) * u4.w);
                if (aligned_out && tg_r + 3u < p.n_rows) {
                    *(device float4*)(inter_out + tg_t * p.n_rows + tg_r) = ov;
                } else {
                    for (uint k = 0u; k < 4u; ++k) {
                        if (tg_r + k < p.n_rows) inter_out[tg_t * p.n_rows + tg_r + k] = ov[k];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Grouped MoE Prefill (supports up to 512 tokens * 8 top_k = 4096 pairs)
// ============================================================================

constant uint MOE_PREFILL_MAX_PAIRS = 4096u;
constant uint MOE_PREFILL_TILE_M = 64u;

struct MoePrefillTile {
    uint expert_id;
    uint bucket_offset;
    uint m_count;
    uint _pad;
};

struct MoePrefillPlan {
    IndirectDispatchArgs gu_dispatch;   // offset 0
    IndirectDispatchArgs down_dispatch; // offset 16
    uint num_tiles;                     // offset 32
    uint n_tok;                         // offset 36
    uint top_k;                         // offset 40
    uint _pad0;                         // offset 44
    uint expert_counts[MOE_MAX_EXPERTS];
    uint expert_offsets[MOE_MAX_EXPERTS];
    MoePrefillTile tiles[MOE_PREFILL_MAX_PAIRS];
    uint bucket_toks[MOE_PREFILL_MAX_PAIRS];
    uint bucket_kslots[MOE_PREFILL_MAX_PAIRS];
    float bucket_weights[MOE_PREFILL_MAX_PAIRS];
};

struct MoePrefillRouterParams {
    uint hidden_size;
    uint n_experts;
    uint top_k;
    uint n_tok;
    uint moe_ff;
    float eps;
    uint _pad0;
    uint _pad1;
};

// Step 1-prep & 1-topk: Batched router prep -> GEMM logits -> parallel top-k.
kernel void moe_prefill_router_prep(
    device const float* attn_out       [[buffer(0)]],
    device const float* gate_inp_scale [[buffer(1)]],
    device float* router_tmp           [[buffer(2)]],
    constant MoePrefillRouterParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    device const float* xt = attn_out + t * p.hidden_size;
    device float* ot = router_tmp + t * p.hidden_size;
    threadgroup float s_sg_sums[8];
    float inv_sqrt_d = rsqrt(float(p.hidden_size));

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u, i1 = i0 + 1024u, i2 = i0 + 2048u, i3 = i0 + 3072u;
        float4 v0 = (i0 < p.hidden_size) ? *(device const float4*)(xt + i0) : float4(0.0f);
        float4 v1 = (i1 < p.hidden_size) ? *(device const float4*)(xt + i1) : float4(0.0f);
        float4 v2 = (i2 < p.hidden_size) ? *(device const float4*)(xt + i2) : float4(0.0f);
        float4 v3 = (i3 < p.hidden_size) ? *(device const float4*)(xt + i3) : float4(0.0f);
        float sq = metal::dot(v0, v0) + metal::dot(v1, v1) + metal::dot(v2, v2) + metal::dot(v3, v3);
        float sf = rsqrt(tg_sum_256(sq, sgid, lane, s_sg_sums) / float(p.hidden_size) + p.eps) * inv_sqrt_d;
        if (i0 < p.hidden_size) *(device float4*)(ot + i0) = v0 * sf * *(device const float4*)(gate_inp_scale + i0);
        if (i1 < p.hidden_size) *(device float4*)(ot + i1) = v1 * sf * *(device const float4*)(gate_inp_scale + i1);
        if (i2 < p.hidden_size) *(device float4*)(ot + i2) = v2 * sf * *(device const float4*)(gate_inp_scale + i2);
        if (i3 < p.hidden_size) *(device float4*)(ot + i3) = v3 * sf * *(device const float4*)(gate_inp_scale + i3);
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) { float v = xt[i]; sq += v * v; }
    float sf = rsqrt(tg_sum_256(sq, sgid, lane, s_sg_sums) / float(p.hidden_size) + p.eps) * inv_sqrt_d;
    for (uint i = tid; i < p.hidden_size; i += 256u) ot[i] = xt[i] * sf * gate_inp_scale[i];
}

kernel void moe_prefill_router_topk(
    device const float* router_logits   [[buffer(0)]],
    device const float* down_exps_scale [[buffer(1)]],
    device uint* out_topk_experts       [[buffer(2)]],
    device float* out_topk_weights      [[buffer(3)]],
    constant MoePrefillRouterParams& p  [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    threadgroup float s_logits[MOE_MAX_EXPERTS];
    device const float* l_t = router_logits + t * p.n_experts;

    float local_max = -INFINITY;
    for (uint e = lane; e < p.n_experts; e += 32u) {
        float v = l_t[e];
        s_logits[e] = v;
        local_max = max(local_max, v);
    }
    float max_l = simd_max(local_max);

    float local_sum = 0.0f;
    for (uint e = lane; e < p.n_experts; e += 32u) {
        float p_e = exp(s_logits[e] - max_l);
        s_logits[e] = p_e;
        local_sum += p_e;
    }
    float inv_sum = 1.0f / simd_sum(local_sum);
    for (uint e = lane; e < p.n_experts; e += 32u) {
        s_logits[e] *= inv_sum;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint chosen_e[16];
    float chosen_p[16];
    float sum_topk = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float my_bp = -1.0f;
        uint  my_be = 0xFFFFFFFFu;
        for (uint e = lane; e < p.n_experts; e += 32u) {
            float pe = s_logits[e];
            if (pe > my_bp) { my_bp = pe; my_be = e; }
        }
        float bp = simd_max(my_bp);
        uint be = simd_min((my_bp == bp) ? my_be : 0xFFFFFFFFu);
        float cp = max(bp, 0.0f);
        if (lane == 0u && be < p.n_experts) {
            s_logits[be] = -2.0f;
            chosen_e[k] = be;
            chosen_p[k] = cp;
            sum_topk += cp;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float inv_denom = 1.0f / max(sum_topk, 6.103515625e-5f);
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = chosen_e[k];
            out_topk_experts[t * p.top_k + k] = e;
            out_topk_weights[t * p.top_k + k] = chosen_p[k] * inv_denom * down_exps_scale[e];
        }
    }
}

// Step 1: Parallel router across n_tok tokens (Grid: (n_tok, 1, 1), Threads: (256, 1, 1)).
kernel void moe_prefill_router(
    device const float* attn_out        [[buffer(0)]], // [n_tok, hidden_size]
    device const uchar* gate_inp_weight [[buffer(1)]], // [n_experts, hidden_size]
    device const float* gate_inp_scale  [[buffer(2)]], // [hidden_size]
    device const float* down_exps_scale [[buffer(3)]], // [n_experts]
    device uint* out_topk_experts       [[buffer(4)]], // [n_tok, top_k]
    device float* out_topk_weights      [[buffer(5)]], // [n_tok, top_k]
    constant MoePrefillRouterParams& p  [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;

    threadgroup float s_tmp[4096];
    threadgroup float s_logits[MOE_MAX_EXPERTS];
    threadgroup float s_sg_sums[8];

    device const float* xt = attn_out + t * p.hidden_size;
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float v = xt[i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) s_sg_sums[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float v = (lane < 8u) ? s_sg_sums[lane] : 0.0f;
        float total_sq = simd_sum(v);
        if (lane == 0u) {
            s_sg_sums[0] = rsqrt(total_sq / float(p.hidden_size) + p.eps) * rsqrt(float(p.hidden_size));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale_factor = s_sg_sums[0];

    for (uint i = tid; i < p.hidden_size; i += 256u) {
        s_tmp[i] = xt[i] * scale_factor * gate_inp_scale[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    for (uint e = sgid; e < p.n_experts; e += 8u) {
        device const uchar* w_row = gate_inp_weight + e * row_stride;
        float2 dval = dot_2rows_dispatch_sg(
            FC_QUANT_TYPE, w_row, w_row, false, (threadgroup const float*)s_tmp, p.hidden_size, lane);
        if (lane == 0u) s_logits[e] = dval.x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float local_max = -INFINITY;
        for (uint e = lane; e < p.n_experts; e += 32u) {
            local_max = max(local_max, s_logits[e]);
        }
        float max_l = simd_max(local_max);
        float local_sum = 0.0f;
        for (uint e = lane; e < p.n_experts; e += 32u) {
            float pe = exp(s_logits[e] - max_l);
            s_logits[e] = pe;
            local_sum += pe;
        }
        float inv_sum = 1.0f / simd_sum(local_sum);
        for (uint e = lane; e < p.n_experts; e += 32u) {
            s_logits[e] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint chosen_e[16];
        float chosen_p[16];
        float sum_topk = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_p = -1.0f;
            uint best_e = 0u;
            for (uint e = 0u; e < p.n_experts; ++e) {
                float pe = s_logits[e];
                if (pe > best_p) { best_p = pe; best_e = e; }
            }
            chosen_e[k] = best_e;
            chosen_p[k] = max(best_p, 0.0f);
            sum_topk += chosen_p[k];
            s_logits[best_e] = -2.0f;
        }
        float inv_denom = 1.0f / max(sum_topk, 6.103515625e-5f);
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = chosen_e[k];
            out_topk_experts[t * p.top_k + k]  = e;
            out_topk_weights[t * p.top_k + k] = chosen_p[k] * inv_denom * down_exps_scale[e];
        }
    }
}

// Step 2: Deterministically bucket sorted (token, k) pairs by expert and build indirect 16-token tiles.
// Uses 32-slice parallel counting + deterministic in-order scatter with ZERO atomics so bucket ordering
// is 100% reproducible across runs. Grid: (1, 1, 1), Threads: (256, 1, 1).
kernel void moe_prefill_build_tiles(
    device const uint* topk_experts    [[buffer(0)]],
    device const float* topk_weights   [[buffer(1)]],
    device MoePrefillPlan* plan        [[buffer(2)]],
    constant MoePrefillRouterParams& p [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup ushort s_chunk_counts[32u * MOE_MAX_EXPERTS]; // 16 KB (max 4096 pairs)
    threadgroup uint   s_offsets[MOE_MAX_EXPERTS];
    threadgroup uint   s_sg_cnt_tot[8];
    threadgroup uint   s_sg_tile_tot[8];
    threadgroup uint   s_sg_cnt_base[8];
    threadgroup uint   s_sg_tile_base[8];
    threadgroup uint   s_total_tiles;

    uint total_pairs = p.n_tok * p.top_k;
    for (uint idx = tid; idx < 32u * p.n_experts; idx += 256u) {
        s_chunk_counts[idx] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint chunk_sz = (total_pairs + 31u) >> 5;
    if (tid < 32u) {
        uint begin = tid * chunk_sz;
        uint end = min(total_pairs, begin + chunk_sz);
        uint base = tid * p.n_experts;
        for (uint idx = begin; idx < end; ++idx) {
            uint e = topk_experts[idx];
            s_chunk_counts[base + e] += 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = 0u;
    if (tid < p.n_experts) {
        for (uint w = 0u; w < 32u; ++w) {
            uint c = uint(s_chunk_counts[w * p.n_experts + tid]);
            s_chunk_counts[w * p.n_experts + tid] = ushort(cnt);
            cnt += c;
        }
    }

    uint ntiles_e = (cnt > 0u) ? ((cnt + MOE_PREFILL_TILE_M - 1u) / MOE_PREFILL_TILE_M) : 0u;
    uint sg_off = simd_prefix_exclusive_sum(cnt);
    uint sg_tile_off = simd_prefix_exclusive_sum(ntiles_e);
    if (lane == 31u) {
        s_sg_cnt_tot[sgid] = sg_off + cnt;
        s_sg_tile_tot[sgid] = sg_tile_off + ntiles_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        uint sc = (lane < 8u) ? s_sg_cnt_tot[lane] : 0u;
        uint st = (lane < 8u) ? s_sg_tile_tot[lane] : 0u;
        uint sc_pre = simd_prefix_exclusive_sum(sc);
        uint st_pre = simd_prefix_exclusive_sum(st);
        if (lane < 8u) {
            s_sg_cnt_base[lane] = sc_pre;
            s_sg_tile_base[lane] = st_pre;
        }
        if (lane == 7u) {
            s_total_tiles = st_pre + st;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.n_experts) {
        uint e_off = s_sg_cnt_base[sgid] + sg_off;
        uint t_off = s_sg_tile_base[sgid] + sg_tile_off;
        s_offsets[tid] = e_off;
        plan->expert_counts[tid] = cnt;
        plan->expert_offsets[tid] = e_off;
        for (uint k = 0u; k < ntiles_e; ++k) {
            uint off = k * MOE_PREFILL_TILE_M;
            plan->tiles[t_off + k].expert_id = tid;
            plan->tiles[t_off + k].bucket_offset = e_off + off;
            plan->tiles[t_off + k].m_count = min(MOE_PREFILL_TILE_M, cnt - off);
            plan->tiles[t_off + k]._pad = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        uint begin = tid * chunk_sz;
        uint end = min(total_pairs, begin + chunk_sz);
        uint base = tid * p.n_experts;
        for (uint idx = begin; idx < end; ++idx) {
            uint t = idx / p.top_k;
            uint k = idx - t * p.top_k;
            uint e = topk_experts[idx];
            uint loc = uint(s_chunk_counts[base + e]);
            s_chunk_counts[base + e] = ushort(loc + 1u);
            uint cursor = s_offsets[e] + loc;
            plan->bucket_toks[cursor] = t;
            plan->bucket_kslots[cursor] = k;
            plan->bucket_weights[cursor] = topk_weights[idx];
        }
    }

    if (tid == 0u) {
        uint num_tiles = s_total_tiles;
        plan->num_tiles = num_tiles;
        plan->n_tok = p.n_tok;
        plan->top_k = p.top_k;
        plan->_pad0 = 0u;

        plan->gu_dispatch.threadgroups_x = (p.moe_ff + 63u) / 64u;
        plan->gu_dispatch.threadgroups_y = num_tiles;
        plan->gu_dispatch.threadgroups_z = 1u;
        plan->gu_dispatch._pad = 0u;

        plan->down_dispatch.threadgroups_x = (p.hidden_size + 63u) / 64u;
        plan->down_dispatch.threadgroups_y = num_tiles;
        plan->down_dispatch.threadgroups_z = 1u;
        plan->down_dispatch._pad = 0u;
    }
}

// Step 3: Indirectly dispatched tiled Gate + Up + gelu_pytorch_tanh(gate) * up for grouped MoE prefill.
// BM=64, BN=64, BK=64 (256 threads = 8 sgs, 16 KB aliased TG mem). Grid: (ceil(moe_ff/64), num_tiles, 1).
kernel void moe_prefill_gu(
    device const float* x_moe          [[buffer(0)]], // [n_tok, hidden_size]
    device const uchar* w_gate_or_gu   [[buffer(1)]],
    device const uchar* w_up_sep       [[buffer(2)]],
    device const MoePrefillPlan* plan  [[buffer(3)]],
    device float* inter_bucket         [[buffer(4)]], // [n_tok * top_k, moe_ff] indexed by bucket_pos
    constant MoeGroupedParams& p       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tile_idx = tgid.y;
    if (tile_idx >= plan->num_tiles) return;
    uint rBase = tgid.x * 64u;
    if (rBase >= p.moe_ff) return;

    MoePrefillTile tile = plan->tiles[tile_idx];
    uint e = tile.expert_id;
    uint b_off = tile.bucket_offset;
    uint m_cnt = tile.m_count;

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* wg_base;
    device const uchar* wu_base;
    if (FC_SEPARATE_GU) {
        uint exp_bytes = p.moe_ff * row_stride;
        wg_base = w_gate_or_gu + e * exp_bytes;
        wu_base = w_up_sep     + e * exp_bytes;
    } else {
        uint exp_bytes = (2u * p.moe_ff) * row_stride;
        device const uchar* eb = w_gate_or_gu + e * exp_bytes;
        wg_base = eb;
        wu_base = eb + p.moe_ff * row_stride;
    }

    threadgroup uint s_toks[MOE_PREFILL_TILE_M];
    if (tid < m_cnt) {
        s_toks[tid] = plan->bucket_toks[b_off + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_cnt <= 4u) {
        for (uint k = 0u; k < 8u; ++k) {
            uint r = rBase + sgid * 8u + k;
            if (r >= p.moe_ff) break;
            device const uchar* pg = wg_base + r * row_stride;
            device const uchar* pu = wu_base + r * row_stride;
            if (m_cnt == 1u) {
                float2 gu = dot_2rows_dispatch_sg(
                    FC_QUANT_TYPE, pg, pu, true, x_moe + s_toks[0] * p.hidden_size, p.hidden_size, lane);
                if (lane == 0u) {
                    inter_bucket[b_off * p.moe_ff + r] = gelu_pytorch_tanh(gu.x) * gu.y;
                }
            } else {
                float4 gA, gB, uA, uB;
                dot_2rows_indirect_sg<true>(
                    FC_QUANT_TYPE, pg, pu, true, x_moe, p.hidden_size, s_toks, m_cnt, p.hidden_size, lane, gA, gB, uA, uB);
                if (lane == 0u) {
                    for (uint j = 0u; j < m_cnt; ++j) {
                        float gv = (j < 4u) ? gA[j] : gB[j - 4u];
                        float uv = (j < 4u) ? uA[j] : uB[j - 4u];
                        inter_bucket[(b_off + j) * p.moe_ff + r] = gelu_pytorch_tanh(gv) * uv;
                    }
                }
            }
        }
        return;
    }

    threadgroup half sMem[8192]; // 16 KB: sX+sW, then aliased to outG+outU

    if (m_cnt <= 16u) {
        // Small-medium tile (5..16 tokens): BM=16, BN=64, BK=64 with padded stride=72 halfs (11.25 KB)
        // All 8 simdgroups cover 8x8 N columns cleanly with only 4 MMA accumulators per simdgroup.
        threadgroup half*  sX   = sMem;
        threadgroup half*  sW   = sMem + 1152u; // 16 * 72
        threadgroup float* outG = (threadgroup float*)sMem;
        threadgroup float* outU = outG + 1024u; // 16 * 64 floats each = 8 KB single-phase

        uint col_base = sgid * 8u;
        simdgroup_float8x8 CG0 = simdgroup_float8x8(0);
        simdgroup_float8x8 CG1 = simdgroup_float8x8(0);
        simdgroup_float8x8 CU0 = simdgroup_float8x8(0);
        simdgroup_float8x8 CU1 = simdgroup_float8x8(0);

        bool aligned_in = ((p.hidden_size & 3u) == 0u);
        uint tm = tid >> 4;
        uint tk4 = (tid & 15u) << 2;
        bool active_x = (tm < m_cnt);
        device const float* x_row = active_x ? (x_moe + s_toks[tm] * p.hidden_size) : x_moe;
        for (uint k_base = 0u; k_base < p.hidden_size; k_base += 64u) {
            uint tg_k = k_base + tk4;
            half4 hx = half4(0.0h);
            if (active_x && tg_k < p.hidden_size) {
                if (aligned_in || tg_k + 3u < p.hidden_size) {
                    hx = half4(*(device const float4*)(x_row + tg_k));
                } else {
                    for (uint c = 0u; c < 4u; ++c) {
                        if (tg_k + c < p.hidden_size) hx[c] = half(x_row[tg_k + c]);
                    }
                }
            }
            *(threadgroup half4*)(sX + tm * 72u + tk4) = hx;
            dequant_tile_row64_k64_stride(FC_QUANT_TYPE, wg_base, p.moe_ff, p.hidden_size, row_stride, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0;
                simdgroup_load(A0, sX + ks * 8u, 72);
                simdgroup_load(A1, sX + 8u * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + col_base * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(CG0, A0, B0, CG0);
                simdgroup_multiply_accumulate(CG1, A1, B0, CG1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dequant_tile_row64_k64_stride(FC_QUANT_TYPE, wu_base, p.moe_ff, p.hidden_size, row_stride, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0;
                simdgroup_load(A0, sX + ks * 8u, 72);
                simdgroup_load(A1, sX + 8u * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + col_base * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(CU0, A0, B0, CU0);
                simdgroup_multiply_accumulate(CU1, A1, B0, CU1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(CG0, outG + col_base, 64);
        simdgroup_store(CG1, outG + 8u * 64u + col_base, 64);
        simdgroup_store(CU0, outU + col_base, 64);
        simdgroup_store(CU1, outU + 8u * 64u + col_base, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aligned_out = ((p.moe_ff & 3u) == 0u);
        uint out4_count = m_cnt * 16u;
        if (tid < out4_count) {
            uint rn4 = tk4;
            uint tg_r = rBase + rn4;
            float4 g4 = *(threadgroup float4*)(outG + (tm << 6) + rn4);
            float4 u4 = *(threadgroup float4*)(outU + (tm << 6) + rn4);
            float4 ov = float4(
                gelu_pytorch_tanh(g4.x) * u4.x,
                gelu_pytorch_tanh(g4.y) * u4.y,
                gelu_pytorch_tanh(g4.z) * u4.z,
                gelu_pytorch_tanh(g4.w) * u4.w);
            if (aligned_out && tg_r + 3u < p.moe_ff) {
                *(device float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_r) = ov;
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    if (tg_r + k < p.moe_ff) inter_bucket[(b_off + tm) * p.moe_ff + tg_r + k] = ov[k];
                }
            }
        }
        return;
    }

    if (m_cnt <= 32u) {
        // Medium tile (17..32 tokens): BM=32, BN=64, BK=64 with padded stride=72 halfs (13.5 KB)
        // Keeps all 8 simdgroups active on rows 0..31 and halves accumulator register pressure.
        threadgroup half*  sX   = sMem;
        threadgroup half*  sW   = sMem + 2304u; // 32 * 72
        threadgroup float* outG = (threadgroup float*)sMem;
        threadgroup float* outU = outG + 2048u; // 32 * 64 floats each = 16 KB single-phase

        uint sg_m = sgid >> 2; // 0..1 -> 16 M rows each
        uint sg_n = sgid & 3u; // 0..3 -> 16 N cols each

        simdgroup_float8x8 CG[2][2];
        simdgroup_float8x8 CU[2][2];
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                CG[i][j] = simdgroup_float8x8(0);
                CU[i][j] = simdgroup_float8x8(0);
            }
        }

        bool aligned_in = ((p.hidden_size & 3u) == 0u);
        for (uint k_base = 0u; k_base < p.hidden_size; k_base += 64u) {
            for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
                uint tm = idx4 >> 4;
                uint tk4 = (idx4 & 15u) << 2;
                uint tg_k = k_base + tk4;
                half4 hx = half4(0.0h);
                if (tm < m_cnt && tg_k < p.hidden_size) {
                    if (aligned_in || tg_k + 3u < p.hidden_size) {
                        hx = half4(*(device const float4*)(x_moe + s_toks[tm] * p.hidden_size + tg_k));
                    } else {
                        for (uint c = 0u; c < 4u; ++c) {
                            if (tg_k + c < p.hidden_size) hx[c] = half(x_moe[s_toks[tm] * p.hidden_size + tg_k + c]);
                        }
                    }
                }
                *(threadgroup half4*)(sX + tm * 72u + tk4) = hx;
            }
            dequant_tile_row64_k64_stride(FC_QUANT_TYPE, wg_base, p.moe_ff, p.hidden_size, row_stride, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 72u + ks * 8u, 72);
                simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(CG[0][0], A0, B0, CG[0][0]);
                simdgroup_multiply_accumulate(CG[0][1], A0, B1, CG[0][1]);
                simdgroup_multiply_accumulate(CG[1][0], A1, B0, CG[1][0]);
                simdgroup_multiply_accumulate(CG[1][1], A1, B1, CG[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dequant_tile_row64_k64_stride(FC_QUANT_TYPE, wu_base, p.moe_ff, p.hidden_size, row_stride, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 72u + ks * 8u, 72);
                simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(CU[0][0], A0, B0, CU[0][0]);
                simdgroup_multiply_accumulate(CU[0][1], A0, B1, CU[0][1]);
                simdgroup_multiply_accumulate(CU[1][0], A1, B0, CU[1][0]);
                simdgroup_multiply_accumulate(CU[1][1], A1, B1, CU[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                uint off = (sg_m * 16u + uint(i) * 8u) * 64u + sg_n * 16u + uint(j) * 8u;
                simdgroup_store(CG[i][j], outG + off, 64);
                simdgroup_store(CU[i][j], outU + off, 64);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aligned_out = ((p.moe_ff & 3u) == 0u);
        uint out4_count = m_cnt * 16u;
        for (uint idx4 = tid; idx4 < out4_count; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint rn4 = (idx4 & 15u) << 2;
            uint tg_r = rBase + rn4;
            float4 g4 = *(threadgroup float4*)(outG + (tm << 6) + rn4);
            float4 u4 = *(threadgroup float4*)(outU + (tm << 6) + rn4);
            float4 ov = float4(
                gelu_pytorch_tanh(g4.x) * u4.x,
                gelu_pytorch_tanh(g4.y) * u4.y,
                gelu_pytorch_tanh(g4.z) * u4.z,
                gelu_pytorch_tanh(g4.w) * u4.w);
            if (aligned_out && tg_r + 3u < p.moe_ff) {
                *(device float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_r) = ov;
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    if (tg_r + k < p.moe_ff) inter_bucket[(b_off + tm) * p.moe_ff + tg_r + k] = ov[k];
                }
            }
        }
        return;
    }

    threadgroup half*  sX   = sMem;
    threadgroup half*  sW   = sMem + 4096u;
    threadgroup float* outG = (threadgroup float*)sMem;
    threadgroup float* outU = outG + 2048u;

    uint sg_m = sgid >> 1; // 0..3 -> 16 M rows each
    uint sg_n = sgid & 1u; // 0..1 -> 32 N cols each

    simdgroup_float8x8 CG[2][4];
    simdgroup_float8x8 CU[2][4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            CG[i][j] = simdgroup_float8x8(0);
            CU[i][j] = simdgroup_float8x8(0);
        }
    }

    for (uint k_base = 0u; k_base < p.hidden_size; k_base += 64u) {
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint tk4 = (idx4 & 15u) << 2;
            uint tg_k = k_base + tk4;
            half4 hx = half4(0.0h);
            if (tm < m_cnt && tg_k < p.hidden_size) {
                hx = half4(*(device const float4*)(x_moe + s_toks[tm] * p.hidden_size + tg_k));
            }
            *(threadgroup half4*)(sX + (tm << 6) + tk4) = hx;
        }
        dequant_tile_row64_k64(FC_QUANT_TYPE, wg_base, p.moe_ff, p.hidden_size, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CG[0][0], A0, B0, CG[0][0]);
            simdgroup_multiply_accumulate(CG[0][1], A0, B1, CG[0][1]);
            simdgroup_multiply_accumulate(CG[0][2], A0, B2, CG[0][2]);
            simdgroup_multiply_accumulate(CG[0][3], A0, B3, CG[0][3]);
            simdgroup_multiply_accumulate(CG[1][0], A1, B0, CG[1][0]);
            simdgroup_multiply_accumulate(CG[1][1], A1, B1, CG[1][1]);
            simdgroup_multiply_accumulate(CG[1][2], A1, B2, CG[1][2]);
            simdgroup_multiply_accumulate(CG[1][3], A1, B3, CG[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_tile_row64_k64(FC_QUANT_TYPE, wu_base, p.moe_ff, p.hidden_size, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CU[0][0], A0, B0, CU[0][0]);
            simdgroup_multiply_accumulate(CU[0][1], A0, B1, CU[0][1]);
            simdgroup_multiply_accumulate(CU[0][2], A0, B2, CU[0][2]);
            simdgroup_multiply_accumulate(CU[0][3], A0, B3, CU[0][3]);
            simdgroup_multiply_accumulate(CU[1][0], A1, B0, CU[1][0]);
            simdgroup_multiply_accumulate(CU[1][1], A1, B1, CU[1][1]);
            simdgroup_multiply_accumulate(CU[1][2], A1, B2, CU[1][2]);
            simdgroup_multiply_accumulate(CU[1][3], A1, B3, CU[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool aligned_out = ((p.moe_ff & 3u) == 0u);
    for (uint i = 0u; i < 2u; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(CG[i][j], outG + (sg_m * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
            simdgroup_store(CU[i][j], outU + (sg_m * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
            uint row32 = idx4 >> 4;
            uint rn4 = (idx4 & 15u) << 2;
            uint tm = (row32 >> 3) * 16u + i * 8u + (row32 & 7u);
            if (tm < m_cnt) {
                uint tg_r = rBase + rn4;
                float4 g4 = *(threadgroup float4*)(outG + (row32 << 6) + rn4);
                float4 u4 = *(threadgroup float4*)(outU + (row32 << 6) + rn4);
                float4 ov = float4(
                    gelu_pytorch_tanh(g4.x) * u4.x,
                    gelu_pytorch_tanh(g4.y) * u4.y,
                    gelu_pytorch_tanh(g4.z) * u4.z,
                    gelu_pytorch_tanh(g4.w) * u4.w);
                if (aligned_out && tg_r + 3u < p.moe_ff) {
                    *(device float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_r) = ov;
                } else {
                    for (uint k = 0u; k < 4u; ++k) {
                        if (tg_r + k < p.moe_ff) inter_bucket[(b_off + tm) * p.moe_ff + tg_r + k] = ov[k];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Step 4: Indirectly dispatched tiled Down projection for grouped MoE prefill (lock-free scatter to moe_partial).
// BM=64, BN=64, BK=64 (256 threads = 8 sgs, 16 KB aliased TG mem). Grid: (ceil(hidden_size/64), num_tiles, 1).
kernel void moe_prefill_down(
    device const float* inter_bucket  [[buffer(0)]],
    device const uchar* w_down        [[buffer(1)]],
    device const MoePrefillPlan* plan [[buffer(2)]],
    device float* moe_partial         [[buffer(3)]], // [n_tok, top_k, hidden_size]
    constant MoeGroupedParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tile_idx = tgid.y;
    if (tile_idx >= plan->num_tiles) return;
    uint rBase = tgid.x * 64u;
    if (rBase >= p.hidden_size) return;

    MoePrefillTile tile = plan->tiles[tile_idx];
    uint e = tile.expert_id;
    uint b_off = tile.bucket_offset;
    uint m_cnt = tile.m_count;

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.moe_ff);
    device const uchar* wd_base = w_down + e * p.hidden_size * row_stride;

    threadgroup uint  s_seq[8];
    threadgroup uint  s_slots[MOE_PREFILL_TILE_M];
    threadgroup float s_weights[MOE_PREFILL_TILE_M];
    if (tid < m_cnt) {
        uint bp = b_off + tid;
        if (tid < 8u) s_seq[tid] = tid;
        s_slots[tid]   = plan->bucket_toks[bp] * p.top_k + plan->bucket_kslots[bp];
        s_weights[tid] = plan->bucket_weights[bp];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_cnt <= 4u) {
        device const float* ib_base = inter_bucket + b_off * p.moe_ff;
        for (uint k = 0u; k < 4u; ++k) {
            uint r0 = rBase + sgid * 8u + k * 2u;
            if (r0 >= p.hidden_size) break;
            bool has_r1 = (r0 + 1u < p.hidden_size);
            device const uchar* p0 = wd_base + r0 * row_stride;
            device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;
            if (m_cnt == 1u) {
                float2 res = dot_2rows_dispatch_sg(
                    FC_QUANT_TYPE, p0, p1, has_r1, ib_base, p.moe_ff, lane);
                if (lane == 0u) {
                    uint slot = s_slots[0];
                    float w = s_weights[0];
                    moe_partial[slot * p.hidden_size + r0] = res.x * w;
                    if (has_r1) moe_partial[slot * p.hidden_size + r0 + 1u] = res.y * w;
                }
            } else {
                float4 d0A, d0B, d1A, d1B;
                dot_2rows_indirect_sg<true>(
                    FC_QUANT_TYPE, p0, p1, has_r1, ib_base, p.moe_ff, s_seq, m_cnt, p.moe_ff, lane, d0A, d0B, d1A, d1B);
                if (lane == 0u) {
                    for (uint j = 0u; j < m_cnt; ++j) {
                        uint slot = s_slots[j];
                        float w = s_weights[j];
                        float v0 = (j < 4u) ? d0A[j] : d0B[j - 4u];
                        moe_partial[slot * p.hidden_size + r0] = v0 * w;
                        if (has_r1) {
                            float v1 = (j < 4u) ? d1A[j] : d1B[j - 4u];
                            moe_partial[slot * p.hidden_size + r0 + 1u] = v1 * w;
                        }
                    }
                }
            }
        }
        return;
    }

    threadgroup half sMem[8192]; // 16 KB: sX+sW, then aliased outTile

    if (m_cnt <= 16u) {
        // Small-medium tile (5..16 tokens): BM=16, BN=64, BK=64 with padded stride=72 halfs (11.25 KB)
        threadgroup half*  sX      = sMem;
        threadgroup half*  sW      = sMem + 1152u;
        threadgroup float* outTile = (threadgroup float*)sMem;

        uint col_base = sgid * 8u;
        simdgroup_float8x8 C0 = simdgroup_float8x8(0);
        simdgroup_float8x8 C1 = simdgroup_float8x8(0);

        bool aligned_in = ((p.moe_ff & 3u) == 0u);
        uint tm = tid >> 4;
        uint tk4 = (tid & 15u) << 2;
        bool active_x = (tm < m_cnt);
        device const float* ib_row = active_x ? (inter_bucket + (b_off + tm) * p.moe_ff) : inter_bucket;
        for (uint k_base = 0u; k_base < p.moe_ff; k_base += 64u) {
            uint tg_k = k_base + tk4;
            half4 hx = half4(0.0h);
            if (active_x && tg_k < p.moe_ff) {
                if (aligned_in || tg_k + 3u < p.moe_ff) {
                    hx = half4(*(device const float4*)(ib_row + tg_k));
                } else {
                    for (uint c = 0u; c < 4u; ++c) {
                        if (tg_k + c < p.moe_ff) hx[c] = half(ib_row[tg_k + c]);
                    }
                }
            }
            *(threadgroup half4*)(sX + tm * 72u + tk4) = hx;
            dequant_tile_row64_k64_stride(FC_QUANT_TYPE, wd_base, p.hidden_size, p.moe_ff, row_stride, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0;
                simdgroup_load(A0, sX + ks * 8u, 72);
                simdgroup_load(A1, sX + 8u * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + col_base * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C0, A0, B0, C0);
                simdgroup_multiply_accumulate(C1, A1, B0, C1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(C0, outTile + col_base, 64);
        simdgroup_store(C1, outTile + 8u * 64u + col_base, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aligned_out = ((p.hidden_size & 3u) == 0u);
        uint out4_count = m_cnt * 16u;
        if (tid < out4_count) {
            uint rn4 = tk4;
            uint slot = s_slots[tm];
            float w = s_weights[tm];
            uint tg_r = rBase + rn4;
            float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4) * w;
            if (aligned_out && tg_r + 3u < p.hidden_size) {
                *(device float4*)(moe_partial + slot * p.hidden_size + tg_r) = ov;
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    if (tg_r + k < p.hidden_size) moe_partial[slot * p.hidden_size + tg_r + k] = ov[k];
                }
            }
        }
        return;
    }

    if (m_cnt <= 32u) {
        // Medium tile (17..32 tokens): BM=32, BN=64, BK=64 with padded stride=72 halfs (13.5 KB)
        threadgroup half*  sX      = sMem;
        threadgroup half*  sW      = sMem + 2304u;
        threadgroup float* outTile = (threadgroup float*)sMem;

        uint sg_m = sgid >> 2;
        uint sg_n = sgid & 3u;

        simdgroup_float8x8 C[2][2];
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                C[i][j] = simdgroup_float8x8(0);
            }
        }

        bool aligned_in = ((p.moe_ff & 3u) == 0u);
        for (uint k_base = 0u; k_base < p.moe_ff; k_base += 64u) {
            for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
                uint tm = idx4 >> 4;
                uint tk4 = (idx4 & 15u) << 2;
                uint tg_k = k_base + tk4;
                half4 hx = half4(0.0h);
                if (tm < m_cnt && tg_k < p.moe_ff) {
                    if (aligned_in || tg_k + 3u < p.moe_ff) {
                        hx = half4(*(device const float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_k));
                    } else {
                        for (uint c = 0u; c < 4u; ++c) {
                            if (tg_k + c < p.moe_ff) hx[c] = half(inter_bucket[(b_off + tm) * p.moe_ff + tg_k + c]);
                        }
                    }
                }
                *(threadgroup half4*)(sX + tm * 72u + tk4) = hx;
            }
            dequant_tile_row64_k64_stride(FC_QUANT_TYPE, wd_base, p.hidden_size, p.moe_ff, row_stride, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 72u + ks * 8u, 72);
                simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
                simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                simdgroup_store(C[i][j], outTile + (sg_m * 16u + uint(i) * 8u) * 64u + sg_n * 16u + uint(j) * 8u, 64);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aligned_out = ((p.hidden_size & 3u) == 0u);
        uint out4_count = m_cnt * 16u;
        for (uint idx4 = tid; idx4 < out4_count; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint rn4 = (idx4 & 15u) << 2;
            uint slot = s_slots[tm];
            float w = s_weights[tm];
            uint tg_r = rBase + rn4;
            float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4) * w;
            if (aligned_out && tg_r + 3u < p.hidden_size) {
                *(device float4*)(moe_partial + slot * p.hidden_size + tg_r) = ov;
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    if (tg_r + k < p.hidden_size) moe_partial[slot * p.hidden_size + tg_r + k] = ov[k];
                }
            }
        }
        return;
    }

    threadgroup half*  sX      = sMem;
    threadgroup half*  sW      = sMem + 4096u;
    threadgroup float* outTile = (threadgroup float*)sMem;

    uint sg_m = sgid >> 1;
    uint sg_n = sgid & 1u;

    simdgroup_float8x8 C[2][4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            C[i][j] = simdgroup_float8x8(0);
        }
    }

    for (uint k_base = 0u; k_base < p.moe_ff; k_base += 64u) {
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint tk4 = (idx4 & 15u) << 2;
            uint tg_k = k_base + tk4;
            half4 hx = half4(0.0h);
            if (tm < m_cnt && tg_k < p.moe_ff) {
                hx = half4(*(device const float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_k));
            }
            *(threadgroup half4*)(sX + (tm << 6) + tk4) = hx;
        }
        dequant_tile_row64_k64(FC_QUANT_TYPE, wd_base, p.hidden_size, p.moe_ff, row_stride, rBase, k_base, sW, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[0][2], A0, B2, C[0][2]);
            simdgroup_multiply_accumulate(C[0][3], A0, B3, C[0][3]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_multiply_accumulate(C[1][2], A1, B2, C[1][2]);
            simdgroup_multiply_accumulate(C[1][3], A1, B3, C[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(C[i][j], outTile + (sg_m * 16u + uint(i) * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool aligned_out = ((p.hidden_size & 3u) == 0u);
    uint out4_count = m_cnt * 16u;
    for (uint idx4 = tid; idx4 < out4_count; idx4 += 256u) {
        uint tm = idx4 >> 4;
        uint rn4 = (idx4 & 15u) << 2;
        uint slot = s_slots[tm];
        float w = s_weights[tm];
        uint tg_r = rBase + rn4;
        float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4) * w;
        if (aligned_out && tg_r + 3u < p.hidden_size) {
            *(device float4*)(moe_partial + slot * p.hidden_size + tg_r) = ov;
        } else {
            for (uint k = 0u; k < 4u; ++k) {
                if (tg_r + k < p.hidden_size) moe_partial[slot * p.hidden_size + tg_r + k] = ov[k];
            }
        }
    }
}

// ============================================================================
// LoopyMoeQ4_0 (.loopy-pack) Prefill Grouped MoE MMA Kernels
// ============================================================================

// Indirectly dispatched Gate+Up+GeLU*Up over LoopyMoeQ4_0 slab with dedicated BM=8/16/32/64 MMA paths.
kernel void moe_prefill_gu_packed(
    device const float* x_moe            [[buffer(0)]],
    device const uchar* moe_slab         [[buffer(1)]],
    device const MoePrefillPlan* plan    [[buffer(2)]],
    device float* inter_bucket           [[buffer(3)]],
    constant PackedMoeGroupedParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tile_idx = tgid.y;
    if (tile_idx >= plan->num_tiles) return;
    uint rBase = tgid.x * 64u;
    if (rBase >= p.moe_ff) return;

    MoePrefillTile tile = plan->tiles[tile_idx];
    uint e = tile.expert_id;
    uint b_off = tile.bucket_offset;
    uint m_cnt = tile.m_count;

    device const uchar* eb = moe_slab + e * p.expert_slab_stride;
    device const uint4* g_qs = (device const uint4*)(eb + p.gate_qs_off);
    device const uint4* u_qs = (device const uint4*)(eb + p.up_qs_off);
    device const half4* g_sc = (device const half4*)(eb + p.gate_scales_off);
    device const half4* u_sc = (device const half4*)(eb + p.up_scales_off);
    uint n_blocks = p.hidden_size >> 5;

    threadgroup uint s_toks[MOE_PREFILL_TILE_M];
    if (tid < m_cnt) {
        s_toks[tid] = plan->bucket_toks[b_off + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_cnt == 1u) {
        device const float* xp = x_moe + s_toks[0] * p.hidden_size;
        uint row_tiles = (p.moe_ff + 3u) >> 2;
        uint tile0 = (rBase >> 2) + sgid * 2u;
        for (uint it = 0u; it < 2u; ++it) {
            uint tr = tile0 + it;
            if (tr >= row_tiles) break;
            float gv = dot_tile4_packed_q4_0_sg(g_qs, g_sc, tr, n_blocks, xp, lane);
            float uv = dot_tile4_packed_q4_0_sg(u_qs, u_sc, tr, n_blocks, xp, lane);
            if (lane < 4u) {
                uint r = tr * 4u + lane;
                if (r < p.moe_ff) inter_bucket[b_off * p.moe_ff + r] = gelu_pytorch_tanh(gv) * uv;
            }
        }
        return;
    }

    threadgroup half sMem[8192];

    if (m_cnt <= 16u) {
        threadgroup half*  sX   = sMem;
        threadgroup half*  sW   = sMem + 1152u;
        threadgroup float* outG = (threadgroup float*)sMem;
        threadgroup float* outU = outG + 1024u;

        uint col_base = sgid * 8u;
        simdgroup_float8x8 CG0 = simdgroup_float8x8(0);
        simdgroup_float8x8 CG1 = simdgroup_float8x8(0);
        simdgroup_float8x8 CU0 = simdgroup_float8x8(0);
        simdgroup_float8x8 CU1 = simdgroup_float8x8(0);

        uint tm = tid >> 4;
        uint tk4 = (tid & 15u) << 2;
        bool active_x = (tm < m_cnt);
        device const float* x_row = active_x ? (x_moe + s_toks[tm] * p.hidden_size) : x_moe;

        for (uint k_base = 0u; k_base < p.hidden_size; k_base += 64u) {
            if (tm < 8u || m_cnt > 8u) {
                half4 hx = (active_x && (k_base + tk4 < p.hidden_size))
                    ? half4(*(device const float4*)(x_row + k_base + tk4))
                    : half4(0.0h);
                *(threadgroup half4*)(sX + tm * 72u + tk4) = hx;
            }
            dequant_packed_q4_0_tile64_k64_stride(g_qs, g_sc, p.moe_ff, n_blocks, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, B0;
                simdgroup_load(A0, sX + ks * 8u, 72);
                simdgroup_load(B0, sW + col_base * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(CG0, A0, B0, CG0);
                if (m_cnt > 8u) {
                    simdgroup_half8x8 A1;
                    simdgroup_load(A1, sX + 8u * 72u + ks * 8u, 72);
                    simdgroup_multiply_accumulate(CG1, A1, B0, CG1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dequant_packed_q4_0_tile64_k64_stride(u_qs, u_sc, p.moe_ff, n_blocks, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, B0;
                simdgroup_load(A0, sX + ks * 8u, 72);
                simdgroup_load(B0, sW + col_base * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(CU0, A0, B0, CU0);
                if (m_cnt > 8u) {
                    simdgroup_half8x8 A1;
                    simdgroup_load(A1, sX + 8u * 72u + ks * 8u, 72);
                    simdgroup_multiply_accumulate(CU1, A1, B0, CU1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(CG0, outG + col_base, 64);
        simdgroup_store(CU0, outU + col_base, 64);
        if (m_cnt > 8u) {
            simdgroup_store(CG1, outG + 8u * 64u + col_base, 64);
            simdgroup_store(CU1, outU + 8u * 64u + col_base, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aligned_out = ((p.moe_ff & 3u) == 0u);
        uint out4_count = m_cnt * 16u;
        if (tid < out4_count) {
            uint rn4 = tk4;
            uint tg_r = rBase + rn4;
            float4 g4 = *(threadgroup float4*)(outG + (tm << 6) + rn4);
            float4 u4 = *(threadgroup float4*)(outU + (tm << 6) + rn4);
            float4 ov = float4(
                gelu_pytorch_tanh(g4.x) * u4.x,
                gelu_pytorch_tanh(g4.y) * u4.y,
                gelu_pytorch_tanh(g4.z) * u4.z,
                gelu_pytorch_tanh(g4.w) * u4.w);
            if (aligned_out && tg_r + 3u < p.moe_ff) {
                *(device float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_r) = ov;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    if (tg_r + c < p.moe_ff) inter_bucket[(b_off + tm) * p.moe_ff + tg_r + c] = ov[c];
                }
            }
        }
        return;
    }

    if (m_cnt <= 32u) {
        threadgroup half*  sX   = sMem;
        threadgroup half*  sW   = sMem + 2304u;
        threadgroup float* outG = (threadgroup float*)sMem;
        threadgroup float* outU = outG + 2048u;

        uint sg_m = sgid >> 2;
        uint sg_n = sgid & 3u;

        simdgroup_float8x8 CG[2][2];
        simdgroup_float8x8 CU[2][2];
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                CG[i][j] = simdgroup_float8x8(0);
                CU[i][j] = simdgroup_float8x8(0);
            }
        }

        bool aligned_in = ((p.hidden_size & 3u) == 0u);
        for (uint k_base = 0u; k_base < p.hidden_size; k_base += 64u) {
            for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
                uint tm = idx4 >> 4;
                uint tk4 = (idx4 & 15u) << 2;
                uint tg_k = k_base + tk4;
                half4 hx = half4(0.0h);
                if (tm < m_cnt && tg_k < p.hidden_size) {
                    if (aligned_in || tg_k + 3u < p.hidden_size) {
                        hx = half4(*(device const float4*)(x_moe + s_toks[tm] * p.hidden_size + tg_k));
                    } else {
                        for (uint c = 0u; c < 4u; ++c) {
                            if (tg_k + c < p.hidden_size) hx[c] = half(x_moe[s_toks[tm] * p.hidden_size + tg_k + c]);
                        }
                    }
                }
                *(threadgroup half4*)(sX + tm * 72u + tk4) = hx;
            }
            dequant_packed_q4_0_tile64_k64_stride(g_qs, g_sc, p.moe_ff, n_blocks, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 72u + ks * 8u, 72);
                simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(CG[0][0], A0, B0, CG[0][0]);
                simdgroup_multiply_accumulate(CG[0][1], A0, B1, CG[0][1]);
                simdgroup_multiply_accumulate(CG[1][0], A1, B0, CG[1][0]);
                simdgroup_multiply_accumulate(CG[1][1], A1, B1, CG[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dequant_packed_q4_0_tile64_k64_stride(u_qs, u_sc, p.moe_ff, n_blocks, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 72u + ks * 8u, 72);
                simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(CU[0][0], A0, B0, CU[0][0]);
                simdgroup_multiply_accumulate(CU[0][1], A0, B1, CU[0][1]);
                simdgroup_multiply_accumulate(CU[1][0], A1, B0, CU[1][0]);
                simdgroup_multiply_accumulate(CU[1][1], A1, B1, CU[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                uint off = (sg_m * 16u + uint(i) * 8u) * 64u + sg_n * 16u + uint(j) * 8u;
                simdgroup_store(CG[i][j], outG + off, 64);
                simdgroup_store(CU[i][j], outU + off, 64);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aligned_out = ((p.moe_ff & 3u) == 0u);
        uint out4_count = m_cnt * 16u;
        for (uint idx4 = tid; idx4 < out4_count; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint rn4 = (idx4 & 15u) << 2;
            uint tg_r = rBase + rn4;
            float4 g4 = *(threadgroup float4*)(outG + (tm << 6) + rn4);
            float4 u4 = *(threadgroup float4*)(outU + (tm << 6) + rn4);
            float4 ov = float4(
                gelu_pytorch_tanh(g4.x) * u4.x,
                gelu_pytorch_tanh(g4.y) * u4.y,
                gelu_pytorch_tanh(g4.z) * u4.z,
                gelu_pytorch_tanh(g4.w) * u4.w);
            if (aligned_out && tg_r + 3u < p.moe_ff) {
                *(device float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_r) = ov;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    if (tg_r + c < p.moe_ff) inter_bucket[(b_off + tm) * p.moe_ff + tg_r + c] = ov[c];
                }
            }
        }
        return;
    }

    threadgroup half*  sX   = sMem;
    threadgroup half*  sW   = sMem + 4096u;
    threadgroup float* outG = (threadgroup float*)sMem;
    threadgroup float* outU = outG + 2048u;

    uint sg_m = sgid >> 1;
    uint sg_n = sgid & 1u;

    simdgroup_float8x8 CG[2][4];
    simdgroup_float8x8 CU[2][4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            CG[i][j] = simdgroup_float8x8(0);
            CU[i][j] = simdgroup_float8x8(0);
        }
    }

    for (uint k_base = 0u; k_base < p.hidden_size; k_base += 64u) {
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint tk4 = (idx4 & 15u) << 2;
            uint tg_k = k_base + tk4;
            half4 hx = half4(0.0h);
            if (tm < m_cnt && tg_k < p.hidden_size) {
                hx = half4(*(device const float4*)(x_moe + s_toks[tm] * p.hidden_size + tg_k));
            }
            *(threadgroup half4*)(sX + (tm << 6) + tk4) = hx;
        }
        dequant_packed_q4_0_tile64_k64_stride(g_qs, g_sc, p.moe_ff, n_blocks, rBase, k_base, sW, 64u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CG[0][0], A0, B0, CG[0][0]);
            simdgroup_multiply_accumulate(CG[0][1], A0, B1, CG[0][1]);
            simdgroup_multiply_accumulate(CG[0][2], A0, B2, CG[0][2]);
            simdgroup_multiply_accumulate(CG[0][3], A0, B3, CG[0][3]);
            simdgroup_multiply_accumulate(CG[1][0], A1, B0, CG[1][0]);
            simdgroup_multiply_accumulate(CG[1][1], A1, B1, CG[1][1]);
            simdgroup_multiply_accumulate(CG[1][2], A1, B2, CG[1][2]);
            simdgroup_multiply_accumulate(CG[1][3], A1, B3, CG[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_packed_q4_0_tile64_k64_stride(u_qs, u_sc, p.moe_ff, n_blocks, rBase, k_base, sW, 64u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CU[0][0], A0, B0, CU[0][0]);
            simdgroup_multiply_accumulate(CU[0][1], A0, B1, CU[0][1]);
            simdgroup_multiply_accumulate(CU[0][2], A0, B2, CU[0][2]);
            simdgroup_multiply_accumulate(CU[0][3], A0, B3, CU[0][3]);
            simdgroup_multiply_accumulate(CU[1][0], A1, B0, CU[1][0]);
            simdgroup_multiply_accumulate(CU[1][1], A1, B1, CU[1][1]);
            simdgroup_multiply_accumulate(CU[1][2], A1, B2, CU[1][2]);
            simdgroup_multiply_accumulate(CU[1][3], A1, B3, CU[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool aligned_out = ((p.moe_ff & 3u) == 0u);
    for (uint i = 0u; i < 2u; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(CG[i][j], outG + (sg_m * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
            simdgroup_store(CU[i][j], outU + (sg_m * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
            uint row32 = idx4 >> 4;
            uint rn4 = (idx4 & 15u) << 2;
            uint tm = (row32 >> 3) * 16u + i * 8u + (row32 & 7u);
            uint tg_r = rBase + rn4;
            if (tm < m_cnt) {
                float4 g4 = *(threadgroup float4*)(outG + (row32 << 6) + rn4);
                float4 u4 = *(threadgroup float4*)(outU + (row32 << 6) + rn4);
                float4 ov = float4(
                    gelu_pytorch_tanh(g4.x) * u4.x,
                    gelu_pytorch_tanh(g4.y) * u4.y,
                    gelu_pytorch_tanh(g4.z) * u4.z,
                    gelu_pytorch_tanh(g4.w) * u4.w);
                if (aligned_out && tg_r + 3u < p.moe_ff) {
                    *(device float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_r) = ov;
                } else {
                    for (uint c = 0u; c < 4u; ++c) {
                        if (tg_r + c < p.moe_ff) inter_bucket[(b_off + tm) * p.moe_ff + tg_r + c] = ov[c];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Indirectly dispatched Down projection over LoopyMoeQ4_0 slab with dedicated BM=8/16/32/64 MMA paths.
kernel void moe_prefill_down_packed(
    device const float* inter_bucket     [[buffer(0)]],
    device const uchar* moe_slab         [[buffer(1)]],
    device const MoePrefillPlan* plan    [[buffer(2)]],
    device float* moe_partial            [[buffer(3)]],
    constant PackedMoeGroupedParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tile_idx = tgid.y;
    if (tile_idx >= plan->num_tiles) return;
    uint rBase = tgid.x * 64u;
    if (rBase >= p.hidden_size) return;

    MoePrefillTile tile = plan->tiles[tile_idx];
    uint e = tile.expert_id;
    uint b_off = tile.bucket_offset;
    uint m_cnt = tile.m_count;

    device const uchar* eb = moe_slab + e * p.expert_slab_stride;
    device const uint4* d_qs = (device const uint4*)(eb + p.down_qs_off);
    device const half4* d_sc = (device const half4*)(eb + p.down_scales_off);
    uint n_blocks = p.moe_ff >> 5;

    threadgroup uint  s_slots[MOE_PREFILL_TILE_M];
    threadgroup float s_weights[MOE_PREFILL_TILE_M];
    if (tid < m_cnt) {
        uint bp = b_off + tid;
        s_slots[tid]   = plan->bucket_toks[bp] * p.top_k + plan->bucket_kslots[bp];
        s_weights[tid] = plan->bucket_weights[bp];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_cnt == 1u) {
        device const float* xp = inter_bucket + b_off * p.moe_ff;
        uint row_tiles = (p.hidden_size + 3u) >> 2;
        uint tile0 = (rBase >> 2) + sgid * 2u;
        uint slot = s_slots[0];
        float w = s_weights[0];
        for (uint it = 0u; it < 2u; ++it) {
            uint tr = tile0 + it;
            if (tr >= row_tiles) break;
            float val = dot_tile4_packed_q4_0_sg(d_qs, d_sc, tr, n_blocks, xp, lane);
            if (lane < 4u) {
                uint r = tr * 4u + lane;
                if (r < p.hidden_size) moe_partial[slot * p.hidden_size + r] = val * w;
            }
        }
        return;
    }

    threadgroup half sMem[8192];

    if (m_cnt <= 16u) {
        threadgroup half*  sX      = sMem;
        threadgroup half*  sW      = sMem + 1152u;
        threadgroup float* outTile = (threadgroup float*)sMem;

        uint col_base = sgid * 8u;
        simdgroup_float8x8 C0 = simdgroup_float8x8(0);
        simdgroup_float8x8 C1 = simdgroup_float8x8(0);

        uint tm = tid >> 4;
        uint tk4 = (tid & 15u) << 2;
        bool active_x = (tm < m_cnt);
        device const float* ib_row = active_x ? (inter_bucket + (b_off + tm) * p.moe_ff) : inter_bucket;

        for (uint k_base = 0u; k_base < p.moe_ff; k_base += 64u) {
            if (tm < 8u || m_cnt > 8u) {
                half4 hx = (active_x && (k_base + tk4 < p.moe_ff))
                    ? half4(*(device const float4*)(ib_row + k_base + tk4))
                    : half4(0.0h);
                *(threadgroup half4*)(sX + tm * 72u + tk4) = hx;
            }
            dequant_packed_q4_0_tile64_k64_stride(d_qs, d_sc, p.hidden_size, n_blocks, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, B0;
                simdgroup_load(A0, sX + ks * 8u, 72);
                simdgroup_load(B0, sW + col_base * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C0, A0, B0, C0);
                if (m_cnt > 8u) {
                    simdgroup_half8x8 A1;
                    simdgroup_load(A1, sX + 8u * 72u + ks * 8u, 72);
                    simdgroup_multiply_accumulate(C1, A1, B0, C1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(C0, outTile + col_base, 64);
        if (m_cnt > 8u) {
            simdgroup_store(C1, outTile + 8u * 64u + col_base, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aligned_out = ((p.hidden_size & 3u) == 0u);
        uint out4_count = m_cnt * 16u;
        if (tid < out4_count) {
            uint rn4 = tk4;
            uint slot = s_slots[tm];
            float w = s_weights[tm];
            uint tg_r = rBase + rn4;
            float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4) * w;
            if (aligned_out && tg_r + 3u < p.hidden_size) {
                *(device float4*)(moe_partial + slot * p.hidden_size + tg_r) = ov;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    if (tg_r + c < p.hidden_size) moe_partial[slot * p.hidden_size + tg_r + c] = ov[c];
                }
            }
        }
        return;
    }

    if (m_cnt <= 32u) {
        threadgroup half*  sX      = sMem;
        threadgroup half*  sW      = sMem + 2304u;
        threadgroup float* outTile = (threadgroup float*)sMem;

        uint sg_m = sgid >> 2;
        uint sg_n = sgid & 3u;

        simdgroup_float8x8 C[2][2];
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                C[i][j] = simdgroup_float8x8(0);
            }
        }

        bool aligned_in = ((p.moe_ff & 3u) == 0u);
        for (uint k_base = 0u; k_base < p.moe_ff; k_base += 64u) {
            for (uint idx4 = tid; idx4 < 512u; idx4 += 256u) {
                uint tm = idx4 >> 4;
                uint tk4 = (idx4 & 15u) << 2;
                uint tg_k = k_base + tk4;
                half4 hx = half4(0.0h);
                if (tm < m_cnt && tg_k < p.moe_ff) {
                    if (aligned_in || tg_k + 3u < p.moe_ff) {
                        hx = half4(*(device const float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_k));
                    } else {
                        for (uint c = 0u; c < 4u; ++c) {
                            if (tg_k + c < p.moe_ff) hx[c] = half(inter_bucket[(b_off + tm) * p.moe_ff + tg_k + c]);
                        }
                    }
                }
                *(threadgroup half4*)(sX + tm * 72u + tk4) = hx;
            }
            dequant_packed_q4_0_tile64_k64_stride(d_qs, d_sc, p.hidden_size, n_blocks, rBase, k_base, sW, 72u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 72u + ks * 8u, 72);
                simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 72u + ks * 8u, 72);
                simdgroup_load(B0, sW + (sg_n * 16u + 0u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_load(B1, sW + (sg_n * 16u + 8u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
                simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                simdgroup_store(C[i][j], outTile + (sg_m * 16u + uint(i) * 8u) * 64u + sg_n * 16u + uint(j) * 8u, 64);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aligned_out = ((p.hidden_size & 3u) == 0u);
        uint out4_count = m_cnt * 16u;
        for (uint idx4 = tid; idx4 < out4_count; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint rn4 = (idx4 & 15u) << 2;
            uint slot = s_slots[tm];
            float w = s_weights[tm];
            uint tg_r = rBase + rn4;
            float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4) * w;
            if (aligned_out && tg_r + 3u < p.hidden_size) {
                *(device float4*)(moe_partial + slot * p.hidden_size + tg_r) = ov;
            } else {
                for (uint c = 0u; c < 4u; ++c) {
                    if (tg_r + c < p.hidden_size) moe_partial[slot * p.hidden_size + tg_r + c] = ov[c];
                }
            }
        }
        return;
    }

    threadgroup half*  sX      = sMem;
    threadgroup half*  sW      = sMem + 4096u;
    threadgroup float* outTile = (threadgroup float*)sMem;

    uint sg_m = sgid >> 1;
    uint sg_n = sgid & 1u;

    simdgroup_float8x8 C[2][4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) C[i][j] = simdgroup_float8x8(0);
    }

    for (uint k_base = 0u; k_base < p.moe_ff; k_base += 64u) {
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint tm = idx4 >> 4;
            uint tk4 = (idx4 & 15u) << 2;
            uint tg_k = k_base + tk4;
            half4 hx = half4(0.0h);
            if (tm < m_cnt && tg_k < p.moe_ff) {
                hx = half4(*(device const float4*)(inter_bucket + (b_off + tm) * p.moe_ff + tg_k));
            }
            *(threadgroup half4*)(sX + (tm << 6) + tk4) = hx;
        }
        dequant_packed_q4_0_tile64_k64_stride(d_qs, d_sc, p.hidden_size, n_blocks, rBase, k_base, sW, 64u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 8u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 64u + ks * 8u, 64);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 64u + ks * 8u, 64);
            simdgroup_load(B0, sW + (sg_n * 32u + 0u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (sg_n * 32u + 8u)  * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B2, sW + (sg_n * 32u + 16u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_load(B3, sW + (sg_n * 32u + 24u) * 64u + ks * 8u, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[0][2], A0, B2, C[0][2]);
            simdgroup_multiply_accumulate(C[0][3], A0, B3, C[0][3]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_multiply_accumulate(C[1][2], A1, B2, C[1][2]);
            simdgroup_multiply_accumulate(C[1][3], A1, B3, C[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(C[i][j], outTile + (sg_m * 16u + uint(i) * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool aligned_out = ((p.hidden_size & 3u) == 0u);
    uint out4_count = m_cnt * 16u;
    for (uint idx4 = tid; idx4 < out4_count; idx4 += 256u) {
        uint tm = idx4 >> 4;
        uint rn4 = (idx4 & 15u) << 2;
        uint slot = s_slots[tm];
        float w = s_weights[tm];
        uint tg_r = rBase + rn4;
        float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4) * w;
        if (aligned_out && tg_r + 3u < p.hidden_size) {
            *(device float4*)(moe_partial + slot * p.hidden_size + tg_r) = ov;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (tg_r + c < p.hidden_size) moe_partial[slot * p.hidden_size + tg_r + c] = ov[c];
            }
        }
    }
}
