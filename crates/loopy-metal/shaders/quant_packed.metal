// Aligned 128-bit uint4 + simdgroup_half8x8 kernels for .loopy-pack LoopyQ4_0 layouts.
// Expects common.metal and quant.metal prepended at compile time.

struct PackedLinearParams {
    uint n_rows;
    uint n_cols;
    uint n_tok;
    uint _pad;
};

struct PackedQkvParams {
    uint q_rows;
    uint k_rows;
    uint v_rows;
    uint n_cols;
    uint n_tok;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// High-bandwidth n_tok=1 GEMV for LoopyQ4_0: 128 threads (4 simdgroups = 4 tiles = 16 rows/TG).
// Grid: (ceil(ceil(n_rows / 4) / 4), 1, 1), Threads/TG: (128, 1, 1).
kernel void quant_packed_gemv_q4_0(
    device const uint4* qs      [[buffer(0)]],
    device const half4* scales  [[buffer(1)]],
    device const float* x       [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant PackedLinearParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row_tiles = (p.n_rows + 3u) >> 2;
    uint tile_r = tgid * 4u + sgid;
    if (tile_r >= row_tiles) return;

    uint n_blocks = p.n_cols >> 5;
    float acc = dot_tile4_packed_q4_0_sg(qs, scales, tile_r, n_blocks, x, lane);
    if (lane < 4u) {
        uint r = tile_r * 4u + lane;
        if (r < p.n_rows) y[r] = acc;
    }
}

// Fused n_tok=1 QKV GEMV on LoopyQ4_0: 128 threads (4 sgs = 16 rows/TG across Q, K, and V if !FC_K_EQ_V).
// Grid: (ceil((q_tiles + k_tiles + (!FC_K_EQ_V ? v_tiles : 0)) / 4), 1, 1), Threads/TG: (128, 1, 1).
kernel void quant_packed_qkv_q4_0(
    device const float* x_norm    [[buffer(0)]],
    device const uint4* q_qs      [[buffer(1)]],
    device const half4* q_scales  [[buffer(2)]],
    device const uint4* k_qs      [[buffer(3)]],
    device const half4* k_scales  [[buffer(4)]],
    device const uint4* v_qs      [[buffer(5)]],
    device const half4* v_scales  [[buffer(6)]],
    device float* q_out           [[buffer(7)]],
    device float* k_out           [[buffer(8)]],
    device float* v_out           [[buffer(9)]],
    constant PackedQkvParams& p   [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint q_tiles = (p.q_rows + 3u) >> 2;
    uint k_tiles = (p.k_rows + 3u) >> 2;
    uint v_tiles = FC_K_EQ_V ? 0u : ((p.v_rows + 3u) >> 2);
    uint tot_tiles = q_tiles + k_tiles + v_tiles;

    uint g_tile = tgid * 4u + sgid;
    if (g_tile >= tot_tiles) return;

    uint n_blocks = p.n_cols >> 5;
    device const uint4* qs;
    device const half4* sc;
    device float* out_ptr;
    uint local_tile;
    uint max_rows;

    if (g_tile < q_tiles) {
        qs = q_qs;
        sc = q_scales;
        out_ptr = q_out;
        local_tile = g_tile;
        max_rows = p.q_rows;
    } else if (g_tile < q_tiles + k_tiles) {
        qs = k_qs;
        sc = k_scales;
        out_ptr = k_out;
        local_tile = g_tile - q_tiles;
        max_rows = p.k_rows;
    } else {
        qs = v_qs;
        sc = v_scales;
        out_ptr = v_out;
        local_tile = g_tile - q_tiles - k_tiles;
        max_rows = p.v_rows;
    }

    float acc = dot_tile4_packed_q4_0_sg(qs, sc, local_tile, n_blocks, x_norm, lane);
    if (lane < 4u) {
        uint r = local_tile * 4u + lane;
        if (r < max_rows) out_ptr[r] = acc;
    }
}

template <uint TG_THREADS, typename SXType>
inline void load_sx_chunk_q4p(
    device const float* X,
    uint n_cols,
    uint k_base,
    uint chunk_elems,
    uint chunk_stride,
    uint slice_toks,
    threadgroup SXType* sX,
    uint tid)
{
    for (uint t = 0u; t < FC_N_TOK; ++t) {
        device const float* xp = X + t * n_cols + k_base;
        threadgroup SXType* dst = sX + t * chunk_stride;
        bool active_t = (t < slice_toks);
        for (uint k = tid * 4u; k < chunk_elems; k += TG_THREADS * 4u) {
            uint wk = k ^ ((k & 0xE0u) >> 3);
            float4 v = active_t ? *(device const float4*)(xp + k) : float4(0.0f);
            if (sizeof(SXType) == 2u) {
                *(threadgroup half4*)(dst + wk) = half4(v);
            } else {
                *(threadgroup float4*)(dst + wk) = v;
            }
        }
    }
}

template <uint TG_TILES, uint CAP4, uint CAP8, typename SXType>
inline void gemv_ntok_packed_q4_0_impl(
    device const uint4* qs,
    device const half4* scales,
    device const float* x,
    device float* y,
    uint n_rows,
    uint n_cols,
    uint n_tok,
    threadgroup SXType* sX,
    uint2 tgid,
    uint tid,
    uint sgid,
    uint lane)
{
    uint row_tiles = (n_rows + 3u) >> 2;
    if (tgid.x * TG_TILES >= row_tiles || tgid.y * 8u >= n_tok) return;
    uint tok_base = tgid.y * 8u;
    uint slice_toks = min(FC_N_TOK, n_tok - tok_base);
    uint tile_r = tgid.x * TG_TILES + sgid;
    bool valid_tile = (tile_r < row_tiles);

    uint n_blocks = n_cols >> 5;
    uint chunk_cap = (sizeof(SXType) == 2u)
        ? ((FC_N_TOK <= 4u) ? CAP4 : ((FC_N_TOK <= 8u) ? CAP8 : 512u))
        : ((FC_N_TOK <= 2u) ? 2048u : ((FC_N_TOK <= 4u) ? 1024u : 512u));

    float4 a = float4(0.0f), b = float4(0.0f), c = float4(0.0f), d = float4(0.0f);
    for (uint k_base = 0u; k_base < n_cols; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, n_cols - k_base);
        load_sx_chunk_q4p<TG_TILES * 32u>(x + tok_base * n_cols, n_cols, k_base, chunk_elems, chunk_cap, slice_toks, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_tile) {
            uint k_blk_base = k_base >> 5;
            uint cur_blocks = chunk_elems >> 5;
            if (FC_N_TOK <= 4u) {
                dot_tile4_packed_q4_0_chunk_sx_16<1u>(
                    qs, scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, a, b, c, d);
            } else if (FC_N_TOK <= 8u) {
                dot_tile4_packed_q4_0_chunk_sx_16<2u>(
                    qs, scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, a, b, c, d);
            } else {
                dot_tile4_packed_q4_0_chunk_sx_16<3u>(
                    qs, scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, a, b, c, d);
            }
        }
        if (k_base + chunk_cap < n_cols) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!valid_tile) return;
    a = xor_reduce_tile4(a);
    if (FC_N_TOK > 4u && slice_toks > 4u) b = xor_reduce_tile4(b);
    if (FC_N_TOK > 8u && slice_toks > 8u) { c = xor_reduce_tile4(c); d = xor_reduce_tile4(d); }
    if (lane < 4u) {
        uint r = tile_r * 4u + lane;
        if (r < n_rows) {
            if (FC_N_TOK > 0u && 0u < slice_toks)   y[(tok_base + 0u) * n_rows + r] = a.x;
            if (FC_N_TOK > 1u && 1u < slice_toks)   y[(tok_base + 1u) * n_rows + r] = a.y;
            if (FC_N_TOK > 2u && 2u < slice_toks)   y[(tok_base + 2u) * n_rows + r] = a.z;
            if (FC_N_TOK > 3u && 3u < slice_toks)   y[(tok_base + 3u) * n_rows + r] = a.w;
            if (FC_N_TOK > 4u && 4u < slice_toks)   y[(tok_base + 4u) * n_rows + r] = b.x;
            if (FC_N_TOK > 5u && 5u < slice_toks)   y[(tok_base + 5u) * n_rows + r] = b.y;
            if (FC_N_TOK > 6u && 6u < slice_toks)   y[(tok_base + 6u) * n_rows + r] = b.z;
            if (FC_N_TOK > 7u && 7u < slice_toks)   y[(tok_base + 7u) * n_rows + r] = b.w;
            if (FC_N_TOK > 8u && 8u < slice_toks)   y[(tok_base + 8u) * n_rows + r] = c.x;
            if (FC_N_TOK > 9u && 9u < slice_toks)   y[(tok_base + 9u) * n_rows + r] = c.y;
            if (FC_N_TOK > 10u && 10u < slice_toks) y[(tok_base + 10u) * n_rows + r] = c.z;
            if (FC_N_TOK > 11u && 11u < slice_toks) y[(tok_base + 11u) * n_rows + r] = c.w;
            if (FC_N_TOK > 12u && 12u < slice_toks) y[(tok_base + 12u) * n_rows + r] = d.x;
            if (FC_N_TOK > 13u && 13u < slice_toks) y[(tok_base + 13u) * n_rows + r] = d.y;
            if (FC_N_TOK > 14u && 14u < slice_toks) y[(tok_base + 14u) * n_rows + r] = d.z;
            if (FC_N_TOK > 15u && 15u < slice_toks) y[(tok_base + 15u) * n_rows + r] = d.w;
        }
    }
}

// High-reuse 32-row/TG verify GEMV over LoopyQ4_0 (FP32 sX, 256 threads, <= 16 KB TG).
// Grid: (ceil(ceil(n_rows / 4) / 8), n_slices, 1), Threads/TG: (256, 1, 1).
kernel void quant_packed_gemv_ntok_fsx_q4_0(
    device const uint4* qs      [[buffer(0)]],
    device const half4* scales  [[buffer(1)]],
    device const float* x       [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant PackedLinearParams& p [[buffer(4)]],
    threadgroup float* sX       [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    gemv_ntok_packed_q4_0_impl<8u, 2048u, 1024u>(qs, scales, x, y, p.n_rows, p.n_cols, p.n_tok, sX, tgid, tid, sgid, lane);
}

// High-reuse 32-row/TG verify GEMV over LoopyQ4_0 (FP16 sX, 256 threads, <= 16 KB TG).
// Grid: (ceil(ceil(n_rows / 4) / 8), n_slices, 1), Threads/TG: (256, 1, 1).
kernel void quant_packed_gemv_ntok_hsx_q4_0(
    device const uint4* qs      [[buffer(0)]],
    device const half4* scales  [[buffer(1)]],
    device const float* x       [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant PackedLinearParams& p [[buffer(4)]],
    threadgroup half* sX        [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    gemv_ntok_packed_q4_0_impl<8u, 2048u, 1024u>(qs, scales, x, y, p.n_rows, p.n_cols, p.n_tok, sX, tgid, tid, sgid, lane);
}

template <uint TG_TILES, uint CAP4, uint CAP8, typename SXType>
inline void qkv_ntok_packed_q4_0_impl(
    device const float* x_norm,
    device const uint4* q_qs,
    device const half4* q_scales,
    device const uint4* k_qs,
    device const half4* k_scales,
    device const uint4* v_qs,
    device const half4* v_scales,
    device float* q_out,
    device float* k_out,
    device float* v_out,
    constant PackedQkvParams& p,
    threadgroup SXType* sX,
    uint2 tgid,
    uint tid,
    uint sgid,
    uint lane)
{
    uint q_tiles = (p.q_rows + 3u) >> 2;
    uint k_tiles = (p.k_rows + 3u) >> 2;
    uint v_tiles = FC_K_EQ_V ? 0u : ((p.v_rows + 3u) >> 2);
    uint tot_tiles = q_tiles + k_tiles + v_tiles;
    if (tgid.x * TG_TILES >= tot_tiles || tgid.y * 8u >= p.n_tok) return;

    uint tok_base = tgid.y * 8u;
    uint slice_toks = min(FC_N_TOK, p.n_tok - tok_base);
    uint g_tile = tgid.x * TG_TILES + sgid;
    bool valid_tile = (g_tile < tot_tiles);

    device const uint4* qs = q_qs;
    device const half4* sc = q_scales;
    device float* out_ptr = q_out;
    uint local_tile = g_tile;
    uint max_rows = p.q_rows;

    if (valid_tile) {
        if (g_tile < q_tiles) {
            qs = q_qs; sc = q_scales; out_ptr = q_out; local_tile = g_tile; max_rows = p.q_rows;
        } else if (g_tile < q_tiles + k_tiles) {
            qs = k_qs; sc = k_scales; out_ptr = k_out; local_tile = g_tile - q_tiles; max_rows = p.k_rows;
        } else {
            qs = v_qs; sc = v_scales; out_ptr = v_out; local_tile = g_tile - q_tiles - k_tiles; max_rows = p.v_rows;
        }
    }

    uint n_blocks = p.n_cols >> 5;
    uint chunk_cap = (sizeof(SXType) == 2u)
        ? ((FC_N_TOK <= 4u) ? CAP4 : ((FC_N_TOK <= 8u) ? CAP8 : 512u))
        : ((FC_N_TOK <= 2u) ? 2048u : ((FC_N_TOK <= 4u) ? 1024u : 512u));

    float4 a = float4(0.0f), b = float4(0.0f), c = float4(0.0f), d = float4(0.0f);
    for (uint k_base = 0u; k_base < p.n_cols; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.n_cols - k_base);
        load_sx_chunk_q4p<TG_TILES * 32u>(x_norm + tok_base * p.n_cols, p.n_cols, k_base, chunk_elems, chunk_cap, slice_toks, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_tile) {
            uint k_blk_base = k_base >> 5;
            uint cur_blocks = chunk_elems >> 5;
            if (FC_N_TOK <= 4u) {
                dot_tile4_packed_q4_0_chunk_sx_16<1u>(
                    qs, sc, local_tile, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, a, b, c, d);
            } else if (FC_N_TOK <= 8u) {
                dot_tile4_packed_q4_0_chunk_sx_16<2u>(
                    qs, sc, local_tile, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, a, b, c, d);
            } else {
                dot_tile4_packed_q4_0_chunk_sx_16<3u>(
                    qs, sc, local_tile, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, a, b, c, d);
            }
        }
        if (k_base + chunk_cap < p.n_cols) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!valid_tile) return;
    a = xor_reduce_tile4(a);
    if (FC_N_TOK > 4u && slice_toks > 4u) b = xor_reduce_tile4(b);
    if (FC_N_TOK > 8u && slice_toks > 8u) { c = xor_reduce_tile4(c); d = xor_reduce_tile4(d); }
    if (lane < 4u) {
        uint r = local_tile * 4u + lane;
        if (r < max_rows) {
            if (FC_N_TOK > 0u && 0u < slice_toks)   out_ptr[(tok_base + 0u) * max_rows + r] = a.x;
            if (FC_N_TOK > 1u && 1u < slice_toks)   out_ptr[(tok_base + 1u) * max_rows + r] = a.y;
            if (FC_N_TOK > 2u && 2u < slice_toks)   out_ptr[(tok_base + 2u) * max_rows + r] = a.z;
            if (FC_N_TOK > 3u && 3u < slice_toks)   out_ptr[(tok_base + 3u) * max_rows + r] = a.w;
            if (FC_N_TOK > 4u && 4u < slice_toks)   out_ptr[(tok_base + 4u) * max_rows + r] = b.x;
            if (FC_N_TOK > 5u && 5u < slice_toks)   out_ptr[(tok_base + 5u) * max_rows + r] = b.y;
            if (FC_N_TOK > 6u && 6u < slice_toks)   out_ptr[(tok_base + 6u) * max_rows + r] = b.z;
            if (FC_N_TOK > 7u && 7u < slice_toks)   out_ptr[(tok_base + 7u) * max_rows + r] = b.w;
            if (FC_N_TOK > 8u && 8u < slice_toks)   out_ptr[(tok_base + 8u) * max_rows + r] = c.x;
            if (FC_N_TOK > 9u && 9u < slice_toks)   out_ptr[(tok_base + 9u) * max_rows + r] = c.y;
            if (FC_N_TOK > 10u && 10u < slice_toks) out_ptr[(tok_base + 10u) * max_rows + r] = c.z;
            if (FC_N_TOK > 11u && 11u < slice_toks) out_ptr[(tok_base + 11u) * max_rows + r] = c.w;
            if (FC_N_TOK > 12u && 12u < slice_toks) out_ptr[(tok_base + 12u) * max_rows + r] = d.x;
            if (FC_N_TOK > 13u && 13u < slice_toks) out_ptr[(tok_base + 13u) * max_rows + r] = d.y;
            if (FC_N_TOK > 14u && 14u < slice_toks) out_ptr[(tok_base + 14u) * max_rows + r] = d.z;
            if (FC_N_TOK > 15u && 15u < slice_toks) out_ptr[(tok_base + 15u) * max_rows + r] = d.w;
        }
    }
}

kernel void quant_packed_qkv_ntok_fsx_q4_0(
    device const float* x_norm    [[buffer(0)]],
    device const uint4* q_qs      [[buffer(1)]],
    device const half4* q_scales  [[buffer(2)]],
    device const uint4* k_qs      [[buffer(3)]],
    device const half4* k_scales  [[buffer(4)]],
    device const uint4* v_qs      [[buffer(5)]],
    device const half4* v_scales  [[buffer(6)]],
    device float* q_out           [[buffer(7)]],
    device float* k_out           [[buffer(8)]],
    device float* v_out           [[buffer(9)]],
    constant PackedQkvParams& p   [[buffer(10)]],
    threadgroup float* sX         [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    qkv_ntok_packed_q4_0_impl<8u, 2048u, 1024u>(x_norm, q_qs, q_scales, k_qs, k_scales, v_qs, v_scales, q_out, k_out, v_out, p, sX, tgid, tid, sgid, lane);
}

kernel void quant_packed_qkv_ntok_hsx_q4_0(
    device const float* x_norm    [[buffer(0)]],
    device const uint4* q_qs      [[buffer(1)]],
    device const half4* q_scales  [[buffer(2)]],
    device const uint4* k_qs      [[buffer(3)]],
    device const half4* k_scales  [[buffer(4)]],
    device const uint4* v_qs      [[buffer(5)]],
    device const half4* v_scales  [[buffer(6)]],
    device float* q_out           [[buffer(7)]],
    device float* k_out           [[buffer(8)]],
    device float* v_out           [[buffer(9)]],
    constant PackedQkvParams& p   [[buffer(10)]],
    threadgroup half* sX          [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    qkv_ntok_packed_q4_0_impl<8u, 2048u, 1024u>(x_norm, q_qs, q_scales, k_qs, k_scales, v_qs, v_scales, q_out, k_out, v_out, p, sX, tgid, tid, sgid, lane);
}

// Coalesced 128-bit uint4 BN=32, BK=128 small-batch MMA implementation (BM=8 for n_tok<=8, BM=16 for 9..=16).
// 128 threads (4 simdgroups = 8 rows each). sMem: BM*136 (sX) + 32*136 (sW) halves.
inline void mma_packed_q4_0_32x128_impl(
    device const uint4* qs,
    device const half4* scales,
    device const float* x,
    device float* y,
    uint n_rows,
    uint n_cols,
    uint n_tok,
    uint rBase,
    uint tid,
    uint sgid,
    threadgroup half* sMem)
{
    uint n_blocks = n_cols >> 5;
    const uint BM = (FC_N_TOK <= 8u) ? 8u : 16u;

    threadgroup half* sX = sMem;
    threadgroup half* sW = sMem + BM * 136u;
    threadgroup float* outTile = (threadgroup float*)sMem;

    simdgroup_float8x8 C0 = simdgroup_float8x8(0);
    simdgroup_float8x8 C1 = simdgroup_float8x8(0);
    uint col_base = sgid * 8u;

    for (uint b_base = 0u; b_base < n_blocks; b_base += 4u) {
        uint k_col = b_base << 5;
        for (uint idx4 = tid; idx4 < (BM << 5); idx4 += 128u) {
            uint tm  = idx4 >> 5;
            uint tk4 = (idx4 & 31u) << 2;
            half4 hx = (tm < n_tok && k_col + tk4 < n_cols)
                ? half4(*(device const float4*)(x + tm * n_cols + k_col + tk4))
                : half4(0.0h);
            *(threadgroup half4*)(sX + tm * 136u + tk4) = hx;
        }
        uint4 qv;
        half d;
        load_packed_q4_0_blk32_k128_regs(qs, scales, n_rows, n_blocks, rBase, b_base, tid, qv, d);
        store_packed_q4_0_blk32_k128_sw(qv, d, sW, 136u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ks_end = min(n_blocks - b_base, 4u) << 2;
        for (uint ks = 0u; ks < ks_end; ++ks) {
            simdgroup_half8x8 A0, B0;
            simdgroup_load(A0, sX + ks * 8u, 136);
            simdgroup_load(B0, sW + col_base * 136u + ks * 8u, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C0, A0, B0, C0);
            if (BM == 16u) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, sX + 8u * 136u + ks * 8u, 136);
                simdgroup_multiply_accumulate(C1, A1, B0, C1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C0, outTile + col_base, 32);
    if (BM == 16u) {
        simdgroup_store(C1, outTile + 8u * 32u + col_base, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out4_count = n_tok * 8u;
    bool aligned_out = ((n_rows & 3u) == 0u);
    for (uint idx4 = tid; idx4 < out4_count; idx4 += 128u) {
        uint tm = idx4 >> 3;
        uint rn4 = (idx4 & 7u) << 2;
        uint tg_r = rBase + rn4;
        float4 ov = *(threadgroup float4*)(outTile + (tm << 5) + rn4);
        if (aligned_out && tg_r + 3u < n_rows) {
            *(device float4*)(y + tm * n_rows + tg_r) = ov;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (tg_r + c < n_rows) y[tm * n_rows + tg_r + c] = ov[c];
            }
        }
    }
}

// Verify / small-batch MMA GEMM for n_tok = 2..=16 directly from LoopyQ4_0 (BN=32, BK=128, 128 threads).
// Grid: (ceil(n_rows / 32), 1, 1), Threads/TG: (128, 1, 1).
kernel void quant_packed_mma_q4_0(
    device const uint4* qs      [[buffer(0)]],
    device const half4* scales  [[buffer(1)]],
    device const float* x       [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant PackedLinearParams& p [[buffer(4)]],
    threadgroup half* sMem      [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid * 32u;
    if (rBase >= p.n_rows || p.n_tok == 0u) return;

    mma_packed_q4_0_32x128_impl(qs, scales, x, y, p.n_rows, p.n_cols, p.n_tok, rBase, tid, sgid, sMem);
}

// Fused QKV verify / small-batch MMA GEMM for n_tok = 2..=16 on LoopyQ4_0 (BN=32, BK=128, 128 threads).
// Grid: (ceil(q_rows/32) + ceil(k_rows/32) + (!FC_K_EQ_V ? ceil(v_rows/32) : 0), 1, 1), Threads/TG: (128, 1, 1).
kernel void quant_packed_qkv_mma_q4_0(
    device const float* X         [[buffer(0)]],
    device const uint4* q_qs      [[buffer(1)]],
    device const half4* q_scales  [[buffer(2)]],
    device const uint4* k_qs      [[buffer(3)]],
    device const half4* k_scales  [[buffer(4)]],
    device const uint4* v_qs      [[buffer(5)]],
    device const half4* v_scales  [[buffer(6)]],
    device float* q_out           [[buffer(7)]],
    device float* k_out           [[buffer(8)]],
    device float* v_out           [[buffer(9)]],
    constant PackedQkvParams& p   [[buffer(10)]],
    threadgroup half* sMem        [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    if (p.n_tok == 0u) return;
    uint q_blk = (p.q_rows + 31u) >> 5;
    uint k_blk = (p.k_rows + 31u) >> 5;
    uint v_blk = FC_K_EQ_V ? 0u : ((p.v_rows + 31u) >> 5);
    if (tgid >= q_blk + k_blk + v_blk) return;

    device const uint4* qs;
    device const half4* sc;
    device float* Y;
    uint rBase;
    uint n_rows;

    if (tgid < q_blk) {
        qs = q_qs; sc = q_scales; Y = q_out; rBase = tgid * 32u; n_rows = p.q_rows;
    } else if (tgid < q_blk + k_blk) {
        qs = k_qs; sc = k_scales; Y = k_out; rBase = (tgid - q_blk) * 32u; n_rows = p.k_rows;
    } else {
        qs = v_qs; sc = v_scales; Y = v_out; rBase = (tgid - q_blk - k_blk) * 32u; n_rows = p.v_rows;
    }

    mma_packed_q4_0_32x128_impl(qs, sc, X, Y, n_rows, p.n_cols, p.n_tok, rBase, tid, sgid, sMem);
}

// Double-buffered BM=64, BN=64, BK=32 prefill MMA helper reading LoopyQ4_0 directly into 16 KB aliased sMem.
inline void prefill_packed_q4_0_64x64_impl(
    device const uint4* qs,
    device const half4* scales,
    device const float* X,
    device float* Y,
    uint n_tok,
    uint n_rows,
    uint n_cols,
    uint tBase,
    uint rBase,
    uint tid,
    uint sgid,
    threadgroup half* sMem)
{
    uint n_blocks = n_cols >> 5;
    threadgroup half* sX0 = sMem;               // [64 * 32] = 2048 halves
    threadgroup half* sX1 = sMem + 2048u;       // [64 * 32] = 2048 halves
    threadgroup half* sW0 = sMem + 4096u;       // [64 * 32] = 2048 halves
    threadgroup half* sW1 = sMem + 6144u;       // [64 * 32] = 2048 halves
    threadgroup float* outTile = (threadgroup float*)sMem; // [64 * 64] = 16 KB

    uint sg_m = sgid >> 1; // 0..3 -> 16 M rows
    uint sg_n = sgid & 1u; // 0..1 -> 32 N cols

    simdgroup_float8x8 C[2][4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            C[i][j] = simdgroup_float8x8(0);
        }
    }

    // X loader indices: 256 threads load 64 * 32 = 2048 elems (8 elems = 2 float4s per thread).
    // idx4 in 0..511 covers 512 float4s: tm = idx >> 3 (0..63), tk4 = (idx & 7) << 2.
    uint x_tm  = tid >> 2;
    uint x_tk4_a = (tid & 3u) << 2;        // 0, 4, 8, 12
    uint x_tk4_b = x_tk4_a + 16u;          // 16, 20, 24, 28
    bool valid_xt = (tBase + x_tm < n_tok);

    // W loader indices: 256 threads load 64 * 32 = 2048 weights (word 0..3 per row).
    uint w_row = tid >> 2;
    uint word = tid & 3u;
    uint w_t_rel = w_row >> 2;
    uint w_sub_r = w_row & 3u;
    bool valid_wr = (rBase + w_row < n_rows);
    uint w_tb_row = ((rBase >> 2) + w_t_rel) * n_blocks;

    // Prefetch block 0
    half4 hx_a0 = half4(0.0h), hx_b0 = half4(0.0h);
    if (valid_xt) {
        device const float* xp = X + (tBase + x_tm) * n_cols;
        hx_a0 = half4(*(device const float4*)(xp + x_tk4_a));
        hx_b0 = half4(*(device const float4*)(xp + x_tk4_b));
    }
    uint w_p0 = 0u;
    half d_p0 = 0.0h;
    if (valid_wr) {
        d_p0 = scales[w_tb_row][w_sub_r];
        w_p0 = ((device const uint*)(qs + w_tb_row * 4u + w_sub_r))[word];
    }

    *(threadgroup half4*)(sX0 + (x_tm << 5) + x_tk4_a) = hx_a0;
    *(threadgroup half4*)(sX0 + (x_tm << 5) + x_tk4_b) = hx_b0;
    threadgroup half* wd0 = sW0 + (w_row << 5);
    *(threadgroup half4*)(wd0 + word * 4u) =
        (half4(ushort(w_p0 & 0xFu), ushort((w_p0 >> 8) & 0xFu), ushort((w_p0 >> 16) & 0xFu), ushort((w_p0 >> 24) & 0xFu)) - 8.0h) * d_p0;
    *(threadgroup half4*)(wd0 + 16u + word * 4u) =
        (half4(ushort((w_p0 >> 4) & 0xFu), ushort((w_p0 >> 12) & 0xFu), ushort((w_p0 >> 20) & 0xFu), ushort((w_p0 >> 28) & 0xFu)) - 8.0h) * d_p0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < n_blocks; ++b) {
        uint cur = b & 1u;
        threadgroup half* sXc = (cur == 0u) ? sX0 : sX1;
        threadgroup half* sWc = (cur == 0u) ? sW0 : sW1;

        uint bn = b + 1u;
        half4 hx_a = half4(0.0h), hx_b = half4(0.0h);
        uint w_p = 0u;
        half d_p = 0.0h;
        if (bn < n_blocks) {
            uint k_next = bn << 5;
            if (valid_xt) {
                device const float* xp = X + (tBase + x_tm) * n_cols + k_next;
                hx_a = half4(*(device const float4*)(xp + x_tk4_a));
                hx_b = half4(*(device const float4*)(xp + x_tk4_b));
            }
            if (valid_wr) {
                uint tb = w_tb_row + bn;
                d_p = scales[tb][w_sub_r];
                w_p = ((device const uint*)(qs + tb * 4u + w_sub_r))[word];
            }
        }

        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, sXc + (sg_m * 16u + 0u) * 32u + ks * 8u, 32);
            simdgroup_load(A1, sXc + (sg_m * 16u + 8u) * 32u + ks * 8u, 32);
            simdgroup_load(B0, sWc + (sg_n * 32u + 0u)  * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_load(B1, sWc + (sg_n * 32u + 8u)  * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_load(B2, sWc + (sg_n * 32u + 16u) * 32u + ks * 8u, 32, ulong2(0, 0), true);
            simdgroup_load(B3, sWc + (sg_n * 32u + 24u) * 32u + ks * 8u, 32, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[0][2], A0, B2, C[0][2]);
            simdgroup_multiply_accumulate(C[0][3], A0, B3, C[0][3]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_multiply_accumulate(C[1][2], A1, B2, C[1][2]);
            simdgroup_multiply_accumulate(C[1][3], A1, B3, C[1][3]);
        }

        if (bn < n_blocks) {
            threadgroup half* sXn = (cur == 0u) ? sX1 : sX0;
            threadgroup half* sWn = (cur == 0u) ? sW1 : sW0;
            *(threadgroup half4*)(sXn + (x_tm << 5) + x_tk4_a) = hx_a;
            *(threadgroup half4*)(sXn + (x_tm << 5) + x_tk4_b) = hx_b;
            threadgroup half* wdn = sWn + (w_row << 5);
            *(threadgroup half4*)(wdn + word * 4u) =
                (half4(ushort(w_p & 0xFu), ushort((w_p >> 8) & 0xFu), ushort((w_p >> 16) & 0xFu), ushort((w_p >> 24) & 0xFu)) - 8.0h) * d_p;
            *(threadgroup half4*)(wdn + 16u + word * 4u) =
                (half4(ushort((w_p >> 4) & 0xFu), ushort((w_p >> 12) & 0xFu), ushort((w_p >> 20) & 0xFu), ushort((w_p >> 28) & 0xFu)) - 8.0h) * d_p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(C[i][j], outTile + (sg_m * 16u + uint(i) * 8u) * 64u + sg_n * 32u + uint(j) * 8u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint valid_m = min(64u, n_tok - tBase);
    uint out4_count = valid_m * 16u;
    bool aligned_out = ((n_rows & 3u) == 0u);
    for (uint idx4 = tid; idx4 < out4_count; idx4 += 256u) {
        uint tm = idx4 >> 4;
        uint rn4 = (idx4 & 15u) << 2;
        uint tg_r = rBase + rn4;
        float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4);
        if (aligned_out && tg_r + 3u < n_rows) {
            *(device float4*)(Y + (tBase + tm) * n_rows + tg_r) = ov;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (tg_r + c < n_rows) Y[(tBase + tm) * n_rows + tg_r + c] = ov[c];
            }
        }
    }
}

// Double-buffered BM=64, BN=64, BK=32 prefill GEMM on LoopyQ4_0.
// Grid: (ceil(n_rows / 64), ceil(n_tok / 64), 1), Threads/TG: (256, 1, 1).
kernel void prefill_packed_gemm_q4_0_64x64(
    device const uint4* qs      [[buffer(0)]],
    device const half4* scales  [[buffer(1)]],
    device const float* X       [[buffer(2)]],
    device float* Y             [[buffer(3)]],
    constant PackedLinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid.x * 64u;
    uint tBase = tgid.y * 64u;
    if (rBase >= p.n_rows || tBase >= p.n_tok) return;

    threadgroup half sMem[8192];
    prefill_packed_q4_0_64x64_impl(
        qs, scales, X, Y, p.n_tok, p.n_rows, p.n_cols, tBase, rBase, tid, sgid, sMem);
}

// Fused QKV prefill GEMM on LoopyQ4_0 reading X once across Q, K, and V in one dispatch.
// Grid: (ceil(q_rows/64) + ceil(k_rows/64) + (!FC_K_EQ_V ? ceil(v_rows/64) : 0), ceil(n_tok/64), 1).
// Threads/TG: (256, 1, 1).
kernel void prefill_packed_qkv_q4_0(
    device const float* X         [[buffer(0)]],
    device const uint4* q_qs      [[buffer(1)]],
    device const half4* q_scales  [[buffer(2)]],
    device const uint4* k_qs      [[buffer(3)]],
    device const half4* k_scales  [[buffer(4)]],
    device const uint4* v_qs      [[buffer(5)]],
    device const half4* v_scales  [[buffer(6)]],
    device float* q_out           [[buffer(7)]],
    device float* k_out           [[buffer(8)]],
    device float* v_out           [[buffer(9)]],
    constant PackedQkvParams& p   [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    uint tBase = tgid.y * 64u;
    if (tBase >= p.n_tok) return;

    uint q_blk = (p.q_rows + 63u) >> 6;
    uint k_blk = (p.k_rows + 63u) >> 6;
    uint v_blk = FC_K_EQ_V ? 0u : ((p.v_rows + 63u) >> 6);
    uint bx = tgid.x;
    if (bx >= q_blk + k_blk + v_blk) return;

    device const uint4* qs;
    device const half4* sc;
    device float* Y;
    uint rBase;
    uint n_rows;

    if (bx < q_blk) {
        qs = q_qs;
        sc = q_scales;
        Y = q_out;
        rBase = bx * 64u;
        n_rows = p.q_rows;
    } else if (bx < q_blk + k_blk) {
        qs = k_qs;
        sc = k_scales;
        Y = k_out;
        rBase = (bx - q_blk) * 64u;
        n_rows = p.k_rows;
    } else {
        qs = v_qs;
        sc = v_scales;
        Y = v_out;
        rBase = (bx - q_blk - k_blk) * 64u;
        n_rows = p.v_rows;
    }

    threadgroup half sMem[8192];
    prefill_packed_q4_0_64x64_impl(
        qs, sc, X, Y, p.n_tok, n_rows, p.n_cols, tBase, rBase, tid, sgid, sMem);
}

// High-reuse Gate+Up+GeLU*Up GEMM for LoopyQ4_0: BM=64, BN=64, BK=64, 256 threads, 16 KB aliased TG mem.
// Grid: (ceil(n_rows/64), ceil(n_tok/64), 1), Threads/TG: (256, 1, 1).
kernel void prefill_packed_gu_gelu_mul_q4_0_64x64(
    device const uint4* g_qs     [[buffer(0)]],
    device const half4* g_scales [[buffer(1)]],
    device const uint4* u_qs     [[buffer(2)]],
    device const half4* u_scales [[buffer(3)]],
    device const float* X        [[buffer(4)]],
    device float* inter_out      [[buffer(5)]],
    constant PackedLinearParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid.x * 64u;
    uint tBase = tgid.y * 64u;
    if (rBase >= p.n_rows || tBase >= p.n_tok) return;

    uint n_blocks = p.n_cols >> 5;
    threadgroup half sMem[8192]; // sX(8KB)+sW(8KB), then two-phase outG(8KB)+outU(8KB)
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
        dequant_packed_q4_0_tile64_k64_stride(g_qs, g_scales, p.n_rows, n_blocks, rBase, k_base, sW, 64u, tid);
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

        dequant_packed_q4_0_tile64_k64_stride(u_qs, u_scales, p.n_rows, n_blocks, rBase, k_base, sW, 64u, tid);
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
// Fused Gate + Up + gelu_pytorch_tanh(gate) * up over LoopyQ4_0 (n_tok = 1..=16)
// ============================================================================

// Single-token fused Gate+Up+GeLU*Up reading x_norm ONCE across gate and up matrices.
// Grid: (ceil(ceil(n_rows / 4) / 4), 1, 1), Threads/TG: (128, 1, 1).
kernel void quant_packed_gu_q4_0(
    device const uint4* g_qs       [[buffer(0)]],
    device const half4* g_scales   [[buffer(1)]],
    device const uint4* u_qs       [[buffer(2)]],
    device const half4* u_scales   [[buffer(3)]],
    device const float* x_norm     [[buffer(4)]],
    device float* inter_out        [[buffer(5)]],
    constant PackedLinearParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row_tiles = (p.n_rows + 3u) >> 2;
    uint tile_r = tgid * 4u + sgid;
    if (tile_r >= row_tiles) return;

    uint n_blocks = p.n_cols >> 5;
    float2 gu = dot_tile4_gu_packed_q4_0_slice_sg(g_qs, g_scales, u_qs, u_scales, tile_r, n_blocks, 0u, n_blocks, x_norm, lane);
    float4 rv = xor_reduce_tile4(float4(gu.x, gu.y, 0.0f, 0.0f));
    if (lane < 4u) {
        uint r = tile_r * 4u + lane;
        if (r < p.n_rows) inter_out[r] = gelu_pytorch_tanh(rv.x) * rv.y;
    }
}

template <uint TG_TILES, uint CAP4, uint CAP8, typename SXType>
inline void gu_ntok_packed_q4_0_impl(
    device const uint4* g_qs,
    device const half4* g_scales,
    device const uint4* u_qs,
    device const half4* u_scales,
    device const float* x_norm,
    device float* inter_out,
    uint n_rows,
    uint n_cols,
    uint n_tok,
    threadgroup SXType* sX,
    uint2 tgid,
    uint tid,
    uint sgid,
    uint lane)
{
    uint row_tiles = (n_rows + 3u) >> 2;
    if (tgid.x * TG_TILES >= row_tiles || tgid.y * 8u >= n_tok) return;
    uint tok_base = tgid.y * 8u;
    uint slice_toks = min(FC_N_TOK, n_tok - tok_base);
    uint tile_r = tgid.x * TG_TILES + sgid;
    bool valid_tile = (tile_r < row_tiles);

    uint n_blocks = n_cols >> 5;
    uint chunk_cap = (sizeof(SXType) == 2u)
        ? ((FC_N_TOK <= 4u) ? CAP4 : ((FC_N_TOK <= 8u) ? CAP8 : 512u))
        : ((FC_N_TOK <= 2u) ? 2048u : ((FC_N_TOK <= 4u) ? 1024u : 512u));

    float4 ga = float4(0.0f), gb = float4(0.0f), gc = float4(0.0f), gd = float4(0.0f);
    float4 ua = float4(0.0f), ub = float4(0.0f), uc = float4(0.0f), ud = float4(0.0f);
    for (uint k_base = 0u; k_base < n_cols; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, n_cols - k_base);
        load_sx_chunk_q4p<TG_TILES * 32u>(x_norm + tok_base * n_cols, n_cols, k_base, chunk_elems, chunk_cap, slice_toks, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_tile) {
            uint k_blk_base = k_base >> 5;
            uint cur_blocks = chunk_elems >> 5;
            if (FC_N_TOK <= 4u) {
                dot_tile4_packed_q4_0_chunk_sx_16<1u>(
                    g_qs, g_scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, ga, gb, gc, gd);
                dot_tile4_packed_q4_0_chunk_sx_16<1u>(
                    u_qs, u_scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, ua, ub, uc, ud);
            } else if (FC_N_TOK <= 8u) {
                dot_tile4_packed_q4_0_chunk_sx_16<2u>(
                    g_qs, g_scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, ga, gb, gc, gd);
                dot_tile4_packed_q4_0_chunk_sx_16<2u>(
                    u_qs, u_scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, ua, ub, uc, ud);
            } else {
                dot_tile4_packed_q4_0_chunk_sx_16<3u>(
                    g_qs, g_scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, ga, gb, gc, gd);
                dot_tile4_packed_q4_0_chunk_sx_16<3u>(
                    u_qs, u_scales, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_cap, sX, lane, ua, ub, uc, ud);
            }
        }
        if (k_base + chunk_cap < n_cols) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!valid_tile) return;
    ga = xor_reduce_tile4(ga);
    ua = xor_reduce_tile4(ua);
    if (FC_N_TOK > 4u && slice_toks > 4u) { gb = xor_reduce_tile4(gb); ub = xor_reduce_tile4(ub); }
    if (FC_N_TOK > 8u && slice_toks > 8u) {
        gc = xor_reduce_tile4(gc); uc = xor_reduce_tile4(uc);
        gd = xor_reduce_tile4(gd); ud = xor_reduce_tile4(ud);
    }
    if (lane < 4u) {
        uint r = tile_r * 4u + lane;
        if (r < n_rows) {
            if (FC_N_TOK > 0u && 0u < slice_toks)   inter_out[(tok_base + 0u) * n_rows + r] = gelu_pytorch_tanh(ga.x) * ua.x;
            if (FC_N_TOK > 1u && 1u < slice_toks)   inter_out[(tok_base + 1u) * n_rows + r] = gelu_pytorch_tanh(ga.y) * ua.y;
            if (FC_N_TOK > 2u && 2u < slice_toks)   inter_out[(tok_base + 2u) * n_rows + r] = gelu_pytorch_tanh(ga.z) * ua.z;
            if (FC_N_TOK > 3u && 3u < slice_toks)   inter_out[(tok_base + 3u) * n_rows + r] = gelu_pytorch_tanh(ga.w) * ua.w;
            if (FC_N_TOK > 4u && 4u < slice_toks)   inter_out[(tok_base + 4u) * n_rows + r] = gelu_pytorch_tanh(gb.x) * ub.x;
            if (FC_N_TOK > 5u && 5u < slice_toks)   inter_out[(tok_base + 5u) * n_rows + r] = gelu_pytorch_tanh(gb.y) * ub.y;
            if (FC_N_TOK > 6u && 6u < slice_toks)   inter_out[(tok_base + 6u) * n_rows + r] = gelu_pytorch_tanh(gb.z) * ub.z;
            if (FC_N_TOK > 7u && 7u < slice_toks)   inter_out[(tok_base + 7u) * n_rows + r] = gelu_pytorch_tanh(gb.w) * ub.w;
            if (FC_N_TOK > 8u && 8u < slice_toks)   inter_out[(tok_base + 8u) * n_rows + r] = gelu_pytorch_tanh(gc.x) * uc.x;
            if (FC_N_TOK > 9u && 9u < slice_toks)   inter_out[(tok_base + 9u) * n_rows + r] = gelu_pytorch_tanh(gc.y) * uc.y;
            if (FC_N_TOK > 10u && 10u < slice_toks) inter_out[(tok_base + 10u) * n_rows + r] = gelu_pytorch_tanh(gc.z) * uc.z;
            if (FC_N_TOK > 11u && 11u < slice_toks) inter_out[(tok_base + 11u) * n_rows + r] = gelu_pytorch_tanh(gc.w) * uc.w;
            if (FC_N_TOK > 12u && 12u < slice_toks) inter_out[(tok_base + 12u) * n_rows + r] = gelu_pytorch_tanh(gd.x) * ud.x;
            if (FC_N_TOK > 13u && 13u < slice_toks) inter_out[(tok_base + 13u) * n_rows + r] = gelu_pytorch_tanh(gd.y) * ud.y;
            if (FC_N_TOK > 14u && 14u < slice_toks) inter_out[(tok_base + 14u) * n_rows + r] = gelu_pytorch_tanh(gd.z) * ud.z;
            if (FC_N_TOK > 15u && 15u < slice_toks) inter_out[(tok_base + 15u) * n_rows + r] = gelu_pytorch_tanh(gd.w) * ud.w;
        }
    }
}

// High-reuse 32-row/TG verify/batch fused Gate+Up+GeLU*Up (FP32 sX, n_tok = 2..=8).
// Grid: (ceil(ceil(n_rows / 4) / 8), n_slices, 1), Threads/TG: (256, 1, 1).
kernel void quant_packed_gu_ntok_fsx_q4_0(
    device const uint4* g_qs       [[buffer(0)]],
    device const half4* g_scales   [[buffer(1)]],
    device const uint4* u_qs       [[buffer(2)]],
    device const half4* u_scales   [[buffer(3)]],
    device const float* x_norm     [[buffer(4)]],
    device float* inter_out        [[buffer(5)]],
    constant PackedLinearParams& p [[buffer(6)]],
    threadgroup float* sX          [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    gu_ntok_packed_q4_0_impl<8u, 2048u, 1024u>(
        g_qs, g_scales, u_qs, u_scales, x_norm, inter_out, p.n_rows, p.n_cols, p.n_tok, sX, tgid, tid, sgid, lane);
}

// High-reuse 32-row/TG verify/batch fused Gate+Up+GeLU*Up (FP16 sX, 256 threads, <= 16 KB TG).
// Grid: (ceil(ceil(n_rows / 4) / 8), n_slices, 1), Threads/TG: (256, 1, 1).
kernel void quant_packed_gu_ntok_hsx_q4_0(
    device const uint4* g_qs       [[buffer(0)]],
    device const half4* g_scales   [[buffer(1)]],
    device const uint4* u_qs       [[buffer(2)]],
    device const half4* u_scales   [[buffer(3)]],
    device const float* x_norm     [[buffer(4)]],
    device float* inter_out        [[buffer(5)]],
    constant PackedLinearParams& p [[buffer(6)]],
    threadgroup half* sX           [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    gu_ntok_packed_q4_0_impl<8u, 2048u, 1024u>(
        g_qs, g_scales, u_qs, u_scales, x_norm, inter_out, p.n_rows, p.n_cols, p.n_tok, sX, tgid, tid, sgid, lane);
}

// Small-batch fused Gate+Up+GeLU*Up MMA (BN=32, BK=128, 128 threads) sharing sW between Gate and Up.
// Grid: (ceil(n_rows / 32), 1, 1), Threads/TG: (128, 1, 1).
kernel void quant_packed_gu_mma_q4_0(
    device const uint4* g_qs       [[buffer(0)]],
    device const half4* g_scales   [[buffer(1)]],
    device const uint4* u_qs       [[buffer(2)]],
    device const half4* u_scales   [[buffer(3)]],
    device const float* x_norm     [[buffer(4)]],
    device float* inter_out        [[buffer(5)]],
    constant PackedLinearParams& p [[buffer(6)]],
    threadgroup half* sMem         [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    uint rBase = tgid * 32u;
    if (rBase >= p.n_rows || p.n_tok == 0u) return;

    const uint BM = (FC_N_TOK <= 8u) ? 8u : 16u;
    uint n_blocks = p.n_cols >> 5;

    threadgroup half* sX = sMem;
    threadgroup half* sW = sMem + BM * 136u;
    threadgroup float* outG = (threadgroup float*)sMem;
    threadgroup float* outU = outG + BM * 32u;

    simdgroup_float8x8 CG0 = simdgroup_float8x8(0);
    simdgroup_float8x8 CG1 = simdgroup_float8x8(0);
    simdgroup_float8x8 CU0 = simdgroup_float8x8(0);
    simdgroup_float8x8 CU1 = simdgroup_float8x8(0);
    uint col_base = sgid * 8u;

    for (uint b_base = 0u; b_base < n_blocks; b_base += 4u) {
        uint k_col = b_base << 5;
        for (uint idx4 = tid; idx4 < (BM << 5); idx4 += 128u) {
            uint tm  = idx4 >> 5;
            uint tk4 = (idx4 & 31u) << 2;
            half4 hx = (tm < p.n_tok && k_col + tk4 < p.n_cols)
                ? half4(*(device const float4*)(x_norm + tm * p.n_cols + k_col + tk4))
                : half4(0.0h);
            *(threadgroup half4*)(sX + tm * 136u + tk4) = hx;
        }
        uint4 qg;
        half dg;
        load_packed_q4_0_blk32_k128_regs(g_qs, g_scales, p.n_rows, n_blocks, rBase, b_base, tid, qg, dg);
        store_packed_q4_0_blk32_k128_sw(qg, dg, sW, 136u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 qu;
        half du;
        load_packed_q4_0_blk32_k128_regs(u_qs, u_scales, p.n_rows, n_blocks, rBase, b_base, tid, qu, du);

        uint ks_end = min(n_blocks - b_base, 4u) << 2;
        for (uint ks = 0u; ks < ks_end; ++ks) {
            simdgroup_half8x8 A0, B0;
            simdgroup_load(A0, sX + ks * 8u, 136);
            simdgroup_load(B0, sW + col_base * 136u + ks * 8u, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CG0, A0, B0, CG0);
            if (BM == 16u) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, sX + 8u * 136u + ks * 8u, 136);
                simdgroup_multiply_accumulate(CG1, A1, B0, CG1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        store_packed_q4_0_blk32_k128_sw(qu, du, sW, 136u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < ks_end; ++ks) {
            simdgroup_half8x8 A0, B0;
            simdgroup_load(A0, sX + ks * 8u, 136);
            simdgroup_load(B0, sW + col_base * 136u + ks * 8u, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CU0, A0, B0, CU0);
            if (BM == 16u) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, sX + 8u * 136u + ks * 8u, 136);
                simdgroup_multiply_accumulate(CU1, A1, B0, CU1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(CG0, outG + col_base, 32);
    simdgroup_store(CU0, outU + col_base, 32);
    if (BM == 16u) {
        simdgroup_store(CG1, outG + 8u * 32u + col_base, 32);
        simdgroup_store(CU1, outU + 8u * 32u + col_base, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out4_count = p.n_tok * 8u;
    bool aligned_out = ((p.n_rows & 3u) == 0u);
    for (uint idx4 = tid; idx4 < out4_count; idx4 += 128u) {
        uint tm = idx4 >> 3;
        uint rn4 = (idx4 & 7u) << 2;
        uint tg_r = rBase + rn4;
        float4 g4 = *(threadgroup float4*)(outG + (tm << 5) + rn4);
        float4 u4 = *(threadgroup float4*)(outU + (tm << 5) + rn4);
        float4 ov = float4(
            gelu_pytorch_tanh(g4.x) * u4.x,
            gelu_pytorch_tanh(g4.y) * u4.y,
            gelu_pytorch_tanh(g4.z) * u4.z,
            gelu_pytorch_tanh(g4.w) * u4.w);
        if (aligned_out && tg_r + 3u < p.n_rows) {
            *(device float4*)(inter_out + tm * p.n_rows + tg_r) = ov;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (tg_r + c < p.n_rows) inter_out[tm * p.n_rows + tg_r + c] = ov[c];
            }
        }
    }
}

// ============================================================================
// High-Occupancy 4-Row/TG Split-K Dense Kernels (n_tok = 2..=8, zero TG sX)
// ============================================================================

inline void dot_tile4_kslice_packed_q4_0_sg(
    device const uint4* qs_u4,
    device const half4* scales_h4,
    uint tile_r,
    uint n_blocks,
    uint k_start,
    uint k_stride,
    device const float* X,
    uint n_cols,
    uint slice_toks,
    uint lane,
    thread float4& accA,
    thread float4& accB)
{
    uint row_sub = lane & 3u;
    uint word = (lane >> 2) & 3u;
    uint tb_base = tile_r * n_blocks;
    uint x_word_off = word << 2;

    for (uint b = k_start; b < n_blocks; b += k_stride) {
        uint tb = tb_base + b;
        uint wv = ((device const uint*)(qs_u4 + tb * 4u + row_sub))[word];
        uint x_off = (b << 5) + x_word_off;

        if (FC_FP16_ACC) {
            half d = scales_h4[tb][row_sub];
            half4 hlo = (half4(ushort(wv & 0xFu), ushort((wv >> 8) & 0xFu), ushort((wv >> 16) & 0xFu), ushort((wv >> 24) & 0xFu)) - 8.0h) * d;
            half4 hhi = (half4(ushort((wv >> 4) & 0xFu), ushort((wv >> 12) & 0xFu), ushort((wv >> 20) & 0xFu), ushort((wv >> 28) & 0xFu)) - 8.0h) * d;
            #define Q4K_HTAP(t_idx, vec, comp) \
                if (FC_N_TOK > t_idx && (t_idx) < slice_toks) { \
                    device const float* xp = X + (t_idx) * n_cols + x_off; \
                    vec.comp += float(metal::dot(hlo, half4(*(device const float4*)xp)) \
                                    + metal::dot(hhi, half4(*(device const float4*)(xp + 16u)))); \
                }
            Q4K_HTAP(0u, accA, x) Q4K_HTAP(1u, accA, y) Q4K_HTAP(2u, accA, z) Q4K_HTAP(3u, accA, w)
            if (FC_N_TOK > 4u) {
                Q4K_HTAP(4u, accB, x) Q4K_HTAP(5u, accB, y) Q4K_HTAP(6u, accB, z) Q4K_HTAP(7u, accB, w)
            }
            #undef Q4K_HTAP
        } else {
            float d = float(scales_h4[tb][row_sub]);
            float d8 = -8.0f * d;
            float4 flo = metal::fma(float4(wv & 0xFu, (wv >> 8) & 0xFu, (wv >> 16) & 0xFu, (wv >> 24) & 0xFu), d, d8);
            float4 fhi = metal::fma(float4((wv >> 4) & 0xFu, (wv >> 12) & 0xFu, (wv >> 20) & 0xFu, (wv >> 28) & 0xFu), d, d8);
            #define Q4K_FTAP(t_idx, vec, comp) \
                if (FC_N_TOK > t_idx && (t_idx) < slice_toks) { \
                    device const float* xp = X + (t_idx) * n_cols + x_off; \
                    vec.comp += metal::dot(flo, *(device const float4*)xp) \
                              + metal::dot(fhi, *(device const float4*)(xp + 16u)); \
                }
            Q4K_FTAP(0u, accA, x) Q4K_FTAP(1u, accA, y) Q4K_FTAP(2u, accA, z) Q4K_FTAP(3u, accA, w)
            if (FC_N_TOK > 4u) {
                Q4K_FTAP(4u, accB, x) Q4K_FTAP(5u, accB, y) Q4K_FTAP(6u, accB, z) Q4K_FTAP(7u, accB, w)
            }
            #undef Q4K_FTAP
        }
    }
}

inline void store_sg_red_4x8(
    threadgroup float* sg_red,
    uint sgid,
    uint lane,
    float4 a,
    float4 b)
{
    a = xor_reduce_tile4(a);
    if (FC_N_TOK > 4u) b = xor_reduce_tile4(b);
    if (lane < 4u) {
        uint base = (sgid * 4u + lane) * 8u;
        if (FC_N_TOK > 0u) sg_red[base + 0u] = a.x;
        if (FC_N_TOK > 1u) sg_red[base + 1u] = a.y;
        if (FC_N_TOK > 2u) sg_red[base + 2u] = a.z;
        if (FC_N_TOK > 3u) sg_red[base + 3u] = a.w;
        if (FC_N_TOK > 4u) sg_red[base + 4u] = b.x;
        if (FC_N_TOK > 5u) sg_red[base + 5u] = b.y;
        if (FC_N_TOK > 6u) sg_red[base + 6u] = b.z;
        if (FC_N_TOK > 7u) sg_red[base + 7u] = b.w;
    }
}

// High-occupancy 4-row/TG split-K linear GEMV over LoopyQ4_0 (n_tok = 2..=16 via 2-slice, zero TG sX).
// Grid: (ceil(n_rows / 4), n_slices, 1), Threads/TG: (128, 1, 1).
kernel void quant_packed_gemv_4r_k4_q4_0(
    device const uint4* qs         [[buffer(0)]],
    device const half4* scales     [[buffer(1)]],
    device const float* x          [[buffer(2)]],
    device float* y                [[buffer(3)]],
    constant PackedLinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint row_tiles = (p.n_rows + 3u) >> 2;
    uint tok_base = tgid.y * 8u;
    if (tgid.x >= row_tiles || tok_base >= p.n_tok) return;
    uint slice_toks = min(FC_N_TOK, p.n_tok - tok_base);

    uint n_blocks = p.n_cols >> 5;
    uint b_bit = lane >> 4;
    float4 a = float4(0.0f), b = float4(0.0f);
    dot_tile4_kslice_packed_q4_0_sg(
        qs, scales, tgid.x, n_blocks, sgid * 2u + b_bit, 8u, x + tok_base * p.n_cols, p.n_cols, slice_toks, lane, a, b);

    threadgroup float sg_red[128];
    store_sg_red_4x8(sg_red, sgid, lane, a, b);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        uint t = lane >> 2;
        uint r_sub = lane & 3u;
        if (t < slice_toks) {
            uint r = tgid.x * 4u + r_sub;
            if (r < p.n_rows) {
                y[(tok_base + t) * p.n_rows + r] = sg_red[r_sub * 8u + t]
                                                 + sg_red[(4u + r_sub) * 8u + t]
                                                 + sg_red[(8u + r_sub) * 8u + t]
                                                 + sg_red[(12u + r_sub) * 8u + t];
            }
        }
    }
}

// High-occupancy 4-row/TG split-K fused QKV over LoopyQ4_0 (n_tok = 2..=16 via 2-slice, zero TG sX).
// Grid: (q_tiles + k_tiles + (!FC_K_EQ_V ? v_tiles : 0), n_slices, 1), Threads/TG: (128, 1, 1).
kernel void quant_packed_qkv_4r_k4_q4_0(
    device const float* x_norm    [[buffer(0)]],
    device const uint4* q_qs      [[buffer(1)]],
    device const half4* q_scales  [[buffer(2)]],
    device const uint4* k_qs      [[buffer(3)]],
    device const half4* k_scales  [[buffer(4)]],
    device const uint4* v_qs      [[buffer(5)]],
    device const half4* v_scales  [[buffer(6)]],
    device float* q_out           [[buffer(7)]],
    device float* k_out           [[buffer(8)]],
    device float* v_out           [[buffer(9)]],
    constant PackedQkvParams& p   [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint q_tiles = (p.q_rows + 3u) >> 2;
    uint k_tiles = (p.k_rows + 3u) >> 2;
    uint v_tiles = FC_K_EQ_V ? 0u : ((p.v_rows + 3u) >> 2);
    uint tok_base = tgid.y * 8u;
    if (tgid.x >= q_tiles + k_tiles + v_tiles || tok_base >= p.n_tok) return;
    uint slice_toks = min(FC_N_TOK, p.n_tok - tok_base);

    device const uint4* qs;
    device const half4* sc;
    device float* out_ptr;
    uint local_tile;
    uint max_rows;
    if (tgid.x < q_tiles) {
        qs = q_qs; sc = q_scales; out_ptr = q_out; local_tile = tgid.x; max_rows = p.q_rows;
    } else if (tgid.x < q_tiles + k_tiles) {
        qs = k_qs; sc = k_scales; out_ptr = k_out; local_tile = tgid.x - q_tiles; max_rows = p.k_rows;
    } else {
        qs = v_qs; sc = v_scales; out_ptr = v_out; local_tile = tgid.x - q_tiles - k_tiles; max_rows = p.v_rows;
    }

    uint n_blocks = p.n_cols >> 5;
    uint b_bit = lane >> 4;
    float4 a = float4(0.0f), b = float4(0.0f);
    dot_tile4_kslice_packed_q4_0_sg(
        qs, sc, local_tile, n_blocks, sgid * 2u + b_bit, 8u, x_norm + tok_base * p.n_cols, p.n_cols, slice_toks, lane, a, b);

    threadgroup float sg_red[128];
    store_sg_red_4x8(sg_red, sgid, lane, a, b);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        uint t = lane >> 2;
        uint r_sub = lane & 3u;
        if (t < slice_toks) {
            uint r = local_tile * 4u + r_sub;
            if (r < max_rows) {
                out_ptr[(tok_base + t) * max_rows + r] = sg_red[r_sub * 8u + t]
                                                       + sg_red[(4u + r_sub) * 8u + t]
                                                       + sg_red[(8u + r_sub) * 8u + t]
                                                       + sg_red[(12u + r_sub) * 8u + t];
            }
        }
    }
}

// High-occupancy 4-row/TG 8-SG split-K fused Gate+Up+GeLU*Up over LoopyQ4_0 (n_tok = 2..=16 via 2-slice).
// Shares x_norm loads across Gate and Up with 2 KB reduction scratch and zero TG sX.
// Grid: (ceil(n_rows / 4), n_slices, 1), Threads/TG: (256, 1, 1).
kernel void quant_packed_gu_4r_k8_q4_0(
    device const uint4* g_qs       [[buffer(0)]],
    device const half4* g_scales   [[buffer(1)]],
    device const uint4* u_qs       [[buffer(2)]],
    device const half4* u_scales   [[buffer(3)]],
    device const float* x_norm     [[buffer(4)]],
    device float* inter_out        [[buffer(5)]],
    constant PackedLinearParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint row_tiles = (p.n_rows + 3u) >> 2;
    uint tok_base = tgid.y * 8u;
    if (tgid.x >= row_tiles || tok_base >= p.n_tok) return;
    uint slice_toks = min(FC_N_TOK, p.n_tok - tok_base);

    uint n_blocks = p.n_cols >> 5;
    uint row_sub = lane & 3u;
    uint word = (lane >> 2) & 3u;
    uint b_bit = lane >> 4;
    uint tb_base = tgid.x * n_blocks;
    uint x_word_off = word << 2;
    device const float* x_slice = x_norm + tok_base * p.n_cols;

    float4 ga = float4(0.0f), gb = float4(0.0f);
    float4 ua = float4(0.0f), ub = float4(0.0f);

    for (uint b = sgid * 2u + b_bit; b < n_blocks; b += 16u) {
        uint tb = tb_base + b;
        uint wg = ((device const uint*)(g_qs + tb * 4u + row_sub))[word];
        uint wu = ((device const uint*)(u_qs + tb * 4u + row_sub))[word];
        uint x_off = (b << 5) + x_word_off;

        if (FC_FP16_ACC) {
            half dg = g_scales[tb][row_sub];
            half du = u_scales[tb][row_sub];
            half4 glo = (half4(ushort(wg & 0xFu), ushort((wg >> 8) & 0xFu), ushort((wg >> 16) & 0xFu), ushort((wg >> 24) & 0xFu)) - 8.0h) * dg;
            half4 ghi = (half4(ushort((wg >> 4) & 0xFu), ushort((wg >> 12) & 0xFu), ushort((wg >> 20) & 0xFu), ushort((wg >> 28) & 0xFu)) - 8.0h) * dg;
            half4 ulo = (half4(ushort(wu & 0xFu), ushort((wu >> 8) & 0xFu), ushort((wu >> 16) & 0xFu), ushort((wu >> 24) & 0xFu)) - 8.0h) * du;
            half4 uhi = (half4(ushort((wu >> 4) & 0xFu), ushort((wu >> 12) & 0xFu), ushort((wu >> 20) & 0xFu), ushort((wu >> 28) & 0xFu)) - 8.0h) * du;
            #define GU4K_HTAP(t_idx, gv, gc, uv, uc) \
                if (FC_N_TOK > t_idx && (t_idx) < slice_toks) { \
                    device const float* xp = x_slice + (t_idx) * p.n_cols + x_off; \
                    half4 xa = half4(*(device const float4*)xp); \
                    half4 xb = half4(*(device const float4*)(xp + 16u)); \
                    gv.gc += float(metal::dot(glo, xa) + metal::dot(ghi, xb)); \
                    uv.uc += float(metal::dot(ulo, xa) + metal::dot(uhi, xb)); \
                }
            GU4K_HTAP(0u, ga, x, ua, x) GU4K_HTAP(1u, ga, y, ua, y)
            GU4K_HTAP(2u, ga, z, ua, z) GU4K_HTAP(3u, ga, w, ua, w)
            if (FC_N_TOK > 4u) {
                GU4K_HTAP(4u, gb, x, ub, x) GU4K_HTAP(5u, gb, y, ub, y)
                GU4K_HTAP(6u, gb, z, ub, z) GU4K_HTAP(7u, gb, w, ub, w)
            }
            #undef GU4K_HTAP
        } else {
            float dg = float(g_scales[tb][row_sub]);
            float du = float(u_scales[tb][row_sub]);
            float d8g = -8.0f * dg;
            float d8u = -8.0f * du;
            float4 glo = metal::fma(float4(wg & 0xFu, (wg >> 8) & 0xFu, (wg >> 16) & 0xFu, (wg >> 24) & 0xFu), dg, d8g);
            float4 ghi = metal::fma(float4((wg >> 4) & 0xFu, (wg >> 12) & 0xFu, (wg >> 20) & 0xFu, (wg >> 28) & 0xFu), dg, d8g);
            float4 ulo = metal::fma(float4(wu & 0xFu, (wu >> 8) & 0xFu, (wu >> 16) & 0xFu, (wu >> 24) & 0xFu), du, d8u);
            float4 uhi = metal::fma(float4((wu >> 4) & 0xFu, (wu >> 12) & 0xFu, (wu >> 20) & 0xFu, (wu >> 28) & 0xFu), du, d8u);
            #define GU4K_FTAP(t_idx, gv, gc, uv, uc) \
                if (FC_N_TOK > t_idx && (t_idx) < slice_toks) { \
                    device const float* xp = x_slice + (t_idx) * p.n_cols + x_off; \
                    float4 xa = *(device const float4*)xp; \
                    float4 xb = *(device const float4*)(xp + 16u); \
                    gv.gc += metal::dot(glo, xa) + metal::dot(ghi, xb); \
                    uv.uc += metal::dot(ulo, xa) + metal::dot(uhi, xb); \
                }
            GU4K_FTAP(0u, ga, x, ua, x) GU4K_FTAP(1u, ga, y, ua, y)
            GU4K_FTAP(2u, ga, z, ua, z) GU4K_FTAP(3u, ga, w, ua, w)
            if (FC_N_TOK > 4u) {
                GU4K_FTAP(4u, gb, x, ub, x) GU4K_FTAP(5u, gb, y, ub, y)
                GU4K_FTAP(6u, gb, z, ub, z) GU4K_FTAP(7u, gb, w, ub, w)
            }
            #undef GU4K_FTAP
        }
    }

    threadgroup float sg_red_g[256];
    threadgroup float sg_red_u[256];
    store_sg_red_4x8(sg_red_g, sgid, lane, ga, gb);
    store_sg_red_4x8(sg_red_u, sgid, lane, ua, ub);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        uint t = lane >> 2;
        uint r_sub = lane & 3u;
        if (t < slice_toks) {
            uint r = tgid.x * 4u + r_sub;
            if (r < p.n_rows) {
                float gv = 0.0f;
                float uv = 0.0f;
                for (uint s = 0u; s < 8u; ++s) {
                    uint off = (s * 4u + r_sub) * 8u + t;
                    gv += sg_red_g[off];
                    uv += sg_red_u[off];
                }
                inter_out[(tok_base + t) * p.n_rows + r] = gelu_pytorch_tanh(gv) * uv;
            }
        }
    }
}

// Fast 128-thread BM=8/16, BN=64, BK=64 MMA over LoopyQ4_0 (1 Q4_0 block per thread, 2x N-tile ILP).
inline void mma_packed_q4_0_64x64_ntok_impl(
    device const uint4* qs,
    device const half4* scales,
    device const float* X,
    device float* Y,
    uint n_rows,
    uint n_cols,
    uint n_tok,
    uint rBase,
    uint tid,
    uint sgid,
    threadgroup half* sMem)
{
    uint n_blocks = n_cols >> 5;
    const uint BM = (FC_N_TOK <= 8u) ? 8u : 16u;

    threadgroup half* sX = sMem;              // [BM * 72]
    threadgroup half* sW = sMem + BM * 72u;   // [64 * 72]
    threadgroup float* outTile = (threadgroup float*)sMem;

    simdgroup_float8x8 C00 = simdgroup_float8x8(0);
    simdgroup_float8x8 C01 = simdgroup_float8x8(0);
    simdgroup_float8x8 C10 = simdgroup_float8x8(0);
    simdgroup_float8x8 C11 = simdgroup_float8x8(0);
    uint col_base = sgid * 16u;

    uint w_tile_rel = tid >> 3;         // 0..15 (16 row-tiles = 64 rows)
    uint w_sub_r    = (tid >> 1) & 3u;  // 0..3 row inside tile
    uint w_b_loc    = tid & 1u;         // 0..1 block in K=0..63
    uint w_row      = (w_tile_rel << 2) | w_sub_r;
    bool valid_wr   = (rBase + w_row < n_rows);
    uint w_tb_row   = ((rBase >> 2) + w_tile_rel) * n_blocks;
    threadgroup half* sW_dst = sW + w_row * 72u + (w_b_loc << 5);

    uint x_tm  = tid >> 4;              // 0..7 (for 128 thr)
    uint x_tk4 = (tid & 15u) << 2;      // 0..60 by 4

    for (uint b_base = 0u; b_base < n_blocks; b_base += 2u) {
        uint k_col = b_base << 5;
        if (BM == 8u) {
            half4 hx = (x_tm < n_tok && k_col + x_tk4 < n_cols)
                ? half4(*(device const float4*)(X + x_tm * n_cols + k_col + x_tk4))
                : half4(0.0h);
            *(threadgroup half4*)(sX + x_tm * 72u + x_tk4) = hx;
        } else {
            for (uint p_m = 0u; p_m < 2u; ++p_m) {
                uint tm = p_m * 8u + x_tm;
                half4 hx = (tm < n_tok && k_col + x_tk4 < n_cols)
                    ? half4(*(device const float4*)(X + tm * n_cols + k_col + x_tk4))
                    : half4(0.0h);
                *(threadgroup half4*)(sX + tm * 72u + x_tk4) = hx;
            }
        }

        uint4 qv = uint4(0u);
        half d = 0.0h;
        uint b_cur = b_base + w_b_loc;
        if (valid_wr && b_cur < n_blocks) {
            uint tb = w_tb_row + b_cur;
            d = scales[tb][w_sub_r];
            qv = qs[tb * 4u + w_sub_r];
        }
        #define Q4P64_ST(wv, wd) \
            *(threadgroup half4*)(sW_dst + (wd) * 4u) = (half4(ushort(wv & 0xFu), ushort((wv >> 8) & 0xFu), ushort((wv >> 16) & 0xFu), ushort((wv >> 24) & 0xFu)) - 8.0h) * d; \
            *(threadgroup half4*)(sW_dst + 16u + (wd) * 4u) = (half4(ushort((wv >> 4) & 0xFu), ushort((wv >> 12) & 0xFu), ushort((wv >> 20) & 0xFu), ushort((wv >> 28) & 0xFu)) - 8.0h) * d;
        Q4P64_ST(qv.x, 0u) Q4P64_ST(qv.y, 1u) Q4P64_ST(qv.z, 2u) Q4P64_ST(qv.w, 3u)
        #undef Q4P64_ST
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ks_end = min(n_blocks - b_base, 2u) << 2;
        for (uint ks = 0u; ks < ks_end; ++ks) {
            simdgroup_half8x8 A0, B0, B1;
            simdgroup_load(A0, sX + ks * 8u, 72);
            simdgroup_load(B0, sW + (col_base + 0u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
            simdgroup_load(B1, sW + (col_base + 8u) * 72u + ks * 8u, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C00, A0, B0, C00);
            simdgroup_multiply_accumulate(C01, A0, B1, C01);
            if (BM == 16u) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, sX + 8u * 72u + ks * 8u, 72);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C00, outTile + col_base + 0u, 64);
    simdgroup_store(C01, outTile + col_base + 8u, 64);
    if (BM == 16u) {
        simdgroup_store(C10, outTile + 8u * 64u + col_base + 0u, 64);
        simdgroup_store(C11, outTile + 8u * 64u + col_base + 8u, 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out4_count = n_tok * 16u;
    bool aligned_out = ((n_rows & 3u) == 0u);
    for (uint idx4 = tid; idx4 < out4_count; idx4 += 128u) {
        uint tm = idx4 >> 4;
        uint rn4 = (idx4 & 15u) << 2;
        uint tg_r = rBase + rn4;
        float4 ov = *(threadgroup float4*)(outTile + (tm << 6) + rn4);
        if (aligned_out && tg_r + 3u < n_rows) {
            *(device float4*)(Y + tm * n_rows + tg_r) = ov;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (tg_r + c < n_rows) Y[tm * n_rows + tg_r + c] = ov[c];
            }
        }
    }
}

kernel void quant_packed_qkv_mma64_q4_0(
    device const float* X         [[buffer(0)]],
    device const uint4* q_qs      [[buffer(1)]],
    device const half4* q_scales  [[buffer(2)]],
    device const uint4* k_qs      [[buffer(3)]],
    device const half4* k_scales  [[buffer(4)]],
    device const uint4* v_qs      [[buffer(5)]],
    device const half4* v_scales  [[buffer(6)]],
    device float* q_out           [[buffer(7)]],
    device float* k_out           [[buffer(8)]],
    device float* v_out           [[buffer(9)]],
    constant PackedQkvParams& p   [[buffer(10)]],
    threadgroup half* sMem        [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    if (p.n_tok == 0u) return;
    uint q_blk = (p.q_rows + 63u) >> 6;
    uint k_blk = (p.k_rows + 63u) >> 6;
    uint v_blk = FC_K_EQ_V ? 0u : ((p.v_rows + 63u) >> 6);
    if (tgid >= q_blk + k_blk + v_blk) return;

    device const uint4* qs;
    device const half4* sc;
    device float* Y;
    uint rBase;
    uint n_rows;
    if (tgid < q_blk) {
        qs = q_qs; sc = q_scales; Y = q_out; rBase = tgid * 64u; n_rows = p.q_rows;
    } else if (tgid < q_blk + k_blk) {
        qs = k_qs; sc = k_scales; Y = k_out; rBase = (tgid - q_blk) * 64u; n_rows = p.k_rows;
    } else {
        qs = v_qs; sc = v_scales; Y = v_out; rBase = (tgid - q_blk - k_blk) * 64u; n_rows = p.v_rows;
    }
    mma_packed_q4_0_64x64_ntok_impl(qs, sc, X, Y, n_rows, p.n_cols, p.n_tok, rBase, tid, sgid, sMem);
}
