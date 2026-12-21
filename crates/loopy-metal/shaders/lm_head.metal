// Tied LM-head projection (Q6_K / Q8_0 / Q4_0 / Q4_K / F16 / BF16 / F32) + Two-Stage GPU Argmax.
// Expects common.metal and quant.metal prepended at compile time.

struct LmHeadParams {
    uint vocab_size;
    uint hidden_size;
    uint n_tok;
    float softcap; // e.g. 30.0f when FC_USE_SOFTCAP is true
};

inline float apply_softcap(float x, float cap) {
    if (!FC_USE_SOFTCAP || cap <= 0.0f) return x;
    float r = clamp(x / cap, -15.0f, 15.0f);
    return cap * tanh(r);
}

// Compute 1 weight row dotted against up to 8 input vectors, reading the quantized row ONCE.
inline void dot_1row_ntok_dispatch_sg(
    uint qtype,
    device const uchar* row0,
    device const float* x_base,
    uint n_tok,
    uint n_cols,
    uint lane,
    thread float4& outA,
    thread float4& outB)
{
    float4 a = float4(0.0f);
    float4 b = float4(0.0f);

    if (qtype == GGML_TYPE_Q6_K) {
        uint n_blocks = n_cols >> 8;
        uint b_grp = lane >> 4;
        uint sub = lane & 15u;
        uint h = sub >> 3;
        uint l_grp = sub & 7u;
        uint is = l_grp >> 2;
        uint ql_off = h * 64u + l_grp * 4u;
        uint qh_off = 128u + h * 32u + l_grp * 4u;
        uint sc_off = 192u + h * 8u + is;

        for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 2u) {
            device const uchar* blk = row0 + blk_i * 210u;
            float d = float(as_type<half>(*(device const ushort*)(blk + 208u)));
            uint qla = load_u32_from_u16((device const ushort*)(blk + ql_off));
            uint qlb = load_u32_from_u16((device const ushort*)(blk + ql_off + 32u));
            uint qhv = load_u32_from_u16((device const ushort*)(blk + qh_off));
            float s0 = float(as_type<char>(blk[sc_off + 0u]));
            float s1 = float(as_type<char>(blk[sc_off + 2u]));
            float s2 = float(as_type<char>(blk[sc_off + 4u]));
            float s3 = float(as_type<char>(blk[sc_off + 6u]));

            float4 fq0 = (float4(uint4(
                (qla & 0x0Fu) | ((qhv & 0x03u) << 4),
                ((qla >> 8) & 0x0Fu) | (((qhv >> 8) & 0x03u) << 4),
                ((qla >> 16) & 0x0Fu) | (((qhv >> 16) & 0x03u) << 4),
                ((qla >> 24) & 0x0Fu) | (((qhv >> 24) & 0x03u) << 4))) - 32.0f) * (d * s0);
            float4 fq1 = (float4(uint4(
                (qlb & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4),
                ((qlb >> 8) & 0x0Fu) | (((qhv >> 10) & 0x03u) << 4),
                ((qlb >> 16) & 0x0Fu) | (((qhv >> 18) & 0x03u) << 4),
                ((qlb >> 24) & 0x0Fu) | (((qhv >> 26) & 0x03u) << 4))) - 32.0f) * (d * s1);
            float4 fq2 = (float4(uint4(
                ((qla >> 4) & 0x0Fu) | (((qhv >> 4) & 0x03u) << 4),
                ((qla >> 12) & 0x0Fu) | (((qhv >> 12) & 0x03u) << 4),
                ((qla >> 20) & 0x0Fu) | (((qhv >> 20) & 0x03u) << 4),
                ((qla >> 28) & 0x0Fu) | (((qhv >> 28) & 0x03u) << 4))) - 32.0f) * (d * s2);
            float4 fq3 = (float4(uint4(
                ((qlb >> 4) & 0x0Fu) | (((qhv >> 6) & 0x03u) << 4),
                ((qlb >> 12) & 0x0Fu) | (((qhv >> 14) & 0x03u) << 4),
                ((qlb >> 20) & 0x0Fu) | (((qhv >> 22) & 0x03u) << 4),
                ((qlb >> 28) & 0x0Fu) | (((qhv >> 30) & 0x03u) << 4))) - 32.0f) * (d * s3);

            #define ACC_1R_Q6(t, vec, comp) \
                if (FC_N_TOK > t) { \
                    device const float4* xp = (device const float4*)(x_base + t * n_cols + blk_i * 256u + h * 128u + l_grp * 4u); \
                    vec.comp += metal::dot(fq0, xp[0]) + metal::dot(fq1, xp[8]) + metal::dot(fq2, xp[16]) + metal::dot(fq3, xp[24]); \
                }
            ACC_1R_Q6(0u, a, x);
            ACC_1R_Q6(1u, a, y);
            ACC_1R_Q6(2u, a, z);
            ACC_1R_Q6(3u, a, w);
            ACC_1R_Q6(4u, b, x);
            ACC_1R_Q6(5u, b, y);
            ACC_1R_Q6(6u, b, z);
            ACC_1R_Q6(7u, b, w);
            #undef ACC_1R_Q6
        }
        outA = simd_sum(a);
        outB = (FC_N_TOK > 4u) ? simd_sum(b) : float4(0.0f);
    } else if (qtype == GGML_TYPE_Q8_0) {
        uint n_blocks = n_cols >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
            device const ushort* u0 = (device const ushort*)(row0 + blk_i * 34u);
            float d = float(as_type<half>(u0[0]));
            uint qoff = 1u + 4u * sub;
            char2 c0 = as_type<char2>(u0[qoff + 0u]);
            char2 c1 = as_type<char2>(u0[qoff + 1u]);
            char2 c2 = as_type<char2>(u0[qoff + 2u]);
            char2 c3 = as_type<char2>(u0[qoff + 3u]);
            float4 fq0 = float4(c0.x, c0.y, c1.x, c1.y) * d;
            float4 fq1 = float4(c2.x, c2.y, c3.x, c3.y) * d;
            #define ACC_1R_Q8(t, vec, comp) \
                if (FC_N_TOK > t) { \
                    device const float4* xp = (device const float4*)(x_base + t * n_cols + (blk_i << 5) + (sub << 3)); \
                    vec.comp += metal::dot(fq0, xp[0]) + metal::dot(fq1, xp[1]); \
                }
            ACC_1R_Q8(0u, a, x);
            ACC_1R_Q8(1u, a, y);
            ACC_1R_Q8(2u, a, z);
            ACC_1R_Q8(3u, a, w);
            ACC_1R_Q8(4u, b, x);
            ACC_1R_Q8(5u, b, y);
            ACC_1R_Q8(6u, b, z);
            ACC_1R_Q8(7u, b, w);
            #undef ACC_1R_Q8
        }
        outA = simd_sum(a);
        outB = (FC_N_TOK > 4u) ? simd_sum(b) : float4(0.0f);
    } else if (qtype == GGML_TYPE_Q4_0) {
        uint n_blocks = n_cols >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
            device const ushort* u0 = (device const ushort*)(row0 + blk_i * 18u);
            float d = float(as_type<half>(u0[0]));
            uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
            float4 lo0 = (float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu) - 8.0f) * d;
            float4 hi0 = (float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu) - 8.0f) * d;
            #define ACC_1R_Q4(t, vec, comp) \
                if (FC_N_TOK > t) { \
                    device const float4* xp = (device const float4*)(x_base + t * n_cols + (blk_i << 5)); \
                    vec.comp += metal::dot(lo0, xp[sub]) + metal::dot(hi0, xp[4u + sub]); \
                }
            ACC_1R_Q4(0u, a, x);
            ACC_1R_Q4(1u, a, y);
            ACC_1R_Q4(2u, a, z);
            ACC_1R_Q4(3u, a, w);
            ACC_1R_Q4(4u, b, x);
            ACC_1R_Q4(5u, b, y);
            ACC_1R_Q4(6u, b, z);
            ACC_1R_Q4(7u, b, w);
            #undef ACC_1R_Q4
        }
        outA = simd_sum(a);
        outB = (FC_N_TOK > 4u) ? simd_sum(b) : float4(0.0f);
    } else {
        for (uint t = 0u; t < n_tok; ++t) {
            float2 res = dot_2rows_dispatch_sg(qtype, row0, row0, false, x_base + t * n_cols, n_cols, lane);
            if (t < 4u) a[t] = res.x; else b[t - 4u] = res.x;
        }
        outA = a;
        outB = b;
    }
}

// Compute full logits[n_tok, vocab_size] with optional softcap (FC_USE_SOFTCAP).
// Grid: (ceil(vocab_size / 4), 1, 1) when n_tok == 1, or (ceil(vocab_size / 2), 1, 1) when n_tok > 1.
// Threads/TG: (64, 1, 1) (2 simdgroups).
kernel void lm_head_logits(
    device const uchar* token_embd [[buffer(0)]], // [vocab_size, hidden_size]
    device const float* h_final    [[buffer(1)]], // [n_tok, hidden_size]
    device float* logits_out       [[buffer(2)]], // [n_tok, vocab_size]
    constant LmHeadParams& p       [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    if (FC_N_TOK == 1u) {
        uint r0 = tgid * 4u + sgid * 2u;
        if (r0 >= p.vocab_size) return;
        bool has_r1 = (r0 + 1u < p.vocab_size);
        device const uchar* p0 = token_embd + r0 * row_stride;
        device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;
        float2 res = dot_2rows_dispatch_sg(FC_QUANT_TYPE, p0, p1, has_r1, h_final, p.hidden_size, lane);
        if (lane == 0u) {
            logits_out[r0] = apply_softcap(res.x, p.softcap);
            if (has_r1) logits_out[r0 + 1u] = apply_softcap(res.y, p.softcap);
        }
    } else {
        uint r = tgid * 2u + sgid;
        if (r >= p.vocab_size) return;
        device const uchar* pr = token_embd + r * row_stride;
        float4 a, b;
        dot_1row_ntok_dispatch_sg(FC_QUANT_TYPE, pr, h_final, p.n_tok, p.hidden_size, lane, a, b);
        if (lane == 0u) {
            if (FC_N_TOK > 0u) logits_out[0u * p.vocab_size + r] = apply_softcap(a.x, p.softcap);
            if (FC_N_TOK > 1u) logits_out[1u * p.vocab_size + r] = apply_softcap(a.y, p.softcap);
            if (FC_N_TOK > 2u) logits_out[2u * p.vocab_size + r] = apply_softcap(a.z, p.softcap);
            if (FC_N_TOK > 3u) logits_out[3u * p.vocab_size + r] = apply_softcap(a.w, p.softcap);
            if (FC_N_TOK > 4u) logits_out[4u * p.vocab_size + r] = apply_softcap(b.x, p.softcap);
            if (FC_N_TOK > 5u) logits_out[5u * p.vocab_size + r] = apply_softcap(b.y, p.softcap);
            if (FC_N_TOK > 6u) logits_out[6u * p.vocab_size + r] = apply_softcap(b.z, p.softcap);
            if (FC_N_TOK > 7u) logits_out[7u * p.vocab_size + r] = apply_softcap(b.w, p.softcap);
        }
    }
}

// Fused Stage-1 LM-head + local argmax (skips tanh softcap and avoids writing 1 MB logits buffer!).
// Each TG (64 threads = 2 simdgroups) processes 16 rows -> reduces 262144 rows down to 16384 pairs!
// Grid: (ceil(vocab_size / 16), 1, 1), Threads/TG: (64, 1, 1).
constant uint LM_ARGMAX_ROWS_PER_TG = 16u;

kernel void lm_head_argmax_stage1(
    device const uchar* token_embd [[buffer(0)]],
    device const float* h_final    [[buffer(1)]],
    device float* partial_vals     [[buffer(2)]], // [n_tok, n_groups]
    device uint* partial_idxs      [[buffer(3)]], // [n_tok, n_groups]
    constant LmHeadParams& p       [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n_groups = (p.vocab_size + LM_ARGMAX_ROWS_PER_TG - 1u) / LM_ARGMAX_ROWS_PER_TG;
    if (tgid >= n_groups) return;

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    uint base_r = tgid * LM_ARGMAX_ROWS_PER_TG;

    if (FC_N_TOK == 1u) {
        float best_val = -INFINITY;
        uint best_idx = 0xFFFFFFFFu;

        for (uint off = sgid * 2u; off < LM_ARGMAX_ROWS_PER_TG; off += 4u) {
            uint r0 = base_r + off;
            if (r0 >= p.vocab_size) break;
            bool has_r1 = (r0 + 1u < p.vocab_size);
            device const uchar* p0 = token_embd + r0 * row_stride;
            device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;
            float2 res = dot_2rows_dispatch_sg(FC_QUANT_TYPE, p0, p1, has_r1, h_final, p.hidden_size, lane);
            if (lane == 0u) {
                if (res.x > best_val || (res.x == best_val && r0 < best_idx)) {
                    best_val = res.x;
                    best_idx = r0;
                }
                if (has_r1 && (res.y > best_val || (res.y == best_val && (r0 + 1u) < best_idx))) {
                    best_val = res.y;
                    best_idx = r0 + 1u;
                }
            }
        }

        threadgroup float sg_v[2];
        threadgroup uint  sg_i[2];
        if (lane == 0u) {
            sg_v[sgid] = best_val;
            sg_i[sgid] = best_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sg_v[0];
            uint  fi = sg_i[0];
            if (sg_v[1] > fv || (sg_v[1] == fv && sg_i[1] < fi)) {
                fv = sg_v[1];
                fi = sg_i[1];
            }
            partial_vals[tgid] = fv;
            partial_idxs[tgid] = fi;
        }
    } else {
        float4 bvA = float4(-INFINITY), bvB = float4(-INFINITY);
        uint4  biA = uint4(0xFFFFFFFFu), biB = uint4(0xFFFFFFFFu);

        for (uint off = sgid; off < LM_ARGMAX_ROWS_PER_TG; off += 2u) {
            uint r = base_r + off;
            if (r >= p.vocab_size) break;
            device const uchar* pr = token_embd + r * row_stride;
            float4 a, b;
            dot_1row_ntok_dispatch_sg(FC_QUANT_TYPE, pr, h_final, p.n_tok, p.hidden_size, lane, a, b);
            if (lane == 0u) {
                #define UPD_BEST_1R(t, vvec, ccomp, bvvec, bivec) \
                    if (FC_N_TOK > t) { \
                        float val = vvec.ccomp; \
                        if (val > bvvec.ccomp || (val == bvvec.ccomp && r < bivec.ccomp)) { \
                            bvvec.ccomp = val; \
                            bivec.ccomp = r; \
                        } \
                    }
                UPD_BEST_1R(0u, a, x, bvA, biA);
                UPD_BEST_1R(1u, a, y, bvA, biA);
                UPD_BEST_1R(2u, a, z, bvA, biA);
                UPD_BEST_1R(3u, a, w, bvA, biA);
                UPD_BEST_1R(4u, b, x, bvB, biB);
                UPD_BEST_1R(5u, b, y, bvB, biB);
                UPD_BEST_1R(6u, b, z, bvB, biB);
                UPD_BEST_1R(7u, b, w, bvB, biB);
                #undef UPD_BEST_1R
            }
        }

        threadgroup float sg_v[2 * 8];
        threadgroup uint  sg_i[2 * 8];
        if (lane == 0u) {
            uint base = sgid * 8u;
            if (FC_N_TOK > 0u) { sg_v[base + 0u] = bvA.x; sg_i[base + 0u] = biA.x; }
            if (FC_N_TOK > 1u) { sg_v[base + 1u] = bvA.y; sg_i[base + 1u] = biA.y; }
            if (FC_N_TOK > 2u) { sg_v[base + 2u] = bvA.z; sg_i[base + 2u] = biA.z; }
            if (FC_N_TOK > 3u) { sg_v[base + 3u] = bvA.w; sg_i[base + 3u] = biA.w; }
            if (FC_N_TOK > 4u) { sg_v[base + 4u] = bvB.x; sg_i[base + 4u] = biB.x; }
            if (FC_N_TOK > 5u) { sg_v[base + 5u] = bvB.y; sg_i[base + 5u] = biB.y; }
            if (FC_N_TOK > 6u) { sg_v[base + 6u] = bvB.z; sg_i[base + 6u] = biB.z; }
            if (FC_N_TOK > 7u) { sg_v[base + 7u] = bvB.w; sg_i[base + 7u] = biB.w; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < FC_N_TOK) {
            uint t = tid;
            float fv = sg_v[t];
            uint  fi = sg_i[t];
            if (sg_v[8u + t] > fv || (sg_v[8u + t] == fv && sg_i[8u + t] < fi)) {
                fv = sg_v[8u + t];
                fi = sg_i[8u + t];
            }
            partial_vals[t * n_groups + tgid] = fv;
            partial_idxs[t * n_groups + tgid] = fi;
        }
    }
}

struct ArgmaxStage2Params {
    uint count;
    uint n_tok;
    uint _pad0;
    uint _pad1;
};

// Threadgroup-tiled multi-token LM-head argmax for n_tok = 2..8.
// Uses shared load_sx_chunk + dot_1row_chunk_sx from quant.metal (2048-elem half chunks for n_tok <= 4).
// Grid: (ceil(vocab_size / 16), 1, 1), Threads/TG: (256, 1, 1).
kernel void lm_head_argmax_stage1_ntok(
    device const uchar* token_embd [[buffer(0)]],
    device const float* h_final    [[buffer(1)]],
    device float* partial_vals     [[buffer(2)]], // [n_tok, n_groups]
    device uint* partial_idxs      [[buffer(3)]], // [n_tok, n_groups]
    constant LmHeadParams& p       [[buffer(4)]],
    threadgroup half* sX           [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n_groups = (p.vocab_size + LM_ARGMAX_ROWS_PER_TG - 1u) / LM_ARGMAX_ROWS_PER_TG;
    if (tgid >= n_groups) return;

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    uint base_r = tgid * LM_ARGMAX_ROWS_PER_TG;

    uint r0 = base_r + sgid + 0u;
    uint r1 = base_r + sgid + 8u;
    bool v0 = (r0 < p.vocab_size);
    bool v1 = (r1 < p.vocab_size);

    device const uchar* p0 = v0 ? (token_embd + r0 * row_stride) : token_embd;
    device const uchar* p1 = v1 ? (token_embd + r1 * row_stride) : token_embd;

    uint chunk_cap = (FC_N_TOK <= 4u) ? 1536u : 1024u;
    float4 a0 = float4(0.0f), b0 = float4(0.0f);
    float4 a1 = float4(0.0f), b1 = float4(0.0f);

    for (uint k_base = 0u; k_base < p.hidden_size; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.hidden_size - k_base);
        load_sx_chunk(h_final, p.hidden_size, k_base, chunk_elems, chunk_cap, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_byte_off = quant_row_bytes(FC_QUANT_TYPE, k_base);
        if (FC_N_TOK <= 4u) {
            if (v0) dot_1row_chunk_sx<false>(FC_QUANT_TYPE, p0 + k_byte_off, chunk_elems, chunk_cap, sX, lane, a0, b0);
            if (v1) dot_1row_chunk_sx<false>(FC_QUANT_TYPE, p1 + k_byte_off, chunk_elems, chunk_cap, sX, lane, a1, b1);
        } else {
            if (v0) dot_1row_chunk_sx<true>(FC_QUANT_TYPE, p0 + k_byte_off, chunk_elems, chunk_cap, sX, lane, a0, b0);
            if (v1) dot_1row_chunk_sx<true>(FC_QUANT_TYPE, p1 + k_byte_off, chunk_elems, chunk_cap, sX, lane, a1, b1);
        }
        if (k_base + chunk_cap < p.hidden_size) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (v0) { a0 = simd_sum(a0); if (FC_N_TOK > 4u) b0 = simd_sum(b0); }
    if (v1) { a1 = simd_sum(a1); if (FC_N_TOK > 4u) b1 = simd_sum(b1); }

    threadgroup float sg_v[8u * 8u];
    threadgroup uint  sg_i[8u * 8u];

    if (lane == 0u) {
        #define PICK_2_ROWS(t, vec0, vec1, comp) \
            if (FC_N_TOK > t) { \
                float bv = -INFINITY; \
                uint  bi = 0xFFFFFFFFu; \
                if (v0 && (vec0.comp > bv || (vec0.comp == bv && r0 < bi))) { bv = vec0.comp; bi = r0; } \
                if (v1 && (vec1.comp > bv || (vec1.comp == bv && r1 < bi))) { bv = vec1.comp; bi = r1; } \
                sg_v[t * 8u + sgid] = bv; \
                sg_i[t * 8u + sgid] = bi; \
            }
        PICK_2_ROWS(0u, a0, a1, x);
        PICK_2_ROWS(1u, a0, a1, y);
        PICK_2_ROWS(2u, a0, a1, z);
        PICK_2_ROWS(3u, a0, a1, w);
        if (FC_N_TOK > 4u) {
            PICK_2_ROWS(4u, b0, b1, x);
            PICK_2_ROWS(5u, b0, b1, y);
            PICK_2_ROWS(6u, b0, b1, z);
            PICK_2_ROWS(7u, b0, b1, w);
        }
        #undef PICK_2_ROWS
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid < FC_N_TOK) {
        uint t = sgid;
        float lv = (lane < 8u) ? sg_v[t * 8u + lane] : -INFINITY;
        uint  li = (lane < 8u) ? sg_i[t * 8u + lane] : 0xFFFFFFFFu;
        float mv = simd_max(lv);
        uint  mi = simd_min((lv == mv) ? li : 0xFFFFFFFFu);
        if (lane == 0u) {
            partial_vals[t * n_groups + tgid] = mv;
            partial_idxs[t * n_groups + tgid] = mi;
        }
    }
}

// Stage-2 GPU Argmax: reduces partial_vals/partial_idxs (or raw logits when stride=vocab) to 1 uint32 per token.
struct ArgmaxAppendParams {
    uint count;
    uint n_tok;
    uint base_pos;
    uint advance_pos;
};

inline uint argmax_reduce_tg_256(
    device const float* vp,
    device const uint* ip,
    uint count,
    uint tid,
    uint sgid,
    uint lane,
    threadgroup float* s_v,
    threadgroup uint* s_i)
{
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < count; i += 256u) {
        float v = vp[i];
        uint idx = ip[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    float sg_max = simd_max(best_v);
    uint cand_i = (best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    uint sg_idx = simd_min(cand_i);

    if (lane == 0u) {
        s_v[sgid] = sg_max;
        s_i[sgid] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gidx = 0xFFFFFFFFu;
    if (sgid == 0u) {
        float v = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
        float gmax = simd_max(v);
        gidx = simd_min((v == gmax) ? i : 0xFFFFFFFFu);
    }
    return gidx;
}

// Grid: (1, n_tok, 1), Threads/TG: (256, 1, 1).
kernel void lm_head_argmax_stage2(
    device const float* vals_in [[buffer(0)]],
    device const uint* idxs_in  [[buffer(1)]],
    device uint* out_tokens     [[buffer(2)]],
    constant ArgmaxStage2Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    if (t >= p.n_tok) return;

    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    uint gidx = argmax_reduce_tg_256(
        vals_in + t * p.count, idxs_in + t * p.count, p.count, tid, sgid, lane, s_v, s_i);
    if (sgid == 0u && lane == 0u) {
        out_tokens[t] = gidx;
    }
}

// GPU-driven decode stage 2: writes next_tok_buf[0..n_tok], appends out_history[(pos - base_pos) + t],
// and optionally increments step_pos_buf[0] += n_tok with zero CPU synchronization.
// Grid: (1, 1, 1), Threads/TG: (256, 1, 1).
kernel void lm_head_argmax_stage2_append(
    device const float* vals_in     [[buffer(0)]],
    device const uint* idxs_in      [[buffer(1)]],
    device uint* out_history        [[buffer(2)]],
    device uint* next_tok_buf       [[buffer(3)]],
    device uint* step_pos_buf       [[buffer(4)]],
    constant ArgmaxAppendParams& p  [[buffer(5)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    uint pos = step_pos_buf[0];
    uint hist_base = (pos >= p.base_pos) ? (pos - p.base_pos) : 0u;

    for (uint t = 0u; t < p.n_tok; ++t) {
        uint gidx = argmax_reduce_tg_256(
            vals_in + t * p.count, idxs_in + t * p.count, p.count, tid, sgid, lane, s_v, s_i);
        if (sgid == 0u && lane == 0u) {
            next_tok_buf[t] = gidx;
            out_history[hist_base + t] = gidx;
        }
        if (t + 1u < p.n_tok) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u && p.advance_pos != 0u) {
        step_pos_buf[0] = pos + p.n_tok;
    }
}

// Standalone logits argmax stage 1 (reduces raw logits[n_tok, vocab] -> partial[n_tok, n_groups]).
// Grid: (n_groups, n_tok, 1), Threads/TG: (256, 1, 1), each TG handles 1024 logits.
kernel void logits_argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idxs  [[buffer(2)]],
    constant ArgmaxStage2Params& p [[buffer(3)]], // p.count = vocab_size
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    if (t >= p.n_tok) return;
    uint n_groups = (p.count + 1023u) / 1024u;
    if (tgid.x >= n_groups) return;

    device const float* lp = logits + t * p.count;
    uint base = tgid.x * 1024u;
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint off = tid; off < 1024u; off += 256u) {
        uint idx = base + off;
        if (idx < p.count) {
            float v = lp[idx];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }

    float sg_max = simd_max(best_v);
    uint sg_idx = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    if (lane == 0u) {
        s_v[sgid] = sg_max;
        s_i[sgid] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float v = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
        float gmax = simd_max(v);
        uint  gidx = simd_min((v == gmax) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            partial_vals[t * n_groups + tgid.x] = gmax;
            partial_idxs[t * n_groups + tgid.x] = gidx;
        }
    }
}

// ============================================================================
// LoopyQ6_K (.loopy-pack) Split-Plane Tied LM-Head + Argmax Stage 1
// ============================================================================

inline void dequant_packed_q6_k_half_lane(
    device const uint* ql_u32,
    device const uint* qh_u32,
    uint ql_base,
    uint qh_base,
    uint l_sub,
    uint sc_lo,
    uint sc_hi,
    uint is,
    float d,
    thread float4& fq0,
    thread float4& fq1,
    thread float4& fq2,
    thread float4& fq3)
{
    uint qla = ql_u32[ql_base + l_sub];
    uint qlb = ql_u32[ql_base + 8u + l_sub];
    uint qhv = qh_u32[qh_base + l_sub];
    float s0 = d * float(as_type<char>(uchar((sc_lo >> (is * 8u)) & 0xFFu)));
    float s1 = d * float(as_type<char>(uchar((sc_lo >> ((2u + is) * 8u)) & 0xFFu)));
    float s2 = d * float(as_type<char>(uchar((sc_hi >> (is * 8u)) & 0xFFu)));
    float s3 = d * float(as_type<char>(uchar((sc_hi >> ((2u + is) * 8u)) & 0xFFu)));

    fq0 = (float4(uint4(
        (qla & 0x0Fu) | ((qhv & 0x03u) << 4),
        ((qla >> 8) & 0x0Fu) | (((qhv >> 8) & 0x03u) << 4),
        ((qla >> 16) & 0x0Fu) | (((qhv >> 16) & 0x03u) << 4),
        ((qla >> 24) & 0x0Fu) | (((qhv >> 24) & 0x03u) << 4))) - 32.0f) * s0;
    fq1 = (float4(uint4(
        (qlb & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4),
        ((qlb >> 8) & 0x0Fu) | (((qhv >> 10) & 0x03u) << 4),
        ((qlb >> 16) & 0x0Fu) | (((qhv >> 18) & 0x03u) << 4),
        ((qlb >> 24) & 0x0Fu) | (((qhv >> 26) & 0x03u) << 4))) - 32.0f) * s1;
    fq2 = (float4(uint4(
        ((qla >> 4) & 0x0Fu) | (((qhv >> 4) & 0x03u) << 4),
        ((qla >> 12) & 0x0Fu) | (((qhv >> 12) & 0x03u) << 4),
        ((qla >> 20) & 0x0Fu) | (((qhv >> 20) & 0x03u) << 4),
        ((qla >> 28) & 0x0Fu) | (((qhv >> 28) & 0x03u) << 4))) - 32.0f) * s2;
    fq3 = (float4(uint4(
        ((qlb >> 4) & 0x0Fu) | (((qhv >> 6) & 0x03u) << 4),
        ((qlb >> 12) & 0x0Fu) | (((qhv >> 14) & 0x03u) << 4),
        ((qlb >> 20) & 0x0Fu) | (((qhv >> 22) & 0x03u) << 4),
        ((qlb >> 28) & 0x0Fu) | (((qhv >> 30) & 0x03u) << 4))) - 32.0f) * s3;
}

// Packed Q6_K Stage-1 LM-head argmax for n_tok = 1:
// 256 threads (8 sgs = 8 tiles = 32 rows/TG), TG-cached FP32 h_final (chunks of 2048 floats = 8 KB).
// Grid: (ceil(vocab_size / 32), 1, 1), Threads/TG: (256, 1, 1), TG mem: 8,192 B.
constant uint LM_PACKED_ROWS_PER_TG = 32u;

kernel void lm_head_argmax_packed_q6_k_stage1(
    device const uint* ql_u32       [[buffer(0)]],
    device const uint* qh_u32       [[buffer(1)]],
    device const uint4* scales_u4   [[buffer(2)]],
    device const half4* d_h4        [[buffer(3)]],
    device const float* h_final     [[buffer(4)]],
    device float* partial_vals      [[buffer(5)]],
    device uint* partial_idxs       [[buffer(6)]],
    constant LmHeadParams& p        [[buffer(7)]],
    threadgroup float* sX           [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n_groups = (p.vocab_size + LM_PACKED_ROWS_PER_TG - 1u) / LM_PACKED_ROWS_PER_TG;
    if (tgid >= n_groups) return;

    uint tile_r = tgid * 8u + sgid;
    uint row_sub = lane >> 3;
    uint l_sub = lane & 7u;
    uint is = l_sub >> 2;
    uint r = tile_r * 4u + row_sub;
    bool valid_r = (r < p.vocab_size);
    uint n_blocks = p.hidden_size >> 8;

    float acc = 0.0f;
    uint chunk_cap = min(p.hidden_size, 4096u);

    for (uint k_base = 0u; k_base < p.hidden_size; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.hidden_size - k_base);
        uint vecs = chunk_elems >> 2;
        for (uint v = tid; v < vecs; v += 256u) {
            *(threadgroup float4*)(sX + (v << 2)) = *(device const float4*)(h_final + k_base + (v << 2));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r) {
            uint k_blk_base = k_base >> 8;
            uint cur_blocks = chunk_elems >> 8;
            for (uint b_loc = 0u; b_loc < cur_blocks; ++b_loc) {
                uint tb = tile_r * n_blocks + k_blk_base + b_loc;
                float d = float(d_h4[tb][row_sub]);
                uint4 sc4 = scales_u4[tb * 4u + row_sub];
                uint ql_base = (tb * 4u + row_sub) * 32u;
                uint qh_base = (tb * 4u + row_sub) * 16u;

                float4 fq0, fq1, fq2, fq3;
                dequant_packed_q6_k_half_lane(
                    ql_u32, qh_u32, ql_base, qh_base, l_sub, sc4.x, sc4.y, is, d, fq0, fq1, fq2, fq3);
                threadgroup const float4* xp0 = (threadgroup const float4*)(sX + (b_loc << 8) + (l_sub << 2));
                acc += metal::dot(fq0, xp0[0]) + metal::dot(fq1, xp0[8])
                     + metal::dot(fq2, xp0[16]) + metal::dot(fq3, xp0[24]);

                dequant_packed_q6_k_half_lane(
                    ql_u32, qh_u32, ql_base + 16u, qh_base + 8u, l_sub, sc4.z, sc4.w, is, d, fq0, fq1, fq2, fq3);
                threadgroup const float4* xp1 = (threadgroup const float4*)(sX + (b_loc << 8) + 128u + (l_sub << 2));
                acc += metal::dot(fq0, xp1[0]) + metal::dot(fq1, xp1[8])
                     + metal::dot(fq2, xp1[16]) + metal::dot(fq3, xp1[24]);
            }
        }
        if (k_base + chunk_cap < p.hidden_size) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);

    float my_v = (l_sub == 0u && valid_r) ? acc : -INFINITY;
    uint  my_i = (l_sub == 0u && valid_r) ? r : 0xFFFFFFFFu;
    float sg_max = simd_max(my_v);
    uint  sg_idx = simd_min((my_v == sg_max) ? my_i : 0xFFFFFFFFu);

    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lane == 0u) {
        sg_v[sgid] = sg_max;
        sg_i[sgid] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float lv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint  li = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        float mv = simd_max(lv);
        uint  mi = simd_min((lv == mv) ? li : 0xFFFFFFFFu);
        if (lane == 0u) {
            partial_vals[tgid] = mv;
            partial_idxs[tgid] = mi;
        }
    }
}

inline void dequant_packed_q6_k_half4_int_lane(
    device const uint* ql_u32,
    device const uint* qh_u32,
    uint ql_base,
    uint qh_base,
    uint l_sub,
    uint sc_lo,
    uint sc_hi,
    uint is,
    float d,
    thread half4& hq0,
    thread half4& hq1,
    thread half4& hq2,
    thread half4& hq3,
    thread float4& sv)
{
    uint qla = ql_u32[ql_base + l_sub];
    uint qlb = ql_u32[ql_base + 8u + l_sub];
    uint qhv = qh_u32[qh_base + l_sub];
    sv = d * float4(
        float(as_type<char>(uchar((sc_lo >> (is * 8u)) & 0xFFu))),
        float(as_type<char>(uchar((sc_lo >> ((2u + is) * 8u)) & 0xFFu))),
        float(as_type<char>(uchar((sc_hi >> (is * 8u)) & 0xFFu))),
        float(as_type<char>(uchar((sc_hi >> ((2u + is) * 8u)) & 0xFFu))));

    hq0 = half4(ushort4(
        (qla & 0x0Fu) | ((qhv & 0x03u) << 4),
        ((qla >> 8) & 0x0Fu) | (((qhv >> 8) & 0x03u) << 4),
        ((qla >> 16) & 0x0Fu) | (((qhv >> 16) & 0x03u) << 4),
        ((qla >> 24) & 0x0Fu) | (((qhv >> 24) & 0x03u) << 4))) - 32.0h;
    hq1 = half4(ushort4(
        (qlb & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4),
        ((qlb >> 8) & 0x0Fu) | (((qhv >> 10) & 0x03u) << 4),
        ((qlb >> 16) & 0x0Fu) | (((qhv >> 18) & 0x03u) << 4),
        ((qlb >> 24) & 0x0Fu) | (((qhv >> 26) & 0x03u) << 4))) - 32.0h;
    hq2 = half4(ushort4(
        ((qla >> 4) & 0x0Fu) | (((qhv >> 4) & 0x03u) << 4),
        ((qla >> 12) & 0x0Fu) | (((qhv >> 12) & 0x03u) << 4),
        ((qla >> 20) & 0x0Fu) | (((qhv >> 20) & 0x03u) << 4),
        ((qla >> 28) & 0x0Fu) | (((qhv >> 28) & 0x03u) << 4))) - 32.0h;
    hq3 = half4(ushort4(
        ((qlb >> 4) & 0x0Fu) | (((qhv >> 6) & 0x03u) << 4),
        ((qlb >> 12) & 0x0Fu) | (((qhv >> 14) & 0x03u) << 4),
        ((qlb >> 20) & 0x0Fu) | (((qhv >> 22) & 0x03u) << 4),
        ((qlb >> 28) & 0x0Fu) | (((qhv >> 30) & 0x03u) << 4))) - 32.0h;
}

// Packed Q6_K Stage-1 LM-head argmax for n_tok = 2..=8:
// 256 threads (8 sgs = 32 rows/TG), chunked TG half sX (<= 16 KB, aliased reduction at end).
// Grid: (ceil(vocab_size / 32), 1, 1), Threads/TG: (256, 1, 1).
kernel void lm_head_argmax_packed_q6_k_stage1_ntok(
    device const uint* ql_u32       [[buffer(0)]],
    device const uint* qh_u32       [[buffer(1)]],
    device const uint4* scales_u4   [[buffer(2)]],
    device const half4* d_h4        [[buffer(3)]],
    device const float* h_final     [[buffer(4)]],
    device float* partial_vals      [[buffer(5)]],
    device uint* partial_idxs       [[buffer(6)]],
    constant LmHeadParams& p        [[buffer(7)]],
    threadgroup half* sX            [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n_groups = (p.vocab_size + LM_PACKED_ROWS_PER_TG - 1u) / LM_PACKED_ROWS_PER_TG;
    if (tgid >= n_groups) return;

    uint tile_r = tgid * 8u + sgid;
    uint row_sub = lane >> 3;
    uint l_sub = lane & 7u;
    uint is = l_sub >> 2;
    uint r = tile_r * 4u + row_sub;
    bool valid_r = (r < p.vocab_size);
    uint n_blocks = p.hidden_size >> 8;

    uint chunk_cap = (FC_N_TOK <= 4u) ? 2048u : ((FC_N_TOK <= 8u) ? 1024u : 512u);

    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float4 a2 = float4(0.0f), a3 = float4(0.0f);

    for (uint k_base = 0u; k_base < p.hidden_size; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.hidden_size - k_base);
        uint vecs = chunk_elems >> 2;
        for (uint t = 0u; t < FC_N_TOK; ++t) {
            device const float* hp = h_final + t * p.hidden_size + k_base;
            threadgroup half* dst = sX + t * chunk_cap;
            for (uint v = tid; v < vecs; v += 256u) {
                *(threadgroup half4*)(dst + (v << 2)) = half4(*(device const float4*)(hp + (v << 2)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r) {
            uint k_blk_base = k_base >> 8;
            uint cur_blocks = chunk_elems >> 8;
            for (uint b_loc = 0u; b_loc < cur_blocks; ++b_loc) {
                uint tb = tile_r * n_blocks + k_blk_base + b_loc;
                float d = float(d_h4[tb][row_sub]);
                uint4 sc4 = scales_u4[tb * 4u + row_sub];
                uint ql_base = (tb * 4u + row_sub) * 32u;
                uint qh_base = (tb * 4u + row_sub) * 16u;

                #define PK6_TAP(t_idx, vec, comp, x_elem_off) \
                    if (FC_N_TOK > t_idx) { \
                        threadgroup const half4* xp = (threadgroup const half4*)(sX + (t_idx) * chunk_cap + (x_elem_off)); \
                        vec.comp += float(metal::dot(hq0, xp[0])) * sv.x \
                                  + float(metal::dot(hq1, xp[8])) * sv.y \
                                  + float(metal::dot(hq2, xp[16])) * sv.z \
                                  + float(metal::dot(hq3, xp[24])) * sv.w; \
                    }
                #define PK6_ACC_HALF(h_off, x_elem_off) \
                    { \
                        half4 hq0, hq1, hq2, hq3; \
                        float4 sv; \
                        dequant_packed_q6_k_half4_int_lane( \
                            ql_u32, qh_u32, ql_base + (h_off) * 16u, qh_base + (h_off) * 8u, l_sub, \
                            ((h_off) == 0u) ? sc4.x : sc4.z, ((h_off) == 0u) ? sc4.y : sc4.w, \
                            is, d, hq0, hq1, hq2, hq3, sv); \
                        PK6_TAP(0u, a0, x, x_elem_off) PK6_TAP(1u, a0, y, x_elem_off) PK6_TAP(2u, a0, z, x_elem_off) PK6_TAP(3u, a0, w, x_elem_off) \
                        if (FC_N_TOK > 4u) { \
                            PK6_TAP(4u, a1, x, x_elem_off) PK6_TAP(5u, a1, y, x_elem_off) PK6_TAP(6u, a1, z, x_elem_off) PK6_TAP(7u, a1, w, x_elem_off) \
                        } \
                        if (FC_N_TOK > 8u) { \
                            PK6_TAP(8u, a2, x, x_elem_off) PK6_TAP(9u, a2, y, x_elem_off) PK6_TAP(10u, a2, z, x_elem_off) PK6_TAP(11u, a2, w, x_elem_off) \
                            PK6_TAP(12u, a3, x, x_elem_off) PK6_TAP(13u, a3, y, x_elem_off) PK6_TAP(14u, a3, z, x_elem_off) PK6_TAP(15u, a3, w, x_elem_off) \
                        } \
                    }
                PK6_ACC_HALF(0u, (b_loc << 8) + (l_sub << 2))
                PK6_ACC_HALF(1u, (b_loc << 8) + 128u + (l_sub << 2))
                #undef PK6_ACC_HALF
                #undef PK6_TAP
            }
        }
        if (k_base + chunk_cap < p.hidden_size) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #define PK6_XOR_SUM(v) { v += simd_shuffle_xor(v, 1u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 4u); }
    PK6_XOR_SUM(a0)
    if (FC_N_TOK > 4u) PK6_XOR_SUM(a1)
    if (FC_N_TOK > 8u) { PK6_XOR_SUM(a2) PK6_XOR_SUM(a3) }
    #undef PK6_XOR_SUM

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_v = (threadgroup float*)sX;
    threadgroup uint*  sg_i = (threadgroup uint*)(sg_v + 16u * 8u);

    #define PK6_PICK_SG(t_idx, vec, comp) \
        if (FC_N_TOK > t_idx) { \
            float my_v = (l_sub == 0u && valid_r) ? vec.comp : -INFINITY; \
            uint  my_i = (l_sub == 0u && valid_r) ? r : 0xFFFFFFFFu; \
            float sg_max = simd_max(my_v); \
            uint  sg_idx = simd_min((my_v == sg_max) ? my_i : 0xFFFFFFFFu); \
            if (lane == 0u) { \
                sg_v[(t_idx) * 8u + sgid] = sg_max; \
                sg_i[(t_idx) * 8u + sgid] = sg_idx; \
            } \
        }
    PK6_PICK_SG(0u, a0, x) PK6_PICK_SG(1u, a0, y) PK6_PICK_SG(2u, a0, z) PK6_PICK_SG(3u, a0, w)
    if (FC_N_TOK > 4u) {
        PK6_PICK_SG(4u, a1, x) PK6_PICK_SG(5u, a1, y) PK6_PICK_SG(6u, a1, z) PK6_PICK_SG(7u, a1, w)
    }
    if (FC_N_TOK > 8u) {
        PK6_PICK_SG(8u, a2, x)  PK6_PICK_SG(9u, a2, y)  PK6_PICK_SG(10u, a2, z) PK6_PICK_SG(11u, a2, w)
        PK6_PICK_SG(12u, a3, x) PK6_PICK_SG(13u, a3, y) PK6_PICK_SG(14u, a3, z) PK6_PICK_SG(15u, a3, w)
    }
    #undef PK6_PICK_SG
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t_base = 0u; t_base < FC_N_TOK; t_base += 8u) {
        uint t = t_base + sgid;
        if (t < FC_N_TOK) {
            float lv = (lane < 8u) ? sg_v[t * 8u + lane] : -INFINITY;
            uint  li = (lane < 8u) ? sg_i[t * 8u + lane] : 0xFFFFFFFFu;
            float mv = simd_max(lv);
            uint  mi = simd_min((lv == mv) ? li : 0xFFFFFFFFu);
            if (lane == 0u) {
                partial_vals[t * n_groups + tgid] = mv;
                partial_idxs[t * n_groups + tgid] = mi;
            }
        }
    }
}

// Coalesced BN=32, BK=128 (half Q6_K block), 128-thread simdgroup_half8x8 -> float8x8 LM-Head argmax stage 1 (n_tok = 4..=16).
// Grid: (ceil(vocab_size / 32), 1, 1), Threads/TG: (128, 1, 1).
kernel void lm_head_argmax_packed_q6_k_stage1_mma(
    device const uint* ql_u32       [[buffer(0)]],
    device const uint* qh_u32       [[buffer(1)]],
    device const uint4* scales_u4   [[buffer(2)]],
    device const half4* d_h4        [[buffer(3)]],
    device const float* h_final     [[buffer(4)]],
    device float* partial_vals      [[buffer(5)]],
    device uint* partial_idxs       [[buffer(6)]],
    constant LmHeadParams& p        [[buffer(7)]],
    threadgroup half* sMem          [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n_groups = (p.vocab_size + LM_PACKED_ROWS_PER_TG - 1u) / LM_PACKED_ROWS_PER_TG;
    if (tgid >= n_groups || p.n_tok == 0u) return;

    uint rBase = tgid * 32u;
    const uint BM = (FC_N_TOK <= 8u) ? 8u : 16u;
    uint n_blocks = p.hidden_size >> 8;
    uint n_halves = n_blocks << 1;

    threadgroup half* sX = sMem;
    threadgroup half* sW = sMem + BM * 136u;
    threadgroup float* outTile = (threadgroup float*)sMem;

    simdgroup_float8x8 C0 = simdgroup_float8x8(0);
    simdgroup_float8x8 C1 = simdgroup_float8x8(0);
    uint col_base = sgid * 8u;

    uint l_sub = tid & 7u;
    uint is = l_sub >> 2;
    uint r_g = tid >> 3;

    for (uint k_half = 0u; k_half < n_halves; ++k_half) {
        uint k_col = k_half << 7;
        for (uint idx4 = tid; idx4 < (BM << 5); idx4 += 128u) {
            uint tm  = idx4 >> 5;
            uint tk4 = (idx4 & 31u) << 2;
            half4 hx = (tm < p.n_tok)
                ? half4(*(device const float4*)(h_final + tm * p.hidden_size + k_col + tk4))
                : half4(0.0h);
            *(threadgroup half4*)(sX + tm * 136u + tk4) = hx;
        }

        uint k_blk = k_half >> 1;
        uint h_bit = k_half & 1u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint r_loc = (pass << 4) + r_g;
            uint r = rBase + r_loc;
            threadgroup half* wdst = sW + r_loc * 136u + (l_sub << 2);
            if (r < p.vocab_size) {
                uint tile_r = r >> 2;
                uint row_sub = r & 3u;
                uint tb = tile_r * n_blocks + k_blk;
                float d = float(d_h4[tb][row_sub]);
                uint4 sc4 = scales_u4[tb * 4u + row_sub];
                uint sc_lo = (h_bit == 0u) ? sc4.x : sc4.z;
                uint sc_hi = (h_bit == 0u) ? sc4.y : sc4.w;
                uint ql_base = (tb * 4u + row_sub) * 32u + h_bit * 16u;
                uint qh_base = (tb * 4u + row_sub) * 16u + h_bit * 8u;
                half4 hq0, hq1, hq2, hq3;
                float4 sv;
                dequant_packed_q6_k_half4_int_lane(
                    ql_u32, qh_u32, ql_base, qh_base, l_sub, sc_lo, sc_hi, is, d, hq0, hq1, hq2, hq3, sv);
                *(threadgroup half4*)(wdst + 0u)  = half4(float4(hq0) * sv.x);
                *(threadgroup half4*)(wdst + 32u) = half4(float4(hq1) * sv.y);
                *(threadgroup half4*)(wdst + 64u) = half4(float4(hq2) * sv.z);
                *(threadgroup half4*)(wdst + 96u) = half4(float4(hq3) * sv.w);
            } else {
                *(threadgroup half4*)(wdst + 0u)  = half4(0.0h);
                *(threadgroup half4*)(wdst + 32u) = half4(0.0h);
                *(threadgroup half4*)(wdst + 64u) = half4(0.0h);
                *(threadgroup half4*)(wdst + 96u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 16u; ++ks) {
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

    for (uint t_base = 0u; t_base < FC_N_TOK; t_base += 4u) {
        uint t = t_base + sgid;
        if (t < p.n_tok) {
            uint r = rBase + lane;
            bool valid = (r < p.vocab_size);
            float v = valid ? outTile[t * 32u + lane] : -INFINITY;
            uint  i = valid ? r : 0xFFFFFFFFu;
            float mv = simd_max(v);
            uint  mi = simd_min((v == mv) ? i : 0xFFFFFFFFu);
            if (lane == 0u) {
                partial_vals[t * n_groups + tgid] = mv;
                partial_idxs[t * n_groups + tgid] = mi;
            }
        }
    }
}
