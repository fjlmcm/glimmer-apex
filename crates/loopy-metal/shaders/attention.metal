// Flash-Decoding (split-K + GQA head sharing) and FlashAttention Prefill for Gemma 4.
// Expects common.metal prepended at compile time.
// Supports scale = 1.0 (Gemma 4), SWA ring buffer, Full attention, FP16 KV -> FP32 accum.

struct AttnParams {
    uint n_tok;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint kv_capacity;
    uint window_size;
    uint n_splits;
    float scale;
    uint kv_valid_len; // 0 => causal q_pos + 1; >0 => min(q_pos + 1, kv_valid_len) (for shared-KV assistant)
    uint _pad1;
    uint _pad2;
};

struct BatchedAttnParams {
    uint batch_size;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_capacity;
    uint window_size;
    uint n_splits;
    float scale;
};

// Maximum supported head_dim = 512 (4 float4 vectors = 16 elements per lane across 32 threads).
constant uint ATTN_BK = 4u;

inline float4 attn_load_q4(device const float* qp, uint lane, uint base_k, uint head_dim, float scale) {
    uint d0 = lane + ((base_k + 0u) << 5);
    uint d1 = lane + ((base_k + 1u) << 5);
    uint d2 = lane + ((base_k + 2u) << 5);
    uint d3 = lane + ((base_k + 3u) << 5);
    return float4(
        (d0 < head_dim) ? (qp[d0] * scale) : 0.0f,
        (d1 < head_dim) ? (qp[d1] * scale) : 0.0f,
        (d2 < head_dim) ? (qp[d2] * scale) : 0.0f,
        (d3 < head_dim) ? (qp[d3] * scale) : 0.0f);
}

inline float4 attn_load_sk4_checked(threadgroup const half* sk, uint lane, uint base_k, uint head_dim) {
    uint d0 = lane + ((base_k + 0u) << 5);
    uint d1 = lane + ((base_k + 1u) << 5);
    uint d2 = lane + ((base_k + 2u) << 5);
    uint d3 = lane + ((base_k + 3u) << 5);
    return float4(
        (d0 < head_dim) ? float(sk[d0]) : 0.0f,
        (d1 < head_dim) ? float(sk[d1]) : 0.0f,
        (d2 < head_dim) ? float(sk[d2]) : 0.0f,
        (d3 < head_dim) ? float(sk[d3]) : 0.0f);
}

inline float4 attn_load_sk4_fast(threadgroup const half* sk, uint lane, uint base_k) {
    return float4(
        float(sk[lane + ((base_k + 0u) << 5)]),
        float(sk[lane + ((base_k + 1u) << 5)]),
        float(sk[lane + ((base_k + 2u) << 5)]),
        float(sk[lane + ((base_k + 3u) << 5)]));
}

inline void attn_store_o4(device float* outp, uint lane, uint base_k, uint head_dim, float4 v, float inv_l) {
    uint d0 = lane + ((base_k + 0u) << 5);
    uint d1 = lane + ((base_k + 1u) << 5);
    uint d2 = lane + ((base_k + 2u) << 5);
    uint d3 = lane + ((base_k + 3u) << 5);
    if (d0 < head_dim) outp[d0] = v.x * inv_l;
    if (d1 < head_dim) outp[d1] = v.y * inv_l;
    if (d2 < head_dim) outp[d2] = v.z * inv_l;
    if (d3 < head_dim) outp[d3] = v.w * inv_l;
}

// GQA-grouped Flash-Decoding kernel (also supports verify n_tok = 1..8).
// Grid: (n_kv_heads, n_tok, n_splits)
// Threads/TG: (gqa_ratio * 32, 1, 1) where gqa_ratio = n_q_heads / n_kv_heads (<= 8 for Gemma 4: 2 or 8).
// Uses explicit float4 registers (q0..q3, o0..o3) so nothing spills to thread-local DRAM.
kernel void attn_decode_split(
    device const float* q        [[buffer(0)]],  // [n_tok, n_q_heads, head_dim]
    device const half* k_cache   [[buffer(1)]],  // [kv_capacity, n_kv_heads, head_dim]
    device const half* v_cache   [[buffer(2)]],  // [kv_capacity, n_kv_heads, head_dim]
    device float* out_final      [[buffer(3)]],  // [n_tok, n_q_heads, head_dim] (used when n_splits == 1)
    device float* partial_o      [[buffer(4)]],  // [n_tok, n_q_heads, n_splits, head_dim]
    device float* partial_ml     [[buffer(5)]],  // [n_tok, n_q_heads, n_splits, 2] -> (m, l)
    constant AttnParams& p       [[buffer(6)]],
    device const uint* step_pos_buf [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint kv_head = tgid.x;
    uint t       = tgid.y;
    uint split   = tgid.z;
    if (kv_head >= p.n_kv_heads || t >= p.n_tok || split >= p.n_splits) return;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint n_threads = gqa_ratio * 32u;
    if (sgid >= gqa_ratio) return;

    uint q_head = kv_head * gqa_ratio + sgid;
    uint q_pos  = (FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos) + t;
    uint k_end  = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
    uint k_start = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint total_k = (k_end > k_start) ? (k_end - k_start) : 0u;

    device const float* qp = q + (t * p.n_q_heads + q_head) * p.head_dim;
    float4 q0 = attn_load_q4(qp, lane, 0u, p.head_dim, p.scale);
    float4 q1 = (p.head_dim > 128u) ? attn_load_q4(qp, lane, 4u, p.head_dim, p.scale) : float4(0.0f);
    float4 q2 = (p.head_dim > 256u) ? attn_load_q4(qp, lane, 8u, p.head_dim, p.scale) : float4(0.0f);
    float4 q3 = (p.head_dim > 384u) ? attn_load_q4(qp, lane, 12u, p.head_dim, p.scale) : float4(0.0f);

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = k_start + split * split_chunk;
    uint s_end   = min(k_end, s_begin + split_chunk);

    threadgroup half sKV[2u * ATTN_BK * 512u];
    threadgroup half* sK = sKV;
    threadgroup half* sV = sKV + ATTN_BK * p.head_dim;
    float m = -INFINITY;
    float l = 0.0f;
    uint kv_stride = p.n_kv_heads * p.head_dim;
    bool use_fast256 = (p.head_dim == 256u);
    bool use_fast512 = (p.head_dim == 512u);

    for (uint kb = s_begin; kb < s_end; kb += ATTN_BK) {
        uint count = min(ATTN_BK, s_end - kb);

        for (uint k_off = 0u; k_off < count; ++k_off) {
            uint pos = kb + k_off;
            uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
            uint kv_off = slot * kv_stride + kv_head * p.head_dim;
            device const half* kp = k_cache + kv_off;
            device const half* vp = v_cache + kv_off;
            threadgroup half* dstK = sK + k_off * p.head_dim;
            threadgroup half* dstV = sV + k_off * p.head_dim;
            for (uint d = tid * 4u; d < p.head_dim; d += n_threads * 4u) {
                *(threadgroup half4*)(dstK + d) = *(device const half4*)(kp + d);
                *(threadgroup half4*)(dstV + d) = *(device const half4*)(vp + d);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
        float m_blk = -INFINITY;

        #define DEC_SCORE(k_idx, s_var) \
            if (k_idx < count) { \
                threadgroup const half* sk = sK + k_idx * p.head_dim; \
                float dv; \
                if (use_fast256) { \
                    dv = metal::dot(q0, attn_load_sk4_fast(sk, lane, 0u)) \
                       + metal::dot(q1, attn_load_sk4_fast(sk, lane, 4u)); \
                } else if (use_fast512) { \
                    dv = metal::dot(q0, attn_load_sk4_fast(sk, lane, 0u)) \
                       + metal::dot(q1, attn_load_sk4_fast(sk, lane, 4u)) \
                       + metal::dot(q2, attn_load_sk4_fast(sk, lane, 8u)) \
                       + metal::dot(q3, attn_load_sk4_fast(sk, lane, 12u)); \
                } else { \
                    dv = metal::dot(q0, attn_load_sk4_checked(sk, lane, 0u, p.head_dim)); \
                    if (p.head_dim > 128u) dv += metal::dot(q1, attn_load_sk4_checked(sk, lane, 4u, p.head_dim)); \
                    if (p.head_dim > 256u) dv += metal::dot(q2, attn_load_sk4_checked(sk, lane, 8u, p.head_dim)); \
                    if (p.head_dim > 384u) dv += metal::dot(q3, attn_load_sk4_checked(sk, lane, 12u, p.head_dim)); \
                } \
                s_var = simd_sum(dv); \
                m_blk = max(m_blk, s_var); \
            }
        DEC_SCORE(0u, s0)
        DEC_SCORE(1u, s1)
        DEC_SCORE(2u, s2)
        DEC_SCORE(3u, s3)
        #undef DEC_SCORE

        float m_new = max(m, m_blk);
        float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        float w0 = (0u < count) ? exp(s0 - m_new) : 0.0f;
        float w1 = (1u < count) ? exp(s1 - m_new) : 0.0f;
        float w2 = (2u < count) ? exp(s2 - m_new) : 0.0f;
        float w3 = (3u < count) ? exp(s3 - m_new) : 0.0f;
        float l_new = l * alpha + w0 + w1 + w2 + w3;

        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        #define DEC_ACC_V(k_idx, w_var) \
            if (k_idx < count) { \
                threadgroup const half* sv = sV + k_idx * p.head_dim; \
                if (use_fast256) { \
                    o0 += w_var * attn_load_sk4_fast(sv, lane, 0u); \
                    o1 += w_var * attn_load_sk4_fast(sv, lane, 4u); \
                } else if (use_fast512) { \
                    o0 += w_var * attn_load_sk4_fast(sv, lane, 0u); \
                    o1 += w_var * attn_load_sk4_fast(sv, lane, 4u); \
                    o2 += w_var * attn_load_sk4_fast(sv, lane, 8u); \
                    o3 += w_var * attn_load_sk4_fast(sv, lane, 12u); \
                } else { \
                    o0 += w_var * attn_load_sk4_checked(sv, lane, 0u, p.head_dim); \
                    if (p.head_dim > 128u) o1 += w_var * attn_load_sk4_checked(sv, lane, 4u, p.head_dim); \
                    if (p.head_dim > 256u) o2 += w_var * attn_load_sk4_checked(sv, lane, 8u, p.head_dim); \
                    if (p.head_dim > 384u) o3 += w_var * attn_load_sk4_checked(sv, lane, 12u, p.head_dim); \
                } \
            }
        DEC_ACC_V(0u, w0)
        DEC_ACC_V(1u, w1)
        DEC_ACC_V(2u, w2)
        DEC_ACC_V(3u, w3)
        #undef DEC_ACC_V

        m = m_new;
        l = l_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.n_splits == 1u) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* outp = out_final + (t * p.n_q_heads + q_head) * p.head_dim;
        attn_store_o4(outp, lane, 0u, p.head_dim, o0, inv_l);
        if (p.head_dim > 128u) attn_store_o4(outp, lane, 4u, p.head_dim, o1, inv_l);
        if (p.head_dim > 256u) attn_store_o4(outp, lane, 8u, p.head_dim, o2, inv_l);
        if (p.head_dim > 384u) attn_store_o4(outp, lane, 12u, p.head_dim, o3, inv_l);
    } else {
        uint base_idx = (t * p.n_q_heads + q_head) * p.n_splits + split;
        device float* op = partial_o + base_idx * p.head_dim;
        attn_store_o4(op, lane, 0u, p.head_dim, o0, 1.0f);
        if (p.head_dim > 128u) attn_store_o4(op, lane, 4u, p.head_dim, o1, 1.0f);
        if (p.head_dim > 256u) attn_store_o4(op, lane, 8u, p.head_dim, o2, 1.0f);
        if (p.head_dim > 384u) attn_store_o4(op, lane, 12u, p.head_dim, o3, 1.0f);
        if (lane == 0u) {
            partial_ml[base_idx * 2u + 0u] = m;
            partial_ml[base_idx * 2u + 1u] = l;
        }
    }
}

// Coalesced contiguous 4-float load/store for head_dim <= 256 (lane owns [lane*dpl .. +dpl)).
inline float4 attn_load_q4_contig(device const float* qp, uint offset, uint max_c, uint head_dim, float scale) {
    if (max_c == 4u && offset + 4u <= head_dim) {
        return (*(device const float4*)(qp + offset)) * scale;
    }
    return float4(
        (0u < max_c && offset + 0u < head_dim) ? (qp[offset + 0u] * scale) : 0.0f,
        (1u < max_c && offset + 1u < head_dim) ? (qp[offset + 1u] * scale) : 0.0f,
        (2u < max_c && offset + 2u < head_dim) ? (qp[offset + 2u] * scale) : 0.0f,
        (3u < max_c && offset + 3u < head_dim) ? (qp[offset + 3u] * scale) : 0.0f);
}

inline float4 attn_load_h4_contig(device const half* p, uint offset, uint head_dim) {
    if (offset + 4u <= head_dim) {
        return float4(*(device const half4*)(p + offset));
    }
    return float4(
        (offset + 0u < head_dim) ? float(p[offset + 0u]) : 0.0f,
        (offset + 1u < head_dim) ? float(p[offset + 1u]) : 0.0f,
        (offset + 2u < head_dim) ? float(p[offset + 2u]) : 0.0f,
        (offset + 3u < head_dim) ? float(p[offset + 3u]) : 0.0f);
}

inline void attn_store_tg_o4_contig(threadgroup float* dst, uint offset, uint max_c, uint head_dim, float4 v) {
    if (0u < max_c && offset + 0u < head_dim) dst[offset + 0u] = v.x;
    if (1u < max_c && offset + 1u < head_dim) dst[offset + 1u] = v.y;
    if (2u < max_c && offset + 2u < head_dim) dst[offset + 2u] = v.z;
    if (3u < max_c && offset + 3u < head_dim) dst[offset + 3u] = v.w;
}

inline float4 attn_load_tg_f4_contig(threadgroup const float* src, uint offset, uint max_c, uint head_dim) {
    if (max_c == 4u && offset + 4u <= head_dim) {
        return *(threadgroup const float4*)(src + offset);
    }
    return float4(
        (0u < max_c && offset + 0u < head_dim) ? src[offset + 0u] : 0.0f,
        (1u < max_c && offset + 1u < head_dim) ? src[offset + 1u] : 0.0f,
        (2u < max_c && offset + 2u < head_dim) ? src[offset + 2u] : 0.0f,
        (3u < max_c && offset + 3u < head_dim) ? src[offset + 3u] : 0.0f);
}

// Fast 8-simdgroup K-strided Flash-Decoding for gqa_ratio == 2, head_dim <= 256 (Gemma 4 SWA).
// Grid: (n_kv_heads, n_tok, n_splits), Threads/TG: (256, 1, 1) -> 8 simdgroups stride K by 8!
// Uses coalesced half4 reads, ZERO barriers in the K/V loop, and only 3 barriers total for final SG merge.
kernel void attn_decode_split_gqa2(
    device const float* q        [[buffer(0)]],
    device const half* k_cache   [[buffer(1)]],
    device const half* v_cache   [[buffer(2)]],
    device float* out_final      [[buffer(3)]],
    device float* partial_o      [[buffer(4)]],
    device float* partial_ml     [[buffer(5)]],
    constant AttnParams& p       [[buffer(6)]],
    device const uint* step_pos_buf [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint kv_head = tgid.x;
    uint t       = tgid.y;
    uint split   = tgid.z;
    if (kv_head >= p.n_kv_heads || t >= p.n_tok || split >= p.n_splits) return;

    uint q_head0 = kv_head * 2u;
    uint q_head1 = q_head0 + 1u;
    uint q_pos   = (FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos) + t;
    uint k_end   = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
    uint k_start = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint total_k = (k_end > k_start) ? (k_end - k_start) : 0u;

    uint d_per_lane = p.head_dim >> 5;
    uint base_d = lane * d_per_lane;
    bool has_hi = (d_per_lane > 4u);
    uint max_c0 = min(4u, d_per_lane);
    uint max_c1 = has_hi ? min(4u, d_per_lane - 4u) : 0u;

    device const float* qp0 = q + (t * p.n_q_heads + q_head0) * p.head_dim;
    device const float* qp1 = q + (t * p.n_q_heads + q_head1) * p.head_dim;
    float4 q0a = attn_load_q4_contig(qp0, base_d, max_c0, p.head_dim, p.scale);
    float4 q0b = has_hi ? attn_load_q4_contig(qp0, base_d + 4u, max_c1, p.head_dim, p.scale) : float4(0.0f);
    float4 q1a = attn_load_q4_contig(qp1, base_d, max_c0, p.head_dim, p.scale);
    float4 q1b = has_hi ? attn_load_q4_contig(qp1, base_d + 4u, max_c1, p.head_dim, p.scale) : float4(0.0f);

    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = k_start + split * split_chunk;
    uint s_end   = min(k_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * p.head_dim;

    for (uint pos = s_begin + sgid; pos < s_end; pos += 8u) {
        uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
        uint kv_off = slot * kv_stride + kv_head * p.head_dim;
        device const half* kp = k_cache + kv_off;
        float4 ka   = attn_load_h4_contig(kp, base_d, p.head_dim);
        float4 kb_v = has_hi ? attn_load_h4_contig(kp, base_d + 4u, p.head_dim) : float4(0.0f);

        float s0 = simd_sum(metal::dot(q0a, ka) + (has_hi ? metal::dot(q0b, kb_v) : 0.0f));
        float s1 = simd_sum(metal::dot(q1a, ka) + (has_hi ? metal::dot(q1b, kb_v) : 0.0f));

        device const half* vp = v_cache + kv_off;
        float4 va = attn_load_h4_contig(vp, base_d, p.head_dim);
        float4 vb = has_hi ? attn_load_h4_contig(vp, base_d + 4u, p.head_dim) : float4(0.0f);

        float m0_new = max(m0, s0);
        float a0 = (l0 > 0.0f) ? exp(m0 - m0_new) : 0.0f;
        float w0 = exp(s0 - m0_new);
        o0a = o0a * a0 + w0 * va;
        if (has_hi) o0b = o0b * a0 + w0 * vb;
        l0 = l0 * a0 + w0;
        m0 = m0_new;

        float m1_new = max(m1, s1);
        float a1 = (l1 > 0.0f) ? exp(m1 - m1_new) : 0.0f;
        float w1 = exp(s1 - m1_new);
        o1a = o1a * a1 + w1 * va;
        if (has_hi) o1b = o1b * a1 + w1 * vb;
        l1 = l1 * a1 + w1;
        m1 = m1_new;
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8u * 256u];

    // Reduce Q head 0 across the 8 simdgroups
    if (lane == 0u) { s_m[sgid] = m0; s_l[sgid] = l0; }
    attn_store_tg_o4_contig(s_o + sgid * p.head_dim, base_d, max_c0, p.head_dim, o0a);
    if (has_hi) attn_store_tg_o4_contig(s_o + sgid * p.head_dim, base_d + 4u, max_c1, p.head_dim, o0b);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0_max = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) { if (s_l[s] > 0.0f) m0_max = max(m0_max, s_m[s]); }
    float l0_sum = 0.0f;
    for (uint s = 0u; s < 8u; ++s) { if (s_l[s] > 0.0f) l0_sum += s_l[s] * exp(s_m[s] - m0_max); }
    if (tid < p.head_dim) {
        float acc = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) acc += s_o[s * p.head_dim + tid] * exp(s_m[s] - m0_max);
        }
        if (p.n_splits == 1u) {
            float inv0 = (l0_sum > 0.0f) ? (1.0f / l0_sum) : 0.0f;
            out_final[(t * p.n_q_heads + q_head0) * p.head_dim + tid] = acc * inv0;
        } else {
            uint base0 = (t * p.n_q_heads + q_head0) * p.n_splits + split;
            partial_o[base0 * p.head_dim + tid] = acc;
            if (tid == 0u) {
                partial_ml[base0 * 2u + 0u] = m0_max;
                partial_ml[base0 * 2u + 1u] = l0_sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduce Q head 1 across the 8 simdgroups (reuses s_o)
    if (lane == 0u) { s_m[sgid] = m1; s_l[sgid] = l1; }
    attn_store_tg_o4_contig(s_o + sgid * p.head_dim, base_d, max_c0, p.head_dim, o1a);
    if (has_hi) attn_store_tg_o4_contig(s_o + sgid * p.head_dim, base_d + 4u, max_c1, p.head_dim, o1b);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m1_max = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) { if (s_l[s] > 0.0f) m1_max = max(m1_max, s_m[s]); }
    float l1_sum = 0.0f;
    for (uint s = 0u; s < 8u; ++s) { if (s_l[s] > 0.0f) l1_sum += s_l[s] * exp(s_m[s] - m1_max); }
    if (tid < p.head_dim) {
        float acc = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) acc += s_o[s * p.head_dim + tid] * exp(s_m[s] - m1_max);
        }
        if (p.n_splits == 1u) {
            float inv1 = (l1_sum > 0.0f) ? (1.0f / l1_sum) : 0.0f;
            out_final[(t * p.n_q_heads + q_head1) * p.head_dim + tid] = acc * inv1;
        } else {
            uint base1 = (t * p.n_q_heads + q_head1) * p.n_splits + split;
            partial_o[base1 * p.head_dim + tid] = acc;
            if (tid == 0u) {
                partial_ml[base1 * 2u + 0u] = m1_max;
                partial_ml[base1 * 2u + 1u] = l1_sum;
            }
        }
    }
}

inline void attn_tg_reduce_head_raw(
    threadgroup float* s_o,
    threadgroup const float* s_m,
    threadgroup const float* s_l,
    uint hd,
    uint n_q_heads,
    uint n_splits,
    uint q_head,
    uint t,
    uint split,
    device float* out_final,
    device float* partial_o,
    device float* partial_ml,
    uint tid)
{
    float m_max = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
        if (s_l[s] > 0.0f) m_max = max(m_max, s_m[s]);
    }
    float sw[8];
    float l_sum = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        float w_s = (s_l[s] > 0.0f) ? exp(s_m[s] - m_max) : 0.0f;
        sw[s] = w_s;
        l_sum += s_l[s] * w_s;
    }

    if (n_splits == 1u) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device float* outp = out_final + (t * n_q_heads + q_head) * hd;
        for (uint d = tid; d < hd; d += 256u) {
            float acc = 0.0f;
            for (uint s = 0u; s < 8u; ++s) acc += s_o[s * hd + d] * sw[s];
            outp[d] = acc * inv_l;
        }
    } else {
        uint base_idx = (t * n_q_heads + q_head) * n_splits + split;
        device float* op = partial_o + base_idx * hd;
        for (uint d = tid; d < hd; d += 256u) {
            float acc = 0.0f;
            for (uint s = 0u; s < 8u; ++s) acc += s_o[s * hd + d] * sw[s];
            op[d] = acc;
        }
        if (tid == 0u) {
            partial_ml[base_idx * 2u + 0u] = m_max;
            partial_ml[base_idx * 2u + 1u] = l_sum;
        }
    }
}

inline void attn_tg_reduce_head(
    threadgroup float* s_o,
    threadgroup const float* s_m,
    threadgroup const float* s_l,
    uint hd,
    uint q_head,
    uint t,
    uint split,
    constant AttnParams& p,
    device float* out_final,
    device float* partial_o,
    device float* partial_ml,
    uint tid)
{
    attn_tg_reduce_head_raw(
        s_o, s_m, s_l, hd, p.n_q_heads, p.n_splits, q_head, t, split,
        out_final, partial_o, partial_ml, tid);
}

// Multi-token (2 tokens x 2 Q-heads) Flash-Decoding for head_dim <= 256 and gqa_ratio == 2 (SWA 16:8 hd=256).
// Halves SWA KV cache DRAM reads across n_tok = 2..8 while staying in registers during K/V loop.
// Grid: (n_kv_heads, ceil(n_tok / 2), n_splits), Threads/TG: (256, 1, 1).
kernel void attn_decode_split_2t_gqa2(
    device const float* q        [[buffer(0)]],
    device const half* k_cache   [[buffer(1)]],
    device const half* v_cache   [[buffer(2)]],
    device float* out_final      [[buffer(3)]],
    device float* partial_o      [[buffer(4)]],
    device float* partial_ml     [[buffer(5)]],
    constant AttnParams& p       [[buffer(6)]],
    device const uint* step_pos_buf [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint kv_head = tgid.x;
    uint t0      = tgid.y * 2u;
    uint t1      = t0 + 1u;
    uint split   = tgid.z;
    if (kv_head >= p.n_kv_heads || t0 >= p.n_tok || split >= p.n_splits) return;

    bool has_t1  = (t1 < p.n_tok);
    uint q_head0 = kv_head * 2u;
    uint q_head1 = q_head0 + 1u;
    uint base_pos = FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos;
    uint q_pos0  = base_pos + t0;
    uint k_end0   = (p.kv_valid_len > 0u) ? min(q_pos0 + 1u, p.kv_valid_len) : (q_pos0 + 1u);
    uint k_start0 = (FC_IS_SWA && q_pos0 >= p.window_size) ? (q_pos0 - p.window_size + 1u) : 0u;
    uint q_pos1  = has_t1 ? (base_pos + t1) : q_pos0;
    uint k_end1   = (p.kv_valid_len > 0u) ? min(q_pos1 + 1u, p.kv_valid_len) : (q_pos1 + 1u);
    uint k_start1 = (FC_IS_SWA && q_pos1 >= p.window_size) ? (q_pos1 - p.window_size + 1u) : 0u;
    uint u_start  = has_t1 ? min(k_start0, k_start1) : k_start0;
    uint u_end    = has_t1 ? max(k_end0, k_end1) : k_end0;
    uint total_k  = (u_end > u_start) ? (u_end - u_start) : 0u;

    uint hd = p.head_dim;
    uint d_per_lane = hd >> 5;
    uint base_d = lane * d_per_lane;
    bool has_hi = (d_per_lane > 4u);
    uint mc0 = min(4u, d_per_lane);
    uint mc1 = has_hi ? min(4u, d_per_lane - 4u) : 0u;

    device const float* qp0 = q + (t0 * p.n_q_heads + q_head0) * hd;
    device const float* qp1 = q + (t0 * p.n_q_heads + q_head1) * hd;
    float4 q0a = attn_load_q4_contig(qp0, base_d, mc0, hd, p.scale);
    float4 q0b = has_hi ? attn_load_q4_contig(qp0, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);
    float4 q1a = attn_load_q4_contig(qp1, base_d, mc0, hd, p.scale);
    float4 q1b = has_hi ? attn_load_q4_contig(qp1, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);

    float4 q2a = float4(0.0f), q2b = float4(0.0f), q3a = float4(0.0f), q3b = float4(0.0f);
    if (has_t1) {
        device const float* qp2 = q + (t1 * p.n_q_heads + q_head0) * hd;
        device const float* qp3 = q + (t1 * p.n_q_heads + q_head1) * hd;
        q2a = attn_load_q4_contig(qp2, base_d, mc0, hd, p.scale);
        if (has_hi) q2b = attn_load_q4_contig(qp2, base_d + 4u, mc1, hd, p.scale);
        q3a = attn_load_q4_contig(qp3, base_d, mc0, hd, p.scale);
        if (has_hi) q3b = attn_load_q4_contig(qp3, base_d + 4u, mc1, hd, p.scale);
    }

    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f);
    float4 o2a = float4(0.0f), o2b = float4(0.0f);
    float4 o3a = float4(0.0f), o3b = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = u_start + split * split_chunk;
    uint s_end   = min(u_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * hd;

    for (uint pos = s_begin + sgid; pos < s_end; pos += 8u) {
        uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
        uint kv_off = slot * kv_stride + kv_head * hd;
        device const half* kp = k_cache + kv_off;
        float4 ka = attn_load_h4_contig(kp, base_d, hd);
        float4 kb_v = has_hi ? attn_load_h4_contig(kp, base_d + 4u, hd) : float4(0.0f);

        float s0 = simd_sum(metal::dot(q0a, ka) + (has_hi ? metal::dot(q0b, kb_v) : 0.0f));
        float s1 = simd_sum(metal::dot(q1a, ka) + (has_hi ? metal::dot(q1b, kb_v) : 0.0f));
        float s2 = 0.0f, s3 = 0.0f;
        if (has_t1) {
            s2 = simd_sum(metal::dot(q2a, ka) + (has_hi ? metal::dot(q2b, kb_v) : 0.0f));
            s3 = simd_sum(metal::dot(q3a, ka) + (has_hi ? metal::dot(q3b, kb_v) : 0.0f));
        }

        device const half* vp = v_cache + kv_off;
        float4 va = attn_load_h4_contig(vp, base_d, hd);
        float4 vb = has_hi ? attn_load_h4_contig(vp, base_d + 4u, hd) : float4(0.0f);

        if (pos >= k_start0 && pos < k_end0) {
            float m0_new = max(m0, s0);
            float a0 = (l0 > 0.0f) ? exp(m0 - m0_new) : 0.0f;
            float w0 = exp(s0 - m0_new);
            o0a = o0a * a0 + w0 * va;
            if (has_hi) o0b = o0b * a0 + w0 * vb;
            l0 = l0 * a0 + w0;
            m0 = m0_new;

            float m1_new = max(m1, s1);
            float a1 = (l1 > 0.0f) ? exp(m1 - m1_new) : 0.0f;
            float w1 = exp(s1 - m1_new);
            o1a = o1a * a1 + w1 * va;
            if (has_hi) o1b = o1b * a1 + w1 * vb;
            l1 = l1 * a1 + w1;
            m1 = m1_new;
        }
        if (has_t1 && pos >= k_start1 && pos < k_end1) {
            float m2_new = max(m2, s2);
            float a2 = (l2 > 0.0f) ? exp(m2 - m2_new) : 0.0f;
            float w2 = exp(s2 - m2_new);
            o2a = o2a * a2 + w2 * va;
            if (has_hi) o2b = o2b * a2 + w2 * vb;
            l2 = l2 * a2 + w2;
            m2 = m2_new;

            float m3_new = max(m3, s3);
            float a3 = (l3 > 0.0f) ? exp(m3 - m3_new) : 0.0f;
            float w3 = exp(s3 - m3_new);
            o3a = o3a * a3 + w3 * va;
            if (has_hi) o3b = o3b * a3 + w3 * vb;
            l3 = l3 * a3 + w3;
            m3 = m3_new;
        }
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8u * 256u];

    #define GQA2_2T_REDUCE(m_v, l_v, oa_v, ob_v, qh_v, tok_v) \
        if (lane == 0u) { s_m[sgid] = (m_v); s_l[sgid] = (l_v); } \
        attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, (oa_v)); \
        if (has_hi) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, (ob_v)); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        attn_tg_reduce_head(s_o, s_m, s_l, hd, (qh_v), (tok_v), split, p, out_final, partial_o, partial_ml, tid);

    GQA2_2T_REDUCE(m0, l0, o0a, o0b, q_head0, t0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    GQA2_2T_REDUCE(m1, l1, o1a, o1b, q_head1, t0);
    if (has_t1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GQA2_2T_REDUCE(m2, l2, o2a, o2b, q_head0, t1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GQA2_2T_REDUCE(m3, l3, o3a, o3b, q_head1, t1);
    }
    #undef GQA2_2T_REDUCE
}

// Fast 8-simdgroup K-strided Flash-Decoding for head_dim <= 512 (32 | head_dim), e.g. Full Attention (gqa=8, hd=512).
// Grid: (n_q_heads, n_tok, n_splits), Threads/TG: (256, 1, 1) -> 8 simdgroups stride K by 8!
// Uses coalesced half4 reads, ZERO barriers in the K/V loop, and only 1 final barrier.
kernel void attn_decode_split_1q(
    device const float* q        [[buffer(0)]],
    device const half* k_cache   [[buffer(1)]],
    device const half* v_cache   [[buffer(2)]],
    device float* out_final      [[buffer(3)]],
    device float* partial_o      [[buffer(4)]],
    device float* partial_ml     [[buffer(5)]],
    constant AttnParams& p       [[buffer(6)]],
    device const uint* step_pos_buf [[buffer(7)]],
    threadgroup float* s_o       [[threadgroup(0)]], // 8 * head_dim floats (16 KB for hd=512)
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint q_head = tgid.x;
    uint t      = tgid.y;
    uint split  = tgid.z;
    if (q_head >= p.n_q_heads || t >= p.n_tok || split >= p.n_splits) return;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint kv_head   = q_head / gqa_ratio;
    uint q_pos     = (FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos) + t;
    uint k_end     = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
    uint k_start   = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint total_k   = (k_end > k_start) ? (k_end - k_start) : 0u;

    uint hd = p.head_dim;
    uint d_per_lane = hd >> 5;
    uint base_d = lane * d_per_lane;
    bool has1 = (d_per_lane > 4u);
    bool has2 = (d_per_lane > 8u);
    bool has3 = (d_per_lane > 12u);
    uint mc0 = min(4u, d_per_lane);
    uint mc1 = has1 ? min(4u, d_per_lane - 4u) : 0u;
    uint mc2 = has2 ? min(4u, d_per_lane - 8u) : 0u;
    uint mc3 = has3 ? min(4u, d_per_lane - 12u) : 0u;

    device const float* qp = q + (t * p.n_q_heads + q_head) * hd;
    float4 q0 = attn_load_q4_contig(qp, base_d, mc0, hd, p.scale);
    float4 q1 = has1 ? attn_load_q4_contig(qp, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);
    float4 q2 = has2 ? attn_load_q4_contig(qp, base_d + 8u, mc2, hd, p.scale) : float4(0.0f);
    float4 q3 = has3 ? attn_load_q4_contig(qp, base_d + 12u, mc3, hd, p.scale) : float4(0.0f);

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = k_start + split * split_chunk;
    uint s_end   = min(k_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * hd;

    for (uint pos = s_begin + sgid; pos < s_end; pos += 8u) {
        uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
        uint kv_off = slot * kv_stride + kv_head * hd;
        device const half* kp = k_cache + kv_off;
        float dv = metal::dot(q0, attn_load_h4_contig(kp, base_d, hd));
        if (has1) dv += metal::dot(q1, attn_load_h4_contig(kp, base_d + 4u, hd));
        if (has2) dv += metal::dot(q2, attn_load_h4_contig(kp, base_d + 8u, hd));
        if (has3) dv += metal::dot(q3, attn_load_h4_contig(kp, base_d + 12u, hd));
        float sc = simd_sum(dv);

        device const half* vp = v_cache + kv_off;
        float4 v0 = attn_load_h4_contig(vp, base_d, hd);
        float4 v1 = has1 ? attn_load_h4_contig(vp, base_d + 4u, hd) : float4(0.0f);
        float4 v2 = has2 ? attn_load_h4_contig(vp, base_d + 8u, hd) : float4(0.0f);
        float4 v3 = has3 ? attn_load_h4_contig(vp, base_d + 12u, hd) : float4(0.0f);

        float m_new = max(m, sc);
        float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        float w = exp(sc - m_new);
        o0 = o0 * alpha + w * v0;
        if (has1) o1 = o1 * alpha + w * v1;
        if (has2) o2 = o2 * alpha + w * v2;
        if (has3) o3 = o3 * alpha + w * v3;
        l = l * alpha + w;
        m = m_new;
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];
    if (lane == 0u) { s_m[sgid] = m; s_l[sgid] = l; }
    attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, o0);
    if (has1) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, o1);
    if (has2) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 8u, mc2, hd, o2);
    if (has3) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 12u, mc3, hd, o3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    attn_tg_reduce_head(s_o, s_m, s_l, hd, q_head, t, split, p, out_final, partial_o, partial_ml, tid);
}

// Fast 8-simdgroup GQA-pair Flash-Decoding for head_dim <= 512 and even gqa_ratio (e.g. Gemma 4 Full 16:2 hd=512).
// Reads K/V ONCE per 2 Q-heads (halves Full Attention KV cache DRAM traffic vs attn_decode_split_1q!).
// Grid: (n_q_heads / 2, n_tok, n_splits), Threads/TG: (256, 1, 1).
kernel void attn_decode_split_gqa2_512(
    device const float* q        [[buffer(0)]],
    device const half* k_cache   [[buffer(1)]],
    device const half* v_cache   [[buffer(2)]],
    device float* out_final      [[buffer(3)]],
    device float* partial_o      [[buffer(4)]],
    device float* partial_ml     [[buffer(5)]],
    constant AttnParams& p       [[buffer(6)]],
    device const uint* step_pos_buf [[buffer(7)]],
    threadgroup float* s_o       [[threadgroup(0)]], // 8 * head_dim floats (16 KB for hd=512)
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint q_head0 = tgid.x * 2u;
    uint q_head1 = q_head0 + 1u;
    uint t       = tgid.y;
    uint split   = tgid.z;
    if (q_head1 >= p.n_q_heads || t >= p.n_tok || split >= p.n_splits) return;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint kv_head   = q_head0 / gqa_ratio;
    uint q_pos     = (FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos) + t;
    uint k_end     = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
    uint k_start   = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint total_k   = (k_end > k_start) ? (k_end - k_start) : 0u;

    uint hd = p.head_dim;
    uint d_per_lane = hd >> 5;
    uint base_d = lane * d_per_lane;
    bool has1 = (d_per_lane > 4u);
    bool has2 = (d_per_lane > 8u);
    bool has3 = (d_per_lane > 12u);
    uint mc0 = min(4u, d_per_lane);
    uint mc1 = has1 ? min(4u, d_per_lane - 4u) : 0u;
    uint mc2 = has2 ? min(4u, d_per_lane - 8u) : 0u;
    uint mc3 = has3 ? min(4u, d_per_lane - 12u) : 0u;

    device const float* qp0 = q + (t * p.n_q_heads + q_head0) * hd;
    device const float* qp1 = q + (t * p.n_q_heads + q_head1) * hd;
    float4 q0a = attn_load_q4_contig(qp0, base_d, mc0, hd, p.scale);
    float4 q0b = has1 ? attn_load_q4_contig(qp0, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);
    float4 q0c = has2 ? attn_load_q4_contig(qp0, base_d + 8u, mc2, hd, p.scale) : float4(0.0f);
    float4 q0d = has3 ? attn_load_q4_contig(qp0, base_d + 12u, mc3, hd, p.scale) : float4(0.0f);

    float4 q1a = attn_load_q4_contig(qp1, base_d, mc0, hd, p.scale);
    float4 q1b = has1 ? attn_load_q4_contig(qp1, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);
    float4 q1c = has2 ? attn_load_q4_contig(qp1, base_d + 8u, mc2, hd, p.scale) : float4(0.0f);
    float4 q1d = has3 ? attn_load_q4_contig(qp1, base_d + 12u, mc3, hd, p.scale) : float4(0.0f);

    float4 o0a = float4(0.0f), o0b = float4(0.0f), o0c = float4(0.0f), o0d = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f), o1c = float4(0.0f), o1d = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = k_start + split * split_chunk;
    uint s_end   = min(k_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * hd;

    for (uint pos = s_begin + sgid; pos < s_end; pos += 8u) {
        uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
        uint kv_off = slot * kv_stride + kv_head * hd;
        device const half* kp = k_cache + kv_off;
        float4 ka = attn_load_h4_contig(kp, base_d, hd);
        float4 kb = has1 ? attn_load_h4_contig(kp, base_d + 4u, hd) : float4(0.0f);
        float4 kc = has2 ? attn_load_h4_contig(kp, base_d + 8u, hd) : float4(0.0f);
        float4 kd = has3 ? attn_load_h4_contig(kp, base_d + 12u, hd) : float4(0.0f);

        float d0 = metal::dot(q0a, ka);
        float d1 = metal::dot(q1a, ka);
        if (has1) { d0 += metal::dot(q0b, kb); d1 += metal::dot(q1b, kb); }
        if (has2) { d0 += metal::dot(q0c, kc); d1 += metal::dot(q1c, kc); }
        if (has3) { d0 += metal::dot(q0d, kd); d1 += metal::dot(q1d, kd); }
        float s0 = simd_sum(d0);
        float s1 = simd_sum(d1);

        device const half* vp = v_cache + kv_off;
        float4 va = attn_load_h4_contig(vp, base_d, hd);
        float4 vb = has1 ? attn_load_h4_contig(vp, base_d + 4u, hd) : float4(0.0f);
        float4 vc = has2 ? attn_load_h4_contig(vp, base_d + 8u, hd) : float4(0.0f);
        float4 vd = has3 ? attn_load_h4_contig(vp, base_d + 12u, hd) : float4(0.0f);

        float m0_new = max(m0, s0);
        float a0 = (l0 > 0.0f) ? exp(m0 - m0_new) : 0.0f;
        float w0 = exp(s0 - m0_new);
        o0a = o0a * a0 + w0 * va;
        if (has1) o0b = o0b * a0 + w0 * vb;
        if (has2) o0c = o0c * a0 + w0 * vc;
        if (has3) o0d = o0d * a0 + w0 * vd;
        l0 = l0 * a0 + w0;
        m0 = m0_new;

        float m1_new = max(m1, s1);
        float a1 = (l1 > 0.0f) ? exp(m1 - m1_new) : 0.0f;
        float w1 = exp(s1 - m1_new);
        o1a = o1a * a1 + w1 * va;
        if (has1) o1b = o1b * a1 + w1 * vb;
        if (has2) o1c = o1c * a1 + w1 * vc;
        if (has3) o1d = o1d * a1 + w1 * vd;
        l1 = l1 * a1 + w1;
        m1 = m1_new;
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];

    if (lane == 0u) { s_m[sgid] = m0; s_l[sgid] = l0; }
    attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, o0a);
    if (has1) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, o0b);
    if (has2) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 8u, mc2, hd, o0c);
    if (has3) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 12u, mc3, hd, o0d);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    attn_tg_reduce_head(s_o, s_m, s_l, hd, q_head0, t, split, p, out_final, partial_o, partial_ml, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) { s_m[sgid] = m1; s_l[sgid] = l1; }
    attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, o1a);
    if (has1) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, o1b);
    if (has2) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 8u, mc2, hd, o1c);
    if (has3) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 12u, mc3, hd, o1d);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    attn_tg_reduce_head(s_o, s_m, s_l, hd, q_head1, t, split, p, out_final, partial_o, partial_ml, tid);
}

// Fast 8-simdgroup GQA-quad Flash-Decoding for head_dim <= 512 and gqa_ratio % 4 == 0 (e.g. Gemma 4 Full 16:2 hd=512).
// Stores scaled Q for 4 Q-heads in s_o during the K/V loop so K/V DRAM reads drop 2x vs gqa2_512 with low VGPR pressure.
// Grid: (n_q_heads / 4, n_tok, n_splits), Threads/TG: (256, 1, 1), TG mem: 8 * head_dim floats (16 KB for hd=512).
kernel void attn_decode_split_gqa4_512(
    device const float* q        [[buffer(0)]],
    device const half* k_cache   [[buffer(1)]],
    device const half* v_cache   [[buffer(2)]],
    device float* out_final      [[buffer(3)]],
    device float* partial_o      [[buffer(4)]],
    device float* partial_ml     [[buffer(5)]],
    constant AttnParams& p       [[buffer(6)]],
    device const uint* step_pos_buf [[buffer(7)]],
    threadgroup float* s_o       [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint q_head0 = tgid.x * 4u;
    uint t       = tgid.y;
    uint split   = tgid.z;
    if (q_head0 + 3u >= p.n_q_heads || t >= p.n_tok || split >= p.n_splits) return;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint kv_head   = q_head0 / gqa_ratio;
    uint q_pos     = (FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos) + t;
    uint k_end     = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
    uint k_start   = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint total_k   = (k_end > k_start) ? (k_end - k_start) : 0u;

    uint hd = p.head_dim;
    uint d_per_lane = hd >> 5;
    uint base_d = lane * d_per_lane;
    bool has1 = (d_per_lane > 4u);
    bool has2 = (d_per_lane > 8u);
    bool has3 = (d_per_lane > 12u);
    uint mc0 = min(4u, d_per_lane);
    uint mc1 = has1 ? min(4u, d_per_lane - 4u) : 0u;
    uint mc2 = has2 ? min(4u, d_per_lane - 8u) : 0u;
    uint mc3 = has3 ? min(4u, d_per_lane - 12u) : 0u;

    if (sgid < 4u) {
        uint h = sgid;
        device const float* qp = q + (t * p.n_q_heads + q_head0 + h) * hd;
        *(threadgroup float4*)(s_o + ((h * 4u + 0u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d, mc0, hd, p.scale);
        if (has1) *(threadgroup float4*)(s_o + ((h * 4u + 1u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 4u, mc1, hd, p.scale);
        if (has2) *(threadgroup float4*)(s_o + ((h * 4u + 2u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 8u, mc2, hd, p.scale);
        if (has3) *(threadgroup float4*)(s_o + ((h * 4u + 3u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 12u, mc3, hd, p.scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 o0a = float4(0.0f), o0b = float4(0.0f), o0c = float4(0.0f), o0d = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f), o1c = float4(0.0f), o1d = float4(0.0f);
    float4 o2a = float4(0.0f), o2b = float4(0.0f), o2c = float4(0.0f), o2d = float4(0.0f);
    float4 o3a = float4(0.0f), o3b = float4(0.0f), o3c = float4(0.0f), o3d = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = k_start + split * split_chunk;
    uint s_end   = min(k_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * hd;

    for (uint pos = s_begin + sgid; pos < s_end; pos += 8u) {
        uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
        uint kv_off = slot * kv_stride + kv_head * hd;
        device const half* kp = k_cache + kv_off;
        float4 kv0 = attn_load_h4_contig(kp, base_d, hd);
        float4 kv1 = has1 ? attn_load_h4_contig(kp, base_d + 4u, hd) : float4(0.0f);
        float4 kv2 = has2 ? attn_load_h4_contig(kp, base_d + 8u, hd) : float4(0.0f);
        float4 kv3 = has3 ? attn_load_h4_contig(kp, base_d + 12u, hd) : float4(0.0f);

        #define GQA4_SCORE(h_idx, sc_var) \
            { \
                float dv = metal::dot(kv0, *(threadgroup const float4*)(s_o + (((h_idx) * 4u + 0u) * 32u + lane) * 4u)); \
                if (has1) dv += metal::dot(kv1, *(threadgroup const float4*)(s_o + (((h_idx) * 4u + 1u) * 32u + lane) * 4u)); \
                if (has2) dv += metal::dot(kv2, *(threadgroup const float4*)(s_o + (((h_idx) * 4u + 2u) * 32u + lane) * 4u)); \
                if (has3) dv += metal::dot(kv3, *(threadgroup const float4*)(s_o + (((h_idx) * 4u + 3u) * 32u + lane) * 4u)); \
                sc_var = simd_sum(dv); \
            }
        float sc0, sc1, sc2, sc3;
        GQA4_SCORE(0u, sc0);
        GQA4_SCORE(1u, sc1);
        GQA4_SCORE(2u, sc2);
        GQA4_SCORE(3u, sc3);
        #undef GQA4_SCORE

        device const half* vp = v_cache + kv_off;
        kv0 = attn_load_h4_contig(vp, base_d, hd);
        if (has1) kv1 = attn_load_h4_contig(vp, base_d + 4u, hd);
        if (has2) kv2 = attn_load_h4_contig(vp, base_d + 8u, hd);
        if (has3) kv3 = attn_load_h4_contig(vp, base_d + 12u, hd);

        #define GQA4_UPDATE(sc, m_v, l_v, oa, ob, oc, od) \
            { \
                float mn = max(m_v, sc); \
                float al = (l_v > 0.0f) ? exp(m_v - mn) : 0.0f; \
                float w = exp(sc - mn); \
                oa = oa * al + w * kv0; \
                if (has1) ob = ob * al + w * kv1; \
                if (has2) oc = oc * al + w * kv2; \
                if (has3) od = od * al + w * kv3; \
                l_v = l_v * al + w; \
                m_v = mn; \
            }
        GQA4_UPDATE(sc0, m0, l0, o0a, o0b, o0c, o0d);
        GQA4_UPDATE(sc1, m1, l1, o1a, o1b, o1c, o1d);
        GQA4_UPDATE(sc2, m2, l2, o2a, o2b, o2c, o2d);
        GQA4_UPDATE(sc3, m3, l3, o3a, o3b, o3c, o3d);
        #undef GQA4_UPDATE
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_m[8];
    threadgroup float s_l[8];

    #define GQA4_EMIT(h_off, m_v, l_v, oa, ob, oc, od) \
        if (lane == 0u) { s_m[sgid] = m_v; s_l[sgid] = l_v; } \
        attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, oa); \
        if (has1) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, ob); \
        if (has2) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 8u, mc2, hd, oc); \
        if (has3) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 12u, mc3, hd, od); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        attn_tg_reduce_head(s_o, s_m, s_l, hd, q_head0 + (h_off), t, split, p, out_final, partial_o, partial_ml, tid); \
        if ((h_off) < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);

    GQA4_EMIT(0u, m0, l0, o0a, o0b, o0c, o0d);
    GQA4_EMIT(1u, m1, l1, o1a, o1b, o1c, o1d);
    GQA4_EMIT(2u, m2, l2, o2a, o2b, o2c, o2d);
    GQA4_EMIT(3u, m3, l3, o3a, o3b, o3c, o3d);
    #undef GQA4_EMIT
}

// Multi-token (4 tokens x 2 Q-heads = 8 Q vectors) shared-KV Flash-Decoding for gqa_ratio == 2, hd <= 256.
// Zero-spill design: all 8 simdgroups cooperatively load BK=8 K/V frames into 8 KB TG memory (4x less DRAM reads),
// each simdgroup holds only 1 token x 2 Q-heads in 36 float registers, and all 4 tokens reduce in parallel (2 barriers).
// Grid: (n_kv_heads, ceil(n_tok / 4), n_splits), Threads/TG: (256, 1, 1).
kernel void attn_decode_split_4t_gqa2(
    device const float* q        [[buffer(0)]],
    device const half* k_cache   [[buffer(1)]],
    device const half* v_cache   [[buffer(2)]],
    device float* out_final      [[buffer(3)]],
    device float* partial_o      [[buffer(4)]],
    device float* partial_ml     [[buffer(5)]],
    constant AttnParams& p       [[buffer(6)]],
    device const uint* step_pos_buf [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint kv_head = tgid.x;
    uint t0      = tgid.y * 4u;
    uint split   = tgid.z;
    if (kv_head >= p.n_kv_heads || t0 >= p.n_tok || split >= p.n_splits) return;

    uint t_cnt   = min(4u, p.n_tok - t0);
    uint sg_t    = sgid & 3u;  // 0..3 -> token t0 + sg_t
    uint sg_k    = sgid >> 2;  // 0..1 -> K-stride 2 within BK=8
    bool valid_t = (sg_t < t_cnt);
    uint tok     = t0 + (valid_t ? sg_t : 0u);

    uint q_head0  = kv_head * 2u;
    uint q_head1  = q_head0 + 1u;
    uint base_pos = FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos;

    uint q_pos   = base_pos + tok;
    uint k_end   = valid_t ? ((p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u)) : 0u;
    uint k_start = (valid_t && FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;

    uint q_pos_first = base_pos + t0;
    uint q_pos_last  = base_pos + t0 + t_cnt - 1u;
    uint u_start = (FC_IS_SWA && q_pos_first >= p.window_size) ? (q_pos_first - p.window_size + 1u) : 0u;
    uint u_end   = (p.kv_valid_len > 0u) ? min(q_pos_last + 1u, p.kv_valid_len) : (q_pos_last + 1u);
    uint total_k = (u_end > u_start) ? (u_end - u_start) : 0u;

    uint hd = p.head_dim;
    uint d_per_lane = hd >> 5;
    uint base_d = lane * d_per_lane;
    bool has_hi = (d_per_lane > 4u);
    uint mc0 = min(4u, d_per_lane);
    uint mc1 = has_hi ? min(4u, d_per_lane - 4u) : 0u;

    device const float* qp0 = q + (tok * p.n_q_heads + q_head0) * hd;
    device const float* qp1 = q + (tok * p.n_q_heads + q_head1) * hd;
    float4 q0a = valid_t ? attn_load_q4_contig(qp0, base_d, mc0, hd, p.scale) : float4(0.0f);
    float4 q0b = (valid_t && has_hi) ? attn_load_q4_contig(qp0, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);
    float4 q1a = valid_t ? attn_load_q4_contig(qp1, base_d, mc0, hd, p.scale) : float4(0.0f);
    float4 q1b = (valid_t && has_hi) ? attn_load_q4_contig(qp1, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);

    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = u_start + split * split_chunk;
    uint s_end   = min(u_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * hd;

    threadgroup float4 sMemVec[512]; // 8 KB: BK=8 K+V halves, then 8*256 float reduce
    threadgroup half* sK = (threadgroup half*)sMemVec;
    threadgroup half* sV = sK + 8u * hd;
    uint hd4 = hd >> 2;

    for (uint kb = s_begin; kb < s_end; kb += 8u) {
        uint count = min(8u, s_end - kb);
        uint total_kv4 = count * hd4;
        for (uint idx4 = tid; idx4 < total_kv4; idx4 += 256u) {
            uint k_off = idx4 / hd4;
            uint d4 = idx4 - k_off * hd4;
            uint pos = kb + k_off;
            uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
            uint kv_off = slot * kv_stride + kv_head * hd + d4 * 4u;
            *(threadgroup half4*)(sK + k_off * hd + d4 * 4u) = *(device const half4*)(k_cache + kv_off);
            *(threadgroup half4*)(sV + k_off * hd + d4 * 4u) = *(device const half4*)(v_cache + kv_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k_off = sg_k; k_off < count; k_off += 2u) {
            uint pos = kb + k_off;
            if (valid_t && pos >= k_start && pos < k_end) {
                threadgroup const half* kp = sK + k_off * hd;
                bool aligned4 = ((hd & 127u) == 0u);
                float4 ka = aligned4
                    ? float4(*(threadgroup const half4*)(kp + base_d))
                    : float4(
                        (base_d + 0u < hd) ? float(kp[base_d + 0u]) : 0.0f,
                        (base_d + 1u < hd) ? float(kp[base_d + 1u]) : 0.0f,
                        (base_d + 2u < hd) ? float(kp[base_d + 2u]) : 0.0f,
                        (base_d + 3u < hd) ? float(kp[base_d + 3u]) : 0.0f);
                float4 kb_v = has_hi
                    ? (aligned4
                        ? float4(*(threadgroup const half4*)(kp + base_d + 4u))
                        : float4(
                            (base_d + 4u < hd) ? float(kp[base_d + 4u]) : 0.0f,
                            (base_d + 5u < hd) ? float(kp[base_d + 5u]) : 0.0f,
                            (base_d + 6u < hd) ? float(kp[base_d + 6u]) : 0.0f,
                            (base_d + 7u < hd) ? float(kp[base_d + 7u]) : 0.0f))
                    : float4(0.0f);

                float s0 = simd_sum(metal::dot(q0a, ka) + (has_hi ? metal::dot(q0b, kb_v) : 0.0f));
                float s1 = simd_sum(metal::dot(q1a, ka) + (has_hi ? metal::dot(q1b, kb_v) : 0.0f));

                threadgroup const half* vp = sV + k_off * hd;
                float4 va = aligned4
                    ? float4(*(threadgroup const half4*)(vp + base_d))
                    : float4(
                        (base_d + 0u < hd) ? float(vp[base_d + 0u]) : 0.0f,
                        (base_d + 1u < hd) ? float(vp[base_d + 1u]) : 0.0f,
                        (base_d + 2u < hd) ? float(vp[base_d + 2u]) : 0.0f,
                        (base_d + 3u < hd) ? float(vp[base_d + 3u]) : 0.0f);
                float4 vb = has_hi
                    ? (aligned4
                        ? float4(*(threadgroup const half4*)(vp + base_d + 4u))
                        : float4(
                            (base_d + 4u < hd) ? float(vp[base_d + 4u]) : 0.0f,
                            (base_d + 5u < hd) ? float(vp[base_d + 5u]) : 0.0f,
                            (base_d + 6u < hd) ? float(vp[base_d + 6u]) : 0.0f,
                            (base_d + 7u < hd) ? float(vp[base_d + 7u]) : 0.0f))
                    : float4(0.0f);

                float m0_new = max(m0, s0);
                float a0 = (l0 > 0.0f) ? exp(m0 - m0_new) : 0.0f;
                float w0 = exp(s0 - m0_new);
                o0a = o0a * a0 + w0 * va;
                if (has_hi) o0b = o0b * a0 + w0 * vb;
                l0 = l0 * a0 + w0;
                m0 = m0_new;

                float m1_new = max(m1, s1);
                float a1 = (l1 > 0.0f) ? exp(m1 - m1_new) : 0.0f;
                float w1 = exp(s1 - m1_new);
                o1a = o1a * a1 + w1 * va;
                if (has_hi) o1b = o1b * a1 + w1 * vb;
                l1 = l1 * a1 + w1;
                m1 = m1_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* s_o = (threadgroup float*)sMemVec;
    threadgroup float s_m[8];
    threadgroup float s_l[8];

    uint tok_r = tid >> 6;     // 0..3
    uint tid_in_t = tid & 63u; // 0..63
    #define REDUCE_4T_ALL(qh_v, m_v, l_v, oa_v, ob_v) \
        if (lane == 0u) { s_m[sgid] = m_v; s_l[sgid] = l_v; } \
        attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, oa_v); \
        if (has_hi) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, ob_v); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (tok_r < t_cnt) { \
            float ma = s_m[tok_r]; float la = s_l[tok_r]; \
            float mb = s_m[tok_r + 4u]; float lb = s_l[tok_r + 4u]; \
            float mm = -INFINITY; \
            if (la > 0.0f) mm = max(mm, ma); \
            if (lb > 0.0f) mm = max(mm, mb); \
            float wa = (la > 0.0f) ? exp(ma - mm) : 0.0f; \
            float wb = (lb > 0.0f) ? exp(mb - mm) : 0.0f; \
            float l_tot = la * wa + lb * wb; \
            uint out_t = t0 + tok_r; \
            threadgroup const float* s0p = s_o + tok_r * hd; \
            threadgroup const float* s1p = s_o + (tok_r + 4u) * hd; \
            if (p.n_splits == 1u) { \
                float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f; \
                device float* outp = out_final + (out_t * p.n_q_heads + (qh_v)) * hd; \
                for (uint d = tid_in_t; d < hd; d += 64u) { \
                    outp[d] = (s0p[d] * wa + s1p[d] * wb) * inv_l; \
                } \
            } else { \
                uint base_idx = (out_t * p.n_q_heads + (qh_v)) * p.n_splits + split; \
                device float* op = partial_o + base_idx * hd; \
                for (uint d = tid_in_t; d < hd; d += 64u) { \
                    op[d] = s0p[d] * wa + s1p[d] * wb; \
                } \
                if (tid_in_t == 0u) { \
                    partial_ml[base_idx * 2u + 0u] = mm; \
                    partial_ml[base_idx * 2u + 1u] = l_tot; \
                } \
            } \
        }

    REDUCE_4T_ALL(q_head0, m0, l0, o0a, o0b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    REDUCE_4T_ALL(q_head1, m1, l1, o1a, o1b);
    #undef REDUCE_4T_ALL
}

// Multi-token (2 tokens x 2 Q-heads = 4 Q vectors) shared-KV Flash-Decoding for head_dim <= 512, even gqa_ratio.
// Stores scaled Q in s_o during the K/V loop so Full attention reuses K/V loads across 2 tokens and 2 heads.
// Grid: (n_q_heads / 2, ceil(n_tok / 2), n_splits), Threads/TG: (256, 1, 1), TG mem: 8 * head_dim floats.
kernel void attn_decode_split_2t_gqa2_512(
    device const float* q        [[buffer(0)]],
    device const half* k_cache   [[buffer(1)]],
    device const half* v_cache   [[buffer(2)]],
    device float* out_final      [[buffer(3)]],
    device float* partial_o      [[buffer(4)]],
    device float* partial_ml     [[buffer(5)]],
    constant AttnParams& p       [[buffer(6)]],
    device const uint* step_pos_buf [[buffer(7)]],
    threadgroup float* s_o       [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint q_head0 = tgid.x * 2u;
    uint q_head1 = q_head0 + 1u;
    uint t0      = tgid.y * 2u;
    uint t1      = t0 + 1u;
    uint split   = tgid.z;
    if (q_head1 >= p.n_q_heads || t0 >= p.n_tok || split >= p.n_splits) return;

    bool has_t1 = (t1 < p.n_tok);
    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint kv_head   = q_head0 / gqa_ratio;
    uint base_pos  = FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos;
    uint q_pos0    = base_pos + t0;
    uint k_end0    = (p.kv_valid_len > 0u) ? min(q_pos0 + 1u, p.kv_valid_len) : (q_pos0 + 1u);
    uint k_start0  = (FC_IS_SWA && q_pos0 >= p.window_size) ? (q_pos0 - p.window_size + 1u) : 0u;
    uint q_pos1    = has_t1 ? (base_pos + t1) : q_pos0;
    uint k_end1    = (p.kv_valid_len > 0u) ? min(q_pos1 + 1u, p.kv_valid_len) : (q_pos1 + 1u);
    uint k_start1  = (FC_IS_SWA && q_pos1 >= p.window_size) ? (q_pos1 - p.window_size + 1u) : 0u;
    uint u_start   = has_t1 ? min(k_start0, k_start1) : k_start0;
    uint u_end     = has_t1 ? max(k_end0, k_end1) : k_end0;
    uint total_k   = (u_end > u_start) ? (u_end - u_start) : 0u;

    uint hd = p.head_dim;
    uint d_per_lane = hd >> 5;
    uint base_d = lane * d_per_lane;
    bool has1 = (d_per_lane > 4u);
    bool has2 = (d_per_lane > 8u);
    bool has3 = (d_per_lane > 12u);
    uint mc0 = min(4u, d_per_lane);
    uint mc1 = has1 ? min(4u, d_per_lane - 4u) : 0u;
    uint mc2 = has2 ? min(4u, d_per_lane - 8u) : 0u;
    uint mc3 = has3 ? min(4u, d_per_lane - 12u) : 0u;

    uint n_pairs = has_t1 ? 4u : 2u;
    if (sgid < n_pairs) {
        uint tok_i = t0 + (sgid >> 1);
        uint qh    = q_head0 + (sgid & 1u);
        device const float* qp = q + (tok_i * p.n_q_heads + qh) * hd;
        *(threadgroup float4*)(s_o + ((sgid * 4u + 0u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d, mc0, hd, p.scale);
        if (has1) *(threadgroup float4*)(s_o + ((sgid * 4u + 1u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 4u, mc1, hd, p.scale);
        if (has2) *(threadgroup float4*)(s_o + ((sgid * 4u + 2u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 8u, mc2, hd, p.scale);
        if (has3) *(threadgroup float4*)(s_o + ((sgid * 4u + 3u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 12u, mc3, hd, p.scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 o0a = float4(0.0f), o0b = float4(0.0f), o0c = float4(0.0f), o0d = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f), o1c = float4(0.0f), o1d = float4(0.0f);
    float4 o2a = float4(0.0f), o2b = float4(0.0f), o2c = float4(0.0f), o2d = float4(0.0f);
    float4 o3a = float4(0.0f), o3b = float4(0.0f), o3c = float4(0.0f), o3d = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = u_start + split * split_chunk;
    uint s_end   = min(u_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * hd;

    for (uint pos = s_begin + sgid; pos < s_end; pos += 8u) {
        uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
        uint kv_off = slot * kv_stride + kv_head * hd;
        device const half* kp = k_cache + kv_off;
        float4 kv0 = attn_load_h4_contig(kp, base_d, hd);
        float4 kv1 = has1 ? attn_load_h4_contig(kp, base_d + 4u, hd) : float4(0.0f);
        float4 kv2 = has2 ? attn_load_h4_contig(kp, base_d + 8u, hd) : float4(0.0f);
        float4 kv3 = has3 ? attn_load_h4_contig(kp, base_d + 12u, hd) : float4(0.0f);

        #define GQA2_2T_SCORE(p_idx, sc_var) \
            { \
                float dv = metal::dot(kv0, *(threadgroup const float4*)(s_o + (((p_idx) * 4u + 0u) * 32u + lane) * 4u)); \
                if (has1) dv += metal::dot(kv1, *(threadgroup const float4*)(s_o + (((p_idx) * 4u + 1u) * 32u + lane) * 4u)); \
                if (has2) dv += metal::dot(kv2, *(threadgroup const float4*)(s_o + (((p_idx) * 4u + 2u) * 32u + lane) * 4u)); \
                if (has3) dv += metal::dot(kv3, *(threadgroup const float4*)(s_o + (((p_idx) * 4u + 3u) * 32u + lane) * 4u)); \
                sc_var = simd_sum(dv); \
            }
        float sc0, sc1, sc2 = 0.0f, sc3 = 0.0f;
        GQA2_2T_SCORE(0u, sc0);
        GQA2_2T_SCORE(1u, sc1);
        if (has_t1) { GQA2_2T_SCORE(2u, sc2); GQA2_2T_SCORE(3u, sc3); }
        #undef GQA2_2T_SCORE

        device const half* vp = v_cache + kv_off;
        kv0 = attn_load_h4_contig(vp, base_d, hd);
        if (has1) kv1 = attn_load_h4_contig(vp, base_d + 4u, hd);
        if (has2) kv2 = attn_load_h4_contig(vp, base_d + 8u, hd);
        if (has3) kv3 = attn_load_h4_contig(vp, base_d + 12u, hd);

        #define GQA2_2T_UPD(sc, m_v, l_v, oa, ob, oc, od) \
            { \
                float mn = max(m_v, sc); \
                float al = (l_v > 0.0f) ? exp(m_v - mn) : 0.0f; \
                float w = exp(sc - mn); \
                oa = oa * al + w * kv0; \
                if (has1) ob = ob * al + w * kv1; \
                if (has2) oc = oc * al + w * kv2; \
                if (has3) od = od * al + w * kv3; \
                l_v = l_v * al + w; \
                m_v = mn; \
            }
        if (pos >= k_start0 && pos < k_end0) {
            GQA2_2T_UPD(sc0, m0, l0, o0a, o0b, o0c, o0d);
            GQA2_2T_UPD(sc1, m1, l1, o1a, o1b, o1c, o1d);
        }
        if (has_t1 && pos >= k_start1 && pos < k_end1) {
            GQA2_2T_UPD(sc2, m2, l2, o2a, o2b, o2c, o2d);
            GQA2_2T_UPD(sc3, m3, l3, o3a, o3b, o3c, o3d);
        }
        #undef GQA2_2T_UPD
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_m[8];
    threadgroup float s_l[8];

    #define GQA2_2T_EMIT(tok_v, qh_v, m_v, l_v, oa, ob, oc, od) \
        if (lane == 0u) { s_m[sgid] = m_v; s_l[sgid] = l_v; } \
        attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, oa); \
        if (has1) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, ob); \
        if (has2) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 8u, mc2, hd, oc); \
        if (has3) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 12u, mc3, hd, od); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        attn_tg_reduce_head(s_o, s_m, s_l, hd, qh_v, tok_v, split, p, out_final, partial_o, partial_ml, tid); \
        threadgroup_barrier(mem_flags::mem_threadgroup);

    GQA2_2T_EMIT(t0, q_head0, m0, l0, o0a, o0b, o0c, o0d);
    GQA2_2T_EMIT(t0, q_head1, m1, l1, o1a, o1b, o1c, o1d);
    if (has_t1) {
        GQA2_2T_EMIT(t1, q_head0, m2, l2, o2a, o2b, o2c, o2d);
        GQA2_2T_EMIT(t1, q_head1, m3, l3, o3a, o3b, o3c, o3d);
    }
    #undef GQA2_2T_EMIT
}

// Batched multi-sequence Flash-Decoding for gqa_ratio == 2, hd <= 256 (SWA 16:8).
// Each batch element b uses independent seq_pos[b] and kv_slot_base[b] frame pool offset.
// Grid: (n_kv_heads, batch_size, n_splits), Threads/TG: (256, 1, 1).
kernel void attn_decode_batched_gqa2(
    device const float* q           [[buffer(0)]],
    device const half* k_cache      [[buffer(1)]],
    device const half* v_cache      [[buffer(2)]],
    device float* out_final         [[buffer(3)]],
    device float* partial_o         [[buffer(4)]],
    device float* partial_ml        [[buffer(5)]],
    constant BatchedAttnParams& p   [[buffer(6)]],
    device const uint* kv_slot_base [[buffer(7)]],
    device const uint* seq_pos      [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint kv_head = tgid.x;
    uint b       = tgid.y;
    uint split   = tgid.z;
    if (kv_head >= p.n_kv_heads || b >= p.batch_size || split >= p.n_splits) return;

    uint q_head0   = kv_head * 2u;
    uint q_head1   = q_head0 + 1u;
    uint q_pos     = seq_pos[b];
    uint slot_base = kv_slot_base[b];
    uint k_end     = q_pos + 1u;
    uint k_start   = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint total_k   = (k_end > k_start) ? (k_end - k_start) : 0u;

    uint hd = p.head_dim;
    uint d_per_lane = hd >> 5;
    uint base_d = lane * d_per_lane;
    bool has_hi = (d_per_lane > 4u);
    uint mc0 = min(4u, d_per_lane);
    uint mc1 = has_hi ? min(4u, d_per_lane - 4u) : 0u;

    device const float* qp0 = q + (b * p.n_q_heads + q_head0) * hd;
    device const float* qp1 = q + (b * p.n_q_heads + q_head1) * hd;
    float4 q0a = attn_load_q4_contig(qp0, base_d, mc0, hd, p.scale);
    float4 q0b = has_hi ? attn_load_q4_contig(qp0, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);
    float4 q1a = attn_load_q4_contig(qp1, base_d, mc0, hd, p.scale);
    float4 q1b = has_hi ? attn_load_q4_contig(qp1, base_d + 4u, mc1, hd, p.scale) : float4(0.0f);

    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = k_start + split * split_chunk;
    uint s_end   = min(k_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * hd;

    for (uint pos = s_begin + sgid; pos < s_end; pos += 8u) {
        uint slot = slot_base + (FC_IS_SWA ? (pos % p.kv_capacity) : pos);
        uint kv_off = slot * kv_stride + kv_head * hd;
        device const half* kp = k_cache + kv_off;
        float4 ka   = attn_load_h4_contig(kp, base_d, hd);
        float4 kb_v = has_hi ? attn_load_h4_contig(kp, base_d + 4u, hd) : float4(0.0f);

        float s0 = simd_sum(metal::dot(q0a, ka) + (has_hi ? metal::dot(q0b, kb_v) : 0.0f));
        float s1 = simd_sum(metal::dot(q1a, ka) + (has_hi ? metal::dot(q1b, kb_v) : 0.0f));

        device const half* vp = v_cache + kv_off;
        float4 va = attn_load_h4_contig(vp, base_d, hd);
        float4 vb = has_hi ? attn_load_h4_contig(vp, base_d + 4u, hd) : float4(0.0f);

        float m0_new = max(m0, s0);
        float a0 = (l0 > 0.0f) ? exp(m0 - m0_new) : 0.0f;
        float w0 = exp(s0 - m0_new);
        o0a = o0a * a0 + w0 * va;
        if (has_hi) o0b = o0b * a0 + w0 * vb;
        l0 = l0 * a0 + w0;
        m0 = m0_new;

        float m1_new = max(m1, s1);
        float a1 = (l1 > 0.0f) ? exp(m1 - m1_new) : 0.0f;
        float w1 = exp(s1 - m1_new);
        o1a = o1a * a1 + w1 * va;
        if (has_hi) o1b = o1b * a1 + w1 * vb;
        l1 = l1 * a1 + w1;
        m1 = m1_new;
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8u * 256u];

    if (lane == 0u) { s_m[sgid] = m0; s_l[sgid] = l0; }
    attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, o0a);
    if (has_hi) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, o0b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    attn_tg_reduce_head_raw(s_o, s_m, s_l, hd, p.n_q_heads, p.n_splits, q_head0, b, split, out_final, partial_o, partial_ml, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) { s_m[sgid] = m1; s_l[sgid] = l1; }
    attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, o1a);
    if (has_hi) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, o1b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    attn_tg_reduce_head_raw(s_o, s_m, s_l, hd, p.n_q_heads, p.n_splits, q_head1, b, split, out_final, partial_o, partial_ml, tid);
}

// Batched multi-sequence Flash-Decoding for hd <= 512, gqa_ratio % 4 == 0 (Full Attention 16:2 hd=512).
// Grid: (n_q_heads / 4, batch_size, n_splits), Threads/TG: (256, 1, 1), TG mem: 8 * head_dim floats.
kernel void attn_decode_batched_gqa4_512(
    device const float* q           [[buffer(0)]],
    device const half* k_cache      [[buffer(1)]],
    device const half* v_cache      [[buffer(2)]],
    device float* out_final         [[buffer(3)]],
    device float* partial_o         [[buffer(4)]],
    device float* partial_ml        [[buffer(5)]],
    constant BatchedAttnParams& p   [[buffer(6)]],
    device const uint* kv_slot_base [[buffer(7)]],
    device const uint* seq_pos      [[buffer(8)]],
    threadgroup float* s_o          [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint q_head0 = tgid.x * 4u;
    uint b       = tgid.y;
    uint split   = tgid.z;
    if (q_head0 + 3u >= p.n_q_heads || b >= p.batch_size || split >= p.n_splits) return;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint kv_head   = q_head0 / gqa_ratio;
    uint q_pos     = seq_pos[b];
    uint slot_base = kv_slot_base[b];
    uint k_end     = q_pos + 1u;
    uint k_start   = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint total_k   = (k_end > k_start) ? (k_end - k_start) : 0u;

    uint hd = p.head_dim;
    uint d_per_lane = hd >> 5;
    uint base_d = lane * d_per_lane;
    bool has1 = (d_per_lane > 4u);
    bool has2 = (d_per_lane > 8u);
    bool has3 = (d_per_lane > 12u);
    uint mc0 = min(4u, d_per_lane);
    uint mc1 = has1 ? min(4u, d_per_lane - 4u) : 0u;
    uint mc2 = has2 ? min(4u, d_per_lane - 8u) : 0u;
    uint mc3 = has3 ? min(4u, d_per_lane - 12u) : 0u;

    if (sgid < 4u) {
        uint h = sgid;
        device const float* qp = q + (b * p.n_q_heads + q_head0 + h) * hd;
        *(threadgroup float4*)(s_o + ((h * 4u + 0u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d, mc0, hd, p.scale);
        if (has1) *(threadgroup float4*)(s_o + ((h * 4u + 1u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 4u, mc1, hd, p.scale);
        if (has2) *(threadgroup float4*)(s_o + ((h * 4u + 2u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 8u, mc2, hd, p.scale);
        if (has3) *(threadgroup float4*)(s_o + ((h * 4u + 3u) * 32u + lane) * 4u) = attn_load_q4_contig(qp, base_d + 12u, mc3, hd, p.scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 o0a = float4(0.0f), o0b = float4(0.0f), o0c = float4(0.0f), o0d = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f), o1c = float4(0.0f), o1d = float4(0.0f);
    float4 o2a = float4(0.0f), o2b = float4(0.0f), o2c = float4(0.0f), o2d = float4(0.0f);
    float4 o3a = float4(0.0f), o3b = float4(0.0f), o3c = float4(0.0f), o3d = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f;
    float m3 = -INFINITY, l3 = 0.0f;

    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = k_start + split * split_chunk;
    uint s_end   = min(k_end, s_begin + split_chunk);
    uint kv_stride = p.n_kv_heads * hd;

    for (uint pos = s_begin + sgid; pos < s_end; pos += 8u) {
        uint slot = slot_base + (FC_IS_SWA ? (pos % p.kv_capacity) : pos);
        uint kv_off = slot * kv_stride + kv_head * hd;
        device const half* kp = k_cache + kv_off;
        float4 kv0 = attn_load_h4_contig(kp, base_d, hd);
        float4 kv1 = has1 ? attn_load_h4_contig(kp, base_d + 4u, hd) : float4(0.0f);
        float4 kv2 = has2 ? attn_load_h4_contig(kp, base_d + 8u, hd) : float4(0.0f);
        float4 kv3 = has3 ? attn_load_h4_contig(kp, base_d + 12u, hd) : float4(0.0f);

        #define BGQA4_SCORE(h_idx, sc_var) \
            { \
                float dv = metal::dot(kv0, *(threadgroup const float4*)(s_o + (((h_idx) * 4u + 0u) * 32u + lane) * 4u)); \
                if (has1) dv += metal::dot(kv1, *(threadgroup const float4*)(s_o + (((h_idx) * 4u + 1u) * 32u + lane) * 4u)); \
                if (has2) dv += metal::dot(kv2, *(threadgroup const float4*)(s_o + (((h_idx) * 4u + 2u) * 32u + lane) * 4u)); \
                if (has3) dv += metal::dot(kv3, *(threadgroup const float4*)(s_o + (((h_idx) * 4u + 3u) * 32u + lane) * 4u)); \
                sc_var = simd_sum(dv); \
            }
        float sc0, sc1, sc2, sc3;
        BGQA4_SCORE(0u, sc0);
        BGQA4_SCORE(1u, sc1);
        BGQA4_SCORE(2u, sc2);
        BGQA4_SCORE(3u, sc3);
        #undef BGQA4_SCORE

        device const half* vp = v_cache + kv_off;
        kv0 = attn_load_h4_contig(vp, base_d, hd);
        if (has1) kv1 = attn_load_h4_contig(vp, base_d + 4u, hd);
        if (has2) kv2 = attn_load_h4_contig(vp, base_d + 8u, hd);
        if (has3) kv3 = attn_load_h4_contig(vp, base_d + 12u, hd);

        #define BGQA4_UPD(sc, m_v, l_v, oa, ob, oc, od) \
            { \
                float mn = max(m_v, sc); \
                float al = (l_v > 0.0f) ? exp(m_v - mn) : 0.0f; \
                float w = exp(sc - mn); \
                oa = oa * al + w * kv0; \
                if (has1) ob = ob * al + w * kv1; \
                if (has2) oc = oc * al + w * kv2; \
                if (has3) od = od * al + w * kv3; \
                l_v = l_v * al + w; \
                m_v = mn; \
            }
        BGQA4_UPD(sc0, m0, l0, o0a, o0b, o0c, o0d);
        BGQA4_UPD(sc1, m1, l1, o1a, o1b, o1c, o1d);
        BGQA4_UPD(sc2, m2, l2, o2a, o2b, o2c, o2d);
        BGQA4_UPD(sc3, m3, l3, o3a, o3b, o3c, o3d);
        #undef BGQA4_UPD
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_m[8];
    threadgroup float s_l[8];

    #define BGQA4_EMIT(h_off, m_v, l_v, oa, ob, oc, od) \
        if (lane == 0u) { s_m[sgid] = m_v; s_l[sgid] = l_v; } \
        attn_store_tg_o4_contig(s_o + sgid * hd, base_d, mc0, hd, oa); \
        if (has1) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 4u, mc1, hd, ob); \
        if (has2) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 8u, mc2, hd, oc); \
        if (has3) attn_store_tg_o4_contig(s_o + sgid * hd, base_d + 12u, mc3, hd, od); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        attn_tg_reduce_head_raw(s_o, s_m, s_l, hd, p.n_q_heads, p.n_splits, q_head0 + (h_off), b, split, out_final, partial_o, partial_ml, tid); \
        if ((h_off) < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);

    BGQA4_EMIT(0u, m0, l0, o0a, o0b, o0c, o0d);
    BGQA4_EMIT(1u, m1, l1, o1a, o1b, o1c, o1d);
    BGQA4_EMIT(2u, m2, l2, o2a, o2b, o2c, o2d);
    BGQA4_EMIT(3u, m3, l3, o3a, o3b, o3c, o3d);
    #undef BGQA4_EMIT
}

// Generic batched multi-sequence Flash-Decoding (works for any gqa_ratio <= 8 and head_dim <= 512).
// Grid: (n_kv_heads, batch_size, n_splits), Threads/TG: (gqa_ratio * 32, 1, 1).
kernel void attn_decode_batched_generic(
    device const float* q           [[buffer(0)]],
    device const half* k_cache      [[buffer(1)]],
    device const half* v_cache      [[buffer(2)]],
    device float* out_final         [[buffer(3)]],
    device float* partial_o         [[buffer(4)]],
    device float* partial_ml        [[buffer(5)]],
    constant BatchedAttnParams& p   [[buffer(6)]],
    device const uint* kv_slot_base [[buffer(7)]],
    device const uint* seq_pos      [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint kv_head = tgid.x;
    uint b       = tgid.y;
    uint split   = tgid.z;
    if (kv_head >= p.n_kv_heads || b >= p.batch_size || split >= p.n_splits) return;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint n_threads = gqa_ratio * 32u;
    if (sgid >= gqa_ratio) return;

    uint q_head    = kv_head * gqa_ratio + sgid;
    uint q_pos     = seq_pos[b];
    uint slot_base = kv_slot_base[b];
    uint k_end     = q_pos + 1u;
    uint k_start   = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint total_k   = (k_end > k_start) ? (k_end - k_start) : 0u;

    device const float* qp = q + (b * p.n_q_heads + q_head) * p.head_dim;
    float4 q0 = attn_load_q4(qp, lane, 0u, p.head_dim, p.scale);
    float4 q1 = (p.head_dim > 128u) ? attn_load_q4(qp, lane, 4u, p.head_dim, p.scale) : float4(0.0f);
    float4 q2 = (p.head_dim > 256u) ? attn_load_q4(qp, lane, 8u, p.head_dim, p.scale) : float4(0.0f);
    float4 q3 = (p.head_dim > 384u) ? attn_load_q4(qp, lane, 12u, p.head_dim, p.scale) : float4(0.0f);

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    uint split_chunk = (total_k + p.n_splits - 1u) / p.n_splits;
    uint s_begin = k_start + split * split_chunk;
    uint s_end   = min(k_end, s_begin + split_chunk);

    threadgroup half sKV[2u * ATTN_BK * 512u];
    threadgroup half* sK = sKV;
    threadgroup half* sV = sKV + ATTN_BK * p.head_dim;
    float m = -INFINITY;
    float l = 0.0f;
    uint kv_stride = p.n_kv_heads * p.head_dim;

    for (uint kb = s_begin; kb < s_end; kb += ATTN_BK) {
        uint count = min(ATTN_BK, s_end - kb);
        for (uint k_off = 0u; k_off < count; ++k_off) {
            uint pos = kb + k_off;
            uint slot = slot_base + (FC_IS_SWA ? (pos % p.kv_capacity) : pos);
            uint kv_off = slot * kv_stride + kv_head * p.head_dim;
            device const half* kp = k_cache + kv_off;
            device const half* vp = v_cache + kv_off;
            threadgroup half* dstK = sK + k_off * p.head_dim;
            threadgroup half* dstV = sV + k_off * p.head_dim;
            for (uint d = tid * 4u; d < p.head_dim; d += n_threads * 4u) {
                *(threadgroup half4*)(dstK + d) = *(device const half4*)(kp + d);
                *(threadgroup half4*)(dstV + d) = *(device const half4*)(vp + d);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
        float m_blk = -INFINITY;
        for (uint k_idx = 0u; k_idx < count; ++k_idx) {
            threadgroup const half* sk = sK + k_idx * p.head_dim;
            float dv = metal::dot(q0, attn_load_sk4_checked(sk, lane, 0u, p.head_dim));
            if (p.head_dim > 128u) dv += metal::dot(q1, attn_load_sk4_checked(sk, lane, 4u, p.head_dim));
            if (p.head_dim > 256u) dv += metal::dot(q2, attn_load_sk4_checked(sk, lane, 8u, p.head_dim));
            if (p.head_dim > 384u) dv += metal::dot(q3, attn_load_sk4_checked(sk, lane, 12u, p.head_dim));
            float sc = simd_sum(dv);
            m_blk = max(m_blk, sc);
            if (k_idx == 0u) s0 = sc;
            else if (k_idx == 1u) s1 = sc;
            else if (k_idx == 2u) s2 = sc;
            else s3 = sc;
        }

        float m_new = max(m, m_blk);
        float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        float w0 = (0u < count) ? exp(s0 - m_new) : 0.0f;
        float w1 = (1u < count) ? exp(s1 - m_new) : 0.0f;
        float w2 = (2u < count) ? exp(s2 - m_new) : 0.0f;
        float w3 = (3u < count) ? exp(s3 - m_new) : 0.0f;
        float l_new = l * alpha + w0 + w1 + w2 + w3;

        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        for (uint k_idx = 0u; k_idx < count; ++k_idx) {
            float w_var = (k_idx == 0u) ? w0 : ((k_idx == 1u) ? w1 : ((k_idx == 2u) ? w2 : w3));
            threadgroup const half* sv = sV + k_idx * p.head_dim;
            o0 += w_var * attn_load_sk4_checked(sv, lane, 0u, p.head_dim);
            if (p.head_dim > 128u) o1 += w_var * attn_load_sk4_checked(sv, lane, 4u, p.head_dim);
            if (p.head_dim > 256u) o2 += w_var * attn_load_sk4_checked(sv, lane, 8u, p.head_dim);
            if (p.head_dim > 384u) o3 += w_var * attn_load_sk4_checked(sv, lane, 12u, p.head_dim);
        }
        m = m_new;
        l = l_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.n_splits == 1u) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* outp = out_final + (b * p.n_q_heads + q_head) * p.head_dim;
        attn_store_o4(outp, lane, 0u, p.head_dim, o0, inv_l);
        if (p.head_dim > 128u) attn_store_o4(outp, lane, 4u, p.head_dim, o1, inv_l);
        if (p.head_dim > 256u) attn_store_o4(outp, lane, 8u, p.head_dim, o2, inv_l);
        if (p.head_dim > 384u) attn_store_o4(outp, lane, 12u, p.head_dim, o3, inv_l);
    } else {
        uint base_idx = (b * p.n_q_heads + q_head) * p.n_splits + split;
        device float* op = partial_o + base_idx * p.head_dim;
        attn_store_o4(op, lane, 0u, p.head_dim, o0, 1.0f);
        if (p.head_dim > 128u) attn_store_o4(op, lane, 4u, p.head_dim, o1, 1.0f);
        if (p.head_dim > 256u) attn_store_o4(op, lane, 8u, p.head_dim, o2, 1.0f);
        if (p.head_dim > 384u) attn_store_o4(op, lane, 12u, p.head_dim, o3, 1.0f);
        if (lane == 0u) {
            partial_ml[base_idx * 2u + 0u] = m;
            partial_ml[base_idx * 2u + 1u] = l;
        }
    }
}

// Merge split-K partial outputs into final attention output.
// Grid: (n_q_heads, n_tok, 1), Threads/TG: (min(head_dim, 256), 1, 1) -> fixed 256 threads/TG.
kernel void attn_decode_reduce(
    device const float* partial_o  [[buffer(0)]], // [n_tok, n_q_heads, n_splits, head_dim]
    device const float* partial_ml [[buffer(1)]], // [n_tok, n_q_heads, n_splits, 2]
    device float* out_final        [[buffer(2)]], // [n_tok, n_q_heads, head_dim]
    constant AttnParams& p         [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    uint q_head = tgid.x;
    uint t      = tgid.y;
    if (q_head >= p.n_q_heads || t >= p.n_tok) return;

    uint head_base = (t * p.n_q_heads + q_head) * p.n_splits;
    threadgroup float s_sw[64];
    threadgroup float s_inv_l;

    if (p.n_splits <= 64u) {
        if (tid == 0u) {
            float m_max = -INFINITY;
            for (uint s = 0u; s < p.n_splits; ++s) {
                float l_s = partial_ml[(head_base + s) * 2u + 1u];
                if (l_s > 0.0f) {
                    m_max = max(m_max, partial_ml[(head_base + s) * 2u + 0u]);
                }
            }
            float l_sum = 0.0f;
            for (uint s = 0u; s < p.n_splits; ++s) {
                float l_s = partial_ml[(head_base + s) * 2u + 1u];
                float w_s = 0.0f;
                if (l_s > 0.0f) {
                    w_s = exp(partial_ml[(head_base + s) * 2u + 0u] - m_max);
                    l_sum += l_s * w_s;
                }
                s_sw[s] = w_s;
            }
            s_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_l = s_inv_l;
        device float* outp = out_final + (t * p.n_q_heads + q_head) * p.head_dim;
        if ((p.head_dim & 3u) == 0u) {
            uint d4 = tid * 4u;
            for (uint d = d4; d < p.head_dim; d += 1024u) {
                float4 acc = float4(0.0f);
                for (uint s = 0u; s < p.n_splits; ++s) {
                    float w_s = s_sw[s];
                    if (w_s > 0.0f) {
                        acc += *(device const float4*)(partial_o + (head_base + s) * p.head_dim + d) * w_s;
                    }
                }
                *(device float4*)(outp + d) = acc * inv_l;
            }
        } else {
            for (uint d = tid; d < p.head_dim; d += 256u) {
                float acc = 0.0f;
                for (uint s = 0u; s < p.n_splits; ++s) {
                    float w_s = s_sw[s];
                    if (w_s > 0.0f) {
                        acc += partial_o[(head_base + s) * p.head_dim + d] * w_s;
                    }
                }
                outp[d] = acc * inv_l;
            }
        }
        return;
    }

    float m_max = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        float l_s = partial_ml[(head_base + s) * 2u + 1u];
        if (l_s > 0.0f) {
            m_max = max(m_max, partial_ml[(head_base + s) * 2u + 0u]);
        }
    }
    float l_sum = 0.0f;
    for (uint s = 0u; s < p.n_splits; ++s) {
        float l_s = partial_ml[(head_base + s) * 2u + 1u];
        if (l_s > 0.0f) {
            l_sum += l_s * exp(partial_ml[(head_base + s) * 2u + 0u] - m_max);
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* outp = out_final + (t * p.n_q_heads + q_head) * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.n_splits; ++s) {
            float l_s = partial_ml[(head_base + s) * 2u + 1u];
            if (l_s > 0.0f) {
                float scale_s = exp(partial_ml[(head_base + s) * 2u + 0u] - m_max);
                acc += partial_o[(head_base + s) * p.head_dim + d] * scale_s;
            }
        }
        outp[d] = acc * inv_l;
    }
}

// Tiled Causal/SWA FlashAttention Prefill.
// Each TG processes BQ = 8 consecutive query tokens for 1 q_head, sharing loaded K/V tiles across all 8 queries!
// Grid: (n_q_heads, ceil(n_tok / 8), 1), Threads/TG: (256, 1, 1) -> 8 simdgroups, 1 token per simdgroup.
// Uses explicit float4 registers (q0..q3, o0..o3) and BK = 8 -> ZERO stack spills and 2x fewer barriers!
constant uint PREFILL_BQ = 8u;
constant uint PREFILL_BK = 8u;

template <uint FIXED_HD>
inline float attn_prefill_dot_k(
    threadgroup const half* sk,
    uint lane,
    uint head_dim,
    float4 q0,
    float4 q1,
    float4 q2,
    float4 q3)
{
    if (FIXED_HD == 256u) {
        return metal::dot(q0, attn_load_sk4_fast(sk, lane, 0u))
             + metal::dot(q1, attn_load_sk4_fast(sk, lane, 4u));
    } else if (FIXED_HD == 512u) {
        return metal::dot(q0, attn_load_sk4_fast(sk, lane, 0u))
             + metal::dot(q1, attn_load_sk4_fast(sk, lane, 4u))
             + metal::dot(q2, attn_load_sk4_fast(sk, lane, 8u))
             + metal::dot(q3, attn_load_sk4_fast(sk, lane, 12u));
    } else {
        float dv = metal::dot(q0, attn_load_sk4_checked(sk, lane, 0u, head_dim));
        if (head_dim > 128u) dv += metal::dot(q1, attn_load_sk4_checked(sk, lane, 4u, head_dim));
        if (head_dim > 256u) dv += metal::dot(q2, attn_load_sk4_checked(sk, lane, 8u, head_dim));
        if (head_dim > 384u) dv += metal::dot(q3, attn_load_sk4_checked(sk, lane, 12u, head_dim));
        return dv;
    }
}

template <uint FIXED_HD>
inline void attn_prefill_acc_v(
    threadgroup const half* sv,
    uint lane,
    uint head_dim,
    float w,
    thread float4& o0,
    thread float4& o1,
    thread float4& o2,
    thread float4& o3)
{
    if (FIXED_HD == 256u) {
        o0 += w * attn_load_sk4_fast(sv, lane, 0u);
        o1 += w * attn_load_sk4_fast(sv, lane, 4u);
    } else if (FIXED_HD == 512u) {
        o0 += w * attn_load_sk4_fast(sv, lane, 0u);
        o1 += w * attn_load_sk4_fast(sv, lane, 4u);
        o2 += w * attn_load_sk4_fast(sv, lane, 8u);
        o3 += w * attn_load_sk4_fast(sv, lane, 12u);
    } else {
        o0 += w * attn_load_sk4_checked(sv, lane, 0u, head_dim);
        if (head_dim > 128u) o1 += w * attn_load_sk4_checked(sv, lane, 4u, head_dim);
        if (head_dim > 256u) o2 += w * attn_load_sk4_checked(sv, lane, 8u, head_dim);
        if (head_dim > 384u) o3 += w * attn_load_sk4_checked(sv, lane, 12u, head_dim);
    }
}

template <uint FIXED_HD>
inline void attn_prefill_impl(
    device const float* q,
    device const half* k_cache,
    device const half* v_cache,
    device float* out_final,
    constant AttnParams& p,
    threadgroup half* sKV,
    uint2 tgid,
    uint tid,
    uint sgid,
    uint lane)
{
    uint q_head = tgid.x;
    uint t_base = tgid.y * PREFILL_BQ;
    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint kv_head = q_head / gqa_ratio;

    uint t = t_base + sgid;
    bool valid_t = (t < p.n_tok);
    uint q_pos = p.start_pos + t;
    uint k_start = (valid_t && FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
    uint k_end_raw = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
    uint k_end   = valid_t ? k_end_raw : 0u;

    uint t_last = min(t_base + PREFILL_BQ - 1u, p.n_tok - 1u);
    uint q_pos_first = p.start_pos + t_base;
    uint q_pos_last  = p.start_pos + t_last;
    uint tile_k_start = (FC_IS_SWA && q_pos_first >= p.window_size) ? (q_pos_first - p.window_size + 1u) : 0u;
    uint tile_k_end   = (p.kv_valid_len > 0u) ? min(q_pos_last + 1u, p.kv_valid_len) : (q_pos_last + 1u);

    uint hd = (FIXED_HD != 0u) ? FIXED_HD : p.head_dim;
    uint kv_stride = p.n_kv_heads * hd;

    float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f), q3 = float4(0.0f);
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    if (valid_t) {
        device const float* qp = q + (t * p.n_q_heads + q_head) * hd;
        q0 = attn_load_q4(qp, lane, 0u, hd, p.scale);
        if (hd > 128u) q1 = attn_load_q4(qp, lane, 4u, hd, p.scale);
        if (hd > 256u) q2 = attn_load_q4(qp, lane, 8u, hd, p.scale);
        if (hd > 384u) q3 = attn_load_q4(qp, lane, 12u, hd, p.scale);
    }

    float m = -INFINITY;
    float l = 0.0f;

    threadgroup half* sK = sKV;
    threadgroup half* sV = sKV + PREFILL_BK * hd;

    for (uint kb = tile_k_start; kb < tile_k_end; kb += PREFILL_BK) {
        uint count = min(PREFILL_BK, tile_k_end - kb);

        for (uint k_off = 0u; k_off < count; ++k_off) {
            uint pos = kb + k_off;
            uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
            uint kv_off = slot * kv_stride + kv_head * hd;
            device const half* kp = k_cache + kv_off;
            device const half* vp = v_cache + kv_off;
            threadgroup half* dstK = sK + k_off * hd;
            threadgroup half* dstV = sV + k_off * hd;
            for (uint d = tid * 4u; d < hd; d += 1024u) {
                *(threadgroup half4*)(dstK + d) = *(device const half4*)(kp + d);
                *(threadgroup half4*)(dstV + d) = *(device const half4*)(vp + d);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
        float s4 = -INFINITY, s5 = -INFINITY, s6 = -INFINITY, s7 = -INFINITY;
        float m_blk = -INFINITY;

        #define PF_SC(k_idx, s_var) \
            if (k_idx < count) { \
                float dv = simd_sum(attn_prefill_dot_k<FIXED_HD>(sK + k_idx * hd, lane, hd, q0, q1, q2, q3)); \
                uint k_pos = kb + k_idx; \
                bool masked = (!valid_t || k_pos < k_start || k_pos >= k_end); \
                s_var = masked ? -INFINITY : dv; \
                m_blk = max(m_blk, s_var); \
            }
        PF_SC(0u, s0) PF_SC(1u, s1) PF_SC(2u, s2) PF_SC(3u, s3)
        PF_SC(4u, s4) PF_SC(5u, s5) PF_SC(6u, s6) PF_SC(7u, s7)
        #undef PF_SC

        if (valid_t && isfinite(m_blk)) {
            float m_new = max(m, m_blk);
            float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;
            float w0 = isfinite(s0) ? exp(s0 - m_new) : 0.0f;
            float w1 = isfinite(s1) ? exp(s1 - m_new) : 0.0f;
            float w2 = isfinite(s2) ? exp(s2 - m_new) : 0.0f;
            float w3 = isfinite(s3) ? exp(s3 - m_new) : 0.0f;
            float w4 = isfinite(s4) ? exp(s4 - m_new) : 0.0f;
            float w5 = isfinite(s5) ? exp(s5 - m_new) : 0.0f;
            float w6 = isfinite(s6) ? exp(s6 - m_new) : 0.0f;
            float w7 = isfinite(s7) ? exp(s7 - m_new) : 0.0f;

            o0 *= alpha;
            if (hd > 128u) o1 *= alpha;
            if (hd > 256u) o2 *= alpha;
            if (hd > 384u) o3 *= alpha;

            #define PF_ACC(k_idx, w_var) \
                if (k_idx < count && w_var > 0.0f) { \
                    attn_prefill_acc_v<FIXED_HD>(sV + k_idx * hd, lane, hd, w_var, o0, o1, o2, o3); \
                }
            PF_ACC(0u, w0) PF_ACC(1u, w1) PF_ACC(2u, w2) PF_ACC(3u, w3)
            PF_ACC(4u, w4) PF_ACC(5u, w5) PF_ACC(6u, w6) PF_ACC(7u, w7)
            #undef PF_ACC

            l = l * alpha + w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7;
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_t) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* outp = out_final + (t * p.n_q_heads + q_head) * hd;
        attn_store_o4(outp, lane, 0u, hd, o0, inv_l);
        if (hd > 128u) attn_store_o4(outp, lane, 4u, hd, o1, inv_l);
        if (hd > 256u) attn_store_o4(outp, lane, 8u, hd, o2, inv_l);
        if (hd > 384u) attn_store_o4(outp, lane, 12u, hd, o3, inv_l);
    }
}

kernel void attn_prefill_flash(
    device const float* q      [[buffer(0)]], // [n_tok, n_q_heads, head_dim]
    device const half* k_cache [[buffer(1)]], // [kv_capacity, n_kv_heads, head_dim]
    device const half* v_cache [[buffer(2)]], // [kv_capacity, n_kv_heads, head_dim]
    device float* out_final    [[buffer(3)]], // [n_tok, n_q_heads, head_dim]
    constant AttnParams& p     [[buffer(4)]],
    threadgroup half* sKV      [[threadgroup(0)]], // 2 * PREFILL_BK * head_dim halves (sK + sV)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint q_head = tgid.x;
    uint t_base = tgid.y * PREFILL_BQ;
    if (q_head >= p.n_q_heads || t_base >= p.n_tok) return;

    if (p.head_dim == 256u) {
        attn_prefill_impl<256u>(q, k_cache, v_cache, out_final, p, sKV, tgid, tid, sgid, lane);
    } else if (p.head_dim == 512u) {
        attn_prefill_impl<512u>(q, k_cache, v_cache, out_final, p, sKV, tgid, tid, sgid, lane);
    } else {
        attn_prefill_impl<0u>(q, k_cache, v_cache, out_final, p, sKV, tgid, tid, sgid, lane);
    }
}

// ============================================================================
// Hardware simdgroup_half8x8 FlashAttention Prefill (HD=256 and HD=512)
// ============================================================================

template <uint HD>
inline void attn_prefill_mma_impl(
    device const float* q,
    device const half* k_cache,
    device const half* v_cache,
    device float* out_final,
    constant AttnParams& p,
    threadgroup half* sMem,
    uint2 tgid,
    uint tid,
    uint sgid,
    uint lane)
{
    // BQ=16, BK=16 for both HD=256 (13 KB -> 2 TGs/CU) and HD=512 (21 KB).
    // Packs GQA heads sharing the same KV head into the 16 Q rows when (16 % gqa) == 0:
    //   SWA (gqa=2): 8 tokens * 2 Q-heads = 16 Q rows -> 2x K/V cache reuse!
    //   Full (gqa=8): 2 tokens * 8 Q-heads = 16 Q rows -> 8x K/V cache reuse!
    constexpr uint BQ = 16u;
    constexpr uint BK = 16u;
    constexpr uint D_SLICE = HD / 4u;      // 64 or 128
    constexpr uint D_TILES = D_SLICE / 8u; // 8 or 16
    constexpr uint K_TILES = 2u;           // BK / 8
    constexpr uint KV_HALFS = BK * HD;     // 4096 (8 KB) or 8192 (16 KB)

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint toks_per_tg = BQ / gqa_ratio;
    uint kv_head = tgid.x;
    uint t_base = tgid.y * toks_per_tg;
    uint kv_stride = p.n_kv_heads * HD;

    uint t_last = min(t_base + toks_per_tg - 1u, p.n_tok - 1u);
    uint q_pos_first = p.start_pos + t_base;
    uint q_pos_last  = p.start_pos + t_last;
    uint tile_k_start = (FC_IS_SWA && q_pos_first >= p.window_size) ? (q_pos_first - p.window_size + 1u) : 0u;
    uint tile_k_end   = (p.kv_valid_len > 0u) ? min(q_pos_last + 1u, p.kv_valid_len) : (q_pos_last + 1u);

    // 1. Prologue: load Q[toks_per_tg, gqa_ratio, HD] -> sMem[0 .. 16*HD) via coalesced float4 loads.
    uint hd4 = HD >> 2;
    uint total_q4 = BQ * hd4;
    for (uint idx4 = tid; idx4 < total_q4; idx4 += 256u) {
        uint qr = idx4 / hd4;
        uint d4 = idx4 - qr * hd4;
        uint local_t = qr / gqa_ratio;
        uint local_h = qr - local_t * gqa_ratio;
        uint t = t_base + local_t;
        half4 hq = half4(0.0h);
        if (t < p.n_tok) {
            uint q_head = kv_head * gqa_ratio + local_h;
            float4 fq = *(device const float4*)(q + (t * p.n_q_heads + q_head) * HD + d4 * 4u);
            hq = half4(fq * p.scale);
        }
        *(threadgroup half4*)(sMem + idx4 * 4u) = hq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_m = sgid >> 2; // 0..1 -> 8 Q rows each
    uint sg_d = sgid & 3u; // 0..3 -> 64 or 128 D cols each

    simdgroup_half8x8 Q_reg[D_TILES];
    simdgroup_float8x8 O_reg[D_TILES];
    for (uint d = 0u; d < D_TILES; ++d) {
        simdgroup_load(Q_reg[d], sMem + (sg_m * 8u) * HD + sg_d * D_SLICE + d * 8u, HD);
        O_reg[d] = simdgroup_float8x8(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half*  sKV     = sMem;
    threadgroup float* sS_part = (threadgroup float*)sMem;
    threadgroup half*  sP      = sMem + KV_HALFS;
    threadgroup float* sAlpha  = (threadgroup float*)(sMem + KV_HALFS + 256u);
    threadgroup float* sInvL   = (threadgroup float*)(sMem + KV_HALFS + 288u);
    threadgroup float* sO_sg   = (threadgroup float*)(sMem + KV_HALFS + 384u) + sgid * 128u;

    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    uint total_kv4 = BK * hd4;
    for (uint kb = tile_k_start; kb < tile_k_end; kb += BK) {
        uint count = min(BK, tile_k_end - kb);

        for (uint idx4 = tid; idx4 < total_kv4; idx4 += 256u) {
            uint k_off = idx4 / hd4;
            uint d4 = idx4 - k_off * hd4;
            half4 hk = half4(0.0h);
            if (k_off < count) {
                uint pos = kb + k_off;
                uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
                hk = *(device const half4*)(k_cache + slot * kv_stride + kv_head * HD + d4 * 4u);
            }
            *(threadgroup half4*)(sKV + idx4 * 4u) = hk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_acc0 = simdgroup_float8x8(0);
        simdgroup_float8x8 S_acc1 = simdgroup_float8x8(0);
        for (uint d = 0u; d < D_TILES; ++d) {
            uint d_off = sg_d * D_SLICE + d * 8u;
            simdgroup_half8x8 K0, K1;
            simdgroup_load(K0, sKV + 0u * HD + d_off, HD, ulong2(0, 0), true);
            simdgroup_load(K1, sKV + 8u * HD + d_off, HD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S_acc0, Q_reg[d], K0, S_acc0);
            simdgroup_multiply_accumulate(S_acc1, Q_reg[d], K1, S_acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_store(S_acc0, sS_part + sg_d * 256u + (sg_m * 8u) * BK + 0u, BK);
        simdgroup_store(S_acc1, sS_part + sg_d * 256u + (sg_m * 8u) * BK + 8u, BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool active_k = (lane < count);
        uint k_pos = kb + lane;
        for (uint r = 0u; r < 2u; ++r) {
            uint qr = sgid * 2u + r;
            uint local_t = qr / gqa_ratio;
            uint t = t_base + local_t;
            bool valid_q = (t < p.n_tok);
            uint q_pos = p.start_pos + t;
            uint k_start = (valid_q && FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
            uint k_end_raw = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
            uint k_end = valid_q ? k_end_raw : 0u;

            float score = -INFINITY;
            if (active_k && valid_q && k_pos >= k_start && k_pos < k_end) {
                score = sS_part[0u * 256u + qr * BK + lane]
                      + sS_part[1u * 256u + qr * BK + lane]
                      + sS_part[2u * 256u + qr * BK + lane]
                      + sS_part[3u * 256u + qr * BK + lane];
            }

            float m_blk = simd_max(score);
            float m_old = (r == 0u) ? m_row0 : m_row1;
            float l_old = (r == 0u) ? l_row0 : l_row1;
            float alpha_o = 1.0f;
            float w = 0.0f;
            if (isfinite(m_blk)) {
                float m_new = max(m_old, m_blk);
                float alpha_l = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
                alpha_o = (l_old > 0.0f) ? alpha_l : 1.0f;
                w = isfinite(score) ? exp(score - m_new) : 0.0f;
                float row_sum = simd_sum(w);
                float l_new = l_old * alpha_l + row_sum;
                if (r == 0u) { m_row0 = m_new; l_row0 = l_new; }
                else         { m_row1 = m_new; l_row1 = l_new; }
            }
            if (lane < BK) {
                sP[qr * BK + lane] = half(w);
            }
            if (lane == 0u) {
                sAlpha[qr] = alpha_o;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_alpha = sAlpha[sg_m * 8u + (lane & 7u)];
        if (simd_any(row_alpha != 1.0f)) {
            for (uint b = 0u; b < D_TILES / 2u; ++b) {
                simdgroup_store(O_reg[b * 2u + 0u], sO_sg + 0u, 16);
                simdgroup_store(O_reg[b * 2u + 1u], sO_sg + 8u, 16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 128u; idx += 32u) {
                    sO_sg[idx] *= sAlpha[sg_m * 8u + (idx >> 4)];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(O_reg[b * 2u + 0u], sO_sg + 0u, 16);
                simdgroup_load(O_reg[b * 2u + 1u], sO_sg + 8u, 16);
            }
        }

        for (uint idx4 = tid; idx4 < total_kv4; idx4 += 256u) {
            uint k_off = idx4 / hd4;
            uint d4 = idx4 - k_off * hd4;
            half4 hv = half4(0.0h);
            if (k_off < count) {
                uint pos = kb + k_off;
                uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
                hv = *(device const half4*)(v_cache + slot * kv_stride + kv_head * HD + d4 * 4u);
            }
            *(threadgroup half4*)(sKV + idx4 * 4u) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < K_TILES; ++j) {
            simdgroup_half8x8 P_tile;
            simdgroup_load(P_tile, sP + (sg_m * 8u) * BK + j * 8u, BK);
            for (uint d = 0u; d < D_TILES; ++d) {
                simdgroup_half8x8 V_tile;
                simdgroup_load(V_tile, sKV + (j * 8u) * HD + sg_d * D_SLICE + d * 8u, HD);
                simdgroup_multiply_accumulate(O_reg[d], P_tile, V_tile, O_reg[d]);
            }
        }
        if (kb + BK < tile_k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0u) {
        sInvL[sgid * 2u + 0u] = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
        sInvL[sgid * 2u + 1u] = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint OUT_COLS_PASS = D_SLICE / 2u; // 32 or 64
    constexpr uint OUT_TILES_PASS = OUT_COLS_PASS / 8u; // 4 or 8
    threadgroup float* sOut_sg = (threadgroup float*)sMem + sgid * (8u * OUT_COLS_PASS);
    for (uint half_d = 0u; half_d < 2u; ++half_d) {
        for (uint sub = 0u; sub < OUT_TILES_PASS; ++sub) {
            simdgroup_store(O_reg[half_d * OUT_TILES_PASS + sub], sOut_sg + sub * 8u, OUT_COLS_PASS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint n_col4 = OUT_COLS_PASS >> 2; // 8 or 16
        uint total_out4 = 8u * n_col4;    // 64 or 128
        for (uint step4 = lane; step4 < total_out4; step4 += 32u) {
            uint r_in_8 = step4 / n_col4;
            uint c4 = (step4 - r_in_8 * n_col4) * 4u;
            uint qr = sg_m * 8u + r_in_8;
            uint local_t = qr / gqa_ratio;
            uint local_h = qr - local_t * gqa_ratio;
            uint t = t_base + local_t;
            if (t < p.n_tok) {
                uint q_head = kv_head * gqa_ratio + local_h;
                float4 ov = *(threadgroup float4*)(sOut_sg + r_in_8 * OUT_COLS_PASS + c4);
                float inv_l = sInvL[qr];
                uint out_col = sg_d * D_SLICE + half_d * OUT_COLS_PASS + c4;
                *(device float4*)(out_final + (t * p.n_q_heads + q_head) * HD + out_col) = ov * inv_l;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void attn_prefill_flash_mma_256(
    device const float* q      [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out_final    [[buffer(3)]],
    constant AttnParams& p     [[buffer(4)]],
    threadgroup half* sMem     [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint toks_per_tg = 16u / gqa_ratio;
    if (tgid.x >= p.n_kv_heads || tgid.y * toks_per_tg >= p.n_tok) return;
    attn_prefill_mma_impl<256u>(q, k_cache, v_cache, out_final, p, sMem, tgid, tid, sgid, lane);
}

kernel void attn_prefill_flash_mma_512(
    device const float* q      [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out_final    [[buffer(3)]],
    constant AttnParams& p     [[buffer(4)]],
    threadgroup half* sMem     [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint toks_per_tg = 16u / gqa_ratio;
    if (tgid.x >= p.n_kv_heads || tgid.y * toks_per_tg >= p.n_tok) return;
    attn_prefill_mma_impl<512u>(q, k_cache, v_cache, out_final, p, sMem, tgid, tid, sgid, lane);
}

// High-reuse 512-thread (16 simdgroups -> BQ=32) FlashAttention Prefill template.
// HD=256 uses BK=32 (26,880 B TG mem, 16 tokens/TG for SWA 16:8 -> 2x KV reuse and 2x fewer K barriers).
// HD=512 uses BK=16 with 2-phase Q load (25,856 B TG mem, 4 tokens/TG for Full 16:2).
template <uint HD, uint BK, bool TWO_PHASE_Q>
inline void attn_prefill_mma_bq32_impl(
    device const float* q,
    device const half* k_cache,
    device const half* v_cache,
    device float* out_final,
    constant AttnParams& p,
    threadgroup half* sMem,
    uint2 tgid,
    uint tid,
    uint sgid,
    uint lane)
{
    constexpr uint BQ = 32u;
    constexpr uint D_SLICE = HD >> 2;
    constexpr uint D_TILES = D_SLICE >> 3;
    constexpr uint K_TILES = BK >> 3;
    constexpr uint KV_HALFS = BK * HD;
    constexpr uint P_HALFS  = BQ * BK;
    constexpr uint S_STRIDE = BQ * BK;
    constexpr uint hd4 = HD >> 2;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint toks_per_tg = BQ / gqa_ratio;
    uint kv_head = tgid.x;
    uint t_base = tgid.y * toks_per_tg;
    if (kv_head >= p.n_kv_heads || t_base >= p.n_tok) return;

    uint kv_stride = p.n_kv_heads * HD;
    uint t_last = min(t_base + toks_per_tg - 1u, p.n_tok - 1u);
    uint q_pos_first = p.start_pos + t_base;
    uint q_pos_last  = p.start_pos + t_last;
    uint tile_k_start = (FC_IS_SWA && q_pos_first >= p.window_size) ? (q_pos_first - p.window_size + 1u) : 0u;
    uint tile_k_end   = (p.kv_valid_len > 0u) ? min(q_pos_last + 1u, p.kv_valid_len) : (q_pos_last + 1u);

    uint sg_m = sgid >> 2; // 0..3 -> 8 Q rows each (32 rows total)
    uint sg_d = sgid & 3u; // 0..3 -> D_SLICE D cols each

    simdgroup_half8x8 Q_reg[D_TILES];
    simdgroup_float8x8 O_reg[D_TILES];
    for (uint d = 0u; d < D_TILES; ++d) {
        O_reg[d] = simdgroup_float8x8(0);
    }

    if (TWO_PHASE_Q) {
        for (uint q_half = 0u; q_half < 2u; ++q_half) {
            uint total_q4 = 16u * hd4;
            for (uint idx4 = tid; idx4 < total_q4; idx4 += 512u) {
                uint qr = q_half * 16u + (idx4 / hd4);
                uint d4 = idx4 - (idx4 / hd4) * hd4;
                uint local_t = qr / gqa_ratio;
                uint local_h = qr - local_t * gqa_ratio;
                uint t = t_base + local_t;
                half4 hq = half4(0.0h);
                if (t < p.n_tok) {
                    uint q_head = kv_head * gqa_ratio + local_h;
                    float4 fq = *(device const float4*)(q + (t * p.n_q_heads + q_head) * HD + d4 * 4u);
                    hq = half4(fq * p.scale);
                }
                *(threadgroup half4*)(sMem + idx4 * 4u) = hq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((sg_m >> 1) == q_half) {
                uint local_m = sg_m & 1u;
                for (uint d = 0u; d < D_TILES; ++d) {
                    simdgroup_load(Q_reg[d], sMem + (local_m * 8u) * HD + sg_d * D_SLICE + d * 8u, HD);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint total_q4 = BQ * hd4;
        for (uint idx4 = tid; idx4 < total_q4; idx4 += 512u) {
            uint qr = idx4 / hd4;
            uint d4 = idx4 - qr * hd4;
            uint local_t = qr / gqa_ratio;
            uint local_h = qr - local_t * gqa_ratio;
            uint t = t_base + local_t;
            half4 hq = half4(0.0h);
            if (t < p.n_tok) {
                uint q_head = kv_head * gqa_ratio + local_h;
                float4 fq = *(device const float4*)(q + (t * p.n_q_heads + q_head) * HD + d4 * 4u);
                hq = half4(fq * p.scale);
            }
            *(threadgroup half4*)(sMem + idx4 * 4u) = hq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d = 0u; d < D_TILES; ++d) {
            simdgroup_load(Q_reg[d], sMem + (sg_m * 8u) * HD + sg_d * D_SLICE + d * 8u, HD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup half*  sKV     = sMem;
    threadgroup float* sS_part = (threadgroup float*)sMem;
    threadgroup half*  sP      = sMem + KV_HALFS;
    threadgroup float* sAlpha  = (threadgroup float*)(sMem + KV_HALFS + P_HALFS);
    threadgroup float* sInvL   = (threadgroup float*)(sMem + KV_HALFS + P_HALFS + 64u);
    threadgroup float* sO_sg   = (threadgroup float*)(sMem + KV_HALFS + P_HALFS + 128u) + sgid * 128u;

    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    uint total_kv4 = BK * hd4;
    for (uint kb = tile_k_start; kb < tile_k_end; kb += BK) {
        uint count = min(BK, tile_k_end - kb);

        for (uint idx4 = tid; idx4 < total_kv4; idx4 += 512u) {
            uint k_off = idx4 / hd4;
            uint d4 = idx4 - k_off * hd4;
            half4 hk = half4(0.0h);
            if (k_off < count) {
                uint pos = kb + k_off;
                uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
                hk = *(device const half4*)(k_cache + slot * kv_stride + kv_head * HD + d4 * 4u);
            }
            *(threadgroup half4*)(sKV + idx4 * 4u) = hk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_acc[K_TILES];
        for (uint j = 0u; j < K_TILES; ++j) S_acc[j] = simdgroup_float8x8(0);
        for (uint d = 0u; d < D_TILES; ++d) {
            uint d_off = sg_d * D_SLICE + d * 8u;
            for (uint j = 0u; j < K_TILES; ++j) {
                simdgroup_half8x8 K_tile;
                simdgroup_load(K_tile, sKV + (j * 8u) * HD + d_off, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_acc[j], Q_reg[d], K_tile, S_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < K_TILES; ++j) {
            simdgroup_store(S_acc[j], sS_part + sg_d * S_STRIDE + (sg_m * 8u) * BK + j * 8u, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool active_k = (lane < count);
        uint k_pos = kb + lane;
        for (uint r = 0u; r < 2u; ++r) {
            uint qr = sgid * 2u + r;
            uint local_t = qr / gqa_ratio;
            uint t = t_base + local_t;
            bool valid_q = (t < p.n_tok);
            uint q_pos = p.start_pos + t;
            uint k_start = (valid_q && FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
            uint k_end_raw = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
            uint k_end = valid_q ? k_end_raw : 0u;

            float score = -INFINITY;
            if (active_k && valid_q && k_pos >= k_start && k_pos < k_end) {
                score = sS_part[0u * S_STRIDE + qr * BK + lane]
                      + sS_part[1u * S_STRIDE + qr * BK + lane]
                      + sS_part[2u * S_STRIDE + qr * BK + lane]
                      + sS_part[3u * S_STRIDE + qr * BK + lane];
            }

            float m_blk = simd_max(score);
            float m_old = (r == 0u) ? m_row0 : m_row1;
            float l_old = (r == 0u) ? l_row0 : l_row1;
            float alpha_o = 1.0f;
            float w = 0.0f;
            if (isfinite(m_blk)) {
                float m_new = max(m_old, m_blk);
                float alpha_l = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
                alpha_o = (l_old > 0.0f) ? alpha_l : 1.0f;
                w = isfinite(score) ? exp(score - m_new) : 0.0f;
                float row_sum = simd_sum(w);
                float l_new = l_old * alpha_l + row_sum;
                if (r == 0u) { m_row0 = m_new; l_row0 = l_new; }
                else         { m_row1 = m_new; l_row1 = l_new; }
            }
            if (lane < BK) {
                sP[qr * BK + lane] = half(w);
            }
            if (lane == 0u) {
                sAlpha[qr] = alpha_o;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_alpha = sAlpha[sg_m * 8u + (lane & 7u)];
        if (simd_any(row_alpha != 1.0f)) {
            for (uint b = 0u; b < D_TILES / 2u; ++b) {
                simdgroup_store(O_reg[b * 2u + 0u], sO_sg + 0u, 16);
                simdgroup_store(O_reg[b * 2u + 1u], sO_sg + 8u, 16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 128u; idx += 32u) {
                    sO_sg[idx] *= sAlpha[sg_m * 8u + (idx >> 4)];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(O_reg[b * 2u + 0u], sO_sg + 0u, 16);
                simdgroup_load(O_reg[b * 2u + 1u], sO_sg + 8u, 16);
            }
        }

        for (uint idx4 = tid; idx4 < total_kv4; idx4 += 512u) {
            uint k_off = idx4 / hd4;
            uint d4 = idx4 - k_off * hd4;
            half4 hv = half4(0.0h);
            if (k_off < count) {
                uint pos = kb + k_off;
                uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
                hv = *(device const half4*)(v_cache + slot * kv_stride + kv_head * HD + d4 * 4u);
            }
            *(threadgroup half4*)(sKV + idx4 * 4u) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < K_TILES; ++j) {
            simdgroup_half8x8 P_tile;
            simdgroup_load(P_tile, sP + (sg_m * 8u) * BK + j * 8u, BK);
            for (uint d = 0u; d < D_TILES; ++d) {
                simdgroup_half8x8 V_tile;
                simdgroup_load(V_tile, sKV + (j * 8u) * HD + sg_d * D_SLICE + d * 8u, HD);
                simdgroup_multiply_accumulate(O_reg[d], P_tile, V_tile, O_reg[d]);
            }
        }
        if (kb + BK < tile_k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0u) {
        sInvL[sgid * 2u + 0u] = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
        sInvL[sgid * 2u + 1u] = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint OUT_PASSES = HD / 128u;
    constexpr uint OUT_COLS_PASS = D_SLICE / OUT_PASSES; // 32
    constexpr uint OUT_TILES_PASS = OUT_COLS_PASS / 8u;  // 4
    threadgroup float* sOut_sg = (threadgroup float*)sMem + sgid * (8u * OUT_COLS_PASS);
    for (uint pass_d = 0u; pass_d < OUT_PASSES; ++pass_d) {
        for (uint sub = 0u; sub < OUT_TILES_PASS; ++sub) {
            simdgroup_store(O_reg[pass_d * OUT_TILES_PASS + sub], sOut_sg + sub * 8u, OUT_COLS_PASS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint n_col4 = OUT_COLS_PASS >> 2; // 8
        uint total_out4 = 8u * n_col4;    // 64
        for (uint step4 = lane; step4 < total_out4; step4 += 32u) {
            uint r_in_8 = step4 / n_col4;
            uint c4 = (step4 - r_in_8 * n_col4) * 4u;
            uint qr = sg_m * 8u + r_in_8;
            uint local_t = qr / gqa_ratio;
            uint local_h = qr - local_t * gqa_ratio;
            uint t = t_base + local_t;
            if (t < p.n_tok) {
                uint q_head = kv_head * gqa_ratio + local_h;
                float4 ov = *(threadgroup float4*)(sOut_sg + r_in_8 * OUT_COLS_PASS + c4);
                float inv_l = sInvL[qr];
                uint out_col = sg_d * D_SLICE + pass_d * OUT_COLS_PASS + c4;
                *(device float4*)(out_final + (t * p.n_q_heads + q_head) * HD + out_col) = ov * inv_l;
            }
        }
        if (pass_d + 1u < OUT_PASSES) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// High-reuse 512-thread (BQ=32, BK=16 -> 4 tokens/TG for Full 16:2 hd=512) FlashAttention Prefill.
// Grid: (n_kv_heads, ceil(n_tok / (32 / gqa_ratio)), 1), Threads/TG: (512, 1, 1), TG mem: 25,856 B.
kernel void attn_prefill_flash_mma_512_bq32(
    device const float* q      [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out_final    [[buffer(3)]],
    constant AttnParams& p     [[buffer(4)]],
    threadgroup half* sMem     [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    attn_prefill_mma_bq32_impl<512u, 16u, true>(q, k_cache, v_cache, out_final, p, sMem, tgid, tid, sgid, lane);
}

// ============================================================================
// Wide FlashAttention prefill
// ============================================================================
//
// The kernels above pack 16 or 32 query rows into a threadgroup, and every threadgroup reads
// the whole K and V range of its rows from the cache. At a long context that read is the cost:
// 16 rows get about 16 flops out of each cache byte. These kernels pack BQ = 64 or 128 rows
// (the GQA heads of one KV head, 8 rows per simdgroup row group) so a staged block of K and V
// feeds four to eight times the rows.
//
// K and V sit in separate threadgroup regions, which also cuts a key block to two barriers:
//
//   phase 1  S = Q K^T from the staged K block, score partials stored per D slice
//   barrier
//   phase 2  softmax over the partials, P written; V of this block and K of the next staged
//   barrier
//   phase 3  O += P V, then straight on to phase 1 of the next block
//
// Each region is written only in a phase after the barrier that follows its last read: K is read
// in phase 1 and rewritten in phase 2, V and P are read in phase 3 and rewritten in the next
// phase 2, the partials are read in phase 2 and rewritten in the next phase 1.
//
// The running reference m of a row only moves when a block's top score beats it by more than
// AW_LAZY nats. Weights are exp(s - m), at most e^8 = 2981, which a half holds at full
// precision, so the accumulated output needs a rescale only on those rare moves.
//
// Template parameters: BK keys per block, SGM row groups of 8 query rows, SGD slices of the
// head dimension. A threadgroup has SGM * SGD simdgroups.

constant float AW_LAZY = 8.0f;

template <uint HD, uint BK, uint NTHR>
inline void attn_wide_stage(
    device const half* cache,
    threadgroup half* dst,
    constant AttnParams& p,
    uint kb,
    uint count,
    uint kv_head,
    uint kv_stride,
    uint tid)
{
    // 16 bytes per load, moved as integers so the bits pass through untouched.
    constexpr uint hd8 = HD >> 3;
    uint slot0 = FC_IS_SWA ? (kb % p.kv_capacity) : kb;
    for (uint idx8 = tid; idx8 < BK * hd8; idx8 += NTHR) {
        uint k_off = idx8 / hd8;
        uint d8 = idx8 - k_off * hd8;
        uint4 h = uint4(0u);
        if (k_off < count) {
            uint slot = slot0 + k_off;
            if (FC_IS_SWA && slot >= p.kv_capacity) slot -= p.kv_capacity;
            h = *(device const uint4*)(cache + slot * kv_stride + kv_head * HD + d8 * 8u);
        }
        *(threadgroup uint4*)(dst + idx8 * 8u) = h;
    }
}

template <uint HD, uint BK, uint SGM, uint SGD>
inline void attn_prefill_wide_impl(
    device const float* q,
    device const half* k_cache,
    device const half* v_cache,
    device float* out_final,
    constant AttnParams& p,
    threadgroup half* sMem,
    uint2 tgid,
    uint tid,
    uint sgid,
    uint lane)
{
    constexpr uint BQ = SGM * 8u;
    constexpr uint NSG = SGM * SGD;
    constexpr uint NTHR = NSG * 32u;
    constexpr uint RPS = 8u / SGD;          // softmax rows per simdgroup
    constexpr uint D_SLICE = HD / SGD;
    constexpr uint D_TILES = D_SLICE >> 3;
    constexpr uint K_TILES = BK >> 3;
    constexpr uint KV_HALFS = BK * HD;
    constexpr uint S_STRIDE = BQ * BK;
    constexpr uint hd4 = HD >> 2;
    constexpr uint Q_PHASE_ROWS = 2u * BK;  // the K and V regions hold this many Q rows
    constexpr uint Q_PHASES = BQ / Q_PHASE_ROWS;
    // The softmax serves GP rows per pass, each on its own group of BK lanes.
    constexpr uint GP = (32u / BK < RPS) ? 32u / BK : RPS;
    constexpr uint PASSES = RPS / GP;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint toks_per_tg = BQ / gqa_ratio;
    uint kv_head = tgid.x;
    uint t_base = tgid.y * toks_per_tg;
    if (kv_head >= p.n_kv_heads || t_base >= p.n_tok) return;

    uint kv_stride = p.n_kv_heads * HD;
    uint t_last = min(t_base + toks_per_tg - 1u, p.n_tok - 1u);
    uint q_pos_first = p.start_pos + t_base;
    uint q_pos_last  = p.start_pos + t_last;
    uint tile_k_start = (FC_IS_SWA && q_pos_first >= p.window_size) ? (q_pos_first - p.window_size + 1u) : 0u;
    uint tile_k_end   = (p.kv_valid_len > 0u) ? min(q_pos_last + 1u, p.kv_valid_len) : (q_pos_last + 1u);

    uint sg_m = sgid / SGD;
    uint sg_d = sgid - sg_m * SGD;

    simdgroup_half8x8 Q_reg[D_TILES];
    simdgroup_float8x8 O_reg[D_TILES];
    for (uint d = 0u; d < D_TILES; ++d) {
        O_reg[d] = simdgroup_float8x8(0);
    }

    // Q is float in the buffer and half in the tiles, so it goes through threadgroup memory.
    for (uint qp = 0u; qp < Q_PHASES; ++qp) {
        for (uint idx4 = tid; idx4 < Q_PHASE_ROWS * hd4; idx4 += NTHR) {
            uint qr = qp * Q_PHASE_ROWS + (idx4 / hd4);
            uint d4 = idx4 - (idx4 / hd4) * hd4;
            uint local_t = qr / gqa_ratio;
            uint local_h = qr - local_t * gqa_ratio;
            uint t = t_base + local_t;
            half4 hq = half4(0.0h);
            if (t < p.n_tok) {
                uint q_head = kv_head * gqa_ratio + local_h;
                float4 fq = *(device const float4*)(q + (t * p.n_q_heads + q_head) * HD + d4 * 4u);
                hq = half4(fq * p.scale);
            }
            *(threadgroup half4*)(sMem + idx4 * 4u) = hq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sg_m * 8u) / Q_PHASE_ROWS == qp) {
            uint local_row = sg_m * 8u - qp * Q_PHASE_ROWS;
            for (uint d = 0u; d < D_TILES; ++d) {
                simdgroup_load(Q_reg[d], sMem + local_row * HD + sg_d * D_SLICE + d * 8u, HD);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup half*  sK     = sMem;
    threadgroup half*  sV     = sMem + KV_HALFS;
    threadgroup float* sS     = (threadgroup float*)(sMem + 2u * KV_HALFS);
    threadgroup half*  sP     = sMem + 2u * KV_HALFS + 2u * SGD * S_STRIDE;
    threadgroup float* sAlpha = (threadgroup float*)(sP + S_STRIDE);
    threadgroup float* sInvL  = sAlpha + BQ;
    // A simdgroup's own slice of the partials, 8 rows of BK floats. It doubles as the scratch
    // for the output rescale: only this simdgroup writes it, and it is read in phase 2 only.
    threadgroup float* sS_own = sS + sg_d * S_STRIDE + (sg_m * 8u) * BK;

    float m_row[RPS];
    float l_row[RPS];
    for (uint r = 0u; r < RPS; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    // Key range of the row this lane serves in each softmax pass (empty for an idle lane).
    uint grp = lane / BK;
    uint key = lane - grp * BK;
    uint k_lo[PASSES];
    uint k_hi[PASSES];
    for (uint ps = 0u; ps < PASSES; ++ps) {
        uint qr = sgid * RPS + ps * GP + grp;
        uint t = t_base + qr / gqa_ratio;
        uint q_pos = p.start_pos + t;
        bool valid_q = (grp < GP) && (t < p.n_tok);
        k_lo[ps] = (FC_IS_SWA && q_pos >= p.window_size) ? (q_pos - p.window_size + 1u) : 0u;
        uint k_end_raw = (p.kv_valid_len > 0u) ? min(q_pos + 1u, p.kv_valid_len) : (q_pos + 1u);
        k_hi[ps] = valid_q ? k_end_raw : 0u;
    }

    if (tile_k_start < tile_k_end) {
        attn_wide_stage<HD, BK, NTHR>(k_cache, sK, p, tile_k_start, min(BK, tile_k_end - tile_k_start), kv_head, kv_stride, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = tile_k_start; kb < tile_k_end; kb += BK) {
        uint count = min(BK, tile_k_end - kb);

        // Phase 1.
        simdgroup_float8x8 S_acc[K_TILES];
        for (uint j = 0u; j < K_TILES; ++j) S_acc[j] = simdgroup_float8x8(0);
        for (uint d = 0u; d < D_TILES; ++d) {
            uint d_off = sg_d * D_SLICE + d * 8u;
            for (uint j = 0u; j < K_TILES; ++j) {
                simdgroup_half8x8 K_tile;
                simdgroup_load(K_tile, sK + (j * 8u) * HD + d_off, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_acc[j], Q_reg[d], K_tile, S_acc[j]);
            }
        }
        for (uint j = 0u; j < K_TILES; ++j) {
            simdgroup_store(S_acc[j], sS_own + j * 8u, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2.
        for (uint ps = 0u; ps < PASSES; ++ps) {
            uint qr = sgid * RPS + ps * GP + grp;
            uint k_pos = kb + key;
            float score = -INFINITY;
            if (key < count && k_pos >= k_lo[ps] && k_pos < k_hi[ps]) {
                score = 0.0f;
                for (uint sd = 0u; sd < SGD; ++sd) {
                    score += sS[sd * S_STRIDE + qr * BK + key];
                }
            }
            float m_ref = 0.0f;
            float alpha_lane = 1.0f;
            for (uint g = 0u; g < GP; ++g) {
                uint ri = ps * GP + g;
                float m_blk = simd_max((grp == g) ? score : -INFINITY);
                float m_new = m_row[ri];
                float alpha_o = 1.0f;
                if (isfinite(m_blk)) {
                    if (!(l_row[ri] > 0.0f)) {
                        m_new = m_blk;
                    } else if (m_blk > m_new + AW_LAZY) {
                        alpha_o = exp(m_new - m_blk);
                        m_new = m_blk;
                    }
                }
                m_row[ri] = m_new;
                l_row[ri] *= alpha_o;
                if (grp == g) {
                    m_ref = m_new;
                    alpha_lane = alpha_o;
                }
            }
            float w = isfinite(score) ? exp(score - m_ref) : 0.0f;
            for (uint g = 0u; g < GP; ++g) {
                l_row[ps * GP + g] += simd_sum((grp == g) ? w : 0.0f);
            }
            if (grp < GP) {
                sP[qr * BK + key] = half(w);
                if (key == 0u) {
                    sAlpha[qr] = alpha_lane;
                }
            }
        }
        attn_wide_stage<HD, BK, NTHR>(v_cache, sV, p, kb, count, kv_head, kv_stride, tid);
        if (kb + BK < tile_k_end) {
            attn_wide_stage<HD, BK, NTHR>(k_cache, sK, p, kb + BK, min(BK, tile_k_end - kb - BK), kv_head, kv_stride, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3.
        float row_alpha = sAlpha[sg_m * 8u + (lane & 7u)];
        if (simd_any(row_alpha != 1.0f)) {
            for (uint d = 0u; d < D_TILES; ++d) {
                simdgroup_store(O_reg[d], sS_own, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    sS_own[idx] *= sAlpha[sg_m * 8u + (idx >> 3)];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(O_reg[d], sS_own, 8);
            }
        }
        for (uint j = 0u; j < K_TILES; ++j) {
            simdgroup_half8x8 P_tile;
            simdgroup_load(P_tile, sP + (sg_m * 8u) * BK + j * 8u, BK);
            for (uint d = 0u; d < D_TILES; ++d) {
                simdgroup_half8x8 V_tile;
                simdgroup_load(V_tile, sV + (j * 8u) * HD + sg_d * D_SLICE + d * 8u, HD);
                simdgroup_multiply_accumulate(O_reg[d], P_tile, V_tile, O_reg[d]);
            }
        }
    }

    if (lane == 0u) {
        for (uint r = 0u; r < RPS; ++r) {
            sInvL[sgid * RPS + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The output goes through the K and V regions, which nobody reads any more.
    constexpr uint OUT_COLS_PASS = (BK * HD) / (NSG * 8u);
    constexpr uint OUT_PASSES = D_SLICE / OUT_COLS_PASS;
    constexpr uint OUT_TILES_PASS = OUT_COLS_PASS / 8u;
    threadgroup float* sOut_sg = (threadgroup float*)sMem + sgid * (8u * OUT_COLS_PASS);
    for (uint pass_d = 0u; pass_d < OUT_PASSES; ++pass_d) {
        for (uint sub = 0u; sub < OUT_TILES_PASS; ++sub) {
            simdgroup_store(O_reg[pass_d * OUT_TILES_PASS + sub], sOut_sg + sub * 8u, OUT_COLS_PASS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint n_col4 = OUT_COLS_PASS >> 2;
        constexpr uint total_out4 = 8u * n_col4;
        for (uint step4 = lane; step4 < total_out4; step4 += 32u) {
            uint r_in_8 = step4 / n_col4;
            uint c4 = (step4 - r_in_8 * n_col4) * 4u;
            uint qr = sg_m * 8u + r_in_8;
            uint local_t = qr / gqa_ratio;
            uint local_h = qr - local_t * gqa_ratio;
            uint t = t_base + local_t;
            if (t < p.n_tok) {
                uint q_head = kv_head * gqa_ratio + local_h;
                float4 ov = *(threadgroup float4*)(sOut_sg + r_in_8 * OUT_COLS_PASS + c4);
                float inv_l = sInvL[qr];
                uint out_col = sg_d * D_SLICE + pass_d * OUT_COLS_PASS + c4;
                *(device float4*)(out_final + (t * p.n_q_heads + q_head) * HD + out_col) = ov * inv_l;
            }
        }
        if (pass_d + 1u < OUT_PASSES) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define ATTN_WIDE_KERNEL(NAME, HD, BK, SGM, SGD) \
kernel void NAME( \
    device const float* q      [[buffer(0)]], \
    device const half* k_cache [[buffer(1)]], \
    device const half* v_cache [[buffer(2)]], \
    device float* out_final    [[buffer(3)]], \
    constant AttnParams& p     [[buffer(4)]], \
    threadgroup half* sMem     [[threadgroup(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid   [[thread_index_in_threadgroup]], \
    uint sgid  [[simdgroup_index_in_threadgroup]], \
    uint lane  [[thread_index_in_simdgroup]]) \
{ \
    attn_prefill_wide_impl<HD, BK, SGM, SGD>(q, k_cache, v_cache, out_final, p, sMem, tgid, tid, sgid, lane); \
}

// Grid (n_kv_heads, ceil(n_tok / (8 * SGM / gqa))), 512 threads. A simdgroup holds HD / (8 SGD)
// Q tiles and as many output tiles. 16 of each is the most that stays in registers: 32 of each
// ran at a sixth of the speed, and 1024-thread threadgroups did not run at all.
// Threadgroup memory in halfs: 2 BK HD + (2 SGD + 1) * 8 SGM BK + 32 SGM.
ATTN_WIDE_KERNEL(attn_prefill_wide_256_q64, 256u, 16u, 8u, 2u) // 27,136 B
ATTN_WIDE_KERNEL(attn_prefill_wide_512_q32, 512u, 8u,  4u, 4u) // 21,248 B
