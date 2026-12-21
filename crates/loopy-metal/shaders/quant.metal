// High-occupancy vectorized SIMD-group quantization primitives for Apple Silicon.
// Expects common.metal prepended at compile time.

inline void dequant_block_q4_0_elem(device const uchar* blk, uint idx, thread float& out) {
    device const ushort* u = (device const ushort*)blk;
    float d = float(as_type<half>(u[0]));
    uchar q = blk[2u + (idx & 15u)];
    uint nib = (idx < 16u) ? (q & 0x0Fu) : (q >> 4);
    out = float(int(nib) - 8) * d;
}

inline void dequant_block_q8_0_elem(device const uchar* blk, uint idx, thread float& out) {
    device const ushort* u = (device const ushort*)blk;
    float d = float(as_type<half>(u[0]));
    char q = as_type<char>(blk[2u + idx]);
    out = float(q) * d;
}

inline void get_scale_min_k4(uint j, device const uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4u) {
        d = q[j] & 63u;
        m = q[j + 4u] & 63u;
    } else {
        d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4);
        m = (q[j + 4u] >> 4)   | ((q[j] >> 6) << 4);
    }
}

// ============================================================================
// Single-token high-bandwidth SIMD-group dot product (2 rows per simdgroup)
// ============================================================================

template <typename XPtr>
inline float2 dot_2rows_q4_0_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    uint n_blocks = n_cols >> 5;
    uint b_grp = lane >> 2; // 0..7 (8 blocks in flight across 32 threads)
    uint sub = lane & 3u;   // 0..3 (4 bytes = 8 elems per thread)

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = b_grp; b < n_blocks; b += 8u) {
        auto xp = x + (b << 5) + (sub << 2);
        float4 xa = load_f4(xp);
        float4 xb = load_f4(xp + 16u);
        float4 xs = xa + xb;
        float sum_x = xs.x + xs.y + xs.z + xs.w;

        {
            device const ushort* u0 = (device const ushort*)(row0 + b * 18u);
            half d0 = as_type<half>(u0[0]);
            uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
            float4 lo0 = float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu);
            float4 hi0 = float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu);
            acc0 += float(d0) * (metal::dot(lo0, xa) + metal::dot(hi0, xb) - 8.0f * sum_x);
        }
        {
            device const ushort* u1 = (device const ushort*)(row1 + b * 18u);
            half d1 = as_type<half>(u1[0]);
            uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16);
            float4 lo1 = float4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu);
            float4 hi1 = float4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu);
            acc1 += float(d1) * (metal::dot(lo1, xa) + metal::dot(hi1, xb) - 8.0f * sum_x);
        }
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

template <typename XPtr>
inline float2 dot_2rows_q8_0_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    uint n_blocks = n_cols >> 5;
    uint b_grp = lane >> 2;
    uint sub = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = b_grp; b < n_blocks; b += 8u) {
        auto xp = x + (b << 5) + (sub << 3);
        float4 x0 = load_f4(xp);
        float4 x1 = load_f4(xp + 4u);

        {
            device const ushort* u0 = (device const ushort*)(row0 + b * 34u);
            half d0 = as_type<half>(u0[0]);
            uint qoff = 1u + 4u * sub;
            char2 c0 = as_type<char2>(u0[qoff + 0u]);
            char2 c1 = as_type<char2>(u0[qoff + 1u]);
            char2 c2 = as_type<char2>(u0[qoff + 2u]);
            char2 c3 = as_type<char2>(u0[qoff + 3u]);
            float4 fq0 = float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y));
            float4 fq1 = float4(float(c2.x), float(c2.y), float(c3.x), float(c3.y));
            acc0 += float(d0) * (metal::dot(fq0, x0) + metal::dot(fq1, x1));
        }
        {
            device const ushort* u1 = (device const ushort*)(row1 + b * 34u);
            half d1 = as_type<half>(u1[0]);
            uint qoff = 1u + 4u * sub;
            char2 c0 = as_type<char2>(u1[qoff + 0u]);
            char2 c1 = as_type<char2>(u1[qoff + 1u]);
            char2 c2 = as_type<char2>(u1[qoff + 2u]);
            char2 c3 = as_type<char2>(u1[qoff + 3u]);
            float4 fq0 = float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y));
            float4 fq1 = float4(float(c2.x), float(c2.y), float(c3.x), float(c3.y));
            acc1 += float(d1) * (metal::dot(fq0, x0) + metal::dot(fq1, x1));
        }
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

template <typename XPtr>
inline float2 dot_2rows_q4_k_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    uint n_blocks = n_cols >> 8; // / 256
    uint b_grp = lane >> 4;       // 0 or 1 (2 blocks in flight)
    uint sub = lane & 15u;        // 0..15
    uint chunk = sub >> 2;        // 0..3 (64-elem chunk)
    uint l_grp = sub & 3u;        // 0..3 -> 8 bytes of qs (l = l_grp*8 .. +7)
    uint is0 = chunk << 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = b_grp; b < n_blocks; b += 2u) {
        auto xp = x + b * 256u + chunk * 64u + l_grp * 8u;
        float4 x0 = load_f4(xp);
        float4 x1 = load_f4(xp + 4u);
        float4 x2 = load_f4(xp + 32u);
        float4 x3 = load_f4(xp + 36u);
        float4 s_lo = x0 + x1;
        float4 s_hi = x2 + x3;
        float sum_lo = s_lo.x + s_lo.y + s_lo.z + s_lo.w;
        float sum_hi = s_hi.x + s_hi.y + s_hi.z + s_hi.w;
        uint q_byte_off = 16u + chunk * 32u + l_grp * 8u;

        {
            device const uchar* blk = row0 + b * 144u;
            float d = float(as_type<half>(*(device const ushort*)(blk)));
            float dmin = float(as_type<half>(*(device const ushort*)(blk + 2u)));
            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(is0, blk + 4u, sc0, m0);
            get_scale_min_k4(is0 + 1u, blk + 4u, sc1, m1);

            device const ushort* qsp = (device const ushort*)(blk + q_byte_off);
            uint v0 = uint(qsp[0]) | (uint(qsp[1]) << 16);
            uint v1 = uint(qsp[2]) | (uint(qsp[3]) << 16);
            float4 lo0 = float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu);
            float4 lo1 = float4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu);
            float4 hi0 = float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu);
            float4 hi1 = float4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu);

            float d_lo = d * float(sc0);
            float d_hi = d * float(sc1);
            float dm_lo = dmin * float(m0);
            float dm_hi = dmin * float(m1);
            acc0 += d_lo * (metal::dot(lo0, x0) + metal::dot(lo1, x1)) - dm_lo * sum_lo
                  + d_hi * (metal::dot(hi0, x2) + metal::dot(hi1, x3)) - dm_hi * sum_hi;
        }
        if (has_row1) {
            device const uchar* blk = row1 + b * 144u;
            float d = float(as_type<half>(*(device const ushort*)(blk)));
            float dmin = float(as_type<half>(*(device const ushort*)(blk + 2u)));
            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(is0, blk + 4u, sc0, m0);
            get_scale_min_k4(is0 + 1u, blk + 4u, sc1, m1);

            device const ushort* qsp = (device const ushort*)(blk + q_byte_off);
            uint v0 = uint(qsp[0]) | (uint(qsp[1]) << 16);
            uint v1 = uint(qsp[2]) | (uint(qsp[3]) << 16);
            float4 lo0 = float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu);
            float4 lo1 = float4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu);
            float4 hi0 = float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu);
            float4 hi1 = float4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu);

            float d_lo = d * float(sc0);
            float d_hi = d * float(sc1);
            float dm_lo = dmin * float(m0);
            float dm_hi = dmin * float(m1);
            acc1 += d_lo * (metal::dot(lo0, x0) + metal::dot(lo1, x1)) - dm_lo * sum_lo
                  + d_hi * (metal::dot(hi0, x2) + metal::dot(hi1, x3)) - dm_hi * sum_hi;
        }
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

template <typename XPtr>
inline float2 dot_2rows_q6_k_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    uint n_blocks = n_cols >> 8; // / 256
    uint b_grp = lane >> 4;       // 0 or 1
    uint sub = lane & 15u;        // 0..15
    uint h = sub >> 3;            // 0 or 1 (which 128-elem half)
    uint l_grp = sub & 7u;        // 0..7 (4 values of l)
    uint is = l_grp >> 2;         // 0 or 1

    uint ql_off = h * 64u + l_grp * 4u;
    uint qh_off = 128u + h * 32u + l_grp * 4u;
    uint sc_off = 192u + h * 8u + is;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = b_grp; b < n_blocks; b += 2u) {
        auto xp = x + b * 256u + h * 128u + l_grp * 4u;
        float4 x0 = load_f4(xp);
        float4 x1 = load_f4(xp + 32u);
        float4 x2 = load_f4(xp + 64u);
        float4 x3 = load_f4(xp + 96u);

        {
            device const uchar* blk = row0 + b * 210u;
            half d = as_type<half>(*(device const ushort*)(blk + 208u));
            uint qla = load_u32_from_u16((device const ushort*)(blk + ql_off));
            uint qlb = load_u32_from_u16((device const ushort*)(blk + ql_off + 32u));
            uint qhv = load_u32_from_u16((device const ushort*)(blk + qh_off));
            float s0 = float(as_type<char>(blk[sc_off + 0u]));
            float s1 = float(as_type<char>(blk[sc_off + 2u]));
            float s2 = float(as_type<char>(blk[sc_off + 4u]));
            float s3 = float(as_type<char>(blk[sc_off + 6u]));

            float4 fq0 = float4(uint4(
                (qla & 0x0Fu) | ((qhv & 0x03u) << 4),
                ((qla >> 8) & 0x0Fu) | (((qhv >> 8) & 0x03u) << 4),
                ((qla >> 16) & 0x0Fu) | (((qhv >> 16) & 0x03u) << 4),
                ((qla >> 24) & 0x0Fu) | (((qhv >> 24) & 0x03u) << 4))) - 32.0f;
            float4 fq1 = float4(uint4(
                (qlb & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4),
                ((qlb >> 8) & 0x0Fu) | (((qhv >> 10) & 0x03u) << 4),
                ((qlb >> 16) & 0x0Fu) | (((qhv >> 18) & 0x03u) << 4),
                ((qlb >> 24) & 0x0Fu) | (((qhv >> 26) & 0x03u) << 4))) - 32.0f;
            float4 fq2 = float4(uint4(
                ((qla >> 4) & 0x0Fu) | (((qhv >> 4) & 0x03u) << 4),
                ((qla >> 12) & 0x0Fu) | (((qhv >> 12) & 0x03u) << 4),
                ((qla >> 20) & 0x0Fu) | (((qhv >> 20) & 0x03u) << 4),
                ((qla >> 28) & 0x0Fu) | (((qhv >> 28) & 0x03u) << 4))) - 32.0f;
            float4 fq3 = float4(uint4(
                ((qlb >> 4) & 0x0Fu) | (((qhv >> 6) & 0x03u) << 4),
                ((qlb >> 12) & 0x0Fu) | (((qhv >> 14) & 0x03u) << 4),
                ((qlb >> 20) & 0x0Fu) | (((qhv >> 22) & 0x03u) << 4),
                ((qlb >> 28) & 0x0Fu) | (((qhv >> 30) & 0x03u) << 4))) - 32.0f;

            acc0 += float(d) * (s0 * metal::dot(fq0, x0) + s1 * metal::dot(fq1, x1) + s2 * metal::dot(fq2, x2) + s3 * metal::dot(fq3, x3));
        }
        {
            device const uchar* blk = row1 + b * 210u;
            half d = as_type<half>(*(device const ushort*)(blk + 208u));
            uint qla = load_u32_from_u16((device const ushort*)(blk + ql_off));
            uint qlb = load_u32_from_u16((device const ushort*)(blk + ql_off + 32u));
            uint qhv = load_u32_from_u16((device const ushort*)(blk + qh_off));
            float s0 = float(as_type<char>(blk[sc_off + 0u]));
            float s1 = float(as_type<char>(blk[sc_off + 2u]));
            float s2 = float(as_type<char>(blk[sc_off + 4u]));
            float s3 = float(as_type<char>(blk[sc_off + 6u]));

            float4 fq0 = float4(uint4(
                (qla & 0x0Fu) | ((qhv & 0x03u) << 4),
                ((qla >> 8) & 0x0Fu) | (((qhv >> 8) & 0x03u) << 4),
                ((qla >> 16) & 0x0Fu) | (((qhv >> 16) & 0x03u) << 4),
                ((qla >> 24) & 0x0Fu) | (((qhv >> 24) & 0x03u) << 4))) - 32.0f;
            float4 fq1 = float4(uint4(
                (qlb & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4),
                ((qlb >> 8) & 0x0Fu) | (((qhv >> 10) & 0x03u) << 4),
                ((qlb >> 16) & 0x0Fu) | (((qhv >> 18) & 0x03u) << 4),
                ((qlb >> 24) & 0x0Fu) | (((qhv >> 26) & 0x03u) << 4))) - 32.0f;
            float4 fq2 = float4(uint4(
                ((qla >> 4) & 0x0Fu) | (((qhv >> 4) & 0x03u) << 4),
                ((qla >> 12) & 0x0Fu) | (((qhv >> 12) & 0x03u) << 4),
                ((qla >> 20) & 0x0Fu) | (((qhv >> 20) & 0x03u) << 4),
                ((qla >> 28) & 0x0Fu) | (((qhv >> 28) & 0x03u) << 4))) - 32.0f;
            float4 fq3 = float4(uint4(
                ((qlb >> 4) & 0x0Fu) | (((qhv >> 6) & 0x03u) << 4),
                ((qlb >> 12) & 0x0Fu) | (((qhv >> 14) & 0x03u) << 4),
                ((qlb >> 20) & 0x0Fu) | (((qhv >> 22) & 0x03u) << 4),
                ((qlb >> 28) & 0x0Fu) | (((qhv >> 30) & 0x03u) << 4))) - 32.0f;

            acc1 += float(d) * (s0 * metal::dot(fq0, x0) + s1 * metal::dot(fq1, x1) + s2 * metal::dot(fq2, x2) + s3 * metal::dot(fq3, x3));
        }
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

inline void dequant_q2_k_lane(
    device const uchar* blk,
    uint q_off,
    uint sc_base,
    thread float4& fq0,
    thread float4& fq1,
    thread float4& fq2,
    thread float4& fq3)
{
    float d = float(as_type<half>(*(device const ushort*)(blk + 80u)));
    float dmin = float(as_type<half>(*(device const ushort*)(blk + 82u)));
    uint qv = load_u32_from_u16((device const ushort*)(blk + q_off));
    uchar sc0 = blk[sc_base + 0u];
    uchar sc1 = blk[sc_base + 2u];
    uchar sc2 = blk[sc_base + 4u];
    uchar sc3 = blk[sc_base + 6u];

    float4 dl = d * float4(sc0 & 0xFu, sc1 & 0xFu, sc2 & 0xFu, sc3 & 0xFu);
    float4 ml = dmin * float4(sc0 >> 4, sc1 >> 4, sc2 >> 4, sc3 >> 4);
    fq0 = metal::fma(float4(uint4(qv & 3u, (qv >> 8) & 3u, (qv >> 16) & 3u, (qv >> 24) & 3u)), dl.x, -ml.x);
    fq1 = metal::fma(float4(uint4((qv >> 2) & 3u, (qv >> 10) & 3u, (qv >> 18) & 3u, (qv >> 26) & 3u)), dl.y, -ml.y);
    fq2 = metal::fma(float4(uint4((qv >> 4) & 3u, (qv >> 12) & 3u, (qv >> 20) & 3u, (qv >> 28) & 3u)), dl.z, -ml.z);
    fq3 = metal::fma(float4(uint4((qv >> 6) & 3u, (qv >> 14) & 3u, (qv >> 22) & 3u, (qv >> 30) & 3u)), dl.w, -ml.w);
}

inline float dot_q2_k_lane(
    device const uchar* blk,
    uint q_off,
    uint sc_h_off,
    uint is_hi,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3,
    float4 sx)
{
    float d = float(as_type<half>(*(device const ushort*)(blk + 80u)));
    float dmin = float(as_type<half>(*(device const ushort*)(blk + 82u)));
    uint qv = load_u32_from_u16((device const ushort*)(blk + q_off));
    uint sc02 = load_u32_from_u16((device const ushort*)(blk + sc_h_off));
    uint sc46 = load_u32_from_u16((device const ushort*)(blk + sc_h_off + 4u));
    uint sc_sh0 = is_hi * 8u;
    uint sc_sh1 = 16u + sc_sh0;
    uchar sc0 = uchar((sc02 >> sc_sh0) & 0xFFu);
    uchar sc1 = uchar((sc02 >> sc_sh1) & 0xFFu);
    uchar sc2 = uchar((sc46 >> sc_sh0) & 0xFFu);
    uchar sc3 = uchar((sc46 >> sc_sh1) & 0xFFu);

    float4 q0 = float4(qv & 3u, (qv >> 8) & 3u, (qv >> 16) & 3u, (qv >> 24) & 3u);
    float4 q1 = float4((qv >> 2) & 3u, (qv >> 10) & 3u, (qv >> 18) & 3u, (qv >> 26) & 3u);
    float4 q2 = float4((qv >> 4) & 3u, (qv >> 12) & 3u, (qv >> 20) & 3u, (qv >> 28) & 3u);
    float4 q3 = float4((qv >> 6) & 3u, (qv >> 14) & 3u, (qv >> 22) & 3u, (qv >> 30) & 3u);

    float4 dl = d * float4(sc0 & 0xFu, sc1 & 0xFu, sc2 & 0xFu, sc3 & 0xFu);
    float4 ml = dmin * float4(sc0 >> 4, sc1 >> 4, sc2 >> 4, sc3 >> 4);
    return dl.x * metal::dot(q0, x0) + dl.y * metal::dot(q1, x1)
         + dl.z * metal::dot(q2, x2) + dl.w * metal::dot(q3, x3)
         - metal::dot(ml, sx);
}

template <typename XPtr>
inline float2 dot_2rows_q2_k_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    uint n_blocks = n_cols >> 8;
    uint b_grp = lane >> 4;
    uint h = (lane >> 3) & 1u;
    uint is_hi = (lane >> 2) & 1u;
    uint q_quad = lane & 3u;
    uint q_off = 16u + h * 32u + is_hi * 16u + q_quad * 4u;
    uint sc_h_off = h * 8u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = b_grp; b < n_blocks; b += 2u) {
        auto xp = x + b * 256u + h * 128u + is_hi * 16u + q_quad * 4u;
        float4 x0 = load_f4(xp);
        float4 x1 = load_f4(xp + 32u);
        float4 x2 = load_f4(xp + 64u);
        float4 x3 = load_f4(xp + 96u);
        float4 sx = float4(
            x0.x + x0.y + x0.z + x0.w,
            x1.x + x1.y + x1.z + x1.w,
            x2.x + x2.y + x2.z + x2.w,
            x3.x + x3.y + x3.z + x3.w);

        acc0 += dot_q2_k_lane(row0 + b * 84u, q_off, sc_h_off, is_hi, x0, x1, x2, x3, sx);
        if (has_row1) {
            acc1 += dot_q2_k_lane(row1 + b * 84u, q_off, sc_h_off, is_hi, x0, x1, x2, x3, sx);
        }
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

inline void dequant_q3_k_lane(
    device const uchar* blk,
    uint h,
    uint is_hi,
    uint q_quad,
    thread float4& fq0,
    thread float4& fq1,
    thread float4& fq2,
    thread float4& fq3)
{
    uint l_off = is_hi * 16u + q_quad * 4u;
    float d_all = float(as_type<half>(*(device const ushort*)(blk + 108u)));
    uint a0 = load_u32_from_u16((device const ushort*)(blk + 96u));
    uint a1 = load_u32_from_u16((device const ushort*)(blk + 100u));
    uint tmp = load_u32_from_u16((device const ushort*)(blk + 104u));
    uint sh_a = h * 4u;
    uint w02 = ((a0 >> sh_a) & 0x0F0F0F0Fu) | (((tmp >> sh_a) & 0x03030303u) << 4);
    uint w13 = ((a1 >> sh_a) & 0x0F0F0F0Fu) | (((tmp >> (sh_a + 2u)) & 0x03030303u) << 4);
    uint sc_sh0 = is_hi * 8u;
    uint sc_sh1 = 16u + is_hi * 8u;
    float s0 = d_all * float(int((w02 >> sc_sh0) & 0x3Fu) - 32);
    float s1 = d_all * float(int((w02 >> sc_sh1) & 0x3Fu) - 32);
    float s2 = d_all * float(int((w13 >> sc_sh0) & 0x3Fu) - 32);
    float s3 = d_all * float(int((w13 >> sc_sh1) & 0x3Fu) - 32);

    uint hm = load_u32_from_u16((device const ushort*)(blk + l_off));
    uint qv = load_u32_from_u16((device const ushort*)(blk + 32u + h * 32u + l_off));
    uint hm_sh = hm >> (h * 4u);

    #define Q3K_EXTRACT(g_idx, s_val, out_fq) \
        { \
            uint qsh = qv >> ((g_idx) * 2u); \
            uint h4 = ((hm_sh >> (g_idx)) & 0x01010101u) << 2; \
            int4 iv = int4(uint4( \
                (qsh & 3u) | (h4 & 4u), \
                ((qsh >> 8) & 3u) | ((h4 >> 8) & 4u), \
                ((qsh >> 16) & 3u) | ((h4 >> 16) & 4u), \
                ((qsh >> 24) & 3u) | ((h4 >> 24) & 4u))) - 4; \
            out_fq = float4(iv) * (s_val); \
        }
    Q3K_EXTRACT(0u, s0, fq0)
    Q3K_EXTRACT(1u, s1, fq1)
    Q3K_EXTRACT(2u, s2, fq2)
    Q3K_EXTRACT(3u, s3, fq3)
    #undef Q3K_EXTRACT
}

template <typename XPtr>
inline float2 dot_2rows_q3_k_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    uint n_blocks = n_cols >> 8;
    uint b_grp = lane >> 4;
    uint h = (lane >> 3) & 1u;
    uint is_hi = (lane >> 2) & 1u;
    uint q_quad = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = b_grp; b < n_blocks; b += 2u) {
        auto xp = x + b * 256u + h * 128u + is_hi * 16u + q_quad * 4u;
        float4 x0 = load_f4(xp);
        float4 x1 = load_f4(xp + 32u);
        float4 x2 = load_f4(xp + 64u);
        float4 x3 = load_f4(xp + 96u);

        float4 fq0, fq1, fq2, fq3;
        dequant_q3_k_lane(row0 + b * 110u, h, is_hi, q_quad, fq0, fq1, fq2, fq3);
        acc0 += metal::dot(fq0, x0) + metal::dot(fq1, x1) + metal::dot(fq2, x2) + metal::dot(fq3, x3);

        if (has_row1) {
            dequant_q3_k_lane(row1 + b * 110u, h, is_hi, q_quad, fq0, fq1, fq2, fq3);
            acc1 += metal::dot(fq0, x0) + metal::dot(fq1, x1) + metal::dot(fq2, x2) + metal::dot(fq3, x3);
        }
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

template <typename XPtr>
inline float2 dot_2rows_f16_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    device const half* h0 = (device const half*)row0;
    device const half* h1 = (device const half*)row1;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint vec_cols = n_cols & ~3u;
    for (uint i = lane * 4u; i < vec_cols; i += 128u) {
        float4 xv = load_f4(x + i);
        float4 w0 = float4(*(device const half4*)(h0 + i));
        acc0 += metal::dot(w0, xv);
        if (has_row1) {
            float4 w1 = float4(*(device const half4*)(h1 + i));
            acc1 += metal::dot(w1, xv);
        }
    }
    for (uint i = vec_cols + lane; i < n_cols; i += 32u) {
        float xv = x[i];
        acc0 += float(h0[i]) * xv;
        if (has_row1) acc1 += float(h1[i]) * xv;
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

template <typename XPtr>
inline float2 dot_2rows_bf16_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    device const ushort* b0 = (device const ushort*)row0;
    device const ushort* b1 = (device const ushort*)row1;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint vec_cols = n_cols & ~3u;
    for (uint i = lane * 4u; i < vec_cols; i += 128u) {
        float4 xv = load_f4(x + i);
        ushort4 u0 = *(device const ushort4*)(b0 + i);
        float4 w0 = float4(bf16_to_float(u0.x), bf16_to_float(u0.y), bf16_to_float(u0.z), bf16_to_float(u0.w));
        acc0 += metal::dot(w0, xv);
        if (has_row1) {
            ushort4 u1 = *(device const ushort4*)(b1 + i);
            float4 w1 = float4(bf16_to_float(u1.x), bf16_to_float(u1.y), bf16_to_float(u1.z), bf16_to_float(u1.w));
            acc1 += metal::dot(w1, xv);
        }
    }
    for (uint i = vec_cols + lane; i < n_cols; i += 32u) {
        float xv = x[i];
        acc0 += bf16_to_float(b0[i]) * xv;
        if (has_row1) acc1 += bf16_to_float(b1[i]) * xv;
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

template <typename XPtr>
inline float2 dot_2rows_f32_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    device const float* f0 = (device const float*)row0;
    device const float* f1 = (device const float*)row1;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint vec_cols = n_cols & ~3u;
    for (uint i = lane * 4u; i < vec_cols; i += 128u) {
        float4 xv = load_f4(x + i);
        float4 w0 = *(device const float4*)(f0 + i);
        acc0 += metal::dot(w0, xv);
        if (has_row1) {
            float4 w1 = *(device const float4*)(f1 + i);
            acc1 += metal::dot(w1, xv);
        }
    }
    for (uint i = vec_cols + lane; i < n_cols; i += 32u) {
        float xv = x[i];
        acc0 += f0[i] * xv;
        if (has_row1) acc1 += f1[i] * xv;
    }
    return float2(simd_sum(acc0), has_row1 ? simd_sum(acc1) : 0.0f);
}

template <typename XPtr>
inline float2 dot_2rows_dispatch_sg(
    uint qtype,
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    XPtr x,
    uint n_cols,
    uint lane)
{
    switch (qtype) {
        case GGML_TYPE_Q4_0: return dot_2rows_q4_0_sg(row0, row1, has_row1, x, n_cols, lane);
        case GGML_TYPE_Q8_0: return dot_2rows_q8_0_sg(row0, row1, has_row1, x, n_cols, lane);
        case GGML_TYPE_Q2_K: return dot_2rows_q2_k_sg(row0, row1, has_row1, x, n_cols, lane);
        case GGML_TYPE_Q3_K: return dot_2rows_q3_k_sg(row0, row1, has_row1, x, n_cols, lane);
        case GGML_TYPE_Q4_K: return dot_2rows_q4_k_sg(row0, row1, has_row1, x, n_cols, lane);
        case GGML_TYPE_Q6_K: return dot_2rows_q6_k_sg(row0, row1, has_row1, x, n_cols, lane);
        case GGML_TYPE_F16:  return dot_2rows_f16_sg(row0, row1, has_row1, x, n_cols, lane);
        case GGML_TYPE_BF16: return dot_2rows_bf16_sg(row0, row1, has_row1, x, n_cols, lane);
        default:             return dot_2rows_f32_sg(row0, row1, has_row1, x, n_cols, lane);
    }
}

// Multi-token dot product for 2 rows across FC_N_TOK (2..8) tokens, reading weight blocks ONCE.
// Unrolled via FC_N_TOK function constant so accumulators stay 100% in registers with zero array spill.
inline void dot_2rows_ntok_q4_0_sg(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_cols,
    uint lane,
    thread float4& out0A,
    thread float4& out0B,
    thread float4& out1A,
    thread float4& out1B)
{
    uint n_blocks = n_cols >> 5;
    uint b_grp = lane >> 2;
    uint sub = lane & 3u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);

    if (FC_N_TOK <= 4u) {
        for (uint b = b_grp; b < n_blocks; b += 8u) {
            device const ushort* u0 = (device const ushort*)(row0 + b * 18u);
            float d0 = float(as_type<half>(u0[0]));
            uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
            half4 hlo0 = half4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu) - 8.0h;
            half4 hhi0 = half4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu) - 8.0h;

            device const ushort* u1 = (device const ushort*)(row1 + b * 18u);
            float d1 = float(as_type<half>(u1[0]));
            uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16);
            half4 hlo1 = half4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu) - 8.0h;
            half4 hhi1 = half4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu) - 8.0h;

            float4 lo0 = float4(hlo0) * d0, hi0 = float4(hhi0) * d0;
            float4 lo1 = float4(hlo1) * d1, hi1 = float4(hhi1) * d1;
            uint x_off = (b << 5) + (sub << 2);
            #define ACC4_Q4(t, comp) \
                if (FC_N_TOK > t) { \
                    device const float* xp = x + t * n_cols + x_off; \
                    float4 xa = *(device const float4*)xp; \
                    float4 xb = *(device const float4*)(xp + 16u); \
                    a0.comp += metal::dot(lo0, xa) + metal::dot(hi0, xb); \
                    a1.comp += metal::dot(lo1, xa) + metal::dot(hi1, xb); \
                }
            ACC4_Q4(0u, x);
            ACC4_Q4(1u, y);
            ACC4_Q4(2u, z);
            ACC4_Q4(3u, w);
            #undef ACC4_Q4
        }
        out0A = simd_sum(a0);
        out1A = simd_sum(a1);
        out0B = float4(0.0f);
        out1B = float4(0.0f);
    } else {
        float4 b0 = float4(0.0f), b1 = float4(0.0f);
        for (uint b = b_grp; b < n_blocks; b += 8u) {
            device const ushort* u0 = (device const ushort*)(row0 + b * 18u);
            float d0 = float(as_type<half>(u0[0]));
            uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
            float4 lo0 = (float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu) - 8.0f) * d0;
            float4 hi0 = (float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu) - 8.0f) * d0;

            device const ushort* u1 = (device const ushort*)(row1 + b * 18u);
            float d1 = float(as_type<half>(u1[0]));
            uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16);
            float4 lo1 = (float4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu) - 8.0f) * d1;
            float4 hi1 = (float4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu) - 8.0f) * d1;

            uint x_off = (b << 5) + (sub << 2);
            #define ACC_TOK_Q4(t, vec0, comp0, vec1, comp1) \
                if (FC_N_TOK > t) { \
                    device const float* xp = x + t * n_cols + x_off; \
                    float4 xa = *(device const float4*)xp; \
                    float4 xb = *(device const float4*)(xp + 16u); \
                    vec0.comp0 += metal::dot(lo0, xa) + metal::dot(hi0, xb); \
                    vec1.comp1 += metal::dot(lo1, xa) + metal::dot(hi1, xb); \
                }
            ACC_TOK_Q4(0u, a0, x, a1, x);
            ACC_TOK_Q4(1u, a0, y, a1, y);
            ACC_TOK_Q4(2u, a0, z, a1, z);
            ACC_TOK_Q4(3u, a0, w, a1, w);
            ACC_TOK_Q4(4u, b0, x, b1, x);
            ACC_TOK_Q4(5u, b0, y, b1, y);
            ACC_TOK_Q4(6u, b0, z, b1, z);
            ACC_TOK_Q4(7u, b0, w, b1, w);
            #undef ACC_TOK_Q4
        }
        out0A = simd_sum(a0);
        out1A = simd_sum(a1);
        out0B = simd_sum(b0);
        out1B = simd_sum(b1);
    }
}

inline void dot_2rows_ntok_q8_0_sg(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_cols,
    uint lane,
    thread float4& out0A,
    thread float4& out0B,
    thread float4& out1A,
    thread float4& out1B)
{
    uint n_blocks = n_cols >> 5;
    uint b_grp = lane >> 2;
    uint sub = lane & 3u;
    float4 a0 = float4(0.0f), b0 = float4(0.0f);
    float4 a1 = float4(0.0f), b1 = float4(0.0f);

    for (uint b = b_grp; b < n_blocks; b += 8u) {
        uint qoff = 1u + 4u * sub;
        device const ushort* u0 = (device const ushort*)(row0 + b * 34u);
        float d0 = float(as_type<half>(u0[0]));
        char2 c00 = as_type<char2>(u0[qoff + 0u]); char2 c01 = as_type<char2>(u0[qoff + 1u]);
        char2 c02 = as_type<char2>(u0[qoff + 2u]); char2 c03 = as_type<char2>(u0[qoff + 3u]);
        float4 q0a = float4(c00.x, c00.y, c01.x, c01.y) * d0;
        float4 q0b = float4(c02.x, c02.y, c03.x, c03.y) * d0;

        device const ushort* u1 = (device const ushort*)(row1 + b * 34u);
        float d1 = float(as_type<half>(u1[0]));
        char2 c10 = as_type<char2>(u1[qoff + 0u]); char2 c11 = as_type<char2>(u1[qoff + 1u]);
        char2 c12 = as_type<char2>(u1[qoff + 2u]); char2 c13 = as_type<char2>(u1[qoff + 3u]);
        float4 q1a = float4(c10.x, c10.y, c11.x, c11.y) * d1;
        float4 q1b = float4(c12.x, c12.y, c13.x, c13.y) * d1;

        uint x_off = (b << 5) + (sub << 3);
        #define ACC_TOK_Q8(t, vec0, comp0, vec1, comp1) \
            if (FC_N_TOK > t) { \
                device const float* xp = x + t * n_cols + x_off; \
                float4 xa = *(device const float4*)xp; \
                float4 xb = *(device const float4*)(xp + 4u); \
                vec0.comp0 += metal::dot(q0a, xa) + metal::dot(q0b, xb); \
                vec1.comp1 += metal::dot(q1a, xa) + metal::dot(q1b, xb); \
            }
        ACC_TOK_Q8(0u, a0, x, a1, x);
        ACC_TOK_Q8(1u, a0, y, a1, y);
        ACC_TOK_Q8(2u, a0, z, a1, z);
        ACC_TOK_Q8(3u, a0, w, a1, w);
        ACC_TOK_Q8(4u, b0, x, b1, x);
        ACC_TOK_Q8(5u, b0, y, b1, y);
        ACC_TOK_Q8(6u, b0, z, b1, z);
        ACC_TOK_Q8(7u, b0, w, b1, w);
        #undef ACC_TOK_Q8
    }
    out0A = simd_sum(a0);
    out1A = simd_sum(a1);
    out0B = (FC_N_TOK > 4u) ? simd_sum(b0) : float4(0.0f);
    out1B = (FC_N_TOK > 4u) ? simd_sum(b1) : float4(0.0f);
}

inline void dot_2rows_ntok_f32_sg(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_cols,
    uint lane,
    thread float4& out0A,
    thread float4& out0B,
    thread float4& out1A,
    thread float4& out1B)
{
    device const float* f0 = (device const float*)row0;
    device const float* f1 = (device const float*)row1;
    float4 a0 = float4(0.0f), b0 = float4(0.0f);
    float4 a1 = float4(0.0f), b1 = float4(0.0f);
    uint vec_cols = n_cols & ~3u;

    for (uint i = lane * 4u; i < vec_cols; i += 128u) {
        float4 w0 = *(device const float4*)(f0 + i);
        float4 w1 = *(device const float4*)(f1 + i);
        #define ACC_TOK_F32(t, vec0, comp0, vec1, comp1) \
            if (FC_N_TOK > t) { \
                float4 xv = *(device const float4*)(x + t * n_cols + i); \
                vec0.comp0 += metal::dot(w0, xv); \
                vec1.comp1 += metal::dot(w1, xv); \
            }
        ACC_TOK_F32(0u, a0, x, a1, x);
        ACC_TOK_F32(1u, a0, y, a1, y);
        ACC_TOK_F32(2u, a0, z, a1, z);
        ACC_TOK_F32(3u, a0, w, a1, w);
        ACC_TOK_F32(4u, b0, x, b1, x);
        ACC_TOK_F32(5u, b0, y, b1, y);
        ACC_TOK_F32(6u, b0, z, b1, z);
        ACC_TOK_F32(7u, b0, w, b1, w);
        #undef ACC_TOK_F32
    }
    for (uint i = vec_cols + lane; i < n_cols; i += 32u) {
        float w0 = f0[i];
        float w1 = f1[i];
        for (uint t = 0u; t < FC_N_TOK; ++t) {
            float xv = x[t * n_cols + i];
            if (t < 4u) { a0[t] += w0 * xv; a1[t] += w1 * xv; }
            else        { b0[t - 4u] += w0 * xv; b1[t - 4u] += w1 * xv; }
        }
    }
    out0A = simd_sum(a0);
    out1A = simd_sum(a1);
    out0B = (FC_N_TOK > 4u) ? simd_sum(b0) : float4(0.0f);
    out1B = (FC_N_TOK > 4u) ? simd_sum(b1) : float4(0.0f);
}

inline void dot_2rows_ntok_q6_k_sg(
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    device const float* x,
    uint n_cols,
    uint lane,
    thread float4& out0A,
    thread float4& out0B,
    thread float4& out1A,
    thread float4& out1B)
{
    uint n_blocks = n_cols >> 8;
    uint b_grp = lane >> 4;
    uint sub = lane & 15u;
    uint h = sub >> 3;
    uint l_grp = sub & 7u;
    uint is = l_grp >> 2;
    uint ql_off = h * 64u + l_grp * 4u;
    uint qh_off = 128u + h * 32u + l_grp * 4u;
    uint sc_off = 192u + h * 8u + is;

    float4 a0 = float4(0.0f), b0 = float4(0.0f);
    float4 a1 = float4(0.0f), b1 = float4(0.0f);

    for (uint b = b_grp; b < n_blocks; b += 2u) {
        device const uchar* blk0 = row0 + b * 210u;
        float ds00 = float(as_type<half>(*(device const ushort*)(blk0 + 208u)));
        uint qla0 = load_u32_from_u16((device const ushort*)(blk0 + ql_off));
        uint qlb0 = load_u32_from_u16((device const ushort*)(blk0 + ql_off + 32u));
        uint qhv0 = load_u32_from_u16((device const ushort*)(blk0 + qh_off));
        float4 fq00 = (float4(uint4(
            (qla0 & 0x0Fu) | ((qhv0 & 0x03u) << 4),
            ((qla0 >> 8) & 0x0Fu) | (((qhv0 >> 8) & 0x03u) << 4),
            ((qla0 >> 16) & 0x0Fu) | (((qhv0 >> 16) & 0x03u) << 4),
            ((qla0 >> 24) & 0x0Fu) | (((qhv0 >> 24) & 0x03u) << 4))) - 32.0f) * (ds00 * float(as_type<char>(blk0[sc_off + 0u])));
        float4 fq01 = (float4(uint4(
            (qlb0 & 0x0Fu) | (((qhv0 >> 2) & 0x03u) << 4),
            ((qlb0 >> 8) & 0x0Fu) | (((qhv0 >> 10) & 0x03u) << 4),
            ((qlb0 >> 16) & 0x0Fu) | (((qhv0 >> 18) & 0x03u) << 4),
            ((qlb0 >> 24) & 0x0Fu) | (((qhv0 >> 26) & 0x03u) << 4))) - 32.0f) * (ds00 * float(as_type<char>(blk0[sc_off + 2u])));
        float4 fq02 = (float4(uint4(
            ((qla0 >> 4) & 0x0Fu) | (((qhv0 >> 4) & 0x03u) << 4),
            ((qla0 >> 12) & 0x0Fu) | (((qhv0 >> 12) & 0x03u) << 4),
            ((qla0 >> 20) & 0x0Fu) | (((qhv0 >> 20) & 0x03u) << 4),
            ((qla0 >> 28) & 0x0Fu) | (((qhv0 >> 28) & 0x03u) << 4))) - 32.0f) * (ds00 * float(as_type<char>(blk0[sc_off + 4u])));
        float4 fq03 = (float4(uint4(
            ((qlb0 >> 4) & 0x0Fu) | (((qhv0 >> 6) & 0x03u) << 4),
            ((qlb0 >> 12) & 0x0Fu) | (((qhv0 >> 14) & 0x03u) << 4),
            ((qlb0 >> 20) & 0x0Fu) | (((qhv0 >> 22) & 0x03u) << 4),
            ((qlb0 >> 28) & 0x0Fu) | (((qhv0 >> 30) & 0x03u) << 4))) - 32.0f) * (ds00 * float(as_type<char>(blk0[sc_off + 6u])));

        float4 fq10 = 0.0f, fq11 = 0.0f, fq12 = 0.0f, fq13 = 0.0f;
        if (has_row1) {
            device const uchar* blk1 = row1 + b * 210u;
            float ds10 = float(as_type<half>(*(device const ushort*)(blk1 + 208u)));
            uint qla1 = load_u32_from_u16((device const ushort*)(blk1 + ql_off));
            uint qlb1 = load_u32_from_u16((device const ushort*)(blk1 + ql_off + 32u));
            uint qhv1 = load_u32_from_u16((device const ushort*)(blk1 + qh_off));
            fq10 = (float4(uint4(
                (qla1 & 0x0Fu) | ((qhv1 & 0x03u) << 4),
                ((qla1 >> 8) & 0x0Fu) | (((qhv1 >> 8) & 0x03u) << 4),
                ((qla1 >> 16) & 0x0Fu) | (((qhv1 >> 16) & 0x03u) << 4),
                ((qla1 >> 24) & 0x0Fu) | (((qhv1 >> 24) & 0x03u) << 4))) - 32.0f) * (ds10 * float(as_type<char>(blk1[sc_off + 0u])));
            fq11 = (float4(uint4(
                (qlb1 & 0x0Fu) | (((qhv1 >> 2) & 0x03u) << 4),
                ((qlb1 >> 8) & 0x0Fu) | (((qhv1 >> 10) & 0x03u) << 4),
                ((qlb1 >> 16) & 0x0Fu) | (((qhv1 >> 18) & 0x03u) << 4),
                ((qlb1 >> 24) & 0x0Fu) | (((qhv1 >> 26) & 0x03u) << 4))) - 32.0f) * (ds10 * float(as_type<char>(blk1[sc_off + 2u])));
            fq12 = (float4(uint4(
                ((qla1 >> 4) & 0x0Fu) | (((qhv1 >> 4) & 0x03u) << 4),
                ((qla1 >> 12) & 0x0Fu) | (((qhv1 >> 12) & 0x03u) << 4),
                ((qla1 >> 20) & 0x0Fu) | (((qhv1 >> 20) & 0x03u) << 4),
                ((qla1 >> 28) & 0x0Fu) | (((qhv1 >> 28) & 0x03u) << 4))) - 32.0f) * (ds10 * float(as_type<char>(blk1[sc_off + 4u])));
            fq13 = (float4(uint4(
                ((qlb1 >> 4) & 0x0Fu) | (((qhv1 >> 6) & 0x03u) << 4),
                ((qlb1 >> 12) & 0x0Fu) | (((qhv1 >> 14) & 0x03u) << 4),
                ((qlb1 >> 20) & 0x0Fu) | (((qhv1 >> 22) & 0x03u) << 4),
                ((qlb1 >> 28) & 0x0Fu) | (((qhv1 >> 30) & 0x03u) << 4))) - 32.0f) * (ds10 * float(as_type<char>(blk1[sc_off + 6u])));
        }

        uint x_elem = (b << 8) + (h << 7) + (l_grp << 2);
        #define ACC_TOK_Q6(t, vec0, comp0, vec1, comp1) \
            if (FC_N_TOK > t) { \
                device const float* xp = x + t * n_cols + x_elem; \
                float4 x0 = *(device const float4*)xp; \
                float4 x1 = *(device const float4*)(xp + 32u); \
                float4 x2 = *(device const float4*)(xp + 64u); \
                float4 x3 = *(device const float4*)(xp + 96u); \
                vec0.comp0 += metal::dot(fq00, x0) + metal::dot(fq01, x1) + metal::dot(fq02, x2) + metal::dot(fq03, x3); \
                if (has_row1) vec1.comp1 += metal::dot(fq10, x0) + metal::dot(fq11, x1) + metal::dot(fq12, x2) + metal::dot(fq13, x3); \
            }
        ACC_TOK_Q6(0u, a0, x, a1, x);
        ACC_TOK_Q6(1u, a0, y, a1, y);
        ACC_TOK_Q6(2u, a0, z, a1, z);
        ACC_TOK_Q6(3u, a0, w, a1, w);
        if (FC_N_TOK > 4u) {
            ACC_TOK_Q6(4u, b0, x, b1, x);
            ACC_TOK_Q6(5u, b0, y, b1, y);
            ACC_TOK_Q6(6u, b0, z, b1, z);
            ACC_TOK_Q6(7u, b0, w, b1, w);
        }
        #undef ACC_TOK_Q6
    }
    out0A = simd_sum(a0);
    out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
    out0B = (FC_N_TOK > 4u) ? simd_sum(b0) : float4(0.0f);
    out1B = (has_row1 && FC_N_TOK > 4u) ? simd_sum(b1) : float4(0.0f);
}

inline void dot_2rows_ntok_dispatch_sg(
    uint qtype,
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    device const float* x,
    uint n_tok,
    uint n_cols,
    uint lane,
    thread float4& out0A,
    thread float4& out0B,
    thread float4& out1A,
    thread float4& out1B)
{
    if (qtype == GGML_TYPE_Q4_0) {
        dot_2rows_ntok_q4_0_sg(row0, row1, x, n_cols, lane, out0A, out0B, out1A, out1B);
    } else if (qtype == GGML_TYPE_Q8_0) {
        dot_2rows_ntok_q8_0_sg(row0, row1, x, n_cols, lane, out0A, out0B, out1A, out1B);
    } else if (qtype == GGML_TYPE_Q6_K) {
        dot_2rows_ntok_q6_k_sg(row0, row1, has_row1, x, n_cols, lane, out0A, out0B, out1A, out1B);
    } else if (qtype == GGML_TYPE_F32) {
        dot_2rows_ntok_f32_sg(row0, row1, x, n_cols, lane, out0A, out0B, out1A, out1B);
    } else {
        float4 a0 = float4(0.0f), b0 = float4(0.0f), a1 = float4(0.0f), b1 = float4(0.0f);
        for (uint t = 0u; t < n_tok; ++t) {
            float2 res = dot_2rows_dispatch_sg(qtype, row0, row1, has_row1, x + t * n_cols, n_cols, lane);
            if (t < 4u) { a0[t] = res.x; a1[t] = res.y; }
            else        { b0[t - 4u] = res.x; b1[t - 4u] = res.y; }
        }
        out0A = a0; out0B = b0; out1A = a1; out1B = b1;
    }
}

// Multi-token (2..8) indirect dot product of 2 rows reading weight rows ONCE across cnt indexed vectors.
// Callers should handle cnt == 1 via dot_2rows_dispatch_sg directly.
template <bool ALLOW_GT4, typename SlotPtr>
inline void dot_2rows_indirect_sg(
    uint qtype,
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    device const float* x_base,
    uint x_stride,
    SlotPtr tok_slots,
    uint cnt,
    uint n_cols,
    uint lane,
    thread float4& out0A,
    thread float4& out0B,
    thread float4& out1A,
    thread float4& out1B)
{
    if (qtype == GGML_TYPE_Q4_0) {
        uint n_blocks = n_cols >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        float4 a0 = float4(0.0f), b0 = float4(0.0f);
        float4 a1 = float4(0.0f), b1 = float4(0.0f);

        #define IND_Q4_LOAD_W \
            device const ushort* u0 = (device const ushort*)(row0 + blk_i * 18u); \
            float d0 = float(as_type<half>(u0[0])); \
            float d0_8 = -8.0f * d0; \
            uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16); \
            float4 lo0 = metal::fma(float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu), d0, d0_8); \
            float4 hi0 = metal::fma(float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu), d0, d0_8); \
            float4 lo1 = float4(0.0f), hi1 = float4(0.0f); \
            if (has_row1) { \
                device const ushort* u1 = (device const ushort*)(row1 + blk_i * 18u); \
                float d1 = float(as_type<half>(u1[0])); \
                float d1_8 = -8.0f * d1; \
                uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16); \
                lo1 = metal::fma(float4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu), d1, d1_8); \
                hi1 = metal::fma(float4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu), d1, d1_8); \
            } \
            uint x_off = (blk_i << 5) + (sub << 2);

        #define IND_Q4_TAP(ts_var, acc0, comp0, acc1, comp1) \
            { \
                device const float* xp = x_base + (ts_var) * x_stride + x_off; \
                float4 xa = *(device const float4*)xp; \
                float4 xb = *(device const float4*)(xp + 16u); \
                acc0.comp0 += metal::dot(lo0, xa) + metal::dot(hi0, xb); \
                if (has_row1) acc1.comp1 += metal::dot(lo1, xa) + metal::dot(hi1, xb); \
            }

        uint ts0 = tok_slots[0];
        uint ts1 = (cnt > 1u) ? tok_slots[1] : 0u;
        uint ts2 = (cnt > 2u) ? tok_slots[2] : 0u;
        uint ts3 = (cnt > 3u) ? tok_slots[3] : 0u;

        if (cnt == 2u) {
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                IND_Q4_LOAD_W
                IND_Q4_TAP(ts0, a0, x, a1, x)
                IND_Q4_TAP(ts1, a0, y, a1, y)
            }
            out0A = simd_sum(a0);
            out0B = float4(0.0f);
            out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
            out1B = float4(0.0f);
        } else if (cnt == 3u) {
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                IND_Q4_LOAD_W
                IND_Q4_TAP(ts0, a0, x, a1, x)
                IND_Q4_TAP(ts1, a0, y, a1, y)
                IND_Q4_TAP(ts2, a0, z, a1, z)
            }
            out0A = simd_sum(a0);
            out0B = float4(0.0f);
            out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
            out1B = float4(0.0f);
        } else if (cnt == 4u || !ALLOW_GT4) {
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                IND_Q4_LOAD_W
                IND_Q4_TAP(ts0, a0, x, a1, x)
                IND_Q4_TAP(ts1, a0, y, a1, y)
                IND_Q4_TAP(ts2, a0, z, a1, z)
                IND_Q4_TAP(ts3, a0, w, a1, w)
            }
            out0A = simd_sum(a0);
            out0B = float4(0.0f);
            out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
            out1B = float4(0.0f);
        } else {
            uint ts4 = (cnt > 4u) ? tok_slots[4] : 0u;
            uint ts5 = (cnt > 5u) ? tok_slots[5] : 0u;
            uint ts6 = (cnt > 6u) ? tok_slots[6] : 0u;
            uint ts7 = (cnt > 7u) ? tok_slots[7] : 0u;
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                IND_Q4_LOAD_W
                IND_Q4_TAP(ts0, a0, x, a1, x)
                if (cnt > 1u) IND_Q4_TAP(ts1, a0, y, a1, y)
                if (cnt > 2u) IND_Q4_TAP(ts2, a0, z, a1, z)
                if (cnt > 3u) IND_Q4_TAP(ts3, a0, w, a1, w)
                if (cnt > 4u) IND_Q4_TAP(ts4, b0, x, b1, x)
                if (cnt > 5u) IND_Q4_TAP(ts5, b0, y, b1, y)
                if (cnt > 6u) IND_Q4_TAP(ts6, b0, z, b1, z)
                if (cnt > 7u) IND_Q4_TAP(ts7, b0, w, b1, w)
            }
            out0A = simd_sum(a0);
            out0B = simd_sum(b0);
            out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
            out1B = has_row1 ? simd_sum(b1) : float4(0.0f);
        }
        #undef IND_Q4_LOAD_W
        #undef IND_Q4_TAP
    } else if (qtype == GGML_TYPE_Q8_0) {
        uint n_blocks = n_cols >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        float4 a0 = float4(0.0f), b0 = float4(0.0f);
        float4 a1 = float4(0.0f), b1 = float4(0.0f);

        #define IND_Q8_LOAD_W \
            uint qoff = 1u + 4u * sub; \
            device const ushort* u0 = (device const ushort*)(row0 + blk_i * 34u); \
            float d0 = float(as_type<half>(u0[0])); \
            char2 c0 = as_type<char2>(u0[qoff]); char2 c1 = as_type<char2>(u0[qoff + 1u]); \
            char2 c2 = as_type<char2>(u0[qoff + 2u]); char2 c3 = as_type<char2>(u0[qoff + 3u]); \
            float4 q0a = float4(c0.x, c0.y, c1.x, c1.y) * d0; \
            float4 q0b = float4(c2.x, c2.y, c3.x, c3.y) * d0; \
            float4 q1a = float4(0.0f), q1b = float4(0.0f); \
            if (has_row1) { \
                device const ushort* u1 = (device const ushort*)(row1 + blk_i * 34u); \
                float d1 = float(as_type<half>(u1[0])); \
                char2 d_c0 = as_type<char2>(u1[qoff]); char2 d_c1 = as_type<char2>(u1[qoff + 1u]); \
                char2 d_c2 = as_type<char2>(u1[qoff + 2u]); char2 d_c3 = as_type<char2>(u1[qoff + 3u]); \
                q1a = float4(d_c0.x, d_c0.y, d_c1.x, d_c1.y) * d1; \
                q1b = float4(d_c2.x, d_c2.y, d_c3.x, d_c3.y) * d1; \
            } \
            uint x_off = (blk_i << 5) + (sub << 3);

        #define IND_Q8_TAP(ts_var, acc0, comp0, acc1, comp1) \
            { \
                device const float4* xp = (device const float4*)(x_base + (ts_var) * x_stride + x_off); \
                float4 xa = xp[0]; \
                float4 xb = xp[1]; \
                acc0.comp0 += metal::dot(q0a, xa) + metal::dot(q0b, xb); \
                if (has_row1) acc1.comp1 += metal::dot(q1a, xa) + metal::dot(q1b, xb); \
            }

        uint ts0 = tok_slots[0];
        uint ts1 = (cnt > 1u) ? tok_slots[1] : 0u;
        uint ts2 = (cnt > 2u) ? tok_slots[2] : 0u;
        uint ts3 = (cnt > 3u) ? tok_slots[3] : 0u;

        if (cnt == 2u) {
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                IND_Q8_LOAD_W
                IND_Q8_TAP(ts0, a0, x, a1, x)
                IND_Q8_TAP(ts1, a0, y, a1, y)
            }
        } else if (cnt == 3u) {
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                IND_Q8_LOAD_W
                IND_Q8_TAP(ts0, a0, x, a1, x)
                IND_Q8_TAP(ts1, a0, y, a1, y)
                IND_Q8_TAP(ts2, a0, z, a1, z)
            }
        } else if (cnt == 4u || !ALLOW_GT4) {
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                IND_Q8_LOAD_W
                IND_Q8_TAP(ts0, a0, x, a1, x)
                IND_Q8_TAP(ts1, a0, y, a1, y)
                IND_Q8_TAP(ts2, a0, z, a1, z)
                IND_Q8_TAP(ts3, a0, w, a1, w)
            }
        } else {
            uint ts4 = (cnt > 4u) ? tok_slots[4] : 0u;
            uint ts5 = (cnt > 5u) ? tok_slots[5] : 0u;
            uint ts6 = (cnt > 6u) ? tok_slots[6] : 0u;
            uint ts7 = (cnt > 7u) ? tok_slots[7] : 0u;
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                IND_Q8_LOAD_W
                IND_Q8_TAP(ts0, a0, x, a1, x)
                if (cnt > 1u) IND_Q8_TAP(ts1, a0, y, a1, y)
                if (cnt > 2u) IND_Q8_TAP(ts2, a0, z, a1, z)
                if (cnt > 3u) IND_Q8_TAP(ts3, a0, w, a1, w)
                if (cnt > 4u) IND_Q8_TAP(ts4, b0, x, b1, x)
                if (cnt > 5u) IND_Q8_TAP(ts5, b0, y, b1, y)
                if (cnt > 6u) IND_Q8_TAP(ts6, b0, z, b1, z)
                if (cnt > 7u) IND_Q8_TAP(ts7, b0, w, b1, w)
            }
        }
        #undef IND_Q8_LOAD_W
        #undef IND_Q8_TAP

        out0A = simd_sum(a0);
        out0B = (ALLOW_GT4 && cnt > 4u) ? simd_sum(b0) : float4(0.0f);
        out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
        out1B = (ALLOW_GT4 && has_row1 && cnt > 4u) ? simd_sum(b1) : float4(0.0f);
    } else if (qtype == GGML_TYPE_Q2_K) {
        uint n_blocks = n_cols >> 8;
        uint b_grp = lane >> 4;
        uint h = (lane >> 3) & 1u;
        uint is_hi = (lane >> 2) & 1u;
        uint q_quad = lane & 3u;
        uint q_off = 16u + h * 32u + is_hi * 16u + q_quad * 4u;
        uint sc_base = h * 8u + is_hi;
        uint elem_off = h * 128u + is_hi * 16u + q_quad * 4u;
        float4 a0 = float4(0.0f), b0 = float4(0.0f);
        float4 a1 = float4(0.0f), b1 = float4(0.0f);

        uint ts0 = tok_slots[0];
        uint ts1 = (cnt > 1u) ? tok_slots[1] : 0u;
        uint ts2 = (cnt > 2u) ? tok_slots[2] : 0u;
        uint ts3 = (cnt > 3u) ? tok_slots[3] : 0u;
        uint ts4 = (ALLOW_GT4 && cnt > 4u) ? tok_slots[4] : 0u;
        uint ts5 = (ALLOW_GT4 && cnt > 5u) ? tok_slots[5] : 0u;
        uint ts6 = (ALLOW_GT4 && cnt > 6u) ? tok_slots[6] : 0u;
        uint ts7 = (ALLOW_GT4 && cnt > 7u) ? tok_slots[7] : 0u;

        for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 2u) {
            float4 fq00, fq01, fq02, fq03;
            dequant_q2_k_lane(row0 + blk_i * 84u, q_off, sc_base, fq00, fq01, fq02, fq03);
            float4 fq10 = float4(0.0f), fq11 = float4(0.0f), fq12 = float4(0.0f), fq13 = float4(0.0f);
            if (has_row1) {
                dequant_q2_k_lane(row1 + blk_i * 84u, q_off, sc_base, fq10, fq11, fq12, fq13);
            }
            uint x_off = (blk_i << 8) + elem_off;
            #define IND_Q2_TAP(ts_var, acc0, comp0, acc1, comp1) \
                { \
                    device const float4* xp = (device const float4*)(x_base + (ts_var) * x_stride + x_off); \
                    float4 xa = xp[0], xb = xp[8], xc = xp[16], xd = xp[24]; \
                    acc0.comp0 += metal::dot(fq00, xa) + metal::dot(fq01, xb) + metal::dot(fq02, xc) + metal::dot(fq03, xd); \
                    if (has_row1) acc1.comp1 += metal::dot(fq10, xa) + metal::dot(fq11, xb) + metal::dot(fq12, xc) + metal::dot(fq13, xd); \
                }
            IND_Q2_TAP(ts0, a0, x, a1, x)
            if (cnt > 1u) IND_Q2_TAP(ts1, a0, y, a1, y)
            if (cnt > 2u) IND_Q2_TAP(ts2, a0, z, a1, z)
            if (cnt > 3u) IND_Q2_TAP(ts3, a0, w, a1, w)
            if (ALLOW_GT4) {
                if (cnt > 4u) IND_Q2_TAP(ts4, b0, x, b1, x)
                if (cnt > 5u) IND_Q2_TAP(ts5, b0, y, b1, y)
                if (cnt > 6u) IND_Q2_TAP(ts6, b0, z, b1, z)
                if (cnt > 7u) IND_Q2_TAP(ts7, b0, w, b1, w)
            }
            #undef IND_Q2_TAP
        }
        out0A = simd_sum(a0);
        out0B = (ALLOW_GT4 && cnt > 4u) ? simd_sum(b0) : float4(0.0f);
        out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
        out1B = (ALLOW_GT4 && has_row1 && cnt > 4u) ? simd_sum(b1) : float4(0.0f);
    } else {
        float4 a0 = float4(0.0f), b0 = float4(0.0f);
        float4 a1 = float4(0.0f), b1 = float4(0.0f);
        for (uint j = 0u; j < cnt; ++j) {
            float2 res = dot_2rows_dispatch_sg(
                qtype,
                row0,
                row1,
                has_row1,
                x_base + tok_slots[j] * x_stride,
                n_cols,
                lane);
            if (j < 4u) {
                a0[j] = res.x;
                a1[j] = res.y;
            } else {
                b0[j - 4u] = res.x;
                b1[j - 4u] = res.y;
            }
        }
        out0A = a0; out0B = b0;
        out1A = a1; out1B = b1;
    }
}

// Register-slot variant of dot_2rows_indirect_sg: zero threadgroup memory and zero barriers.
// For Q4_0 cnt==2..3, loads x into registers and processes row0/row1 sequentially to halve lo/hi VGPRs.
template <bool ALLOW_GT4>
inline void dot_2rows_indirect_reg_sg(
    uint qtype,
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    device const float* x_base,
    uint x_stride,
    uint4 offs0,
    uint4 offs1,
    uint cnt,
    uint n_cols,
    uint lane,
    thread float4& out0A,
    thread float4& out0B,
    thread float4& out1A,
    thread float4& out1B)
{
    if (qtype == GGML_TYPE_Q4_0) {
        uint n_blocks = n_cols >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        float4 a0 = float4(0.0f), b0 = float4(0.0f);
        float4 a1 = float4(0.0f), b1 = float4(0.0f);

        if (cnt <= 4u || !ALLOW_GT4) {
            #define REG_Q4_LOAD_W \
                device const ushort* u0 = (device const ushort*)(row0 + blk_i * 18u); \
                half hd0 = as_type<half>(u0[0]); \
                uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16); \
                half4 lo0 = (half4(ushort(v0 & 0xFu), ushort((v0 >> 8) & 0xFu), ushort((v0 >> 16) & 0xFu), ushort((v0 >> 24) & 0xFu)) - 8.0h) * hd0; \
                half4 hi0 = (half4(ushort((v0 >> 4) & 0xFu), ushort((v0 >> 12) & 0xFu), ushort((v0 >> 20) & 0xFu), ushort((v0 >> 28) & 0xFu)) - 8.0h) * hd0; \
                half4 lo1 = half4(0.0h), hi1 = half4(0.0h); \
                if (has_row1) { \
                    device const ushort* u1 = (device const ushort*)(row1 + blk_i * 18u); \
                    half hd1 = as_type<half>(u1[0]); \
                    uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16); \
                    lo1 = (half4(ushort(v1 & 0xFu), ushort((v1 >> 8) & 0xFu), ushort((v1 >> 16) & 0xFu), ushort((v1 >> 24) & 0xFu)) - 8.0h) * hd1; \
                    hi1 = (half4(ushort((v1 >> 4) & 0xFu), ushort((v1 >> 12) & 0xFu), ushort((v1 >> 20) & 0xFu), ushort((v1 >> 28) & 0xFu)) - 8.0h) * hd1; \
                } \
                uint x_off = (blk_i << 5) + (sub << 2);
            #define REG_Q4_TAP(ts_var, acc0, comp0, acc1, comp1) \
                { \
                    device const float* xp = x_base + (ts_var) * x_stride + x_off; \
                    half4 xa = half4(*(device const float4*)xp); \
                    half4 xb = half4(*(device const float4*)(xp + 16u)); \
                    acc0.comp0 += float(metal::dot(lo0, xa) + metal::dot(hi0, xb)); \
                    if (has_row1) acc1.comp1 += float(metal::dot(lo1, xa) + metal::dot(hi1, xb)); \
                }
            if (cnt == 2u) {
                for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                    REG_Q4_LOAD_W
                    REG_Q4_TAP(offs0.x, a0, x, a1, x)
                    REG_Q4_TAP(offs0.y, a0, y, a1, y)
                }
            } else if (cnt == 3u) {
                for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                    REG_Q4_LOAD_W
                    REG_Q4_TAP(offs0.x, a0, x, a1, x)
                    REG_Q4_TAP(offs0.y, a0, y, a1, y)
                    REG_Q4_TAP(offs0.z, a0, z, a1, z)
                }
            } else {
                for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                    REG_Q4_LOAD_W
                    REG_Q4_TAP(offs0.x, a0, x, a1, x)
                    REG_Q4_TAP(offs0.y, a0, y, a1, y)
                    REG_Q4_TAP(offs0.z, a0, z, a1, z)
                    REG_Q4_TAP(offs0.w, a0, w, a1, w)
                }
            }
            out0A = simd_sum(a0);
            out0B = float4(0.0f);
            out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
            out1B = float4(0.0f);
            #undef REG_Q4_LOAD_W
            #undef REG_Q4_TAP
        } else {
            #define REG_Q4_LOAD_W \
                device const ushort* u0 = (device const ushort*)(row0 + blk_i * 18u); \
                half hd0 = as_type<half>(u0[0]); \
                uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16); \
                half4 lo0 = (half4(ushort(v0 & 0xFu), ushort((v0 >> 8) & 0xFu), ushort((v0 >> 16) & 0xFu), ushort((v0 >> 24) & 0xFu)) - 8.0h) * hd0; \
                half4 hi0 = (half4(ushort((v0 >> 4) & 0xFu), ushort((v0 >> 12) & 0xFu), ushort((v0 >> 20) & 0xFu), ushort((v0 >> 28) & 0xFu)) - 8.0h) * hd0; \
                half4 lo1 = half4(0.0h), hi1 = half4(0.0h); \
                if (has_row1) { \
                    device const ushort* u1 = (device const ushort*)(row1 + blk_i * 18u); \
                    half hd1 = as_type<half>(u1[0]); \
                    uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16); \
                    lo1 = (half4(ushort(v1 & 0xFu), ushort((v1 >> 8) & 0xFu), ushort((v1 >> 16) & 0xFu), ushort((v1 >> 24) & 0xFu)) - 8.0h) * hd1; \
                    hi1 = (half4(ushort((v1 >> 4) & 0xFu), ushort((v1 >> 12) & 0xFu), ushort((v1 >> 20) & 0xFu), ushort((v1 >> 28) & 0xFu)) - 8.0h) * hd1; \
                } \
                uint x_off = (blk_i << 5) + (sub << 2);
            #define REG_Q4_TAP(ts_var, acc0, comp0, acc1, comp1) \
                { \
                    device const float* xp = x_base + (ts_var) * x_stride + x_off; \
                    half4 xa = half4(*(device const float4*)xp); \
                    half4 xb = half4(*(device const float4*)(xp + 16u)); \
                    acc0.comp0 += float(metal::dot(lo0, xa) + metal::dot(hi0, xb)); \
                    if (has_row1) acc1.comp1 += float(metal::dot(lo1, xa) + metal::dot(hi1, xb)); \
                }
            for (uint blk_i = b_grp; blk_i < n_blocks; blk_i += 8u) {
                REG_Q4_LOAD_W
                REG_Q4_TAP(offs0.x, a0, x, a1, x)
                REG_Q4_TAP(offs0.y, a0, y, a1, y)
                REG_Q4_TAP(offs0.z, a0, z, a1, z)
                REG_Q4_TAP(offs0.w, a0, w, a1, w)
                if (cnt > 4u) REG_Q4_TAP(offs1.x, b0, x, b1, x)
                if (cnt > 5u) REG_Q4_TAP(offs1.y, b0, y, b1, y)
                if (cnt > 6u) REG_Q4_TAP(offs1.z, b0, z, b1, z)
                if (cnt > 7u) REG_Q4_TAP(offs1.w, b0, w, b1, w)
            }
            out0A = simd_sum(a0);
            out0B = simd_sum(b0);
            out1A = has_row1 ? simd_sum(a1) : float4(0.0f);
            out1B = has_row1 ? simd_sum(b1) : float4(0.0f);
            #undef REG_Q4_LOAD_W
            #undef REG_Q4_TAP
        }
    } else {
        uint slots[8] = { offs0.x, offs0.y, offs0.z, offs0.w, offs1.x, offs1.y, offs1.z, offs1.w };
        dot_2rows_indirect_sg<ALLOW_GT4>(
            qtype, row0, row1, has_row1, x_base, x_stride, slots, cnt, n_cols, lane, out0A, out0B, out1A, out1B);
    }
}

// ============================================================================
// Row dequantization helpers (for embed_lookup_scale & standalone tests)
// ============================================================================

inline void dequant_row_thread(
    uint qtype,
    device const uchar* row_ptr,
    device float* out_ptr,
    uint n_cols,
    float scale,
    uint tid,
    uint stride)
{
    if (qtype == GGML_TYPE_Q4_0) {
        uint n_blocks = n_cols >> 5;
        for (uint b = tid; b < n_blocks; b += stride) {
            device const ushort* u = (device const ushort*)(row_ptr + b * 18u);
            float d = float(as_type<half>(u[0])) * scale;
            device float4* dst = (device float4*)(out_ptr + (b << 5));
            for (uint k = 0; k < 4u; ++k) {
                uint v = uint(u[1u + 2u * k]) | (uint(u[2u + 2u * k]) << 16);
                dst[k]      = (float4(v & 0xFu, (v >> 8) & 0xFu, (v >> 16) & 0xFu, (v >> 24) & 0xFu) - 8.0f) * d;
                dst[4u + k] = (float4((v >> 4) & 0xFu, (v >> 12) & 0xFu, (v >> 20) & 0xFu, (v >> 28) & 0xFu) - 8.0f) * d;
            }
        }
    } else if (qtype == GGML_TYPE_Q8_0) {
        uint n_blocks = n_cols >> 5;
        for (uint b = tid; b < n_blocks; b += stride) {
            device const ushort* u = (device const ushort*)(row_ptr + b * 34u);
            float d = float(as_type<half>(u[0])) * scale;
            device float4* dst = (device float4*)(out_ptr + (b << 5));
            for (uint k = 0; k < 8u; ++k) {
                char2 c0 = as_type<char2>(u[1u + 2u * k]);
                char2 c1 = as_type<char2>(u[2u + 2u * k]);
                dst[k] = float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y)) * d;
            }
        }
    } else if (qtype == GGML_TYPE_Q4_K) {
        uint n_blocks = n_cols >> 8;
        for (uint b = tid; b < n_blocks; b += stride) {
            device const uchar* blk = row_ptr + b * 144u;
            float d = float(as_type<half>(*(device const ushort*)(blk))) * scale;
            float dmin = float(as_type<half>(*(device const ushort*)(blk + 2u))) * scale;
            device float* dst = out_ptr + b * 256u;
            for (uint j = 0; j < 4u; ++j) {
                uchar sc0, m0, sc1, m1;
                get_scale_min_k4(2u * j, blk + 4u, sc0, m0);
                get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);
                float d1 = d * float(sc0), dm1 = dmin * float(m0);
                float d2 = d * float(sc1), dm2 = dmin * float(m1);
                device const uchar* qs = blk + 16u + j * 32u;
                for (uint l = 0; l < 32u; ++l) {
                    uchar qv = qs[l];
                    dst[j * 64u + l]       = d1 * float(qv & 0x0Fu) - dm1;
                    dst[j * 64u + 32u + l] = d2 * float(qv >> 4) - dm2;
                }
            }
        }
    } else if (qtype == GGML_TYPE_Q6_K) {
        uint n_blocks = n_cols >> 8;
        for (uint b = tid; b < n_blocks; b += stride) {
            device const uchar* blk = row_ptr + b * 210u;
            float d = float(as_type<half>(*(device const ushort*)(blk + 208u))) * scale;
            device float* dst = out_ptr + b * 256u;
            for (uint h = 0; h < 2u; ++h) {
                device const uchar* ql = blk + h * 64u;
                device const uchar* qh = blk + 128u + h * 32u;
                device const char* sc  = (device const char*)(blk + 192u + h * 8u);
                for (uint l = 0; l < 32u; ++l) {
                    uint is = l >> 4;
                    int q1 = int((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = int((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = int((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    uint base = h * 128u + l;
                    dst[base + 0u]  = d * float(sc[is + 0u]) * float(q1);
                    dst[base + 32u] = d * float(sc[is + 2u]) * float(q2);
                    dst[base + 64u] = d * float(sc[is + 4u]) * float(q3);
                    dst[base + 96u] = d * float(sc[is + 6u]) * float(q4);
                }
            }
        }
    } else if (qtype == GGML_TYPE_Q2_K) {
        uint n_blocks = n_cols >> 8;
        for (uint b = tid; b < n_blocks; b += stride) {
            device const uchar* blk = row_ptr + b * 84u;
            float d = float(as_type<half>(*(device const ushort*)(blk + 80u))) * scale;
            float dmin = float(as_type<half>(*(device const ushort*)(blk + 82u))) * scale;
            device float* dst = out_ptr + b * 256u;
            for (uint h = 0u; h < 2u; ++h) {
                device const uchar* q = blk + 16u + h * 32u;
                for (uint g = 0u; g < 4u; ++g) {
                    uint sh = g * 2u;
                    uchar sc0 = blk[h * 8u + g * 2u + 0u];
                    uchar sc1 = blk[h * 8u + g * 2u + 1u];
                    float dl0 = d * float(sc0 & 0xFu), ml0 = dmin * float(sc0 >> 4);
                    float dl1 = d * float(sc1 & 0xFu), ml1 = dmin * float(sc1 >> 4);
                    uint yg = h * 128u + g * 32u;
                    for (uint l = 0u; l < 16u; ++l) {
                        dst[yg + l]       = dl0 * float((q[l] >> sh) & 3u) - ml0;
                        dst[yg + 16u + l] = dl1 * float((q[16u + l] >> sh) & 3u) - ml1;
                    }
                }
            }
        }
    } else if (qtype == GGML_TYPE_Q3_K) {
        uint n_blocks = n_cols >> 8;
        for (uint b = tid; b < n_blocks; b += stride) {
            device const uchar* blk = row_ptr + b * 110u;
            float d_all = float(as_type<half>(*(device const ushort*)(blk + 108u))) * scale;
            uint a0 = load_u32_from_u16((device const ushort*)(blk + 96u));
            uint a1 = load_u32_from_u16((device const ushort*)(blk + 100u));
            uint tmp = load_u32_from_u16((device const ushort*)(blk + 104u));
            uint words[4] = {
                (a0 & 0x0F0F0F0Fu) | ((tmp & 0x03030303u) << 4),
                (a1 & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4),
                ((a0 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4),
                ((a1 >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4),
            };
            device float* dst = out_ptr + b * 256u;
            for (uint h = 0u; h < 2u; ++h) {
                device const uchar* q = blk + 32u + h * 32u;
                for (uint g = 0u; g < 4u; ++g) {
                    uint sh = g * 2u;
                    uchar m = uchar(1u << (h * 4u + g));
                    uint w = words[h * 2u + (g >> 1)];
                    uint sc_b = (g & 1u) * 2u;
                    float dl0 = d_all * float(int((w >> (sc_b * 8u)) & 0x3Fu) - 32);
                    float dl1 = d_all * float(int((w >> ((sc_b + 1u) * 8u)) & 0x3Fu) - 32);
                    uint yg = h * 128u + g * 32u;
                    for (uint l = 0u; l < 16u; ++l) {
                        int v0 = int((q[l] >> sh) & 3u) - (((blk[l] & m) != 0u) ? 0 : 4);
                        int v1 = int((q[16u + l] >> sh) & 3u) - (((blk[16u + l] & m) != 0u) ? 0 : 4);
                        dst[yg + l]       = dl0 * float(v0);
                        dst[yg + 16u + l] = dl1 * float(v1);
                    }
                }
            }
        }
    } else if (qtype == GGML_TYPE_F16) {
        device const half* src = (device const half*)row_ptr;
        for (uint i = tid; i < n_cols; i += stride) {
            out_ptr[i] = float(src[i]) * scale;
        }
    } else if (qtype == GGML_TYPE_BF16) {
        device const ushort* src = (device const ushort*)row_ptr;
        for (uint i = tid; i < n_cols; i += stride) {
            out_ptr[i] = bf16_to_float(src[i]) * scale;
        }
    } else {
        device const float* src = (device const float*)row_ptr;
        for (uint i = tid; i < n_cols; i += stride) {
            out_ptr[i] = src[i] * scale;
        }
    }
}

// ============================================================================
// Standalone test & microbenchmark kernels (using FC_QUANT_TYPE & FC_N_TOK)
// ============================================================================

struct QuantGemvParams {
    uint n_rows;
    uint n_cols;
    uint n_tok;
    uint _pad;
};

// High-occupancy 1-simdgroup-per-TG (32 threads, 2 rows/TG) multi-token GEMV for n_tok = 2..8.
// Grid: (ceil(n_rows / 2), 1, 1), Threads/TG: (32, 1, 1).
kernel void quant_gemv_2r_ntok(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant QuantGemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r0 = tgid * 2u;
    if (r0 >= p.n_rows) return;
    bool has_r1 = (r0 + 1u < p.n_rows);
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);
    device const uchar* p0 = W + r0 * row_stride;
    device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;

    float4 a0, b0, a1, b1;
    dot_2rows_ntok_dispatch_sg(FC_QUANT_TYPE, p0, p1, has_r1, X, p.n_tok, p.n_cols, lane, a0, b0, a1, b1);

    if (lane == 0u) {
        if (FC_N_TOK > 0u) { Y[0u * p.n_rows + r0] = a0.x; if (has_r1) Y[0u * p.n_rows + r0 + 1u] = a1.x; }
        if (FC_N_TOK > 1u) { Y[1u * p.n_rows + r0] = a0.y; if (has_r1) Y[1u * p.n_rows + r0 + 1u] = a1.y; }
        if (FC_N_TOK > 2u) { Y[2u * p.n_rows + r0] = a0.z; if (has_r1) Y[2u * p.n_rows + r0 + 1u] = a1.z; }
        if (FC_N_TOK > 3u) { Y[3u * p.n_rows + r0] = a0.w; if (has_r1) Y[3u * p.n_rows + r0 + 1u] = a1.w; }
        if (FC_N_TOK > 4u) { Y[4u * p.n_rows + r0] = b0.x; if (has_r1) Y[4u * p.n_rows + r0 + 1u] = b1.x; }
        if (FC_N_TOK > 5u) { Y[5u * p.n_rows + r0] = b0.y; if (has_r1) Y[5u * p.n_rows + r0 + 1u] = b1.y; }
        if (FC_N_TOK > 6u) { Y[6u * p.n_rows + r0] = b0.z; if (has_r1) Y[6u * p.n_rows + r0 + 1u] = b1.z; }
        if (FC_N_TOK > 7u) { Y[7u * p.n_rows + r0] = b0.w; if (has_r1) Y[7u * p.n_rows + r0 + 1u] = b1.w; }
    }
}

// Shared TG sX loader & 1-row/simdgroup chunk dot helpers (used by Quant, GemvFused, LmHead).
// Templated on SXType (float for exact FP32 linear/QKV/MLP; half for 2048-chunk LM-head argmax).
template <typename SXType>
inline void load_sx_chunk(
    device const float* X,
    uint n_cols,
    uint k_base,
    uint chunk_elems,
    uint chunk_stride,
    threadgroup SXType* sX,
    uint tid)
{
    bool aligned4 = ((n_cols & 3u) == 0u);
    if (aligned4) {
        for (uint t = 0u; t < FC_N_TOK; ++t) {
            device const float* xp = X + t * n_cols + k_base;
            threadgroup SXType* dst = sX + t * chunk_stride;
            uint vec_elems = chunk_elems & ~3u;
            for (uint k = tid * 4u; k < vec_elems; k += 1024u) {
                uint wk = (FC_QUANT_TYPE == GGML_TYPE_Q4_0) ? (k ^ ((k & 0xE0u) >> 3)) : k;
                float4 v = *(device const float4*)(xp + k);
                if (sizeof(SXType) == 2u) {
                    *(threadgroup half4*)(dst + wk) = half4(v);
                } else {
                    *(threadgroup float4*)(dst + wk) = v;
                }
            }
            for (uint k = vec_elems + tid; k < chunk_elems; k += 256u) {
                uint wk = (FC_QUANT_TYPE == GGML_TYPE_Q4_0) ? (k ^ ((k & 0xE0u) >> 3)) : k;
                dst[wk] = SXType(xp[k]);
            }
        }
    } else {
        for (uint t = 0u; t < FC_N_TOK; ++t) {
            device const float* xp = X + t * n_cols + k_base;
            threadgroup SXType* dst = sX + t * chunk_stride;
            for (uint k = tid; k < chunk_elems; k += 256u) {
                uint wk = (FC_QUANT_TYPE == GGML_TYPE_Q4_0) ? (k ^ ((k & 0xE0u) >> 3)) : k;
                dst[wk] = SXType(xp[k]);
            }
        }
    }
}

template <bool NTOK_GT4, typename SXType>
inline void dot_1row_chunk_sx_cnt(
    uint qtype,
    device const uchar* blk_base,
    uint chunk_elems,
    uint chunk_stride,
    threadgroup const SXType* sX,
    uint n_tok_cnt,
    uint lane,
    thread float4& accA,
    thread float4& accB)
{
    if (qtype == GGML_TYPE_Q4_0) {
        uint chunk_blocks = chunk_elems >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        for (uint blk_i = b_grp; blk_i < chunk_blocks; blk_i += 8u) {
            device const ushort* u0 = (device const ushort*)(blk_base + blk_i * 18u);
            uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
            if (sizeof(SXType) == 2u) {
                half d = as_type<half>(u0[0]);
                half4 hlo = (half4(ushort(v0 & 0xFu), ushort((v0 >> 8) & 0xFu), ushort((v0 >> 16) & 0xFu), ushort((v0 >> 24) & 0xFu)) - 8.0h) * d;
                half4 hhi = (half4(ushort((v0 >> 4) & 0xFu), ushort((v0 >> 12) & 0xFu), ushort((v0 >> 20) & 0xFu), ushort((v0 >> 28) & 0xFu)) - 8.0h) * d;
                uint xe0 = ((blk_i << 5) + (sub << 2)) ^ ((blk_i & 7u) << 2);
                uint xe1 = xe0 ^ 16u;
                #define HSX_Q4_HALF_TAP(t, vec, comp) \
                    if (n_tok_cnt > t) { \
                        threadgroup const half* base = (threadgroup const half*)(sX + t * chunk_stride); \
                        vec.comp += float(metal::dot(hlo, *(threadgroup const half4*)(base + xe0)) + metal::dot(hhi, *(threadgroup const half4*)(base + xe1))); \
                    }
                HSX_Q4_HALF_TAP(0u, accA, x);
                HSX_Q4_HALF_TAP(1u, accA, y);
                HSX_Q4_HALF_TAP(2u, accA, z);
                HSX_Q4_HALF_TAP(3u, accA, w);
                if (NTOK_GT4) {
                    HSX_Q4_HALF_TAP(4u, accB, x);
                    HSX_Q4_HALF_TAP(5u, accB, y);
                    HSX_Q4_HALF_TAP(6u, accB, z);
                    HSX_Q4_HALF_TAP(7u, accB, w);
                }
                #undef HSX_Q4_HALF_TAP
            } else {
                float d = float(as_type<half>(u0[0]));
                float d_8 = -8.0f * d;
                float4 flo = metal::fma(float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu), d, d_8);
                float4 fhi = metal::fma(float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu), d, d_8);
                uint xe0 = ((blk_i << 5) + (sub << 2)) ^ ((blk_i & 7u) << 2);
                uint xe1 = xe0 ^ 16u;
                #define HSX_Q4_TAP(t, vec, comp) \
                    if (n_tok_cnt > t) { \
                        threadgroup const float* base = (threadgroup const float*)(sX + t * chunk_stride); \
                        vec.comp += metal::dot(flo, *(threadgroup const float4*)(base + xe0)) + metal::dot(fhi, *(threadgroup const float4*)(base + xe1)); \
                    }
                HSX_Q4_TAP(0u, accA, x);
                HSX_Q4_TAP(1u, accA, y);
                HSX_Q4_TAP(2u, accA, z);
                HSX_Q4_TAP(3u, accA, w);
                if (NTOK_GT4) {
                    HSX_Q4_TAP(4u, accB, x);
                    HSX_Q4_TAP(5u, accB, y);
                    HSX_Q4_TAP(6u, accB, z);
                    HSX_Q4_TAP(7u, accB, w);
                }
                #undef HSX_Q4_TAP
            }
        }
    } else if (qtype == GGML_TYPE_Q8_0) {
        uint chunk_blocks = chunk_elems >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        uint qoff = 1u + 4u * sub;
        for (uint blk_i = b_grp; blk_i < chunk_blocks; blk_i += 8u) {
            device const ushort* u0 = (device const ushort*)(blk_base + blk_i * 34u);
            float d = float(as_type<half>(u0[0]));
            char2 c0 = as_type<char2>(u0[qoff + 0u]); char2 c1 = as_type<char2>(u0[qoff + 1u]);
            char2 c2 = as_type<char2>(u0[qoff + 2u]); char2 c3 = as_type<char2>(u0[qoff + 3u]);
            float4 fq0 = float4(c0.x, c0.y, c1.x, c1.y) * d;
            float4 fq1 = float4(c2.x, c2.y, c3.x, c3.y) * d;
            uint x_elem = (blk_i << 5) + (sub << 3);
            #define HSX_Q8_TAP(t, vec, comp) \
                if (n_tok_cnt > t) { \
                    threadgroup const SXType* xp = sX + t * chunk_stride + x_elem; \
                    vec.comp += metal::dot(fq0, load_f4(xp)) + metal::dot(fq1, load_f4(xp + 4u)); \
                }
            HSX_Q8_TAP(0u, accA, x);
            HSX_Q8_TAP(1u, accA, y);
            HSX_Q8_TAP(2u, accA, z);
            HSX_Q8_TAP(3u, accA, w);
            if (NTOK_GT4) {
                HSX_Q8_TAP(4u, accB, x);
                HSX_Q8_TAP(5u, accB, y);
                HSX_Q8_TAP(6u, accB, z);
                HSX_Q8_TAP(7u, accB, w);
            }
            #undef HSX_Q8_TAP
        }
    } else if (qtype == GGML_TYPE_Q6_K) {
        uint chunk_blocks = chunk_elems >> 8;
        uint b_grp = lane >> 4;
        uint sub = lane & 15u;
        uint h = sub >> 3;
        uint l_grp = sub & 7u;
        uint is = l_grp >> 2;
        uint ql_off = h * 64u + l_grp * 4u;
        uint qh_off = 128u + h * 32u + l_grp * 4u;
        uint sc_off = 192u + h * 8u + is;
        for (uint blk_i = b_grp; blk_i < chunk_blocks; blk_i += 2u) {
            device const uchar* blk = blk_base + blk_i * 210u;
            float d = float(as_type<half>(*(device const ushort*)(blk + 208u)));
            uint qla = load_u32_from_u16((device const ushort*)(blk + ql_off));
            uint qlb = load_u32_from_u16((device const ushort*)(blk + ql_off + 32u));
            uint qhv = load_u32_from_u16((device const ushort*)(blk + qh_off));
            uint x_elem = (blk_i << 8) + (h << 7) + (l_grp << 2);
            if (sizeof(SXType) == 2u) {
                half4 fq0 = (half4(ushort4(
                    ushort((qla & 0x0Fu) | ((qhv & 0x03u) << 4)),
                    ushort(((qla >> 8) & 0x0Fu) | (((qhv >> 8) & 0x03u) << 4)),
                    ushort(((qla >> 16) & 0x0Fu) | (((qhv >> 16) & 0x03u) << 4)),
                    ushort(((qla >> 24) & 0x0Fu) | (((qhv >> 24) & 0x03u) << 4)))) - 32.0h) * half(d * float(as_type<char>(blk[sc_off + 0u])));
                half4 fq1 = (half4(ushort4(
                    ushort((qlb & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4)),
                    ushort(((qlb >> 8) & 0x0Fu) | (((qhv >> 10) & 0x03u) << 4)),
                    ushort(((qlb >> 16) & 0x0Fu) | (((qhv >> 18) & 0x03u) << 4)),
                    ushort(((qlb >> 24) & 0x0Fu) | (((qhv >> 26) & 0x03u) << 4)))) - 32.0h) * half(d * float(as_type<char>(blk[sc_off + 2u])));
                half4 fq2 = (half4(ushort4(
                    ushort(((qla >> 4) & 0x0Fu) | (((qhv >> 4) & 0x03u) << 4)),
                    ushort(((qla >> 12) & 0x0Fu) | (((qhv >> 12) & 0x03u) << 4)),
                    ushort(((qla >> 20) & 0x0Fu) | (((qhv >> 20) & 0x03u) << 4)),
                    ushort(((qla >> 28) & 0x0Fu) | (((qhv >> 28) & 0x03u) << 4)))) - 32.0h) * half(d * float(as_type<char>(blk[sc_off + 4u])));
                half4 fq3 = (half4(ushort4(
                    ushort(((qlb >> 4) & 0x0Fu) | (((qhv >> 6) & 0x03u) << 4)),
                    ushort(((qlb >> 12) & 0x0Fu) | (((qhv >> 14) & 0x03u) << 4)),
                    ushort(((qlb >> 20) & 0x0Fu) | (((qhv >> 22) & 0x03u) << 4)),
                    ushort(((qlb >> 28) & 0x0Fu) | (((qhv >> 30) & 0x03u) << 4)))) - 32.0h) * half(d * float(as_type<char>(blk[sc_off + 6u])));
                #define HSX_Q6_HTAP(t, vec, comp) \
                    if (n_tok_cnt > t) { \
                        threadgroup const half* xp = (threadgroup const half*)(sX + t * chunk_stride + x_elem); \
                        vec.comp += float(metal::dot(fq0, *(threadgroup const half4*)(xp)) \
                                        + metal::dot(fq1, *(threadgroup const half4*)(xp + 32u)) \
                                        + metal::dot(fq2, *(threadgroup const half4*)(xp + 64u)) \
                                        + metal::dot(fq3, *(threadgroup const half4*)(xp + 96u))); \
                    }
                HSX_Q6_HTAP(0u, accA, x);
                HSX_Q6_HTAP(1u, accA, y);
                HSX_Q6_HTAP(2u, accA, z);
                HSX_Q6_HTAP(3u, accA, w);
                if (NTOK_GT4) {
                    HSX_Q6_HTAP(4u, accB, x);
                    HSX_Q6_HTAP(5u, accB, y);
                    HSX_Q6_HTAP(6u, accB, z);
                    HSX_Q6_HTAP(7u, accB, w);
                }
                #undef HSX_Q6_HTAP
            } else {
                float4 fq0 = (float4(uint4(
                    (qla & 0x0Fu) | ((qhv & 0x03u) << 4),
                    ((qla >> 8) & 0x0Fu) | (((qhv >> 8) & 0x03u) << 4),
                    ((qla >> 16) & 0x0Fu) | (((qhv >> 16) & 0x03u) << 4),
                    ((qla >> 24) & 0x0Fu) | (((qhv >> 24) & 0x03u) << 4))) - 32.0f) * (d * float(as_type<char>(blk[sc_off + 0u])));
                float4 fq1 = (float4(uint4(
                    (qlb & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4),
                    ((qlb >> 8) & 0x0Fu) | (((qhv >> 10) & 0x03u) << 4),
                    ((qlb >> 16) & 0x0Fu) | (((qhv >> 18) & 0x03u) << 4),
                    ((qlb >> 24) & 0x0Fu) | (((qhv >> 26) & 0x03u) << 4))) - 32.0f) * (d * float(as_type<char>(blk[sc_off + 2u])));
                float4 fq2 = (float4(uint4(
                    ((qla >> 4) & 0x0Fu) | (((qhv >> 4) & 0x03u) << 4),
                    ((qla >> 12) & 0x0Fu) | (((qhv >> 12) & 0x03u) << 4),
                    ((qla >> 20) & 0x0Fu) | (((qhv >> 20) & 0x03u) << 4),
                    ((qla >> 28) & 0x0Fu) | (((qhv >> 28) & 0x03u) << 4))) - 32.0f) * (d * float(as_type<char>(blk[sc_off + 4u])));
                float4 fq3 = (float4(uint4(
                    ((qlb >> 4) & 0x0Fu) | (((qhv >> 6) & 0x03u) << 4),
                    ((qlb >> 12) & 0x0Fu) | (((qhv >> 14) & 0x03u) << 4),
                    ((qlb >> 20) & 0x0Fu) | (((qhv >> 22) & 0x03u) << 4),
                    ((qlb >> 28) & 0x0Fu) | (((qhv >> 30) & 0x03u) << 4))) - 32.0f) * (d * float(as_type<char>(blk[sc_off + 6u])));
                #define HSX_Q6_TAP(t, vec, comp) \
                    if (n_tok_cnt > t) { \
                        threadgroup const SXType* xp = sX + t * chunk_stride + x_elem; \
                        vec.comp += metal::dot(fq0, load_f4(xp)) + metal::dot(fq1, load_f4(xp + 32u)) \
                                  + metal::dot(fq2, load_f4(xp + 64u)) + metal::dot(fq3, load_f4(xp + 96u)); \
                    }
                HSX_Q6_TAP(0u, accA, x);
                HSX_Q6_TAP(1u, accA, y);
                HSX_Q6_TAP(2u, accA, z);
                HSX_Q6_TAP(3u, accA, w);
                if (NTOK_GT4) {
                    HSX_Q6_TAP(4u, accB, x);
                    HSX_Q6_TAP(5u, accB, y);
                    HSX_Q6_TAP(6u, accB, z);
                    HSX_Q6_TAP(7u, accB, w);
                }
                #undef HSX_Q6_TAP
            }
        }
    } else if (qtype == GGML_TYPE_Q2_K || qtype == GGML_TYPE_Q3_K) {
        uint chunk_blocks = chunk_elems >> 8;
        uint b_grp = lane >> 4;
        uint h = (lane >> 3) & 1u;
        uint is_hi = (lane >> 2) & 1u;
        uint q_quad = lane & 3u;
        uint q_off = 16u + h * 32u + is_hi * 16u + q_quad * 4u;
        uint sc_base = h * 8u + is_hi;
        uint elem_off = h * 128u + is_hi * 16u + q_quad * 4u;
        uint blk_bytes = (qtype == GGML_TYPE_Q2_K) ? 84u : 110u;

        for (uint blk_i = b_grp; blk_i < chunk_blocks; blk_i += 2u) {
            device const uchar* blk = blk_base + blk_i * blk_bytes;
            float4 fq0, fq1, fq2, fq3;
            if (qtype == GGML_TYPE_Q2_K) {
                dequant_q2_k_lane(blk, q_off, sc_base, fq0, fq1, fq2, fq3);
            } else {
                dequant_q3_k_lane(blk, h, is_hi, q_quad, fq0, fq1, fq2, fq3);
            }
            uint x_elem = (blk_i << 8) + elem_off;
            #define HSX_Q23_TAP(t, vec, comp) \
                if (n_tok_cnt > t) { \
                    threadgroup const SXType* xp = sX + t * chunk_stride + x_elem; \
                    vec.comp += metal::dot(fq0, load_f4(xp)) + metal::dot(fq1, load_f4(xp + 32u)) \
                              + metal::dot(fq2, load_f4(xp + 64u)) + metal::dot(fq3, load_f4(xp + 96u)); \
                }
            HSX_Q23_TAP(0u, accA, x);
            HSX_Q23_TAP(1u, accA, y);
            HSX_Q23_TAP(2u, accA, z);
            HSX_Q23_TAP(3u, accA, w);
            if (NTOK_GT4) {
                HSX_Q23_TAP(4u, accB, x);
                HSX_Q23_TAP(5u, accB, y);
                HSX_Q23_TAP(6u, accB, z);
                HSX_Q23_TAP(7u, accB, w);
            }
            #undef HSX_Q23_TAP
        }
    } else {
        #define HSX_GEN_TAP(t, vec, comp) \
            if (n_tok_cnt > t) { \
                float2 d = dot_2rows_dispatch_sg(qtype, blk_base, blk_base, false, sX + t * chunk_stride, chunk_elems, lane); \
                if (lane == 0u) vec.comp += d.x; \
            }
        HSX_GEN_TAP(0u, accA, x);
        HSX_GEN_TAP(1u, accA, y);
        HSX_GEN_TAP(2u, accA, z);
        HSX_GEN_TAP(3u, accA, w);
        if (NTOK_GT4) {
            HSX_GEN_TAP(4u, accB, x);
            HSX_GEN_TAP(5u, accB, y);
            HSX_GEN_TAP(6u, accB, z);
            HSX_GEN_TAP(7u, accB, w);
        }
        #undef HSX_GEN_TAP
    }
}

template <bool NTOK_GT4, typename SXType>
inline void dot_1row_chunk_sx(
    uint qtype,
    device const uchar* blk_base,
    uint chunk_elems,
    uint chunk_stride,
    threadgroup const SXType* sX,
    uint lane,
    thread float4& accA,
    thread float4& accB)
{
    dot_1row_chunk_sx_cnt<NTOK_GT4>(
        qtype, blk_base, chunk_elems, chunk_stride, sX, FC_N_TOK, lane, accA, accB);
}

// Dual-row TG-cached chunk dot product (shares each sX read across 2 weight rows).
template <bool NTOK_GT4, typename SXType>
inline void dot_2rows_chunk_sx_cnt(
    uint qtype,
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    uint chunk_elems,
    uint chunk_stride,
    threadgroup const SXType* sX,
    uint n_tok_cnt,
    uint lane,
    thread float4& a0,
    thread float4& b0,
    thread float4& a1,
    thread float4& b1)
{
    if (qtype == GGML_TYPE_Q4_0 && sizeof(SXType) == 2u) {
        uint chunk_blocks = chunk_elems >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        for (uint blk_i = b_grp; blk_i < chunk_blocks; blk_i += 8u) {
            device const ushort* u0 = (device const ushort*)(row0 + blk_i * 18u);
            half d0 = as_type<half>(u0[0]);
            uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
            half4 lo0 = (half4(ushort(v0 & 0xFu), ushort((v0 >> 8) & 0xFu), ushort((v0 >> 16) & 0xFu), ushort((v0 >> 24) & 0xFu)) - 8.0h) * d0;
            half4 hi0 = (half4(ushort((v0 >> 4) & 0xFu), ushort((v0 >> 12) & 0xFu), ushort((v0 >> 20) & 0xFu), ushort((v0 >> 28) & 0xFu)) - 8.0h) * d0;
            half4 lo1 = half4(0.0h), hi1 = half4(0.0h);
            if (has_row1) {
                device const ushort* u1 = (device const ushort*)(row1 + blk_i * 18u);
                half d1 = as_type<half>(u1[0]);
                uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16);
                lo1 = (half4(ushort(v1 & 0xFu), ushort((v1 >> 8) & 0xFu), ushort((v1 >> 16) & 0xFu), ushort((v1 >> 24) & 0xFu)) - 8.0h) * d1;
                hi1 = (half4(ushort((v1 >> 4) & 0xFu), ushort((v1 >> 12) & 0xFu), ushort((v1 >> 20) & 0xFu), ushort((v1 >> 28) & 0xFu)) - 8.0h) * d1;
            }
            uint xe0 = ((blk_i << 5) + (sub << 2)) ^ ((blk_i & 7u) << 2);
            uint xe1 = xe0 ^ 16u;
            #define HSX_2R_TAP(t, vec0, comp0, vec1, comp1) \
                if (n_tok_cnt > t) { \
                    threadgroup const half* base = (threadgroup const half*)(sX + t * chunk_stride); \
                    half4 xa = *(threadgroup const half4*)(base + xe0); \
                    half4 xb = *(threadgroup const half4*)(base + xe1); \
                    vec0.comp0 += float(metal::dot(lo0, xa) + metal::dot(hi0, xb)); \
                    if (has_row1) vec1.comp1 += float(metal::dot(lo1, xa) + metal::dot(hi1, xb)); \
                }
            HSX_2R_TAP(0u, a0, x, a1, x);
            HSX_2R_TAP(1u, a0, y, a1, y);
            HSX_2R_TAP(2u, a0, z, a1, z);
            HSX_2R_TAP(3u, a0, w, a1, w);
            if (NTOK_GT4) {
                HSX_2R_TAP(4u, b0, x, b1, x);
                HSX_2R_TAP(5u, b0, y, b1, y);
                HSX_2R_TAP(6u, b0, z, b1, z);
                HSX_2R_TAP(7u, b0, w, b1, w);
            }
            #undef HSX_2R_TAP
        }
    } else if (qtype == GGML_TYPE_Q4_0) {
        uint chunk_blocks = chunk_elems >> 5;
        uint b_grp = lane >> 2;
        uint sub = lane & 3u;
        if (n_tok_cnt == 1u) {
            for (uint blk_i = b_grp; blk_i < chunk_blocks; blk_i += 8u) {
                uint xe0 = ((blk_i << 5) + (sub << 2)) ^ ((blk_i & 7u) << 2);
                uint xe1 = xe0 ^ 16u;
                threadgroup const float* base = (threadgroup const float*)sX;
                float4 xa = *(threadgroup const float4*)(base + xe0);
                float4 xb = *(threadgroup const float4*)(base + xe1);
                float4 xs = xa + xb;
                float sum_x = xs.x + xs.y + xs.z + xs.w;

                device const ushort* u0 = (device const ushort*)(row0 + blk_i * 18u);
                float d0 = float(as_type<half>(u0[0]));
                uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
                float4 lo0 = float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu);
                float4 hi0 = float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu);
                a0.x += d0 * (metal::dot(lo0, xa) + metal::dot(hi0, xb) - 8.0f * sum_x);

                if (has_row1) {
                    device const ushort* u1 = (device const ushort*)(row1 + blk_i * 18u);
                    float d1 = float(as_type<half>(u1[0]));
                    uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16);
                    float4 lo1 = float4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu);
                    float4 hi1 = float4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu);
                    a1.x += d1 * (metal::dot(lo1, xa) + metal::dot(hi1, xb) - 8.0f * sum_x);
                }
            }
        } else {
            for (uint blk_i = b_grp; blk_i < chunk_blocks; blk_i += 8u) {
                device const ushort* u0 = (device const ushort*)(row0 + blk_i * 18u);
                float d0 = float(as_type<half>(u0[0]));
                float d0_8 = -8.0f * d0;
                uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
                float4 lo0 = metal::fma(float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu), d0, d0_8);
                float4 hi0 = metal::fma(float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu), d0, d0_8);
                float4 lo1 = float4(0.0f), hi1 = float4(0.0f);
                if (has_row1) {
                    device const ushort* u1 = (device const ushort*)(row1 + blk_i * 18u);
                    float d1 = float(as_type<half>(u1[0]));
                    float d1_8 = -8.0f * d1;
                    uint v1 = uint(u1[1u + 2u * sub]) | (uint(u1[2u + 2u * sub]) << 16);
                    lo1 = metal::fma(float4(v1 & 0xFu, (v1 >> 8) & 0xFu, (v1 >> 16) & 0xFu, (v1 >> 24) & 0xFu), d1, d1_8);
                    hi1 = metal::fma(float4((v1 >> 4) & 0xFu, (v1 >> 12) & 0xFu, (v1 >> 20) & 0xFu, (v1 >> 28) & 0xFu), d1, d1_8);
                }
                uint xe0 = ((blk_i << 5) + (sub << 2)) ^ ((blk_i & 7u) << 2);
                uint xe1 = xe0 ^ 16u;
                #define FSX_2R_TAP(t, vec0, comp0, vec1, comp1) \
                    if (n_tok_cnt > t) { \
                        threadgroup const float* base = (threadgroup const float*)(sX + t * chunk_stride); \
                        float4 xa = *(threadgroup const float4*)(base + xe0); \
                        float4 xb = *(threadgroup const float4*)(base + xe1); \
                        vec0.comp0 += metal::dot(lo0, xa) + metal::dot(hi0, xb); \
                        if (has_row1) vec1.comp1 += metal::dot(lo1, xa) + metal::dot(hi1, xb); \
                    }
                FSX_2R_TAP(0u, a0, x, a1, x);
                FSX_2R_TAP(1u, a0, y, a1, y);
                FSX_2R_TAP(2u, a0, z, a1, z);
                FSX_2R_TAP(3u, a0, w, a1, w);
                if (NTOK_GT4) {
                    FSX_2R_TAP(4u, b0, x, b1, x);
                    FSX_2R_TAP(5u, b0, y, b1, y);
                    FSX_2R_TAP(6u, b0, z, b1, z);
                    FSX_2R_TAP(7u, b0, w, b1, w);
                }
                #undef FSX_2R_TAP
            }
        }
    } else {
        dot_1row_chunk_sx_cnt<NTOK_GT4>(qtype, row0, chunk_elems, chunk_stride, sX, n_tok_cnt, lane, a0, b0);
        if (has_row1) {
            dot_1row_chunk_sx_cnt<NTOK_GT4>(qtype, row1, chunk_elems, chunk_stride, sX, n_tok_cnt, lane, a1, b1);
        }
    }
}

template <bool NTOK_GT4, typename SXType>
inline void dot_2rows_chunk_sx(
    uint qtype,
    device const uchar* row0,
    device const uchar* row1,
    bool has_row1,
    uint chunk_elems,
    uint chunk_stride,
    threadgroup const SXType* sX,
    uint lane,
    thread float4& a0,
    thread float4& b0,
    thread float4& a1,
    thread float4& b1)
{
    dot_2rows_chunk_sx_cnt<NTOK_GT4>(
        qtype, row0, row1, has_row1, chunk_elems, chunk_stride, sX, FC_N_TOK, lane, a0, b0, a1, b1);
}

// Threadgroup half-sX multi-token GEMV: 256 threads (8 sgs), 2 rows/sg = 16 rows/TG.
// Caches 2048-element (n_tok <= 4) or 1024-element (n_tok > 4) K chunks of X as half (<=16 KB) across 16 rows.
// Grid: (ceil(n_rows / 16), 1, 1), Threads/TG: (256, 1, 1).
kernel void quant_gemv_ntok_hsx(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant QuantGemvParams& p [[buffer(3)]],
    threadgroup half* sX  [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r0 = tgid * 16u + sgid * 2u;
    bool has_r0 = (r0 < p.n_rows);
    bool has_r1 = (r0 + 1u < p.n_rows);
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);
    device const uchar* p0 = has_r0 ? (W + r0 * row_stride) : W;
    device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;

    uint chunk_cap = (FC_N_TOK <= 4u) ? 2048u : 1024u;
    float4 a0 = float4(0.0f), b0 = float4(0.0f);
    float4 a1 = float4(0.0f), b1 = float4(0.0f);

    for (uint k_base = 0u; k_base < p.n_cols; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.n_cols - k_base);
        load_sx_chunk(X, p.n_cols, k_base, chunk_elems, chunk_cap, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_r0) {
            uint k_byte_off = quant_row_bytes(FC_QUANT_TYPE, k_base);
            if (FC_N_TOK <= 4u) {
                dot_2rows_chunk_sx<false>(FC_QUANT_TYPE, p0 + k_byte_off, p1 + k_byte_off, has_r1, chunk_elems, chunk_cap, sX, lane, a0, b0, a1, b1);
            } else {
                dot_2rows_chunk_sx<true>(FC_QUANT_TYPE, p0 + k_byte_off, p1 + k_byte_off, has_r1, chunk_elems, chunk_cap, sX, lane, a0, b0, a1, b1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (has_r0) {
        a0 = simd_sum(a0);
        if (has_r1) a1 = simd_sum(a1);
        if (FC_N_TOK > 4u) {
            b0 = simd_sum(b0);
            if (has_r1) b1 = simd_sum(b1);
        }
        if (lane == 0u) {
            if (FC_N_TOK > 0u) { Y[0u * p.n_rows + r0] = a0.x; if (has_r1) Y[0u * p.n_rows + r0 + 1u] = a1.x; }
            if (FC_N_TOK > 1u) { Y[1u * p.n_rows + r0] = a0.y; if (has_r1) Y[1u * p.n_rows + r0 + 1u] = a1.y; }
            if (FC_N_TOK > 2u) { Y[2u * p.n_rows + r0] = a0.z; if (has_r1) Y[2u * p.n_rows + r0 + 1u] = a1.z; }
            if (FC_N_TOK > 3u) { Y[3u * p.n_rows + r0] = a0.w; if (has_r1) Y[3u * p.n_rows + r0 + 1u] = a1.w; }
            if (FC_N_TOK > 4u) { Y[4u * p.n_rows + r0] = b0.x; if (has_r1) Y[4u * p.n_rows + r0 + 1u] = b1.x; }
            if (FC_N_TOK > 5u) { Y[5u * p.n_rows + r0] = b0.y; if (has_r1) Y[5u * p.n_rows + r0 + 1u] = b1.y; }
            if (FC_N_TOK > 6u) { Y[6u * p.n_rows + r0] = b0.z; if (has_r1) Y[6u * p.n_rows + r0 + 1u] = b1.z; }
            if (FC_N_TOK > 7u) { Y[7u * p.n_rows + r0] = b0.w; if (has_r1) Y[7u * p.n_rows + r0 + 1u] = b1.w; }
        }
    }
}

// 1-row/sg variant (8 rows/TG) optimal for register-heavy Q6_K/Q8_0. Grid: (ceil(n_rows / 8), 1, 1).
kernel void quant_gemv_1r_ntok_hsx(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant QuantGemvParams& p [[buffer(3)]],
    threadgroup half* sX  [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid * 8u + sgid;
    bool valid_r = (r < p.n_rows);
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);
    device const uchar* w_row = valid_r ? (W + r * row_stride) : W;

    uint chunk_cap = (FC_N_TOK <= 4u) ? 2048u : 1024u;
    float4 a = float4(0.0f);
    float4 b = float4(0.0f);

    for (uint k_base = 0u; k_base < p.n_cols; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.n_cols - k_base);
        load_sx_chunk(X, p.n_cols, k_base, chunk_elems, chunk_cap, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r) {
            uint k_byte_off = quant_row_bytes(FC_QUANT_TYPE, k_base);
            if (FC_N_TOK <= 4u) {
                dot_1row_chunk_sx<false>(FC_QUANT_TYPE, w_row + k_byte_off, chunk_elems, chunk_cap, sX, lane, a, b);
            } else {
                dot_1row_chunk_sx<true>(FC_QUANT_TYPE, w_row + k_byte_off, chunk_elems, chunk_cap, sX, lane, a, b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_r) {
        a = simd_sum(a);
        if (FC_N_TOK > 4u) b = simd_sum(b);
        if (lane == 0u) {
            if (FC_N_TOK > 0u) Y[0u * p.n_rows + r] = a.x;
            if (FC_N_TOK > 1u) Y[1u * p.n_rows + r] = a.y;
            if (FC_N_TOK > 2u) Y[2u * p.n_rows + r] = a.z;
            if (FC_N_TOK > 3u) Y[3u * p.n_rows + r] = a.w;
            if (FC_N_TOK > 4u) Y[4u * p.n_rows + r] = b.x;
            if (FC_N_TOK > 5u) Y[5u * p.n_rows + r] = b.y;
            if (FC_N_TOK > 6u) Y[6u * p.n_rows + r] = b.z;
            if (FC_N_TOK > 7u) Y[7u * p.n_rows + r] = b.w;
        }
    }
}

// Exact FP32 TG-sX multi-token GEMV: 256 threads (8 sgs), 2 rows/sg = 16 rows/TG.
// Caches 2048-elem (n_tok <= 2), 1024-elem (n_tok <= 4), or 512-elem (n_tok > 4) chunks of X in float (<=16 KB).
kernel void quant_gemv_ntok_fsx(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant QuantGemvParams& p [[buffer(3)]],
    threadgroup float* sX [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r0 = tgid * 16u + sgid * 2u;
    bool has_r0 = (r0 < p.n_rows);
    bool has_r1 = (r0 + 1u < p.n_rows);
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);
    device const uchar* p0 = has_r0 ? (W + r0 * row_stride) : W;
    device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;

    uint chunk_cap = (FC_N_TOK <= 2u) ? 2048u : ((FC_N_TOK <= 4u) ? 1024u : 512u);
    float4 a0 = float4(0.0f), b0 = float4(0.0f);
    float4 a1 = float4(0.0f), b1 = float4(0.0f);

    for (uint k_base = 0u; k_base < p.n_cols; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.n_cols - k_base);
        load_sx_chunk(X, p.n_cols, k_base, chunk_elems, chunk_cap, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_r0) {
            uint k_byte_off = quant_row_bytes(FC_QUANT_TYPE, k_base);
            if (FC_N_TOK <= 4u) {
                dot_2rows_chunk_sx<false>(FC_QUANT_TYPE, p0 + k_byte_off, p1 + k_byte_off, has_r1, chunk_elems, chunk_cap, sX, lane, a0, b0, a1, b1);
            } else {
                dot_2rows_chunk_sx<true>(FC_QUANT_TYPE, p0 + k_byte_off, p1 + k_byte_off, has_r1, chunk_elems, chunk_cap, sX, lane, a0, b0, a1, b1);
            }
        }
        if (k_base + chunk_cap < p.n_cols) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (has_r0) {
        a0 = simd_sum(a0);
        if (has_r1) a1 = simd_sum(a1);
        if (FC_N_TOK > 4u) {
            b0 = simd_sum(b0);
            if (has_r1) b1 = simd_sum(b1);
        }
        if (lane == 0u) {
            if (FC_N_TOK > 0u) { Y[0u * p.n_rows + r0] = a0.x; if (has_r1) Y[0u * p.n_rows + r0 + 1u] = a1.x; }
            if (FC_N_TOK > 1u) { Y[1u * p.n_rows + r0] = a0.y; if (has_r1) Y[1u * p.n_rows + r0 + 1u] = a1.y; }
            if (FC_N_TOK > 2u) { Y[2u * p.n_rows + r0] = a0.z; if (has_r1) Y[2u * p.n_rows + r0 + 1u] = a1.z; }
            if (FC_N_TOK > 3u) { Y[3u * p.n_rows + r0] = a0.w; if (has_r1) Y[3u * p.n_rows + r0 + 1u] = a1.w; }
            if (FC_N_TOK > 4u) { Y[4u * p.n_rows + r0] = b0.x; if (has_r1) Y[4u * p.n_rows + r0 + 1u] = b1.x; }
            if (FC_N_TOK > 5u) { Y[5u * p.n_rows + r0] = b0.y; if (has_r1) Y[5u * p.n_rows + r0 + 1u] = b1.y; }
            if (FC_N_TOK > 6u) { Y[6u * p.n_rows + r0] = b0.z; if (has_r1) Y[6u * p.n_rows + r0 + 1u] = b1.z; }
            if (FC_N_TOK > 7u) { Y[7u * p.n_rows + r0] = b0.w; if (has_r1) Y[7u * p.n_rows + r0 + 1u] = b1.w; }
        }
    }
}

// Exact FP32 1-row/sg variant (8 rows/TG) optimal for register-heavy Q6_K/Q8_0.
kernel void quant_gemv_1r_ntok_fsx(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    constant QuantGemvParams& p [[buffer(3)]],
    threadgroup float* sX [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid * 8u + sgid;
    bool valid_r = (r < p.n_rows);
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);
    device const uchar* w_row = valid_r ? (W + r * row_stride) : W;

    uint chunk_cap = (FC_N_TOK <= 2u) ? 2048u : ((FC_N_TOK <= 4u) ? 1024u : 512u);
    float4 a = float4(0.0f);
    float4 b = float4(0.0f);

    for (uint k_base = 0u; k_base < p.n_cols; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.n_cols - k_base);
        load_sx_chunk(X, p.n_cols, k_base, chunk_elems, chunk_cap, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r) {
            uint k_byte_off = quant_row_bytes(FC_QUANT_TYPE, k_base);
            if (FC_N_TOK <= 4u) {
                dot_1row_chunk_sx<false>(FC_QUANT_TYPE, w_row + k_byte_off, chunk_elems, chunk_cap, sX, lane, a, b);
            } else {
                dot_1row_chunk_sx<true>(FC_QUANT_TYPE, w_row + k_byte_off, chunk_elems, chunk_cap, sX, lane, a, b);
            }
        }
        if (k_base + chunk_cap < p.n_cols) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (valid_r) {
        a = simd_sum(a);
        if (FC_N_TOK > 4u) b = simd_sum(b);
        if (lane == 0u) {
            if (FC_N_TOK > 0u) Y[0u * p.n_rows + r] = a.x;
            if (FC_N_TOK > 1u) Y[1u * p.n_rows + r] = a.y;
            if (FC_N_TOK > 2u) Y[2u * p.n_rows + r] = a.z;
            if (FC_N_TOK > 3u) Y[3u * p.n_rows + r] = a.w;
            if (FC_N_TOK > 4u) Y[4u * p.n_rows + r] = b.x;
            if (FC_N_TOK > 5u) Y[5u * p.n_rows + r] = b.y;
            if (FC_N_TOK > 6u) Y[6u * p.n_rows + r] = b.z;
            if (FC_N_TOK > 7u) Y[7u * p.n_rows + r] = b.w;
        }
    }
}

kernel void quant_dequant_rows(
    device const uchar* W [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant QuantGemvParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row = tgid.x;
    if (row >= p.n_rows) return;
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);
    dequant_row_thread(FC_QUANT_TYPE, W + row * row_stride, Out + row * p.n_cols, p.n_cols, 1.0f, tid, 128u);
}

// High-bandwidth 2-rows/sg GEMV (64 threads/TG -> 4 rows/TG) for n_tok=1,
// or 1-row/sg multi-token loop for n_tok=2..8 (or simdgroup_half8x8 in prefill/lm_head).
kernel void quant_gemv(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QuantGemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.n_cols);
    if (FC_N_TOK == 1u) {
        uint r0 = tgid * 4u + sgid * 2u;
        if (r0 >= p.n_rows) return;
        bool has_r1 = (r0 + 1u < p.n_rows);
        device const uchar* p0 = W + r0 * row_stride;
        device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;
        float2 res = dot_2rows_dispatch_sg(FC_QUANT_TYPE, p0, p1, has_r1, X, p.n_cols, lane);
        if (lane == 0u) {
            Y[r0] = res.x;
            if (has_r1) Y[r0 + 1u] = res.y;
        }
    } else {
        uint r0 = tgid * 4u + sgid * 2u;
        if (r0 >= p.n_rows) return;
        bool has_r1 = (r0 + 1u < p.n_rows);
        device const uchar* p0 = W + r0 * row_stride;
        device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;
        for (uint t = 0u; t < p.n_tok; ++t) {
            float2 res = dot_2rows_dispatch_sg(FC_QUANT_TYPE, p0, p1, has_r1, X + t * p.n_cols, p.n_cols, lane);
            if (lane == 0u) {
                Y[t * p.n_rows + r0] = res.x;
                if (has_r1) Y[t * p.n_rows + r0 + 1u] = res.y;
            }
        }
    }
}

// Batched matrix-multiply using simdgroup_half8x8 for Q4_0 / Q8_0 / Q4_K / Q6_K / F16 / F32 (M <= 8 verify window).
// 128 threads (4 simdgroups), 32 output rows per TG, K tiled in 32-element chunks.
kernel void quant_matmul_ntok8_q4_0(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QuantGemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sX[8 * 32];
    threadgroup half sW[32 * 32];
    threadgroup float outTile[8 * 32];

    uint rBase = tgid * 32u;
    uint nBlocks = p.n_cols >> 5;
    uint rowStride = nBlocks * 18u;

    simdgroup_float8x8 C = simdgroup_float8x8(0);

    uint row_in_tile = tid >> 2; // 0..31
    uint sub = tid & 3u;         // 0..3
    uint r = rBase + row_in_tile;
    device const uchar* row_ptr = (r < p.n_rows) ? (W + r * rowStride) : W;

    for (uint b = 0u; b < nBlocks; ++b) {
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint t = idx >> 5;
            uint k = idx & 31u;
            sX[idx] = (t < p.n_tok) ? half(X[t * p.n_cols + (b << 5) + k]) : 0.0h;
        }
        if (r < p.n_rows) {
            device const ushort* u = (device const ushort*)(row_ptr + b * 18u);
            half d = as_type<half>(u[0]);
            uint v = uint(u[1u + 2u * sub]) | (uint(u[2u + 2u * sub]) << 16);
            half4 lo = (half4(v & 0xFu, (v >> 8) & 0xFu, (v >> 16) & 0xFu, (v >> 24) & 0xFu) - 8.0h) * d;
            half4 hi = (half4((v >> 4) & 0xFu, (v >> 12) & 0xFu, (v >> 20) & 0xFu, (v >> 28) & 0xFu) - 8.0h) * d;
            sW[(sub * 4u + 0u) * 32u + row_in_tile] = lo.x;
            sW[(sub * 4u + 1u) * 32u + row_in_tile] = lo.y;
            sW[(sub * 4u + 2u) * 32u + row_in_tile] = lo.z;
            sW[(sub * 4u + 3u) * 32u + row_in_tile] = lo.w;
            sW[(16u + sub * 4u + 0u) * 32u + row_in_tile] = hi.x;
            sW[(16u + sub * 4u + 1u) * 32u + row_in_tile] = hi.y;
            sW[(16u + sub * 4u + 2u) * 32u + row_in_tile] = hi.z;
            sW[(16u + sub * 4u + 3u) * 32u + row_in_tile] = hi.w;
        } else {
            for (uint k = 0; k < 4u; ++k) {
                sW[(sub * 4u + k) * 32u + row_in_tile] = 0.0h;
                sW[(16u + sub * 4u + k) * 32u + row_in_tile] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 A, B;
            simdgroup_load(A, sX + ks * 8u, 32);
            simdgroup_load(B, sW + (ks * 8u) * 32u + sgid * 8u, 32);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C, outTile + sgid * 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < p.n_tok * 32u; idx += 128u) {
        uint t = idx >> 5;
        uint n = idx & 31u;
        if (rBase + n < p.n_rows) {
            Y[t * p.n_rows + rBase + n] = outTile[idx];
        }
    }
}

// ============================================================================
// LoopyQ4_0 (.loopy-pack) aligned 4-row tile helpers (128-bit uint4 + half4)
// ============================================================================

struct PackedMoeGroupedParams {
    uint hidden_size;
    uint moe_ff;
    uint top_k;
    uint n_tok;
    uint expert_slab_stride;
    uint gate_qs_off;
    uint up_qs_off;
    uint down_qs_off;
    uint gate_scales_off;
    uint up_scales_off;
    uint down_scales_off;
    uint _pad;
};

template <typename XPtr>
inline float dot_tile4_packed_q4_0_slice_sg(
    device const uint4* qs_u4,
    device const half4* scales_h4,
    uint tile_r,
    uint n_blocks,
    uint k_blk_base,
    uint cur_blocks,
    XPtr x,
    uint lane)
{
    uint b_grp = lane >> 2;
    uint row_sub = lane & 3u;
    uint tb_base = tile_r * n_blocks + k_blk_base;
    float acc = 0.0f;

    for (uint b = b_grp; b < cur_blocks; b += 8u) {
        uint tb = tb_base + b;
        uint4 qv = qs_u4[tb * 4u + row_sub];
        float d = float(scales_h4[tb][row_sub]);

        auto xp = x + (b << 5);
        float4 xs = float4(0.0f);
        float dot_b = 0.0f;
        #define Q4P_WORD(w_val, off_lo, off_hi) \
            { \
                float4 xa = load_f4(xp + (off_lo)); \
                float4 xb = load_f4(xp + (off_hi)); \
                xs += xa + xb; \
                float4 lo = float4((w_val) & 0xFu, ((w_val) >> 8) & 0xFu, ((w_val) >> 16) & 0xFu, ((w_val) >> 24) & 0xFu); \
                float4 hi = float4(((w_val) >> 4) & 0xFu, ((w_val) >> 12) & 0xFu, ((w_val) >> 20) & 0xFu, ((w_val) >> 28) & 0xFu); \
                dot_b += metal::dot(lo, xa) + metal::dot(hi, xb); \
            }
        Q4P_WORD(qv.x, 0u, 16u)
        Q4P_WORD(qv.y, 4u, 20u)
        Q4P_WORD(qv.z, 8u, 24u)
        Q4P_WORD(qv.w, 12u, 28u)
        #undef Q4P_WORD

        float sum_x = xs.x + xs.y + xs.z + xs.w;
        acc += d * (dot_b - 8.0f * sum_x);
    }
    return acc;
}

template <typename XPtr>
inline float dot_tile4_packed_q4_0_sg(
    device const uint4* qs_u4,
    device const half4* scales_h4,
    uint tile_r,
    uint n_blocks,
    XPtr x,
    uint lane)
{
    float acc = dot_tile4_packed_q4_0_slice_sg(qs_u4, scales_h4, tile_r, n_blocks, 0u, n_blocks, x, lane);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 16u);
    return acc;
}

template <typename XPtr>
inline float2 dot_tile4_gu_packed_q4_0_slice_sg(
    device const uint4* g_qs,
    device const half4* g_scales,
    device const uint4* u_qs,
    device const half4* u_scales,
    uint tile_r,
    uint n_blocks,
    uint k_blk_base,
    uint cur_blocks,
    XPtr x,
    uint lane)
{
    uint b_grp = lane >> 2;
    uint row_sub = lane & 3u;
    uint tb_base = tile_r * n_blocks + k_blk_base;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint b = b_grp; b < cur_blocks; b += 8u) {
        uint tb = tb_base + b;
        uint4 qv_g = g_qs[tb * 4u + row_sub];
        uint4 qv_u = u_qs[tb * 4u + row_sub];
        float d_g = float(g_scales[tb][row_sub]);
        float d_u = float(u_scales[tb][row_sub]);

        auto xp = x + (b << 5);
        float4 xs = float4(0.0f);
        float dot_g = 0.0f;
        float dot_u = 0.0f;
        #define Q4P_GU_STREAM(wg, wu, off_lo, off_hi) \
            { \
                float4 xa = load_f4(xp + (off_lo)); \
                float4 xb = load_f4(xp + (off_hi)); \
                xs += xa + xb; \
                float4 glo = float4((wg) & 0xFu, ((wg) >> 8) & 0xFu, ((wg) >> 16) & 0xFu, ((wg) >> 24) & 0xFu); \
                float4 ghi = float4(((wg) >> 4) & 0xFu, ((wg) >> 12) & 0xFu, ((wg) >> 20) & 0xFu, ((wg) >> 28) & 0xFu); \
                dot_g += metal::dot(glo, xa) + metal::dot(ghi, xb); \
                float4 ulo = float4((wu) & 0xFu, ((wu) >> 8) & 0xFu, ((wu) >> 16) & 0xFu, ((wu) >> 24) & 0xFu); \
                float4 uhi = float4(((wu) >> 4) & 0xFu, ((wu) >> 12) & 0xFu, ((wu) >> 20) & 0xFu, ((wu) >> 28) & 0xFu); \
                dot_u += metal::dot(ulo, xa) + metal::dot(uhi, xb); \
            }
        Q4P_GU_STREAM(qv_g.x, qv_u.x, 0u, 16u)
        Q4P_GU_STREAM(qv_g.y, qv_u.y, 4u, 20u)
        Q4P_GU_STREAM(qv_g.z, qv_u.z, 8u, 24u)
        Q4P_GU_STREAM(qv_g.w, qv_u.w, 12u, 28u)
        #undef Q4P_GU_STREAM

        float sum_x = xs.x + xs.y + xs.z + xs.w;
        float m8 = -8.0f * sum_x;
        acc_g += d_g * (dot_g + m8);
        acc_u += d_u * (dot_u + m8);
    }
    return float2(acc_g, acc_u);
}

inline void dequant_packed_q4_0_tile64_k32_stride(
    device const uint4* qs_u4,
    device const half4* scales_h4,
    uint n_rows,
    uint n_blocks,
    uint rBase,
    uint b_idx,
    threadgroup half* sW,
    uint sw_stride,
    uint tid)
{
    uint row_in_tile = tid >> 2;
    uint word = tid & 3u;
    threadgroup half* dst = sW + row_in_tile * sw_stride;
    if (rBase + row_in_tile >= n_rows || b_idx >= n_blocks) {
        *(threadgroup half4*)(dst + word * 4u)       = half4(0.0h);
        *(threadgroup half4*)(dst + 16u + word * 4u) = half4(0.0h);
        return;
    }
    uint tb = ((rBase >> 2) + (row_in_tile >> 2)) * n_blocks + b_idx;
    uint sub_r = row_in_tile & 3u;
    half d = scales_h4[tb][sub_r];
    device const uint* qp = (device const uint*)(qs_u4 + tb * 4u + sub_r);
    uint v = qp[word];
    *(threadgroup half4*)(dst + word * 4u) =
        (half4(ushort(v & 0xFu), ushort((v >> 8) & 0xFu), ushort((v >> 16) & 0xFu), ushort((v >> 24) & 0xFu)) - 8.0h) * d;
    *(threadgroup half4*)(dst + 16u + word * 4u) =
        (half4(ushort((v >> 4) & 0xFu), ushort((v >> 12) & 0xFu), ushort((v >> 20) & 0xFu), ushort((v >> 28) & 0xFu)) - 8.0h) * d;
}

inline void load_packed_q4_0_blk32_k128_regs(
    device const uint4* qs_u4,
    device const half4* scales_h4,
    uint n_rows,
    uint n_blocks,
    uint rBase,
    uint b_base,
    uint tid,
    thread uint4& qv,
    thread half& d)
{
    uint tile_rel = tid >> 4;
    uint b_loc    = (tid >> 2) & 3u;
    uint sub_r    = tid & 3u;
    uint w_row    = (tile_rel << 2) | sub_r;
    uint b        = b_base + b_loc;
    if (rBase + w_row < n_rows && b < n_blocks) {
        uint tb = ((rBase >> 2) + tile_rel) * n_blocks + b;
        d  = scales_h4[tb][sub_r];
        qv = qs_u4[tb * 4u + sub_r];
    } else {
        d  = 0.0h;
        qv = uint4(0u);
    }
}

inline void store_packed_q4_0_blk32_k128_sw(
    uint4 qv,
    half d,
    threadgroup half* sW,
    uint sw_stride,
    uint tid)
{
    uint tile_rel = tid >> 4;
    uint b_loc    = (tid >> 2) & 3u;
    uint sub_r    = tid & 3u;
    uint w_row    = (tile_rel << 2) | sub_r;
    threadgroup half* dst = sW + w_row * sw_stride + (b_loc << 5);
    #define Q4P_DEQ_W(w_val, word) \
        { \
            *(threadgroup half4*)(dst + (word) * 4u) = \
                (half4(ushort((w_val) & 0xFu), ushort(((w_val) >> 8) & 0xFu), ushort(((w_val) >> 16) & 0xFu), ushort(((w_val) >> 24) & 0xFu)) - 8.0h) * d; \
            *(threadgroup half4*)(dst + 16u + (word) * 4u) = \
                (half4(ushort(((w_val) >> 4) & 0xFu), ushort(((w_val) >> 12) & 0xFu), ushort(((w_val) >> 20) & 0xFu), ushort(((w_val) >> 28) & 0xFu)) - 8.0h) * d; \
        }
    Q4P_DEQ_W(qv.x, 0u)
    Q4P_DEQ_W(qv.y, 1u)
    Q4P_DEQ_W(qv.z, 2u)
    Q4P_DEQ_W(qv.w, 3u)
    #undef Q4P_DEQ_W
}

inline void dequant_packed_q4_0_tile64_k64_stride(
    device const uint4* qs_u4,
    device const half4* scales_h4,
    uint n_rows,
    uint n_blocks,
    uint rBase,
    uint k_base,
    threadgroup half* sW,
    uint sw_stride,
    uint tid)
{
    uint row_in_tile = tid >> 2;
    uint word = tid & 3u;
    threadgroup half* dst = sW + row_in_tile * sw_stride;
    if (rBase + row_in_tile >= n_rows) {
        *(threadgroup half4*)(dst + word * 4u)       = half4(0.0h);
        *(threadgroup half4*)(dst + 16u + word * 4u) = half4(0.0h);
        *(threadgroup half4*)(dst + 32u + word * 4u) = half4(0.0h);
        *(threadgroup half4*)(dst + 48u + word * 4u) = half4(0.0h);
        return;
    }
    uint b0 = k_base >> 5;
    uint tb0 = ((rBase >> 2) + (row_in_tile >> 2)) * n_blocks + b0;
    uint sub_r = row_in_tile & 3u;

    half d0 = scales_h4[tb0][sub_r];
    uint v0 = ((device const uint*)(qs_u4 + tb0 * 4u + sub_r))[word];
    *(threadgroup half4*)(dst + word * 4u) =
        (half4(ushort(v0 & 0xFu), ushort((v0 >> 8) & 0xFu), ushort((v0 >> 16) & 0xFu), ushort((v0 >> 24) & 0xFu)) - 8.0h) * d0;
    *(threadgroup half4*)(dst + 16u + word * 4u) =
        (half4(ushort((v0 >> 4) & 0xFu), ushort((v0 >> 12) & 0xFu), ushort((v0 >> 20) & 0xFu), ushort((v0 >> 28) & 0xFu)) - 8.0h) * d0;

    if (b0 + 1u < n_blocks) {
        uint tb1 = tb0 + 1u;
        half d1 = scales_h4[tb1][sub_r];
        uint v1 = ((device const uint*)(qs_u4 + tb1 * 4u + sub_r))[word];
        *(threadgroup half4*)(dst + 32u + word * 4u) =
            (half4(ushort(v1 & 0xFu), ushort((v1 >> 8) & 0xFu), ushort((v1 >> 16) & 0xFu), ushort((v1 >> 24) & 0xFu)) - 8.0h) * d1;
        *(threadgroup half4*)(dst + 48u + word * 4u) =
            (half4(ushort((v1 >> 4) & 0xFu), ushort((v1 >> 12) & 0xFu), ushort((v1 >> 20) & 0xFu), ushort((v1 >> 28) & 0xFu)) - 8.0h) * d1;
    } else {
        *(threadgroup half4*)(dst + 32u + word * 4u) = half4(0.0h);
        *(threadgroup half4*)(dst + 48u + word * 4u) = half4(0.0h);
    }
}

inline float4 xor_reduce_tile4(float4 v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 16u);
    return v;
}

template <uint NTOK_GROUP, typename SXType>
inline void dot_tile4_packed_q4_0_chunk_sx_16(
    device const uint4* qs_u4,
    device const half4* scales_h4,
    uint tile_r,
    uint n_blocks,
    uint k_blk_base,
    uint cur_blocks,
    uint chunk_stride,
    threadgroup const SXType* sX,
    uint lane,
    thread float4& accA,
    thread float4& accB,
    thread float4& accC,
    thread float4& accD)
{
    uint b_grp = lane >> 2;
    uint row_sub = lane & 3u;
    uint tb_base = tile_r * n_blocks + k_blk_base;

    for (uint b_loc = b_grp; b_loc < cur_blocks; b_loc += 8u) {
        uint tb = tb_base + b_loc;
        uint4 qv = qs_u4[tb * 4u + row_sub];
        uint swz = (b_loc & 7u) << 2;
        uint b_off = b_loc << 5;

        if (sizeof(SXType) == 2u) {
            half d = scales_h4[tb][row_sub];
            #define Q4P_HSX_TAP(t, vec, comp, xe0, xe1) \
                if (FC_N_TOK > t) { \
                    threadgroup const half* base = (threadgroup const half*)(sX + (t) * chunk_stride); \
                    vec.comp += float(metal::dot(hlo, *(threadgroup const half4*)(base + (xe0))) \
                                    + metal::dot(hhi, *(threadgroup const half4*)(base + (xe1)))); \
                }
            #define Q4P_HSX_WORD(w_val, w_idx) \
                { \
                    half4 hlo = (half4(ushort(w_val & 0xFu), ushort((w_val >> 8) & 0xFu), ushort((w_val >> 16) & 0xFu), ushort((w_val >> 24) & 0xFu)) - 8.0h) * d; \
                    half4 hhi = (half4(ushort((w_val >> 4) & 0xFu), ushort((w_val >> 12) & 0xFu), ushort((w_val >> 20) & 0xFu), ushort((w_val >> 28) & 0xFu)) - 8.0h) * d; \
                    uint xe0 = (b_off + (w_idx << 2)) ^ swz; \
                    uint xe1 = xe0 ^ 16u; \
                    Q4P_HSX_TAP(0u, accA, x, xe0, xe1) \
                    Q4P_HSX_TAP(1u, accA, y, xe0, xe1) \
                    Q4P_HSX_TAP(2u, accA, z, xe0, xe1) \
                    Q4P_HSX_TAP(3u, accA, w, xe0, xe1) \
                    if (NTOK_GROUP >= 2u) { \
                        Q4P_HSX_TAP(4u, accB, x, xe0, xe1) \
                        Q4P_HSX_TAP(5u, accB, y, xe0, xe1) \
                        Q4P_HSX_TAP(6u, accB, z, xe0, xe1) \
                        Q4P_HSX_TAP(7u, accB, w, xe0, xe1) \
                    } \
                    if (NTOK_GROUP >= 3u) { \
                        Q4P_HSX_TAP(8u, accC, x, xe0, xe1) \
                        Q4P_HSX_TAP(9u, accC, y, xe0, xe1) \
                        Q4P_HSX_TAP(10u, accC, z, xe0, xe1) \
                        Q4P_HSX_TAP(11u, accC, w, xe0, xe1) \
                        Q4P_HSX_TAP(12u, accD, x, xe0, xe1) \
                        Q4P_HSX_TAP(13u, accD, y, xe0, xe1) \
                        Q4P_HSX_TAP(14u, accD, z, xe0, xe1) \
                        Q4P_HSX_TAP(15u, accD, w, xe0, xe1) \
                    } \
                }
            Q4P_HSX_WORD(qv.x, 0u)
            Q4P_HSX_WORD(qv.y, 1u)
            Q4P_HSX_WORD(qv.z, 2u)
            Q4P_HSX_WORD(qv.w, 3u)
            #undef Q4P_HSX_WORD
            #undef Q4P_HSX_TAP
        } else {
            float d = float(scales_h4[tb][row_sub]);
            float d8 = -8.0f * d;
            #define Q4P_FSX_TAP(t, vec, comp, xe0, xe1) \
                if (FC_N_TOK > t) { \
                    threadgroup const float* base = (threadgroup const float*)(sX + (t) * chunk_stride); \
                    vec.comp += metal::dot(flo, *(threadgroup const float4*)(base + (xe0))) \
                              + metal::dot(fhi, *(threadgroup const float4*)(base + (xe1))); \
                }
            #define Q4P_FSX_WORD(w_val, w_idx) \
                { \
                    float4 flo = metal::fma(float4(w_val & 0xFu, (w_val >> 8) & 0xFu, (w_val >> 16) & 0xFu, (w_val >> 24) & 0xFu), d, d8); \
                    float4 fhi = metal::fma(float4((w_val >> 4) & 0xFu, (w_val >> 12) & 0xFu, (w_val >> 20) & 0xFu, (w_val >> 28) & 0xFu), d, d8); \
                    uint xe0 = (b_off + (w_idx << 2)) ^ swz; \
                    uint xe1 = xe0 ^ 16u; \
                    Q4P_FSX_TAP(0u, accA, x, xe0, xe1) \
                    Q4P_FSX_TAP(1u, accA, y, xe0, xe1) \
                    Q4P_FSX_TAP(2u, accA, z, xe0, xe1) \
                    Q4P_FSX_TAP(3u, accA, w, xe0, xe1) \
                    if (NTOK_GROUP >= 2u) { \
                        Q4P_FSX_TAP(4u, accB, x, xe0, xe1) \
                        Q4P_FSX_TAP(5u, accB, y, xe0, xe1) \
                        Q4P_FSX_TAP(6u, accB, z, xe0, xe1) \
                        Q4P_FSX_TAP(7u, accB, w, xe0, xe1) \
                    } \
                    if (NTOK_GROUP >= 3u) { \
                        Q4P_FSX_TAP(8u, accC, x, xe0, xe1) \
                        Q4P_FSX_TAP(9u, accC, y, xe0, xe1) \
                        Q4P_FSX_TAP(10u, accC, z, xe0, xe1) \
                        Q4P_FSX_TAP(11u, accC, w, xe0, xe1) \
                        Q4P_FSX_TAP(12u, accD, x, xe0, xe1) \
                        Q4P_FSX_TAP(13u, accD, y, xe0, xe1) \
                        Q4P_FSX_TAP(14u, accD, z, xe0, xe1) \
                        Q4P_FSX_TAP(15u, accD, w, xe0, xe1) \
                    } \
                }
            Q4P_FSX_WORD(qv.x, 0u)
            Q4P_FSX_WORD(qv.y, 1u)
            Q4P_FSX_WORD(qv.z, 2u)
            Q4P_FSX_WORD(qv.w, 3u)
            #undef Q4P_FSX_WORD
            #undef Q4P_FSX_TAP
        }
    }
}

template <bool NTOK_GT4, typename SXType>
inline void dot_tile4_packed_q4_0_chunk_sx_cnt(
    device const uint4* qs_u4,
    device const half4* scales_h4,
    uint tile_r,
    uint n_blocks,
    uint k_blk_base,
    uint cur_blocks,
    uint chunk_stride,
    threadgroup const SXType* sX,
    uint lane,
    thread float4& accA,
    thread float4& accB)
{
    float4 dummyC = float4(0.0f), dummyD = float4(0.0f);
    dot_tile4_packed_q4_0_chunk_sx_16<NTOK_GT4 ? 2u : 1u>(
        qs_u4, scales_h4, tile_r, n_blocks, k_blk_base, cur_blocks, chunk_stride, sX, lane, accA, accB, dummyC, dummyD);
}
