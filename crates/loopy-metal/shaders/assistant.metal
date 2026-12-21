// Gemma 4 Assistant (MTP) draft kernels.
// Expects common.metal and quant.metal prepended at compile time.

struct AssistantPreProjParams {
    uint d_main;
    uint d_draft;
    uint token_id;
    float embed_scale;
};

// Build concatenated [main_tok_embd[tok] * sqrt(d_main), h_nextn] into xh[2 * d_main].
// Grid: (1, 1, 1), Threads/TG: (256, 1, 1).
kernel void assistant_build_xh(
    device const uchar* main_tok_embd [[buffer(0)]], // FC_QUANT_TYPE
    device const float* h_nextn       [[buffer(1)]], // [d_main]
    device float* xh_out              [[buffer(2)]], // [2 * d_main]
    constant AssistantPreProjParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.d_main);
    dequant_row_thread(
        FC_QUANT_TYPE,
        main_tok_embd + p.token_id * row_stride,
        xh_out,
        p.d_main,
        p.embed_scale,
        tid,
        256u);
    for (uint i = tid; i < p.d_main; i += 256u) {
        xh_out[p.d_main + i] = h_nextn[i];
    }
}

// Same as assistant_build_xh, but reads token_id from token_ids[p.token_id] on GPU (for zero-CPU-sync multi-step MTP).
kernel void assistant_build_xh_from_buf(
    device const uchar* main_tok_embd [[buffer(0)]],
    device const float* h_nextn       [[buffer(1)]],
    device const uint* token_ids      [[buffer(2)]],
    device float* xh_out              [[buffer(3)]],
    constant AssistantPreProjParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint tok = token_ids[p.token_id];
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.d_main);
    dequant_row_thread(
        FC_QUANT_TYPE,
        main_tok_embd + tok * row_stride,
        xh_out,
        p.d_main,
        p.embed_scale,
        tid,
        256u);
    for (uint i = tid; i < p.d_main; i += 256u) {
        xh_out[p.d_main + i] = h_nextn[i];
    }
}

struct AssistantQNormRopeParams {
    uint n_q_heads;
    uint head_dim;
    uint pos;
    uint rope_n_dims;
    uint has_rope_freqs;
    float rope_theta;
    float eps;
    uint _pad;
};

// In-place Q RMSNorm + NEOX split-half RoPE for assistant layers (which share main KV caches!).
// Grid: (n_q_heads, 1, 1), Threads/TG: (256, 1, 1).
kernel void assistant_q_norm_rope(
    device float* q               [[buffer(0)]], // [n_q_heads, head_dim]
    device const float* q_norm_w  [[buffer(1)]], // [head_dim]
    device const float* rope_freqs [[buffer(2)]], // [head_dim / 2]
    constant AssistantQNormRopeParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint q_head = tgid;
    if (q_head >= p.n_q_heads) return;

    uint half_dim = p.head_dim >> 1;
    bool active = (tid < half_dim);
    uint base = q_head * p.head_dim;

    float x0 = active ? q[base + tid] : 0.0f;
    float x1 = active ? q[base + tid + half_dim] : 0.0f;

    threadgroup float sg_sums[512];
    float sq = active ? (x0 * x0 + x1 * x1) : 0.0f;
    sq = simd_sum(sq);
    if (lane == 0u) sg_sums[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    float nx0 = active ? (x0 * inv_rms * q_norm_w[tid]) : 0.0f;
    float nx1 = active ? (x1 * inv_rms * q_norm_w[tid + half_dim]) : 0.0f;

    uint eff_rope_dims = (p.rope_n_dims > 0u && p.rope_n_dims < p.head_dim) ? p.rope_n_dims : p.head_dim;
    if (eff_rope_dims == p.head_dim) {
        if (!active) return;
        float angle = 0.0f;
        if (!FC_IS_SWA && p.has_rope_freqs != 0u) {
            float rf = rope_freqs[tid];
            if (isfinite(rf) && rf > 0.0f && rf < 1.0e10f) {
                float freq = metal::precise::pow(p.rope_theta, -2.0f * float(tid) / float(eff_rope_dims));
                angle = (float(p.pos) * freq) / rf;
            }
        } else {
            float freq = metal::precise::pow(p.rope_theta, -2.0f * float(tid) / float(eff_rope_dims));
            angle = float(p.pos) * freq;
        }

        float c = metal::precise::cos(angle);
        float s = metal::precise::sin(angle);
        q[base + tid]            = nx0 * c - nx1 * s;
        q[base + tid + half_dim] = nx0 * s + nx1 * c;
    } else {
        uint rope_half = eff_rope_dims >> 1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            sg_sums[tid]            = nx0;
            sg_sums[tid + half_dim] = nx1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active) return;
        if (tid < rope_half) {
            float a0 = sg_sums[tid];
            float a1 = sg_sums[tid + rope_half];
            float angle = 0.0f;
            if (!FC_IS_SWA && p.has_rope_freqs != 0u) {
                float rf = rope_freqs[tid];
                if (isfinite(rf) && rf > 0.0f && rf < 1.0e10f) {
                    float freq = metal::precise::pow(p.rope_theta, -2.0f * float(tid) / float(eff_rope_dims));
                    angle = (float(p.pos) * freq) / rf;
                }
            } else {
                float freq = metal::precise::pow(p.rope_theta, -2.0f * float(tid) / float(eff_rope_dims));
                angle = float(p.pos) * freq;
            }
            float c = metal::precise::cos(angle);
            float s = metal::precise::sin(angle);
            q[base + tid]             = a0 * c - a1 * s;
            q[base + tid + rope_half] = a0 * s + a1 * c;
        }
        if (tid >= eff_rope_dims) q[base + tid] = sg_sums[tid];
        if (tid + half_dim >= eff_rope_dims) q[base + tid + half_dim] = sg_sums[tid + half_dim];
    }
}

struct ScaleAddResParams {
    uint hidden_size;
    uint n_tok;
    float eps;
    float layer_output_scale;
};

// Computes out[t] = (rms_norm(x[t], norm_w) + res[t]) * layer_output_scale (used for assistant MLP residual + scale).
kernel void rmsnorm_add_res_scale(
    device const float* x      [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device const float* res    [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant ScaleAddResParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    uint off = t * p.hidden_size;
    device const float* xp = x + off;
    device const float* rp = res + off;
    device float* op = out + off;

    threadgroup float sg_sums[512];
    float sq = 0.0f;
    uint vec_n = p.hidden_size & ~3u;
    for (uint i = tid * 4u; i < vec_n; i += 1024u) {
        float4 v = *(device const float4*)(xp + i);
        sq += metal::dot(v, v);
    }
    for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
        float v = xp[i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) sg_sums[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint i = tid * 4u; i < vec_n; i += 1024u) {
        float4 v = *(device const float4*)(xp + i);
        float4 w = *(device const float4*)(norm_w + i);
        float4 r = *(device const float4*)(rp + i);
        *(device float4*)(op + i) = (v * inv_rms * w + r) * p.layer_output_scale;
    }
    for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
        op[i] = (xp[i] * inv_rms * norm_w[i] + rp[i]) * p.layer_output_scale;
    }
}

struct CopySliceParams {
    uint src_offset_elems;
    uint dst_offset_elems;
    uint count_elems;
    uint _pad;
};

// Copies count_elems floats on GPU (used to extract h_nextn from last accepted verify token without CPU sync).
kernel void copy_f32_slice(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant CopySliceParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.count_elems) {
        dst[p.dst_offset_elems + tid] = src[p.src_offset_elems + tid];
    }
}

struct AssistantShortlistParams {
    uint v_short;
    uint d_draft;
    float softcap;
    uint count;
};

inline float apply_shortlist_softcap(float x, float cap) {
    if (!FC_USE_SOFTCAP || cap <= 0.0f) return x;
    float r = clamp(x / cap, -15.0f, 15.0f);
    return cap * tanh(r);
}

// Stage 1: Fused shortlist LM-head projection + per-group max/sum_exp for MTP draft probs.
// Each 256-thread TG (8 simdgroups) evaluates 16 shortlist vocab IDs sharing TG-cached h_draft.
// Grid: (ceil(v_short / 16), 1, 1), Threads/TG: (256, 1, 1), TG mem: d_draft * sizeof(float).
kernel void assistant_shortlist_lm_head_stage1(
    device const uchar* draft_lm_head [[buffer(0)]],
    device const uint* shortlist_ids  [[buffer(1)]],
    device const float* h_draft       [[buffer(2)]],
    device float* partial_vals        [[buffer(3)]],
    device uint* partial_idxs         [[buffer(4)]],
    device float* partial_sum_exp     [[buffer(5)]],
    constant AssistantShortlistParams& p [[buffer(6)]],
    threadgroup float* sX             [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    for (uint i = tid; i < p.d_draft; i += 256u) {
        sX[i] = h_draft[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.d_draft);
    uint i0 = tgid * 16u + sgid * 2u;
    uint i1 = i0 + 1u;
    bool has0 = (i0 < p.v_short);
    bool has1 = (i1 < p.v_short);

    float v0 = -INFINITY;
    float v1 = -INFINITY;
    uint id0 = 0xFFFFFFFFu;
    uint id1 = 0xFFFFFFFFu;

    if (has0) {
        id0 = shortlist_ids[i0];
        if (has1) id1 = shortlist_ids[i1];
        device const uchar* r0 = draft_lm_head + id0 * row_stride;
        device const uchar* r1 = has1 ? (draft_lm_head + id1 * row_stride) : r0;
        float2 res = dot_2rows_dispatch_sg(FC_QUANT_TYPE, r0, r1, has1, sX, p.d_draft, lane);
        v0 = apply_shortlist_softcap(res.x, p.softcap);
        if (has1) v1 = apply_shortlist_softcap(res.y, p.softcap);
    }

    threadgroup float s_vals[16];
    threadgroup uint  s_ids[16];
    if (lane == 0u) {
        s_vals[sgid * 2u + 0u] = v0;
        s_ids [sgid * 2u + 0u] = id0;
        s_vals[sgid * 2u + 1u] = v1;
        s_ids [sgid * 2u + 1u] = id1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float lv = (lane < 16u) ? s_vals[lane] : -INFINITY;
        uint  li = (lane < 16u) ? s_ids[lane] : 0xFFFFFFFFu;
        float vmax = simd_max(lv);
        uint  best_id = simd_min((lv == vmax) ? li : 0xFFFFFFFFu);
        float e = (lane < 16u && lv > -INFINITY && isfinite(vmax)) ? metal::exp(lv - vmax) : 0.0f;
        float sum_e = simd_sum(e);
        if (lane == 0u) {
            partial_vals[tgid]    = vmax;
            partial_idxs[tgid]    = best_id;
            partial_sum_exp[tgid] = sum_e;
        }
    }
}

// Stage 2: Reduces shortlist group maxima and rescaled sum_exp to global (best_vocab_id, best_prob).
// Grid: (1, 1, 1), Threads/TG: (256, 1, 1).
kernel void assistant_shortlist_lm_head_stage2(
    device const float* vals_in     [[buffer(0)]],
    device const uint* idxs_in      [[buffer(1)]],
    device const float* sum_exp_in  [[buffer(2)]],
    device uint* out_token          [[buffer(3)]],
    device float* out_prob          [[buffer(4)]],
    constant AssistantShortlistParams& p [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    threadgroup float s_gmax;
    threadgroup uint  s_gidx;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.count; i += 256u) {
        float v = vals_in[i];
        uint idx = idxs_in[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    float sg_max = simd_max(best_v);
    uint  sg_idx = simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) {
        s_v[sgid] = sg_max;
        s_i[sgid] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float v = (lane < 8u) ? s_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
        float gm = simd_max(v);
        uint  gi = simd_min((v == gm) ? i : 0xFFFFFFFFu);
        if (lane == 0u) {
            s_gmax = gm;
            s_gidx = gi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = s_gmax;
    float local_se = 0.0f;
    if (isfinite(gmax)) {
        for (uint i = tid; i < p.count; i += 256u) {
            float vm = vals_in[i];
            float se = sum_exp_in[i];
            if (se > 0.0f && isfinite(vm)) {
                local_se += se * metal::exp(vm - gmax);
            }
        }
    }

    float sg_se = simd_sum(local_se);
    if (lane == 0u) {
        s_v[sgid] = sg_se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float total_se = simd_sum((lane < 8u) ? s_v[lane] : 0.0f);
        if (lane == 0u) {
            out_token[0] = s_gidx;
            out_prob[0]  = (isfinite(gmax) && total_se > 0.0f) ? (1.0f / total_se) : 0.0f;
        }
    }
}
