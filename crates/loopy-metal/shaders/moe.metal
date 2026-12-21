// Strata-style zero-CPU-sync grouped MoE kernels for Gemma 4.
// Expects common.metal and quant.metal prepended at compile time.

struct MoeRouterParams {
    uint hidden_size;
    uint n_experts;
    uint top_k;
    uint n_tok;
    uint moe_ff;
    uint gu_rows_per_tg;
    uint down_rows_per_tg;
    float eps;
};

// Bit 31 of gu_rows_per_tg: the grouped kernels of the Inkling 2 suite run the plan. Their grid is
// (active experts, row threadgroups), and the two fields hold the row threadgroup counts.
constant uint MOE_PLAN_SLOT_MAJOR = 0x80000000u;

inline void moe_plan_set_dispatch(device MoePlan* plan, constant MoeRouterParams& p, uint na) {
    if ((p.gu_rows_per_tg & MOE_PLAN_SLOT_MAJOR) != 0u) {
        plan->gu_dispatch.threadgroups_x = max(na, 1u);
        plan->gu_dispatch.threadgroups_y = p.gu_rows_per_tg & ~MOE_PLAN_SLOT_MAJOR;
        plan->down_dispatch.threadgroups_x = max(na, 1u);
        plan->down_dispatch.threadgroups_y = p.down_rows_per_tg;
    } else {
        plan->gu_dispatch.threadgroups_x = (p.moe_ff + p.gu_rows_per_tg - 1u) / p.gu_rows_per_tg;
        plan->gu_dispatch.threadgroups_y = na;
        plan->down_dispatch.threadgroups_x = (p.hidden_size + p.down_rows_per_tg - 1u) / p.down_rows_per_tg;
        plan->down_dispatch.threadgroups_y = na;
    }
    plan->gu_dispatch.threadgroups_z = 1u;
    plan->gu_dispatch._pad = 0u;
    plan->down_dispatch.threadgroups_z = 1u;
    plan->down_dispatch._pad = 0u;
}

// One threadgroup (256 threads) per layer.
// Computes router logits, softmax, top-k renormalization + down_exps.scale,
// deduplicates active experts across n_tok = 1..8, and populates MoePlan + indirect dispatch args.
kernel void moe_router_and_plan(
    device const float* attn_out        [[buffer(0)]], // [n_tok, hidden_size]
    device const uchar* gate_inp_weight [[buffer(1)]], // [n_experts, hidden_size] (FC_QUANT_TYPE)
    device const float* gate_inp_scale  [[buffer(2)]], // [hidden_size]
    device const float* down_exps_scale [[buffer(3)]], // [n_experts]
    device MoePlan* plan                [[buffer(4)]],
    constant MoeRouterParams& p         [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_tmp[4096];
    threadgroup float s_logits[MOE_MAX_EXPERTS];
    threadgroup int   s_expert_to_slot[MOE_MAX_EXPERTS];
    threadgroup float s_sg_sums[8];
    threadgroup uint  s_num_active;

    if (tid < p.n_experts) {
        s_expert_to_slot[tid] = -1;
    }
    if (tid == 0u) {
        s_num_active = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    float inv_sqrt_d = rsqrt(float(p.hidden_size));

    for (uint t = 0u; t < p.n_tok; ++t) {
        device const float* xt = attn_out + t * p.hidden_size;

        // 1. RMSNorm(attn_out[t]) without weight -> * (1/sqrt(d)) * gate_inp_scale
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
                s_sg_sums[0] = rsqrt(total_sq / float(p.hidden_size) + p.eps) * inv_sqrt_d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scale_factor = s_sg_sums[0];
        if (p.hidden_size <= 4096u) {
            for (uint i = tid; i < p.hidden_size; i += 256u) {
                s_tmp[i] = xt[i] * scale_factor * gate_inp_scale[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Compute gate_inp_weight @ s_tmp across all n_experts (8 simdgroups).
        for (uint e = sgid; e < p.n_experts; e += 8u) {
            device const uchar* w_row = gate_inp_weight + e * row_stride;
            float2 dval = dot_2rows_dispatch_sg(
                FC_QUANT_TYPE,
                w_row,
                w_row,
                false,
                (threadgroup const float*)s_tmp,
                p.hidden_size,
                lane);
            if (lane == 0u) {
                s_logits[e] = dval.x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Softmax + top-k + renormalization + grouped plan insertion (done in sg 0 / thread 0).
        if (sgid == 0u) {
            float local_max = -INFINITY;
            for (uint e = lane; e < p.n_experts; e += 32u) {
                local_max = max(local_max, s_logits[e]);
            }
            float max_l = simd_max(local_max);

            float local_sum = 0.0f;
            for (uint e = lane; e < p.n_experts; e += 32u) {
                float p_e = exp(s_logits[e] - max_l);
                s_logits[e] = p_e;
                local_sum += p_e;
            }
            float sum_exp = simd_sum(local_sum);
            float inv_sum = 1.0f / sum_exp;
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
                    if (pe > best_p) {
                        best_p = pe;
                        best_e = e;
                    }
                }
                chosen_e[k] = best_e;
                chosen_p[k] = max(best_p, 0.0f);
                sum_topk += chosen_p[k];
                s_logits[best_e] = -2.0f;
            }

            float denom = max(sum_topk, 6.103515625e-5f);
            float inv_denom = 1.0f / denom;

            for (uint k = 0u; k < p.top_k; ++k) {
                uint e = chosen_e[k];
                float w = chosen_p[k] * inv_denom * down_exps_scale[e];

                int slot = s_expert_to_slot[e];
                if (slot < 0) {
                    slot = int(s_num_active);
                    s_expert_to_slot[e] = slot;
                    plan->active_expert_ids[slot] = e;
                    plan->expert_tok_counts[slot] = 0u;
                    s_num_active += 1u;
                }
                uint c = plan->expert_tok_counts[slot];
                uint idx = uint(slot) * MOE_PLAN_MAX_TOKENS + c;
                plan->expert_tok_indices[idx] = t;
                plan->expert_tok_kslot[idx] = k;
                plan->expert_tok_weights[idx] = w;
                plan->expert_tok_counts[slot] = c + 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint na = s_num_active;
        plan->num_active = na;
        plan->n_tok = p.n_tok;
        plan->top_k = p.top_k;
        plan->_pad0 = 0u;

        moe_plan_set_dispatch(plan, p, na);
    }
}

// ============================================================================
// 3-Stage Parallel Router + Plan Builder (saturates all 32 GPU cores!)
// ============================================================================

// Stage 1: Normalize attn_out[t] -> router_tmp[t] across n_tok threadgroups.
// Single-pass float4 register cache for hidden_size <= 4096 (4-aligned). Grid: (n_tok, 1, 1), Threads: (256, 1, 1).
kernel void moe_router_prep(
    device const float* attn_out       [[buffer(0)]],
    device const float* gate_inp_scale [[buffer(1)]],
    device float* router_tmp           [[buffer(2)]],
    constant MoeRouterParams& p        [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;

    device const float* xt = attn_out + t * p.hidden_size;
    device float* out_t = router_tmp + t * p.hidden_size;
    threadgroup float s_sg_sums[8];
    float inv_sqrt_d = rsqrt(float(p.hidden_size));

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        uint i2 = i0 + 2048u;
        uint i3 = i0 + 3072u;
        float4 v0 = (i0 < p.hidden_size) ? *(device const float4*)(xt + i0) : float4(0.0f);
        float4 v1 = (i1 < p.hidden_size) ? *(device const float4*)(xt + i1) : float4(0.0f);
        float4 v2 = (i2 < p.hidden_size) ? *(device const float4*)(xt + i2) : float4(0.0f);
        float4 v3 = (i3 < p.hidden_size) ? *(device const float4*)(xt + i3) : float4(0.0f);
        float sq = metal::dot(v0, v0) + metal::dot(v1, v1) + metal::dot(v2, v2) + metal::dot(v3, v3);
        float scale_factor = rsqrt(tg_sum_256(sq, sgid, lane, s_sg_sums) / float(p.hidden_size) + p.eps) * inv_sqrt_d;
        if (i0 < p.hidden_size) *(device float4*)(out_t + i0) = v0 * scale_factor * *(device const float4*)(gate_inp_scale + i0);
        if (i1 < p.hidden_size) *(device float4*)(out_t + i1) = v1 * scale_factor * *(device const float4*)(gate_inp_scale + i1);
        if (i2 < p.hidden_size) *(device float4*)(out_t + i2) = v2 * scale_factor * *(device const float4*)(gate_inp_scale + i2);
        if (i3 < p.hidden_size) *(device float4*)(out_t + i3) = v3 * scale_factor * *(device const float4*)(gate_inp_scale + i3);
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float v = xt[i];
        sq += v * v;
    }
    float scale_factor = rsqrt(tg_sum_256(sq, sgid, lane, s_sg_sums) / float(p.hidden_size) + p.eps) * inv_sqrt_d;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        out_t[i] = xt[i] * scale_factor * gate_inp_scale[i];
    }
}

inline float4 load_unquant_f4(uint qtype, device const uchar* base, uint idx) {
    if (qtype == GGML_TYPE_F32) {
        return *(device const float4*)((device const float*)base + idx);
    } else if (qtype == GGML_TYPE_F16) {
        return float4(*(device const half4*)((device const half*)base + idx));
    } else {
        ushort4 u = *(device const ushort4*)((device const ushort*)base + idx);
        return float4(bf16_to_float(u.x), bf16_to_float(u.y), bf16_to_float(u.z), bf16_to_float(u.w));
    }
}

inline float load_unquant_f1(uint qtype, device const uchar* base, uint idx) {
    if (qtype == GGML_TYPE_F32) {
        return ((device const float*)base)[idx];
    } else if (qtype == GGML_TYPE_F16) {
        return float(((device const half*)base)[idx]);
    } else {
        return bf16_to_float(((device const ushort*)base)[idx]);
    }
}

// Stage 2: High-occupancy 4-simdgroup/expert router GEMV (512 warps for 128 experts = 16 warps/core!).
// Evaluates all FC_N_TOK verify tokens in one pass over gate_inp_weight.
// Grid: (n_experts, 1, 1), Threads/TG: (128, 1, 1).
// Stage 2: High-occupancy 4-simdgroup/expert router GEMV (supports 2-slice grid.y = 2 for n_tok = 9..=16).
// Evaluates up to 8 verify tokens per slice in one pass over gate_inp_weight.
// Grid: (n_experts, n_slices, 1), Threads/TG: (128, 1, 1).
kernel void moe_router_logits(
    device const uchar* gate_inp_weight [[buffer(0)]],
    device const float* router_tmp      [[buffer(1)]],
    device float* router_logits         [[buffer(2)]],
    constant MoeRouterParams& p         [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint r = tgid.x;
    uint tok_base = tgid.y * 8u;
    if (r >= p.n_experts || tok_base >= p.n_tok) return;
    uint slice_toks = min(FC_N_TOK, p.n_tok - tok_base);

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* w_row = gate_inp_weight + r * row_stride;
    device const float* rt_slice = router_tmp + tok_base * p.hidden_size;

    float4 a = float4(0.0f);
    float4 b = float4(0.0f);
    float4 c = float4(0.0f);
    float4 d = float4(0.0f);

    if (FC_QUANT_TYPE == GGML_TYPE_F32 || FC_QUANT_TYPE == GGML_TYPE_F16 || FC_QUANT_TYPE == GGML_TYPE_BF16) {
        if ((p.hidden_size & 3u) == 0u) {
            for (uint i = tid * 4u; i < p.hidden_size; i += 512u) {
                float4 wv = load_unquant_f4(FC_QUANT_TYPE, w_row, i);
                if (FC_N_TOK == 1u) {
                    a.x += metal::dot(wv, *(device const float4*)(rt_slice + i));
                } else {
                    #define ROUTER_F4_TAP(t, vec, comp) \
                        if (FC_N_TOK > t && (t) < slice_toks) vec.comp += metal::dot(wv, *(device const float4*)(rt_slice + (t) * p.hidden_size + i));
                    ROUTER_F4_TAP(0u, a, x);
                    ROUTER_F4_TAP(1u, a, y);
                    ROUTER_F4_TAP(2u, a, z);
                    ROUTER_F4_TAP(3u, a, w);
                    if (FC_N_TOK > 4u) {
                        ROUTER_F4_TAP(4u, b, x);
                        ROUTER_F4_TAP(5u, b, y);
                        ROUTER_F4_TAP(6u, b, z);
                        ROUTER_F4_TAP(7u, b, w);
                    }
                    if (FC_N_TOK > 8u) {
                        ROUTER_F4_TAP(8u, c, x);
                        ROUTER_F4_TAP(9u, c, y);
                        ROUTER_F4_TAP(10u, c, z);
                        ROUTER_F4_TAP(11u, c, w);
                    }
                    if (FC_N_TOK > 12u) {
                        ROUTER_F4_TAP(12u, d, x);
                        ROUTER_F4_TAP(13u, d, y);
                        ROUTER_F4_TAP(14u, d, z);
                        ROUTER_F4_TAP(15u, d, w);
                    }
                    #undef ROUTER_F4_TAP
                }
            }
        } else {
            for (uint i = tid; i < p.hidden_size; i += 128u) {
                float wv = load_unquant_f1(FC_QUANT_TYPE, w_row, i);
                for (uint t = 0u; t < slice_toks; ++t) {
                    float xv = rt_slice[t * p.hidden_size + i];
                    if (t < 4u)       a[t] += wv * xv;
                    else if (t < 8u)  b[t - 4u] += wv * xv;
                    else if (t < 12u) c[t - 8u] += wv * xv;
                    else              d[t - 12u] += wv * xv;
                }
            }
        }
        a = simd_sum(a);
        if (FC_N_TOK > 4u && slice_toks > 4u)  b = simd_sum(b);
        if (FC_N_TOK > 8u && slice_toks > 8u)  c = simd_sum(c);
        if (FC_N_TOK > 12u && slice_toks > 12u) d = simd_sum(d);
    } else if (FC_QUANT_TYPE == GGML_TYPE_Q4_0) {
        uint n_blocks = p.hidden_size >> 5;
        uint b_start = sgid * 8u + (lane >> 2);
        uint sub = lane & 3u;
        for (uint blk = b_start; blk < n_blocks; blk += 32u) {
            device const ushort* u0 = (device const ushort*)(w_row + blk * 18u);
            float d0 = float(as_type<half>(u0[0]));
            uint v0 = uint(u0[1u + 2u * sub]) | (uint(u0[2u + 2u * sub]) << 16);
            float4 lo0 = (float4(v0 & 0xFu, (v0 >> 8) & 0xFu, (v0 >> 16) & 0xFu, (v0 >> 24) & 0xFu) - 8.0f) * d0;
            float4 hi0 = (float4((v0 >> 4) & 0xFu, (v0 >> 12) & 0xFu, (v0 >> 20) & 0xFu, (v0 >> 28) & 0xFu) - 8.0f) * d0;
            uint x_off = (blk << 5) + (sub << 2);
            #define ROUTER_Q4_TAP(t, vec, comp) \
                if (FC_N_TOK > t && (t) < slice_toks) { \
                    device const float* xp = rt_slice + (t) * p.hidden_size + x_off; \
                    vec.comp += metal::dot(lo0, *(device const float4*)xp) + metal::dot(hi0, *(device const float4*)(xp + 16u)); \
                }
            ROUTER_Q4_TAP(0u, a, x);
            if (FC_N_TOK > 1u) {
                ROUTER_Q4_TAP(1u, a, y);
                ROUTER_Q4_TAP(2u, a, z);
                ROUTER_Q4_TAP(3u, a, w);
                if (FC_N_TOK > 4u) {
                    ROUTER_Q4_TAP(4u, b, x);
                    ROUTER_Q4_TAP(5u, b, y);
                    ROUTER_Q4_TAP(6u, b, z);
                    ROUTER_Q4_TAP(7u, b, w);
                }
                if (FC_N_TOK > 8u) {
                    ROUTER_Q4_TAP(8u, c, x);
                    ROUTER_Q4_TAP(9u, c, y);
                    ROUTER_Q4_TAP(10u, c, z);
                    ROUTER_Q4_TAP(11u, c, w);
                }
                if (FC_N_TOK > 12u) {
                    ROUTER_Q4_TAP(12u, d, x);
                    ROUTER_Q4_TAP(13u, d, y);
                    ROUTER_Q4_TAP(14u, d, z);
                    ROUTER_Q4_TAP(15u, d, w);
                }
            }
            #undef ROUTER_Q4_TAP
        }
        a = simd_sum(a);
        if (FC_N_TOK > 4u && slice_toks > 4u)  b = simd_sum(b);
        if (FC_N_TOK > 8u && slice_toks > 8u)  c = simd_sum(c);
        if (FC_N_TOK > 12u && slice_toks > 12u) d = simd_sum(d);
    } else if (FC_QUANT_TYPE == GGML_TYPE_Q8_0) {
        uint n_blocks = p.hidden_size >> 5;
        uint b_start = sgid * 8u + (lane >> 2);
        uint sub = lane & 3u;
        uint qoff = 1u + 4u * sub;
        for (uint blk = b_start; blk < n_blocks; blk += 32u) {
            device const ushort* u0 = (device const ushort*)(w_row + blk * 34u);
            float d0 = float(as_type<half>(u0[0]));
            char2 c0 = as_type<char2>(u0[qoff + 0u]); char2 c1 = as_type<char2>(u0[qoff + 1u]);
            char2 c2 = as_type<char2>(u0[qoff + 2u]); char2 c3 = as_type<char2>(u0[qoff + 3u]);
            float4 q0a = float4(c0.x, c0.y, c1.x, c1.y) * d0;
            float4 q0b = float4(c2.x, c2.y, c3.x, c3.y) * d0;
            uint x_off = (blk << 5) + (sub << 3);
            #define ROUTER_Q8_TAP(t, vec, comp) \
                if (FC_N_TOK > t && (t) < slice_toks) { \
                    device const float* xp = rt_slice + (t) * p.hidden_size + x_off; \
                    vec.comp += metal::dot(q0a, *(device const float4*)xp) + metal::dot(q0b, *(device const float4*)(xp + 4u)); \
                }
            ROUTER_Q8_TAP(0u, a, x);
            if (FC_N_TOK > 1u) {
                ROUTER_Q8_TAP(1u, a, y);
                ROUTER_Q8_TAP(2u, a, z);
                ROUTER_Q8_TAP(3u, a, w);
                if (FC_N_TOK > 4u) {
                    ROUTER_Q8_TAP(4u, b, x);
                    ROUTER_Q8_TAP(5u, b, y);
                    ROUTER_Q8_TAP(6u, b, z);
                    ROUTER_Q8_TAP(7u, b, w);
                }
                if (FC_N_TOK > 8u) {
                    ROUTER_Q8_TAP(8u, c, x);
                    ROUTER_Q8_TAP(9u, c, y);
                    ROUTER_Q8_TAP(10u, c, z);
                    ROUTER_Q8_TAP(11u, c, w);
                }
                if (FC_N_TOK > 12u) {
                    ROUTER_Q8_TAP(12u, d, x);
                    ROUTER_Q8_TAP(13u, d, y);
                    ROUTER_Q8_TAP(14u, d, z);
                    ROUTER_Q8_TAP(15u, d, w);
                }
            }
            #undef ROUTER_Q8_TAP
        }
        a = simd_sum(a);
        if (FC_N_TOK > 4u && slice_toks > 4u)  b = simd_sum(b);
        if (FC_N_TOK > 8u && slice_toks > 8u)  c = simd_sum(c);
        if (FC_N_TOK > 12u && slice_toks > 12u) d = simd_sum(d);
    } else {
        if (sgid == 0u) {
            if (FC_N_TOK == 1u) {
                float2 dv = dot_2rows_dispatch_sg(FC_QUANT_TYPE, w_row, w_row, false, rt_slice, p.hidden_size, lane);
                a.x = dv.x;
            } else if (FC_N_TOK <= 8u) {
                float4 dummyA, dummyB;
                dot_2rows_ntok_dispatch_sg(FC_QUANT_TYPE, w_row, w_row, false, rt_slice, slice_toks, p.hidden_size, lane, a, b, dummyA, dummyB);
            } else {
                for (uint t = 0u; t < slice_toks; ++t) {
                    float2 dv = dot_2rows_dispatch_sg(FC_QUANT_TYPE, w_row, w_row, false, rt_slice + t * p.hidden_size, p.hidden_size, lane);
                    if (t < 4u)       a[t] = dv.x;
                    else if (t < 8u)  b[t - 4u] = dv.x;
                    else if (t < 12u) c[t - 8u] = dv.x;
                    else              d[t - 12u] = dv.x;
                }
            }
        }
    }

    threadgroup float4 s_sg_a[4];
    threadgroup float4 s_sg_b[4];
    threadgroup float4 s_sg_c[4];
    threadgroup float4 s_sg_d[4];
    if (lane == 0u) {
        s_sg_a[sgid] = a;
        if (FC_N_TOK > 4u && slice_toks > 4u)  s_sg_b[sgid] = b;
        if (FC_N_TOK > 8u && slice_toks > 8u)  s_sg_c[sgid] = c;
        if (FC_N_TOK > 12u && slice_toks > 12u) s_sg_d[sgid] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float4 sa = s_sg_a[0] + s_sg_a[1] + s_sg_a[2] + s_sg_a[3];
        if (FC_N_TOK == 1u) {
            router_logits[r] = sa.x;
        } else {
            float4 sb = (FC_N_TOK > 4u && slice_toks > 4u)  ? (s_sg_b[0] + s_sg_b[1] + s_sg_b[2] + s_sg_b[3]) : float4(0.0f);
            float4 sc = (FC_N_TOK > 8u && slice_toks > 8u)  ? (s_sg_c[0] + s_sg_c[1] + s_sg_c[2] + s_sg_c[3]) : float4(0.0f);
            float4 sd = (FC_N_TOK > 12u && slice_toks > 12u) ? (s_sg_d[0] + s_sg_d[1] + s_sg_d[2] + s_sg_d[3]) : float4(0.0f);
            if (FC_N_TOK > 0u && 0u < slice_toks)   router_logits[(tok_base + 0u) * p.n_experts + r]  = sa.x;
            if (FC_N_TOK > 1u && 1u < slice_toks)   router_logits[(tok_base + 1u) * p.n_experts + r]  = sa.y;
            if (FC_N_TOK > 2u && 2u < slice_toks)   router_logits[(tok_base + 2u) * p.n_experts + r]  = sa.z;
            if (FC_N_TOK > 3u && 3u < slice_toks)   router_logits[(tok_base + 3u) * p.n_experts + r]  = sa.w;
            if (FC_N_TOK > 4u && 4u < slice_toks)   router_logits[(tok_base + 4u) * p.n_experts + r]  = sb.x;
            if (FC_N_TOK > 5u && 5u < slice_toks)   router_logits[(tok_base + 5u) * p.n_experts + r]  = sb.y;
            if (FC_N_TOK > 6u && 6u < slice_toks)   router_logits[(tok_base + 6u) * p.n_experts + r]  = sb.z;
            if (FC_N_TOK > 7u && 7u < slice_toks)   router_logits[(tok_base + 7u) * p.n_experts + r]  = sb.w;
            if (FC_N_TOK > 8u && 8u < slice_toks)   router_logits[(tok_base + 8u) * p.n_experts + r]  = sc.x;
            if (FC_N_TOK > 9u && 9u < slice_toks)   router_logits[(tok_base + 9u) * p.n_experts + r]  = sc.y;
            if (FC_N_TOK > 10u && 10u < slice_toks) router_logits[(tok_base + 10u) * p.n_experts + r] = sc.z;
            if (FC_N_TOK > 11u && 11u < slice_toks) router_logits[(tok_base + 11u) * p.n_experts + r] = sc.w;
            if (FC_N_TOK > 12u && 12u < slice_toks) router_logits[(tok_base + 12u) * p.n_experts + r] = sd.x;
            if (FC_N_TOK > 13u && 13u < slice_toks) router_logits[(tok_base + 13u) * p.n_experts + r] = sd.y;
            if (FC_N_TOK > 14u && 14u < slice_toks) router_logits[(tok_base + 14u) * p.n_experts + r] = sd.z;
            if (FC_N_TOK > 15u && 15u < slice_toks) router_logits[(tok_base + 15u) * p.n_experts + r] = sd.w;
        }
    }
}

// Stage 3: Register-resident zero-barrier parallel softmax + SIMD top-k + parallel atomic MoePlan build.
// 128..512 threads (n_sg = max(4, next_pow2(n_tok))): parallel top-k, parallel prefix slot assignment, parallel scatter.
// Grid: (1, 1, 1), Threads/TG: (n_sg * 32, 1, 1).
kernel void moe_build_plan_from_logits(
    device const float* router_logits   [[buffer(0)]],
    device const float* down_exps_scale [[buffer(1)]],
    device MoePlan* plan                [[buffer(2)]],
    constant MoeRouterParams& p         [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n_sg = (p.n_tok <= 4u) ? 4u : ((p.n_tok <= 8u) ? 8u : 16u);
    uint tg_threads = n_sg * 32u;

    threadgroup atomic_uint s_exp_active[MOE_MAX_EXPERTS];
    threadgroup atomic_uint s_slot_cnt[MOE_MAX_EXPERTS];
    threadgroup uint        s_expert_to_slot[MOE_MAX_EXPERTS];
    threadgroup uint        s_chosen_e[MOE_PLAN_MAX_TOKENS * 16u];
    threadgroup float       s_chosen_w[MOE_PLAN_MAX_TOKENS * 16u];
    threadgroup uint        s_sg_tot[16];
    threadgroup uint        s_sg_base[16];
    threadgroup uint        s_chunk_base;

    for (uint e = tid; e < p.n_experts; e += tg_threads) {
        atomic_store_explicit(&s_exp_active[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_slot_cnt[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid < p.n_tok) {
        uint t = sgid;
        device const float* l_t = router_logits + t * p.n_experts;
        uint e0 = lane,        e1 = lane + 32u,  e2 = lane + 64u,  e3 = lane + 96u;
        uint e4 = lane + 128u, e5 = lane + 160u, e6 = lane + 192u, e7 = lane + 224u;
        bool two_chunks = (p.n_experts > 128u);

        float p0 = (e0 < p.n_experts) ? l_t[e0] : -INFINITY;
        float p1 = (e1 < p.n_experts) ? l_t[e1] : -INFINITY;
        float p2 = (e2 < p.n_experts) ? l_t[e2] : -INFINITY;
        float p3 = (e3 < p.n_experts) ? l_t[e3] : -INFINITY;
        float p4 = (two_chunks && e4 < p.n_experts) ? l_t[e4] : -INFINITY;
        float p5 = (two_chunks && e5 < p.n_experts) ? l_t[e5] : -INFINITY;
        float p6 = (two_chunks && e6 < p.n_experts) ? l_t[e6] : -INFINITY;
        float p7 = (two_chunks && e7 < p.n_experts) ? l_t[e7] : -INFINITY;

        float lmax = max(max(p0, p1), max(p2, p3));
        if (two_chunks) lmax = max(lmax, max(max(p4, p5), max(p6, p7)));
        float max_l = simd_max(lmax);

        p0 = (e0 < p.n_experts) ? exp(p0 - max_l) : 0.0f;
        p1 = (e1 < p.n_experts) ? exp(p1 - max_l) : 0.0f;
        p2 = (e2 < p.n_experts) ? exp(p2 - max_l) : 0.0f;
        p3 = (e3 < p.n_experts) ? exp(p3 - max_l) : 0.0f;
        if (two_chunks) {
            p4 = (e4 < p.n_experts) ? exp(p4 - max_l) : 0.0f;
            p5 = (e5 < p.n_experts) ? exp(p5 - max_l) : 0.0f;
            p6 = (e6 < p.n_experts) ? exp(p6 - max_l) : 0.0f;
            p7 = (e7 < p.n_experts) ? exp(p7 - max_l) : 0.0f;
        } else {
            p4 = p5 = p6 = p7 = 0.0f;
        }

        float inv_sum = 1.0f / simd_sum(p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7);
        p0 = (e0 < p.n_experts) ? (p0 * inv_sum) : -2.0f;
        p1 = (e1 < p.n_experts) ? (p1 * inv_sum) : -2.0f;
        p2 = (e2 < p.n_experts) ? (p2 * inv_sum) : -2.0f;
        p3 = (e3 < p.n_experts) ? (p3 * inv_sum) : -2.0f;
        if (two_chunks) {
            p4 = (e4 < p.n_experts) ? (p4 * inv_sum) : -2.0f;
            p5 = (e5 < p.n_experts) ? (p5 * inv_sum) : -2.0f;
            p6 = (e6 < p.n_experts) ? (p6 * inv_sum) : -2.0f;
            p7 = (e7 < p.n_experts) ? (p7 * inv_sum) : -2.0f;
        } else {
            p4 = p5 = p6 = p7 = -2.0f;
        }

        float sum_topk = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float my_best_p = p0; uint my_best_e = e0;
            if (p1 > my_best_p) { my_best_p = p1; my_best_e = e1; }
            if (p2 > my_best_p) { my_best_p = p2; my_best_e = e2; }
            if (p3 > my_best_p) { my_best_p = p3; my_best_e = e3; }
            if (two_chunks) {
                if (p4 > my_best_p) { my_best_p = p4; my_best_e = e4; }
                if (p5 > my_best_p) { my_best_p = p5; my_best_e = e5; }
                if (p6 > my_best_p) { my_best_p = p6; my_best_e = e6; }
                if (p7 > my_best_p) { my_best_p = p7; my_best_e = e7; }
            }
            float best_p = simd_max(my_best_p);
            uint best_e = simd_min((my_best_p == best_p) ? my_best_e : 0xFFFFFFFFu);
            if (best_e == e0) p0 = -2.0f;
            if (best_e == e1) p1 = -2.0f;
            if (best_e == e2) p2 = -2.0f;
            if (best_e == e3) p3 = -2.0f;
            if (two_chunks) {
                if (best_e == e4) p4 = -2.0f;
                if (best_e == e5) p5 = -2.0f;
                if (best_e == e6) p6 = -2.0f;
                if (best_e == e7) p7 = -2.0f;
            }
            float clamped_p = max(best_p, 0.0f);
            if (lane == 0u && best_e < p.n_experts) {
                s_chosen_e[t * 16u + k] = best_e;
                s_chosen_w[t * 16u + k] = clamped_p;
                atomic_store_explicit(&s_exp_active[best_e], 1u, memory_order_relaxed);
                sum_topk += clamped_p;
            }
        }

        float inv_denom = simd_broadcast(1.0f / max(sum_topk, 6.103515625e-5f), 0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < p.top_k) {
            uint e = s_chosen_e[t * 16u + lane];
            s_chosen_w[t * 16u + lane] *= inv_denom * down_exps_scale[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_active = 0u;
    for (uint e_base = 0u; e_base < p.n_experts; e_base += tg_threads) {
        uint e = e_base + tid;
        uint is_act = (e < p.n_experts) ? atomic_load_explicit(&s_exp_active[e], memory_order_relaxed) : 0u;
        uint sg_off = simd_prefix_exclusive_sum(is_act);
        if (lane == 31u) {
            s_sg_tot[sgid] = sg_off + is_act;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            uint st = (lane < n_sg) ? s_sg_tot[lane] : 0u;
            uint sp = simd_prefix_exclusive_sum(st);
            if (lane < n_sg) s_sg_base[lane] = sp;
            if (lane == n_sg - 1u) s_chunk_base = sp + st;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_act != 0u) {
            uint slot = num_active + s_sg_base[sgid] + sg_off;
            s_expert_to_slot[e] = slot;
            plan->active_expert_ids[slot] = e;
        }
        num_active += s_chunk_base;
        if (e_base + tg_threads < p.n_experts) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        plan->num_active = num_active;
        plan->n_tok = p.n_tok;
        plan->top_k = p.top_k;
        plan->_pad0 = 0u;

        moe_plan_set_dispatch(plan, p, num_active);
    }

    uint total_pairs = p.n_tok * p.top_k;
    for (uint pair = tid; pair < total_pairs; pair += tg_threads) {
        uint t = pair / p.top_k;
        uint k = pair - t * p.top_k;
        uint tk = t * 16u + k;
        uint e = s_chosen_e[tk];
        uint slot = s_expert_to_slot[e];
        uint c = atomic_fetch_add_explicit(&s_slot_cnt[slot], 1u, memory_order_relaxed);
        uint idx = slot * MOE_PLAN_MAX_TOKENS + c;
        plan->expert_tok_indices[idx] = t;
        plan->expert_tok_kslot[idx] = k;
        plan->expert_tok_weights[idx] = s_chosen_w[tk];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < num_active; s += tg_threads) {
        plan->expert_tok_counts[s] = atomic_load_explicit(&s_slot_cnt[s], memory_order_relaxed);
    }
}

// Grouped MoE Gate+Up+GeLU*Up projection (zero TG sX overhead, L1-shared multi-SG per expert).
// 128 threads (4 simdgroups) -> 4 gate+up row-pairs (8 matrix rows) per TG; indirect grid = (ceil(moe_ff / 4), num_active, 1).
kernel void moe_gu_grouped(
    device const float* x_moe          [[buffer(0)]],
    device const uchar* w_gate_or_gu   [[buffer(1)]],
    device const uchar* w_up_sep       [[buffer(2)]],
    device const MoePlan* plan         [[buffer(3)]],
    device float* inter_out            [[buffer(4)]],
    constant MoeGroupedParams& p       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint a = tgid.y;
    if (a >= plan->num_active) return;

    uint r = tgid.x * 4u + sgid;
    if (r >= p.moe_ff) return;

    uint idx_base = a * MOE_PLAN_MAX_TOKENS;
    uint cnt = (FC_N_TOK == 1u) ? 1u : plan->expert_tok_counts[a];
    if (cnt == 0u) return;

    uint e = plan->active_expert_ids[a];
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* pg;
    device const uchar* pu;
    if (FC_SEPARATE_GU) {
        uint exp_bytes = p.moe_ff * row_stride;
        pg = w_gate_or_gu + e * exp_bytes + r * row_stride;
        pu = w_up_sep + e * exp_bytes + r * row_stride;
    } else {
        uint exp_bytes = (2u * p.moe_ff) * row_stride;
        device const uchar* eb = w_gate_or_gu + e * exp_bytes;
        pg = eb + r * row_stride;
        pu = eb + (p.moe_ff + r) * row_stride;
    }

    if (FC_N_TOK == 1u || cnt == 1u) {
        uint tok = plan->expert_tok_indices[idx_base];
        uint slot = tok * p.top_k + plan->expert_tok_kslot[idx_base];
        float2 res = dot_2rows_dispatch_sg(
            FC_QUANT_TYPE, pg, pu, true, x_moe + tok * p.hidden_size, p.hidden_size, lane);
        if (lane == 0u) {
            inter_out[slot * p.moe_ff + r] = gelu_pytorch_tanh(res.x) * res.y;
        }
        return;
    }

    uint4 offs0 = uint4(
        plan->expert_tok_indices[idx_base + 0u],
        plan->expert_tok_indices[idx_base + 1u],
        (cnt > 2u) ? plan->expert_tok_indices[idx_base + 2u] : 0u,
        (cnt > 3u) ? plan->expert_tok_indices[idx_base + 3u] : 0u);
    uint4 offs1 = uint4(0u);
    if (FC_N_TOK > 4u && cnt > 4u) {
        offs1 = uint4(
            plan->expert_tok_indices[idx_base + 4u],
            (cnt > 5u) ? plan->expert_tok_indices[idx_base + 5u] : 0u,
            (cnt > 6u) ? plan->expert_tok_indices[idx_base + 6u] : 0u,
            (cnt > 7u) ? plan->expert_tok_indices[idx_base + 7u] : 0u);
    }

    float4 gA = float4(0.0f), gB = float4(0.0f), uA = float4(0.0f), uB = float4(0.0f);
    if (FC_N_TOK <= 4u) {
        dot_2rows_indirect_reg_sg<false>(
            FC_QUANT_TYPE, pg, pu, true, x_moe, p.hidden_size, offs0, offs1, cnt, p.hidden_size, lane, gA, gB, uA, uB);
    } else {
        dot_2rows_indirect_reg_sg<true>(
            FC_QUANT_TYPE, pg, pu, true, x_moe, p.hidden_size, offs0, offs1, cnt, p.hidden_size, lane, gA, gB, uA, uB);
    }

    if (lane == 0u) {
        for (uint j = 0u; j < cnt; ++j) {
            uint tok = plan->expert_tok_indices[idx_base + j];
            uint ks  = plan->expert_tok_kslot[idx_base + j];
            uint slot = tok * p.top_k + ks;
            float gv = (FC_N_TOK <= 4u || j < 4u) ? gA[j] : gB[j - 4u];
            float uv = (FC_N_TOK <= 4u || j < 4u) ? uA[j] : uB[j - 4u];
            inter_out[slot * p.moe_ff + r] = gelu_pytorch_tanh(gv) * uv;
        }
    }
}

// Grouped MoE Down projection (zero TG memory, zero barriers, lock-free write to partial[t, k_slot, hidden]).
// 128 threads (4 simdgroups, 2 rows/sg -> 8 rows/TG); indirect grid = (ceil(hidden_size / 8), num_active, 1).
kernel void moe_down_grouped(
    device const float* inter_in [[buffer(0)]],
    device const uchar* w_down   [[buffer(1)]],
    device const MoePlan* plan   [[buffer(2)]],
    device float* moe_partial    [[buffer(3)]],
    constant MoeGroupedParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint a = tgid.y;
    if (a >= plan->num_active) return;

    uint idx_base = a * MOE_PLAN_MAX_TOKENS;
    uint cnt = (FC_N_TOK == 1u) ? 1u : plan->expert_tok_counts[a];
    if (cnt == 0u) return;

    uint r0 = tgid.x * 8u + sgid * 2u;
    if (r0 >= p.hidden_size) return;
    bool has_r1 = (r0 + 1u < p.hidden_size);

    uint e = plan->active_expert_ids[a];
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.moe_ff);
    uint exp_bytes = p.hidden_size * row_stride;
    device const uchar* p0 = w_down + e * exp_bytes + r0 * row_stride;
    device const uchar* p1 = has_r1 ? (p0 + row_stride) : p0;

    if (FC_N_TOK == 1u || cnt == 1u) {
        uint tok = plan->expert_tok_indices[idx_base];
        uint slot = tok * p.top_k + plan->expert_tok_kslot[idx_base];
        float w = plan->expert_tok_weights[idx_base];
        float2 res = dot_2rows_dispatch_sg(
            FC_QUANT_TYPE, p0, p1, has_r1, inter_in + slot * p.moe_ff, p.moe_ff, lane);
        if (lane == 0u) {
            moe_partial[slot * p.hidden_size + r0] = res.x * w;
            if (has_r1) moe_partial[slot * p.hidden_size + r0 + 1u] = res.y * w;
        }
        return;
    }

    uint4 offs0 = uint4(
        plan->expert_tok_indices[idx_base + 0u] * p.top_k + plan->expert_tok_kslot[idx_base + 0u],
        plan->expert_tok_indices[idx_base + 1u] * p.top_k + plan->expert_tok_kslot[idx_base + 1u],
        (cnt > 2u) ? (plan->expert_tok_indices[idx_base + 2u] * p.top_k + plan->expert_tok_kslot[idx_base + 2u]) : 0u,
        (cnt > 3u) ? (plan->expert_tok_indices[idx_base + 3u] * p.top_k + plan->expert_tok_kslot[idx_base + 3u]) : 0u);
    uint4 offs1 = uint4(0u);
    if (FC_N_TOK > 4u && cnt > 4u) {
        offs1 = uint4(
            plan->expert_tok_indices[idx_base + 4u] * p.top_k + plan->expert_tok_kslot[idx_base + 4u],
            (cnt > 5u) ? (plan->expert_tok_indices[idx_base + 5u] * p.top_k + plan->expert_tok_kslot[idx_base + 5u]) : 0u,
            (cnt > 6u) ? (plan->expert_tok_indices[idx_base + 6u] * p.top_k + plan->expert_tok_kslot[idx_base + 6u]) : 0u,
            (cnt > 7u) ? (plan->expert_tok_indices[idx_base + 7u] * p.top_k + plan->expert_tok_kslot[idx_base + 7u]) : 0u);
    }

    float4 d0A = float4(0.0f), d0B = float4(0.0f), d1A = float4(0.0f), d1B = float4(0.0f);
    if (FC_N_TOK <= 4u) {
        dot_2rows_indirect_reg_sg<false>(
            FC_QUANT_TYPE, p0, p1, has_r1, inter_in, p.moe_ff, offs0, offs1, cnt, p.moe_ff, lane, d0A, d0B, d1A, d1B);
    } else {
        dot_2rows_indirect_reg_sg<true>(
            FC_QUANT_TYPE, p0, p1, has_r1, inter_in, p.moe_ff, offs0, offs1, cnt, p.moe_ff, lane, d0A, d0B, d1A, d1B);
    }

    if (lane == 0u) {
        #define DN_REG_WRITE(j_idx, slot_expr, v0_expr, v1_expr) \
            if (cnt > j_idx) { \
                uint slot = (slot_expr); \
                float w = plan->expert_tok_weights[idx_base + j_idx]; \
                moe_partial[slot * p.hidden_size + r0] = (v0_expr) * w; \
                if (has_r1) moe_partial[slot * p.hidden_size + r0 + 1u] = (v1_expr) * w; \
            }
        DN_REG_WRITE(0u, offs0.x, d0A.x, d1A.x)
        DN_REG_WRITE(1u, offs0.y, d0A.y, d1A.y)
        DN_REG_WRITE(2u, offs0.z, d0A.z, d1A.z)
        DN_REG_WRITE(3u, offs0.w, d0A.w, d1A.w)
        if (FC_N_TOK > 4u) {
            DN_REG_WRITE(4u, offs1.x, d0B.x, d1B.x)
            DN_REG_WRITE(5u, offs1.y, d0B.y, d1B.y)
            DN_REG_WRITE(6u, offs1.z, d0B.z, d1B.z)
            DN_REG_WRITE(7u, offs1.w, d0B.w, d1B.w)
        }
        #undef DN_REG_WRITE
    }
}

struct MoeReduceParams {
    uint hidden_size;
    uint top_k;
    uint n_tok;
    float eps;
    float output_scale;
    uint has_next_norm;
    uint _pad1;
    uint _pad2;
};

// Accumulate across k = 0..top_k-1 per token and apply post_ffw_norm_2.
// Uses vectorized float4 register cache (hidden_size <= 4096) with zero intermediate global writes.
// Grid: (n_tok, 1, 1), Threads/TG: (256, 1, 1)
kernel void moe_sum_and_norm(
    device const float* moe_partial [[buffer(0)]], // [n_tok, top_k, hidden_size]
    device const float* post_norm_2 [[buffer(1)]], // [hidden_size]
    device float* h_moe_out         [[buffer(2)]], // [n_tok, hidden_size]
    constant MoeReduceParams& p     [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    device const float* base = moe_partial + t * p.top_k * p.hidden_size;
    device float* outp = h_moe_out + t * p.hidden_size;
    threadgroup float sg_sums[8];

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        uint i2 = i0 + 2048u;
        uint i3 = i0 + 3072u;
        float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            device const float* bp = base + k * p.hidden_size;
            if (i0 < p.hidden_size) r0 += *(device const float4*)(bp + i0);
            if (i1 < p.hidden_size) r1 += *(device const float4*)(bp + i1);
            if (i2 < p.hidden_size) r2 += *(device const float4*)(bp + i2);
            if (i3 < p.hidden_size) r3 += *(device const float4*)(bp + i3);
        }
        float sq = metal::dot(r0, r0) + metal::dot(r1, r1) + metal::dot(r2, r2) + metal::dot(r3, r3);
        float inv_rms = rsqrt(tg_sum_256(sq, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);
        if (i0 < p.hidden_size) *(device float4*)(outp + i0) = r0 * inv_rms * *(device const float4*)(post_norm_2 + i0);
        if (i1 < p.hidden_size) *(device float4*)(outp + i1) = r1 * inv_rms * *(device const float4*)(post_norm_2 + i1);
        if (i2 < p.hidden_size) *(device float4*)(outp + i2) = r2 * inv_rms * *(device const float4*)(post_norm_2 + i2);
        if (i3 < p.hidden_size) *(device float4*)(outp + i3) = r3 * inv_rms * *(device const float4*)(post_norm_2 + i3);
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            acc += base[k * p.hidden_size + i];
        }
        outp[i] = acc;
        sq += acc * acc;
    }
    float inv_rms = rsqrt(tg_sum_256(sq, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

    for (uint i = tid; i < p.hidden_size; i += 256u) {
        outp[i] = outp[i] * inv_rms * post_norm_2[i];
    }
}

// Fused epilogue: h_moe = rms_norm(sum_k moe_partial[t, k], post_norm_2),
// out = (rms_norm(h_mlp + h_moe, post_ffw_norm) + attn_out) * output_scale.
// Register-cached float4 path (hidden_size <= 4096) removes 2 full global outp write+read round-trips!
kernel void moe_sum_norm_combine_scale(
    device const float* moe_partial [[buffer(0)]],
    device const float* post_norm_2 [[buffer(1)]],
    device const float* h_mlp       [[buffer(2)]],
    device const float* post_norm   [[buffer(3)]],
    device const float* attn_out    [[buffer(4)]],
    device float* out               [[buffer(5)]],
    constant MoeReduceParams& p     [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    device const float* base = moe_partial + t * p.top_k * p.hidden_size;
    uint off = t * p.hidden_size;
    device float* outp = out + off;
    threadgroup float sg_sums[8];

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        uint i2 = i0 + 2048u;
        uint i3 = i0 + 3072u;
        float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            device const float* bp = base + k * p.hidden_size;
            if (i0 < p.hidden_size) r0 += *(device const float4*)(bp + i0);
            if (i1 < p.hidden_size) r1 += *(device const float4*)(bp + i1);
            if (i2 < p.hidden_size) r2 += *(device const float4*)(bp + i2);
            if (i3 < p.hidden_size) r3 += *(device const float4*)(bp + i3);
        }
        float sq1 = metal::dot(r0, r0) + metal::dot(r1, r1) + metal::dot(r2, r2) + metal::dot(r3, r3);
        float inv_rms_2 = rsqrt(tg_sum_256(sq1, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

        device const float* mlp_p = h_mlp + off;
        if (i0 < p.hidden_size) r0 = r0 * inv_rms_2 * *(device const float4*)(post_norm_2 + i0) + *(device const float4*)(mlp_p + i0);
        if (i1 < p.hidden_size) r1 = r1 * inv_rms_2 * *(device const float4*)(post_norm_2 + i1) + *(device const float4*)(mlp_p + i1);
        if (i2 < p.hidden_size) r2 = r2 * inv_rms_2 * *(device const float4*)(post_norm_2 + i2) + *(device const float4*)(mlp_p + i2);
        if (i3 < p.hidden_size) r3 = r3 * inv_rms_2 * *(device const float4*)(post_norm_2 + i3) + *(device const float4*)(mlp_p + i3);

        float sq2 = metal::dot(r0, r0) + metal::dot(r1, r1) + metal::dot(r2, r2) + metal::dot(r3, r3);
        float inv_rms_comb = rsqrt(tg_sum_256(sq2, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

        device const float* res_p = attn_out + off;
        if (i0 < p.hidden_size) *(device float4*)(outp + i0) = (r0 * inv_rms_comb * *(device const float4*)(post_norm + i0) + *(device const float4*)(res_p + i0)) * p.output_scale;
        if (i1 < p.hidden_size) *(device float4*)(outp + i1) = (r1 * inv_rms_comb * *(device const float4*)(post_norm + i1) + *(device const float4*)(res_p + i1)) * p.output_scale;
        if (i2 < p.hidden_size) *(device float4*)(outp + i2) = (r2 * inv_rms_comb * *(device const float4*)(post_norm + i2) + *(device const float4*)(res_p + i2)) * p.output_scale;
        if (i3 < p.hidden_size) *(device float4*)(outp + i3) = (r3 * inv_rms_comb * *(device const float4*)(post_norm + i3) + *(device const float4*)(res_p + i3)) * p.output_scale;
        return;
    }

    float sq1 = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            acc += base[k * p.hidden_size + i];
        }
        outp[i] = acc; // temporarily hold sum_k in outp
        sq1 += acc * acc;
    }
    float inv_rms_2 = rsqrt(tg_sum_256(sq1, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

    float sq2 = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float h_moe = outp[i] * inv_rms_2 * post_norm_2[i];
        float comb = h_mlp[off + i] + h_moe;
        outp[i] = comb;
        sq2 += comb * comb;
    }
    float inv_rms_comb = rsqrt(tg_sum_256(sq2, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

    for (uint i = tid; i < p.hidden_size; i += 256u) {
        outp[i] = (outp[i] * inv_rms_comb * post_norm[i] + attn_out[off + i]) * p.output_scale;
    }
}

// Fully fused layer epilogue:
//   h_moe = rms_norm(sum_k moe_partial[t, k], post_norm_2, eps)
//   h_mlp = rms_norm(tmp_mlp[t], post_ffw_norm_1, eps)
//   out   = (rms_norm(h_mlp + h_moe, post_norm, eps) + attn_out[t]) * output_scale
//   if (p.has_next_norm != 0u) next_norm_out[t] = rms_norm(out, next_attn_norm, eps)
// Grid: (n_tok, 1, 1), Threads/TG: (256, 1, 1).
kernel void moe_sum_norm_combine_scale_fused(
    device const float* moe_partial    [[buffer(0)]],
    device const float* post_norm_2    [[buffer(1)]],
    device const float* tmp_mlp        [[buffer(2)]],
    device const float* post_ffw_norm1 [[buffer(3)]],
    device const float* post_norm      [[buffer(4)]],
    device const float* attn_out       [[buffer(5)]],
    device const float* next_attn_norm [[buffer(6)]],
    device float* out                  [[buffer(7)]],
    device float* next_norm_out        [[buffer(8)]],
    constant MoeReduceParams& p        [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    device const float* base = moe_partial + t * p.top_k * p.hidden_size;
    uint off = t * p.hidden_size;
    device const float* mlp_raw = tmp_mlp + off;
    device const float* res_p   = attn_out + off;
    device float* outp          = out + off;
    device float* next_outp     = next_norm_out + off;
    threadgroup float  sg_sums[8];
    threadgroup float2 sg_sums2[8];

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        uint i2 = i0 + 2048u;
        uint i3 = i0 + 3072u;
        float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            device const float* bp = base + k * p.hidden_size;
            if (i0 < p.hidden_size) r0 += *(device const float4*)(bp + i0);
            if (i1 < p.hidden_size) r1 += *(device const float4*)(bp + i1);
            if (i2 < p.hidden_size) r2 += *(device const float4*)(bp + i2);
            if (i3 < p.hidden_size) r3 += *(device const float4*)(bp + i3);
        }
        float4 m0 = (i0 < p.hidden_size) ? *(device const float4*)(mlp_raw + i0) : float4(0.0f);
        float4 m1 = (i1 < p.hidden_size) ? *(device const float4*)(mlp_raw + i1) : float4(0.0f);
        float4 m2 = (i2 < p.hidden_size) ? *(device const float4*)(mlp_raw + i2) : float4(0.0f);
        float4 m3 = (i3 < p.hidden_size) ? *(device const float4*)(mlp_raw + i3) : float4(0.0f);

        float sq_moe = metal::dot(r0, r0) + metal::dot(r1, r1) + metal::dot(r2, r2) + metal::dot(r3, r3);
        float sq_mlp = metal::dot(m0, m0) + metal::dot(m1, m1) + metal::dot(m2, m2) + metal::dot(m3, m3);
        float2 sq_pair = tg_sum2_256(float2(sq_moe, sq_mlp), sgid, lane, sg_sums2);
        float inv_rms_2 = rsqrt(sq_pair.x / float(p.hidden_size) + p.eps);
        float inv_rms_1 = rsqrt(sq_pair.y / float(p.hidden_size) + p.eps);

        if (i0 < p.hidden_size) r0 = r0 * inv_rms_2 * *(device const float4*)(post_norm_2 + i0) + m0 * inv_rms_1 * *(device const float4*)(post_ffw_norm1 + i0);
        if (i1 < p.hidden_size) r1 = r1 * inv_rms_2 * *(device const float4*)(post_norm_2 + i1) + m1 * inv_rms_1 * *(device const float4*)(post_ffw_norm1 + i1);
        if (i2 < p.hidden_size) r2 = r2 * inv_rms_2 * *(device const float4*)(post_norm_2 + i2) + m2 * inv_rms_1 * *(device const float4*)(post_ffw_norm1 + i2);
        if (i3 < p.hidden_size) r3 = r3 * inv_rms_2 * *(device const float4*)(post_norm_2 + i3) + m3 * inv_rms_1 * *(device const float4*)(post_ffw_norm1 + i3);

        float sq_comb = metal::dot(r0, r0) + metal::dot(r1, r1) + metal::dot(r2, r2) + metal::dot(r3, r3);
        float inv_rms_comb = rsqrt(tg_sum_256(sq_comb, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

        if (i0 < p.hidden_size) { r0 = (r0 * inv_rms_comb * *(device const float4*)(post_norm + i0) + *(device const float4*)(res_p + i0)) * p.output_scale; *(device float4*)(outp + i0) = r0; }
        if (i1 < p.hidden_size) { r1 = (r1 * inv_rms_comb * *(device const float4*)(post_norm + i1) + *(device const float4*)(res_p + i1)) * p.output_scale; *(device float4*)(outp + i1) = r1; }
        if (i2 < p.hidden_size) { r2 = (r2 * inv_rms_comb * *(device const float4*)(post_norm + i2) + *(device const float4*)(res_p + i2)) * p.output_scale; *(device float4*)(outp + i2) = r2; }
        if (i3 < p.hidden_size) { r3 = (r3 * inv_rms_comb * *(device const float4*)(post_norm + i3) + *(device const float4*)(res_p + i3)) * p.output_scale; *(device float4*)(outp + i3) = r3; }

        if (p.has_next_norm != 0u) {
            float sq_next = metal::dot(r0, r0) + metal::dot(r1, r1) + metal::dot(r2, r2) + metal::dot(r3, r3);
            float inv_rms_next = rsqrt(tg_sum_256(sq_next, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);
            if (i0 < p.hidden_size) *(device float4*)(next_outp + i0) = r0 * inv_rms_next * *(device const float4*)(next_attn_norm + i0);
            if (i1 < p.hidden_size) *(device float4*)(next_outp + i1) = r1 * inv_rms_next * *(device const float4*)(next_attn_norm + i1);
            if (i2 < p.hidden_size) *(device float4*)(next_outp + i2) = r2 * inv_rms_next * *(device const float4*)(next_attn_norm + i2);
            if (i3 < p.hidden_size) *(device float4*)(next_outp + i3) = r3 * inv_rms_next * *(device const float4*)(next_attn_norm + i3);
        }
        return;
    }

    float sq_moe = 0.0f;
    float sq_mlp = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            acc += base[k * p.hidden_size + i];
        }
        outp[i] = acc;
        sq_moe += acc * acc;
        float mv = mlp_raw[i];
        sq_mlp += mv * mv;
    }
    float2 sq_pair = tg_sum2_256(float2(sq_moe, sq_mlp), sgid, lane, sg_sums2);
    float inv_rms_2 = rsqrt(sq_pair.x / float(p.hidden_size) + p.eps);
    float inv_rms_1 = rsqrt(sq_pair.y / float(p.hidden_size) + p.eps);

    float sq_comb = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float h_moe = outp[i] * inv_rms_2 * post_norm_2[i];
        float h_mlp = mlp_raw[i] * inv_rms_1 * post_ffw_norm1[i];
        float comb = h_mlp + h_moe;
        outp[i] = comb;
        sq_comb += comb * comb;
    }
    float inv_rms_comb = rsqrt(tg_sum_256(sq_comb, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

    float sq_next = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float o = (outp[i] * inv_rms_comb * post_norm[i] + res_p[i]) * p.output_scale;
        outp[i] = o;
        sq_next += o * o;
    }
    if (p.has_next_norm != 0u) {
        float inv_rms_next = rsqrt(tg_sum_256(sq_next, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);
        for (uint i = tid; i < p.hidden_size; i += 256u) {
            next_outp[i] = outp[i] * inv_rms_next * next_attn_norm[i];
        }
    }
}

// ============================================================================
// LoopyMoeQ4_0 (.loopy-pack) Hybrid Tiered Grouped MoE Kernels (n_tok = 1..=16)
// ============================================================================

inline float4 moe_packed_q4_unpack_lo(uint w) {
    return float4(w & 0xFu, (w >> 8) & 0xFu, (w >> 16) & 0xFu, (w >> 24) & 0xFu) - 8.0f;
}

inline float4 moe_packed_q4_unpack_hi(uint w) {
    return float4((w >> 4) & 0xFu, (w >> 12) & 0xFu, (w >> 20) & 0xFu, (w >> 28) & 0xFu) - 8.0f;
}

// Grouped MoE Gate+Up+GeLU*Up reading contiguous LoopyMoeQ4_0 expert slabs (32 rows/TG, 128 threads).
// cnt==1: single-pass fused streaming; cnt==2..3: chunked TG sX + uint4 1-word unpack; cnt>=4: BN=32 BK=128 MMA.
// Indirect grid: (ceil(moe_ff / 32), num_active, 1), Threads/TG: (128, 1, 1).
kernel void moe_gu_grouped_packed(
    device const float* x_moe            [[buffer(0)]],
    device const uchar* moe_slab         [[buffer(1)]],
    device const MoePlan* plan           [[buffer(2)]],
    device float* inter_out              [[buffer(3)]],
    constant PackedMoeGroupedParams& p   [[buffer(4)]],
    threadgroup half* sMem               [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint a = tgid.y;
    if (a >= plan->num_active) return;

    uint idx_base = a * MOE_PLAN_MAX_TOKENS;
    uint cnt = (FC_N_TOK == 1u) ? 1u : plan->expert_tok_counts[a];
    if (cnt == 0u) return;

    uint e = plan->active_expert_ids[a];
    device const uchar* eb = moe_slab + e * p.expert_slab_stride;
    device const uint4* g_qs = (device const uint4*)(eb + p.gate_qs_off);
    device const uint4* u_qs = (device const uint4*)(eb + p.up_qs_off);
    device const half4* g_sc = (device const half4*)(eb + p.gate_scales_off);
    device const half4* u_sc = (device const half4*)(eb + p.up_scales_off);
    uint n_blocks = p.hidden_size >> 5;
    uint row_tiles = (p.moe_ff + 3u) >> 2;

    threadgroup uint s_tok[16];
    threadgroup uint s_slot[16];

    if (FC_N_TOK == 1u) {
        uint tile_r = tgid.x * 2u + sgid;
        if (tile_r >= row_tiles) return;
        uint tok = plan->expert_tok_indices[idx_base];
        uint slot = tok * p.top_k + plan->expert_tok_kslot[idx_base];
        float2 gu = dot_tile4_gu_packed_q4_0_slice_sg(
            g_qs, g_sc, u_qs, u_sc, tile_r, n_blocks, 0u, n_blocks, x_moe + tok * p.hidden_size, lane);
        float4 rv = xor_reduce_tile4(float4(gu.x, gu.y, 0.0f, 0.0f));
        if (lane < 4u) {
            uint r = tile_r * 4u + lane;
            if (r < p.moe_ff) inter_out[slot * p.moe_ff + r] = gelu_pytorch_tanh(rv.x) * rv.y;
        }
        return;
    }

    uint rBase = tgid.x * 32u;
    if (rBase >= p.moe_ff) return;

    if (cnt == 1u) {
        uint tok = plan->expert_tok_indices[idx_base];
        uint slot = tok * p.top_k + plan->expert_tok_kslot[idx_base];
        device const float* xp = x_moe + tok * p.hidden_size;
        threadgroup float* sX = (threadgroup float*)sMem;
        uint chunk_cap = min(p.hidden_size, 2816u);
        uint tile0 = tgid.x * 8u + sgid;
        uint tile1 = tile0 + 4u;
        float2 gu0 = float2(0.0f);
        float2 gu1 = float2(0.0f);

        for (uint k_base = 0u; k_base < p.hidden_size; k_base += chunk_cap) {
            uint chunk_elems = min(chunk_cap, p.hidden_size - k_base);
            uint vecs = chunk_elems >> 2;
            for (uint v = tid; v < vecs; v += 128u) {
                *(threadgroup float4*)(sX + (v << 2)) = *(device const float4*)(xp + k_base + (v << 2));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint k_blk_base = k_base >> 5;
            uint cur_blocks = chunk_elems >> 5;
            if (tile0 < row_tiles) {
                gu0 += dot_tile4_gu_packed_q4_0_slice_sg(
                    g_qs, g_sc, u_qs, u_sc, tile0, n_blocks, k_blk_base, cur_blocks, (threadgroup const float*)sX, lane);
            }
            if (tile1 < row_tiles) {
                gu1 += dot_tile4_gu_packed_q4_0_slice_sg(
                    g_qs, g_sc, u_qs, u_sc, tile1, n_blocks, k_blk_base, cur_blocks, (threadgroup const float*)sX, lane);
            }
            if (k_base + chunk_cap < p.hidden_size) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tile0 < row_tiles) {
            float4 r0 = xor_reduce_tile4(float4(gu0.x, gu0.y, 0.0f, 0.0f));
            if (lane < 4u) {
                uint r = tile0 * 4u + lane;
                if (r < p.moe_ff) inter_out[slot * p.moe_ff + r] = gelu_pytorch_tanh(r0.x) * r0.y;
            }
        }
        if (tile1 < row_tiles) {
            float4 r1 = xor_reduce_tile4(float4(gu1.x, gu1.y, 0.0f, 0.0f));
            if (lane < 4u) {
                uint r = tile1 * 4u + lane;
                if (r < p.moe_ff) inter_out[slot * p.moe_ff + r] = gelu_pytorch_tanh(r1.x) * r1.y;
            }
        }
        return;
    }

    if (tid < cnt) {
        uint tok = plan->expert_tok_indices[idx_base + tid];
        s_tok[tid] = tok;
        s_slot[tid] = tok * p.top_k + plan->expert_tok_kslot[idx_base + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cnt <= 3u) {
        threadgroup float* sX = (threadgroup float*)sMem;
        uint chunk_cap = (cnt == 2u) ? 1024u : 768u;
        uint tile0 = tgid.x * 8u + sgid;
        uint tile1 = tile0 + 4u;
        float4 g0 = float4(0.0f), u0 = float4(0.0f);
        float4 g1 = float4(0.0f), u1 = float4(0.0f);
        uint b_grp = lane >> 2;
        uint row_sub = lane & 3u;

        for (uint k_base = 0u; k_base < p.hidden_size; k_base += chunk_cap) {
            uint chunk_elems = min(chunk_cap, p.hidden_size - k_base);
            uint vecs = chunk_elems >> 2;
            for (uint j = 0u; j < cnt; ++j) {
                device const float* xp = x_moe + s_tok[j] * p.hidden_size + k_base;
                threadgroup float* dst = sX + j * chunk_cap;
                for (uint v = tid; v < vecs; v += 128u) {
                    *(threadgroup float4*)(dst + (v << 2)) = *(device const float4*)(xp + (v << 2));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint k_blk_base = k_base >> 5;
            uint cur_blocks = chunk_elems >> 5;
            #define MOEP_GU_23_PASS(tile_id, g_acc, u_acc) \
                if ((tile_id) < row_tiles) { \
                    uint tb_base = (tile_id) * n_blocks + k_blk_base; \
                    for (uint b = b_grp; b < cur_blocks; b += 8u) { \
                        uint tb = tb_base + b; \
                        uint4 qg = g_qs[tb * 4u + row_sub]; \
                        uint4 qu = u_qs[tb * 4u + row_sub]; \
                        float dg = float(g_sc[tb][row_sub]); \
                        float du = float(u_sc[tb][row_sub]); \
                        float3 gd = float3(0.0f), ud = float3(0.0f); \
                        threadgroup const float* xb = sX + (b << 5); \
                        for (uint w = 0u; w < 4u; ++w) { \
                            uint xoff = w << 2; \
                            float4 xa0 = *(threadgroup const float4*)(xb + xoff); \
                            float4 xb0 = *(threadgroup const float4*)(xb + xoff + 16u); \
                            float4 xa1 = *(threadgroup const float4*)(xb + chunk_cap + xoff); \
                            float4 xb1 = *(threadgroup const float4*)(xb + chunk_cap + xoff + 16u); \
                            float4 xa2 = (cnt == 3u) ? *(threadgroup const float4*)(xb + 2u * chunk_cap + xoff) : float4(0.0f); \
                            float4 xb2 = (cnt == 3u) ? *(threadgroup const float4*)(xb + 2u * chunk_cap + xoff + 16u) : float4(0.0f); \
                            uint gw = qg[w]; \
                            float4 glo = moe_packed_q4_unpack_lo(gw); \
                            float4 ghi = moe_packed_q4_unpack_hi(gw); \
                            gd.x += metal::dot(glo, xa0) + metal::dot(ghi, xb0); \
                            gd.y += metal::dot(glo, xa1) + metal::dot(ghi, xb1); \
                            if (cnt == 3u) gd.z += metal::dot(glo, xa2) + metal::dot(ghi, xb2); \
                            uint uw = qu[w]; \
                            float4 ulo = moe_packed_q4_unpack_lo(uw); \
                            float4 uhi = moe_packed_q4_unpack_hi(uw); \
                            ud.x += metal::dot(ulo, xa0) + metal::dot(uhi, xb0); \
                            ud.y += metal::dot(ulo, xa1) + metal::dot(uhi, xb1); \
                            if (cnt == 3u) ud.z += metal::dot(ulo, xa2) + metal::dot(uhi, xb2); \
                        } \
                        g_acc.x += dg * gd.x; g_acc.y += dg * gd.y; \
                        u_acc.x += du * ud.x; u_acc.y += du * ud.y; \
                        if (cnt == 3u) { g_acc.z += dg * gd.z; u_acc.z += du * ud.z; } \
                    } \
                }
            MOEP_GU_23_PASS(tile0, g0, u0)
            MOEP_GU_23_PASS(tile1, g1, u1)
            #undef MOEP_GU_23_PASS

            if (k_base + chunk_cap < p.hidden_size) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tile0 < row_tiles) {
            g0 = xor_reduce_tile4(g0);
            u0 = xor_reduce_tile4(u0);
            if (lane < 4u) {
                uint r = tile0 * 4u + lane;
                if (r < p.moe_ff) {
                    inter_out[s_slot[0] * p.moe_ff + r] = gelu_pytorch_tanh(g0.x) * u0.x;
                    inter_out[s_slot[1] * p.moe_ff + r] = gelu_pytorch_tanh(g0.y) * u0.y;
                    if (cnt == 3u) inter_out[s_slot[2] * p.moe_ff + r] = gelu_pytorch_tanh(g0.z) * u0.z;
                }
            }
        }
        if (tile1 < row_tiles) {
            g1 = xor_reduce_tile4(g1);
            u1 = xor_reduce_tile4(u1);
            if (lane < 4u) {
                uint r = tile1 * 4u + lane;
                if (r < p.moe_ff) {
                    inter_out[s_slot[0] * p.moe_ff + r] = gelu_pytorch_tanh(g1.x) * u1.x;
                    inter_out[s_slot[1] * p.moe_ff + r] = gelu_pytorch_tanh(g1.y) * u1.y;
                    if (cnt == 3u) inter_out[s_slot[2] * p.moe_ff + r] = gelu_pytorch_tanh(g1.z) * u1.z;
                }
            }
        }
        return;
    }

    // cnt >= 4 (4..=16): BN=32, BK=128, 128-thread uint4 simdgroup_half8x8 -> float8x8 MMA.
    bool m16 = (FC_N_TOK > 8u && cnt > 8u);
    uint BM = m16 ? 16u : 8u;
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
            half4 hx = (tm < cnt && k_col + tk4 < p.hidden_size)
                ? half4(*(device const float4*)(x_moe + s_tok[tm] * p.hidden_size + k_col + tk4))
                : half4(0.0h);
            *(threadgroup half4*)(sX + tm * 136u + tk4) = hx;
        }
        uint4 qg;
        half dg;
        load_packed_q4_0_blk32_k128_regs(g_qs, g_sc, p.moe_ff, n_blocks, rBase, b_base, tid, qg, dg);
        store_packed_q4_0_blk32_k128_sw(qg, dg, sW, 136u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 qu;
        half du;
        load_packed_q4_0_blk32_k128_regs(u_qs, u_sc, p.moe_ff, n_blocks, rBase, b_base, tid, qu, du);

        uint ks_end = min(n_blocks - b_base, 4u) << 2;
        for (uint ks = 0u; ks < ks_end; ++ks) {
            simdgroup_half8x8 A0, B0;
            simdgroup_load(A0, sX + ks * 8u, 136);
            simdgroup_load(B0, sW + col_base * 136u + ks * 8u, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(CG0, A0, B0, CG0);
            if (m16) {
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
            if (m16) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, sX + 8u * 136u + ks * 8u, 136);
                simdgroup_multiply_accumulate(CU1, A1, B0, CU1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(CG0, outG + col_base, 32);
    simdgroup_store(CU0, outU + col_base, 32);
    if (m16) {
        simdgroup_store(CG1, outG + 8u * 32u + col_base, 32);
        simdgroup_store(CU1, outU + 8u * 32u + col_base, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out4_count = cnt * 8u;
    bool aligned_out = ((p.moe_ff & 3u) == 0u);
    for (uint idx4 = tid; idx4 < out4_count; idx4 += 128u) {
        uint tm = idx4 >> 3;
        uint rn4 = (idx4 & 7u) << 2;
        uint tg_r = rBase + rn4;
        uint slot = s_slot[tm];
        float4 g4 = *(threadgroup float4*)(outG + (tm << 5) + rn4);
        float4 u4 = *(threadgroup float4*)(outU + (tm << 5) + rn4);
        float4 ov = float4(
            gelu_pytorch_tanh(g4.x) * u4.x,
            gelu_pytorch_tanh(g4.y) * u4.y,
            gelu_pytorch_tanh(g4.z) * u4.z,
            gelu_pytorch_tanh(g4.w) * u4.w);
        if (aligned_out && tg_r + 3u < p.moe_ff) {
            *(device float4*)(inter_out + slot * p.moe_ff + tg_r) = ov;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (tg_r + c < p.moe_ff) inter_out[slot * p.moe_ff + tg_r + c] = ov[c];
            }
        }
    }
}

// Grouped MoE Down projection reading contiguous LoopyMoeQ4_0 expert slabs (32 rows/TG, 128 threads).
// cnt==1: chunked TG sX + streaming; cnt==2..3: chunked TG sX + uint4 1-word unpack; cnt>=4: BN=32 BK=128 MMA.
// Indirect grid: (ceil(hidden_size / 32), num_active, 1), Threads/TG: (128, 1, 1).
kernel void moe_down_grouped_packed(
    device const float* inter_in         [[buffer(0)]],
    device const uchar* moe_slab         [[buffer(1)]],
    device const MoePlan* plan           [[buffer(2)]],
    device float* moe_partial            [[buffer(3)]],
    constant PackedMoeGroupedParams& p   [[buffer(4)]],
    threadgroup half* sMem               [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint a = tgid.y;
    if (a >= plan->num_active) return;

    uint idx_base = a * MOE_PLAN_MAX_TOKENS;
    uint cnt = (FC_N_TOK == 1u) ? 1u : plan->expert_tok_counts[a];
    if (cnt == 0u) return;

    uint e = plan->active_expert_ids[a];
    device const uchar* eb = moe_slab + e * p.expert_slab_stride;
    device const uint4* d_qs = (device const uint4*)(eb + p.down_qs_off);
    device const half4* d_sc = (device const half4*)(eb + p.down_scales_off);
    uint n_blocks = p.moe_ff >> 5;
    uint row_tiles = (p.hidden_size + 3u) >> 2;

    threadgroup uint  s_slot[16];
    threadgroup float s_wt[16];

    if (FC_N_TOK == 1u) {
        uint tile_r = tgid.x * 2u + sgid;
        if (tile_r >= row_tiles) return;
        uint tok = plan->expert_tok_indices[idx_base];
        uint slot = tok * p.top_k + plan->expert_tok_kslot[idx_base];
        float w = plan->expert_tok_weights[idx_base];
        float val = dot_tile4_packed_q4_0_sg(d_qs, d_sc, tile_r, n_blocks, inter_in + slot * p.moe_ff, lane);
        if (lane < 4u) {
            uint r = tile_r * 4u + lane;
            if (r < p.hidden_size) moe_partial[slot * p.hidden_size + r] = val * w;
        }
        return;
    }

    uint rBase = tgid.x * 32u;
    if (rBase >= p.hidden_size) return;

    if (cnt == 1u) {
        uint tok = plan->expert_tok_indices[idx_base];
        uint slot = tok * p.top_k + plan->expert_tok_kslot[idx_base];
        float w = plan->expert_tok_weights[idx_base];
        device const float* xp = inter_in + slot * p.moe_ff;
        threadgroup float* sX = (threadgroup float*)sMem;
        uint chunk_cap = min(p.moe_ff, 2816u);
        uint tile0 = tgid.x * 8u + sgid;
        uint tile1 = tile0 + 4u;
        float v0 = 0.0f;
        float v1 = 0.0f;

        for (uint k_base = 0u; k_base < p.moe_ff; k_base += chunk_cap) {
            uint chunk_elems = min(chunk_cap, p.moe_ff - k_base);
            uint vecs = chunk_elems >> 2;
            for (uint v = tid; v < vecs; v += 128u) {
                *(threadgroup float4*)(sX + (v << 2)) = *(device const float4*)(xp + k_base + (v << 2));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint k_blk_base = k_base >> 5;
            uint cur_blocks = chunk_elems >> 5;
            if (tile0 < row_tiles) {
                v0 += dot_tile4_packed_q4_0_slice_sg(
                    d_qs, d_sc, tile0, n_blocks, k_blk_base, cur_blocks, (threadgroup const float*)sX, lane);
            }
            if (tile1 < row_tiles) {
                v1 += dot_tile4_packed_q4_0_slice_sg(
                    d_qs, d_sc, tile1, n_blocks, k_blk_base, cur_blocks, (threadgroup const float*)sX, lane);
            }
            if (k_base + chunk_cap < p.moe_ff) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tile0 < row_tiles) {
            v0 += simd_shuffle_xor(v0, 4u);
            v0 += simd_shuffle_xor(v0, 8u);
            v0 += simd_shuffle_xor(v0, 16u);
            if (lane < 4u) {
                uint r = tile0 * 4u + lane;
                if (r < p.hidden_size) moe_partial[slot * p.hidden_size + r] = v0 * w;
            }
        }
        if (tile1 < row_tiles) {
            v1 += simd_shuffle_xor(v1, 4u);
            v1 += simd_shuffle_xor(v1, 8u);
            v1 += simd_shuffle_xor(v1, 16u);
            if (lane < 4u) {
                uint r = tile1 * 4u + lane;
                if (r < p.hidden_size) moe_partial[slot * p.hidden_size + r] = v1 * w;
            }
        }
        return;
    }

    if (tid < cnt) {
        s_slot[tid] = plan->expert_tok_indices[idx_base + tid] * p.top_k + plan->expert_tok_kslot[idx_base + tid];
        s_wt[tid] = plan->expert_tok_weights[idx_base + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cnt <= 3u) {
        threadgroup float* sX = (threadgroup float*)sMem;
        uint chunk_cap = (cnt == 2u) ? 1024u : 768u;
        uint tile0 = tgid.x * 8u + sgid;
        uint tile1 = tile0 + 4u;
        float4 d0 = float4(0.0f);
        float4 d1 = float4(0.0f);
        uint b_grp = lane >> 2;
        uint row_sub = lane & 3u;

        for (uint k_base = 0u; k_base < p.moe_ff; k_base += chunk_cap) {
            uint chunk_elems = min(chunk_cap, p.moe_ff - k_base);
            uint vecs = chunk_elems >> 2;
            for (uint j = 0u; j < cnt; ++j) {
                device const float* xp = inter_in + s_slot[j] * p.moe_ff + k_base;
                threadgroup float* dst = sX + j * chunk_cap;
                for (uint v = tid; v < vecs; v += 128u) {
                    *(threadgroup float4*)(dst + (v << 2)) = *(device const float4*)(xp + (v << 2));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint k_blk_base = k_base >> 5;
            uint cur_blocks = chunk_elems >> 5;
            #define MOEP_DN_23_PASS(tile_id, d_acc) \
                if ((tile_id) < row_tiles) { \
                    uint tb_base = (tile_id) * n_blocks + k_blk_base; \
                    for (uint b = b_grp; b < cur_blocks; b += 8u) { \
                        uint tb = tb_base + b; \
                        uint4 qd = d_qs[tb * 4u + row_sub]; \
                        float dd = float(d_sc[tb][row_sub]); \
                        float3 ds = float3(0.0f); \
                        threadgroup const float* xb = sX + (b << 5); \
                        for (uint w = 0u; w < 4u; ++w) { \
                            uint xoff = w << 2; \
                            float4 xa0 = *(threadgroup const float4*)(xb + xoff); \
                            float4 xb0 = *(threadgroup const float4*)(xb + xoff + 16u); \
                            float4 xa1 = *(threadgroup const float4*)(xb + chunk_cap + xoff); \
                            float4 xb1 = *(threadgroup const float4*)(xb + chunk_cap + xoff + 16u); \
                            float4 xa2 = (cnt == 3u) ? *(threadgroup const float4*)(xb + 2u * chunk_cap + xoff) : float4(0.0f); \
                            float4 xb2 = (cnt == 3u) ? *(threadgroup const float4*)(xb + 2u * chunk_cap + xoff + 16u) : float4(0.0f); \
                            uint dw = qd[w]; \
                            float4 dlo = moe_packed_q4_unpack_lo(dw); \
                            float4 dhi = moe_packed_q4_unpack_hi(dw); \
                            ds.x += metal::dot(dlo, xa0) + metal::dot(dhi, xb0); \
                            ds.y += metal::dot(dlo, xa1) + metal::dot(dhi, xb1); \
                            if (cnt == 3u) ds.z += metal::dot(dlo, xa2) + metal::dot(dhi, xb2); \
                        } \
                        d_acc.x += dd * ds.x; d_acc.y += dd * ds.y; \
                        if (cnt == 3u) d_acc.z += dd * ds.z; \
                    } \
                }
            MOEP_DN_23_PASS(tile0, d0)
            MOEP_DN_23_PASS(tile1, d1)
            #undef MOEP_DN_23_PASS

            if (k_base + chunk_cap < p.moe_ff) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tile0 < row_tiles) {
            d0 = xor_reduce_tile4(d0);
            if (lane < 4u) {
                uint r = tile0 * 4u + lane;
                if (r < p.hidden_size) {
                    moe_partial[s_slot[0] * p.hidden_size + r] = d0.x * s_wt[0];
                    moe_partial[s_slot[1] * p.hidden_size + r] = d0.y * s_wt[1];
                    if (cnt == 3u) moe_partial[s_slot[2] * p.hidden_size + r] = d0.z * s_wt[2];
                }
            }
        }
        if (tile1 < row_tiles) {
            d1 = xor_reduce_tile4(d1);
            if (lane < 4u) {
                uint r = tile1 * 4u + lane;
                if (r < p.hidden_size) {
                    moe_partial[s_slot[0] * p.hidden_size + r] = d1.x * s_wt[0];
                    moe_partial[s_slot[1] * p.hidden_size + r] = d1.y * s_wt[1];
                    if (cnt == 3u) moe_partial[s_slot[2] * p.hidden_size + r] = d1.z * s_wt[2];
                }
            }
        }
        return;
    }

    // cnt >= 4 (4..=16): BN=32, BK=128, 128-thread uint4 simdgroup_half8x8 -> float8x8 MMA.
    bool m16 = (FC_N_TOK > 8u && cnt > 8u);
    uint BM = m16 ? 16u : 8u;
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
            half4 hx = (tm < cnt && k_col + tk4 < p.moe_ff)
                ? half4(*(device const float4*)(inter_in + s_slot[tm] * p.moe_ff + k_col + tk4))
                : half4(0.0h);
            *(threadgroup half4*)(sX + tm * 136u + tk4) = hx;
        }
        uint4 qd;
        half dd;
        load_packed_q4_0_blk32_k128_regs(d_qs, d_sc, p.hidden_size, n_blocks, rBase, b_base, tid, qd, dd);
        store_packed_q4_0_blk32_k128_sw(qd, dd, sW, 136u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ks_end = min(n_blocks - b_base, 4u) << 2;
        for (uint ks = 0u; ks < ks_end; ++ks) {
            simdgroup_half8x8 A0, B0;
            simdgroup_load(A0, sX + ks * 8u, 136);
            simdgroup_load(B0, sW + col_base * 136u + ks * 8u, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C0, A0, B0, C0);
            if (m16) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, sX + 8u * 136u + ks * 8u, 136);
                simdgroup_multiply_accumulate(C1, A1, B0, C1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C0, outTile + col_base, 32);
    if (m16) {
        simdgroup_store(C1, outTile + 8u * 32u + col_base, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out4_count = cnt * 8u;
    bool aligned_out = ((p.hidden_size & 3u) == 0u);
    for (uint idx4 = tid; idx4 < out4_count; idx4 += 128u) {
        uint tm = idx4 >> 3;
        uint rn4 = (idx4 & 7u) << 2;
        uint tg_r = rBase + rn4;
        uint slot = s_slot[tm];
        float4 ov = (*(threadgroup float4*)(outTile + (tm << 5) + rn4)) * s_wt[tm];
        if (aligned_out && tg_r + 3u < p.hidden_size) {
            *(device float4*)(moe_partial + slot * p.hidden_size + tg_r) = ov;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (tg_r + c < p.hidden_size) moe_partial[slot * p.hidden_size + tg_r + c] = ov[c];
            }
        }
    }
}
