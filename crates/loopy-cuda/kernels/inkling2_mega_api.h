// C ABI of the Inkling 2 170-CTA persistent decode megakernel (inkling2_mega.cu).
// Mirrored in crates/loopy-cuda/src/inkling2_mega.rs.
#pragma once

#include "inkling2_api.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Per-visit static/KV descriptor table uploaded once by CudaInkling2Engine (re-uploaded if a
// full-attention KV buffer grows). Every pointer is a device address.
typedef struct {
    uint64_t x_in;
    uint64_t x_out;
    uint64_t attn_states[INK2_MAX_STATES];
    uint64_t push;
    uint64_t attn_res_query;
    uint64_t ffn_states[INK2_MAX_STATES];
    uint64_t ffn_res_query;
    uint64_t bank[INK2_MAX_STATES];
    uint64_t bank_out;
    uint64_t msg_query;
    uint64_t inp_norm[3];
    uint64_t q_clip;
    uint64_t rel_clip;
    uint64_t rel_bias;
    uint64_t k_conv_w;
    uint64_t v_conv_w;
    uint64_t attn_post_conv;
    uint64_t ffn_post_conv;
    uint64_t kv_k;
    uint64_t kv_v;
    uint64_t hist;
    uint64_t ffn_norm;
    uint64_t sel_bias;
    Ink2Mat ctrl_down[INK2_MAX_CTRL];
    Ink2Mat ctrl_gain[INK2_MAX_CTRL];
    Ink2Mat ctrl_forget[INK2_MAX_CTRL];
    Ink2Mat wq;
    Ink2Mat wk;
    Ink2Mat wv;
    Ink2Mat wo;
    Ink2Mat gate;
    Ink2Mat sink;
    Ink2Mat rel;
    Ink2Mat k_conv_proj;
    Ink2Mat v_conv_proj;
    Ink2Mat router;
    Ink2Mat gate_up;
    Ink2Mat down;
    uint32_t n_attn_states;
    uint32_t n_attn_queries;
    uint32_t n_ffn_states;
    uint32_t has_ctrl;
    uint32_t n_bank;
    uint32_t is_full;
    uint32_t window;
    uint32_t kv_cap;
    uint32_t rel_extent;
    uint32_t starts_block;
} Ink2MegaVisit;

// Launch arguments for one single-token greedy decode step (n_tok = 1).
typedef struct {
    Ink2Mat token_embd;
    Ink2Mat output;
    uint64_t st;        // Ink2Step*
    uint64_t bar;       // u32[2]: [arrival_cnt, monotonic_epoch], zeroed once at init
    uint64_t visits;    // const Ink2MegaVisit* [n_visits]
    uint64_t token_norm;
    uint64_t output_norm;
    uint64_t output_res_query;
    uint64_t final_x;
    uint64_t final_states[INK2_MAX_STATES];
    uint64_t xs0;
    uint64_t mixed[3];
    uint64_t msg[INK2_MAX_CTRL];
    uint64_t u_in[3];
    uint64_t ctrl_g[INK2_MAX_CTRL];
    uint64_t x_mid;
    uint64_t ffn_mixed;
    uint64_t u_ffn;
    uint64_t q_raw;
    uint64_t k_raw;
    uint64_t v_raw;
    uint64_t r_raw;
    uint64_t sink;
    uint64_t gate_raw;
    uint64_t k_taps;
    uint64_t v_taps;
    uint64_t attn_out;
    uint64_t attn_part;
    uint64_t router_logits;
    uint64_t router_inv;
    uint64_t topk_ids;
    uint64_t topk_w;
    uint64_t moe_act;
    uint64_t h_final;
    uint64_t part_val;
    uint64_t part_idx;
    uint32_t n_final_states;
    uint32_t n_visits;
    uint32_t d;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rel_dim;
    uint32_t conv_k;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t rank;
    uint32_t n_exp;
    uint32_t topk;
    uint32_t ff;
    uint32_t n_final_out;
    uint32_t part_stride;
    uint32_t advance;
    uint32_t max_ctas;  // 0 = hardware resident cap
    float eps;
    float qk_clip;
    float rel_clip_t;
    float kq_scale;
    float conv_scale_static;
    float conv_scale_dyn;
    float inv_log_floor;
    float log_alpha;
    float exp_w_scale;
    float situ_beta;
    float situ_linear_beta;
    float softcap;
} Ink2MegaArgs;

int32_t loopy_cuda_ink2_mega_max_ctas(const Ink2MegaArgs* args, uint32_t* out_ctas);
int32_t loopy_cuda_ink2_mega_decode(uint64_t stream, const Ink2MegaArgs* args);

#ifdef __cplusplus
}
#endif
