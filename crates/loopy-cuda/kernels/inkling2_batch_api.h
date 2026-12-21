// C ABI of the Inkling 2 batched decode kernels (inkling2_batch.cu).
// Mirrored in crates/loopy-cuda/src/inkling2_batch.rs.
//
// Supports up to INK2B_MAX_BATCH (128) concurrent requests with heterogeneous sequence
// positions, F16 or FP8 E4M3 KV caches, split-K attention, post-conv residual adds,
// batched embeddings, output norm, and soft-capped argmax.
#pragma once

#include "inkling2_api.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INK2B_MAX_BATCH 128u
#define INK2B_MAX_SPLITS 32u
#define INK2B_MIN_BLOCK 64u

typedef struct {
    uint32_t n_active;
    uint32_t pad;
    uint32_t slot[INK2B_MAX_BATCH];
    uint32_t pos[INK2B_MAX_BATCH];
    uint32_t tok[INK2B_MAX_BATCH];
    uint32_t out_tok[INK2B_MAX_BATCH];
    float out_val[INK2B_MAX_BATCH];
} Ink2BatchState;

typedef struct {
    Ink2Mat embd;
    uint64_t st;     // Ink2BatchState*
    uint64_t gamma;  // token_embd_norm weights [d]
    uint64_t out;    // [n_active][d]
    uint32_t n_active;
    float eps;
} Ink2BatchEmbedArgs;

typedef struct {
    uint64_t k_f16;    // [src_cap][kv_dim]
    uint64_t v_f16;    // [src_cap][kv_dim]
    uint64_t k_fp8;    // [n_slots_alloc][dst_cap][kv_dim]
    uint64_t v_fp8;    // [n_slots_alloc][dst_cap][kv_dim]
    uint64_t k_scale;  // [n_slots_alloc][dst_cap][n_kv_heads]
    uint64_t v_scale;  // [n_slots_alloc][dst_cap][n_kv_heads]
    uint32_t slot;
    uint32_t pos0;
    uint32_t n_pos;
    uint32_t src_cap;
    uint32_t dst_cap;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pad;
} Ink2BatchKvQuantArgs;

typedef struct {
    uint64_t st;        // Ink2BatchState*
    uint64_t q_raw;     // [n_active][n_heads * hd]
    uint64_t k_raw;     // [n_active][kv_dim]
    uint64_t v_raw;     // [n_active][kv_dim]
    uint64_t r_raw;     // [n_active][n_heads * rel_dim]
    uint64_t sink;      // [n_active][n_heads]
    uint64_t gate_raw;  // [n_active][q_dim]
    uint64_t k_taps;    // 0 or [n_active][n_kv_heads * conv_k]
    uint64_t v_taps;    // 0 or [n_active][n_kv_heads * conv_k]
    uint64_t q_clip;    // [n_heads * hd]
    uint64_t rel_clip;  // [n_heads * rel_dim]
    uint64_t k_conv_w;  // [kv_dim][conv_k]
    uint64_t v_conv_w;  // [kv_dim][conv_k]
    uint64_t rel_bias;  // [extent][rel_dim]
    uint64_t kv_k;      // [max_batch][kv_cap][kv_dim]
    uint64_t kv_v;      // [max_batch][kv_cap][kv_dim]
    uint64_t kv_k_scale;// 0 or [max_batch][kv_cap][n_kv_heads]
    uint64_t kv_v_scale;// 0 or [max_batch][kv_cap][n_kv_heads]
    uint64_t hist;      // [max_batch][hist_rows][hist_stride]
    uint64_t part;      // [n_active][n_heads][INK2B_MAX_SPLITS][hd + 2]
    uint64_t out;       // [n_active][q_dim]
    uint32_t n_active;
    uint32_t fp8_kv;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rel_dim;
    uint32_t extent;
    uint32_t window;
    uint32_t kv_cap;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t k_off;
    uint32_t v_off;
    uint32_t conv_k;
    uint32_t is_full;
    uint32_t n_splits;
    float qk_clip;
    float rel_clip_t;
    float eps;
    float kq_scale;
    float conv_scale;
    float inv_log_floor;
    float log_alpha;
    float pad_f;
} Ink2BatchAttnArgs;

typedef struct {
    uint64_t st;      // Ink2BatchState*
    uint64_t y;       // [n_active][d]
    uint64_t conv_w;  // [d][conv_k]
    uint64_t hist;    // [max_batch][hist_rows][hist_stride]
    uint64_t resid;   // 0 or [n_active][d]
    uint64_t out;     // [n_active][d]
    uint32_t n_active;
    uint32_t d;
    uint32_t conv_k;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t hist_off;
    float conv_scale;
    uint32_t pad;
} Ink2BatchPostArgs;

typedef struct {
    uint64_t x;       // [n_rows][d]
    uint64_t gamma;   // [d]
    uint64_t out;     // [n_rows][d]
    uint32_t n_rows;
    uint32_t d;
    float eps;
    uint32_t pad;
} Ink2BatchNormArgs;

typedef struct {
    uint64_t st;      // Ink2BatchState*
    uint64_t logits;  // [n_rows][vocab]
    uint32_t b0;
    uint32_t n_rows;
    uint32_t vocab;
    float softcap;
} Ink2BatchArgmaxArgs;

typedef struct {
    uint64_t st;        // Ink2BatchState*
    uint64_t y;         // [n_pairs][d] expert outputs in sorted pair order
    uint64_t slot_pos;  // u32 [n_active * topk]
    uint64_t weight;    // f32 [n_active][topk]
    uint64_t conv_w;    // f32 [d][conv_k]
    uint64_t hist;      // f32 [max_batch][hist_rows][hist_stride]
    uint64_t resid;     // 0 or [n_active][d]
    uint64_t out;       // [n_active][d]
    uint32_t n_active;
    uint32_t d;
    uint32_t topk;
    uint32_t conv_k;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t hist_off;
    float conv_scale;
} Ink2BatchCombinePostArgs;

typedef struct {
    uint64_t st;       // Ink2BatchState*
    uint64_t part_val; // f32 [n_rows][n_part]
    uint64_t part_idx; // u32 [n_rows][n_part]
    uint32_t b0;
    uint32_t n_rows;
    uint32_t n_part;
    uint32_t pad;
} Ink2BatchArgmaxPartArgs;

int32_t loopy_cuda_ink2b_embed(uint64_t stream, const Ink2BatchEmbedArgs* args);
int32_t loopy_cuda_ink2b_kv_f16_to_fp8(uint64_t stream, const Ink2BatchKvQuantArgs* args);
int32_t loopy_cuda_ink2b_attn(uint64_t stream, const Ink2BatchAttnArgs* args);
int32_t loopy_cuda_ink2b_post_conv_resid(uint64_t stream, const Ink2BatchPostArgs* args);
int32_t loopy_cuda_ink2b_moe_combine_post_conv(uint64_t stream, const Ink2BatchCombinePostArgs* args);
int32_t loopy_cuda_ink2b_output_norm(uint64_t stream, const Ink2BatchNormArgs* args);
int32_t loopy_cuda_ink2b_argmax(uint64_t stream, const Ink2BatchArgmaxArgs* args);
int32_t loopy_cuda_ink2b_argmax_partials(uint64_t stream, const Ink2BatchArgmaxPartArgs* args);

#ifdef __cplusplus
}
#endif
