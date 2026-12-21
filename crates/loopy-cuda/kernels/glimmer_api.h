// C ABI of the Muse Glimmer CUDA engine (glimmer.cu + glimmer_vision.cu).
// Mirrored in crates/loopy-cuda/src/glimmer.rs.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GLM_TILE_BYTES 2176u
#define GLM_MAX_TOK 512u      // tokens per forward pass
#define GLM_MAX_TAPS 8u
#define GLM_MAX_SPLIT 8u
#define GLM_MAX_TOPK 16u
#define GLM_MAX_BLOCK 16u     // drafter block tokens
#define GLM_MAX_TREE 64u      // tokens of a tree pass, the anchor included
#define GLM_TREE_DEPTH 16u    // tokens on a root path of a tree pass, the anchor included
#define GLM_PAGE_TOKENS 256u  // 16 tiles of 16 keys per KV page
#define GLM_PAGE_TILES 16u
#define GLM_MAX_SLOTS 96u     // concurrent request slots supported by paged KV

// Matrix slots of the target (loopy_glm_set_matrix).
#define GLM_MAT_QKVG 0u
#define GLM_MAT_O 1u
#define GLM_MAT_GU 2u
#define GLM_MAT_DOWN 3u
#define GLM_MAT_HEAD 4u

// Vector slots of the target (loopy_glm_set_vector).
#define GLM_VEC_ATTN_NORM 0u
#define GLM_VEC_POST_ATTN 1u
#define GLM_VEC_FFN_NORM 2u
#define GLM_VEC_POST_FFN 3u
#define GLM_VEC_Q_NORM 4u
#define GLM_VEC_K_NORM 5u
#define GLM_VEC_OUT_NORM 6u   // layer ignored
#define GLM_VEC_CVEC 7u       // optional unit refusal-direction vector per layer

// LM head modes of loopy_glm_forward.
#define GLM_HEAD_NONE 0u
#define GLM_HEAD_ALL 1u
#define GLM_HEAD_LAST 2u

// loopy_glm_read selectors.
#define GLM_READ_LOGITS 0u
#define GLM_READ_HIDDEN 1u
#define GLM_READ_TAPS 2u

#define GLM_FLAG_GRAPH 1u      // replay passes from captured CUDA graphs
#define GLM_FLAG_PDL 2u        // programmatic dependent launch
#define GLM_FLAG_FP8_KV 4u     // 1-byte finite E4M3 KV cache (2x capacity & bandwidth)
#define GLM_FLAG_PAGED_SWA 8u  // circular SWA ring buffer + 256-token dynamic paged global KV

typedef struct {
    uint32_t n_layers;
    uint32_t d;
    uint32_t ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab;
    uint32_t window;      // sliding-window layers see keys at distance < window
    uint32_t kv_cap;      // max logical positions per sequence
    uint32_t max_tok;     // largest pass, at most GLM_MAX_TOK
    uint32_t act16;       // 0 = int8 activation codes, 1 = int16
    uint32_t n_taps;
    uint32_t tap_layers[GLM_MAX_TAPS];
    uint32_t split[5];
    uint32_t flags;
    uint32_t max_slots;   // 0 or 1 = single slot; up to GLM_MAX_SLOTS
    uint32_t total_pages; // 0 = ceil(kv_cap / 256); shared global KV page pool across slots
    float eps;
    float post_eps;
    float rope_theta;
    float logit_scale;
    float softcap;        // 0 = none
    float cvec_scale;     // 0 = disabled
} GlmDesc;

int32_t loopy_glm_create(const GlmDesc* desc, const uint8_t* layer_is_swa, uint64_t* out_handle);
void loopy_glm_destroy(uint64_t handle);
int32_t loopy_glm_set_embd(uint64_t handle, const uint8_t* rows, uint64_t n_bytes);
int32_t loopy_glm_set_matrix(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint8_t* tiles, uint64_t n_bytes,
    uint32_t n_rows, uint32_t n_cols);
int32_t loopy_glm_set_vector(
    uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint32_t n);
int32_t loopy_glm_finalize(uint64_t handle);

int32_t loopy_glm_seq_len(uint64_t handle, uint32_t* out);
int32_t loopy_glm_seq_len_slot(uint64_t handle, uint32_t slot, uint32_t* out);
int32_t loopy_glm_free_pages(uint64_t handle, uint32_t* out);
int32_t loopy_glm_total_pages(uint64_t handle, uint32_t* out);
int32_t loopy_glm_max_slots(uint64_t handle, uint32_t* out);
int32_t loopy_glm_truncate(uint64_t handle, uint32_t len);
int32_t loopy_glm_truncate_slot(uint64_t handle, uint32_t slot, uint32_t len);

typedef struct {
    float temp;
    float top_p;
    float min_p;
    uint32_t top_k;
    float rng_u;
} GlmSampleParam;

int32_t loopy_glm_forward(
    uint64_t handle, const uint32_t* tokens, uint32_t n, uint32_t head_mode, uint32_t* out_tok,
    float* out_val);
int32_t loopy_glm_forward_slot(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, const float* embd_override,
    const uint8_t* embd_mask, uint32_t n, uint32_t head_mode, uint32_t* out_tok, float* out_val);
int32_t loopy_glm_forward_slot_sampled(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, const float* embd_override,
    const uint8_t* embd_mask, uint32_t n, uint32_t head_mode, const GlmSampleParam* sample_last,
    uint32_t* out_tok, float* out_val);
int32_t loopy_glm_step_batch(
    uint64_t handle, uint32_t n_active, const uint32_t* slots, const uint32_t* tokens,
    uint32_t* out_tok, float* out_val);
int32_t loopy_glm_step_batch_sampled(
    uint64_t handle, uint32_t n_active, const uint32_t* slots, const uint32_t* tokens,
    const GlmSampleParam* sample_params, uint32_t* out_tok, float* out_val);

int32_t loopy_glm_forward_tree(
    uint64_t handle, const uint32_t* tokens, const uint8_t* parent, uint32_t n, uint32_t* out_tok,
    float* out_val);
int32_t loopy_glm_tree_commit(uint64_t handle, const uint32_t* keep, uint32_t n_keep);
int32_t loopy_glm_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n);
int32_t loopy_glm_device_bytes(uint64_t handle, uint64_t* out);

// ---- DFlash-2 drafter ----

#define GLM_DFL_MAT_FC 0u
#define GLM_DFL_MAT_KV_ALL 1u
#define GLM_DFL_MAT_QKV 2u
#define GLM_DFL_MAT_O 3u
#define GLM_DFL_MAT_GU 4u
#define GLM_DFL_MAT_DOWN 5u

#define GLM_DFL_F32_ATTN_NORM 0u
#define GLM_DFL_F32_FFN_NORM 1u
#define GLM_DFL_F32_Q_NORM 2u
#define GLM_DFL_F32_K_NORM 3u
#define GLM_DFL_F32_ATTN_CONV_BASE 4u
#define GLM_DFL_F32_FFN_CONV_BASE 5u
#define GLM_DFL_F32_ENC_NORM 6u
#define GLM_DFL_F32_OUT_NORM 7u

#define GLM_DFL_BF16_SEL_PREV 0u
#define GLM_DFL_BF16_SEL_NEXT 1u
#define GLM_DFL_BF16_SEL_HIDDEN 2u
#define GLM_DFL_BF16_ATTN_CONV_PROJ 3u
#define GLM_DFL_BF16_FFN_CONV_PROJ 4u

#define GLM_DFL_READ_HIDDEN 0u
#define GLM_DFL_READ_CANDS 1u
#define GLM_DFL_READ_SCORES 2u

typedef struct {
    uint32_t n_layers;
    uint32_t d;
    uint32_t ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t conv_kernel;
    uint32_t conv_group;
    uint32_t rank;
    uint32_t top_k;
    uint32_t n_taps;
    uint32_t window;
    uint32_t ctx_cap;
    uint32_t act16;
    uint32_t mask_token;
    uint32_t softcap_post;
    uint32_t split[6];
    float eps;
    float rope_theta;
    float logit_scale;
    float softcap;
} GlmDflDesc;

int32_t loopy_glm_dfl_create(uint64_t target, const GlmDflDesc* desc, uint64_t* out_handle);
void loopy_glm_dfl_destroy(uint64_t handle);
int32_t loopy_glm_dfl_set_matrix(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint8_t* tiles, uint64_t n_bytes,
    uint32_t n_rows, uint32_t n_cols);
int32_t loopy_glm_dfl_set_f32(
    uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint64_t n);
int32_t loopy_glm_dfl_set_bf16(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint16_t* values, uint64_t n);
int32_t loopy_glm_dfl_finalize(uint64_t handle);
int32_t loopy_glm_dfl_ctx_len(uint64_t handle, uint32_t* out);
int32_t loopy_glm_dfl_truncate(uint64_t handle, uint32_t len);
int32_t loopy_glm_dfl_inject(uint64_t handle, uint32_t n);
int32_t loopy_glm_dfl_draft(
    uint64_t handle, uint32_t anchor, uint32_t n_block, float p_min, uint32_t* out_tok,
    float* out_conf, uint32_t* n_out);
int32_t loopy_glm_dfl_lattice(uint64_t handle, uint32_t* cand, float* scores, uint32_t n_slots);
int32_t loopy_glm_dfl_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n);
int32_t loopy_glm_dfl_device_bytes(uint64_t handle, uint64_t* out);

// ---- Multimodal Vision Encoder & Projector (mmproj-Muse-Glimmer-1.5) ----

#define GLM_VIS_MAT_PATCH 0u    // [hidden, patch_in_padded=640]
#define GLM_VIS_MAT_QKV 1u      // [3 * hidden, hidden] per layer
#define GLM_VIS_MAT_OUT 2u      // [hidden, hidden] per layer
#define GLM_VIS_MAT_FFN_UP 3u   // [ff, hidden] per layer
#define GLM_VIS_MAT_FFN_DN 4u   // [hidden, ff] per layer
#define GLM_VIS_MAT_MM0 5u      // [proj_dim, hidden * merge_sq]
#define GLM_VIS_MAT_MM1 6u      // [proj_dim, proj_dim]
#define GLM_VIS_MAT_MM2 7u      // [llm_dim, proj_dim]

#define GLM_VIS_F32_PRE_LN_W 0u
#define GLM_VIS_F32_PRE_LN_B 1u
#define GLM_VIS_F32_POST_LN_W 2u
#define GLM_VIS_F32_POST_LN_B 3u
#define GLM_VIS_F32_LN1_W 4u
#define GLM_VIS_F32_LN1_B 5u
#define GLM_VIS_F32_LN2_W 6u
#define GLM_VIS_F32_LN2_B 7u
#define GLM_VIS_F32_QKV_B 8u    // [3 * hidden]
#define GLM_VIS_F32_OUT_B 9u    // [hidden]
#define GLM_VIS_F32_FFN_UP_B 10u// [ff]
#define GLM_VIS_F32_FFN_DN_B 11u// [hidden]

typedef struct {
    uint32_t n_layers;          // 50
    uint32_t hidden;            // 1536
    uint32_t ff;                // 8960
    uint32_t n_heads;           // 16
    uint32_t head_dim;          // 96
    uint32_t patch_in_pad;      // 640 (588 padded to 640)
    uint32_t merge_size;        // 2
    uint32_t proj_dim;          // 4096
    uint32_t llm_dim;           // 6656
    uint32_t max_patches;       // e.g. 4096 or 16384
    float ln_eps;               // 1e-5
    float rms_eps;              // 1e-6 (perception_emb_norm)
} GlmVisDesc;

int32_t loopy_glm_vis_create(const GlmVisDesc* desc, const uint8_t* layer_is_full, uint64_t* out_handle);
void loopy_glm_vis_destroy(uint64_t handle);
int32_t loopy_glm_vis_set_bf16_mat(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint16_t* row_major_bf16, uint32_t rows, uint32_t cols);
int32_t loopy_glm_vis_set_f32_vec(
    uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint32_t n);
int32_t loopy_glm_vis_finalize(uint64_t handle);
// Encodes one image already ordered in sparse window order (`n_patches`, `n_windows`, `win_offsets` of length `n_windows + 1`).
// `patches_bf16`: [n_patches, patch_in_pad] BF16
// `pos_emb_f32`: [n_patches, hidden] F32 (bilinearly interpolated on host in sparse order)
// `rope_cos`, `rope_sin`: [n_patches, head_dim / 2] F32 (in sparse order)
// `inv_perm`: [n_patches] uint32_t mapping unpermuted patch index -> sparse index
// `grid_h`, `grid_w`: patch grid dimensions (multiples of merge_size)
// `out_embeds_f32`: host output [(grid_h / merge_size) * (grid_w / merge_size) * llm_dim] F32
int32_t loopy_glm_vis_encode(
    uint64_t handle, uint32_t n_patches, uint32_t grid_h, uint32_t grid_w,
    uint32_t n_windows, const uint32_t* win_offsets, const uint32_t* inv_perm,
    const uint16_t* patches_bf16, const float* pos_emb_f32,
    const float* rope_cos, const float* rope_sin, float* out_embeds_f32);
int32_t loopy_glm_vis_device_bytes(uint64_t handle, uint64_t* out);

#ifdef __cplusplus
}
#endif
