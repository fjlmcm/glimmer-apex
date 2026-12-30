// C ABI of the Muse Glimmer CUDA engine (glimmer.cu + glimmer_fast.cu + glimmer_vision.cu).
// Mirrored in crates/loopy-cuda/src/glimmer.rs.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GLM_TILE_BYTES 2176u
#define GLM_NVFP4_TILE_BYTES 2368u
#define GLM_G64_4B_TILE_BYTES 2304u
#define GLM_G64_3B_TILE_BYTES 1792u
#define GLM_G64_2B_TILE_BYTES 1280u

#define GLM_WMODE_G256 0u
#define GLM_WMODE_NVFP4 1u
#define GLM_WMODE_G64_4B 2u
#define GLM_WMODE_G64_3B 3u
#define GLM_WMODE_G64_2B 4u
#define GLM_MAX_TOK 512u      // tokens per forward pass
#define GLM_MAX_TAPS 8u
#define GLM_MAX_SPLIT 8u
#define GLM_MAX_TOPK 16u
#define GLM_MAX_BLOCK 16u     // drafter block tokens
#define GLM_MAX_TREE 64u      // tokens of a tree pass, the anchor included
#define GLM_TREE_DEPTH 32u    // tokens on a root path of a tree pass, the anchor included (supports 2-block chaining)
#define GLM_PAGE_TOKENS 256u  // 16 tiles of 16 keys per KV page
#define GLM_PAGE_TILES 16u
#define GLM_MAX_SLOTS 128u    // concurrent request slots supported by paged KV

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

#define GLM_FLAG_GRAPH 1u         // replay passes from captured CUDA graphs
#define GLM_FLAG_PDL 2u           // programmatic dependent launch
#define GLM_FLAG_FP8_KV 4u        // 1-byte finite E4M3 KV cache (2x capacity & bandwidth)
#define GLM_FLAG_PAGED_SWA 8u     // circular SWA ring buffer + 256-token dynamic paged global KV
#define GLM_FLAG_Q4_KV 16u        // 4-bit non-linear NF4_64 block-scaled paged global KV (~4x capacity)
#define GLM_FLAG_FAST_PREFILL 32u // multi-query causal FlashAttention-2 prefill + FMA tiled prefill GEMM
#define GLM_FLAG_NVFP4 64u        // Blackwell sm_120a native mxf4nvf4 block-scaled FP4 Tensor Core GEMM
#define GLM_FLAG_MEGA_POOL 128u   // expand shared paged KV pool across all remaining GPU VRAM beyond kv_cap
#define GLM_FLAG_NVFP4_KV 256u    // Unit-scale Block-16 NVFP4 (E2M1 + UE4M3, 288 B/layer/tok) Paged Global KV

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
    uint32_t cuda_device; // CUDA device ordinal for this context (0 by default; 0 and 1 for TP=2)
    uint32_t nvfp4_mode;  // 0 = auto (2-term exact on sm_120a when GLM_FLAG_NVFP4), 1 = fast 1-term, 2 = exact 2-term
    float eps;
    float post_eps;
    float rope_theta;
    float logit_scale;
    float softcap;        // 0 = none
    float cvec_scale;     // 0 = disabled
    float host_kv_cache_gb; // >0 = Tier-2 pinned host DRAM Radix KV cache capacity in GiB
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

// Links Shard 0 (`handle0` on GPU 0) and Shard 1 (`handle1` on GPU 1) for zero-NCCL CUDA P2P TP=2.
// Ownership of `handle1` remains with the caller (destroy `handle0` before `handle1`).
int32_t loopy_glm_enable_tp2(uint64_t handle0, uint64_t handle1);

int32_t loopy_glm_seq_len(uint64_t handle, uint32_t* out);
int32_t loopy_glm_seq_len_slot(uint64_t handle, uint32_t slot, uint32_t* out);
int32_t loopy_glm_free_pages(uint64_t handle, uint32_t* out);
int32_t loopy_glm_total_pages(uint64_t handle, uint32_t* out);
int32_t loopy_glm_max_slots(uint64_t handle, uint32_t* out);
int32_t loopy_glm_truncate(uint64_t handle, uint32_t len);
int32_t loopy_glm_truncate_slot(uint64_t handle, uint32_t slot, uint32_t len);

// 256-token block-hashed Paged Radix Prefix Cache (Copy-on-Write shared global KV pages + SWA tail snapshot).
// Matches up to `max_match_tokens` (rounded down to a multiple of 256, leaving >=1 token to prefill),
// binds shared physical pages into `slot`, restores the SWA ring tail (and optional `dfl_handle` SWA tail),
// sets `slot_len[slot] = *out_matched`, and returns `cudaSuccess`.
int32_t loopy_glm_radix_match_and_load(
    uint64_t handle, uint64_t dfl_handle, uint32_t slot, const uint32_t* tokens,
    uint32_t max_match_tokens, uint32_t* out_matched);
// Inserts any newly completed 256-token prefix blocks `[0 .. n_valid_tokens)` of `slot` into the Radix Cache.
int32_t loopy_glm_radix_insert(
    uint64_t handle, uint64_t dfl_handle, uint32_t slot, const uint32_t* tokens,
    uint32_t n_valid_tokens);
// Queries Tier-2 Pinned Host DRAM Radix KV Cache usage & DMA page migration counters.
int32_t loopy_glm_host_kv_stats(
    uint64_t handle, uint32_t* out_used_pages, uint32_t* out_max_pages,
    uint64_t* out_evicted_pages, uint64_t* out_promoted_pages);

typedef struct {
    float temp;
    float top_p;
    float min_p;
    uint32_t top_k;
    float rng_u;
    uint32_t has_mask;
    uint32_t mask_slot;
} GlmSampleParam;

// Uploads a `[ceil(vocab / 32)]` GPU token bitmask (`1` = allowed, `0` = masked to `-INF`) into
// device mask row `mask_slot` (`0 <= mask_slot < GLM_MAX_TOK`) for zero-overhead constrained decoding.
int32_t loopy_glm_set_logit_mask(
    uint64_t handle, uint32_t mask_slot, const uint32_t* mask_words, uint32_t n_words);

// Suppresses tap capture (and async Stream-2 drafter injection) on the next forward pass when `skip != 0`
// (used for interior prefill chunks wholly prior to `prompt_len - DF_RING_CAP`).
int32_t loopy_glm_set_skip_taps(uint64_t handle, uint32_t skip);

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

// Multi-slot batched speculative verification across `n_active` concurrent slots.
// For slot `i`, `cand_offsets[i] .. cand_offsets[i] + cand_counts[i]` in `cand_tokens` holds
// `[anchor_i, draft_{i,0}, ..., draft_{i,K_i-1}]` (`cand_counts[i] >= 1`).
// Verifies all `M = sum(cand_counts[i])` tokens in one target pass, writes `1 <= out_counts[i] <= cand_counts[i]`
// accepted/emitted tokens for slot `i` starting at `out_emitted + cand_offsets[i]`, advances `slot_len[slots[i]]`
// by `out_counts[i]`, and (if `dfl_handle != 0`) injects the accepted tap rows into the drafter.
int32_t loopy_glm_step_batch_spec(
    uint64_t handle, uint64_t dfl_handle, uint32_t n_active, const uint32_t* slots,
    const uint32_t* cand_tokens, const uint32_t* cand_offsets, const uint32_t* cand_counts,
    const GlmSampleParam* sample_params, uint32_t* out_emitted, uint32_t* out_counts);
// Variant of `loopy_glm_step_batch_spec` accepting optional per-candidate mask row indices
// `cand_mask_slots` (`-1` = unconstrained, `0..GLM_MAX_TOK-1` = row uploaded via `loopy_glm_set_logit_mask`).
int32_t loopy_glm_step_batch_spec_masked(
    uint64_t handle, uint64_t dfl_handle, uint32_t n_active, const uint32_t* slots,
    const uint32_t* cand_tokens, const uint32_t* cand_offsets, const uint32_t* cand_counts,
    const GlmSampleParam* sample_params, const int32_t* cand_mask_slots,
    uint32_t* out_emitted, uint32_t* out_counts);
// DSpark Confidence-Gated Static-Graphed Ragged Target Verification (`t_verify` in `{64, 128, 256}`):
// packs `total_m = sum(cand_counts[i]) <= t_verify` ragged candidate prefixes into a static `t_verify`-token
// CUDA Graph (padding `[total_m .. t_verify)` with `tok_slot = 0xFFFFFFFFu` short-circuiting KV reads/writes),
// performs greedy/sampled prefix matching, and executes 1 static Ragged Context KV Scatter Graph (`0.23 ms`).
int32_t loopy_glm_step_batch_dspark(
    uint64_t handle, uint64_t dfl_handle, uint32_t n_active, const uint32_t* slots,
    const uint32_t* cand_tokens, const uint32_t* cand_offsets, const uint32_t* cand_counts,
    uint32_t t_verify, const GlmSampleParam* sample_params, const int32_t* cand_mask_slots,
    uint32_t* out_emitted, uint32_t* out_counts);

// ---- Sub-Millisecond Per-Request Hot-Swappable Multi-LoRA ----

#define GLM_MAX_LORAS 16u
#define GLM_MAX_LORA_RANK 128u

#define GLM_LORA_ATTN_Q 0u
#define GLM_LORA_ATTN_K 1u
#define GLM_LORA_ATTN_V 2u
#define GLM_LORA_ATTN_GATE 3u
#define GLM_LORA_ATTN_O 4u
#define GLM_LORA_FFN_GATE 5u
#define GLM_LORA_FFN_UP 6u
#define GLM_LORA_FFN_DOWN 7u
#define GLM_LORA_HEAD 8u
#define GLM_LORA_PROJ_COUNT 9u

int32_t loopy_glm_lora_add(uint64_t handle, float alpha_over_rank, uint32_t* out_lora_id);
int32_t loopy_glm_lora_set_proj(
    uint64_t handle, uint32_t lora_id, uint32_t layer, uint32_t proj_slot, uint32_t rank,
    const uint16_t* a_bf16, uint32_t in_cols, const uint16_t* b_bf16, uint32_t out_rows);
int32_t loopy_glm_set_slot_lora(uint64_t handle, uint32_t slot, uint32_t lora_id, float scale);

int32_t loopy_glm_forward_tree(
    uint64_t handle, const uint32_t* tokens, const uint8_t* parent, uint32_t n, uint32_t* out_tok,
    float* out_val);
int32_t loopy_glm_forward_tree_slot(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, const uint8_t* parent, uint32_t n,
    uint32_t* out_tok, float* out_val);
int32_t loopy_glm_forward_tree_slot_sampled(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, const uint8_t* parent, uint32_t n,
    const GlmSampleParam* sample_param, uint32_t* out_tok, float* out_val);
int32_t loopy_glm_tree_commit(uint64_t handle, const uint32_t* keep, uint32_t n_keep);
int32_t loopy_glm_tree_commit_slot(uint64_t handle, uint32_t slot, const uint32_t* keep, uint32_t n_keep);
// Fused single-sync speculative step transition: commits `keep[0..n_keep)` into target KV + taps,
// injects the `n_keep` tap rows into `dfl_handle` on `slot`, and immediately runs the next DFlash-2
// draft block of `next_n_block` tokens rooted at `next_anchor` on the same stream with PDL overlap.
int32_t loopy_glm_tree_commit_inject_draft_slot(
    uint64_t handle, uint64_t dfl_handle, uint32_t slot,
    const uint32_t* keep, uint32_t n_keep,
    uint32_t next_anchor, uint32_t next_n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out);
int32_t loopy_glm_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n);
int32_t loopy_glm_device_bytes(uint64_t handle, uint64_t* out);
int32_t loopy_glm_borrow_scratch(uint64_t handle, void** out_ptr, uint64_t* out_bytes);

// ---- Native Calibrated Decision Engine (0-Decode Multi-Slot Packed Classification) ----

#define GLM_MAX_DECIDE_LABELS 16u
#define GLM_MAX_LABEL_VARS 4u

typedef struct {
    uint32_t n_labels;
    float temperature;
    uint32_t cand_counts[GLM_MAX_DECIDE_LABELS];
    uint32_t cand_ids[GLM_MAX_DECIDE_LABELS * GLM_MAX_LABEL_VARS];
} GlmDecideSpec;

typedef struct {
    uint32_t best_label;
    uint32_t top_vocab_token;
    float top_vocab_prob;
    float label_mass;
    float vocab_entropy;
    float label_entropy;
    float norm_probs[GLM_MAX_DECIDE_LABELS];
    float raw_probs[GLM_MAX_DECIDE_LABELS];
} GlmDecideResult;

// Runs `n_req` (`1 <= n_req <= max_slots`) ragged suffix segments (`sum(counts) <= max_tok`) in one
// 52-layer target pass, gathers only the `n_req` final hidden states for a sparse `n_req`-row LM Head
// GEMM, and computes exact 202K-vocab LogSumExp, Shannon predictive entropy, and calibrated codebook
// probabilities in GPU L2 cache. Advances `slot_len[slots[i]]` by `counts[i]`.
int32_t loopy_glm_decide_batch(
    uint64_t handle, uint32_t n_req, const uint32_t* slots,
    const uint32_t* tokens, const uint32_t* offsets, const uint32_t* counts,
    const float* embd_override, const uint8_t* embd_mask,
    const GlmDecideSpec* specs, GlmDecideResult* out_results);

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
// Optionally builds a lossless GPU-repacked subset Drafter LM Head from `n_tokens` (`n_tokens % 16 == 0`,
// sorted ascending) vocabulary IDs when free GPU VRAM permits; automatically skipped if VRAM is tight.
int32_t loopy_glm_dfl_set_shortlist(uint64_t handle, const uint32_t* token_ids, uint32_t n_tokens);
int32_t loopy_glm_dfl_ctx_len(uint64_t handle, uint32_t* out);
int32_t loopy_glm_dfl_ctx_len_slot(uint64_t handle, uint32_t slot, uint32_t* out);
int32_t loopy_glm_dfl_max_slots(uint64_t handle, uint32_t* out);
int32_t loopy_glm_dfl_truncate(uint64_t handle, uint32_t len);
int32_t loopy_glm_dfl_truncate_slot(uint64_t handle, uint32_t slot, uint32_t len);
int32_t loopy_glm_dfl_advance_slot(uint64_t handle, uint32_t slot, uint32_t n);
int32_t loopy_glm_dfl_inject(uint64_t handle, uint32_t n);
int32_t loopy_glm_dfl_inject_slot(uint64_t handle, uint32_t slot, uint32_t tok_off, uint32_t n);
int32_t loopy_glm_dfl_draft(
    uint64_t handle, uint32_t anchor, uint32_t n_block, float p_min, uint32_t* out_tok,
    float* out_conf, uint32_t* n_out);
int32_t loopy_glm_dfl_draft_slot(
    uint64_t handle, uint32_t slot, uint32_t anchor, uint32_t n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out);
// Drafts a chained 2nd DFlash-2 block at temporary position `slot_ctx[slot] + ctx_offset`
// (attending to target context `[0..slot_ctx)` plus Block 1's uncommitted draft KV `[slot_ctx..slot_ctx+ctx_offset)`)
// without advancing `slot_ctx[slot]`.
int32_t loopy_glm_dfl_draft_chained_slot(
    uint64_t handle, uint32_t slot, uint32_t ctx_offset,
    uint32_t anchor, uint32_t n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out);
// Drafts `k_draft` tokens (`1 <= k_draft < block_size`) simultaneously across `n_active` slots in a single GPU pass.
// `out_drafts` receives `[n_active * k_draft]` token IDs (`slot i` at `out_drafts + i * k_draft`).
int32_t loopy_glm_dfl_draft_batch(
    uint64_t handle, uint32_t n_active, const uint32_t* slots, const uint32_t* anchors,
    uint32_t k_draft, uint32_t* out_drafts);
// Batched DFlash-2 draft + GPU Top-16 conditional softmax selector walk across `n_active` (`1..=128`) slots.
// Writes `n_active * (k_draft + 1)` token IDs (`[anchor_i, d_{i,0}, ..., d_{i,k_draft-1}]`) into `out_draft_ids`
// and `n_active * (k_draft + 1)` monotonic cumulative survival probabilities (`2.0f` at slot 0 anchor,
// `s_surv *= conf` for `1..=k_draft`) into `out_surv_probs`.
int32_t loopy_glm_dfl_draft_batch_dspark(
    uint64_t handle, uint32_t n_active, const uint32_t* slots, const uint32_t* anchors,
    uint32_t k_draft, uint32_t* out_draft_ids, float* out_surv_probs);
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
#define GLM_VIS_MAT_PATCH_T0 8u // [hidden, patch_in_padded=640] (video temporal t=0 patch weight)
#define GLM_VIS_MAT_PATCH_T1 9u // [hidden, patch_in_padded=640] (video temporal t=1 patch weight)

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
#define GLM_VIS_F32_POS_TABLE 12u // [32 * 32 * hidden]

#define GLM_VIS_FLAG_DYNAMIC 1u // Stage 50-layer ViT in pinned host RAM (0 GiB idle VRAM) + 2-layer ping-pong stream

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
    uint32_t flags;             // bitmask of GLM_VIS_FLAG_*
    float ln_eps;               // 1e-5
    float rms_eps;              // 1e-6 (perception_emb_norm)
} GlmVisDesc;

typedef struct {
    const uint8_t* rgb;         // host RGB8 pixels for t=0 [orig_h * orig_w * 3]
    const uint8_t* rgb_t1;      // optional host RGB8 pixels for t=1 (NULL => static image)
    uint32_t orig_h;
    uint32_t orig_w;
    uint32_t grid_h;            // target_h / 14 (multiple of merge_size * max(1, pool_factor))
    uint32_t grid_w;            // target_w / 14 (multiple of merge_size * max(1, pool_factor))
    uint32_t pool_factor;       // 0 or 1 = static image, 2 = video 2x2 pre-shuffle spatial avg pool
} GlmVisRgbItem;

int32_t loopy_glm_vis_create(const GlmVisDesc* desc, const uint8_t* layer_is_full, uint64_t* out_handle);
void loopy_glm_vis_destroy(uint64_t handle);
int32_t loopy_glm_vis_set_bf16_mat(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint16_t* row_major_bf16, uint32_t rows, uint32_t cols);
int32_t loopy_glm_vis_set_f32_vec(
    uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint32_t n);
int32_t loopy_glm_vis_finalize(uint64_t handle);
int32_t loopy_glm_vis_encode(
    uint64_t handle, uint32_t n_patches, uint32_t grid_h, uint32_t grid_w,
    uint32_t n_windows, const uint32_t* win_offsets, const uint32_t* inv_perm,
    const uint16_t* patches_bf16, const float* pos_emb_f32,
    const float* rope_cos, const float* rope_sin, float* out_embeds_f32);
// GPU-accelerated Lanczos3 resize + normalization + 32x32 sparse patch extraction + 2D RoPE +
// multi-image batched 50-layer ViT execution across `n_images` (`sum(n_patches) <= max_patches`) in one pass.
int32_t loopy_glm_vis_encode_rgb_batch(
    uint64_t handle, uint32_t n_images, const GlmVisRgbItem* items, float* out_embeds_f32);
int32_t loopy_glm_vis_device_bytes(uint64_t handle, uint64_t* out);
int32_t loopy_glm_vis_set_scratch(uint64_t handle, void* ptr, uint64_t n_bytes);

#ifdef __cplusplus
}
#endif
