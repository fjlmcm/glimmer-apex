//! Rust side of the Muse Glimmer engine ABI (`kernels/glimmer_api.h`). The structs mirror the
//! header field for field. Weights are uploaded in the layouts of [`crate::glimmer_layout`].

use crate::error::{CudaError, Result};
use crate::ffi::check_cuda;

pub const GLM_MAX_TOK: usize = 512;
/// Tokens of a tree pass, the root included (`GLM_MAX_TREE`).
pub const GLM_MAX_TREE: usize = 64;
/// Tokens on a root path of a tree pass, the root included (`GLM_TREE_DEPTH`).
pub const GLM_TREE_DEPTH: usize = 32;
pub const GLM_MAX_TAPS: usize = 8;
pub const GLM_MAX_SPLIT: usize = 8;
pub const GLM_MAX_TOPK: usize = 16;
pub const GLM_MAX_BLOCK: usize = 16;
pub const GLM_PAGE_TOKENS: usize = 256;
pub const GLM_MAX_SLOTS: usize = 128;
pub const GLM_MAX_DECIDE_LABELS: usize = 16;
pub const GLM_MAX_LABEL_VARS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GlmDecideSpec {
    pub n_labels: u32,
    pub temperature: f32,
    pub cand_counts: [u32; GLM_MAX_DECIDE_LABELS],
    pub cand_ids: [u32; GLM_MAX_DECIDE_LABELS * GLM_MAX_LABEL_VARS],
}

impl Default for GlmDecideSpec {
    fn default() -> Self {
        Self {
            n_labels: 0,
            temperature: 1.0,
            cand_counts: [0; GLM_MAX_DECIDE_LABELS],
            cand_ids: [0; GLM_MAX_DECIDE_LABELS * GLM_MAX_LABEL_VARS],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmDecideResult {
    pub best_label: u32,
    pub top_vocab_token: u32,
    pub top_vocab_prob: f32,
    pub label_mass: f32,
    pub vocab_entropy: f32,
    pub label_entropy: f32,
    pub norm_probs: [f32; GLM_MAX_DECIDE_LABELS],
    pub raw_probs: [f32; GLM_MAX_DECIDE_LABELS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmSampleParam {
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub rng_u: f32,
    pub has_mask: u32,
    pub mask_slot: u32,
}

pub const GLM_MAX_LORAS: usize = 16;
pub const GLM_MAX_LORA_RANK: usize = 128;

pub const GLM_LORA_ATTN_Q: u32 = 0;
pub const GLM_LORA_ATTN_K: u32 = 1;
pub const GLM_LORA_ATTN_V: u32 = 2;
pub const GLM_LORA_ATTN_GATE: u32 = 3;
pub const GLM_LORA_ATTN_O: u32 = 4;
pub const GLM_LORA_FFN_GATE: u32 = 5;
pub const GLM_LORA_FFN_UP: u32 = 6;
pub const GLM_LORA_FFN_DOWN: u32 = 7;
pub const GLM_LORA_HEAD: u32 = 8;
pub const GLM_LORA_PROJ_COUNT: usize = 9;

pub const GLM_MAT_QKVG: u32 = 0;
pub const GLM_MAT_O: u32 = 1;
pub const GLM_MAT_GU: u32 = 2;
pub const GLM_MAT_DOWN: u32 = 3;
pub const GLM_MAT_HEAD: u32 = 4;

pub const GLM_VEC_ATTN_NORM: u32 = 0;
pub const GLM_VEC_POST_ATTN: u32 = 1;
pub const GLM_VEC_FFN_NORM: u32 = 2;
pub const GLM_VEC_POST_FFN: u32 = 3;
pub const GLM_VEC_Q_NORM: u32 = 4;
pub const GLM_VEC_K_NORM: u32 = 5;
pub const GLM_VEC_OUT_NORM: u32 = 6;
pub const GLM_VEC_CVEC: u32 = 7;

pub const GLM_FLAG_GRAPH: u32 = 1;
pub const GLM_FLAG_PDL: u32 = 2;
pub const GLM_FLAG_FP8_KV: u32 = 4;
pub const GLM_FLAG_PAGED_SWA: u32 = 8;
pub const GLM_FLAG_Q4_KV: u32 = 16;
pub const GLM_FLAG_FAST_PREFILL: u32 = 32;
pub const GLM_FLAG_NVFP4: u32 = 64;
pub const GLM_FLAG_MEGA_POOL: u32 = 128;
pub const GLM_FLAG_NVFP4_KV: u32 = 256;

pub const GLM_DFL_MAT_FC: u32 = 0;
pub const GLM_DFL_MAT_KV_ALL: u32 = 1;
pub const GLM_DFL_MAT_QKV: u32 = 2;
pub const GLM_DFL_MAT_O: u32 = 3;
pub const GLM_DFL_MAT_GU: u32 = 4;
pub const GLM_DFL_MAT_DOWN: u32 = 5;

pub const GLM_DFL_F32_ATTN_NORM: u32 = 0;
pub const GLM_DFL_F32_FFN_NORM: u32 = 1;
pub const GLM_DFL_F32_Q_NORM: u32 = 2;
pub const GLM_DFL_F32_K_NORM: u32 = 3;
pub const GLM_DFL_F32_ATTN_CONV_BASE: u32 = 4;
pub const GLM_DFL_F32_FFN_CONV_BASE: u32 = 5;
pub const GLM_DFL_F32_ENC_NORM: u32 = 6;
pub const GLM_DFL_F32_OUT_NORM: u32 = 7;

pub const GLM_DFL_BF16_SEL_PREV: u32 = 0;
pub const GLM_DFL_BF16_SEL_NEXT: u32 = 1;
pub const GLM_DFL_BF16_SEL_HIDDEN: u32 = 2;
pub const GLM_DFL_BF16_ATTN_CONV_PROJ: u32 = 3;
pub const GLM_DFL_BF16_FFN_CONV_PROJ: u32 = 4;

pub const GLM_VIS_MAT_PATCH: u32 = 0;
pub const GLM_VIS_MAT_QKV: u32 = 1;
pub const GLM_VIS_MAT_OUT: u32 = 2;
pub const GLM_VIS_MAT_FFN_UP: u32 = 3;
pub const GLM_VIS_MAT_FFN_DN: u32 = 4;
pub const GLM_VIS_MAT_MM0: u32 = 5;
pub const GLM_VIS_MAT_MM1: u32 = 6;
pub const GLM_VIS_MAT_MM2: u32 = 7;
pub const GLM_VIS_MAT_PATCH_T0: u32 = 8;
pub const GLM_VIS_MAT_PATCH_T1: u32 = 9;

pub const GLM_VIS_F32_PRE_LN_W: u32 = 0;
pub const GLM_VIS_F32_PRE_LN_B: u32 = 1;
pub const GLM_VIS_F32_POST_LN_W: u32 = 2;
pub const GLM_VIS_F32_POST_LN_B: u32 = 3;
pub const GLM_VIS_F32_LN1_W: u32 = 4;
pub const GLM_VIS_F32_LN1_B: u32 = 5;
pub const GLM_VIS_F32_LN2_W: u32 = 6;
pub const GLM_VIS_F32_LN2_B: u32 = 7;
pub const GLM_VIS_F32_QKV_B: u32 = 8;
pub const GLM_VIS_F32_OUT_B: u32 = 9;
pub const GLM_VIS_F32_FFN_UP_B: u32 = 10;
pub const GLM_VIS_F32_FFN_DN_B: u32 = 11;
pub const GLM_VIS_F32_POS_TABLE: u32 = 12;

pub const GLM_VIS_FLAG_DYNAMIC: u32 = 1;

/// LM head work of a forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GlmHead {
    /// No LM head (prefill passes that are not the last).
    None = 0,
    /// Greedy token after every pass token.
    All = 1,
    /// Greedy token after the last pass token.
    Last = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmDesc {
    pub n_layers: u32,
    pub d: u32,
    pub ff: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub window: u32,
    pub kv_cap: u32,
    pub max_tok: u32,
    pub act16: u32,
    pub n_taps: u32,
    pub tap_layers: [u32; GLM_MAX_TAPS],
    pub split: [u32; 5],
    pub flags: u32,
    pub max_slots: u32,
    pub total_pages: u32,
    pub cuda_device: u32,
    pub nvfp4_mode: u32,
    pub eps: f32,
    pub post_eps: f32,
    pub rope_theta: f32,
    pub logit_scale: f32,
    pub softcap: f32,
    pub cvec_scale: f32,
    pub host_kv_cache_gb: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmDflDesc {
    pub n_layers: u32,
    pub d: u32,
    pub ff: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub conv_kernel: u32,
    pub conv_group: u32,
    pub rank: u32,
    pub top_k: u32,
    pub n_taps: u32,
    pub window: u32,
    pub ctx_cap: u32,
    pub act16: u32,
    pub mask_token: u32,
    pub softcap_post: u32,
    pub split: [u32; 6],
    pub eps: f32,
    pub rope_theta: f32,
    pub logit_scale: f32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmVisDesc {
    pub n_layers: u32,
    pub hidden: u32,
    pub ff: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub patch_in_pad: u32,
    pub merge_size: u32,
    pub proj_dim: u32,
    pub llm_dim: u32,
    pub max_patches: u32,
    pub flags: u32,
    pub ln_eps: f32,
    pub rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GlmVisRgbItem {
    pub rgb: *const u8,
    pub rgb_t1: *const u8,
    pub orig_h: u32,
    pub orig_w: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub pool_factor: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct GlmVisBatchInput<'a> {
    pub rgb: &'a [u8],
    pub rgb_t1: Option<&'a [u8]>,
    pub orig_h: u32,
    pub orig_w: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub pool_factor: u32,
}

extern "C" {
    fn loopy_glm_create(desc: *const GlmDesc, layer_is_swa: *const u8, out_handle: *mut u64) -> i32;
    fn loopy_glm_destroy(handle: u64);
    fn loopy_glm_set_embd(handle: u64, rows: *const u8, n_bytes: u64) -> i32;
    fn loopy_glm_set_matrix(
        handle: u64,
        layer: u32,
        slot: u32,
        tiles: *const u8,
        n_bytes: u64,
        n_rows: u32,
        n_cols: u32,
    ) -> i32;
    fn loopy_glm_set_vector(handle: u64, layer: u32, slot: u32, values: *const f32, n: u32) -> i32;
    fn loopy_glm_finalize(handle: u64) -> i32;
    fn loopy_glm_enable_tp2(handle0: u64, handle1: u64) -> i32;
    fn loopy_glm_seq_len(handle: u64, out: *mut u32) -> i32;
    fn loopy_glm_seq_len_slot(handle: u64, slot: u32, out: *mut u32) -> i32;
    fn loopy_glm_free_pages(handle: u64, out: *mut u32) -> i32;
    fn loopy_glm_total_pages(handle: u64, out: *mut u32) -> i32;
    fn loopy_glm_max_slots(handle: u64, out: *mut u32) -> i32;
    fn loopy_glm_truncate(handle: u64, len: u32) -> i32;
    fn loopy_glm_truncate_slot(handle: u64, slot: u32, len: u32) -> i32;
    fn loopy_glm_radix_match_and_load(
        handle: u64,
        dfl_handle: u64,
        slot: u32,
        tokens: *const u32,
        max_match_tokens: u32,
        out_matched: *mut u32,
    ) -> i32;
    fn loopy_glm_radix_insert(
        handle: u64,
        dfl_handle: u64,
        slot: u32,
        tokens: *const u32,
        n_valid_tokens: u32,
    ) -> i32;
    fn loopy_glm_host_kv_stats(
        handle: u64,
        out_used_pages: *mut u32,
        out_max_pages: *mut u32,
        out_evicted_pages: *mut u64,
        out_promoted_pages: *mut u64,
    ) -> i32;
    fn loopy_glm_set_logit_mask(
        handle: u64,
        mask_slot: u32,
        mask_words: *const u32,
        n_words: u32,
    ) -> i32;
    fn loopy_glm_set_skip_taps(handle: u64, skip: u32) -> i32;
    fn loopy_glm_forward(
        handle: u64,
        tokens: *const u32,
        n: u32,
        head_mode: u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    #[allow(dead_code)]
    fn loopy_glm_forward_slot(
        handle: u64,
        slot: u32,
        tokens: *const u32,
        embd_override: *const f32,
        embd_mask: *const u8,
        n: u32,
        head_mode: u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_forward_slot_sampled(
        handle: u64,
        slot: u32,
        tokens: *const u32,
        embd_override: *const f32,
        embd_mask: *const u8,
        n: u32,
        head_mode: u32,
        sample_last: *const GlmSampleParam,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    #[allow(dead_code)]
    fn loopy_glm_step_batch(
        handle: u64,
        n_active: u32,
        slots: *const u32,
        tokens: *const u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_step_batch_sampled(
        handle: u64,
        n_active: u32,
        slots: *const u32,
        tokens: *const u32,
        sample_params: *const GlmSampleParam,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_step_batch_spec(
        handle: u64,
        dfl_handle: u64,
        n_active: u32,
        slots: *const u32,
        cand_tokens: *const u32,
        cand_offsets: *const u32,
        cand_counts: *const u32,
        sample_params: *const GlmSampleParam,
        out_emitted: *mut u32,
        out_counts: *mut u32,
    ) -> i32;
    fn loopy_glm_step_batch_spec_masked(
        handle: u64,
        dfl_handle: u64,
        n_active: u32,
        slots: *const u32,
        cand_tokens: *const u32,
        cand_offsets: *const u32,
        cand_counts: *const u32,
        sample_params: *const GlmSampleParam,
        cand_mask_slots: *const i32,
        out_emitted: *mut u32,
        out_counts: *mut u32,
    ) -> i32;
    fn loopy_glm_step_batch_dspark(
        handle: u64,
        dfl_handle: u64,
        n_active: u32,
        slots: *const u32,
        cand_tokens: *const u32,
        cand_offsets: *const u32,
        cand_counts: *const u32,
        t_verify: u32,
        sample_params: *const GlmSampleParam,
        cand_mask_slots: *const i32,
        out_emitted: *mut u32,
        out_counts: *mut u32,
    ) -> i32;
    fn loopy_glm_lora_add(handle: u64, alpha_over_rank: f32, out_lora_id: *mut u32) -> i32;
    fn loopy_glm_lora_set_proj(
        handle: u64,
        lora_id: u32,
        layer: u32,
        proj_slot: u32,
        rank: u32,
        a_bf16: *const u16,
        in_cols: u32,
        b_bf16: *const u16,
        out_rows: u32,
    ) -> i32;
    fn loopy_glm_set_slot_lora(handle: u64, slot: u32, lora_id: u32, scale: f32) -> i32;
    fn loopy_glm_decide_batch(
        handle: u64,
        n_req: u32,
        slots: *const u32,
        tokens: *const u32,
        offsets: *const u32,
        counts: *const u32,
        embd_override: *const f32,
        embd_mask: *const u8,
        specs: *const GlmDecideSpec,
        out_results: *mut GlmDecideResult,
    ) -> i32;
    fn loopy_glm_forward_tree(
        handle: u64,
        tokens: *const u32,
        parent: *const u8,
        n: u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_forward_tree_slot(
        handle: u64,
        slot: u32,
        tokens: *const u32,
        parent: *const u8,
        n: u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_forward_tree_slot_sampled(
        handle: u64,
        slot: u32,
        tokens: *const u32,
        parent: *const u8,
        n: u32,
        sample_param: *const GlmSampleParam,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_tree_commit(handle: u64, keep: *const u32, n_keep: u32) -> i32;
    fn loopy_glm_tree_commit_slot(handle: u64, slot: u32, keep: *const u32, n_keep: u32) -> i32;
    fn loopy_glm_tree_commit_inject_draft_slot(
        handle: u64,
        dfl_handle: u64,
        slot: u32,
        keep: *const u32,
        n_keep: u32,
        next_anchor: u32,
        next_n_block: u32,
        p_min: f32,
        out_tok: *mut u32,
        out_conf: *mut f32,
        n_out: *mut u32,
    ) -> i32;
    fn loopy_glm_read(handle: u64, what: u32, tok: u32, out: *mut f32, n: u32) -> i32;
    fn loopy_glm_device_bytes(handle: u64, out: *mut u64) -> i32;
    fn loopy_glm_borrow_scratch(handle: u64, out_ptr: *mut *mut u8, out_bytes: *mut u64) -> i32;

    fn loopy_glm_dfl_create(target: u64, desc: *const GlmDflDesc, out_handle: *mut u64) -> i32;
    fn loopy_glm_dfl_destroy(handle: u64);
    fn loopy_glm_dfl_set_matrix(
        handle: u64,
        layer: u32,
        slot: u32,
        tiles: *const u8,
        n_bytes: u64,
        n_rows: u32,
        n_cols: u32,
    ) -> i32;
    fn loopy_glm_dfl_set_f32(handle: u64, layer: u32, slot: u32, values: *const f32, n: u64) -> i32;
    fn loopy_glm_dfl_set_bf16(handle: u64, layer: u32, slot: u32, values: *const u16, n: u64) -> i32;
    fn loopy_glm_dfl_finalize(handle: u64) -> i32;
    fn loopy_glm_dfl_set_shortlist(handle: u64, token_ids: *const u32, n_tokens: u32) -> i32;
    fn loopy_glm_dfl_ctx_len(handle: u64, out: *mut u32) -> i32;
    fn loopy_glm_dfl_ctx_len_slot(handle: u64, slot: u32, out: *mut u32) -> i32;
    fn loopy_glm_dfl_max_slots(handle: u64, out: *mut u32) -> i32;
    fn loopy_glm_dfl_truncate(handle: u64, len: u32) -> i32;
    fn loopy_glm_dfl_truncate_slot(handle: u64, slot: u32, len: u32) -> i32;
    fn loopy_glm_dfl_advance_slot(handle: u64, slot: u32, n: u32) -> i32;
    fn loopy_glm_dfl_inject(handle: u64, n: u32) -> i32;
    fn loopy_glm_dfl_inject_slot(handle: u64, slot: u32, tok_off: u32, n: u32) -> i32;
    fn loopy_glm_dfl_lattice(handle: u64, cand: *mut u32, scores: *mut f32, n_slots: u32) -> i32;
    fn loopy_glm_dfl_draft(
        handle: u64,
        anchor: u32,
        n_block: u32,
        p_min: f32,
        out_tok: *mut u32,
        out_conf: *mut f32,
        n_out: *mut u32,
    ) -> i32;
    fn loopy_glm_dfl_draft_slot(
        handle: u64,
        slot: u32,
        anchor: u32,
        n_block: u32,
        p_min: f32,
        out_tok: *mut u32,
        out_conf: *mut f32,
        n_out: *mut u32,
    ) -> i32;
    fn loopy_glm_dfl_draft_chained_slot(
        handle: u64,
        slot: u32,
        ctx_offset: u32,
        anchor: u32,
        n_block: u32,
        p_min: f32,
        out_tok: *mut u32,
        out_conf: *mut f32,
        n_out: *mut u32,
    ) -> i32;
    fn loopy_glm_dfl_draft_batch(
        handle: u64,
        n_active: u32,
        slots: *const u32,
        anchors: *const u32,
        k_draft: u32,
        out_drafts: *mut u32,
    ) -> i32;
    fn loopy_glm_dfl_draft_batch_dspark(
        handle: u64,
        n_active: u32,
        slots: *const u32,
        anchors: *const u32,
        k_draft: u32,
        out_draft_ids: *mut u32,
        out_surv_probs: *mut f32,
    ) -> i32;
    fn loopy_glm_dfl_read(handle: u64, what: u32, tok: u32, out: *mut f32, n: u32) -> i32;
    fn loopy_glm_dfl_device_bytes(handle: u64, out: *mut u64) -> i32;

    fn loopy_glm_vis_create(
        desc: *const GlmVisDesc,
        layer_is_full: *const u8,
        out_handle: *mut u64,
    ) -> i32;
    fn loopy_glm_vis_destroy(handle: u64);
    fn loopy_glm_vis_set_bf16_mat(
        handle: u64,
        layer: u32,
        slot: u32,
        row_major_bf16: *const u16,
        rows: u32,
        cols: u32,
    ) -> i32;
    fn loopy_glm_vis_set_f32_vec(
        handle: u64,
        layer: u32,
        slot: u32,
        values: *const f32,
        n: u32,
    ) -> i32;
    fn loopy_glm_vis_finalize(handle: u64) -> i32;
    fn loopy_glm_vis_encode(
        handle: u64,
        n_patches: u32,
        grid_h: u32,
        grid_w: u32,
        n_windows: u32,
        win_offsets: *const u32,
        inv_perm: *const u32,
        patches_bf16: *const u16,
        pos_emb_f32: *const f32,
        rope_cos: *const f32,
        rope_sin: *const f32,
        out_embeds_f32: *mut f32,
    ) -> i32;
    fn loopy_glm_vis_encode_rgb_batch(
        handle: u64,
        n_images: u32,
        items: *const GlmVisRgbItem,
        out_embeds_f32: *mut f32,
    ) -> i32;
    fn loopy_glm_vis_device_bytes(handle: u64, out: *mut u64) -> i32;
    fn loopy_glm_vis_set_scratch(handle: u64, ptr: *mut u8, n_bytes: u64) -> i32;
}

fn check(what: &str, err: i32) -> Result<()> {
    check_cuda(err).map_err(|e| match e {
        CudaError::Runtime { code, message } => CudaError::Runtime { code, message: format!("{what}: {message}") },
        other => other,
    })
}

/// Device context of the target model: weights, KV caches, activation buffers and pass graphs.
#[derive(Debug)]
pub struct GlmContext {
    handle: u64,
    desc: GlmDesc,
}

// The context is only used from one thread at a time; the handle itself may move.
unsafe impl Send for GlmContext {}

impl GlmContext {
    pub fn new(desc: &GlmDesc, layer_is_swa: &[bool]) -> Result<Self> {
        if layer_is_swa.len() != desc.n_layers as usize {
            return Err(CudaError::InvalidArgument("one sliding-window flag per layer is required".into()));
        }
        let flags: Vec<u8> = layer_is_swa.iter().map(|&b| b as u8).collect();
        let mut handle = 0u64;
        check("glimmer context", unsafe { loopy_glm_create(desc, flags.as_ptr(), &mut handle) })?;
        Ok(Self { handle, desc: *desc })
    }

    pub fn desc(&self) -> &GlmDesc {
        &self.desc
    }

    pub fn raw(&self) -> u64 {
        self.handle
    }

    pub fn set_embd(&mut self, rows: &[u8]) -> Result<()> {
        check("glimmer embedding", unsafe { loopy_glm_set_embd(self.handle, rows.as_ptr(), rows.len() as u64) })
    }

    pub fn set_matrix(&mut self, layer: u32, slot: u32, tiles: &[u8], n_rows: u32, n_cols: u32) -> Result<()> {
        check("glimmer matrix", unsafe {
            loopy_glm_set_matrix(self.handle, layer, slot, tiles.as_ptr(), tiles.len() as u64, n_rows, n_cols)
        })
    }

    pub fn set_vector(&mut self, layer: u32, slot: u32, values: &[f32]) -> Result<()> {
        check("glimmer vector", unsafe {
            loopy_glm_set_vector(self.handle, layer, slot, values.as_ptr(), values.len() as u32)
        })
    }

    pub fn finalize(&mut self) -> Result<()> {
        check("glimmer finalize", unsafe { loopy_glm_finalize(self.handle) })
    }

    pub fn enable_tp2(&mut self, peer: &GlmContext) -> Result<()> {
        check("glimmer enable_tp2", unsafe {
            loopy_glm_enable_tp2(self.handle, peer.handle)
        })
    }

    pub fn seq_len(&self) -> Result<u32> {
        let mut out = 0u32;
        check("glimmer seq_len", unsafe { loopy_glm_seq_len(self.handle, &mut out) })?;
        Ok(out)
    }

    pub fn seq_len_slot(&self, slot: u32) -> Result<u32> {
        let mut out = 0u32;
        check("glimmer seq_len_slot", unsafe { loopy_glm_seq_len_slot(self.handle, slot, &mut out) })?;
        Ok(out)
    }

    pub fn free_pages(&self) -> Result<u32> {
        let mut out = 0u32;
        check("glimmer free_pages", unsafe { loopy_glm_free_pages(self.handle, &mut out) })?;
        Ok(out)
    }

    pub fn total_pages(&self) -> Result<u32> {
        let mut out = 0u32;
        check("glimmer total_pages", unsafe { loopy_glm_total_pages(self.handle, &mut out) })?;
        Ok(out)
    }

    pub fn max_slots(&self) -> Result<u32> {
        let mut out = 0u32;
        check("glimmer max_slots", unsafe { loopy_glm_max_slots(self.handle, &mut out) })?;
        Ok(out)
    }

    /// Drops every position at or past `len`.
    pub fn truncate(&mut self, len: u32) -> Result<()> {
        check("glimmer truncate", unsafe { loopy_glm_truncate(self.handle, len) })
    }

    pub fn truncate_slot(&mut self, slot: u32, len: u32) -> Result<()> {
        check("glimmer truncate_slot", unsafe { loopy_glm_truncate_slot(self.handle, slot, len) })
    }

    /// Matches 256-token block-hashed prefix blocks in the Paged Radix Prefix Cache, binds shared
    /// Copy-on-Write global KV pages + restores the SWA ring tail on `slot`, and returns matched tokens.
    pub fn radix_match_and_load(
        &mut self,
        dfl: Option<&mut GlmDrafter>,
        slot: u32,
        tokens: &[u32],
        max_match_tokens: u32,
    ) -> Result<u32> {
        let cap = (tokens.len() as u32).min(max_match_tokens);
        if cap < 16 {
            return Ok(0);
        }
        let dfl_h = dfl.map_or(0u64, |d| d.handle);
        let mut matched = 0u32;
        check("glimmer radix_match_and_load", unsafe {
            loopy_glm_radix_match_and_load(
                self.handle,
                dfl_h,
                slot,
                tokens.as_ptr(),
                cap,
                &mut matched,
            )
        })?;
        Ok(matched)
    }

    /// Inserts completed 256-token prefix blocks `[0 .. n_valid_tokens)` of `slot` into the Radix Cache.
    pub fn radix_insert(
        &mut self,
        dfl: Option<&GlmDrafter>,
        slot: u32,
        tokens: &[u32],
        n_valid_tokens: u32,
    ) -> Result<()> {
        let valid = (tokens.len() as u32).min(n_valid_tokens);
        if valid < 16 {
            return Ok(());
        }
        let dfl_h = dfl.map_or(0u64, |d| d.handle);
        check("glimmer radix_insert", unsafe {
            loopy_glm_radix_insert(self.handle, dfl_h, slot, tokens.as_ptr(), valid)
        })
    }

    /// Queries Tier-2 Pinned Host DRAM Radix KV Cache usage & DMA page migration counters:
    /// `(used_pages, max_pages, evicted_pages_total, promoted_pages_total)`.
    pub fn host_kv_stats(&self) -> Result<(u32, u32, u64, u64)> {
        let mut used = 0u32;
        let mut max_p = 0u32;
        let mut evicted = 0u64;
        let mut promoted = 0u64;
        check("glimmer host_kv_stats", unsafe {
            loopy_glm_host_kv_stats(
                self.handle,
                &mut used,
                &mut max_p,
                &mut evicted,
                &mut promoted,
            )
        })?;
        Ok((used, max_p, evicted, promoted))
    }

    /// Uploads a `[ceil(vocab / 32)]` GPU token bitmask (`1` = allowed, `0` = masked to `-INF`)
    /// into device mask row `mask_slot` (`0 <= mask_slot < GLM_MAX_TOK`).
    pub fn set_logit_mask(&mut self, mask_slot: u32, mask_words: &[u32]) -> Result<()> {
        if mask_slot as usize >= GLM_MAX_TOK || mask_words.is_empty() {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer set_logit_mask invalid slot={mask_slot} or empty words"
            )));
        }
        check("glimmer set_logit_mask", unsafe {
            loopy_glm_set_logit_mask(
                self.handle,
                mask_slot,
                mask_words.as_ptr(),
                mask_words.len() as u32,
            )
        })
    }

    /// Suppresses tap writes and async Stream-2 drafter injection on the next forward pass
    /// (auto-reset after the pass completes).
    pub fn set_skip_taps(&mut self, skip: bool) -> Result<()> {
        check("glimmer set_skip_taps", unsafe {
            loopy_glm_set_skip_taps(self.handle, u32::from(skip))
        })
    }

    /// Allocates a new hot-swappable LoRA adapter slot (`1..=GLM_MAX_LORAS`) with `alpha / rank`.
    pub fn lora_add(&mut self, alpha_over_rank: f32) -> Result<u32> {
        let mut id = 0u32;
        check("glimmer lora_add", unsafe {
            loopy_glm_lora_add(self.handle, alpha_over_rank, &mut id)
        })?;
        Ok(id)
    }

    /// Uploads BF16 LoRA projection matrices `A` (`[rank, in_cols]`) and `B` (`[out_rows, rank]`).
    #[allow(clippy::too_many_arguments)]
    pub fn lora_set_proj(
        &mut self,
        lora_id: u32,
        layer: u32,
        proj_slot: u32,
        rank: u32,
        a_bf16: &[u16],
        in_cols: u32,
        b_bf16: &[u16],
        out_rows: u32,
    ) -> Result<()> {
        let want_a = (rank as usize).saturating_mul(in_cols as usize);
        let want_b = (out_rows as usize).saturating_mul(rank as usize);
        if a_bf16.len() != want_a || b_bf16.len() != want_b {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer lora_set_proj size mismatch: A={} (want {want_a}), B={} (want {want_b})",
                a_bf16.len(),
                b_bf16.len()
            )));
        }
        check("glimmer lora_set_proj", unsafe {
            loopy_glm_lora_set_proj(
                self.handle,
                lora_id,
                layer,
                proj_slot,
                rank,
                a_bf16.as_ptr(),
                in_cols,
                b_bf16.as_ptr(),
                out_rows,
            )
        })
    }

    /// Binds hot-swappable LoRA adapter `lora_id` (`0` = base model) and `scale` to `slot` in O(1).
    pub fn set_slot_lora(&mut self, slot: u32, lora_id: u32, scale: f32) -> Result<()> {
        check("glimmer set_slot_lora", unsafe {
            loopy_glm_set_slot_lora(self.handle, slot, lora_id, scale)
        })
    }

    /// Runs `tokens` on `slot` with optional dense embedding overrides (`[tokens.len() * d]` + mask).
    pub fn forward_slot(
        &mut self,
        slot: u32,
        tokens: &[u32],
        embd_override: Option<(&[f32], &[u8])>,
        head: GlmHead,
        out_tok: &mut [u32],
        out_val: &mut [f32],
    ) -> Result<usize> {
        self.forward_slot_sampled(slot, tokens, embd_override, head, None, out_tok, out_val)
    }

    /// Like [`Self::forward_slot`], with optional GPU-resident stochastic sampling on [`GlmHead::Last`].
    pub fn forward_slot_sampled(
        &mut self,
        slot: u32,
        tokens: &[u32],
        embd_override: Option<(&[f32], &[u8])>,
        head: GlmHead,
        sample_last: Option<&GlmSampleParam>,
        out_tok: &mut [u32],
        out_val: &mut [f32],
    ) -> Result<usize> {
        let n_out = match head {
            GlmHead::None => 0,
            GlmHead::All => tokens.len(),
            GlmHead::Last => 1,
        };
        if tokens.is_empty()
            || tokens.len() > self.desc.max_tok as usize
            || out_tok.len() < n_out
            || out_val.len() < n_out
        {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer forward_slot of {} tokens (max {}) with {} output slots",
                tokens.len(),
                self.desc.max_tok,
                out_tok.len().min(out_val.len())
            )));
        }
        let (ovr_ptr, mask_ptr) = if let Some((ovr, mask)) = embd_override {
            let need = tokens.len() * self.desc.d as usize;
            if ovr.len() != need || mask.len() != tokens.len() {
                return Err(CudaError::InvalidArgument(format!(
                    "glimmer embd_override size mismatch: got ({}, {}), expected ({need}, {})",
                    ovr.len(),
                    mask.len(),
                    tokens.len()
                )));
            }
            (ovr.as_ptr(), mask.as_ptr())
        } else {
            (std::ptr::null(), std::ptr::null())
        };
        let sp_ptr = sample_last.map_or(std::ptr::null(), |p| p as *const GlmSampleParam);
        check("glimmer forward_slot", unsafe {
            loopy_glm_forward_slot_sampled(
                self.handle,
                slot,
                tokens.as_ptr(),
                ovr_ptr,
                mask_ptr,
                tokens.len() as u32,
                head as u32,
                sp_ptr,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })?;
        Ok(n_out)
    }

    /// Runs one single-token decode step across `slots.len()` active slots simultaneously.
    pub fn step_batch(
        &mut self,
        slots: &[u32],
        tokens: &[u32],
        out_tok: &mut [u32],
        out_val: &mut [f32],
    ) -> Result<()> {
        self.step_batch_sampled(slots, tokens, None, out_tok, out_val)
    }

    /// Runs one single-token decode step across `slots.len()` active slots with optional GPU sampling.
    pub fn step_batch_sampled(
        &mut self,
        slots: &[u32],
        tokens: &[u32],
        sample_params: Option<&[GlmSampleParam]>,
        out_tok: &mut [u32],
        out_val: &mut [f32],
    ) -> Result<()> {
        let n = slots.len();
        if n == 0
            || n != tokens.len()
            || out_tok.len() < n
            || out_val.len() < n
            || sample_params.is_some_and(|sp| sp.len() < n)
        {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer step_batch of {n} slots with {} tokens and {} output slots",
                tokens.len(),
                out_tok.len().min(out_val.len())
            )));
        }
        let sp_ptr = sample_params.map_or(std::ptr::null(), |sp| sp.as_ptr());
        check("glimmer step_batch", unsafe {
            loopy_glm_step_batch_sampled(
                self.handle,
                n as u32,
                slots.as_ptr(),
                tokens.as_ptr(),
                sp_ptr,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })
    }

    /// Multi-slot batched speculative verification across `slots.len()` concurrent slots in one pass.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_spec(
        &mut self,
        dfl: Option<&mut GlmDrafter>,
        slots: &[u32],
        cand_tokens: &[u32],
        cand_offsets: &[u32],
        cand_counts: &[u32],
        sample_params: Option<&[GlmSampleParam]>,
        out_emitted: &mut [u32],
        out_counts: &mut [u32],
    ) -> Result<()> {
        let n = slots.len();
        if n == 0
            || cand_offsets.len() < n
            || cand_counts.len() < n
            || out_counts.len() < n
            || cand_tokens.is_empty()
            || cand_tokens.len() > self.desc.max_tok as usize
            || out_emitted.len() < cand_tokens.len()
            || sample_params.is_some_and(|sp| sp.len() < n)
        {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer step_batch_spec invalid buffers (n_active={n}, total_cands={})",
                cand_tokens.len()
            )));
        }
        let dfl_h = dfl.map_or(0u64, |d| d.handle);
        let sp_ptr = sample_params.map_or(std::ptr::null(), |sp| sp.as_ptr());
        check("glimmer step_batch_spec", unsafe {
            loopy_glm_step_batch_spec(
                self.handle,
                dfl_h,
                n as u32,
                slots.as_ptr(),
                cand_tokens.as_ptr(),
                cand_offsets.as_ptr(),
                cand_counts.as_ptr(),
                sp_ptr,
                out_emitted.as_mut_ptr(),
                out_counts.as_mut_ptr(),
            )
        })
    }

    /// Multi-slot batched speculative verification with optional per-candidate GPU token bitmask rows.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_spec_masked(
        &mut self,
        dfl: Option<&mut GlmDrafter>,
        slots: &[u32],
        cand_tokens: &[u32],
        cand_offsets: &[u32],
        cand_counts: &[u32],
        sample_params: Option<&[GlmSampleParam]>,
        cand_mask_slots: Option<&[i32]>,
        out_emitted: &mut [u32],
        out_counts: &mut [u32],
    ) -> Result<()> {
        let n = slots.len();
        if n == 0
            || cand_offsets.len() < n
            || cand_counts.len() < n
            || out_counts.len() < n
            || cand_tokens.is_empty()
            || cand_tokens.len() > self.desc.max_tok as usize
            || out_emitted.len() < cand_tokens.len()
            || sample_params.is_some_and(|sp| sp.len() < n)
            || cand_mask_slots.is_some_and(|ms| ms.len() < cand_tokens.len())
        {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer step_batch_spec_masked invalid buffers (n_active={n}, total_cands={})",
                cand_tokens.len()
            )));
        }
        let dfl_h = dfl.map_or(0u64, |d| d.handle);
        let sp_ptr = sample_params.map_or(std::ptr::null(), |sp| sp.as_ptr());
        let ms_ptr = cand_mask_slots.map_or(std::ptr::null(), |ms| ms.as_ptr());
        check("glimmer step_batch_spec_masked", unsafe {
            loopy_glm_step_batch_spec_masked(
                self.handle,
                dfl_h,
                n as u32,
                slots.as_ptr(),
                cand_tokens.as_ptr(),
                cand_offsets.as_ptr(),
                cand_counts.as_ptr(),
                sp_ptr,
                ms_ptr,
                out_emitted.as_mut_ptr(),
                out_counts.as_mut_ptr(),
            )
        })
    }

    /// DSpark Confidence-Gated Static-Graphed Ragged Target Verification (`t_verify` in `{64, 128, 256}`)
    /// + prefix match + Static-Graphed Ragged DFlash-2 Context KV Scatter (`0.23 ms`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_dspark(
        &mut self,
        dfl: Option<&mut GlmDrafter>,
        slots: &[u32],
        cand_tokens: &[u32],
        cand_offsets: &[u32],
        cand_counts: &[u32],
        t_verify: u32,
        sample_params: Option<&[GlmSampleParam]>,
        cand_mask_slots: Option<&[i32]>,
        out_emitted: &mut [u32],
        out_counts: &mut [u32],
    ) -> Result<()> {
        let n = slots.len();
        if n == 0
            || cand_offsets.len() < n
            || cand_counts.len() < n
            || out_counts.len() < n
            || cand_tokens.is_empty()
            || cand_tokens.len() > t_verify as usize
            || t_verify as usize > self.desc.max_tok as usize
            || out_emitted.len() < cand_tokens.len()
            || sample_params.is_some_and(|sp| sp.len() < n)
            || cand_mask_slots.is_some_and(|ms| ms.len() < cand_tokens.len())
        {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer step_batch_dspark invalid buffers (n_active={n}, total_cands={}, t_verify={t_verify})",
                cand_tokens.len()
            )));
        }
        let dfl_h = dfl.map_or(0u64, |d| d.handle);
        let sp_ptr = sample_params.map_or(std::ptr::null(), |sp| sp.as_ptr());
        let ms_ptr = cand_mask_slots.map_or(std::ptr::null(), |ms| ms.as_ptr());
        check("glimmer step_batch_dspark", unsafe {
            loopy_glm_step_batch_dspark(
                self.handle,
                dfl_h,
                n as u32,
                slots.as_ptr(),
                cand_tokens.as_ptr(),
                cand_offsets.as_ptr(),
                cand_counts.as_ptr(),
                t_verify,
                sp_ptr,
                ms_ptr,
                out_emitted.as_mut_ptr(),
                out_counts.as_mut_ptr(),
            )
        })
    }

    /// Runs `slots.len()` ragged suffix passes in a single 52-layer forward pass, executes a sparse
    /// `slots.len()`-row LM Head GEMM, and computes exact 202K-vocab Softmax, Shannon entropy,
    /// and calibrated codebook probabilities in GPU L2 cache.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_batch(
        &mut self,
        slots: &[u32],
        tokens: &[u32],
        offsets: &[u32],
        counts: &[u32],
        embd_override: Option<(&[f32], &[u8])>,
        specs: &[GlmDecideSpec],
        out_results: &mut [GlmDecideResult],
    ) -> Result<()> {
        let n = slots.len();
        if n == 0
            || n > GLM_MAX_SLOTS
            || offsets.len() < n
            || counts.len() < n
            || specs.len() < n
            || out_results.len() < n
            || tokens.is_empty()
            || tokens.len() > self.desc.max_tok as usize
        {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer decide_batch invalid buffers (n_req={n}, total_tok={})",
                tokens.len()
            )));
        }
        let (ovr_ptr, mask_ptr) = if let Some((ovr, mask)) = embd_override {
            let need = tokens.len() * self.desc.d as usize;
            if ovr.len() != need || mask.len() != tokens.len() {
                return Err(CudaError::InvalidArgument(format!(
                    "glimmer decide_batch embd_override mismatch: got ({}, {}), expected ({need}, {})",
                    ovr.len(),
                    mask.len(),
                    tokens.len()
                )));
            }
            (ovr.as_ptr(), mask.as_ptr())
        } else {
            (std::ptr::null(), std::ptr::null())
        };
        check("glimmer decide_batch", unsafe {
            loopy_glm_decide_batch(
                self.handle,
                n as u32,
                slots.as_ptr(),
                tokens.as_ptr(),
                offsets.as_ptr(),
                counts.as_ptr(),
                ovr_ptr,
                mask_ptr,
                specs.as_ptr(),
                out_results.as_mut_ptr(),
            )
        })
    }

    /// Runs `tokens` at the next positions. Returns the greedy next token and its logit per
    /// head row: one per token for [`GlmHead::All`], one for [`GlmHead::Last`], none otherwise.
    pub fn forward(&mut self, tokens: &[u32], head: GlmHead, out_tok: &mut [u32], out_val: &mut [f32]) -> Result<usize> {
        let n_out = match head {
            GlmHead::None => 0,
            GlmHead::All => tokens.len(),
            GlmHead::Last => 1,
        };
        if tokens.is_empty() || tokens.len() > self.desc.max_tok as usize || out_tok.len() < n_out || out_val.len() < n_out {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer forward of {} tokens (max {}) with {} output slots",
                tokens.len(),
                self.desc.max_tok,
                out_tok.len().min(out_val.len())
            )));
        }
        check("glimmer forward", unsafe {
            loopy_glm_forward(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as u32,
                head as u32,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })?;
        Ok(n_out)
    }

    /// Runs a draft tree at the next positions without committing it: `tokens[0]` is the root
    /// and `parent[i] < i` the parent of token `i`. Every token attends to the committed
    /// positions and its own ancestors. Fills the greedy next token and logit of every token.
    pub fn forward_tree(&mut self, tokens: &[u32], parent: &[u8], out_tok: &mut [u32], out_val: &mut [f32]) -> Result<()> {
        let n = tokens.len();
        if n == 0 || n > GLM_MAX_TREE || parent.len() != n || out_tok.len() < n || out_val.len() < n {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer tree pass of {n} tokens (max {GLM_MAX_TREE}) with {} parents and {} output slots",
                parent.len(),
                out_tok.len().min(out_val.len())
            )));
        }
        check("glimmer tree pass", unsafe {
            loopy_glm_forward_tree(
                self.handle,
                tokens.as_ptr(),
                parent.as_ptr(),
                n as u32,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })
    }

    /// Runs a draft tree on slot `0` with optional in-kernel GPU sampling (zero D2H logit transfers
    /// when `sample_param` is `Some` and `!has_penalties()`).
    pub fn forward_tree_sampled(
        &mut self,
        tokens: &[u32],
        parent: &[u8],
        sample_param: Option<GlmSampleParam>,
        out_tok: &mut [u32],
        out_val: &mut [f32],
    ) -> Result<()> {
        let n = tokens.len();
        if n == 0 || n > GLM_MAX_TREE || parent.len() != n || out_tok.len() < n || out_val.len() < n {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer tree pass of {n} tokens (max {GLM_MAX_TREE}) with {} parents and {} output slots",
                parent.len(),
                out_tok.len().min(out_val.len())
            )));
        }
        let sp_ptr = sample_param.as_ref().map_or(std::ptr::null(), |p| p as *const GlmSampleParam);
        check("glimmer tree pass sampled", unsafe {
            loopy_glm_forward_tree_slot_sampled(
                self.handle,
                0,
                tokens.as_ptr(),
                parent.as_ptr(),
                n as u32,
                sp_ptr,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })
    }

    /// Runs a draft tree on `slot` at the next positions without committing it.
    pub fn forward_tree_slot(
        &mut self,
        slot: u32,
        tokens: &[u32],
        parent: &[u8],
        out_tok: &mut [u32],
        out_val: &mut [f32],
    ) -> Result<()> {
        let n = tokens.len();
        if n == 0 || n > GLM_MAX_TREE || parent.len() != n || out_tok.len() < n || out_val.len() < n {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer tree pass on slot {slot} of {n} tokens (max {GLM_MAX_TREE}) with {} parents and {} output slots",
                parent.len(),
                out_tok.len().min(out_val.len())
            )));
        }
        check("glimmer tree pass slot", unsafe {
            loopy_glm_forward_tree_slot(
                self.handle,
                slot,
                tokens.as_ptr(),
                parent.as_ptr(),
                n as u32,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })
    }

    /// Commits a root path of the last tree pass (`keep[0] == 0`, each entry a child of the one
    /// before): its tokens become the next positions and their tap rows the first rows.
    pub fn tree_commit(&mut self, keep: &[u32]) -> Result<()> {
        check("glimmer tree commit", unsafe { loopy_glm_tree_commit(self.handle, keep.as_ptr(), keep.len() as u32) })
    }

    /// Commits a root path of the last tree pass on `slot`.
    pub fn tree_commit_slot(&mut self, slot: u32, keep: &[u32]) -> Result<()> {
        check("glimmer tree commit slot", unsafe {
            loopy_glm_tree_commit_slot(self.handle, slot, keep.as_ptr(), keep.len() as u32)
        })
    }

    /// Fused single-sync speculative transition: commits `keep` on `slot`, injects the accepted tap
    /// rows into `dfl`, and immediately runs the next DFlash-2 draft block (`next_n_block` tokens
    /// rooted at `next_anchor`) on the same stream with PDL overlap.
    #[allow(clippy::too_many_arguments)]
    pub fn tree_commit_inject_draft_slot(
        &mut self,
        dfl: &mut GlmDrafter,
        slot: u32,
        keep: &[u32],
        next_anchor: u32,
        next_n_block: u32,
        p_min: f32,
        out_tok: &mut [u32],
        out_conf: &mut [f32],
    ) -> Result<usize> {
        let want = next_n_block.saturating_sub(1) as usize;
        if keep.is_empty() || next_n_block < 2 || out_tok.len() < want || out_conf.len() < want {
            return Err(CudaError::InvalidArgument(format!(
                "tree_commit_inject_draft_slot invalid args: keep={}, next_n_block={next_n_block}, out={}",
                keep.len(),
                out_tok.len()
            )));
        }
        let mut n_out = 0u32;
        check("glimmer tree_commit_inject_draft_slot", unsafe {
            loopy_glm_tree_commit_inject_draft_slot(
                self.handle,
                dfl.handle,
                slot,
                keep.as_ptr(),
                keep.len() as u32,
                next_anchor,
                next_n_block,
                p_min,
                out_tok.as_mut_ptr(),
                out_conf.as_mut_ptr(),
                &mut n_out,
            )
        })?;
        Ok(n_out as usize)
    }

    fn read(&self, what: u32, tok: u32, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; n];
        check("glimmer read", unsafe { loopy_glm_read(self.handle, what, tok, out.as_mut_ptr(), n as u32) })?;
        Ok(out)
    }

    /// Logits of pass token `tok` of the last pass, after logit scale and soft cap. Needs a
    /// head column split of 1.
    pub fn logits_into(&self, tok: u32, out: &mut Vec<f32>) -> Result<()> {
        let n = self.desc.vocab as usize;
        out.resize(n, 0.0);
        check("glimmer read", unsafe {
            loopy_glm_read(self.handle, 0, tok, out.as_mut_ptr(), n as u32)
        })?;
        let (scale, cap) = (self.desc.logit_scale, self.desc.softcap);
        for v in out.iter_mut() {
            let l = *v * scale;
            *v = if cap > 0.0 { cap * (l / cap).tanh() } else { l };
        }
        Ok(())
    }

    pub fn logits(&self, tok: u32) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.logits_into(tok, &mut out)?;
        Ok(out)
    }

    /// Final normalized hidden state of pass token `tok` of the last pass.
    pub fn hidden(&self, tok: u32) -> Result<Vec<f32>> {
        self.read(1, tok, self.desc.d as usize)
    }

    /// Tap row (`n_taps * d` values) of pass token `tok` of the last pass.
    pub fn taps(&self, tok: u32) -> Result<Vec<f32>> {
        self.read(2, tok, (self.desc.n_taps * self.desc.d) as usize)
    }

    pub fn device_bytes(&self) -> Result<u64> {
        let mut out = 0u64;
        check("glimmer device_bytes", unsafe { loopy_glm_device_bytes(self.handle, &mut out) })?;
        Ok(out)
    }

    /// Synchronizes the target stream and returns `(device_ptr, bytes)` of the target's transient
    /// intra-pass scratch slab so `--vision-dynamic` can stream ViT ping-pong layers at 0 extra VRAM.
    pub fn borrow_scratch(&self) -> Result<(*mut u8, u64)> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut bytes: u64 = 0;
        check("glimmer borrow_scratch", unsafe {
            loopy_glm_borrow_scratch(self.handle, &mut ptr, &mut bytes)
        })?;
        Ok((ptr, bytes))
    }
}

impl Drop for GlmContext {
    fn drop(&mut self) {
        unsafe { loopy_glm_destroy(self.handle) };
    }
}

/// Device context of a DFlash-2 drafter. It uses the target's embeddings, LM head, tap buffer
/// and stream, so it must be dropped before the [`GlmContext`] it was created from.
#[derive(Debug)]
pub struct GlmDrafter {
    handle: u64,
    desc: GlmDflDesc,
}

unsafe impl Send for GlmDrafter {}

impl GlmDrafter {
    pub fn new(target: &GlmContext, desc: &GlmDflDesc) -> Result<Self> {
        let mut handle = 0u64;
        check("glimmer drafter", unsafe { loopy_glm_dfl_create(target.handle, desc, &mut handle) })?;
        Ok(Self { handle, desc: *desc })
    }

    pub fn desc(&self) -> &GlmDflDesc {
        &self.desc
    }

    pub fn raw(&self) -> u64 {
        self.handle
    }

    pub fn set_matrix(&mut self, layer: u32, slot: u32, tiles: &[u8], n_rows: u32, n_cols: u32) -> Result<()> {
        check("drafter matrix", unsafe {
            loopy_glm_dfl_set_matrix(self.handle, layer, slot, tiles.as_ptr(), tiles.len() as u64, n_rows, n_cols)
        })
    }

    pub fn set_f32(&mut self, layer: u32, slot: u32, values: &[f32]) -> Result<()> {
        check("drafter f32 tensor", unsafe {
            loopy_glm_dfl_set_f32(self.handle, layer, slot, values.as_ptr(), values.len() as u64)
        })
    }

    pub fn set_bf16(&mut self, layer: u32, slot: u32, values: &[u16]) -> Result<()> {
        check("drafter bf16 tensor", unsafe {
            loopy_glm_dfl_set_bf16(self.handle, layer, slot, values.as_ptr(), values.len() as u64)
        })
    }

    pub fn finalize(&mut self) -> Result<()> {
        check("drafter finalize", unsafe { loopy_glm_dfl_finalize(self.handle) })
    }

    /// Builds a lossless GPU-repacked subset Drafter LM Head from `token_ids` (`len % 16 == 0`,
    /// strictly ascending) when free GPU VRAM permits.
    pub fn set_shortlist(&mut self, token_ids: &[u32]) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        check("drafter set_shortlist", unsafe {
            loopy_glm_dfl_set_shortlist(self.handle, token_ids.as_ptr(), token_ids.len() as u32)
        })
    }

    pub fn ctx_len(&self) -> Result<u32> {
        let mut out = 0u32;
        check("drafter ctx_len", unsafe { loopy_glm_dfl_ctx_len(self.handle, &mut out) })?;
        Ok(out)
    }

    pub fn ctx_len_slot(&self, slot: u32) -> Result<u32> {
        let mut out = 0u32;
        check("drafter ctx_len_slot", unsafe {
            loopy_glm_dfl_ctx_len_slot(self.handle, slot, &mut out)
        })?;
        Ok(out)
    }

    pub fn max_slots(&self) -> Result<u32> {
        let mut out = 0u32;
        check("drafter max_slots", unsafe { loopy_glm_dfl_max_slots(self.handle, &mut out) })?;
        Ok(out)
    }

    pub fn truncate(&mut self, len: u32) -> Result<()> {
        check("drafter truncate", unsafe { loopy_glm_dfl_truncate(self.handle, len) })
    }

    pub fn truncate_slot(&mut self, slot: u32, len: u32) -> Result<()> {
        check("drafter truncate_slot", unsafe {
            loopy_glm_dfl_truncate_slot(self.handle, slot, len)
        })
    }

    /// Advances `slot`'s drafter position counter by `n` without running `FC + KV_ALL` injection
    /// (used for interior prefill chunks that will be completely overwritten outside the SWA ring).
    pub fn advance_slot(&mut self, slot: u32, n: u32) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        check("drafter advance_slot", unsafe {
            loopy_glm_dfl_advance_slot(self.handle, slot, n)
        })
    }

    /// Adds the context of the first `n` tokens of the target's last pass.
    pub fn inject(&mut self, n: u32) -> Result<()> {
        check("drafter inject", unsafe { loopy_glm_dfl_inject(self.handle, n) })
    }

    /// Adds `n` tap rows starting at `tok_off` of the target's last pass into drafter slot `slot`.
    pub fn inject_slot(&mut self, slot: u32, tok_off: u32, n: u32) -> Result<()> {
        check("drafter inject_slot", unsafe {
            loopy_glm_dfl_inject_slot(self.handle, slot, tok_off, n)
        })
    }

    /// Drafts `k_draft` tokens simultaneously across `slots.len()` active slots in one batched GPU pass.
    pub fn draft_batch(
        &mut self,
        slots: &[u32],
        anchors: &[u32],
        k_draft: u32,
        out_drafts: &mut [u32],
    ) -> Result<()> {
        let n = slots.len();
        let need = n * k_draft as usize;
        if n == 0 || anchors.len() != n || k_draft == 0 || out_drafts.len() < need {
            return Err(CudaError::InvalidArgument(format!(
                "drafter draft_batch mismatch: n={n}, k={k_draft}, out={}",
                out_drafts.len()
            )));
        }
        check("drafter draft_batch", unsafe {
            loopy_glm_dfl_draft_batch(
                self.handle,
                n as u32,
                slots.as_ptr(),
                anchors.as_ptr(),
                k_draft,
                out_drafts.as_mut_ptr(),
            )
        })
    }

    /// Batched DFlash-2 draft + GPU Top-16 conditional softmax selector walk across `slots.len()` slots,
    /// writing `n * (k_draft + 1)` token IDs (`[anchor, d_0, ..., d_{K-1}]`) and cumulative survival probabilities.
    pub fn draft_batch_dspark(
        &mut self,
        slots: &[u32],
        anchors: &[u32],
        k_draft: u32,
        out_draft_ids: &mut [u32],
        out_surv_probs: &mut [f32],
    ) -> Result<()> {
        let n = slots.len();
        let k_blk = k_draft as usize + 1;
        let need = n * k_blk;
        if n == 0
            || anchors.len() != n
            || k_draft == 0
            || out_draft_ids.len() < need
            || out_surv_probs.len() < need
        {
            return Err(CudaError::InvalidArgument(format!(
                "drafter draft_batch_dspark mismatch: n={n}, k={k_draft}, ids={}, surv={}",
                out_draft_ids.len(),
                out_surv_probs.len()
            )));
        }
        check("drafter draft_batch_dspark", unsafe {
            loopy_glm_dfl_draft_batch_dspark(
                self.handle,
                n as u32,
                slots.as_ptr(),
                anchors.as_ptr(),
                k_draft,
                out_draft_ids.as_mut_ptr(),
                out_surv_probs.as_mut_ptr(),
            )
        })
    }

    /// Drafts up to `n_block - 1` tokens after `anchor`. Returns how many were written.
    pub fn draft(&mut self, anchor: u32, n_block: u32, p_min: f32, out_tok: &mut [u32], out_conf: &mut [f32]) -> Result<usize> {
        let want = n_block.saturating_sub(1) as usize;
        if n_block < 2 || out_tok.len() < want || out_conf.len() < want {
            return Err(CudaError::InvalidArgument(format!("drafter block of {n_block} with {} output slots", out_tok.len())));
        }
        let mut n_out = 0u32;
        check("drafter draft", unsafe {
            loopy_glm_dfl_draft(self.handle, anchor, n_block, p_min, out_tok.as_mut_ptr(), out_conf.as_mut_ptr(), &mut n_out)
        })?;
        Ok(n_out as usize)
    }

    /// Drafts up to `n_block - 1` tokens after `anchor` on `slot` (populating the selector lattice for tree build).
    pub fn draft_slot(
        &mut self,
        slot: u32,
        anchor: u32,
        n_block: u32,
        p_min: f32,
        out_tok: &mut [u32],
        out_conf: &mut [f32],
    ) -> Result<usize> {
        let want = n_block.saturating_sub(1) as usize;
        if n_block < 2 || out_tok.len() < want || out_conf.len() < want {
            return Err(CudaError::InvalidArgument(format!(
                "drafter slot {slot} block of {n_block} with {} output slots",
                out_tok.len()
            )));
        }
        let mut n_out = 0u32;
        check("drafter draft_slot", unsafe {
            loopy_glm_dfl_draft_slot(
                self.handle,
                slot,
                anchor,
                n_block,
                p_min,
                out_tok.as_mut_ptr(),
                out_conf.as_mut_ptr(),
                &mut n_out,
            )
        })?;
        Ok(n_out as usize)
    }

    /// Drafts a chained 2nd DFlash-2 block at temporary position `slot_ctx[slot] + ctx_offset`
    /// without advancing `slot_ctx[slot]`, populating the selector lattice for 2-block tree chaining.
    pub fn draft_chained_slot(
        &mut self,
        slot: u32,
        ctx_offset: u32,
        anchor: u32,
        n_block: u32,
        p_min: f32,
        out_tok: &mut [u32],
        out_conf: &mut [f32],
    ) -> Result<usize> {
        let want = n_block.saturating_sub(1) as usize;
        if n_block < 2 || out_tok.len() < want || out_conf.len() < want {
            return Err(CudaError::InvalidArgument(format!(
                "drafter chained slot {slot} block of {n_block} with {} output slots",
                out_tok.len()
            )));
        }
        let mut n_out = 0u32;
        check("drafter draft_chained_slot", unsafe {
            loopy_glm_dfl_draft_chained_slot(
                self.handle,
                slot,
                ctx_offset,
                anchor,
                n_block,
                p_min,
                out_tok.as_mut_ptr(),
                out_conf.as_mut_ptr(),
                &mut n_out,
            )
        })?;
        Ok(n_out as usize)
    }

    fn read(&self, what: u32, tok: u32, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; n];
        check("drafter read", unsafe { loopy_glm_dfl_read(self.handle, what, tok, out.as_mut_ptr(), n as u32) })?;
        Ok(out)
    }

    /// Final normalized hidden state of block slot `slot` of the last draft.
    pub fn hidden(&self, slot: u32) -> Result<Vec<f32>> {
        self.read(0, slot, self.desc.d as usize)
    }

    /// Candidate token ids of block slot `slot` (1 or later) of the last draft, best first.
    pub fn candidates(&self, slot: u32) -> Result<Vec<u32>> {
        Ok(self.read(1, slot, self.desc.top_k as usize)?.into_iter().map(|v| v as u32).collect())
    }

    /// Candidates and selector scores of the first `n_slots` slots after the anchor of the last
    /// draft, from the host copy the draft left: `cand[slot * top_k + i]` and
    /// `scores[slot * top_k * top_k + i + top_k * j]` for candidate `i` after candidate `j` of
    /// the slot before (slot 0 follows the anchor, whatever `j`).
    pub fn lattice(&self, n_slots: usize, cand: &mut Vec<u32>, scores: &mut Vec<f32>) -> Result<()> {
        let k = self.desc.top_k as usize;
        cand.resize(n_slots * k, 0);
        scores.resize(n_slots * k * k, 0.0);
        check("drafter lattice", unsafe {
            loopy_glm_dfl_lattice(self.handle, cand.as_mut_ptr(), scores.as_mut_ptr(), n_slots as u32)
        })
    }

    /// Selector scores of block slot `slot` (1 or later): `[candidate + top_k * predecessor]`.
    pub fn scores(&self, slot: u32) -> Result<Vec<f32>> {
        self.read(2, slot, (self.desc.top_k * self.desc.top_k) as usize)
    }

    pub fn device_bytes(&self) -> Result<u64> {
        let mut out = 0u64;
        check("drafter device_bytes", unsafe { loopy_glm_dfl_device_bytes(self.handle, &mut out) })?;
        Ok(out)
    }
}

impl Drop for GlmDrafter {
    fn drop(&mut self) {
        unsafe { loopy_glm_dfl_destroy(self.handle) };
    }
}

/// Device context of the Muse Glimmer 1.5 Multimodal Vision Encoder & Projector (`mmproj`).
#[derive(Debug)]
pub struct GlmVisionContext {
    handle: u64,
    desc: GlmVisDesc,
}

unsafe impl Send for GlmVisionContext {}

impl GlmVisionContext {
    pub fn new(desc: &GlmVisDesc, layer_is_full: &[bool]) -> Result<Self> {
        if layer_is_full.len() != desc.n_layers as usize {
            return Err(CudaError::InvalidArgument(
                "one full-attention flag per vision layer is required".into(),
            ));
        }
        let flags: Vec<u8> = layer_is_full.iter().map(|&b| b as u8).collect();
        let mut handle = 0u64;
        check("glimmer vision context", unsafe {
            loopy_glm_vis_create(desc, flags.as_ptr(), &mut handle)
        })?;
        Ok(Self { handle, desc: *desc })
    }

    pub fn desc(&self) -> &GlmVisDesc {
        &self.desc
    }

    pub fn set_bf16_mat(
        &mut self,
        layer: u32,
        slot: u32,
        row_major_bf16: &[u16],
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        if row_major_bf16.len() != rows as usize * cols as usize {
            return Err(CudaError::InvalidArgument(format!(
                "vision matrix {rows}x{cols} got {} elements",
                row_major_bf16.len()
            )));
        }
        check("glimmer vision matrix", unsafe {
            loopy_glm_vis_set_bf16_mat(
                self.handle,
                layer,
                slot,
                row_major_bf16.as_ptr(),
                rows,
                cols,
            )
        })
    }

    pub fn set_f32_vec(&mut self, layer: u32, slot: u32, values: &[f32]) -> Result<()> {
        check("glimmer vision vector", unsafe {
            loopy_glm_vis_set_f32_vec(
                self.handle,
                layer,
                slot,
                values.as_ptr(),
                values.len() as u32,
            )
        })
    }

    pub fn finalize(&mut self) -> Result<()> {
        check("glimmer vision finalize", unsafe {
            loopy_glm_vis_finalize(self.handle)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        n_patches: u32,
        grid_h: u32,
        grid_w: u32,
        n_windows: u32,
        win_offsets: &[u32],
        inv_perm: &[u32],
        patches_bf16: &[u16],
        pos_emb_f32: &[f32],
        rope_cos: &[f32],
        rope_sin: &[f32],
        out_embeds_f32: &mut [f32],
    ) -> Result<()> {
        let merge_sq = (self.desc.merge_size * self.desc.merge_size) as usize;
        let n_merged = (n_patches as usize) / merge_sq;
        let half_hd = (self.desc.head_dim / 2) as usize;
        if win_offsets.len() != n_windows as usize + 1
            || inv_perm.len() != n_patches as usize
            || patches_bf16.len() != n_patches as usize * self.desc.patch_in_pad as usize
            || pos_emb_f32.len() != n_patches as usize * self.desc.hidden as usize
            || rope_cos.len() != n_patches as usize * half_hd
            || rope_sin.len() != n_patches as usize * half_hd
            || out_embeds_f32.len() != n_merged * self.desc.llm_dim as usize
        {
            return Err(CudaError::InvalidArgument(
                "glimmer vision encode buffer size mismatch".into(),
            ));
        }
        check("glimmer vision encode", unsafe {
            loopy_glm_vis_encode(
                self.handle,
                n_patches,
                grid_h,
                grid_w,
                n_windows,
                win_offsets.as_ptr(),
                inv_perm.as_ptr(),
                patches_bf16.as_ptr(),
                pos_emb_f32.as_ptr(),
                rope_cos.as_ptr(),
                rope_sin.as_ptr(),
                out_embeds_f32.as_mut_ptr(),
            )
        })
    }

    pub fn encode_rgb_batch(
        &mut self,
        images: &[(&[u8], u32, u32, u32, u32)],
        out_embeds_f32: &mut [f32],
    ) -> Result<()> {
        let inputs: Vec<GlmVisBatchInput<'_>> = images
            .iter()
            .map(|&(rgb, orig_h, orig_w, grid_h, grid_w)| GlmVisBatchInput {
                rgb,
                rgb_t1: None,
                orig_h,
                orig_w,
                grid_h,
                grid_w,
                pool_factor: 1,
            })
            .collect();
        self.encode_media_batch(&inputs, out_embeds_f32)
    }

    pub fn encode_media_batch(
        &mut self,
        media: &[GlmVisBatchInput<'_>],
        out_embeds_f32: &mut [f32],
    ) -> Result<()> {
        if media.is_empty() {
            return Ok(());
        }
        let merge_sq = (self.desc.merge_size * self.desc.merge_size) as usize;
        let mut total_patches = 0usize;
        let mut total_merged = 0usize;
        let mut items = Vec::with_capacity(media.len());
        for m in media {
            let pf = m.pool_factor.max(1) as usize;
            let eff_merge = (self.desc.merge_size as usize) * pf;
            let need_rgb = (m.orig_h as usize)
                .saturating_mul(m.orig_w as usize)
                .saturating_mul(3);
            if m.rgb.len() != need_rgb
                || m.rgb_t1.is_some_and(|r1| r1.len() != need_rgb)
                || m.grid_h == 0
                || m.grid_w == 0
                || (m.grid_h as usize) % eff_merge != 0
                || (m.grid_w as usize) % eff_merge != 0
            {
                return Err(CudaError::InvalidArgument(format!(
                    "vision encode_media_batch bad RGB slice ({} vs {need_rgb}) or grid {}x{} (eff_merge={eff_merge})",
                    m.rgb.len(),
                    m.grid_h,
                    m.grid_w
                )));
            }
            let np = (m.grid_h as usize) * (m.grid_w as usize);
            total_patches += np;
            total_merged += np / (merge_sq * pf * pf);
            items.push(GlmVisRgbItem {
                rgb: m.rgb.as_ptr(),
                rgb_t1: m.rgb_t1.map_or(std::ptr::null(), |r1| r1.as_ptr()),
                orig_h: m.orig_h,
                orig_w: m.orig_w,
                grid_h: m.grid_h,
                grid_w: m.grid_w,
                pool_factor: pf as u32,
            });
        }
        if total_patches > self.desc.max_patches as usize
            || out_embeds_f32.len() != total_merged * self.desc.llm_dim as usize
        {
            return Err(CudaError::InvalidArgument(format!(
                "vision encode_media_batch buffer mismatch: total_patches={total_patches} (max {}), out={}",
                self.desc.max_patches,
                out_embeds_f32.len()
            )));
        }
        check("glimmer vision encode_media_batch", unsafe {
            loopy_glm_vis_encode_rgb_batch(
                self.handle,
                items.len() as u32,
                items.as_ptr(),
                out_embeds_f32.as_mut_ptr(),
            )
        })
    }

    pub fn device_bytes(&self) -> Result<u64> {
        let mut out = 0u64;
        check("glimmer vision device_bytes", unsafe {
            loopy_glm_vis_device_bytes(self.handle, &mut out)
        })?;
        Ok(out)
    }

    pub fn set_scratch(&mut self, ptr: *mut u8, n_bytes: u64) -> Result<()> {
        check("glimmer vision set_scratch", unsafe {
            loopy_glm_vis_set_scratch(self.handle, ptr, n_bytes)
        })
    }
}

impl Drop for GlmVisionContext {
    fn drop(&mut self) {
        unsafe { loopy_glm_vis_destroy(self.handle) };
    }
}
