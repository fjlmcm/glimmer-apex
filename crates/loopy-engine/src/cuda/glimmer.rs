//! Muse Glimmer on CUDA: greedy decode, prefill in passes of up to 512 tokens, and DFlash-2
//! speculative decoding.
//!
//! The device side (`loopy_cuda::glimmer`) owns the weights, KV caches and launch graphs. This
//! module repacks the GGUF tensors into the device layouts, uploads them and drives passes.
//! A pass gives every token the same bits whether it runs alone, inside a draft check or in a
//! prefill pass, so speculative output is the plain greedy output.

use std::path::PathBuf;
use std::time::Instant;

use loopy_core::{DFlash2Config, DSparkSpecStats, GlimmerActQuant, GlimmerConfig, Sampler, SamplingParams};
use loopy_cuda::glimmer::{
    GLM_MAX_SLOTS, GLM_MAX_TREE, GlmContext, GlmDesc, GlmDflDesc, GlmDrafter, GlmHead,
    GlmSampleParam,
    GLM_DFL_BF16_ATTN_CONV_PROJ, GLM_DFL_BF16_FFN_CONV_PROJ, GLM_DFL_BF16_SEL_HIDDEN,
    GLM_DFL_BF16_SEL_NEXT, GLM_DFL_BF16_SEL_PREV, GLM_DFL_F32_ATTN_CONV_BASE,
    GLM_DFL_F32_ATTN_NORM, GLM_DFL_F32_ENC_NORM, GLM_DFL_F32_FFN_CONV_BASE,
    GLM_DFL_F32_FFN_NORM, GLM_DFL_F32_K_NORM, GLM_DFL_F32_OUT_NORM, GLM_DFL_F32_Q_NORM,
    GLM_DFL_MAT_DOWN, GLM_DFL_MAT_FC, GLM_DFL_MAT_GU, GLM_DFL_MAT_KV_ALL, GLM_DFL_MAT_O,
    GLM_DFL_MAT_QKV, GLM_FLAG_FP8_KV, GLM_FLAG_GRAPH, GLM_FLAG_PAGED_SWA, GLM_FLAG_PDL,
    GLM_MAT_DOWN, GLM_MAT_GU, GLM_MAT_HEAD, GLM_MAT_O, GLM_MAT_QKVG, GLM_MAX_BLOCK, GLM_MAX_TAPS,
    GLM_MAX_TOK, GLM_MAX_TOPK, GLM_PAGE_TOKENS, GLM_VEC_ATTN_NORM, GLM_VEC_CVEC,
    GLM_VEC_FFN_NORM, GLM_VEC_K_NORM, GLM_VEC_OUT_NORM, GLM_VEC_POST_ATTN, GLM_VEC_POST_FFN,
    GLM_VEC_Q_NORM,
};
use loopy_cuda::glimmer_layout::{pack_g256_embedding, pack_g256_tiles, G256Part};
use loopy_gguf::{dequantize_tensor_to_f32, GgmlType, GgufFile};

use crate::cuda::glimmer_vision::CudaGlimmerVision;
use crate::error::{EngineError, Result};
use crate::glimmer_mm::GlimmerImageSpan;
use crate::speculative::StopReason;

/// Load and run options of [`CudaGlimmerEngine`].
#[derive(Clone, Debug)]
pub struct GlimmerCudaOptions {
    /// Positions the KV caches hold.
    pub ctx_len: usize,
    /// Largest pass, 1..=`GLM_MAX_TOK` (512). Prefill runs in passes of this size; on an
    /// RTX 5090 larger passes measured faster up to the limit.
    pub max_tok: usize,
    /// Activation codes of the target. `Int8` is the scheme the INT4 checkpoint was trained
    /// with. `None` is not available on the GPU.
    pub act: GlimmerActQuant,
    /// Activation codes of the drafter, whose checkpoint keeps activations in 16-bit floats.
    pub drafter_act: GlimmerActQuant,
    /// Replay passes from captured CUDA graphs.
    pub graphs: bool,
    /// Programmatic dependent launch between the kernels of a pass. Off by default: on an
    /// RTX 5090 it left plain decode unchanged and slowed speculative decode by about 17%.
    pub pdl: bool,
    /// Most tokens a speculative step may append after the drafter's block by copying what
    /// followed the last earlier occurrence of the text's current ending (see
    /// [`lookup_continuation`]). The target checks them like drafts, so the output does not
    /// change. 0 turns the extension off.
    pub lookup: usize,
    /// Shortest repeated ending that starts an extension.
    pub lookup_min_match: usize,
    /// A repeated ending at least this long starts an extension of `LOOKUP_STEPS[lookup_strong_level]`
    /// tokens even when the last block was not accepted whole. 0: never.
    pub lookup_strong_match: usize,
    pub lookup_strong_level: usize,
    /// Levels an extension grows by when it is accepted whole.
    pub lookup_ramp: usize,
    /// Draft tokens of a speculative step that has no lookup extension, checked as a tree
    /// built from the drafter's candidate lattice ([`draft_tree`]) instead of its single
    /// greedy chain. 15 fills the 16-token pass a chain would use; on an RTX 5090 trees of 31
    /// and 63 nodes accepted more tokens per pass but lost more to the longer pass. 0: always
    /// the chain.
    pub tree_nodes: usize,
    /// Optional GGUF file containing per-layer refusal direction vectors (`direction.1` .. `direction.51`).
    pub cvec_path: Option<PathBuf>,
    /// Scale factor for orthogonal refusal-direction ablation (1.0 = full orthogonal projection, 0.0 = off).
    pub cvec_scale: f32,
    /// Optional multimodal vision projector GGUF (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`).
    pub mmproj_path: Option<PathBuf>,
    /// Store KV caches in 1-byte extended-range finite E4M3 (`kv8`, 2x capacity & bandwidth).
    pub fp8_kv: bool,
    /// Use circular SWA ring buffers (39 target + 5 drafter layers) + 256-token paged global KV.
    pub paged_swa: bool,
    /// Concurrent request slots supported by paged KV (`1..=32`).
    pub max_slots: usize,
    /// Explicit shared global KV page pool size (0 = auto-fit up to `ceil(ctx_len / 256)`).
    pub total_pages: usize,
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(v.trim(), "0" | "false" | "off"),
        Err(_) => default,
    }
}

impl Default for GlimmerCudaOptions {
    fn default() -> Self {
        Self {
            ctx_len: 8192,
            max_tok: GLM_MAX_TOK,
            act: GlimmerActQuant::Int8,
            drafter_act: GlimmerActQuant::Int16,
            graphs: true,
            pdl: false,
            lookup: 112,
            lookup_min_match: 3,
            // Measured on the four-prompt suite on an RTX 5090: 12 / 3 / 2 gave the best mean
            // decode rate, and prompts without copied text lost nothing.
            lookup_strong_match: 12,
            lookup_strong_level: 3,
            lookup_ramp: 2,
            tree_nodes: 15,
            cvec_path: None,
            cvec_scale: 1.0,
            mmproj_path: None,
            fp8_kv: true,
            paged_swa: true,
            max_slots: 1,
            total_pages: 0,
        }
    }
}

impl GlimmerCudaOptions {
    /// Defaults with the environment overrides `LOOPY_GLIMMER_ACT`, `LOOPY_GLIMMER_DRAFT_ACT`
    /// (`int8` / `int16`), `LOOPY_GLIMMER_MAX_TOK`, `LOOPY_GLIMMER_GRAPH` and
    /// `LOOPY_GLIMMER_PDL` (`0` turns the feature off), `LOOPY_GLIMMER_LOOKUP`,
    /// `LOOPY_GLIMMER_LOOKUP_MIN`, `LOOPY_GLIMMER_LOOKUP_STRONG`, `LOOPY_GLIMMER_LOOKUP_STRONG_LEVEL`,
    /// `LOOPY_GLIMMER_LOOKUP_RAMP` and `LOOPY_GLIMMER_TREE`.
    pub fn from_env(ctx_len: usize) -> Self {
        let d = Self::default();
        let act = |name: &str, default| {
            std::env::var(name).ok().and_then(|v| GlimmerActQuant::from_name(&v)).unwrap_or(default)
        };
        let num = |name: &str, default: usize| {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
        };
        let cvec_path = std::env::var("LOOPY_GLIMMER_CVEC")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let cvec_scale = std::env::var("LOOPY_GLIMMER_CVEC_SCALE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(d.cvec_scale);
        let mmproj_path = std::env::var("LOOPY_GLIMMER_MMPROJ")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !matches!(s.to_ascii_lowercase().as_str(), "none" | "off" | "0" | "false"))
            .map(PathBuf::from);
        Self {
            ctx_len,
            max_tok: num("LOOPY_GLIMMER_MAX_TOK", d.max_tok),
            act: act("LOOPY_GLIMMER_ACT", d.act),
            drafter_act: act("LOOPY_GLIMMER_DRAFT_ACT", d.drafter_act),
            graphs: env_flag("LOOPY_GLIMMER_GRAPH", d.graphs),
            pdl: env_flag("LOOPY_GLIMMER_PDL", d.pdl),
            lookup: num("LOOPY_GLIMMER_LOOKUP", d.lookup),
            lookup_min_match: num("LOOPY_GLIMMER_LOOKUP_MIN", d.lookup_min_match).max(1),
            lookup_strong_match: num("LOOPY_GLIMMER_LOOKUP_STRONG", d.lookup_strong_match),
            lookup_strong_level: num("LOOPY_GLIMMER_LOOKUP_STRONG_LEVEL", d.lookup_strong_level).min(LOOKUP_STEPS.len() - 1),
            lookup_ramp: num("LOOPY_GLIMMER_LOOKUP_RAMP", d.lookup_ramp).max(1),
            tree_nodes: num("LOOPY_GLIMMER_TREE", d.tree_nodes).min(GLM_MAX_TREE - 1),
            cvec_path,
            cvec_scale,
            mmproj_path,
            fp8_kv: env_flag("LOOPY_GLIMMER_FP8_KV", d.fp8_kv),
            paged_swa: env_flag("LOOPY_GLIMMER_PAGED_SWA", d.paged_swa),
            max_slots: num("LOOPY_GLIMMER_MAX_SLOTS", d.max_slots).clamp(1, GLM_MAX_SLOTS),
            total_pages: num("LOOPY_GLIMMER_TOTAL_PAGES", d.total_pages),
        }
    }
}

/// Timing and speculation counters of one generation.
#[derive(Clone, Debug, Default)]
pub struct GlimmerRunStats {
    pub prompt_tokens: usize,
    pub generated: usize,
    pub prefill_secs: f64,
    /// Wall time from the end of prefill to the last token.
    pub decode_secs: f64,
    /// Time inside drafter passes (part of `decode_secs`).
    pub draft_secs: f64,
    /// Time inside target passes (part of `decode_secs`).
    pub target_secs: f64,
    /// Drafts and lookup tokens together; `spec.hist` counts steps by accepted tokens, with
    /// every step that accepted more than the drafter's block in the last bucket.
    pub spec: DSparkSpecStats,
    /// Lookup tokens checked and accepted (included in `spec.drafted` and `spec.accepted`).
    pub lookup_drafted: usize,
    pub lookup_accepted: usize,
    /// Tokens in target passes of speculative steps, the anchors included.
    pub pass_tokens: usize,
}

impl GlimmerRunStats {
    pub fn prefill_tok_per_sec(&self) -> f64 {
        if self.prefill_secs > 0.0 {
            self.prompt_tokens as f64 / self.prefill_secs
        } else {
            0.0
        }
    }

    /// Tokens after the first one per second of decode time. The first generated token comes
    /// out of prefill.
    pub fn decode_tok_per_sec(&self) -> f64 {
        if self.decode_secs > 0.0 && self.generated > 1 {
            (self.generated - 1) as f64 / self.decode_secs
        } else {
            0.0
        }
    }
}

/// Lookup extension sizes by level. With the anchor and a 15-token block they give passes of
/// 16, 32, 64 and 128 tokens, the sizes at which a pass gets more expensive.
const LOOKUP_STEPS: [usize; 4] = [0, 16, 48, 112];
/// Longest ending compared when looking for a repeat.
const LOOKUP_MAX_MATCH: usize = 32;

/// Up to `n` tokens that followed the most recent earlier occurrence of the longest ending of
/// `text` (at most [`LOOKUP_MAX_MATCH`] tokens, at least `min_match`), and that ending's length.
/// Text that repeats earlier text, such as code being edited or a quoted passage, tends to go
/// on repeating it.
pub fn lookup_continuation(text: &[u32], min_match: usize, n: usize) -> (Vec<u32>, usize) {
    let len = text.len();
    let (mut best_len, mut best_end) = (0usize, 0usize);
    for end in (1..len).rev() {
        if text[end - 1] != text[len - 1] {
            continue;
        }
        let mut l = 1usize;
        while l < LOOKUP_MAX_MATCH && l < end && text[end - 1 - l] == text[len - 1 - l] {
            l += 1;
        }
        if l > best_len {
            (best_len, best_end) = (l, end);
            if l == LOOKUP_MAX_MATCH {
                break;
            }
        }
    }
    if best_len < min_match.max(1) || n == 0 {
        return (Vec::new(), best_len);
    }
    (text[best_end..len.min(best_end + n)].to_vec(), best_len)
}

/// The `budget` most probable nodes of a draft lattice as a tree: `(token, parent)` per node in
/// pass order, where parent 0 is the anchor and parent `i` is node `i - 1`. `cand` and `scores`
/// are the layouts of `GlmDrafter::lattice`. A node's probability is the product of the selector
/// probabilities along its path, so a confident drafter gives one long chain and an unsure one a
/// bush near the anchor.
pub fn draft_tree(cand: &[u32], scores: &[f32], top_k: usize, n_slots: usize, budget: usize) -> (Vec<u32>, Vec<u8>) {
    let budget = budget.min(GLM_MAX_TREE - 1);
    let mut tokens = Vec::with_capacity(budget);
    let mut parent: Vec<u8> = Vec::with_capacity(budget);
    // Open nodes: (log probability, parent, slot, candidate).
    let mut open: Vec<(f32, u8, usize, usize)> = Vec::with_capacity((budget + 1) * top_k);
    let expand = |open: &mut Vec<(f32, u8, usize, usize)>, logp: f32, node: u8, slot: usize, pred: usize| {
        if slot >= n_slots {
            return;
        }
        let at = slot * top_k * top_k + top_k * pred;
        let col = &scores[at..at + top_k];
        let max = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + col.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
        for (i, v) in col.iter().enumerate() {
            open.push((logp + v - lse, node, slot, i));
        }
    };
    expand(&mut open, 0.0, 0, 0, 0);
    while tokens.len() < budget && !open.is_empty() {
        let mut best = 0usize;
        for i in 1..open.len() {
            if open[i].0 > open[best].0 {
                best = i;
            }
        }
        let (logp, par, slot, i) = open.remove(best);
        tokens.push(cand[slot * top_k + i]);
        parent.push(par);
        expand(&mut open, logp, tokens.len() as u8, slot + 1, i);
    }
    (tokens, parent)
}

fn act16(act: GlimmerActQuant, what: &str) -> Result<u32> {
    match act {
        GlimmerActQuant::Int8 => Ok(0),
        GlimmerActQuant::Int16 => Ok(1),
        GlimmerActQuant::None => Err(EngineError::Unsupported(format!(
            "{what}: the CUDA engine runs integer activation codes (int8 or int16); float activations are only in the CPU reference"
        ))),
    }
}

fn tensor_err(name: &str, reason: impl Into<String>) -> EngineError {
    EngineError::TensorError { name: name.to_string(), reason: reason.into() }
}

/// Raw bytes of a Q4_K matrix with GGML shape `[cols, rows]`.
fn q4k_matrix<'a>(gguf: &'a GgufFile, name: &str, cols: usize, rows: usize) -> Result<&'a [u8]> {
    let info = gguf.require_tensor(name)?;
    if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
        return Err(tensor_err(name, format!("expected [{cols}, {rows}], got {:?}", info.dims)));
    }
    if info.ggml_type != GgmlType::Q4_K {
        return Err(tensor_err(
            name,
            format!("the CUDA Glimmer engine needs Q4_K (INT4) weights, got {:?}", info.ggml_type),
        ));
    }
    Ok(gguf.tensor_data(info))
}

fn f32_tensor(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != len {
        return Err(tensor_err(name, format!("expected {len} elements, got {:?}", info.dims)));
    }
    Ok(dequantize_tensor_to_f32(info.ggml_type, gguf.tensor_data(info), len)?)
}

/// A tensor as bf16 words. BF16 data is taken as stored; other float types are rounded to bf16.
fn bf16_tensor(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<u16>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != len {
        return Err(tensor_err(name, format!("expected {len} elements, got {:?}", info.dims)));
    }
    let raw = gguf.tensor_data(info);
    if info.ggml_type == GgmlType::BF16 {
        return Ok(raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect());
    }
    let vals = dequantize_tensor_to_f32(info.ggml_type, raw, len)?;
    Ok(vals.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect())
}

fn pack(name: &str, parts: &[G256Part<'_>], cols: usize) -> Result<Vec<u8>> {
    pack_g256_tiles(parts, cols).map_err(|e| tensor_err(name, e.to_string()))
}

struct DrafterState {
    dfl: GlmDrafter,
    config: DFlash2Config,
}

/// Muse Glimmer target (and optional DFlash-2 drafter) on one CUDA device.
pub struct CudaGlimmerEngine {
    vision: Option<CudaGlimmerVision>,
    // Dropped before `ctx`: the drafter uses the target's stream and buffers.
    drafter: Option<DrafterState>,
    ctx: GlmContext,
    config: GlimmerConfig,
    opts: GlimmerCudaOptions,
    tokens: Vec<u32>,
    /// Earliest token position containing non-text dense embedding overrides on Slot 0,
    /// preventing prefix KV reuse across different images that share `<|patch|>` token IDs.
    unreusable_from: Option<usize>,
    out_tok: Vec<u32>,
    out_val: Vec<f32>,
    /// Tokens of the tree pass that waits for [`Self::commit_tree`].
    tree_tokens: Vec<u32>,
    ovr_buf: Vec<f32>,
    ovr_mask: Vec<u8>,
}

impl CudaGlimmerEngine {
    /// Repacks and uploads the target. `tap_layers` lists the layers whose input a drafter
    /// reads; [`Self::load_with_drafter`] fills it in.
    pub fn load(gguf: &GgufFile, opts: GlimmerCudaOptions, tap_layers: &[usize]) -> Result<Self> {
        let mut opts = opts;
        if let Ok(v) = std::env::var("LOOPY_GLIMMER_MAX_TOK") {
            if let Ok(parsed) = v.trim().parse::<usize>() {
                opts.max_tok = parsed;
            }
        } else if opts.max_tok == GLM_MAX_TOK {
            if let Ok(dev) = loopy_cuda::CudaDevice::new(0) {
                if dev.info().total_global_mem_bytes < (28usize << 30) {
                    opts.max_tok = 256;
                }
            }
        }
        let config = GlimmerConfig::from_gguf(gguf)?;
        let (d, ff, hd) = (config.hidden_size, config.ff_dim, config.head_dim);
        let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
        if config.rope_dim != hd {
            return Err(EngineError::Unsupported(format!(
                "rope dimension count {} differs from the head dim {hd}",
                config.rope_dim
            )));
        }
        if opts.max_tok == 0 || opts.max_tok > GLM_MAX_TOK {
            return Err(EngineError::InvalidConfig(format!("pass size {} must be in 1..={GLM_MAX_TOK}", opts.max_tok)));
        }
        if tap_layers.len() > GLM_MAX_TAPS || tap_layers.iter().any(|&l| l > config.n_layers) {
            return Err(EngineError::InvalidConfig(format!("tap layers {tap_layers:?} do not fit the target")));
        }
        let max_slots = if opts.paged_swa {
            opts.max_slots.clamp(1, GLM_MAX_SLOTS) as u32
        } else {
            1
        };
        let flags = (if opts.graphs { GLM_FLAG_GRAPH } else { 0 })
            | (if opts.pdl { GLM_FLAG_PDL } else { 0 })
            | (if opts.fp8_kv { GLM_FLAG_FP8_KV } else { 0 })
            | (if opts.paged_swa { GLM_FLAG_PAGED_SWA } else { 0 });
        let mut desc = GlmDesc {
            n_layers: config.n_layers as u32,
            d: d as u32,
            ff: ff as u32,
            n_heads: config.n_heads as u32,
            n_kv_heads: config.n_kv_heads as u32,
            head_dim: hd as u32,
            vocab: config.vocab_size as u32,
            window: config.sliding_window as u32,
            kv_cap: opts.ctx_len as u32,
            max_tok: opts.max_tok as u32,
            act16: act16(opts.act, "target")?,
            n_taps: tap_layers.len() as u32,
            flags,
            max_slots,
            total_pages: opts.total_pages as u32,
            eps: config.rms_norm_eps,
            post_eps: config.post_norm_eps,
            rope_theta: config.rope_theta,
            logit_scale: config.logit_scale,
            softcap: config.final_logit_softcap,
            cvec_scale: if opts.cvec_path.is_some() { opts.cvec_scale } else { 0.0 },
            ..Default::default()
        };
        for (i, &l) in tap_layers.iter().enumerate() {
            desc.tap_layers[i] = l as u32;
        }
        let mut ctx = GlmContext::new(&desc, &config.layer_is_swa)?;

        let embd = q4k_matrix(gguf, "token_embd.weight", d, config.vocab_size)?;
        let rows = pack_g256_embedding(embd, config.vocab_size, d)
            .map_err(|e| tensor_err("token_embd.weight", e.to_string()))?;
        ctx.set_embd(&rows)?;
        drop(rows);

        let head = q4k_matrix(gguf, "output.weight", d, config.vocab_size)?;
        let tiles = pack("output.weight", &[G256Part { raw: head, rows: config.vocab_size }], d)?;
        ctx.set_matrix(0, GLM_MAT_HEAD, &tiles, config.vocab_size as u32, d as u32)?;
        drop(tiles);
        ctx.set_vector(0, GLM_VEC_OUT_NORM, &f32_tensor(gguf, "output_norm.weight", d)?)?;

        for il in 0..config.n_layers {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            let l = il as u32;
            let qkvg = pack(
                &n("attn_q"),
                &[
                    G256Part { raw: q4k_matrix(gguf, &n("attn_q"), d, q_dim)?, rows: q_dim },
                    G256Part { raw: q4k_matrix(gguf, &n("attn_k"), d, kv_dim)?, rows: kv_dim },
                    G256Part { raw: q4k_matrix(gguf, &n("attn_v"), d, kv_dim)?, rows: kv_dim },
                    G256Part { raw: q4k_matrix(gguf, &n("attn_gate"), d, q_dim)?, rows: q_dim },
                ],
                d,
            )?;
            ctx.set_matrix(l, GLM_MAT_QKVG, &qkvg, (2 * q_dim + 2 * kv_dim) as u32, d as u32)?;
            let o = pack(
                &n("attn_output"),
                &[G256Part { raw: q4k_matrix(gguf, &n("attn_output"), q_dim, d)?, rows: d }],
                q_dim,
            )?;
            ctx.set_matrix(l, GLM_MAT_O, &o, d as u32, q_dim as u32)?;
            let gu = pack(
                &n("ffn_gate"),
                &[
                    G256Part { raw: q4k_matrix(gguf, &n("ffn_gate"), d, ff)?, rows: ff },
                    G256Part { raw: q4k_matrix(gguf, &n("ffn_up"), d, ff)?, rows: ff },
                ],
                d,
            )?;
            ctx.set_matrix(l, GLM_MAT_GU, &gu, (2 * ff) as u32, d as u32)?;
            let down = pack(
                &n("ffn_down"),
                &[G256Part { raw: q4k_matrix(gguf, &n("ffn_down"), ff, d)?, rows: d }],
                ff,
            )?;
            ctx.set_matrix(l, GLM_MAT_DOWN, &down, d as u32, ff as u32)?;
            for (slot, name, len) in [
                (GLM_VEC_ATTN_NORM, "attn_norm", d),
                (GLM_VEC_POST_ATTN, "post_attention_norm", d),
                (GLM_VEC_FFN_NORM, "ffn_norm", d),
                (GLM_VEC_POST_FFN, "post_ffw_norm", d),
                (GLM_VEC_Q_NORM, "attn_q_norm", hd),
                (GLM_VEC_K_NORM, "attn_k_norm", hd),
            ] {
                ctx.set_vector(l, slot, &f32_tensor(gguf, &n(name), len)?)?;
            }
        }
        if let Some(ref cvec_file) = opts.cvec_path {
            if opts.cvec_scale != 0.0 {
                let cg = GgufFile::open(cvec_file)?;
                let mut n_loaded = 0usize;
                for il in 0..config.n_layers {
                    let key1 = format!("direction.{il}");
                    let key2 = format!("blk.{il}.cvec.weight");
                    let tname = if cg.tensor(&key1).is_some() {
                        Some(key1)
                    } else if cg.tensor(&key2).is_some() {
                        Some(key2)
                    } else {
                        None
                    };
                    if let Some(name) = tname {
                        let mut v = f32_tensor(&cg, &name, d)?;
                        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
                        if norm > 1e-12 {
                            for x in &mut v {
                                *x /= norm;
                            }
                            ctx.set_vector(il as u32, GLM_VEC_CVEC, &v)?;
                            n_loaded += 1;
                        }
                    }
                }
                eprintln!(
                    "[glimmer] fused {n_loaded} refusal-ablation control vectors (scale={:.2}) from {}",
                    opts.cvec_scale,
                    cvec_file.display()
                );
            }
        }
        // Load multimodal ViT before `ctx.finalize()` so `cudaMemGetInfo` inside finalize sees
        // the exact remaining VRAM whether Vision is enabled or disabled (`LOOPY_GLIMMER_MMPROJ=off`).
        let vision = if let Some(ref mm_path) = opts.mmproj_path {
            let mm_gguf = GgufFile::open(mm_path)?;
            let vis = CudaGlimmerVision::load(&mm_gguf, d, config.rms_norm_eps)?;
            eprintln!(
                "[glimmer] loaded multimodal vision tower ({:.2} GiB VRAM, max_image_tokens={}) from {}",
                vis.device_bytes()? as f64 / (1024.0 * 1024.0 * 1024.0),
                vis.max_image_tokens(),
                mm_path.display()
            );
            Some(vis)
        } else {
            None
        };
        ctx.finalize()?;
        opts.max_slots = (ctx.max_slots()? as usize).max(1);
        Ok(Self {
            vision,
            drafter: None,
            ctx,
            config,
            opts,
            tokens: Vec::new(),
            unreusable_from: None,
            out_tok: vec![0; GLM_MAX_TOK],
            out_val: vec![0.0; GLM_MAX_TOK],
            tree_tokens: Vec::new(),
            ovr_buf: Vec::new(),
            ovr_mask: Vec::new(),
        })
    }

    /// Loads the target with the taps `drafter_gguf` needs, then the drafter.
    pub fn load_with_drafter(gguf: &GgufFile, drafter_gguf: &GgufFile, opts: GlimmerCudaOptions) -> Result<Self> {
        let dcfg = DFlash2Config::from_gguf(drafter_gguf)?;
        let mut engine = Self::load(gguf, opts, &dcfg.target_layers)?;
        engine.attach_drafter(drafter_gguf, dcfg)?;
        Ok(engine)
    }

    fn attach_drafter(&mut self, gguf: &GgufFile, cfg: DFlash2Config) -> Result<()> {
        let tcfg = &self.config;
        let (d, ff, hd) = (cfg.hidden_size, cfg.ff_dim, cfg.head_dim);
        let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());
        if d != tcfg.hidden_size {
            return Err(EngineError::InvalidConfig(format!(
                "drafter hidden size {d} differs from the target's {}",
                tcfg.hidden_size
            )));
        }
        if cfg.rope_dim != hd {
            return Err(EngineError::Unsupported("drafter rope dimension count differs from its head dim".into()));
        }
        if cfg.block_size > GLM_MAX_BLOCK || cfg.selector_top_k > GLM_MAX_TOPK {
            return Err(EngineError::Unsupported(format!(
                "drafter block size {} or selector top-k {} exceeds the kernel limits ({GLM_MAX_BLOCK}, {GLM_MAX_TOPK})",
                cfg.block_size, cfg.selector_top_k
            )));
        }
        let all_swa = cfg.layer_is_swa.iter().all(|&b| b);
        let no_swa = cfg.layer_is_swa.iter().all(|&b| !b);
        if !all_swa && !no_swa {
            return Err(EngineError::Unsupported("drafter with mixed sliding-window and global layers".into()));
        }
        let desc = GlmDflDesc {
            n_layers: cfg.n_layers as u32,
            d: d as u32,
            ff: ff as u32,
            n_heads: cfg.n_heads as u32,
            n_kv_heads: cfg.n_kv_heads as u32,
            head_dim: hd as u32,
            block_size: cfg.block_size as u32,
            conv_kernel: cfg.conv_kernel as u32,
            conv_group: cfg.conv_group_size as u32,
            rank: cfg.selector_rank as u32,
            top_k: cfg.selector_top_k as u32,
            n_taps: cfg.target_layers.len() as u32,
            window: if all_swa && !cfg.layer_is_swa.is_empty() { cfg.sliding_window as u32 } else { 0 },
            ctx_cap: (self.opts.ctx_len + GLM_MAX_BLOCK) as u32,
            act16: act16(self.opts.drafter_act, "drafter")?,
            mask_token: cfg.mask_token_id,
            softcap_post: cfg.softcap_after_correction as u32,
            eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            logit_scale: cfg.logit_scale,
            softcap: cfg.final_logit_softcap,
            ..Default::default()
        };
        let mut dfl = GlmDrafter::new(&self.ctx, &desc)?;
        let fc_in = cfg.fc_in();
        let fc = pack("fc.weight", &[G256Part { raw: q4k_matrix(gguf, "fc.weight", fc_in, d)?, rows: d }], fc_in)?;
        dfl.set_matrix(0, GLM_DFL_MAT_FC, &fc, d as u32, fc_in as u32)?;
        drop(fc);

        let n = |il: usize, s: &str| format!("blk.{il}.{s}.weight");
        let mut kv_parts = Vec::with_capacity(2 * cfg.n_layers);
        for il in 0..cfg.n_layers {
            kv_parts.push(G256Part { raw: q4k_matrix(gguf, &n(il, "attn_k"), d, kv_dim)?, rows: kv_dim });
            kv_parts.push(G256Part { raw: q4k_matrix(gguf, &n(il, "attn_v"), d, kv_dim)?, rows: kv_dim });
        }
        let kv_all = pack("attn_k / attn_v", &kv_parts, d)?;
        dfl.set_matrix(0, GLM_DFL_MAT_KV_ALL, &kv_all, (cfg.n_layers * 2 * kv_dim) as u32, d as u32)?;
        drop(kv_all);

        let proj = cfg.conv_proj_dim();
        let base_len = 2 * cfg.conv_kernel * d;
        for il in 0..cfg.n_layers {
            let l = il as u32;
            let qkv = pack(
                &n(il, "attn_q"),
                &[
                    G256Part { raw: q4k_matrix(gguf, &n(il, "attn_q"), d, q_dim)?, rows: q_dim },
                    kv_parts[2 * il],
                    kv_parts[2 * il + 1],
                ],
                d,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_QKV, &qkv, (q_dim + 2 * kv_dim) as u32, d as u32)?;
            let o = pack(
                &n(il, "attn_output"),
                &[G256Part { raw: q4k_matrix(gguf, &n(il, "attn_output"), q_dim, d)?, rows: d }],
                q_dim,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_O, &o, d as u32, q_dim as u32)?;
            let gu = pack(
                &n(il, "ffn_gate"),
                &[
                    G256Part { raw: q4k_matrix(gguf, &n(il, "ffn_gate"), d, ff)?, rows: ff },
                    G256Part { raw: q4k_matrix(gguf, &n(il, "ffn_up"), d, ff)?, rows: ff },
                ],
                d,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_GU, &gu, (2 * ff) as u32, d as u32)?;
            let down = pack(
                &n(il, "ffn_down"),
                &[G256Part { raw: q4k_matrix(gguf, &n(il, "ffn_down"), ff, d)?, rows: d }],
                ff,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_DOWN, &down, d as u32, ff as u32)?;
            for (slot, name, len) in [
                (GLM_DFL_F32_ATTN_NORM, n(il, "attn_norm"), d),
                (GLM_DFL_F32_FFN_NORM, n(il, "ffn_norm"), d),
                (GLM_DFL_F32_Q_NORM, n(il, "attn_q_norm"), hd),
                (GLM_DFL_F32_K_NORM, n(il, "attn_k_norm"), hd),
                (GLM_DFL_F32_ATTN_CONV_BASE, format!("blk.{il}.attn_conv_base"), base_len),
                (GLM_DFL_F32_FFN_CONV_BASE, format!("blk.{il}.ffn_conv_base"), base_len),
            ] {
                dfl.set_f32(l, slot, &f32_tensor(gguf, &name, len)?)?;
            }
            dfl.set_bf16(l, GLM_DFL_BF16_ATTN_CONV_PROJ, &bf16_tensor(gguf, &n(il, "attn_conv_proj"), proj * d)?)?;
            dfl.set_bf16(l, GLM_DFL_BF16_FFN_CONV_PROJ, &bf16_tensor(gguf, &n(il, "ffn_conv_proj"), proj * d)?)?;
        }
        dfl.set_f32(0, GLM_DFL_F32_ENC_NORM, &f32_tensor(gguf, "enc.output_norm.weight", d)?)?;
        dfl.set_f32(0, GLM_DFL_F32_OUT_NORM, &f32_tensor(gguf, "output_norm.weight", d)?)?;
        let vocab = tcfg.vocab_size;
        let rank = cfg.selector_rank;
        dfl.set_bf16(0, GLM_DFL_BF16_SEL_HIDDEN, &bf16_tensor(gguf, "selector_hidden.weight", rank * d)?)?;
        dfl.set_bf16(0, GLM_DFL_BF16_SEL_PREV, &bf16_tensor(gguf, "selector_predecessor.weight", rank * vocab)?)?;
        dfl.set_bf16(0, GLM_DFL_BF16_SEL_NEXT, &bf16_tensor(gguf, "selector_successor.weight", rank * vocab)?)?;
        dfl.finalize()?;
        self.drafter = Some(DrafterState { dfl, config: cfg });
        Ok(())
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    pub fn options(&self) -> &GlimmerCudaOptions {
        &self.opts
    }

    pub fn drafter_config(&self) -> Option<&DFlash2Config> {
        self.drafter.as_ref().map(|d| &d.config)
    }

    /// Most tokens one draft can propose (0 without a drafter).
    pub fn max_draft(&self) -> usize {
        self.drafter
            .as_ref()
            .map(|d| d.config.max_draft().min(self.opts.max_tok.saturating_sub(1)))
            .unwrap_or(0)
    }

    pub fn seq_len(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_history(&self) -> &[u32] {
        &self.tokens
    }

    /// Bytes held on the device by the target, drafter, and optional vision tower.
    pub fn device_bytes(&self) -> Result<u64> {
        let mut total = self.ctx.device_bytes()?;
        if let Some(d) = &self.drafter {
            total += d.dfl.device_bytes()?;
        }
        if let Some(v) = &self.vision {
            total += v.device_bytes()?;
        }
        Ok(total)
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn attach_vision(&mut self, mmproj_gguf: &GgufFile) -> Result<()> {
        let vis = CudaGlimmerVision::load(
            mmproj_gguf,
            self.config.hidden_size,
            self.config.rms_norm_eps,
        )?;
        self.vision = Some(vis);
        Ok(())
    }

    pub fn encode_image(&mut self, image_bytes: &[u8]) -> Result<(usize, Vec<f32>)> {
        let vis = self.vision.as_mut().ok_or_else(|| {
            EngineError::Unsupported(
                "multimodal image input requires --mmproj (mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)"
                    .into(),
            )
        })?;
        vis.encode_image(image_bytes)
    }

    pub fn max_slots(&self) -> u32 {
        self.ctx.desc().max_slots.max(1)
    }

    pub fn free_pages(&self) -> Result<u32> {
        Ok(self.ctx.free_pages()?)
    }

    pub fn total_pages(&self) -> Result<u32> {
        Ok(self.ctx.total_pages()?)
    }

    /// Physical global KV token capacity allocated in the shared page pool.
    pub fn physical_kv_tokens(&self) -> Result<usize> {
        let tp = self.ctx.total_pages()? as usize;
        if tp > 0 {
            Ok(tp * GLM_PAGE_TOKENS)
        } else {
            Ok(self.opts.ctx_len)
        }
    }

    /// Drops every position at or past `len`, in the target and the drafter context.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len >= self.tokens.len() {
            return Ok(());
        }
        self.ctx.truncate(len as u32)?;
        if let Some(d) = &mut self.drafter {
            d.dfl.truncate(len as u32)?;
        }
        self.tokens.truncate(len);
        if let Some(u) = self.unreusable_from {
            if len <= u {
                self.unreusable_from = None;
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.truncate(0)
    }

    fn check_room(&self, n: usize) -> Result<()> {
        if self.tokens.len() + n > self.opts.ctx_len {
            return Err(EngineError::InvalidArgument(format!(
                "{} positions plus {n} exceed the context of {}",
                self.tokens.len(),
                self.opts.ctx_len
            )));
        }
        Ok(())
    }

    /// One pass over `toks` at the next positions. The greedy tokens land in `self.out_tok`.
    fn pass(&mut self, toks: &[u32], head: GlmHead) -> Result<usize> {
        self.check_room(toks.len())?;
        let n = self.ctx.forward(toks, head, &mut self.out_tok, &mut self.out_val)?;
        self.tokens.extend_from_slice(toks);
        Ok(n)
    }

    /// Runs `tokens` in passes of up to `max_tok` and returns the greedy token after the last
    /// one. With a drafter, every position's context is injected as well.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prefill needs at least one token".into()));
        }
        let n_chunks = tokens.len().div_ceil(self.opts.max_tok);
        for (i, chunk) in tokens.chunks(self.opts.max_tok).enumerate() {
            let head = if i + 1 == n_chunks { GlmHead::Last } else { GlmHead::None };
            self.pass(chunk, head)?;
            if let Some(d) = &mut self.drafter {
                d.dfl.inject(chunk.len() as u32)?;
            }
        }
        Ok(self.out_tok[0])
    }

    /// Runs one token and returns the greedy next token.
    pub fn step(&mut self, token: u32) -> Result<u32> {
        self.pass(&[token], GlmHead::All)?;
        if let Some(d) = &mut self.drafter {
            d.dfl.inject(1)?;
        }
        Ok(self.out_tok[0])
    }

    /// Runs `window` in one pass and returns the greedy token after each of its tokens. The
    /// positions stay committed (in the drafter context too); use [`Self::truncate`] to drop
    /// rejected ones.
    pub fn forward_window(&mut self, window: &[u32]) -> Result<Vec<u32>> {
        let n = self.pass(window, GlmHead::All)?;
        if let Some(d) = &mut self.drafter {
            d.dfl.inject(window.len() as u32)?;
        }
        Ok(self.out_tok[..n].to_vec())
    }

    /// Runs a draft tree at the next positions and returns the greedy token after each of its
    /// tokens. `tokens[0]` is the root (the next position) and `parent[i] < i` the parent of
    /// token `i`; a token stands one position after its parent and attends to the committed
    /// positions and its own ancestors, so it gets the bits plain decoding along its path
    /// gives. Nothing is committed until [`Self::commit_tree`]; any other pass drops the tree.
    pub fn forward_tree(&mut self, tokens: &[u32], parent: &[u8]) -> Result<Vec<u32>> {
        self.check_room(1)?;
        self.ctx.forward_tree(tokens, parent, &mut self.out_tok, &mut self.out_val)?;
        self.tree_tokens.clear();
        self.tree_tokens.extend_from_slice(tokens);
        Ok(self.out_tok[..tokens.len()].to_vec())
    }

    /// Commits a root path of the last tree pass: `keep[0] == 0` and every entry is a child of
    /// the one before. Its tokens become the next positions (in the drafter context too).
    pub fn commit_tree(&mut self, keep: &[u32]) -> Result<()> {
        if keep.iter().any(|&i| i as usize >= self.tree_tokens.len()) {
            return Err(EngineError::InvalidArgument("commit_tree: no such token in the last tree pass".into()));
        }
        self.ctx.tree_commit(keep)?;
        for &i in keep {
            self.tokens.push(self.tree_tokens[i as usize]);
        }
        self.tree_tokens.clear();
        if let Some(d) = &mut self.drafter {
            d.dfl.inject(keep.len() as u32)?;
        }
        Ok(())
    }

    /// Logits (after scale and soft cap) of pass token `tok` of the last pass.
    pub fn last_logits(&self, tok: usize) -> Result<Vec<f32>> {
        Ok(self.ctx.logits(tok as u32)?)
    }

    /// Final normalized hidden state of pass token `tok` of the last pass.
    pub fn last_hidden(&self, tok: usize) -> Result<Vec<f32>> {
        Ok(self.ctx.hidden(tok as u32)?)
    }

    /// Tap rows (one per tap layer) of pass token `tok` of the last pass.
    pub fn last_taps(&self, tok: usize) -> Result<Vec<Vec<f32>>> {
        let d = self.config.hidden_size;
        Ok(self.ctx.taps(tok as u32)?.chunks(d).map(<[f32]>::to_vec).collect())
    }

    /// Drafts up to `k` tokens after `anchor` from the current context.
    pub fn draft(&mut self, anchor: u32, k: usize, p_min: f32) -> Result<(Vec<u32>, Vec<f32>)> {
        let k = k.min(self.max_draft());
        let d = self
            .drafter
            .as_mut()
            .ok_or_else(|| EngineError::InvalidArgument("no drafter is loaded".into()))?;
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut tok = [0u32; GLM_MAX_BLOCK];
        let mut conf = [0.0f32; GLM_MAX_BLOCK];
        let n = d.dfl.draft(anchor, k as u32 + 1, p_min, &mut tok, &mut conf)?;
        Ok((tok[..n].to_vec(), conf[..n].to_vec()))
    }

    /// Candidates and selector scores of block slot `slot` (1 or later) of the last draft.
    pub fn last_draft_lattice(&self, slot: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let d = self
            .drafter
            .as_ref()
            .ok_or_else(|| EngineError::InvalidArgument("no drafter is loaded".into()))?;
        Ok((d.dfl.candidates(slot as u32)?, d.dfl.scores(slot as u32)?))
    }

    /// Final hidden state of block slot `slot` of the last draft.
    pub fn last_draft_hidden(&self, slot: usize) -> Result<Vec<f32>> {
        let d = self
            .drafter
            .as_ref()
            .ok_or_else(|| EngineError::InvalidArgument("no drafter is loaded".into()))?;
        Ok(d.dfl.hidden(slot as u32)?)
    }

    /// Greedy generation one token per pass. Emits up to `max_new` tokens, the stop token
    /// included, and calls `on_token` for each.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        mut on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        let mut stats = GlimmerRunStats { prompt_tokens: prompt.len(), ..Default::default() };
        let t0 = Instant::now();
        let mut next = self.prefill(prompt)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(max_new);
        let t1 = Instant::now();
        while out.len() < max_new {
            out.push(next);
            on_token(next);
            if stop_ids.contains(&next) || out.len() >= max_new {
                break;
            }
            next = self.step(next)?;
            stats.spec.plain_steps += 1;
        }
        stats.decode_secs = t1.elapsed().as_secs_f64();
        stats.target_secs = stats.decode_secs;
        stats.generated = out.len();
        Ok((out, stats))
    }

    /// Greedy generation with DFlash-2 drafts of up to `n_draft` tokens. The target checks
    /// each draft in one pass and keeps its longest matching prefix, so the output is the
    /// output of [`Self::generate_greedy`]. `edit_draft(step, draft)` may rewrite a draft before
    /// it is checked (tests use it).
    ///
    /// While whole blocks are being accepted, a step also appends lookup tokens
    /// ([`GlimmerCudaOptions::lookup`]) after the block. The extension grows through
    /// [`LOOKUP_STEPS`] while it is accepted whole and shrinks when most of it is rejected.
    /// A step without an extension checks a tree of [`GlimmerCudaOptions::tree_nodes`] lattice
    /// nodes instead of the drafter's chain; `edit_draft` does not see or change a tree.
    pub fn generate_dflash2_with(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        n_draft: usize,
        p_min: f32,
        mut edit_draft: impl FnMut(usize, &mut Vec<u32>),
        mut on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        if self.drafter.is_none() {
            return Err(EngineError::InvalidArgument("no drafter is loaded".into()));
        }
        let n_draft = n_draft.min(self.max_draft());
        let mut stats = GlimmerRunStats { prompt_tokens: prompt.len(), ..Default::default() };
        stats.spec.hist = vec![0; n_draft + 1];
        let t0 = Instant::now();
        let mut anchor = self.prefill(prompt)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(max_new);
        if max_new == 0 {
            return Ok((out, stats));
        }
        let t1 = Instant::now();
        out.push(anchor);
        on_token(anchor);
        let mut window = Vec::with_capacity(GLM_MAX_BLOCK);
        let lookup_max = self.opts.lookup.min(self.opts.max_tok.saturating_sub(n_draft + 1));
        let mut lookup_level = 0usize;
        let mut text: Vec<u32> = Vec::new();
        let tree_nodes = self.opts.tree_nodes;
        let (mut tree_cand, mut tree_scores) = (Vec::new(), Vec::new());
        let mut tree_parent: Vec<u8> = Vec::new();
        let mut tree_keep: Vec<u32> = Vec::new();
        while !stop_ids.contains(&anchor) && out.len() < max_new {
            let k = n_draft.min(max_new - out.len() - 1);
            let mut draft = Vec::new();
            let mut n_block = 0usize;
            if k > 0 {
                let td = Instant::now();
                draft = self.draft(anchor, k, p_min)?.0;
                stats.draft_secs += td.elapsed().as_secs_f64();
                edit_draft(stats.spec.steps, &mut draft);
                draft.truncate(k);
                n_block = draft.len();
                // Room after the block: tokens still wanted, and context positions.
                let room = (max_new - out.len() - 1 - n_block)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1 + n_block));
                let strong = self.opts.lookup_strong_match;
                if lookup_max.min(room) > 0 && n_block == n_draft && n_draft > 0 && (lookup_level > 0 || strong > 0) {
                    text.clear();
                    text.extend_from_slice(&self.tokens);
                    text.push(anchor);
                    text.extend_from_slice(&draft);
                    let upper = LOOKUP_STEPS[lookup_level.max(self.opts.lookup_strong_level)].min(lookup_max).min(room);
                    let (mut more, matched) = lookup_continuation(&text, self.opts.lookup_min_match, upper);
                    let level = if strong > 0 && matched >= strong {
                        lookup_level.max(self.opts.lookup_strong_level)
                    } else {
                        lookup_level
                    };
                    more.truncate(LOOKUP_STEPS[level].min(lookup_max).min(room));
                    stats.lookup_drafted += more.len();
                    draft.extend_from_slice(&more);
                }
                stats.spec.steps += 1;
                stats.spec.drafted += draft.len();
                stats.pass_tokens += 1 + draft.len();
            } else {
                stats.spec.plain_steps += 1;
            }

            let mut use_tree = tree_nodes > 0
                && n_block > 0
                && draft.len() == n_block
                && self.tokens.len() + 1 + n_block <= self.opts.ctx_len;
            let (mut nodes, mut parents) = (Vec::new(), Vec::new());
            if use_tree {
                let d = self.drafter.as_ref().expect("checked above");
                d.dfl.lattice(n_block, &mut tree_cand, &mut tree_scores)?;
                (nodes, parents) = draft_tree(&tree_cand, &tree_scores, d.config.selector_top_k, n_block, tree_nodes);
                // A tree that is one chain of the block's length goes as a plain window, which
                // is the cheaper pass.
                if nodes.len() == draft.len() && parents.iter().enumerate().all(|(i, &p)| p as usize == i) {
                    draft.copy_from_slice(&nodes);
                    use_tree = false;
                }
            }
            let mut emitted = 0usize;
            let mut accepted = 0usize;
            let pos0 = self.tokens.len();
            if use_tree {
                // The chain was counted above; the tree replaces it.
                stats.spec.drafted += nodes.len();
                stats.spec.drafted -= draft.len();
                stats.pass_tokens += nodes.len();
                stats.pass_tokens -= draft.len();
                window.clear();
                window.push(anchor);
                window.extend_from_slice(&nodes);
                tree_parent.clear();
                tree_parent.push(0);
                tree_parent.extend_from_slice(&parents);
                let tt = Instant::now();
                self.ctx.forward_tree(&window, &tree_parent, &mut self.out_tok, &mut self.out_val)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                // Walk down from the anchor while the target's token is a child.
                tree_keep.clear();
                tree_keep.push(0);
                let mut cur = 0usize;
                loop {
                    let g = self.out_tok[cur];
                    out.push(g);
                    on_token(g);
                    emitted += 1;
                    if stop_ids.contains(&g) || out.len() >= max_new {
                        break;
                    }
                    match (1..window.len()).find(|&i| tree_parent[i] as usize == cur && window[i] == g) {
                        Some(i) => {
                            cur = i;
                            tree_keep.push(i as u32);
                            accepted += 1;
                        }
                        None => break,
                    }
                }
                self.ctx.tree_commit(&tree_keep)?;
                for &i in &tree_keep {
                    self.tokens.push(window[i as usize]);
                }
                if let Some(d) = &mut self.drafter {
                    d.dfl.inject(emitted as u32)?;
                }
            } else {
                window.clear();
                window.push(anchor);
                window.extend_from_slice(&draft);
                let tt = Instant::now();
                let n = self.pass(&window, GlmHead::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                debug_assert_eq!(n, window.len());

                // The target's token after window[j] is valid while every draft before it matched.
                for j in 0..window.len() {
                    let g = self.out_tok[j];
                    out.push(g);
                    on_token(g);
                    emitted += 1;
                    let hit = j < draft.len() && g == draft[j];
                    if hit {
                        accepted += 1;
                    }
                    if !hit || stop_ids.contains(&g) || out.len() >= max_new {
                        break;
                    }
                }
            }
            if k > 0 {
                stats.spec.accepted += accepted;
                stats.spec.hist[accepted.min(n_draft)] += 1;
                let n_more = draft.len() - n_block;
                let more_hits = accepted.saturating_sub(n_block);
                stats.lookup_accepted += more_hits;
                if n_block < n_draft || accepted < n_block {
                    // The block itself was cut short or missed: this is not copied text.
                    lookup_level = lookup_level.saturating_sub(1);
                } else if n_more == 0 {
                    lookup_level = lookup_level.max(1);
                } else if more_hits == n_more {
                    // The level the extension was sized by may be the strong-match one.
                    let used = LOOKUP_STEPS.iter().position(|&s| s >= n_more).unwrap_or(LOOKUP_STEPS.len() - 1);
                    lookup_level = (used.max(lookup_level) + self.opts.lookup_ramp).min(LOOKUP_STEPS.len() - 1);
                } else if more_hits < n_more / 2 {
                    lookup_level = lookup_level.saturating_sub(1).max(1);
                }
            }
            if !use_tree {
                // Keep the anchor and the drafts that produced the emitted tokens.
                self.ctx.truncate((pos0 + emitted) as u32)?;
                self.tokens.truncate(pos0 + emitted);
                if let Some(d) = &mut self.drafter {
                    d.dfl.inject(emitted as u32)?;
                }
            }
            debug_assert_eq!(self.tokens.len(), pos0 + emitted);
            anchor = out[out.len() - 1];
        }
        stats.decode_secs = t1.elapsed().as_secs_f64();
        stats.generated = out.len();
        Ok((out, stats))
    }

    /// [`Self::generate_dflash2_with`] without draft edits.
    pub fn generate_dflash2(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        n_draft: usize,
        p_min: f32,
        on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.generate_dflash2_with(prompt, max_new, stop_ids, n_draft, p_min, |_, _| {}, on_token)
    }

    /// Builds per-chunk embedding override buffers when `images` overlaps `[chunk_start, chunk_end)`.
    fn build_chunk_override(
        d: usize,
        chunk_start: usize,
        chunk_len: usize,
        images: &[GlimmerImageSpan],
        ovr_buf: &mut Vec<f32>,
        ovr_mask: &mut Vec<u8>,
    ) -> Result<bool> {
        let chunk_end = chunk_start + chunk_len;
        let has_overlap = images.iter().any(|sp| {
            let sp_end = sp.token_offset + sp.n_tokens;
            sp.token_offset < chunk_end && sp_end > chunk_start
        });
        if !has_overlap {
            return Ok(false);
        }
        ovr_buf.clear();
        ovr_buf.resize(chunk_len * d, 0.0);
        ovr_mask.clear();
        ovr_mask.resize(chunk_len, 0);
        for sp in images {
            if sp.embeds.len() != sp.n_tokens * d {
                return Err(EngineError::InvalidArgument(format!(
                    "image embedding span length {} != {} * {d}",
                    sp.embeds.len(),
                    sp.n_tokens
                )));
            }
            let sp_end = sp.token_offset + sp.n_tokens;
            let ov_start = sp.token_offset.max(chunk_start);
            let ov_end = sp_end.min(chunk_end);
            if ov_start >= ov_end {
                continue;
            }
            let ov_n = ov_end - ov_start;
            let src_tok0 = ov_start - sp.token_offset;
            let dst_tok0 = ov_start - chunk_start;
            ovr_buf[dst_tok0 * d..(dst_tok0 + ov_n) * d]
                .copy_from_slice(&sp.embeds[src_tok0 * d..(src_tok0 + ov_n) * d]);
            for m in &mut ovr_mask[dst_tok0..dst_tok0 + ov_n] {
                *m = 1;
            }
        }
        Ok(true)
    }

    /// Prefills `suffix` starting at `base_offset` of the full prompt on Slot 0, applying any
    /// overlapping multimodal image embedding overrides and injecting tap rows into DFlash-2.
    pub fn prefill_with_images(
        &mut self,
        suffix: &[u32],
        base_offset: usize,
        images: &[GlimmerImageSpan],
    ) -> Result<u32> {
        if suffix.is_empty() {
            return Err(EngineError::InvalidArgument(
                "prefill needs at least one token".into(),
            ));
        }
        self.check_room(suffix.len())?;
        let d = self.config.hidden_size;
        let n_chunks = suffix.len().div_ceil(self.opts.max_tok);
        let mut cursor = base_offset;
        for (i, chunk) in suffix.chunks(self.opts.max_tok).enumerate() {
            let head = if i + 1 == n_chunks {
                GlmHead::Last
            } else {
                GlmHead::None
            };
            let has_ovr = Self::build_chunk_override(
                d,
                cursor,
                chunk.len(),
                images,
                &mut self.ovr_buf,
                &mut self.ovr_mask,
            )?;
            let ovr = if has_ovr {
                Some((self.ovr_buf.as_slice(), self.ovr_mask.as_slice()))
            } else {
                None
            };
            self.ctx
                .forward_slot(0, chunk, ovr, head, &mut self.out_tok, &mut self.out_val)?;
            self.tokens.extend_from_slice(chunk);
            if let Some(dfl) = &mut self.drafter {
                dfl.dfl.inject(chunk.len() as u32)?;
            }
            cursor += chunk.len();
        }
        if let Some(min_img) = images.iter().map(|s| s.token_offset).min() {
            self.unreusable_from = Some(
                self.unreusable_from
                    .map_or(min_img, |prev| prev.min(min_img)),
            );
        }
        Ok(self.out_tok[0])
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        sampling: SamplingParams,
        n_draft: usize,
        reuse_prefix: bool,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, GlimmerRunStats, StopReason)> {
        self.generate_stream_with_images(
            prompt,
            &[],
            max_new,
            stop_ids,
            sampling,
            n_draft,
            reuse_prefix,
            on_token,
        )
    }

    /// Streaming server generation supporting multimodal image spans, prefix KV cache reuse
    /// (automatically bounded before any image span), cancellable callbacks, greedy DFlash-2
    /// draft-tree + copy-lookup decoding, and exact non-greedy stochastic verification.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_with_images(
        &mut self,
        prompt: &[u32],
        images: &[GlimmerImageSpan],
        max_new: usize,
        stop_ids: &[u32],
        sampling: SamplingParams,
        n_draft: usize,
        reuse_prefix: bool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, GlimmerRunStats, StopReason)> {
        if prompt.is_empty() {
            return Err(EngineError::InvalidArgument("prompt cannot be empty".into()));
        }
        if prompt.len() + max_new + 16 > self.opts.ctx_len {
            return Err(EngineError::InvalidArgument(format!(
                "prompt ({}) + max_tokens ({max_new}) + block headroom exceeds context ({})",
                prompt.len(),
                self.opts.ctx_len
            )));
        }

        let first_img_off = images
            .iter()
            .map(|s| s.token_offset)
            .min()
            .unwrap_or(usize::MAX);
        let reuse_cap = self
            .unreusable_from
            .unwrap_or(usize::MAX)
            .min(first_img_off)
            .min(prompt.len().saturating_sub(1));

        let common = if reuse_prefix && !self.tokens.is_empty() {
            self.tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(reuse_cap)
        } else {
            0
        };
        if common > 0 {
            self.truncate(common)?;
        } else {
            self.reset()?;
        }
        let suffix = &prompt[common..];

        let is_greedy = sampling.is_greedy();
        let mut sampler = Sampler::new(sampling);
        let use_dflash = self.drafter.is_some() && n_draft > 0;
        let n_draft = if use_dflash { n_draft.min(self.max_draft()) } else { 0 };

        let mut stats = GlimmerRunStats { prompt_tokens: prompt.len(), ..Default::default() };
        if n_draft > 0 {
            stats.spec.hist = vec![0; n_draft + 1];
        }

        let t0 = Instant::now();
        let greedy_first = if images.is_empty() {
            self.prefill(suffix)?
        } else {
            self.prefill_with_images(suffix, common, images)?
        };
        let mut anchor = if is_greedy {
            greedy_first
        } else {
            let last_chunk_len = suffix
                .chunks(self.opts.max_tok)
                .next_back()
                .map_or(1, <[u32]>::len);
            let logits = self.ctx.logits((last_chunk_len - 1) as u32)?;
            sampler.sample_with_history(&logits, &self.tokens)
        };
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut out = Vec::with_capacity(max_new);
        if max_new == 0 {
            return Ok((out, stats, StopReason::Length));
        }
        if stop_ids.contains(&anchor) {
            return Ok((out, stats, StopReason::Eos));
        }

        let t1 = Instant::now();
        out.push(anchor);
        if !on_token(anchor) {
            stats.decode_secs = t1.elapsed().as_secs_f64();
            stats.generated = out.len();
            return Ok((out, stats, StopReason::Stop));
        }
        if out.len() >= max_new {
            stats.decode_secs = t1.elapsed().as_secs_f64();
            stats.generated = out.len();
            return Ok((out, stats, StopReason::Length));
        }

        if n_draft == 0 {
            let mut stop_reason = StopReason::Length;
            while out.len() < max_new {
                let greedy_next = self.step(anchor)?;
                stats.spec.plain_steps += 1;
                anchor = if is_greedy {
                    greedy_next
                } else {
                    let logits = self.ctx.logits(0)?;
                    sampler.sample_with_history(&logits, &self.tokens)
                };
                if stop_ids.contains(&anchor) {
                    stop_reason = StopReason::Eos;
                    break;
                }
                out.push(anchor);
                if !on_token(anchor) {
                    stop_reason = StopReason::Stop;
                    break;
                }
            }
            stats.decode_secs = t1.elapsed().as_secs_f64();
            stats.target_secs = stats.decode_secs;
            stats.generated = out.len();
            return Ok((out, stats, stop_reason));
        }

        let mut window = Vec::with_capacity(GLM_MAX_BLOCK);
        let lookup_max = self.opts.lookup.min(self.opts.max_tok.saturating_sub(n_draft + 1));
        let mut lookup_level = 0usize;
        let mut text: Vec<u32> = Vec::new();
        let mut hist_scratch: Vec<u32> = Vec::new();
        let tree_nodes = self.opts.tree_nodes;
        let (mut tree_cand, mut tree_scores) = (Vec::new(), Vec::new());
        let mut tree_parent: Vec<u8> = Vec::new();
        let mut tree_keep: Vec<u32> = Vec::new();
        let mut stop_reason = StopReason::Length;
        let mut finished = false;

        while !finished && out.len() < max_new {
            let k = n_draft.min(max_new - out.len() - 1);
            let mut draft = Vec::new();
            let mut n_block = 0usize;
            if k > 0 {
                let td = Instant::now();
                draft = self.draft(anchor, k, 0.0)?.0;
                stats.draft_secs += td.elapsed().as_secs_f64();
                draft.truncate(k);
                n_block = draft.len();
                let room = (max_new - out.len() - 1 - n_block)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1 + n_block));
                let strong = self.opts.lookup_strong_match;
                if lookup_max.min(room) > 0 && n_block == n_draft && n_draft > 0 && (lookup_level > 0 || strong > 0) {
                    text.clear();
                    text.extend_from_slice(&self.tokens);
                    text.push(anchor);
                    text.extend_from_slice(&draft);
                    let upper = LOOKUP_STEPS[lookup_level.max(self.opts.lookup_strong_level)].min(lookup_max).min(room);
                    let (mut more, matched) = lookup_continuation(&text, self.opts.lookup_min_match, upper);
                    let level = if strong > 0 && matched >= strong {
                        lookup_level.max(self.opts.lookup_strong_level)
                    } else {
                        lookup_level
                    };
                    more.truncate(LOOKUP_STEPS[level].min(lookup_max).min(room));
                    stats.lookup_drafted += more.len();
                    draft.extend_from_slice(&more);
                }
                stats.spec.steps += 1;
                stats.spec.drafted += draft.len();
                stats.pass_tokens += 1 + draft.len();
            } else {
                stats.spec.plain_steps += 1;
            }

            let mut use_tree = tree_nodes > 0
                && n_block > 0
                && draft.len() == n_block
                && self.tokens.len() + 1 + n_block <= self.opts.ctx_len;
            let (mut nodes, mut parents) = (Vec::new(), Vec::new());
            if use_tree {
                let d = self.drafter.as_ref().expect("checked above");
                d.dfl.lattice(n_block, &mut tree_cand, &mut tree_scores)?;
                (nodes, parents) = draft_tree(&tree_cand, &tree_scores, d.config.selector_top_k, n_block, tree_nodes);
                if nodes.len() == draft.len() && parents.iter().enumerate().all(|(i, &p)| p as usize == i) {
                    draft.copy_from_slice(&nodes);
                    use_tree = false;
                }
            }

            let mut accepted = 0usize;
            let pos0 = self.tokens.len();
            if use_tree {
                stats.spec.drafted += nodes.len();
                stats.spec.drafted -= draft.len();
                stats.pass_tokens += nodes.len();
                stats.pass_tokens -= draft.len();
                window.clear();
                window.push(anchor);
                window.extend_from_slice(&nodes);
                tree_parent.clear();
                tree_parent.push(0);
                tree_parent.extend_from_slice(&parents);
                let tt = Instant::now();
                self.ctx.forward_tree(&window, &tree_parent, &mut self.out_tok, &mut self.out_val)?;
                stats.target_secs += tt.elapsed().as_secs_f64();

                tree_keep.clear();
                tree_keep.push(0);
                let mut cur = 0usize;
                loop {
                    let g = if is_greedy {
                        self.out_tok[cur]
                    } else {
                        let logits = self.ctx.logits(cur as u32)?;
                        hist_scratch.clear();
                        hist_scratch.extend_from_slice(&self.tokens);
                        for &idx in &tree_keep {
                            hist_scratch.push(window[idx as usize]);
                        }
                        sampler.sample_with_history(&logits, &hist_scratch)
                    };
                    if stop_ids.contains(&g) {
                        stop_reason = StopReason::Eos;
                        finished = true;
                        break;
                    }
                    out.push(g);
                    if !on_token(g) {
                        stop_reason = StopReason::Stop;
                        finished = true;
                        break;
                    }
                    if out.len() >= max_new {
                        stop_reason = StopReason::Length;
                        finished = true;
                        break;
                    }
                    match (1..window.len()).find(|&i| tree_parent[i] as usize == cur && window[i] == g) {
                        Some(i) => {
                            cur = i;
                            tree_keep.push(i as u32);
                            accepted += 1;
                        }
                        None => break,
                    }
                }
                self.ctx.tree_commit(&tree_keep)?;
                for &i in &tree_keep {
                    self.tokens.push(window[i as usize]);
                }
                if let Some(d) = &mut self.drafter {
                    d.dfl.inject(tree_keep.len() as u32)?;
                }
            } else {
                window.clear();
                window.push(anchor);
                window.extend_from_slice(&draft);
                let tt = Instant::now();
                let n = self.pass(&window, GlmHead::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                debug_assert_eq!(n, window.len());

                for j in 0..window.len() {
                    let g = if is_greedy {
                        self.out_tok[j]
                    } else {
                        let logits = self.ctx.logits(j as u32)?;
                        // `self.pass(&window)` appended `window` to `self.tokens` starting at `pos0`,
                        // so `self.tokens[..pos0 + j + 1]` is the exact prefix entering slot `j`.
                        sampler.sample_with_history(&logits, &self.tokens[..pos0 + j + 1])
                    };
                    if stop_ids.contains(&g) {
                        stop_reason = StopReason::Eos;
                        finished = true;
                        break;
                    }
                    out.push(g);
                    if !on_token(g) {
                        stop_reason = StopReason::Stop;
                        finished = true;
                        break;
                    }
                    let hit = j < draft.len() && g == draft[j];
                    if hit {
                        accepted += 1;
                    }
                    if out.len() >= max_new {
                        stop_reason = StopReason::Length;
                        finished = true;
                        break;
                    }
                    if !hit {
                        break;
                    }
                }
                let committed = 1 + accepted;
                self.ctx.truncate((pos0 + committed) as u32)?;
                self.tokens.truncate(pos0 + committed);
                if let Some(d) = &mut self.drafter {
                    d.dfl.inject(committed as u32)?;
                }
            }

            if k > 0 {
                stats.spec.accepted += accepted;
                stats.spec.hist[accepted.min(n_draft)] += 1;
                let n_more = draft.len() - n_block;
                let more_hits = accepted.saturating_sub(n_block);
                stats.lookup_accepted += more_hits;
                if n_block < n_draft || accepted < n_block {
                    lookup_level = lookup_level.saturating_sub(1);
                } else if n_more == 0 {
                    lookup_level = lookup_level.max(1);
                } else if more_hits == n_more {
                    let used = LOOKUP_STEPS.iter().position(|&s| s >= n_more).unwrap_or(LOOKUP_STEPS.len() - 1);
                    lookup_level = (used.max(lookup_level) + self.opts.lookup_ramp).min(LOOKUP_STEPS.len() - 1);
                } else if more_hits < n_more / 2 {
                    lookup_level = lookup_level.saturating_sub(1).max(1);
                }
            }
            anchor = out[out.len() - 1];
        }
        stats.decode_secs = t1.elapsed().as_secs_f64();
        stats.generated = out.len();
        Ok((out, stats, stop_reason))
    }

    // ---- Multi-slot Paged Continuous Batching primitives ----

    /// Clears Slot 0's single-stream prefix cache and DFlash-2 context before/after multi-slot
    /// batched execution touches Slot 0.
    pub fn invalidate_single_stream_cache(&mut self) -> Result<()> {
        if let Some(d) = &mut self.drafter {
            d.dfl.truncate(0)?;
        }
        self.tokens.clear();
        self.unreusable_from = None;
        self.tree_tokens.clear();
        Ok(())
    }

    /// Resets `slot` to length 0 and returns all its global KV pages to the shared free pool.
    pub fn reset_slot(&mut self, slot: u32) -> Result<()> {
        if slot == 0 {
            self.invalidate_single_stream_cache()?;
        }
        self.ctx.truncate_slot(slot, 0)?;
        Ok(())
    }

    pub fn slot_seq_len(&self, slot: u32) -> Result<u32> {
        Ok(self.ctx.seq_len_slot(slot)?)
    }

    /// Runs one prefill chunk (`<= max_tok` tokens) on `slot` starting at `offset` in `prompt`.
    /// Returns `(new_offset, Some(first_token))` when `new_offset == prompt.len()`.
    pub fn prefill_slot_chunk(
        &mut self,
        slot: u32,
        prompt: &[u32],
        offset: usize,
        images: &[GlimmerImageSpan],
    ) -> Result<(usize, Option<u32>)> {
        self.prefill_slot_chunk_sampled(slot, prompt, offset, images, None)
    }

    /// Like [`Self::prefill_slot_chunk`], with optional GPU-resident stochastic sampling on the final chunk.
    pub fn prefill_slot_chunk_sampled(
        &mut self,
        slot: u32,
        prompt: &[u32],
        offset: usize,
        images: &[GlimmerImageSpan],
        sample_last: Option<&GlmSampleParam>,
    ) -> Result<(usize, Option<u32>)> {
        if prompt.is_empty() || offset >= prompt.len() {
            return Err(EngineError::InvalidArgument(
                "invalid prefill_slot_chunk range".into(),
            ));
        }
        if slot == 0 && !self.tokens.is_empty() {
            self.invalidate_single_stream_cache()?;
        }
        let end = (offset + self.opts.max_tok).min(prompt.len());
        let chunk = &prompt[offset..end];
        let is_last = end == prompt.len();
        let head = if is_last { GlmHead::Last } else { GlmHead::None };
        let d = self.config.hidden_size;
        let has_ovr = Self::build_chunk_override(
            d,
            offset,
            chunk.len(),
            images,
            &mut self.ovr_buf,
            &mut self.ovr_mask,
        )?;
        let ovr = if has_ovr {
            Some((self.ovr_buf.as_slice(), self.ovr_mask.as_slice()))
        } else {
            None
        };
        self.ctx.forward_slot_sampled(
            slot,
            chunk,
            ovr,
            head,
            if is_last { sample_last } else { None },
            &mut self.out_tok,
            &mut self.out_val,
        )?;
        Ok((end, if is_last { Some(self.out_tok[0]) } else { None }))
    }

    /// Reads logits (with scale and softcap applied) of pass token `tok` from the last pass.
    pub fn read_last_logits_into(&self, tok: u32, out: &mut Vec<f32>) -> Result<()> {
        Ok(self.ctx.logits_into(tok, out)?)
    }

    /// Advances `slots.len()` active sequence slots by 1 decode token in a single batched pass.
    pub fn step_batch(
        &mut self,
        slots: &[u32],
        tokens: &[u32],
        out_greedy: &mut Vec<u32>,
    ) -> Result<()> {
        self.step_batch_sampled(slots, tokens, None, out_greedy)
    }

    /// Advances `slots.len()` active sequence slots by 1 decode token with optional GPU-resident sampling.
    pub fn step_batch_sampled(
        &mut self,
        slots: &[u32],
        tokens: &[u32],
        sample_params: Option<&[GlmSampleParam]>,
        out_toks: &mut Vec<u32>,
    ) -> Result<()> {
        if slots.contains(&0) && !self.tokens.is_empty() {
            self.invalidate_single_stream_cache()?;
        }
        self.ctx.step_batch_sampled(
            slots,
            tokens,
            sample_params,
            &mut self.out_tok,
            &mut self.out_val,
        )?;
        out_toks.clear();
        out_toks.extend_from_slice(&self.out_tok[..slots.len()]);
        Ok(())
    }
}
