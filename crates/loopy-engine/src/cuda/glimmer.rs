//! Muse Glimmer on CUDA: greedy decode, prefill in passes of up to 512 tokens, and DFlash-2
//! speculative decoding.
//!
//! The device side (`loopy_cuda::glimmer`) owns the weights, KV caches and launch graphs. This
//! module repacks the GGUF tensors into the device layouts, uploads them and drives passes.
//! A pass gives every token the same bits whether it runs alone, inside a draft check or in a
//! prefill pass, so speculative output is the plain greedy output.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{DFlash2Config, DSparkSpecStats, GlimmerActQuant, GlimmerConfig, Sampler, SamplingParams};
use loopy_cuda::glimmer::{
    GLM_LORA_ATTN_GATE, GLM_LORA_ATTN_K, GLM_LORA_ATTN_O, GLM_LORA_ATTN_Q, GLM_LORA_ATTN_V,
    GLM_LORA_FFN_DOWN, GLM_LORA_FFN_GATE, GLM_LORA_FFN_UP, GLM_LORA_HEAD, GLM_MAX_DECIDE_LABELS,
    GLM_MAX_LABEL_VARS, GLM_MAX_LORA_RANK, GLM_MAX_LORAS, GLM_MAX_SLOTS, GLM_MAX_TREE, GlmContext,
    GlmDecideResult, GlmDecideSpec, GlmDesc, GlmDflDesc, GlmDrafter, GlmHead, GlmSampleParam,
    GLM_DFL_BF16_ATTN_CONV_PROJ, GLM_DFL_BF16_FFN_CONV_PROJ, GLM_DFL_BF16_SEL_HIDDEN,
    GLM_DFL_BF16_SEL_NEXT, GLM_DFL_BF16_SEL_PREV, GLM_DFL_F32_ATTN_CONV_BASE,
    GLM_DFL_F32_ATTN_NORM, GLM_DFL_F32_ENC_NORM, GLM_DFL_F32_FFN_CONV_BASE,
    GLM_DFL_F32_FFN_NORM, GLM_DFL_F32_K_NORM, GLM_DFL_F32_OUT_NORM, GLM_DFL_F32_Q_NORM,
    GLM_DFL_MAT_DOWN, GLM_DFL_MAT_FC, GLM_DFL_MAT_GU, GLM_DFL_MAT_KV_ALL, GLM_DFL_MAT_O,
    GLM_DFL_MAT_QKV, GLM_FLAG_FAST_PREFILL, GLM_FLAG_FP8_KV, GLM_FLAG_GRAPH, GLM_FLAG_MEGA_POOL,
    GLM_FLAG_NVFP4, GLM_FLAG_NVFP4_KV, GLM_FLAG_PAGED_SWA, GLM_FLAG_PDL, GLM_FLAG_Q4_KV,
    GLM_MAT_DOWN, GLM_MAT_GU, GLM_MAT_HEAD, GLM_MAT_O, GLM_MAT_QKVG, GLM_MAX_BLOCK, GLM_MAX_TAPS,
    GLM_MAX_TOK, GLM_MAX_TOPK, GLM_PAGE_TOKENS, GLM_VEC_ATTN_NORM, GLM_VEC_CVEC, GLM_VEC_FFN_NORM,
    GLM_VEC_K_NORM, GLM_VEC_OUT_NORM, GLM_VEC_POST_ATTN, GLM_VEC_POST_FFN, GLM_VEC_Q_NORM,
};
use loopy_cuda::glimmer_layout::{
    pack_g256_embedding, pack_g256_tiles, pack_g64_4b_embedding, pack_g64_mixed_tiles,
    pack_nvfp4_tiles, slice_ggml_cols, G256Error, G256Part, MixedPart, Nvfp4Part,
};
use loopy_gguf::{dequantize_tensor_to_f32, GgmlType, GgufFile};

use crate::cuda::glimmer_vision::CudaGlimmerVision;
use crate::error::{EngineError, Result};
use crate::glimmer_mm::{GlimmerImageSpan, GlimmerRawImage};
use crate::glimmer_spec::{
    allocate_dspark_verify_lengths, build_drafter_shortlist, chain_two_block_draft_tree,
    choose_dspark_verify_bucket, draft_tree_with_graft_and_sam, spine_cumulative_prob, SamLookup,
    DEFAULT_DRAFTER_SHORTLIST_LEN, DSPARK_DEFAULT_MIN_SURV_PROB, TWO_BLOCK_CHAIN_MIN_SPINE_PROB,
};
use crate::speculative::StopReason;

/// One hot-swappable GGUF LoRA adapter specification (`[name=]path.gguf[:scale]`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlimmerLoraSpec {
    pub name: String,
    pub path: PathBuf,
    pub default_scale: f32,
}

/// Parses `[name=]path/to/lora.gguf[:scale]` into a [`GlimmerLoraSpec`].
pub fn parse_glimmer_lora_spec(raw: &str) -> std::result::Result<GlimmerLoraSpec, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("LoRA specification cannot be empty".into());
    }
    let (head, default_scale) = match trimmed.rfind(':') {
        Some(pos) if pos > 1 => match trimmed[pos + 1..].trim().parse::<f32>() {
            Ok(sc) if sc.is_finite() => (&trimmed[..pos], sc),
            _ => (trimmed, 1.0),
        },
        _ => (trimmed, 1.0),
    };
    let (opt_name, path_str) = match head.find('=') {
        Some(eq) if eq > 0 && !head[..eq].contains('/') && !head[..eq].contains('\\') => {
            (Some(head[..eq].trim()), head[eq + 1..].trim())
        }
        _ => (None, head.trim()),
    };
    if path_str.is_empty() {
        return Err(format!("missing GGUF path in LoRA spec '{raw}'"));
    }
    let path = PathBuf::from(path_str);
    let name = match opt_name {
        Some(n) if !n.is_empty() => n.to_string(),
        _ => path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("cannot derive LoRA adapter name from '{path_str}'"))?
            .to_string(),
    };
    Ok(GlimmerLoraSpec {
        name,
        path,
        default_scale,
    })
}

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
    /// greedy chain. When [`Self::tree_auto`] is enabled (`from_env` default), native `NVFP4`
    /// checkpoints auto-select `47` (`M = 48`) while `G256`/`G64` checkpoints auto-select `15` (`M = 16`).
    pub tree_nodes: usize,
    /// When `true` and `LOOPY_GLIMMER_TREE` is unset, `CudaGlimmerEngine::load` selects the
    /// hardware-optimal `tree_nodes` (`47` for native `NVFP4`, `15` for `G256`/`G64`).
    pub tree_auto: bool,
    /// Dynamically select `M in {16, 32, 48}` (`15`, `31`, or `47` tree nodes) per speculative round
    /// from cumulative selector reach probability (`LOOPY_GLIMMER_ADAPTIVE_TREE=1`).
    pub adaptive_tree: bool,
    /// Lossless GPU-repacked subset Drafter LM Head size (`131,072` by default on `202,048`-vocab
    /// checkpoints, `0` disables). Target verification always uses the full vocabulary.
    pub drafter_shortlist: usize,
    /// Optional GGUF file containing per-layer refusal direction vectors (`direction.1` .. `direction.51`).
    pub cvec_path: Option<PathBuf>,
    /// Scale factor for orthogonal refusal-direction ablation (1.0 = full orthogonal projection, 0.0 = off).
    pub cvec_scale: f32,
    /// Optional multimodal vision projector GGUF (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`).
    pub mmproj_path: Option<PathBuf>,
    /// Stage the 50-layer ViT weights in pinned host RAM (`0 GiB` idle GPU VRAM) and stream
    /// 2 ping-pong layers at a time into borrowed prefill scratch VRAM on demand.
    pub vision_dynamic: bool,
    /// Store KV caches in 1-byte extended-range finite E4M3 (`kv8`, 2x capacity & bandwidth).
    pub fp8_kv: bool,
    /// KV cache bit-width (`4` = NVFP4/NF4_64 paged global KV + FP8 SWA ring, `8` = FP8 E4M3, `16` = FP16).
    pub kv_bits: u8,
    /// Unit-scale Block-16 `NVFP4` (`E2M1 + UE4M3`, `288 B/layer/tok`) Global KV layout when `kv_bits == 4`.
    /// `None` auto-enables `NVFP4` Global KV on Blackwell (`sm_120+`) and falls back to `NF4_64` on pre-Blackwell.
    pub nvfp4_kv: Option<bool>,
    /// Multi-query causal FlashAttention-2 prefill + FMA tiled prefill GEMMs.
    pub fast_prefill: bool,
    /// Blackwell `sm_120a` native `mxf4nvf4` Tensor Core GEMM mode (`0`=off, `1`=1W×2A, `2`=exact 2W×2A, `3`=1W×1A).
    pub nvfp4: u8,
    /// 256-token block-hashed Paged Radix Prefix Cache (Copy-on-Write global KV pages + SWA tail snapshots).
    pub radix_cache: bool,
    /// Zero-NCCL CUDA P2P tensor-parallel degree across local GPUs (`1` or `2`).
    pub tp: usize,
    /// Use circular SWA ring buffers (39 target + 5 drafter layers) + 256-token paged global KV.
    pub paged_swa: bool,
    /// Concurrent request slots supported by paged KV (`1..=96`).
    pub max_slots: usize,
    /// Expand the shared global KV page pool across all remaining GPU VRAM beyond a single sequence's `ctx_len`.
    pub mega_pool: bool,
    /// Explicit shared global KV page pool size (0 = auto-fit up to `ceil(ctx_len / 256)` or full VRAM when `mega_pool` is set).
    pub total_pages: usize,
    /// Tier-2 Pinned Host DRAM Radix KV Cache capacity in GiB (`0.0` = disabled).
    pub host_kv_cache_gb: f32,
    /// Preloaded hot-swappable GGUF LoRA adapters (`--lora [name=]path.gguf[:scale]`).
    pub lora_specs: Vec<GlimmerLoraSpec>,
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(v.trim(), "0" | "false" | "off"),
        Err(_) => default,
    }
}

fn parse_nvfp4_env(default: u8) -> u8 {
    match std::env::var("LOOPY_GLIMMER_NVFP4") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => 0,
            "1" | "fast" => 1,
            "2" | "exact" | "auto" | "true" | "on" => 2,
            "3" | "turbo" => 3,
            _ => default,
        },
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
            pdl: true,
            lookup: 112,
            lookup_min_match: 3,
            // Measured on the four-prompt suite on an RTX 5090: 12 / 3 / 2 gave the best mean
            // decode rate, and prompts without copied text lost nothing.
            lookup_strong_match: 12,
            lookup_strong_level: 3,
            lookup_ramp: 2,
            tree_nodes: 15,
            tree_auto: false,
            adaptive_tree: true,
            drafter_shortlist: DEFAULT_DRAFTER_SHORTLIST_LEN,
            cvec_path: None,
            cvec_scale: 1.0,
            mmproj_path: None,
            vision_dynamic: false,
            fp8_kv: true,
            kv_bits: 8,
            nvfp4_kv: None,
            fast_prefill: true,
            nvfp4: 3,
            radix_cache: true,
            tp: 1,
            paged_swa: true,
            max_slots: 1,
            mega_pool: false,
            total_pages: 0,
            host_kv_cache_gb: 0.0,
            lora_specs: Vec::new(),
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
        let mut mmproj_path = std::env::var("LOOPY_GLIMMER_MMPROJ")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !matches!(s.to_ascii_lowercase().as_str(), "none" | "off" | "0" | "false"))
            .map(PathBuf::from);
        let mut vision_dynamic = env_flag("LOOPY_GLIMMER_VISION_DYNAMIC", d.vision_dynamic);
        if let Ok(vmode) = std::env::var("LOOPY_GLIMMER_VISION") {
            match vmode.trim().to_ascii_lowercase().as_str() {
                "dynamic" | "stream" | "host" => vision_dynamic = true,
                "resident" | "gpu" | "static" => vision_dynamic = false,
                "off" | "none" | "0" | "false" => mmproj_path = None,
                _ => {}
            }
        }
        let mut fp8_kv = env_flag("LOOPY_GLIMMER_FP8_KV", d.fp8_kv);
        let tiny_gpu = loopy_cuda::CudaDevice::new(0)
            .ok()
            .is_some_and(|dev| dev.info().total_global_mem_bytes < (20usize << 30));
        let default_bits = if !fp8_kv {
            16
        } else if tiny_gpu {
            4
        } else {
            d.kv_bits
        };
        let mut kv_bits = std::env::var("LOOPY_GLIMMER_KV_BITS")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(default_bits);
        let mut nvfp4_kv = match std::env::var("LOOPY_GLIMMER_NVFP4_KV") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" => Some(true),
                "0" | "false" | "off" => Some(false),
                _ => d.nvfp4_kv,
            },
            Err(_) => d.nvfp4_kv,
        };
        if let Ok(kvt) = std::env::var("LOOPY_GLIMMER_KV_TYPE") {
            match kvt.trim().to_ascii_lowercase().as_str() {
                "nvfp4" | "fp4" | "e2m1" => {
                    kv_bits = 4;
                    fp8_kv = true;
                    nvfp4_kv = Some(true);
                }
                "nf4" | "q4" | "int4" => {
                    kv_bits = 4;
                    fp8_kv = true;
                    nvfp4_kv = Some(false);
                }
                "fp8" | "e4m3" | "kv8" => {
                    kv_bits = 8;
                    fp8_kv = true;
                    nvfp4_kv = Some(false);
                }
                "fp16" | "bf16" | "f16" => {
                    kv_bits = 16;
                    fp8_kv = false;
                    nvfp4_kv = Some(false);
                }
                _ => {}
            }
        }
        let host_kv_cache_gb = std::env::var("LOOPY_GLIMMER_HOST_KV_GIB")
            .or_else(|_| std::env::var("LOOPY_GLIMMER_HOST_KV_GB"))
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(d.host_kv_cache_gb);
        let lora_specs = std::env::var("LOOPY_GLIMMER_LORA")
            .ok()
            .map(|raw| {
                raw.split([',', ';'])
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| parse_glimmer_lora_spec(s).ok())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let drafter_shortlist = match std::env::var("LOOPY_GLIMMER_SHORTLIST") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "0" | "off" | "false" | "none" => 0,
                "1" | "on" | "true" | "auto" => d.drafter_shortlist,
                s => s.parse::<usize>().unwrap_or(d.drafter_shortlist),
            },
            Err(_) => d.drafter_shortlist,
        };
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
            tree_auto: std::env::var("LOOPY_GLIMMER_TREE").is_err(),
            adaptive_tree: env_flag("LOOPY_GLIMMER_ADAPTIVE_TREE", d.adaptive_tree),
            drafter_shortlist,
            cvec_path,
            cvec_scale,
            mmproj_path,
            vision_dynamic,
            fp8_kv,
            kv_bits,
            nvfp4_kv,
            fast_prefill: env_flag("LOOPY_GLIMMER_FAST_PREFILL", d.fast_prefill),
            nvfp4: parse_nvfp4_env(d.nvfp4),
            radix_cache: env_flag("LOOPY_GLIMMER_RADIX_CACHE", d.radix_cache),
            tp: num("LOOPY_GLIMMER_TP", d.tp),
            paged_swa: env_flag("LOOPY_GLIMMER_PAGED_SWA", d.paged_swa),
            max_slots: num("LOOPY_GLIMMER_MAX_SLOTS", d.max_slots).clamp(1, GLM_MAX_SLOTS),
            mega_pool: env_flag("LOOPY_GLIMMER_MEGA_POOL", d.mega_pool),
            total_pages: num("LOOPY_GLIMMER_TOTAL_PAGES", d.total_pages),
            host_kv_cache_gb,
            lora_specs,
        }
    }
}

/// One slot's final suffix chunk for [`CudaGlimmerEngine::decide_slots_batch`].
pub struct GlimmerDecideSlotInput<'a> {
    pub slot: u32,
    pub prompt: &'a [u32],
    pub offset: usize,
    pub images: &'a [GlimmerImageSpan],
    pub radix_anchor: usize,
    pub spec: GlmDecideSpec,
}

/// Options controlling prefix-cache reuse thresholds, `min_tokens`/`ignore_eos`, and
/// soft thinking-budget close-tag injection on [`CudaGlimmerEngine::generate_stream_with_options`].
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerStreamOptions {
    pub reuse_prefix: bool,
    pub min_prefix_reuse_tokens: usize,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    pub thinking_budget: Option<usize>,
    pub eom_token_id: Option<u32>,
}

///Timing and speculation counters of one generation.
#[derive(Clone, Debug, Default)]
pub struct GlimmerRunStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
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

/// Reads a 2D GGML matrix `[cols, rows]` of any supported quantization type along with its
/// optional companion `<base>.scale` F32 scalar (present on official QAT `NVFP4` checkpoints).
fn matrix_part<'a>(
    gguf: &'a GgufFile,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<MixedPart<'a>> {
    let info = gguf.require_tensor(name)?;
    if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
        return Err(tensor_err(
            name,
            format!("expected [{cols}, {rows}], got {:?}", info.dims),
        ));
    }
    let scale_name = name
        .strip_suffix(".weight")
        .map(|base| format!("{base}.scale"));
    let global_scale = if let Some(ref sn) = scale_name {
        if let Some(sinfo) = gguf.tensor(sn) {
            if sinfo.n_elements() != 1 {
                return Err(tensor_err(
                    sn,
                    format!("expected scalar [1] scale tensor, got {:?}", sinfo.dims),
                ));
            }
            dequantize_tensor_to_f32(sinfo.ggml_type, gguf.tensor_data(sinfo), 1)?[0]
        } else {
            1.0
        }
    } else {
        1.0
    };
    Ok(MixedPart {
        ggml_type: info.ggml_type,
        raw: gguf.tensor_data(info),
        rows,
        global_scale,
    })
}

fn slice_part_rows<'a>(part: &MixedPart<'a>, cols: usize, row0: usize, row_len: usize) -> MixedPart<'a> {
    let rb = (cols / part.ggml_type.block_size()) * part.ggml_type.type_size();
    MixedPart {
        ggml_type: part.ggml_type,
        raw: &part.raw[row0 * rb..(row0 + row_len) * rb],
        rows: row_len,
        global_scale: part.global_scale,
    }
}

fn forced_mixed_bits() -> Option<u8> {
    std::env::var("LOOPY_GLIMMER_MIXED_BITS")
        .ok()
        .and_then(|s| s.trim().parse::<u8>().ok())
        .filter(|&b| (2..=4).contains(&b))
}

fn pack_any_matrix(name: &str, parts: &[MixedPart<'_>], cols: usize) -> Result<Vec<u8>> {
    let force_bits = forced_mixed_bits();
    // 1. Zero-dequant G256 Q4_K fast path (legacy QAT INT4-Q4_K checkpoint).
    if force_bits.is_none()
        && parts
            .iter()
            .all(|p| p.ggml_type == GgmlType::Q4_K && p.global_scale == 1.0)
    {
        let g_parts: Vec<G256Part<'_>> = parts
            .iter()
            .map(|p| G256Part {
                raw: p.raw,
                rows: p.rows,
            })
            .collect();
        match pack_g256_tiles(&g_parts, cols) {
            Ok(tiles) => return Ok(tiles),
            Err(G256Error::NotG256 { .. }) => {
                // Non-G256 standard Q4_K (e.g. Q4_K_M / UD-Q3_K_XL / UD-IQ3_M): fall through to G64 packer.
            }
            Err(other) => return Err(tensor_err(name, other.to_string())),
        }
    }
    // 2. Lossless Native QAT NVFP4 fast path (`Muse-Glimmer-1.5-30B-NVFP4.gguf` / `dflash-NVFP4.gguf`).
    if force_bits.is_none() && parts.iter().all(|p| p.ggml_type == GgmlType::NVFP4) {
        let nv_parts: Vec<Nvfp4Part<'_>> = parts
            .iter()
            .map(|p| Nvfp4Part {
                raw: p.raw,
                rows: p.rows,
                global_scale: p.global_scale,
            })
            .collect();
        return pack_nvfp4_tiles(&nv_parts, cols).map_err(|e| tensor_err(name, e.to_string()));
    }
    // 3. Dynamic mixed-precision 2-bit / 3-bit / 4-bit 64-column sub-block Tensor-Core packer.
    pack_g64_mixed_tiles(parts, cols, force_bits).map_err(|e| tensor_err(name, e.to_string()))
}

fn pack_any_embedding(
    gguf: &GgufFile,
    cols: usize,
    rows: usize,
    tiny_vram: bool,
) -> Result<Vec<u8>> {
    let p = matrix_part(gguf, "token_embd.weight", cols, rows)?;
    if p.ggml_type == GgmlType::Q4_K && p.global_scale == 1.0 {
        match pack_g256_embedding(p.raw, rows, cols) {
            Ok(emb) => return Ok(emb),
            Err(G256Error::NotG256 { .. }) => {}
            Err(e) => return Err(tensor_err("token_embd.weight", e.to_string())),
        }
    }
    // Keep lossless Q8_0 embedding on >=20 GiB GPUs (e.g. official NVFP4 checkpoint on Blackwell);
    // on 16 GB GPUs (`tiny_vram`), compress embedding to G64 4-bit to save ~630 MiB VRAM.
    if p.ggml_type == GgmlType::Q8_0 && p.global_scale == 1.0 && !tiny_vram {
        return Ok(p.raw.to_vec());
    }
    pack_g64_4b_embedding(p.ggml_type, p.raw, rows, cols, p.global_scale)
        .map_err(|e| tensor_err("token_embd.weight", e.to_string()))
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

fn slice_part_cols(
    name: &str,
    part: &MixedPart<'_>,
    full_cols: usize,
    col0: usize,
    col_len: usize,
) -> Result<Vec<u8>> {
    slice_ggml_cols(part.ggml_type, part.raw, part.rows, full_cols, col0, col_len)
        .map_err(|e| tensor_err(name, e.to_string()))
}

struct ParsedLoraProj {
    layer: u32,
    proj_slot: u32,
    rank: u32,
    in_cols: usize,
    out_rows: usize,
    a_bf16: Vec<u16>,
    b_bf16: Vec<u16>,
}

struct ParsedLoraAdapter {
    alpha_over_rank: f32,
    projs: Vec<ParsedLoraProj>,
}

fn tensor_to_bf16_vec(gguf: &GgufFile, info: &loopy_gguf::TensorInfo) -> Result<Vec<u16>> {
    let raw = gguf.tensor_data(info);
    if info.ggml_type == GgmlType::BF16 {
        return Ok(raw
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect());
    }
    let vals = dequantize_tensor_to_f32(info.ggml_type, raw, info.n_elements())?;
    Ok(vals.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect())
}

fn transpose_u16(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

fn slice_lora_a_cols(a: &[u16], rank: usize, full_cols: usize, col0: usize, col_len: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(rank * col_len);
    for r in 0..rank {
        let start = r * full_cols + col0;
        out.extend_from_slice(&a[start..start + col_len]);
    }
    out
}

fn slice_lora_b_rows(b: &[u16], rank: usize, row0: usize, row_len: usize) -> Vec<u16> {
    b[row0 * rank..(row0 + row_len) * rank].to_vec()
}

fn parse_lora_gguf_adapter(
    lora_gguf: &GgufFile,
    config: &GlimmerConfig,
) -> Result<ParsedLoraAdapter> {
    let d = config.hidden_size;
    let ff = config.ff_dim;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let vocab = config.vocab_size;

    let opt_alpha = ["adapter.lora.alpha", "general.lora.alpha"]
        .into_iter()
        .find_map(|k| {
            lora_gguf
                .get_f32(k)
                .or_else(|| lora_gguf.get_u32(k).map(|v| v as f32))
                .or_else(|| lora_gguf.get_i32(k).map(|v| v as f32))
        });

    let mut targets: Vec<(u32, u32, String, usize, usize)> =
        Vec::with_capacity(config.n_layers * 8 + 1);
    for il in 0..config.n_layers {
        let l = il as u32;
        targets.push((l, GLM_LORA_ATTN_Q, format!("blk.{il}.attn_q"), d, q_dim));
        targets.push((l, GLM_LORA_ATTN_K, format!("blk.{il}.attn_k"), d, kv_dim));
        targets.push((l, GLM_LORA_ATTN_V, format!("blk.{il}.attn_v"), d, kv_dim));
        targets.push((l, GLM_LORA_ATTN_GATE, format!("blk.{il}.attn_gate"), d, q_dim));
        targets.push((l, GLM_LORA_ATTN_O, format!("blk.{il}.attn_output"), q_dim, d));
        targets.push((l, GLM_LORA_FFN_GATE, format!("blk.{il}.ffn_gate"), d, ff));
        targets.push((l, GLM_LORA_FFN_UP, format!("blk.{il}.ffn_up"), d, ff));
        targets.push((l, GLM_LORA_FFN_DOWN, format!("blk.{il}.ffn_down"), ff, d));
    }
    targets.push((
        config.n_layers as u32,
        GLM_LORA_HEAD,
        "output".to_string(),
        d,
        vocab,
    ));

    let mut projs = Vec::new();
    let mut first_rank: Option<u32> = None;

    for (layer, proj_slot, base, in_cols, out_rows) in targets {
        let candidates = [
            (format!("{base}.weight.lora_a"), format!("{base}.weight.lora_b")),
            (format!("{base}.lora_a"), format!("{base}.lora_b")),
            (format!("{base}.lora_A.weight"), format!("{base}.lora_B.weight")),
        ];
        let Some((a_info, b_info)) = candidates.iter().find_map(|(na, nb)| {
            match (lora_gguf.tensor(na), lora_gguf.tensor(nb)) {
                (Some(ta), Some(tb)) => Some((ta, tb)),
                _ => None,
            }
        }) else {
            continue;
        };

        let (rank, transpose_a) = if a_info.dims[0] as usize == in_cols {
            (a_info.dims[1] as usize, false)
        } else if a_info.dims[1] as usize == in_cols {
            (a_info.dims[0] as usize, true)
        } else {
            return Err(tensor_err(
                &a_info.name,
                format!(
                    "LoRA A expected [in_cols={in_cols}, rank], got {:?}",
                    a_info.dims
                ),
            ));
        };
        if rank == 0 || rank > GLM_MAX_LORA_RANK || a_info.n_elements() != rank * in_cols {
            return Err(tensor_err(
                &a_info.name,
                format!(
                    "unsupported LoRA rank={rank} (1..={GLM_MAX_LORA_RANK}) for {:?}",
                    a_info.dims
                ),
            ));
        }
        let transpose_b = if b_info.dims[0] as usize == rank && b_info.dims[1] as usize == out_rows
        {
            false
        } else if b_info.dims[0] as usize == out_rows && b_info.dims[1] as usize == rank {
            true
        } else {
            return Err(tensor_err(
                &b_info.name,
                format!(
                    "LoRA B expected [rank={rank}, out_rows={out_rows}], got {:?}",
                    b_info.dims
                ),
            ));
        };

        let mut a_bf16 = tensor_to_bf16_vec(lora_gguf, a_info)?;
        if transpose_a {
            a_bf16 = transpose_u16(&a_bf16, in_cols, rank);
        }
        let mut b_bf16 = tensor_to_bf16_vec(lora_gguf, b_info)?;
        if transpose_b {
            b_bf16 = transpose_u16(&b_bf16, rank, out_rows);
        }
        if first_rank.is_none() {
            first_rank = Some(rank as u32);
        }
        projs.push(ParsedLoraProj {
            layer,
            proj_slot,
            rank: rank as u32,
            in_cols,
            out_rows,
            a_bf16,
            b_bf16,
        });
    }

    if projs.is_empty() {
        return Err(EngineError::InvalidConfig(
            "LoRA GGUF contained no matching Muse Glimmer projection pairs (*.weight.lora_a / *.weight.lora_b)"
                .into(),
        ));
    }

    let alpha_over_rank = match (opt_alpha, first_rank) {
        (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
        _ => 1.0,
    };
    Ok(ParsedLoraAdapter {
        alpha_over_rank,
        projs,
    })
}

#[allow(clippy::too_many_arguments)]
fn upload_lora_shard(
    ctx: &mut GlmContext,
    parsed: &ParsedLoraAdapter,
    tp: usize,
    shard_idx: usize,
    q_dim_0: usize,
    kv_dim_0: usize,
    ff_0: usize,
    ff_1: usize,
) -> Result<u32> {
    let lid = ctx.lora_add(parsed.alpha_over_rank)?;
    for p in &parsed.projs {
        let r = p.rank as usize;
        if tp == 1 {
            ctx.lora_set_proj(
                lid,
                p.layer,
                p.proj_slot,
                p.rank,
                &p.a_bf16,
                p.in_cols as u32,
                &p.b_bf16,
                p.out_rows as u32,
            )?;
            continue;
        }
        // TP=2 exact row/column tensor-parallel LoRA sharding
        match p.proj_slot {
            GLM_LORA_HEAD => {
                if shard_idx == 0 {
                    ctx.lora_set_proj(
                        lid,
                        p.layer,
                        p.proj_slot,
                        p.rank,
                        &p.a_bf16,
                        p.in_cols as u32,
                        &p.b_bf16,
                        p.out_rows as u32,
                    )?;
                }
            }
            GLM_LORA_ATTN_Q | GLM_LORA_ATTN_GATE => {
                let row0 = if shard_idx == 0 { 0 } else { q_dim_0 };
                let b_sh = slice_lora_b_rows(&p.b_bf16, r, row0, q_dim_0);
                ctx.lora_set_proj(
                    lid,
                    p.layer,
                    p.proj_slot,
                    p.rank,
                    &p.a_bf16,
                    p.in_cols as u32,
                    &b_sh,
                    q_dim_0 as u32,
                )?;
            }
            GLM_LORA_ATTN_K | GLM_LORA_ATTN_V => {
                let row0 = if shard_idx == 0 { 0 } else { kv_dim_0 };
                let b_sh = slice_lora_b_rows(&p.b_bf16, r, row0, kv_dim_0);
                ctx.lora_set_proj(
                    lid,
                    p.layer,
                    p.proj_slot,
                    p.rank,
                    &p.a_bf16,
                    p.in_cols as u32,
                    &b_sh,
                    kv_dim_0 as u32,
                )?;
            }
            GLM_LORA_ATTN_O => {
                let col0 = if shard_idx == 0 { 0 } else { q_dim_0 };
                let a_sh = slice_lora_a_cols(&p.a_bf16, r, p.in_cols, col0, q_dim_0);
                ctx.lora_set_proj(
                    lid,
                    p.layer,
                    p.proj_slot,
                    p.rank,
                    &a_sh,
                    q_dim_0 as u32,
                    &p.b_bf16,
                    p.out_rows as u32,
                )?;
            }
            GLM_LORA_FFN_GATE | GLM_LORA_FFN_UP => {
                let (row0, rlen) = if shard_idx == 0 { (0, ff_0) } else { (ff_0, ff_1) };
                let b_sh = slice_lora_b_rows(&p.b_bf16, r, row0, rlen);
                ctx.lora_set_proj(
                    lid,
                    p.layer,
                    p.proj_slot,
                    p.rank,
                    &p.a_bf16,
                    p.in_cols as u32,
                    &b_sh,
                    rlen as u32,
                )?;
            }
            GLM_LORA_FFN_DOWN => {
                let (col0, clen) = if shard_idx == 0 { (0, ff_0) } else { (ff_0, ff_1) };
                let a_sh = slice_lora_a_cols(&p.a_bf16, r, p.in_cols, col0, clen);
                ctx.lora_set_proj(
                    lid,
                    p.layer,
                    p.proj_slot,
                    p.rank,
                    &a_sh,
                    clen as u32,
                    &p.b_bf16,
                    p.out_rows as u32,
                )?;
            }
            _ => {}
        }
    }
    Ok(lid)
}

struct DrafterState {
    dfl: GlmDrafter,
    config: DFlash2Config,
}

/// Muse Glimmer target (and optional DFlash-2 drafter + TP=2 peer shard) on CUDA.
pub struct CudaGlimmerEngine {
    vision: Option<CudaGlimmerVision>,
    // Dropped before `ctx`: the drafter uses the target's stream and buffers.
    drafter: Option<DrafterState>,
    // Dropped before `ctx_shard1`: `ctx` stops & joins the TP=2 worker thread before `ctx_shard1` frees GPU 1.
    ctx: GlmContext,
    ctx_shard1: Option<GlmContext>,
    config: GlimmerConfig,
    opts: GlimmerCudaOptions,
    loaded_loras: Vec<(String, u32, f32)>,
    slot_loras: Vec<(u32, u32)>,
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
    last_slot_lkp_hit: Option<u32>,
    sam: SamLookup,
    slot_sams: Vec<SamLookup>,
}

impl CudaGlimmerEngine {
    /// Repacks and uploads the target. `tap_layers` lists the layers whose input a drafter
    /// reads; [`Self::load_with_drafter`] fills it in.
    pub fn load(gguf: &GgufFile, opts: GlimmerCudaOptions, tap_layers: &[usize]) -> Result<Self> {
        let mut opts = opts;
        if !matches!(opts.tp, 1 | 2) {
            return Err(EngineError::InvalidConfig(format!(
                "unsupported Glimmer tensor-parallel degree tp={} (expected 1 or 2)",
                opts.tp
            )));
        }
        if !matches!(opts.kv_bits, 4 | 8 | 16) {
            return Err(EngineError::InvalidConfig(format!(
                "unsupported Glimmer kv_bits={} (expected 4, 8, or 16)",
                opts.kv_bits
            )));
        }
        if !opts.fp8_kv && opts.kv_bits == 8 {
            opts.kv_bits = 16;
        }
        opts.fp8_kv = opts.kv_bits <= 8;

        let mut tiny_vram = false;
        let mut is_sm120 = false;
        if let Ok(dev) = loopy_cuda::CudaDevice::new(0) {
            is_sm120 = dev.info().major >= 12;
            let mem = dev.info().total_global_mem_bytes;
            tiny_vram = opts.tp == 1 && mem < (20usize << 30);
            if std::env::var("LOOPY_GLIMMER_MAX_TOK").is_err()
                && opts.max_tok == GLM_MAX_TOK
                && opts.tp == 1
            {
                if mem < (20usize << 30) {
                    opts.max_tok = 128;
                } else if mem < (28usize << 30) {
                    opts.max_tok = 256;
                }
            }
        }
        if let Ok(v) = std::env::var("LOOPY_GLIMMER_MAX_TOK") {
            if let Ok(parsed) = v.trim().parse::<usize>() {
                opts.max_tok = parsed;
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
        if opts.tp == 2 {
            if config.n_kv_heads < 2 || config.n_kv_heads % 2 != 0 || (q_dim / 2) % 256 != 0 || ff < 512 || ff % 256 != 0 {
                return Err(EngineError::Unsupported(format!(
                    "TP=2 requires even n_kv_heads ({}), q_dim/2 % 256 == 0 (q_dim={q_dim}), and ff % 256 == 0 (ff={ff})",
                    config.n_kv_heads
                )));
            }
        }
        let max_slots = if opts.paged_swa {
            opts.max_slots.clamp(1, GLM_MAX_SLOTS) as u32
        } else {
            1
        };
        let use_nvfp4_kv = opts.kv_bits == 4 && opts.nvfp4_kv.unwrap_or(is_sm120);
        opts.nvfp4_kv = Some(use_nvfp4_kv);
        let kv_flag = match opts.kv_bits {
            4 => {
                GLM_FLAG_Q4_KV
                    | GLM_FLAG_FP8_KV
                    | (if use_nvfp4_kv { GLM_FLAG_NVFP4_KV } else { 0 })
            }
            8 => GLM_FLAG_FP8_KV,
            _ => 0,
        };
        let flags = (if opts.graphs && opts.tp == 1 { GLM_FLAG_GRAPH } else { 0 })
            | (if opts.pdl { GLM_FLAG_PDL } else { 0 })
            | kv_flag
            | (if opts.paged_swa { GLM_FLAG_PAGED_SWA } else { 0 })
            | (if opts.fast_prefill { GLM_FLAG_FAST_PREFILL } else { 0 })
            | (if opts.nvfp4 > 0 { GLM_FLAG_NVFP4 } else { 0 })
            | (if opts.mega_pool { GLM_FLAG_MEGA_POOL } else { 0 });

        // Load multimodal ViT on GPU 0 BEFORE creating/finalizing target shard(s) so `cudaMemGetInfo`
        // inside `ctx.finalize()` sees exact remaining VRAM on GPU 0 (0.00 GiB when `vision_dynamic`).
        let mut vision = if let Some(ref mm_path) = opts.mmproj_path {
            let mm_gguf = GgufFile::open(mm_path)?;
            let vis = CudaGlimmerVision::load_with_mode(
                &mm_gguf,
                d,
                config.rms_norm_eps,
                opts.vision_dynamic,
            )?;
            eprintln!(
                "[glimmer] loaded multimodal vision tower ({:.2} GiB VRAM, dynamic={}, max_image_tokens={}) from {}",
                vis.device_bytes()? as f64 / (1024.0 * 1024.0 * 1024.0),
                opts.vision_dynamic,
                vis.max_image_tokens(),
                mm_path.display()
            );
            Some(vis)
        } else {
            None
        };

        let (n_heads_0, n_kv_0, q_dim_0, kv_dim_0, ff_0, ff_1) = if opts.tp == 2 {
            let fg = ff / 256;
            let f0 = fg.div_ceil(2) * 256;
            let f1 = (fg / 2) * 256;
            (config.n_heads / 2, config.n_kv_heads / 2, q_dim / 2, kv_dim / 2, f0, f1)
        } else {
            (config.n_heads, config.n_kv_heads, q_dim, kv_dim, ff, 0)
        };

        let mut desc0 = GlmDesc {
            n_layers: config.n_layers as u32,
            d: d as u32,
            ff: ff_0 as u32,
            n_heads: n_heads_0 as u32,
            n_kv_heads: n_kv_0 as u32,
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
            cuda_device: 0,
            nvfp4_mode: opts.nvfp4 as u32,
            eps: config.rms_norm_eps,
            post_eps: config.post_norm_eps,
            rope_theta: config.rope_theta,
            logit_scale: config.logit_scale,
            softcap: config.final_logit_softcap,
            cvec_scale: if opts.cvec_path.is_some() { opts.cvec_scale } else { 0.0 },
            host_kv_cache_gb: if opts.tp == 2 {
                opts.host_kv_cache_gb * 0.5
            } else {
                opts.host_kv_cache_gb
            },
            ..Default::default()
        };
        for (i, &l) in tap_layers.iter().enumerate() {
            desc0.tap_layers[i] = l as u32;
        }
        let mut ctx = GlmContext::new(&desc0, &config.layer_is_swa)?;

        let embd_rows = pack_any_embedding(gguf, d, config.vocab_size, tiny_vram)?;
        ctx.set_embd(&embd_rows)?;

        let head_part = matrix_part(gguf, "output.weight", d, config.vocab_size)?;
        let tiles = pack_any_matrix("output.weight", &[head_part], d)?;
        ctx.set_matrix(0, GLM_MAT_HEAD, &tiles, config.vocab_size as u32, d as u32)?;
        drop(tiles);
        let out_norm_vec = f32_tensor(gguf, "output_norm.weight", d)?;
        ctx.set_vector(0, GLM_VEC_OUT_NORM, &out_norm_vec)?;

        for il in 0..config.n_layers {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            let l = il as u32;
            let raw_q = matrix_part(gguf, &n("attn_q"), d, q_dim)?;
            let raw_k = matrix_part(gguf, &n("attn_k"), d, kv_dim)?;
            let raw_v = matrix_part(gguf, &n("attn_v"), d, kv_dim)?;
            let raw_g = matrix_part(gguf, &n("attn_gate"), d, q_dim)?;
            let raw_o = matrix_part(gguf, &n("attn_output"), q_dim, d)?;
            let raw_fg = matrix_part(gguf, &n("ffn_gate"), d, ff)?;
            let raw_fu = matrix_part(gguf, &n("ffn_up"), d, ff)?;
            let raw_fd = matrix_part(gguf, &n("ffn_down"), ff, d)?;

            let qkvg = pack_any_matrix(
                &n("attn_q"),
                &[
                    slice_part_rows(&raw_q, d, 0, q_dim_0),
                    slice_part_rows(&raw_k, d, 0, kv_dim_0),
                    slice_part_rows(&raw_v, d, 0, kv_dim_0),
                    slice_part_rows(&raw_g, d, 0, q_dim_0),
                ],
                d,
            )?;
            ctx.set_matrix(l, GLM_MAT_QKVG, &qkvg, (2 * q_dim_0 + 2 * kv_dim_0) as u32, d as u32)?;

            let o_packed = if opts.tp == 2 {
                let o_sh = slice_part_cols(&n("attn_output"), &raw_o, q_dim, 0, q_dim_0)?;
                pack_any_matrix(
                    &n("attn_output"),
                    &[MixedPart {
                        raw: &o_sh,
                        ..raw_o
                    }],
                    q_dim_0,
                )?
            } else {
                pack_any_matrix(&n("attn_output"), &[raw_o], q_dim)?
            };
            ctx.set_matrix(l, GLM_MAT_O, &o_packed, d as u32, q_dim_0 as u32)?;

            let gu = pack_any_matrix(
                &n("ffn_gate"),
                &[
                    slice_part_rows(&raw_fg, d, 0, ff_0),
                    slice_part_rows(&raw_fu, d, 0, ff_0),
                ],
                d,
            )?;
            ctx.set_matrix(l, GLM_MAT_GU, &gu, (2 * ff_0) as u32, d as u32)?;

            let down_packed = if opts.tp == 2 {
                let dn_sh = slice_part_cols(&n("ffn_down"), &raw_fd, ff, 0, ff_0)?;
                pack_any_matrix(
                    &n("ffn_down"),
                    &[MixedPart {
                        raw: &dn_sh,
                        ..raw_fd
                    }],
                    ff_0,
                )?
            } else {
                pack_any_matrix(&n("ffn_down"), &[raw_fd], ff)?
            };
            ctx.set_matrix(l, GLM_MAT_DOWN, &down_packed, d as u32, ff_0 as u32)?;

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

        let mut cvec_per_layer: Vec<(u32, Vec<f32>)> = Vec::new();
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
                            cvec_per_layer.push((il as u32, v));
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

        if opts.lora_specs.len() > GLM_MAX_LORAS {
            return Err(EngineError::InvalidConfig(format!(
                "at most {GLM_MAX_LORAS} hot-swappable LoRAs can be loaded simultaneously (got {})",
                opts.lora_specs.len()
            )));
        }
        let mut loaded_loras: Vec<(String, u32, f32)> = Vec::with_capacity(opts.lora_specs.len());
        let mut tp2_parsed_loras: Vec<ParsedLoraAdapter> = Vec::new();
        for spec in &opts.lora_specs {
            if loaded_loras.iter().any(|(n, _, _)| n == &spec.name) {
                return Err(EngineError::InvalidConfig(format!(
                    "duplicate LoRA adapter name '{}'",
                    spec.name
                )));
            }
            let lg = GgufFile::open(&spec.path)?;
            let parsed = parse_lora_gguf_adapter(&lg, &config)?;
            let lid = upload_lora_shard(
                &mut ctx,
                &parsed,
                opts.tp,
                0,
                q_dim_0,
                kv_dim_0,
                ff_0,
                ff_1,
            )?;
            eprintln!(
                "[glimmer] loaded hot-swappable LoRA '{}' (id={lid}, default_scale={:.2}, alpha/r={:.3}, {} projections) from {}",
                spec.name,
                spec.default_scale,
                parsed.alpha_over_rank,
                parsed.projs.len(),
                spec.path.display()
            );
            loaded_loras.push((spec.name.clone(), lid, spec.default_scale));
            if opts.tp == 2 {
                tp2_parsed_loras.push(parsed);
            }
        }

        ctx.finalize()?;
        if let Some(ref mut vis) = vision {
            if let Ok((ptr, bytes)) = ctx.borrow_scratch() {
                let _ = vis.set_scratch(ptr, bytes);
            }
        }
        if let Ok((_, max_host_pages, _, _)) = ctx.host_kv_stats() {
            if max_host_pages > 0 {
                eprintln!(
                    "[glimmer] allocated Tier-2 Pinned Host DRAM Radix KV Cache: {} pages ({} tokens)",
                    max_host_pages,
                    (max_host_pages as usize) * GLM_PAGE_TOKENS
                );
            }
        }

        let ctx_shard1 = if opts.tp == 2 {
            let mut desc1 = desc0;
            desc1.cuda_device = 1;
            desc1.ff = ff_1 as u32;
            desc1.n_taps = 0;
            desc1.tap_layers = [0; GLM_MAX_TAPS];
            desc1.max_slots = ctx.max_slots()?;
            desc1.total_pages = ctx.total_pages()?;

            let mut ctx1 = GlmContext::new(&desc1, &config.layer_is_swa)?;
            ctx1.set_embd(&embd_rows)?;
            ctx1.set_vector(0, GLM_VEC_OUT_NORM, &out_norm_vec)?;

            for il in 0..config.n_layers {
                let n = |s: &str| format!("blk.{il}.{s}.weight");
                let l = il as u32;
                let raw_q = matrix_part(gguf, &n("attn_q"), d, q_dim)?;
                let raw_k = matrix_part(gguf, &n("attn_k"), d, kv_dim)?;
                let raw_v = matrix_part(gguf, &n("attn_v"), d, kv_dim)?;
                let raw_g = matrix_part(gguf, &n("attn_gate"), d, q_dim)?;
                let raw_o = matrix_part(gguf, &n("attn_output"), q_dim, d)?;
                let raw_fg = matrix_part(gguf, &n("ffn_gate"), d, ff)?;
                let raw_fu = matrix_part(gguf, &n("ffn_up"), d, ff)?;
                let raw_fd = matrix_part(gguf, &n("ffn_down"), ff, d)?;

                let qkvg1 = pack_any_matrix(
                    &n("attn_q"),
                    &[
                        slice_part_rows(&raw_q, d, q_dim_0, q_dim_0),
                        slice_part_rows(&raw_k, d, kv_dim_0, kv_dim_0),
                        slice_part_rows(&raw_v, d, kv_dim_0, kv_dim_0),
                        slice_part_rows(&raw_g, d, q_dim_0, q_dim_0),
                    ],
                    d,
                )?;
                ctx1.set_matrix(l, GLM_MAT_QKVG, &qkvg1, (2 * q_dim_0 + 2 * kv_dim_0) as u32, d as u32)?;

                let o_sh1 = slice_part_cols(&n("attn_output"), &raw_o, q_dim, q_dim_0, q_dim_0)?;
                let o1 = pack_any_matrix(
                    &n("attn_output"),
                    &[MixedPart {
                        raw: &o_sh1,
                        ..raw_o
                    }],
                    q_dim_0,
                )?;
                ctx1.set_matrix(l, GLM_MAT_O, &o1, d as u32, q_dim_0 as u32)?;

                let gu1 = pack_any_matrix(
                    &n("ffn_gate"),
                    &[
                        slice_part_rows(&raw_fg, d, ff_0, ff_1),
                        slice_part_rows(&raw_fu, d, ff_0, ff_1),
                    ],
                    d,
                )?;
                ctx1.set_matrix(l, GLM_MAT_GU, &gu1, (2 * ff_1) as u32, d as u32)?;

                let dn_sh1 = slice_part_cols(&n("ffn_down"), &raw_fd, ff, ff_0, ff_1)?;
                let dn1 = pack_any_matrix(
                    &n("ffn_down"),
                    &[MixedPart {
                        raw: &dn_sh1,
                        ..raw_fd
                    }],
                    ff_1,
                )?;
                ctx1.set_matrix(l, GLM_MAT_DOWN, &dn1, d as u32, ff_1 as u32)?;

                for (slot, name, len) in [
                    (GLM_VEC_ATTN_NORM, "attn_norm", d),
                    (GLM_VEC_POST_ATTN, "post_attention_norm", d),
                    (GLM_VEC_FFN_NORM, "ffn_norm", d),
                    (GLM_VEC_POST_FFN, "post_ffw_norm", d),
                    (GLM_VEC_Q_NORM, "attn_q_norm", hd),
                    (GLM_VEC_K_NORM, "attn_k_norm", hd),
                ] {
                    ctx1.set_vector(l, slot, &f32_tensor(gguf, &n(name), len)?)?;
                }
            }
            for &(l, ref v) in &cvec_per_layer {
                ctx1.set_vector(l, GLM_VEC_CVEC, v)?;
            }
            for parsed in &tp2_parsed_loras {
                upload_lora_shard(&mut ctx1, parsed, 2, 1, q_dim_0, kv_dim_0, ff_0, ff_1)?;
            }
            ctx1.finalize()?;
            ctx.enable_tp2(&ctx1)?;
            eprintln!(
                "[glimmer] enabled zero-NCCL CUDA P2P TP=2 across GPU 0 ({:.2} GiB) + GPU 1 ({:.2} GiB)",
                ctx.device_bytes()? as f64 / (1024.0 * 1024.0 * 1024.0),
                ctx1.device_bytes()? as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            Some(ctx1)
        } else {
            None
        };
        drop(embd_rows);

        opts.max_slots = (ctx.max_slots()? as usize).max(1);
        if opts.tree_auto {
            let is_native_nvfp4 = gguf
                .require_tensor("blk.0.ffn_down.weight")
                .is_ok_and(|t| t.ggml_type == GgmlType::NVFP4);
            opts.tree_nodes = if is_native_nvfp4 { 47 } else { 15 };
        }
        Ok(Self {
            vision,
            drafter: None,
            ctx,
            ctx_shard1,
            config,
            opts,
            loaded_loras,
            slot_loras: vec![(0, 0); GLM_MAX_SLOTS],
            tokens: Vec::new(),
            unreusable_from: None,
            out_tok: vec![0; GLM_MAX_TOK],
            out_val: vec![0.0; GLM_MAX_TOK],
            tree_tokens: Vec::new(),
            ovr_buf: Vec::new(),
            ovr_mask: Vec::new(),
            last_slot_lkp_hit: None,
            sam: SamLookup::new(),
            slot_sams: (0..GLM_MAX_SLOTS).map(|_| SamLookup::new()).collect(),
        })
    }

    /// Loads the target with the taps `drafter_gguf` needs, then the drafter.
    pub fn load_with_drafter(gguf: &GgufFile, drafter_gguf: &GgufFile, opts: GlimmerCudaOptions) -> Result<Self> {
        let dcfg = DFlash2Config::from_gguf(drafter_gguf)?;
        let mut engine = Self::load(gguf, opts, &dcfg.target_layers)?;
        engine.attach_drafter(gguf, drafter_gguf, dcfg)?;
        Ok(engine)
    }

    fn attach_drafter(&mut self, target_gguf: &GgufFile, gguf: &GgufFile, cfg: DFlash2Config) -> Result<()> {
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
        // On Blackwell `sm_120` with native `NVFP4` drafter weights, automatically unlock 8-bit/NVFP4
        // drafter activations (`act16 = 0 -> f->use_nvfp4 = true`) unless `LOOPY_GLIMMER_DRAFT_ACT`
        // explicitly requested `int16`, keeping `Int16` fallback for non-Blackwell (`sm_80..sm_90`).
        let has_nvfp4_drafter = gguf
            .tensor("fc.weight")
            .is_some_and(|t| t.ggml_type == GgmlType::NVFP4);
        let sm120_dev = loopy_cuda::CudaDevice::new(0)
            .ok()
            .is_some_and(|dev| dev.info().major == 12);
        if self.opts.nvfp4 > 0
            && sm120_dev
            && has_nvfp4_drafter
            && self.opts.drafter_act == GlimmerActQuant::Int16
            && std::env::var("LOOPY_GLIMMER_DRAFT_ACT").is_err()
        {
            self.opts.drafter_act = GlimmerActQuant::Int8;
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
            ctx_cap: (self.opts.ctx_len + 2 * GLM_MAX_BLOCK) as u32,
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
        let fc = pack_any_matrix("fc.weight", &[matrix_part(gguf, "fc.weight", fc_in, d)?], fc_in)?;
        dfl.set_matrix(0, GLM_DFL_MAT_FC, &fc, d as u32, fc_in as u32)?;
        drop(fc);

        let n = |il: usize, s: &str| format!("blk.{il}.{s}.weight");
        let mut kv_parts = Vec::with_capacity(2 * cfg.n_layers);
        for il in 0..cfg.n_layers {
            kv_parts.push(matrix_part(gguf, &n(il, "attn_k"), d, kv_dim)?);
            kv_parts.push(matrix_part(gguf, &n(il, "attn_v"), d, kv_dim)?);
        }
        let kv_all = pack_any_matrix("attn_k / attn_v", &kv_parts, d)?;
        dfl.set_matrix(0, GLM_DFL_MAT_KV_ALL, &kv_all, (cfg.n_layers * 2 * kv_dim) as u32, d as u32)?;
        drop(kv_all);

        let proj = cfg.conv_proj_dim();
        let base_len = 2 * cfg.conv_kernel * d;
        for il in 0..cfg.n_layers {
            let l = il as u32;
            let qkv = pack_any_matrix(
                &n(il, "attn_q"),
                &[
                    matrix_part(gguf, &n(il, "attn_q"), d, q_dim)?,
                    kv_parts[2 * il],
                    kv_parts[2 * il + 1],
                ],
                d,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_QKV, &qkv, (q_dim + 2 * kv_dim) as u32, d as u32)?;
            let o = pack_any_matrix(
                &n(il, "attn_output"),
                &[matrix_part(gguf, &n(il, "attn_output"), q_dim, d)?],
                q_dim,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_O, &o, d as u32, q_dim as u32)?;
            let gu = pack_any_matrix(
                &n(il, "ffn_gate"),
                &[
                    matrix_part(gguf, &n(il, "ffn_gate"), d, ff)?,
                    matrix_part(gguf, &n(il, "ffn_up"), d, ff)?,
                ],
                d,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_GU, &gu, (2 * ff) as u32, d as u32)?;
            let down = pack_any_matrix(
                &n(il, "ffn_down"),
                &[matrix_part(gguf, &n(il, "ffn_down"), ff, d)?],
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
        if self.opts.drafter_shortlist >= 16 {
            if let Some(shortlist) =
                build_drafter_shortlist(target_gguf, vocab, self.opts.drafter_shortlist)
            {
                dfl.set_shortlist(&shortlist)?;
            }
        }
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

    /// Bytes held on the device(s) by the target (including TP=2 Shard 1), drafter, and optional vision tower.
    pub fn device_bytes(&self) -> Result<u64> {
        let mut total = self.ctx.device_bytes()?;
        if let Some(c1) = &self.ctx_shard1 {
            total += c1.device_bytes()?;
        }
        if let Some(d) = &self.drafter {
            total += d.dfl.device_bytes()?;
        }
        if let Some(v) = &self.vision {
            total += v.device_bytes()?;
        }
        Ok(total)
    }

    pub fn device0_bytes(&self) -> Result<u64> {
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
        let mut vis = CudaGlimmerVision::load_with_mode(
            mmproj_gguf,
            self.config.hidden_size,
            self.config.rms_norm_eps,
            self.opts.vision_dynamic,
        )?;
        if let Ok((ptr, bytes)) = self.ctx.borrow_scratch() {
            let _ = vis.set_scratch(ptr, bytes);
        }
        self.vision = Some(vis);
        Ok(())
    }

    pub fn encode_image(&mut self, image_bytes: &[u8]) -> Result<(usize, Vec<f32>)> {
        let scratch = self.ctx.borrow_scratch().ok();
        let vis = self.vision.as_mut().ok_or_else(|| {
            EngineError::Unsupported(
                "multimodal image input requires --mmproj (mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)"
                    .into(),
            )
        })?;
        if let Some((ptr, bytes)) = scratch {
            let _ = vis.set_scratch(ptr, bytes);
        }
        vis.encode_image(image_bytes)
    }

    pub fn encode_images_batch(&mut self, payloads: &[&[u8]]) -> Result<Vec<(usize, Vec<f32>)>> {
        let scratch = self.ctx.borrow_scratch().ok();
        let vis = self.vision.as_mut().ok_or_else(|| {
            EngineError::Unsupported(
                "multimodal image input requires --mmproj (mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)"
                    .into(),
            )
        })?;
        if let Some((ptr, bytes)) = scratch {
            let _ = vis.set_scratch(ptr, bytes);
        }
        vis.encode_images_batch(payloads)
    }

    pub fn encode_media_batch(
        &mut self,
        media: &[GlimmerRawImage],
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        let scratch = self.ctx.borrow_scratch().ok();
        let vis = self.vision.as_mut().ok_or_else(|| {
            EngineError::Unsupported(
                "multimodal image/video input requires --mmproj (mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)"
                    .into(),
            )
        })?;
        if let Some((ptr, bytes)) = scratch {
            let _ = vis.set_scratch(ptr, bytes);
        }
        vis.encode_raw_media_batch(media)
    }

    pub fn max_slots(&self) -> u32 {
        self.ctx.max_slots().unwrap_or_else(|_| self.ctx.desc().max_slots.max(1)).max(1)
    }

    pub fn dfl_max_slots(&self) -> u32 {
        self.drafter
            .as_ref()
            .and_then(|d| d.dfl.max_slots().ok())
            .unwrap_or(0)
    }

    pub fn free_pages(&self) -> Result<u32> {
        Ok(self.ctx.free_pages()?)
    }

    pub fn total_pages(&self) -> Result<u32> {
        Ok(self.ctx.total_pages()?)
    }

    /// Returns `(used_pages, max_pages, evicted_pages_total, promoted_pages_total)` for the
    /// Tier-2 Pinned Host DRAM Radix KV Cache.
    pub fn host_kv_stats(&self) -> Result<(u32, u32, u64, u64)> {
        Ok(self.ctx.host_kv_stats()?)
    }

    /// Dynamically loads a GGUF LoRA adapter into device memory and registers `name`.
    pub fn load_lora_gguf(&mut self, name: &str, path: &Path, default_scale: f32) -> Result<u32> {
        if self.loaded_loras.len() >= GLM_MAX_LORAS {
            return Err(EngineError::InvalidConfig(format!(
                "maximum of {GLM_MAX_LORAS} hot-swappable LoRAs already loaded"
            )));
        }
        if self.loaded_loras.iter().any(|(n, _, _)| n == name) {
            return Err(EngineError::InvalidConfig(format!(
                "duplicate LoRA adapter name '{name}'"
            )));
        }
        let lg = GgufFile::open(path)?;
        let parsed = parse_lora_gguf_adapter(&lg, &self.config)?;
        let (q_dim, kv_dim, ff) = (self.config.q_dim(), self.config.kv_dim(), self.config.ff_dim);
        let (q_dim_0, kv_dim_0, ff_0, ff_1) = if self.opts.tp == 2 {
            let fg = ff / 256;
            (q_dim / 2, kv_dim / 2, fg.div_ceil(2) * 256, (fg / 2) * 256)
        } else {
            (q_dim, kv_dim, ff, 0)
        };
        let lid = upload_lora_shard(
            &mut self.ctx,
            &parsed,
            self.opts.tp,
            0,
            q_dim_0,
            kv_dim_0,
            ff_0,
            ff_1,
        )?;
        if let Some(ref mut c1) = self.ctx_shard1 {
            upload_lora_shard(c1, &parsed, 2, 1, q_dim_0, kv_dim_0, ff_0, ff_1)?;
        }
        self.loaded_loras
            .push((name.to_string(), lid, default_scale));
        Ok(lid)
    }

    /// Lists all registered hot-swappable LoRA adapters `(name, lora_id, default_scale)`.
    pub fn loaded_loras(&self) -> &[(String, u32, f32)] {
        &self.loaded_loras
    }

    /// Resolves a registered LoRA adapter name to `(lora_id, default_scale)`.
    pub fn resolve_lora(&self, name: &str) -> Option<(u32, f32)> {
        self.loaded_loras
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|&(_, id, sc)| (id, sc))
    }

    /// O(1) sub-microsecond per-slot LoRA binding (`lora_id == 0` selects the base model).
    pub fn set_slot_lora(&mut self, slot: u32, lora_id: u32, scale: f32) -> Result<()> {
        let eff_id = if lora_id == 0 || scale == 0.0 { 0 } else { lora_id };
        let eff_scale = if eff_id == 0 { 0.0 } else { scale };
        let key = (eff_id, eff_scale.to_bits());
        if let Some(cur) = self.slot_loras.get(slot as usize).copied() {
            if cur != key && slot == 0 && !self.tokens.is_empty() {
                // Prevent single-stream Slot 0 host token history from reusing KV generated under a different LoRA.
                self.reset()?;
            }
        }
        self.ctx.set_slot_lora(slot, eff_id, eff_scale)?;
        if let Some(entry) = self.slot_loras.get_mut(slot as usize) {
            *entry = key;
        }
        Ok(())
    }

    /// Uploads a `[ceil(vocab / 32)]` GPU token bitmask (`1` = allowed, `0` = masked to `-INF`)
    /// into device mask row `mask_slot` (`0 <= mask_slot < GLM_MAX_TOK`).
    pub fn set_logit_mask(&mut self, mask_slot: u32, mask_words: &[u32]) -> Result<()> {
        Ok(self.ctx.set_logit_mask(mask_slot, mask_words)?)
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
        if len == 0 {
            self.sam.reset();
        }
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
        let final_pos = self.tokens.len() + tokens.len();
        let dfl_win = self
            .drafter
            .as_ref()
            .map_or(0usize, |d| d.dfl.desc().window as usize);
        let dfl_needed_from = if dfl_win > 0 && self.opts.paged_swa {
            let snap_end = if self.opts.radix_cache && final_pos >= GLM_PAGE_TOKENS {
                (final_pos / GLM_PAGE_TOKENS) * GLM_PAGE_TOKENS
            } else {
                final_pos
            };
            snap_end.saturating_sub(dfl_win)
        } else {
            0
        };
        for (i, chunk) in tokens.chunks(self.opts.max_tok).enumerate() {
            let is_last = i + 1 == n_chunks;
            let head = if is_last { GlmHead::Last } else { GlmHead::None };
            let next_pos = self.tokens.len() + chunk.len();
            let skip_dfl = dfl_needed_from > 0 && next_pos <= dfl_needed_from && !is_last;
            if skip_dfl {
                self.ctx.set_skip_taps(true)?;
            }
            self.pass(chunk, head)?;
            if let Some(d) = &mut self.drafter {
                if skip_dfl {
                    d.dfl.advance_slot(0, chunk.len() as u32)?;
                } else {
                    d.dfl.inject(chunk.len() as u32)?;
                }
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

    /// Uploads a sorted, 16-aligned token-ID shortlist to repack the DFlash-2 drafter LM head on GPU.
    pub fn set_drafter_shortlist(&mut self, token_ids: &[u32]) -> Result<()> {
        let d = self
            .drafter
            .as_mut()
            .ok_or_else(|| EngineError::InvalidArgument("no drafter is loaded".into()))?;
        Ok(d.dfl.set_shortlist(token_ids)?)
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
        let use_adaptive = self.opts.adaptive_tree && self.config.hidden_size >= 2048;
        let (mut tree_cand, mut tree_scores) = (Vec::new(), Vec::new());
        let (mut tree_cand2, mut tree_scores2) = (Vec::new(), Vec::new());
        let mut tree_parent: Vec<u8> = Vec::new();
        let mut tree_keep: Vec<u32> = Vec::new();
        let mut prev_root_lkp_hit = false;
        let mut prefetched_draft: Option<(u32, usize, Vec<u32>)> = None;
        while !stop_ids.contains(&anchor) && out.len() < max_new {
            self.sam.sync_to(&self.tokens);
            let k = n_draft.min(max_new - out.len() - 1);
            let mut draft = Vec::new();
            let mut n_block = 0usize;
            let mut root_graft: Vec<u32> = Vec::new();
            let mut used_root_bypass = false;
            if k > 0 {
                let total_room = (max_new - out.len() - 1)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1));
                if tree_nodes > 0 && self.opts.lookup > 0 && total_room >= 4 {
                    let bypass_cap = 47.min(self.opts.lookup).min(total_room);
                    let (lkp_cont, matched) = self.sam.lookup(
                        anchor,
                        self.opts.lookup_min_match.max(3),
                        bypass_cap,
                        16_384,
                    );
                    let strong_req = if prev_root_lkp_hit {
                        6
                    } else {
                        self.opts.lookup_strong_match.max(8)
                    };
                    if matched >= strong_req && lkp_cont.len() >= 4 {
                        prefetched_draft = None;
                        draft = lkp_cont;
                        n_block = 0;
                        used_root_bypass = true;
                        stats.lookup_drafted += draft.len();
                    } else if matched >= self.opts.lookup_min_match.max(3) && !lkp_cont.is_empty() {
                        root_graft = lkp_cont;
                        root_graft.truncate(8.min(total_room));
                    }
                }
                if !used_root_bypass {
                    draft = match prefetched_draft.take() {
                        Some((pa, pk, pd)) if pa == anchor && pk == k => pd,
                        _ => {
                            let td = Instant::now();
                            let d0 = self.draft(anchor, k, p_min)?.0;
                            stats.draft_secs += td.elapsed().as_secs_f64();
                            d0
                        }
                    };
                    edit_draft(stats.spec.steps, &mut draft);
                    draft.truncate(k);
                    n_block = draft.len();
                    // Room after the block: tokens still wanted, and context positions.
                    let room = (max_new - out.len() - 1 - n_block)
                        .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1 + n_block));
                    let strong = self.opts.lookup_strong_match;
                    if tree_nodes == 0
                        && lookup_max.min(room) > 0
                        && n_block == n_draft
                        && n_draft > 0
                        && (lookup_level > 0 || strong > 0)
                    {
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
                }
                stats.spec.steps += 1;
                stats.spec.drafted += draft.len();
                stats.pass_tokens += 1 + draft.len();
            } else {
                prefetched_draft = None;
                stats.spec.plain_steps += 1;
            }

            let mut use_tree = !used_root_bypass
                && tree_nodes > 0
                && n_block > 0
                && draft.len() == n_block
                && self.tokens.len() + 1 + n_block <= self.opts.ctx_len;
            let (mut nodes, mut parents) = (Vec::new(), Vec::new());
            let pos0 = self.tokens.len();
            if use_tree {
                let top_k = {
                    let d = self.drafter.as_ref().expect("checked above");
                    d.dfl.lattice(n_block, &mut tree_cand, &mut tree_scores)?;
                    d.config.selector_top_k
                };
                let tree_cap = tree_nodes.min(self.opts.max_tok.saturating_sub(1));
                let chain_room = (max_new - out.len() - 1)
                    .min(self.opts.ctx_len.saturating_sub(pos0 + 1))
                    .saturating_sub(n_block);
                let mut chained_two_blocks = false;
                if use_adaptive && n_block == 15 && tree_cap >= 31 && root_graft.is_empty() && chain_room >= 4 {
                    let (spine_p, tip_tok) =
                        spine_cumulative_prob(&tree_cand, &tree_scores, top_k, n_block);
                    if spine_p >= TWO_BLOCK_CHAIN_MIN_SPINE_PROB {
                        let k2 = 15.min(chain_room);
                        let dfl_cap_ok = self.drafter.as_ref().is_some_and(|d| {
                            (pos0 + n_block + k2 + 1) <= d.dfl.desc().ctx_cap as usize
                        });
                        if dfl_cap_ok {
                            let mut c_tok = [0u32; GLM_MAX_BLOCK];
                            let mut c_conf = [0.0f32; GLM_MAX_BLOCK];
                            let td2 = Instant::now();
                            let d = self.drafter.as_mut().expect("checked above");
                            d.dfl.draft_chained_slot(
                                0,
                                n_block as u32,
                                tip_tok,
                                (k2 + 1) as u32,
                                p_min,
                                &mut c_tok,
                                &mut c_conf,
                            )?;
                            stats.draft_secs += td2.elapsed().as_secs_f64();
                            d.dfl.lattice(k2, &mut tree_cand2, &mut tree_scores2)?;
                            (nodes, parents) = chain_two_block_draft_tree(
                                &tree_cand,
                                &tree_scores,
                                n_block,
                                spine_p,
                                &tree_cand2,
                                &tree_scores2,
                                k2,
                                top_k,
                                tree_cap,
                                use_adaptive,
                                pos0,
                            );
                            chained_two_blocks = !nodes.is_empty();
                        }
                    }
                }
                if !chained_two_blocks {
                    let sam_ctx = if self.opts.lookup > 0 {
                        Some((&self.sam, anchor))
                    } else {
                        None
                    };
                    (nodes, parents) = draft_tree_with_graft_and_sam(
                        &tree_cand,
                        &tree_scores,
                        top_k,
                        n_block,
                        tree_cap,
                        &root_graft,
                        sam_ctx,
                        use_adaptive,
                        pos0,
                    );
                }
                // A tree that is one chain of the block's length goes as a plain window, which
                // is the cheaper pass.
                if nodes.len() == draft.len() && parents.iter().enumerate().all(|(i, &p)| p as usize == i) {
                    draft.copy_from_slice(&nodes);
                    use_tree = false;
                }
            }
            let mut emitted = 0usize;
            let mut accepted = 0usize;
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
                for &i in &tree_keep {
                    self.tokens.push(window[i as usize]);
                }
                self.sam.sync_to(&self.tokens);
                let next_anchor = out[out.len() - 1];
                let next_k = n_draft.min(max_new.saturating_sub(out.len() + 1));
                let will_continue = !stop_ids.contains(&next_anchor) && out.len() < max_new && next_k > 0;
                let next_total_room = max_new
                    .saturating_sub(out.len() + 1)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1));
                let next_will_bypass = if will_continue && tree_nodes > 0 && self.opts.lookup > 0 && next_total_room >= 4 {
                    let bcap = 47.min(self.opts.lookup).min(next_total_room);
                    let (lc, mlen) = self.sam.lookup(
                        next_anchor,
                        self.opts.lookup_min_match.max(3),
                        bcap,
                        16_384,
                    );
                    mlen >= self.opts.lookup_strong_match.max(8) && lc.len() >= 4
                } else {
                    false
                };
                let dfl_room_ok = self.drafter.as_ref().is_some_and(|d| {
                    self.tokens.len() + next_k + 1 + GLM_MAX_BLOCK <= d.dfl.desc().ctx_cap as usize
                });
                if will_continue && !next_will_bypass && dfl_room_ok {
                    let mut f_tok = [0u32; GLM_MAX_BLOCK];
                    let mut f_conf = [0.0f32; GLM_MAX_BLOCK];
                    let td = Instant::now();
                    let d = self.drafter.as_mut().expect("checked above");
                    let n_got = self.ctx.tree_commit_inject_draft_slot(
                        &mut d.dfl,
                        0,
                        &tree_keep,
                        next_anchor,
                        (next_k + 1) as u32,
                        p_min,
                        &mut f_tok,
                        &mut f_conf,
                    )?;
                    stats.draft_secs += td.elapsed().as_secs_f64();
                    prefetched_draft = Some((next_anchor, next_k, f_tok[..n_got].to_vec()));
                } else {
                    self.ctx.tree_commit(&tree_keep)?;
                    if let Some(d) = &mut self.drafter {
                        d.dfl.inject(emitted as u32)?;
                    }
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
                if used_root_bypass {
                    stats.lookup_accepted += accepted;
                    prev_root_lkp_hit = accepted >= 4;
                } else {
                    prev_root_lkp_hit = false;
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
        let final_pos = self.tokens.len() + suffix.len();
        let dfl_win = self
            .drafter
            .as_ref()
            .map_or(0usize, |dr| dr.dfl.desc().window as usize);
        let dfl_needed_from = if dfl_win > 0 && self.opts.paged_swa {
            let first_img = images
                .iter()
                .map(|s| s.token_offset)
                .min()
                .unwrap_or(usize::MAX);
            let valid_text = final_pos.min(first_img);
            let snap_end = if self.opts.radix_cache && valid_text >= GLM_PAGE_TOKENS {
                (valid_text / GLM_PAGE_TOKENS) * GLM_PAGE_TOKENS
            } else {
                final_pos
            };
            snap_end.saturating_sub(dfl_win).min(final_pos.saturating_sub(dfl_win))
        } else {
            0
        };
        let mut cursor = base_offset;
        for (i, chunk) in suffix.chunks(self.opts.max_tok).enumerate() {
            let is_last = i + 1 == n_chunks;
            let head = if is_last {
                GlmHead::Last
            } else {
                GlmHead::None
            };
            let next_pos = self.tokens.len() + chunk.len();
            let skip_dfl = dfl_needed_from > 0 && next_pos <= dfl_needed_from && !is_last;
            if skip_dfl {
                self.ctx.set_skip_taps(true)?;
            }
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
                if skip_dfl {
                    dfl.dfl.advance_slot(0, chunk.len() as u32)?;
                } else {
                    dfl.dfl.inject(chunk.len() as u32)?;
                }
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
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, GlimmerRunStats, StopReason)> {
        self.generate_stream_with_options(
            prompt,
            images,
            max_new,
            stop_ids,
            sampling,
            n_draft,
            GlimmerStreamOptions {
                reuse_prefix,
                ..Default::default()
            },
            &[],
            on_token,
        )
    }

    /// Full streaming server generation supporting multimodal image spans, cold-nonce-guarded
    /// prefix KV cache reuse (`stats.cached_tokens`), `min_tokens` / `ignore_eos`, soft
    /// thinking-budget KV close-tag injection, greedy DFlash-2 draft-tree + copy-lookup
    /// decoding, and exact non-greedy stochastic verification.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_with_options(
        &mut self,
        prompt: &[u32],
        images: &[GlimmerImageSpan],
        max_new: usize,
        stop_ids: &[u32],
        sampling: SamplingParams,
        n_draft: usize,
        stream_opts: GlimmerStreamOptions,
        think_close_tokens: &[u32],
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

        let reuse_prefix = stream_opts.reuse_prefix;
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

        let mut common = if reuse_prefix && !self.tokens.is_empty() {
            self.tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(reuse_cap)
        } else {
            0
        };
        let radix_possible = (reuse_cap / GLM_PAGE_TOKENS) * GLM_PAGE_TOKENS;
        if reuse_prefix && self.opts.radix_cache && self.opts.paged_swa && common < radix_possible {
            self.reset()?;
            common = 0;
            let matched = self.ctx.radix_match_and_load(
                self.drafter.as_mut().map(|d| &mut d.dfl),
                0,
                prompt,
                reuse_cap as u32,
            )? as usize;
            if matched >= stream_opts.min_prefix_reuse_tokens && matched > 0 {
                self.tokens.extend_from_slice(&prompt[..matched]);
                common = matched;
            } else if matched > 0 {
                self.reset()?;
            }
        } else if common >= stream_opts.min_prefix_reuse_tokens && common > 0 {
            self.truncate(common)?;
        } else {
            self.reset()?;
            common = 0;
        }
        let suffix = &prompt[common..];

        let is_greedy = sampling.is_greedy();
        let mut sampler = Sampler::new(sampling);
        let use_dflash = self.drafter.is_some() && n_draft > 0;
        let n_draft = if use_dflash { n_draft.min(self.max_draft()) } else { 0 };

        let mut stats = GlimmerRunStats {
            prompt_tokens: prompt.len(),
            cached_tokens: common,
            ..Default::default()
        };
        if n_draft > 0 {
            stats.spec.hist = vec![0; n_draft + 1];
        }

        let t0 = Instant::now();
        let valid_text_prefix = prompt.len().min(first_img_off);
        let radix_target = (valid_text_prefix / GLM_PAGE_TOKENS) * GLM_PAGE_TOKENS;
        let greedy_first = if images.is_empty() {
            let g = self.prefill(suffix)?;
            if self.opts.radix_cache && self.opts.paged_swa && radix_target >= GLM_PAGE_TOKENS {
                let _ = self.ctx.radix_insert(
                    self.drafter.as_ref().map(|d| &d.dfl),
                    0,
                    prompt,
                    radix_target as u32,
                );
            }
            g
        } else {
            if self.opts.radix_cache
                && self.opts.paged_swa
                && radix_target > common
                && radix_target >= GLM_PAGE_TOKENS
                && radix_target < prompt.len()
            {
                let pre_text = &prompt[common..radix_target];
                self.prefill(pre_text)?;
                let _ = self.ctx.radix_insert(
                    self.drafter.as_ref().map(|d| &d.dfl),
                    0,
                    prompt,
                    radix_target as u32,
                );
                self.prefill_with_images(&prompt[radix_target..], radix_target, images)?
            } else {
                self.prefill_with_images(suffix, common, images)?
            }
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
        let suppress_first = stream_opts.ignore_eos || 0 < stream_opts.min_tokens;
        if !suppress_first && stop_ids.contains(&anchor) {
            return Ok((out, stats, StopReason::Eos));
        }

        let mut in_thinking =
            stream_opts.thinking_budget.is_some() && !think_close_tokens.is_empty();
        let mut budget_injected = false;
        if Some(anchor) == stream_opts.eom_token_id {
            in_thinking = false;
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
                if in_thinking && !budget_injected {
                    if let Some(b) = stream_opts.thinking_budget {
                        if out.len() >= b
                            && out.len() + think_close_tokens.len() < max_new
                            && self.tokens.len() + 1 + think_close_tokens.len() <= self.opts.ctx_len
                        {
                            budget_injected = true;
                            in_thinking = false;
                            let mut inj = Vec::with_capacity(1 + think_close_tokens.len());
                            inj.push(anchor);
                            inj.extend_from_slice(think_close_tokens);
                            self.pass(&inj, GlmHead::Last)?;
                            if let Some(d) = &mut self.drafter {
                                d.dfl.inject(inj.len() as u32)?;
                            }
                            let mut cancelled = false;
                            for &ct in think_close_tokens {
                                out.push(ct);
                                if !on_token(ct) {
                                    cancelled = true;
                                    break;
                                }
                            }
                            if cancelled {
                                stop_reason = StopReason::Stop;
                                break;
                            }
                            anchor = if is_greedy {
                                self.out_tok[0]
                            } else {
                                let logits = self.ctx.logits((inj.len() - 1) as u32)?;
                                sampler.sample_with_history(&logits, &self.tokens)
                            };
                            let suppress_stop =
                                stream_opts.ignore_eos || out.len() < stream_opts.min_tokens;
                            if !suppress_stop && stop_ids.contains(&anchor) {
                                stop_reason = StopReason::Eos;
                                break;
                            }
                            out.push(anchor);
                            if !on_token(anchor) {
                                stop_reason = StopReason::Stop;
                                break;
                            }
                            continue;
                        }
                    }
                }
                let greedy_next = self.step(anchor)?;
                stats.spec.plain_steps += 1;
                anchor = if is_greedy {
                    greedy_next
                } else {
                    let logits = self.ctx.logits(0)?;
                    sampler.sample_with_history(&logits, &self.tokens)
                };
                if Some(anchor) == stream_opts.eom_token_id {
                    in_thinking = false;
                }
                let suppress_stop = stream_opts.ignore_eos || out.len() < stream_opts.min_tokens;
                if !suppress_stop && stop_ids.contains(&anchor) {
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
        let use_adaptive = self.opts.adaptive_tree && self.config.hidden_size >= 2048;
        let (mut tree_cand, mut tree_scores) = (Vec::new(), Vec::new());
        let (mut tree_cand2, mut tree_scores2) = (Vec::new(), Vec::new());
        let mut tree_parent: Vec<u8> = Vec::new();
        let mut tree_keep: Vec<u32> = Vec::new();
        let mut stop_reason = StopReason::Length;
        let mut finished = false;
        let mut prev_root_lkp_hit = false;
        let mut prefetched_draft: Option<(u32, usize, Vec<u32>)> = None;

        while !finished && out.len() < max_new {
            if in_thinking && !budget_injected {
                if let Some(b) = stream_opts.thinking_budget {
                    if out.len() >= b
                        && out.len() + think_close_tokens.len() < max_new
                        && self.tokens.len() + 1 + think_close_tokens.len() <= self.opts.ctx_len
                    {
                        prefetched_draft = None;
                        budget_injected = true;
                        in_thinking = false;
                        let mut inj = Vec::with_capacity(1 + think_close_tokens.len());
                        inj.push(anchor);
                        inj.extend_from_slice(think_close_tokens);
                        let tt = Instant::now();
                        self.pass(&inj, GlmHead::Last)?;
                        stats.target_secs += tt.elapsed().as_secs_f64();
                        if let Some(d) = &mut self.drafter {
                            d.dfl.inject(inj.len() as u32)?;
                        }
                        let mut cancelled = false;
                        for &ct in think_close_tokens {
                            out.push(ct);
                            if !on_token(ct) {
                                cancelled = true;
                                break;
                            }
                        }
                        if cancelled {
                            stop_reason = StopReason::Stop;
                            break;
                        }
                        anchor = if is_greedy {
                            self.out_tok[0]
                        } else {
                            let logits = self.ctx.logits((inj.len() - 1) as u32)?;
                            sampler.sample_with_history(&logits, &self.tokens)
                        };
                        let suppress_stop =
                            stream_opts.ignore_eos || out.len() < stream_opts.min_tokens;
                        if !suppress_stop && stop_ids.contains(&anchor) {
                            stop_reason = StopReason::Eos;
                            break;
                        }
                        out.push(anchor);
                        if !on_token(anchor) {
                            stop_reason = StopReason::Stop;
                            break;
                        }
                        continue;
                    }
                }
            }
            self.sam.sync_to(&self.tokens);
            let k = n_draft.min(max_new - out.len() - 1);
            let mut draft = Vec::new();
            let mut n_block = 0usize;
            let mut root_graft: Vec<u32> = Vec::new();
            let mut used_root_bypass = false;
            if k > 0 {
                let total_room = (max_new - out.len() - 1)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1));
                if tree_nodes > 0 && self.opts.lookup > 0 && total_room >= 4 {
                    let bypass_cap = 47.min(self.opts.lookup).min(total_room);
                    let (lkp_cont, matched) = self.sam.lookup(
                        anchor,
                        self.opts.lookup_min_match.max(3),
                        bypass_cap,
                        16_384,
                    );
                    let strong_req = if prev_root_lkp_hit {
                        6
                    } else {
                        self.opts.lookup_strong_match.max(8)
                    };
                    if matched >= strong_req && lkp_cont.len() >= 4 {
                        prefetched_draft = None;
                        draft = lkp_cont;
                        n_block = 0;
                        used_root_bypass = true;
                        stats.lookup_drafted += draft.len();
                    } else if matched >= self.opts.lookup_min_match.max(3) && !lkp_cont.is_empty() {
                        root_graft = lkp_cont;
                        root_graft.truncate(8.min(total_room));
                    }
                }
                if !used_root_bypass {
                    draft = match prefetched_draft.take() {
                        Some((pa, pk, pd)) if pa == anchor && pk == k => pd,
                        _ => {
                            let td = Instant::now();
                            let d0 = self.draft(anchor, k, 0.0)?.0;
                            stats.draft_secs += td.elapsed().as_secs_f64();
                            d0
                        }
                    };
                    draft.truncate(k);
                    n_block = draft.len();
                    let room = (max_new - out.len() - 1 - n_block)
                        .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1 + n_block));
                    let strong = self.opts.lookup_strong_match;
                    if tree_nodes == 0
                        && lookup_max.min(room) > 0
                        && n_block == n_draft
                        && n_draft > 0
                        && (lookup_level > 0 || strong > 0)
                    {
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
                }
                stats.spec.steps += 1;
                stats.spec.drafted += draft.len();
                stats.pass_tokens += 1 + draft.len();
            } else {
                prefetched_draft = None;
                stats.spec.plain_steps += 1;
            }

            let mut use_tree = !used_root_bypass
                && tree_nodes > 0
                && n_block > 0
                && draft.len() == n_block
                && self.tokens.len() + 1 + n_block <= self.opts.ctx_len;
            let (mut nodes, mut parents) = (Vec::new(), Vec::new());
            let pos0 = self.tokens.len();
            if use_tree {
                let top_k = {
                    let d = self.drafter.as_ref().expect("checked above");
                    d.dfl.lattice(n_block, &mut tree_cand, &mut tree_scores)?;
                    d.config.selector_top_k
                };
                let tree_cap = tree_nodes.min(self.opts.max_tok.saturating_sub(1));
                let chain_room = (max_new - out.len() - 1)
                    .min(self.opts.ctx_len.saturating_sub(pos0 + 1))
                    .saturating_sub(n_block);
                let mut chained_two_blocks = false;
                if use_adaptive && n_block == 15 && tree_cap >= 31 && root_graft.is_empty() && chain_room >= 4 {
                    let (spine_p, tip_tok) =
                        spine_cumulative_prob(&tree_cand, &tree_scores, top_k, n_block);
                    if spine_p >= TWO_BLOCK_CHAIN_MIN_SPINE_PROB {
                        let k2 = 15.min(chain_room);
                        let dfl_cap_ok = self.drafter.as_ref().is_some_and(|d| {
                            (pos0 + n_block + k2 + 1) <= d.dfl.desc().ctx_cap as usize
                        });
                        if dfl_cap_ok {
                            let mut c_tok = [0u32; GLM_MAX_BLOCK];
                            let mut c_conf = [0.0f32; GLM_MAX_BLOCK];
                            let td2 = Instant::now();
                            let d = self.drafter.as_mut().expect("checked above");
                            d.dfl.draft_chained_slot(
                                0,
                                n_block as u32,
                                tip_tok,
                                (k2 + 1) as u32,
                                0.0,
                                &mut c_tok,
                                &mut c_conf,
                            )?;
                            stats.draft_secs += td2.elapsed().as_secs_f64();
                            d.dfl.lattice(k2, &mut tree_cand2, &mut tree_scores2)?;
                            (nodes, parents) = chain_two_block_draft_tree(
                                &tree_cand,
                                &tree_scores,
                                n_block,
                                spine_p,
                                &tree_cand2,
                                &tree_scores2,
                                k2,
                                top_k,
                                tree_cap,
                                use_adaptive,
                                pos0,
                            );
                            chained_two_blocks = !nodes.is_empty();
                        }
                    }
                }
                if !chained_two_blocks {
                    let sam_ctx = if self.opts.lookup > 0 {
                        Some((&self.sam, anchor))
                    } else {
                        None
                    };
                    (nodes, parents) = draft_tree_with_graft_and_sam(
                        &tree_cand,
                        &tree_scores,
                        top_k,
                        n_block,
                        tree_cap,
                        &root_graft,
                        sam_ctx,
                        use_adaptive,
                        pos0,
                    );
                }
                if nodes.len() == draft.len() && parents.iter().enumerate().all(|(i, &p)| p as usize == i) {
                    draft.copy_from_slice(&nodes);
                    use_tree = false;
                }
            }

            let mut accepted = 0usize;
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
                let use_gpu_tree_sample = !is_greedy && !sampling.has_penalties();
                let gpu_sp = if use_gpu_tree_sample {
                    Some(loopy_cuda::glimmer::GlmSampleParam {
                        temp: sampling.temperature,
                        top_p: sampling.top_p,
                        min_p: sampling.min_p,
                        top_k: sampling.top_k as u32,
                        rng_u: sampler.next_uniform_f32(),
                        has_mask: 0,
                        mask_slot: 0,
                    })
                } else {
                    None
                };
                let tt = Instant::now();
                self.ctx.forward_tree_sampled(&window, &tree_parent, gpu_sp, &mut self.out_tok, &mut self.out_val)?;
                stats.target_secs += tt.elapsed().as_secs_f64();

                tree_keep.clear();
                tree_keep.push(0);
                let mut cur = 0usize;
                loop {
                    let g = if is_greedy || use_gpu_tree_sample {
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
                    if Some(g) == stream_opts.eom_token_id {
                        in_thinking = false;
                    }
                    let suppress_stop =
                        stream_opts.ignore_eos || out.len() < stream_opts.min_tokens;
                    if !suppress_stop && stop_ids.contains(&g) {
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
                    if in_thinking && !budget_injected {
                        if let Some(b) = stream_opts.thinking_budget {
                            if out.len() >= b {
                                break;
                            }
                        }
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
                for &i in &tree_keep {
                    self.tokens.push(window[i as usize]);
                }
                self.sam.sync_to(&self.tokens);
                let next_anchor = out[out.len() - 1];
                let next_k = n_draft.min(max_new.saturating_sub(out.len() + 1));
                let hit_think_budget = in_thinking
                    && !budget_injected
                    && stream_opts.thinking_budget.is_some_and(|b| out.len() >= b);
                let will_continue =
                    !finished && !hit_think_budget && out.len() < max_new && next_k > 0;
                let next_total_room = max_new
                    .saturating_sub(out.len() + 1)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1));
                let next_will_bypass = if will_continue
                    && tree_nodes > 0
                    && self.opts.lookup > 0
                    && next_total_room >= 4
                {
                    let bcap = 47.min(self.opts.lookup).min(next_total_room);
                    let (lc, mlen) = self.sam.lookup(
                        next_anchor,
                        self.opts.lookup_min_match.max(3),
                        bcap,
                        16_384,
                    );
                    mlen >= self.opts.lookup_strong_match.max(8) && lc.len() >= 4
                } else {
                    false
                };
                let dfl_room_ok = self.drafter.as_ref().is_some_and(|d| {
                    self.tokens.len() + next_k + 1 + GLM_MAX_BLOCK <= d.dfl.desc().ctx_cap as usize
                });
                if will_continue && !next_will_bypass && dfl_room_ok {
                    let mut f_tok = [0u32; GLM_MAX_BLOCK];
                    let mut f_conf = [0.0f32; GLM_MAX_BLOCK];
                    let td = Instant::now();
                    let d = self.drafter.as_mut().expect("checked above");
                    let n_got = self.ctx.tree_commit_inject_draft_slot(
                        &mut d.dfl,
                        0,
                        &tree_keep,
                        next_anchor,
                        (next_k + 1) as u32,
                        0.0,
                        &mut f_tok,
                        &mut f_conf,
                    )?;
                    stats.draft_secs += td.elapsed().as_secs_f64();
                    prefetched_draft = Some((next_anchor, next_k, f_tok[..n_got].to_vec()));
                } else {
                    self.ctx.tree_commit(&tree_keep)?;
                    if let Some(d) = &mut self.drafter {
                        d.dfl.inject(tree_keep.len() as u32)?;
                    }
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
                    if Some(g) == stream_opts.eom_token_id {
                        in_thinking = false;
                    }
                    let suppress_stop =
                        stream_opts.ignore_eos || out.len() < stream_opts.min_tokens;
                    if !suppress_stop && stop_ids.contains(&g) {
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
                    if in_thinking && !budget_injected {
                        if let Some(b) = stream_opts.thinking_budget {
                            if out.len() >= b {
                                break;
                            }
                        }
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
                if used_root_bypass {
                    stats.lookup_accepted += accepted;
                    prev_root_lkp_hit = accepted >= 4;
                } else {
                    prev_root_lkp_hit = false;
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
            }
            anchor = out[out.len() - 1];
        }
        stats.decode_secs = t1.elapsed().as_secs_f64();
        stats.generated = out.len();
        Ok((out, stats, stop_reason))
    }

    // ---- Multi-slot Paged Continuous Batching primitives ----

    /// Clears Slot 0's single-stream prefix cache and DFlash-2 context before/after multi-slot
    /// batched execution resets Slot 0.
    pub fn invalidate_single_stream_cache(&mut self) -> Result<()> {
        if let Some(d) = &mut self.drafter {
            d.dfl.truncate(0)?;
        }
        self.tokens.clear();
        self.sam.reset();
        self.unreusable_from = None;
        self.tree_tokens.clear();
        Ok(())
    }

    /// Detaches Slot 0's host-side single-stream history during `C=1 -> C>=2` live handoff
    /// while preserving Slot 0's DFlash-2 KV ring so multi-slot speculative decoding stays aligned.
    pub fn detach_single_stream_slot0(&mut self) {
        self.tokens.clear();
        self.sam.reset();
        self.unreusable_from = None;
        self.tree_tokens.clear();
    }

    /// Resets `slot` to length 0 and returns any unshared global KV pages to the shared free pool.
    pub fn reset_slot(&mut self, slot: u32) -> Result<()> {
        if self.last_slot_lkp_hit == Some(slot) {
            self.last_slot_lkp_hit = None;
        }
        if let Some(s) = self.slot_sams.get_mut(slot as usize) {
            s.reset();
        }
        if slot == 0 {
            self.invalidate_single_stream_cache()?;
        } else if let Some(d) = &mut self.drafter {
            if slot < d.dfl.max_slots().unwrap_or(0) {
                let _ = d.dfl.truncate_slot(slot, 0);
            }
        }
        self.ctx.truncate_slot(slot, 0)?;
        self.set_slot_lora(slot, 0, 0.0)?;
        Ok(())
    }

    /// Matches cached 256-token prefix blocks in the Paged Radix Prefix Cache on empty `slot`,
    /// binding Copy-on-Write shared global KV pages and restoring SWA ring tails (target + drafter).
    pub fn match_slot_radix_prefix(
        &mut self,
        slot: u32,
        prompt: &[u32],
        images: &[GlimmerImageSpan],
    ) -> Result<usize> {
        if !self.opts.radix_cache || !self.opts.paged_swa || prompt.len() <= GLM_PAGE_TOKENS {
            return Ok(0);
        }
        let first_img = images
            .iter()
            .map(|s| s.token_offset)
            .min()
            .unwrap_or(usize::MAX);
        let cap = prompt.len().saturating_sub(1).min(first_img);
        if cap < GLM_PAGE_TOKENS {
            return Ok(0);
        }
        let matched = self.ctx.radix_match_and_load(
            self.drafter.as_mut().map(|d| &mut d.dfl),
            slot,
            prompt,
            cap as u32,
        )? as usize;
        Ok(matched)
    }

    /// Matches cached 256-token prefix blocks in the Paged Radix Prefix Cache on `slot` without
    /// requiring or restoring DFlash-2 drafter SWA tail snapshots (used by the 0-Decode Decision Engine).
    pub fn match_slot_radix_prefix_no_dfl(
        &mut self,
        slot: u32,
        prompt: &[u32],
        images: &[GlimmerImageSpan],
    ) -> Result<usize> {
        if !self.opts.radix_cache || !self.opts.paged_swa || prompt.len() <= 16 {
            return Ok(0);
        }
        let first_img = images
            .iter()
            .map(|s| s.token_offset)
            .min()
            .unwrap_or(usize::MAX);
        let cap = prompt.len().saturating_sub(1).min(first_img);
        if cap < 16 {
            return Ok(0);
        }
        let matched = self
            .ctx
            .radix_match_and_load(None, slot, prompt, cap as u32)? as usize;
        Ok(matched)
    }

    /// Truncates `slot` back to `len` positions without invalidating other slots (used for 1-µs
    /// zero-re-prefill System-1 -> System-2 rollback cascade).
    pub fn truncate_slot_no_dfl(&mut self, slot: u32, len: usize) -> Result<()> {
        if slot == 0 && !self.tokens.is_empty() {
            self.detach_single_stream_slot0();
        }
        if let Some(d) = &mut self.drafter {
            if slot < d.dfl.max_slots().unwrap_or(0) {
                if d.dfl.ctx_len_slot(slot).unwrap_or(0) > len as u32 {
                    let _ = d.dfl.truncate_slot(slot, 0);
                }
            }
        }
        self.ctx.truncate_slot(slot, len as u32)?;
        Ok(())
    }

    /// Runs one interior prefill chunk (`GlmHead::None`, zero LM Head, zero DFlash-2 drafter injection)
    /// on `slot` for the Decision Engine, stopping cleanly at `radix_anchor` (to snapshot the shared
    /// policy rulebook into the CoW Radix Cache) and always leaving at least `1..=max_tok` final suffix
    /// tokens for [`Self::decide_slots_batch`].
    pub fn prefill_slot_chunk_no_head_no_dfl(
        &mut self,
        slot: u32,
        prompt: &[u32],
        offset: usize,
        images: &[GlimmerImageSpan],
        radix_anchor: usize,
    ) -> Result<usize> {
        if prompt.len() <= 1 || offset >= prompt.len() - 1 {
            return Err(EngineError::InvalidArgument(
                "prefill_slot_chunk_no_head_no_dfl requires at least 1 trailing decision token".into(),
            ));
        }
        if slot == 0 && !self.tokens.is_empty() {
            self.invalidate_single_stream_cache()?;
        }
        let first_img = images
            .iter()
            .map(|s| s.token_offset)
            .min()
            .unwrap_or(usize::MAX);
        let valid_text = prompt.len().saturating_sub(1).min(first_img);
        let eff_anchor = ((radix_anchor.min(valid_text)) / 16) * 16;
        let max_interior_end = prompt.len() - 1;
        let raw_end = (offset + self.opts.max_tok).min(max_interior_end);
        let end = if self.opts.radix_cache
            && self.opts.paged_swa
            && eff_anchor >= 16
            && offset < eff_anchor
            && raw_end >= eff_anchor
        {
            eff_anchor
        } else {
            raw_end
        };
        let chunk = &prompt[offset..end];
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
            GlmHead::None,
            None,
            &mut self.out_tok,
            &mut self.out_val,
        )?;
        if self.opts.radix_cache
            && self.opts.paged_swa
            && eff_anchor >= 16
            && offset < eff_anchor
            && end >= eff_anchor
        {
            let _ = self
                .ctx
                .radix_insert(None, slot, prompt, eff_anchor as u32);
        }
        Ok(end)
    }

    /// Executes `1..=max_slots` ready decision suffixes (`sum(suffix_len) <= max_tok`) in a single
    /// 52-layer forward pass + sparse `items.len()`-row LM Head GEMM + GPU L2 202K-vocab Softmax & Entropy.
    pub fn decide_slots_batch(
        &mut self,
        items: &[GlimmerDecideSlotInput<'_>],
        out: &mut Vec<GlmDecideResult>,
    ) -> Result<()> {
        if items.is_empty() {
            out.clear();
            return Ok(());
        }
        if items.iter().any(|it| it.slot == 0) && !self.tokens.is_empty() {
            self.invalidate_single_stream_cache()?;
        }
        let n = items.len();
        let d = self.config.hidden_size;
        let mut slots = Vec::with_capacity(n);
        let mut tokens = Vec::with_capacity(self.opts.max_tok);
        let mut offsets = Vec::with_capacity(n);
        let mut counts = Vec::with_capacity(n);
        let mut specs = Vec::with_capacity(n);
        let any_images = items.iter().any(|it| {
            let chunk_start = it.offset;
            let chunk_end = it.prompt.len();
            it.images.iter().any(|sp| {
                let sp_end = sp.token_offset + sp.n_tokens;
                sp.token_offset < chunk_end && sp_end > chunk_start
            })
        });
        let mut batch_ovr_buf: Vec<f32> = Vec::new();
        let mut batch_ovr_mask: Vec<u8> = Vec::new();

        for it in items {
            if it.offset >= it.prompt.len() {
                return Err(EngineError::InvalidArgument(
                    "decide_slots_batch item has empty suffix".into(),
                ));
            }
            let chunk = &it.prompt[it.offset..];
            let off = tokens.len();
            if off + chunk.len() > self.opts.max_tok {
                return Err(EngineError::InvalidArgument(format!(
                    "decide_slots_batch packed tokens ({}) exceed max_tok ({})",
                    off + chunk.len(),
                    self.opts.max_tok
                )));
            }
            slots.push(it.slot);
            offsets.push(off as u32);
            counts.push(chunk.len() as u32);
            tokens.extend_from_slice(chunk);
            specs.push(it.spec);
            if any_images {
                let has_ovr = Self::build_chunk_override(
                    d,
                    it.offset,
                    chunk.len(),
                    it.images,
                    &mut self.ovr_buf,
                    &mut self.ovr_mask,
                )?;
                if batch_ovr_buf.is_empty() && off > 0 {
                    batch_ovr_buf.resize(off * d, 0.0);
                    batch_ovr_mask.resize(off, 0);
                }
                if has_ovr {
                    batch_ovr_buf.extend_from_slice(&self.ovr_buf);
                    batch_ovr_mask.extend_from_slice(&self.ovr_mask);
                } else {
                    batch_ovr_buf.resize((off + chunk.len()) * d, 0.0);
                    batch_ovr_mask.resize(off + chunk.len(), 0);
                }
            }
        }

        let ovr = if any_images && !batch_ovr_mask.is_empty() {
            Some((batch_ovr_buf.as_slice(), batch_ovr_mask.as_slice()))
        } else {
            None
        };
        out.resize(n, GlmDecideResult::default());
        self.ctx.decide_batch(
            &slots,
            &tokens,
            &offsets,
            &counts,
            ovr,
            &specs,
            out.as_mut_slice(),
        )?;

        if self.opts.radix_cache && self.opts.paged_swa {
            for it in items {
                let first_img = it
                    .images
                    .iter()
                    .map(|s| s.token_offset)
                    .min()
                    .unwrap_or(usize::MAX);
                let valid_text = it.prompt.len().saturating_sub(1).min(first_img);
                let eff_anchor = ((it.radix_anchor.min(valid_text)) / 16) * 16;
                if eff_anchor >= 16 && it.offset < eff_anchor && it.prompt.len() >= eff_anchor {
                    let _ = self
                        .ctx
                        .radix_insert(None, it.slot, it.prompt, eff_anchor as u32);
                }
            }
        }
        let _ = (GLM_MAX_DECIDE_LABELS, GLM_MAX_LABEL_VARS);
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
        let first_img = images
            .iter()
            .map(|s| s.token_offset)
            .min()
            .unwrap_or(usize::MAX);
        let valid_text = prompt.len().min(first_img);
        let radix_target = (valid_text / GLM_PAGE_TOKENS) * GLM_PAGE_TOKENS;
        // If `radix_target` falls inside `(offset, offset + max_tok)`, end this chunk cleanly at
        // `radix_target` so the text prefix SWA ring can be snapshotted before image spans run.
        let raw_end = (offset + self.opts.max_tok).min(prompt.len());
        let end = if self.opts.radix_cache
            && self.opts.paged_swa
            && radix_target >= GLM_PAGE_TOKENS
            && offset < radix_target
            && raw_end > radix_target
            && first_img < prompt.len()
        {
            radix_target
        } else {
            raw_end
        };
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
        let skip_dfl_slot = if let Some(dfl) = &self.drafter {
            if slot < dfl.dfl.max_slots().unwrap_or(0) {
                let dfl_win = dfl.dfl.desc().window as usize;
                let needed_from = if dfl_win > 0 && self.opts.paged_swa {
                    let snap_end = if self.opts.radix_cache && radix_target >= GLM_PAGE_TOKENS {
                        radix_target
                    } else {
                        prompt.len()
                    };
                    snap_end.saturating_sub(dfl_win)
                } else {
                    0
                };
                needed_from > 0 && end <= needed_from && !is_last
            } else {
                !is_last
            }
        } else {
            false
        };
        if skip_dfl_slot {
            self.ctx.set_skip_taps(true)?;
        }
        self.ctx.forward_slot_sampled(
            slot,
            chunk,
            ovr,
            head,
            if is_last { sample_last } else { None },
            &mut self.out_tok,
            &mut self.out_val,
        )?;
        if let Some(dfl) = &mut self.drafter {
            if slot < dfl.dfl.max_slots().unwrap_or(0) {
                if skip_dfl_slot {
                    let _ = dfl.dfl.advance_slot(slot, chunk.len() as u32);
                } else {
                    let _ = dfl.dfl.inject_slot(slot, 0, chunk.len() as u32);
                }
            }
        }
        if self.opts.radix_cache
            && self.opts.paged_swa
            && radix_target >= GLM_PAGE_TOKENS
            && offset < radix_target
            && end >= radix_target
        {
            let _ = self.ctx.radix_insert(
                self.drafter.as_ref().map(|d| &d.dfl),
                slot,
                prompt,
                radix_target as u32,
            );
        }
        Ok((end, if is_last { Some(self.out_tok[0]) } else { None }))
    }

    /// Force-injects a sequence of tokens (`[uncommitted_last_tok, forced_close_tokens...]`) into
    /// `slot` (updating both the paged target KV cache and the DFlash-2 context ring if present)
    /// and returns the resulting next token predicted after the last injected token.
    pub fn inject_slot_tokens_sampled(
        &mut self,
        slot: u32,
        chunk: &[u32],
        sample_last: Option<&GlmSampleParam>,
    ) -> Result<u32> {
        if chunk.is_empty() {
            return Err(EngineError::InvalidArgument(
                "inject_slot_tokens_sampled requires non-empty chunk".into(),
            ));
        }
        if slot == 0 && !self.tokens.is_empty() {
            self.detach_single_stream_slot0();
        }
        self.ctx.forward_slot_sampled(
            slot,
            chunk,
            None,
            GlmHead::Last,
            sample_last,
            &mut self.out_tok,
            &mut self.out_val,
        )?;
        if let Some(dfl) = &mut self.drafter {
            if slot < dfl.dfl.max_slots().unwrap_or(0) {
                let _ = dfl.dfl.inject_slot(slot, 0, chunk.len() as u32);
            }
        }
        Ok(self.out_tok[0])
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

    /// Multi-slot batched speculative decode step across `1..=16` active slots:
    /// runs one batched GPU `DFlash-2` draft pass across all drafter-aligned slots + per-slot
    /// Copy-Lookup continuation, verifies all candidates in a single target pass, and returns
    /// `1..=1+K` accepted/emitted tokens per slot.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_spec_auto(
        &mut self,
        slots: &[u32],
        anchors: &[u32],
        histories: &[&[u32]],
        max_rooms: &[usize],
        sample_params: Option<&[GlmSampleParam]>,
        draft_cap: usize,
        out_per_slot: &mut Vec<Vec<u32>>,
    ) -> Result<()> {
        self.step_batch_spec_auto_with_masks(
            slots,
            anchors,
            histories,
            max_rooms,
            sample_params,
            draft_cap,
            |_i, drafts| (drafts.len(), Vec::new()),
            out_per_slot,
        )
    }

    /// Grammar-aware multi-slot batched speculative decode step across `1..=16` active slots.
    /// For each slot `i`, `filter_slot_drafts(i, &proposed_drafts)` returns `(keep_drafts, masks)`
    /// where `masks` (if non-empty) supplies optional GPU token bitmasks for candidate positions
    /// `0 ..= keep_drafts` (`masks[0]` masks the prediction after `anchors[i]`).
    /// Identical `Arc<Vec<u32>>` bitmask pointers are deduplicated within the pass so shared
    /// grammar states upload to GPU L2 only once.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_spec_auto_with_masks<F>(
        &mut self,
        slots: &[u32],
        anchors: &[u32],
        histories: &[&[u32]],
        max_rooms: &[usize],
        sample_params: Option<&[GlmSampleParam]>,
        draft_cap: usize,
        mut filter_slot_drafts: F,
        out_per_slot: &mut Vec<Vec<u32>>,
    ) -> Result<()>
    where
        F: FnMut(usize, &[u32]) -> (usize, Vec<Option<Arc<Vec<u32>>>>),
    {
        let n_active = slots.len();
        if n_active == 0
            || anchors.len() != n_active
            || histories.len() != n_active
            || max_rooms.len() != n_active
        {
            return Err(EngineError::InvalidArgument(
                "step_batch_spec_auto slice length mismatch".into(),
            ));
        }
        if slots.contains(&0) && !self.tokens.is_empty() {
            self.detach_single_stream_slot0();
        }

        let dspark_mode = std::env::var("LOOPY_GLIMMER_DSPARK")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        let use_dspark = match dspark_mode.as_deref() {
            Some("0" | "off" | "false") => false,
            Some("force" | "always") => n_active >= 2 && n_active <= self.opts.max_tok.min(256),
            _ => n_active >= 9 && n_active <= self.opts.max_tok.min(96),
        };

        let default_k = if use_dspark {
            if n_active <= 64 { 6 } else { 5 }
        } else {
            match n_active {
                1 => 15,
                2 => 7,
                3..=4 => 5,
                5..=8 => 3,
                _ => 2,
            }
        };
        let env_k = std::env::var("LOOPY_GLIMMER_BATCH_DRAFT_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let k_dfl = if use_dspark {
            env_k
                .unwrap_or(default_k)
                .min(draft_cap)
                .min(self.max_draft())
        } else {
            env_k
                .unwrap_or(default_k)
                .min(draft_cap)
                .min(self.max_draft())
                .min((128usize / n_active.max(1)).saturating_sub(1))
        };

        let dfl_cap = self.dfl_max_slots();
        let mut slot_seq_lens = vec![0usize; n_active];
        let mut sub_idx: Vec<usize> = Vec::with_capacity(n_active);
        let mut sub_slots: Vec<u32> = Vec::with_capacity(n_active);
        let mut sub_anchors: Vec<u32> = Vec::with_capacity(n_active);

        for i in 0..n_active {
            let sl = slots[i];
            let cur_len = self.ctx.seq_len_slot(sl)? as usize;
            slot_seq_lens[i] = cur_len;
            if k_dfl > 0 && max_rooms[i] > 1 && sl < dfl_cap && cur_len + 2 <= self.opts.ctx_len {
                if let Some(d) = &self.drafter {
                    if d.dfl.ctx_len_slot(sl).ok() == Some(cur_len as u32) {
                        sub_idx.push(i);
                        sub_slots.push(sl);
                        sub_anchors.push(anchors[i]);
                    }
                }
            }
        }

        // Fast C=1 greedy unconstrained speculative tree + O(1) root Prompt-Lookup path for `/v1/chat/completions`.
        if n_active == 1
            && sample_params.is_none()
            && self.opts.tree_nodes > 0
            && k_dfl > 0
            && sub_slots.len() == 1
            && slot_seq_lens[0] + 1 + k_dfl <= self.opts.ctx_len
        {
            let (_, probe_masks) = filter_slot_drafts(0, &[]);
            if probe_masks.is_empty() {
                let sl = sub_slots[0];
                let anchor = anchors[0];
                let cur_len = slot_seq_lens[0];
                let max_room = max_rooms[0].max(1);
                let draft_room = max_room
                    .saturating_sub(1)
                    .min(self.opts.ctx_len.saturating_sub(cur_len + 1))
                    .min(self.opts.max_tok.saturating_sub(1));
                let h = histories[0];
                let prefix = if h.last() == Some(&anchor) {
                    &h[..h.len() - 1]
                } else {
                    h
                };
                self.slot_sams[sl as usize].sync_to(prefix);
                let prev_hit = self.last_slot_lkp_hit == Some(sl);
                let mut root_graft: Vec<u32> = Vec::new();
                if self.opts.lookup > 0 && draft_room >= 4 {
                    let bypass_cap = 47.min(self.opts.lookup).min(draft_room);
                    let (lkp_cont, matched) = self.slot_sams[sl as usize].lookup(
                        anchor,
                        self.opts.lookup_min_match.max(3),
                        bypass_cap,
                        16_384,
                    );
                    let strong_req = if prev_hit {
                        6
                    } else {
                        self.opts.lookup_strong_match.max(8)
                    };
                    if matched >= strong_req && lkp_cont.len() >= 4 {
                        // 0.0 ms Drafter bypass: verify `[anchor, lkp_cont...]` in one target pass.
                        let mut cand = Vec::with_capacity(1 + lkp_cont.len());
                        cand.push(anchor);
                        cand.extend_from_slice(&lkp_cont);
                        let m = cand.len();
                        self.out_tok.resize(m.max(GLM_MAX_TOK), 0);
                        let mut out_counts = [0u32; 1];
                        self.ctx.step_batch_spec_masked(
                            self.drafter.as_mut().map(|d| &mut d.dfl),
                            &[sl],
                            &cand,
                            &[0],
                            &[m as u32],
                            None,
                            None,
                            &mut self.out_tok[..m],
                            &mut out_counts,
                        )?;
                        let cnt = (out_counts[0] as usize).min(max_room);
                        self.last_slot_lkp_hit = if cnt >= 5 { Some(sl) } else { None };
                        out_per_slot.resize_with(1, Vec::new);
                        out_per_slot[0].clear();
                        out_per_slot[0].extend_from_slice(&self.out_tok[..cnt]);
                        return Ok(());
                    } else if matched >= self.opts.lookup_min_match.max(3) && !lkp_cont.is_empty() {
                        root_graft = lkp_cont;
                        root_graft.truncate(8.min(draft_room));
                    }
                }
                self.last_slot_lkp_hit = None;

                let k_blk = k_dfl.min(draft_room);
                if k_blk > 0 {
                    let mut tok_buf = [0u32; GLM_MAX_BLOCK];
                    let mut conf_buf = [0.0f32; GLM_MAX_BLOCK];
                    let mut tree_cand = Vec::new();
                    let mut tree_scores = Vec::new();
                    let top_k = {
                        let d = self.drafter.as_mut().expect("checked above");
                        d.dfl.draft_slot(
                            sl,
                            anchor,
                            (k_blk + 1) as u32,
                            0.0,
                            &mut tok_buf,
                            &mut conf_buf,
                        )?;
                        d.dfl.lattice(k_blk, &mut tree_cand, &mut tree_scores)?;
                        d.config.selector_top_k
                    };
                    let tree_cap = self
                        .opts
                        .tree_nodes
                        .min(self.opts.max_tok.saturating_sub(1));
                    let use_adaptive =
                        self.opts.adaptive_tree && self.config.hidden_size >= 2048;
                    let chain_room = draft_room.saturating_sub(k_blk);
                    let mut nodes_parents = None;
                    if use_adaptive && k_blk == 15 && tree_cap >= 31 && root_graft.is_empty() && chain_room >= 4 {
                        let (spine_p, tip_tok) =
                            spine_cumulative_prob(&tree_cand, &tree_scores, top_k, k_blk);
                        if spine_p >= TWO_BLOCK_CHAIN_MIN_SPINE_PROB {
                            let k2 = 15.min(chain_room);
                            let dfl_cap_ok = self.drafter.as_ref().is_some_and(|d| {
                                (cur_len + k_blk + k2 + 1) <= d.dfl.desc().ctx_cap as usize
                            });
                            if dfl_cap_ok {
                                let mut c_tok = [0u32; GLM_MAX_BLOCK];
                                let mut c_conf = [0.0f32; GLM_MAX_BLOCK];
                                let mut tree_cand2 = Vec::new();
                                let mut tree_scores2 = Vec::new();
                                let d = self.drafter.as_mut().expect("checked above");
                                d.dfl.draft_chained_slot(
                                    sl,
                                    k_blk as u32,
                                    tip_tok,
                                    (k2 + 1) as u32,
                                    0.0,
                                    &mut c_tok,
                                    &mut c_conf,
                                )?;
                                d.dfl.lattice(k2, &mut tree_cand2, &mut tree_scores2)?;
                                let pair = chain_two_block_draft_tree(
                                    &tree_cand,
                                    &tree_scores,
                                    k_blk,
                                    spine_p,
                                    &tree_cand2,
                                    &tree_scores2,
                                    k2,
                                    top_k,
                                    tree_cap,
                                    use_adaptive,
                                    cur_len,
                                );
                                if !pair.0.is_empty() {
                                    nodes_parents = Some(pair);
                                }
                            }
                        }
                    }
                    let (nodes, parents) = match nodes_parents {
                        Some(pair) => pair,
                        None => {
                            let sam_ctx = if self.opts.lookup > 0 {
                                Some((&self.slot_sams[sl as usize], anchor))
                            } else {
                                None
                            };
                            draft_tree_with_graft_and_sam(
                                &tree_cand,
                                &tree_scores,
                                top_k,
                                k_blk,
                                tree_cap,
                                &root_graft,
                                sam_ctx,
                                use_adaptive,
                                cur_len,
                            )
                        }
                    };
                    if !nodes.is_empty() {
                        let mut window = Vec::with_capacity(1 + nodes.len());
                        window.push(anchor);
                        window.extend_from_slice(&nodes);
                        let mut tree_parent = Vec::with_capacity(1 + parents.len());
                        tree_parent.push(0u8);
                        tree_parent.extend_from_slice(&parents);
                        self.out_tok.resize(window.len().max(GLM_MAX_TOK), 0);
                        self.out_val.resize(window.len().max(GLM_MAX_TOK), 0.0);
                        self.ctx.forward_tree_slot(
                            sl,
                            &window,
                            &tree_parent,
                            &mut self.out_tok,
                            &mut self.out_val,
                        )?;
                        let mut tree_keep = Vec::with_capacity(GLM_MAX_BLOCK);
                        tree_keep.push(0u32);
                        let mut emitted_out = Vec::with_capacity(GLM_MAX_BLOCK);
                        let mut cur = 0usize;
                        loop {
                            let g = self.out_tok[cur];
                            emitted_out.push(g);
                            if emitted_out.len() >= max_room
                                || cur_len + tree_keep.len() >= self.opts.ctx_len
                            {
                                break;
                            }
                            match (1..window.len())
                                .find(|&idx| tree_parent[idx] as usize == cur && window[idx] == g)
                            {
                                Some(idx) => {
                                    cur = idx;
                                    tree_keep.push(idx as u32);
                                }
                                None => break,
                            }
                        }
                        self.ctx.tree_commit_slot(sl, &tree_keep)?;
                        if let Some(d) = &mut self.drafter {
                            d.dfl.inject_slot(sl, 0, tree_keep.len() as u32)?;
                        }
                        out_per_slot.resize_with(1, Vec::new);
                        out_per_slot[0] = emitted_out;
                        return Ok(());
                    }
                }
            }
        }

        // ---- DSpark Confidence-Gated Static-Graphed Ragged Verification (`B = 9..96, K = 5..6, T_verify in {64, 128, 256}`) ----
        if use_dspark && !sub_slots.is_empty() && k_dfl > 0 {
            let k_blk = k_dfl + 1;
            let mut sub_ids = vec![0u32; sub_slots.len() * k_blk];
            let mut sub_surv = vec![0.0f32; sub_slots.len() * k_blk];
            if let Some(d) = &mut self.drafter {
                d.dfl.draft_batch_dspark(
                    &sub_slots,
                    &sub_anchors,
                    k_dfl as u32,
                    &mut sub_ids,
                    &mut sub_surv,
                )?;
            }

            let mut full_ids = vec![0u32; n_active * k_blk];
            let mut full_surv = vec![0.0f32; n_active * k_blk];
            let mut max_verify_lens = vec![1usize; n_active];
            let mut per_slot_masks: Vec<Vec<Option<Arc<Vec<u32>>>>> = Vec::with_capacity(n_active);
            let mut sub_pos = 0usize;

            for i in 0..n_active {
                full_ids[i * k_blk] = anchors[i];
                full_surv[i * k_blk] = 2.0;
                let ctx_room = self.opts.ctx_len.saturating_sub(slot_seq_lens[i] + 1);
                let draft_room = max_rooms[i].saturating_sub(1).min(ctx_room).min(k_dfl);
                let has_sub = sub_pos < sub_idx.len() && sub_idx[sub_pos] == i;
                if has_sub && draft_room > 0 {
                    let s_off = sub_pos * k_blk;
                    let proposed = &sub_ids[s_off + 1..s_off + 1 + draft_room];
                    let (keep_drafts, slot_masks) = filter_slot_drafts(i, proposed);
                    let keep = keep_drafts.min(proposed.len());
                    full_ids[i * k_blk + 1..i * k_blk + 1 + keep]
                        .copy_from_slice(&proposed[..keep]);
                    full_surv[i * k_blk + 1..i * k_blk + 1 + keep]
                        .copy_from_slice(&sub_surv[s_off + 1..s_off + 1 + keep]);
                    max_verify_lens[i] = 1 + keep;
                    per_slot_masks.push(slot_masks);
                } else {
                    let (_, slot_masks) = filter_slot_drafts(i, &[]);
                    per_slot_masks.push(slot_masks);
                }
                if has_sub {
                    sub_pos += 1;
                }
            }

            let min_surv = std::env::var("LOOPY_GLIMMER_DSPARK_MIN_SURV")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(DSPARK_DEFAULT_MIN_SURV_PROB);
            let t_verify_ovr = std::env::var("LOOPY_GLIMMER_DSPARK_TVERIFY")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&v| v >= n_active && v <= self.opts.max_tok);
            let t_verify = t_verify_ovr.unwrap_or_else(|| {
                choose_dspark_verify_bucket(
                    n_active,
                    k_blk,
                    &full_surv,
                    &max_verify_lens,
                    min_surv,
                    self.opts.max_tok,
                )
            });
            let verify_lens = allocate_dspark_verify_lengths(
                n_active,
                k_blk,
                &full_surv,
                &max_verify_lens,
                t_verify,
                0.02,
            );

            let mut cand_tokens: Vec<u32> = Vec::with_capacity(t_verify);
            let mut cand_offsets: Vec<u32> = Vec::with_capacity(n_active);
            let mut cand_counts: Vec<u32> = Vec::with_capacity(n_active);
            let mut cand_mask_slots: Vec<i32> = Vec::with_capacity(t_verify);
            let mut uploaded_masks: Vec<(usize, u32)> = Vec::new();
            let mut next_mask_row: u32 = 0;
            let mut any_cand_masked = false;

            for i in 0..n_active {
                let off = cand_tokens.len() as u32;
                let cnt = verify_lens[i].max(1);
                cand_offsets.push(off);
                cand_counts.push(cnt as u32);
                cand_tokens.extend_from_slice(&full_ids[i * k_blk..i * k_blk + cnt]);
                let slot_masks = &per_slot_masks[i];
                for j in 0..cnt {
                    if let Some(Some(mask_arc)) = slot_masks.get(j) {
                        let ptr_key = Arc::as_ptr(mask_arc) as usize;
                        let row = if let Some(&(_, existing_row)) =
                            uploaded_masks.iter().find(|&&(p, _)| p == ptr_key)
                        {
                            existing_row
                        } else if (next_mask_row as usize) < GLM_MAX_TOK {
                            let r = next_mask_row;
                            next_mask_row += 1;
                            self.ctx.set_logit_mask(r, mask_arc)?;
                            uploaded_masks.push((ptr_key, r));
                            r
                        } else {
                            u32::MAX
                        };
                        if row != u32::MAX {
                            any_cand_masked = true;
                            cand_mask_slots.push(row as i32);
                        } else {
                            cand_mask_slots.push(-1);
                        }
                    } else {
                        cand_mask_slots.push(-1);
                    }
                }
            }

            let total_m = cand_tokens.len();
            self.out_tok.resize(t_verify.max(GLM_MAX_TOK), 0);
            let mut out_counts = vec![0u32; n_active];
            self.ctx.step_batch_dspark(
                self.drafter.as_mut().map(|d| &mut d.dfl),
                slots,
                &cand_tokens,
                &cand_offsets,
                &cand_counts,
                t_verify as u32,
                sample_params,
                if any_cand_masked {
                    Some(&cand_mask_slots)
                } else {
                    None
                },
                &mut self.out_tok[..total_m],
                &mut out_counts,
            )?;

            out_per_slot.resize_with(n_active, Vec::new);
            for i in 0..n_active {
                let off = cand_offsets[i] as usize;
                let cnt = out_counts[i] as usize;
                out_per_slot[i].clear();
                out_per_slot[i].extend_from_slice(&self.out_tok[off..off + cnt]);
            }
            return Ok(());
        }

        let mut dfl_drafts: Vec<u32> = Vec::new();
        if !sub_slots.is_empty() && k_dfl > 0 {
            dfl_drafts.resize(sub_slots.len() * k_dfl, 0);
            if let Some(d) = &mut self.drafter {
                d.dfl
                    .draft_batch(&sub_slots, &sub_anchors, k_dfl as u32, &mut dfl_drafts)?;
            }
        }

        let max_pass_tok = self.opts.max_tok;
        let mut cand_tokens: Vec<u32> = Vec::with_capacity(n_active * (k_dfl + 4));
        let mut cand_offsets: Vec<u32> = Vec::with_capacity(n_active);
        let mut cand_counts: Vec<u32> = Vec::with_capacity(n_active);
        let mut cand_mask_slots: Vec<i32> = Vec::with_capacity(n_active * (k_dfl + 4));
        let mut uploaded_masks: Vec<(usize, u32)> = Vec::new();
        let mut next_mask_row: u32 = 0;
        let mut any_cand_masked = false;
        let mut sub_pos = 0usize;
        let mut lkp_scratch: Vec<u32> = Vec::new();
        let mut raw_drafts: Vec<u32> = Vec::with_capacity(k_dfl + 16);

        for i in 0..n_active {
            let off = cand_tokens.len() as u32;
            cand_offsets.push(off);
            cand_tokens.push(anchors[i]);
            raw_drafts.clear();

            let slots_left_after = n_active - 1 - i;
            let pass_room = max_pass_tok.saturating_sub(cand_tokens.len() + slots_left_after);
            let ctx_room = self.opts.ctx_len.saturating_sub(slot_seq_lens[i] + 1);
            let mut draft_budget = max_rooms[i]
                .saturating_sub(1)
                .min(ctx_room)
                .min(pass_room);

            let has_sub = sub_pos < sub_idx.len() && sub_idx[sub_pos] == i;
            if has_sub {
                let take = k_dfl.min(draft_budget);
                let src = &dfl_drafts[sub_pos * k_dfl..sub_pos * k_dfl + take];
                raw_drafts.extend_from_slice(src);
                draft_budget -= take;
                sub_pos += 1;
            }

            // Fast bounded Copy-Lookup extension on the recent 4096-token suffix of `histories[i]`.
            if self.opts.lookup > 0 && draft_budget > 0 && n_active <= 8 {
                let h = histories[i];
                let tail_start = h.len().saturating_sub(4096);
                lkp_scratch.clear();
                lkp_scratch.extend_from_slice(&h[tail_start..]);
                lkp_scratch.extend_from_slice(&raw_drafts);
                let lkp_cap = (if n_active <= 4 { 12 } else { 4 })
                    .min(self.opts.lookup)
                    .min(draft_budget);
                if lkp_cap > 0 {
                    let (more, matched) =
                        lookup_continuation(&lkp_scratch, self.opts.lookup_min_match.max(4), lkp_cap);
                    if matched >= self.opts.lookup_strong_match.max(6).min(12) && !more.is_empty() {
                        raw_drafts.extend_from_slice(&more);
                    }
                }
            }

            let (keep_drafts, slot_masks) = filter_slot_drafts(i, &raw_drafts);
            let keep = keep_drafts.min(raw_drafts.len());
            cand_tokens.extend_from_slice(&raw_drafts[..keep]);
            let cnt = 1 + keep;
            cand_counts.push(cnt as u32);

            for j in 0..cnt {
                if let Some(Some(mask_arc)) = slot_masks.get(j) {
                    let ptr_key = Arc::as_ptr(mask_arc) as usize;
                    let row = if let Some(&(_, existing_row)) =
                        uploaded_masks.iter().find(|&&(p, _)| p == ptr_key)
                    {
                        existing_row
                    } else if (next_mask_row as usize) < GLM_MAX_TOK {
                        let r = next_mask_row;
                        next_mask_row += 1;
                        self.ctx.set_logit_mask(r, mask_arc)?;
                        uploaded_masks.push((ptr_key, r));
                        r
                    } else {
                        u32::MAX
                    };
                    if row != u32::MAX {
                        any_cand_masked = true;
                        cand_mask_slots.push(row as i32);
                    } else {
                        cand_mask_slots.push(-1);
                    }
                } else {
                    cand_mask_slots.push(-1);
                }
            }
        }

        let total_m = cand_tokens.len();
        if total_m == n_active && sub_slots.is_empty() && !any_cand_masked {
            self.out_tok.resize(n_active.max(GLM_MAX_TOK), 0);
            self.ctx.step_batch_sampled(
                slots,
                anchors,
                sample_params,
                &mut self.out_tok,
                &mut self.out_val,
            )?;
            out_per_slot.resize_with(n_active, Vec::new);
            for i in 0..n_active {
                out_per_slot[i].clear();
                out_per_slot[i].push(self.out_tok[i]);
            }
            return Ok(());
        }
        self.out_tok.resize(total_m.max(GLM_MAX_TOK), 0);
        let mut out_counts = vec![0u32; n_active];
        self.ctx.step_batch_spec_masked(
            self.drafter.as_mut().map(|d| &mut d.dfl),
            slots,
            &cand_tokens,
            &cand_offsets,
            &cand_counts,
            sample_params,
            if any_cand_masked {
                Some(&cand_mask_slots)
            } else {
                None
            },
            &mut self.out_tok[..total_m],
            &mut out_counts,
        )?;

        out_per_slot.resize_with(n_active, Vec::new);
        for i in 0..n_active {
            let off = cand_offsets[i] as usize;
            let cnt = out_counts[i] as usize;
            out_per_slot[i].clear();
            out_per_slot[i].extend_from_slice(&self.out_tok[off..off + cnt]);
        }
        Ok(())
    }
}
