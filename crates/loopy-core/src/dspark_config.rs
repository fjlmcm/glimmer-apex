//! DSpark drafter configuration (`general.architecture = "dflash"` with Markov tensors).
//!
//! DSpark is a three-layer block drafter that reads hidden states tapped from the target model.
//! llama.cpp implements it in `src/models/dflash.cpp` (backbone, context injection) and
//! `src/models/dspark.cpp` (Markov head). This port supports the variant shipped for Inkling 2
//! Mini: context K/V from a learned mix of the target taps (`ctx_mix`), an RNN Markov head with
//! a context input (`has_markov_context`), the anchor at block slot 0 (`sample_from_anchor =
//! false`) and no confidence head. The drafter has no `token_embd` or `output`: both come from
//! the target model.

use loopy_gguf::{GgufFile, GgufValue};

use crate::error::{CoreError, Result};
use crate::inkling2_config::Inkling2Config;

#[derive(Clone, Debug, PartialEq)]
pub struct DSparkConfig {
    pub model_name: Option<String>,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub ff_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Rotated dimensions per head (NEOX pairing).
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Attention logit scale. `1 / sqrt(head_dim)` unless the GGUF sets `attention.scale`.
    pub attn_scale: f32,
    /// `0` when the GGUF has no `embedding_scale`.
    pub embedding_scale: f32,
    /// llama.cpp `n_swa`. A key is hidden from the block when `anchor_pos - key_pos >= n_swa`.
    /// `0` disables the window.
    pub sliding_window: usize,
    pub layer_is_swa: Vec<bool>,
    pub final_logit_softcap: f32,
    /// Trained block length: one anchor plus `block_size - 1` mask slots.
    pub block_size: usize,
    /// Target feature taps. Index `v < n_visits` is the residual stream entering visit `v`,
    /// index `n_visits` is the final norm output.
    pub target_layers: Vec<usize>,
    pub markov_rank: usize,
    /// Rows of `markov_w1` and `markov_w2`, the tokenizer vocabulary.
    pub vocab_size: usize,
    pub mask_token_id: u32,
    pub eos_token_id: Option<u32>,
}

fn key(s: &str) -> String {
    format!("dflash.{s}")
}

fn req_usize(g: &GgufFile, s: &str) -> Result<usize> {
    let k = key(s);
    g.get_metadata(&k)
        .and_then(GgufValue::as_usize)
        .ok_or_else(|| CoreError::InvalidConfig(format!("missing or invalid integer key '{k}'")))
}

fn opt_usize(g: &GgufFile, s: &str) -> Option<usize> {
    g.get_metadata(&key(s)).and_then(GgufValue::as_usize)
}

fn opt_f32(g: &GgufFile, s: &str) -> Option<f32> {
    g.get_metadata(&key(s)).and_then(GgufValue::as_f32)
}

fn opt_bool(g: &GgufFile, s: &str) -> Option<bool> {
    g.get_metadata(&key(s)).and_then(GgufValue::as_bool)
}

fn bad(msg: impl Into<String>) -> CoreError {
    CoreError::InvalidConfig(msg.into())
}

impl DSparkConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g
            .get_str("general.architecture")
            .ok_or_else(|| bad("missing 'general.architecture' metadata"))?;
        if arch != "dflash" {
            return Err(CoreError::UnsupportedArchitecture(arch.to_string()));
        }
        let w1 = g.tensor("markov_w1.weight").ok_or_else(|| {
            bad("dflash GGUF has no markov_w1.weight, so it is not a DSpark drafter")
        })?;
        if g.tensor("joint_proj.weight").is_none() {
            return Err(bad(
                "DSpark without the RNN Markov head (joint_proj) is not supported",
            ));
        }
        if !opt_bool(g, "has_markov_context").unwrap_or(false)
            || g.tensor("markov_ctx_norm.weight").is_none()
        {
            return Err(bad("DSpark without has_markov_context is not supported"));
        }
        // llama.cpp treats a missing key as true.
        if opt_bool(g, "sample_from_anchor").unwrap_or(true) {
            return Err(bad("DSpark with sample_from_anchor is not supported"));
        }
        if opt_bool(g, "has_confidence_head").unwrap_or(false)
            || g.tensor("conf_proj.weight").is_some()
        {
            return Err(bad("DSpark with a confidence head is not supported"));
        }
        if g.tensor("mask_embd.weight").is_none() {
            return Err(bad("DSpark without mask_embd is not supported"));
        }
        if g.tensor("fc.weight").is_some() {
            return Err(bad(
                "DFlash with an fc projection is not supported, only ctx_mix",
            ));
        }
        if let Some(act) = g.get_str(&key("hidden_act")) {
            if act != "silu" {
                return Err(bad(format!("DSpark hidden_act '{act}' is not supported")));
            }
        }
        for k in ["attention.value_scale", "logit_scale"] {
            if opt_f32(g, k).is_some_and(|v| v != 0.0) {
                return Err(bad(format!("DSpark key '{}' is not supported", key(k))));
            }
        }

        let n_layers = req_usize(g, "block_count")?;
        let hidden_size = req_usize(g, "embedding_length")?;
        let ff_dim = req_usize(g, "feed_forward_length")?;
        let n_heads = req_usize(g, "attention.head_count")?;
        let n_kv_heads = opt_usize(g, "attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = opt_usize(g, "attention.key_length").unwrap_or(hidden_size / n_heads.max(1));
        if let Some(v) = opt_usize(g, "attention.value_length") {
            if v != head_dim {
                return Err(bad(format!(
                    "DSpark needs key_length == value_length, got {head_dim} and {v}"
                )));
            }
        }
        let rope_dim = opt_usize(g, "rope.dimension_count").unwrap_or(head_dim);
        let rope_theta = opt_f32(g, "rope.freq_base").unwrap_or(10_000.0);
        let rms_norm_eps = opt_f32(g, "attention.layer_norm_rms_epsilon")
            .ok_or_else(|| bad("missing key 'dflash.attention.layer_norm_rms_epsilon'"))?;
        let attn_scale = match opt_f32(g, "attention.scale") {
            Some(s) if s != 0.0 => s,
            _ => 1.0 / (head_dim as f32).sqrt(),
        };
        let embedding_scale = opt_f32(g, "embedding_scale").unwrap_or(0.0);
        let sliding_window = opt_usize(g, "attention.sliding_window").unwrap_or(0);
        let layer_is_swa = if sliding_window > 0 {
            let k = key("attention.sliding_window_pattern");
            let v = g
                .get_metadata(&k)
                .and_then(GgufValue::as_bool_vec)
                .ok_or_else(|| bad(format!("missing or invalid bool array '{k}'")))?;
            if v.len() != n_layers {
                return Err(bad(format!(
                    "'{k}' has {} entries for {n_layers} layers",
                    v.len()
                )));
            }
            v
        } else {
            vec![false; n_layers]
        };
        let final_logit_softcap = opt_f32(g, "final_logit_softcapping").unwrap_or(0.0);
        let block_size = req_usize(g, "block_size")?;
        let tl_key = key("target_layers");
        let target_layers = g
            .get_metadata(&tl_key)
            .and_then(GgufValue::as_usize_vec)
            .ok_or_else(|| bad(format!("missing or invalid integer array '{tl_key}'")))?;

        let markov_rank = w1.dims[0] as usize;
        let vocab_size = w1.dims[1] as usize;
        let mask_token_id = g.get_u32("tokenizer.ggml.mask_token_id").unwrap_or(0);
        let eos_token_id = g.get_u32("tokenizer.ggml.eos_token_id");

        let cfg = Self {
            model_name: g.get_str("general.name").map(str::to_string),
            n_layers,
            hidden_size,
            ff_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_norm_eps,
            attn_scale,
            embedding_scale,
            sliding_window,
            layer_is_swa,
            final_logit_softcap,
            block_size,
            target_layers,
            markov_rank,
            vocab_size,
            mask_token_id,
            eos_token_id,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        if self.n_layers == 0 || self.hidden_size == 0 || self.ff_dim == 0 {
            return Err(bad("DSpark: zero layers or width"));
        }
        if self.n_heads == 0 || self.n_kv_heads == 0 || !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(bad(format!(
                "DSpark: {} heads are not a multiple of {} KV heads",
                self.n_heads, self.n_kv_heads
            )));
        }
        if self.rope_dim > self.head_dim || !self.rope_dim.is_multiple_of(2) {
            return Err(bad(format!(
                "DSpark: rope dim {} must be even and at most head dim {}",
                self.rope_dim, self.head_dim
            )));
        }
        if !(2..=64).contains(&self.block_size) {
            return Err(bad(format!(
                "DSpark: block size {} outside 2..=64",
                self.block_size
            )));
        }
        if self.target_layers.is_empty() {
            return Err(bad("DSpark: empty target_layers"));
        }
        if self.markov_rank == 0 || self.vocab_size == 0 {
            return Err(bad("DSpark: empty Markov tensors"));
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn n_feats(&self) -> usize {
        self.target_layers.len()
    }

    /// Longest draft one block yields: every slot after the anchor.
    pub fn max_draft(&self) -> usize {
        self.block_size - 1
    }

    /// Width of the RNN head input `[state, markov_w1[prev], h_i, f_rnn]`.
    pub fn joint_dim(&self) -> usize {
        2 * self.markov_rank + 2 * self.hidden_size
    }

    /// Whether block queries of layer `layer` (all of which use the anchor position, llama.cpp
    /// `block_uniform`) skip the context key at `key_pos`.
    #[inline]
    pub fn key_masked(&self, layer: usize, anchor_pos: usize, key_pos: usize) -> bool {
        self.sliding_window > 0
            && self.layer_is_swa[layer]
            && key_pos <= anchor_pos
            && anchor_pos - key_pos >= self.sliding_window
    }

    /// Checks that this drafter fits `target`: same width, taps inside the visit range, Markov
    /// vocabulary inside the target vocabulary.
    pub fn check_target(&self, target: &Inkling2Config) -> Result<()> {
        if self.hidden_size != target.hidden_size {
            return Err(bad(format!(
                "DSpark width {} does not match the target width {}",
                self.hidden_size, target.hidden_size
            )));
        }
        let n_visits = target.n_visits();
        if let Some(&bad_l) = self.target_layers.iter().find(|&&l| l > n_visits) {
            return Err(bad(format!(
                "DSpark target layer {bad_l} is past the target's {n_visits} visits"
            )));
        }
        if self.vocab_size > target.vocab_size || self.vocab_size != target.vocab_size_unpadded {
            return Err(bad(format!(
                "DSpark vocabulary {} does not match the target vocabulary {} (padded {})",
                self.vocab_size, target.vocab_size_unpadded, target.vocab_size
            )));
        }
        Ok(())
    }
}
