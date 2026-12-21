use loopy_gguf::{GgufFile, GgufValue};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GemmaFamily {
    Gemma3,
    Gemma4,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GemmaVariant {
    Gemma4MoE,
    Gemma4Dense,
    Gemma4EdgePle,
    Gemma3,
    Gemma4Assistant,
}

impl GemmaVariant {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gemma4MoE => "Gemma4MoE",
            Self::Gemma4Dense => "Gemma4Dense",
            Self::Gemma4EdgePle => "Gemma4EdgePle",
            Self::Gemma3 => "Gemma3",
            Self::Gemma4Assistant => "Gemma4Assistant",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerAttentionConfig {
    pub layer_idx: usize,
    pub is_swa: bool,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub value_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub uses_rope_freqs: bool,
    pub sliding_window: Option<usize>,
    /// True on Gemma 4 full-attention layers where `blk.i.attn_v.weight` is omitted and V = K_raw.
    pub k_eq_v: bool,
    /// For models with `shared_kv_layers > 0`, points to the source layer whose KV cache is reused.
    pub kv_source_layer: Option<usize>,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingDefaults {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Default for SamplingDefaults {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 64,
            top_p: 0.95,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamStats {
    pub total_params: u64,
    pub active_params: u64,
    pub total_tensor_bytes: usize,
    pub active_bytes_per_token: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GemmaConfig {
    pub family: GemmaFamily,
    pub variant: GemmaVariant,
    pub arch: String,
    pub model_name: Option<String>,
    pub n_layers: usize,
    pub hidden_size: usize,
    /// For `Gemma4Assistant`, equals the target model's hidden size (e.g. 2816); otherwise equals `hidden_size`.
    pub hidden_size_out: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub feed_forward_length: usize,
    pub expert_feed_forward_length: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub n_heads: usize,
    pub n_kv_heads_per_layer: Vec<usize>,
    pub head_dim_swa: usize,
    pub head_dim_full: usize,
    pub value_dim_swa: usize,
    pub value_dim_full: usize,
    pub rope_dim_swa: usize,
    pub rope_dim_full: usize,
    pub rope_freq_base_swa: f32,
    pub rope_freq_base_full: f32,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub shared_kv_layers: usize,
    pub embedding_length_per_layer_input: usize,
    pub nextn_predict_layers: usize,
    pub final_logit_softcap: Option<f32>,
    pub attn_logit_softcap: Option<f32>,
    pub attn_scale: f32,
    pub default_sampling: SamplingDefaults,
    pub layers: Vec<LayerAttentionConfig>,
}

impl GemmaConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf
            .get_str("general.architecture")
            .ok_or_else(|| {
                CoreError::InvalidConfig("missing 'general.architecture' metadata".into())
            })?
            .to_string();

        let (family, prefix) = match arch.as_str() {
            "gemma4" => (GemmaFamily::Gemma4, "gemma4"),
            "gemma4-assistant" => (GemmaFamily::Gemma4, "gemma4-assistant"),
            "gemma3" => (GemmaFamily::Gemma3, "gemma3"),
            _ => return Err(CoreError::UnsupportedArchitecture(arch)),
        };

        let model_name = gguf.get_str("general.name").map(str::to_string);
        let n_layers = arch_usize(gguf, prefix, "block_count")?;
        if n_layers == 0 {
            return Err(CoreError::InvalidConfig("block_count cannot be 0".into()));
        }
        let hidden_size = arch_usize(gguf, prefix, "embedding_length")?;
        let hidden_size_out =
            arch_opt_usize(gguf, prefix, "embedding_length_out").unwrap_or(hidden_size);
        let context_length = arch_opt_usize(gguf, prefix, "context_length").unwrap_or(8192);
        let feed_forward_length = arch_usize(gguf, prefix, "feed_forward_length")?;
        let n_heads = arch_usize(gguf, prefix, "attention.head_count")?;
        if n_heads == 0 {
            return Err(CoreError::InvalidConfig(format!(
                "{prefix}.attention.head_count cannot be 0"
            )));
        }

        let vocab_size = gguf
            .tensor("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .or_else(|| {
                gguf.get_metadata("tokenizer.ggml.tokens")
                    .and_then(GgufValue::as_str_slice)
                    .map(|v| v.len())
            })
            .ok_or_else(|| CoreError::InvalidConfig("cannot determine vocab_size".into()))?;

        let n_experts = arch_opt_usize(gguf, prefix, "expert_count").unwrap_or(0);
        let n_experts_used = arch_opt_usize(gguf, prefix, "expert_used_count").unwrap_or(0);
        check_expert_counts(n_experts, n_experts_used)?;
        let expert_feed_forward_length =
            arch_opt_usize(gguf, prefix, "expert_feed_forward_length").unwrap_or(0);

        let shared_kv_layers =
            arch_opt_usize(gguf, prefix, "attention.shared_kv_layers").unwrap_or(0);
        let embedding_length_per_layer_input =
            arch_opt_usize(gguf, prefix, "embedding_length_per_layer_input").unwrap_or(0);
        let nextn_predict_layers =
            arch_opt_usize(gguf, prefix, "nextn_predict_layers").unwrap_or(0);

        let sliding_window =
            arch_opt_usize(gguf, prefix, "attention.sliding_window").unwrap_or(1024);

        let sliding_window_pattern =
            if let Some(v) = gguf.get_metadata(&format!("{prefix}.attention.sliding_window_pattern"))
            {
                let pat = v.as_bool_vec().ok_or_else(|| {
                    CoreError::InvalidConfig(format!(
                        "{prefix}.attention.sliding_window_pattern must be bool/int array"
                    ))
                })?;
                if pat.len() != n_layers {
                    return Err(CoreError::InvalidConfig(format!(
                        "sliding_window_pattern len {} != n_layers {n_layers}",
                        pat.len()
                    )));
                }
                pat
            } else if family == GemmaFamily::Gemma3 {
                (0..n_layers).map(|i| (i + 1) % 6 != 0).collect()
            } else {
                vec![false; n_layers]
            };

        let n_kv_heads_per_layer =
            match gguf.get_metadata(&format!("{prefix}.attention.head_count_kv")) {
                Some(v) => {
                    if let Some(arr) = v.as_usize_vec() {
                        if arr.len() != n_layers {
                            return Err(CoreError::InvalidConfig(format!(
                                "head_count_kv array len {} != n_layers {n_layers}",
                                arr.len()
                            )));
                        }
                        arr
                    } else if let Some(scalar) = v.as_usize() {
                        vec![scalar; n_layers]
                    } else {
                        return Err(CoreError::InvalidConfig(format!(
                            "invalid {prefix}.attention.head_count_kv type"
                        )));
                    }
                }
                None => vec![n_heads; n_layers],
            };

        let default_hd = hidden_size / n_heads;
        let head_dim_full =
            arch_opt_usize(gguf, prefix, "attention.key_length").unwrap_or(default_hd);
        let value_dim_full =
            arch_opt_usize(gguf, prefix, "attention.value_length").unwrap_or(head_dim_full);
        let head_dim_swa =
            arch_opt_usize(gguf, prefix, "attention.key_length_swa").unwrap_or(head_dim_full);
        let value_dim_swa =
            arch_opt_usize(gguf, prefix, "attention.value_length_swa").unwrap_or(head_dim_swa);

        let rope_dim_full =
            arch_opt_usize(gguf, prefix, "rope.dimension_count").unwrap_or(head_dim_full);
        let rope_dim_swa =
            arch_opt_usize(gguf, prefix, "rope.dimension_count_swa").unwrap_or(head_dim_swa);

        let rope_freq_base_full =
            arch_opt_f32(gguf, prefix, "rope.freq_base").unwrap_or(1_000_000.0);
        let rope_freq_base_swa =
            arch_opt_f32(gguf, prefix, "rope.freq_base_swa").unwrap_or(10_000.0);

        let rms_norm_eps =
            arch_opt_f32(gguf, prefix, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6);

        let final_logit_softcap = arch_opt_f32(gguf, prefix, "final_logit_softcapping")
            .filter(|&v| v > 0.0);
        let attn_logit_softcap = arch_opt_f32(gguf, prefix, "attn_logit_softcapping")
            .filter(|&v| v > 0.0);

        let variant = if arch == "gemma4-assistant" {
            GemmaVariant::Gemma4Assistant
        } else if family == GemmaFamily::Gemma3 {
            GemmaVariant::Gemma3
        } else if n_experts > 0 {
            GemmaVariant::Gemma4MoE
        } else if embedding_length_per_layer_input > 0 {
            GemmaVariant::Gemma4EdgePle
        } else {
            GemmaVariant::Gemma4Dense
        };

        let attn_scale = match family {
            GemmaFamily::Gemma4 => 1.0,
            GemmaFamily::Gemma3 => 1.0 / (head_dim_full as f32).sqrt(),
        };

        let has_rope_freqs = gguf.tensor("rope_freqs.weight").is_some();

        let first_shared_layer = if variant != GemmaVariant::Gemma4Assistant && shared_kv_layers > 0
        {
            n_layers.saturating_sub(shared_kv_layers)
        } else {
            n_layers
        };

        let mut layers = Vec::with_capacity(n_layers);
        let mut last_non_shared_swa = None;
        let mut last_non_shared_full = None;

        for i in 0..n_layers {
            let is_swa = sliding_window_pattern[i];
            let head_dim = if is_swa { head_dim_swa } else { head_dim_full };
            let value_dim = if is_swa { value_dim_swa } else { value_dim_full };
            let rope_dim = if is_swa { rope_dim_swa } else { rope_dim_full };
            let rope_theta = if is_swa {
                rope_freq_base_swa
            } else {
                rope_freq_base_full
            };
            let n_kv_heads = n_kv_heads_per_layer[i];

            let kv_source_layer = if i >= first_shared_layer {
                if is_swa {
                    last_non_shared_swa
                } else {
                    last_non_shared_full
                }
            } else {
                if is_swa {
                    last_non_shared_swa = Some(i);
                } else {
                    last_non_shared_full = Some(i);
                }
                None
            };

            let k_eq_v = if variant == GemmaVariant::Gemma4Assistant || kv_source_layer.is_some() {
                !is_swa
            } else {
                !is_swa && gguf.tensor(&format!("blk.{i}.attn_v.weight")).is_none()
            };

            layers.push(LayerAttentionConfig {
                layer_idx: i,
                is_swa,
                n_heads,
                n_kv_heads,
                head_dim,
                value_dim,
                rope_dim,
                rope_theta,
                uses_rope_freqs: !is_swa && has_rope_freqs,
                sliding_window: if is_swa { Some(sliding_window) } else { None },
                k_eq_v,
                kv_source_layer,
            });
        }

        let default_sampling = SamplingDefaults {
            temperature: gguf.get_f32("general.sampling.temp").unwrap_or(1.0),
            top_k: gguf
                .get_metadata("general.sampling.top_k")
                .and_then(GgufValue::as_usize)
                .unwrap_or(64),
            top_p: gguf.get_f32("general.sampling.top_p").unwrap_or(0.95),
        };

        Ok(Self {
            family,
            variant,
            arch,
            model_name,
            n_layers,
            hidden_size,
            hidden_size_out,
            vocab_size,
            context_length,
            feed_forward_length,
            expert_feed_forward_length,
            n_experts,
            n_experts_used,
            n_heads,
            n_kv_heads_per_layer,
            head_dim_swa,
            head_dim_full,
            value_dim_swa,
            value_dim_full,
            rope_dim_swa,
            rope_dim_full,
            rope_freq_base_swa,
            rope_freq_base_full,
            rms_norm_eps,
            sliding_window,
            sliding_window_pattern,
            shared_kv_layers,
            embedding_length_per_layer_input,
            nextn_predict_layers,
            final_logit_softcap,
            attn_logit_softcap,
            attn_scale,
            default_sampling,
            layers,
        })
    }

    pub fn is_moe(&self) -> bool {
        self.n_experts > 0 && self.n_experts_used > 0
    }

    /// Checks the MoE shape against the fixed array sizes in a backend's kernels.
    ///
    /// The kernels write one entry per selected expert into arrays of `max_experts_used`
    /// slots and index per-expert arrays of `max_experts` slots. A model past either
    /// limit must not reach them. Models without experts always pass.
    pub fn check_moe_limits(
        &self,
        backend: &str,
        max_experts: usize,
        max_experts_used: usize,
    ) -> Result<()> {
        if self.n_experts == 0 {
            return Ok(());
        }
        check_expert_counts(self.n_experts, self.n_experts_used)?;
        if self.n_experts > max_experts {
            return Err(CoreError::InvalidConfig(format!(
                "expert_count={} exceeds {backend} limit {max_experts}",
                self.n_experts
            )));
        }
        if self.n_experts_used > max_experts_used {
            return Err(CoreError::InvalidConfig(format!(
                "expert_used_count={} exceeds {backend} limit {max_experts_used}",
                self.n_experts_used
            )));
        }
        Ok(())
    }

    pub fn is_assistant(&self) -> bool {
        self.variant == GemmaVariant::Gemma4Assistant
    }

    pub fn has_ple(&self) -> bool {
        self.embedding_length_per_layer_input > 0
    }

    pub fn last_swa_layer(&self) -> Option<usize> {
        self.layers.iter().rposition(|l| l.is_swa)
    }

    pub fn last_full_layer(&self) -> Option<usize> {
        self.layers.iter().rposition(|l| !l.is_swa)
    }

    pub fn swa_layer_count(&self) -> usize {
        self.layers.iter().filter(|l| l.is_swa).count()
    }

    pub fn full_layer_count(&self) -> usize {
        self.layers.iter().filter(|l| !l.is_swa).count()
    }

    pub fn estimate_params(&self, gguf: &GgufFile) -> ParamStats {
        let mut total_params = 0u64;
        let mut active_params = 0u64;
        let mut total_tensor_bytes = 0usize;
        let mut active_bytes_per_token = 0usize;

        for t in gguf.tensors() {
            let elems = t.n_elements() as u64;
            total_params += elems;
            total_tensor_bytes += t.byte_size;

            if t.name.contains("exps.weight") && self.n_experts > 0 && self.n_experts_used > 0 {
                let active_elems = elems * (self.n_experts_used as u64) / (self.n_experts as u64);
                let active_bytes = t.byte_size * self.n_experts_used / self.n_experts;
                active_params += active_elems;
                active_bytes_per_token += active_bytes;
            } else {
                active_params += elems;
                active_bytes_per_token += t.byte_size;
            }
        }

        ParamStats {
            total_params,
            active_params,
            total_tensor_bytes,
            active_bytes_per_token,
        }
    }
}

/// A model with experts must use at least one of them per token and no more than it has.
/// The routers pick `n_experts_used` distinct experts.
fn check_expert_counts(n_experts: usize, n_experts_used: usize) -> Result<()> {
    if n_experts > 0 && (n_experts_used == 0 || n_experts_used > n_experts) {
        return Err(CoreError::InvalidConfig(format!(
            "invalid MoE expert counts: expert_count={n_experts}, expert_used_count={n_experts_used}"
        )));
    }
    Ok(())
}

fn arch_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Result<usize> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_metadata(&key)
        .and_then(GgufValue::as_usize)
        .ok_or_else(|| CoreError::InvalidConfig(format!("missing or invalid integer key '{key}'")))
}

fn arch_opt_usize(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<usize> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_metadata(&key).and_then(GgufValue::as_usize)
}

fn arch_opt_f32(gguf: &GgufFile, prefix: &str, suffix: &str) -> Option<f32> {
    let key = format!("{prefix}.{suffix}");
    gguf.get_f32(&key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{GgufArray, GgufBuilder};

    /// Smallest metadata set `GemmaConfig::from_gguf` accepts. No tensors.
    fn gemma4_gguf(n_heads: u32, experts: Option<(u32, u32)>) -> GgufFile {
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "gemma4")
            .kv_u32("gemma4.block_count", 2)
            .kv_u32("gemma4.embedding_length", 64)
            .kv_u32("gemma4.feed_forward_length", 128)
            .kv_u32("gemma4.attention.head_count", n_heads)
            .kv_array(
                "tokenizer.ggml.tokens",
                GgufArray::String(vec!["a".to_string(), "b".to_string()]),
            );
        if let Some((count, used)) = experts {
            b = b
                .kv_u32("gemma4.expert_count", count)
                .kv_u32("gemma4.expert_used_count", used)
                .kv_u32("gemma4.expert_feed_forward_length", 32);
        }
        GgufFile::from_bytes(b.build()).unwrap()
    }

    fn config_err(n_heads: u32, experts: Option<(u32, u32)>) -> String {
        match GemmaConfig::from_gguf(&gemma4_gguf(n_heads, experts)) {
            Ok(_) => panic!("config loaded with n_heads={n_heads} experts={experts:?}"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn dense_and_moe_configs_load() {
        let dense = GemmaConfig::from_gguf(&gemma4_gguf(4, None)).unwrap();
        assert_eq!(dense.variant, GemmaVariant::Gemma4Dense);
        assert!(!dense.is_moe());
        assert_eq!(dense.head_dim_full, 16);

        let moe = GemmaConfig::from_gguf(&gemma4_gguf(4, Some((8, 2)))).unwrap();
        assert_eq!(moe.variant, GemmaVariant::Gemma4MoE);
        assert!(moe.is_moe());
        assert_eq!((moe.n_experts, moe.n_experts_used), (8, 2));

        // Using every expert is allowed.
        let all = GemmaConfig::from_gguf(&gemma4_gguf(4, Some((8, 8)))).unwrap();
        assert_eq!(all.n_experts_used, 8);
    }

    #[test]
    fn zero_head_count_is_an_error() {
        let msg = config_err(0, None);
        assert!(msg.contains("head_count cannot be 0"), "{msg}");
    }

    #[test]
    fn moe_with_zero_experts_used_is_an_error() {
        let msg = config_err(4, Some((8, 0)));
        assert!(msg.contains("expert_count=8, expert_used_count=0"), "{msg}");
    }

    #[test]
    fn more_experts_used_than_experts_is_an_error() {
        let msg = config_err(4, Some((8, 9)));
        assert!(msg.contains("expert_count=8, expert_used_count=9"), "{msg}");
        let msg = config_err(4, Some((8, u32::MAX)));
        assert!(msg.contains("invalid MoE expert counts"), "{msg}");
    }

    #[test]
    fn backend_limits_reject_oversized_moe_shapes() {
        let moe = GemmaConfig::from_gguf(&gemma4_gguf(4, Some((64, 8)))).unwrap();
        // Exactly at both limits.
        moe.check_moe_limits("test", 64, 8).unwrap();
        moe.check_moe_limits("test", 128, 16).unwrap();

        let msg = moe.check_moe_limits("test", 64, 7).unwrap_err().to_string();
        assert!(msg.contains("expert_used_count=8 exceeds test limit 7"), "{msg}");
        let msg = moe.check_moe_limits("test", 63, 8).unwrap_err().to_string();
        assert!(msg.contains("expert_count=64 exceeds test limit 63"), "{msg}");

        // A config built by hand can skip `from_gguf`, so the counts are checked again.
        let mut bad = moe.clone();
        bad.n_experts_used = 0;
        assert!(bad.check_moe_limits("test", 128, 16).is_err());
        bad.n_experts_used = 65;
        assert!(bad.check_moe_limits("test", 128, 128).is_err());

        // Dense models have nothing to check.
        let dense = GemmaConfig::from_gguf(&gemma4_gguf(4, None)).unwrap();
        dense.check_moe_limits("test", 0, 0).unwrap();
    }
}
