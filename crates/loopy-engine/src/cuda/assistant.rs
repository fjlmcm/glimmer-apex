use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{AssistantStepOutput, DraftShortlist, GemmaConfig, DEFAULT_SHORTLIST_SIZE};
use loopy_cuda::{
    CudaBuffer, CudaBufferView, CudaDevice, CudaEvent, CudaGraphExec, CudaKernels, CudaQuantType,
    DeviceStepState, GraphCapture, PinnedHostBuffer,
};
use loopy_gguf::{GgufFile, Tokenizer};

use crate::cuda::kv_cache::KvCache;
use crate::cuda::weights::{AssistantWeights, ModelWeights, QuantWeight};
use crate::error::{EngineError, Result};
use crate::profiler::EngineProfile;

pub const MAX_ASSISTANT_DRAFT_LEN: usize = 15;
pub const DEFAULT_MTP_K_MAX: usize = 6;
pub const DEFAULT_MTP_DRAFT_CONF: f32 = 0.65;
const MAX_ATTN_SPLITS: usize = 16;

#[inline]
fn assistant_split_bucket_index(kv_len: usize) -> usize {
    if kv_len <= 64 {
        0
    } else if kv_len <= 256 {
        1
    } else if kv_len <= 1024 {
        2
    } else {
        3
    }
}

#[inline]
fn assistant_split_bucket_cap(bucket: usize) -> usize {
    match bucket {
        0 => 64,
        1 => 256,
        2 => 1024,
        _ => 8192,
    }
}

#[inline]
fn assistant_select_n_splits(eff_len: usize) -> u32 {
    if eff_len <= 64 {
        1
    } else if eff_len <= 256 {
        4
    } else if eff_len <= 1024 {
        8
    } else {
        16
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AssistantGraphKey {
    step_start: usize,
    step_end: usize,
    need_h_next_last: bool,
    split_bucket: usize,
    shortlist_len: usize,
    h_in_ptr: u64,
    main_embd_ptr: u64,
}

struct AssistantScratch {
    xh: Arc<CudaBuffer>,
    cur: Arc<CudaBuffer>,
    norm: Arc<CudaBuffer>,
    q: Arc<CudaBuffer>,
    attn_res: Arc<CudaBuffer>,
    tmp_o: Arc<CudaBuffer>,
    attn_out: Arc<CudaBuffer>,
    mlp_inter: Arc<CudaBuffer>,
    mlp_up_tmp: Arc<CudaBuffer>,
    tmp_mlp: Arc<CudaBuffer>,
    out_norm: Arc<CudaBuffer>,
    h_next: Arc<CudaBuffer>,
    partial_o: Arc<CudaBuffer>,
    partial_ml: Arc<CudaBuffer>,
    draft_tokens: Arc<CudaBuffer>,
    draft_probs: Arc<CudaBuffer>,
    step_state: Arc<CudaBuffer>,
    ev_start: CudaEvent,
    ev_end: CudaEvent,
    ev_start2: CudaEvent,
    ev_end2: CudaEvent,
    host_draft_tokens: PinnedHostBuffer,
    host_draft_probs: PinnedHostBuffer,
    host_step_state: PinnedHostBuffer,
    shortlist_ids: Option<Arc<CudaBuffer>>,
    shortlist_logits: Option<Arc<CudaBuffer>>,
    shortlist_gen: u64,
    logits: Option<Arc<CudaBuffer>>,
}

impl AssistantScratch {
    fn new(device: &CudaDevice, cfg: &GemmaConfig) -> Result<Self> {
        let d_main = cfg.hidden_size_out;
        let d = cfg.hidden_size;
        let ff = cfg.feed_forward_length;
        let max_hd = cfg.head_dim_swa.max(cfg.head_dim_full);
        let max_q_dim = cfg.n_heads * max_hd;

        Ok(Self {
            xh: device.alloc_zeroed(2 * d_main * 4, Some("asst_xh"))?,
            cur: device.alloc_zeroed(d * 4, Some("asst_cur"))?,
            norm: device.alloc_zeroed(d * 4, Some("asst_norm"))?,
            q: device.alloc_zeroed(max_q_dim * 4, Some("asst_q"))?,
            attn_res: device.alloc_zeroed(max_q_dim * 4, Some("asst_attn_res"))?,
            tmp_o: device.alloc_zeroed(d * 4, Some("asst_tmp_o"))?,
            attn_out: device.alloc_zeroed(d * 4, Some("asst_attn_out"))?,
            mlp_inter: device.alloc_zeroed(ff * 4, Some("asst_mlp_inter"))?,
            mlp_up_tmp: device.alloc_zeroed(ff * 4, Some("asst_mlp_up_tmp"))?,
            tmp_mlp: device.alloc_zeroed(d * 4, Some("asst_tmp_mlp"))?,
            out_norm: device.alloc_zeroed(d * 4, Some("asst_out_norm"))?,
            h_next: device.alloc_zeroed(d_main * 4, Some("asst_h_next"))?,
            partial_o: device.alloc_zeroed(
                cfg.n_heads * MAX_ATTN_SPLITS * max_hd * 4,
                Some("asst_part_o"),
            )?,
            partial_ml: device.alloc_zeroed(
                cfg.n_heads * MAX_ATTN_SPLITS * 2 * 4,
                Some("asst_part_ml"),
            )?,
            draft_tokens: device.alloc_zeroed((MAX_ASSISTANT_DRAFT_LEN + 1) * 4, Some("asst_dt"))?,
            draft_probs: device.alloc_zeroed(MAX_ASSISTANT_DRAFT_LEN * 4, Some("asst_dp"))?,
            step_state: device.alloc_zeroed(
                std::mem::size_of::<DeviceStepState>(),
                Some("asst_state"),
            )?,
            ev_start: CudaEvent::new()?,
            ev_end: CudaEvent::new()?,
            ev_start2: CudaEvent::new()?,
            ev_end2: CudaEvent::new()?,
            host_draft_tokens: PinnedHostBuffer::alloc((MAX_ASSISTANT_DRAFT_LEN + 1) * 4)?,
            host_draft_probs: PinnedHostBuffer::alloc(MAX_ASSISTANT_DRAFT_LEN * 4)?,
            host_step_state: PinnedHostBuffer::alloc(std::mem::size_of::<DeviceStepState>())?,
            shortlist_ids: None,
            shortlist_logits: None,
            shortlist_gen: 1,
            logits: None,
        })
    }

    fn ensure_shortlist_bufs(&mut self, device: &CudaDevice, ids: &[u32]) -> Result<(u64, u64)> {
        let len = ids.len().max(1);
        let need_ids = self
            .shortlist_ids
            .as_ref()
            .is_none_or(|b| b.len() < len * 4);
        if need_ids {
            self.shortlist_ids = Some(device.alloc_zeroed(len * 4, Some("asst_shortlist_ids"))?);
            self.shortlist_logits =
                Some(device.alloc_zeroed(len * 4, Some("asst_shortlist_logits"))?);
            self.shortlist_gen = self.shortlist_gen.wrapping_add(1);
        }
        let ids_buf = self.shortlist_ids.as_ref().unwrap();
        let logits_buf = self.shortlist_logits.as_ref().unwrap();
        ids_buf.upload_pod_async(device.default_stream(), ids)?;
        device.default_stream().synchronize()?;
        Ok((ids_buf.dev_ptr(), logits_buf.dev_ptr()))
    }

    fn ensure_logits(&mut self, device: &CudaDevice, vocab_size: usize) -> Result<u64> {
        let need = self
            .logits
            .as_ref()
            .is_none_or(|b| b.len() < vocab_size * 4);
        if need {
            self.logits = Some(device.alloc_zeroed(vocab_size * 4, Some("asst_logits"))?);
        }
        Ok(self.logits.as_ref().unwrap().dev_ptr())
    }
}

/// GPU Gemma 4 Assistant (MTP) drafter on CUDA.
pub struct Gemma4Assistant {
    device: CudaDevice,
    kernels: CudaKernels,
    weights: AssistantWeights,
    scratch: AssistantScratch,
    main_swa_layer: Option<usize>,
    main_full_layer: Option<usize>,
    active_bytes_per_step: u64,
    shortlist: Option<DraftShortlist>,
    shortlist_tokenizer: Option<Arc<Tokenizer>>,
    shortlist_requested_cap: usize,
    shortlist_enabled: bool,
    draft_graphs: HashMap<AssistantGraphKey, (u64, u64, CudaGraphExec)>,
}

impl Gemma4Assistant {
    pub fn from_weights(
        mut weights: AssistantWeights,
        main_config: &GemmaConfig,
        device: Arc<CudaDevice>,
        _fp16_acc: bool,
    ) -> Result<Self> {
        let keep_q8 = std::env::var("LOOPY_MTP_Q8")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        let embd_only = std::env::var("LOOPY_MTP_Q4_EMBD_ONLY")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        if !keep_q8
            && weights.token_embd.qtype == CudaQuantType::Q8_0
            && weights.token_embd.byte_size >= 4 * 1024 * 1024
        {
            weights.repack_q8_to_q4_0(!embd_only)?;
        }

        let cfg = weights.config();
        if cfg.hidden_size_out != main_config.hidden_size {
            return Err(EngineError::InvalidConfig(format!(
                "assistant hidden_size_out={} != main hidden_size={}",
                cfg.hidden_size_out, main_config.hidden_size
            )));
        }
        if cfg.vocab_size != main_config.vocab_size {
            return Err(EngineError::InvalidConfig(format!(
                "assistant vocab_size={} != main vocab_size={}",
                cfg.vocab_size, main_config.vocab_size
            )));
        }

        let main_swa_layer = main_config.last_swa_layer();
        let main_full_layer = main_config.last_full_layer();

        for lcfg in &cfg.layers {
            let target_layer = if lcfg.is_swa {
                main_swa_layer.ok_or_else(|| {
                    EngineError::InvalidConfig(
                        "assistant has SWA layer but main model has none".into(),
                    )
                })?
            } else {
                main_full_layer.ok_or_else(|| {
                    EngineError::InvalidConfig(
                        "assistant has Full layer but main model has none".into(),
                    )
                })?
            };
            let main_l = &main_config.layers[target_layer];
            if lcfg.head_dim != main_l.head_dim || lcfg.n_kv_heads != main_l.n_kv_heads {
                return Err(EngineError::InvalidConfig(format!(
                    "assistant layer {} (hd={}, kv={}) incompatible with main layer {target_layer} (hd={}, kv={})",
                    lcfg.layer_idx, lcfg.head_dim, lcfg.n_kv_heads, main_l.head_dim, main_l.n_kv_heads
                )));
            }
        }

        let dev = (*device).clone();
        let kernels = CudaKernels::new();
        let scratch = AssistantScratch::new(&dev, cfg)?;
        let active_bytes_per_step = weights.active_matrix_bytes() as u64;
        let sl_cap = std::env::var("LOOPY_SHORTLIST_SIZE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_SHORTLIST_SIZE);

        Ok(Self {
            device: dev,
            kernels,
            weights,
            scratch,
            main_swa_layer,
            main_full_layer,
            active_bytes_per_step,
            shortlist: None,
            shortlist_tokenizer: None,
            shortlist_requested_cap: sl_cap,
            shortlist_enabled: sl_cap > 0,
            draft_graphs: HashMap::new(),
        })
    }

    pub fn config(&self) -> &GemmaConfig {
        self.weights.config()
    }

    pub fn weights(&self) -> &AssistantWeights {
        &self.weights
    }

    pub fn main_swa_layer(&self) -> Option<usize> {
        self.main_swa_layer
    }

    pub fn main_full_layer(&self) -> Option<usize> {
        self.main_full_layer
    }

    pub fn shortlist(&self) -> Option<&DraftShortlist> {
        self.shortlist.as_ref()
    }

    pub fn ensure_shortlist(&mut self, main_gguf: &GgufFile, requested_cap: usize) -> Result<bool> {
        if requested_cap == 0 {
            self.shortlist_requested_cap = 0;
            self.shortlist_enabled = false;
            return Ok(false);
        }
        self.shortlist_enabled = true;
        if self.shortlist.is_some() && self.shortlist_requested_cap == requested_cap {
            return Ok(true);
        }
        let tok = if let Some(existing) = &self.shortlist_tokenizer {
            Arc::clone(existing)
        } else {
            let parsed = Arc::new(Tokenizer::from_gguf(main_gguf)?);
            self.shortlist_tokenizer = Some(Arc::clone(&parsed));
            parsed
        };
        let sl = DraftShortlist::from_tokenizer(&tok, requested_cap);
        self.shortlist_requested_cap = requested_cap;
        self.shortlist = Some(sl);
        let ids = self.shortlist.as_ref().unwrap().ids().to_vec();
        self.scratch.ensure_shortlist_bufs(&self.device, &ids)?;
        Ok(true)
    }

    pub fn set_shortlist(&mut self, shortlist: DraftShortlist) -> Result<()> {
        self.shortlist_requested_cap = shortlist.capacity();
        self.shortlist_enabled = shortlist.capacity() > 0;
        if self.shortlist_enabled {
            let ids = shortlist.ids().to_vec();
            self.scratch.ensure_shortlist_bufs(&self.device, &ids)?;
            self.shortlist = Some(shortlist);
        } else {
            self.shortlist = None;
        }
        Ok(())
    }

    pub fn merge_shortlist_prompt(&mut self, prompt: &[u32]) {
        if !self.shortlist_enabled {
            return;
        }
        if let Some(sl) = &mut self.shortlist {
            let updates = sl.merge_context_tokens(prompt, self.shortlist_tokenizer.as_deref());
            if !updates.is_empty() {
                let ids = sl.ids().to_vec();
                let _ = self.scratch.ensure_shortlist_bufs(&self.device, &ids);
            }
        }
    }

    pub fn push_shortlist_tokens(&mut self, tokens: &[u32]) {
        if !self.shortlist_enabled || tokens.is_empty() {
            return;
        }
        if let Some(sl) = &mut self.shortlist {
            let mut changed = false;
            for &t in tokens {
                if sl.push_token(t).is_some() {
                    changed = true;
                }
            }
            if changed {
                let ids = sl.ids().to_vec();
                let _ = self.scratch.ensure_shortlist_bufs(&self.device, &ids);
            }
        }
    }

    fn run_gemv(&self, w: &QuantWeight, x_ptr: u64, out_ptr: u64) -> Result<()> {
        let stream = self.device.default_stream();
        if let Some(ref pk) = w.packed_q4 {
            Ok(self.kernels.gemv_q4(stream, pk.as_view(), x_ptr, out_ptr)?)
        } else {
            Ok(self.kernels.gemv_raw(
                stream,
                w.qtype,
                w.view.dev_ptr(),
                w.n_rows as u32,
                w.n_cols as u32,
                x_ptr,
                out_ptr,
            )?)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_assistant_step(
        &self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        h_in_ptr: u64,
        pos: usize,
        step: usize,
        indirect_pos: bool,
        split_cap: usize,
        need_h_next: bool,
        shortlist_ids_ptr: u64,
        shortlist_logits_ptr: u64,
        shortlist_len: usize,
        full_logits_ptr: u64,
    ) -> Result<()> {
        let cfg = self.weights.config();
        let d_out = cfg.hidden_size_out;
        let d = cfg.hidden_size;
        let ff = cfg.feed_forward_length;
        let eps = cfg.rms_norm_eps;
        let stream = self.device.default_stream();
        let emb_scale = (d_out as f32).sqrt();
        let tok_ptr = self.scratch.draft_tokens.dev_ptr() + (step * 4) as u64;

        // 1. Embed token via MAIN model's token_embd into xh[0..d_out], and D2D copy h_in -> xh[d_out..2*d_out].
        if let Some(ref pk6) = main_weights.packed_embd {
            self.kernels.embed_q6k(
                stream,
                pk6.as_view(),
                tok_ptr,
                1,
                0,
                0,
                false,
                emb_scale,
                self.scratch.xh.dev_ptr(),
            )?;
        } else {
            self.kernels.embed_raw(
                stream,
                main_weights.token_embd.qtype,
                main_weights.token_embd.view.dev_ptr(),
                main_weights.config().vocab_size as u32,
                d_out as u32,
                tok_ptr,
                1,
                0,
                false,
                emb_scale,
                self.scratch.xh.dev_ptr(),
            )?;
        }
        self.scratch
            .xh
            .copy_d2d_async(d_out * 4, h_in_ptr, d_out * 4, stream)?;

        // 2. pre_projection -> cur[d]
        self.run_gemv(
            &self.weights.pre_projection,
            self.scratch.xh.dev_ptr(),
            self.scratch.cur.dev_ptr(),
        )?;

        // 3. 4 assistant transformer layers
        let global_rope_freqs_ptr = self
            .weights
            .rope_freqs
            .as_ref()
            .map_or(0, |v| v.dev_ptr());
        let main_kv_len = main_kv.len();
        let indirect_mode = if indirect_pos { 2i32 } else { 0i32 };
        let state_ptr = if indirect_pos {
            self.scratch.step_state.dev_ptr()
        } else {
            0
        };
        let imm_pos = if indirect_pos {
            step as u32
        } else {
            pos as u32
        };
        let kv_len_clamp = if indirect_pos { 0 } else { main_kv_len as u32 };
        let split_ref = if indirect_pos { split_cap } else { main_kv_len };

        for lcfg in &cfg.layers {
            let lw = &self.weights.layers[lcfg.layer_idx];
            let rope_freqs_ptr = if lcfg.uses_rope_freqs {
                global_rope_freqs_ptr
            } else {
                0
            };
            let hd = lcfg.head_dim;
            let vd = lcfg.value_dim;
            let n_heads = lcfg.n_heads;
            let n_kv = lcfg.n_kv_heads;
            let q_dim = n_heads * hd;
            let target_main_layer = if lcfg.is_swa {
                self.main_swa_layer.unwrap()
            } else {
                self.main_full_layer.unwrap()
            };
            let swa_window = if lcfg.is_swa { cfg.sliding_window } else { 0 };
            let swa_cap = if lcfg.is_swa && main_kv.swa_capacity() > 0 {
                main_kv.swa_capacity()
            } else {
                0
            };

            if d <= 8192 {
                if let Some(ref pk_q) = lw.attn_q.packed_q4 {
                    self.kernels.fused_rmsnorm_qkv_q4(
                        stream,
                        self.scratch.cur.dev_ptr(),
                        lw.attn_norm.dev_ptr(),
                        eps,
                        pk_q.as_view(),
                        q_dim as u32,
                        0,
                        0,
                        self.scratch.q.dev_ptr(),
                        0,
                        0,
                    )?;
                } else {
                    self.kernels.rms_norm(
                        stream,
                        self.scratch.cur.dev_ptr(),
                        lw.attn_norm.dev_ptr(),
                        d as u32,
                        1,
                        eps,
                        self.scratch.norm.dev_ptr(),
                    )?;
                    self.run_gemv(&lw.attn_q, self.scratch.norm.dev_ptr(), self.scratch.q.dev_ptr())?;
                }
            } else {
                self.kernels.rms_norm(
                    stream,
                    self.scratch.cur.dev_ptr(),
                    lw.attn_norm.dev_ptr(),
                    d as u32,
                    1,
                    eps,
                    self.scratch.norm.dev_ptr(),
                )?;
                self.run_gemv(&lw.attn_q, self.scratch.norm.dev_ptr(), self.scratch.q.dev_ptr())?;
            }

            self.kernels.qk_v_norm_rope_kv_write_indirect_mode(
                stream,
                self.scratch.q.dev_ptr(),
                0,
                0,
                lw.attn_q_norm.dev_ptr(),
                0,
                rope_freqs_ptr,
                0,
                0,
                n_heads as u32,
                n_kv as u32,
                hd as u32,
                vd as u32,
                lcfg.rope_dim as u32,
                lcfg.rope_theta,
                eps,
                false,
                true, // skip KV write
                swa_cap as u32,
                0,
                1,
                imm_pos,
                state_ptr,
                indirect_mode,
                0,
                0,
                0,
            )?;

            let eff_len = if lcfg.is_swa && swa_window > 0 {
                split_ref.min(swa_window)
            } else {
                split_ref
            };
            let n_splits = assistant_select_n_splits(eff_len);
            self.kernels.flash_decoding_splitk_indirect_mode(
                stream,
                self.scratch.q.dev_ptr(),
                main_kv.k_view(target_main_layer).dev_ptr(),
                main_kv.v_view(target_main_layer).dev_ptr(),
                n_heads as u32,
                n_kv as u32,
                hd as u32,
                vd as u32,
                cfg.attn_scale,
                cfg.attn_logit_softcap.unwrap_or(0.0),
                swa_window as u32,
                swa_cap as u32,
                n_splits,
                1,
                imm_pos,
                state_ptr,
                indirect_mode,
                kv_len_clamp,
                0,
                0,
                0,
                self.scratch.partial_o.dev_ptr(),
                self.scratch.partial_ml.dev_ptr(),
                self.scratch.attn_res.dev_ptr(),
            )?;

            self.run_gemv(
                &lw.attn_output,
                self.scratch.attn_res.dev_ptr(),
                self.scratch.tmp_o.dev_ptr(),
            )?;
            self.kernels.fused_post_attn_prep(
                stream,
                self.scratch.tmp_o.dev_ptr(),
                self.scratch.cur.dev_ptr(),
                lw.post_attention_norm.dev_ptr(),
                lw.ffn_norm.dev_ptr(),
                0,
                0,
                d as u32,
                1,
                eps,
                false,
                self.scratch.attn_out.dev_ptr(),
                self.scratch.norm.dev_ptr(),
                0,
                0,
            )?;

            // Dense FFN
            if let (Some(g_pk), Some(u_pk)) = (&lw.ffn_gate.packed_q4, &lw.ffn_up.packed_q4) {
                self.kernels.dense_gu_q4(
                    stream,
                    self.scratch.norm.dev_ptr(),
                    g_pk.as_view(),
                    u_pk.as_view(),
                    ff as u32,
                    d as u32,
                    self.scratch.mlp_inter.dev_ptr(),
                )?;
            } else {
                self.run_gemv(
                    &lw.ffn_gate,
                    self.scratch.norm.dev_ptr(),
                    self.scratch.mlp_inter.dev_ptr(),
                )?;
                self.run_gemv(
                    &lw.ffn_up,
                    self.scratch.norm.dev_ptr(),
                    self.scratch.mlp_up_tmp.dev_ptr(),
                )?;
                self.kernels.mul_gelu_tanh(
                    stream,
                    self.scratch.mlp_inter.dev_ptr(),
                    self.scratch.mlp_up_tmp.dev_ptr(),
                    ff as u32,
                )?;
            }
            self.run_gemv(
                &lw.ffn_down,
                self.scratch.mlp_inter.dev_ptr(),
                self.scratch.tmp_mlp.dev_ptr(),
            )?;
            self.kernels.fused_post_ffn_combine(
                stream,
                self.scratch.tmp_mlp.dev_ptr(),
                0,
                self.scratch.attn_out.dev_ptr(),
                0,
                0,
                lw.post_ffw_norm.dev_ptr(),
                d as u32,
                1,
                eps,
                lw.layer_output_scale,
                false,
                self.scratch.cur.dev_ptr(),
            )?;
        }

        // 4. output_norm -> out_norm[d]
        self.kernels.rms_norm(
            stream,
            self.scratch.cur.dev_ptr(),
            self.weights.output_norm.dev_ptr(),
            d as u32,
            1,
            eps,
            self.scratch.out_norm.dev_ptr(),
        )?;

        // 5. Logits / Shortlist argmax + softmax confidence
        if shortlist_len > 0 {
            self.kernels.assistant_shortlist_argmax_conf(
                stream,
                self.weights.token_embd.qtype,
                self.weights.token_embd.view.dev_ptr(),
                self.weights.token_embd.packed_q4.as_ref().map(|p| p.as_view()),
                d as u32,
                shortlist_ids_ptr,
                shortlist_len as u32,
                self.scratch.out_norm.dev_ptr(),
                shortlist_logits_ptr,
                step as u32,
                self.scratch.draft_tokens.dev_ptr(),
                self.scratch.draft_probs.dev_ptr(),
            )?;
        } else if full_logits_ptr != 0 {
            self.run_gemv(
                &self.weights.token_embd,
                self.scratch.out_norm.dev_ptr(),
                full_logits_ptr,
            )?;
        }

        // 6. post_projection -> h_next[d_out]
        if need_h_next {
            self.run_gemv(
                &self.weights.post_projection,
                self.scratch.out_norm.dev_ptr(),
                self.scratch.h_next.dev_ptr(),
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_draft_graph(
        &mut self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        key: AssistantGraphKey,
        sl_ids_ptr: u64,
        sl_logits_ptr: u64,
    ) -> Result<()> {
        let kv_gen = main_kv.generation();
        let sl_gen = self.scratch.shortlist_gen;
        if let Some((kg, sg, _)) = self.draft_graphs.get(&key) {
            if *kg == kv_gen && *sg == sl_gen {
                return Ok(());
            }
        }
        self.draft_graphs.remove(&key);
        let split_cap = assistant_split_bucket_cap(key.split_bucket);
        let stream = self.device.default_stream();
        GraphCapture::begin(stream)?;
        let cap_res = (|| -> Result<()> {
            for step in key.step_start..key.step_end {
                let h_ptr = if step == 0 {
                    key.h_in_ptr
                } else {
                    self.scratch.h_next.dev_ptr()
                };
                let need_h_next = if step + 1 < key.step_end {
                    true
                } else {
                    key.need_h_next_last
                };
                self.encode_assistant_step(
                    main_weights,
                    main_kv,
                    h_ptr,
                    0,
                    step,
                    true,
                    split_cap,
                    need_h_next,
                    sl_ids_ptr,
                    sl_logits_ptr,
                    key.shortlist_len,
                    0,
                )?;
            }
            Ok(())
        })();
        if let Err(e) = cap_res {
            let _ = GraphCapture::end_instantiate(stream);
            return Err(e);
        }
        let exec = GraphCapture::end_instantiate(stream)?;
        self.draft_graphs.insert(key, (kv_gen, sl_gen, exec));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_k(
        &mut self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        h_nextn_view: &CudaBufferView,
        cur_tok: u32,
        start_pos: usize,
        k: usize,
        profile: Option<&mut EngineProfile>,
    ) -> Result<Vec<u32>> {
        let (toks, _) = self.draft_k_with_conf(
            main_weights,
            main_kv,
            h_nextn_view,
            cur_tok,
            start_pos,
            k,
            0.0,
            profile,
        )?;
        Ok(toks)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_k_with_conf(
        &mut self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        h_nextn_view: &CudaBufferView,
        cur_tok: u32,
        start_pos: usize,
        max_k: usize,
        min_conf: f32,
        mut profile: Option<&mut EngineProfile>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let k = max_k.min(MAX_ASSISTANT_DRAFT_LEN);
        if k == 0 || main_kv.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let vocab = self.weights.config().vocab_size;

        let (sl_ids_ptr, sl_logits_ptr, sl_len) = if self.shortlist_enabled {
            let sl_ok = self.shortlist.is_some()
                || self
                    .ensure_shortlist(main_weights.gguf(), self.shortlist_requested_cap)
                    .unwrap_or(false);
            if sl_ok {
                let ids_buf = self.scratch.shortlist_ids.as_ref().unwrap();
                let log_buf = self.scratch.shortlist_logits.as_ref().unwrap();
                (
                    ids_buf.dev_ptr(),
                    log_buf.dev_ptr(),
                    self.shortlist.as_ref().unwrap().len(),
                )
            } else {
                (0, 0, 0)
            }
        } else {
            (0, 0, 0)
        };

        let t0 = Instant::now();

        if sl_len > 0 {
            let phase1 = if min_conf > 0.0 && k > 3 { 3 } else { k };
            let split_bucket = assistant_split_bucket_index(main_kv.len());
            let main_embd_ptr = main_weights
                .packed_embd
                .as_ref()
                .map_or(main_weights.token_embd.view.dev_ptr(), |p| p.ql.dev_ptr());
            let key1 = AssistantGraphKey {
                step_start: 0,
                step_end: phase1,
                need_h_next_last: phase1 < k,
                split_bucket,
                shortlist_len: sl_len,
                h_in_ptr: h_nextn_view.dev_ptr(),
                main_embd_ptr,
            };
            self.ensure_draft_graph(main_weights, main_kv, key1, sl_ids_ptr, sl_logits_ptr)?;

            let stream = self.device.default_stream();
            self.scratch.host_draft_tokens.write_pod(&[cur_tok])?;
            self.scratch.draft_tokens.upload_from_pinned_async(
                stream,
                &self.scratch.host_draft_tokens,
                4,
            )?;
            let state = DeviceStepState {
                cur_tok,
                cur_pos: start_pos as u32,
                out_tok: main_kv.len() as u32,
                ..DeviceStepState::default()
            };
            let state_bytes = std::mem::size_of::<DeviceStepState>();
            self.scratch.host_step_state.write_pod(&[state])?;
            self.scratch.step_state.upload_from_pinned_async(
                stream,
                &self.scratch.host_step_state,
                state_bytes,
            )?;

            self.scratch.ev_start.record(stream)?;
            self.draft_graphs.get(&key1).unwrap().2.launch(stream)?;
            self.scratch.ev_end.record(stream)?;
            self.scratch.draft_tokens.download_to_pinned_async(
                stream,
                &mut self.scratch.host_draft_tokens,
                (phase1 + 1) * 4,
            )?;
            self.scratch.draft_probs.download_to_pinned_async(
                stream,
                &mut self.scratch.host_draft_probs,
                phase1 * 4,
            )?;
            stream.synchronize()?;

            let dt_all = self.scratch.host_draft_tokens.read_pod_vec::<u32>(phase1 + 1)?;
            let dp_all = self.scratch.host_draft_probs.read_pod_vec::<f32>(phase1)?;
            let mut drafted = Vec::with_capacity(k);
            let mut confs = Vec::with_capacity(k);
            let mut stopped = false;
            for step in 0..phase1 {
                let tok = dt_all[step + 1];
                let conf = dp_all[step];
                if min_conf > 0.0 && conf < min_conf {
                    stopped = true;
                    break;
                }
                drafted.push(tok);
                confs.push(conf);
            }

            if !stopped && phase1 < k {
                let key2 = AssistantGraphKey {
                    step_start: phase1,
                    step_end: k,
                    need_h_next_last: false,
                    split_bucket,
                    shortlist_len: sl_len,
                    h_in_ptr: self.scratch.h_next.dev_ptr(),
                    main_embd_ptr,
                };
                self.ensure_draft_graph(main_weights, main_kv, key2, sl_ids_ptr, sl_logits_ptr)?;

                let stream = self.device.default_stream();
                self.scratch.ev_start2.record(stream)?;
                self.draft_graphs.get(&key2).unwrap().2.launch(stream)?;
                self.scratch.ev_end2.record(stream)?;
                self.scratch.draft_tokens.download_to_pinned_async(
                    stream,
                    &mut self.scratch.host_draft_tokens,
                    (k + 1) * 4,
                )?;
                self.scratch.draft_probs.download_to_pinned_async(
                    stream,
                    &mut self.scratch.host_draft_probs,
                    k * 4,
                )?;
                stream.synchronize()?;

                let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?
                    + CudaEvent::elapsed_ms(&self.scratch.ev_start2, &self.scratch.ev_end2)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let dt2 = self.scratch.host_draft_tokens.read_pod_vec::<u32>(k + 1)?;
                let dp2 = self.scratch.host_draft_probs.read_pod_vec::<f32>(k)?;
                for step in phase1..k {
                    let tok = dt2[step + 1];
                    let conf = dp2[step];
                    if min_conf > 0.0 && conf < min_conf {
                        break;
                    }
                    drafted.push(tok);
                    confs.push(conf);
                }
                if let Some(prof) = profile.as_deref_mut() {
                    if prof.enabled {
                        prof.record_stage_timing(
                            "MTP Draft",
                            gpu_ms,
                            wall_ms,
                            self.active_bytes_per_step * (drafted.len().max(1) as u64),
                        );
                    }
                }
                return Ok((drafted, confs));
            }

            let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(prof) = profile.as_deref_mut() {
                if prof.enabled {
                    prof.record_stage_timing(
                        "MTP Draft",
                        gpu_ms,
                        wall_ms,
                        self.active_bytes_per_step * (phase1 as u64),
                    );
                }
            }
            return Ok((drafted, confs));
        }

        // Full-vocab fallback when shortlist is disabled.
        let full_logits_ptr = self.scratch.ensure_logits(&self.device, vocab)?;
        let stream = self.device.default_stream();
        self.scratch.draft_tokens.upload_pod_async(stream, &[cur_tok])?;
        let mut drafted = Vec::with_capacity(k);
        let mut confs = Vec::with_capacity(k);
        let mut host_tokens = Vec::with_capacity(k + 1);
        host_tokens.push(cur_tok);
        for step in 0..k {
            let h_ptr = if step == 0 {
                h_nextn_view.dev_ptr()
            } else {
                self.scratch.h_next.dev_ptr()
            };
            self.encode_assistant_step(
                main_weights,
                main_kv,
                h_ptr,
                start_pos + step,
                step,
                false,
                0,
                step + 1 < k,
                0,
                0,
                0,
                full_logits_ptr,
            )?;
            stream.synchronize()?;
            let logits = self
                .scratch
                .logits
                .as_ref()
                .unwrap()
                .read_f32(stream, vocab)?;
            let (best_idx, best_val) = logits
                .iter()
                .copied()
                .enumerate()
                .fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
                    if v > bv {
                        (i as u32, v)
                    } else {
                        (bi, bv)
                    }
                });
            let sum_exp: f32 = logits.iter().map(|&v| (v - best_val).exp()).sum();
            let conf = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            if min_conf > 0.0 && conf < min_conf {
                break;
            }
            drafted.push(best_idx);
            confs.push(conf);
            host_tokens.push(best_idx);
            self.scratch
                .draft_tokens
                .upload_pod_async(stream, &host_tokens)?;
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(prof) = profile {
            if prof.enabled {
                prof.record_stage_timing(
                    "MTP Draft",
                    wall_ms,
                    wall_ms,
                    self.active_bytes_per_step * (drafted.len().max(1) as u64),
                );
            }
        }
        Ok((drafted, confs))
    }

    pub fn forward_step_logits(
        &mut self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        h_nextn_view: &CudaBufferView,
        tok_id: u32,
        pos: usize,
    ) -> Result<AssistantStepOutput> {
        let vocab = self.weights.config().vocab_size;
        let d_out = self.weights.config().hidden_size_out;
        let stream = self.device.default_stream();
        let full_logits_ptr = self.scratch.ensure_logits(&self.device, vocab)?;
        self.scratch.draft_tokens.upload_pod_async(stream, &[tok_id])?;
        self.encode_assistant_step(
            main_weights,
            main_kv,
            h_nextn_view.dev_ptr(),
            pos,
            0,
            false,
            0,
            true,
            0,
            0,
            0,
            full_logits_ptr,
        )?;
        stream.synchronize()?;
        let logits = self
            .scratch
            .logits
            .as_ref()
            .unwrap()
            .read_f32(stream, vocab)?;
        let h_next = self.scratch.h_next.read_f32(stream, d_out)?;
        Ok(AssistantStepOutput { logits, h_next })
    }
}
