use std::sync::Arc;

use loopy_core::{AssistantStepOutput, DraftShortlist, GemmaConfig, DEFAULT_SHORTLIST_SIZE};
use loopy_gguf::{GgufFile, Tokenizer};
use loopy_metal::{
    AssistantQNormRopeParams, AttnParams, BufferView, CommandBatch, LoopyKernels, MetalBuffer,
    MetalDevice, PipelineCache, PipelineKey, QuantType, ResidencySet, ShaderSuite,
    LM_ARGMAX_ROWS_PER_TG, MOE_MAX_VERIFY_TOKENS,
};

use crate::error::{EngineError, Result};
use crate::gemma4::{attn_decode_gqa4_512_fn, attn_decode_kernel_info, choose_attn_splits};
use crate::kv_cache::KvCache;
use crate::profiler::EngineProfile;
use crate::weights::{AssistantWeights, ModelWeights};

pub const MAX_ASSISTANT_DRAFT_LEN: usize = MOE_MAX_VERIFY_TOKENS - 1;
pub const DEFAULT_MTP_K_MAX: usize = 6;
pub const DEFAULT_MTP_DRAFT_CONF: f32 = 0.65;
const MAX_ATTN_SPLITS: usize = 32;

struct AssistantScratch {
    xh: Arc<MetalBuffer>,
    cur: Arc<MetalBuffer>,
    norm: Arc<MetalBuffer>,
    q: Arc<MetalBuffer>,
    attn_res: Arc<MetalBuffer>,
    tmp_o: Arc<MetalBuffer>,
    attn_out: Arc<MetalBuffer>,
    mlp_inter: Arc<MetalBuffer>,
    tmp_mlp: Arc<MetalBuffer>,
    out_norm: Arc<MetalBuffer>,
    h_next: Arc<MetalBuffer>,
    partial_o: Arc<MetalBuffer>,
    partial_ml: Arc<MetalBuffer>,
    argmax_partial_vals: Arc<MetalBuffer>,
    argmax_partial_idxs: Arc<MetalBuffer>,
    draft_tokens: Arc<MetalBuffer>,
    draft_probs: Arc<MetalBuffer>,
    shortlist_ids: Option<Arc<MetalBuffer>>,
    logits: Option<Arc<MetalBuffer>>,
    residency: ResidencySet,
}

impl AssistantScratch {
    fn new(device: &MetalDevice, cfg: &GemmaConfig) -> Result<Self> {
        let d_main = cfg.hidden_size_out;
        let d = cfg.hidden_size;
        let ff = cfg.feed_forward_length;
        let max_hd = cfg.head_dim_swa.max(cfg.head_dim_full);
        let max_q_dim = cfg.n_heads * max_hd;
        let vocab = cfg.vocab_size;

        let xh = device.alloc_shared_zeroed(2 * d_main * 4, Some("asst_xh"))?;
        let cur = device.alloc_shared_zeroed(d * 4, Some("asst_cur"))?;
        let norm = device.alloc_shared_zeroed(d * 4, Some("asst_norm"))?;
        let q = device.alloc_shared_zeroed(max_q_dim * 4, Some("asst_q"))?;
        let attn_res = device.alloc_shared_zeroed(max_q_dim * 4, Some("asst_attn_res"))?;
        let tmp_o = device.alloc_shared_zeroed(d * 4, Some("asst_tmp_o"))?;
        let attn_out = device.alloc_shared_zeroed(d * 4, Some("asst_attn_out"))?;
        let mlp_inter = device.alloc_shared_zeroed(ff * 4, Some("asst_mlp_inter"))?;
        let tmp_mlp = device.alloc_shared_zeroed(d * 4, Some("asst_tmp_mlp"))?;
        let out_norm = device.alloc_shared_zeroed(d * 4, Some("asst_out_norm"))?;
        let h_next = device.alloc_shared_zeroed(d_main * 4, Some("asst_h_next"))?;
        let partial_o = device.alloc_shared_zeroed(
            cfg.n_heads * MAX_ATTN_SPLITS * max_hd * 4,
            Some("asst_part_o"),
        )?;
        let partial_ml = device.alloc_shared_zeroed(
            cfg.n_heads * MAX_ATTN_SPLITS * 2 * 4,
            Some("asst_part_ml"),
        )?;

        let n_groups = (vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize;
        let argmax_partial_vals =
            device.alloc_shared_zeroed(n_groups * 4, Some("asst_am_vals"))?;
        let argmax_partial_idxs =
            device.alloc_shared_zeroed(n_groups * 4, Some("asst_am_idxs"))?;
        // Slot 0 holds seed token `cur_tok`, slots 1..=MAX_ASSISTANT_DRAFT_LEN hold drafted tokens.
        let draft_tokens = device.alloc_shared_zeroed(
            (MAX_ASSISTANT_DRAFT_LEN + 1) * 4,
            Some("asst_draft_tokens"),
        )?;
        let draft_probs = device.alloc_shared_zeroed(
            MAX_ASSISTANT_DRAFT_LEN * 4,
            Some("asst_draft_probs"),
        )?;

        let residency = device.new_residency_set_or_null(22, Some("loopy_assistant_scratch_residency"));
        residency.add_buffers([
            &*xh,
            &*cur,
            &*norm,
            &*q,
            &*attn_res,
            &*tmp_o,
            &*attn_out,
            &*mlp_inter,
            &*tmp_mlp,
            &*out_norm,
            &*h_next,
            &*partial_o,
            &*partial_ml,
            &*argmax_partial_vals,
            &*argmax_partial_idxs,
            &*draft_tokens,
            &*draft_probs,
        ]);
        residency.commit_and_pin();
        device.attach_residency_set(&residency);

        Ok(Self {
            xh,
            cur,
            norm,
            q,
            attn_res,
            tmp_o,
            attn_out,
            mlp_inter,
            tmp_mlp,
            out_norm,
            h_next,
            partial_o,
            partial_ml,
            argmax_partial_vals,
            argmax_partial_idxs,
            draft_tokens,
            draft_probs,
            shortlist_ids: None,
            logits: None,
            residency,
        })
    }

    fn ensure_shortlist_buf(&mut self, device: &MetalDevice, ids: &[u32]) -> Result<&Arc<MetalBuffer>> {
        let needed = ids.len() * 4;
        let recreate = self
            .shortlist_ids
            .as_ref()
            .is_none_or(|b| b.len() < needed);
        if recreate {
            let cap_elems = ids.len().max(DEFAULT_SHORTLIST_SIZE);
            let buf = device.alloc_shared_zeroed(cap_elems * 4, Some("asst_shortlist_ids"))?;
            self.residency.add_buffer(&buf);
            self.residency.commit_and_pin();
            self.shortlist_ids = Some(buf);
        }
        let buf = self.shortlist_ids.as_ref().unwrap();
        buf.write_slice(0, ids);
        Ok(buf)
    }

    fn write_shortlist_updates(&self, updates: &[(usize, u32)]) {
        if let Some(ref buf) = self.shortlist_ids {
            for &(slot, tok_id) in updates {
                buf.write_slice(slot * 4, &[tok_id]);
            }
        }
    }

    fn ensure_logits(&mut self, device: &MetalDevice, vocab_size: usize) -> Result<&Arc<MetalBuffer>> {
        if self.logits.is_none() {
            let buf = device.alloc_shared_zeroed(vocab_size * 4, Some("asst_logits"))?;
            self.residency.add_buffer(&buf);
            self.residency.commit_and_pin();
            self.logits = Some(buf);
        }
        Ok(self.logits.as_ref().unwrap())
    }
}

/// GPU Gemma 4 Assistant (MTP) drafter.
/// Attends directly over the main model's last SWA and Full KV caches (e.g., layers 28 & 29)
/// and drafts `K` tokens in ONE `MTLCommandBuffer` with zero mid-draft CPU sync.
pub struct Gemma4Assistant {
    device: MetalDevice,
    kernels: LoopyKernels,
    weights: AssistantWeights,
    scratch: AssistantScratch,
    main_swa_layer: Option<usize>,
    main_full_layer: Option<usize>,
    active_bytes_per_step: u64,
    shortlist: Option<DraftShortlist>,
    shortlist_tokenizer: Option<Arc<Tokenizer>>,
    shortlist_requested_cap: usize,
    shortlist_enabled: bool,
}

impl Drop for Gemma4Assistant {
    fn drop(&mut self) {
        self.scratch.residency.end_residency();
        self.device.detach_residency_set(&self.scratch.residency);
    }
}

impl Gemma4Assistant {
    pub fn from_weights(
        mut weights: AssistantWeights,
        main_config: &GemmaConfig,
        cache: Arc<PipelineCache>,
        fp16_acc: bool,
    ) -> Result<Self> {
        let keep_q8 = std::env::var("LOOPY_MTP_Q8")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        let embd_only = std::env::var("LOOPY_MTP_Q4_EMBD_ONLY")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        if !keep_q8
            && weights.token_embd.qtype == QuantType::Q8_0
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

        let device = cache.device().clone();
        warm_assistant_pipelines(&cache, &weights, fp16_acc)?;
        let kernels = LoopyKernels::new(cache, fp16_acc);
        let scratch = AssistantScratch::new(&device, cfg)?;
        let active_bytes_per_step = weights.active_matrix_bytes() as u64;

        Ok(Self {
            device,
            kernels,
            weights,
            scratch,
            main_swa_layer,
            main_full_layer,
            active_bytes_per_step,
            shortlist: None,
            shortlist_tokenizer: None,
            shortlist_requested_cap: 0,
            shortlist_enabled: false,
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
        if self.shortlist_enabled {
            self.shortlist.as_ref()
        } else {
            None
        }
    }

    /// Initializes or refreshes the dynamic `DraftShortlist` for sub-ms MTP LM-head evaluation.
    /// Returns `Ok(false)` when `requested_capacity == 0` or no tokenizer vocab is present.
    pub fn ensure_shortlist(
        &mut self,
        main_gguf: &GgufFile,
        requested_capacity: usize,
    ) -> Result<bool> {
        let d = self.weights.config().hidden_size;
        if requested_capacity == 0 || d * 4 > 32_768 {
            self.shortlist_enabled = false;
            return Ok(false);
        }
        if self.shortlist.is_some() && self.shortlist_requested_cap == requested_capacity {
            if let Some(ref mut sl) = self.shortlist {
                sl.reset_dynamic();
                if let Some(ref buf) = self.scratch.shortlist_ids {
                    buf.write_slice(0, sl.ids());
                }
            }
            self.shortlist_enabled = true;
            return Ok(true);
        }
        let tok = match Tokenizer::from_gguf(main_gguf)
            .or_else(|_| Tokenizer::from_gguf(self.weights.gguf()))
        {
            Ok(t) if t.vocab_size() > 0 => t,
            _ => {
                self.shortlist_enabled = false;
                return Ok(false);
            }
        };
        let sl = DraftShortlist::from_tokenizer(&tok, requested_capacity);
        if sl.is_empty() {
            self.shortlist_enabled = false;
            return Ok(false);
        }
        self.scratch.ensure_shortlist_buf(&self.device, sl.ids())?;
        self.shortlist = Some(sl);
        self.shortlist_tokenizer = Some(Arc::new(tok));
        self.shortlist_requested_cap = requested_capacity;
        self.shortlist_enabled = true;
        Ok(true)
    }

    /// Installs a pre-built `DraftShortlist` directly onto the GPU buffer.
    pub fn set_shortlist(
        &mut self,
        shortlist: DraftShortlist,
        tokenizer: Option<Arc<Tokenizer>>,
    ) -> Result<()> {
        let d = self.weights.config().hidden_size;
        if shortlist.is_empty() || d * 4 > 32_768 {
            self.shortlist_enabled = false;
            return Ok(());
        }
        self.scratch
            .ensure_shortlist_buf(&self.device, shortlist.ids())?;
        self.shortlist_requested_cap = shortlist.capacity();
        self.shortlist = Some(shortlist);
        self.shortlist_tokenizer = tokenizer;
        self.shortlist_enabled = true;
        Ok(())
    }

    pub fn merge_shortlist_prompt(&mut self, prompt: &[u32]) {
        if !self.shortlist_enabled {
            return;
        }
        if let Some(ref mut sl) = self.shortlist {
            let updates = sl.merge_context_tokens(prompt, self.shortlist_tokenizer.as_deref());
            self.scratch.write_shortlist_updates(&updates);
        }
    }

    pub fn push_shortlist_tokens(&mut self, tokens: &[u32]) {
        if !self.shortlist_enabled {
            return;
        }
        if let Some(ref mut sl) = self.shortlist {
            let mut updates = Vec::new();
            for &tok in tokens {
                if let Some(upd) = sl.push_token(tok) {
                    updates.push(upd);
                }
            }
            self.scratch.write_shortlist_updates(&updates);
        }
    }

    /// Drafts `k` tokens (`1 <= k <= MAX_ASSISTANT_DRAFT_LEN`) in ONE `MTLCommandBuffer`
    /// with ZERO mid-draft CPU synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_k(
        &mut self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        h_nextn: &BufferView,
        cur_tok: u32,
        start_pos: usize,
        k: usize,
        profile: Option<&mut EngineProfile>,
    ) -> Result<Vec<u32>> {
        let (toks, _) = self.draft_k_with_conf(
            main_weights,
            main_kv,
            h_nextn,
            cur_tok,
            start_pos,
            k,
            0.0,
            profile,
        )?;
        Ok(toks)
    }

    /// Drafts up to `max_k` tokens (`1 <= max_k <= MAX_ASSISTANT_DRAFT_LEN`) in ONE
    /// `MTLCommandBuffer` using the GPU `DraftShortlist` when active, truncating at the
    /// first token whose shortlist softmax probability falls below `draft_conf`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_k_with_conf(
        &mut self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        h_nextn: &BufferView,
        cur_tok: u32,
        start_pos: usize,
        max_k: usize,
        draft_conf: f32,
        mut profile: Option<&mut EngineProfile>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if max_k == 0 || main_kv.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let steps = max_k.min(MAX_ASSISTANT_DRAFT_LEN);
        let main_kv_len = main_kv.len();
        let profiling = profile.as_ref().is_some_and(|p| p.enabled);

        self.scratch.draft_tokens.write_slice(0, &[cur_tok]);

        let cfg = self.weights.config();
        let d = cfg.hidden_size;
        let d_main = cfg.hidden_size_out;
        let vocab = cfg.vocab_size;
        let softcap = cfg.final_logit_softcap.unwrap_or(0.0);

        let shortlist_len = if self.shortlist_enabled {
            self.shortlist.as_ref().map_or(0, DraftShortlist::len)
        } else {
            0
        };
        let use_shortlist = shortlist_len > 0 && self.scratch.shortlist_ids.is_some();

        let step_bytes = {
            let body_bytes = self
                .active_bytes_per_step
                .saturating_sub(self.weights.token_embd.byte_size as u64);
            let head_bytes = if use_shortlist {
                (shortlist_len * self.weights.token_embd.qtype.row_bytes(d)) as u64
            } else {
                self.weights.token_embd.byte_size as u64
            };
            body_bytes + head_bytes
        };

        let phase1_steps = if use_shortlist && draft_conf > 0.0 && steps > 3 {
            3
        } else {
            steps
        };

        self.run_draft_chunk(
            main_weights,
            main_kv,
            h_nextn,
            cur_tok,
            start_pos,
            0,
            phase1_steps,
            steps,
            main_kv_len,
            d,
            d_main,
            vocab,
            softcap,
            shortlist_len,
            use_shortlist,
            profiling,
            profile.as_deref_mut(),
            step_bytes,
        )?;

        let p1_probs = if use_shortlist {
            self.scratch.draft_probs.read_vec::<f32>(phase1_steps)
        } else {
            vec![1.0f32; phase1_steps]
        };
        if use_shortlist && draft_conf > 0.0 {
            if let Some(keep) = p1_probs.iter().position(|&p| p < draft_conf) {
                let all = self.scratch.draft_tokens.read_vec::<u32>(keep + 1);
                return Ok((all[1..=keep].to_vec(), p1_probs[..keep].to_vec()));
            }
        }

        if phase1_steps < steps {
            self.run_draft_chunk(
                main_weights,
                main_kv,
                h_nextn,
                cur_tok,
                start_pos,
                phase1_steps,
                steps,
                steps,
                main_kv_len,
                d,
                d_main,
                vocab,
                softcap,
                shortlist_len,
                use_shortlist,
                profiling,
                profile,
                step_bytes,
            )?;
        }

        let all = self.scratch.draft_tokens.read_vec::<u32>(steps + 1);
        let mut toks = all[1..=steps].to_vec();
        let mut probs = if use_shortlist {
            self.scratch.draft_probs.read_vec::<f32>(steps)
        } else {
            vec![1.0f32; steps]
        };
        if use_shortlist && draft_conf > 0.0 {
            let keep = probs.iter().position(|&p| p < draft_conf).unwrap_or(steps);
            toks.truncate(keep);
            probs.truncate(keep);
        }
        Ok((toks, probs))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_draft_chunk(
        &mut self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        h_nextn: &BufferView,
        cur_tok: u32,
        start_pos: usize,
        step_begin: usize,
        step_end: usize,
        total_steps: usize,
        main_kv_len: usize,
        d: usize,
        d_main: usize,
        vocab: usize,
        softcap: f32,
        shortlist_len: usize,
        use_shortlist: bool,
        profiling: bool,
        profile: Option<&mut EngineProfile>,
        step_bytes: u64,
    ) -> Result<()> {
        let draft_tokens_view = self.scratch.draft_tokens.full_view();
        let mut cmd = if profiling {
            CommandBatch::begin_profiled(
                &self.device,
                Some(self.weights.residency_set()),
                Some("loopy_mtp_draft_k"),
            )?
        } else {
            CommandBatch::begin_concurrent(
                &self.device,
                Some(self.weights.residency_set()),
                Some("loopy_mtp_draft_k"),
            )?
        };

        for step in step_begin..step_end {
            let step_pos = start_pos + step;
            let h_in_view = if step == 0 {
                h_nextn
            } else {
                &self.scratch.h_next.full_view()
            };

            if step == 0 {
                self.kernels.assistant_build_xh(
                    &cmd,
                    main_weights.token_embd.qtype,
                    &main_weights.token_embd.view,
                    h_in_view,
                    &self.scratch.xh.full_view(),
                    d_main as u32,
                    d as u32,
                    cur_tok,
                    (d_main as f32).sqrt(),
                )?;
            } else {
                self.kernels.assistant_build_xh_from_buf(
                    &cmd,
                    main_weights.token_embd.qtype,
                    &main_weights.token_embd.view,
                    h_in_view,
                    &draft_tokens_view,
                    step as u32,
                    &self.scratch.xh.full_view(),
                    d_main as u32,
                    d as u32,
                    (d_main as f32).sqrt(),
                )?;
            }
            cmd.memory_barrier_buffers();

            self.encode_assistant_body(&cmd, main_kv, step_pos, main_kv_len)?;

            let out_slot_view = self.scratch.draft_tokens.view((step + 1) * 4, 4);
            if use_shortlist {
                let sl_view = self
                    .scratch
                    .shortlist_ids
                    .as_ref()
                    .unwrap()
                    .view(0, shortlist_len * 4);
                let out_prob_view = self.scratch.draft_probs.view(step * 4, 4);
                self.kernels.assistant_shortlist_lm_head_argmax(
                    &cmd,
                    self.weights.token_embd.qtype,
                    &self.weights.token_embd.view,
                    &sl_view,
                    &self.scratch.out_norm.full_view(),
                    &out_slot_view,
                    &out_prob_view,
                    shortlist_len as u32,
                    d as u32,
                    softcap,
                )?;
            } else {
                self.kernels.lm_head_argmax_view(
                    &cmd,
                    self.weights.token_embd.qtype,
                    &self.weights.token_embd.view,
                    &self.scratch.out_norm.full_view(),
                    &self.scratch.argmax_partial_vals,
                    &self.scratch.argmax_partial_idxs,
                    &out_slot_view,
                    vocab as u32,
                    d as u32,
                    1,
                )?;
            }

            if step + 1 < total_steps {
                // Reads `out_norm` (disjoint from LM head), writing `h_next` concurrently.
                self.kernels.linear_forward(
                    &cmd,
                    self.weights.post_projection.qtype,
                    &self.weights.post_projection.view,
                    &self.scratch.out_norm.full_view(),
                    &self.scratch.h_next.full_view(),
                    d_main as u32,
                    d as u32,
                    1,
                )?;
                cmd.memory_barrier_buffers();
            }
        }

        if profiling {
            cmd.end_stage("MTP Draft")?;
        }
        let (timing, report) = cmd.commit_and_wait()?;
        if let Some(prof) = profile {
            let chunk_steps = step_end - step_begin;
            prof.record_mtp_draft(timing, &report, step_bytes * (chunk_steps as u64), chunk_steps);
        }
        Ok(())
    }

    /// Runs a single assistant step and returns full FP32 `logits` and `h_next` (for parity testing).
    pub fn forward_step_logits(
        &mut self,
        main_weights: &ModelWeights,
        main_kv: &KvCache,
        h_nextn: &BufferView,
        token_id: u32,
        pos: usize,
    ) -> Result<AssistantStepOutput> {
        if main_kv.is_empty() {
            return Err(EngineError::InvalidArgument(
                "assistant requires non-empty main KV cache".into(),
            ));
        }
        let main_kv_len = main_kv.len();
        let cfg = self.weights.config();
        let d = cfg.hidden_size;
        let d_main = cfg.hidden_size_out;
        let vocab = cfg.vocab_size;
        self.scratch.ensure_logits(&self.device, vocab)?;

        let cmd = CommandBatch::begin_concurrent(
            &self.device,
            Some(self.weights.residency_set()),
            Some("loopy_mtp_step_logits"),
        )?;

        self.kernels.assistant_build_xh(
            &cmd,
            main_weights.token_embd.qtype,
            &main_weights.token_embd.view,
            h_nextn,
            &self.scratch.xh.full_view(),
            d_main as u32,
            d as u32,
            token_id,
            (d_main as f32).sqrt(),
        )?;
        cmd.memory_barrier_buffers();

        self.encode_assistant_body(&cmd, main_kv, pos, main_kv_len)?;

        let logits_buf = self.scratch.logits.as_ref().unwrap();
        self.kernels.lm_head_logits(
            &cmd,
            self.weights.token_embd.qtype,
            false,
            &self.weights.token_embd.view,
            &self.scratch.out_norm.full_view(),
            logits_buf,
            vocab as u32,
            d as u32,
            1,
            0.0,
        )?;
        self.kernels.linear_forward(
            &cmd,
            self.weights.post_projection.qtype,
            &self.weights.post_projection.view,
            &self.scratch.out_norm.full_view(),
            &self.scratch.h_next.full_view(),
            d_main as u32,
            d as u32,
            1,
        )?;

        cmd.commit_and_wait()?;

        Ok(AssistantStepOutput {
            logits: self.scratch.logits.as_ref().unwrap().read_vec::<f32>(vocab),
            h_next: self.scratch.h_next.read_vec::<f32>(d_main),
        })
    }

    fn encode_assistant_body(
        &self,
        cmd: &CommandBatch<'_>,
        main_kv: &KvCache,
        step_pos: usize,
        main_kv_len: usize,
    ) -> Result<()> {
        let cfg = self.weights.config();
        let d = cfg.hidden_size;
        let d_main = cfg.hidden_size_out;
        let ff = cfg.feed_forward_length;
        let eps = cfg.rms_norm_eps;

        let xh_view = self.scratch.xh.full_view();
        let cur_view = self.scratch.cur.full_view();
        let norm_view = self.scratch.norm.full_view();
        let tmp_o_view = self.scratch.tmp_o.full_view();
        let attn_out_view = self.scratch.attn_out.full_view();
        let mlp_inter_view = self.scratch.mlp_inter.full_view();
        let tmp_mlp_view = self.scratch.tmp_mlp.full_view();
        let out_norm_view = self.scratch.out_norm.full_view();

        self.kernels.linear_forward(
            cmd,
            self.weights.pre_projection.qtype,
            &self.weights.pre_projection.view,
            &xh_view,
            &cur_view,
            d as u32,
            (2 * d_main) as u32,
            1,
        )?;
        cmd.memory_barrier_buffers();

        for (layer_idx, lw) in self.weights.layers.iter().enumerate() {
            let lcfg = &cfg.layers[layer_idx];
            let hd = lcfg.head_dim;
            let q_dim = lcfg.n_heads * hd;
            let q_view = self.scratch.q.view(0, q_dim * 4);
            let attn_res_view = self.scratch.attn_res.view(0, q_dim * 4);

            let main_kv_layer = if lcfg.is_swa {
                self.main_swa_layer.expect("main SWA layer validated")
            } else {
                self.main_full_layer.expect("main Full layer validated")
            };

            self.kernels.rmsnorm_simple(
                cmd,
                &cur_view,
                Some(&lw.attn_norm),
                &norm_view,
                d as u32,
                1,
                eps,
            )?;
            cmd.memory_barrier_buffers();

            self.kernels.linear_forward(
                cmd,
                lw.attn_q.qtype,
                &lw.attn_q.view,
                &norm_view,
                &q_view,
                q_dim as u32,
                d as u32,
                1,
            )?;
            cmd.memory_barrier_buffers();

            let rope_freqs_opt = if lcfg.uses_rope_freqs {
                self.weights.rope_freqs.as_ref()
            } else {
                None
            };
            self.kernels.assistant_q_norm_rope(
                cmd,
                lcfg.is_swa,
                &q_view,
                &lw.attn_q_norm,
                rope_freqs_opt,
                AssistantQNormRopeParams {
                    n_q_heads: lcfg.n_heads as u32,
                    head_dim: hd as u32,
                    pos: step_pos as u32,
                    rope_n_dims: lcfg.rope_dim as u32,
                    has_rope_freqs: u32::from(rope_freqs_opt.is_some()),
                    rope_theta: lcfg.rope_theta,
                    eps,
                    _pad: 0,
                },
            )?;
            cmd.memory_barrier_buffers();

            let k_len = if lcfg.is_swa && cfg.sliding_window > 0 {
                main_kv_len.min(cfg.sliding_window)
            } else {
                main_kv_len
            };
            let (_, attn_grid_heads) = attn_decode_kernel_info(lcfg.n_heads, lcfg.n_kv_heads, hd);
            let n_splits = choose_attn_splits(attn_grid_heads, 1, k_len, MAX_ATTN_SPLITS);

            self.kernels.attention_forward(
                cmd,
                lcfg.is_swa,
                &q_view,
                main_kv.k_view(main_kv_layer),
                main_kv.v_view(main_kv_layer),
                &attn_res_view,
                &self.scratch.partial_o,
                &self.scratch.partial_ml,
                AttnParams {
                    n_tok: 1,
                    n_q_heads: lcfg.n_heads as u32,
                    n_kv_heads: lcfg.n_kv_heads as u32,
                    head_dim: hd as u32,
                    start_pos: step_pos as u32,
                    kv_capacity: main_kv.layer_capacity(main_kv_layer) as u32,
                    window_size: cfg.sliding_window as u32,
                    n_splits: n_splits as u32,
                    scale: cfg.attn_scale,
                    kv_valid_len: main_kv_len as u32,
                    _pad1: 0,
                    _pad2: 0,
                },
            )?;
            cmd.memory_barrier_buffers();

            self.kernels.attn_out_postnorm_res(
                cmd,
                lw.attn_output.qtype,
                &lw.attn_output.view,
                &attn_res_view,
                &tmp_o_view,
                &lw.post_attention_norm,
                &cur_view,
                &attn_out_view,
                d as u32,
                q_dim as u32,
                1,
                eps,
            )?;
            cmd.memory_barrier_buffers();

            self.kernels.rmsnorm_simple(
                cmd,
                &attn_out_view,
                Some(&lw.ffn_norm),
                &norm_view,
                d as u32,
                1,
                eps,
            )?;
            cmd.memory_barrier_buffers();

            self.kernels.dense_mlp_gate_up_from_norm(
                cmd,
                lw.ffn_gate.qtype,
                &norm_view,
                &lw.ffn_gate.view,
                &lw.ffn_up.view,
                &mlp_inter_view,
                d as u32,
                ff as u32,
                1,
            )?;
            cmd.memory_barrier_buffers();

            self.kernels.linear_forward(
                cmd,
                lw.ffn_down.qtype,
                &lw.ffn_down.view,
                &mlp_inter_view,
                &tmp_mlp_view,
                d as u32,
                ff as u32,
                1,
            )?;
            cmd.memory_barrier_buffers();

            self.kernels.rmsnorm_add_res_scale(
                cmd,
                &tmp_mlp_view,
                &lw.post_ffw_norm,
                &attn_out_view,
                &cur_view,
                d as u32,
                1,
                eps,
                lw.layer_output_scale,
            )?;
            cmd.memory_barrier_buffers();
        }

        self.kernels.rmsnorm_simple(
            cmd,
            &cur_view,
            Some(&self.weights.output_norm),
            &out_norm_view,
            d as u32,
            1,
            eps,
        )?;
        cmd.memory_barrier_buffers();
        Ok(())
    }
}

fn warm_assistant_pipelines(
    cache: &PipelineCache,
    weights: &AssistantWeights,
    fp16_acc: bool,
) -> Result<()> {
    use std::collections::HashSet;
    for emb_qt in [
        QuantType::Q6K,
        QuantType::Q8_0,
        QuantType::Q4_0,
        QuantType::Q4K,
        QuantType::Q2K,
    ] {
        cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::Assistant,
            "assistant_build_xh",
            emb_qt,
        ))?;
        cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::Assistant,
            "assistant_build_xh_from_buf",
            emb_qt,
        ))?;
    }
    let mut linear_qtypes = HashSet::new();
    linear_qtypes.insert(weights.pre_projection.qtype);
    linear_qtypes.insert(weights.post_projection.qtype);
    let mut mlp_qtypes = HashSet::new();
    let mut swa_configs = HashSet::new();
    for (i, lw) in weights.layers.iter().enumerate() {
        linear_qtypes.insert(lw.attn_q.qtype);
        linear_qtypes.insert(lw.attn_output.qtype);
        linear_qtypes.insert(lw.ffn_down.qtype);
        mlp_qtypes.insert(lw.ffn_gate.qtype);
        let lcfg = &weights.config().layers[i];
        let (split_fn, _) = attn_decode_kernel_info(lcfg.n_heads, lcfg.n_kv_heads, lcfg.head_dim);
        let gqa4_fn = attn_decode_gqa4_512_fn(
            lcfg.is_swa,
            lcfg.n_heads,
            lcfg.n_kv_heads,
            lcfg.head_dim,
        );
        swa_configs.insert((lcfg.is_swa, split_fn, gqa4_fn));
    }
    for qt in linear_qtypes {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Quant,
            fn_name: "quant_gemv",
            quant_type: qt,
            n_tok: 1,
            fp16_acc,
            ..Default::default()
        })?;
    }
    for qt in mlp_qtypes {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "dense_mlp_gate_up_from_norm",
            quant_type: qt,
            fp16_acc,
            ..Default::default()
        })?;
    }
    for (is_swa, split_fn, gqa4_fn) in swa_configs {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Assistant,
            fn_name: "assistant_q_norm_rope",
            is_swa,
            ..Default::default()
        })?;
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Attention,
            fn_name: split_fn,
            is_swa,
            ..Default::default()
        })?;
        if let Some(g4_fn) = gqa4_fn {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Attention,
                fn_name: g4_fn,
                is_swa,
                ..Default::default()
            })?;
        }
    }
    cache.get_pipeline(PipelineKey::simple(
        ShaderSuite::Attention,
        "attn_decode_reduce",
    ))?;
    cache.get_pipeline(PipelineKey::simple(
        ShaderSuite::LmHead,
        "lm_head_argmax_stage2",
    ))?;
    cache.get_pipeline(PipelineKey {
        suite: ShaderSuite::LmHead,
        fn_name: "lm_head_argmax_stage1",
        quant_type: weights.token_embd.qtype,
        fp16_acc,
        ..Default::default()
    })?;
    for use_softcap in [false, true] {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Assistant,
            fn_name: "assistant_shortlist_lm_head_stage1",
            quant_type: weights.token_embd.qtype,
            use_softcap,
            ..Default::default()
        })?;
    }
    cache.get_pipeline(PipelineKey::simple(
        ShaderSuite::Assistant,
        "assistant_shortlist_lm_head_stage2",
    ))?;
    Ok(())
}
