//! Continuous batching for Qwen4-35B-A3B on Metal.
//!
//! `BatchQwen4Engine` runs up to `MAX_BATCH_SEQS` sequences on one `MetalQwen4Engine` with one
//! state per slot. A decode step puts one token of every active slot into a single window:
//! projections, HC, router, MoE and the LM head run once over all rows with the same `T = n`
//! kernels as verify windows (bitwise equal per row), while GDN, PLE fusion and attention run
//! per slot on that slot's state. Prefill runs per slot through the single-stream prefill path
//! with 2048-token chunks (`LOOPY_QWEN4_BATCH_PREFILL_CHUNK`, matching the single-stream default)
//! thanks to shared sublayer scratch aliasing. On the bench prompts every slot emits the tokens
//! a single-stream run of its prompt emits (`bench/mac/jobs/qwen4_batch_parity.sh`).
//!
//! Slots update their SSM states in place (no rollback is needed without speculation), which
//! halves the 63 MiB of GDN state per slot, and each slot's KV cache is sized when a request is
//! admitted.

use std::sync::Arc;
use std::time::Instant;

use crate::batch::{BatchEngineConfig, BatchRunStats, BatchStepOutput, BatchStreamOutput, MAX_BATCH_SEQS};
use crate::error::{EngineError, Result};
use crate::qwen4::{env_usize, MetalQwen4Engine, DEFAULT_BATCH_PREFILL_CHUNK};
use crate::qwen4_weights::Qwen4Weights;
use crate::{EngineConfig, PrefillOutput, SamplingMode, StopReason};

/// KV positions a slot gets on top of the request's prompt and generation budget.
const SLOT_KV_SLACK: usize = 64;

pub struct BatchQwen4Engine {
    eng: MetalQwen4Engine,
    max_batch: usize,
    config: BatchEngineConfig,
    /// Slots of the last `generate_batch_greedy` that copied an identical prompt's prefill.
    pub shared_prefills: usize,
}

impl BatchQwen4Engine {
    pub fn from_weights(weights: Arc<Qwen4Weights>, config: BatchEngineConfig) -> Result<Self> {
        let max_batch = config.max_batch.clamp(1, MAX_BATCH_SEQS);
        let max_ctx = config.initial_full_kv_capacity.max(256);
        let eng_cfg = EngineConfig { profile: config.profile, initial_full_kv_capacity: max_ctx, ..EngineConfig::default() };
        let chunk = env_usize("LOOPY_QWEN4_BATCH_PREFILL_CHUNK", DEFAULT_BATCH_PREFILL_CHUNK);
        let eng = MetalQwen4Engine::build(weights, eng_cfg, max_batch, 256, max_ctx, false, false, chunk)?;
        Ok(Self { eng, max_batch, config, shared_prefills: 0 })
    }

    pub fn weights(&self) -> &Arc<Qwen4Weights> {
        self.eng.weights()
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn slot_len(&self, slot: usize) -> usize {
        self.eng.seq_len_of(slot)
    }

    pub fn warmup(&mut self) -> Result<()> {
        self.eng.warmup()
    }

    /// Per-stage GPU table of the inner engine (`LOOPY_QWEN4_PROFILE=1`).
    pub fn profile_table(&self) -> String {
        self.eng.profile_table()
    }

    pub fn reset_profile(&mut self) {
        self.eng.reset_profile()
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.check_slot(slot)?;
        self.eng.reset_seq(slot)
    }

    fn check_slot(&self, slot: usize) -> Result<()> {
        if slot >= self.eng.n_seqs() {
            return Err(EngineError::InvalidArgument(format!("slot {slot} >= max_batch {}", self.max_batch)));
        }
        Ok(())
    }

    /// Gives `slot` room for `positions` positions (reallocating clears the slot).
    pub fn ensure_slot_capacity(&mut self, slot: usize, positions: usize) -> Result<()> {
        self.check_slot(slot)?;
        self.eng.ensure_seq_capacity(slot, positions)
    }

    /// Resets `slot` and prefills `tokens`. The chunk size is the engine's own prefill chunk
    /// (the argument is accepted for API parity).
    pub fn prefill_slot(&mut self, slot: usize, tokens: &[u32], _chunk_size: usize, sampling: SamplingMode) -> Result<PrefillOutput> {
        self.check_slot(slot)?;
        let need = tokens.len() + 128 + SLOT_KV_SLACK;
        if self.eng.kv_cap_of(slot) < tokens.len() + 1 {
            self.eng.ensure_seq_capacity(slot, need)?;
        }
        self.eng.warmup()?;
        self.eng.reset_seq(slot)?;
        self.eng.prefill_seq(slot, tokens, sampling, false)
    }

    /// One greedy decode step: `(slot, input token)` per active slot.
    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<BatchStepOutput> {
        let wall = Instant::now();
        for &(slot, _) in active {
            self.check_slot(slot)?;
        }
        let (toks, gpu_ms) = self.eng.step_seqs(active)?;
        Ok(BatchStepOutput {
            slot_tokens: active.iter().zip(toks).map(|(&(s, _), t)| (s, t)).collect(),
            gpu_ms,
            wall_ms: wall.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Greedy generation for `prompts` with continuous batching: up to `max_batch` requests run
    /// at once, and a finished request's slot takes the next queued prompt.
    pub fn generate_batch_greedy(
        &mut self,
        prompts: &[&[u32]],
        max_tokens: usize,
        eos_token_id: Option<u32>,
        stop_token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<BatchRunStats> {
        if max_tokens == 0 {
            return Err(EngineError::InvalidArgument("generate_batch_greedy requires max_tokens >= 1".into()));
        }
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                return Err(EngineError::InvalidArgument(format!("prompt {i} is empty")));
            }
        }
        let n_req = prompts.len();
        self.shared_prefills = 0;
        let is_stop = |tok: u32| -> Option<StopReason> {
            if eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };
        let mut streams: Vec<BatchStreamOutput> = (0..n_req)
            .map(|i| BatchStreamOutput {
                request_index: i,
                slot: i % self.max_batch,
                prompt_tokens: prompts[i].len(),
                generated: Vec::with_capacity(max_tokens),
                ttft_ms: 0.0,
                finished: false,
                stop_reason: StopReason::Length,
            })
            .collect();
        // Shortest prompts first (LOOPY_QWEN4_BATCH_SJF=0 keeps request order): every request
        // gets the same tokens either way, but short prompts reach their first token sooner.
        let sjf = std::env::var("LOOPY_QWEN4_BATCH_SJF").map_or(true, |v| v.trim() != "0");
        let mut admit: Vec<usize> = (0..n_req).collect();
        if sjf {
            admit.sort_by_key(|&i| prompts[i].len());
        }
        // Identical prompts admitted before the next decode step share one prefill: the later
        // slot gets an exact copy of the first slot's state (LOOPY_QWEN4_BATCH_SHARE=0 prefills
        // every slot). A donor is only valid until the batch steps, which advances its state.
        let share = std::env::var("LOOPY_QWEN4_BATCH_SHARE").map_or(true, |v| v.trim() != "0");
        let pack_pf = std::env::var("LOOPY_QWEN4_BATCH_PACK_PF").is_ok_and(|v| v.trim() == "1");
        let mut donors: Vec<(usize, usize, u32)> = Vec::new(); // (request, slot, first token)
        let mut next_req = 0usize;
        let mut active: Vec<(usize, usize, u32)> = Vec::with_capacity(self.max_batch);
        let mut free_slots: Vec<usize> = (0..self.max_batch).rev().collect();
        let (mut prefill_wall_ms, mut decode_wall_ms, mut decode_gpu_ms) = (0.0f64, 0.0f64, 0.0f64);
        let mut decode_tokens = 0usize;
        let run_start = Instant::now();
        loop {
            let mut wave: Vec<(usize, usize)> = Vec::new();
            while next_req < n_req && !free_slots.is_empty() {
                let slot = free_slots.pop().unwrap();
                let req = admit[next_req];
                next_req += 1;
                wave.push((slot, req));
            }
            if !wave.is_empty() {
                let mut unique: Vec<(usize, usize, &[u32])> = Vec::new();
                let mut copied: Vec<(usize, usize, usize)> = Vec::new(); // (slot, req, dslot_or_donor_req_slot)
                for &(slot, req) in &wave {
                    if let Some(&(_, dslot, tok)) = donors.iter().find(|&&(r, _, _)| prompts[r] == prompts[req]) {
                        let t_pf = Instant::now();
                        self.eng.copy_seq(dslot, slot)?;
                        prefill_wall_ms += t_pf.elapsed().as_secs_f64() * 1000.0;
                        self.shared_prefills += 1;
                        let st = &mut streams[req];
                        st.slot = slot;
                        st.ttft_ms = run_start.elapsed().as_secs_f64() * 1000.0;
                        if let Some(r) = is_stop(tok) {
                            st.finished = true;
                            st.stop_reason = r;
                            free_slots.push(slot);
                            donors.retain(|d| d.1 != slot);
                        } else {
                            st.generated.push(tok);
                            if st.generated.len() >= max_tokens {
                                st.finished = true;
                                free_slots.push(slot);
                                donors.retain(|d| d.1 != slot);
                            } else {
                                active.push((slot, req, tok));
                            }
                        }
                    } else if share {
                        if let Some(&(dslot, _, _)) = unique.iter().find(|&&(_, dr, _)| prompts[dr] == prompts[req]) {
                            copied.push((slot, req, dslot));
                        } else {
                            unique.push((slot, req, prompts[req]));
                        }
                    } else {
                        unique.push((slot, req, prompts[req]));
                    }
                }
                if !unique.is_empty() {
                    let t_pf = Instant::now();
                    if pack_pf && unique.len() >= 2 {
                        self.eng.warmup()?;
                        for &(slot, req, _) in &unique {
                            let need = prompts[req].len() + max_tokens + SLOT_KV_SLACK;
                            if self.eng.kv_cap_of(slot) < prompts[req].len() + 1 {
                                self.eng.ensure_seq_capacity(slot, need)?;
                            }
                            self.eng.reset_seq(slot)?;
                        }
                        let cap = self.eng.prefill_cap();
                        let mut first_toks = vec![0u32; unique.len()];
                        let mut i = 0usize;
                        while i < unique.len() {
                            if unique[i].2.len() >= cap {
                                let (slot, _, toks) = unique[i];
                                first_toks[i] = self.eng.prefill_seq(slot, toks, SamplingMode::Greedy, false)?.next_token_id;
                                i += 1;
                            } else {
                                let mut sum = 0usize;
                                let start_i = i;
                                while i < unique.len() && (sum == 0 || sum + unique[i].2.len() <= cap) {
                                    sum += unique[i].2.len();
                                    i += 1;
                                }
                                let batch: Vec<(usize, &[u32])> = unique[start_i..i].iter().map(|&(s, _, p)| (s, p)).collect();
                                let toks = self.eng.prefill_seqs(&batch)?;
                                for (k, tok) in toks.into_iter().enumerate() {
                                    first_toks[start_i + k] = tok;
                                }
                            }
                        }
                        prefill_wall_ms += t_pf.elapsed().as_secs_f64() * 1000.0;
                        let ttft = run_start.elapsed().as_secs_f64() * 1000.0;
                        for (idx, &(slot, req, _)) in unique.iter().enumerate() {
                            let first = first_toks[idx];
                            if share {
                                donors.push((req, slot, first));
                            }
                            let st = &mut streams[req];
                            st.slot = slot;
                            st.ttft_ms = ttft;
                            if let Some(r) = is_stop(first) {
                                st.finished = true;
                                st.stop_reason = r;
                                free_slots.push(slot);
                                donors.retain(|d| d.1 != slot);
                            } else {
                                st.generated.push(first);
                                if st.generated.len() >= max_tokens {
                                    st.finished = true;
                                    free_slots.push(slot);
                                    donors.retain(|d| d.1 != slot);
                                } else {
                                    active.push((slot, req, first));
                                }
                            }
                        }
                    } else {
                        for &(slot, req, _) in &unique {
                            let tp = Instant::now();
                            self.ensure_slot_capacity(slot, prompts[req].len() + max_tokens + SLOT_KV_SLACK)?;
                            let pf = self.prefill_slot(slot, prompts[req], chunk_size, SamplingMode::Greedy)?;
                            let first = pf.next_token_id;
                            if share {
                                donors.push((req, slot, first));
                            }
                            prefill_wall_ms += tp.elapsed().as_secs_f64() * 1000.0;
                            let st = &mut streams[req];
                            st.slot = slot;
                            st.ttft_ms = run_start.elapsed().as_secs_f64() * 1000.0;
                            if let Some(r) = is_stop(first) {
                                st.finished = true;
                                st.stop_reason = r;
                                free_slots.push(slot);
                                donors.retain(|d| d.1 != slot);
                            } else {
                                st.generated.push(first);
                                if st.generated.len() >= max_tokens {
                                    st.finished = true;
                                    free_slots.push(slot);
                                    donors.retain(|d| d.1 != slot);
                                } else {
                                    active.push((slot, req, first));
                                }
                            }
                        }
                    }
                }
                for (slot, req, dslot) in copied {
                    let t_pf = Instant::now();
                    let first = donors.iter().find(|&&(_, ds, _)| ds == dslot).map(|d| d.2).unwrap();
                    self.eng.copy_seq(dslot, slot)?;
                    prefill_wall_ms += t_pf.elapsed().as_secs_f64() * 1000.0;
                    self.shared_prefills += 1;
                    let st = &mut streams[req];
                    st.slot = slot;
                    st.ttft_ms = run_start.elapsed().as_secs_f64() * 1000.0;
                    if let Some(r) = is_stop(first) {
                        st.finished = true;
                        st.stop_reason = r;
                        free_slots.push(slot);
                        donors.retain(|d| d.1 != slot);
                    } else {
                        st.generated.push(first);
                        if st.generated.len() >= max_tokens {
                            st.finished = true;
                            free_slots.push(slot);
                            donors.retain(|d| d.1 != slot);
                        } else {
                            active.push((slot, req, first));
                        }
                    }
                }
            }
            if active.is_empty() {
                break;
            }
            donors.clear();
            let step_in: Vec<(usize, u32)> = active.iter().map(|&(s, _, t)| (s, t)).collect();
            let out = self.step_batch(&step_in)?;
            decode_wall_ms += out.wall_ms;
            decode_gpu_ms += out.gpu_ms;
            decode_tokens += out.slot_tokens.len();
            let mut next_active = Vec::with_capacity(active.len());
            for (i, &(slot, req, _)) in active.iter().enumerate() {
                let tok = out.slot_tokens[i].1;
                let st = &mut streams[req];
                if let Some(r) = is_stop(tok) {
                    st.finished = true;
                    st.stop_reason = r;
                    free_slots.push(slot);
                } else {
                    st.generated.push(tok);
                    if st.generated.len() >= max_tokens {
                        st.finished = true;
                        free_slots.push(slot);
                    } else {
                        next_active.push((slot, req, tok));
                    }
                }
            }
            active = next_active;
        }
        let total_generated = streams.iter().map(|s| s.generated.len()).sum();
        let agg_decode_tok_per_sec = if decode_wall_ms > 0.0 { decode_tokens as f64 / (decode_wall_ms / 1000.0) } else { 0.0 };
        let _ = &self.config;
        Ok(BatchRunStats {
            streams,
            prefill_wall_ms,
            decode_wall_ms,
            decode_gpu_ms,
            total_generated,
            decode_tokens,
            agg_decode_tok_per_sec,
        })
    }
}
