//! Continuous batching for Inkling 2 (`inkling2`, `inkling2_loop`) on Metal.
//!
//! `BatchInkling2Engine` runs up to `MAX_BATCH_SEQS` sequences on one `MetalInkling2Engine` with
//! per-slot KV and short-conv states. A decode step evaluates projections, depth mix, loop
//! controllers, router, MoE, and LM head across all active rows at once (`T = n`), while stateful
//! ops (`attn_prep`, `attn_decode`, `short_conv_resid`) target each slot's disjoint state buffer.

use std::sync::Arc;
use std::time::Instant;

use crate::batch::{BatchEngineConfig, BatchRunStats, BatchStepOutput, BatchStreamOutput, MAX_BATCH_SEQS};
use crate::error::{EngineError, Result};
use crate::inkling2::{env_usize, MetalInkling2Engine, DEFAULT_INKLING2_BATCH_PREFILL_CHUNK};
use crate::inkling2_weights::Inkling2Weights;
use crate::{EngineConfig, PrefillOutput, SamplingMode, StopReason};

const SLOT_KV_SLACK: usize = 64;

pub struct BatchInkling2Engine {
    eng: MetalInkling2Engine,
    max_batch: usize,
    config: BatchEngineConfig,
    /// Slots of the last `generate_batch_greedy` that copied an identical prompt's prefill.
    pub shared_prefills: usize,
}

impl BatchInkling2Engine {
    pub fn from_weights(weights: Arc<Inkling2Weights>, config: BatchEngineConfig) -> Result<Self> {
        let max_batch = config.max_batch.clamp(1, MAX_BATCH_SEQS);
        let max_ctx = config.initial_full_kv_capacity.max(256);
        let eng_cfg = EngineConfig {
            profile: config.profile,
            initial_full_kv_capacity: max_ctx,
            ..EngineConfig::default()
        };
        let chunk = env_usize(
            "LOOPY_INKLING2_BATCH_PREFILL_CHUNK",
            DEFAULT_INKLING2_BATCH_PREFILL_CHUNK,
        );
        let init_cap = 256usize.min(max_ctx);
        let eng = MetalInkling2Engine::build(weights, eng_cfg, max_batch, init_cap, chunk)?;
        Ok(Self {
            eng,
            max_batch,
            config,
            shared_prefills: 0,
        })
    }

    pub fn weights(&self) -> &Arc<Inkling2Weights> {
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
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} >= max_batch {}",
                self.max_batch
            )));
        }
        Ok(())
    }

    pub fn ensure_slot_capacity(&mut self, slot: usize, positions: usize) -> Result<()> {
        self.check_slot(slot)?;
        self.eng.ensure_seq_capacity(slot, positions)
    }

    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        _chunk_size: usize,
        sampling: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.check_slot(slot)?;
        let need = tokens.len() + 128 + SLOT_KV_SLACK;
        if self.eng.kv_cap_of(slot) < tokens.len() + 1 {
            self.eng.ensure_seq_capacity(slot, need)?;
        }
        self.eng.warmup()?;
        self.eng.reset_seq(slot)?;
        self.eng.prefill_seq(slot, tokens, sampling)
    }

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

    pub fn generate_batch_greedy(
        &mut self,
        prompts: &[&[u32]],
        max_tokens: usize,
        eos_token_id: Option<u32>,
        stop_token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<BatchRunStats> {
        if max_tokens == 0 {
            return Err(EngineError::InvalidArgument(
                "generate_batch_greedy requires max_tokens >= 1".into(),
            ));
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

        let sjf = std::env::var("LOOPY_INKLING2_BATCH_SJF").map_or(true, |v| v.trim() != "0");
        let mut admit: Vec<usize> = (0..n_req).collect();
        if sjf {
            admit.sort_by_key(|&i| prompts[i].len());
        }
        let share = std::env::var("LOOPY_INKLING2_BATCH_SHARE").map_or(true, |v| v.trim() != "0");
        let mut donors: Vec<(usize, usize, u32)> = Vec::new();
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
                let mut unique: Vec<(usize, usize)> = Vec::new();
                let mut copied: Vec<(usize, usize, usize)> = Vec::new();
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
                        if let Some(&(dslot, _)) = unique.iter().find(|&&(_, dr)| prompts[dr] == prompts[req]) {
                            copied.push((slot, req, dslot));
                        } else {
                            unique.push((slot, req));
                        }
                    } else {
                        unique.push((slot, req));
                    }
                }
                for &(slot, req) in &unique {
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
        let agg_decode_tok_per_sec = if decode_wall_ms > 0.0 {
            decode_tokens as f64 / (decode_wall_ms / 1000.0)
        } else {
            0.0
        };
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
