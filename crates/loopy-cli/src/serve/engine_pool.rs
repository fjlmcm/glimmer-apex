//! Inference scheduling backends (Gemma 4, Qwen4, and Inkling 2 single/batch workers).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
#[cfg(not(target_os = "macos"))]
use std::time::Duration;
use std::time::Instant;

#[cfg(not(target_os = "macos"))]
use loopy_core::{greedy_argmax, Sampler, DEFAULT_SHORTLIST_SIZE};
use loopy_core::SamplingParams;
use loopy_engine::{
    speculative::generate_until, BatchGemma4Engine, GlimmerRawImage, SamplingMode, SpecMode,
    StopReason,
};
#[cfg(not(target_os = "macos"))]
use loopy_engine::{
    BatchInkling2Engine, BatchQwen4Engine, CudaDSparkDrafter, CudaGlimmerEngine, CudaInkling2Engine,
    CudaQwen4Engine, DSparkRunStats, GenerateConfig, GlimmerImageSpan,
};
use loopy_gguf::{TokenStreamDecoder, Tokenizer};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::Mutex;

#[cfg(not(target_os = "macos"))]
use crate::common::{inkling2_generate, RuntimeOpts};
use crate::common::{prepare_prefix_cache_safe, LoadedRuntime};
use crate::sys::peak_rss_bytes;

use super::parser::StopBuffer;

/// GGUF special control tags that must survive token-to-text decoding in chat/messages endpoints
/// so `AssistantOutputParser` can parse `<think>...</think>`, `<|channel>thought...<channel|>`,
/// and `<tool_call>...</tool_call>` blocks incrementally.
pub const PRESERVED_SPECIAL_TAGS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|channel>",
    "<channel|>",
];

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Done {
        finish_reason: StopReason,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tok_s: f64,
        stop_sequence: Option<String>,
    },
    Error(String),
}

pub struct InferenceJob {
    pub prompt_tokens: Vec<u32>,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub glimmer_images: Vec<GlimmerRawImage>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_sequences: Vec<String>,
    pub preserve_special_tags: bool,
    pub tx: UnboundedSender<StreamEvent>,
}

/// Live operational telemetry exposed via `/v1/status` and `/metrics`.
pub struct ServerMetrics {
    pub active_requests: AtomicUsize,
    pub queued_requests: AtomicUsize,
    pub total_requests: AtomicU64,
    pub total_errors: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_completion_tokens: AtomicU64,
    pub total_ttft_us: AtomicU64,
    pub ttft_samples: AtomicU64,
    pub total_decode_mtps: AtomicU64,
    pub decode_samples: AtomicU64,
    pub ready: AtomicBool,
    pub started_at: Instant,
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            active_requests: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            total_errors: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
            total_ttft_us: AtomicU64::new(0),
            ttft_samples: AtomicU64::new(0),
            total_decode_mtps: AtomicU64::new(0),
            decode_samples: AtomicU64::new(0),
            ready: AtomicBool::new(true),
            started_at: Instant::now(),
        }
    }

    pub fn record_completion(
        &self,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tok_s: f64,
    ) {
        self.total_prompt_tokens
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.total_completion_tokens
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        if ttft_ms.is_finite() && ttft_ms > 0.0 {
            self.total_ttft_us
                .fetch_add((ttft_ms * 1000.0) as u64, Ordering::Relaxed);
            self.ttft_samples.fetch_add(1, Ordering::Relaxed);
        }
        if decode_tok_s.is_finite() && decode_tok_s > 0.0 {
            self.total_decode_mtps
                .fetch_add((decode_tok_s * 1000.0) as u64, Ordering::Relaxed);
            self.decode_samples.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn avg_ttft_ms(&self) -> f64 {
        let samples = self.ttft_samples.load(Ordering::Relaxed);
        if samples == 0 {
            return 0.0;
        }
        (self.total_ttft_us.load(Ordering::Relaxed) as f64 / 1000.0) / (samples as f64)
    }

    pub fn avg_decode_tok_s(&self) -> f64 {
        let samples = self.decode_samples.load(Ordering::Relaxed);
        if samples == 0 {
            return 0.0;
        }
        (self.total_decode_mtps.load(Ordering::Relaxed) as f64 / 1000.0) / (samples as f64)
    }

    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    pub fn render_prometheus(&self, model: &str, backend: &str, max_batch: usize) -> String {
        let m = escape_prom_label(model);
        let b = escape_prom_label(backend);
        format!(
            "# HELP loopy_requests_total Total inference requests accepted.\n\
             # TYPE loopy_requests_total counter\n\
             loopy_requests_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_request_errors_total Total failed or rejected inference requests.\n\
             # TYPE loopy_request_errors_total counter\n\
             loopy_request_errors_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_prompt_tokens_total Total prompt tokens processed.\n\
             # TYPE loopy_prompt_tokens_total counter\n\
             loopy_prompt_tokens_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_completion_tokens_total Total completion tokens generated.\n\
             # TYPE loopy_completion_tokens_total counter\n\
             loopy_completion_tokens_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_active_requests Requests currently executing on engine slots.\n\
             # TYPE loopy_active_requests gauge\n\
             loopy_active_requests{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_queued_requests Requests waiting for engine admission.\n\
             # TYPE loopy_queued_requests gauge\n\
             loopy_queued_requests{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_max_batch Configured maximum concurrent slots.\n\
             # TYPE loopy_max_batch gauge\n\
             loopy_max_batch{{model=\"{m}\",backend=\"{b}\"}} {max_batch}\n\
             # HELP loopy_avg_ttft_ms Mean time to first token in milliseconds.\n\
             # TYPE loopy_avg_ttft_ms gauge\n\
             loopy_avg_ttft_ms{{model=\"{m}\",backend=\"{b}\"}} {:.3}\n\
             # HELP loopy_avg_decode_tok_s Mean decode speed in tokens per second.\n\
             # TYPE loopy_avg_decode_tok_s gauge\n\
             loopy_avg_decode_tok_s{{model=\"{m}\",backend=\"{b}\"}} {:.3}\n\
             # HELP loopy_peak_rss_bytes Process peak resident set size in bytes.\n\
             # TYPE loopy_peak_rss_bytes gauge\n\
             loopy_peak_rss_bytes {}\n\
             # HELP loopy_uptime_seconds Server uptime in seconds.\n\
             # TYPE loopy_uptime_seconds gauge\n\
             loopy_uptime_seconds {}\n",
            self.total_requests.load(Ordering::Relaxed),
            self.total_errors.load(Ordering::Relaxed),
            self.total_prompt_tokens.load(Ordering::Relaxed),
            self.total_completion_tokens.load(Ordering::Relaxed),
            self.active_requests.load(Ordering::Relaxed),
            self.queued_requests.load(Ordering::Relaxed),
            self.avg_ttft_ms(),
            self.avg_decode_tok_s(),
            peak_rss_bytes(),
            self.uptime_secs(),
        )
    }
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

fn escape_prom_label(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[derive(Clone)]
pub enum ServeBackend {
    Single {
        runtime: Arc<Mutex<LoadedRuntime>>,
        spec_mode: SpecMode,
        draft_len: usize,
    },
    Batch {
        tx: mpsc::Sender<InferenceJob>,
    },
    #[cfg(not(target_os = "macos"))]
    Qwen4Hybrid {
        tx: mpsc::Sender<InferenceJob>,
    },
    #[cfg(not(target_os = "macos"))]
    Inkling2Hybrid {
        tx: mpsc::Sender<InferenceJob>,
    },
    #[cfg(not(target_os = "macos"))]
    Glimmer {
        tx: mpsc::Sender<InferenceJob>,
    },
}

fn make_decoder(tokenizer: &Tokenizer, preserve_special_tags: bool) -> TokenStreamDecoder<'_> {
    if preserve_special_tags {
        tokenizer.stream_decoder_preserving(PRESERVED_SPECIAL_TAGS)
    } else {
        tokenizer.stream_decoder(true)
    }
}

struct ActiveMetricGuard {
    metrics: Arc<ServerMetrics>,
}

impl ActiveMetricGuard {
    fn acquire_from_queue(metrics: &Arc<ServerMetrics>) -> Self {
        metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
        metrics.active_requests.fetch_add(1, Ordering::AcqRel);
        Self {
            metrics: Arc::clone(metrics),
        }
    }
}

impl Drop for ActiveMetricGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

pub enum DispatchError {
    Full,
    Unavailable(&'static str),
}

pub fn dispatch_job(
    backend: &ServeBackend,
    metrics: &Arc<ServerMetrics>,
    job: InferenceJob,
    max_queue: usize,
) -> Result<(), DispatchError> {
    // Reserve a place atomically so simultaneous requests cannot bypass --max-queue.
    #[allow(deprecated, reason = "The replacement try_update is unstable on Rust 1.88")]
    let reserved = metrics.queued_requests.fetch_update(
        Ordering::AcqRel,
        Ordering::Acquire,
        |n| (n < max_queue).then(|| n + 1),
    );
    if reserved.is_err() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        return Err(DispatchError::Full);
    }
    metrics.total_requests.fetch_add(1, Ordering::Relaxed);

    match backend {
        ServeBackend::Batch { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("batch inference worker unavailable"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Qwen4Hybrid { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("qwen4 inference worker unavailable"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Inkling2Hybrid { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("inkling2 inference worker unavailable"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Glimmer { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("glimmer inference worker unavailable"));
            }
            Ok(())
        }
        ServeBackend::Single {
            runtime,
            spec_mode,
            draft_len,
        } => {
            let runtime = Arc::clone(runtime);
            let spec_mode = *spec_mode;
            let draft_len = *draft_len;
            let metrics = Arc::clone(metrics);
            tokio::spawn(async move {
                let guard_rt = tokio::select! {
                    _ = job.tx.closed() => {
                        metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                    guard = runtime.lock_owned() => guard,
                };
                let _active = ActiveMetricGuard::acquire_from_queue(&metrics);
                let _ = tokio::task::spawn_blocking(move || {
                    let mut rt = guard_rt;
                    run_gemma_single_job(&mut rt, spec_mode, draft_len, &metrics, job);
                })
                .await;
            });
            Ok(())
        }
    }
}

fn run_gemma_single_job(
    rt: &mut LoadedRuntime,
    spec_mode: SpecMode,
    draft_len: usize,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if job.tx.is_closed() {
        return;
    }

    prepare_prefix_cache_safe(&mut rt.engine, &job.prompt_tokens);
    let cfg = rt.generate_config(
        job.max_tokens.max(1),
        job.sampling,
        spec_mode,
        draft_len,
        true,
    );

    let eog_ids = rt.tokenizer.eog_token_ids().to_vec();
    let mut decoder = make_decoder(&rt.tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;

    let res = generate_until(
        &mut rt.engine,
        rt.assistant.as_mut(),
        &job.prompt_tokens,
        cfg,
        |toks| {
            if job.tx.is_closed() {
                return false;
            }
            for &tok in toks {
                if eog_ids.contains(&tok) {
                    continue;
                }
                emitted_tokens += 1;
                let piece = decoder.push(tok);
                if !piece.is_empty() {
                    let (emit, hit) = stop_buf.push(&piece);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    if let Some(matched) = hit {
                        stopped_early = Some(matched);
                        break;
                    }
                }
            }
            stopped_early.is_none() && !job.tx.is_closed()
        },
    );

    match res {
        Ok(out) => {
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    if let Some(matched) = hit {
                        stopped_early = Some(matched);
                    }
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(
                job.prompt_tokens.len(),
                emitted_tokens,
                out.ttft_ms,
                out.decode_tok_s,
            );
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: job.prompt_tokens.len(),
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

// ---------------------------------------------------------------------------
// Gemma 4 continuous batching worker
// ---------------------------------------------------------------------------

struct ActiveGemmaSlot<'a> {
    tx: UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    max_tokens: usize,
    next_tok: u32,
    emitted: usize,
    decoder: TokenStreamDecoder<'a>,
    stop_buf: StopBuffer,
    ttft_ms: f64,
    decode_start: Instant,
    _guard: ActiveMetricGuard,
}

pub fn spawn_gemma_batch_worker(
    mut engine: BatchGemma4Engine,
    tokenizer: Arc<Tokenizer>,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        let max_batch = engine.max_batch();
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let swa_window = engine.weights().config().sliding_window;
        let mut slot_histories: Vec<Vec<u32>> = vec![Vec::new(); max_batch];
        let mut slots: Vec<Option<ActiveGemmaSlot<'_>>> = (0..max_batch).map(|_| None).collect();
        let mut pending: VecDeque<InferenceJob> = VecDeque::new();

        'outer: loop {
            if slots.iter().all(Option::is_none) && pending.is_empty() {
                match rx.recv() {
                    Ok(job) => pending.push_back(job),
                    Err(_) => break 'outer,
                }
            }

            while let Ok(job) = rx.try_recv() {
                pending.push_back(job);
            }

            // Fill empty slots from pending queue.
            for slot_idx in 0..max_batch {
                if slots[slot_idx].is_some() {
                    continue;
                }
                let Some(job) = pending.pop_front() else {
                    break;
                };
                let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                if job.tx.is_closed() {
                    continue;
                }
                if job.prompt_tokens.is_empty() {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job
                        .tx
                        .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                    continue;
                }

                let t_req = Instant::now();
                let lcp = common_prefix_len(&slot_histories[slot_idx], &job.prompt_tokens)
                    .min(job.prompt_tokens.len().saturating_sub(1));
                let cur_len = engine.slot_len(slot_idx);
                let can_reuse =
                    lcp > 0 && lcp <= cur_len && cur_len.saturating_sub(lcp) <= (swa_window / 2).max(16);

                let prefill_res = if can_reuse {
                    engine.prefill_slot_at(
                        slot_idx,
                        &job.prompt_tokens[lcp..],
                        lcp,
                        512,
                        SamplingMode::Greedy,
                    )
                } else {
                    if let Err(err) = engine.reset_slot(slot_idx) {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                        continue;
                    }
                    engine.prefill_slot_at(
                        slot_idx,
                        &job.prompt_tokens,
                        0,
                        512,
                        SamplingMode::Greedy,
                    )
                };

                match prefill_res {
                    Ok(out) => {
                        slot_histories[slot_idx] = job.prompt_tokens.clone();
                        let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                        let first_tok = out.next_token_id;
                        let mut decoder = make_decoder(&tokenizer, job.preserve_special_tags);
                        let mut stop_buf = StopBuffer::new(job.stop_sequences);

                        if job.max_tokens == 0 || eog_ids.contains(&first_tok) {
                            let reason = if eog_ids.contains(&first_tok) {
                                StopReason::Eos
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(job.prompt_tokens.len(), 0, ttft_ms, 0.0);
                            let _ = job.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: job.prompt_tokens.len(),
                                completion_tokens: 0,
                                ttft_ms,
                                decode_tok_s: 0.0,
                                stop_sequence: None,
                            });
                            continue;
                        }

                        slot_histories[slot_idx].push(first_tok);
                        let piece = decoder.push(first_tok);
                        let mut stopped: Option<String> = None;
                        if !piece.is_empty() {
                            let (emit, hit) = stop_buf.push(&piece);
                            if !emit.is_empty() {
                                let _ = job.tx.send(StreamEvent::Delta(emit));
                            }
                            stopped = hit;
                        }

                        if job.max_tokens <= 1 || stopped.is_some() {
                            if stopped.is_none() {
                                let tail = decoder.finish();
                                if !tail.is_empty() {
                                    let (emit, hit) = stop_buf.push(&tail);
                                    if !emit.is_empty() {
                                        let _ = job.tx.send(StreamEvent::Delta(emit));
                                    }
                                    stopped = hit;
                                }
                                if stopped.is_none() {
                                    let rem = stop_buf.finish();
                                    if !rem.is_empty() {
                                        let _ = job.tx.send(StreamEvent::Delta(rem));
                                    }
                                }
                            }
                            let reason = if stopped.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(job.prompt_tokens.len(), 1, ttft_ms, 0.0);
                            let _ = job.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: job.prompt_tokens.len(),
                                completion_tokens: 1,
                                ttft_ms,
                                decode_tok_s: 0.0,
                                stop_sequence: stopped,
                            });
                            continue;
                        }

                        slots[slot_idx] = Some(ActiveGemmaSlot {
                            tx: job.tx,
                            prompt_tokens: job.prompt_tokens.len(),
                            max_tokens: job.max_tokens,
                            next_tok: first_tok,
                            emitted: 1,
                            decoder,
                            stop_buf,
                            ttft_ms,
                            decode_start: Instant::now(),
                            _guard: guard,
                        });
                    }
                    Err(err) => {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    }
                }
            }

            let mut active_pairs = Vec::with_capacity(max_batch);
            for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                if let Some(s) = slot_opt {
                    if s.tx.is_closed() {
                        *slot_opt = None;
                        continue;
                    }
                    active_pairs.push((slot_idx, s.next_tok));
                }
            }

            if active_pairs.is_empty() {
                continue;
            }

            match engine.step_batch(&active_pairs) {
                Ok(step) => {
                    for (slot_idx, tok) in step.slot_tokens {
                        let Some(mut s) = slots[slot_idx].take() else {
                            continue;
                        };
                        if eog_ids.contains(&tok) {
                            let mut tail = s.decoder.finish();
                            let (emit, mut hit) = s.stop_buf.push(&std::mem::take(&mut tail));
                            if !emit.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(emit));
                            }
                            if hit.is_none() {
                                let rem = s.stop_buf.finish();
                                if !rem.is_empty() {
                                    let _ = s.tx.send(StreamEvent::Delta(rem));
                                }
                            }
                            let decode_secs = s.decode_start.elapsed().as_secs_f64();
                            let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                                ((s.emitted - 1) as f64) / decode_secs
                            } else {
                                0.0
                            };
                            let reason = if hit.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Eos
                            };
                            metrics.record_completion(
                                s.prompt_tokens,
                                s.emitted,
                                s.ttft_ms,
                                decode_tok_s,
                            );
                            let _ = s.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: s.prompt_tokens,
                                completion_tokens: s.emitted,
                                ttft_ms: s.ttft_ms,
                                decode_tok_s,
                                stop_sequence: hit.take(),
                            });
                            continue;
                        }

                        s.emitted += 1;
                        s.next_tok = tok;
                        slot_histories[slot_idx].push(tok);

                        let piece = s.decoder.push(tok);
                        let mut stopped: Option<String> = None;
                        if !piece.is_empty() {
                            let (emit, hit) = s.stop_buf.push(&piece);
                            if !emit.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(emit));
                            }
                            stopped = hit;
                        }

                        if s.emitted >= s.max_tokens || stopped.is_some() || s.tx.is_closed() {
                            if stopped.is_none() && !s.tx.is_closed() {
                                let tail = s.decoder.finish();
                                if !tail.is_empty() {
                                    let (emit, hit) = s.stop_buf.push(&tail);
                                    if !emit.is_empty() {
                                        let _ = s.tx.send(StreamEvent::Delta(emit));
                                    }
                                    stopped = hit;
                                }
                                if stopped.is_none() {
                                    let rem = s.stop_buf.finish();
                                    if !rem.is_empty() {
                                        let _ = s.tx.send(StreamEvent::Delta(rem));
                                    }
                                }
                            }
                            let decode_secs = s.decode_start.elapsed().as_secs_f64();
                            let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                                ((s.emitted - 1) as f64) / decode_secs
                            } else {
                                0.0
                            };
                            let reason = if stopped.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(
                                s.prompt_tokens,
                                s.emitted,
                                s.ttft_ms,
                                decode_tok_s,
                            );
                            let _ = s.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: s.prompt_tokens,
                                completion_tokens: s.emitted,
                                ttft_ms: s.ttft_ms,
                                decode_tok_s,
                                stop_sequence: stopped,
                            });
                        } else {
                            slots[slot_idx] = Some(s);
                        }
                    }
                }
                Err(err) => {
                    for slot_opt in &mut slots {
                        if let Some(s) = slot_opt.take() {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = s.tx.send(StreamEvent::Error(err.to_string()));
                        }
                    }
                }
            }
        }
    });
    tx
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

// ---------------------------------------------------------------------------
// Qwen4 hybrid scheduler: MTP single-stream (con=1) + Continuous Batch (con>=2)
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
struct ActiveQwen4Slot<'a> {
    tx: UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    max_tokens: usize,
    sampling: SamplingParams,
    sampler: Sampler,
    generated_tokens: Vec<u32>,
    next_tok: u32,
    emitted: usize,
    decoder: TokenStreamDecoder<'a>,
    stop_buf: StopBuffer,
    ttft_ms: f64,
    decode_start: Instant,
    _guard: ActiveMetricGuard,
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn spawn_qwen4_hybrid_worker(
    mut single_engine: CudaQwen4Engine,
    mut batch_engine: Option<BatchQwen4Engine>,
    tokenizer: Arc<Tokenizer>,
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: RuntimeOpts,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        let mut pending: VecDeque<InferenceJob> = VecDeque::new();
        let eog_ids = tokenizer.eog_token_ids().to_vec();

        loop {
            if pending.is_empty() {
                match rx.recv() {
                    Ok(first) => pending.push_back(first),
                    Err(_) => break,
                }
                // Brief coalesce window when continuous batching is available so simultaneous
                // arrivals coalesce into one batched step rather than serializing on MTP.
                if batch_engine.is_some() {
                    if let Ok(second) = rx.recv_timeout(Duration::from_millis(2)) {
                        pending.push_back(second);
                    }
                    while let Ok(more) = rx.try_recv() {
                        pending.push_back(more);
                    }
                }
            }

            let use_batch = batch_engine.is_some() && pending.len() >= 2;
            if use_batch {
                if let Some(ref mut b_eng) = batch_engine {
                    run_qwen4_batch_drain(b_eng, &mut pending, &rx, &tokenizer, &eog_ids, &metrics);
                }
            } else if let Some(job) = pending.pop_front() {
                let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                run_qwen4_single_job(
                    &mut single_engine,
                    &tokenizer,
                    &eog_ids,
                    spec_mode,
                    draft_len,
                    &runtime_opts,
                    &metrics,
                    job,
                );
                drop(guard);
                while let Ok(more) = rx.try_recv() {
                    pending.push_back(more);
                }
            }
        }
    });
    tx
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_qwen4_single_job(
    engine: &mut CudaQwen4Engine,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: &RuntimeOpts,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if job.tx.is_closed() {
        return;
    }
    if job.prompt_tokens.is_empty() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job
            .tx
            .send(StreamEvent::Error("prompt cannot be empty".to_string()));
        return;
    }

    let (eff_spec, eff_draft) = if job.sampling.is_greedy() {
        (spec_mode, draft_len)
    } else {
        // Non-greedy / penalized sampling falls back to standard decode with full logits + history.
        (SpecMode::Off, 0)
    };

    let cfg = GenerateConfig {
        max_tokens: job.max_tokens.max(1),
        sampling: job.sampling,
        spec_mode: eff_spec,
        auto_mtp_draft_len: eff_draft,
        draft_conf: runtime_opts.draft_conf,
        draft_shortlist: runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
        chunk_size: engine.config().default_chunk_size,
        stop_token_ids: eog_ids.to_vec(),
        eos_token_id: Some(tokenizer.eos_token_id()),
        prefix_cache: false,
    };

    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;

    let res = engine.generate_with_callback(&job.prompt_tokens, &cfg, |toks| {
        if job.tx.is_closed() || stopped_early.is_some() {
            return false;
        }
        for &tok in toks {
            if eog_ids.contains(&tok) {
                continue;
            }
            emitted_tokens += 1;
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let (emit, hit) = stop_buf.push(&piece);
                if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                    return false;
                }
                if let Some(matched) = hit {
                    stopped_early = Some(matched);
                    return false;
                }
            }
        }
        !job.tx.is_closed()
    });

    match res {
        Ok(out) => {
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    stopped_early = hit;
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(
                job.prompt_tokens.len(),
                emitted_tokens,
                out.ttft_ms,
                out.decode_tok_s,
            );
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: job.prompt_tokens.len(),
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn run_qwen4_batch_drain(
    engine: &mut BatchQwen4Engine,
    pending: &mut VecDeque<InferenceJob>,
    rx: &mpsc::Receiver<InferenceJob>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    metrics: &Arc<ServerMetrics>,
) {
    let max_batch = engine.max_batch();
    let mut slots: Vec<Option<ActiveQwen4Slot<'_>>> = (0..max_batch).map(|_| None).collect();

    loop {
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // Admit pending jobs into free slots.
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if slot_opt.is_some() {
                continue;
            }
            let Some(job) = pending.pop_front() else {
                break;
            };
            let guard = ActiveMetricGuard::acquire_from_queue(metrics);
            if job.tx.is_closed() {
                continue;
            }
            if job.prompt_tokens.is_empty() {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job
                    .tx
                    .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                continue;
            }

            let t_req = Instant::now();
            let s_mode = if job.sampling.is_greedy() {
                SamplingMode::Greedy
            } else {
                SamplingMode::Logits
            };

            match engine.prefill_slot(slot_idx, &job.prompt_tokens, 1024, s_mode) {
                Ok(out) => {
                    let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    let mut sampler = Sampler::new(job.sampling);
                    let first_tok = if job.sampling.is_greedy() {
                        out.next_token_id
                    } else if let Some(ref logits) = out.logits {
                        sampler.sample_with_history(logits, &[])
                    } else {
                        out.next_token_id
                    };

                    if job.max_tokens == 0 || eog_ids.contains(&first_tok) {
                        let reason = if eog_ids.contains(&first_tok) {
                            StopReason::Eos
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(job.prompt_tokens.len(), 0, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: job.prompt_tokens.len(),
                            completion_tokens: 0,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: None,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
                    let mut stop_buf = StopBuffer::new(job.stop_sequences);
                    let piece = decoder.push(first_tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = job.tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if job.max_tokens <= 1 || stopped.is_some() {
                        if stopped.is_none() {
                            let tail = decoder.finish();
                            if !tail.is_empty() {
                                let (emit, hit) = stop_buf.push(&tail);
                                if !emit.is_empty() {
                                    let _ = job.tx.send(StreamEvent::Delta(emit));
                                }
                                stopped = hit;
                            }
                            if stopped.is_none() {
                                let rem = stop_buf.finish();
                                if !rem.is_empty() {
                                    let _ = job.tx.send(StreamEvent::Delta(rem));
                                }
                            }
                        }
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(job.prompt_tokens.len(), 1, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: job.prompt_tokens.len(),
                            completion_tokens: 1,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    *slot_opt = Some(ActiveQwen4Slot {
                        tx: job.tx,
                        prompt_tokens: job.prompt_tokens.len(),
                        max_tokens: job.max_tokens,
                        sampling: job.sampling,
                        sampler,
                        generated_tokens: vec![first_tok],
                        next_tok: first_tok,
                        emitted: 1,
                        decoder,
                        stop_buf,
                        ttft_ms,
                        decode_start: Instant::now(),
                        _guard: guard,
                    });
                }
                Err(err) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    let _ = engine.reset_slot(slot_idx);
                }
            }
        }

        let mut active_pairs = Vec::with_capacity(max_batch);
        let mut all_greedy = true;
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if let Some(s) = slot_opt {
                if s.tx.is_closed() {
                    *slot_opt = None;
                    let _ = engine.reset_slot(slot_idx);
                    continue;
                }
                if !s.sampling.is_greedy() {
                    all_greedy = false;
                }
                active_pairs.push((slot_idx, s.next_tok));
            }
        }

        if active_pairs.is_empty() {
            if pending.is_empty() {
                break;
            }
            continue;
        }

        let step_tokens: Result<Vec<(usize, u32)>, String> = if all_greedy {
            engine
                .step_batch(&active_pairs)
                .map(|o| o.slot_tokens)
                .map_err(|e| e.to_string())
        } else {
            engine
                .step_batch_logits(&active_pairs)
                .map(|(logits_list, _, _)| {
                    logits_list
                        .into_iter()
                        .map(|(slot_idx, logits)| {
                            let s = slots[slot_idx].as_mut().unwrap();
                            let tok = if s.sampling.is_greedy() {
                                greedy_argmax(&logits)
                            } else {
                                s.sampler.sample_with_history(&logits, &s.generated_tokens)
                            };
                            (slot_idx, tok)
                        })
                        .collect()
                })
                .map_err(|e| e.to_string())
        };

        match step_tokens {
            Ok(pairs) => {
                for (slot_idx, tok) in pairs {
                    let Some(mut s) = slots[slot_idx].take() else {
                        continue;
                    };

                    if eog_ids.contains(&tok) {
                        let tail = s.decoder.finish();
                        let mut stopped: Option<String> = None;
                        if !tail.is_empty() {
                            let (emit, hit) = s.stop_buf.push(&tail);
                            if !emit.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(emit));
                            }
                            stopped = hit;
                        }
                        if stopped.is_none() {
                            let rem = s.stop_buf.finish();
                            if !rem.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(rem));
                            }
                        }
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Eos
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    s.emitted += 1;
                    s.generated_tokens.push(tok);
                    s.next_tok = tok;
                    let piece = s.decoder.push(tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = s.stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = s.tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if s.emitted >= s.max_tokens || stopped.is_some() || s.tx.is_closed() {
                        if stopped.is_none() && !s.tx.is_closed() {
                            let tail = s.decoder.finish();
                            if !tail.is_empty() {
                                let (emit, hit) = s.stop_buf.push(&tail);
                                if !emit.is_empty() {
                                    let _ = s.tx.send(StreamEvent::Delta(emit));
                                }
                                stopped = hit;
                            }
                            if stopped.is_none() {
                                let rem = s.stop_buf.finish();
                                if !rem.is_empty() {
                                    let _ = s.tx.send(StreamEvent::Delta(rem));
                                }
                            }
                        }
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                    } else {
                        slots[slot_idx] = Some(s);
                    }
                }
            }
            Err(err) => {
                for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                    if let Some(s) = slot_opt.take() {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = s.tx.send(StreamEvent::Error(err.clone()));
                        let _ = engine.reset_slot(slot_idx);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Inkling 2 hybrid scheduler: DSpark/plain single-stream + Continuous Batch
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
fn finish_stream_text(
    tx: &UnboundedSender<StreamEvent>,
    decoder: &mut TokenStreamDecoder<'_>,
    stop_buf: &mut StopBuffer,
    mut stopped: Option<String>,
) -> Option<String> {
    if stopped.is_none() && !tx.is_closed() {
        let tail = decoder.finish();
        if !tail.is_empty() {
            let (emit, hit) = stop_buf.push(&tail);
            if !emit.is_empty() {
                let _ = tx.send(StreamEvent::Delta(emit));
            }
            stopped = hit;
        }
        if stopped.is_none() {
            let rem = stop_buf.finish();
            if !rem.is_empty() {
                let _ = tx.send(StreamEvent::Delta(rem));
            }
        }
    }
    stopped
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn spawn_inkling2_hybrid_worker(
    mut single_engine: CudaInkling2Engine,
    mut dspark: Option<CudaDSparkDrafter>,
    mut batch_engine: Option<BatchInkling2Engine>,
    tokenizer: Arc<Tokenizer>,
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: RuntimeOpts,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        let mut pending: VecDeque<InferenceJob> = VecDeque::new();
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let mut last_dspark: Option<DSparkRunStats> = None;

        loop {
            if pending.is_empty() {
                match rx.recv() {
                    Ok(first) => pending.push_back(first),
                    Err(_) => break,
                }
                if batch_engine.is_some() {
                    if let Ok(second) = rx.recv_timeout(Duration::from_millis(2)) {
                        pending.push_back(second);
                    }
                    while let Ok(more) = rx.try_recv() {
                        pending.push_back(more);
                    }
                }
            }

            let use_batch = batch_engine.is_some()
                && pending.len() >= 2
                && pending.iter().take(2).all(|j| j.sampling.is_greedy());
            if use_batch {
                if let Some(ref mut b_eng) = batch_engine {
                    run_inkling2_batch_drain(b_eng, &mut pending, &rx, &tokenizer, &eog_ids, &metrics);
                }
            } else if let Some(job) = pending.pop_front() {
                let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                run_inkling2_single_job(
                    &mut single_engine,
                    &mut dspark,
                    &mut last_dspark,
                    &tokenizer,
                    &eog_ids,
                    spec_mode,
                    draft_len,
                    &runtime_opts,
                    &metrics,
                    job,
                );
                drop(guard);
                while let Ok(more) = rx.try_recv() {
                    pending.push_back(more);
                }
            }
        }
    });
    tx
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_inkling2_single_job(
    engine: &mut CudaInkling2Engine,
    dspark: &mut Option<CudaDSparkDrafter>,
    last_dspark: &mut Option<DSparkRunStats>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: &RuntimeOpts,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if job.tx.is_closed() {
        return;
    }
    if job.prompt_tokens.is_empty() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job
            .tx
            .send(StreamEvent::Error("prompt cannot be empty".to_string()));
        return;
    }
    let max_context = engine.max_context();
    let prompt_len = job.prompt_tokens.len();
    if prompt_len >= max_context {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job.tx.send(StreamEvent::Error(format!(
            "prompt is {prompt_len} tokens but engine context is {max_context}; raise LOOPY_INKLING2_CTX"
        )));
        return;
    }
    let eff_max_tokens = job.max_tokens.max(1).min(max_context - prompt_len);

    let (eff_spec, eff_draft) = if job.sampling.is_greedy() {
        (spec_mode, draft_len)
    } else {
        (SpecMode::Off, 0)
    };

    let cfg = GenerateConfig {
        max_tokens: eff_max_tokens,
        sampling: job.sampling,
        spec_mode: eff_spec,
        auto_mtp_draft_len: eff_draft,
        draft_conf: runtime_opts.draft_conf,
        draft_shortlist: runtime_opts
            .draft_shortlist_or(crate::common::DEFAULT_INKLING2_DSPARK_SHORTLIST),
        chunk_size: engine.config().default_chunk_size,
        stop_token_ids: eog_ids.to_vec(),
        eos_token_id: Some(tokenizer.eos_token_id()),
        prefix_cache: false,
    };

    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;

    let res = inkling2_generate(engine, dspark, last_dspark, &job.prompt_tokens, &cfg, |toks| {
        if job.tx.is_closed() || stopped_early.is_some() {
            return false;
        }
        for &tok in toks {
            if eog_ids.contains(&tok) {
                continue;
            }
            emitted_tokens += 1;
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let (emit, hit) = stop_buf.push(&piece);
                if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                    return false;
                }
                if let Some(matched) = hit {
                    stopped_early = Some(matched);
                    return false;
                }
            }
        }
        !job.tx.is_closed()
    });

    match res {
        Ok(out) => {
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    stopped_early = hit;
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(prompt_len, emitted_tokens, out.ttft_ms, out.decode_tok_s);
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: prompt_len,
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn run_inkling2_batch_drain(
    engine: &mut BatchInkling2Engine,
    pending: &mut VecDeque<InferenceJob>,
    rx: &mpsc::Receiver<InferenceJob>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    metrics: &Arc<ServerMetrics>,
) {
    let max_batch = engine.max_batch();
    let max_context = engine.max_context();
    let mut slots: Vec<Option<ActiveQwen4Slot<'_>>> = (0..max_batch).map(|_| None).collect();

    loop {
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // BatchInkling2Engine only emits argmax tokens in step_batch, so leave non-greedy jobs
        // for single_engine once currently active greedy slots finish.
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if slot_opt.is_some() {
                continue;
            }
            if pending.front().is_some_and(|j| !j.sampling.is_greedy()) {
                break;
            }
            let Some(job) = pending.pop_front() else {
                break;
            };
            let guard = ActiveMetricGuard::acquire_from_queue(metrics);
            if job.tx.is_closed() {
                continue;
            }
            if job.prompt_tokens.is_empty() {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job
                    .tx
                    .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                continue;
            }
            let prompt_len = job.prompt_tokens.len();
            if prompt_len >= max_context {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error(format!(
                    "prompt is {prompt_len} tokens but engine context is {max_context}; raise LOOPY_INKLING2_CTX"
                )));
                continue;
            }
            let eff_max_tokens = job.max_tokens.max(1).min(max_context - prompt_len);

            let t_req = Instant::now();
            match engine.prefill_slot(slot_idx, &job.prompt_tokens, 1024, SamplingMode::Greedy) {
                Ok(out) => {
                    let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    let first_tok = out.next_token_id;
                    if eog_ids.contains(&first_tok) {
                        metrics.record_completion(prompt_len, 0, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: StopReason::Eos,
                            prompt_tokens: prompt_len,
                            completion_tokens: 0,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: None,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
                    let mut stop_buf = StopBuffer::new(job.stop_sequences);
                    let piece = decoder.push(first_tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = job.tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if eff_max_tokens <= 1 || stopped.is_some() {
                        let stopped =
                            finish_stream_text(&job.tx, &mut decoder, &mut stop_buf, stopped);
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(prompt_len, 1, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: prompt_len,
                            completion_tokens: 1,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    *slot_opt = Some(ActiveQwen4Slot {
                        tx: job.tx,
                        prompt_tokens: prompt_len,
                        max_tokens: eff_max_tokens,
                        sampling: job.sampling,
                        sampler: Sampler::new(job.sampling),
                        generated_tokens: vec![first_tok],
                        next_tok: first_tok,
                        emitted: 1,
                        decoder,
                        stop_buf,
                        ttft_ms,
                        decode_start: Instant::now(),
                        _guard: guard,
                    });
                }
                Err(err) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    let _ = engine.reset_slot(slot_idx);
                }
            }
        }

        let mut active_pairs = Vec::with_capacity(max_batch);
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if let Some(s) = slot_opt {
                if s.tx.is_closed() {
                    *slot_opt = None;
                    let _ = engine.reset_slot(slot_idx);
                    continue;
                }
                active_pairs.push((slot_idx, s.next_tok));
            }
        }

        if active_pairs.is_empty() {
            break;
        }

        match engine.step_batch(&active_pairs) {
            Ok(step_out) => {
                for (slot_idx, tok) in step_out.slot_tokens {
                    let Some(mut s) = slots[slot_idx].take() else {
                        continue;
                    };

                    if eog_ids.contains(&tok) {
                        let stopped =
                            finish_stream_text(&s.tx, &mut s.decoder, &mut s.stop_buf, None);
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Eos
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    s.emitted += 1;
                    s.generated_tokens.push(tok);
                    s.next_tok = tok;
                    let piece = s.decoder.push(tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = s.stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = s.tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if s.emitted >= s.max_tokens || stopped.is_some() || s.tx.is_closed() {
                        let stopped =
                            finish_stream_text(&s.tx, &mut s.decoder, &mut s.stop_buf, stopped);
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                    } else {
                        slots[slot_idx] = Some(s);
                    }
                }
            }
            Err(err) => {
                let err_msg = err.to_string();
                for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                    if let Some(s) = slot_opt.take() {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = s.tx.send(StreamEvent::Error(err_msg.clone()));
                        let _ = engine.reset_slot(slot_idx);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Muse Glimmer 1.5 Hybrid CUDA worker:
//   * Concurrency == 1: DFlash-2 64-node Draft Tree + Copy Lookup + Prefix KV Reuse
//   * Concurrency >= 2: Multi-Slot Paged FP8 Continuous Batching + Chunked Prefill
//   * Seamless zero-re-prefill handoff of Slot 0 when concurrent requests arrive mid-stream!
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
enum GlimmerSlotState<'a> {
    Prefilling {
        tx: UnboundedSender<StreamEvent>,
        prompt_tokens: Vec<u32>,
        images: Vec<GlimmerImageSpan>,
        cursor: usize,
        max_tokens: usize,
        sampling: SamplingParams,
        sampler: Sampler,
        preserve_special_tags: bool,
        stop_sequences: Vec<String>,
        start_time: Instant,
        _guard: ActiveMetricGuard,
    },
    Decoding {
        tx: UnboundedSender<StreamEvent>,
        prompt_tokens_len: usize,
        max_tokens: usize,
        sampling: SamplingParams,
        sampler: Sampler,
        history: Vec<u32>,
        next_tok: u32,
        emitted: usize,
        decoder: TokenStreamDecoder<'a>,
        stop_buf: StopBuffer,
        ttft_ms: f64,
        decode_start: Instant,
        _guard: ActiveMetricGuard,
    },
}

#[cfg(not(target_os = "macos"))]
fn encode_glimmer_images(
    engine: &mut CudaGlimmerEngine,
    raw_images: &[GlimmerRawImage],
) -> Result<Vec<GlimmerImageSpan>, String> {
    if raw_images.is_empty() {
        return Ok(Vec::new());
    }
    let payloads: Vec<&[u8]> = raw_images.iter().map(|img| img.bytes.as_slice()).collect();
    let encoded = engine
        .encode_images_batch(&payloads)
        .map_err(|e| format!("vision encoding failed: {e}"))?;
    if encoded.len() != raw_images.len() {
        return Err(format!(
            "vision batch count mismatch: expected {}, got {}",
            raw_images.len(),
            encoded.len()
        ));
    }
    let mut out = Vec::with_capacity(raw_images.len());
    for (img, (n_merged, embeds)) in raw_images.iter().zip(encoded) {
        if n_merged != img.n_merged {
            return Err(format!(
                "vision token count mismatch: header predicted {}, ViT produced {n_merged}",
                img.n_merged
            ));
        }
        out.push(GlimmerImageSpan {
            token_offset: img.token_offset,
            n_tokens: n_merged,
            embeds: Arc::new(embeds),
        });
    }
    Ok(out)
}

#[cfg(not(target_os = "macos"))]
fn flush_glimmer_stream(
    tx: &UnboundedSender<StreamEvent>,
    decoder: &mut TokenStreamDecoder<'_>,
    stop_buf: &mut StopBuffer,
    mut stopped: Option<String>,
) -> Option<String> {
    if stopped.is_none() && !tx.is_closed() {
        let tail = decoder.finish();
        if !tail.is_empty() {
            let (emit, hit) = stop_buf.push(&tail);
            if !emit.is_empty() {
                let _ = tx.send(StreamEvent::Delta(emit));
            }
            stopped = hit;
        }
        if stopped.is_none() {
            let rem = stop_buf.finish();
            if !rem.is_empty() {
                let _ = tx.send(StreamEvent::Delta(rem));
            }
        }
    }
    stopped
}

#[cfg(not(target_os = "macos"))]
pub fn spawn_glimmer_worker(
    mut engine: CudaGlimmerEngine,
    stop_ids: Vec<u32>,
    tokenizer: Arc<Tokenizer>,
    draft_len: usize,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::Builder::new()
        .name("loopy-glimmer-hybrid".to_string())
        .spawn(move || {
            let mut pending: VecDeque<InferenceJob> = VecDeque::new();
            let max_slots = engine.max_slots() as usize;
            loop {
                while let Ok(j) = rx.try_recv() {
                    pending.push_back(j);
                }
                if pending.is_empty() {
                    match rx.recv() {
                        Ok(first) => {
                            pending.push_back(first);
                            while let Ok(more) = rx.try_recv() {
                                pending.push_back(more);
                            }
                        }
                        Err(_) => break,
                    }
                }

                if max_slots <= 1 || pending.len() == 1 {
                    let job = pending.pop_front().expect("checked non-empty");
                    let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                    let handoff = run_glimmer_single_or_handoff(
                        &mut engine,
                        &stop_ids,
                        &tokenizer,
                        draft_len,
                        max_slots,
                        &metrics,
                        &rx,
                        &mut pending,
                        job,
                        guard,
                    );
                    if let Some(slot0_state) = handoff {
                        run_glimmer_batch_drain(
                            &mut engine,
                            Some(slot0_state),
                            &mut pending,
                            &rx,
                            &stop_ids,
                            &tokenizer,
                            draft_len,
                            &metrics,
                        );
                    }
                } else {
                    run_glimmer_batch_drain(
                        &mut engine,
                        None,
                        &mut pending,
                        &rx,
                        &stop_ids,
                        &tokenizer,
                        draft_len,
                        &metrics,
                    );
                }
            }
        })
        .expect("failed to spawn Muse Glimmer hybrid worker thread");
    tx
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_glimmer_single_or_handoff<'a>(
    engine: &mut CudaGlimmerEngine,
    stop_ids: &[u32],
    tokenizer: &'a Tokenizer,
    draft_len: usize,
    max_slots: usize,
    metrics: &Arc<ServerMetrics>,
    rx: &mpsc::Receiver<InferenceJob>,
    pending: &mut VecDeque<InferenceJob>,
    job: InferenceJob,
    guard: ActiveMetricGuard,
) -> Option<GlimmerSlotState<'a>> {
    if job.tx.is_closed() {
        return None;
    }
    let prompt_len = job.prompt_tokens.len();
    let max_ctx = engine.options().ctx_len;
    if prompt_len + 17 > max_ctx {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job.tx.send(StreamEvent::Error(format!(
            "prompt ({prompt_len} tokens) exceeds available Glimmer context ({max_ctx}); raise --ctx-size"
        )));
        return None;
    }
    let eff_max_tokens = job
        .max_tokens
        .max(1)
        .min(max_ctx.saturating_sub(prompt_len + 16));

    let t_req = Instant::now();
    let images = match encode_glimmer_images(engine, &job.glimmer_images) {
        Ok(v) => v,
        Err(msg) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(msg));
            return None;
        }
    };

    let mut decoder = tokenizer.stream_decoder(!job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences);
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;
    let mut history = Vec::with_capacity(prompt_len + eff_max_tokens.min(1024));
    history.extend_from_slice(&job.prompt_tokens);
    let mut ttft_ms = 0.0f64;
    let mut decode_start: Option<Instant> = None;
    let mut handoff_tok: Option<u32> = None;

    let res = engine.generate_stream_with_images(
        &job.prompt_tokens,
        &images,
        eff_max_tokens,
        stop_ids,
        job.sampling,
        draft_len,
        true,
        |tok| {
            if job.tx.is_closed() || stopped_early.is_some() {
                return false;
            }
            if decode_start.is_none() {
                ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                decode_start = Some(Instant::now());
            }
            emitted_tokens += 1;
            history.push(tok);
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let (emit, hit) = stop_buf.push(&piece);
                if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                    return false;
                }
                if let Some(matched) = hit {
                    stopped_early = Some(matched);
                    return false;
                }
            }
            if job.tx.is_closed() {
                return false;
            }
            if max_slots > 1 && emitted_tokens < eff_max_tokens {
                while let Ok(next_job) = rx.try_recv() {
                    pending.push_back(next_job);
                }
                if !pending.is_empty() {
                    handoff_tok = Some(tok);
                    return false;
                }
            }
            true
        },
    );

    match res {
        Ok((_, stats, engine_reason)) => {
            if let Some(last_tok) = handoff_tok {
                engine.detach_single_stream_slot0();
                return Some(GlimmerSlotState::Decoding {
                    tx: job.tx,
                    prompt_tokens_len: prompt_len,
                    max_tokens: eff_max_tokens,
                    sampling: job.sampling,
                    sampler: Sampler::new(job.sampling),
                    history,
                    next_tok: last_tok,
                    emitted: emitted_tokens,
                    decoder,
                    stop_buf,
                    ttft_ms,
                    decode_start: decode_start.unwrap_or_else(Instant::now),
                    _guard: guard,
                });
            }
            let stopped = flush_glimmer_stream(&job.tx, &mut decoder, &mut stop_buf, stopped_early);
            let finish_reason = if stopped.is_some() {
                StopReason::Stop
            } else {
                engine_reason
            };
            let final_ttft = if ttft_ms > 0.0 {
                ttft_ms
            } else {
                stats.prefill_secs * 1000.0
            };
            let decode_tok_s = stats.decode_tok_per_sec();
            metrics.record_completion(prompt_len, emitted_tokens, final_ttft, decode_tok_s);
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: prompt_len,
                completion_tokens: emitted_tokens,
                ttft_ms: final_ttft,
                decode_tok_s,
                stop_sequence: stopped,
            });
            None
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_glimmer_batch_drain<'a>(
    engine: &mut CudaGlimmerEngine,
    initial_slot0: Option<GlimmerSlotState<'a>>,
    pending: &mut VecDeque<InferenceJob>,
    rx: &mpsc::Receiver<InferenceJob>,
    stop_ids: &[u32],
    tokenizer: &'a Tokenizer,
    draft_len: usize,
    metrics: &Arc<ServerMetrics>,
) {
    let max_slots = engine.max_slots() as usize;
    let max_ctx = engine.options().ctx_len;
    let total_pages = engine.total_pages().unwrap_or(0) as usize;
    let mut slots: Vec<Option<GlimmerSlotState<'a>>> = (0..max_slots).map(|_| None).collect();
    if let Some(s0) = initial_slot0 {
        slots[0] = Some(s0);
    }

    let mut logits_scratch: Vec<f32> = Vec::new();
    let mut batch_slots: Vec<u32> = Vec::with_capacity(max_slots);
    let mut batch_in_toks: Vec<u32> = Vec::with_capacity(max_slots);
    let mut batch_rooms: Vec<usize> = Vec::with_capacity(max_slots);
    let mut batch_sample_params: Vec<loopy_cuda::glimmer::GlmSampleParam> = Vec::with_capacity(max_slots);
    let mut batch_out_toks: Vec<u32> = Vec::with_capacity(max_slots);
    let mut batch_spec_out: Vec<Vec<u32>> = Vec::with_capacity(16);
    let default_spec_c = (engine.dfl_max_slots() as usize).min(16);
    let batch_spec_max_c: usize = std::env::var("LOOPY_GLIMMER_BATCH_SPEC_MAX")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default_spec_c);

    loop {
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // Drop disconnected active slots immediately to reclaim KV pages.
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            let closed = match slot_opt {
                Some(GlimmerSlotState::Prefilling { tx, .. }) => tx.is_closed(),
                Some(GlimmerSlotState::Decoding { tx, .. }) => tx.is_closed(),
                None => false,
            };
            if closed {
                *slot_opt = None;
                let _ = engine.reset_slot(slot_idx as u32);
            }
        }

        // Admit queued requests into free slots while shared KV page pool has headroom.
        for slot_idx in 0..max_slots {
            if slots[slot_idx].is_some() {
                continue;
            }
            let Some(front) = pending.front() else {
                break;
            };
            if front.tx.is_closed() {
                let _ = pending.pop_front();
                let _g = ActiveMetricGuard::acquire_from_queue(metrics);
                continue;
            }
            let prompt_len = front.prompt_tokens.len();
            if prompt_len == 0 || prompt_len >= max_ctx {
                let bad = pending.pop_front().expect("checked front");
                let _g = ActiveMetricGuard::acquire_from_queue(metrics);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = bad.tx.send(StreamEvent::Error(format!(
                    "prompt ({prompt_len} tokens) does not fit Glimmer context ({max_ctx})"
                )));
                continue;
            }

            if total_pages > 0 {
                let needed_pages = prompt_len.div_ceil(256) + 2;
                if needed_pages > total_pages {
                    let bad = pending.pop_front().expect("checked front");
                    let _g = ActiveMetricGuard::acquire_from_queue(metrics);
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = bad.tx.send(StreamEvent::Error(format!(
                        "prompt requires {needed_pages} KV pages, exceeding GPU KV pool ({total_pages} pages)"
                    )));
                    continue;
                }
                let reserved_prefill_pages: usize = slots
                    .iter()
                    .flatten()
                    .map(|s| match s {
                        GlimmerSlotState::Prefilling {
                            prompt_tokens,
                            cursor,
                            ..
                        } => prompt_tokens.len().saturating_sub(*cursor).div_ceil(256) + 1,
                        GlimmerSlotState::Decoding { .. } => 1,
                    })
                    .sum();
                let free_pages = engine.free_pages().unwrap_or(0) as usize;
                let any_active = slots.iter().any(Option::is_some);
                if any_active && free_pages < reserved_prefill_pages + needed_pages {
                    // Wait for an active slot to finish and free its KV pages.
                    break;
                }
            }

            let job = pending.pop_front().expect("checked front");
            let guard = ActiveMetricGuard::acquire_from_queue(metrics);
            let start_time = Instant::now();
            if let Err(err) = engine.reset_slot(slot_idx as u32) {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                continue;
            }
            let images = match encode_glimmer_images(engine, &job.glimmer_images) {
                Ok(v) => v,
                Err(msg) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job.tx.send(StreamEvent::Error(msg));
                    continue;
                }
            };
            let eff_max_tokens = job
                .max_tokens
                .max(1)
                .min(max_ctx.saturating_sub(prompt_len + 1));
            let matched_prefix = engine
                .match_slot_radix_prefix(slot_idx as u32, &job.prompt_tokens, &images)
                .unwrap_or(0);
            slots[slot_idx] = Some(GlimmerSlotState::Prefilling {
                tx: job.tx,
                prompt_tokens: job.prompt_tokens,
                images,
                cursor: matched_prefix,
                max_tokens: eff_max_tokens,
                sampling: job.sampling,
                sampler: Sampler::new(job.sampling),
                preserve_special_tags: job.preserve_special_tags,
                stop_sequences: job.stop_sequences,
                start_time,
                _guard: guard,
            });
        }

        // Interleaved chunked prefill: bound prefill chunks per decode tick when slots are already
        // decoding so large arrival bursts do not stall active streams, while still admitting rapidly.
        let currently_decoding = slots
            .iter()
            .filter(|s| matches!(s, Some(GlimmerSlotState::Decoding { .. })))
            .count();
        let prefill_budget = if currently_decoding == 0 { 16usize } else { 4usize };
        let mut prefill_ran = 0usize;
        let mut any_prefilling = false;
        for slot_idx in 0..max_slots {
            let is_prefill = matches!(slots[slot_idx], Some(GlimmerSlotState::Prefilling { .. }));
            if !is_prefill {
                continue;
            }
            if prefill_ran >= prefill_budget {
                any_prefilling = true;
                continue;
            }
            prefill_ran += 1;
            let Some(GlimmerSlotState::Prefilling {
                tx,
                prompt_tokens,
                images,
                cursor,
                max_tokens,
                sampling,
                mut sampler,
                preserve_special_tags,
                stop_sequences,
                start_time,
                _guard,
            }) = slots[slot_idx].take()
            else {
                unreachable!()
            };

            let will_finish_prefill = cursor + engine.options().max_tok >= prompt_tokens.len();
            let gpu_sample_first = will_finish_prefill && !sampling.is_greedy() && !sampling.has_penalties();
            let sp_first = if gpu_sample_first {
                Some(loopy_cuda::glimmer::GlmSampleParam {
                    temp: sampling.temperature,
                    top_p: sampling.top_p,
                    min_p: sampling.min_p,
                    top_k: sampling.top_k as u32,
                    rng_u: sampler.next_uniform_f32(),
                })
            } else {
                None
            };

            match engine.prefill_slot_chunk_sampled(
                slot_idx as u32,
                &prompt_tokens,
                cursor,
                &images,
                sp_first.as_ref(),
            ) {
                Ok((new_cursor, None)) => {
                    any_prefilling = true;
                    slots[slot_idx] = Some(GlimmerSlotState::Prefilling {
                        tx,
                        prompt_tokens,
                        images,
                        cursor: new_cursor,
                        max_tokens,
                        sampling,
                        sampler,
                        preserve_special_tags,
                        stop_sequences,
                        start_time,
                        _guard,
                    });
                }
                Ok((new_cursor, Some(device_first))) => {
                    let ttft_ms = start_time.elapsed().as_secs_f64() * 1000.0;
                    let chunk_len = new_cursor - cursor;
                    let first_tok = if sampling.is_greedy() || gpu_sample_first {
                        device_first
                    } else {
                        match engine.read_last_logits_into((chunk_len - 1) as u32, &mut logits_scratch) {
                            Ok(()) => sampler.sample_with_history(&logits_scratch, &prompt_tokens),
                            Err(err) => {
                                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = tx.send(StreamEvent::Error(err.to_string()));
                                let _ = engine.reset_slot(slot_idx as u32);
                                continue;
                            }
                        }
                    };

                    let prompt_len = prompt_tokens.len();
                    if stop_ids.contains(&first_tok) {
                        metrics.record_completion(prompt_len, 0, ttft_ms, 0.0);
                        let _ = tx.send(StreamEvent::Done {
                            finish_reason: StopReason::Eos,
                            prompt_tokens: prompt_len,
                            completion_tokens: 0,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: None,
                        });
                        let _ = engine.reset_slot(slot_idx as u32);
                        continue;
                    }

                    let mut decoder = tokenizer.stream_decoder(!preserve_special_tags);
                    let mut stop_buf = StopBuffer::new(stop_sequences);
                    let piece = decoder.push(first_tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if max_tokens <= 1 || stopped.is_some() || tx.is_closed() {
                        let stopped = flush_glimmer_stream(&tx, &mut decoder, &mut stop_buf, stopped);
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(prompt_len, 1, ttft_ms, 0.0);
                        let _ = tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: prompt_len,
                            completion_tokens: 1,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx as u32);
                        continue;
                    }

                    let mut history = prompt_tokens;
                    history.push(first_tok);
                    slots[slot_idx] = Some(GlimmerSlotState::Decoding {
                        tx,
                        prompt_tokens_len: prompt_len,
                        max_tokens,
                        sampling,
                        sampler,
                        history,
                        next_tok: first_tok,
                        emitted: 1,
                        decoder,
                        stop_buf,
                        ttft_ms,
                        decode_start: Instant::now(),
                        _guard,
                    });
                }
                Err(err) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(StreamEvent::Error(err.to_string()));
                    let _ = engine.reset_slot(slot_idx as u32);
                }
            }
        }

        // Collect all Decoding slots for a single GPU decode launch (`step_batch_spec_auto` for C<=16,
        // `step_batch_sampled` for C>16).
        batch_slots.clear();
        batch_in_toks.clear();
        batch_rooms.clear();
        batch_sample_params.clear();
        let mut any_gpu_sample = false;
        let mut any_has_penalties = false;
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if let Some(GlimmerSlotState::Decoding {
                next_tok,
                sampling,
                sampler,
                emitted,
                max_tokens,
                ..
            }) = slot_opt
            {
                batch_slots.push(slot_idx as u32);
                batch_in_toks.push(*next_tok);
                batch_rooms.push(max_tokens.saturating_sub(*emitted).max(1));
                if sampling.has_penalties() {
                    any_has_penalties = true;
                }
                if !sampling.is_greedy() && !sampling.has_penalties() {
                    any_gpu_sample = true;
                    batch_sample_params.push(loopy_cuda::glimmer::GlmSampleParam {
                        temp: sampling.temperature,
                        top_p: sampling.top_p,
                        min_p: sampling.min_p,
                        top_k: sampling.top_k as u32,
                        rng_u: sampler.next_uniform_f32(),
                    });
                } else {
                    batch_sample_params.push(loopy_cuda::glimmer::GlmSampleParam::default());
                }
            }
        }

        if batch_slots.is_empty() {
            if any_prefilling || !pending.is_empty() {
                continue;
            }
            break;
        }

        let sp_slice = if any_gpu_sample {
            Some(batch_sample_params.as_slice())
        } else {
            None
        };

        let use_batch_spec = draft_len > 0
            && batch_spec_max_c > 0
            && batch_slots.len() <= batch_spec_max_c
            && !any_has_penalties
            && batch_rooms.iter().any(|&r| r > 1);

        let step_res: Result<(), loopy_engine::EngineError> = if use_batch_spec {
            let histories: Vec<&[u32]> = batch_slots
                .iter()
                .map(|&sl| match slots[sl as usize].as_ref() {
                    Some(GlimmerSlotState::Decoding { history, .. }) => history.as_slice(),
                    _ => &[][..],
                })
                .collect();
            engine.step_batch_spec_auto(
                &batch_slots,
                &batch_in_toks,
                &histories,
                &batch_rooms,
                sp_slice,
                draft_len,
                &mut batch_spec_out,
            )
        } else {
            engine.step_batch_sampled(&batch_slots, &batch_in_toks, sp_slice, &mut batch_out_toks)
        };

        match step_res {
            Ok(()) => {
                for (bi, &slot_u32) in batch_slots.iter().enumerate() {
                    let slot_idx = slot_u32 as usize;
                    let Some(GlimmerSlotState::Decoding {
                        tx,
                        prompt_tokens_len,
                        max_tokens,
                        sampling,
                        mut sampler,
                        mut history,
                        next_tok: _,
                        mut emitted,
                        mut decoder,
                        mut stop_buf,
                        ttft_ms,
                        decode_start,
                        _guard,
                    }) = slots[slot_idx].take()
                    else {
                        continue;
                    };

                    let single_fallback: [u32; 1];
                    let emitted_seq: &[u32] = if use_batch_spec {
                        batch_spec_out[bi].as_slice()
                    } else if !sampling.has_penalties() {
                        single_fallback = [batch_out_toks[bi]];
                        &single_fallback
                    } else {
                        match engine.read_last_logits_into(bi as u32, &mut logits_scratch) {
                            Ok(()) => {
                                single_fallback = [sampler.sample_with_history(&logits_scratch, &history)];
                                &single_fallback
                            }
                            Err(err) => {
                                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = tx.send(StreamEvent::Error(err.to_string()));
                                let _ = engine.reset_slot(slot_u32);
                                continue;
                            }
                        }
                    };

                    let mut last_tok = 0u32;
                    let mut finished_reason: Option<(StopReason, Option<String>)> = None;
                    for &tok in emitted_seq {
                        if stop_ids.contains(&tok) {
                            let stopped = flush_glimmer_stream(&tx, &mut decoder, &mut stop_buf, None);
                            let reason = if stopped.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Eos
                            };
                            finished_reason = Some((reason, stopped));
                            break;
                        }

                        emitted += 1;
                        history.push(tok);
                        last_tok = tok;
                        let piece = decoder.push(tok);
                        let mut stopped: Option<String> = None;
                        if !piece.is_empty() {
                            let (emit, hit) = stop_buf.push(&piece);
                            if !emit.is_empty() {
                                let _ = tx.send(StreamEvent::Delta(emit));
                            }
                            stopped = hit;
                        }

                        if emitted >= max_tokens || stopped.is_some() || tx.is_closed() {
                            let stopped = flush_glimmer_stream(&tx, &mut decoder, &mut stop_buf, stopped);
                            let reason = if stopped.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Length
                            };
                            finished_reason = Some((reason, stopped));
                            break;
                        }
                    }

                    if let Some((reason, stopped)) = finished_reason {
                        let decode_secs = decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && emitted > 1 {
                            ((emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        metrics.record_completion(prompt_tokens_len, emitted, ttft_ms, decode_tok_s);
                        let _ = tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: prompt_tokens_len,
                            completion_tokens: emitted,
                            ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_u32);
                    } else {
                        slots[slot_idx] = Some(GlimmerSlotState::Decoding {
                            tx,
                            prompt_tokens_len,
                            max_tokens,
                            sampling,
                            sampler,
                            history,
                            next_tok: last_tok,
                            emitted,
                            decoder,
                            stop_buf,
                            ttft_ms,
                            decode_start,
                            _guard,
                        });
                    }
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                    if let Some(st) = slot_opt.take() {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        match st {
                            GlimmerSlotState::Prefilling { tx, .. }
                            | GlimmerSlotState::Decoding { tx, .. } => {
                                let _ = tx.send(StreamEvent::Error(msg.clone()));
                            }
                        }
                        let _ = engine.reset_slot(slot_idx as u32);
                    }
                }
            }
        }
    }
}
