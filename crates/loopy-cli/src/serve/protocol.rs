//! OpenAI, Anthropic, operational health/readiness, status, and Prometheus handlers.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{rejection::JsonRejection, Path, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use loopy_core::{ModelArch, SamplingParams};
use loopy_engine::{
    decode_data_url_image, decode_data_url_video, decode_glimmer_video_frames_groups,
    decode_glimmer_video_groups, default_glimmer_max_image_tokens, inspect_glimmer_image_tokens,
    GlimmerRawImage, GlimmerVideoGroup, GlimmerVideoOptions, StopReason,
};
use loopy_gguf::{
    format_gemma4_openai_chat, format_inkling2_chat_with_effort, format_qwen4_openai_chat,
    ChatMessage, ChatRole, ChatToolCall, ChatToolDef, OpenAiChatFormatOptions, ReasoningEffort,
    RichChatMessage,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::sys::peak_rss_bytes;

#[cfg(not(target_os = "macos"))]
use super::engine_pool::ServeBackend;
use super::engine_pool::{
    dispatch_job, DecisionJobSpec, DispatchError, InferenceJob, StreamEvent,
    DECIDE_MAX_LABELS, DECIDE_MAX_LABEL_VARS,
};
use super::json_grammar::{CompiledJsonSchema, JsonGrammarSession};
use super::parser::{check_stop_sequences, AssistantOutputParser, ParsedEvent, ParsedToolCall};
use super::{AppState, RequestId};

mod validation;
use validation::Problem;

pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn backend_name() -> &'static str {
    #[cfg(not(target_os = "macos"))]
    {
        "cuda"
    }
    #[cfg(target_os = "macos")]
    {
        "metal"
    }
}

pub fn arch_name(arch: ModelArch) -> &'static str {
    match arch {
        ModelArch::Qwen4 => "qwen4exp",
        ModelArch::Gemma4 => "gemma4",
        ModelArch::Inkling2 => "inkling2",
        ModelArch::Glimmer => "glimmer",
    }
}

pub fn openai_error(
    status: StatusCode,
    err_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "param": null,
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}

pub fn anthropic_error(request_id: &str, status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "type": "error",
        "request_id": request_id,
        "error": {
            "type": err_type,
            "message": message.into(),
        }
    });
    (status, Json(body)).into_response()
}

// ---------------------------------------------------------------------------
// Health, Readiness, Status, Metrics, Models
// ---------------------------------------------------------------------------

pub async fn health(State(state): State<AppState>) -> Json<Value> {
    let ready = state.metrics.ready.load(Ordering::Relaxed);
    let loras: Vec<Value> = state
        .loaded_loras
        .iter()
        .map(|(name, id, sc)| json!({ "name": name, "id": id, "default_scale": sc }))
        .collect();
    Json(json!({
        "status": if ready { "ok" } else { "draining" },
        "ready": ready,
        "loaded": ready,
        "kv_cache_tokens": state.kv_cache_tokens,
        "model": state.model_id,
        "aliases": state.model_aliases,
        "loras": loras,
        "assistant": state.assistant_id,
        "backend": backend_name(),
        "arch": arch_name(state.arch),
        "spec_mode": state.spec_name,
        "max_batch": state.max_batch,
        "greedy_only": state.greedy_only(),
        "vision": state.has_vision,
        "ctx_size": state.ctx_size,
    }))
}

pub async fn ready(State(state): State<AppState>) -> Response {
    let is_ready = state.metrics.ready.load(Ordering::Relaxed);
    let status = if is_ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(json!({ "ready": is_ready }))).into_response()
}

pub async fn status_json(State(state): State<AppState>) -> Json<Value> {
    let m = &state.metrics;
    let loras: Vec<Value> = state
        .loaded_loras
        .iter()
        .map(|(name, id, sc)| json!({ "name": name, "id": id, "default_scale": sc }))
        .collect();
    Json(json!({
        "model": state.model_id,
        "aliases": state.model_aliases,
        "loras": loras,
        "backend": backend_name(),
        "arch": arch_name(state.arch),
        "spec_mode": state.spec_name,
        "active_requests": m.active_requests.load(Ordering::Relaxed),
        "max_batch": state.max_batch,
        "greedy_only": state.greedy_only(),
        "vision": state.has_vision,
        "queued_requests": m.queued_requests.load(Ordering::Relaxed),
        "total_requests": m.total_requests.load(Ordering::Relaxed),
        "total_errors": m.total_errors.load(Ordering::Relaxed),
        "total_prompt_tokens": m.total_prompt_tokens.load(Ordering::Relaxed),
        "total_cached_prompt_tokens": m.total_cached_prompt_tokens.load(Ordering::Relaxed),
        "total_completion_tokens": m.total_completion_tokens.load(Ordering::Relaxed),
        "avg_decode_tok_s": m.avg_decode_tok_s(),
        "avg_ttft_ms": m.avg_ttft_ms(),
        "ctx_size": state.ctx_size,
        "kv_cache_tokens": state.kv_cache_tokens,
        "default_max_tokens": state.default_max_tokens,
        "max_queue": state.max_queue,
        "timeout_secs": state.timeout_secs,
        "host_kv_cache": {
            "used_pages": m.host_kv_used_pages.load(Ordering::Relaxed),
            "max_pages": m.host_kv_max_pages.load(Ordering::Relaxed),
            "evicted_pages_total": m.host_kv_evicted_pages.load(Ordering::Relaxed),
            "promoted_pages_total": m.host_kv_promoted_pages.load(Ordering::Relaxed),
        },
        "peak_rss_bytes": peak_rss_bytes(),
        "uptime_secs": m.uptime_secs(),
    }))
}

pub async fn metrics_prom(State(state): State<AppState>) -> Response {
    let body =
        state
            .metrics
            .render_prometheus(&state.model_id, backend_name(), state.max_batch);
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

fn model_card(id: &str, state: &AppState) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": state.created_unix,
        "owned_by": "loopy",
        "max_context_length": state.ctx_size,
    })
}

pub async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let mut ids = vec![state.model_id.clone()];
    for alias in &state.model_aliases {
        if !ids.contains(alias) {
            ids.push(alias.clone());
        }
    }
    let data: Vec<Value> = ids.iter().map(|id| model_card(id, &state)).collect();
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

pub async fn get_model(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match validation::model(&state, &id) {
        Ok(()) => Json(model_card(&id, &state)).into_response(),
        Err(problem) => Api::OpenAi.error(problem),
    }
}

// ---------------------------------------------------------------------------
// Shared request parsing / prompt helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Many(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) => vec![s],
            StopParam::Many(v) => v,
        }
    }
}

/// Longest stretch of input text, in bytes, that one token of `tokenizer` can cover.
///
/// A prompt of more than `ctx_size * max_token_bytes` bytes needs more than `ctx_size`
/// tokens, so the handlers reject it before they tokenize it. Text with no vocabulary
/// entry falls back to at least one token per character, and a character is at most 4 bytes.
pub fn max_token_bytes(tokenizer: &loopy_gguf::Tokenizer) -> usize {
    (0..tokenizer.vocab_size() as u32)
        .map(|id| tokenizer.token_to_bytes(id, false).len())
        .max()
        .unwrap_or(0)
        .max(4)
}

/// True when `text` has more bytes than `ctx_size` tokens can cover.
fn prompt_cannot_fit(state: &AppState, text: &str) -> bool {
    text.len() > state.ctx_size.saturating_mul(state.max_token_bytes)
}

fn prompt_bytes_error_message(state: &AppState, text: &str) -> String {
    format!(
        "Prompt has {} bytes, which cannot fit in --ctx-size={} tokens.",
        text.len(),
        state.ctx_size
    )
}

#[derive(Clone, Copy)]
enum Api<'a> {
    OpenAi,
    Messages(&'a str),
}

impl Api<'_> {
    fn error(self, problem: Problem) -> Response {
        let Problem { status, code, param, message } = problem;
        match self {
            Self::OpenAi => {
                let kind = match status {
                    StatusCode::TOO_MANY_REQUESTS => "server_busy",
                    StatusCode::GATEWAY_TIMEOUT => "timeout_error",
                    _ if status.is_server_error() => "server_error",
                    _ => "invalid_request_error",
                };
                (status, Json(json!({
                    "error": { "type": kind, "code": code, "param": param, "message": message }
                }))).into_response()
            }
            Self::Messages(id) => {
                let kind = match status {
                    StatusCode::NOT_FOUND => "not_found_error",
                    StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
                    StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
                    StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
                    _ if status.is_server_error() => "api_error",
                    _ => "invalid_request_error",
                };
                anthropic_error(id, status, kind, message)
            }
        }
    }

    fn rejected(self, rejection: JsonRejection) -> Response {
        let problem = match rejection.status() {
            StatusCode::PAYLOAD_TOO_LARGE => Problem::new(
                StatusCode::PAYLOAD_TOO_LARGE, "request_too_large", "Request exceeds maximum payload limit (64 MiB)."),
            StatusCode::UNSUPPORTED_MEDIA_TYPE => Problem::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE, "invalid_content_type", "Set Content-Type to application/json."),
            _ => Problem::new(StatusCode::BAD_REQUEST, "invalid_json", rejection.body_text()),
        };
        self.error(problem)
    }
}

enum GlimmerMediaItem {
    Image(Vec<u8>),
    Video(Vec<GlimmerVideoGroup>),
}

struct Generation {
    prompt: String,
    images: Vec<GlimmerMediaItem>,
    limit: Option<usize>,
    min_tokens: Option<usize>,
    ignore_eos: bool,
    preamble_bytes: usize,
    is_multi_turn: bool,
    thinking_active: bool,
    explicit_thinking_budget: Option<usize>,
    sampling: SamplingParams,
    stops: Vec<String>,
    chat: bool,
    lora: (u32, f32),
    grammar: Option<JsonGrammarSession>,
}

struct Submitted {
    rx: UnboundedReceiver<StreamEvent>,
    prompt_len: usize,
}

const IMG_SENTINEL_PREFIX: &str = "\x00LOOPY_IMG_";
const IMG_SENTINEL_SUFFIX: &str = "\x00";

fn img_sentinel(idx: usize) -> String {
    format!("{IMG_SENTINEL_PREFIX}{idx}{IMG_SENTINEL_SUFFIX}")
}

fn tokenize_prompt_with_glimmer_images(
    state: &AppState,
    prompt: &str,
    images: Vec<GlimmerMediaItem>,
    prefix_split_byte: Option<usize>,
) -> Result<(Vec<u32>, Vec<GlimmerRawImage>, usize), Problem> {
    if prompt_cannot_fit(state, prompt) {
        return Err(Problem::new(
            StatusCode::BAD_REQUEST,
            "context_length_exceeded",
            prompt_bytes_error_message(state, prompt),
        ));
    }
    let first_marker_byte = prompt.find(IMG_SENTINEL_PREFIX).unwrap_or(prompt.len());
    let split_at = prefix_split_byte
        .filter(|&b| b > 0 && b <= prompt.len() && b <= first_marker_byte && prompt.is_char_boundary(b))
        .unwrap_or(0);

    let mut toks = Vec::new();
    let mut first_seg = true;
    if split_at > 0 {
        let add_bos = state.tokenizer.add_bos_token();
        first_seg = false;
        let pre_toks = state
            .tokenizer
            .encode(&prompt[..split_at], add_bos)
            .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, "tokenize_error", e.to_string()))?;
        toks.extend_from_slice(&pre_toks);
    }
    let prefix_tok_len = toks.len();
    let tail_prompt = &prompt[split_at..];

    if images.is_empty() {
        if !tail_prompt.is_empty() || first_seg {
            let add_bos = first_seg && state.tokenizer.add_bos_token();
            let tail_toks = state
                .tokenizer
                .encode(tail_prompt, add_bos)
                .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, "tokenize_error", e.to_string()))?;
            toks.extend_from_slice(&tail_toks);
        }
        return Ok((toks, Vec::new(), prefix_tok_len));
    }

    if !state.has_vision {
        return Err(Problem::field(
            "messages",
            "vision_not_loaded",
            "Multimodal image input requires --mmproj (mmproj-Muse-Glimmer-1.5-30B-INT4.gguf).",
        ));
    }
    let image_start_id = state.tokenizer.token_to_id("<|image_start|>").unwrap_or(200094);
    let patch_id = state.tokenizer.token_to_id("<|patch|>").unwrap_or(200092);
    let image_end_id = state.tokenizer.token_to_id("<|image_end|>").unwrap_or(200095);
    let vid_start_id = state.tokenizer.token_to_id("<|vid_start|>").unwrap_or(200096);
    let video_id = state.tokenizer.token_to_id("<|video|>").unwrap_or(200091);
    let vid_end_id = state.tokenizer.token_to_id("<|vid_end|>").unwrap_or(200097);
    let vid_sep_id = state
        .tokenizer
        .token_to_id("<|vid_frame_separator|>")
        .unwrap_or(200098);
    let max_img_toks = default_glimmer_max_image_tokens();

    let mut spans = Vec::with_capacity(images.len());
    let mut rest = tail_prompt;
    for (idx, item) in images.into_iter().enumerate() {
        let marker = img_sentinel(idx);
        let (before, after) = rest.split_once(&marker).ok_or_else(|| {
            Problem::new(
                StatusCode::BAD_REQUEST,
                "tokenize_error",
                "Internal media placeholder mismatch while formatting chat prompt.",
            )
        })?;
        let add_bos = first_seg && state.tokenizer.add_bos_token();
        first_seg = false;
        if !before.is_empty() || add_bos {
            let seg_toks = state
                .tokenizer
                .encode(before, add_bos)
                .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, "tokenize_error", e.to_string()))?;
            toks.extend_from_slice(&seg_toks);
        }
        match item {
            GlimmerMediaItem::Image(raw_bytes) => {
                let (_, _, _, _, n_merged) = inspect_glimmer_image_tokens(&raw_bytes, max_img_toks)
                    .map_err(|e| Problem::field("messages", "invalid_image", e.to_string()))?;
                toks.push(image_start_id);
                let token_offset = toks.len();
                toks.resize(token_offset + n_merged, patch_id);
                toks.push(image_end_id);
                spans.push(GlimmerRawImage {
                    token_offset,
                    n_merged,
                    bytes: std::sync::Arc::new(raw_bytes),
                    temporal_pair: None,
                });
            }
            GlimmerMediaItem::Video(groups) => {
                toks.push(vid_start_id);
                let n_groups = groups.len();
                for (g_idx, grp) in groups.into_iter().enumerate() {
                    let ts_label = format!("Time: {:.1}s", grp.timestamp_sec);
                    let ts_toks = state
                        .tokenizer
                        .encode(&ts_label, false)
                        .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, "tokenize_error", e.to_string()))?;
                    toks.extend_from_slice(&ts_toks);
                    let token_offset = toks.len();
                    toks.resize(token_offset + grp.tokens_per_group, video_id);
                    toks.push(if g_idx + 1 < n_groups {
                        vid_sep_id
                    } else {
                        vid_end_id
                    });
                    spans.push(GlimmerRawImage {
                        token_offset,
                        n_merged: grp.tokens_per_group,
                        bytes: std::sync::Arc::new(Vec::new()),
                        temporal_pair: Some(grp.pair),
                    });
                }
            }
        }
        rest = after;
    }
    if !rest.is_empty() || first_seg {
        let add_bos = first_seg && state.tokenizer.add_bos_token();
        let seg_toks = state
            .tokenizer
            .encode(rest, add_bos)
            .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, "tokenize_error", e.to_string()))?;
        toks.extend_from_slice(&seg_toks);
    }
    Ok((toks, spans, prefix_tok_len))
}

fn resolve_request_lora(
    state: &AppState,
    model_field: Option<&str>,
    lora_field: Option<&str>,
    lora_scale_field: Option<f32>,
) -> Result<(u32, f32), Problem> {
    if let Some(sc) = lora_scale_field {
        if !sc.is_finite() || !(-16.0..=16.0).contains(&sc) {
            return Err(Problem::field(
                "lora_scale",
                "invalid_value",
                "lora_scale must be a finite number between -16.0 and 16.0.",
            ));
        }
    }
    if let Some(raw_l) = lora_field.map(str::trim).filter(|s| !s.is_empty()) {
        if raw_l.eq_ignore_ascii_case("none") || raw_l.eq_ignore_ascii_case("base") {
            return Ok((0, 0.0));
        }
        if let Some(&(_, lid, def_sc)) = state.loaded_loras.iter().find(|(n, _, _)| n == raw_l) {
            return Ok((lid, lora_scale_field.unwrap_or(def_sc)));
        }
        return Err(Problem::field(
            "lora",
            "lora_not_found",
            format!("Unknown LoRA adapter '{raw_l}'. Check /health or /v1/models for loaded adapters."),
        ));
    }
    if let Some(mname) = model_field.map(str::trim).filter(|s| !s.is_empty()) {
        if mname != state.model_id {
            if let Some(&(_, lid, def_sc)) = state.loaded_loras.iter().find(|(n, _, _)| n == mname)
            {
                return Ok((lid, lora_scale_field.unwrap_or(def_sc)));
            }
        }
    }
    Ok((0, 0.0))
}

fn compile_request_grammar(
    state: &AppState,
    rf: Option<&ResponseFormat>,
    reasoning_active: bool,
) -> Result<Option<JsonGrammarSession>, Problem> {
    let Some(format) = rf else {
        return Ok(None);
    };
    let compiled = match format.kind.as_deref() {
        None | Some("text") => return Ok(None),
        Some("json_object") => match state.vocab_trie.as_ref() {
            Some(trie) => trie.any_json_object_schema(),
            None => std::sync::Arc::new(CompiledJsonSchema::any_json_object()),
        },
        Some("json_schema") => {
            let Some(ref schema_obj) = format.json_schema else {
                return Err(Problem::field(
                    "response_format",
                    "invalid_value",
                    "json_schema requires a json_schema object.",
                ));
            };
            match state.vocab_trie.as_ref() {
                Some(trie) => trie
                    .get_or_compile_schema(schema_obj)
                    .map_err(|e| Problem::field("response_format", "invalid_json_schema", e))?,
                None => std::sync::Arc::new(
                    CompiledJsonSchema::from_response_format_schema(schema_obj)
                        .map_err(|e| Problem::field("response_format", "invalid_json_schema", e))?,
                ),
            }
        }
        _ => {
            return Err(Problem::field(
                "response_format",
                "invalid_value",
                "Use text, json_object or json_schema with a json_schema object.",
            ));
        }
    };
    let Some(ref trie) = state.vocab_trie else {
        return Ok(None);
    };
    Ok(Some(JsonGrammarSession::new(
        compiled,
        std::sync::Arc::clone(trie),
        &state.tokenizer,
        reasoning_active,
    )))
}

fn detect_caller_preamble_bytes(
    arch: ModelArch,
    prompt: &str,
    first_role: Option<ChatRole>,
) -> usize {
    match arch {
        ModelArch::Glimmer => match first_role {
            Some(ChatRole::System | ChatRole::Developer) => prompt
                .find("Current date: ")
                .and_then(|p| prompt[p..].find("\n\n").map(|q| p + q + 2))
                .or_else(|| {
                    prompt
                        .find("<|start|>system<|message|>")
                        .map(|p| p + "<|start|>system<|message|>".len())
                })
                .unwrap_or(0),
            _ => prompt
                .find("<|start|>user<|message|>")
                .map(|p| p + "<|start|>user<|message|>".len())
                .unwrap_or(0),
        },
        ModelArch::Qwen4 => match first_role {
            Some(ChatRole::System | ChatRole::Developer) => prompt
                .find("<|im_start|>system\n")
                .map(|p| p + "<|im_start|>system\n".len())
                .unwrap_or(0),
            _ => prompt
                .find("<|im_start|>user\n")
                .map(|p| p + "<|im_start|>user\n".len())
                .unwrap_or(0),
        },
        ModelArch::Gemma4 => match first_role {
            Some(ChatRole::System | ChatRole::Developer) => prompt
                .find("<|turn>system\n")
                .map(|p| p + "<|turn>system\n".len())
                .unwrap_or(0),
            _ => prompt
                .find("<|turn>user\n")
                .map(|p| p + "<|turn>user\n".len())
                .unwrap_or(0),
        },
        ModelArch::Inkling2 => prompt
            .find("<|content_text|>")
            .map(|p| p + "<|content_text|>".len())
            .unwrap_or(0),
    }
}

fn submit(state: &AppState, request: Generation) -> Result<Submitted, Problem> {
    let Generation {
        prompt,
        images,
        limit,
        min_tokens,
        ignore_eos,
        preamble_bytes,
        is_multi_turn,
        thinking_active,
        explicit_thinking_budget,
        sampling,
        stops,
        chat,
        lora,
        grammar,
    } = request;
    if state.greedy_only() && !sampling.is_greedy() {
        return Err(Problem::new(StatusCode::BAD_REQUEST, "unsupported_sampling",
            "Gemma batch mode uses greedy decoding. Set temperature to 0 and omit penalties, or restart with --parallel 1."));
    }
    if limit == Some(0) {
        return Err(Problem::field("max_tokens", "invalid_value", "max_tokens must be positive."));
    }
    if let (Some(min_t), Some(max_t)) = (min_tokens, limit) {
        if min_t > max_t {
            return Err(Problem::field(
                "min_tokens",
                "invalid_value",
                "min_tokens cannot exceed max_tokens.",
            ));
        }
    }
    let (prompt_tokens, glimmer_images, _) =
        tokenize_prompt_with_glimmer_images(state, &prompt, images, None)?;
    let prompt_len = prompt_tokens.len();
    if prompt_len == 0 {
        return Err(Problem::new(StatusCode::BAD_REQUEST, "empty_prompt", "The prompt produced no tokens."));
    }
    if prompt_len >= state.ctx_size {
        return Err(Problem::new(StatusCode::BAD_REQUEST, "context_length_exceeded",
            format!("Prompt has {prompt_len} tokens. Leave space for a reply within --ctx-size={}.", state.ctx_size)));
    }
    let max_tokens = limit.unwrap_or(state.default_max_tokens).min(state.ctx_size - prompt_len);
    let eff_min_tokens = if ignore_eos {
        max_tokens
    } else {
        min_tokens.unwrap_or(0).min(max_tokens)
    };
    let preamble_toks = if preamble_bytes > 0
        && preamble_bytes <= prompt.len()
        && prompt.is_char_boundary(preamble_bytes)
    {
        state
            .tokenizer
            .encode(&prompt[..preamble_bytes], state.tokenizer.add_bos_token())
            .map(|v| v.len())
            .unwrap_or(0)
    } else if state.tokenizer.add_bos_token() {
        1
    } else {
        0
    };
    let min_prefix_reuse_tokens = if chat {
        if is_multi_turn {
            preamble_toks.saturating_add(2)
        } else {
            preamble_toks.saturating_add(32)
        }
    } else {
        preamble_toks.saturating_add(8)
    };

    let no_think_reserve = std::env::var("LOOPY_NO_THINK_RESERVE")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"));
    let reserve = if !no_think_reserve && max_tokens >= 256 {
        (max_tokens / 4).min(256)
    } else {
        0
    };
    let auto_cap = max_tokens.saturating_sub(reserve);
    let thinking_budget = if !thinking_active {
        None
    } else if let Some(exp_b) = explicit_thinking_budget {
        if exp_b == 0 {
            None
        } else if exp_b > max_tokens.saturating_sub(16) {
            let cap = max_tokens.saturating_sub(reserve.max(16));
            (cap > 0).then_some(cap)
        } else {
            Some(exp_b)
        }
    } else if reserve > 0 && auto_cap > 0 && auto_cap < max_tokens {
        Some(auto_cap)
    } else {
        None
    };

    let (think_close_tokens, think_close_tag_id) = if thinking_budget.is_some() {
        match state.arch {
            ModelArch::Glimmer => (
                state
                    .tokenizer
                    .encode("\n<|eom|><|start|>assistant to=user<|message|>", false)
                    .unwrap_or_default(),
                state.tokenizer.token_to_id("<|eom|>"),
            ),
            ModelArch::Gemma4 => (
                state
                    .tokenizer
                    .encode("\n<channel|>\n", false)
                    .unwrap_or_default(),
                state.tokenizer.token_to_id("<channel|>"),
            ),
            _ => (
                state
                    .tokenizer
                    .encode("\n</think>\n", false)
                    .unwrap_or_default(),
                state.tokenizer.token_to_id("</think>"),
            ),
        }
    } else {
        (Vec::new(), None)
    };

    let (tx, rx) = unbounded_channel();
    dispatch_job(&state.backend, &state.metrics, InferenceJob {
        prompt_tokens,
        glimmer_images,
        max_tokens,
        min_tokens: eff_min_tokens,
        ignore_eos,
        min_prefix_reuse_tokens,
        thinking_budget,
        think_close_tokens,
        think_close_tag_id,
        sampling,
        stop_sequences: stops,
        preserve_special_tags: chat,
        lora,
        grammar,
        decision: None,
        tx,
    }, state.max_queue).map_err(|err| match err {
        DispatchError::Full => Problem::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_exceeded",
            format!("Server queue full (--max-queue={}).", state.max_queue)),
        DispatchError::Unavailable(msg) =>
            Problem::new(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", msg),
    })?;
    Ok(Submitted { rx, prompt_len })
}

const WORKER_CLOSED: &str = "Inference worker closed before the result was complete.";

/// What a streaming response does next.
enum StreamStep {
    Event(StreamEvent),
    TimedOut,
    /// The SSE receiver is gone, which is how a client disconnect shows up here.
    ClientGone,
}

/// Waits for the next engine event of a streaming response.
///
/// On `ClientGone` and `TimedOut` the caller must return. That drops `rx`, the worker
/// sees its sender closed, stops generating and frees the slot.
async fn next_stream_step(
    rx: &mut UnboundedReceiver<StreamEvent>,
    sse_tx: &UnboundedSender<Result<Event, Infallible>>,
    deadline: tokio::time::Instant,
) -> StreamStep {
    tokio::select! {
        biased;
        _ = sse_tx.closed() => StreamStep::ClientGone,
        next = tokio::time::timeout_at(deadline, rx.recv()) => match next {
            Ok(Some(ev)) => StreamStep::Event(ev),
            Ok(None) => StreamStep::Event(StreamEvent::Error(WORKER_CLOSED.into())),
            Err(_) => StreamStep::TimedOut,
        },
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum PromptParam {
    Single(String),
    Many(Vec<String>),
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ChatTemplateKwargs {
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: Option<usize>,
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub json_schema: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiFunctionCallInput {
    pub name: String,
    pub arguments: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiToolCallInput {
    pub id: Option<String>,
    pub function: OpenAiFunctionCallInput,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiMessageInput {
    pub role: String,
    pub content: Option<Value>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Option<Vec<OpenAiToolCallInput>>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiToolFunctionDef {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiToolInput {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub function: Option<OpenAiToolFunctionDef>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<OpenAiMessageInput>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub tools: Option<Vec<OpenAiToolInput>>,
    pub tool_choice: Option<Value>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub min_tokens: Option<usize>,
    pub ignore_eos: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopParam>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    pub thinking: Option<AnthropicThinkingConfig>,
    pub thinking_budget: Option<usize>,
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    pub response_format: Option<ResponseFormat>,
    pub lora: Option<String>,
    pub lora_scale: Option<f32>,
    pub n: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: Option<PromptParam>,
    pub echo: Option<bool>,
    pub best_of: Option<usize>,
    pub suffix: Option<String>,
    pub logprobs: Option<usize>,
    pub max_tokens: Option<usize>,
    pub min_tokens: Option<usize>,
    pub ignore_eos: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopParam>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub response_format: Option<ResponseFormat>,
    pub lora: Option<String>,
    pub lora_scale: Option<f32>,
    pub n: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicToolDef {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicMessageInput {
    pub role: String,
    pub content: Value,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicMessagesRequest {
    pub model: Option<String>,
    pub system: Option<Value>,
    pub messages: Vec<AnthropicMessageInput>,
    pub tools: Option<Vec<AnthropicToolDef>>,
    pub tool_choice: Option<Value>,
    pub thinking: Option<AnthropicThinkingConfig>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub stop_sequences: Option<Vec<String>>,
    pub stream: Option<bool>,
    pub lora: Option<String>,
    pub lora_scale: Option<f32>,
}

fn parse_video_options(part: &Value, inner: Option<&Value>) -> GlimmerVideoOptions {
    let mut opts = GlimmerVideoOptions::default();
    let get_f64 = |key: &str| -> Option<f64> {
        inner
            .and_then(|o| o.get(key))
            .or_else(|| part.get(key))
            .and_then(|v| v.as_f64())
    };
    let get_u64 = |key: &str| -> Option<u64> {
        inner
            .and_then(|o| o.get(key))
            .or_else(|| part.get(key))
            .and_then(|v| v.as_u64())
    };
    if let Some(fps) = get_f64("fps") {
        if fps.is_finite() && fps > 0.0 {
            opts.fps = (fps as f32).clamp(0.1, 30.0);
        }
    }
    if let Some(mf) = get_u64("max_frames") {
        opts.max_frames = (mf as usize).clamp(2, 256);
    }
    if let Some(mt) = get_u64("max_frame_tokens").or_else(|| get_u64("max_video_frame_tokens")) {
        let cap = (default_glimmer_max_image_tokens() / 4).max(16);
        opts.max_frame_tokens = (mt as u32).clamp(16, cap);
    }
    opts
}

fn extract_text_and_glimmer_images(
    val: Option<&Value>,
    allow_images: bool,
    images_out: &mut Vec<GlimmerMediaItem>,
) -> Result<String, Problem> {
    match val {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if matches!(p.get("type").and_then(|v| v.as_str()), Some("text" | "input_text")) {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                } else if allow_images && p.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                    let url = p
                        .get("image_url")
                        .and_then(|iu| iu.as_str().or_else(|| iu.get("url").and_then(|u| u.as_str())))
                        .ok_or_else(|| {
                            Problem::field("messages", "invalid_image_url", "image_url requires a url string.")
                        })?;
                    let bytes = decode_data_url_image(url)
                        .map_err(|e| Problem::field("messages", "invalid_image_url", e.to_string()))?;
                    let idx = images_out.len();
                    images_out.push(GlimmerMediaItem::Image(bytes));
                    out.push_str(&img_sentinel(idx));
                } else if allow_images
                    && matches!(
                        p.get("type").and_then(|v| v.as_str()),
                        Some("video_url" | "video")
                    )
                {
                    let key = if p.get("type").and_then(|v| v.as_str()) == Some("video") {
                        "video"
                    } else {
                        "video_url"
                    };
                    let inner = p.get(key);
                    let url = inner
                        .and_then(|vu| vu.as_str().or_else(|| vu.get("url").and_then(|u| u.as_str())))
                        .ok_or_else(|| {
                            Problem::field("messages", "invalid_video_url", "video_url requires a url string.")
                        })?;
                    let vopts = parse_video_options(p, inner);
                    let (mime, bytes) = decode_data_url_video(url)
                        .map_err(|e| Problem::field("messages", "invalid_video_url", e.to_string()))?;
                    let groups = decode_glimmer_video_groups(&mime, &bytes, vopts)
                        .map_err(|e| Problem::field("messages", "invalid_video", e.to_string()))?;
                    let idx = images_out.len();
                    images_out.push(GlimmerMediaItem::Video(groups));
                    out.push_str(&img_sentinel(idx));
                } else if allow_images
                    && p.get("type").and_then(|v| v.as_str()) == Some("video_frames")
                {
                    let arr = p
                        .get("frames")
                        .and_then(|f| f.as_array())
                        .filter(|a| !a.is_empty())
                        .ok_or_else(|| {
                            Problem::field(
                                "messages",
                                "invalid_video_frames",
                                "video_frames requires a non-empty `frames` array of data:image/*;base64 URLs.",
                            )
                        })?;
                    let mut decoded_frames: Vec<Vec<u8>> = Vec::with_capacity(arr.len());
                    for (fi, fv) in arr.iter().enumerate() {
                        let furl = fv.as_str().ok_or_else(|| {
                            Problem::field(
                                "messages",
                                "invalid_video_frames",
                                format!("video_frames.frames[{fi}] must be a string."),
                            )
                        })?;
                        let fb = decode_data_url_image(furl).map_err(|e| {
                            Problem::field("messages", "invalid_video_frames", e.to_string())
                        })?;
                        decoded_frames.push(fb);
                    }
                    let refs: Vec<&[u8]> = decoded_frames.iter().map(|v| v.as_slice()).collect();
                    let vopts = parse_video_options(p, None);
                    let groups = decode_glimmer_video_frames_groups(&refs, vopts)
                        .map_err(|e| Problem::field("messages", "invalid_video_frames", e.to_string()))?;
                    let idx = images_out.len();
                    images_out.push(GlimmerMediaItem::Video(groups));
                    out.push_str(&img_sentinel(idx));
                }
            }
            Ok(out)
        }
        Some(other) => Ok(other.to_string()),
    }
}

fn extract_text_from_value(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if p.get("type").and_then(|v| v.as_str()) == Some("text")
                    || p.get("type").and_then(|v| v.as_str()) == Some("input_text")
                {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sampling(
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    max_temperature: f32,
) -> Result<SamplingParams, Problem> {
    for (name, value, min, max) in [
        ("temperature", temperature, 0.0, max_temperature),
        ("top_p", top_p, 0.0, 1.0),
        ("min_p", min_p, 0.0, 1.0),
        ("presence_penalty", presence_penalty, -2.0, 2.0),
        ("frequency_penalty", frequency_penalty, -2.0, 2.0),
        ("repetition_penalty", repetition_penalty, 0.1, 10.0),
    ] {
        if value.is_some_and(|v| !(min..=max).contains(&v)) {
            return Err(Problem::field(name, "invalid_value", format!("{name} must be between {min} and {max}.")));
        }
    }
    Ok(SamplingParams {
        temperature: temperature.unwrap_or(0.0),
        top_k: top_k.unwrap_or(64),
        top_p: top_p.unwrap_or(0.95),
        min_p: min_p.unwrap_or(0.0),
        presence_penalty: presence_penalty.unwrap_or(0.0),
        frequency_penalty: frequency_penalty.unwrap_or(0.0),
        repetition_penalty: repetition_penalty.unwrap_or(1.0),
        seed: seed.unwrap_or(0x9E37_79B9_7F4A_7C15),
    })
}

fn format_for_arch(
    arch: ModelArch,
    messages: &[RichChatMessage],
    opts: &OpenAiChatFormatOptions,
) -> String {
    match arch {
        ModelArch::Qwen4 => format_qwen4_openai_chat(messages, opts),
        ModelArch::Gemma4 => format_gemma4_openai_chat(messages, opts),
        ModelArch::Inkling2 => {
            let simple: Vec<ChatMessage> = messages
                .iter()
                .map(|m| ChatMessage::new(m.role, m.content.clone()))
                .collect();
            let effort = match opts.reasoning_effort {
                ReasoningEffort::Off => 0.0,
                ReasoningEffort::Low => 0.3,
                ReasoningEffort::High => 0.7,
                ReasoningEffort::XHigh => 1.0,
            };
            format_inkling2_chat_with_effort(&simple, effort)
        }
        ModelArch::Glimmer => {
            let strength = match opts.reasoning_effort {
                ReasoningEffort::Off | ReasoningEffort::Low => 8,
                ReasoningEffort::High => 256,
                ReasoningEffort::XHigh => 512,
            };
            loopy_gguf::format_glimmer_openai_chat(
                messages,
                opts,
                strength,
                Some(&crate::glimmer::utc_date_today()),
            )
        }
    }
}

fn openai_finish_reason(reason: StopReason, has_tools: bool) -> &'static str {
    if has_tools && reason != StopReason::Length {
        "tool_calls"
    } else {
        match reason {
            StopReason::Length => "length",
            StopReason::Eos | StopReason::Stop => "stop",
        }
    }
}

fn anthropic_stop_reason(
    reason: StopReason,
    has_tools: bool,
    has_stop_seq: bool,
) -> &'static str {
    if has_tools && reason != StopReason::Length {
        "tool_use"
    } else if has_stop_seq {
        "stop_sequence"
    } else {
        match reason {
            StopReason::Length => "max_tokens",
            StopReason::Eos | StopReason::Stop => "end_turn",
        }
    }
}

fn tool_schemas_map(tools: &[ChatToolDef]) -> HashMap<String, Value> {
    let mut map = HashMap::new();
    for t in tools {
        if let Some(ref params) = t.parameters {
            map.insert(t.name.clone(), params.clone());
        }
    }
    map
}

fn resolve_openai_tools_and_choice(
    tools_in: Option<Vec<OpenAiToolInput>>,
    tool_choice: Option<&Value>,
) -> (Vec<ChatToolDef>, Option<String>) {
    let choice_none = tool_choice
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    if choice_none {
        return (Vec::new(), None);
    }

    let mut tools = Vec::new();
    if let Some(items) = tools_in {
        for item in items {
            let is_fn = item
                .kind
                .as_deref()
                .map(|k| k == "function")
                .unwrap_or(true);
            if !is_fn {
                continue;
            }
            if let Some(fn_def) = item.function {
                if !fn_def.name.is_empty() {
                    tools.push(ChatToolDef {
                        name: fn_def.name,
                        description: fn_def.description,
                        parameters: fn_def.parameters,
                        strict: fn_def.strict,
                    });
                }
            }
        }
    }

    let instruction = if tools.is_empty() {
        None
    } else {
        match tool_choice {
            Some(Value::String(s)) if s.eq_ignore_ascii_case("required") => Some(
                "You must invoke one of the declared tools using `<tool_call>` instead of answering directly."
                    .to_string(),
            ),
            Some(Value::Object(obj)) => obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(|name| {
                    format!(
                        "You must invoke the `{name}` tool using `<tool_call>` with JSON arguments matching its schema."
                    )
                }),
            _ => None,
        }
    };

    (tools, instruction)
}

fn resolve_response_format_instruction(rf: Option<&ResponseFormat>) -> Option<String> {
    let rf = rf?;
    match rf.kind.as_deref() {
        Some("json_object") => Some(
            "Respond with valid JSON only. Do not emit markdown code fences or prose around the JSON."
                .to_string(),
        ),
        Some("json_schema") => {
            if let Some(ref schema) = rf.json_schema {
                Some(format!(
                    "Respond with valid JSON conforming strictly to this JSON Schema (no markdown fences): {}",
                    serde_json::to_string(schema).unwrap_or_default()
                ))
            } else {
                Some("Respond with valid JSON only.".to_string())
            }
        }
        _ => None,
    }
}

fn resolve_reasoning_effort(
    state: &AppState,
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
    thinking: Option<&AnthropicThinkingConfig>,
    kwargs: Option<&ChatTemplateKwargs>,
) -> ReasoningEffort {
    if let Some(raw) = reasoning_effort.or_else(|| kwargs.and_then(|k| k.reasoning_effort.as_deref())) {
        if let Some(eff) = ReasoningEffort::from_str_opt(raw) {
            return eff;
        }
    }
    if let Some(kind) = thinking.and_then(|t| t.kind.as_deref()) {
        return if kind == "disabled" {
            ReasoningEffort::Off
        } else if state.default_reasoning_effort.is_enabled() {
            state.default_reasoning_effort
        } else {
            ReasoningEffort::High
        };
    }
    if thinking.and_then(|t| t.budget_tokens).is_some_and(|b| b == 0) {
        return ReasoningEffort::Off;
    }
    if let Some(flag) = enable_thinking.or_else(|| kwargs.and_then(|k| k.enable_thinking)) {
        return if flag {
            if state.default_reasoning_effort.is_enabled() {
                state.default_reasoning_effort
            } else if state.arch == ModelArch::Glimmer {
                ReasoningEffort::High
            } else {
                ReasoningEffort::Low
            }
        } else {
            ReasoningEffort::Off
        };
    }
    if thinking.and_then(|t| t.budget_tokens).is_some_and(|b| b > 0)
        && !state.default_reasoning_effort.is_enabled()
    {
        return if state.arch == ModelArch::Glimmer {
            ReasoningEffort::High
        } else {
            ReasoningEffort::Low
        };
    }
    state.default_reasoning_effort
}

fn with_telemetry_headers(
    mut resp: Response,
    ttft_ms: f64,
    decode_tok_s: f64,
) -> Response {
    if let Ok(v) = HeaderValue::from_str(&format!("{ttft_ms:.2}")) {
        resp.headers_mut().insert("x-loopy-ttft-ms", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{decode_tok_s:.2}")) {
        resp.headers_mut().insert("x-loopy-decode-tok-s", v);
    }
    resp
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct OpenAiToolCallOut {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolCallFnOut,
}

#[derive(Serialize)]
struct OpenAiToolCallFnOut {
    name: String,
    arguments: String,
}

fn to_openai_tool_call(tc: ParsedToolCall) -> OpenAiToolCallOut {
    OpenAiToolCallOut {
        id: tc.id,
        kind: "function",
        function: OpenAiToolCallFnOut {
            name: tc.name,
            arguments: tc.arguments_json,
        },
    }
}

pub async fn chat_completions(
    State(state): State<AppState>,
    body: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let api = Api::OpenAi;
    let Json(req) = match body {
        Ok(req) => req,
        Err(rejection) => return api.rejected(rejection),
    };
    if let Some(ref id) = req.model {
        if let Err(problem) = validation::model(&state, id) {
            return api.error(problem);
        }
    }
    let lora_sel = match resolve_request_lora(
        &state,
        req.model.as_deref(),
        req.lora.as_deref(),
        req.lora_scale,
    ) {
        Ok(v) => v,
        Err(problem) => return api.error(problem),
    };
    if req.n.unwrap_or(1) != 1 {
        return api.error(Problem::field("n", "unsupported_n", "Only n=1 is supported."));
    }
    if req.messages.is_empty() {
        return api.error(Problem::field("messages", "empty_messages", "messages cannot be empty."));
    }
    if let Err(problem) = validation::chat(&req, state.arch) {
        return api.error(problem);
    }
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(msg) = check_stop_sequences(&stops) {
        return api.error(Problem::field("stop", "invalid_stop", msg));
    }
    let sampling = match build_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        2.0,
    ) {
        Ok(params) => params,
        Err(problem) => return api.error(problem),
    };

    let effort = resolve_reasoning_effort(
        &state,
        req.reasoning_effort.as_deref(),
        req.enable_thinking,
        req.thinking.as_ref(),
        req.chat_template_kwargs.as_ref(),
    );
    let explicit_thinking_budget = req
        .thinking
        .as_ref()
        .and_then(|t| t.budget_tokens)
        .or(req.thinking_budget)
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.thinking_budget.or(k.budget_tokens))
        });
    let preserve_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.preserve_thinking)
        .unwrap_or(true);
    let (tools, tool_choice_instruction) =
        resolve_openai_tools_and_choice(req.tools, req.tool_choice.as_ref());
    let json_instruction = resolve_response_format_instruction(req.response_format.as_ref());

    let mut raw_images: Vec<GlimmerMediaItem> = Vec::new();
    let allow_images = state.arch == ModelArch::Glimmer;
    let mut rich_messages: Vec<RichChatMessage> = Vec::with_capacity(req.messages.len());
    for m in req.messages {
        let content = match extract_text_and_glimmer_images(
            m.content.as_ref(),
            allow_images,
            &mut raw_images,
        ) {
            Ok(c) => c,
            Err(problem) => return api.error(problem),
        };
        rich_messages.push(RichChatMessage {
            role: ChatRole::from_str_lossy(&m.role),
            content,
            reasoning_content: m.reasoning_content,
            tool_calls: m
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .map(|tc| ChatToolCall {
                    id: tc.id,
                    name: tc.function.name,
                    arguments: tc.function.arguments.unwrap_or_default(),
                })
                .collect(),
            tool_call_id: m.tool_call_id,
            name: m.name,
        });
    }

    let tool_schemas = tool_schemas_map(&tools);
    let opts = OpenAiChatFormatOptions {
        add_generation_prompt: true,
        reasoning_effort: effort,
        preserve_thinking,
        tools,
        tool_choice_instruction,
        json_instruction,
    };
    let raw_effort_name = req
        .reasoning_effort
        .as_deref()
        .or_else(|| req.chat_template_kwargs.as_ref().and_then(|k| k.reasoning_effort.as_deref()));
    let explicit_disable_thinking = req.enable_thinking == Some(false)
        || req
            .chat_template_kwargs
            .as_ref()
            .and_then(|k| k.enable_thinking)
            == Some(false)
        || req
            .thinking
            .as_ref()
            .and_then(|t| t.kind.as_deref())
            == Some("disabled")
        || explicit_thinking_budget == Some(0)
        || raw_effort_name
            .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "off" | "none"));
    let explicit_thinking = raw_effort_name.is_some()
        || req.enable_thinking.is_some()
        || req.thinking.is_some()
        || req.thinking_budget.is_some()
        || req
            .chat_template_kwargs
            .as_ref()
            .and_then(|k| k.enable_thinking.map(|_| ()).or(k.thinking_budget.map(|_| ())))
            .is_some();
    let glimmer_direct_content =
        state.arch == ModelArch::Glimmer && explicit_disable_thinking && opts.tools.is_empty();
    let grammar_reasoning_active = match state.arch {
        // Glimmer chat prompts end with `<|start|>assistant` and open `to=...<|message|>` unless pre-closed.
        ModelArch::Glimmer => !glimmer_direct_content,
        _ => effort.is_enabled(),
    };
    let grammar = match compile_request_grammar(
        &state,
        req.response_format.as_ref(),
        grammar_reasoning_active,
    ) {
        Ok(g) => g,
        Err(problem) => return api.error(problem),
    };
    let is_multi_turn = rich_messages
        .iter()
        .any(|m| matches!(m.role, ChatRole::Assistant | ChatRole::Model | ChatRole::Tool))
        || rich_messages
            .iter()
            .filter(|m| m.role == ChatRole::User)
            .count()
            >= 2;
    let first_role = rich_messages.first().map(|m| m.role);
    let mut prompt_text = if state.arch == ModelArch::Glimmer {
        let strength = if (opts.json_instruction.is_some() && !explicit_thinking)
            || explicit_disable_thinking
        {
            8
        } else {
            raw_effort_name
                .and_then(loopy_gguf::glimmer_reasoning_strength)
                .unwrap_or(match effort {
                    ReasoningEffort::Off | ReasoningEffort::Low => 8,
                    ReasoningEffort::High => 256,
                    ReasoningEffort::XHigh => 512,
                })
        };
        let mut gl_opts = opts;
        if let Some(ref mut instr) = gl_opts.tool_choice_instruction {
            *instr = instr.replace("`<tool_call>`", "`to=<tool_name>` with `<atem:function_calls>`");
        }
        loopy_gguf::format_glimmer_openai_chat(
            &rich_messages,
            &gl_opts,
            strength,
            Some(&crate::glimmer::utc_date_today()),
        )
    } else {
        format_for_arch(state.arch, &rich_messages, &opts)
    };
    if glimmer_direct_content {
        prompt_text.push_str(" to=self<|message|><|eom|><|start|>assistant to=user<|message|>");
    }
    let preamble_bytes = detect_caller_preamble_bytes(state.arch, &prompt_text, first_role);
    let thinking_active = match state.arch {
        ModelArch::Glimmer => !glimmer_direct_content && !explicit_disable_thinking,
        ModelArch::Qwen4 | ModelArch::Gemma4 => effort.is_enabled(),
        ModelArch::Inkling2 => false,
    };
    let submitted = submit(&state, Generation {
        prompt: prompt_text,
        images: raw_images,
        limit: req.max_completion_tokens.or(req.max_tokens),
        min_tokens: req.min_tokens,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        preamble_bytes,
        is_multi_turn,
        thinking_active,
        explicit_thinking_budget,
        sampling,
        stops,
        chat: true,
        lora: lora_sel,
        grammar,
    });
    let Submitted { rx, .. } = match submitted {
        Ok(job) => job,
        Err(problem) => return api.error(problem),
    };
    let req_model = req.model.unwrap_or_else(|| state.model_id.clone());
    let stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.map(|s| s.include_usage).unwrap_or(false);
    let initially_thinking = state.arch == ModelArch::Qwen4 && effort.is_enabled();

    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let completion_id = format!("chatcmpl-loopy-{req_seq}");
    let created = unix_timestamp();

    let timeout = Duration::from_secs(state.timeout_secs);
    let parser = if state.arch == ModelArch::Glimmer {
        if glimmer_direct_content {
            AssistantOutputParser::new_glimmer_direct_content(tool_schemas)
        } else {
            AssistantOutputParser::new_glimmer(tool_schemas)
        }
    } else {
        AssistantOutputParser::new(initially_thinking, tool_schemas)
    };

    if stream {
        let sse = stream_openai_chat_sse(
            rx,
            completion_id,
            created,
            req_model,
            include_usage,
            timeout,
            parser,
        );
        return sse.into_response();
    }

    collect_openai_chat_json(rx, completion_id, created, req_model, timeout, parser).await
}

async fn collect_openai_chat_json(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    created: u64,
    model: String,
    timeout: Duration,
    mut parser: AssistantOutputParser,
) -> Response {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<OpenAiToolCallOut> = Vec::new();
    let prompt_tokens;
    let cached_tokens;
    let completion_tokens;
    let finish_reason;
    let ttft_ms;
    let decode_tok_s;

    let deadline = tokio::time::Instant::now() + timeout;

    loop {
        let ev = match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(ev)) => ev,
            Ok(None) => StreamEvent::Error(WORKER_CLOSED.into()),
            Err(_) => {
                return openai_error(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "request_timeout",
                    "Inference request timed out.",
                );
            }
        };

        match ev {
            StreamEvent::Delta(piece) => {
                for pe in parser.push(&piece) {
                    match pe {
                        ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedEvent::ToolCall(tc) => tool_calls.push(to_openai_tool_call(tc)),
                    }
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_tokens: cached_t,
                completion_tokens: ct,
                ttft_ms: t,
                decode_tok_s: d,
                stop_sequence: _,
            } => {
                for pe in parser.finish() {
                    match pe {
                        ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedEvent::ToolCall(tc) => tool_calls.push(to_openai_tool_call(tc)),
                    }
                }
                finish_reason = fr;
                prompt_tokens = pt;
                cached_tokens = cached_t;
                completion_tokens = ct;
                ttft_ms = t;
                decode_tok_s = d;
                break;
            }
            StreamEvent::Error(e) => {
                return openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "engine_error",
                    e,
                );
            }
        }
    }

    let reason_str = openai_finish_reason(finish_reason, !tool_calls.is_empty());
    let content_val: Value = if content.is_empty() && !tool_calls.is_empty() {
        Value::Null
    } else {
        Value::String(content)
    };

    let mut msg = serde_json::Map::new();
    msg.insert("role".to_string(), json!("assistant"));
    msg.insert("content".to_string(), content_val);
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".to_string(), json!(reasoning));
    }
    if !tool_calls.is_empty() {
        msg.insert(
            "tool_calls".to_string(),
            serde_json::to_value(&tool_calls).unwrap_or(Value::Null),
        );
    }

    let payload = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "finish_reason": reason_str,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens,
            },
        }
    });

    with_telemetry_headers((StatusCode::OK, Json(payload)).into_response(), ttft_ms, decode_tok_s)
}

fn stream_openai_chat_sse(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    timeout: Duration,
    mut parser: AssistantOutputParser,
) -> Response {
    let (sse_tx, sse_rx) = unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let send_json = |mut v: Value| {
            if include_usage && v.get("choices").is_some() && v.get("usage").is_none() {
                v["usage"] = Value::Null;
            }
            let _ = sse_tx.send(Ok(Event::default().data(v.to_string())));
        };

        send_json(json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": null,
            }]
        }));

        let mut tool_idx = 0usize;
        let emit_events = |events: Vec<ParsedEvent>, tool_idx: &mut usize| {
            for ev in events {
                let delta = match ev {
                    ParsedEvent::ReasoningDelta(s) => json!({ "reasoning_content": s }),
                    ParsedEvent::ContentDelta(s) => json!({ "content": s }),
                    ParsedEvent::ToolCall(tc) => {
                        let idx = *tool_idx;
                        *tool_idx += 1;
                        json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments_json,
                                }
                            }]
                        })
                    }
                };
                send_json(json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": null,
                    }]
                }));
            }
        };

        let finish_reason;
        let prompt_tokens;
        let cached_tokens;
        let completion_tokens;
        let deadline = tokio::time::Instant::now() + timeout;

        loop {
            let ev = match next_stream_step(&mut rx, &sse_tx, deadline).await {
                StreamStep::Event(ev) => ev,
                StreamStep::ClientGone => return,
                StreamStep::TimedOut => {
                    send_json(json!({
                        "error": {
                            "message": "Inference request timed out.",
                            "type": "timeout_error",
                            "code": "request_timeout",
                        }
                    }));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            };

            match ev {
                StreamEvent::Delta(piece) => {
                    emit_events(parser.push(&piece), &mut tool_idx);
                }
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    cached_tokens: cached_t,
                    completion_tokens: ct,
                    ttft_ms: _,
                    decode_tok_s: _,
                    stop_sequence: _,
                } => {
                    emit_events(parser.finish(), &mut tool_idx);
                    finish_reason = fr;
                    prompt_tokens = pt;
                    cached_tokens = cached_t;
                    completion_tokens = ct;
                    break;
                }
                StreamEvent::Error(e) => {
                    send_json(json!({
                        "error": {
                            "message": e,
                            "type": "server_error",
                            "code": "engine_error",
                        }
                    }));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            }
        }


        let reason_str = openai_finish_reason(finish_reason, tool_idx > 0);
        send_json(json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": reason_str,
            }]
        }));

        if include_usage {
            send_json(json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": cached_tokens,
                    },
                }
            }));
        }

        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ---------------------------------------------------------------------------
// POST /v1/completions
// ---------------------------------------------------------------------------

fn stream_completions_sse(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    timeout: Duration,
) -> Response {
    let (sse_tx, sse_rx) = unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let send_json = |mut v: Value| {
            if include_usage && v.get("choices").is_some() && v.get("usage").is_none() {
                v["usage"] = Value::Null;
            }
            let _ = sse_tx.send(Ok(Event::default().data(v.to_string())));
        };
        let deadline = tokio::time::Instant::now() + timeout;
        let prompt_tokens;
        let cached_tokens;
        let completion_tokens;
        let finish_reason;

        loop {
            let ev = match next_stream_step(&mut rx, &sse_tx, deadline).await {
                StreamStep::Event(ev) => ev,
                StreamStep::ClientGone => return,
                StreamStep::TimedOut => {
                    send_json(json!({ "error": { "message": "Inference request timed out.", "type": "timeout_error", "code": "request_timeout" } }));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            };
            match ev {
                StreamEvent::Delta(piece) => {
                    send_json(json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{ "text": piece, "index": 0, "finish_reason": null }]
                    }));
                }
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    cached_tokens: cached_t,
                    completion_tokens: ct,
                    ..
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    cached_tokens = cached_t;
                    completion_tokens = ct;
                    break;
                }
                StreamEvent::Error(e) => {
                    send_json(json!({ "error": { "message": e, "type": "server_error", "code": "engine_error" } }));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            }
        }

        let reason_str = openai_finish_reason(finish_reason, false);
        send_json(json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{ "text": "", "index": 0, "finish_reason": reason_str }]
        }));
        if include_usage {
            send_json(json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": cached_tokens,
                    },
                }
            }));
        }
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub async fn completions(
    State(state): State<AppState>,
    body: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let api = Api::OpenAi;
    let Json(req) = match body {
        Ok(req) => req,
        Err(rejection) => return api.rejected(rejection),
    };
    if let Some(ref id) = req.model {
        if let Err(problem) = validation::model(&state, id) {
            return api.error(problem);
        }
    }
    let lora_sel = match resolve_request_lora(
        &state,
        req.model.as_deref(),
        req.lora.as_deref(),
        req.lora_scale,
    ) {
        Ok(v) => v,
        Err(problem) => return api.error(problem),
    };
    if req.n.unwrap_or(1) != 1 {
        return api.error(Problem::field("n", "unsupported_n", "Only n=1 is supported."));
    }
    for (param, requested) in [
        ("echo", req.echo == Some(true)),
        ("best_of", req.best_of.is_some_and(|n| n != 1)),
        ("suffix", req.suffix.as_ref().is_some_and(|s| !s.is_empty())),
        ("logprobs", req.logprobs.is_some()),
    ] {
        if requested {
            return api.error(Problem::field(param, "unsupported_parameter",
                format!("This endpoint does not support the requested {param} setting.")));
        }
    }
    let raw_prompt = match req.prompt {
        Some(PromptParam::Single(s)) => s,
        Some(PromptParam::Many(mut v)) if v.len() == 1 => v.remove(0),
        Some(PromptParam::Many(v)) if v.len() > 1 => {
            return api.error(Problem::field("prompt", "unsupported_batch", "Send one prompt per request."));
        }
        _ => return api.error(Problem::field("prompt", "missing_prompt", "Send a non-empty prompt.")),
    };
    if raw_prompt.is_empty() {
        return api.error(Problem::field("prompt", "empty_prompt", "prompt cannot be empty."));
    }
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(msg) = check_stop_sequences(&stops) {
        return api.error(Problem::field("stop", "invalid_stop", msg));
    }
    let sampling = match build_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        2.0,
    ) {
        Ok(params) => params,
        Err(problem) => return api.error(problem),
    };
    let grammar = match compile_request_grammar(&state, req.response_format.as_ref(), false) {
        Ok(g) => g,
        Err(problem) => return api.error(problem),
    };

    let submitted = submit(&state, Generation {
        prompt: raw_prompt,
        images: Vec::new(),
        limit: req.max_tokens,
        min_tokens: req.min_tokens,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        preamble_bytes: 0,
        is_multi_turn: false,
        thinking_active: false,
        explicit_thinking_budget: None,
        sampling,
        stops,
        chat: false,
        lora: lora_sel,
        grammar,
    });
    let Submitted { mut rx, .. } = match submitted {
        Ok(job) => job,
        Err(problem) => return api.error(problem),
    };
    let req_model = req.model.unwrap_or_else(|| state.model_id.clone());
    let stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.map(|s| s.include_usage).unwrap_or(false);

    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let id = format!("cmpl-loopy-{req_seq}");
    let created = unix_timestamp();

    let timeout = Duration::from_secs(state.timeout_secs);

    if stream {
        return stream_completions_sse(rx, id, created, req_model, include_usage, timeout);
    }

    let deadline = tokio::time::Instant::now() + timeout;
    let mut text = String::new();
    let prompt_tokens;
    let cached_tokens;
    let completion_tokens;
    let finish_reason;
    let ttft_ms;
    let decode_tok_s;

    loop {
        let ev = match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(ev)) => ev,
            Ok(None) => StreamEvent::Error(WORKER_CLOSED.into()),
            Err(_) => {
                return openai_error(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "request_timeout",
                    "Inference request timed out.",
                );
            }
        };
        match ev {
            StreamEvent::Delta(piece) => text.push_str(&piece),
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_tokens: cached_t,
                completion_tokens: ct,
                ttft_ms: t,
                decode_tok_s: d,
                ..
            } => {
                finish_reason = fr;
                prompt_tokens = pt;
                cached_tokens = cached_t;
                completion_tokens = ct;
                ttft_ms = t;
                decode_tok_s = d;
                break;
            }
            StreamEvent::Error(e) => {
                return openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "engine_error",
                    e,
                );
            }
        }
    }

    let payload = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": req_model,
        "choices": [{
            "text": text,
            "index": 0,
            "finish_reason": openai_finish_reason(finish_reason, false),
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_tokens,
            },
        }
    });
    with_telemetry_headers((StatusCode::OK, Json(payload)).into_response(), ttft_ms, decode_tok_s)
}

// ---------------------------------------------------------------------------
// POST /v1/messages (Anthropic Messages API)
// ---------------------------------------------------------------------------

fn convert_anthropic_messages(
    system: Option<&Value>,
    messages: Vec<AnthropicMessageInput>,
) -> Vec<RichChatMessage> {
    let mut out = Vec::new();
    let sys_text = extract_text_from_value(system);
    if !sys_text.trim().is_empty() {
        out.push(RichChatMessage::simple(ChatRole::System, sys_text));
    }

    for msg in messages {
        let role = ChatRole::from_str_lossy(&msg.role);
        match msg.content {
            Value::String(s) => out.push(RichChatMessage::simple(role, s)),
            Value::Array(blocks) => {
                if role == ChatRole::User {
                    let mut text_parts = Vec::new();
                    let mut tool_results = Vec::new();
                    for blk in blocks {
                        match blk.get("type").and_then(|v| v.as_str()) {
                            Some("tool_result") => {
                                let id = blk
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_string());
                                let content = extract_text_from_value(blk.get("content"));
                                tool_results.push(RichChatMessage {
                                    role: ChatRole::Tool,
                                    content,
                                    reasoning_content: None,
                                    tool_calls: Vec::new(),
                                    tool_call_id: id,
                                    name: None,
                                });
                            }
                            _ => {
                                if let Some(t) = blk.get("text").and_then(|v| v.as_str()) {
                                    text_parts.push(t.to_string());
                                }
                            }
                        }
                    }
                    out.extend(tool_results);
                    let joined = text_parts.join("\n");
                    if !joined.is_empty() {
                        out.push(RichChatMessage::simple(ChatRole::User, joined));
                    }
                } else {
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for blk in blocks {
                        match blk.get("type").and_then(|v| v.as_str()) {
                            Some("thinking") => {
                                if let Some(t) = blk.get("thinking").and_then(|v| v.as_str()) {
                                    thinking_parts.push(t.to_string());
                                }
                            }
                            Some("tool_use") => {
                                let name = blk
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let id = blk
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_string());
                                let input = blk.get("input").cloned().unwrap_or_else(|| json!({}));
                                let arguments = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                                tool_calls.push(ChatToolCall { id, name, arguments });
                            }
                            _ => {
                                if let Some(t) = blk.get("text").and_then(|v| v.as_str()) {
                                    text_parts.push(t.to_string());
                                }
                            }
                        }
                    }
                    let reasoning = (!thinking_parts.is_empty()).then(|| thinking_parts.join("\n"));
                    out.push(RichChatMessage {
                        role,
                        content: text_parts.join(""),
                        reasoning_content: reasoning,
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
            other => out.push(RichChatMessage::simple(role, other.to_string())),
        }
    }
    out
}

pub async fn anthropic_messages(
    State(state): State<AppState>,
    Extension(RequestId(request_id)): Extension<RequestId>,
    body: Result<Json<AnthropicMessagesRequest>, JsonRejection>,
) -> Response {
    let api = Api::Messages(&request_id);
    let Json(req) = match body {
        Ok(req) => req,
        Err(rejection) => return api.rejected(rejection),
    };
    if let Some(ref id) = req.model {
        if let Err(problem) = validation::model(&state, id) {
            return api.error(problem);
        }
    }
    let lora_sel = match resolve_request_lora(
        &state,
        req.model.as_deref(),
        req.lora.as_deref(),
        req.lora_scale,
    ) {
        Ok(v) => v,
        Err(problem) => return api.error(problem),
    };
    if req.messages.is_empty() {
        return api.error(Problem::field("messages", "empty_messages", "messages cannot be empty."));
    }
    if let Err(problem) = validation::messages(&req, state.arch) {
        return api.error(problem);
    }
    let stops = req.stop_sequences.unwrap_or_default();
    if let Err(msg) = check_stop_sequences(&stops) {
        return api.error(Problem::field("stop_sequences", "invalid_stop", msg));
    }
    let sampling = match build_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        None,
        None,
        None,
        None,
        None,
        1.0,
    ) {
        Ok(params) => params,
        Err(problem) => return api.error(problem),
    };

    let effort = match req
        .thinking
        .as_ref()
        .and_then(|t| t.kind.as_deref())
    {
        Some("enabled") => ReasoningEffort::High,
        Some("disabled") => ReasoningEffort::Off,
        _ => state.default_reasoning_effort,
    };

    let choice_none = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.get("type").and_then(|t| t.as_str()))
        .map(|s| s == "none")
        .unwrap_or(false);
    let mut tools = Vec::new();
    if !choice_none {
        if let Some(items) = req.tools {
            for t in items {
                if !t.name.is_empty() {
                    tools.push(ChatToolDef {
                        name: t.name,
                        description: t.description,
                        parameters: t.input_schema,
                        strict: None,
                    });
                }
            }
        }
    }
    let tool_choice_instruction = if tools.is_empty() {
        None
    } else {
        match req
            .tool_choice
            .as_ref()
            .and_then(|v| v.get("type").and_then(|t| t.as_str()))
        {
            Some("any") => Some(
                "You must invoke one of the declared tools using `<tool_call>`.".to_string(),
            ),
            Some("tool") => req
                .tool_choice
                .as_ref()
                .and_then(|v| v.get("name").and_then(|n| n.as_str()))
                .map(|name| format!("You must invoke the `{name}` tool using `<tool_call>`.")),
            _ => None,
        }
    };

    let rich_messages = convert_anthropic_messages(req.system.as_ref(), req.messages);
    let tool_schemas = tool_schemas_map(&tools);
    let opts = OpenAiChatFormatOptions {
        add_generation_prompt: true,
        reasoning_effort: effort,
        preserve_thinking: true,
        tools,
        tool_choice_instruction,
        json_instruction: None,
    };
    let is_multi_turn = rich_messages
        .iter()
        .any(|m| matches!(m.role, ChatRole::Assistant | ChatRole::Model | ChatRole::Tool))
        || rich_messages
            .iter()
            .filter(|m| m.role == ChatRole::User)
            .count()
            >= 2;
    let first_role = rich_messages.first().map(|m| m.role);
    let prompt_text = format_for_arch(state.arch, &rich_messages, &opts);
    let preamble_bytes = detect_caller_preamble_bytes(state.arch, &prompt_text, first_role);
    let explicit_budget = req.thinking.as_ref().and_then(|t| t.budget_tokens);
    let thinking_active = match state.arch {
        ModelArch::Glimmer => effort != ReasoningEffort::Off,
        ModelArch::Qwen4 | ModelArch::Gemma4 => effort.is_enabled(),
        ModelArch::Inkling2 => false,
    };
    let submitted = submit(&state, Generation {
        prompt: prompt_text,
        images: Vec::new(),
        limit: req.max_tokens,
        min_tokens: None,
        ignore_eos: false,
        preamble_bytes,
        is_multi_turn,
        thinking_active,
        explicit_thinking_budget: explicit_budget,
        sampling,
        stops,
        chat: true,
        lora: lora_sel,
        grammar: None,
    });
    let Submitted { rx, prompt_len } = match submitted {
        Ok(job) => job,
        Err(problem) => return api.error(problem),
    };
    let req_model = req.model.unwrap_or_else(|| state.model_id.clone());
    let stream = req.stream.unwrap_or(false);
    let initially_thinking = state.arch == ModelArch::Qwen4 && effort.is_enabled();

    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let msg_id = format!("msg_loopy_{req_seq}");

    let timeout = Duration::from_secs(state.timeout_secs);
    let parser = if state.arch == ModelArch::Glimmer {
        AssistantOutputParser::new_glimmer(tool_schemas)
    } else {
        AssistantOutputParser::new(initially_thinking, tool_schemas)
    };

    if stream {
        return stream_anthropic_sse(rx, msg_id, req_model, timeout, parser, prompt_len).into_response();
    }

    collect_anthropic_json(rx, msg_id, req_model, timeout, parser, &request_id).await
}

async fn collect_anthropic_json(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    model: String,
    timeout: Duration,
    mut parser: AssistantOutputParser,
    request_id: &str,
) -> Response {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let prompt_tokens;
    let completion_tokens;
    let finish_reason;
    let stop_sequence;
    let ttft_ms;
    let decode_tok_s;

    let deadline = tokio::time::Instant::now() + timeout;

    loop {
        let ev = match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(ev)) => ev,
            Ok(None) => StreamEvent::Error(WORKER_CLOSED.into()),
            Err(_) => {
                return anthropic_error(
                    request_id,
                    StatusCode::GATEWAY_TIMEOUT,
                    "api_error",
                    "Inference request timed out.",
                );
            }
        };
        match ev {
            StreamEvent::Delta(piece) => {
                for pe in parser.push(&piece) {
                    match pe {
                        ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedEvent::ToolCall(tc) => tool_calls.push(tc),
                    }
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_tokens: _,
                completion_tokens: ct,
                ttft_ms: t,
                decode_tok_s: d,
                stop_sequence: ss,
            } => {
                for pe in parser.finish() {
                    match pe {
                        ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedEvent::ToolCall(tc) => tool_calls.push(tc),
                    }
                }
                finish_reason = fr;
                prompt_tokens = pt;
                completion_tokens = ct;
                ttft_ms = t;
                decode_tok_s = d;
                stop_sequence = ss;
                break;
            }
            StreamEvent::Error(e) => {
                return anthropic_error(request_id, StatusCode::INTERNAL_SERVER_ERROR, "api_error", e);
            }
        }
    }

    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({ "type": "thinking", "thinking": reasoning }));
    }
    if !content.is_empty() || tool_calls.is_empty() {
        blocks.push(json!({ "type": "text", "text": content }));
    }
    for tc in &tool_calls {
        let input: Value = serde_json::from_str(&tc.arguments_json).unwrap_or_else(|_| json!({}));
        blocks.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input,
        }));
    }

    let stop_reason =
        anthropic_stop_reason(finish_reason, !tool_calls.is_empty(), stop_sequence.is_some());
    let payload = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
        }
    });
    with_telemetry_headers((StatusCode::OK, Json(payload)).into_response(), ttft_ms, decode_tok_s)
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum OpenAnthropicBlock {
    Thinking,
    Text,
}

fn stream_anthropic_sse(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    model: String,
    timeout: Duration,
    mut parser: AssistantOutputParser,
    prompt_len: usize,
) -> Response {
    let (sse_tx, sse_rx) = unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let send_ev = |name: &str, data: Value| {
            let _ = sse_tx.send(Ok(Event::default().event(name).data(data.to_string())));
        };

        send_ev(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": prompt_len, "output_tokens": 0 }
                }
            }),
        );

        let mut next_index = 0usize;
        let mut open_block: Option<(usize, OpenAnthropicBlock)> = None;
        let mut emitted_tool_calls = false;

        let close_open = |open: &mut Option<(usize, OpenAnthropicBlock)>| {
            if let Some((idx, _)) = open.take() {
                send_ev(
                    "content_block_stop",
                    json!({ "type": "content_block_stop", "index": idx }),
                );
            }
        };

        let mut emit_parsed = |events: Vec<ParsedEvent>| {
            for pe in events {
                match pe {
                    ParsedEvent::ReasoningDelta(s) => {
                        if open_block.map(|(_, k)| k) != Some(OpenAnthropicBlock::Thinking) {
                            close_open(&mut open_block);
                            let idx = next_index;
                            next_index += 1;
                            send_ev(
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                }),
                            );
                            open_block = Some((idx, OpenAnthropicBlock::Thinking));
                        }
                        let idx = open_block.unwrap().0;
                        send_ev(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "thinking_delta", "thinking": s }
                            }),
                        );
                    }
                    ParsedEvent::ContentDelta(s) => {
                        if open_block.map(|(_, k)| k) != Some(OpenAnthropicBlock::Text) {
                            close_open(&mut open_block);
                            let idx = next_index;
                            next_index += 1;
                            send_ev(
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "text", "text": "" }
                                }),
                            );
                            open_block = Some((idx, OpenAnthropicBlock::Text));
                        }
                        let idx = open_block.unwrap().0;
                        send_ev(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "text_delta", "text": s }
                            }),
                        );
                    }
                    ParsedEvent::ToolCall(tc) => {
                        close_open(&mut open_block);
                        emitted_tool_calls = true;
                        let idx = next_index;
                        next_index += 1;
                        send_ev(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tc.id,
                                    "name": tc.name,
                                    "input": {}
                                }
                            }),
                        );
                        send_ev(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": tc.arguments_json
                                }
                            }),
                        );
                        send_ev(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": idx }),
                        );
                    }
                }
            }
        };

        let finish_reason;
        let completion_tokens;
        let stop_sequence;
        let deadline = tokio::time::Instant::now() + timeout;

        loop {
            let ev = match next_stream_step(&mut rx, &sse_tx, deadline).await {
                StreamStep::Event(ev) => ev,
                StreamStep::ClientGone => return,
                StreamStep::TimedOut => {
                    close_open(&mut open_block);
                    send_ev(
                        "error",
                        json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": "Inference request timed out." }
                        }),
                    );
                    return;
                }
            };
            match ev {
                StreamEvent::Delta(piece) => emit_parsed(parser.push(&piece)),
                StreamEvent::Done {
                    finish_reason: fr,
                    completion_tokens: ct,
                    stop_sequence: ss,
                    ..
                } => {
                    emit_parsed(parser.finish());
                    finish_reason = fr;
                    completion_tokens = ct;
                    stop_sequence = ss;
                    break;
                }
                StreamEvent::Error(e) => {
                    close_open(&mut open_block);
                    send_ev(
                        "error",
                        json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": e }
                        }),
                    );
                    return;
                }
            }
        }

        close_open(&mut open_block);

        if next_index == 0 {
            send_ev(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": { "type": "text", "text": "" }
                }),
            );
            send_ev(
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": 0 }),
            );
        }

        let stop_reason =
            anthropic_stop_reason(finish_reason, emitted_tool_calls, stop_sequence.is_some());
        send_ev(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_sequence,
                },
                "usage": { "output_tokens": completion_tokens }
            }),
        );
        send_ev("message_stop", json!({ "type": "message_stop" }));
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ---------------------------------------------------------------------------
// POST /v1/decide (Native 0-Decode + Zero-Re-Prefill System-2 Cascade Decision Engine)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct DecideRequest {
    pub model: Option<String>,
    /// Optional shared policy / moderation rulebook (automatically pinned in CoW Paged Radix Cache).
    pub system_policy: Option<String>,
    /// OpenAI-style chat messages (supports text and `image_url` multimodal arrays).
    pub messages: Vec<OpenAiMessageInput>,
    /// Shorthand single-turn input (string or multimodal content array) when `messages` is omitted.
    pub input: Option<Value>,
    /// Candidate decision labels (`2..=16` unique non-empty strings).
    pub labels: Vec<String>,
    /// Optional one-line criteria descriptions aligned 1:1 with `labels`.
    pub label_descriptions: Option<Vec<String>>,
    /// Softmax calibration temperature (default `1.0` = un-distorted model probabilities).
    pub temperature: Option<f32>,
    /// When `0.0 < cascade_threshold <= 1.0` (e.g. `0.85`), decisions with System-1 confidence below
    /// this threshold roll back 7 tail tokens (`0` re-prefill!) and run System-2 verification reasoning.
    pub cascade_threshold: Option<f32>,
    /// Optional label-distribution entropy threshold (in nats) that triggers System-2 cascade.
    pub cascade_max_entropy: Option<f32>,
    /// Optional minimum codebook probability mass (`0.0..=1.0`) below which System-2 cascade triggers.
    pub cascade_min_label_mass: Option<f32>,
    /// Maximum tokens generated during System-2 reasoning + verdict when cascade triggers (default `192`).
    pub cascade_max_tokens: Option<usize>,
    /// Optional hot-swappable LoRA adapter name + scale override for this decision request.
    pub lora: Option<String>,
    pub lora_scale: Option<f32>,
}

pub async fn decide_endpoint(
    State(state): State<AppState>,
    body: Result<Json<DecideRequest>, JsonRejection>,
) -> Response {
    let api = Api::OpenAi;
    let Json(req) = match body {
        Ok(req) => req,
        Err(rejection) => return api.rejected(rejection),
    };
    if let Some(ref id) = req.model {
        if let Err(problem) = validation::model(&state, id) {
            return api.error(problem);
        }
    }
    let lora_sel = match resolve_request_lora(
        &state,
        req.model.as_deref(),
        req.lora.as_deref(),
        req.lora_scale,
    ) {
        Ok(v) => v,
        Err(problem) => return api.error(problem),
    };
    if req.labels.len() < 2 || req.labels.len() > DECIDE_MAX_LABELS {
        return api.error(Problem::field(
            "labels",
            "invalid_labels",
            format!("labels must contain between 2 and {DECIDE_MAX_LABELS} options."),
        ));
    }
    let mut clean_labels: Vec<String> = Vec::with_capacity(req.labels.len());
    let mut seen_labels: HashSet<String> = HashSet::with_capacity(req.labels.len());
    for raw_l in &req.labels {
        let trimmed = raw_l.trim();
        if trimmed.is_empty() {
            return api.error(Problem::field(
                "labels",
                "invalid_labels",
                "labels cannot contain empty strings.",
            ));
        }
        if !seen_labels.insert(trimmed.to_lowercase()) {
            return api.error(Problem::field(
                "labels",
                "duplicate_labels",
                format!("duplicate label '{trimmed}' in labels."),
            ));
        }
        clean_labels.push(trimmed.to_string());
    }
    if let Some(ref descs) = req.label_descriptions {
        if descs.len() != clean_labels.len() {
            return api.error(Problem::field(
                "label_descriptions",
                "length_mismatch",
                "label_descriptions length must match labels length.",
            ));
        }
    }

    let temperature = req.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || !(0.0..=5.0).contains(&temperature) {
        return api.error(Problem::field(
            "temperature",
            "invalid_value",
            "temperature must be between 0.0 and 5.0.",
        ));
    }
    let cascade_threshold = req.cascade_threshold.unwrap_or(0.0);
    if !cascade_threshold.is_finite() || !(0.0..=1.0).contains(&cascade_threshold) {
        return api.error(Problem::field(
            "cascade_threshold",
            "invalid_value",
            "cascade_threshold must be between 0.0 and 1.0.",
        ));
    }
    let cascade_max_entropy = req.cascade_max_entropy.unwrap_or(0.0);
    if !cascade_max_entropy.is_finite() || !(0.0..=20.0).contains(&cascade_max_entropy) {
        return api.error(Problem::field(
            "cascade_max_entropy",
            "invalid_value",
            "cascade_max_entropy must be between 0.0 and 20.0.",
        ));
    }
    let cascade_min_label_mass = req.cascade_min_label_mass.unwrap_or(0.0);
    if !cascade_min_label_mass.is_finite() || !(0.0..=1.0).contains(&cascade_min_label_mass) {
        return api.error(Problem::field(
            "cascade_min_label_mass",
            "invalid_value",
            "cascade_min_label_mass must be between 0.0 and 1.0.",
        ));
    }
    let cascade_max_tokens = req.cascade_max_tokens.unwrap_or(192);

    let is_glimmer_backend = {
        #[cfg(not(target_os = "macos"))]
        {
            state.arch == ModelArch::Glimmer && matches!(state.backend, ServeBackend::Glimmer { .. })
        }
        #[cfg(target_os = "macos")]
        {
            false
        }
    };
    if !is_glimmer_backend {
        return api.error(Problem::new(
            StatusCode::BAD_REQUEST,
            "unsupported_architecture",
            "/v1/decide requires the Muse Glimmer CUDA decision runtime.",
        ));
    }

    // Build pairwise-disjoint single-token codebook candidates (`A`..`P` variants: `"A"`, `" A"`, `"\nA"`).
    let mut cand_counts = [0u32; DECIDE_MAX_LABELS];
    let mut cand_ids = [0u32; DECIDE_MAX_LABELS * DECIDE_MAX_LABEL_VARS];
    let mut used_tids: HashSet<u32> = HashSet::new();
    for k in 0..clean_labels.len() {
        let code_ch = (b'A' + k as u8) as char;
        let probes = [
            format!("{code_ch}"),
            format!(" {code_ch}"),
            format!("\n{code_ch}"),
        ];
        let mut cnt = 0usize;
        for probe in &probes {
            if cnt >= DECIDE_MAX_LABEL_VARS {
                break;
            }
            if let Ok(toks) = state.tokenizer.encode(probe, false) {
                if toks.len() == 1 && used_tids.insert(toks[0]) {
                    cand_ids[k * DECIDE_MAX_LABEL_VARS + cnt] = toks[0];
                    cnt += 1;
                }
            }
        }
        if cnt == 0 {
            return api.error(Problem::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "tokenizer_codebook_error",
                format!("Failed to resolve single-token codebook ID for option '{code_ch}'."),
            ));
        }
        cand_counts[k] = cnt as u32;
    }

    let mut raw_images: Vec<GlimmerMediaItem> = Vec::new();
    let mut simple_msgs: Vec<ChatMessage> = Vec::new();
    if let Some(ref pol) = req.system_policy {
        let p = pol.trim();
        if !p.is_empty() {
            simple_msgs.push(ChatMessage::new(ChatRole::System, p.to_string()));
        }
    }
    if !req.messages.is_empty() {
        for m in req.messages {
            let role = ChatRole::from_str_lossy(&m.role);
            let content = match extract_text_and_glimmer_images(
                m.content.as_ref(),
                role == ChatRole::User,
                &mut raw_images,
            ) {
                Ok(c) => c,
                Err(problem) => return api.error(problem),
            };
            if matches!(role, ChatRole::System | ChatRole::Developer)
                && simple_msgs
                    .first()
                    .is_some_and(|first| first.role == ChatRole::System)
            {
                if !content.trim().is_empty() {
                    simple_msgs[0].content.push_str("\n\n");
                    simple_msgs[0].content.push_str(content.trim());
                }
            } else {
                simple_msgs.push(ChatMessage::new(role, content));
            }
        }
    } else if let Some(ref inp) = req.input {
        let content = match extract_text_and_glimmer_images(Some(inp), true, &mut raw_images) {
            Ok(c) => c,
            Err(problem) => return api.error(problem),
        };
        simple_msgs.push(ChatMessage::new(ChatRole::User, content));
    } else {
        return api.error(Problem::field(
            "messages",
            "empty_messages",
            "Provide either `messages` or `input`.",
        ));
    }

    if !simple_msgs.iter().any(|m| m.role == ChatRole::User) {
        return api.error(Problem::field(
            "messages",
            "missing_user_message",
            "At least one `user` message (or `input`) is required for /v1/decide.",
        ));
    }

    // Pin the orthogonal A..P codebook rubric inside the System block so BOTH the policy rulebook
    // AND the decision rubric (~95 tokens) are cached once in the 16-token Sub-Page CoW Radix Cache
    // and never re-prefilled across user requests!
    let max_code = (b'A' + (clean_labels.len() as u8 - 1)) as char;
    let mut rubric = String::from(
        "[Decision Rubric]\nClassify each user submission into exactly one of the following options:\n",
    );
    for (i, lab) in clean_labels.iter().enumerate() {
        let code = (b'A' + i as u8) as char;
        if let Some(desc) = req
            .label_descriptions
            .as_ref()
            .and_then(|d| d.get(i))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            rubric.push_str(&format!("{code}: {lab} — {desc}\n"));
        } else {
            rubric.push_str(&format!("{code}: {lab}\n"));
        }
    }
    rubric.push_str(&format!(
        "\nIn your final `to=user` response, start the very first character with ONLY the single capital letter code (A-{max_code}) of the chosen option, optionally followed by ` | ` and a concise audit reason if explanation is needed."
    ));
    if simple_msgs
        .first()
        .is_some_and(|m| matches!(m.role, ChatRole::System | ChatRole::Developer))
    {
        if !simple_msgs[0].content.is_empty() {
            simple_msgs[0].content.push_str("\n\n");
        }
        simple_msgs[0].content.push_str(&rubric);
    } else {
        simple_msgs.insert(0, ChatMessage::new(ChatRole::System, rubric));
    }

    let base_prompt = loopy_gguf::format_glimmer_chat_with(
        &simple_msgs,
        loopy_gguf::ChatFormatOptions::default(),
        8,
        Some(&crate::glimmer::utc_date_today()),
    );
    let sys_end_byte = base_prompt
        .find("<|eot|>")
        .map(|pos| pos + "<|eot|>".len());

    let (mut prompt_tokens, glimmer_images, shared_sys_tokens) = match tokenize_prompt_with_glimmer_images(
        &state,
        &base_prompt,
        raw_images,
        sys_end_byte,
    ) {
        Ok(v) => v,
        Err(problem) => return api.error(problem),
    };

    let open_self_toks = match state.tokenizer.encode(" to=self<|message|>", false) {
        Ok(t) if !t.is_empty() => t,
        _ => {
            return api.error(Problem::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "tokenize_error",
                "Failed to encode Glimmer self-channel opener.",
            ));
        }
    };
    let close_user_toks = match state
        .tokenizer
        .encode("<|eom|><|start|>assistant to=user<|message|>", false)
    {
        Ok(t) if !t.is_empty() => t,
        _ => {
            return api.error(Problem::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "tokenize_error",
                "Failed to encode Glimmer decision fast-forward suffix.",
            ));
        }
    };
    let open_self_msg_token = *open_self_toks.last().expect("checked non-empty");
    let rollback_tokens = 1 + close_user_toks.len();
    prompt_tokens.extend_from_slice(&open_self_toks);
    prompt_tokens.extend_from_slice(&close_user_toks);

    let prompt_len = prompt_tokens.len();
    if prompt_len + 4 >= state.ctx_size {
        return api.error(Problem::new(
            StatusCode::BAD_REQUEST,
            "context_length_exceeded",
            format!(
                "Decision prompt has {prompt_len} tokens, exceeding --ctx-size={}.",
                state.ctx_size
            ),
        ));
    }

    let radix_anchor = (shared_sys_tokens / 16) * 16;
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    let (stream_tx, _stream_rx_keepalive) = unbounded_channel();

    let job = InferenceJob {
        prompt_tokens,
        glimmer_images,
        max_tokens: cascade_max_tokens.max(1),
        min_tokens: 0,
        ignore_eos: false,
        min_prefix_reuse_tokens: 0,
        thinking_budget: None,
        think_close_tokens: Vec::new(),
        think_close_tag_id: None,
        sampling: SamplingParams::default(),
        stop_sequences: Vec::new(),
        preserve_special_tags: true,
        lora: lora_sel,
        grammar: None,
        decision: Some(DecisionJobSpec {
            labels: clean_labels.clone(),
            cand_counts,
            cand_ids,
            temperature,
            radix_anchor,
            rollback_tokens,
            open_self_msg_token,
            cascade_threshold,
            cascade_max_entropy,
            cascade_min_label_mass,
            cascade_max_tokens,
            reply_tx,
        }),
        tx: stream_tx,
    };

    if let Err(err) = dispatch_job(&state.backend, &state.metrics, job, state.max_queue) {
        let problem = match err {
            DispatchError::Full => Problem::new(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_exceeded",
                format!("Server queue full (--max-queue={}).", state.max_queue),
            ),
            DispatchError::Unavailable(msg) => {
                Problem::new(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", msg)
            }
        };
        return api.error(problem);
    }

    let timeout = Duration::from_secs(state.timeout_secs);
    let result = match tokio::time::timeout(timeout, reply_rx).await {
        Ok(Ok(Ok(payload))) => payload,
        Ok(Ok(Err(engine_err))) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "engine_error",
                engine_err,
            );
        }
        Ok(Err(_)) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "engine_error",
                WORKER_CLOSED,
            );
        }
        Err(_) => {
            return openai_error(
                StatusCode::GATEWAY_TIMEOUT,
                "timeout_error",
                "request_timeout",
                "Decision request timed out.",
            );
        }
    };
    drop(_stream_rx_keepalive);

    let req_model = req.model.unwrap_or_else(|| state.model_id.clone());
    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let dec_id = format!("dec-loopy-{req_seq}");
    let created = unix_timestamp();

    let mut prob_map = serde_json::Map::with_capacity(clean_labels.len());
    let mut raw_prob_map = serde_json::Map::with_capacity(clean_labels.len());
    for (i, lab) in clean_labels.iter().enumerate() {
        let np = result.norm_probs.get(i).copied().unwrap_or(0.0);
        let rp = result.raw_probs.get(i).copied().unwrap_or(0.0);
        prob_map.insert(lab.clone(), json!((np as f64 * 1e6).round() / 1e6));
        raw_prob_map.insert(lab.clone(), json!((rp as f64 * 1e6).round() / 1e6));
    }
    let chosen_idx = result.decision_index.min(clean_labels.len() - 1);
    let chosen_code = ((b'A' + chosen_idx as u8) as char).to_string();
    let s1_idx = result.system1_index.min(clean_labels.len() - 1);
    let prefilled_tokens = result.prompt_tokens.saturating_sub(result.cached_tokens);

    let payload = json!({
        "id": dec_id,
        "object": "decision",
        "created": created,
        "model": req_model,
        "decision": clean_labels[chosen_idx],
        "decision_index": chosen_idx,
        "decision_code": chosen_code,
        "confidence": (result.confidence as f64 * 1e6).round() / 1e6,
        "probabilities": Value::Object(prob_map),
        "raw_probabilities": Value::Object(raw_prob_map),
        "calibration": {
            "label_mass": (result.label_mass as f64 * 1e6).round() / 1e6,
            "label_entropy": (result.label_entropy as f64 * 1e6).round() / 1e6,
            "vocab_entropy": (result.vocab_entropy as f64 * 1e6).round() / 1e6,
            "top_vocab_token": result.top_vocab_token,
            "top_vocab_prob": (result.top_vocab_prob as f64 * 1e6).round() / 1e6,
            "system1_decision": clean_labels[s1_idx],
            "system1_confidence": (result.system1_confidence as f64 * 1e6).round() / 1e6,
            "system2_parsed": result.system2_parsed,
        },
        "tier": result.tier,
        "system2_reasoning": result.system2_reasoning,
        "system2_rationale": result.system2_rationale,
        "latency_ms": (result.latency_ms * 100.0).round() / 100.0,
        "system1_latency_ms": (result.system1_latency_ms * 100.0).round() / 100.0,
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "cached_tokens": result.cached_tokens,
            "prefilled_tokens": prefilled_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        }
    });

    with_telemetry_headers(
        (StatusCode::OK, Json(payload)).into_response(),
        result.system1_latency_ms,
        0.0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::mpsc::UnboundedSender;

    type Job = (UnboundedSender<StreamEvent>, Response);

    fn parser() -> AssistantOutputParser {
        AssistantOutputParser::new(false, HashMap::new())
    }

    /// One streaming response of each kind, with the sender the worker would hold.
    fn streaming_responses(timeout: Duration) -> Vec<(&'static str, Job)> {
        let (chat_tx, chat_rx) = unbounded_channel();
        let chat = stream_openai_chat_sse(
            chat_rx,
            "chatcmpl-1".into(),
            0,
            "m".into(),
            true,
            timeout,
            parser(),
        );
        let (cmpl_tx, cmpl_rx) = unbounded_channel();
        let cmpl = stream_completions_sse(cmpl_rx, "cmpl-1".into(), 0, "m".into(), true, timeout);
        let (ant_tx, ant_rx) = unbounded_channel();
        let ant = stream_anthropic_sse(ant_rx, "msg_1".into(), "m".into(), timeout, parser(), 3);
        vec![
            ("chat", (chat_tx, chat)),
            ("completions", (cmpl_tx, cmpl)),
            ("anthropic", (ant_tx, ant)),
        ]
    }

    fn done_event() -> StreamEvent {
        StreamEvent::Done {
            finish_reason: StopReason::Stop,
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 2,
            ttft_ms: 1.0,
            decode_tok_s: 1.0,
            stop_sequence: None,
        }
    }

    /// The worker checks `tx.is_closed()` to decide whether to keep generating. This waits
    /// for that to turn true.
    async fn assert_job_cancelled(name: &str, tx: &UnboundedSender<StreamEvent>) {
        let closed = tokio::time::timeout(Duration::from_secs(5), tx.closed()).await;
        assert!(closed.is_ok(), "{name}: the job was not cancelled");
        assert!(tx.is_closed(), "{name}");
    }

    #[tokio::test]
    async fn dropped_stream_cancels_the_job_while_idle() {
        // The request timeout is far away, so only the disconnect can end the job.
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(3600)) {
            tokio::task::yield_now().await;
            assert!(!tx.is_closed(), "{name}: cancelled before the client left");
            // No event is in flight. The client goes away during prefill.
            drop(resp);
            assert_job_cancelled(name, &tx).await;
        }
    }

    #[tokio::test]
    async fn dropped_stream_cancels_the_job_mid_generation() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(3600)) {
            tx.send(StreamEvent::Delta("hello".into())).unwrap();
            tokio::task::yield_now().await;
            assert!(!tx.is_closed(), "{name}: cancelled before the client left");
            drop(resp);
            // More tokens arrive after the client is gone.
            let _ = tx.send(StreamEvent::Delta(" world".into()));
            assert_job_cancelled(name, &tx).await;
        }
    }

    #[tokio::test]
    async fn timed_out_stream_cancels_the_job() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_millis(50)) {
            assert_job_cancelled(name, &tx).await;
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&body);
            assert!(text.contains("timed out"), "{name}: {text}");
        }
    }

    #[tokio::test]
    async fn interrupted_workers_never_report_success() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(2)) {
            tx.send(StreamEvent::Delta("partial".into())).unwrap();
            drop(tx);
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.contains(WORKER_CLOSED), "{name}: {text}");
            assert!(!text.contains("message_stop") && !text.contains(r#""finish_reason":"stop""#));
        }
        let (tx, rx) = unbounded_channel();
        drop(tx);
        let resp = collect_openai_chat_json(rx, "id".into(), 0, "model".into(),
            Duration::from_secs(2), parser()).await;
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let (tx, rx) = unbounded_channel();
        drop(tx);
        let resp = collect_anthropic_json(rx, "id".into(), "model".into(),
            Duration::from_secs(2), parser(), "req").await;
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[tokio::test]
    async fn stream_usage_matches_the_protocol() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(2)) {
            tx.send(StreamEvent::Delta("hi".into())).unwrap();
            tx.send(done_event()).unwrap();
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&bytes);
            let frames: Vec<Value> = text.lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|s| *s != "[DONE]")
                .map(|s| serde_json::from_str(s).unwrap()).collect();
            if name == "anthropic" {
                assert_eq!(frames[0]["message"]["usage"]["input_tokens"], 3);
                assert_eq!(frames[frames.len()-2]["usage"]["output_tokens"], 2);
                assert_eq!(frames.last().unwrap()["type"], "message_stop");
            } else {
                let (usage, rest) = frames.split_last().unwrap();
                assert!(rest.iter().all(|frame| frame.get("usage") == Some(&Value::Null)));
                assert_eq!(rest.last().unwrap()["choices"][0]["finish_reason"], "stop");
                assert_eq!(usage["choices"], json!([]));
                assert_eq!(usage["usage"]["total_tokens"], 5);
                assert!(text.trim_end().ends_with("data: [DONE]"));
            }
        }
    }

    #[tokio::test]
    async fn stream_with_a_live_client_runs_to_the_end() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(3600)) {
            tx.send(StreamEvent::Delta("hello".into())).unwrap();
            tx.send(StreamEvent::Delta(" world".into())).unwrap();
            tx.send(done_event()).unwrap();
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&body);
            assert!(text.contains("hello") && text.contains(" world"), "{name}: {text}");
            let end = if name == "anthropic" { "message_stop" } else { "[DONE]" };
            assert!(text.contains(end), "{name}: {text}");
        }
    }

    #[tokio::test]
    async fn closing_the_tcp_connection_cancels_the_job() {
        use axum::routing::get;

        // Each request hands the test the sender a worker would hold.
        let (job_tx, mut job_rx) = unbounded_channel::<UnboundedSender<StreamEvent>>();
        let app = axum::Router::new().route(
            "/stream",
            get(move || {
                let job_tx = job_tx.clone();
                async move {
                    let (tx, rx) = unbounded_channel();
                    tx.send(StreamEvent::Delta("first".into())).unwrap();
                    job_tx.send(tx).unwrap();
                    stream_openai_chat_sse(
                        rx,
                        "chatcmpl-1".into(),
                        0,
                        "m".into(),
                        false,
                        Duration::from_secs(3600),
                        parser(),
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(b"GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();
        // Read until the first token arrives, so the response is streaming.
        let mut seen = String::new();
        let mut buf = [0u8; 1024];
        while !seen.contains("first") {
            let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
                .await
                .expect("no data from the server")
                .unwrap();
            assert!(n > 0, "server closed the stream early: {seen}");
            seen.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let tx = job_rx.recv().await.unwrap();
        assert!(!tx.is_closed());

        // The client hangs up without reading the rest.
        drop(stream);
        assert_job_cancelled("tcp", &tx).await;
        server.abort();
    }

    #[test]
    fn stop_sequence_limits() {
        let n = |count: usize| (0..count).map(|i| format!("s{i}")).collect::<Vec<_>>();
        assert!(check_stop_sequences(&[]).is_ok());
        assert!(check_stop_sequences(&n(super::super::parser::MAX_STOP_SEQUENCES)).is_ok());
        assert!(check_stop_sequences(&n(super::super::parser::MAX_STOP_SEQUENCES + 1)).is_err());
        assert!(check_stop_sequences(&n(100_000)).is_err());
        let max = super::super::parser::MAX_STOP_SEQUENCE_BYTES;
        assert!(check_stop_sequences(&["x".repeat(max)]).is_ok());
        assert!(check_stop_sequences(&["x".repeat(max + 1)]).is_err());
    }
}
