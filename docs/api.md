# Glimmer-Apex HTTP API Reference (`v0.7.0`)

[Quickstart](../README.md#quickstart) · [Usage Guide](usage.md) · [Multimodal Vision & Zero-FFmpeg Video](#multimodal-vision--zero-ffmpeg-video) · [Native `0-Decode` Decision Engine (`POST /v1/decide`)](#native-0-decode-multimodal-decision-engine-post-v1decide) · [Streaming](#streaming) · [Errors](#errors)

One `loopy serve` process serves **Meta Muse Glimmer 1.5 (30B)** across both general text/multimodal generation (`POST /v1/chat/completions`, `POST /v1/messages`) and native `0-decode` calibrated decision making (`POST /v1/decide`) simultaneously. Use `http://127.0.0.1:8000/v1` as the OpenAI base URL and `http://127.0.0.1:8000` for Anthropic (`deploy_local_gpu.sh` and Docker bind `8000`; bare `loopy serve` without `--port` defaults to `8080`). Send JSON with `Content-Type: application/json`.

## Routes

| Method and path | Purpose |
| --- | --- |
| `GET /v1/models` & `GET /v1/models/{id}` | List the loaded primary model ID, accepted aliases, and active Multi-LoRA adapter IDs |
| `POST /v1/chat/completions` | OpenAI Chat Completions (text, `image_url`, zero-FFmpeg `video_url` MP4/MOV/WebM/GIF, `video_frames`, native Meta ATEM tool-calling, `to=self` reasoning tiers, GPU token-bitmask `json_schema`) |
| `POST /v1/completions` | Raw text completion (supports `min_tokens`, `ignore_eos`, GPU L2 sampling, and concurrent batching) |
| `POST /v1/messages` | Anthropic Messages API (including native `type: "image"` blocks, `thinking` blocks, and tools) |
| **`POST /v1/decide`** | **Native `0-Decode` 30B Multimodal & Flash-Frame Video Decision Engine: orthogonal `A..P` single-token codebook, `202,048`-vocab L2 `LogSumExp` & Shannon entropy calibration, and `< 1 µs` System-2 `to=self` rollback cascade** |
| `GET /v1/status` | Inspect context size, physical Global KV pool capacity (`FP8` / `NF4_64` / `NVFP4`), Tier-2 host cache hits, throughput, and active slots |
| `GET /metrics` | Prometheus metrics (TTFT/TPOT histograms, KV page occupancy, speculative acceptance, decision QPS) |
| `GET /health` & `GET /v1/health` | Model, backend, `vision: true/false`, `vision_dynamic`, and readiness state (`InferMesh` & OpenAI compatible) |
| `GET /ready` | Readiness probe (`200` when ready, `503` while draining) |

When authentication is enabled (`LOOPY_API_KEY` or `--api-key`), send `Authorization: Bearer <key>` or `x-api-key: <key>` to `/v1/*` and `/metrics`.

## Chat Completions, Native ATEM Tools, Reasoning & GPU JSON Schema

```json
{
  "model": "Muse-Glimmer-1.5-30B-Apex",
  "messages": [{"role": "user", "content": "Implement an O(1) LRU cache in Python."}],
  "temperature": 0.0,
  "max_completion_tokens": 512
}
```

### Defaults, Sampling & `v0.7.0` 4-Suite Evaluation Fields

| Field | Default | Behavior |
| --- | --- | --- |
| `max_tokens` / `max_completion_tokens` | `2048` | Positive output limit; when `to=self` reasoning is active, `LOOPY_GLIMMER_THINK_RESERVE` (default `64`) reserves budget so `to=user` answers are never clipped |
| `min_tokens` & `ignore_eos` | `0` / `false` | Suppress EOS/EOT tokens on GPU & host until `min_tokens` are emitted (`club-3090` fixed-budget matrix compatible) |
| `temperature` | `0` | Greedy by default (`100%` cold deterministic via zero-atomic Split-KV); `temp > 0` runs in-kernel GPU tree sampling (`347.7 tok/s` @ `t=0.7` on PRO 6000) |
| `top_p` / `top_k` / `min_p` | `0.95` / `64` / `0` | Executed directly inside GPU L2 (`192 B` D2H instead of `38.8 MB` host logit transfers) |
| `presence_penalty` / `frequency_penalty` / `repetition_penalty` | `0` / `0` / `1.0` | Supported across single-stream and `C=1..128` batching |
| `reasoning_effort` | `medium` / model default | Accepts `off`, `low`, `medium`, `high`, `xhigh` (`enable_thinking: true/false` also supported); reasoning streams in `delta.reasoning_content` / `message.reasoning_content` |
| `response_format` | unconstrained | Pass `{"type": "json_schema", "json_schema": {...}}` for **`100%` schema-valid** GPU `VocabByteTrie` token-bitmask enforcement (`~3.6%` overhead at `C=32`) |
| `tools` & `tool_choice` | none | Formatted into Meta's native **ATEM XML** (`<atem:function_calls><atem:invoke ...>`) and streamed/parsed back into standard OpenAI `tool_calls` / Anthropic `tool_use` (`100%` `OpenEvals / Pi` verified at `262K`) |

### Response Accounting & Telemetry Headers

- `usage` reports `prompt_tokens`, `completion_tokens`, `total_tokens`, plus `usage.prompt_tokens_details.cached_tokens` and `usage.cached_tokens` (`truetok` 16-token Sub-Page CoW Radix & Tier-2 Host DRAM cache hits).
- Non-streaming responses emit `x-loopy-ttft-ms` and `x-loopy-decode-tok-s`.
- When multiple `--lora <id=path>` adapters are loaded, pass `"model": "<adapter_id>"` per request for `0.0 ms` heterogeneous intra-batch Multi-LoRA routing.

## Multimodal Vision & Zero-FFmpeg Video

When started with `--mmproj glimmer-mmproj` (or `--mmproj glimmer-mmproj --vision-dynamic` for **`0 GiB` idle GPU VRAM**), `glimmer-apex` encodes `1..9+` images and temporal video tubelets natively in pure Rust + BF16 Tensor-Core FlashAttention-2 (`50`-layer `1.95B` ViT, zero Python, zero external `ffmpeg` dependency required for native MP4/MOV/GIF/PNG/JPEG/WebP):

```json
{
  "model": "Muse-Glimmer-1.5-30B-Apex",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,<BASE64_MP4>"}, "fps": 1.0, "max_frames": 8},
        {"type": "text", "text": "List every scene transition and visible banner code in order."}
      ]
    }
  ],
  "temperature": 0.0,
  "max_tokens": 256
}
```

Static `image_url` parts, pre-extracted `{"type": "video_frames", "frames": [...]}`, and Anthropic `{"type": "image", "source": {"type": "base64", ...}}` blocks are all supported.

## Native `0-Decode` Multimodal Decision Engine (`POST /v1/decide`)

`POST /v1/decide` fast-forwards past `to=self` directly to the final `to=user` token, evaluates an orthogonal single-token `A..P` codebook (`2..=16` labels) with exact `202,048`-vocab `LogSumExp` and Shannon entropy $H_{\text{vocab}}$ in **0 decode steps** (`554,040 decisions/h` short-prompt on PRO 6000; `206,971/h` with `4.6K` policy + ViT on 4090 48G; `10,288 videos/h` MP4 flash-frame moderation on 5090), and escalates uncertain gray-zone items into `to=self` System-2 reasoning via a **`< 1 µs` zero-re-prefill 7-token rollback**:

```json
{
  "system_policy": "Classify each upload as SAFE, SPAM, or TROJAN_BANNER.",
  "input": "Audit this user submission.",
  "images": ["data:image/png;base64,<BASE64_PNG>"],
  "labels": ["SAFE", "SPAM", "TROJAN_BANNER"],
  "cascade_threshold": 0.90,
  "cascade_max_tokens": 160
}
```

Response body:

```json
{
  "decision": "TROJAN_BANNER",
  "confidence": 0.9941,
  "probabilities": {"SAFE": 0.0021, "SPAM": 0.0038, "TROJAN_BANNER": 0.9941},
  "calibration": {"label_mass": 0.9964, "vocab_entropy": 0.0412, "escalated": false},
  "usage": {"prompt_tokens": 4589, "cached_tokens": 4544, "completion_tokens": 0}
}
```

## Streaming

- **OpenAI SSE**: Set `"stream": true` (and optional `"stream_options": {"include_usage": true}`). Stream terminates with `data: [DONE]`.
- **Anthropic SSE**: Standard `message_start`, `content_block_start`, `content_block_delta` (`text_delta` / `thinking_delta` / `input_json_delta`), `message_delta`, and `message_stop` events.

## Errors

| HTTP | Meaning |
| --- | --- |
| `400` | Invalid JSON, media payload, missing `--mmproj` on visual requests, or prompt exceeding `--ctx-size` |
| `401` | Missing or invalid API key |
| `404` / `405` | Unknown model/LoRA ID or HTTP route |
| `413` / `415` | Payload exceeds body limit or missing `application/json` |
| `429` | Request queue full (`--max-queue`, default `64`) |
| `500` / `503` | Engine error or graceful drain in progress |
| `504` | Request exceeded `--timeout-secs` (default `300`) |
