# Loopy usage guide

[Quickstart](../README.md#quickstart) · [Models](#models-and-licences) · [Docker](#docker) · [API](#api) · [Troubleshooting](#troubleshooting)

## Models and licences

`loopy` ships no model weights. `loopy pull` downloads each built-in alias from its [pinned Hugging Face revision](../crates/loopy-cli/src/models.rs).

| Alias | Also accepted | Hugging Face repo | File |
| --- | --- | --- | --- |
| `glimmer-1.5-30b` | `glimmer`, `glimmer-1.5-30b-q4_k`, `muse-glimmer-1.5-30b` | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| `glimmer-1.5-30b-dflash` | `glimmer-dflash`, `dflash-glimmer-q4_k` | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| `glimmer-1.5-30b-nvfp4` | `glimmer-nvfp4`, `muse-glimmer-1.5-30b-nvfp4` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `Muse-Glimmer-1.5-30B-NVFP4.gguf` |
| `glimmer-1.5-30b-dflash-nvfp4` | `glimmer-dflash-nvfp4`, `dflash-glimmer-nvfp4` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` |
| `glimmer-1.5-30b-iq3_m` | `glimmer-iq3_m`, `glimmer-16g` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf` |
| `glimmer-1.5-30b-mmproj` | `glimmer-mmproj` | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` |
| `qwen4-35b` | `qwen4`, `qwen4-35b-a3b`, `qwen4-35b-q4_k_m` | [bartowski/Qwen4-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) | `Qwen4-35B-A3B-Q4_K_M.gguf` |
| `gemma4-26b` | `gemma4`, `gemma4-26b-q4_0` | [google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) | `gemma-4-26B_q4_0-it.gguf` |
| `gemma4-26b-q2k` | `gemma4-q2k` | [bartowski/google_gemma-4-26B-A4B-it-GGUF](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF) | `google_gemma-4-26B-A4B-it-Q2_K.gguf` |
| `gemma4-26b-mtp` | `gemma4-mtp` | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | `MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf` |
| `inkling2-mini` | `inkling2`, `inkling2-mini-nvfp4` | [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | `Inkling-2-Mini-NVFP4.gguf` |
| `inkling2-mini-base` | `inkling2-base`, `inkling2-mini-base-q4_k_m` | [bartowski/Inkling-2-Mini-Base-GGUF](https://huggingface.co/bartowski/Inkling-2-Mini-Base-GGUF) | `Inkling-2-Mini-Base-Q4_K_M.gguf` |
| `inkling2-mini-dspark` | `inkling2-dspark`, `dspark-inkling2` | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `dspark-Inkling-2-Mini-Q8_0.gguf` |

Each model has its own terms. Read the model card before using or redistributing weights.

## Downloads

Run `loopy models` to see download sizes and cache status. Use `loopy models --json` for exact paths. Preview a download with `loopy pull gemma4-26b --dry-run`.

- For gated weights, sign in to Hugging Face and accept the terms on the [Gemma model page](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf). Set `HF_TOKEN` in the shell that runs `loopy pull`.
- The cache defaults to `~/.cache/loopy/models`. Set `LOOPY_MODELS_DIR` in both the download and inference shells to move it. A one-time `pull --dir` changes only the download destination.
- Built-in downloads use pinned revisions. Loopy checks file size, the GGUF header and SHA-256 on download. For a custom file, use `loopy pull hf://owner/repo/file.gguf --sha256 <digest>` or supply an HTTPS URL. Use `--force` to replace a cached file.
- Some models also build a packed weight cache under `~/.cache/loopy/packs`. Pass `--no-pack` to read the original GGUF without building that cache.

### Inkling 2

Use Mini for chat. On CUDA, add DSpark to accelerate single-user decode.

```sh
loopy pull inkling2-mini
loopy pull inkling2-mini-dspark
loopy serve inkling2-mini --assistant inkling2-mini-dspark --spec mtp
```

For multiple users, try `loopy serve inkling2-mini --parallel 8`. On Apple Silicon, use `loopy run inkling2-mini --chat`. The Metal server currently supports Gemma only.

Mini Base is a pretrained model for text completion. The built-in alias downloads Q4_K_M. The [RTX 5090 benchmarks](../BENCHMARKS.md#inkling-2-cuda-update-on-rtx-5090) use a different NVFP4 file. For the separate Mac MLX runner, see [Inkling 2 Mini Base on Apple Silicon](../scripts/inkling2_base_mlx/README.md).

```sh
loopy pull inkling2-mini-base
loopy run inkling2-mini-base -p "The opening paragraph of the novel"
```

### Muse Glimmer 1.5

Muse Glimmer 1.5 (30B) is the primary target of `glimmer-apex` and runs across `16 GB–96 GB` NVIDIA GPUs in both `loopy serve` (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and native `0-decode` `POST /v1/decide`) and `loopy run`.

```sh
# Blackwell (RTX 5090 / RTX PRO 6000 sm_120a) — direct official QAT NVFP4 + DFlash-2:
loopy pull glimmer-nvfp4 && loopy pull glimmer-dflash-nvfp4
loopy serve glimmer-nvfp4 --ctx-size 262144 --host 0.0.0.0 --port 8000

# 24 GB–96 GB GPUs (RTX 3090 / 4090 / L40S / A100 / H100 / H200) — INT4-Q4_K + DFlash-2:
loopy pull glimmer-1.5-30b && loopy pull glimmer-dflash
loopy serve glimmer-1.5-30b --ctx-size 262144 --host 0.0.0.0 --port 8000
```

When the matching `dflash-Muse-Glimmer-1.5-30B-*.gguf` drafter is placed in the same models directory (or passed via `--assistant`), `loopy` loads DFlash-2 speculative tree decoding automatically (`47`-node tree on `NVFP4`, `15`-node tree on `INT4-Q4_K`). Pass `--mmproj glimmer-mmproj` (or pull `glimmer-mmproj` into the same directory) to enable the 50-layer ViT vision/video encoder. See [`README.md`](../README.md) and [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](ARCHITECTURE_AND_BENCHMARKS.md) for full `16 GB–96 GB` GPU benchmarks.

### Gemma and Qwen

With `gemma4-26b` already downloaded, run `loopy pull gemma4-26b-mtp` and then `loopy run gemma4-26b --assistant gemma4-26b-mtp --chat`. The server uses a single request slot with the Gemma assistant.

Qwen4 uses its built-in draft head by default. On CUDA, `loopy run` and `loopy bench` also accept a DFlash2 drafter directory or `.safetensors` file through `--assistant`. `loopy serve qwen4-35b` uses the built-in draft head without `--assistant`. The [Mac mini benchmarks](../BENCHMARKS.md) use a smaller IQ2_XS file than the built-in Qwen4 alias.

## Terminal and browser

```sh
loopy inspect gemma4-26b
loopy run gemma4-26b --chat --system "Keep answers short."
loopy run gemma4-26b --chat-template --prompt-file question.txt --max-tokens 128
printf 'Explain gravity in one sentence.\n' | loopy run gemma4-26b --chat-template
```

Use one input at a time. In interactive chat, `/reset` clears the conversation and `/exit` quits. The older `-m` and `--model` forms still work for both `run` and `serve`.

In the browser, Enter sends a message and Shift+Enter adds a line. **History** lists conversations saved in this browser for this server address. Use **Export** to download the current chat as Markdown. **Settings** controls the system prompt, sampling and output limit. The browser saves chats and preferences locally. The API key lasts for the tab's session and stays out of copied examples.

[View the chat screen](web_ui.png)

## API

Run `loopy serve gemma4-26b --parallel 1` and open the **API** tab for examples with the active model and port. Select **Test API** to send a short request. To run without the web UI, add `--no-ui`.

See the [HTTP API reference](api.md) for routes, request bodies, streaming events and errors. Use `GET /v1/models` to find the loaded ID and its aliases. The default ID is the filename without `.gguf`.

### Authentication and network access

Local requests need no key by default. If you set `LOOPY_API_KEY` or pass `--api-key`, clients must send `Authorization: Bearer <key>` or `x-api-key: <key>` to `/v1/*` and `/metrics`. Enter the same key in **Chat > Settings**. SDK examples read the key from the client shell and use a placeholder for local servers without authentication.

The default address is `127.0.0.1:8080`. Use `--port 9090` to change the port. Set a key before using `--host 0.0.0.0`. Loopy warns but still starts if you omit it. The built-in UI needs no CORS setting. For a separate browser app, pass `--cors-origin https://app.example.com`.

### Python clients

Install the SDK you use with `python -m pip install openai` or `python -m pip install anthropic`. These examples assume the quickstart server.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key=os.getenv("LOOPY_API_KEY") or "not-needed",
)
reply = client.chat.completions.create(
    model="gemma4-26b",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
    max_tokens=128,
)
print(reply.choices[0].message.content)
```

```python
import os
from anthropic import Anthropic

client = Anthropic(
    base_url="http://127.0.0.1:8080",
    api_key=os.getenv("LOOPY_API_KEY") or "not-needed",
)
reply = client.messages.create(
    model="gemma4-26b",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
    max_tokens=128,
)
for block in reply.content:
    if block.type == "text":
        print(block.text)
```

## Docker

Run the prebuilt CUDA 13.0 runtime container (`sm_80,86,89,90,120a`) directly from GitHub Container Registry (`ghcr.io/fjlmcm/glimmer-apex:latest`), or use the [Compose file](../docker-compose.yml) from the repository root on a Linux host with NVIDIA Container Toolkit:

```sh
# 1. Direct Docker / Hugging Face Jobs one-liner (auto-pulls pinned GGUFs into ./models):
mkdir -p ./models
docker run --gpus all -p 8000:8000 -v ./models:/models \
  -e LOOPY_PULL_MODELS="glimmer-nvfp4,glimmer-dflash-nvfp4" \
  ghcr.io/fjlmcm/glimmer-apex:latest \
  serve glimmer-nvfp4 --ctx-size 262144 --host 0.0.0.0 --port 8000

# 2. Docker Compose (defaults to glimmer-1.5-30b at 262,144 context on 127.0.0.1:8000):
LOOPY_PULL_MODELS="glimmer-1.5-30b,glimmer-dflash" docker compose up glimmer-apex

# 3. Fast local Docker build (~10s from SHA-256 verified GitHub Release binary, or BUILD_MODE=source for full nvcc compile):
docker build --build-arg BUILD_MODE=prebuilt -t glimmer-apex .
```

Compose mounts `./models` at `/models` and publishes `127.0.0.1:8000`. Set `LOOPY_HOST_MODELS_DIR` or `LOOPY_PORT` to change these, and set `LOOPY_API_KEY` before setting `LOOPY_PUBLISH_ADDR=0.0.0.0`. Use `LOOPY_CTX_SIZE` to adjust context size and `LOOPY_CUDA_ARCHS` (comma- or semicolon-separated, e.g. `90;120a`) when building from source.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Model missing | Check `loopy models --json`, then pull the name or pass an absolute path. |
| Hugging Face returns 401 or 403 | Check the account's model access and `HF_TOKEN` in the download shell. |
| Server returns 401 | Check `LOOPY_API_KEY` in the client shell or enter the key in Chat settings. |
| Server returns 429 | Wait for an active request to finish. Use `--max-queue` to change the queue limit. |
| Out of memory | Try `--parallel 1`, reduce `--ctx-size` or use a smaller model. |
| Prompt exceeds context | Shorten the conversation or reduce the output token limit. |
| Qwen4 reports `one-dispatch HC wait overran` on Metal | Restart with `LOOPY_QWEN4_HC_FUSE=0 loopy run qwen4-35b --chat`. This uses two GPU dispatches and avoids the wait. |
| Port in use | Start with `--port 9090` and use the new URL in your client. |

For benchmark flags, run `loopy bench --help`. Use `loopy compare` for llama.cpp comparisons or `loopy reference` for high-precision Qwen4 and Inkling 2 checks.
