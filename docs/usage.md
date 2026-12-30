# Glimmer-Apex Usage Guide (`v0.7.0`)

[Quickstart](../README.md#quickstart) · [Models](#models-and-licences) · [Serving Muse Glimmer 1.5](#serving-muse-glimmer-15-30b) · [CLI Flags](#key-cli-flags--environment-variables) · [Docker](#docker) · [Python Clients](#python-clients) · [Troubleshooting](#troubleshooting)

## Models and licences

`glimmer-apex` (`loopy`) ships no model weights. `loopy pull` downloads each built-in **Meta Muse Glimmer 1.5 (30B)** alias from its [pinned Hugging Face revision](../crates/loopy-cli/src/models.rs) with SHA-256 verification.

| Alias | Also accepted | Hugging Face repo | File | Recommended GPU Tier |
| --- | --- | --- | --- | --- |
| `glimmer-1.5-30b-nvfp4` | `glimmer-nvfp4`, `muse-glimmer-1.5-30b-nvfp4` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `Muse-Glimmer-1.5-30B-NVFP4.gguf` | **Blackwell `sm_120a` (`32 GB–96 GB`: RTX 5090 / RTX PRO 6000)** direct QAT `mxf4nvf4` |
| `glimmer-1.5-30b-dflash-nvfp4` | `glimmer-dflash-nvfp4`, `dflash-glimmer-nvfp4` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` | Paired `DFlash-2` drafter for `NVFP4` (`23`-node `M=24` silicon-calibrated tree + `SamLookup`) |
| `glimmer-1.5-30b` | `glimmer`, `glimmer-1.5-30b-q4_k`, `muse-glimmer-1.5-30b` | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | **`24 GB–96 GB` (`sm_80 / 86 / 89 / 90`: RTX 3090 / 4090 / L40S / A800 / H800)** `G256 W4A8` |
| `glimmer-1.5-30b-dflash` | `glimmer-dflash`, `dflash-glimmer-q4_k` | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | Paired `DFlash-2` drafter for `INT4-Q4_K` (`15`-node `M=16` tree + `SamLookup`) |
| `glimmer-1.5-30b-iq3_m` | `glimmer-iq3_m`, `glimmer-16g` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf` | **`16 GB` GPUs (RTX A4000 / 4060 Ti 16G / 4080)** mixed-precision `G64` (`487K` `NF4` KV!) |
| `glimmer-1.5-30b-mmproj` | `glimmer-mmproj` | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | `50`-layer `1.95B` BF16 FA2 Vision & Video encoder (`0 GiB` idle VRAM with `--vision-dynamic`!) |

Each model has its own license terms (Meta Muse Glimmer 1.5 is Apache-2.0). Read the model card before redistributing weights.

## Downloads

Run `loopy models` to see download sizes and cache status, or `loopy models --json` for exact paths.

- The cache defaults to `~/.cache/loopy/models`. Set `LOOPY_MODELS_DIR` in both the download and inference shells to move it.
- Built-in downloads verify file size, GGUF header, and SHA-256 digest automatically. For custom files, use `loopy pull hf://owner/repo/file.gguf --sha256 <digest>`.

## Serving Muse Glimmer 1.5 (30B)

### 1. Blackwell (`RTX 5090 32 GB` / `RTX PRO 6000 96 GB`, `sm_120a`) — Direct Official QAT `NVFP4` + `21.44M` `NVFP4` KV Pool

```sh
loopy pull glimmer-nvfp4 && loopy pull glimmer-dflash-nvfp4

# Standard high-speed serving (M=24 calibrated tree + 6-Warp Intra-CTA Split-K + SamLookup + DSpark Ragged Spec):
loopy serve glimmer-nvfp4 --ctx-size 262144 --parallel 64 --host 0.0.0.0 --port 8000

# Maximum physical KV Mega-Pool (21,437,696 physical Global KV tokens on RTX PRO 6000 96 GB!):
loopy serve glimmer-nvfp4 --kv-type nvfp4 --mega-pool --parallel 80 --ctx-size 1048576 --host 0.0.0.0 --port 8000
```

### 2. Ada / Hopper / Ampere (`24 GB – 80 GB`: `RTX 3090 / 4090 / L40S / A800 / H800`) — `INT4-Q4_K` + `--vision-dynamic`

```sh
loopy pull glimmer-1.5-30b && loopy pull glimmer-dflash && loopy pull glimmer-mmproj

# 48 GB–80 GB GPUs with zero-idle-VRAM on-demand 50-layer ViT (--vision-dynamic) & Tier-2 Host DRAM KV cache:
loopy serve glimmer-1.5-30b \
  --mmproj glimmer-mmproj --vision-dynamic \
  --kv-bits 8 --mega-pool --kv-host-cache-gib 16 \
  --parallel 64 --ctx-size 262144 --host 0.0.0.0 --port 8000

# Single 24 GB RTX 4090 / 3090 — full 1,048,576 (1M) physical context + ViT-50 + 16 slots in 22.46 GiB!
loopy serve glimmer-1.5-30b --mmproj glimmer-mmproj --kv-bits 4 --parallel 16 --ctx-size 1048576 --host 0.0.0.0 --port 8000

# Dual 24 GB GPUs (2x RTX 4090 / 3090) — Zero-NCCL Event-Driven CUDA TP=2 (--tp 2, works without P2P BAR):
loopy serve glimmer-1.5-30b --mmproj glimmer-mmproj --tp 2 --kv-bits 8 --parallel 64 --ctx-size 1048576 --host 0.0.0.0 --port 8000
```

### 3. `16 GB` GPUs (`RTX A4000 / 4060 Ti 16G`) & Dedicated `0-Decode` Multimodal Decision Engine (`POST /v1/decide`)

```sh
# 16 GB GPU (487K NF4_64 KV tokens in < 15.8 GiB VRAM):
loopy pull glimmer-iq3_m
loopy serve glimmer-iq3_m --kv-bits 4 --parallel 8 --ctx-size 262144 --host 0.0.0.0 --port 8000

# Dedicated 0-Decode Multimodal & Flash-Frame Video Decision Mega-Pool (--spec off --mega-pool):
loopy serve glimmer-1.5-30b --mmproj glimmer-mmproj --spec off --mega-pool --kv-bits 4 --parallel 96 --port 8000
```

When the matching `dflash-Muse-Glimmer-1.5-30B-*.gguf` drafter is placed in the same models directory (or passed via `--assistant`), `loopy` loads `DFlash-2` speculative tree decoding automatically (`23`-node `M=24` silicon-calibrated tree on `NVFP4`, `15`-node `M=16` tree on `INT4-Q4_K`, paired with `O(1)` `SamLookup`). See [`README.md`](../README.md) and [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](ARCHITECTURE_AND_BENCHMARKS.md) for full `16 GB–96 GB` GPU benchmarks.

## Key CLI Flags & Environment Variables

| Flag / Env Var | Values | Purpose |
| --- | --- | --- |
| `--kv-type <TYPE>` | `fp16` \| `fp8` \| `nf4` \| `nvfp4` | 13-layer Paged Global KV format (`nvfp4` unlocks **`21.44M`** physical KV tokens on 96 GB!) |
| `--kv-bits <BITS>` | `4` \| `8` \| `16` | Shorthand Global KV precision (`4` = `NF4_64`, `8` = `FP8 E4M3`, `16` = `FP16`) |
| `--mega-pool` | boolean | Auto-size shared paged Global KV pool to fill remaining free GPU VRAM via `cudaMemGetInfo` |
| `--kv-host-cache-gib <GiB>` | float/int *(alias `--kv-host-cache-gb`)* | Enable Tier-2 pinned host DRAM radix KV spill & async DMA promotion (`17.1×` faster evicted TTFT) |
| `--mmproj <PATH>` | GGUF alias or path | Attach `50`-layer `1.95B` BF16 FlashAttention-2 Vision & Zero-FFmpeg MP4/GIF Video encoder |
| `--vision-dynamic` | boolean | Stream ViT-50 on demand (`0 GiB` idle GPU VRAM for text, `206.7 ms` first-image TTFT, auto-reclaimed) |
| `--assistant <PATH>` | GGUF alias or path | Explicit `DFlash-2` drafter override (auto-discovered by default when cached alongside target) |
| `--tp <N>` | `1` \| `2` | Zero-NCCL event-driven CUDA `TP=2` across dual GPUs (works over cross-NUMA PCIe without P2P BAR) |
| `--parallel <N>` | `1..128` | Max concurrent request slots (`DSpark` ragged speculative batching auto-scales up to `C=80`) |
| `--cvec <PATH[:SCALE]>` | GGUF control vector | Apply Strata-compatible 51-layer orthogonal activation steering vector (`Strata standard-v1` verified) |
| `--lora <ID=PATH>` | repeatable adapter | Load hot-swappable / heterogeneous intra-batch Multi-LoRA adapters (`0.0 ms` per-request routing) |
| `LOOPY_GLIMMER_THINK_RESERVE` | integer (default `64`) | Output tokens reserved after `to=self` reasoning so tight `max_tokens` budgets never clip final answers |

## Terminal and browser

```sh
loopy inspect glimmer-1.5-30b
loopy run glimmer-1.5-30b --chat --system "Keep answers concise."
printf 'Explain GQA attention in one sentence.\n' | loopy run glimmer-1.5-30b --chat-template
```

`loopy serve` includes a built-in zero-dependency Web UI at `http://127.0.0.1:8000` (pass `--no-ui` for headless API gateways). See [View the chat screen](web_ui.png) and [`docs/api.md`](api.md) for full HTTP routes.

## Python clients

Install `python -m pip install openai` or `python -m pip install anthropic`:

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key=os.getenv("LOOPY_API_KEY") or "not-needed",
)
reply = client.chat.completions.create(
    model="Muse-Glimmer-1.5-30B-Apex",
    messages=[{"role": "user", "content": "Write a lock-free ring buffer in Rust."}],
    temperature=0.0,
    max_tokens=256,
)
print(reply.choices[0].message.content)
```

```python
import os
from anthropic import Anthropic

client = Anthropic(
    base_url="http://127.0.0.1:8000",
    api_key=os.getenv("LOOPY_API_KEY") or "not-needed",
)
reply = client.messages.create(
    model="Muse-Glimmer-1.5-30B-Apex",
    messages=[{"role": "user", "content": "Summarize why SWA + Global NoPE scales to 1M tokens."}],
    max_tokens=128,
)
for block in reply.content:
    if block.type == "text":
        print(block.text)
```

## Docker

Run the prebuilt multi-arch runtime container (`sm_80,86,89,90,120a`) directly from GitHub Container Registry (`ghcr.io/fjlmcm/glimmer-apex:latest`), or use [`docker-compose.yml`](../docker-compose.yml):

```sh
# 1. Direct Docker / Hugging Face Jobs one-liner (auto-pulls pinned GGUFs into ./models):
mkdir -p ./models
docker run --gpus all -p 8000:8000 -v ./models:/models \
  -e LOOPY_PULL_MODELS="glimmer-nvfp4,glimmer-dflash-nvfp4" \
  ghcr.io/fjlmcm/glimmer-apex:latest \
  serve glimmer-nvfp4 --kv-type nvfp4 --mega-pool --ctx-size 262144 --host 0.0.0.0 --port 8000

# 2. Docker Compose (defaults to glimmer-1.5-30b at 262,144 context on 127.0.0.1:8000):
LOOPY_PULL_MODELS="glimmer-1.5-30b,glimmer-dflash" docker compose up glimmer-apex

# 3. Fast local Docker build (~10s from SHA-256 verified GitHub Release binary, or BUILD_MODE=source for full nvcc compile):
docker build --build-arg BUILD_MODE=prebuilt -t glimmer-apex .
```

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Model missing | Check `loopy models --json`, then run `loopy pull <alias>` or pass an absolute `.gguf` path. |
| Hugging Face returns 401 or 403 | Verify model access on Hugging Face and set `HF_TOKEN` in the download shell. |
| Server returns 401 | Pass `Authorization: Bearer <LOOPY_API_KEY>` or `x-api-key` matching `--api-key` / `LOOPY_API_KEY`. |
| Server returns 429 | Request queue is full; increase `--max-queue` (default `64`) or `--parallel`. |
| Out of memory | Pass `--vision-dynamic` (saves `~2.1 GiB` idle ViT VRAM), `--kv-bits 4` / `--kv-type nvfp4`, or use `glimmer-iq3_m` on 16 GB GPUs. |
| Port in use | Start with `--port 9090` and update the client base URL. |
