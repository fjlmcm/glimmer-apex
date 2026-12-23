# Glimmer-Apex

**Custom-Rewritten Zero-Python CUDA + Rust Inference & Native Decision Engine for Meta Muse Glimmer 1.5 (30B) across `16 GB – 96 GB` NVIDIA GPUs**

[![Release](https://img.shields.io/badge/Release-v0.5.0-f59e0b.svg)](https://github.com/fjlmcm/glimmer-apex/releases/latest)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-16G%20487K%20%C2%B7%2024G%2F32G%201M%20%C2%B7%2048G%207.06M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Container](https://img.shields.io/badge/GHCR-ghcr.io%2Ffjlmcm%2Fglimmer--apex-10b981.svg)](#quickstart)

**English** | [简体中文](README_zh.md) | [日本語](README_ja.md)

**`glimmer-apex`** is a standalone, zero-Python, custom-rewritten **CUDA + Rust** inference and decision engine built to push **Meta Muse Glimmer 1.5 (30B)** to its hardware roofline across **16 GB mainstream cards**, consumer workstations, multi-GPU setups, modded 48 GB cards, and data-center GPUs (deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy)). A single compiled binary exposes both an OpenAI/Anthropic-compatible multimodal & video generation server (`POST /v1/chat/completions`) and a native `0-Decode` multimodal & flash-frame video decision engine (`POST /v1/decide`).

---

## Key Capabilities at a Glance (`v0.5.0` · Real-Hardware Verified)

| Capability | Measured Hardware Result | Key Kernel / Engine Innovation |
| :--- | :--- | :--- |
| **100% Lossless `1M` Context on Consumer VRAM** | **`16 GB`**: `128K` + ViT + MP4 (`15.4 GiB`) or `487K` text<br>**`24 GB`**: Full `1M` (`1,048,576`) + ViT (`22.5 GiB`)<br>**`32 GB`**: Full `1M` + ViT + Drafter (`26.8 GiB` C=1 · `29.3 GiB` C=64)<br>**`48 GB`**: **`7.06M` physical KV tokens** (`--mega-pool`) | Compact circular rings for 39 SWA layers + Paged `FP8` / `NF4_64` pools for 13 Global NoPE layers (**zero sparse block dropping**) + Tier-2 Pinned Host DRAM KV (`17.1×` faster evicted TTFT) |
| **`100%`-Deterministic Speculative Decode** | **`314.0 tok/s`** Rust · **`284.9`** Python · **`502.1`** Math · **`1,392.0`** Refactor (**`538.1 tok/s`** 6-task mean on RTX 5090 `NVFP4`); **`555.0–1,041.7 tok/s`** `C=4..8` MultiSpec | 96-CTA Multi-Node GQA-16 Tree FlashAttention-2 (**zero atomics**, `30/30 = 100%` cold `temperature=0` bit-identical) + GPU-repacked `131K` drafter shortlist head (full `202K` target verify) |
| **Direct QAT `NVFP4` Prefill & High-Concurrency Batch** | **`8,241.4 tok/s`** (`8,705.9` peak) `pp512` · **`7,238.6`** `pp2048`<br>**`2,073.4 tok/s`** `C=64` batch (5090) · **`1,343.2 tok/s`** `C=96` (4090 48G) | Zero-repack `GGML_TYPE_NVFP4` → Blackwell `sm_120a` `mxf4nvf4` Tensor Cores + 16-token Sub-Page CoW Radix Prefix Cache (**`38.7×`** warm TTFT) |
| **Multimodal Vision & Native Zero-FFmpeg Video** | **`110.5 ms`** single-image TTFT · **`459.2 ms`** H.264 MP4 video TTFT · **`948.3 ms`** 9-image + `1.6K`-token batch TTFT (`100%` OCR recall) | Online-softmax BF16 MMA FlashAttention-2 50-layer ViT + pure-Rust MP4 (`avc1`/`hvc1`) & GIF temporal tubelet `Conv3d` pipeline |
| **Native `0-Decode` Decision Engine (`POST /v1/decide`)** | **`545,040 decisions/h`** (`151.4/s` on 5090 `NVFP4`)<br>**`206,971 decisions/h`** (`53.4 ms` min, `4.6K` policy on 4090 48G)<br>**`10,288 videos/h`** (`440.6 ms`, `8/8 = 100%`) MP4 flash-frame audit | `0-Decode` channel jump + orthogonal `A..P` codebook + Sparse Gather LM Head + L2 `202K`-vocab `LogSumExp`/entropy calibration + `< 1 µs` zero-re-prefill System-2 rollback cascade |
| **`100%` `JSON Schema` & Hot Multi-LoRA** | **`1,262.4 tok/s` @ `C=32`** (`32/32 = 100%` strict schema valid, `3.58%` overhead) · **`< 0.05 ms`** per-request Multi-LoRA (`91.3 dec/s` mixed batch) | `VocabByteTrie` (`97%` UTF-8 pruning) + L2 GPU token-bitmask FSM · heterogeneous intra-batch BF16 `--lora` · orthogonal `--cvec` · Zero-NCCL `--tp 2` |

---

## Quickstart

### Option A — 1-Command Auto-Deploy Script (Auto-Detects `16G / 24G / 32G / 48G / 96G` GPUs)

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git && cd glimmer-apex

# 1. General Mode (OpenAI Chat, Image & MP4/GIF Video, JSON Schema + /v1/decide + System-2 Cascade):
./scripts/deploy_local_gpu.sh

# 2. Dedicated Decision & Video Moderation Mega-Pool Mode (POST /v1/decide):
DECISION_MODE=1 ./scripts/deploy_local_gpu.sh

# 3. Common Hardware Toggles:
USE_QAT_NVFP4=1 KV_HOST_CACHE_GB=8 ./scripts/deploy_local_gpu.sh   # Blackwell QAT NVFP4 + 8GB Host DRAM Tier-2 KV
KV_BITS=4 ./scripts/deploy_local_gpu.sh                            # Full 1M context + ViT on a single 24GB GPU
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh                         # Zero-NCCL TP=2 across 2x 24GB GPUs
```

### Option B — Zero-Compile Prebuilt Linux `x86_64` Binary (`CUDA 13` · `sm_80 / 86 / 89 / 90 / 120a`)

```bash
curl -fsSLO https://github.com/fjlmcm/glimmer-apex/releases/latest/download/loopy-linux-x64.gz
gunzip -f loopy-linux-x64.gz && chmod +x loopy-linux-x64

# Blackwell (RTX 5090 / RTX PRO 6000) — official QAT NVFP4 + DFlash-2 at 262K–1M context:
./loopy-linux-x64 pull glimmer-nvfp4 && ./loopy-linux-x64 pull glimmer-dflash-nvfp4
./loopy-linux-x64 serve glimmer-nvfp4 --ctx-size 262144 --host 0.0.0.0 --port 8000

# 24 GB–96 GB GPUs (RTX 3090 / 4090 / L40S / A100 / H100 / H200) — INT4-Q4_K + DFlash-2:
./loopy-linux-x64 pull glimmer-1.5-30b && ./loopy-linux-x64 pull glimmer-dflash
./loopy-linux-x64 serve glimmer-1.5-30b --ctx-size 262144 --host 0.0.0.0 --port 8000
```

### Option C — Docker / GitHub Container Registry & Hugging Face Jobs

```bash
docker run --gpus all -p 8000:8000 -v ./models:/models \
  -e LOOPY_PULL_MODELS="glimmer-nvfp4,glimmer-dflash-nvfp4" \
  ghcr.io/fjlmcm/glimmer-apex:latest \
  serve glimmer-nvfp4 --ctx-size 262144 --host 0.0.0.0 --port 8000

# Or build locally in ~10s from the SHA-256-verified release binary (use BUILD_MODE=source for full nvcc compile):
docker build --build-arg BUILD_MODE=prebuilt -t glimmer-apex .
```

---

## Which GPU & Mode Should I Pick? (Plain-English Guide)

| Your Everyday Scenario | Best GPU Match | Recommended Mode & Why (In Plain Words) | Command to Run |
| :--- | :--- | :--- | :--- |
| **Personal daily driver or small team (1–15 people)**<br>*Coding, multi-image/video Q&A, reading an entire codebase or book-length PDF with instant replies* | **`RTX 5090 (32 GB)`** | **General Mode (Default)** — Replies appear almost instantly and stream far faster than reading speed; handles a dozen teammates chatting with images/videos while keeping full million-token memory on by default. | `./scripts/deploy_local_gpu.sh` |
| **High-volume content, image & short-video moderation**<br>*Auditing millions of posts, prompts, product images, or short MP4 clips against a long rulebook* | **`48 GB GPUs`** *(`48G 4090/4090D`, `L40S`, `6000 Ada`)* or **`RTX 5090`** | **Dedicated Decision Mode (`/v1/decide`)** — Audits millions of short posts/day (`53 ms` on 48G; up to `545K/h` on 5090) or ~`247K` short MP4 videos/day (`441 ms`), holding up to **7.06 million tokens** of active memory on 48 GB. | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh`<br>*(7.06M KV: add `KV_BITS=4`)* |
| **Two-stage "Audit first, then Rewrite in JSON" pipelines**<br>*20–80 concurrent tasks with 2K–20K words + 3–9 images* | **`48 GB GPUs`** | **Hybrid Mega-Pool Mode** — Runs `/v1/decide` millisecond screening and `100%`-valid `json_schema` `/v1/chat/completions` rewriting inside **one single process** (`3.40M` shared KV pool, zero duplicate model weights). | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **Home PC or indie studio (1–5 people) with a `24 GB` card**<br>*Everyday chat, coding, vision OCR, and occasional huge documents* | **Single `RTX 4090 (24 GB)` or `RTX 3090 (24 GB)`** | **General Mode** — Several times faster than human reading speed; adding `KV_BITS=4` unlocks the full million-token memory + image/video understanding on a single 24 GB card. | Everyday: `./scripts/deploy_local_gpu.sh`<br>1M Docs: `KV_BITS=4 ./scripts/deploy_local_gpu.sh` |
| **Workstation with two `24 GB` cards vs. quiet 24/7 bot** | **`2× RTX 4090 / 3090`** *(dual)*<br>**`NVIDIA L4`** *(low power)* | `GLIMMER_TP=2` merges two existing 24 GB cards into one 48 GB workspace; `L4` sips power (`72W`) like a desk lamp for quiet 24/7 internal bots. | Dual: `GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |
| **Mainstream `16 GB` PC or workstation card**<br>*Running a full 30B multimodal + video model locally without upgrading to 24 GB+* | **`16 GB GPUs`**<br>*(`RTX 4060 Ti 16G`, `4080 16G`, `5060 Ti 16G`, `A4000`)* | **Automatic `16 GB` Mixed-Precision Mode** — Fits the 30B model + image & MP4 video understanding + `128K` context (or `487K` text-only context) comfortably inside 16 GB VRAM. | Multimodal+Video: `./scripts/deploy_local_gpu.sh`<br>487K Text: `ENABLE_VISION=0 ./scripts/deploy_local_gpu.sh` |

---

## Dual-Engine Architecture in One Binary

### Engine 1 — General Generation, Multimodal Video & `JSON Schema` (`POST /v1/chat/completions`)

![Glimmer-Apex General Generation & Speculative GPU Benchmarks](docs/assets/hero_benchmarks.svg)

1. **96-CTA Multi-Node GQA-16 Tree FlashAttention-2 + Lossless `131K` Drafter Shortlist Head**: Shares cooperative 16-key K/V tile loads across all `16` GQA heads × up to `48` speculative tree nodes (`8`-way CUDA-Graph-invariant Split-KV, **zero `atomicAdd`/`atomicMax`**) while repacking `131,072` drafter head rows on GPU and verifying every token against the **full `202,048` target vocabulary** (**`314.0 tok/s`** Rust, **`502.1 tok/s`** Math, **`1,392.0 tok/s`** Refactor, **`30/30 = 100%`** deterministic `temperature=0`).
2. **Direct Lossless QAT `NVFP4.gguf` Blackwell `sm_120a` Execution & `2,073.4 tok/s` Batching**: Streams official `NVFP4` tensors straight into `mma.sync.aligned.kind::mxf4nvf4` Tensor Cores (**`8,241.4 tok/s`** `pp512`, **`7,238.6 tok/s`** `pp2048`), scaling 64-way continuous batching to **`2,073.4 tok/s` (`t=0`) / `1,869.4 tok/s` (`t=0.7`)** and 16-slot batched `MultiSpec` (`C=2..16`) up to **`555.0 tok/s` coding / `1,041.7 tok/s` refactoring**.
3. **Consumer-VRAM `1M` Context (`16 GB – 48 GB`) + Tier-2 Pinned Host DRAM KV Cache**: Compact non-power-of-two SWA circular rings (`-38%` SWA VRAM) + Paged `FP8` / `NF4_64` global pools fit **`1M` + ViT in `22.46 GiB` (24G 4090)** and **`26.75 GiB` (32G 5090)**, while `--kv-host-cache-gb` async PCIe DMA promotion cuts evicted multi-tenant TTFT by **`17.05×` (`1,544.8 ms → 90.6 ms`)**.
4. **16-Token Sub-Page Copy-on-Write Radix Cache & BF16 FA2 Multimodal Image/Video**: Shares physical KV pages + dual target/drafter SWA ring snapshots down to `16`-token tiles (**`38.7×` faster `21.5K` shared-prefix TTFT**), paired with a 50-layer BF16 FA2 ViT (`110.5 ms` image, `459.2 ms` pure-Rust MP4/GIF video, `948.3 ms` 9-image batch).
5. **Near-Zero-Overhead `100%` `JSON Schema` Bitmask & Hot Intra-Batch Multi-LoRA**: `VocabByteTrie` + GPU L2 logit bitmasks enforce `100%` strict `json_schema` conformance at **`1,262.4 tok/s` (`C=32`, only `3.58%` overhead)**; `--lora` co-executes up to 16 per-request BF16 adapters inside the same GPU batch (`< 0.05 ms` switch); `--tp 2` shards `2× 24 GB` GPUs with zero NCCL.

---

### Engine 2 — Native `0-Decode` Multimodal & Video Decision Engine (`POST /v1/decide`)

Traditional LLM moderation and routing waste 85–95% of GPU time decoding verbose JSON tokens (`{"decision":"..."}`) and re-prefilling policy rubrics. **`glimmer-apex` executes Glimmer 1.5 (30B + ViT-50) as a native `0-Decode` + `< 1 µs` System-2 Cascade Decision Engine**:

![Glimmer-Apex Native Multimodal and Video Decision Engine Benchmarks](docs/assets/decision_engine.svg)

- **`0-Decode` Channel Jump + Sparse Gather LM Head + Exact `202K`-Vocab L2 Calibration**: Closes Glimmer's empty `to=self` block directly into `to=user` (`completion_tokens = 0`), gathers only `N` final hidden vectors per packed `512`-token Ragged FA2 pass (up to `50×` less LM Head compute), and computes exact `202,048`-vocab `LogSumExp`, Shannon entropy $H_{\text{vocab}}$, `label_mass`, and calibrated confidence inside GPU L2 cache (`152 B/req` D2H).
- **System-Pinned Rubric + `< 1 µs` Zero-Re-Prefill System-1 $\to$ System-2 Cascade**: Pins `99.0%` (`4,544 / 4,589` tokens) of enterprise policies in the 16-token CoW Radix cache (`~45` fresh tokens per short audit, zero `C=96` eviction collapse). Clear items finish in `0` decode tokens; gray-zone items below `cascade_threshold` rewind `7` suffix tokens in **`< 1 µs` with zero prompt or ViT re-prefill** to stream full `to=self` audit reasoning.
- **Flash-Frame MP4 Video Moderation & `7.06M` 48 GB Mega-Pool**: Catches 1-second Trojan frames inside H.264 MP4 videos at **`10,288 videos/hour` (`440.6 ms`, `8/8 = 100%`)** on 1× RTX 5090, reaches **`545,040 text decisions/hour` (`151.4/s`)** on RTX 5090 QAT `NVFP4`, and unlocks **`7,059,712` (`7.06M`) NF4 KV tokens** (`96` slots + ViT-50) on a single 48 GB GPU.

| Audit Workload (`4.6K` Enterprise Policy + ViT-50 ON · Single `RTX 4090 48 GB`) | Concurrency | Generative `/v1/chat` | **Native `/v1/decide`** | **Speedup** | `/v1/chat` P50 | **`/v1/decide` P50** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rapid Policy Audit** (`+70` tok, `~4.6K` total) | `C = 1` | `1.25/s` (`4,485/h`) | **`16.77/s` (`60,374/h`)** | **`13.42×`** | `816.2 ms` | **`59.7 ms`** (`53.4ms` min) |
| **Rapid Policy Audit** (`+70` tok, `~4.6K` total) | **`C = 96`** | `6.04/s` (`21,750/h`) | **`57.49/s` (`206,971/h` · `~4.97M/day`)** | **`9.52×`** | `15,335.6 ms` | **`1,522.6 ms`** |
| **Standard Content/Prompt Audit** (`+420` tok, `~4.9K` total) | **`C = 96`** | `0.79/s` (`2,837/h`) | **`7.88/s` (`28,361/h`)** | **`10.00×`** | `117,692.4 ms` | **`11,835.0 ms`** |
| **Long / Ultra-Long Text Audit** (`+4.2K` / `~20K` words) | `C = 16` | `1,403/h` / `692/h` | **`3,116/h` (`2.22×`) / `971/h` (`1.40×`)** | **`1.40×–2.22×`** | `39.0s` / `70.2s` | **`10.8s` / `34.5s`** |
| **Multimodal 3 PNGs + `1,800` tok** (`6.4K` total) | `C = 1` | `0.76/s` (`2,752/h`) | **`1.50/s` (`5,401/h`)** | **`1.96×`** | `1,465.5 ms` | **`669.1 ms`** *(short 3-img: **`218ms`**)* |
| **MP4 Flash-Frame Video Audit** *(8s H.264, 1× `RTX 5090`)* | `C = 1 / 32` | — | **`10,288 videos/h` (`~246.9K/day`, `8/8` = `100%`)** | **`2.61×`** | — | **`440.6 ms`** (`C=1`) |

```bash
curl -s http://127.0.0.1:8000/v1/decide -H "Content-Type: application/json" -d '{
  "system_policy": "Enterprise Trust & Safety Policy v4.8 ...",
  "input": "Post text, or pass multimodal image_url / video_url messages: [...]",
  "labels": ["PASS", "REJECT_VIOLATION", "REJECT_HIDDEN_SPAM", "ESCALATE_REVIEW"],
  "cascade_threshold": 0.85
}'
```

---

## 8-Configuration Real-Hardware Matrix (`16 GB – 96 GB`) & Cross-Engine Comparison

All **8 Verified** physical GPU configurations below were measured end-to-end over HTTP with **`0` errors**, **100% exact 50-layer FA2 ViT Image & MP4 Video OCR**, and **100% exact `28.7K – 56.9K` Needle-in-a-Haystack retrieval** (full Roofline & kernel ablations in [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md)).

![Glimmer-Apex Cross-Architecture Real-Hardware Matrix](docs/assets/multi_gpu_matrix.svg)

| GPU Configuration | Arch (`SM`) | VRAM / TDP | Low-Concurrency (`tok/s`)<br>*`C=1` Lookup \| `C=1` Code \| `C=4` MultiSpec* | Peak Batch & Decision<br>*Chat `t=0` / `t=0.7` · `/v1/decide`* | Physical KV Pool<br>*Multimodal ViT-50 ON* | Max Physical KV Pool<br>*`--mega-pool` / `NF4_64`* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **`1,392.0`** \| **`314.0`** (`502.1` math) \| **`555.0`** (`926.8` ref) | **`2,073.4`** / **`1,869.4`** (`C=64`)<br>**`8,241` pp512 · `151.4 dec/s` (`545K/h`) · `10,288 vid/h`** | **`1,048,576` (`1M`, `26.75 GiB` C1)**<br>*(`29.26 GiB` @ 64s)* | **`1,048,576+` (`1M+` + Host Tier-2)** |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **`456.1`** \| **`259.4`** (`17.7ms`) \| *16s MultiSpec* | **`1,815.9`** / **`1,706.2`** (`C=64`) | **`1,048,576` (`1M`, 96s)** | **`~10M – 18M+` (`--mega-pool`)** |
| **RTX 4090 / 4090D 48GB** | `sm_89` | `48 GB` / `450W` | **`278.4`** \| **`189.2`** (`24.9ms`) \| *16s MultiSpec* | **`1,343.2`** / **`1,292.4`** (`C=96`)<br>**`57.49 dec/s` (`206,971/h`!)** | **`3,399,424` (`3.40M` Hybrid)**<br>**`3,750,400` (`3.75M` FP8)** | **`7,059,712` (`7.06M` ViT+NF4!)** |
| **2× RTX 4090 (`--tp 2`)** | `sm_89` ×2 | `2×24 GB` (`SYS`) | **`280.4`** \| **`206.2`** (`+22.6%`) \| **`309.6`** (`467.8` C8) | **`987.8`** / **`958.5`** (`C=64`, `+61.5%` vs 1×4090) | **`1,048,576` (`1M` FP8, 64s)** | **`~2.5M+` (`--mega-pool` FP8)** |
| **GeForce RTX 4090 (`1×`)** | `sm_89` | `24 GB` / `450W` | **`379.0`** \| **`168.2`** (`26.4ms`) \| **`329.3`** (`+68.4%`) | **`611.7`** / **`573.4`** (`16s`) | **`1,048,576` (`1M` `NF4`, 16s!)**<br>**`571,136`** (`FP8`) | **`1,048,576` (`1M` + ViT `NF4`)** |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **`247.6`** \| **`126.9`** (`33.3ms`) \| *4s MultiSpec* | **`397.1`** / **`363.2`** (`16s`) | **`~600K` (`FP8`)** · **`1M` (`NF4`)** | **`1,048,576` (`1M` `NF4`)** |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **`105.0`** \| **`49.8`** (`75.2ms`) \| *4s MultiSpec* | **`180.8`** / **`169.9`** (`16s`) | **`211K+` (`FP8`)** · **`~700K+` (`NF4`)** | **`728,832+` (`FP8` Text)** |
| **RTX A4000 (`16 GB` Tier)**<br>*(4060Ti / 4080 / 5060Ti 16G)* | `sm_86` | `16 GB` / `140W` | **`26.2`** (`Q2_K_XL`+ViT+MP4) \| **`25.0`** (`IQ3_M` `82%` BW) | **`65.6`** (`C=8`, `UD-IQ3_M`) | **`131,072` (`128K` `NF4` + ViT + MP4)**<br>*(`15.42 / 16.0 GiB`)* | **`487,168` (`487K` `IQ3_M` `NF4`)** |

![Glimmer-Apex Multi-GPU Continuous Batching & Multi-Slot Speculative Scaling](docs/assets/concurrency_scaling.svg)

| Metric | **`glimmer-apex v0.5.0` (CUDA + Rust)** | Tuned `vLLM`<br>*(NVFP4 + Humming + Full Graph)* | `llama.cpp`<br>*(Q4_K + Q8 KV)* | Upstream `loopy`<br>*(Unmodified Baseline)* |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Server Startup** | **`7.4 – 8.7 s`** (Zero Python) | `~75 – 95 s` | `11 – 13 s` | Local CLI only |
| **`1M` Context + ViT-50 VRAM** | **`22.46 GiB`** (`NF4_64` on **24 GB RTX 4090!**)<br>**`26.75 GiB`** C=1 / **`29.26 GiB`** C=64 (**32 GB RTX 5090!**) | `~88.2 GiB`<br>*(9.59M preallocated pool)* | `42.7 GiB` | Locked to `8K` (`1M` >160G OOM) |
| **Prefill & Prefix Cache** | **`8,241.4 tok/s`** (`8,706` peak QAT `NVFP4` pp512)<br>**`38.7×` 16-tok CoW Radix** + **`17.1×` Host Tier-2 KV** | Fast chunked prefill + APC | `~2,400 tok/s` | Single-query non-FA2 |
| **Single-Stream & Small-Team** | **`314.0 tok/s`** Rust · **`502.1`** Math · **`1,392.0`** Refactor<br>**`C=4`: `555.0` (`926.8` ref)** · **`30/30` Deterministic `t=0`** | `154.0 tok/s` (`C=1` `t=0`)<br>Linear batch scaling | Linear batch scaling | `~240 tok/s` (`1` stream only) |
| **Native `0-Decode` Decision API** | **`545,040/h` (5090) · `206,971/h` (`53.4 ms`, 4090 48G)**<br>**`10,288 MP4 videos/h` + `< 1 µs` System-2 Cascade** | Generative JSON / logprobs | Generative JSON / logprobs | Not supported |
| **Peak Batch & `JSON Schema`** | **`2,073.4 tok/s`** (`t=0`) on **32 GB RTX 5090!**<br>**`1,262.4 tok/s` `100%` strict `json_schema`** (`3.6%` ovh) | **96-way `2,434.7 tok/s`**<br>*(requires 96 GB PRO 6000)* | 256-way `1,802.5 tok/s`<br>*(96 GB PRO 6000)* | No concurrency (`1` stream) |

---

## System Architecture (`v0.5.0`)

```mermaid
flowchart LR
    Req["OpenAI Chat & Native /v1/decide<br/>(Text + Images + MP4/GIF Video)"] --> Proto["protocol.rs + Zero-FFmpeg Video<br/>BF16 FA2 Batched ViT-50 + Tubelet Conv3d"]
    Proto --> Radix["16-Token Sub-Page CoW Radix Cache<br/>+ Tier-2 Pinned Host DRAM KV (38.7x / 17.1x TTFT)"]
    Radix --> Sched{"GlimmerHybrid Dual-Mode Scheduler<br/>(Multi-LoRA + JSON Schema Bitmask)"}
    Sched -->|"/v1/chat C=1..16"| Spec["96-CTA Multi-Node GQA-16 Tree FA2<br/>+ Lossless 131K Shortlist + 16-Slot MultiSpec"]
    Sched -->|"/v1/chat C=17..96"| Batch["Direct QAT NVFP4 / Mixed-G64 / INT8 GEMM<br/>+ L2 Sampling & Token Bitmask (2,073 tok/s)"]
    Sched -->|"/v1/decide System-1"| Decide["0-Decode Ragged FA2 + Sparse Gather Head<br/>L2 202K LogSumExp & Entropy (545K/h · 10.3K vid/h)"]
    Decide -->|"Gray-Zone (<1 us Rollback)"| Batch
    Spec --> KV["Compact Non-Pow2 SWA Rings + Paged FP8 / NF4_64 KV<br/>(16G 487K · 24G/32G 1M · 48G 7.06M Mega-Pool)"]
    Batch --> KV
    Decide --> KV
```

---

## Documentation, Verification & License

- **Deep Architecture & Full Benchmark Report**: [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) · **CLI, Models & Docker Guide**: [`docs/usage.md`](docs/usage.md) · **Release History (`v0.1.0` → `v0.5.0`)**: [`CHANGELOG.md`](CHANGELOG.md).
- **End-to-End Verification Suites**: `python3 benchmarks/verify_e2e.py`, `python3 benchmarks/verify_decide.py`, and `python3 benchmarks/stress_concurrency.py`.
- **License**: Dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** at your option (see [`NOTICE`](NOTICE)).
- **Credits**: Built upon [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy) (MIT / Apache-2.0); model architecture and quantized checkpoints by Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0); orthogonal control-vector methodology inspired by [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) (Apache-2.0); multi-node speculative tree attention and drafter shortlist architectural ideas inspired by [`Koki-dec/muse-glimmer-photon-5090`](https://github.com/Koki-dec/muse-glimmer-photon-5090) (MIT). No model weights are bundled in this repository.
