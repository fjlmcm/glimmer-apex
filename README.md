# Glimmer-Apex (`v0.2.0`)

**1M-Context on 24GB/32GB Consumer GPUs · `6,395 tok/s` Blackwell `NVFP4` · `2,073 tok/s` Batching · Multi-Slot Speculative & Zero-NCCL `TP=2` Custom-Rewritten CUDA + Rust Engine for Meta Muse Glimmer 1.5 (30B)**

[![Release](https://img.shields.io/badge/Release-v0.2.0-f59e0b.svg)](CHANGELOG.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-1M%20on%2024G%2F32G%20%C2%B7%203.8M%20on%2048G-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Verified Hardware](https://img.shields.io/badge/7%20Configs%20Verified-5090%20%7C%20PRO%206000%20%7C%204090%2048G%20%7C%202x4090%20TP2%20%7C%204090%2024G%20%7C%203090%20%7C%20L4-10b981.svg)](#7-configuration-cross-architecture-real-hardware-benchmarks)

**English** | [简体中文](README_zh.md) | [日本語](README_ja.md)

**`glimmer-apex`** is a zero-Python, zero-PyTorch, custom-rewritten **CUDA + Rust** inference engine and benchmark suite built to push **Meta Muse Glimmer 1.5 (30B)** to its hardware roofline across consumer, modded-homelab, multi-GPU, and data-center NVIDIA GPUs (**RTX 3090 / RTX 4090 24G / 2× RTX 4090 TP=2 / Modded RTX 4090D 48G / RTX 5090 / L4 / A100 / H100 / RTX PRO 6000 Blackwell**), deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy).

![Glimmer-Apex Single-GPU & v0.2.0 Benchmark Comparison](docs/assets/hero_benchmarks.svg)

---

## What's New in `v0.2.0` — Six Low-Level CUDA + Rust Breakthroughs

1. **Blackwell `sm_120a` Native Hardware `NVFP4` (`mxf4nvf4`, `1,676 TFLOPS`) + `2,073.4 tok/s` Peak Batching**: Inline PTX `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X` (`--nvfp4 3` `1W×1A` for `n >= 128` prefill + fused-quantize `INT8` for `n <= 64` batch decode) drives single-card **RTX 5090 (32 GB)** prefill to **`6,394.9 tok/s`** (`pp512`) and **64-way continuous batching to `2,073.4 tok/s` (`t=0.0`) / `1,869.4 tok/s` (`t=0.7`)** (`+16.1%` over `v0.1.0`) while fitting **all 64 slots + 50-layer ViT + 16-slot DFlash-2 + full `1,048,576` (`1M`) FP8 KV in `29.26 GiB` engine VRAM (`30.2 GiB` `nvidia-smi`)**.
2. **Multi-Slot Batched Speculative Decoding (`C = 2 .. 16`, up to `4.19×` Speedup)**: Extends `DFlash-2` + `Copy-Lookup` from `C=1` across up to **16 concurrent slots** in a single batched draft + single batched target verification pass (`loopy_glm_dfl_draft_batch` + `loopy_glm_step_batch_spec`). On RTX 5090, coding throughput jumps **`2.57×` at `C=2` (`152.1 → 390.2 tok/s`)**, **`1.89×` at `C=4` (`293.0 → 555.0 tok/s`)**, and **`1.39×` at `C=8` (`536.0 → 746.9 tok/s`)**—and **code refactoring jumps `4.19×` at `C=2` (`516.8 tok/s`) and `3.62×` at `C=4` (`926.8 tok/s`, `1,041.7 tok/s` @ `C=8`)**!
3. **Full `1M` (`1,048,576`) Physical Context + 50-Layer ViT + 16 Slots on a Single `24 GB RTX 4090` (`--kv-bits 4`)**: Combines non-power-of-two compact SWA circular rings (`-38%` SWA VRAM), 4-stage target/drafter float scratch slab aliasing, and **`NF4_64` 4-bit NormalFloat paged global KV** (`0.844 MiB/page`)—fitting all **`4,096` pages (`1,048,576` tokens) + 50-layer ViT + DFlash-2 + 16 slots in `22.46 GiB` (`2.50×` multimodal KV capacity unlock)** with `347.3 tok/s` ViT decode and 100% exact `56.9K` needle retrieval.
4. **256-Token Block-Hashed Paged Radix Prefix Cache (`38.7×` Faster Long-Prompt TTFT)**: Copy-on-Write global KV page sharing + dual target/drafter SWA ring tail snapshots drop `21.5K–27.1K` shared-prefix TTFT from `5,606.9 ms` → **`144.9 ms` (`38.7×` faster)** even after slot eviction, serving 4 concurrent `21.5K` clients in `453.9 ms` mean TTFT with **zero duplicate global KV pages**.
5. **Multi-Query Causal FlashAttention-2 Prefill & Sub-1s 9-Image Single-Pass Batched ViT**: Grouping 16 GQA query heads per KV tile in registers cuts long-context DRAM reads by `8×–16×` (`46.9K`-token prefill `21.06 s → 12.70 s`, **`1.66×` faster / `3,690.9 tok/s`**), while parallel host RGB decode + GPU Lanczos3 + single-pass batched ViT-50 processes **`9` images + `1.6K` tokens in `948.3 ms` TTFT** (`0` extra VRAM).
6. **Zero-NCCL Event-Driven CUDA `TP = 2` Multi-GPU Tensor Parallelism (`--tp 2`)**: Shards weights & KV across `2× 24 GB RTX 4090` (`GPU 0: 18.9 GiB`, `GPU 1: 12.6 GiB`) using direct P2P BAR or **portable UVA zero-copy mapped rings + hardware cross-device `cudaEvent` streams** (works on consumer GeForce cards & virtualized KVM/VFIO dual-NUMA hosts where P2P BAR is disabled)—unlocking **64 slots + 16-slot DFlash-2 + ViT-50 + full `1M` FP8 KV**, **`+22.6%` faster `C=1` coding (`206.2 tok/s`)**, and **`987.8 tok/s` (`t=0`) / `958.5 tok/s` (`t=0.7`) batching (`+61.5%` / `+67.2%` over 1× 4090)**.

---

## 7-Configuration Cross-Architecture Real-Hardware Benchmarks

All **7 Verified** hardware configurations below were measured end-to-end over HTTP on physical GPUs (**`0` HTTP errors**, **100% exact 50-layer ViT OCR**, and **100% exact `28.7K – 56.9K` Needle-in-a-Haystack retrieval**). Full ablation tables & Roofline derivations: [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md).

![Glimmer-Apex 7-Configuration Cross-Architecture Real-Hardware Matrix](docs/assets/multi_gpu_matrix.svg)

| GPU Configuration | Arch (`SM`) | VRAM / TDP | Status | Low-Concurrency (`tok/s`)<br>*`C=1` Lookup \| `C=1` Code \| `C=4` MultiSpec* | Peak Batch (`tok/s`)<br>*Greedy `t=0.0` / Nucleus `t=0.7`* | Physical KV Pool<br>*Multimodal ViT-50 ON* | Max Physical KV Pool<br>*`NF4_64` / `MEGA_KV` / Text* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **✅ Verified** | **`512.2`** \| **`298.9`** (`16.5ms`) \| **`555.0`** (`926.8` ref) | **`2,073.4`** / **`1,869.4`** (`C=64`)<br>*(`6,394.9 tok/s` NVFP4 pp512)* | **`1,048,576` (`1M`, 64s)**<br>*(`29.26 GiB` engine / `30.2G`)* | **`1,048,576` (`1M`, 64s)**<br>*(expandable via `NF4_64`)* |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **✅ Verified** | **`456.1`** \| **`259.4`** (`17.7ms`) \| *16s MultiSpec* | **`1,815.9`** / **`1,706.2`** (`C=64` v0.1)<br>*(v0.2 `NVFP4` + FMA ready)* | **`1,048,576` (`1M`, 96s)**<br>*(Mega-Pool `~9M+`)* | **`~9M – 10M+` (`MEGA_KV`)** |
| **RTX 4090D 48GB (Modded)** | `sm_89` | `48 GB` / `425W` | **✅ Verified** | **`278.4`** \| **`189.2`** (`24.9ms`) \| *16s MultiSpec* | **`1,343.2`** / **`1,292.4`** (`C=96`) | **`3,051,520` (`3.05M`, 96s)**<br>`1,048,576` (`1M` in `~30G`) | **`3,799,808` (`3.80M` Text)** |
| **2× RTX 4090 (`--tp 2`)** | `sm_89` ×2 | `2×24 GB` (`SYS`) | **✅ Verified** | **`280.4`** \| **`206.2`** (`+22.6%`) \| **`309.6`** (`467.8` C8) | **`987.8`** / **`958.5`** (`C=64`)<br>*(`+61.5%` / `+67.2%` vs 1×4090)* | **`1,048,576` (`1M` FP8, 64s)**<br>*(`18.9G + 12.6G`, `16.8G` free)* | **`~2.5M+` (`MEGA_KV` FP8)** |
| **GeForce RTX 4090 (`1×`)** | `sm_89` | `24 GB` / `450W` | **✅ Verified** | **`379.0`** \| **`168.2`** (`26.4ms`) \| **`329.3`** (`+68.4%`) | **`611.7`** / **`573.4`** (`16s`) | **`1,048,576` (`1M` `NF4`, 16s!)**<br>**`571,136`** (`FP8`, `+36.4%`) | **`1,048,576` (`1M` + ViT `NF4`)**<br>`936,448` (`FP8` Text) |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **✅ Verified** | **`247.6`** \| **`126.9`** (`33.3ms`) \| *4s MultiSpec* | **`397.1`** / **`363.2`** (`16s`) | **`~600K` (`FP8`)** · **`1M` (`NF4`)** | **`1,048,576` (`1M` `NF4`)** |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **✅ Verified** | **`105.0`** \| **`49.8`** (`75.2ms`) \| *4s MultiSpec* | **`180.8`** / **`169.9`** (`16s`) | **`211K+` (`FP8`)** · **`~700K+` (`NF4`)** | **`728,832+` (`FP8` Text)** |
| **H100 / A100 / L40S** | `sm_80/89/90` | `40–80 GB` | 🧪 Native SASS | SASS compiled in fatbin | `~1,000 – 2,200+` (`32–96s`) | `1M` (`3.05M–8M+` Mega-Pool) | `1M – 8M+` |

---

## Cross-Engine Comparison (`v0.2.0` on Blackwell `RTX 5090 32 GB` & `PRO 6000 96 GB`)

![Glimmer-Apex Multi-GPU Continuous Batching & Multi-Slot Speculative Scaling](docs/assets/concurrency_scaling.svg)

| Metric | **`glimmer-apex v0.2.0` (CUDA + Rust)** | Tuned `vLLM`<br>*(NVFP4 + Humming + Full Graph)* | `llama.cpp`<br>*(Q4_K + Q8 KV)* | Upstream `loopy`<br>*(Unmodified Baseline)* |
| :--- | :---: | :---: | :---: | :---: |
| **Warm Page-Cache Startup** | **`7.4 – 8.7 s`** (Zero Python) | `~75 – 95 s` | `11 – 13 s` | Local CLI only |
| **`1M` Context + ViT-50 VRAM** | **`22.46 GiB`** (`NF4_64` on **24 GB RTX 4090!**)<br>**`29.26 GiB`** (`FP8` @ **64 slots** on **32 GB RTX 5090!**) | `~88.2 GiB`<br>*(9.59M preallocated pool)* | `42.7 GiB` | Locked to `8K` (`1M` >160G OOM) |
| **Prefill Speed & Radix Cache** | **`6,394.9 tok/s`** (`sm_120a` `NVFP4` pp512)<br>**`3,784 tok/s`** (`23.5K` FA2) · **`144.9 ms`** (`21.5K` Radix `38.7×`!) | Fast chunked prefill + APC | ~2,400 tok/s | Single-query non-FA2 |
| **Single-Stream (`C=1`)** | **`512.2 tok/s`** Lookup · **`298.9 tok/s`** Coding (`16.5 ms` TTFT) | `154.0 tok/s` (`t=0`) / `129.1` (`t=1`) | — | `~240 tok/s` (greedy CLI) |
| **Small-Team Batch (`C=2..8`)** | **`C=2`: `390.2` (`516.8` ref)** · **`C=4`: `555.0` (`926.8` ref)**<br>**`C=8`: `746.9` (`1,041.7` ref)** *(16-Slot MultiSpec!)* | Linear batch scaling | Linear batch scaling | No concurrency (`1` stream) |
| **50-Layer ViT Multimodal** | **`428.0 tok/s`** (5090) · **`347.3`** (4090 1M) · **`948.3 ms` for 9 imgs!** | Decode `~140 tok/s` | Supported (`mmproj`) | Not supported |
| **Peak Batch Throughput** | **`2,073.4 tok/s`** (`t=0`) / **`1,869.4`** (`t=0.7`) on **32 GB RTX 5090!**<br>**`1,343.2`** (4090D-48G) · **`987.8`** (`2×4090 TP=2`) | **96-way `2,434.7 tok/s`**<br>*(requires 96 GB PRO 6000)* | 256-way `1,802.5 tok/s`<br>*(96 GB PRO 6000)* | No concurrency (`1` stream) |

---

## Architecture Overview (`v0.2.0`)

```mermaid
flowchart LR
    Req["OpenAI API / Built-in Web UI<br/>(Text + 1..9+ Images + 4 Reasoning Tiers)"] --> Proto["protocol.rs + Parallel RGB Decode<br/>GPU Lanczos3 + Single-Pass Batched ViT-50"]
    Proto --> Radix["256-Token Block-Hashed Paged Radix Cache<br/>CoW Global Pages + Dual SWA Tail Snapshots (38.7x TTFT)"]
    Radix --> Sched{"GlimmerHybrid Scheduler<br/>(engine_pool.rs)"}
    Sched -->|"C = 1"| Single["Single-Stream Fast Path (Slot 0)<br/>64-Node DFlash-2 Draft Tree + Copy-Lookup"]
    Sched -->|"C = 2..16"| MultiSpec["Multi-Slot Batched Speculative (1..16 Slots)<br/>Batched DFlash-2 + Lookup + 1-Pass Target Verify (up to 4.19x)"]
    Sched -->|"C = 17..96"| Batch["High-Throughput Paged Batching (up to 96 Slots)<br/>Fused INT8 GEMM + L2 GPU Multinomial Sampling (2,073 tok/s)"]
    Single --> Core["glimmer.cu + glimmer_fast.cu<br/>sm_120a Hardware NVFP4 (6,395 tok/s) + Multi-Query FA2 Prefill<br/>+ Optional Zero-NCCL Event-Driven TP=2 (--tp 2)"]
    MultiSpec --> Core
    Batch --> Core
    Core --> KV["Compact Non-Pow2 SWA Rings (-38% VRAM)<br/>+ 13-Layer Paged FP8 (kv8) or NF4_64 (kv4 -> 1M on 24GB 4090!)"]
```

---

## Which GPU Should I Pick? (Plain-English Scenario Guide)

No CUDA background needed—pick the card that matches how you actually plan to use the model:

| Your Everyday Scenario | Best GPU Match | Why It Fits (In Plain Words) | Command to Run |
| :--- | :--- | :--- | :--- |
| **Personal daily driver or small team (1–15 people)**<br>*Coding, multi-image Q&A, reading an entire codebase or book-length PDF with instant replies* | **`RTX 5090 (32 GB)`** | **Best overall experience.** Replies appear almost instantly and stream faster than you can skim; handles a dozen teammates chatting with images at once while keeping full million-token memory turned on by default. | `./scripts/deploy_local_gpu.sh` |
| **Heavy automated pipelines (20–80 concurrent tasks)**<br>*Batch document/prompt rewriting, contract review, or content moderation with 3–9 images per request* | **`48 GB GPUs`**<br>*(`48GB RTX 4090 / 4090D`, `L40S`, `RTX 6000 Ada`)* | **Built for heavy traffic.** Holds over 3× as many long documents in memory at the same time as a 32 GB card, so dozens of long text + multi-image jobs can run side-by-side without waiting in line. | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **Home PC or indie studio (1–5 people) with a standard `24 GB` card**<br>*Everyday chat, coding, vision OCR, and occasional huge documents* | **Single `RTX 4090 (24 GB)` or `RTX 3090 (24 GB)`** | **More than fast enough without buying new hardware.** Generates text several times faster than human reading speed, and adding one memory-saving switch unlocks the full million-token memory + image understanding on a single 24 GB card. | Everyday: `./scripts/deploy_local_gpu.sh`<br>Huge docs: `KV_BITS=4 ./scripts/deploy_local_gpu.sh` |
| **Workstation that already has two `24 GB` cards installed**<br>*Putting an existing dual-card rig to full use* | **`2× RTX 4090` or `2× RTX 3090` (Dual-Card Mode)** | **Combines two 24 GB cards into one 48 GB workspace**—faster single-user replies and room for dozens of concurrent requests. *(Tip: if setting up fresh hardware, a single 32 GB or 48 GB card is simpler and faster than two 24 GB cards.)* | `GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |
| **Quiet 24/7 low-power office bot vs. 100+ user company server** | **`NVIDIA L4 (24 GB)`** *(low power)*<br>**`80–96 GB Datacenter GPU`** *(company-wide)* | **`L4`** sips power like a desk lamp for light 24/7 internal bots. **`H100 / A100-80G / PRO 6000 96G`** are only needed when scores of employees share massive document pools at once (overkill for solo or small-team use). | `./scripts/deploy_local_gpu.sh` |

---

## Quickstart

### 1. One-Command Launch on Any Linux NVIDIA GPU (`sm_80+`)

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git
cd glimmer-apex

# Default launch (auto-detects GPU: e.g. 64 slots + 1M FP8 KV + ViT-50 + sm_120a NVFP4 on 32GB RTX 5090!)
./scripts/deploy_local_gpu.sh

# Single 24 GB GPU FULL 1M (1,048,576) Multimodal Mode (RTX 4090 / RTX 3090):
# Enables NF4_64 4-bit paged global KV -> fits ALL 4,096 pages (1M) + ViT-50 + 16 slots in 22.5 GiB!
KV_BITS=4 ./scripts/deploy_local_gpu.sh

# Dual 24 GB GPU Zero-NCCL Tensor-Parallel Mode (2x RTX 4090 / 2x RTX 3090, PCIe or P2P):
# Shards across GPU 0 + GPU 1 -> 64 slots + 16-slot MultiSpec + ViT-50 + full 1M FP8 KV (~988 tok/s)!
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh

# 48 GB+ GPU Multi-Million KV Mega-Pool Mode (Modded 4090 48G / L40S / A100-80G / PRO 6000):
MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh

# Optional: fuse 51-layer orthogonal control vectors
CVEC_SCALE=1.0 ./scripts/deploy_local_gpu.sh
```

### 2. Build from Source (CUDA `11.8 – 13.0+` & Rust `1.88+`)

```bash
# Fast native build for host GPU
cargo build --release --features cuda --bin loopy

# Portable multi-arch binary (A100 sm_80 | 3090 sm_86 | 4090/L4 sm_89 | H100 sm_90 | 5090/PRO 6000 sm_120a)
LOOPY_CUDA_ARCHS="80,86,89,120a" LOOPY_NVCC_WORKERS=8 cargo build --release --features cuda --bin loopy
```

### 3. Run End-to-End Verification & Concurrency Stress Suite

```bash
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/verify_e2e.py
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/stress_concurrency.py
```

---

## Acknowledgments & License

- **License**: Dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** at your option (see [`NOTICE`](NOTICE) and [`CHANGELOG.md`](CHANGELOG.md)).
- **Credits**:
  - Built upon the [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy) CUDA/Rust inference engine (MIT / Apache-2.0).
  - Model architecture and official quantized checkpoints by Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0).
  - Orthogonal control-vector methodology inspired by [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) (Apache-2.0).
- **Notice**: This repository distributes source code and benchmark tooling only; no model weights are bundled. Users downloading third-party weights are responsible for complying with upstream licenses and usage policies.
