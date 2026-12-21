# Glimmer-Apex

**1M-Context, Multimodal (`Q8_32` ViT-50), 96-Slot Continuous-Batching Custom CUDA + Rust Engine for Meta Muse Glimmer 1.5 (30B)**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-1M--3.8M%20Paged%20FP8%20KV-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Verified GPUs](https://img.shields.io/badge/6%20GPUs%20Verified-5090%20%7C%20PRO%206000%20%7C%204090%2048G%20%7C%204090%20%7C%203090%20%7C%20L4-10b981.svg)](#6-gpu-cross-architecture-real-hardware-benchmarks)

**English** | [简体中文](README_zh.md) | [日本語](README_ja.md)

**`glimmer-apex`** is a zero-Python, zero-PyTorch, custom-rewritten **CUDA + Rust** inference engine and benchmark suite built to push **Meta Muse Glimmer 1.5 (30B)** to its hardware roofline across consumer, modded-homelab, and data-center NVIDIA GPUs (**RTX 3090 / RTX 4090 24G / Modded RTX 4090D 48G / RTX 5090 / L4 / A100 / H100 / RTX PRO 6000 Blackwell**), deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy).

![Glimmer-Apex Single-GPU Benchmark Comparison](docs/assets/hero_benchmarks.svg)

---

## Key Highlights

- **`512.2 tok/s` Single-Stream Speculative Decoding on Consumer RTX 5090 (`456.1 tok/s` PRO 6000 · `355.0 tok/s` RTX 4090)**: Pairs exact integer-G256 Tensor Core GEMMs with a **64-node DFlash-2 Draft Tree + Copy-Lookup** (`298.9 tok/s` general coding at `16.5 ms` TTFT on RTX 5090; `428.0 tok/s` multimodal OCR decode; `146.2 tok/s` lossless stochastic `temp=1.0`).
- **Full `1M` (`1,048,576`) Physical Context + 50-Layer ViT on a Single 32 GB RTX 5090 (`30.2 GiB`), `3.05M – 3.80M` Multi-User KV Pool on Modded 48 GB 4090D, and `936K – 964K` on 24 GB GPUs**: Replaces contiguous FP16 KV caches (`~86 GiB`) with `39+5` fixed SWA circular ring buffers and a `13`-layer `256`-token dynamic Paged FP8 (`E4M3`) KV pool (`~6.5 GiB` per `1M` tokens), saving **`11 – 13 GiB`** over `llama.cpp` (`42.7 GiB`).
- **`Q8_32` Block-Scaled BF16 Tensor-Core 50-Layer ViT (`-48%` VRAM: `4.23 → 2.06–2.21 GiB`)**: Quantizes 1.95B ViT + projector weights into 32-element symmetric INT8 blocks with BF16-rounded block scales unpacked in registers right before `mma.sync`—paired with a 4-stage aliased scratch arena. Frees **`+274,688` physical KV tokens** on RTX 5090 and enables full 16-slot + `211.2K`-context multimodal serving on a **`22.5 GiB` ECC `72W NVIDIA L4`** with 100% exact OCR.
- **Zero-Re-Prefill Handoff & `1,815.9 tok/s` Continuous Batching (`1,785.1` on 5090 · `1,343.2` on 48 GB 4090D)**: Runs full 64-node Draft Tree when `concurrency == 1`, then hands off Slot 0's committed KV pages in-place into up to **96-slot continuous batching** with **CUDA-Graph L2-fused parallel multinomial sampling** (`6.66×` faster `temp=0.7` batching; modded `48 GB 4090D` scales **`2.20×`** past standard `24 GB 4090`).
- **Kernel-Fused 51-Layer Orthogonal Control Vectors (`--cvec`)**: Projects unit control vectors inside `glm_vec_kernel` prior to DFlash-2 `tap_out` with zero extra kernel launches and 100% draft-tree acceptance fidelity.
- **`7.4 – 8.7 s` Warm Startup & Universal CUDA `11.8 – 13.0` Build**: Single self-contained Linux binary embedding native SASS for `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_120a`.

---

## 6-GPU Cross-Architecture Real-Hardware Benchmarks

All **6 Verified** GPUs below were measured end-to-end over HTTP on physical hardware with [`benchmarks/verify_e2e.py`](benchmarks/verify_e2e.py) and [`benchmarks/stress_concurrency.py`](benchmarks/stress_concurrency.py) (**`0` HTTP errors** across all sweeps, **100% exact `'BLACKWELL NVFP4 7788'` ViT-50 OCR**, and **100% exact `44K`-token needle retrieval**). Full ablation and Roofline analysis: [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md).

![Glimmer-Apex 6-GPU Cross-Architecture Real-Hardware Matrix](docs/assets/multi_gpu_matrix.svg)

| GPU Model | Arch (`SM`) | VRAM / TDP | Status | Single-Stream (`C=1` `tok/s`)<br>*Copy-Lookup \| Coding `t=0` \| ViT-50* | Peak Batch (`tok/s`)<br>*Greedy `t=0.0` / Nucleus `t=0.7`* | Physical KV Pool<br>*Multimodal ViT ON* | Physical KV Pool<br>*Text-Only (`ENABLE_VISION=0`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **✅ Verified** | **`512.2`** \| **`298.9`** (`16.5ms`) \| **`428.0`** | **`1,785.1`** / **`1,677.0`** (`C=64`) | **`1,048,576` (`1M`, 48s)**<br>`979,456` (64s) | **`1,048,576` (`1M`, 64s)**<br>*(`29.1 GiB`, `7.58s` boot)* |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **✅ Verified** | **`456.1`** \| **`259.4`** (`17.7ms`) \| **`378.6`** | **`1,815.9`** / **`1,706.2`** (`C=64`) | **`1,048,576` (`1M`, 96s)**<br>*(Mega-Pool `~9M+`)* | **`1,048,576` (`1M`, 96s)**<br>*(Mega-Pool `~10M+`)* |
| **RTX 4090D 48GB (Modded)** | `sm_89` | `48 GB` / `425W` | **✅ Verified** | **`278.4`** \| **`189.2`** (`24.9ms`) \| **`327.2`** | **`1,343.2`** / **`1,292.4`** (`C=96`)<br>*(`1,261.7` / `1,212.9` @ `C=64`)* | **`3,051,520` (`3.05M`, 96s)**<br>`1,048,576` (`1M` in `31.4G`) | **`3,799,808` (`3.80M`, 64s)**<br>*(`7.75s` boot)* |
| **GeForce RTX 4090** | `sm_89` | `24 GB` / `450W` | **✅ Verified** | **`355.0`** \| **`168.2`** (`26.4ms`) \| **`225.7`** | **`611.7`** / **`573.4`** (`16s`) | **`418,816`** (`16` slots) | **`788,992`** (16s) · **`936,448`** (4s) |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **✅ Verified** | **`247.6`** \| **`126.9`** (`33.3ms`) \| **`172.5`** | **`397.1`** / **`363.2`** (`16s`) | **`446,208`** (`16` slots) | **`816,384`** (16s) · **`963,840`** (4s) |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **✅ Verified** | **`105.0`** \| **`49.8`** (`75.2ms`) \| **`65.8`** | **`180.8`** / **`169.9`** (`16s`) | **`211,200`** (`16` slots) | **`581,376`** (16s) · **`728,832`** (4s) |
| **H100 / H800 SXM** | `sm_90` | `80 GB` / `700W` | 🧪 Projected | SASS compiled in fatbin | `~2,000+` (`64–96` slots) | `1M` (`~7M+` Mega-Pool) | `1M` (`~8M+` Mega-Pool) |
| **A100 / L40S** | `sm_80` / `89` | `40–80 GB` | 🧪 Projected | SASS compiled in fatbin | `~900 – 1,500` (`32–96` slots) | `1M` (`3.05M+` on `48G+`) | `1M` (`3.80M+` on `48G+`) |

> **Key Hardware Insights**:
> 1. **Modded `48 GB RTX 4090 / 4090D` Homelab Sweet Spot**: Doubling VRAM from `24 GB` to `48 GB` unlocks all **96 concurrent slots** (`1,343.2 tok/s` — **`2.20×`** faster batch throughput than `24 GB RTX 4090`!) while expanding the shared Paged FP8 KV pool to **`3.05 Million` physical tokens with ViT-50 ON** (`3.80 Million` Text-Only)—holding **`3×` simultaneous full `1M`-context sessions** on a single card.
> 2. **Consumer `RTX 5090 (32 GB, 575W)` Single-Stream Crown**: Achieves **`+12% – +15%` faster `C=1` decode** than workstation `RTX PRO 6000 Server Edition` (`512.2` vs `456.1 tok/s` Copy-Lookup; `298.9` vs `259.4 tok/s` coding) due to higher boost clocks, while matching `98.3%` of its 64-way batch peak (`1,785.1` vs `1,815.9 tok/s`).

---

## Cross-Engine Comparison (RTX PRO 6000 Blackwell 96 GB & RTX 5090 32 GB)

![Glimmer-Apex Multi-GPU Continuous Batching Concurrency Scaling](docs/assets/concurrency_scaling.svg)

| Metric | **`glimmer-apex` (CUDA + Rust)** | Tuned `vLLM`<br>*(NVFP4 + Humming + Full Graph)* | `llama.cpp`<br>*(Q4_K + Q8 KV)* | Upstream `loopy`<br>*(Unmodified Baseline)* |
| :--- | :---: | :---: | :---: | :---: |
| **Warm Page-Cache Startup** | **`7.4 – 8.7 s`** (Zero Python) | `~75 – 95 s` | `11 – 13 s` | Local CLI only |
| **`1M` Context Total VRAM** | **`29.1 GiB`** (Text) / **`30.2 GiB`** (`Q8_32` ViT-50)<br>*(Fits on a single 32 GB RTX 5090!)* | `~88.2 GiB`<br>*(9.59M preallocated pool)* | `42.7 GiB` | Locked to `8K` (`1M` >160G OOM) |
| **Single-Stream `TTFT`** | **`16.5 ms`** (5090) / **`17.7 ms`** (PRO 6000) | `41.6 ms` | — | CLI |
| **Single-Stream Coding (`C=1`)** | **`298.9 tok/s`** (5090) / **`259.4 tok/s`** (PRO 6000) | `154.0 tok/s` (`t=0`) / `129.1 tok/s` (`t=1.0`) | — | `~240 tok/s` (greedy only) |
| **Code Refactor (`Copy-Lookup`)** | **`512.2 tok/s`** (5090) / **`456.1 tok/s`** (PRO 6000) | `~210 – 286 tok/s` | — | `8K` CLI only |
| **50-Layer ViT Multimodal OCR** | **`428.0 tok/s`** (5090) / **`378.6`** (PRO) / **`327.2`** (4090D-48G)<br>*(`TTFT 127–166 ms`, `2.06–2.21 GiB` `Q8_32` ViT)* | Decode `~140 tok/s` | Supported (`mmproj`) | Not supported |
| **Peak Batch Throughput** | **`1,815.9`** (PRO 6000) · **`1,785.1`** (5090) · **`1,343.2`** (4090D-48G)<br>**64-way `1,706.2 tok/s`** (`temp=0.7` Nucleus)<br>*(128-way overload: `128/128` 0 errors)* | **96-way `2,434.7 tok/s`** | 256-way `1,802.5 tok/s` | No concurrency (`1` stream) |

---

## Six Core CUDA + Rust Architectural Pillars

```mermaid
flowchart LR
    Req["OpenAI API / Built-in Web UI<br/>(Text + Base64 Images + 4 Reasoning Tiers)"] --> Proto["protocol.rs<br/>Streaming Parser & <|patch|> Expansion"]
    Proto --> Sched{"GlimmerHybrid Scheduler<br/>(engine_pool.rs)"}
    Sched -->|"Concurrency = 1"| Single["Single-Stream Fast Path (Slot 0)<br/>DFlash-2 64-Node Draft Tree + Copy-Lookup<br/>Greedy & Lossless Stochastic Verification"]
    Sched -->|"Concurrency >= 2 (Zero-Re-Prefill Handoff)"| Batch["Paged Continuous Batching (1..96 Slots)<br/>Interleaved Prefill Budget + step_batch<br/>CUDA-Graph L2-Fused Multinomial Sampling"]
    Proto -->|"image_url present"| ViT["glimmer_vision.cu<br/>Q8_32 BF16 Tensor-Core 50-Layer ViT (2.06-2.21 GiB)<br/>4-Stage Aliased Scratch + 2D RoPE + PixelShuffle"]
    ViT -->|"glm_embed_override_kernel"| Kernels["glimmer.cu Core Kernels"]
    Single --> Kernels
    Batch --> Kernels
    Kernels --> KV["39+5 SWA Circular Ring (~78 MiB/slot)<br/>+ 13-Layer 256-Token Paged FP8 E4M3 Pool<br/>(1M Context in ~6.5 GiB · 3.8M on 48GB)"]
    Kernels --> Cvec["glm_vec_kernel Fused Projection<br/>Optional 51-Layer Orthogonal Control Vectors (--cvec)"]
```

1. **Hybrid SWA Ring + 256-Token Paged Finite `E4M3` KV Cache** ([`crates/loopy-cuda/kernels/glimmer.cu`](crates/loopy-cuda/kernels/glimmer.cu)): Exploits Glimmer's `[3 × SWA-2048 + 1 × Global NoPE]` topology. All 39 target SWA layers and 5 DFlash-2 layers wrap inside `256`-tile circular buffers; only the 13 global layers allocate `256`-token pages in 1-byte finite `E4M3` (`kv8`), unpacked via bitwise shifts directly into FP16 Tensor Core MMA registers.
2. **`Q8_32` Block-Scaled BF16 Tensor-Core 50-Layer ViT + 4-Stage Aliased Arena** ([`crates/loopy-cuda/kernels/glimmer_vision.cu`](crates/loopy-cuda/kernels/glimmer_vision.cu)): Quantizes all 50 ViT blocks + 3 projector matrices (`1.95B` params) into 32-element INT8 blocks with BF16-rounded block scales (`1.0625 B/weight`), unpacking 8-byte `uint2` loads in registers into shared memory right before `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`0` extra inner-loop MMA instructions, `-48%` VRAM, `LOOPY_GLIMMER_VIS_BF16=1` toggle preserved for raw BF16 ablation).
3. **Pre-`finalize()` Exact VRAM Auto-Scaling & Multi-Million Mega-Pool**: Loads Vision (when enabled) *before* `loopy_glm_finalize` queries `cudaMemGetInfo` and reserves exact headroom (`2,688 MiB`) for DFlash-2 + CUDA Graph capture—scaling cleanly from `22.5 GiB` ECC L4 up to `3.05M – 3.80M` physical KV tokens on `48 GB` cards (`MEGA_KV_POOL=1`).
4. **Zero-Re-Prefill Draft-Tree → 96-Slot Continuous Batching** ([`crates/loopy-cli/src/serve/engine_pool.rs`](crates/loopy-cli/src/serve/engine_pool.rs)): Transitions an active Slot-0 Draft-Tree generation mid-stream into multi-slot `step_batch` without re-prefilling a single token.
5. **CUDA-Graph L2-Fused Parallel Multinomial Sampling** ([`crates/loopy-cuda/kernels/glimmer.cu`](crates/loopy-cuda/kernels/glimmer.cu)): Executes 1024-thread parallel threshold binary search + warp prefix-sum multinomial draws (`temperature`, `top_k`, `min_p`, `top_p`) over all `202,048` vocab logits directly inside GPU L2 cache—eliminating `N × 808 KB` PCIe copies and boosting 64-way `temp=0.7` throughput by **`6.66×`**.
6. **Kernel-Fused 51-Layer Orthogonal Control Vectors (`--cvec`)**: Projects out unit control vectors inside `glm_vec_kernel` right after FFN residual addition and *before* DFlash-2 `tap_out`, adding zero kernel launches and preserving 100% draft-tree acceptance rates.

---

## Quickstart

### 1. One-Command Launch on Any Linux NVIDIA GPU (`sm_80+`)

Works out-of-the-box on Ubuntu/Debian workstations (`RTX 3090 / 4090 24G & 48G / 5090`), RunPod, Vast.ai, Lambda, or Docker GPU containers:

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git
cd glimmer-apex

# Auto-detects GPU & VRAM, fetches prebuilt Release binary (or compiles from source),
# downloads official GGUFs in parallel, and launches OpenAI API + Web UI on :8000
./scripts/deploy_local_gpu.sh

# 48 GB+ GPU Multi-Million KV Mega-Pool mode (Modded 4090 48G / L40S / A100-80G / PRO 6000):
# Expands shared Paged FP8 KV pool to 3.05M–3.80M+ tokens across 64–96 concurrent slots!
MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh

# 24 GB GPU ultra-long-context mode (RTX 3090 / 4090 / L4):
# Skip ViT to unlock 789K–816K KV tokens @ 16 slots (or GLIMMER_PARALLEL=4 for 936K–964K!)
ENABLE_VISION=0 ./scripts/deploy_local_gpu.sh

# Optional: enable 51-layer kernel-fused orthogonal control vectors
CVEC_SCALE=1.0 ./scripts/deploy_local_gpu.sh
```

### 2. Build from Source (CUDA `11.8 – 13.0+` & Rust `1.88+`)

`build.rs` automatically adapts architecture flags to the installed `nvcc` version (`CUDA 11.8` builds `sm_80..89 + compute_89` PTX; `CUDA 12.8 / 13.0+` builds native SASS through Blackwell `sm_120a`):

```bash
# Fast build for the host GPU architecture
cargo build --release --features cuda --bin loopy

# Portable multi-arch binary (A100 sm_80 | 3090 sm_86 | 4090/L4 sm_89 | H100 sm_90 | 5090/PRO 6000 sm_120a)
LOOPY_CUDA_ARCHS="80,86,89,90,120a" cargo build --release --features cuda --bin loopy
```

### 3. Run End-to-End Verification & Concurrency Stress Suite

```bash
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/verify_e2e.py
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/stress_concurrency.py
```

---

## Acknowledgments & License

- **License**: Dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** at your option (see [`NOTICE`](NOTICE)).
- **Credits**:
  - Built upon the [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy) CUDA/Rust inference engine (MIT / Apache-2.0).
  - Model architecture and official quantized checkpoints by Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0).
  - Orthogonal control-vector methodology inspired by [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) (Apache-2.0).
- **Notice**: This repository distributes source code and benchmark tooling only; no model weights are bundled. Users downloading third-party weights are responsible for complying with upstream licenses and usage policies.
