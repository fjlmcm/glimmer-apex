# Glimmer-Apex · Architecture, Roofline Analysis & 6-GPU Empirical Benchmarks

> **Summary**: **`glimmer-apex`** is a zero-Python, zero-PyTorch, custom-rewritten **CUDA + Rust** inference engine (deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy)) engineered specifically for **Meta Muse Glimmer 1.5 (30B)** (`52`-layer hybrid `[3 × SWA-2048 + 1 × Global NoPE]` GQA `32:2` target backbone + `5`-layer `DFlash-2` block-diffusion drafter + `50`-layer `1.95B` multimodal ViT).
>
> Across **6 empirically tested NVIDIA GPUs spanning 3 microarchitectures** (**Ampere `sm_86`**, **Ada Lovelace `sm_89`**, **Blackwell `sm_120a`**), `glimmer-apex` delivers:
> - **`512.2 tok/s`** single-stream Copy-Lookup (`298.9 tok/s` general coding @ `16.5 ms` TTFT; `428.0 tok/s` ViT-50 multimodal decode) and **full `1,048,576` (`1M`) physical context + 50-layer ViT in `30.2 GiB`** on a single consumer **`GeForce RTX 5090 (32 GB)`**;
> - **`1,815.9 tok/s`** (`temp=0.0`) / **`1,706.2 tok/s`** (`temp=0.7`) 64-way continuous batching on **`RTX PRO 6000 Blackwell (96 GB)`** (`1,785.1` / `1,677.0 tok/s` on **`RTX 5090`**);
> - **`1,343.2 tok/s`** (`temp=0.0`) / **`1,292.4 tok/s`** (`temp=0.7`) 96-way continuous batching (**`2.20×`** faster than standard `24 GB RTX 4090`), **`3,051,520` (`3.05M`) physical KV tokens with ViT-50 ON** (**`3,799,808` (`3.80M`) Text-Only**), and verified `44K`-token exact needle retrieval on a **`Modded RTX 4090D 48 GB (`425W`)`**;
> - **`936,448 – 963,840` (`0.94M – 0.96M`) physical context tokens** (Text-Only) or **`418,816 – 446,208` physical context tokens + 50-layer ViT + 16 concurrent slots** on single `24 GB` **`RTX 4090`** (`355.0 tok/s` single-stream, `611.7 tok/s` batch) and **`RTX 3090`** (`247.6 tok/s` single-stream, `397.1 tok/s` batch);
> - **Full 30B + DFlash-2 + 50-layer ViT + 16 concurrent slots + `211,200` physical KV tokens** on a **`22.5 GiB` usable ECC `72W NVIDIA L4`** (`180.8 tok/s` batch, `728,832` tokens in Text-Only mode).

---

## 1. Six Core CUDA + Rust Architectural Pillars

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
    Kernels --> KV["39+5 SWA Circular Ring (~78 MiB/slot)<br/>+ 13-Layer 256-Token Paged FP8 E4M3 Pool<br/>(1M in ~6.5 GiB · 3.8M on 48GB)"]
    Kernels --> Cvec["glm_vec_kernel Fused Projection<br/>Optional 51-Layer Orthogonal Control Vectors (--cvec)"]
```

### 1.1 Pillar 1: Hybrid SWA Circular Ring + 256-Token Paged Finite `E4M3` KV Cache
- **Implementation**: [`crates/loopy-cuda/kernels/glimmer.cu`](../crates/loopy-cuda/kernels/glimmer.cu), [`crates/loopy-cuda/kernels/glimmer_api.h`](../crates/loopy-cuda/kernels/glimmer_api.h)
- **Mechanism**:
  - Muse Glimmer 1.5 (30B) repeats `[3 × SWA-2048 + 1 × Global NoPE]` across 52 decoder layers (`39` SWA layers + `13` Global layers, `2` KV heads × `128` head dim).
  - `glimmer-apex` wraps all **39 target SWA layers + 5 DFlash-2 SWA layers** inside fixed `256`-tile (`4,096`-key) circular ring buffers (`~78 MiB` per active concurrent slot), completely independent of total context length.
  - Only the **13 Global NoPE layers** allocate dynamic `256`-token pages (`1.625 MiB` per page across all 13 global layers) from a 64-bit-indexed shared pool stored in **1-byte extended finite `E4M3` (`kv8`)**, unpacked via bitwise shifts directly into FP16 registers inside the Tensor Core MMA loop.

### 1.2 Pillar 2: `Q8_32` Block-Scaled BF16 Tensor-Core 50-Layer ViT + 4-Stage Aliased Scratch Arena
- **Implementation**: [`crates/loopy-cuda/kernels/glimmer_vision.cu`](../crates/loopy-cuda/kernels/glimmer_vision.cu), [`crates/loopy-engine/src/glimmer_mm.rs`](../crates/loopy-engine/src/glimmer_mm.rs)
- **Same-Machine Empirical Ablation (`RTX 5090 32 GB` & `NVIDIA L4 22.5 GiB ECC`)**:

| Configuration | ViT Tower VRAM | Physical KV Pool (`RTX 5090`, 64 slots) | Physical KV Pool (`L4 22.5G ECC`, 16 slots) | ViT-50 OCR Decode (`RTX 5090`) | `'BLACKWELL NVFP4 7788'` OCR Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Legacy Unaliased BF16 ViT** | `4.23 GiB` | `~618K` tokens | ❌ OOM on Drafter Init | `~425 tok/s` | `100%` |
| **Aliased BF16 ViT (`LOOPY_GLIMMER_VIS_BF16=1`)** | `3.89 GiB` (`5090`) / `3.90 GiB` (`L4`) | `704,768` (`2,753` pages) | ❌ OOM on Drafter Init | `426.1 tok/s` | `100%` |
| **`Q8_32` + 4-Stage Aliased ViT (Default)** | **`2.21 GiB`** (`>=32G`) / **`2.06 GiB`** (`24G/L4`) | **`979,456` (`3,826` pages, `+274,688` tok!)**<br>*(Full **`1,048,576`** at `<=48` slots)* | **`211,200` (`825` pages)**<br>*(16-slot Multimodal Ready!)* | **`428.0 tok/s`** | **`100%` Exact (All 6 GPUs)** |

### 1.3 Pillar 3: Pre-`finalize()` Exact VRAM Auto-Scaling & Multi-Million KV Mega-Pool (`MEGA_KV_POOL=1`)
- `CudaGlimmerVision::load` executes *before* `loopy_glm_finalize` queries `cudaMemGetInfo` and reserves `2,688 MiB` for `DFlash-2` + CUDA Graph slabs.
- On `>= 48 GB` cards (such as modded `RTX 4090 / 4090D 48 GB`), setting `MEGA_KV_POOL=1` (or `LOOPY_GLIMMER_TOTAL_PAGES`) expands the 64-bit-indexed shared `kv8` page pool beyond a single `1M` sequence to fill remaining HBM—reaching **`3,051,520` (`3.05M`) physical tokens across 96 slots with ViT-50 ON** (`47,678 / 49,140 MiB`, `97.0%` VRAM utilization) and **`3,799,808` (`3.80M`) physical tokens in Text-Only mode** (`47,316 / 49,140 MiB`).

### 1.4 Pillar 4: Zero-Re-Prefill Draft-Tree → 96-Slot Continuous Batching Handoff
- Hands off Slot 0's committed KV pages in-place from single-stream 64-node `DFlash-2` draft-tree verification into up to `96`-slot `step_batch` without re-prefilling a single token.

### 1.5 Pillar 5: CUDA-Graph L2-Fused Parallel Multinomial Sampling (`6.66×` Speedup)
- Fuses 1024-thread parallel threshold binary search + warp prefix-sum multinomial draws over all `202,048` vocab logits directly inside GPU L2 cache, jumping 64-way `temp=0.7` throughput from `256.3` to **`1,706.2 tok/s`**.

### 1.6 Pillar 6: Kernel-Fused 51-Layer Orthogonal Control Vectors (`--cvec`) & Universal CUDA `11.8 – 13.0` Build
- Projects out 51-layer unit orthogonal control vectors inside `glm_vec_kernel` prior to `DFlash-2` `tap_out` (`0` extra kernel launches), with automatic `nvcc` `11.8 – 13.0+` architecture adaptation in [`crates/loopy-cuda/build.rs`](../crates/loopy-cuda/build.rs).

---

## 2. Six-GPU Cross-Architecture Empirical Benchmark Matrix

### 2.1 Hardware Specifications & Memory Allocation Summary

| GPU Hardware | Microarchitecture | Physical / Usable VRAM | TDP / Peak Measured | Warm Boot | ViT-50 `Q8_32` | Max Physical KV (`ViT ON`) | Max Physical KV (`ViT OFF`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | Blackwell (`sm_120a`) | `32,607 MiB` (`31.8 GiB`) | `575W` / `393.8W` | **`7.58 s`** | `2.21 GiB` | **`1,048,576`** (`48`s) · `979,456` (`64`s) | **`1,048,576` (`1M`)** (`64`s, `29.1 GiB`) |
| **RTX PRO 6000 Blackwell** | Blackwell (`sm_120a`) | `97,887 MiB` (`95.6 GiB`) | `600W` / `482.0W` | **`8.00 s`** | `2.21 GiB` | **`1,048,576` (`1M`)** (`96`s · `~9M+` cap) | **`1,048,576` (`1M`)** (`96`s · `~10M+` cap) |
| **RTX 4090D 48GB (Modded)** | Ada (`sm_89`) | `49,140 MiB` (`48.0 GiB`) | `425W` / `371.5W` | **`7.75 s`** | `2.21 GiB` | **`3,051,520` (`3.05M`, `96`s)**<br>`1,048,576` (`64`s in `31.4 GiB`) | **`3,799,808` (`3.80M`, `64`s)**<br>*(`14,843` pages in `46.2 GiB`)* |
| **GeForce RTX 4090** | Ada (`sm_89`) | `24,564 MiB` (`24.0 GiB`) | `450W` / `305.1W` | **`8.68 s`** | `2.06 GiB` | **`418,816`** (`16` slots) | **`788,992`** (`16`s) · **`936,448`** (`4`s) |
| **GeForce RTX 3090** | Ampere (`sm_86`) | `24,576 MiB` (`24.0 GiB`) | `350W` / `325.2W` | **`7.43 s`** | `2.06 GiB` | **`446,208`** (`16` slots) | **`816,384`** (`16`s) · **`963,840`** (`4`s) |
| **NVIDIA L4 (ECC)** | Ada (`sm_89`) | `23,034 MiB` (`22.5 GiB`) | `72W` / `71.5W` | **`~11 s`** | `2.06 GiB` | **`211,200`** (`16` slots) | **`581,376`** (`16`s) · **`728,832`** (`4`s) |

### 2.2 Single-Stream (`C=1`) Latency & Decode Speed Breakdown

| Workload (`C=1`, `DFlash-2` 64-Node Draft Tree Active) | **RTX 5090 (32G)** | **RTX PRO 6000 (96G)** | **RTX 4090D 48G (Mod)** | **RTX 4090 (24G)** | **RTX 3090 (24G)** | **NVIDIA L4 (22.5G)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Code Refactor (`Copy-Lookup`, `t=0.0`)** | **`512.2`** (`30.0ms`) | **`456.1`** (`31.9ms`) | **`278.4`** (`40.1ms`) | **`355.0`** (`41.1ms`) | **`247.6`** (`95.2ms`) | **`105.0`** (`116.3ms`) |
| **General Coding (`t=0.0`, 512 tok)** | **`298.9`** (`16.5ms`) | **`259.4`** (`17.7ms`) | **`189.2`** (`24.9ms`) | **`168.2`** (`26.4ms`) | **`126.9`** (`33.3ms`) | **`49.8`** (`75.2ms`) |
| **Lossless Stochastic (`t=1.0, top_p=0.95`)** | **`138.8`** (`20.5ms`) | **`146.2`** (`19.2ms`) | **`111.3`** (`26.1ms`) | **`97.5`** (`29.5ms`) | **`85.7`** (`30.8ms`) | **`41.8`** (`73.3ms`) |
| **50-Layer ViT Multimodal OCR (`313` tok)** | **`428.0`** (`128.0ms`) | **`378.6`** (`126.8ms`) | **`327.2`** (`166.2ms`) | **`225.7`** (`173.9ms`) | **`172.5`** (`340.3ms`) | **`65.8`** (`525.4ms`) |
| **Reasoning `effort=high` + `--cvec`** | **`211.9`** (`43.3ms`) | **`186.4`** (`45.1ms`) | **`131.9`** (`62.3ms`) | **`140.1`** (`60.8ms`) | **`106.3`** (`154.7ms`) | **`41.7`** (`199.3ms`) |

### 2.3 Continuous Batching Concurrency Scaling (`0` HTTP Errors Across All Sweeps)

| Concurrency `C` | **RTX PRO 6000 (96G)**<br>`t=0.0` / `t=0.7` | **RTX 5090 (32G)**<br>`t=0.0` / `t=0.7` | **RTX 4090D 48G (Mod)**<br>`t=0.0` / `t=0.7` | **RTX 4090 (24G)**<br>`t=0.0` / `t=0.7` | **RTX 3090 (24G)**<br>`t=0.0` / `t=0.7` | **NVIDIA L4 (22.5G)**<br>`t=0.0` / `t=0.7` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C = 4`** | — | `258.5` / — | `185.6` / — | `195.6` / `181.1` | `155.3` / `143.3` | `60.8` / `58.4` |
| **`C = 8`** | `434.7` / `420.2` | **`537.2` / `474.1`** | `365.4` / `339.2` | `358.6` / `334.9` | `265.4` / `244.5` | `110.1` / `103.5` |
| **`C = 16`** | `799.2` / `768.6` | **`926.2` / `825.4`** | `597.0` / `559.2` | **`609.2` / `570.6`** | **`397.1` / `362.2`** | **`180.8` / `169.9`** |
| **`C = 32`** | `1,260.3` / `1,173.3` | **`1,318.9` / `1,214.0`** | **`863.3` / `822.7`** | `611.7` / `573.4` *(q)* | `391.0` / `363.2` *(q)* | `179.3` / — *(q)* |
| **`C = 48`** | — | — | **`1,097.5` / `1,050.3`** | — | — | — |
| **`C = 64`** | **`1,815.9` / `1,706.2`** | **`1,785.1` / `1,677.0`** | **`1,261.7` / `1,212.9`** | — | — | — |
| **`C = 96`** | **`1,726.0` / `1,645.7`** | — | **`1,343.2` / `1,292.4`** | — | — | — |
| **`C = 128` (Surge)** | **`1,414.3`** (`128/128` OK) | — | **`1,203.3` / `1,155.2`** (`128/128` OK) | — | — | — |

### 2.4 Why Modded `48 GB RTX 4090 / 4090D` Unlocks `2.20×` Higher Throughput Than `24 GB RTX 4090`
- On a standard **`24 GB RTX 4090`**, `16.5 GiB` (30B INT4) + `2.20 GiB` (DFlash-2) + `2.06 GiB` (`Q8_32` ViT) leaves room for `16` concurrent SWA slot rings (`1.25 GiB`) + `418.8K` KV tokens (`2.66 GiB`). At `C=16`, each Tensor Core `mma.sync.aligned.m16n8k16` GEMM processes only a single `M=16` tile per weight fetch, capping memory-bound aggregate decode at **`609 – 612 tok/s`**.
- On a **`48 GB Modded RTX 4090D (`49,140 MiB`, `425W`, `2,730 MHz`)`**, expanding active slots to **`64 – 96` (`M = 64..96`, `4–6` MMA `M`-tiles per weight read)** increases arithmetic intensity across the `1,008 GB/s` `384-bit` GDDR6X bus and `72 MB` L2 cache without hitting the `425W` power cap (`344 – 371W` measured)—driving aggregate throughput up **`2.20×` to `1,343.2 tok/s` (`t=0.0`) / `1,292.4 tok/s` (`t=0.7`)**, while verified long-context needle retrieval at **`22,043` and `43,883` (`~44K`) input tokens** sustains `2,069 – 2,163 tok/s` prefill and **`79.2 – 108.7 tok/s` post-44K `DFlash-2` tree decode** with 100% accuracy.

---

## 3. Roofline Model & Cross-Engine Study on RTX PRO 6000 Blackwell (96 GB)

| Dimension | **`glimmer-apex` (`CUDA + Rust`)** | **Tuned `vLLM` (`NVFP4 + Humming + Full Graph`)** | **Tuned `vLLM` (`Full 16-bit BF16`, `K=5`)** | **`llama.cpp` (`Q4_K + Q8 KV`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Warm Startup Time** | **`7.4 – 8.7 s`** (`8.0s` PRO 6000) | `~75 – 95 s` | `~65 – 85 s` | `11 – 13 s` |
| **`1M` Context Total VRAM** | **`29.1 GiB`** (Text) / **`30.2 GiB`** (`Q8_32` ViT) | `~88.2 GiB` (`9.59M` pool) | `64K` cap (`85.5 GiB` total) | `42.7 GiB` |
| **Single-Stream `TTFT`** | **`16.5 ms`** (5090) / **`17.7 ms`** (PRO 6000) | `41.6 ms` | `100.7 ms` | — |
| **Single-Stream Decode (`C=1`)** | **`298.9`** (5090) / **`259.4 tok/s`** (PRO 6000) | `154.0 tok/s` (`t=0`) / `129.1` (`t=1`) | `51.0 tok/s` (`t=0`) / `49.3` (`t=1`) | — |
| **Code Refactor (`Copy-Lookup`)** | **`512.2`** (5090) / **`456.1 tok/s`** (PRO 6000) | `~210 – 286.7 tok/s` | `81.7 – 99.1 tok/s` | — |
| **50-Layer ViT Multimodal OCR** | **`428.0`** (5090) / **`378.6`** (PRO) / **`327.2`** (4090D-48G) | `~140 tok/s` | `~48 tok/s` | Supported (`mmproj`) |
| **Peak Batch Throughput** | **`1,815.9` @ `C=64`** (`1,343.2` @ `C=96` on 4090D-48G) | **`2,434.7 tok/s` @ `C=96`** | `1,480.1 tok/s` @ `C=64` | `1,802.5 tok/s` @ `C=256` |

---

## 4. Reproducing Benchmarks on Any Linux GPU

```bash
# 1. Launch server (auto-selects optimal slot ceiling & downloads official GGUFs)
./scripts/deploy_local_gpu.sh

# Optional: Expand shared KV pool on >=48GB GPUs (e.g. 3.05M-3.80M tokens on Modded 4090 48G)
MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh

# 2. Run 7-stage functional & single-stream / multimodal / handoff verification
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" \
  python3 benchmarks/verify_e2e.py

# 3. Run high-concurrency sweep (temp=0.0, temp=0.7, overload backpressure & 24-way multimodal chaos)
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" \
  python3 benchmarks/stress_concurrency.py
```
