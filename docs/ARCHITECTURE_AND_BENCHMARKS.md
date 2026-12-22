# Glimmer-Apex (`v0.2.0`) · Architecture, Roofline Analysis & 7-Configuration Empirical Benchmarks

> **Summary**: **`glimmer-apex`** is a zero-Python, zero-PyTorch, custom-rewritten **CUDA + Rust** inference engine (deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy)) engineered specifically for **Meta Muse Glimmer 1.5 (30B)** (`52`-layer hybrid `[3 × SWA-2048 + 1 × Global NoPE]` GQA `32:2` target backbone + `5`-layer `DFlash-2` block-diffusion drafter + `50`-layer `1.95B` multimodal ViT).
>
> Across **7 empirically verified physical GPU configurations spanning Ampere (`sm_86`), Ada Lovelace (`sm_89`), and Blackwell (`sm_120a`)**, `glimmer-apex v0.2.0` delivers:
> - **Blackwell `sm_120a` Native Hardware `NVFP4` (`mxf4nvf4`, `1,676 TFLOPS`) + `2,073.4 tok/s` Continuous Batching on a Single Consumer `RTX 5090 (32 GB)`**: `6,394.9 tok/s` `pp512` prefill (`+9.0%` over INT8), **`2,073.4 tok/s` (`t=0.0`) / `1,869.4 tok/s` (`t=0.7`)** 64-way batching (`+16.1%` over `v0.1.0`), **`512.2 tok/s`** single-stream Copy-Lookup (`298.9 tok/s` coding @ `16.5 ms` TTFT), and **all `64` slots + 50-layer ViT + 16-slot DFlash-2 + full `1,048,576` (`1M`) FP8 KV in `29.26 GiB` engine VRAM (`30.20 GiB` total `nvidia-smi`)**;
> - **Multi-Slot Batched Speculative Decoding (`C = 2 .. 16`)**: `2.57×` faster coding at `C=2` (`152.1 → 390.2 tok/s`), `1.89×` at `C=4` (`293.0 → 555.0 tok/s`), `1.39×` at `C=8` (`536.0 → 746.9 tok/s`), and **`4.19×` faster code refactoring at `C=2` (`123.3 → 516.8 tok/s`, `926.8 tok/s` @ `C=4`, `1,041.7 tok/s` @ `C=8`)**;
> - **Full `1,048,576` (`1M`) Physical Context + 50-Layer ViT + 16 Concurrent Slots on a Single `24 GB GeForce RTX 4090` (`--kv-bits 4`)**: `NF4_64` 4-bit NormalFloat paged global KV + non-power-of-two compact SWA rings (`-38%` SWA VRAM) + scratch slab aliasing fits all `4,096` pages (`1M`) + ViT-50 + DFlash-2 in **`22.46 GiB` (`2.50×` multimodal context unlock)** with `347.3 tok/s` ViT decode and 100% exact `56.9K` needle retrieval;
> - **`38.7×` Faster Long-Prompt TTFT via 256-Token Block-Hashed Paged Radix Prefix Cache**, **`1.66×` Faster `46.9K` Long-Context Prefill (`3,690.9 tok/s`) via Multi-Query Causal FlashAttention-2**, and **Sub-1s (`948.3 ms`) 9-Image Single-Pass Batched ViT-50**;
> - **Zero-NCCL Event-Driven CUDA `TP = 2` (`--tp 2`) across `2× GeForce RTX 4090 (2 × 24 GB)`**: Hardware cross-device `cudaEvent` streams over portable UVA zero-copy mapped rings unlock **64 slots + 16-slot MultiSpec + ViT-50 + full `1M` FP8 KV**, **`206.2 tok/s` `C=1` coding (`+22.6%` over 1× 4090)**, and **`987.8 tok/s` (`t=0.0`) / `958.5 tok/s` (`t=0.7`)** 64-way batching (`+61.5% / +67.2%` over 1× 4090) even across a dual-NUMA `SYS` PCIe host with P2P BAR disabled.

---

## 1. Twelve Core CUDA + Rust Architectural Pillars (`v0.1.0` + `v0.2.0`)

```mermaid
flowchart LR
    Req["OpenAI API / Built-in Web UI<br/>(Text + 1..9+ Images + 4 Reasoning Tiers)"] --> Img["Parallel Host RGB Decode + GPU Lanczos3<br/>+ Single-Pass Batched Q8_32 ViT-50 (9 imgs in 948ms)"]
    Img --> Radix["256-Token Block-Hashed Paged Radix Cache<br/>CoW Global Pages + Dual SWA Ring Snapshots (38.7x TTFT)"]
    Radix --> Sched{"GlimmerHybrid Scheduler<br/>(engine_pool.rs)"}
    Sched -->|"C = 1"| Single["Slot-0 Fast Path<br/>64-Node DFlash-2 Tree + Copy-Lookup"]
    Sched -->|"C = 2..16"| MultiSpec["Multi-Slot Batched Speculative<br/>loopy_glm_dfl_draft_batch + step_batch_spec (up to 4.19x)"]
    Sched -->|"C = 17..96"| Batch["High-Throughput Paged Batching<br/>Fused INT8 GEMM + L2 GPU Multinomial Sampling (2,073 tok/s)"]
    Single --> Kernels["glimmer.cu + glimmer_fast.cu<br/>sm_120a Hardware NVFP4 (6,395 tok/s) + Multi-Query FA2<br/>+ Zero-NCCL Event-Driven TP=2 (--tp 2) + 51-Layer --cvec"]
    MultiSpec --> Kernels
    Batch --> Kernels
    Kernels --> KV["Compact Non-Pow2 SWA Rings (~48 MiB/slot, -38%)<br/>+ 13-Layer Paged FP8 (kv8) or NF4_64 (kv4 -> 1M on 24GB!)"]
```

### 1.1 `v0.2.0` Same-Machine Before / After Empirical Ablations

#### A. Direction 1 — Blackwell `sm_120a` Native Hardware `NVFP4` (`mxf4nvf4`) + Hybrid Dispatch (`RTX 5090 32 GB`)
- **Kernel**: [`crates/loopy-cuda/kernels/glimmer_fast.cu`](../crates/loopy-cuda/kernels/glimmer_fast.cu) (`glm_nvfp4_quant_kernel` + `glm_gemm_nvfp4_kernel` using `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0` + FMA double-buffered `glm_fast_gemm_tiled_kernel`).
- **Hybrid Threshold (`LOOPY_GLIMMER_NVFP4_MIN=128`, `--nvfp4 3` `1W×1A` default)**: Passes with `n >= 128` (prefill chunks) exploit Blackwell's `1,676 TFLOPS` FP4 Tensor Cores, while `n <= 64` batch decode avoids the separate FP4 activation quantize launch by running fused-quantize `INT8` (`glm_vec_kernel` + `glm_fast_gemm_tiled_kernel`).

| Workload (`RTX 5090 32 GB`) | `v0.1.0` Baseline | `v0.2.0` `INT8` + FMA (`--nvfp4 0`) | `v0.2.0` Hybrid `NVFP4` (`--nvfp4 3`, Default) | Gain vs `v0.1.0` / `INT8` |
| :--- | :---: | :---: | :---: | :---: |
| **`pp128` Prefill** | — | `4,639.8 tok/s` | **`4,977.8 tok/s`** | **`+7.3%`** vs INT8 |
| **`pp512` Prefill** | `~5,200 tok/s` | `5,864.7 tok/s` | **`6,394.9 tok/s`** | **`+9.0%`** vs INT8 (`+23%` vs v0.1) |
| **`pp2048` Prefill** | — | `5,383.3 tok/s` | **`5,777.4 tok/s`** | **`+7.3%`** vs INT8 |
| **`C = 64` Batch (`temp = 0.0`)** | `1,785.1 tok/s` | `2,073.39 tok/s` | **`2,073.39 tok/s`** | **`+16.1%` (`>2,000 tok/s` on 1× 5090!)** |
| **`C = 64` Batch (`temp = 0.7`)** | `1,677.0 tok/s` | — | **`1,869.36 tok/s`** | **`+11.5%`** |
| **64-Slot + ViT-50 Physical KV** | `979,456` tokens | `1,048,576` (`1M`) | **`1,048,576` (`1M`, `29.26 GiB`)** | **`+69,120` tok (Full `1M` @ 64 slots!)** |

#### B. Direction 2 — Multi-Slot Batched Speculative Decoding (`C = 2 .. 16`, Same-Machine `RTX 5090` & `RTX 4090`)

| Concurrency & Workload | Plain `step_batch` (`BATCH_SPEC_MAX=0`) | `v0.2.0` Multi-Slot Speculative (`DFlash-2 + Lookup`) | Speedup |
| :--- | :---: | :---: | :---: |
| **`RTX 5090` General Coding `C = 2` (`t=0.0`)** | `152.08 tok/s` (`2.104 s`) | **`390.17 tok/s`** (`0.820 s`, `114.4 ms` TTFT) | **`2.57×`** |
| **`RTX 5090` General Coding `C = 4` (`t=0.0`)** | `293.00 tok/s` (`2.184 s`) | **`554.98 tok/s`** (`1.153 s`, `192.0 ms` TTFT) | **`1.89×`** |
| **`RTX 5090` General Coding `C = 8` (`t=0.0`)** | `536.01 tok/s` (`2.388 s`) | **`746.89 tok/s`** (`1.714 s`, `285.3 ms` TTFT) | **`1.39×`** |
| **`RTX 5090` General Coding `C = 16` (`t=0.0`)** | `910.10 tok/s` (`675.9 ms` TTFT) | **`973.21 tok/s`** (`464.8 ms` TTFT) | **`+6.9%` (`-31%` TTFT)** |
| **`RTX 5090` Code Refactor `C = 2` (`t=0.0`)** | `123.25 tok/s` (`3.116 s`) | **`516.78 tok/s`** (`0.743 s`) | **`4.19×`** |
| **`RTX 5090` Code Refactor `C = 4` (`t=0.0`)** | `255.96 tok/s` (`3.000 s`) | **`926.82 tok/s`** (`0.829 s`) | **`3.62×`** |
| **`RTX 5090` Code Refactor `C = 8` (`t=0.0`)** | `465.82 tok/s` (`3.297 s`) | **`1,041.71 tok/s`** (`1.474 s`) | **`2.24×`** |
| **`RTX 5090` Lossless Stochastic `C = 8` (`t=0.7`)** | `474.10 tok/s` (`v0.1.0`) | **`691.71 tok/s`** (`C=4`: **`400.97 tok/s`**) | **`+45.9%`** |
| **`RTX 4090 (24G)` General Coding `C = 4` (`t=0.0`)** | `195.60 tok/s` (`v0.1.0`) | **`329.29 tok/s`** (`4` DFlash-2 slots) | **`+68.4%`** |

#### C. Directions 3A, 3B & 4 — 9-Image Single-Pass ViT, Paged Radix Prefix Cache & Multi-Query FlashAttention-2 (`RTX 5090`)

| Optimization & Test Case | Before (`Serial / Cold / Non-FA2`) | After (`v0.2.0`) | Speedup & Accuracy |
| :--- | :---: | :---: | :---: |
| **3A: `9 × (460×290)` PNGs + `1,631` tok Prefill** | `1,072.93 ms` TTFT (9 ViT passes) | **`948.33 ms` TTFT** (`1` `5,760`-patch ViT pass, `0` extra VRAM) | **`<1 s` for 9 images** · `100%` `'IMG1-3141\nIMG9-8848'` |
| **3B: `21,540`-tok Radix Cache (Evict Slot 0 → Warm)** | `5,606.85 ms` Cold TTFT | **`144.88 ms` Warm TTFT** (`C=4` shared: **`453.91 ms`**) | **`38.7×` faster TTFT** · `0` duplicate KV pages |
| **3B: `27,102`-tok Audit Log Radix Cache** | `6,978.50 ms` Cold TTFT | **`182.56 ms` Warm TTFT** | **`38.2×` faster TTFT** · `100%` `'RADIX-5511'` |
| **4: `23,484`-tok Multi-Query Causal FA2 Prefill** | `9,237.10 ms` (`2,542.4 tok/s`) | **`6,205.78 ms` (`3,784.2 tok/s`)** | **`1.49×` faster** (`-3.03 s` TTFT) |
| **4: `46,860`-tok Multi-Query Causal FA2 Prefill** | `21,058.62 ms` (`2,225.2 tok/s`) | **`12,696.16 ms` (`3,690.9 tok/s`)** | **`1.66×` faster** (`-8.36 s` TTFT) |
| **4 + 5: `56,900`-tok Needle-in-a-Haystack (`FP8` vs `NF4`)** | `19,307.17 ms` (`2,947.1 tok/s` `FP8`) | **`17,448.32 ms` (`3,261.1 tok/s` `NF4_64`)** | **`+10.7%` faster in `NF4`** · `100%` `'APEX-44K-9842'` |

#### D. Direction 5 — `--kv-bits 4` `NF4_64` Paged Global KV + Compact SWA Rings on Single `24 GB RTX 4090`

| `RTX 4090 (24 GB)` Configuration (`ViT-50 ON + DFlash-2 ON`) | Engine VRAM (`nvidia-smi`) | Physical KV Pages | Physical Context Tokens | Gain vs `v0.1.0` |
| :--- | :---: | :---: | :---: | :---: |
| **`v0.1.0` Default (`FP8`, `256`-tile SWA, unaliased scratch, `16`s)** | `22.6 GiB` (`24,100 MiB`) | `1,636` pages | `418,816` tokens | Baseline (`1.00×`) |
| **`v0.2.0` `--kv-bits 8` (`FP8`, compact `151`-tile SWA + slab alias, `16`s)** | `22.54 GiB` (`23,992 MiB`) | `2,231` pages | **`571,136` tokens** | **`+36.4%` (`+152,320` tok)** |
| **`v0.2.0` `--kv-bits 4` (`NF4_64`, compact SWA + slab alias, `16` slots)** | **`22.46 GiB`** (`23,888 MiB`) | **`4,096` pages (MAX)** | **`1,048,576` (`1M` Full!)** | **`2.50×` (`Full 1M + ViT` on 24 GB!)** |
| **`v0.2.0` `--kv-bits 4` (`NF4_64`, compact SWA + slab alias, `8` slots)** | **`22.09 GiB`** (`23,576 MiB`) | **`4,096` pages (MAX)** | **`1,048,576` (`1M` Full!)** | **`1.0 GiB` extra safety margin** |

#### E. Direction 6 — Zero-NCCL Event-Driven CUDA `TP = 2` (`--tp 2`) on `2× GeForce RTX 4090 (2 × 24 GB)`
- **Hardware Topology Tested**: Dual-socket cross-NUMA PCIe (`nvidia-smi topo -m`: `GPU0 <-> GPU1 = SYS`, GeForce P2P BAR disabled by driver -> automatic fallback to `cudaHostAllocMapped | cudaHostAllocPortable` UVA zero-copy ring + zero-spinlock hardware cross-device `cudaEventRecord` / `cudaStreamWaitEvent`).
- **VRAM Sharding**: `GPU 0: 19,360 / 24,564 MiB` (Shard 0 + 50-layer ViT + 16-slot DFlash-2), `GPU 1: 12,922 / 24,564 MiB` (Shard 1), unlocking **64 concurrent slots + 16 DFlash-2 MultiSpec slots + 50-layer ViT + full `1,048,576` (`1M`) 8-bit FP8 KV** with `16.8 GiB` combined VRAM still free!

| Metric | `1× RTX 4090 (24 GB)` | **`2× RTX 4090 (48 GB, --tp 2)`** | `1× Modded RTX 4090D (48 GB)` | `TP = 2` Insight |
| :--- | :---: | :---: | :---: | :--- |
| **Max Concurrent Slots (`1M` FP8 + ViT)** | `16` slots (`571K` FP8 / `1M` NF4) | **`64` slots (`1M` FP8 + `16.8G` free)** | `96` slots (`3.05M` FP8) | `4×` slots + full 8-bit `1M` KV on standard 24G cards |
| **`C = 1` General Coding (`t=0.0`, 512 tok)** | `168.2 tok/s` | **`206.22 tok/s`** | `189.2 tok/s` | **`+22.6%` vs 1×4090 (`+9.0%` vs 4090D-48G!)** via `2 TB/s` dual GDDR6X |
| **`C = 1` 50-Layer ViT Multimodal OCR** | `225.7 tok/s` | **`288.71 tok/s`** (`'TP2-4090-7788'`) | `327.2 tok/s` | **`+27.9%`** vs 1×4090 (`100%` exact OCR) |
| **`C = 8` Multi-Slot Speculative (`t=0.0`)** | `358.6 tok/s` | **`467.84 tok/s`** (`16` DFlash-2 slots) | `365.4 tok/s` (`v0.1`) | **`+30.5%`** vs 1×4090 |
| **`C = 32` Continuous Batching (`t=0.0`)** | `611.7 tok/s` *(queued)* | **`809.40 – 817.36 tok/s`** | `863.3 tok/s` | Breaks 24 GB 16-slot batch ceiling |
| **`C = 64` Peak Batch (`t=0.0` / `t=0.7`)** | `611.7` / `573.4 tok/s` *(cap)* | **`987.78` / `958.52 tok/s`** | `1,261.7` / `1,212.9 tok/s` | **`+61.5%` / `+67.2%`** higher batch peak over cross-NUMA PCIe |
| **`28,691`-Token Needle-in-a-Haystack** | `100%` Exact | **`100%` Exact (`'TP2-4090-8421'`, `1,786.1 tok/s`)** | `100%` Exact | Bit-consistent cross-GPU Paged KV + AllReduce |

---

## 2. Full 7-Configuration Concurrency Scaling Matrix (`0` HTTP Errors)

| Concurrency `C` | **RTX 5090 (32G)**<br>`v0.2.0` `t=0.0` / `t=0.7` | **RTX PRO 6000 (96G)**<br>`v0.1.0` `t=0.0` / `t=0.7` | **RTX 4090D 48G (Mod)**<br>`t=0.0` / `t=0.7` | **2× RTX 4090 (`TP=2`)**<br>`v0.2.0` `t=0.0` / `t=0.7` | **1× RTX 4090 (24G)**<br>`v0.2.0` `t=0.0` / `t=0.7` | **RTX 3090 (24G)**<br>`t=0.0` / `t=0.7` | **NVIDIA L4 (22.5G)**<br>`t=0.0` / `t=0.7` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C = 1`** | **`298.9`** (`512.2` lkp) | **`259.4`** (`456.1` lkp) | `189.2` (`278.4` lkp) | **`206.2`** (`280.4` lkp) | **`168.2`** (`379.0` lkp) | `126.9` (`247.6` lkp) | `49.8` (`105.0` lkp) |
| **`C = 2`** | **`390.2`** (`516.8` ref) | — | — | **`173.9`** | **`195.7`** | — | — |
| **`C = 4`** | **`555.0`** (`926.8` ref) / **`401.0`** | — | `185.6` *(v0.1)* | **`309.6`** | **`329.3`** / `181.1` | `155.3` / `143.3` | `60.8` / `58.4` |
| **`C = 8`** | **`746.9`** (`1,041.7` ref) / **`691.7`** | `434.7` / `420.2` | `365.4` / `339.2` | **`467.8`** | `358.6` / `334.9` | `265.4` / `244.5` | `110.1` / `103.5` |
| **`C = 16`** | **`973.2`** / `825.4` | `799.2` / `768.6` | `597.0` / `559.2` | **`627.5`** (`588.5` spec) | **`609.2` / `570.6`** | **`397.1` / `362.2`** | **`180.8` / `169.9`** |
| **`C = 32`** | **`1,318.9` / `1,214.0`** | `1,260.3` / `1,173.3` | **`863.3` / `822.7`** | **`809.4`** (`817.4` batch) | `611.7` / `573.4` *(q)* | `391.0` / `363.2` *(q)* | `179.3` *(q)* |
| **`C = 64`** | **`2,073.4` / `1,869.4`** | **`1,815.9` / `1,706.2`** | **`1,261.7` / `1,212.9`** | **`987.8` / `958.5`** | — | — | — |
| **`C = 96`** | — | **`1,726.0` / `1,645.7`** | **`1,343.2` / `1,292.4`** | — | — | — | — |

---

## 3. Reproducing `v0.2.0` Benchmarks on Any Linux GPU

```bash
# 1. Default 1-click launch (auto-detects GPU, slots & sm_120a NVFP4)
./scripts/deploy_local_gpu.sh

# 2. Single 24 GB GPU full 1M (1,048,576) + 50-layer ViT + 16-slot mode (RTX 4090 / 3090):
KV_BITS=4 ./scripts/deploy_local_gpu.sh

# 3. Dual 24 GB GPU Zero-NCCL CUDA TP=2 mode (2x RTX 4090 / 2x RTX 3090):
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh

# 4. Run functional & concurrency stress suites
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/verify_e2e.py
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/stress_concurrency.py
```
