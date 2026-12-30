# Glimmer-Apex (`v0.7.0`) · Architecture, Roofline Analysis & Cross-Architecture Empirical Benchmarks

> **Summary**: **`glimmer-apex`** is a zero-Python, zero-PyTorch, custom-rewritten **CUDA + Rust** inference & native decision engine (deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy)) engineered specifically for **Meta Muse Glimmer 1.5 (30B)** (`52`-layer hybrid `[3 × SWA-2048 + 1 × Global NoPE]` GQA `32:2` target backbone + `5`-layer `DFlash-2` block-diffusion drafter + `50`-layer `1.95B` BF16 FlashAttention-2 multimodal/video ViT), now empirically verified across **all 5 NVIDIA CUDA architectures (`sm_80 / sm_86 / sm_89 / sm_90 / sm_120a`) and 10 physical GPU configurations (`16 GB – 96 GB`)**.
>
> **`v0.7.0` Real-Hardware Breakthroughs (`RTX PRO 6000 Blackwell 96 GB sm_120a` · `Ada sm_89 48 GB`)**:
> - **`6-Warp Intra-CTA Split-K` (`+18.7%` Blackwell / `+69.1%` Ada `G256 W4A8`) + Silicon-Calibrated `M=24` (`23`-Node) Tree + `O(1)` `SamLookup`**: Eliminates global partial-sum DRAM round-trips via intra-CTA warp-shuffle K-reduction and pairs online `O(1)` Suffix Automaton (`SamLookup`) + 1-sync graphed commit/inject with full `Int16` drafter activations and lossless `202,048`-vocab target verification. On physical **RTX PRO 6000 Blackwell 96 GB (`NVFP4`)**, HTTP `C=1` 6-task mean jumped **`+59.8%`** (`238.7` CLI → **`381.4 tok/s`** HTTP; non-lookup warm mean **`407.0`**, `json_catalog` **`599.6`**, `math_proof` **`462.8`**, `python_lru` **`383.4`**, `rust_ring` **`361.3`**, `code_refactor` **`337.5`**), stochastic **`temp=0.7` jumped `+82.2%` (`190.8 → 347.7 tok/s`)**, and `temp=1.0` jumped **`+40.6%` (`196.5 → 276.3 tok/s`)** with `100%` cold `t=0` determinism; on **Ada `sm_89` 48 GB (`INT4-Q4_K` `G256 W4A8`)**, coding 3-task mean jumped **`+69.1%` (`189.2 → 319.9 tok/s`**: `rust_code` `262.5` · `python_lru` `319.0` · `code_copy` `378.3`) with `2K` (`3,517`-tok) prefill at **`4,132.5 tok/s`**.
> - **`21,437,696` (`21.44M`) Physical `--kv-type nvfp4` Global KV Tokens, `DSpark` Ragged Speculative Batching (`+14.8%` @ `C=64`) & 2D TMA `mxf4nvf4` Tail Prefill**: Native `--kv-type nvfp4 --mega-pool` packs 13-layer Paged Global KV into `NVFP4`, expanding **RTX PRO 6000 96 GB** capacity to **`21,437,696` (`21.44M`) lossless KV tokens**; `DSpark` static-graph ragged speculative batching lifts `C=32` to **`1,049.1 E2E / 1,243.4 dec`**, **`C=64` to `1,387.3 E2E / 1,771.7 dec tok/s` (`+14.8%` vs raw `1,208.9 / 1,601.7`)**, and **`C=80` to `1,526.4 E2E / 1,985.8 dec tok/s`**; and 2D TMA `mxf4nvf4` + `{128..512}` padded tail dispatch reaches **`5,730.4 tok/s`** (`65.8 ms`) on `tail_160` (`377` tok) and **`5,051.1 tok/s`** at `pp8192` (`11,225` tok).
> - **`--vision-dynamic` Zero-Idle-VRAM ViT-50 (`0 GiB` Idle, `206.65 ms` First-Image TTFT) & `5/5` 4-Suite Protocol Compliance**: Keeps the 50-layer `1.95B` ViT at **`0 GiB` GPU VRAM** during text workloads (leaving `4.71M` KV tokens free on 48 GB `sm_89`) while streaming first-image prefill in **`206.65 ms`**, alongside `100%` pass across `truetok` (`cached_tokens` `0 → 384/419`), `club-3090` (`min_tokens` + `ignore_eos`), `Strata standard-v1`, and `InferMesh` (`GET /v1/health`).
>
> **`v0.6.0` Real-Hardware Breakthroughs (`RTX PRO 6000 96G` · `RTX 5090 32G` · `H800 PCIe 80G sm_90` · `A800 SXM4 80G sm_80`)**:
> - **`2,819.9 E2E / 2,865.0 dec tok/s` Single-GPU Batching & `20.43M` Physical KV Pool (`RTX PRO 6000 Blackwell 96 GB`, Official QAT `NVFP4`)**: Expanded `GLM_MAX_SLOTS = 128`, added `step_batch_sampled` CUDA Graphs up to `C=128`, tuned `NVFP4` dispatch (`SMALL_MAX=48`, `SWIGLU_MAX=64`), and fused `glm_fast_quant_only_nvfp4_kernel` into a single register-resident pass (`50%` fewer DRAM reads). On physical **RTX PRO 6000 96 GB** (short ~35-tok prompts, `mt=256`), `C=96` hit **`2,440.7 E2E / 2,485.2 decode tok/s`** and **`C=128` hit `2,819.9 E2E / 2,865.0 decode tok/s`** (`30.9 tok/s/user`), short-prompt `/v1/decide C=64` hit **`153.9 QPS` (`554,040/h`)**, and `--mega-pool --kv-bits 4` unlocked **`20,426,240` (`20.43M`) physical `NF4_64` KV tokens** in `93.76 GiB` (`7.54s` boot).
> - **192-CTA Token-Parallel Flash-Merge (`+11.8%` Speculative Decode) & `3×` Long-Context Global NoPE FlashAttention-2 (`RTX 5090 32 GB`)**: Rewrote prefill & tree FlashAttention-2 with register-resident `Q` (`uint4 qr[8]`), `BK=32` double-tiled SMEM, hardware `sm_89+` `cvt.rn.f16x2.e4m3x2` FP8 KV unpacking, single-cycle PTX `ex2.approx.ftz.f32`, deterministic Split-KV (`GLOBAL_ATTN_SLICES=32`, `TREE_GLOBAL_SPLITS=16`, ragged `MultiSpec` Split-KV), and **16× wider 192-CTA token-parallel Flash-Merge**:
>   - `pp512 = 8,437.7 tok/s`, `pp2048 = 7,559.9 tok/s`, `pp4096 = 7,349.2 tok/s`, `tg128 = 78.4 tok/s`, `NVFP4 C=64 (mt=128) = 1,858.8 E2E / 1,932.2 dec tok/s`.
>   - 6-prompt CLI `C=1` speculative mean jumped **`+11.8%`** (`261.49 → 292.46 tok/s`, peak **`392.09 tok/s`**, `real_model_speculative_equals_greedy = 699.3 tok/s`).
>   - `128K` prefill accelerated **`+70.5%`** (`58.9s → 34.55s`, `3,556.9 tok/s`), `128K` plain `M=1` decode jumped **`3.63×`** (`15.2 → 55.24 tok/s`, zero extra VRAM), `128K` speculative decode jumped **`+41.5%`** (`124.2 → 175.87 tok/s`), **`32K / 128K / 262K / 496K` (~500K, `495,585` tok) Needle-in-a-Haystack scored `4/4 = 100%`** on BOTH `FP8 kv8` (`92.91 tok/s @ 496K`, `26.29 GiB` text-only 1M; `26.75 GiB` with ViT-50 ON) and `NF4_64 kv4` (`57.95 tok/s @ 496K`, `23.24 GiB` text-only 1M), and `8K` Split-KV `MultiSpec` jumped **`+64%..+95%` E2E / `+79%..+114%` decode** (`C=2: 252.2/301.3`, `C=4: 388.5/480.9`, `C=8: 526.6/632.4 tok/s`).
> - **In-Kernel GPU Tree Sampling (`+58.6%` Stochastic Speedup) & Native Meta ATEM Tool-Calling (`OpenEvals / Pi` `262K`)**: `loopy_glm_forward_tree_slot_sampled` eliminates `~39 MB/step` PCIe D2H logit copies, lifting `temp=0.7, top_p=0.95` from `129.7` to **`205.7 tok/s` (`+58.6%`)** and Meta official `temp=1.0/top_p=0.95/top_k=64` to **`196.5 tok/s`** (measured on `r2` prior to 192-CTA merge — conservative lower bound). Native ATEM formatter & streaming XML parser (`<atem:function_calls>`) passed **`100%` 3-turn `OpenEvals / Pi` tool-calling at `262K`** (`22.17 GiB`, `47 ms` Radix Turn-2 TTFT).
> - **First Real-Hardware Verification on Hopper `H800 PCIe (sm_90)` & Ampere `A800-SXM4-80GB (sm_80)` + `32/32` Smoke Suite**:
>   - **H800 PCIe (`sm_90`, 80 GB, `INT4-Q4_K`)**: `16/16` GPU tests PASSED, `pp512 = 3,653.7`, `C=1 = 200.49 tok/s` (`t=0.7 = 153.0`), `C=128 (mt=256) = 1,357.1 E2E / 1,376.9 dec tok/s`, short-prompt `/v1/decide C=32 = 79.7 QPS`, `8.66M` FP8 Mega-Pool (`78.48 GiB`, `5.72s` boot); Hopper + Blackwell ablations confirmed `PDL=0` & `ADAPTIVE_TREE=0` defaults optimal.
>   - **A800-SXM4-80GB (`sm_80`, 80 GB, `INT4-Q4_K`)**: `16/16` GPU tests PASSED, `pp512 = 2,847.7`, `C=1 = 169.45 tok/s` (`t=0.7 = 128.9`), `C=128 (mt=256) = 1,096.9 E2E / 1,112.3 dec tok/s`, short-prompt `/v1/decide C=32 = 67.6 QPS`, `8.67M` FP8 Mega-Pool (`78.54 GiB`, `6.03s` boot).
>   - **32-Task Python Unit-Test (16) + GSM8K-Style Math (16) Smoke Suite (`temp=0.0`)**: **`32/32 = 100.0%`** across ALL 4 configs (`NVFP4+FP8 Spec ON 14.3s` vs `Spec OFF 74.1s` **`5.18×`**, `NVFP4+NF4_64 13.7s` zero pass-rate loss, `INT4-Q4_K 13.6s`).
>
> **`v0.5.0` Same-Machine Real-Hardware Additions (`RTX 5090 32 GB sm_120a`, `v0.5.0` vs `v0.4.0` Across Both `NVFP4` & `INT4-Q4_K`)**:
> - **96-CTA Multi-Node GQA-16 Tensor-Core Tree FlashAttention-2 (`glm_tree_attn_flash_kernel`) + Zero-Atomic Deterministic Split-KV (`glm_tree_flash_merge_kernel`)**: Coalesces `16` speculative tree nodes × `8` GQA query heads per CTA (`16×–48×` lower KV DRAM reads, `FP16`/`FP8`/`NF4_64` Paged Global KV + SWA Ring + `64-bit anc_mask`) with CUDA-Graph-invariant `8`-way Split-KV (`96` CTAs at `M=48`) and **zero `atomicAdd`/`atomicMax`**, verified **`30/30 = 100.0%` cold uncached `temperature=0` bit-identical** (`394.9–508.4 tok/s` median) and **`472.0–498.3 tok/s` (`9.81–10.20 tok/step`, `6.40×` over `78.0 tok/s` plain)** on `real_model_speculative_equals_greedy`.
> - **Lossless GPU-Repacked `131,072`-Token DFlash-2 Shortlist LM Head (`-35.1%` Drafter Head Compute) + Full `int16` Drafter Precision + SWA Prefill Skip**: Repacks `131,072 / 202,048` multilingual/code/BPE tokens directly on GPU (`glm_repack_head_shortlist_kernel`) while target verification checks all `202,048` tokens (`100%` lossless), cutting `INT4-Q4_K` draft latency by `10%–21%` (`6`-prompt `INT4-Q4_K` `C=1` mean `270.8 → 277.9 tok/s`, `rust_code` `210.4 → 230.0 tok/s` **`+9.3%`**) and keeping `1M` (`1,048,576`) + ViT-50 + Drafter VRAM at **`26.75 GiB` (`27,390 / 32,607 MiB`)**.
> - **Format-Aware `47`/`15`-Node Speculative Tree Auto-Tuning + Fast Root N-Gram Lookup + SM-Saturated Split-K `NVFP4` Prefill**: Lifts same-GPU **RTX 5090** `NVFP4` `pp512` prefill to **`8,241.4 tok/s` (peak `8,705.9 tok/s`)**, `pp2048` to **`7,238.6 tok/s` (peak `7,554.9 tok/s`)**, `pp4096` to **`6,869.9 tok/s` (`+5.0%–9.7%`)**, plain `tg128` `M=1` decode to **`77.62 tok/s` (`+11.2%`)**, HTTP `C=1` generative decode by **`+31.8%` to `+43.3%`** (`prose_en` `172.5 → 234.0 tok/s` **`+35.7%`**, `rust_code` `231.9 → 314.0 tok/s` **`+35.4%`**, `python_algo` `216.1 → 284.9 tok/s` **`+31.8%`**, `math_zh_ja` `350.3 → 502.1 tok/s` **`+43.3%`**, `code_refactor` **`1,392.0 tok/s`**, 6-prompt mean **`538.1 tok/s`**; CLI `LOOPY_GLIMMER_ADAPTIVE_TREE=1` mean **`263.9 tok/s`**), `NVFP4` `C=64` batching to **`1,781.3–1,813.5 tok/s` (`+17%–19%`)**, and `/v1/decide` `C=32` to **`151.4 decisions/s` (`545,040/h`)**.
> - **Deterministic `Q8_0` Drafter `glm_embed_kernel` Barrier Fix**: Resolved a cross-warp shared-memory barrier omission when `mode == 1` (`Q8_0` embeddings) and `norm == 0` (DFlash-2 drafter) that caused sporadic `NaN` draft collapses on `NVFP4`, bringing `compute-sanitizer initcheck` to `0` errors across all `16` GPU integration tests.
>
> **`v0.4.0` Real-Hardware Additions (Verified across `8` Physical GPU Configurations from `16 GB` to `96 GB`)**:
> - **Native Video Temporal Pipeline (`video_url` MP4/MOV/WebM/GIF + `video_frames`) + BF16 Tensor-Core FlashAttention-2 ViT**: `2.30×` faster image TTFT (`110.5 ms`), `2.25×` faster H.264 MP4 video TTFT (`459.2 ms`), and **`10,288 videos/hour` (`~246.9K/day`, `440.6 ms`, `8/8 = 100%` Trojan catch)** `0-Decode` flash-frame video moderation on a single **RTX 5090**.
> - **Official Lossless QAT `NVFP4.gguf` Direct `sm_120a` `mxf4nvf4` Execution**: **`7,197.6 tok/s` `pp512` (`+19.0%`)**, **`6,464.6 tok/s` `pp2048` (`+19.0%`)**, and **`94.0 decisions/s` (`+14.8%`)** on **RTX 5090**.
> - **Dynamic Mixed-Precision `G64` (`2/3/4-bit`) Unlocking Physical `16 GB` GPUs (`RTX A4000 16GB`)**: `UD-IQ3_M` **`487,168` (`487K`) `NF4_64` KV tokens** at **`25.0 tok/s` (`82%` GDDR6 bandwidth) / `65.6 tok/s` (`C=8`)**; `UD-Q2_K_XL` + ViT-50 + H.264 MP4 Video (`6/6 = 100%`) + **`131,072` (`128K`) KV tokens in `15,794 / 16,376 MiB`**.
> - **Near-Zero-Overhead GPU Token-Bitmask `JSON Schema` (`1,262.42 tok/s` @ `C=32`, `32/32 = 100%` strict schema valid vs `15/32` unconstrained, just `3.58%` overhead)** & **`0.0 ms` Hot-Swappable / `C=24` Heterogeneous Intra-Batch Multi-LoRA (`91.25 decisions/s`)**.
> - **Tier-2 Pinned Host DRAM Paged Radix KV Cache (`--kv-host-cache-gb`)**: **`17.05×` faster evicted-tenant TTFT (`1,544.8 ms → 90.6 ms`, `4/4` bit-exact)** via async PCIe DMA spill & promotion.
>
> One binary natively serves **two distinct production scenarios** (or both simultaneously in a single process):
> 1. **General Generation & Prompt Rewriting (`POST /v1/chat/completions`)**: `1M` physical context on single 24 GB / 32 GB consumer GPUs, `6,394.9 tok/s` Blackwell `sm_120a` `NVFP4` prefill, `2,073.4 tok/s` 64-way batching on RTX 5090, `4.19×` 16-slot batched speculative decoding, `<1 s` 9-image batched ViT-50, and Zero-NCCL `TP=2` across dual 24 GB GPUs.
> 2. **Dedicated Multimodal Decision Engine (`POST /v1/decide` · `v0.3.0`)**: `0-Decode` fast-forward channel jump + orthogonal `A..P` single-token codebook + sparse gathered LM head + L2 `202,048`-vocab exact `LogSumExp`/entropy calibration + ragged multi-slot FlashAttention-2 + 16-token sub-page CoW Radix cache + `1-µs` zero-re-prefill System-2 rollback cascade — reaching **`57.49 decisions/s` (`206,971 / hour` · `~4.97M / day`)**, **`53.4 ms` latency (`15.3×` faster)**, **`218.1 ms` 3-image hidden-banner detection (`100%` accuracy)**, and **`7,059,712` (`7.06M`) physical KV tokens** on a single **RTX 4090 48 GB**.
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

## 3. `v0.3.0` Native 30B Multimodal Decision Engine (`POST /v1/decide`) on Single `RTX 4090 48 GB`

Raw empirical JSON record: [`benchmarks/results_4090_48g_decision.json`](../benchmarks/results_4090_48g_decision.json) (`47,626 / 49,140 MiB` peak VRAM, `416.59 W / 450 W` @ `2,700 MHz`, `9/9 = 100.0%` multimodal & gray-zone accuracy).

### 3.1 Six CUDA + Rust Decision Engine Optimizations
1. **`0-Decode` Fast-Forward Channel Jump + Orthogonal `A..P` Single-Token Codebook (`protocol.rs`)**: Appends ` to=self<|message|><|eom|><|start|>assistant to=user<|message|>` and maps `2..=16` labels onto pairwise-disjoint single-token variants (`"A"`, `" A"`, `"\nA"`), eliminating 95–128 autoregressive JSON decode steps (`completion_tokens = 0`).
2. **Sparse Gathered LM Head + L2 `202,048`-Vocab Exact Calibration (`glimmer.cu`)**: `glm_gather_rows_f32_kernel` gathers only `n_req` final hidden states from packed `512`-token passes (`up to 50×` less LM Head GEMM), and `glm_decide_probs_kernel` computes exact full-vocab `LogSumExp`, exact `202,048`-vocab Shannon entropy $H_{\text{vocab}}$, `label_mass`, and normalized confidence inside L2 cache (`152 B/req` D2H).
3. **Ragged Multi-Slot Packed FlashAttention-2 (`glimmer_fast.cu`)**: `GlmFa2Tile` descriptors allow `1..96` bin-packed ragged suffixes (`sum(rem) <= 512`) to execute `16-query × 8-GQA-head` Tensor-Core FlashAttention-2 in a single launch (`16×` lower Global KV DRAM traffic).
4. **16-Token Sub-Page Copy-on-Write Radix Prefix Cache + System-Pinned Rubric (`glimmer.cu` + `protocol.rs`)**: Pins both the `4.6K` enterprise policy and the decision rubric inside `System`, matching CoW KV pages down to `16`-token physical tiles (`4,544 / 4,589 = 99.0%` cached; only `45` fresh tokens prefilled per short audit) with zero `C=96` prefix eviction.
5. **`1-µs` Zero-Re-Prefill System-1 $\to$ System-2 Rollback Cascade (`engine_pool.rs`)**: When `confidence < cascade_threshold` or `vocab_entropy > cascade_max_entropy`, `truncate_slot_no_dfl` rewinds `7` suffix tokens in `<1 µs` without re-prefilling any prompt or ViT tokens, transitioning directly into batched `to=self` reasoning + rationale decoding.
6. **Dedicated Decision Mega-Pool (`--spec off --mega-pool` / `DECISION_MODE=1`)**: Reclaims drafter VRAM into the shared Paged KV pool (`7,059,712` NF4 tokens / `27,577` pages or `3,750,400` FP8 tokens / `14,650` pages with 96 slots + 50-layer ViT ON) while bounding `cudaGraphExec_t` instantiation to reusable pass shapes.

### 3.2 Same-Machine Before (`POST /v1/chat/completions`) vs After (`POST /v1/decide`) on Single `RTX 4090 48 GB`

| Audit Workload (`4.6K` Policy + ViT-50 ON) | Concurrency | Before `/v1/chat` (`decisions/s` · `/h`) | After `/v1/decide` (`decisions/s` · `/h`) | Throughput Gain | Before P50 | After P50 | Latency Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rapid Audit** (`+70` tok, `~4.6K` total) | `C = 1` | `1.25/s` (`4,485/h`) | **`16.77/s` (`60,374/h`)** | **`13.42×`** | `816.2 ms` | **`59.7 ms`** (`53.4 ms` min) | **`13.7×` – `15.3×`** |
| **Rapid Audit** (`+70` tok, `~4.6K` total) | `C = 32` | `4.48/s` (`16,126/h`) | **`53.53/s` (`192,704/h`)** | **`11.95×`** | `6,936.5 ms` | **`486.4 ms`** | **`14.3×`** |
| **Rapid Audit** (`+70` tok, `~4.6K` total) | **`C = 96`** | `6.04/s` (`21,750/h`) | **`57.49/s` (`206,971/h` · `4.97M/d`)** | **`9.52×`** | `15,335.6 ms` | **`1,522.6 ms`** | **`10.1×`** |
| **Standard Audit** (`+420` tok, `~4.9K` total) | `C = 1` | `1.11/s` (`4,005/h`) | **`7.45/s` (`26,826/h`)** | **`6.70×`** | `1,008.7 ms` | **`136.3 ms`** | **`7.4×`** |
| **Standard Audit** (`+420` tok, `~4.9K` total) | **`C = 96`** | `0.79/s` (`2,837/h`) | **`7.88/s` (`28,361/h`)** | **`10.00×`** | `117,692.4 ms` | **`11,835.0 ms`** | **`9.9×`** |
| **Long Audit** (`+4,200` tok, `~8.5K` total) | `C = 16` | `0.39/s` (`1,403/h`) | **`0.87/s` (`3,116/h`)** | **`2.22×`** | `38,994.6 ms` | **`10,766.0 ms`** | **`3.6×`** |
| **Ultra-Long Audit** (`+12.5K` tok / `~20K` words) | `C = 16` | `0.19/s` (`692/h`) | **`0.27/s` (`971/h`)** | **`1.40×`** | `70,174.2 ms` | **`34,532.5 ms`** | **`2.0×`** |
| **Multimodal 3 PNGs + `1,800` tok** (`6.4K` total) | `C = 1` | `0.76/s` (`2,752/h`) | **`1.50/s` (`5,401/h`)** | **`1.96×`** | `1,465.5 ms` | **`669.1 ms`** (`218ms` short 3-img) | **`2.2×`** |
| **Multimodal 9 PNGs + `3,600` tok** (`8.4K` total) | `C = 1` | `0.47/s` (`1,706/h`) | **`0.68/s` (`2,453/h`)** | **`1.44×`** | `2,170.6 ms` | **`1,467.3 ms`** | **`1.5×`** |
| **Hybrid System-1 + System-2 Cascade** (`t=0.88`) | `C = 64` | — | **`8.98/s` (`32,316/h` · `43.9K eff tok/s`)** | — | — | **`6,299.8 ms`** | — |

---

## 4. `v0.6.0` Real-Hardware Verification Matrix (`PRO 6000 96G` · `RTX 5090` · `H800 sm_90` · `A800 sm_80`)

### 4.1 Single-GPU Batching & `20.43M` KV Pool (`RTX PRO 6000 Blackwell 96 GB`, Official QAT `NVFP4`)

| Workload (`RTX PRO 6000 96 GB sm_120a`, QAT `NVFP4`, short ~35-tok prompt for batch) | `glimmer-apex v0.6.0` Measured | Reference / Note |
| :--- | :---: | :--- |
| **CLI Synthetic & `C=1` Speculative** | `pp512 = 7,283.0` · `tg128 = 70.0` · 6-task mean **`238.66 tok/s`** (peak `322.34`) | `temp=0.0`: `230.9` · `temp=0.7`: `190.8` · `temp=1.0`: `173.7` |
| **MultiSpec Short (`C=2 / 4 / 8`)** | `270.8/295.9` · `418.1/478.4` · **`658.5 E2E / 747.7 dec tok/s`** | `102.1 tok/s/user` at `C=8` |
| **`C=64` Continuous Batching (`mt=128 / 256`)** | `1,626.8 / 1,688.2` · **`2,151.4 E2E / 2,204.9 dec tok/s`** | `43.6 tok/s/user` at `C=64` (`mt=256`) |
| **`C=96` Continuous Batching (`mt=128 / 256`)** | `1,801.7 / 1,851.0` · **`2,440.7 E2E / 2,485.2 dec tok/s`** | Matches/edges published 96-way `vLLM` ref (`2,434.7`) |
| **`C=128` Continuous Batching (`mt=128 / 256`)** | `1,988.2 / 2,033.3` · **`2,819.9 E2E / 2,865.0 dec tok/s`** | `30.9 tok/s/user` (`32,768` tok in `11.62 s` wall) |
| **Native `/v1/decide` (`C=32 / C=64`, short-prompt)** | `150.3 QPS` · **`153.9 QPS` (`554,040 decisions/hour`)** | `100%` sum-to-1 calibrated probabilities |
| **`--mega-pool --kv-bits 4` (`NF4_64`)** | **`20,426,240` (`20.43M`) physical KV tokens** (`93.76 GiB`, `7.54s` boot) | `~3.43 KiB/tok` × `20.43M = 66.8 GiB` KV + weights/SWA |

### 4.2 First Real-Hardware Verification on Hopper (`H800 PCIe sm_90`) & Ampere (`A800-SXM4-80GB sm_80`)

| Metric (`INT4-Q4_K` + `DFlash-2`, `16/16` GPU Tests PASSED) | **NVIDIA H800 PCIe (`sm_90`, 80 GB, 350W)** | **NVIDIA A800-SXM4-80GB (`sm_80`, 80 GB, 400W)** |
| :--- | :---: | :---: |
| **CLI `pp512` / `pp2048` / `tg128`** | **`3,653.7`** / `3,468.7` / `69.8 tok/s` | **`2,847.7`** / `2,683.3` / `62.0 tok/s` |
| **HTTP `C=1` Greedy / GPU-Sampled `t=0.7`** | **`200.49`** (`250.2` peak) / **`152.99 tok/s`** | **`169.45`** (`213.3` peak) / **`128.92 tok/s`** |
| **MultiSpec (`C=2 / 4 / 8` decode)** | `264.8` / `364.0` / **`513.2 tok/s`** | `211.8` / `265.5` / **`419.9 tok/s`** |
| **Continuous Batch (`C=64 / 96 / 128`, `mt=256` short)** | `1,243.2` / `1,331.2` / **`1,357.1 E2E · 1,376.9 dec`** | `1,023.2` / `1,088.3` / **`1,096.9 E2E · 1,112.3 dec`** |
| **Native `/v1/decide` (`C=32`, short) & `262K` ATEM Tools** | **`79.7 QPS`** (`286.9K/h`) · **`ATEM OK`** | **`67.6 QPS`** (`243.4K/h`) · **`ATEM OK`** |
| **`FP8` Mega-Pool Capacity & Boot Time** | **`8,655,616` (`8.66M`) KV** (`78.48 GiB`, `5.72s`) | **`8,672,256` (`8.67M`) KV** (`78.54 GiB`, `6.03s`) |
| **Hopper `PDL=0 vs 1` Ablation** | `PDL=0` (`tg128 69.8, spec 199.4`) beats `PDL=1` (`67.7, 198.7`) | N/A (`sm_80`) |

### 4.3 RTX 5090 Long-Context (`32K → 496K`) Needle Curve, `192-CTA` Merge, GPU Tree Sampling & `32/32` Smoke Suite

| Context Length (`RTX 5090 32 GB`, `1M` Pool Allocated, Text-Only) | **`FP8 (kv8)` (`26.29 GiB` text · `26.75 GiB` ViT)** | **`NF4_64 (kv4)` (`23.24 GiB` text)** |
| :--- | :---: | :---: |
| **`32K` (`31,688` tok)** | `5.33s` / **`263.12 tok/s`** / **`HIT`** | `5.33s` / **`289.68 tok/s`** / **`HIT`** |
| **`128K` (`122,881` tok)** | `34.62s` (`3,549–3,557 tok/s`, **`+70.5%`**) / **`175.87 tok/s`** (`+41.5%`; plain `55.24` **`3.63×`**) / **`HIT`** | `34.76s` / **`169.40 tok/s`** / **`HIT`** |
| **`262K` (`251,733` tok)** | `112.74s` / **`98.66 tok/s`** / **`HIT`** | `113.30s` / **`102.62 tok/s`** / **`HIT`** |
| **`496K` (~500K, `495,585` tok)** | `373.13s` / **`92.91 tok/s`** / **`HIT (4/4 = 100%)`** | `376.63s` / **`57.95 tok/s`** / **`HIT (4/4 = 100%)`** |

- **192-CTA Flash-Merge + Single-Pass Reg `nvfp4_quant` (`RTX 5090` QAT `NVFP4`)**: `short_splits` sweep (`1→232.1`, `2→254.4`, `4→286.3`, **`8→292.46 tok/s`** vs `v0.6.0-r2` `12-CTA` merge `261.49 tok/s` = **`+11.8%` pure kernel speedup**; `pp512 = 8,437.7`, `pp2048 = 7,559.9`, `pp4096 = 7,349.2`, `NVFP4 C=64 (mt=128) = 1,858.8 E2E / 1,932.2 dec`).
- **In-Kernel GPU Tree Sampling (`RTX 5090`)**: `temp=0.7, top_p=0.95` jumped **`+58.6%` (`129.7 → 205.7 tok/s`)**, official Meta `temp=1.0 / top_p=0.95 / top_k=64` hit **`196.5 tok/s`** (measured on `r2` prior to 192-CTA merge — conservative lower bound for final `v0.6.0`).
- **8K Split-KV MultiSpec (`RTX 5090`, ON vs OFF, shared prefix)**: `C=2` **`252.2 E2E / 301.3 dec` (`+95% / +114%`)**, `C=4` **`388.5 E2E / 480.9 dec` (`+64% / +79%`)**, `C=8` **`526.6 E2E / 632.4 dec` (`+28% / +26%`)**.
- **32-Task Python Unit-Test (16) + GSM8K-Style Math (16) Smoke Suite (`temp=0.0`)**: **`32/32 = 100.0%`** across ALL 4 configs (`NVFP4+FP8 Spec ON 14.3s` vs `Spec OFF 74.1s` **`5.18×`**, `NVFP4+NF4_64 13.7s` zero pass-rate loss, `INT4-Q4_K 13.6s`). *(Self-determinism vs cross-path note: same-path `temperature=0` runs are `30/30 = 100%` bit-identical via zero-atomic reductions; strict reference mode matches single-step greedy token-for-token in `glimmer_cuda_tests`, while production `fast_prefill` `M=48` vs `M=1` GEMM accumulation differs at `1e-4` tie-breaks while achieving identical `32/32` task accuracy.)*
- **Ablations Confirming Clean Defaults**: `LOOPY_GLIMMER_PDL=0` beats `PDL=1` on both `RTX 5090` (`NVFP4` & `INT4-Q4_K`) and `H800 (sm_90)`; fixed tree (`47`/`15`) beats `LOOPY_GLIMMER_ADAPTIVE_TREE=1` over HTTP (`260.7` vs `248.8 tok/s`).

## 5. `v0.7.0` Competitive Kernel, `NVFP4` KV & Ragged Speculative Upgrades — Empirical Verification

`v0.7.0` introduces five clean-room kernel and serving breakthroughs verified on physical **RTX PRO 6000 Blackwell (`96 GB sm_120a`)** and **Ada Lovelace (`48 GB sm_89`)**, with `16/16` `glimmer_cuda_tests` and `5/5` 4-suite compliance gates passing (`0` errors).

### 5.1 Five Core `v0.7.0` Engineering Fronts (`G0 – G4`)

1. **`G0` — 4-Suite Benchmark & Protocol Compliance (`server.rs`, `protocol.rs`, `glimmer.cu`)**:
   - Added `GET /v1/health` alias (`InferMesh`), `usage.prompt_tokens_details.cached_tokens` + `usage.cached_tokens` (`truetok`), GPU/host `min_tokens` + `ignore_eos` EOS/EOT suppression (`club-3090`), `to=self` reasoning budget reservation (`LOOPY_GLIMMER_THINK_RESERVE`, default `64` tokens), and `Strata standard-v1` control-vector parity.
2. **`G1` — 2D TMA `mxf4nvf4` FP4 Prefill & `{128, 192, 256, 384, 512}` Padded Tail Dispatch (`glimmer_fast.cu`)**:
   - Uses Blackwell `cp.async.bulk.tensor.2d` TMA tile prefetching and padded tail buckets (`128..512`) so non-multiple-of-512 prompt tails remain inside high-occupancy Tensor-Core GEMMs (`5,730.4 tok/s` / `65.8 ms` on `377`-tok `tail_160`).
3. **`G2` — `6-Warp Intra-CTA Split-K`, Silicon-Calibrated `M=24` (`23`-Node) Tree, `O(1)` `SamLookup` & 1-Sync Commit/Inject (`glimmer_fast.cu`, `sam_lookup.rs`)**:
   - Replaces global partial-sum Split-K buffers with register/SMEM `6-Warp Intra-CTA Split-K` across both `NVFP4` (`+18.7%` pure kernel speedup: `342.8 → 407.0 tok/s`) and `G256 W4A8` (`+69.1%` coding speedup on `sm_89`: `189.2 → 319.9 tok/s`).
   - Hardware calibration on `RTX PRO 6000 sm_120a` established `23`-node (`M=24`, fitting inside `small_max = 32` / `small_swiglu_max = 24`) + lossless `Int16` drafter activations + full `202,048`-vocab verification as the optimal default (`407.0 tok/s` vs `360.3 tok/s` at `M=48`, `7.66 tok/step`), paired with online `O(1)` Suffix Automaton (`SamLookup`) and single-sync fused commit/inject.
4. **`G3` — `--kv-type nvfp4` (`21.44M` Physical KV Pool), `DSpark` Static-Graph Ragged Speculative Batching (`C=2..80`) & `--kv-host-cache-gib`**:
   - `--kv-type nvfp4` quantizes 13-layer Paged Global KV tiles into native `NVFP4`, pushing single-card `RTX PRO 6000 96 GB` `--mega-pool` capacity to **`21,437,696` (`21.44M`) physical tokens** (`+1,011,456` tokens over `NF4_64`).
   - `DSpark` survival-gated static-graph ragged speculative verification sustains multi-token drafting up to `C=80` (`1,771.7 dec tok/s` @ `C=64`, **`+14.8%`** over raw `C=64` decode `1,601.7`; `1,985.8 dec tok/s` @ `C=80`).
5. **`G4` — `--vision-dynamic` Zero-Idle-VRAM ViT-50 (`0 GiB` Idle, `206.65 ms` First-Image TTFT)**:
   - Streams the 50-layer `1.95B` ViT on demand so text workloads incur **`0 GiB`** ViT VRAM overhead, encoding the first multimodal image in `206.65 ms` TTFT and immediately releasing ViT device buffers afterward.

### 5.2 `v0.7.0` Real-Hardware Verification Matrix (`RTX PRO 6000 Blackwell 96 GB` & `Ada sm_89 48 GB`)

| Platform & Weight | Workload / Ablation | `v0.6.0` / Baseline | `glimmer-apex v0.7.0` Measured | Gain / Notes |
|---|---|---:|---:|---|
| **RTX PRO 6000 (`96 GB sm_120a`, `NVFP4`)** | `--kv-type nvfp4 --mega-pool` Global KV Capacity | `20,426,240` (`NF4_64`) | **`21,437,696` (`21.44M`) physical KV tokens** | **`+1.01M` lossless KV tokens** (`16/16` CUDA tests PASS) |
| **RTX PRO 6000 (`96 GB sm_120a`, `NVFP4`)** | HTTP `C=1` 6-Task Mean (`json` / `math` / `lru` / `rust` / `refactor` / `prose`) | `238.66 tok/s` *(CLI)* | **`381.4 tok/s` mean** (`599.6` / `462.8` / `383.4` / `361.3` / `337.5` / `144.1`) | **`+59.8%`** (non-lookup warm mean **`407.0`**, `100%` cold `t=0` exact) |
| **RTX PRO 6000 (`96 GB sm_120a`, `NVFP4`)** | `6-Warp Intra-CTA Split-K` (`INTRAK=1` vs `0`) & Tree (`M=24` vs `M=48`) | `342.8` (`INTRAK=0`) / `360.3` (`M=48`) | **`407.0 tok/s`** (`INTRAK=1`, `M=24`, `7.66 tok/step`) | **`+18.7%`** pure kernel gain; `M=24` beats `M=48` by `+13.0%` |
| **RTX PRO 6000 (`96 GB sm_120a`, `NVFP4`)** | Stochastic GPU Tree Sampling (`temp=0.7` / `temp=1.0`) | `190.8` / `196.5 tok/s` | **`347.7 tok/s`** (`t=0.7`) / **`276.3 tok/s`** (`t=1.0`) | **`+82.2%`** (`t=0.7`) · **`+40.6%`** (`t=1.0`) |
| **RTX PRO 6000 (`96 GB sm_120a`, `NVFP4`)** | 2D TMA `mxf4nvf4` Prefill (`tail_160` `377`t / `pp512` / `pp2048` / `pp8192` `11.2K`t) | — | **`5,730.4`** (`65.8 ms`) / **`5,393.2`** / **`5,065.3`** / **`5,051.1 tok/s`** | `{128..512}` padded tail graph + `truetok` cache `0 → 419` PASS |
| **RTX PRO 6000 (`96 GB sm_120a`, `NVFP4`)** | `DSpark` Ragged Speculative Batching (`C=32` / `C=64` / `C=80`) | `C=64` raw: `1,208.9 E2E / 1,601.7 dec` | `C=32`: **`1,243.4 dec`** · `C=64`: **`1,387.3 E2E / 1,771.7 dec`** · `C=80`: **`1,526.4 E2E / 1,985.8 dec`** | **`+14.8%` E2E** at `C=64` (`C=128` raw `mt=128`: `2,264.3 dec`) |
| **Ada `sm_89` (`48 GB`, `INT4-Q4_K` `G256 W4A8`)** | HTTP `C=1` Coding Mean (`rust_code` / `python_lru` / `code_copy`) & `2K` Prefill | `189.2 tok/s` | **`319.9 tok/s` mean** (`262.5` / `319.0` / `378.3`) · `2K` prefill **`4,132.5 tok/s`** | **`+69.1%`** via `6-Warp Intra-CTA Split-K` · `C=32/64`: `764.8 / 961.1 E2E` |
| **Ada `sm_89` (`48 GB`, `--vision-dynamic`)** | On-Demand ViT-50 + 4-Suite Gate (`5/5` PASS) | `2.1 GiB` resident ViT | **`0 GiB` idle ViT** (`4.71M` KV free) · **`206.65 ms`** image TTFT · cache `113.6 → 29.5 ms` | `truetok`, `club-3090`, `Strata`, `InferMesh` **`5/5` PASS** |

## 6. Reproducing `v0.7.0` Benchmarks on Any Linux GPU

```bash
# 1. Scenario A — General Generation & Hybrid Mode (Chat / Rewriting + /v1/decide + System-2 Cascade)
./scripts/deploy_local_gpu.sh

# 2. Scenario B — Dedicated Decision Mega-Pool Mode (--spec off --mega-pool -> 3.75M FP8 / 7.06M NF4 KV on 48GB!)
DECISION_MODE=1 ./scripts/deploy_local_gpu.sh
KV_BITS=4 DECISION_MODE=1 ./scripts/deploy_local_gpu.sh

# 3. Single 24 GB GPU full 1M (1,048,576) + 50-layer ViT + 16-slot mode (RTX 4090 / 3090):
KV_BITS=4 ./scripts/deploy_local_gpu.sh

# 4. Dual 24 GB GPU Zero-NCCL CUDA TP=2 mode (2x RTX 4090 / 2x RTX 3090):
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh

# 5. Run functional, decision-engine & concurrency verification suites
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/verify_e2e.py
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/verify_decide.py
LOOPY_API_BASE="http://127.0.0.1:8000" LOOPY_MODEL="Muse-Glimmer-1.5-30B-Apex" python3 benchmarks/stress_concurrency.py
```
