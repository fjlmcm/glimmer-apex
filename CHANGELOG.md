# Changelog

All notable changes to **`glimmer-apex`** are documented in this file.

## [0.3.0] - 2026-12-22

### Added & Verified on Real Hardware (`RTX 4090 48G` — `47,626 / 49,140 MiB`, `416.6 W` Peak)
- **Native 30B Multimodal Decision Engine (`POST /v1/decide`) — One Engine, Dual Scenarios (General Generation + Dedicated Decision)**:
  - **`0-Decode` Fast-Forward Channel Jump + Orthogonal `A..P` Single-Token Codebook (`protocol.rs`)**: Bypasses autoregressive JSON/CoT generation by fast-forwarding Glimmer's empty `to=self` block directly into `to=user` (`0` completion tokens) across `2..=16` arbitrary business labels, cutting single-request `4.6K`-policy moderation latency from `816.2 ms` to **`53.4 ms` (`15.3×` faster)** with **`9/9 = 100.0%`** accuracy (including **`218.1 ms`** 3-image hidden spam-banner detection).
  - **Sparse Gathered LM Head + L2 `202,048`-Vocab Exact Calibration (`glimmer.cu`)**: Added `glm_gather_rows_f32_kernel` (up to `50×` less LM Head compute on packed passes) and `glm_decide_probs_kernel` (computes exact `202,048`-vocab `LogSumExp`, Shannon entropy $H_{\text{vocab}}$, `label_mass`, and calibrated probabilities inside GPU L2 cache, transferring only `152 B/req`).
  - **Ragged Multi-Slot Packed Causal FlashAttention-2 (`glimmer_fast.cu` + `engine_pool.rs`)**: Added `GlmFa2Tile` descriptors so `1..96` ragged suffix requests bin-packed into a single pass execute `16-query × 8-GQA-head` Tensor Core FlashAttention-2 (`16×` lower Global KV DRAM reads), driving single **RTX 4090 48G** rapid policy audit throughput to **`57.49 decisions/s` (`206,971 / hour` · `~4.97M / day` · `263,851 effective tok/s`, `9.5×–13.4×` over `/v1/chat`)**.
  - **16-Token Sub-Page Copy-on-Write Radix Prefix Cache + System-Pinned Rubric (`glimmer.cu` + `protocol.rs`)**: Refined CoW Radix page matching from `256` tokens down to **`16`-token physical tiles** (benefiting both `/v1/decide` and `/v1/chat/completions`!) and pinned the decision rubric inside the `System` block (`4,544 / 4,589 = 99.0%` zero-copy hit; `10.0×` higher throughput at `C=96` on `420`-token submissions with zero prefix-eviction collapse).
  - **`1-µs` Zero-Re-Prefill System-1 $\to$ System-2 Rollback Cascade (`engine_pool.rs`)**: Uncertain or high-entropy gray-zone submissions automatically roll back `7` suffix tokens in-place (`truncate_slot_no_dfl` in `<1 µs`, zero prompt or ViT re-prefill) and transition seamlessly into batched `to=self` reasoning + verdict generation (`32,316 decisions/hour` @ `C=64`).
  - **Dedicated Decision Mega-Pool CLI Flag (`--mega-pool` / `DECISION_MODE=1`)**: Expands shared Paged KV across all remaining VRAM (`--spec off --mega-pool` unlocks **`7,059,712` (`7.06M`) NF4 KV tokens** or **`3,750,400` (`3.75M`) FP8 KV tokens** alongside 96 slots + 50-layer ViT on a single 48 GB GPU, with bounded CUDA Graph capture for ragged chunks).

## [0.2.0] - 2026-12-22

### Added & Verified on Real Hardware (`RTX 5090 32G`, `RTX 4090 24G`, `2× RTX 4090 48G TP=2`)
- **Blackwell `sm_120a` Native Hardware `NVFP4` (`mxf4nvf4`) + FMA Tiled GEMM (`--nvfp4 3` default, `LOOPY_GLIMMER_NVFP4_MIN=128`)**:
  - Added inline PTX `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X` Tensor Core GEMM + `glm_nvfp4_quant_kernel` (`glimmer_fast.cu`) for `n >= 128` passes, reaching **`6,394.9 tok/s`** `pp512` prefill (`+9.0%` over INT8) and **`2,073.4 tok/s` (`t=0.0`) / `1,869.4 tok/s` (`t=0.7`)** 64-way continuous batching (`+16.1%` over `v0.1.0`) on a single 32 GB RTX 5090.
- **Multi-Slot Batched Speculative Decoding (`C = 2 .. 16`)**:
  - Added `loopy_glm_dfl_draft_batch` + `loopy_glm_step_batch_spec` (`16` drafter slots on `>=32 GB` & `TP=2`, `4` slots on `1× 24 GB`) with per-slot bounded Copy-Lookup, accelerating `C=2..8` coding by **`1.39× – 2.57×`** and code refactoring by **`2.24× – 4.19×`** (`516.8 tok/s` @ `C=2`, `926.8 tok/s` @ `C=4`, `1,041.7 tok/s` @ `C=8`).
- **`--kv-bits 4` `NF4_64` 4-Bit Paged Global KV + Non-Power-of-Two Compact SWA Rings + Scratch Slab Aliasing**:
  - Reduced SWA ring footprint by `~38%` and aliased non-overlapping intra-pass target/drafter float buffers, enabling **all `64` slots + ViT-50 + full `1M` FP8 KV in `29.26 GiB` on 32 GB RTX 5090** and unlocking **full `1,048,576` (`1M`, `4,096` pages) physical context + 50-layer ViT + 16 slots in `22.46 GiB` on a single `24 GB RTX 4090` (`2.50×` multimodal KV capacity unlock)**.
- **256-Token Block-Hashed Paged Radix Prefix Cache (Copy-on-Write)**:
  - Added CoW global KV page sharing + target/drafter SWA ring tail snapshots, cutting `21.5K – 27.1K` shared-prefix TTFT from `5,606.9 ms` to **`144.9 ms` (`38.7×` faster TTFT)** with zero duplicate global KV VRAM across concurrent clients.
- **Multi-Query Causal FlashAttention-2 Prefill & Single-Pass Batched Multi-Image ViT-50**:
  - Added register-grouped 16-query-head GQA causal FlashAttention-2 prefill (`46.9K` prefill **`1.66×` faster** at `3,690.9 tok/s`, `-8.36 s` TTFT) and parallel host RGB decode + GPU Lanczos3 resize + single-pass batched ViT-50 (**`9` images + `1.6K` tokens in `948.3 ms` TTFT**, `0` extra VRAM).
- **Zero-NCCL Event-Driven CUDA `TP = 2` Multi-GPU Tensor Parallelism (`--tp 2` / `GLIMMER_TP=2`)**:
  - Added dual-stream cross-device `cudaEventRecord` + `cudaStreamWaitEvent` synchronization over direct P2P BAR or portable UVA zero-copy mapped rings, verified on `2× RTX 4090 (2×24 GB)` across dual-NUMA `SYS` PCIe (`64` slots + `16`-slot MultiSpec + ViT-50 + full `1M` FP8 KV, **`206.2 tok/s` `C=1` coding `+22.6%`**, **`987.8 tok/s` `C=64` batch `+61.5%`**).

## [0.1.0] - 2026-12-21

- Initial open-source release verified across 6 physical NVIDIA GPUs (`RTX 5090 32G`, `RTX PRO 6000 Blackwell 96G`, `Modded RTX 4090D 48G`, `RTX 4090 24G`, `RTX 3090 24G`, `NVIDIA L4 22.5G ECC`) with hybrid SWA circular rings + 256-token Paged FP8 KV, `Q8_32` 50-layer Tensor-Core ViT (`-48%` VRAM), zero-re-prefill Draft-Tree → 96-slot continuous batching handoff, L2-fused GPU multinomial sampling (`6.66×`), and 51-layer fused `--cvec`.
