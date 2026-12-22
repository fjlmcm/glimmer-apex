# Changelog

All notable changes to **`glimmer-apex`** are documented in this file.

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
