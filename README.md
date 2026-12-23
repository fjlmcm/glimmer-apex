# Glimmer-Apex (`v0.5.0`)

**One Custom-Rewritten CUDA + Rust Engine, Two Extreme Weapons for Meta Muse Glimmer 1.5 (30B): `1M` Context on 24G/32G (`128K–487K` on 16G!), `8,241–8,706 tok/s` QAT `NVFP4` Prefill, `538 tok/s` Mean (`314 tok/s` Rust · `502 tok/s` Math · `1,392 tok/s` Refactor) `100%`-Deterministic Speculative Decode & Native Video (`POST /v1/chat/completions`) + `545,040 decisions/hour` (`151.4/s`) & `10,288 videos/hour` Flash-Frame Moderation (`POST /v1/decide`)**

[![Release](https://img.shields.io/badge/Release-v0.5.0-f59e0b.svg)](CHANGELOG.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![CUDA 11.8–13.0](https://img.shields.io/badge/CUDA%2011.8--13.0-sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120a-76B900.svg)](crates/loopy-cuda/kernels)
[![Context](https://img.shields.io/badge/Context-16G%20487K%20%C2%B7%2024G%2F32G%201M%20%C2%B7%2048G%207.06M-purple.svg)](docs/ARCHITECTURE_AND_BENCHMARKS.md)
[![Decision & Video](https://img.shields.io/badge/Decision%20%26%20Video-545%2C040%2Fh%20Text%20%C2%B7%2010%2C288%2Fh%20Video-10b981.svg)](#whats-new-in-v050--v040)

**English** | [简体中文](README_zh.md) | [日本語](README_ja.md)

**`glimmer-apex`** is a zero-Python, zero-PyTorch, custom-rewritten **CUDA + Rust** inference and native decision engine built to push **Meta Muse Glimmer 1.5 (30B)** to its hardware roofline across **16 GB entry cards**, consumer workstations, modded-homelab, multi-GPU, and data-center NVIDIA GPUs (**16 GB RTX A4000 / 4060 Ti 16G / 4080 16G / 5060 Ti 16G · RTX 3090 / RTX 4090 24G · 2× RTX 4090 TP=2 · Modded RTX 4090 & 4090D 48G · RTX 5090 · L4 · A100 · H100 · RTX PRO 6000 Blackwell**), deeply refactored and extended from [`loopy`](https://github.com/itsthecsguy/loopy).

### What's New in `v0.5.0` & `v0.4.0` (All Breakthroughs Real-Hardware Verified)

0. **`v0.5.0` — 96-CTA Multi-Node GQA-16 Tree FlashAttention-2 (Zero Atomics), Lossless `131K` GPU-Repacked Drafter Shortlist Head & `+32%–43%` Faster `100%`-Deterministic `NVFP4` Speculative Decode**:
   - **Multi-Node GQA-16 Tree FlashAttention-2 + CUDA-Graph-Invariant 8-Way Split-KV (`glm_tree_attn_flash_kernel` + `glm_tree_flash_merge_kernel`)**: Shares 16-key K/V tiles across `16` speculative tree nodes × `8` GQA heads (`16×–48×` lower KV DRAM traffic, `FP16`/`FP8`/`NF4_64` Paged Global KV + SWA Ring + `64-bit anc_mask`) with **zero `atomicAdd`/`atomicMax`**, verified **`30/30 = 100.0%` cold uncached `temperature=0` bit-identical** on physical **RTX 5090** (`394.9–508.4 tok/s` median).
   - **Lossless GPU-Repacked `131,072`-Token DFlash-2 Shortlist LM Head (`-35.1%` Drafter Head Compute) + Format-Aware `47`/`15`-Node Tree + Fast Root Lookup**: Repacks `131,072 / 202,048` multilingual/code/BPE tokens directly on GPU while target verification checks all `202,048` tokens (`100%` lossless), lifting same-GPU **RTX 5090** `NVFP4` single-stream HTTP decode by **`+31.8%` to `+43.3%`** across generative tasks (**`234.0 tok/s` English prose `+35.7%`**, **`314.0 tok/s` Rust coding `+35.4%`**, **`284.9 tok/s` Python `+31.8%`**, **`502.1 tok/s` CJK/EN math `+43.3%`**, **`1,392.0 tok/s` refactoring**, **`538.1 tok/s` 6-prompt mean**), `INT4-Q4_K` 6-prompt CLI mean to **`277.9 tok/s`** (`rust_code` **`+9.3%`**), `NVFP4` `pp512` prefill to **`8,241.4 tok/s` (peak `8,705.9 tok/s`)**, `NVFP4` `C=64` batching to **`1,781.3–1,813.5 tok/s` (`+17%–19%`)**, `/v1/decide` `C=32` to **`151.4 decisions/s` (`545,040/h`)**, and `1M + ViT + Drafter` VRAM down to **`26.75 GiB`**!

1. **Native Video Temporal Pipeline (`video_url` MP4/MOV/WebM/GIF + `video_frames`) + BF16 Tensor-Core FlashAttention-2 ViT**:
   - Online-softmax BF16 MMA FlashAttention-2 (`vis_attn_flash96_bf16_kernel`) + cross-request ViT batch coalescing cut **RTX 5090** image TTFT by **`2.30×`** (`254.3 ms → 110.5 ms`) and 6s 3-scene H.264 MP4 video TTFT by **`2.25×`** (`1,031.1 ms → 459.2 ms`, `100%` chronological recall).
   - **`0-Decode` Flash-Frame Video Moderation (`POST /v1/decide`)**: Catches 1-second mid/end-video Trojan gambling, phishing, contraband, and Ponzi frames with **`8/8 = 100.0%` accuracy** at **`440.6 ms` single-video latency (`2.21×` faster)** and **`10,288 videos/hour` (`~246,912 videos/day` on 1× `RTX 5090`, `2.61×` faster)**.
2. **Official QAT `NVFP4.gguf` Direct Lossless Blackwell `sm_120a` `mxf4nvf4` Execution**:
   - Loads official QAT `Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-NVFP4.gguf` (`GGML_TYPE_NVFP4 = 40`) directly onto `sm_120a` FP4 Tensor Cores with zero lossy re-quantization, lifting **RTX 5090** `pp512` prefill to **`7,197.6 tok/s` (`+19.0%`)**, `pp2048` to **`6,464.6 tok/s` (`+19.0%`)**, and `/v1/decide` `C=48` to **`94.0 decisions/s` (`338,400/h`, `+14.8%`)**.
3. **Physical `16 GB` GPU Unlock via Dynamic Mixed-Precision `G64` (`2/3/4-bit`) Tensor-Core Engine**:
   - Verified on physical **`16 GB NVIDIA RTX A4000` (`16,376 MiB`, `140W`, `448 GB/s`)**: runs **`UD-IQ3_M` (`12.44 GiB`) with `487,168` (`487K`) physical `NF4_64` KV tokens** at **`25.0 tok/s` (`C=1`, `82%` GDDR6 bandwidth) / `65.6 tok/s` (`C=8`)**, OR **`UD-Q2_K_XL` + 50-layer ViT + H.264 MP4 Video (`6/6 = 100%`) + `131,072` (`128K`) KV tokens in `15,794 / 16,376 MiB` VRAM**.
4. **Near-Zero-Overhead GPU Token-Bitmask `JSON Schema` Structured Output & `< 0.05 ms` Hot-Swappable Heterogeneous Multi-LoRA**:
   - `response_format: {"type": "json_schema", ...}` & `{"type": "json_object"}` backed by server-wide `VocabByteTrie` (`97%` pure-UTF8 subtree pruning) + L2 GPU logit bitmasks delivers **`1,262.42 tok/s` @ `C=32` (`32/32 = 100.0%` strict schema valid vs only `15/32 = 46.9%` unconstrained, just `3.58%` throughput overhead)** and **`20/20 = 100%`** single-stream multimodal/CJK conformance.
   - `--lora [name=]path.gguf[:scale]` supports up to 16 concurrent BF16 LoRA adapters selectable per request (`lora`, `lora_scale`, or `model` alias) with **`0.0 ms` (`< 0.05 ms`) switching overhead** and **`91.25 decisions/s` (`328,500/h`)** in `C=24` heterogeneous intra-batch co-execution (`base + alpha + omega` in the same GPU batch, `0` cross-slot leakage).
5. **Tier-2 Pinned Host DRAM Paged Radix KV Cache (`--kv-host-cache-gb <GB>`)**:
   - Exclusive L1 GPU VRAM / L2 Pinned Host DRAM (`cudaHostAllocPortable`) KV hierarchy with async PCIe DMA spill & promotion cuts evicted multi-tenant (`~7.6K`-token) TTFT from **`1,544.8 ms` recompute down to `90.6 ms` (`17.05×` faster TTFT, `100%` bit-exact output)** when active tenant memory exceeds L1 GPU VRAM by `>3×`.

### One Binary, Two Distinct Scenarios (or Both Simultaneously in One Process)

| Mode & Endpoint | Target Workload | What It Unlocks | One-Command Launch |
| :--- | :--- | :--- | :--- |
| **1. General Generation, Video & Structured Output** *(Default)*<br>`POST /v1/chat/completions` + `POST /v1/decide` | Coding, chat, **image & MP4/GIF video understanding**, **100%-valid `json_schema` rewriting**, **per-request Multi-LoRA**, long-doc Q&A | `16G` `128K–487K` & `24G/32G` `1M` context · **`7,198 tok/s` QAT `NVFP4`** · `2,073 tok/s` batching · **`1,262 tok/s` (`3.6%` ovh) `json_schema`** · **`17.1×` Host KV TTFT** | `./scripts/deploy_local_gpu.sh` |
| **2. Dedicated Decision & Video Moderation Mode** *(`v0.3–v0.4`)*<br>`POST /v1/decide` (`--spec off --mega-pool`) | High-throughput **text, multi-image & MP4 flash-frame video moderation**, trust & safety, risk scoring, multi-LoRA tenant routing | **`206,971 text decisions/h` (`53.4 ms`)** on 4090 48G · **`10,288 videos/h` (`~246.9K/day`, `441 ms`)** on 5090 · **`7.06M` physical KV tokens** | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh` |

---

## Scenario 1 — General Generation & Rewriting (`POST /v1/chat/completions`)

![Glimmer-Apex General Generation & Speculative GPU Benchmarks](docs/assets/hero_benchmarks.svg)

1. **Blackwell `sm_120a` Native Hardware `NVFP4` (`mxf4nvf4`, `1,676 TFLOPS`) + `2,073.4 tok/s` Peak Batching**: Inline PTX `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4` drives single-card **RTX 5090 (32 GB)** prefill to **`6,394.9 tok/s`** (`pp512`) and **64-way continuous batching to `2,073.4 tok/s` (`t=0.0`) / `1,869.4 tok/s` (`t=0.7`)**, fitting **all 64 slots + 50-layer ViT + 16-slot DFlash-2 + full `1,048,576` (`1M`) FP8 KV in `29.26 GiB` (`30.2 GiB` `nvidia-smi`)**.
2. **Multi-Slot Batched Speculative Decoding (`C = 2 .. 16`, up to `4.19×` Speedup)**: Batches `DFlash-2` + `Copy-Lookup` across up to **16 concurrent slots** (`390.2 tok/s` @ `C=2` coding `2.57×`, `555.0 tok/s` @ `C=4` `1.89×`, and **`926.8 tok/s` @ `C=4` / `1,041.7 tok/s` @ `C=8` refactoring** on RTX 5090).
3. **Full `1M` (`1,048,576`) Physical Context + 50-Layer ViT + 16 Slots on a Single `24 GB RTX 4090` (`--kv-bits 4`)**: Non-power-of-two compact SWA circular rings (`-38%` SWA VRAM) + scratch slab aliasing + **`NF4_64` 4-bit NormalFloat paged global KV** fit all `4,096` pages (`1M`) + ViT-50 + DFlash-2 in **`22.46 GiB` (`2.50×` multimodal KV capacity unlock)**.
4. **16-Token Sub-Page Copy-on-Write Radix Prefix Cache (`38.7×` Faster Long-Prompt TTFT)**: Shares global physical KV pages + dual SWA ring snapshots across slots down to `16`-token tiles (`21.5K` shared-prefix TTFT `5,606.9 ms → 144.9 ms`).
5. **Multi-Query Causal FlashAttention-2 Prefill & Sub-1s 9-Image Batched ViT-50**: Cuts long-context KV DRAM reads by `8×–16×` (`46.9K` prefill `1.66×` faster) and processes **`9` images + `1.6K` tokens in `948.3 ms` TTFT** (`0` extra VRAM).
6. **Zero-NCCL Event-Driven CUDA `TP = 2` (`--tp 2`)**: Shards across `2× 24 GB RTX 4090` via direct P2P BAR or portable UVA zero-copy mapped rings (`64` slots + `1M` FP8 KV, **`206.2 tok/s` `C=1` coding `+22.6%`**, **`987.8 tok/s` batching `+61.5%`**).

---

## Scenario 2 — Native 30B Multimodal Decision Engine (`POST /v1/decide` · New in `v0.3.0`)

Traditional LLM moderation/routing wastes 85–95% of GPU time decoding verbose JSON tokens (`{"decision":"..."}`) and re-prefilling policy rubrics. **`v0.3.0` transforms Glimmer 1.5 (30B + ViT-50) into a native `0-Decode` + `1-µs` Cascade Decision Engine**:

![Glimmer-Apex v0.3.0 Native Decision Engine Benchmarks on Single RTX 4090 48GB](docs/assets/decision_engine.svg)

### Six Low-Level Decision Engine Innovations
- **`0-Decode` Channel Jump + Orthogonal `A..P` Single-Token Codebook**: Fast-forwards Glimmer's empty `to=self` block straight into `to=user` (`completion_tokens = 0`) across `2..=16` custom labels.
- **Sparse Gathered LM Head + L2 `202,048`-Vocab Exact Calibration**: Gathers only `N` final hidden vectors per packed `512`-token pass (up to `50×` less LM Head compute) and computes exact `202,048`-vocab `LogSumExp`, Shannon entropy $H_{\text{vocab}}$, `label_mass`, and calibrated confidence inside GPU L2 cache (`152 B/req` D2H).
- **Ragged Multi-Slot Packed FlashAttention-2**: Bin-packs `1..96` ragged user suffixes into a single `GlmFa2Tile` Tensor-Core FlashAttention-2 pass (`16×` lower KV DRAM reads).
- **System-Pinned Rubric + 16-Token Sub-Page CoW Radix Cache**: Caches `4,544 / 4,589` tokens (**`99.0%` hit**) of a `4.6K` enterprise rulebook + rubric; only `~45` fresh tokens are prefilled per short audit, eliminating `C=96` cache-eviction collapse.
- **`1-µs` Zero-Re-Prefill System-1 $\to$ System-2 Rollback Cascade**: Clear requests finish in `0` decode tokens (`system1_0decode`); gray-zone requests below `cascade_threshold` rewind `7` suffix tokens in `<1 µs` (`truncate_slot_no_dfl`, **zero prompt or ViT re-prefill**) and decode full `to=self` reasoning + audit rationale (`system2_cascade`).
- **Dedicated `--mega-pool` (`DECISION_MODE=1`)**: Unlocks **`7,059,712` (`7.06M`) NF4 KV tokens** (`27,577` pages) or **`3,750,400` (`3.75M`) FP8 KV tokens** alongside 96 slots + 50-layer ViT on a single 48 GB GPU (`47.6 / 49.1 GiB`, `416.6 W` peak, `9/9 = 100.0%` accuracy).

### Same-Machine Before (`/v1/chat` JSON) vs After (`/v1/decide`) on Single `RTX 4090 48 GB`

| Audit Workload (`4.6K` Enterprise Policy + ViT-50 ON) | Concurrency | Before `/v1/chat` | **After `/v1/decide` (`v0.3.0`)** | **Throughput Gain** | Before P50 | **After P50** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rapid Policy Audit** (`+70` tok, `~4.6K` total) | `C = 1` | `1.25/s` (`4,485/h`) | **`16.77/s` (`60,374/h`)** | **`13.42×`** | `816.2 ms` | **`59.7 ms`** (`53.4ms` min, **`15.3×`**) |
| **Rapid Policy Audit** (`+70` tok, `~4.6K` total) | `C = 32` | `4.48/s` (`16,126/h`) | **`53.53/s` (`192,704/h`)** | **`11.95×`** | `6,936.5 ms` | **`486.4 ms`** (**`14.3×`**) |
| **Rapid Policy Audit** (`+70` tok, `~4.6K` total) | **`C = 96`** | `6.04/s` (`21,750/h`) | **`57.49/s` (`206,971/h` · `~4.97M/day`)** | **`9.52×`** | `15,335.6 ms` | **`1,522.6 ms`** (**`10.1×`**) |
| **Standard Content/Prompt Audit** (`+420` tok, `~4.9K` total) | `C = 1` | `1.11/s` (`4,005/h`) | **`7.45/s` (`26,826/h`)** | **`6.70×`** | `1,008.7 ms` | **`136.3 ms`** (**`7.4×`**) |
| **Standard Content/Prompt Audit** (`+420` tok, `~4.9K` total) | **`C = 96`** | `0.79/s` (`2,837/h`) | **`7.88/s` (`28,361/h`)** | **`10.00×`** | `117,692.4 ms` | **`11,835.0 ms`** (**`9.9×`**) |
| **Long Text Audit** (`+4,200` tok, `~8.5K` total) | `C = 16` | `0.39/s` (`1,403/h`) | **`0.87/s` (`3,116/h`)** | **`2.22×`** | `38,994.6 ms` | **`10,766.0 ms`** (**`3.6×`**) |
| **Ultra-Long Text Audit** (`~20K` words / `16.7K` tok) | `C = 16` | `0.19/s` (`692/h`) | **`0.27/s` (`971/h`)** | **`1.40×`** | `70,174.2 ms` | **`34,532.5 ms`** (**`2.0×`**) |
| **Multimodal 3 PNGs + `1,800` tok** (`6.4K` total) | `C = 1` | `0.76/s` (`2,752/h`) | **`1.50/s` (`5,401/h`)** | **`1.96×`** | `1,465.5 ms` | **`669.1 ms`** *(short 3-img: **`218ms`**)* |
| **Multimodal 9 PNGs + `3,600` tok** (`8.4K` total) | `C = 1` | `0.47/s` (`1,706/h`) | **`0.68/s` (`2,453/h`)** | **`1.44×`** | `2,170.6 ms` | **`1,467.3 ms`** |
| **Hybrid System-1 + System-2 Cascade** (`threshold=0.88`) | `C = 64` | — | **`8.98/s` (`32,316/h` · `43.9K eff tok/s`)** | — | — | **`6,299.8 ms`** |

```bash
# Minimal POST /v1/decide call (supports text + 1..9+ base64 image_url messages + optional System-2 cascade):
curl -s http://127.0.0.1:8000/v1/decide -H "Content-Type: application/json" -d '{
  "system_policy": "Enterprise Trust & Safety Policy v4.8 ...",
  "input": "Check out this post or attach multimodal messages: [...]",
  "labels": ["PASS", "REJECT_VIOLATION", "REJECT_HIDDEN_SPAM", "ESCALATE_REVIEW"],
  "cascade_threshold": 0.85
}'
```

---

## 8-Configuration Cross-Architecture Real-Hardware Benchmarks

All **8 Verified** hardware configurations below (`16 GB` to `96 GB` across Ampere, Ada, and Blackwell) were measured end-to-end over HTTP on physical GPUs (**`0` HTTP errors**, **100% exact 50-layer FA2 ViT Image & MP4 Video OCR**, and **100% exact `28.7K – 56.9K` Needle-in-a-Haystack retrieval**). Full ablation tables: [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md).

![Glimmer-Apex Cross-Architecture Real-Hardware Matrix](docs/assets/multi_gpu_matrix.svg)

| GPU Configuration | Arch (`SM`) | VRAM / TDP | Status | Low-Concurrency (`tok/s`)<br>*`C=1` Lookup \| `C=1` Code \| `C=4` MultiSpec* | Peak Batch (`tok/s`)<br>*Chat `t=0.0` / `t=0.7` · `/v1/decide`* | Physical KV Pool<br>*Multimodal ViT-50 ON* | Max Physical KV Pool<br>*`--mega-pool` / `NF4_64`* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce RTX 5090** | `sm_120a` | `32 GB` / `575W` | **✅ Verified** | **`1,392.0`** \| **`314.0`** (`502.1` math) \| **`555.0`** (`926.8` ref) | **`2,073.4`** / **`1,869.4`** (`C=64`)<br>**`8,241.4` QAT NVFP4 pp512 · `151.4 dec/s` · `10,288 vid/h`** | **`1,048,576` (`1M`, `26.75 GiB` C1)**<br>*(`29.26 GiB` @ 64s)* | **`1,048,576+` (`1M+` + Host Tier-2)** |
| **RTX PRO 6000 Blackwell** | `sm_120a` | `96 GB` / `600W` | **✅ Verified** | **`456.1`** \| **`259.4`** (`17.7ms`) \| *16s MultiSpec* | **`1,815.9`** / **`1,706.2`** (`C=64` v0.1)<br>*(v0.4 QAT `NVFP4` + Video `/v1/decide`)* | **`1,048,576` (`1M`, 96s)** | **`~10M – 18M+` (`--mega-pool`)** |
| **RTX 4090 / 4090D 48GB** | `sm_89` | `48 GB` / `450W` | **✅ Verified** | **`278.4`** \| **`189.2`** (`24.9ms`) \| *16s MultiSpec* | **`1,343.2`** / **`1,292.4`** (`C=96`)<br>**`57.49 dec/s` (`206,971/h`!)** | **`3,399,424` (`3.40M` Hybrid)**<br>**`3,750,400` (`3.75M` FP8)** | **`7,059,712` (`706万` ViT+NF4!)** |
| **2× RTX 4090 (`--tp 2`)** | `sm_89` ×2 | `2×24 GB` (`SYS`) | **✅ Verified** | **`280.4`** \| **`206.2`** (`+22.6%`) \| **`309.6`** (`467.8` C8) | **`987.8`** / **`958.5`** (`C=64`)<br>*(`+61.5%` / `+67.2%` vs 1×4090)* | **`1,048,576` (`1M` FP8, 64s)** | **`~2.5M+` (`--mega-pool` FP8)** |
| **GeForce RTX 4090 (`1×`)** | `sm_89` | `24 GB` / `450W` | **✅ Verified** | **`379.0`** \| **`168.2`** (`26.4ms`) \| **`329.3`** (`+68.4%`) | **`611.7`** / **`573.4`** (`16s`) | **`1,048,576` (`1M` `NF4`, 16s!)**<br>**`571,136`** (`FP8`, `+36.4%`) | **`1,048,576` (`1M` + ViT `NF4`)** |
| **GeForce RTX 3090** | `sm_86` | `24 GB` / `350W` | **✅ Verified** | **`247.6`** \| **`126.9`** (`33.3ms`) \| *4s MultiSpec* | **`397.1`** / **`363.2`** (`16s`) | **`~600K` (`FP8`)** · **`1M` (`NF4`)** | **`1,048,576` (`1M` `NF4`)** |
| **NVIDIA L4 (ECC)** | `sm_89` | `22.5 GiB` / `72W` | **✅ Verified** | **`105.0`** \| **`49.8`** (`75.2ms`) \| *4s MultiSpec* | **`180.8`** / **`169.9`** (`16s`) | **`211K+` (`FP8`)** · **`~700K+` (`NF4`)** | **`728,832+` (`FP8` Text)** |
| **NVIDIA RTX A4000 (16GB)**<br>*(16GB Tier: 4060Ti/4080/5060Ti)* | `sm_86` | `16 GB` / `140W` | **✅ Verified** | **`26.2`** (`Q2_K_XL`+ViT+MP4) \| **`25.0`** (`IQ3_M` `82%` BW) | **`65.6`** (`C=8`, `IQ3_M`) | **`131,072` (`128K` `NF4` + ViT + MP4)**<br>*(`15.42 / 16.0 GiB`)* | **`487,168` (`487K` `IQ3_M` `NF4`)** |

---

## Cross-Engine Comparison (`v0.3.0`)

![Glimmer-Apex Multi-GPU Continuous Batching & Multi-Slot Speculative Scaling](docs/assets/concurrency_scaling.svg)

| Metric | **`glimmer-apex v0.3.0` (CUDA + Rust)** | Tuned `vLLM`<br>*(NVFP4 + Humming + Full Graph)* | `llama.cpp`<br>*(Q4_K + Q8 KV)* | Upstream `loopy`<br>*(Unmodified Baseline)* |
| :--- | :---: | :---: | :---: | :---: |
| **Warm Page-Cache Startup** | **`7.4 – 8.7 s`** (Zero Python) | `~75 – 95 s` | `11 – 13 s` | Local CLI only |
| **`1M` Context + ViT-50 VRAM** | **`22.46 GiB`** (`NF4_64` on **24 GB RTX 4090!**)<br>**`29.26 GiB`** (`FP8` @ **64 slots** on **32 GB RTX 5090!**) | `~88.2 GiB`<br>*(9.59M preallocated pool)* | `42.7 GiB` | Locked to `8K` (`1M` >160G OOM) |
| **Prefill & 16-Tok CoW Radix** | **`6,394.9 tok/s`** (`sm_120a` `NVFP4` pp512)<br>**`144.9 ms`** (`21.5K` Radix `38.7×`!) · **16-tok sub-page CoW** | Fast chunked prefill + APC | ~2,400 tok/s | Single-query non-FA2 |
| **Single-Stream & Small-Team** | **`512.2 tok/s`** `C=1` · **`298.9`** Coding (`16.5 ms` TTFT)<br>**`C=4`: `555.0` (`926.8` ref)** *(16-Slot MultiSpec!)* | `154.0 tok/s` (`C=1` `t=0`)<br>Linear batch scaling | Linear batch scaling | `~240 tok/s` (`1` stream only) |
| **Native `0-Decode` Decision API** | **`POST /v1/decide`: `206,971 / hour` (`53.4 ms`) on 1× 4090 48G!**<br>*Exact 202K L2 Entropy + `1-µs` System-2 Rollback Cascade* | Generative JSON / logprobs | Generative JSON / logprobs | Not supported |
| **Peak Batch Generation** | **`2,073.4 tok/s`** (`t=0`) / **`1,869.4`** (`t=0.7`) on **32 GB RTX 5090!**<br>**`1,343.2`** (4090D-48G) · **`987.8`** (`2×4090 TP=2`) | **96-way `2,434.7 tok/s`**<br>*(requires 96 GB PRO 6000)* | 256-way `1,802.5 tok/s`<br>*(96 GB PRO 6000)* | No concurrency (`1` stream) |

---

## Architecture Overview (`v0.3.0`)

```mermaid
flowchart LR
    Req["OpenAI Chat & Native /v1/decide<br/>(Text + 1..9+ Images)"] --> Proto["protocol.rs + Parallel RGB Decode<br/>GPU Lanczos3 + Single-Pass Batched ViT-50"]
    Proto --> Radix["16-Token Sub-Page CoW Paged Radix Cache<br/>System-Pinned Policy & Rubric (99.0% Hit · 38.7x TTFT)"]
    Radix --> Sched{"GlimmerHybrid Dual-Mode Scheduler<br/>(engine_pool.rs)"}
    Sched -->|"/v1/chat C=1..16"| Spec["Single & 16-Slot Batched Speculative<br/>DFlash-2 Draft Tree + Copy-Lookup (up to 4.19x)"]
    Sched -->|"/v1/chat C=17..96"| Batch["High-Throughput Paged Generation<br/>NVFP4 / Fused INT8 + L2 Sampling (2,073 tok/s)"]
    Sched -->|"/v1/decide System-1"| Decide["0-Decode Ragged Multi-Slot FA2 + Sparse Gather Head<br/>L2 202K LogSumExp & Entropy (57.5 dec/s · 53ms)"]
    Decide -->|"Gray-Zone (<1 us Rollback)"| Batch
    Spec --> KV["Compact Non-Pow2 SWA Rings + Paged FP8 / NF4_64 KV<br/>(1M on 24G · 1M@64s on 32G · 7.06M Mega-Pool on 48G!)"]
    Batch --> KV
    Decide --> KV
```

---

## Which GPU & Mode Should I Pick? (Plain-English Scenario Guide)

| Your Everyday Scenario | Best GPU Match | Mode & Why It Fits (In Plain Words) | Command to Run |
| :--- | :--- | :--- | :--- |
| **Personal daily driver or small team (1–15 people)**<br>*Coding, multi-image Q&A, reading an entire codebase or book-length PDF with instant replies* | **`RTX 5090 (32 GB)`** | **General Mode (Default)** — Replies appear almost instantly and stream faster than you can skim; handles a dozen teammates chatting with images while keeping full million-token memory on by default. | `./scripts/deploy_local_gpu.sh` |
| **High-volume content/image moderation & risk filtering**<br>*Auditing millions of posts, prompts, or multi-image uploads against a long rulebook* | **`48 GB GPUs`**<br>*(`48GB RTX 4090 / 4090D`, `L40S`, `RTX 6000 Ada`)* | **Dedicated Decision Mode (`POST /v1/decide`)** — Audits up to **~5 million short posts/day** (`53 ms` each) or thousands of multi-image uploads/hour on a single card, holding **7.06 million tokens** of active memory at once. | `DECISION_MODE=1 ./scripts/deploy_local_gpu.sh`<br>*(7.06M KV: add `KV_BITS=4`)* |
| **Two-stage "Audit first, then Rewrite" pipelines**<br>*20–80 concurrent tasks with 2K–20K words + 3–9 images* | **`48 GB GPUs`** | **Hybrid Mega-Pool Mode** — Runs `/v1/decide` millisecond screening and `/v1/chat/completions` prompt rewriting inside **one single process** (`3.40M` shared KV pool, zero duplicate model weights). | `MEGA_KV_POOL=1 ./scripts/deploy_local_gpu.sh` |
| **Home PC or indie studio (1–5 people) with a `24 GB` card**<br>*Everyday chat, coding, vision OCR, and occasional huge documents* | **Single `RTX 4090 (24 GB)` or `RTX 3090 (24 GB)`** | **General Mode** — Several times faster than human reading speed, and adding `KV_BITS=4` unlocks the full million-token memory + image understanding on a single 24 GB card. | Everyday: `./scripts/deploy_local_gpu.sh`<br>Huge docs: `KV_BITS=4 ./scripts/deploy_local_gpu.sh` |
| **Workstation with two `24 GB` cards vs. quiet 24/7 bot** | **`2× RTX 4090 / 3090`** *(dual)*<br>**`NVIDIA L4`** *(low power)* | `GLIMMER_TP=2` merges two existing 24 GB cards into one 48 GB workspace; `L4` sips power like a desk lamp for light 24/7 internal bots. | Dual: `GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh` |
| **Mainstream `16 GB` PC or workstation card**<br>*Running a full 30B multimodal + video model locally without buying a 24 GB+ GPU* | **`16 GB GPUs`**<br>*(`RTX 4060 Ti 16G`, `4080 16G`, `5060 Ti 16G`, `A4000`)* | **Automatic `16 GB` Mixed-Precision Mode (`v0.4.0`)** — Fits the 30B model + image & MP4 video understanding + `128K` context (or `487K` text-only context) comfortably inside 16 GB VRAM. | Multimodal+Video: `./scripts/deploy_local_gpu.sh`<br>487K Text: `ENABLE_VISION=0 ./scripts/deploy_local_gpu.sh` |

---

## Quickstart

```bash
git clone https://github.com/fjlmcm/glimmer-apex.git
cd glimmer-apex

# 1. General Generation, Video (MP4/GIF), JSON Schema & Hybrid Mode (auto-tunes 16G / 24G / 32G / 48G / 96G):
./scripts/deploy_local_gpu.sh

# 2. Dedicated Decision & Video Flash-Frame Moderation Mode (POST /v1/decide):
DECISION_MODE=1 ./scripts/deploy_local_gpu.sh

# 3. Official Lossless QAT NVFP4 Mode on Blackwell sm_120a + Tier-2 Pinned Host DRAM KV Cache + Multi-LoRA:
USE_QAT_NVFP4=1 KV_HOST_CACHE_GB=8 ./scripts/deploy_local_gpu.sh
LORA_SPECS="brand_a=/path/a.gguf:1.0,brand_b=/path/b.gguf:1.0" ./scripts/deploy_local_gpu.sh

# 4. Single 24 GB GPU FULL 1M Multimodal Mode / Dual 24 GB Zero-NCCL TP=2 Mode:
KV_BITS=4 ./scripts/deploy_local_gpu.sh
GLIMMER_TP=2 ./scripts/deploy_local_gpu.sh

# 5. Build from Source & Run Verification Suites:
cargo build --release --features cuda --bin loopy
python3 benchmarks/verify_e2e.py
python3 benchmarks/verify_decide.py
python3 benchmarks/stress_concurrency.py
```

---

## Acknowledgments & License

- **License**: Dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** at your option (see [`NOTICE`](NOTICE) and [`CHANGELOG.md`](CHANGELOG.md)).
- **Credits**: Built upon [`itsthecsguy/loopy`](https://github.com/itsthecsguy/loopy) (MIT / Apache-2.0); model architecture and quantized checkpoints by Meta [`Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0); orthogonal control-vector methodology inspired by [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) (Apache-2.0); multi-node speculative tree attention and drafter shortlist architectural ideas inspired by [`Koki-dec/muse-glimmer-photon-5090`](https://github.com/Koki-dec/muse-glimmer-photon-5090) (MIT). No model weights are bundled in this repository.
