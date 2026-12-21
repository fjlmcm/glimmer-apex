# Qwen4-35B-A3B IQ2_XS on the instabox Mac mini VM: ceilings

## Machine

- instabox `macos` template: macOS 26.6.2 VM (`VirtualMac2,1`) on an Apple M4 Pro, 12 vCPU, 16 GB, 128 GB disk.
- The GPU is the `Apple Paravirtual device`. It reports `MTLGPUFamilyApple5`, `Mac2` and `Common1..3`, and not `Apple7` or `Metal3`. simdgroup reductions, `simdgroup_float8x8` matrices and `bfloat` all compile and run on it anyway.
- `recommendedMaxWorkingSetSize` is 10.9 GiB by default and 14.7 GiB after `sudo sysctl iogpu.wired_limit_mb=14336`. `maxBufferLength` is 8 GiB, so weights need more than one `MTLBuffer`.
- Measured with a float4 streaming-read kernel over a 1 GiB buffer: 186 to 237 GB/s, about 200 GB/s typical. The M4 Pro spec is 273 GB/s.
- Measured with a 4-chain FMA kernel: 4.3 TFLOPS fp32. That is a lower bound, since the kernel is latency-bound.
- A dependent dispatch costs 4 to 5 us in a serial encoder and 0.6 to 1 us in a concurrent encoder without barriers. An empty command buffer round trip costs 36 us.

## Model

`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` at revision `ba0c5c9d`, file `Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf`, 24,229,947,680 bytes, sha256 `ba60e8649bc513ef28d8da0b2bd9ed647cfc1dc841cf50ccd442f483f8ea6e54`.

| Part | Size | Types |
| --- | ---: | --- |
| Trunk dense, read on every token | 1.418 GiB | Q6_K, Q5_K (HC), F32 (router, norms), BF16 (indexer) |
| Trunk routed experts, 40 x 256 | 9.297 GiB | IQ2_S 4.00, IQ2_XS 4.34, IQ3_XXS 0.96 GiB |
| Output head (`output`, `output_hc_*`) | 0.392 GiB | Q6_K |
| MTP `blk.40` | 0.453 GiB | Q4_K, of which 0.422 GiB is experts |
| `token_embd` | 0.266 GiB | Q4_0, one row per token |
| `per_layer_token_embd` (PLE) | 10.729 GiB | Q4_0, 16 rows of 128 per token, stays on SSD via mmap |

## Decode ceiling

Bytes read per decoded token = trunk dense + 8/256 of trunk experts + output head = **2.255 GB**.

| Bandwidth | Single-stream decode ceiling |
| --- | ---: |
| 200 GB/s (measured typical) | 88.7 tok/s |
| 236 GB/s (measured best) | 104.6 tok/s |
| 273 GB/s (spec) | 121.0 tok/s |

With built-in MTP, one draft token per cycle: verify reads trunk dense + about 15/256 of experts + output head, and the draft reads MTP dense + 8/256 of MTP experts + the LM head (full, or a 16k-token shortlist).

| Draft LM head | Acceptance | GB per cycle | tok/s at 200 GB/s |
| --- | ---: | ---: | ---: |
| Full | 0.6 | 3.00 | 106.8 |
| Full | 0.8 | 3.00 | 120.1 |
| 16k shortlist | 0.6 | 2.60 | 122.9 |
| 16k shortlist | 0.7 | 2.60 | 130.6 |
| 16k shortlist | 0.8 | 2.60 | 138.2 |

3x the llama.cpp baseline decode (46 tok/s) is 138 tok/s. That needs MTP with a shortlist draft head, high acceptance and near-full bandwidth. Plain decode tops out near 2 to 2.3x.

## Prefill ceiling

### Matrix throughput (measured 2026-12-07)

`bench/mac/mma_peak.swift` runs 8 independent 8x8x8 multiply-accumulates per simdgroup in registers, `bench/mac/mma_tile.swift` feeds `simdgroup_float8x8` from threadgroup memory the way a GEMM does. Both on the paravirtual GPU, under the GPU lock.

| Path | TFLOPS |
| --- | ---: |
| `simdgroup_float8x8`, registers only | 6.18 |
| `simdgroup_half8x8`, registers only | 6.38 |
| half inputs, float accumulator | 5.95 |
| `simdgroup_bfloat8x8` | 5.3 to 5.5 |
| scalar f32 FMA | 5.46 |
| half2 FMA | 6.14 |
| f32 MMA loaded from threadgroup memory, 8x8 per simdgroup | 4.91 |
| same, 16x16 | 5.19 |
| same, 32x16 | 5.33 |

Half precision buys 3%, so there is no f16 fast path to reach for, and an f16 hi+lo split would cost two or three MMAs for one. About 5.3 TFLOPS is the most a GEMM that stages operands in threadgroup memory can get, before it spends a single instruction on dequantizing weights.

### What that allows

The prefill GEMMs (dense projections, HC, router, shared and routed experts, PLE, indexer) are 5.55 GFLOP per token, counted by `bench_prefill` in `qwen4_quant_test.rs`. Attention on the 10 QSA layers and the GDN recurrence on 30 layers come on top: about 240 ms and 200 ms of a 2048-token prefill in the engine.

| Target | Needs on the GEMMs alone | Verdict |
| --- | ---: | --- |
| pp2048 1421 tok/s (3x llama.cpp) | 7.9 TFLOPS | above the 6.2 register-only peak, impossible |
| pp512 948 tok/s | 5.26 TFLOPS | equals the threadgroup-fed peak with zero dequant cost and zero attention/GDN time, impossible in practice |
| pp128 903 tok/s | 5.0 TFLOPS | 1024 (token, slot) pairs spread over 256 experts gives about 4 each, so the routed experts run as GEMV at 1.2 to 1.3 TFLOPS, impossible |

A practical ceiling uses the rates the kernels reach. The best dense prefill tile runs at 4.3 TFLOPS with the IQ/K-quant dequant included. At that rate the GEMMs cost 1.29 ms per token, and attention plus GDN add 0.21 ms per token at 2048, so pp2048 tops out near 1 / 1.50 ms = 665 tok/s. pp512 has less attention per token but more MoE tiles that run part-full, and lands around 650 to 700. 3x llama.cpp is out of reach on this GPU. 1.4x to 1.5x of the current loopy numbers is the realistic upper end.
