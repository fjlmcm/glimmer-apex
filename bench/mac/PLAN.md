# Qwen4-35B-A3B IQ2_XS on the instabox Mac mini: experiment log

Targets from the user: baseline decode and prefill tok/s today, then at least 3x tok/s on the Mac GPU with the same accuracy. Ceilings are in [THEORY.md](THEORY.md).

Box: `loopy-macmini` (instabox `macos`, M4 Pro VM, 16 GB). Helper: `scripts/instabox_mac.sh`. Every GPU job takes the box lock in `bench/mac/gpu_lock.sh`.

System state changed on the box: `sudo sysctl iogpu.wired_limit_mb=14336` (default 0, which gives a 10.9 GiB GPU working set). llama.cpp at `56354d96` carries a 7-line patch that enables simdgroup reductions, simdgroup matrices and bfloat when `GGML_METAL_FORCE_SIMDGROUP=1` is set (`~/logs/llama_force_simdgroup.patch` on the box).

## Log

### 2026-12-07 01:10 UTC: llama.cpp smoke tests

| Config | pp128 tok/s | tg32 tok/s |
| --- | ---: | ---: |
| Stock llama.cpp (Apple5 detected, most ops fall back to CPU/BLAS) | 28.8 | 3.95 |
| `GGML_METAL_FORCE_SIMDGROUP=1`, default wired limit | OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory`) | |
| Forced simdgroup, wired limit 14336, `-lm mmap` | 429.1 | 46.0 |
| Forced simdgroup, wired limit 14336, `-lm none` | 269.7 | 43.1 |

The baseline is forced simdgroup with mmap load, the fastest config that runs fully on the GPU.

### 2026-12-07 01:25 UTC: CPU dequant for IQ2_XS, IQ2_S, IQ3_XXS, Q5_K

`crates/loopy-gguf` now dequantizes all four types. `tests/ggml_dequant.rs` checks them bit for bit against ggml's own `to_float` output (fixtures from `tools/ggml_dequant_fixtures.c`, built against llama.cpp 56354d96's libggml-base on the box): 16 random blocks, 2 ggml-quantized gaussian rows, and 3 real rows of the model per type. All 4 x 3 fixture sets match exactly, so ggml's Q5_K `d1*q - m1` is not FMA-contracted and the Rust port must not fuse it either.

### 2026-12-07 01:56 UTC: CPU reference runs on the IQ2_XS GGUF

`loopy reference --device cpu` needed no config or tensor-name changes, only the new dequant types. It streams expert rows from the mmap (peak footprint 228 MB, no f32 copies of experts). short_qa, 8 greedy tokens, f64 accum, 8 threads: `[2, 8169, 20094, 13453, 37539, 16923, 89583, 5577]`, identical to llama.cpp's first 8. Step 0 margin is only 0.117 logits. Speed with a llama-server job thrashing swap next to it: 0.70 s per decoded token.

### 2026-12-07 02:10 UTC: full f64 reference started

`bench/mac/qwen4_f64_reference.sh` (detached, 10 threads, nice 5, no GPU) writes `bench/results/mac/qwen4_iq2xs_f64_reference.json` after each prompt. Measured: prefill about 0.55 s/token, decode about 0.68 s/token, so all 4 prompts x 128 tokens (3,683 prompt + 512 decode forwards) take about 45 minutes. Memory: peak footprint 228 MB plus page cache for the weights it touches.

llama.cpp greedy vs this reference so far: short_qa first diverges at step 92 (reference margin 0.097), code_refactor at step 103 (margin 0.381). Both are near-ties, and llama.cpp matches the reference before them.

### 2026-12-07 02:37 UTC: f64 reference done

`bench/results/mac/qwen4_iq2xs_f64_reference.json`, 4 prompts x 128 tokens, wall time 41 minutes (short_qa 1.8 min, code_refactor 6.7, long_context 31.6 of which 30.5 is prefill, story_gen 0.9). Prefill ran at 0.55 to 0.60 s/token next to a swapping llama-server, decode at 0.32 to 0.68 s/token. Max RSS 10.1 GB, all of it mmap page cache; peak footprint 615 MB.

llama.cpp greedy (`llama_qwen4_mac_baseline.json`) vs the reference, first divergence and reference margin there:

| Prompt | First divergence | Reference margin | Reference min margin |
| --- | ---: | ---: | ---: |
| short_qa | 92 | 0.097 | 0.004 |
| code_refactor | 103 | 0.381 | 0.075 |
| long_context | 113 | 0.950 | 0.036 |
| story_gen | 11 | 0.091 | 0.005 |

Three of the four are near-ties. long_context diverges at a 0.95-logit margin, which is more than f32 rounding alone explains. llama.cpp's f16 K/V and its f16 Metal matmuls in prefill are the likely causes. The Metal port should match the reference at least as long as llama.cpp does on every prompt.

### 2026-12-07 02:35 UTC: existing loopy-metal tests on the paravirtual GPU

`cargo test -p loopy-metal --release`: 18 passed, 1 failed, 1 ignored (bench). The failure is `test_mmap_nocopy_and_residency_set`: `newResidencySetWithDescriptor` returns an error on the "Apple Paravirtual device". The Gemma engine calls `new_residency_set` with `?` in `gemma4.rs`, `assistant.rs`, `batch.rs` and `kv_cache.rs`, so it would fail to load on this box. Not fixed (Gemma code). The Qwen4 contract makes residency sets optional. Every compute kernel test passed, including simdgroup matrix prefill, flash attention, MoE and LM-head argmax.

### 2026-12-07 02:55 UTC: llama.cpp baseline (forced simdgroup, mmap, wired limit 14336)

`bench/mac/llama_baseline_mac.sh` single-stream ran before any other box job; `bench/mac/llama_batch_mac.sh` batch runs ran after the f64 reference finished. Raw JSON in `bench/results/mac/llama_qwen4_mac_baseline*.json`.

| Case | llama.cpp tok/s |
| --- | ---: |
| pp128 (llama-bench, 5 reps) | 301.1 |
| pp512 | 316.0 |
| pp2048 | 473.7 |
| tg128 | 43.58 |
| tg256 | 43.46 |
| Prompt suite decode, spec none (short_qa / code_refactor / long_context / story_gen) | 43.63 / 44.32 / 43.35 / 43.38 |
| Prompt suite decode, built-in draft-mtp n=3 | 46.51 / 51.32 / 48.05 / 35.46 (accept 43.9 / 52.4 / 49.0 / 26.9%) |
| Prompt suite prefill tok/s, spec none | 69.4 / 323.0 / 442.5 / 167.1 |
| Batch-8 aggregate decode, 4096 ctx per slot, median of 3 | 79.08 (rounds 85.1, 79.1, 58.8) |
| Batch-16 aggregate decode, 4096 ctx per slot, median of 3 | 3.62 (swap thrash, 5.2 GB swap used, ~10 min per round) |

Notes:
- Batch 8 with 8192 per slot (65536 total) swapped and gave 40.35 tok/s median; batch 16 with 8192 per slot timed out at 600 s per request.
- An earlier batch rerun overlapped the f64 CPU reference job and is not used.
- 3x targets against this baseline: tg128 >= 131 tok/s, pp512 >= 948 tok/s, batch-8 >= 237 tok/s.

### 2026-12-07 03:38 UTC: Qwen4 quant kernels on the paravirtual GPU

`cargo test -p loopy-metal --release --test qwen4_quant_test`: 16 passed (bench and real-tensor tests run with `LOOPY_Q4Q_BENCH=1` and `LOOPY_QWEN4_GGUF` set). Real-tensor GEMV worst |err| / sum|w*x| is 1.9e-7 (Q5_K up); every other type is under 3e-8. Verify forms (T = 2..16) match T = 1 bit for bit, and grouped MoE matches per-token MoE bit for bit.

Decode, T = 1, serial encoder, so each time includes about 4-5 us of launch gap:

| kernel | shape | us | GB/s |
| --- | --- | ---: | ---: |
| gemv_multi qkvz + ba | Q6_K 12288x2048 | 97.5 | 212.7 |
| gemv_multi q + k + v + idx_k | Q6_K + BF16 | 75.8 | 211.2 |
| gemv ssm_out | Q6_K 2048x4096 | 40.7 | 169.0 |
| gemv shexp gate | Q6_K 512x2048 | 17.5 | 49.1 |
| gemv router | F32 256x2048 | 14.7 | 143.0 |
| gemv MTP eh_proj | Q4_K 2048x4096 | 49.6 | 95.2 |
| hc_down | Q5_K 260x8192 | 27.3 | 53.6 |
| hc_up_collapse | Q5_K 8192x256 | 29.3 | 49.2 |
| moe_gate_up | IQ2_XS + Q6_K shared | 65.8 | 99.8 |
| moe_gate_up | IQ2_S + Q6_K shared | 68.8 | 103.2 |
| moe_down_combine | IQ2_S + Q6_K shared | 50.9 | 69.6 |
| moe_down_combine | IQ3_XXS + Q6_K shared | 51.2 | 79.5 |
| lm_head_argmax | Q6_K 248320x2048 | 1766.7 | 236.1 |

Verify, T = 16: qkvz 483 us, q + k + v 441 us, ssm_out 308 us, hc_down 294 us, hc_up 285 us, grouped gate_up 767 us (IQ2_XS) and 787 us (IQ2_S), grouped down 436 us (IQ2_S) and 409 us (IQ3_XXS). LM head is 2.92 ms at T = 4 and 8.43 ms at T = 16.

Prefill GEMM, T = 512: Q6_K 12288x2048 in 6.8 ms (3791 GFLOP/s), Q5_K 8192x256 in 0.69 ms (3108 GFLOP/s).

Verdict: the big decode matrices hit the bandwidth ceiling. The small HC and MoE kernels sit at 50-100 GB/s. They are latency bound, and two costs show up: every HC threadgroup recomputes inv_rms, and every IQ threadgroup copies its grid into threadgroup memory. Verify is bound by L1 loads of x, not by weight bandwidth.

What helped: keeping 2 or 4 decoded rows in named locals so x loads once per token per block. That took qkvz T = 16 from 654 to 483 us, grouped gate_up T = 16 from 1058 to 767 us, and LM head T = 4 from 3.69 to 2.92 ms. What did not: hc_down with 1 row per half (30 -> 49 us at T = 1), and an array `w[R]` version of the same reorder, which spilled and got slower at T = 16. hc_up with one column per half is faster at T = 1 but went from about 215 to 285 us at T = 16. Next idea is simdgroup MMA for both decode and verify, which keeps the bitwise identity.

### 2026-12-07 03:35 UTC: Qwen4 OPS kernels (branch qwen4-metal-ops)

`shaders/qwen4_ops.metal` plus `src/qwen4_ops.rs` cover every OPS item in `docs/qwen4_metal_port.md`: RMSNorm/grouped/L2 norm, the HC pieces, PLE fusion and the host PLE gather, GDN (conv, beta/g, L2, recurrence for 1, 2..16 with replay, and prefill), gated RMSNorm, QSA prep (q/k norm, partial RoPE, f16 KV append), split-K decode attention with merge, tiled causal prefill attention, the lightning indexer with top-k select, router top-8, Q4_0 embedding and MTP prep.

`cargo test --release -p loopy-metal --test qwen4_ops_test`: 15 passed, 1 ignored (bench), both with random weights and with `LOOPY_QWEN4_GGUF` pointing at the IQ2_XS model. Each test compares the GPU against a CPU f32 mirror and an f64 reference. The GPU error has to stay within 4x the CPU f32 error. In practice it matches or beats it (GDN about 2-4e-7 relative, attention about 3e-7). The bitwise rules hold. Token t of a T-token call equals the 1-token call for GDN, PLE, QSA prep and attention, dense and sparse. Verify(4), then replay(2), then decode gives the same state as decoding token by token.

Timings, release build, median of repeated runs (`bench_qwen4_ops_real_shapes`):

| Kernel | Shape | Time |
| --- | --- | ---: |
| gdn | T=1 | 22.8 us (196 GB/s) |
| gdn | T=4 | 26.7 us |
| gdn | T=16 | 61.6 us |
| gdn | T=512 | 1.63 ms (3.19 us/token) |
| ple_fusion | T=1 | 14.5 us |
| qsa_prep | T=1 | 5.7 us |
| qsa_attn decode | L=128 / 512 / 2048 / 8000 | 50.4 / 55.9 / 78.1 / 269 us |
| qsa_attn verify | L=2048, T=4 | 186.5 us |
| prefill attention, tiled | T=512 at 1536..2048 | 10.5 ms (20.5 us/token) |
| prefill attention, split-K form | same | 14.3 ms |
| indexer_select | L=8000 | 53.4 us |
| embed | T=1 | 4.1 us |
| router_topk | T=1 | 11.4 us |

Verdict: correct and fast enough to start building the engine. Short-context decode attention is the weak spot. A 50 us floor at L=128 means launch and merge overhead dominate, so that is the first thing to tune once the engine runs end to end. Prefill attention uses scalar f32 math. An MMA version could cut the 10.5 ms, but only if it keeps f32 accumulation.

### 2026-12-07 04:10 UTC: merged kernels, first Metal Qwen4 engine

Merged `qwen4-metal-quant` (9c6f320) and `qwen4-metal-ops` (27b6978) into `t3/qwen-mac-mini-speedup`. The only conflict was this file. On the merged tree both suites still pass on the box under the lock, with `LOOPY_QWEN4_GGUF` set: quant 16/16, ops 15/15 (bench ignored).

The engine is `crates/loopy-engine/src/qwen4.rs` (`MetalQwen4Engine`) plus `qwen4_weights.rs`. `loopy run` and `loopy bench` now load qwen4exp models on macOS. `--batch` bails on Metal, and MTP is reported as absent, so every `--spec` mode runs plain decode for now.

How it is built:
- Weights are 3 no-copy chunks of the GGUF mmap (0.39, 7.93 and 3.51 GiB). The PLE table stays out of every chunk. `newResidencySetWithDescriptor` fails on this GPU as expected, so the engine runs without a residency set.
- Decode runs 457 dispatches per token at short context and 497 at 3044 tokens, where the attention merge, indexer and `indexer.q_proj` kick in. Routing stays on the GPU and only the argmax token comes back. Each token is two command buffers on one queue. Part A is the embedding (read from the previous token's `out_tok` in GPU memory) plus layer 0, committed before the CPU has seen the previous token. Part B is layers 1..39 plus the head, committed once the CPU has gathered the PLE rows. No CPU readback happens inside a token.
- Windows of 2..16 tokens run the decode kernels with `T = n`. Prefill runs 512-token chunks through the simdgroup GEMMs, the CSR MoE GEMMs, batched GDN, tiled attention and the indexer.
- GDN and PLE conv states use A/B arenas with one parity bit, so verify and replay can be added without snapshot copies.

Greedy 128 tokens, `--spec off`, first divergence. `bench/results/mac_eng/prompts_v1.json` holds the f64 reference column. The llama.cpp columns have no result file in that directory.

| Prompt | vs f64 reference | vs llama.cpp | llama.cpp vs f64 |
| --- | --- | --- | --- |
| short_qa | match 128/128 | 92 | 92 |
| code_refactor | 0 (margin 0.889) | 0 | 103 |
| long_context | match 128/128 | 113 | 113 |
| story_gen | 107 (margin 0.0055, near-tie) | 11 | 11 |

code_refactor is not a kernel bug, and I checked that before moving on. With 16-token windows for prefill (`LOOPY_QWEN4_PREFILL_CHUNK=16`, decode kernels only), it matches the reference for all 128 tokens. A per-token, per-layer diff of prefill kernels against decode kernels stays at 2e-6 to 3e-5 for every token until layer 4. At layer 4, token 47 alone jumps to 2e-2. The router there has experts 52 and 221 at p = 0.0072462 with a relative gap of 1.3e-6 (f64 probabilities from each path's own `cur`). The prefill path picks 221 and the decode path picks 52, and over 524 more tokens that one swap grows into a 0.9-logit change at the first output token. Switching any one op class back to decode kernels (HC, projections or MoE) flips it back, which fits a near-tie and not a broken kernel. Against `CpuQwen4Model` (f64 dots, f16 KV) on short_qa, the per-layer taps of both paths stay within 5e-5 relative, and the logits are within 5e-5 relative (max 9e-4 abs). The check is `taps_match_cpu_reference` in `crates/loopy-engine/tests/qwen4_metal_tests.rs`.

Speed, release build, 5 separate processes per case (`bench/mac/jobs/qwen4_engine_bench.sh`):

| Case | loopy Metal | llama.cpp | ratio |
| --- | ---: | ---: | ---: |
| tg128 (median) | 53.41 | 43.58 | 1.23x |
| tg128 without the A/B pipelining (`LOOPY_QWEN4_PIPE=0`) | 52.01 | | |
| pp128 | 348.6 | 301.1 | 1.16x |
| pp512 | 455.2 | 316.0 | 1.44x |
| pp2048 | 450.2 | 473.7 | 0.95x |
| prompt suite decode (short_qa / code_refactor / long_context / story_gen) | 53.2 / 52.5 / 50.1 / 53.0 | 43.6 / 44.3 / 43.4 / 43.4 | |
| prompt suite prefill | 126 / 363 / 397 / 165 | 69 / 323 / 443 / 167 | |

The first synthetic run after the build was slower (tg128 48.5, pp512 253, pp2048 208). Every run after it repeated the numbers above to within 1%. Decode GPU time per token is 18.7 ms and wall time matches it, so decode is GPU bound. That works out to about 121 GB/s over 2.26 GB of active weights.

Where decode time goes, from knock-out runs (`bench/mac/jobs/qwen4_skip_profile.sh`: leave one kernel class out of every token and time tg128; the output is garbage, only the time counts):

| Class (dispatches per token) | ms per token | share of 18.7 ms |
| --- | ---: | ---: |
| MoE gate_up + down_combine (80) | 4.46 | 24% |
| HC pre-mix, hc_down + hc_up_collapse (160) | 4.35 | 23% |
| qkvz/ba and q/k/v/idx_k projections (40) | 3.10 | 17% |
| LM head argmax (2) | 1.83 | 10% |
| ssm_out / attn_output with the HC combine (40) | 1.65 | 9% |
| router (80) | 1.06 | 6% |
| QSA prep + attention (20) | 0.63 | 3% |

Leaving GDN out made the token slower, probably because the garbage inputs downstream got more expensive, so it has no row. At about 23 us in the microbench, its 30 dispatches cost about 0.7 ms. The HC kernels move about 232 MB per token, which is 1.2 ms at 200 GB/s, but they take 4.35 ms. MoE moves about 0.4 GB, 2.0 ms at 200 GB/s, but takes 4.46 ms. Those two are the first targets.

Prefill profile for long_context (3029 tokens, one command buffer per stage via `LOOPY_QWEN4_PROFILE=1`, so only the shares are meaningful): moe_gate_up 22%, moe_down 12%, hc_attn 12%, gdn_proj (qkvz GEMM) 12%, qsa_attn 7%, hc_ffn 6%, gdn 4%, ssm_out 4.5%.

Verdict: correct (2 of 4 prompts match the f64 reference for all 128 tokens, and the other 2 diverge at near-ties) and already ahead of llama.cpp on decode. It is still far from 3x. The bandwidth floor of 2.26 GB at 200 GB/s is 11.3 ms, or 88 tok/s, so tg128 >= 131 needs MTP on top of faster HC and MoE kernels.

### 2026-12-07 05:05 UTC: MTP speculation, batching and prefill chunk size

New code: MTP drafting with the built-in `blk.40` head, verify windows with GDN rollback, `--spec mtp|auto|suffix` on Metal, and `BatchQwen4Engine` (`crates/loopy-engine/src/qwen4_batch.rs`) for `--batch 8,16` with continuous batching. Job scripts: `bench/mac/jobs/qwen4_spec_parity.sh` (prompt suite per spec mode, token diff against `--spec off`, llama.cpp and the f64 reference), `qwen4_batch_parity.sh` (every batch slot against the single-stream run of its prompt), `qwen4_pp_sweep.sh` (prefill chunk sweep) and `qwen4_compare.sh` (the full comparison, detached).

How MTP works here. MTP KV position p holds the pair (trunk hidden state at p, token p+1). Prefill fills pairs 0..N-2 in the same command buffers as the trunk. A draft step runs at position seq_len-1 from the saved trunk row and the current token, and k drafts chain on the GPU through a small token buffer, all in one command buffer. Verify runs the k+1 tokens as a `T = k+1` window of the decode kernels, which give token t the same bits as a 1-token call. GDN conv and SSM states live in A/B arenas: verify reads arena `parity` and writes `1 - parity`. When verify rejects a draft, the next command buffer replays the kept rows from the old arena (the qkvz/ba rows of windows up to 16 are saved per GDN layer) before anything else, and rewrites the MTP KV of the accepted positions with the trunk rows. There is no CPU readback inside a step. The draft LM head scans the first 49152 vocabulary rows (`LOOPY_QWEN4_DRAFT_VOCAB`, 0 = all); verify always uses the full head, so the shortlist can change speed but never output.

Parity. On all 4 prompts, every spec mode emits exactly the tokens of `--spec off`, in every run since the first one (`spec_v1` to `spec_v4`: off, mtp1, mtp2, mtp3, auto). First divergence of `--spec off` (unchanged by this work):

| Prompt | vs f64 reference | vs llama.cpp |
| --- | --- | --- |
| short_qa | match 128/128 | 92 |
| code_refactor | 0 (near-tie, see 04:10) | 0 |
| long_context | match 128/128 | 113 |
| story_gen | 107 (near-tie) | 11 |

The first MTP build was slower than plain decode (mtp1: 46.4 / 47.7 / 44.4 / 35.7 tok/s against off at 53.3 / 52.9 / 50.1 / 53.0) even at 87 to 94% acceptance. Timing a window of n identical tokens at short context (`spec_block_timing` in `crates/loopy-engine/tests/qwen4_metal_tests.rs`, wall ms, median of 6) showed why: a 2-token verify cost twice a decode token, while a 1-token draft cost only 1.4 ms.

| Change | n=1 | n=2 | n=3 | n=4 | n=8 | n=16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| start: every n > 1 used 8-token groups and the grouped MoE plan | 19.09 | 42.19 | 49.94 | 47.98 | 70.39 | 129.53 |
| token groups of 2 and 4 (`n_tok` function constant 1/2/4/8) | 18.94 | 30.28 | 40.62 | 42.49 | 70.17 | 129.60 |
| per-token MoE kernels for windows up to 4 rows | 18.93 | 27.48 | 38.65 | 43.06 | 70.44 | 129.88 |
| default per-token MoE up to 3 rows, hc_down hands its inverse RMS to hc_up_collapse | 18.73 | 26.43 | 37.50 | 41.19 | 67.06 | 121.68 |
| tried: hc_down with 2 rows per half (130 threadgroups instead of 65); reverted | 18.86 | 27.50 | 38.70 | 43.60 | 69.82 | 126.20 |

All of these keep token t of a T-token call bitwise equal to a 1-token call: the token group size only changes how many tokens share one weight decode, the per-token MoE path is the decode path, and the inverse RMS that hc_up_collapse now reads is the value hc_down computed with the same function on the same `res_hc`. `hc_down_and_up_collapse` in `qwen4_quant_test.rs` checks the handoff bit for bit at T = 1, 2, 3, 4, 8 and 16, and the quant suite passes 16/16. Draft cost: k=1 1.4 ms, k=2 2.4, k=3 3.5, k=4 4.5.

Draft length sweep after these changes (decode tok/s, short_qa / code_refactor / long_context / story_gen; mean accepted tokens per step in brackets):

| Mode | Decode tok/s | Accepted per step |
| --- | --- | --- |
| off | 53.3 / 52.5 / 50.1 / 53.0 | 1 |
| mtp, k=1 | 63.9 / 66.0 / 60.3 / 48.2 | 1.87 / 1.94 / 1.88 / 1.48 |
| mtp, k=2 | 47.4 / 59.6 / 47.9 / 38.9 | 2.10 / 2.54 / 2.19 / 1.70 |
| mtp, k=3 (`spec_v2`, before the RMS handoff) | 38.8 / 49.0 / 40.5 / 32.9 | 2.14 / 2.65 / 2.27 / 1.70 |
| auto (k=1) | 65.2 / 66.7 / 61.2 / 53.5 | 1.87 / 1.94 / 1.88 / 1.50 |

k=1 is the default (`DEFAULT_QWEN4_MTP_DRAFT_LEN`). A 3- or 4-token window costs 2x to 2.2x a decode token, and acceptance of the second and third draft falls fast, so longer drafts lose. `--spec auto` runs MTP for 12 steps, then falls back to the pipelined plain decode when MTP is slower per token than plain decode (18.9 ms, refreshed after 16 plain tokens). That is what happens on story_gen, where only 48% of drafts are accepted.

Verdict: MTP k=1 is 20 to 25% faster than plain decode on 3 of the 4 prompts, and auto never loses. It is far from the THEORY.md target, because a 2-token window costs 1.41x a decode token where the bytes say 1.12x (2.53 GB against 2.26 GB).

Batching. A batch step is one window over one row per active slot: projections, HC, router, MoE and the head run once over all rows with the same `T = n` kernels as verify, while GDN, PLE fusion and attention run per slot on its own state. Slots update their SSM state in place (no rollback without speculation), and each slot's KV is sized at admission. Every slot of batch 8 and batch 16 emits the tokens of the single-stream `--spec off` run of its prompt (8/8 and 16/16). Batch 8: aggregate decode 99.1 tok/s, end-to-end generation 35.2 tok/s, 18.9 s of prefill. Batch 16: 104.5, 37.3, 35.5 s. Peak RSS 1.9 / 2.3 GiB (weights are no-copy mmap). Prefill dominates end to end: it runs one slot at a time, and the two long_context prompts per 8 slots take about 14 of the 19 s.

Prefill chunk size (`qwen4_pp_sweep.sh`, medians of 3 processes):

| Chunk | pp128 | pp512 | pp2048 |
| ---: | ---: | ---: | ---: |
| 512 | 348.0 | 454.9 | 450.3 |
| 1024 | 348.3 | 455.2 | 482.2 |
| 2048 | 348.2 | 454.6 | 506.2 |

The single-stream default is now 2048. Prompt-suite prefill went from 363 to 414 tok/s on code_refactor and from 395 to 439 on long_context, and all 4 prompts emit the same tokens with chunks of 512 and 2048. The scratch is about 0.3 MB per token, so at 2048 batch 16 failed with `kIOGPUCommandBufferCallbackErrorOutOfMemory` under the 14 GiB wired limit. The batch engine therefore keeps 1024-token chunks (`LOOPY_QWEN4_BATCH_PREFILL_CHUNK`), and its slots still match single-stream output on every prompt.

Short prompts are the weak spot of prefill: 32 tokens take 225 ms and 128 take 473 ms (`prefill_length_timing`). The stage profile at 32 tokens puts 50% in the MoE prefill GEMMs. Each expert gets 1 or 2 rows, but the GEMM still dequantizes 32-row tiles into threadgroup memory, at about 27 us per expert and layer against about 12 us for the decode GEMV path.

### 2026-12-07 06:00 UTC: first full comparison against llama.cpp

`bench/compare.py` has a Mac mode now. `--llama-stored-json` and `--llama-stored-batch N=PATH` take the llama.cpp side from the stored baselines in `bench/results/mac` instead of running llama.cpp, so the rounds only run loopy. `--batch-parity-ref single` checks every batch slot against the same engine's single-stream greedy output, because Greedy Parity against llama.cpp cannot pass on this model: llama.cpp leaves the f64 reference on every prompt, and loopy tracks the reference longer on 3 of 4. The job is `bench/mac/jobs/qwen4_compare.sh` (detached, under the GPU lock, 5 rounds). Results: `bench/results/mac/comparison_qwen4_mac.{md,json}`.

The first 5-round run (`comparison_qwen4_mac_nowarm.{md,json}`) measured the page cache more than the engine: pp512 252.8, pp2048 208.1 and tg128 49.1 tok/s, against 455 / 506 / 53 in back-to-back runs. Running the exact synthetic command twice in a row gave pp2048 208.9 and then 506.0. Prompt runs showed the same pattern: the first process after a different workload was slow (long_context prefill 251 to 283 tok/s in some rounds, 438 in others). The cause is memory. The VM has 16 GiB, the GPU weights are 11.8 GiB of file-backed mmap pages, and the PLE table is another 10.7 GiB of the same file that gathers read at random. Each workload faults in its own PLE rows and pushes out expert pages that the next workload needs, and the GPU then faults those back from the SSD.

Three changes came out of this:
- The PLE gather is multi-threaded for 8 or more tokens (up to 8 threads, each token still computed by one thread, so the values are unchanged). A cold gather is bound by page faults, and this keeps several reads in flight.
- The PLE table range gets `MADV_RANDOM`, so a fault does not read ahead into neighbouring rows nobody asked for.
- `LOOPY_BENCH_WARM=1` (set by `qwen4_compare.sh`) runs every timed Metal Qwen4 prefill and prompt once untimed first. The comparison then measures the engine with its pages resident, which is also how the llama.cpp numbers were taken (llama-bench warm-up, server warm-up, repeated runs).

I also tried `MADV_WILLNEED` on the weight chunks at load. The next prompt run got slower (short_qa prefill 106 tok/s against 123), so I dropped it.

Warm comparison, 5 rounds, medians (tok/s):

| Case | llama.cpp | loopy | ratio |
| --- | ---: | ---: | ---: |
| pp128 | 268.8 | 348.1 | 1.29x |
| pp512 | 315.0 | 455.7 | 1.45x |
| pp2048 | 474.3 | 506.2 | 1.07x |
| tg128 | 43.6 | 49.4 | 1.13x |
| tg256 | 43.5 | 53.9 | 1.24x |
| prompt decode, off (short_qa / code_refactor / long_context / story_gen) | 43.6 / 44.3 / 43.4 / 43.4 (llama:none) | 53.9 / 53.1 / 50.4 / 53.6 | 1.16x to 1.24x |
| prompt decode, MTP | 46.5 / 51.3 / 48.1 / 35.5 (llama:draft-mtp) | 65.2 / 66.5 / 61.1 / 51.5 | 1.27x to 1.45x |
| prompt decode, auto | | 65.2 / 66.6 / 61.1 / 53.3 | 1.23x to 1.50x vs llama:none |
| batch 8 aggregate decode | 79.1 | 99.1 | 1.25x |
| batch 8 end-to-end generation | 37.7 | 36.8 | 0.97x |
| batch 16 aggregate decode | 3.6 (llama.cpp thrashes at ctx 65536) | 103.9 | |

Parity in this run: every loopy mode matches the f64 reference for all 128 tokens on short_qa and long_context, diverges at the near-tie at 107 on story_gen, and at token 0 on code_refactor (the prefill near-tie from 04:10). llama.cpp matches the reference on no prompt. All 40 batch-8 slots and all 80 batch-16 slots match loopy's single-stream output.

tg128 (49.4) still trails tg256 (53.9) inside the full synthetic process, where it runs right after pp2048. It reaches 53.4 when it runs alone, so something left over from the pp2048 run costs about 200 ms. I have not found what yet.

Verdict: loopy is ahead of llama.cpp on every single-stream number on this box, by 1.07x (pp2048) to 1.50x (auto decode on code_refactor), and it is more accurate. It is not 3x. Batch end-to-end ties llama.cpp because prefill runs one slot at a time. Decode reaches 121 GB/s, 61% of the 200 GB/s THEORY.md ceiling (88.7 tok/s), and MTP k=1 reaches 61 to 67 tok/s, where THEORY.md expects about 120 at 80% acceptance. The gap is the verify window: 2 tokens cost 1.41x one token, where the bytes say 1.12x.

### 2026-12-07 06:05 UTC: decode track, baseline and per-class profile

Single-stream decode work runs in its own checkout on the box (`~/loopy-dec`) through `bench/mac/jobs/dec_run.sh`, which builds without the GPU lock and then runs a list of steps under one lock. Two new tests in `crates/loopy-engine/tests/qwen4_metal_tests.rs` do the measuring:
- `decode_bench` runs 128 greedy tokens on each prompt of `bench/prompts_qwen4.json` with spec modes off and MTP k=1, one untimed pass and then 5 timed ones, and prints the medians, the token ids, the forward-window time for 1, 2 and 3 tokens and the MTP draft time. It fails if the modes emit different tokens.
- `class_bench` replays one kernel class of every layer (HC, projections, attention output, router, MoE gate/up, MoE down, LM head) 50 times at the decode shapes, with and without the barrier the engine puts after every dispatch.

Baseline (HEAD `ae81524`, 4 timed runs, run-to-run spread about 0.2%):

| Prompt | off tok/s | MTP k=1 tok/s | accept length |
| --- | ---: | ---: | ---: |
| short_qa | 53.96 | 65.29 | 1.87 |
| code_refactor | 53.35 | 67.25 | 1.94 |
| long_context | 50.75 | 61.21 | 1.88 |
| story_gen | 53.83 | 51.63 | 1.48 |

A 1-token forward takes 18.5 ms on the GPU, 2 tokens 26.5 to 27.0 ms (1.43x) and 3 tokens 37.4 ms. The MTP draft takes 1.40 ms.

Per-class time for one token across all 40 layers, in ms (2-token window in brackets):

| Class | with barriers | without barriers |
| --- | ---: | ---: |
| HC (hc_down + hc_up_collapse, 80 sites) | 3.65 (6.74) | 2.11 (4.30) |
| QKV and other input projections | 3.89 (4.38) | 3.55 (3.94) |
| attention output | 1.81 (2.40) | 1.46 (1.75) |
| router | 1.09 (1.29) | 0.96 (1.02) |
| MoE gate/up | 2.61 (4.51) | 2.21 (4.13) |
| MoE down + combine | 1.98 (3.13) | 1.42 (2.52) |
| LM head | 1.99 (2.15) | 1.99 (2.15) |

An empty kernel costs 2.3 to 2.7 us per dispatch with the barrier and 0.9 us without it. The decode step has about 457 dispatches, so barriers and kernel tails cost about 3.3 ms of the 18.5. Every decode kernel moves 250K to 320K weights per microsecond whatever the quant type, so the kernels are bound by instruction issue more than by bytes: about 3.24 G weights per token gives 10.8 ms of kernel time at that rate, close to the 11.3 ms the bytes alone need at 200 GB/s. The 2-token window costs 1.43x mostly in HC (+3.1 ms) and MoE (+3.1 ms), which scale with the token count, while the dense projections only add 12%.

### 2026-12-07 06:12 UTC: HC knock-outs and hc_up from hc_li (rejected)

Timing-only knock-outs of `hc_down`: skipping the inverse RMS saves 0.23 ms per token (2.13 to 1.90 ms), skipping the GEMV leaves 0.78 ms. So the HC GEMVs themselves are the cost, and the fused on-the-fly RMSNorm of the input costs little at 1 token but scales with the token count.

`LOOPY_Q4_HCUP_DIRECT=1` fed `hc_up_collapse` the SiLU of `hc_li` through a new activation source instead of staging it in threadgroup memory. Same bits, slower: hc_up 1.96 ms against 1.44 at 1 token, 4.18 against 3.36 at 2, and MTP decode fell 1 to 2% (short_qa 63.80, code_refactor 65.22). Removed.

### 2026-12-07 06:24 UTC: byte-vector conversion and xor signs in the dequant (rejected)

`LOOPY_Q4_FASTDQ=1` converted the 4 grid bytes with one `uchar4` conversion and applied signs by xor of the float sign bits. Same bits, but MoE gate/up went from 2.6 to 3.6 ms per token and decode from 53 to 49.7 tok/s on code_refactor. The compiler already does well with the shift-and-mask form. Removed.

### 2026-12-07 06:44 UTC: decode HC through a normalized copy for verify windows (accepted)

`hc_down` computes RMSNorm on the fly for every weight block it reads, once per token, and `hc_up_collapse` does it again. For windows of 2 to 16 tokens the engine now runs HC as three kernels: `q4q_hc_norm` writes the normalized `res_hc` rows and the inverse RMS once, `q4q_hc_down_xn` runs the GEMV over that copy and also writes `SiLU(hc_li[..n_lr])`, and `q4q_hc_up_xn` runs the up GEMV and the collapse. The arithmetic of each value is the one `hc_down` + `hc_up_collapse` use, so the outputs are bitwise equal; `hc_down_and_up_collapse` in `qwen4_quant_test.rs` checks that for 1, 2, 3, 4, 8 and 16 tokens and 1, 2 and 4 rows per half. One token keeps the fused pair, because the extra dispatch makes the three-kernel form slower there (HC 3.9 to 4.0 ms against 3.65). `LOOPY_QWEN4_HC_XN=0` turns it off, the default is 1 row per half.

Class bench, HC per token: 6.03 ms against 6.74 for a 2-token window, 9.63 against 11.27 for 4 tokens.

Control, candidate, control (5 timed runs each, tok/s medians):

| Prompt | off C / X / C | MTP k=1 C / X / C |
| --- | --- | --- |
| short_qa | 53.80 / 53.76 / 53.57 | 64.19 / 66.86 / 64.18 |
| code_refactor | 52.87 / 52.83 / 52.85 | 65.54 / 68.00 / 65.29 |
| long_context | 50.59 / 50.43 / 50.34 | 60.14 / 62.58 / 60.31 |
| story_gen | 53.40 / 53.45 / 53.59 | 50.76 / 53.03 / 50.72 |

MTP decode gains 3.8% to 4.5% on every prompt, off mode is within 0.3%. The 2-token window goes from 27.3 to 25.8 ms (1.43x to 1.36x a 1-token forward), the 3-token window from 38.4 to 35.6 ms. All three runs emit the baseline tokens.

### 2026-12-07 06:36 UTC: rows per half of the decode GEMVs (rejected)

More threadgroups per dispatch should shorten the kernel tails the barrier waits for, and the per-row arithmetic does not depend on how many rows a half owns, so I made the rows per half a knob of the MoE gate/up (2 to 1 gate+up row pairs), MoE down (2 to 1), the dense GEMV (2 to 1 or 4) and the fused `hc_down` (4 to 2 or 1). The kernel suites pass bitwise with every setting. Every change made things slower:

| Class, 1 token (2 tokens) | default | fewer rows | 4 rows |
| --- | ---: | ---: | ---: |
| MoE gate/up | 2.63 (4.52) | 3.08 (4.56) | |
| MoE down | 1.99 (3.14) | 2.04 (3.26) | |
| projections | 3.88 (4.48) | 4.07 (4.83) | 3.96 (6.35) |
| attention output | 1.73 (2.38) | 1.90 (3.19) | 1.84 (3.22) |
| hc_down | 1.82 to 2.09 (3.04 to 3.28) | 2.28 at 2 rows, 3.17 at 1 (4.36, 4.84) | |

Fewer rows per thread means less independent work in flight per thread, and that costs more than the shorter tail saves. Reverted.

### 2026-12-07 06:52 UTC: two weight blocks per loop step in the 1-token GEMVs (rejected)

To get more loads in flight per thread, the 1-token path of `q4q_core` decoded two weight blocks per step and then added the two partial sums in block order (same bits; the kernel suites pass). It made every class slower: MoE gate/up 2.5 to 3.7 ms, HC 3.25 to 4.43 ms, projections 3.95 to 4.51 ms, and off-mode decode fell from 53.8 to 44.9 tok/s on short_qa. The extra registers cost more occupancy than the extra loads buy. Together with the rows-per-half result, the decode kernels sit at a balance point between work per thread and threads per core. Removed.

### 2026-12-07 07:04 UTC: IQ grids from constant memory in the per-token MoE kernels (accepted)

`q4q_moe_gate_up` and `q4q_moe_down_combine` copied the IQ grid (4 to 8 KB) into threadgroup memory in every threadgroup, then waited on a barrier, for 18 to 27 threadgroups per expert slot. They now read the program-scope grid tables directly. The dequant code is the same template over the grid pointer type, so the bits do not change. Class bench, MoE per token: 4.26 ms against 4.51 for 1 token, 7.21 against 7.65 for 2. `LOOPY_Q4_GRIDC=0` restores the copy.

Control, candidate, control (5 timed runs each, tok/s medians, HC change above already in):

| Prompt | off C / X / C | MTP k=1 C / X / C |
| --- | --- | --- |
| short_qa | 53.81 / 54.60 / 53.63 | 66.95 / 67.98 / 66.91 |
| code_refactor | 53.01 / 53.69 / 52.72 | 68.14 / 69.13 / 68.13 |
| long_context | 50.41 / 51.30 / 50.22 | 62.70 / 63.52 / 62.69 |
| story_gen | 53.76 / 54.43 / 53.47 | 52.96 / 53.77 / 53.00 |

The candidate beats both controls on all 8 cells, by 1.2% to 1.8%, and an earlier run (06:09, 3 timed runs) gave the same direction. The 1-token forward goes from 18.6 to 18.3 ms, the 2-token window from 25.5 to 25.0 ms. Same tokens in every run. One oddity: the control that opened this job, right after the class benches, ran at 55.7 tok/s off on short_qa, faster than anything since. I could not reproduce it and have no explanation; the two controls next to the candidate agree with each other within 0.5%.

### 2026-12-07 07:22 UTC: grouped MoE path for 2-token verify windows (rejected)

`LOOPY_QWEN4_MOE_TOKEN_MAX=1` sends 2-token windows through the grouped MoE path (plan, grouped gate/up, grouped down, combine), which reads each expert used by the window once and the shared expert once. It costs two more dispatches per layer and the plan kernel, and it lost by a wide margin: MTP k=1 63.05 / 62.83 / 58.39 / 49.60 tok/s against controls of 69.31 / 70.62 / 64.72 / 54.97 and 69.27 / 70.79 / 64.63 / 54.83, and the 2-token window went from 24.8 to 27.2 ms. Same tokens. At 2 tokens the two windows share few routed experts, so there is little to dedupe. Default stays at 3.

### 2026-12-07 07:50 UTC: decode track, before and after

Final branch state against the same binary with both changes switched off (`LOOPY_QWEN4_HC_XN=0 LOOPY_Q4_GRIDC=0`), control, candidate, control, 5 timed runs each, tok/s medians:

| Prompt | off C / X / C | MTP k=1 C / X / C |
| --- | --- | --- |
| short_qa | 56.76 / 54.94 / 53.93 | 66.35 / 69.21 / 65.20 |
| code_refactor | 53.14 / 53.94 / 53.10 | 66.48 / 70.39 / 66.53 |
| long_context | 50.53 / 51.46 / 50.54 | 61.26 / 64.74 / 61.31 |
| story_gen | 53.62 / 54.76 / 53.75 | 51.62 / 54.85 / 51.70 |

The first control's short_qa off median is an outlier (its 5 runs spread from 54.3 to 57.0, the widest of the day); the other 15 cells agree. MTP k=1 is up 4.0% to 6.2% on every prompt and off mode 1.5% to 2.1%. The 1-token forward went from 18.5 to 18.2 ms on the GPU, the 2-token window from 26.2-26.9 to 24.5 ms, so a verify window now costs 1.35x a decode token (1.43x before). All three runs emit the baseline tokens.

Synthetic tg128 (`dec_tg.sh`, 5 alternating processes): 54.54 tok/s with both changes off, 55.49 with them on (+1.7%). The first control run read 49.7, the usual cold first process.

Gates on the final branch state: `qwen4_quant_test` (16 tests) and `qwen4_ops_test` (15) pass with the real tensors, including the token-t-of-n against 1-token rules. `qwen4_spec_parity.sh dec_spec "off mtp1 auto"`: all 3 modes emit the same 128 tokens on all 4 prompts, and the f64 agreement is unchanged (all 128 on short_qa and long_context, first divergence at 107 on story_gen, token 0 on code_refactor). CLI decode there: off 55.3 / 54.5 / 51.6 / 55.1, MTP k=1 69.3 / 70.5 / 64.7 / 54.6, auto 69.5 / 70.6 / 64.6 / 55.2. `qwen4_batch_parity.sh`: 8 of 8 and 16 of 16 slots match single-stream; aggregate batch decode 101.0 tok/s at 8 and 113.6 at 16 (99.1 and 103.9 in the 06:00 comparison).

### STATUS 2026-12-07 07:55 UTC: decode track

Best against baseline (same binary, changes off, medians of 5): MTP k=1 decode 69.2 / 70.4 / 64.7 / 54.9 tok/s on short_qa / code_refactor / long_context / story_gen, up from 65.2-66.4 / 66.5 / 61.3 / 51.7. Off mode 54.9 / 53.9 / 51.5 / 54.8, up from 53.9 / 53.1 / 50.5 / 53.7. Synthetic tg128 55.5 tok/s, up from 54.5. A 2-token verify window costs 1.35x a decode token, down from 1.43x. None of the goals is met: MTP decode is at about half of 131 tok/s, tg128 is at 63% of the 88.7 tok/s ceiling, and the verify window is above 1.15x.

Two changes landed (HC through a normalized copy for verify windows, IQ grids from constant memory). Five did not: hc_up reading SiLU of hc_li directly, the uchar4/xor dequant, rows per half (in 4 kernel families), two blocks per loop step, and the grouped MoE path for 2 tokens. The last three in a row made things slower, which is the stop condition.

What limits decode now, measured:
- The kernels are bound by instruction issue, not bytes. Every decode GEMV moves 250K to 320K weights per microsecond whatever the format, so about 3.24 G weights per token take about 10.8 ms. The bytes alone would take 11.3 ms at 200 GB/s, so the two limits are close, but the GPU does not overlap them: each change that put more work in flight per thread (more rows, two blocks) lost occupancy and got slower, and each change that cut work per thread (fewer rows) lost the latency hiding.
- Barriers and kernel tails cost about 3.3 ms of the 18.2 ms token. There are about 457 dispatches, and an empty dispatch costs 2.3 to 2.7 us with the barrier against 0.9 without.
- Verify windows scale with the token count in HC and MoE. After the HC change, HC costs 6.0 ms for 2 tokens against 3.3 to 3.7 for 1, and MoE 7.2 against 4.3. Different tokens in a window share few routed experts, so deduping them (the grouped path) does not pay at 2 tokens.
- The MTP draft adds 1.4 ms per verify cycle and story_gen accepts only 48% of drafts, so MTP barely beats off mode there.

Remaining levers, best first:
1. A different lane layout for the IQ2_XS/IQ2_S/IQ3_XXS dequant that does fewer instructions per weight (for example 32 weights per lane with one 16-byte load, or the grid lookup done once per 8 weights and shared across 2 rows). This is the only lever that attacks the issue limit; worth up to about 3 ms per token.
2. Fewer barriers: fuse the router top-k into its GEMV, fold the small norm and copy kernels into their neighbours, and skip barriers between dispatches that touch disjoint buffers. About 0.5 to 1 ms per token.
3. Shared expert computed once per 2-token window with the 2-token core (same bits). About 1% of a verify window.
4. A cheaper MTP draft. It costs 1.4 ms per verify cycle, about 5% of the cycle; I have not profiled where it goes.

### 2026-12-07 06:15 UTC: prefill ceiling measured (branch qwen4-climb-prefill)

Goal of this branch: pp128 903, pp512 948, pp2048 1421 tok/s (3x llama.cpp), and a lower TTFT on 36 to 47-token prompts. Start: pp128 348, pp512 455, pp2048 506.

`bench/mac/mma_peak.swift` and `bench/mac/mma_tile.swift` measure the matrix paths (table in THEORY.md). `simdgroup_float8x8` reaches 6.18 TFLOPS from registers and 5.33 TFLOPS fed from threadgroup memory. `simdgroup_half8x8` reaches 6.38, so half precision is worth 3%. The prefill GEMMs are 5.55 GFLOP per token. pp2048 at 1421 tok/s would need 7.9 TFLOPS on the GEMMs alone, above peak. pp512 at 948 needs 5.26 TFLOPS, which is the threadgroup-fed peak with no dequant work at all. Neither target can be hit on this GPU. The practical ceiling, at the 4.3 TFLOPS the best dense tile reaches plus the measured attention and GDN time, is about 650 to 700 tok/s.

Kernel breakdown at T = 512 (`bench_prefill` in `qwen4_quant_test.rs`, LOOPY_Q4Q_BENCH=1), 1137 ms in all: MoE gate_up 376 ms, MoE down 210, MoE plan 23, MoE combine 14, dense GEMMs about 380 at 3.8 TFLOPS, HC 146. The MoE plan alone is 83 ms at T = 2048. At T = 40 and 128 the MoE tiles are mostly empty: each expert gets 1 to 4 pairs and still dequantizes a 32-row tile.

Rejected before any engine run:
- f16 hi+lo split of activations. f16 MMA is 1.03x f32 MMA here, and the split needs two or three MMAs per product.
- A 64x64 tile with 128 threads (16 accumulators per simdgroup). It spills and runs at 790 GFLOP/s.
- GEMV for every expert at large T. The decode GEMV core tops out at 1.2 to 1.3 TFLOPS, so it only wins for experts with few pairs.

### 2026-12-07 06:35 UTC: MoE prefill v2, per-expert tile classes

`q4q_moe_plan2` (one threadgroup, threadgroup atomics, about 80 us at every T against 0.59 ms at T = 512 and 2.07 ms at T = 2048 for the old plan) sorts each expert into a class by its pair count c: GEMV when c <= 4 (`LOOPY_QWEN4_MOE_GV`), otherwise floor(c / 32) tiles of 32 plus one tile of 32, 16 or 8 for the remainder. It writes the indirect dispatch arguments of the 4 gate_up and 4 down classes, so the host never reads a count. The tile kernels share the K order of the old 32-pair kernels, so an expert in the 32 class gives the same bits as before; a GEMV-class expert differs by f32 rounding (within 1e-5 in `moe2_prefill_matches_v1`). `LOOPY_QWEN4_MOE_V1=1` runs the old path.

Kernel bench, uniform routing, IQ2_XS layer (gate_up / down, ms): T = 40 5.82 / 3.30 to 1.79 / 1.13, T = 128 8.17 / 4.70 to 3.39 / 2.24, T = 512 9.0 / 5.5 to 7.84 / 4.89, T = 2048 about equal.

Engine A/B (`pp_ab.sh moe2_ab`, one binary, A = `LOOPY_QWEN4_MOE_V1=1`, B = default, A B A B ... with a warm pass before every case, tok/s):

| Case | A median (6 runs) | B median (5 runs) | B/A |
| --- | ---: | ---: | ---: |
| pp40 | 187.5 | 269.0 | 1.435 |
| pp128 | 348.8 | 450.8 | 1.293 |
| pp512 | 456.5 | 518.5 | 1.136 |
| pp2048 | 504.9 | 524.8 | 1.039 |

Every B run beats both neighbouring A runs on pp40, pp128 and pp512. At pp2048 the last pair tied at 503.1, when both sides slowed down by the same amount.

Gates (`bench/mac/jobs/prefill_gates.sh moe2_gates`): both kernel suites pass, including `moe2_prefill_matches_v1` and the bitwise tests. off, mtp1 and auto emit the same tokens on all 4 prompts. Batch 8 and batch 16 slots match single-stream output (8/8, 16/16). Against the f64 reference, long_context still matches all 128 tokens and story_gen still diverges at 107. Two prompts moved:
- code_refactor now matches all 128 tokens. The old token-0 divergence was not a near-tie: teacher-forced, the old run picked the reference's rank-2 token with a gap of 1.26 logits.
- short_qa now diverges at 92, where the reference margin is 0.097 (rank 1, a near-tie).

Teacher-forced agreement (`loopy reference --teacher-force`, f64, those two prompts): base 128 + 127, MoE v2 127 + 128. The total does not drop, and the one remaining miss is a near-tie instead of a 1.26-logit error. Accepted with gv = 4.

### 2026-12-07 07:14 UTC: dense prefill GEMM tile by shape

`gemm_prefill` now picks the `q4q_gemm_pf` tile from the matrix: 32 rows x 128 tokens with 256 threads when rows >= 1024 and the window has 128+ rows, 32 x 64 with 128 threads for 33 to 127 rows, and the original 32 x 32 kernel for small matrices (ba, router, indexer k) and windows of 32 or fewer. Every tile gives the bits of the original kernel (`gemm_prefill_tiles_bitwise`), so tokens cannot change. `LOOPY_Q4Q_GEMM_TILE=<n>` forces one tile. qkvz at T = 512 goes from 6.8 to 6.0 ms (3.8 to 4.3 TFLOPS).

Engine A/B (`tile_ab`, A forces tile 0, both sides with the split hc_down off, tok/s):

| Case | A median (6) | B median (5) | B/A |
| --- | ---: | ---: | ---: |
| pp40 | 267.7 | 272.9 | 1.019 |
| pp128 | 450.4 | 465.7 | 1.034 |
| pp512 | 518.3 | 540.2 | 1.042 |
| pp2048 | 521.4 | 535.6 | 1.027 |

Every B run beats its neighbouring A runs. Accepted.

### 2026-12-07 07:17 UTC: hc_down split by stream for windows up to 1024 rows

hc_down has 260 output rows, so the prefill GEMM has only 9 row tiles and leaves most of the GPU idle on short windows. `q4q_hc_down_split` gives each of the 4 streams its own threadgroups (4x the grid) and writes per-stream partial sums; `q4q_hc_down_reduce` adds them in a fixed order and scales. The sum order differs from the one-accumulator kernel, so the bits change at the f32 rounding level (checked against the f64 reference and the decode form in `hc_prefill_matches_decode`). Kernel time per call: T = 40 344 to 186 us, T = 128 398 to 289 us, T = 512 899 to 831 us, T = 2048 2974 to 3053 us, so the engine uses it up to 1024 rows (`LOOPY_QWEN4_HC_SPLIT`, 0 turns it off).

Engine A/B (`hcsplit_ab`, A = `LOOPY_QWEN4_HC_SPLIT=0`, B = 1024, tok/s):

| Case | A median (6) | B median (5) | B/A |
| --- | ---: | ---: | ---: |
| pp40 | 273.5 | 302.5 | 1.106 |
| pp128 | 465.8 | 481.8 | 1.034 |
| pp512 | 540.1 | 542.8 | 1.005 |
| pp2048 | 535.9 | 535.8 | 1.000 (2048-row chunks keep the old kernel) |

pp512 is small but every B run (541.7 to 542.9) beats every A run (539.7 to 541.0).

Gates (`tilehc_gates`, run with `LOOPY_QWEN4_MOE_GV_NT=8 LOOPY_QWEN4_MOE_T64=0` so the engine matched the commit under test): kernel suites pass, off/mtp1/auto agree on every prompt, batch 8 and 16 match single-stream. Against f64: short_qa back to all 128, long_context all 128, story_gen 107, but code_refactor now diverges at 50, the reference's tightest step (margin 0.075). Teacher-forced on code_refactor: 125/128, with misses at steps 50, 86 and 94 (gaps 0.075, 0.107, 0.031). Summed over the two prompts that moved, that is 128 + 125 = 253 against 255 for MoE v2 and for the baseline. Agreement dropped, so the split is rejected, even though every miss is a near-tie. It is replaced by the narrow-tile kernel below, which keeps the bits.

GEMV class check (`gv_ab`, same binary, A = `LOOPY_QWEN4_MOE_GV=0`, B = 4): pp40 274.7 to 302.2 (1.100), pp128 454.1 to 482.7 (1.063), pp512 528.8 to 541.9 (1.025), pp2048 533.4 to 535.7 (1.004). So about half of the MoE v2 gain at short prompts comes from the GEMV class, the part that moved the short_qa near-tie.

CPU syncs and the PLE gather are not worth a lever here. A warm pp40 run reports 149.5 ms wall and 148.2 ms of GPU time (from `eff_gb_s`), so the CPU-side gather, encoding and the one sync per chunk cost about 1.3 ms, under 1%.

### 2026-12-07 07:32 UTC: token group of the MoE GEMV class sized to the expert

The GEMV class ran every expert with the 8-token group of the decode core, so a 1-pair expert still kept 32 accumulators per thread and reduced all of them. `q4q_moe2_gate_up_gemv` and `q4q_moe2_down_gemv` now pick the group per expert (1, 2, 4 or 8, capped by the function constant the host derives from `gv_max`). Every group size gives the same per-token bits; `moe2_prefill_matches_v1` checks caps 1, 2, 4 and 8 bitwise against each other. Kernel time at T = 128 (uniform routing, IQ2_XS gate_up): 3515 to 3178 us.

Engine A/B (`gvnt_ab`, A = `LOOPY_QWEN4_MOE_GV_NT=8`, both with 64-pair tiles off, tok/s):

| Case | A median (6) | B median (5) | B/A |
| --- | ---: | ---: | ---: |
| pp40 | 312.4 | 315.0 | 1.008 |
| pp128 | 491.4 | 494.3 | 1.006 |
| pp512 | 536.1 | 548.4 | 1.023 (A noisy: 472 to 547) |

Small, but every B run beats both neighbouring A runs on pp40 and pp128, with spreads under 1 tok/s. Same bits, so no parity change. Accepted.

### 2026-12-07 07:35 UTC: 64-pair MoE tiles

Routed experts with at least 49 pairs left now take MMA tiles of 64 pairs (`q4q_moe2_gate_up` with 256 threads and 2 x 4 simdgroups, `q4q_moe2_down` with 128 threads), then the 32/16/8 classes take the rest. The shared expert stays on 32-pair tiles. The plan grew a fifth class and two more indirect argument triples. Same K order, so the same bits: `moe2_prefill_matches_v1` now also runs T = 600 (hot experts with 200+ pairs) and checks 64-pair tiles on and off bitwise against v1. Kernel time at T = 2048 (uniform routing, 64 pairs per expert): IQ2_S gate_up 28.4 to 23.8 ms, IQ2_XS gate_up 24.2 to 22.5 ms; down is about even.

Engine A/B (A = `LOOPY_QWEN4_MOE_T64=0`, B = on, tok/s):

| Run | Case | A median (6) | B median (5) | B/A |
| --- | --- | ---: | ---: | ---: |
| `t64_ab` | pp512 | 548.2 | 561.5 | 1.024 |
| `t64_ab` | pp2048 | 534.4 | 548.4 | 1.026 (first pair noisy) |
| `t64b_ab` (repeat) | pp2048 | 535.7 | 551.4 | 1.029 |

In the repeat every B run beats both neighbouring A runs. Accepted.

### 2026-12-07 08:06 UTC: narrow row tiles for the prefill hc_down

The replacement for the rejected stream split. `q4q_hc_down_narrow` runs the same one-accumulator K loop over all 8192 columns as `q4q_hc_down_prefill`, with 8- or 16-row tiles instead of 32, so it has 33 or 17 row tiles instead of 9 and gives the same bits (`hc_prefill_matches_decode` checks both widths bitwise). It gains much less than the split, because the serial 8192-long K loop per threadgroup, not the grid size, is what limits short windows. Kernel time per call: T = 40 332 to 280 us (8 rows), T = 128 399 to 375 us (16 rows), T = 512 895 to 1002 us (16 rows, slower), T = 1024 1582 to 1862 us.

The first engine A/B used it up to 1024 rows (8 rows up to 128): pp40 1.049, pp128 0.998, pp512 0.992. A second (`narrow16_ab`) put 16 rows ahead of 8 at pp128 (1.016) and behind at pp40 (0.991). The engine now uses 8 rows up to 64, 16 rows up to 192 (`LOOPY_QWEN4_HC_NARROW`, `LOOPY_QWEN4_HC_NARROW_TM`), and the 32-row kernel above that.

Engine A/B with those limits (`narrow2_ab`, A = `LOOPY_QWEN4_HC_NARROW=0`, tok/s):

| Case | A median (6) | B median (5) | B/A |
| --- | ---: | ---: | ---: |
| pp40 | 282.8 | 296.6 | 1.049 |
| pp128 | 480.9 | 486.6 | 1.012 |
| pp512 | 558.3 | 558.7 | 1.001 (not used at 512) |

Every B run beats its neighbouring A runs on pp40 and pp128. Same bits, so no parity change. Accepted.

Gates on the final tree (`final_gates`, every accepted change in, defaults): both kernel suites pass; off, mtp1 and auto agree on every prompt; batch 8 and 16 slots match single-stream (8/8, 16/16). The tokens are those of the MoE v2 run: all 128 on code_refactor and long_context, 92 on short_qa (margin 0.097 near-tie), 107 on story_gen, so the teacher-forced totals are the MoE v2 ones (127 + 128 on the two prompts that moved, against 128 + 127 at the start). Batch prefill time: batch 8 18.9 s at the start of the day, 16.4 s after MoE v2, 15.1 s now; batch 16 35.5, 39.2 and 32.1 s.

### 2026-12-07 08:12 UTC: STATUS of the prefill climb (branch qwen4-climb-prefill)

Start against final in one binary (`final_ab`). A turns every change off (`LOOPY_QWEN4_MOE_V1=1 LOOPY_Q4Q_GEMM_TILE=0 LOOPY_QWEN4_HC_NARROW=0`), which gives the arithmetic and speed of the start of the branch. B is the default. Warm, A B A B ..., medians in tok/s:

| Case | llama.cpp | loopy start (6 runs) | loopy now (5 runs) | now / start | now / llama.cpp | 3x target | practical ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pp40 (TTFT) | | 187.2 (214 ms) | 296.3 (135 ms) | 1.58x | | | |
| pp128 | 301.1 | 348.7 | 486.5 | 1.40x | 1.62x | 903 | below pp512's |
| pp512 | 316.0 | 456.7 | 557.8 | 1.22x | 1.77x | 948 | about 650 to 700 |
| pp2048 | 473.7 | 504.2 | 550.3 | 1.09x | 1.16x | 1421 | about 665 |

The 3x targets are not reachable on this GPU. THEORY.md has the arithmetic: 1421 tok/s needs 7.9 TFLOPS on the GEMMs alone, above the 6.2 TFLOPS register-only MMA peak, and 948 needs 5.26 TFLOPS, the threadgroup-fed peak with no time left for dequantization, attention or GDN. pp512 now runs at about 80 to 85% of the practical ceiling.

Accepted: MoE v2 tile classes with a GEMV class (0c03b06), dense tile by shape (df4091d), GEMV token group per expert (6d66ccd), 64-pair MoE tiles (82df684), narrow hc_down tiles (23576bd). Rejected: f16 hi+lo split (f16 MMA is 1.03x), 64x64 tile with 128 threads (spills), GEMV-only MoE at large T, stream-split hc_down (faster, 1.106x at pp40, but teacher-forced agreement fell from 255 to 253), CPU sync and PLE overlap (1.3 ms of a 149 ms pp40, nothing to win).

What limits further gains, measured:
- MoE is still about half of prefill. The MMA tiles reach 2.0 to 3.4 TFLOPS against 4.3 for the dense tiles, because IQ2_XS, IQ2_S and IQ3_XXS dequantization (grid lookups and signs) has to happen once per 8 to 64 pairs instead of once per 128 tokens. At T = 40 the GEMV class runs at 0.7 to 1.0 TFLOPS.
- hc_down on short windows: one threadgroup walks all 8192 columns in one accumulator. Only splitting K helps (186 against 332 us at T = 40), and that changes the sums, which the accuracy gate did not allow.
- Attention (10 QSA layers) and GDN (30 layers) are about 240 and 200 ms of a 2048-token prefill, about 11% of it.

Remaining levers, best first:
1. Split-K hc_down (about +10% at pp40, +3% at pp128). It needs the decode hc_down to sum streams in the same order so both paths keep agreeing, which belongs to the decode owner, or an accepted near-tie move.
2. MoE GEMV class for T up to 128: more rows per threadgroup, so the IQ grid copy into threadgroup memory is paid once per 64 rows instead of 16.
3. Dequantize straight into simdgroup registers for the MoE MMA tiles, skipping the threadgroup weight stage. The upside is bounded by 6.2 against 5.3 TFLOPS at the MMA level.
4. MMA flash attention for QSA prefill (up to about 6% of pp2048).
5. Chunkwise-parallel (WY) GDN (up to about 5% of pp2048).
6. A narrower token tile for hc_up_collapse on the last partial tile of short windows (hc_up is about 9% of pp40).

### 2026-12-07 08:35 UTC: decode and prefill tracks merged into t3/qwen-mac-mini-speedup

Both branches started from ae81524. The only code conflicts were in the MoE gate/up templates of `qwen4_quant.metal`: the decode branch made the IQ grid pointer a template parameter (constant memory or threadgroup), the prefill branch made the entry list one (thread array or device plan). The merged `q4q_gate_up_body` and `q4q_gate_up_dispatch` take both, and the prefill GEMV class casts its grid to `threadgroup const uint*` as before. In `qwen4.rs` both sets of engine fields stay.

Gates on the merged tree (`prefill_gates.sh merge_gates`): `qwen4_quant_test` 19/19 and `qwen4_ops_test` 15/15 (1 ignored bench). off, mtp1 and auto emit the same tokens on all 4 prompts. Against f64: short_qa 92, code_refactor all 128, long_context all 128, story_gen 107, the same as the prefill branch's final state. Batch 8 and 16 slots match single-stream (8/8, 16/16).

Interference check, one binary, each track's knobs switched off as the control:

| Metric | control | merged | branch report |
| --- | ---: | ---: | ---: |
| decode_bench off, tok/s (C1 / cand / C2) | 53.9 / 53.2 / 50.7 / 53.7 | 55.0 / 54.1 / 51.4 / 54.9 | 54.9 / 53.9 / 51.5 / 54.8 |
| decode_bench mtp1, tok/s | 65.1 / 60.2 / 61.1 / 51.5 | 69.2 / 63.8 / 64.7 / 54.8 | 69.2 / 70.4 / 64.7 / 54.9 |
| 2-token window, GPU ms | 27.0 / 26.2 | 24.5 | 24.5 |
| tg128 (5 alternating processes) | 54.4 | 55.6 | 55.5 |
| pp40 / pp128 / pp512 / pp2048 (pp_ab, 5 runs) | 187.4 / 348.0 / 456.5 / 504.0 | 296.3 / 486.4 / 557.8 / 547.8 | 296.3 / 486.5 / 557.8 / 550.3 |

The decode control turns off `LOOPY_QWEN4_HC_XN` and `LOOPY_Q4_GRIDC`, the prefill control sets `LOOPY_QWEN4_MOE_V1=1 LOOPY_Q4Q_GEMM_TILE=0 LOOPY_QWEN4_HC_NARROW=0`. Both tracks' gains carry over unchanged. The one number that moved is MTP on code_refactor, 63.8 against 70.4 in the decode branch. That is not interference: the prefill branch changed code_refactor's tokens (it now matches f64 for all 128), and MTP accepts 1.75 tokens per step on the new text against 1.94 on the old. Both controls show the same 1.75.

Batch on the merged tree (CLI, `merge_gates_batch`): batch 8 aggregate decode 101.5 tok/s, end-to-end generation 40.8, prefill 15.1 s, decode 10.0 s. Batch 16: 114.0, 39.8, 33.6 s, 17.8 s.

### 2026-12-07 09:35 UTC: batch climb, round 1

Targets: batch 8 aggregate decode of 237 tok/s (3x llama.cpp's 79.1) and end-to-end generation well above llama.cpp's 37.7 tok/s at batch 8 and 16, with every slot still emitting its single-stream tokens.

Starting point on the merged tree. `batch_step_bench` (new, one decode step over all slots after prefill, 24 steps): batch 8 step 73.8 ms GPU (107.7 tok/s), batch 16 126 ms GPU and 135 ms wall. CLI (`merge_gates_batch`): batch 8 aggregate decode 101.5 tok/s, end-to-end 40.8, prefill 15.1 s; batch 16 114.0, 39.8, 33.6 s.

Class bench over the 40 trunk layers, GPU ms (`LOOPY_CB_CLASSES`, barriers on):

| Rows | HC (hcx) | projections | out + HcCombine | router | MoE grouped | MoE per token | lm head |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 15.1 | 10.1 | 7.8 | 2.2 | 25.8 | 25.7 | 4.5 |
| 16 | 25.2 | 19.3 | 12.9 | 3.3 | 43.6 | | 8.6 |

Nearly everything scales with the row count. A batch step is compute bound in the per-lane f32 FMA kernels, not bound by weight reads. The kernels have to stay the decode kernels (same per-lane order, same butterfly) or slots stop matching single-stream, so MMA tiles are out. Each experiment below is checked for identical bits by the kernel suites and the batch parity job.

Experiments, one at a time:

| Change | Measure | Before | After | Verdict |
| --- | --- | ---: | ---: | --- |
| Grouped MoE token group sized to each expert's entry count, IQ grid from constant memory (`LOOPY_Q4_GROUPED_FIT`) | MoE grouped, 8 / 16 rows | 25.8 / 43.6 | 21.2 / 38.9 | accepted (d6c01d6) |
| Per-lane epilogue on gemv_multi with HcCombine, hc_down_xn, hc_up_xn (`LOOPY_Q4_PAR_EPI`) | out / HC, 8 rows | 7.8 / 15.2 | 6.1 / 14.6 | accepted, windows of 8+ rows only (c655a60) |
| Same epilogue on plain projections | projections, 8 rows | 10.1 | 11.1 | rejected: slower |
| Same epilogue on grouped MoE gate/up | MoE grouped | | slower | rejected |
| hc_down_xn rows per half 1 / 2 / 4 (`LOOPY_QWEN4_HC_XN_BIG`) | HC, 8 rows; 16 rows | 15.1; 25.2 | 13.8 / 16.7; 22.6 / 29.4 | 2 accepted (fcdc5bb) |
| Per-token MoE kernels for batch windows (`LOOPY_QWEN4_MOE_TOKEN_MAX=16`) | MoE, 8 rows | 21.2 grouped | 25.7 | rejected: slower than grouped once grouped fits |
| IQ grids as float4 rows plus sign-mask tables in constant memory | MoE per token 1 row; grouped 8 rows | 4.27; 21.25 | 11.67; 58.4 | rejected: same bits, 2.7x slower (constant reads with divergent indices serialize) |
| PLE rows of a batch step gathered on up to 8 threads (`LOOPY_QWEN4_PAR_GATHER`) | CPU before submit | | | accepted (6b72596), measured only inside the combined A/B below |

Combined, `batch_step_bench` A/B in one binary (`batch_ab.sh`, A = every knob above off, A B A): batch 8 step 74.5 to 66.0 ms GPU, 106.8 to 120.1 tok/s, token hash 1add4d0679699fa2 on both sides. Batch 16 with the bench prompts (two long_context slots per 8) did not move, 126.9 against 126.85 ms. Batch 16 on short prompts only (short_qa, story_gen, code_refactor): 118.7 to 114.3 ms, 133.9 to 139.1 tok/s, hash bcac079f109b95dd on both sides. Class bench at 8 rows with everything on: HC 12.9, out 6.6, MoE grouped 21.3.

Identical-prompt prefill sharing (ec7401f, `LOOPY_QWEN4_BATCH_SHARE`). When an admitted prompt equals one already prefilled in the same admission round, the slot gets a byte copy of the donor slot's recurrent state, attention caches, history and position. The bench feeds each of its 4 prompts to 2 slots at batch 8 and to 4 at batch 16, so this is a best case for it. A server with distinct prompts gets none of it. I report both numbers.

CLI on the final tree (`bg1`, same binary, spec off, 128 tokens per slot):

| Run | batch 8 decode | batch 8 e2e | batch 8 prefill | batch 16 decode | batch 16 e2e | batch 16 prefill | slots matching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| all knobs off | 100.7 | 37.4 | 17.3 s | 112.3 | 40.5 | 32.5 s | 8/8, 16/16 |
| kernels on, no sharing | 111.8 | 37.9 | 18.0 s | 112.1 | 40.7 | 32.1 s | 8/8, 16/16 |
| default (sharing on) | 112.6 | 61.5 | 7.6 s | 115.0 | 79.7 | 8.0 s | 8/8, 16/16 |
| llama.cpp | 79.1 | 37.7 | | | | | |

Mean TTFT with sharing: 2.4 s at both sizes, against 4.7 and 6.9 s without. The CLI batch 8 decode figure is noisy: two later runs of the same binary and settings gave 112.8 and 101.0 (decode 9.0 against 10.1 s), so the step A/B above is the number to trust for the kernels.

No regressions elsewhere (`bg1`): `dec_tg` tg128 alternating 5 runs, control (every knob off) 55.4 / 55.4 / 55.7 / 56.0 after a cold first run, default 55.6 / 55.3 / 55.4 / 55.4 / 55.6. `pp_ab` pp40 296.4 to 295.7, pp128 487.4 to 486.7 (3 and 4 runs). Neither path reaches the changed code at its defaults except short exact prefills, and those keep their bits.

Gates on the final tree: `qwen4_quant_test` 19/19, `qwen4_ops_test` 15/15. off, mtp1 and auto give the same tokens on all 4 prompts, f64 agreement unchanged (short_qa 92, code_refactor 128, long_context 128, story_gen 107). MTP decode 68.1 / 61.9 / 63.8 / 51.3 tok/s, auto 69.1 / 64.0 / 64.9 / 54.8, in line with the merge. Batch 8 and 16 slots match single-stream in every run above.

Rejected: batch prefill chunk 2048 (`LOOPY_QWEN4_BATCH_PREFILL_CHUNK=2048`, `ch_b1` and `ch_b2`). Both runs failed with `kIOGPUCommandBufferCallbackErrorOutOfMemory` before batch 8 finished. The weights take 11.8 GiB of the 14 GiB wired limit, and the 2048-token scratch (about 0.3 MB per token) plus 8 slots' caches does not fit. The two 1024 controls gave batch 8 prefill 19.1 and 19.7 s.

Where batch 8 stands: 120 tok/s on the step bench, 112 in the CLI, 1.4x llama.cpp's 79.1 and half the 237 target. At 66 ms a step does about 48 GFLOP of weight FMAs (about 3B active parameters times 8 rows), roughly 0.7 TFLOPS. The GEMV-style kernels spend most of it on x loads and per-lane FMAs, and they cannot become MMA tiles without changing the summation order away from single-stream. End-to-end without sharing is 37.9 at batch 8, the same as llama.cpp, because prefill (18 s for 7366 prompt tokens, 409 tok/s) is two thirds of the run.

### 2026-12-07 09:46 UTC: GEMV rows per half for batch windows (rejected)

Idea: on 8+ row windows, give each half of gemv_multi 4 rows instead of 2 so each x load feeds twice the FMAs, keeping ks at its 2-row value so the sums do not change. Also tried the other way, 1 row per half (twice the threadgroups, fewer registers). The gemv kernel tests pass with both (same bits).

Class bench, GPU ms over 40 layers, control (2 rows) twice against each candidate:

| Rows per half | proj 8 rows | proj 16 rows | out 8 rows | out 16 rows |
| --- | ---: | ---: | ---: | ---: |
| 2 (control) | 10.17 / 10.14 | 19.26 / 19.28 | 6.20 / 6.21 | 10.61 / 10.60 |
| 4 | 15.75 / 15.64 | 28.83 / 28.75 | 7.02 / 6.93 | 12.36 / 12.37 |
| 1 | 13.43 / 13.35 | 25.35 / 25.31 | 10.74 / 10.70 | 20.30 / 20.34 |

`batch_step_bench` with 4 rows (`r4ab`, A B A B A): batch 8 66.0 to 72.9 ms, batch 16 127.0 to 139.1 ms, hashes unchanged. Both rejected. 4 rows with 8-token groups holds 32 accumulators and 4 decoded weight sets per lane, which spills. 1 row halves the x reuse. 2 stays.

### 2026-12-07 09:50 UTC: STATUS of the batch climb

Gates rerun on the committed tree (`fin1`, aa8b91a plus the log): both kernel suites pass (19/19, 15/15). off, mtp1 and auto match on all 4 prompts with f64 agreement 92 / 128 / 128 / 107. Batch 8 and 16 slots match single-stream (8/8, 16/16). CLI with defaults: batch 8 aggregate decode 112.0 tok/s, end-to-end 61.3, prefill 7.6 s; batch 16 116.1, 80.5, 7.9 s.

The 237 tok/s batch 8 target is not met: 120 tok/s on the step bench, 112 in the CLI. End-to-end beats llama.cpp's 37.7 by a wide margin only with identical-prompt sharing (61.3 at batch 8, 80.5 at batch 16). With distinct prompts it is 37.9 and 40.7, level with llama.cpp, because batch prefill takes two thirds of the run.

Levers left, best first:
1. Batch prefill memory. Chunks of 2048 OOM because the weights fill 11.8 of the 14 GiB wired limit. Sizing the attention scratch by the longest admitted prompt instead of the engine's full KV cap, or freeing a finished slot's caches early, could fit 2048 chunks at batch 8 (single-stream gained about 11% on long_context going to 2048).
2. Prefill several slots in one window (short prompts together), so the 36- and 47-token prompts stop running at 200 to 250 tok/s.
3. 16-token groups for 16-row windows in the MoE and lm head, so batch 16 decodes its weights once per step instead of twice. Needs the register budget that broke the 4-row GEMV, so try it on the grouped MoE first.
4. Stage x in threadgroup memory for the 8-token GEMV group: the per-lane x loads, not the dequantization, are what the rows-per-half results point at.

### 2026-12-07 10:07 UTC: qualification on the committed head (5aaca78)

Clean sync of 5aaca78 to `~/loopy` (no stale source files on the box, checksums of `qwen4.rs` and `qwen4_quant.metal` match), fresh `cargo build --release` of loopy-metal, loopy-engine and loopy-cli. Box idle, no lock holder, wired limit 14336.

Kernel suites (`eng_kernel_tests.sh`, `LOOPY_QWEN4_GGUF` set): `qwen4_quant_test` 19/19, `qwen4_ops_test` 15/15 with 1 bench ignored, including `gemm_prefill_tiles_bitwise`, `hc_prefill_matches_decode`, `moe_prefill_matches_decode`, `moe2_prefill_matches_v1` and the token invariance tests.

Full comparison (`qwen4_compare.sh 5`, run 1). Every number matched the branch reports except synthetic `tg128`: 56.1 in round 1, then 49.6 to 50.4 in rounds 2 to 5 (median 50.0), while `tg256` stayed at 54.5 to 55.0. Round 1 follows the job's own untimed tg128 run. Rounds 2 to 5 follow the previous round's prompt suite, which evicts the PLE rows of the synthetic decode tokens. `LOOPY_BENCH_WARM=1` warmed every prefill and prompt case but not the synthetic decode cases, and the v1 comparison shows the same pattern (49.4 against 53.9 for tg256).

### 2026-12-07 10:36 UTC: warm pass for the synthetic decode cases (bench only)

`loopy bench` with `LOOPY_BENCH_WARM=1` now decodes the same greedy tokens once untimed before each timed `tg128` and `tg256`, as it already did for prefill and prompts. llama-bench runs its own warmup too. No engine code changed.

Rerun of the full comparison (run 2, same tree plus this change): `tg128` 55.3 to 55.5 in all 5 rounds, median 55.4, against 50.0 in run 1. Everything else is within noise of run 1: pp128 486.5 / 487.4, pp512 557.3 / 557.8, pp2048 547.8 / 548.3, tg256 54.8 / 55.0, MTP decode mean 63.1 / 63.1, batch-8 decode 111.8 / 111.9, batch-16 110.1 / 110.0. `pp2048` still dips in some rounds (455.5 and 487.9 in run 2, 495.9 and 516.6 in run 1), which looks like the same page eviction hitting the 2048 PLE rows of the timed pass. The median is unaffected. Tokens of every engine, prompt and round are identical between run 1 and run 2, and off, mtp and auto give one token sequence per prompt. Accepted as a measurement fix. Run 2 is `bench/results/mac/comparison_qwen4_mac.{md,json}`; the pre-climb comparison is kept as `comparison_qwen4_mac_v1.{md,json}`.

### 2026-12-07 10:35 UTC: teacher-forced agreement, loopy and llama.cpp, all 4 prompts

`bench/mac/jobs/qwen4_teacher_forced.sh` (new) takes `loopy:off` tokens from the run 1 comparison and `llama:none` from the stored llama.cpp baseline, and reruns the f64 CPU reference with `--teacher-force` (10 threads, 28 minutes, under the GPU lock so it does not evict another job's pages). Output: `bench/results/mac/qwen4_iq2xs_f64_teacher_forced.json`. The reference regenerated exactly the stored 512 tokens.

| Prompt | loopy first divergence | llama.cpp first divergence | loopy teacher-forced | llama.cpp teacher-forced |
| --- | --- | --- | ---: | ---: |
| short_qa | 92 (margin 0.097) | 92 (margin 0.097) | 127/128 | 126/128 |
| code_refactor | none | 103 (margin 0.381) | 128/128 | 127/128 |
| long_context | none | 113 (margin 0.950) | 128/128 | 127/128 |
| story_gen | 107 (margin 0.005) | 11 (margin 0.091) | 126/128 | 114/128 |

loopy 509/512, llama.cpp 494/512. loopy's misses: short_qa step 92 (gap 0.097, the same rank-2 token llama.cpp picks), story_gen step 107 (gap 0.005) and step 120 (gap 0.947, 13 tokens after leaving the reference). llama.cpp's misses on story_gen include 5 with gaps above 0.5 (up to 1.79, rank 3 and 4 tokens). Against the start of the climb, short_qa and code_refactor traded places (128 + 127 before, 127 + 128 now, see MoE v2 above), so the total did not drop.

### 2026-12-07 11:00 UTC: STATUS (final qualification of t3/qwen-mac-mini-speedup)

| Metric | llama.cpp | loopy at climb start (v1 comparison) | loopy final (run 2) | final / llama.cpp | 3x target | ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pp128 tok/s | 268.8 (mean 301.1) | 348.1 | 486.5 | 1.81x | 806 (903 by mean) | below pp512 |
| pp512 tok/s | 315.0 | 455.7 | 557.3 | 1.77x | 945 | about 650 to 700 |
| pp2048 tok/s | 474.3 | 506.2 | 547.8 | 1.15x | 1423 | about 665 |
| tg128 tok/s | 43.6 | 49.4 cold, 54.5 warm | 55.4 | 1.27x | 131 | 88.7 at 200 GB/s |
| decode, no spec, mean of 4 prompts | 43.7 | 52.7 | 53.7 | 1.23x | 131 | 88.7 |
| decode with MTP, mean of 4 prompts | 45.3 (draft-mtp) | 61.1 | 63.1 | 1.39x | 136 | about 130 (shortlist head, 70% acceptance) |
| short_qa TTFT ms | 528 | 305 | 167 | 3.16x | | |
| long_context TTFT ms | 6861 | 6839 | 6276 | 1.09x | | |
| batch-8 aggregate decode tok/s | 79.1 | 99.1 | 111.8 | 1.41x | 237 | |
| batch-8 end-to-end tok/s | 37.7 | 36.8 | 60.8 (37.9 without prompt sharing) | 1.61x | | |
| batch-16 aggregate decode tok/s | 3.6 (swap) | 103.9 | 110.1 | 30x | | |

Gates on the final tree: kernel suites pass; off, mtp and auto give identical tokens on all 4 prompts in all 5 rounds; batch 8 and 16 slots match single-stream in all rounds (40/40, 80/80); f64 first divergence 92 / none / none / 107, teacher-forced 509/512 against llama.cpp's 494/512. MTP decode per prompt 69.1 / 63.9 / 64.6 / 54.6 tok/s (accept 1.87 / 1.75 / 1.88 / 1.48 tokens per step).

None of the 3x targets is met. Why it stops here, with the evidence in THEORY.md and the entries above:
- Plain decode is capped at 88.7 tok/s by 2.255 GB per token at 200 GB/s. tg128 reads at 125 GB/s; the small HC and MoE kernels run at 50 to 100 GB/s and a token is about 450 dependent dispatches of 4 to 5 us. 131 tok/s is above the ceiling.
- MTP could reach about 130 tok/s only with a shortlist draft head, 70% acceptance and near-ceiling kernels. Measured: a 2-token verify window costs 1.35x a decode token (bytes allow 1.12x), and acceptance is 1.48 to 1.88 tokens per step.
- pp512 at 3x needs 5.26 TFLOPS on the GEMMs alone, equal to the measured threadgroup-fed MMA peak; pp2048 at 3x needs 7.9, above the 6.2 register-only peak.
- Batch decode is compute bound in per-lane f32 GEMV kernels at about 0.7 TFLOPS. MMA tiles would break bit parity with single-stream.

README.md has a new section for this box with these numbers, the accuracy table and the fairness notes. `bench/mac/llama_force_simdgroup.patch` is the llama.cpp patch, and `instabox_mac.sh setup` now applies it.

### 2026-12-07 11:40 UTC: kernel track, microbenchmarks and baseline (branch qwen4-d2-kernels)

This track owns the weight-reading decode and verify kernels in `qwen4_quant.metal` (MoE gate/up and down, `gemv_multi`, hc_down/hc_up, LM head) and leaves engine encoding alone. It runs in `~/loopy-k2` on the box through `dec_run.sh`, which gained a `qt:<test>` step for one `qwen4_quant_test`.

Measurement additions:
- `class_bench` now prints the weight bytes one token reads per class, GB/s against those bytes (with and without barriers) and weights times tokens per microsecond. At n=2 the GB/s column divides one token's bytes by the window time, so it reads as the per-token cost of a verify window. The per-token MoE kernels read both tokens' experts, so their real traffic at n=2 is close to double.
- `hcx_norm`, `hcx_dn` and `hcx_up` time the three kernels of the hoisted-norm HC path separately.
- `LOOPY_Q4_EXP=<bits>` sets function constants 3, 1 and 6 on every pipeline of the quant suite (`Q4Q_EXP`, `Q4Q_EXP2`, `Q4Q_EXP3` in the shader). Experimental variants hide behind these bits, so control and candidate run from one binary in alternating steps. `hc_down_and_up_collapse` and the MoE tests check the variants (all bits set) bit for bit against the default kernels.

Baseline on HEAD 0f537e2, quiet box, ms per token for all 40 layers with barriers (median of 4 interleaved controls, GB/s against one token's bytes):

| Class | MB/token | n=1 ms | n=1 GB/s | n=2 ms | n=2 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| hc_down (80 sites) | 117.1 | 2.13 to 2.71 (bimodal) | 43 to 55 | 3.40 | 34.5 |
| hc_up_collapse | 115.3 | 1.71 | 67 | 3.39 | 34.0 |
| hcx_dn | 117.1 | 1.92 | 61 | 2.89 | 40.5 |
| hcx_up | 115.3 | 1.80 | 64 | 3.17 | 36.3 |
| proj (QKV, ba, indexer) | 782.6 | 3.90 | 200.7 | 4.37 | 179 |
| out | 275.3 | 1.83 | 150.6 | 2.39 | 115 |
| router (F32 GEMV + top-k) | 83.9 | 1.08 | 78 | 1.28 | 66 |
| moe_gu | 268.0 | 2.61 | 103 | 4.51 | 59.4 |
| moe_dn | 147.1 | 1.88 | 78 | 3.00 | 49.0 |
| lm | 417.2 | 2.01 | 207 | 2.14 | 195 |

Without barriers hc_down is 1.24 to 1.32 ms (89 to 95 GB/s), moe_gu 2.24 (119), moe_dn 1.43 (103). Only proj and lm are at the bandwidth target (170 GB/s or more). The small kernels lose most of their time to per-dispatch cost: hc_down at n=1 spends 27 to 34 us per dispatch on 1.46 MB.

### 2026-12-07 11:30 UTC: wide threadgroups for hc_down, MoE gate/up and MoE down (rejected)

New kernels `q4q_hc_down_w`, `q4q_moe_gate_up_w` and `q4q_moe_down_combine_w` run 128 * W threads per threadgroup with the same rows per threadgroup. Extra halves take a slice of each half's blocks (or experts) and hand their lane partials through threadgroup memory in block order, so every output keeps its bits (tests passed). The per-lane chain gets W times shorter. Controls in the same job, n=1 / n=2 ms with barriers:

| Kernel | Control | W=2 or (4, 36) | W=4 or (8, 24) | (4, 12) |
| --- | --- | --- | --- | --- |
| hc_down | 2.70 to 2.75 / 3.40 | 3.51 / slower | 4.81 / slower | |
| moe_gu | 2.52 to 2.60 / 4.47 | 2.80 / 4.69 | 2.88 / 4.92 | |
| moe_dn (row pairs, halves) | 1.875 to 1.88 / 2.96 | 1.94 / 3.22 | 1.945 / 3.15 | 1.965 / 3.06 |

All slower. A shorter dependent chain per lane does not help, and the threadgroup traffic and extra barrier cost more than it saves. The kernels are bound by issue and dispatch cost, not by per-lane latency. Removed.

### 2026-12-07 11:30 UTC: unrolled inverse RMS in hc_down (rejected)

Eight independent float4 loads per lane in `q4q_inv_rms` before the FMAs (same order of the sum of squares): hc_down n=1 2.58 ms against 2.12 for the control. Removed.

### 2026-12-07 11:35 UTC: prefetching 1-token core for Q4_K/Q5_K HC and a parallel hc_up epilogue (rejected)

`Q4Q_EXP` bit 0: hc_down issues the next block's raw weight loads before decoding the current one, and hc_up_collapse lets lanes 0 to 3 of each half load the residual and norm weight early and form the 4 stream products in parallel (lane 0 adds them in stream order, same bits). Interleaved with 3 controls, n=1 ms: hc_down 2.33 / 2.20 against 2.56 / 2.33 / 2.49, hc_up 1.84 / 1.54 against 1.74 / 1.46 / 1.45, hcx_dn 2.01 / 1.74 against 1.89 / 1.62 / 1.64, hcx_up 1.83 / 1.50 against 1.83 / 1.65 / 1.73. Mixed and inside the run-to-run spread. Removed.

### 2026-12-07 11:35 UTC: SWAR sign of IQ grid bytes (rejected)

`Q4Q_EXP3` first version: negate the grid bytes in the integer domain ((v xor 0xFF) + 1 per negated byte, the bytes are 1 to 127) and convert as signed chars, in place of 4 float selects per 4 weights. moe_gu n=1 2.64 / 2.82 ms against 2.56 / 2.42 / 2.59, n=2 4.82 / 4.96 against about 4.5. Slower. Removed.

### 2026-12-07 12:00 UTC: Q4_K/Q5_K decode from word loads, threadgroup activations as float4 (accepted)

The Q4_K/Q5_K branch of `q4q_decode` (HC weights and every other K-quant GEMV) read d and dmin as two f16 loads, the 6-bit scales through `get_scale_min_k4` with byte loads and a branch on the sub-block, and the quants as 32-bit words. Q4_K and Q5_K blocks are 144 and 176 bytes, so every block is 16-byte aligned. The new decode loads d and dmin as one word, the 12 scale bytes as three words, and quants and high bits as 64-bit pairs, then picks the scales without a branch. The threadgroup activations of hc_up_collapse are read as one float4 instead of four floats. Same values, same order (tests bit for bit).

Class bench, 3 candidate runs interleaved with 4 controls, ms with barriers:

| Class | n=1 control | n=1 candidate | n=2 control | n=2 candidate |
| --- | --- | --- | --- | --- |
| hc_down | 2.70 / 2.71 / 2.13 / 2.13 | 2.13 / 2.68 / 2.19 | 3.38 / 3.41 / 3.41 / 3.39 | 3.03 / 3.00 / 3.04 |
| hc_up | 1.67 / 1.59 / 1.75 / 1.75 | 1.70 / 1.67 / 1.69 | 3.40 / 3.31 / 3.39 / 3.41 | 2.96 / 3.00 / 2.99 |
| hcx_dn | 1.92 / 1.87 / 1.93 / 1.93 | 1.79 / 1.71 / 1.72 | 2.86 / 2.86 / 2.91 / 2.93 | 2.84 / 2.81 / 2.74 |
| hcx_up | 1.79 / 1.81 / 1.79 / 1.81 | 1.76 / 1.81 / 1.89 | 3.17 / 3.20 / 3.18 / 3.16 | 2.45 / 2.50 / 2.51 |
| proj, out | unchanged | | unchanged | |

hc_down at n=1 flips between about 2.13 and 2.70 ms in both arms. Without barriers hc_down n=1 drops from 1.24 to 1.32 ms to 1.08 to 1.15 (108 GB/s). The 2-token HC kernels gain 11 to 12% (hc_down, hc_up) and 21% (hcx_up).

decode_bench, C / X / C in one job (5 timed runs each, medians, tok/s):

| Prompt | off C1 | off X | off C2 | MTP C1 | MTP X | MTP C2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short_qa | 54.90 | 54.84 | 55.12 | 69.11 | 70.29 | 69.18 |
| code_refactor | 56.32 | 54.01 | 54.14 | 63.75 | 64.77 | 63.89 |
| long_context | 51.31 | 51.28 | 51.46 | 64.69 | 65.58 | 64.90 |
| story_gen | 54.72 | 54.65 | 54.99 | 54.70 | 55.64 | 54.82 |

MTP beats both controls on all 4 prompts, by 1.1 to 1.6%. Plain decode is within 0.6% of the controls (code_refactor's first control has a 54.4 to 56.8 spread). A later job with the change as default repeated it: MTP 70.19 / 64.74 / 65.47 / 55.54 and 70.16 / 64.49 / 65.44 / 55.47, off 54.99 / 54.10 / 51.42 / 54.72. Accepted: the verify window is where HC costs the most, and plain decode does not regress.

### 2026-12-07 12:25 UTC: IQ grids as f16 with the signs xored into the f16 sign bits (rejected)

`Q4Q_EXP3`: a second copy of the three IQ grids with each byte stored as an f16 (64-bit entries), so a grid word becomes 4 floats without byte extraction, and the signs go into the f16 sign bits with one xor per 2 values. Same values (tests bit for bit).

All three types first, 3 runs interleaved with 4 controls: moe_gu n=1 2.60 / 2.60 / 2.59 against 2.61 / 2.60 / 2.61 / 2.61, n=2 4.35 / 4.37 / 4.35 against 4.45 to 4.52. moe_dn got slower: n=1 2.08 to 2.10 against 1.85 to 1.89, n=2 3.20 to 3.21 against 3.00 to 3.02. Without barriers both kernels gained 0 to 7%.

IQ2_XS only (gate/up), 2 runs against 3 controls: moe_gu n=1 2.46 / 2.61 against 2.51 / 2.50 / 2.61, n=2 4.34 / 4.43 against 4.37 / 4.36 / 4.48. decode_bench C / X / C: off 54.99 / 54.46 / 54.81 (short_qa), 54.10 / 53.59 / 53.82, 51.42 / 50.96 / 51.22, 54.72 / 54.28 / 54.48; MTP 70.19 / 70.00 / 70.16, 64.74 / 64.45 / 64.49, 65.47 / 65.41 / 65.44, 55.54 / 55.44 / 55.47. The candidate is below both controls on every prompt and mode. My guess is that the table, twice the size, misses the constant cache more often than the dropped conversions save. Removed.

### 2026-12-07 12:55 UTC: one row per half in the per-token MoE kernels, retested with constant-memory grids (rejected)

The 06:36 test of fewer rows per half ran while every MoE threadgroup still copied its IQ grid into threadgroup memory, so twice the threadgroups also meant twice the grid copies. With the grids in constant memory that cost is gone, so I retested 1 row per half (`Q4Q_EXP` bit 0, twice the threadgroups) for gate/up and down. Same bits (tests pass).

Class bench, 3 runs interleaved with 3 controls (a fourth control at the end ran 20 to 100% slow on everything and is left out): moe_gu n=1 2.59 / 2.66 / 2.40 against 2.53 / 2.61 / 2.58, n=2 4.47 / 4.53 / 4.32 against 4.52 / 4.53 / 4.45. moe_dn n=1 2.04 / 2.04 / 1.86 against 1.88 / 1.93 / 1.86, n=2 3.16 / 3.16 / 3.02 against 3.01 / 3.01 / 2.96.

decode_bench C / X / C, tok/s: off 55.01 / 54.49 / 55.06, 54.09 / 53.70 / 54.12, 51.34 / 51.08 / 51.41, 55.17 / 54.37 / 54.82; MTP 70.15 / 70.04 / 70.11, 64.85 / 64.35 / 64.63, 65.49 / 65.34 / 65.56, 55.54 / 55.28 / 55.52. Below both controls in every cell. The 06:36 conclusion holds: less work per thread costs more than the shorter tail saves. Removed.

### 2026-12-07 13:10 UTC: shared expert once per 2-token window in the per-token gate/up (inside noise, not kept)

The per-token gate/up kernel reads the shared expert once per token. Under `Q4Q_EXP2`, a pipeline built for 2-token windows lets threadgroup (tile, shared, 0) run the shared expert's rows for both tokens with the 2-token group of `q4q_core` (one decode, two activation sets, same per-token arithmetic) and threadgroup (tile, shared, 1) skip its GEMV. No extra dispatch, unlike the grouped path rejected at 07:22. A new check in the MoE tests compares a 2-token call of every experiment variant against the per-token kernels bit for bit, and it passes.

Class bench, moe_gu n=2, 3 runs against 4 controls: with barriers 4.57 / 5.15 / 4.97 ms against 4.53 / 4.59 / 4.57 / 4.52; without barriers 4.02 / 4.01 / 4.02 against 4.17 / 4.18 / 4.18 / 4.17. decode_bench MTP k=1, C / X / C / X / C: short_qa 70.13 / 70.12 / 70.13 / 70.21 / 70.06, code_refactor 64.77 / 64.72 / 64.67 / 64.78 / 64.64, long_context 65.45 / 65.41 / 65.45 / 65.41 / 65.38, story_gen 55.39 / 55.48 / 55.51 / 55.49 / 55.37. Every difference is under 0.15%, inside the noise. The shared expert is 1 of 9 slots, and the threadgroups that now do twice the work probably set the kernel's tail (the barrier timing got worse while the no-barrier timing improved). Not kept. The 2-token bit-for-bit check stays in the tests.

### 2026-12-07 13:15 UTC: gates on the kernel-track head (577e619 plus the 2-token MoE test)

- Kernel suites with `LOOPY_QWEN4_GGUF` set: `qwen4_quant_test` 19/19, `qwen4_ops_test` 15/15 (1 bench ignored), including the token invariance tests and `hc_down_and_up_collapse` for 1 to 16 tokens.
- `qwen4_spec_parity.sh k2_spec "off mtp1 auto"`: one token sequence per prompt across off, mtp1 and auto, and every sequence equals the `loopy:off` tokens of the stored comparison (`comparison_qwen4_mac.json`). First divergence from the f64 reference: short_qa 92, code_refactor none, long_context none, story_gen 107, as before. The teacher-forced run scores exactly these tokens, so it stays at 509/512.
- `qwen4_batch_parity.sh k2_batch k2_spec 8,16`: 8/8 and 16/16 slots match single-stream. Aggregate decode 112.6 tok/s at batch 8 (111.8 in the 11:00 STATUS) and 114.4 at batch 16 (110.1).

### STATUS 2026-12-07 13:15 UTC: kernel track (branch qwen4-d2-kernels)

Stopped by the three-in-a-row rule: f16 IQ grids (slower), one row per half in the MoE kernels (slower), shared expert once per 2-token window (inside noise). One lever landed: Q4_K/Q5_K blocks decoded from word loads.

Decode, before (HEAD 0f537e2, 2 controls) and after (577e619, 4 controls as default), tok/s medians:

| Prompt | off before | off after | MTP k=1 before | MTP k=1 after |
| --- | ---: | ---: | ---: | ---: |
| short_qa | 54.90 / 55.12 | 54.81 to 55.06 | 69.11 / 69.18 | 70.11 to 70.19 |
| code_refactor | 54.14 (56.32 noisy) | 53.82 to 54.12 | 63.75 / 63.89 | 64.49 to 64.85 |
| long_context | 51.31 / 51.46 | 51.22 to 51.42 | 64.69 / 64.90 | 65.44 to 65.56 |
| story_gen | 54.72 / 54.99 | 54.48 to 55.17 | 54.70 / 54.82 | 55.47 to 55.54 |

MTP mean of 4 prompts 63.1 to 64.0 tok/s (+1.3%); plain decode unchanged.

Kernel classes, ms per token over 40 layers with barriers, before / after (GB/s against one token's bytes):

| Class | n=1 | n=2 window |
| --- | --- | --- |
| hc_down | 2.13 to 2.71 / 2.13 to 2.68 | 3.40 (34) / 3.03 (39) |
| hc_up_collapse | 1.71 (67) / 1.69 (68) | 3.39 (34) / 2.99 (39) |
| hcx_dn | 1.92 (61) / 1.74 (67) | 2.89 (41) / 2.80 (42) |
| hcx_up | 1.80 (64) / 1.81 (64) | 3.17 (36) / 2.49 (46) |
| proj | 3.90 (201) / 3.89 (201) | 4.37 (179) / 4.37 (179) |
| out | 1.83 (151) / 1.82 (151) | 2.39 (115) / 2.40 (115) |
| router | 1.08 (78) / same | 1.28 (66) / same |
| moe_gu | 2.61 (103) / 2.51 to 2.61 (103 to 107) | 4.51 (59) / 4.45 to 4.52 (59 to 60) |
| moe_dn | 1.88 (78) / 1.85 to 1.88 (78 to 79) | 3.01 (49) / 3.00 (49) |
| lm | 2.01 (207) / same | 2.14 (195) / same |

The 170 GB/s target holds only for proj and lm, as before. HC, MoE, router and out stay at 40 to 150 GB/s.

The 131 tok/s goal is out of reach. The best MTP run is short_qa at 70.1 tok/s: 1.87 tokens per step at 26.7 ms per step. 131 tok/s at that acceptance needs 14.3 ms per step. A 2-token window reads about 2.6 GB of weights (2.255 GB plus the second token's routed experts), which is 13 ms at 200 GB/s before the draft, so the goal needs every kernel at full bandwidth and no dispatch cost at all.

Why the remaining kernels stop where they are, from this track's experiments and the 06:00 to 07:30 entries:
- Per-dispatch cost, not bytes. HC moves 1.46 MB per dispatch and takes 21 to 34 us with the barrier against 13 to 15 us without. A barrier waits for the slowest threadgroup, so the critical path of one threadgroup and the dispatch tail set the time. Everything that changes threadgroup shape loses: more threadgroups (1 or 2 rows per half, here and at 06:36), fewer (4 rows per half), wider threadgroups with shorter per-lane chains, two blocks per loop step.
- hc_down has 260 rows over K = 8192, so a dispatch is only 65 threadgroups, and each re-reads the full 32 KB activation (64 KB with the norm weights in the fused form). Activation traffic is about 5 times the weight bytes. Fewer re-reads needs more rows per threadgroup (fewer threadgroups, slower) or a split-K pass with its own dispatch, which is engine work.
- IQ dequant is near its instruction floor for this layout. Byte-vector conversion (06:24), SWAR signs and f16 grids all lost. Constant-memory grids (07:04) were the last win there.
- 2-token windows: the per-token MoE kernels read both tokens' experts (about twice the bytes), and deduplication through the grouped path costs more dispatches than it saves (07:22). Doing only the shared expert once is inside noise.

Levers left, none of them inside this track's rules:
1. Engine encoding: fewer dispatches and barriers per layer (fold hc_norm into the previous kernel, skip barriers between independent kernels such as router and shared gate). The empty-dispatch cost is 2.5 us and a token has about 450 dispatches.
2. A split-K hc_down that keeps the lane and half summation order (partials per half written out, summed in order by the consumer). It needs an extra pass or a fused consumer, so it touches engine dispatch.
3. A cheaper MTP draft or higher acceptance moves tok/s more than any kernel here: at 1.87 tokens per step, +0.1 accepted tokens is worth +5%.

### 2026-12-07 11:15 UTC: SCHED track (branch qwen4-d2-sched), start

This track owns the engine's encoding and the speculative loop in `qwen4.rs` and the small non-weight kernels. Another track works on the big weight kernels in parallel, so every number below is a control-candidate-control A/B inside one binary, with an env knob for the change. `decode_bench` gained a `LOOPY_VERBOSE` line per generation with the wall and GPU ms per MTP step.

Starting point, MTP k=1 (`decode_bench`, mtp1 only, 5 timed runs, medians): 69.4 / 64.2 / 65.0 / 54.8 tok/s on short_qa / code_refactor / long_context / story_gen. A step costs 26.9 ms wall and 26.6 ms GPU on short_qa (draft, then the 2-token verify window). The 2-token window alone is 24.4 to 25.3 ms GPU, the draft 1.41 ms wall.

### 2026-12-07 11:15 UTC: verify window queued behind the draft (accepted)

The MTP step used to be strictly serial: commit the draft, wait, read the draft token, gather its PLE rows, encode the whole verify window (about 460 dispatches), commit, wait. Now (`LOOPY_QWEN4_SPEC_PIPE`, default on) the draft and the window's layer 0 go into two command buffers committed back to back. The window embeds `[cur, draft]` straight from the draft buffer in GPU memory, so it does not need the CPU. Layers 1 to 39 and the head are encoded while those two run, and committed as soon as the CPU has gathered the PLE rows of the drafted token (layer 1 is the only PLE layer). The drafts and the verify arithmetic do not change.

| Prompt | C / X / C tok/s | wall ms per step, C / X | GPU ms per step, C / X |
| --- | --- | --- | --- |
| short_qa | 69.43 / 71.18 / 69.26 | 26.9 / 26.2 | 26.6 / 26.2 |
| code_refactor | 64.20 / 65.77 / 64.25 | 27.2 / 26.5 | 27.2 / 26.7 |
| long_context | 64.98 / 66.55 / 64.74 | 28.9 / 28.2 | 28.9 / 28.4 |
| story_gen | 54.79 / 56.28 / 54.88 | 27.0 / 26.3 | 27.0 / 26.5 |

+2.4% to +2.7% on every prompt, the same tokens in all three runs. The CPU gap was smaller than I expected (wall was only 0.3 ms above GPU in the control); most of the gain shows up as lower GPU time per step, which fits the GPU starting the next command buffer without going idle between them.

### 2026-12-07 11:30 UTC: MTP refresh and the next draft as one MTP window (accepted)

After a verify accepts drafts, the MTP KV of the accepted positions has to be rewritten with the trunk's hidden states. That was a separate 1-row MTP pass (about 15 dependent dispatches) at the start of the next draft's command buffer, before the 1-row draft pass. Now (`LOOPY_QWEN4_MTP_MERGE`, default on) the refresh rows and the first draft row run as one MTP window of `accepted + 1` rows at consecutive positions, and the draft head runs on the last row only. Row t of a window has the bits of a 1-row pass (the decode kernel contract), so the drafts and the output do not change.

| Prompt | off C / X / C | MTP k=1 C / X / C |
| --- | --- | --- |
| short_qa | 54.79 / 55.02 / 54.84 | 71.21 / 72.08 / 71.13 |
| code_refactor | 54.07 / 54.18 / 54.04 | 65.75 / 66.33 / 65.49 |
| long_context | 53.36 / 51.39 / 51.36 | 66.65 / 67.52 / 66.52 |
| story_gen | 55.10 / 54.92 / 54.73 | 56.66 / 56.69 / 56.27 |

MTP gains 0.9% to 1.4% on the three prompts that accept 75% to 88% of drafts. story_gen accepts 48%, so it refreshes half as often, and gains next to nothing (still above both controls). Off mode does not run this code (long_context off in the first control has two slow runs, 51.0 and 51.5, out of five). Same tokens in all runs, off and mtp1 agree.

### 2026-12-07 11:35 UTC: what barriers cost, and the draft shortlist size

Upper bound for barrier work: `LOOPY_QWEN4_NOBARRIER=1` (timing only, the tokens are garbage) drops every barrier the engine puts between dependent steps, so all ~457 dispatches of a window may overlap. `decode_bench` window times, GPU ms:

| Window | with barriers | no barriers |
| --- | ---: | ---: |
| 1 token | 18.2 to 18.5 | 13.8 to 13.9 |
| 2 tokens | 24.6 to 24.9 | 18.5 to 18.8 |

So the dependent chain leaves about a quarter of the GPU idle. Almost all of those barriers are true dependencies (hc_down then hc_up then the projection, GDN or attention, the output projection, router GEMV then top-k then MoE gate/up then down), so the bound is not reachable by dropping barriers. It is the budget for anything that overlaps work across the chain.

Draft shortlist (`LOOPY_QWEN4_DRAFT_VOCAB`, the leading rows of the output head the MTP draft head scans; verify always scans all 248k), MTP k=1 after the two changes above, tok/s with accepted tokens per step in brackets:

| Rows | draft ms | short_qa | code_refactor | long_context | story_gen |
| ---: | ---: | --- | --- | --- | --- |
| 16384 | 1.18 | 71.67 (1.84) | 61.74 (1.62) | 65.84 (1.83) | 58.44 (1.52) |
| 32768 | 1.29 | 72.38 (1.87) | 64.06 (1.68) | 66.65 (1.85) | 58.24 (1.52) |
| 49152 (default) | 1.39 | 72.08 (1.87) | 66.33 (1.75) | 67.52 (1.88) | 56.69 (1.48) |
| all 248320 | 2.75 | 69.35 (1.90) | 66.78 (1.85) | 64.16 (1.88) | 54.36 (1.50) |

Every prompt wants a different size. code_refactor loses 0.1 accepted tokens per step to the 49152 cut (its identifiers have high ids), story_gen accepts more with a smaller list. That points at a shortlist that follows the text rather than a fixed prefix (next entry).

### 2026-12-07 11:35 UTC: cache warm-up dispatches beside compute-only steps (rejected)

The window reads weights at about 125 GB/s of the 200 the box can do, and the no-barrier bound says the chain leaves the GPU idle a quarter of the time. `LOOPY_QWEN4_PREFETCH` puts a `q4o_prefetch` dispatch (one 4-byte read per 128-byte line) in the same barrier segment as a compute-only step, aimed at the next weight kernel: `gdn` warms `ssm_out` during the GDN recurrence, `attn` warms `attn_output` during attention, `moe_dn` warms the 8 routed down experts (ids read on the GPU) and the shared down during gate/up. Screen on short_qa, 3 timed runs each:

| Prefetch | off tok/s | MTP tok/s | 2-token window GPU ms |
| --- | ---: | ---: | ---: |
| none | 55.22 | 74.21 | 25.33 / 24.10 |
| gdn | 57.76 | 71.30 | 24.85 / 25.18 |
| attn | 54.66 | 71.73 | 24.44 / 24.90 |
| moe_dn | 54.46 | 71.48 | 24.80 / 25.07 |
| all three | 54.34 | 70.64 | 25.01 / 25.25 |
| none | 54.87 | 71.99 | 24.59 / 24.86 |

No site helps and all three together are the slowest. The gdn off number (57.76) comes from a 3-run set spread from 52.2 to 58.0 and its MTP run is below both controls. The warm-up reads either land in a cache too small to hold them until use, or compete with the weight kernels for bandwidth. The kernel and knob stay out of the default path. Note also the spread between the two controls (74.2 against 72.0 MTP), larger than in earlier jobs; another job's builds share the VM's CPUs, so every verdict here rests on adjacent controls.

### 2026-12-07 12:10 UTC: draft head scans the shortlist plus the context's own tokens (accepted)

`DraftCtx` keeps a copy of the output-head rows of every prompt and output token whose id lies past the shortlist (byte copies of `output.weight` rows, up to 4096, reset per sequence). The MTP draft head runs `lm_head_argmax` stage 1 over the shortlist and over the copied rows into one partials buffer, then `q4o_argmax_merge` maps the copied rows' partials back to their vocabulary ids and picks the max (ties to the lower id, like the full head). Verify still scans all 248320 rows, so the tokens cannot change. With the context rows in, the shortlist can shrink: the default goes from 49152 to 32768 rows. The kernel suite checks the merge against the GPU logits argmax over the union.

First screen (job e5_ctx, MTP k=1 tok/s, two controls at 49152 without context rows):

| Setting | short_qa | code_refactor | long_context | story_gen |
| --- | ---: | ---: | ---: | ---: |
| control | 71.76 | 66.23 | 67.10 | 56.36 |
| ctx + 49152 | 72.75 | 66.16 | 66.98 | 57.07 |
| ctx + 16384 | 71.34 | 65.94 | 67.58 | 59.04 |
| ctx + 32768 | 73.17 | 65.51 | 67.27 | 58.74 |
| control | 71.74 | 66.13 | 67.09 | 56.42 |

Repeat of the winner (job e57, C/X/C/X/C plus one more X from the next A/B):

| Run | short_qa | code_refactor | long_context | story_gen |
| --- | ---: | ---: | ---: | ---: |
| control | 71.75 | 66.17 | 67.06 | 56.41 |
| ctx + 32768 | 73.28 | 67.70 | 67.33 | 58.91 |
| control | 71.81 | 66.20 | 67.14 | 56.39 |
| ctx + 32768 | 73.20 | 65.56 | 67.34 | 58.77 |
| control | 71.89 | 66.24 | 67.22 | 56.51 |
| ctx + 32768 | 73.25 | 65.48 | 67.30 | 58.74 |

short_qa +2.0%, story_gen +4.2%, long_context +0.2%, all above every control. code_refactor is bimodal: one set at 67.70, three at 65.5, so about 1% under the controls. Its accepted tokens per step go from 1.75 to 1.73, because its output has only 9 tokens past id 49152 and the smaller prefix costs a few drafts. Mean over the four prompts +1.3%. The draft costs 1.25 to 1.30 ms against 1.37 to 1.41 before. Accepted: the one loss is inside 3% and the mean gain repeats in four sets.

### 2026-12-07 12:10 UTC: MTP refresh of the accepted row beside the verify head (rejected)

Idea: in a k=1 step the MTP refresh of verify row 0 (h of `cur`, token d1) does not depend on the verify head, so it could run beside it in its own encoder of the verify command buffer (second scratch, `LOOPY_QWEN4_MTP_SPEC_REFRESH`). On accept the next draft then skips the refresh row. First a direct test of encoder overlap (`class_bench` classes `ovl_serial` and `ovl`): the HC chain of all layers followed by the router chain on other buffers, in one encoder or in two encoders of one command buffer.

| n | one encoder | two encoders |
| ---: | ---: | ---: |
| 1 | 4.557 ms | 4.536 ms |
| 2 | 7.848 ms | 7.794 ms |

Two concurrent encoders in one command buffer run one after the other on this GPU (0.5% apart). The A/B (job e57, on top of the context rows) agrees:

| Run | short_qa | code_refactor | long_context | story_gen |
| --- | ---: | ---: | ---: | ---: |
| spec refresh | 72.14 | 64.41 | 66.31 | 57.67 |
| control | 73.25 | 65.48 | 67.30 | 58.74 |
| spec refresh | 72.14 | 64.46 | 66.30 | 57.72 |

1.5% slower on every prompt: the extra encoder costs its own start and the refresh row runs serially anyway, while the merged refresh row in the next draft window was nearly free. Code removed; `CommandBatch::split_encoder` and the `ovl` classes stay as the measurement.

### 2026-12-07 12:40 UTC: shared expert gate/up beside the router GEMV (rejected)

In the per-token MoE path the shared expert's gate/up reads only `cur`, so it can go in the router GEMV's barrier segment instead of waiting for the top-k. `LOOPY_QWEN4_MOE_SH_EARLY` split `q4q_moe_gate_up` by slot (a `slot_base` argument): the shared slot runs beside the router, the 8 routed slots after the top-k. The kernel suite checked that the split dispatch writes the same bits as the full one for 1 to 3 tokens. Job e8, C/X/C/X/C, decode_bench off and MTP k=1:

| Run | off short_qa | off code_refactor | off long_context | off story_gen | MTP short_qa | MTP code_refactor | MTP long_context | MTP story_gen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 55.44 | 54.36 | 51.43 | 54.71 | 75.24 | 65.35 | 67.45 | 58.88 |
| shared early | 54.95 | 53.81 | 51.26 | 54.38 | 73.28 | 65.43 | 67.59 | 58.92 |
| control | 55.13 | 54.19 | 51.45 | 54.77 | 73.17 | 65.41 | 67.44 | 58.85 |
| shared early | 55.04 | 53.83 | 51.16 | 54.49 | 73.21 | 65.41 | 67.45 | 58.87 |
| control | 55.06 | 54.13 | 51.55 | 54.81 | 73.18 | 65.47 | 67.39 | 58.92 |

MTP is flat, off mode is 0.3% to 0.7% slower. The first control's short_qa MTP median (75.24) comes from a set with a 66.4 outlier and does not repeat. The shared slot is one of nine and the split adds a dispatch, so there is nothing left to hide. Code removed.

### 2026-12-07 12:47 UTC: draft length revisited after the MTP changes (k=1 stays)

Job e9, decode_bench MTP with k = 1, 2, 3 (draft head with context rows and 32768-row shortlist):

| k | short_qa | code_refactor | long_context | story_gen | GPU ms per step |
| ---: | --- | --- | --- | --- | --- |
| 1 | 73.24 (1.90) | 65.43 (1.73) | 67.39 (1.88) | 58.87 (1.54) | 25.8 to 28.0 |
| 2 | 56.49 (2.08) | 58.22 (2.17) | 54.85 (2.17) | 47.88 (1.77) | 36.6 to 39.8 |
| 3 | 50.95 (2.12) | 52.64 (2.21) | 50.77 (2.27) | 42.67 (1.77) | 41.4 to 44.6 |

The MTP head's second draft is accepted only 20% to 35% of the time (it was trained for one step ahead), and a 3-token window costs 34.8 ms against 24.7 for 2 tokens. The extra 10 ms buys 0.2 to 0.3 tokens. k=1 stays, and `auto` keeps using it.

### 2026-12-07 13:05 UTC: STATUS of the SCHED track (branch qwen4-d2-sched)

Stopped after three levers in a row that did not win: the spec refresh beside the head (-1.5%), the shared expert beside the router (noise), and longer drafts (k=2 and k=3 lose 10% to 25%). The 3x goal is not met.

MTP k=1 decode, decode_bench medians of 5 runs, tok/s (accepted tokens per step):

| Prompt | track start (0f537e2) | now | change | vs llama.cpp 43.7 |
| --- | ---: | ---: | ---: | ---: |
| short_qa | 69.3 (1.87) | 73.2 (1.90) | +5.6% | 1.68x |
| code_refactor | 64.2 (1.75) | 65.4 (1.73) | +1.9% | 1.50x |
| long_context | 64.9 (1.88) | 67.4 (1.88) | +3.9% | 1.54x |
| story_gen | 54.8 (1.48) | 58.9 (1.54) | +7.5% | 1.35x |

Off mode is unchanged (55.1 / 54.2 / 51.5 / 54.8). Accepted, one commit each: the verify window queued behind the draft and encoded during GPU time (a111d62), the MTP refresh rows and the next draft row as one MTP window (acc6423), and a draft head that scans a 32768-row shortlist plus the context's own tokens (4ecd650). Rejected: cache warm-up dispatches, the refresh in its own encoder beside the verify head, the shared expert beside the router, k > 1.

Gates on the final tree: kernel suites pass (19 quant, 15 ops, including the new argmax merge test). `qwen4_spec_parity.sh s2gate "off mtp1 auto"`: all three modes give the same 128 tokens on all 4 prompts, f64 first divergence 92 / none / none / 107 as before. `qwen4_batch_parity.sh`: 8 of 8 and 16 of 16 slots match single-stream. The off tokens are the same as in the qualified run, so the teacher-forced result (509/512) carries over unchanged. No weights changed, f32 activations and accumulation throughout. The CLI decode numbers in the parity run (single runs, first one after the other track's job) are lower than the bench medians and are not a speed result.

Where it stops, in numbers:

- A step is a 2-token verify window (24.7 ms GPU) plus the draft (1.25 ms). With every barrier removed the window still takes 18.5 ms, so dropping dependency cost alone caps MTP k=1 near 1.9 / 19.8 ms = 96 tok/s on the best prompt.
- At the bytes, the 2-token window reads about 1.12 x 2.26 GB = 2.5 GB, 12.7 ms at 200 GB/s. With a 1 ms draft and 1.90 tokens per step that is 139 tok/s on short_qa, 112 on story_gen (1.54), 128 at the mean acceptance. So 131 tok/s needs the weight kernels at the bandwidth ceiling and zero barrier cost at the same time; it is out of reach for k=1 MTP on this box, and k=2 does not help because the second draft is accepted 20% to 35% of the time.
- Two encoders in one command buffer do not overlap on this paravirtual GPU, so the only way to fill the idle quarter of the window is inside a kernel (fusing dependent steps), which is weight-kernel work.
- The draft is now 5% of a step. A cheaper draft head can give at most that.

### 2026-12-07 14:15 UTC: STATUS after the second decode round

Merged tree `148ce1e` against the pre-round head `0f537e2` (`bench/mac/jobs/dir_ab.sh`, control and candidate alternating in one lock, medians): MTP k=1 decode 74.3 / 66.4 / 68.5 / 59.7 tok/s against 69.2 / 63.8 / 64.8 / 54.8 (short_qa / code_refactor / long_context / story_gen); 2-token window 24.4 against 24.9 ms GPU; draft 1.30 against 1.41 ms; batch-8 step 123.5 against 119.7 tok/s, batch-16 117.5 against 114.4; tg128 55.5 and pp128/512/2048 486/557/541 unchanged within noise. Spec parity (off, mtp1, auto identical on all 4 prompts, f64 first divergence 92 / none / none / 107 unchanged) and batch parity (8/8, 16/16, step hashes identical between control and candidate) pass on the merged tree.

Final 5-round comparison, `bench/results/mac/comparison_qwen4_mac.{md,json}` (the previous run is `comparison_qwen4_mac_v2.*`):

| Metric | llama.cpp | loopy | vs llama.cpp | 3x target |
| --- | ---: | ---: | ---: | ---: |
| pp128 | 268.8 | 486.3 | 1.81x | 806 |
| pp512 | 315.0 | 557.6 | 1.77x | 945 |
| pp2048 | 474.3 | 549.2 | 1.16x | 1423 |
| tg128 | 43.6 | 55.3 | 1.27x | 131 |
| MTP decode, mean of 4 prompts (llama.cpp draft-mtp) | 45.3 | 67.3 | 1.48x | 136 |
| short_qa TTFT ms | 528 | 168 | 3.14x | |
| batch-8 aggregate decode | 79.1 | 114.3 | 1.44x | 237 |
| batch-16 aggregate decode | 3.6 | 112.8 | 31x | |

Teacher-forced agreement was not rerun: the kernel track's change is bitwise identical and the scheduling track changes only the draft, so verify logits and greedy tokens are unchanged (the stored 509/512 for loopy stands).

Where it stops: plain decode at 125 GB/s of the 200 GB/s ceiling, because the weight kernels are bound by instruction issue and per-dispatch latency (a barrier-free 2-token window still takes 18.5 ms, capping MTP near 96 tok/s); prefill at about 80 to 85% of the measured MMA ceiling; batch decode at about 0.7 TFLOPS in per-lane f32 GEMV, kept so slots match single-stream. 3x is reachable on none of the throughput metrics on this GPU without giving up the exactness rules. The levers left are a split-K hc_down with a decode-matching sum order (prefill and verify), better draft acceptance, and engine-level dispatch fusion.

### 2026-12-07 17:05 UTC: HC track, class bench baseline (branch qwen4-d3-hc)

This track owns the hyper-connection kernels (hc_down, hc_up_collapse, the hcx three-kernel path) and how `enc_hc_pre` encodes them. It runs in `~/loopy-hc` on the box. New tooling: `bench/mac/jobs/env_ab.sh` (control and candidate are two environment settings of one build, alternated C X C X C like `dir_ab.sh`), `LOOPY_CB_REPS` for `class_bench`, and class bench classes `hcs`, `hcs_dn`, `hcs_up`, `hcs_nbm` and `hcsf` for the forms below.

Class bench on the branch start (a8481f0), ms per token over 40 layers (80 HC sites), with barriers / without:

| Class | n=1 | n=2 |
| --- | --- | --- |
| hc (fused pair, the n=1 default) | 3.00 to 4.23 / 2.0 to 2.4 | 5.4 to 5.9 / 3.8 to 3.9 |
| hcx (norm, down, up; the n=2..16 default) | 3.26 to 3.85 / 1.80 to 1.86 | 4.83 to 5.67 / 2.29 to 2.37 |
| hcx_norm alone | 0.56 to 0.61 | 0.56 |
| hcx_dn alone | 1.71 | 2.26 |
| hcx_up alone | 1.80 | 2.52 |
| empty dispatch | 3.1 us each | |

The same class swings by up to 40% between runs in one job (hc n=1: 3.0, 3.1, 3.7, 4.2 ms), so class numbers only rank forms that run next to each other, and every verdict below rests on decode_bench A/B runs. HC moves 232 MB per token, 1.16 ms at 200 GB/s, so at n=1 it runs at 55 to 77 GB/s. Without barriers it reaches 107 to 129 GB/s: about half of every HC dispatch is the wait for its slowest threadgroup and the restart of the next dispatch.

### 2026-12-07 18:40 UTC: HC split by stream, two dispatches (hcs): no win alone

`hc_li[r] = scale * sum_s inv_s * P_s[r]` with `P_s[r] = W_down[r][s] . (res_s * nw_s)`: the inverse RMS moves out of the dot product, so every hcs_down threadgroup owns one stream and reads a quarter of the activations of the old kernels. Threadgroup 0 of hcs_down computes inv (the bits of `hc_down_inv`), and hcs_up sums the four partials in stream order, applies SiLU and runs the up GEMV and collapse. The sum order is new, so the bits differ from the old path; the engine runs it for every `Seq` window (decode, verify, batch) so token t of a window still equals a 1-token call, and batch slots still match single-stream. `LOOPY_QWEN4_HC_S` is the number of halves per row (ks, it sets the sum order), `LOOPY_QWEN4_HC_S_R`, `_R2`, `_RBIG` the rows per half for 1, 2 to 7 and 8 or more rows (grid only).

Class bench (ms per token, barriers): hcs n=1 3.2 to 3.7, about the same as hc and hcx; n=2 4.5 to 6.4, no better than hcx (4.8 to 5.7). ks=8 lost everywhere; ks=1 with 4 rows per half gave the best hcs_dn at n=1 (1.76 ms). Without a barrier between the two kernels (class `hcs_nbm`, a timing bound) n=1 drops to 2.4 to 2.8 ms and n=2 to 3.4 to 3.8 ms. Cutting activation reads 4x bought nothing; the cost is the drain and restart between dependent dispatches.

### 2026-12-07 19:00 UTC: HC as one dispatch (hcsf): accepted for decode, batch 16 fails

`q4q_hcs_fused` runs both halves in one dispatch. Threadgroups 0 to n_dn-1 are the hcs_down grid; each stores its partials as relaxed device atomics and then bumps a counter. The hcs_up threadgroups (launched after them) spin on the counter until it reaches n_dn and read the partials as atomics. The last one to pass resets the slot; a wait is capped at 2^22 polls and records an overrun in the slot. `LOOPY_QWEN4_HC_FUSE`. Same arithmetic as the two-dispatch form, so the same bits; `hc_split_by_stream` checks fused against two-dispatch bitwise for Q5_K, Q6_K and Q4_K, n = 1, 2, 3, 4, 8, 16, three calls on one slot, and that every slot is zero afterwards.

Class bench n=1 2.9 to 3.8 ms, n=2 4.4 to 5.2 ms.

`env_ab.sh hc_ab1` (db only, control `HC_S=0`, candidate `HC_S=1 HC_FUSE=1`): MTP k=1 mean 67.20 to 68.58 tok/s (+2.1%), every MTP and off cell up, accept lengths unchanged, 1-token window 18.56 to 17.92 ms, 2-token window 24.28 to 23.80 ms.

Gates on that build: `hc_split_by_stream` passes; `qwen4_spec_parity.sh hc_spec1` gives identical tokens for off, mtp1 and auto, f64 agreement short_qa 92, code_refactor 128/128, long_context 128/128, story_gen 107 (unchanged); `qwen4_batch_parity.sh hc_batch1` 8/8 and 16/16 slots match single-stream.

`env_ab.sh hc_ab2` (db, tg, pp, bs, same envs), medians:

| Metric | Control | Fused split HC |
| --- | ---: | ---: |
| MTP mean (4 prompts) | 67.21 | 68.40 (+1.8%) |
| MTP per run | 67.23, 67.20, 67.29 | 68.20, 68.60 |
| tg128 | 55.6 | 56.8 (+2.2%) |
| pp128 / pp512 / pp2048 | 487.8 / 557.7 / 539.6 | 486.9 / 558.3 / 536.3 |
| bs b=8 / b=16 tok/s | 122.2 / 119.0 | 121.3 / 114.3 (-3.9%) |
| window n=1 / 2 / 3 GPU ms | 18.21 / 24.23 / 33.77 | 18.05 / 24.02 / 32.94 |

Each candidate run beats both neighbouring controls on the MTP mean, but batch 16 loses 3.9%, past the 3% limit, so the change cannot go in as is. Class bench at n=16: hcsf 22.7 ms, two-dispatch hcs 23.3 ms, old hcx 19.0 ms. Batch must use the same split HC as single-stream (the old path has other bits), so the fix has to come from the split kernels at 8 and 16 rows.

Rejected on the way (class bench, hcsf, within noise of the default in back-to-back runs): touching the hcs_up weight rows before the wait (`LOOPY_Q4_EXP=1`); plain loads of the partials and inv in hcs_up (`LOOPY_Q4_EXP=2`, also weaker on ordering); a backoff loop between polls (`LOOPY_Q4_EXP=4`). Rows per half: `R2=1` and `R2=4` lose at n=2 (5.6 and 5.5 ms against 4.3 to 4.7), `RBIG=1` and `RBIG=4` lose at n=16 (32.2 and 25.9 against 22.7).

### 2026-12-07 23:10 UTC: hcs_up columns per half, and rows per half at n=1

hcs_up gives each half JH output columns (4 * JH rows of W_up), so a threadgroup computes the lo prologue once for 8 * JH columns. Grid only, same bits (`hc_split_by_stream` checks JH 2 and 4 against JH 1 bitwise). `LOOPY_QWEN4_HC_S_UPJ` sets JH for 1 row, `LOOPY_QWEN4_HC_S_UPJ2` from 2 rows (4 falls back to 2 above 4 rows, the register budget). Class bench, hcsf: JH=2 takes n=2 from 4.8 to 3.8 to 3.9 ms and n=4 from 7.5 to 6.4, but costs n=1 about 0.2 to 0.5 ms, hence the separate knob; JH=4 looked as good at n=2 and better at n=4 (5.7 to 5.9).

`env_ab.sh hc_ab3` (db, bs; control the fused default, three candidates, each run between two controls), MTP k=1 means:

| Side | MTP mean | per run | 2-token window GPU ms | bs b=8 / b=16 |
| --- | ---: | --- | ---: | --- |
| control | 68.18 | 66.74 (first run, cold), then 68.14 to 68.22 | 24.25 | 122.5 / 114.0 |
| X: UPJ2=2 | 69.21 (+1.5%) | 69.17, 69.25 | 23.95 | 120.4 / 114.5 |
| Y: UPJ2=4 | 67.11 (-1.6%) | 67.12, 67.11 | 24.78 | 121.2 / 114.6 |
| Z: R=2 at n=1 | 68.17 (0.0%) | 68.21, 68.13 | 24.20 | 122.2 / 114.1 |

UPJ2=2 wins: both runs beat their neighbouring controls on every MTP prompt. UPJ2=4 loses in the model although it won in the class bench, a reminder that the class bench only ranks shapes. R=2 at n=1 is flat on the MTP mean and rejected under the rule, although plain decode (off) rose 2.2% (54.69 to 55.94, 52.10 to 53.25, 55.55 to 56.83) and the 1-token window fell 18.25 to 17.81 ms; worth a tg128-based retest if plain decode ever becomes the target.

### 2026-12-07 23:45 UTC: lo once per call (finalizer threadgroup): rejected

With `LOOPY_QWEN4_HC_S_FIN`, the last hcs_down threadgroup of the one-dispatch form to bump the counter computes hc_li and lo = SiLU(hc_li) for all tokens into scratch and bumps the counter again; the hcs_up threadgroups wait for n_dn + 1 and copy lo instead of each recomputing it from the four stream partials. Same bits (tested). Class bench, back to back: n=16 23.06 against 23.05 ms, n=1, 2 and 4 slightly worse (3.42 against 3.39, 4.99 against 4.76). The per-threadgroup lo prologue is not what makes the one-dispatch form slow at 16 rows. The decode A/B (`hc_ab4`) was stopped after one run to free the box.

Class breakdown at 8 and 16 rows (hcs_up with JH=2, ms per token, barriers / none):

| Class | n=2 | n=8 | n=16 |
| --- | --- | --- | --- |
| hcs_dn | 2.6 / 1.7 | 5.2 / 4.1 | 9.5 / 7.8 |
| hcs_up | 2.4 to 2.7 / 1.4 | 6.3 / 4.7 | 11.1 / 9.5 |
| hcsf (one dispatch) | 3.9 / 3.1 | 12.0 / 10.6 | 22.0 / 20.4 |
| hcx_norm + hcx_dn + hcx_up | 5.3 / 2.3 | 11.6 / 7.3 | 19.0 / 14.1 |
| hcx_dn | 2.3 / 1.3 | 5.9 / 3.1 | 9.2 / 6.0 |
| hcx_up | 2.5 / 1.3 | 5.8 / 3.9 | 9.7 / 7.3 |

From 8 rows on, the one dispatch is slower than its two halves run back to back (22.0 against 9.5 + 11.1 at n=16): the hcs_up threadgroups spinning on the counter take issue slots from the hcs_down threadgroups that share their cores, and at 16 rows the down half is long. The down half already matches hcx_dn; the up half is 1.3 ms behind hcx_up, which reads a ready lo from device memory with no prologue or barriers.

### 2026-12-08 00:55 UTC: wide windows as two dispatches without a wait (hcs_down_fin + hcs_up_lo): accepted

For 8 or more rows the one dispatch loses to its own halves, so those windows now run two dispatches. `q4q_hcs_down_fin` is the hcs_down grid with atomic stores; the last threadgroup to bump a counter (nobody waits on it) computes hc_li and lo = SiLU(hc_li) once for all tokens and resets the counter. `q4q_hcs_upd` then reads lo straight from device memory like hcx_up, with no per-threadgroup prologue and no barriers. Same expressions, so the same bits; `hc_split_by_stream` checks it against the reference for every type, token count, rows per half and column count, and that the counter is back to zero. `LOOPY_QWEN4_HC_S_TWO` is the smallest window that takes it.

Class bench (UPJ2=2, two runs agreed within 1%):

| Class | n=1 | n=2 | n=4 | n=8 | n=16 |
| --- | --- | --- | --- | --- | --- |
| hcsf | 3.3 to 3.8 | 3.9 | 6.4 | 12.0 | 22.0 |
| hcs2 (two dispatches) | 3.6 | 4.4 to 4.5 | 7.0 | 10.7 | 18.2 |
| hcs2_dn / hcs2_up | 2.2 / 1.5 | 2.3 / 2.1 | 3.4 / 3.4 | 5.7 / 4.8 | 10.4 / 7.7 |
| hcx (old) | 3.8 to 3.9 | 5.3 | 8.7 | 11.6 | 19.0 |

The crossing is between 4 and 8 rows. `env_ab.sh hc_ab5` (db, bs; control UPJ2=2; X `TWO=8`, Y `TWO=2`):

| Side | MTP mean | 2-token window GPU ms | bs b=8 | bs b=16 |
| --- | ---: | ---: | ---: | ---: |
| control | 69.15 | 23.80 | 120.2 | 115.1 |
| X: TWO=8 | 69.18 | 23.84 | 124.8 (+3.8%) | 118.2 (+2.7%) |
| Y: TWO=2 | 67.89 (-1.8%) | 24.42 | 117.7 | 118.8 |

TWO=8 leaves single-stream decode alone (it never runs 8-row windows) and wins both batch sizes in both runs; it takes batch 16 back to within 1% of the old path's 119.0 (hc_ab2). TWO=2 loses decode as the class bench said. New defaults: `HC_S=1`, `HC_FUSE` on, `HC_S_UPJ2=2`, `HC_S_TWO=8`.

### 2026-12-08 01:35 UTC: halves per row (ks) 2 and 4: rejected

Class bench, hcsf, two rounds back to back (ms per token, barriers): default ks=1 n=1 3.3 to 3.9, n=2 3.9 to 4.0; ks=2 with 2 or 4 rows per half n=1 3.1 to 3.8, n=2 6.5 to 6.6; ks=4 n=1 3.6 to 3.7, n=2 5.7 to 6.0. Splitting a stream's 8 blocks across halves adds a reduction and loses badly at n=2. ks also changes the bits, so it would need the gates again; not worth a decode run.

### 2026-12-08 01:35 UTC: HC track final A/B and gates (head of qwen4-d3-hc)

`env_ab.sh hc_final`: control `LOOPY_QWEN4_HC_S=0` (the old hc / hcx path), candidate the new defaults (split HC, one dispatch up to 7 rows, two from 8, UPJ2=2), db, tg, pp, bs, medians:

| Metric | Before (old HC) | After | Change |
| --- | ---: | ---: | ---: |
| MTP k=1 short_qa | 74.37 | 76.60 | +3.0% |
| MTP k=1 code_refactor | 66.36 | 68.28 | +2.9% |
| MTP k=1 long_context | 68.43 | 71.13 | +3.9% |
| MTP k=1 story_gen | 59.76 | 62.39 | +4.4% |
| MTP k=1 mean | 67.23 | 69.60 | +3.5% |
| MTP mean per run | 67.23, 68.98, 67.14 | 70.06, 69.15 | each X beats both neighbours |
| plain decode (off, 3 prompts) | 53.92 / 51.36 / 54.67 | 54.67 / 52.77 / 56.50 | +1.4 to +3.3% |
| tg128 | 55.5 | 56.2 | +1.3% |
| 1-token window GPU ms | 18.45 | 17.66 | -0.79 ms |
| 2-token window GPU ms | 24.54 | 23.25 | -1.29 ms |
| 3-token window GPU ms | 33.87 | 32.21 | -1.66 ms |
| pp128 / pp512 / pp2048 | 486.3 / 557.7 / 539.8 | 486.1 / 557.6 / 536.5 | 0.0 / 0.0 / -0.6% |
| bs b=8 / b=16 tok/s | 122.3 / 116.2 | 124.6 / 117.6 | +1.9% / +1.2% |

The second control run came out fast on every prompt (68.98, the box drifted for a while; the candidate run next to it was fast too), so the per-run check is the one that matters: both candidate runs beat both of their neighbouring controls. Accept lengths are unchanged (1.90, 1.73, 1.88, 1.54); batch hashes are the same on both sides.

Gates on this head: `quant` (qwen4_quant_test 20 passed, qwen4_ops_test 15 passed, 1 ignored as before); `qwen4_spec_parity.sh hc_spec2`: off, mtp1 and auto give identical tokens, f64 agreement short_qa 92, code_refactor 128/128, long_context 128/128, story_gen 107 (unchanged); `qwen4_batch_parity.sh hc_batch2`: 8/8 and 16/16 slots match single-stream.

### 2026-12-08 01:40 UTC: STATUS, HC track (branch qwen4-d3-hc)

Accepted: the split-by-stream HC (inverse RMS after the dot product), one dispatch with a device-counter wait for windows of 1 to 7 rows, two dispatches without a wait (last down threadgroup computes lo) from 8 rows, and two up columns per half from 2 rows. MTP k=1 67.23 to 69.60 tok/s (+3.5%), tg128 55.5 to 56.2, 2-token window 24.54 to 23.25 ms, 1-token window 18.45 to 17.66 ms, batch 8 and 16 up 1 to 2%, prefill flat.

Rejected: the two-dispatch form alone at every size (no gain below 8 rows), touching up weights before the wait, plain loads of the partials, a polling backoff, R2=1 and R2=4, RBIG=1 and RBIG=4, UPJ2=4 (won the class bench, lost decode), R=2 at n=1 (flat MTP, +2.2% plain decode), lo from a finalizer inside the one-dispatch form, the two-dispatch form from 2 rows, ks=2 and ks=4.

Where it stands: HC still costs about 3.3 ms of the 17.7 ms 1-token forward in the class bench (232 MB at about 70 GB/s; the weights alone would take 1.2 ms at 200 GB/s), so it is not under 2% of the step. I stopped because every decode A/B cost one to two hours of waiting for the shared GPU lock, not because the levers ran out. Left to try: R=2 at n=1 judged on tg128; explicit release/acquire fences (`atomic_thread_fence`, Metal 3.2) around the counter handoff in place of relaxed atomics plus `threadgroup_barrier(mem_device)`, which every test and gate passes with but which the Metal memory model does not formally promise; and starting the HC of the next layer inside the combine kernels that write res_hc (owned by the MoE and attention tracks).

### 2026-12-07 16:40 UTC: FUSE track (branch qwen4-d3-fuse), dispatch and barrier census

Scope: engine encoding order and barriers outside HC, the small kernels (router top-k, norms, copies, GDN and QSA glue), and the MoE dispatch chain. New tools: the `barrier_sweep` test in `qwen4_metal_tests.rs` (stage counts, then timed configs that skip a stage class, drop barriers after a stage, or flip a knob), `bench/mac/jobs/barrier_sweep.sh` to run it and the ops tests on the box, and `bench/mac/jobs/env_ab_fx.sh` for one-build A/Bs of an env knob (C X C X C under one lock).

Census on short_qa after prefill (one `step()` is one dispatch group followed by one barrier):

| Stage | n=1 dispatches | n=2 dispatches | skip, n=1 ms | skip, n=2 ms |
| --- | ---: | ---: | ---: | ---: |
| hc_attn + hc_ffn + hc_head (other track) | 162 | 243 | -4.16 | -5.38 |
| gdn_proj (30 layers) | 30 | 30 | -3.07 | -3.39 |
| gdn | 30 | 30 | -1.04 | -0.99 |
| gdn_out | 30 | 30 | -1.39 | -1.75 |
| qsa_proj (10 layers) | 10 | 10 | -0.88 | -1.06 |
| qsa_prep | 10 | 10 | -0.12 | -0.09 |
| qsa_attn | 10 | 10 | -0.43 | -0.45 |
| qsa_out | 10 | 10 | -0.44 | -0.60 |
| router GEMV | 40 | 40 | -0.79 | -0.79 |
| router top-k | 40 | 40 | -0.38 | -0.23 |
| moe_gate_up | 40 | 40 | -2.48 | -4.39 |
| moe_down (with combine) | 40 | 40 | -1.76 | -2.81 |
| embed, ple, lm_head | 4 | 4 | | |
| total | 457 (456 barriers) | 538 (537 barriers) | 18.2 ms base | 24.1 ms base |

The draft is 18 dispatches and 17 barriers (1.2 ms). Skipping a stage drops its dispatches and its barrier, so a skip delta is the stage's full cost on the critical path. Dropping single barriers (the dispatch stays): after gdn -0.24 / -0.36 ms, after top-k -0.19 / -0.26, after qsa_prep -0.1. The noisy first sweep had all non-HC barriers dropped at -3.1 / -2.5 ms.

What the table says: the weight stages (gdn_proj, qsa_proj, MoE gate/up and down, router GEMV) are most of the time and belong to the weight kernels. Of the small kernels only the GDN recurrence (at about 230 GB/s on its 4 MB state, so at bandwidth), top-k (10 us) and QSA attention (45 to 55 us per dispatch whatever the key count, 4.7 GB/s at 128 keys) cost anything. The QSA prep, embed and PLE steps are under 0.15 ms each in total.

### 2026-12-07 18:55 UTC: replay dispatches spread over the draft's barrier segments (rejected)

After a rejected draft the next draft command buffer starts with a replay of the GDN states and PLE conv for the kept rows (one dispatch per layer, about 70 in all) in a barrier segment of its own. Nothing in the MTP passes reads what the replay writes, so with `LOOPY_QWEN4_SIDE=N` the engine queues the replay layers and encodes N of them in each of the MTP chain's segments before its barrier, flushing the rest at the end of the command buffer.

`env_ab_fx.sh fx_side "LOOPY_QWEN4_SIDE=0" "LOOPY_QWEN4_SIDE=2" db,tg`, MTP mean of 4 prompts per process: control 67.26, 67.17, 67.22, candidate 67.20, 67.23. story_gen, which rejects the most drafts, 59.77 against 59.73. Draft 1.31 against 1.29 ms, tg128 55.4 both. Noise. The replay segment was already cheap next to the draft's own 17 barriers. Code removed.

### 2026-12-07 19:45 UTC: router top-k inside the MoE gate/up kernel (accepted)

On the per-token MoE path (n up to 3) the router select kernel (softmax over 256 logits, top 8, renormalised weights) ran as its own dispatch and barrier between the router GEMV and `moe_gate_up`. The new entry point `q4q_moe_gate_up_route` takes the logits instead of the ids: each routed threadgroup runs the selection for its token in its first simdgroup (`q4q_route_simd`, the same arithmetic as `q4q_router_select`: group maxima, exp, sums in the same order, lowest id wins ties), keeps its own expert, and threadgroup (0, 0, t) writes the ids and weights for `moe_down`. 40 dispatches and 40 barriers fewer per window. The selection is computed 9 x ff/16 times per token instead of once, all from 1 KB of logits in cache. The dequant loops are untouched. `moe_gate_up_route_matches_select` checks ids, weights, gate/up output and the shared gate bitwise against select plus gate/up for n = 1, 2, 3, 16 at several start rows, with ties and an all-equal row.

Two A/Bs of `LOOPY_QWEN4_ROUTE_GU=0` against `=1` (C X C X C, MTP mean of 4 prompts per process):

| Run | C | X | C | X | C | off, C / X median | tg128 C / X |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| fx_route | 67.94 | 67.49 | 67.15 | 67.38 | 67.15 | 53.30 / 53.78 | 55.5 / 56.0 |
| fx_route2 | 67.24 | 67.39 | 67.14 | 67.45 | 67.24 | 53.36 / 53.82 | |

The first control's 67.94 comes from one short_qa run at 77.04 (the known short_qa outlier; its other runs are 74.2 to 74.3). Per-prompt MTP medians favour the candidate on all four prompts in both runs (+0.2 to +0.5%), off mode +0.9%, tg128 +0.9%. Small and consistent. Made the default.

### 2026-12-07 20:12 UTC: decode attention loads 4 keys before using them (accepted)

The ops bench put `q4o_qsa_attn` at 45 to 55 us per dispatch whatever the key count (4.7 GB/s at 128 keys), so it is bound by latency, not bytes: a simdgroup walks its keys one at a time, and each key's K row load, `simd_sum` and V row load wait on the one before. The kernel body is now a template over U, the keys whose K and V rows are loaded before any of them is used. The per-key arithmetic and the key order do not change, so every U gives the same bits (`qsa_attn_unroll_same_bits` checks U=4 against U=1 on dense windows of 1 to 16 tokens and a sparse window at position 2200).

Ops bench, us per call (L keys, T tokens): U=1 56 / 55 / 86 / 187 / 267 for L=128, 512, 2048, 2048 T=4, 8000; U=4 53 / 49 / 76 / 224 / not run; U=8 55 / 61 / 91 / 283 / 297. Sweep on short_qa: U=4 -0.09 to -0.13 ms per 1-token window and -0.14 to -0.21 per 2-token window, U=8 about half that.

Two A/Bs of `LOOPY_Q4O_ATTN_U=1` against `=4` (C X C X C, MTP mean of 4 prompts per process):

| Run | C | X | C | X | C | off C / X | 2-token window C / X ms | tg128 C / X |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| fx_attn4 | 67.23 | 68.05 | 67.16 | 68.11 | 67.16 | 53.24 / 54.50 | 24.54 / 24.06 | 55.4 / 56.1 |
| fx_attn4b | 67.74 | 68.12 | 67.18 | 68.10 | 67.11 | 53.30 / 54.41 | 24.56 / 24.05 | 55.5 / 56.1 |

MTP +1.3% (all four prompts, short_qa 74.3 to 75.4, story_gen 59.7 to 60.7), off mode +2.1%, tg128 +1.1%. The second run also covered prefill (pp128 / 512 / 2048: 486.8 / 557.9 / 543.5 against 487.1 / 557.3 / 543.9, unchanged since prefill uses the tiled kernel) and batch (b=8 122.2 to 125.8, b=16 115.8 to 119.8 tok/s, step hashes identical). The window gains 0.5 ms, three times the sweep's estimate: the sweep times windows right after a 36-token prefill, while decode_bench averages windows over 128 generated tokens on all four prompts. Made the default.

### 2026-12-07 20:46 UTC: decode attention with one key per lane (accepted)

What the U=4 kernel still waits on, from timing variants of a kernel that gives each lane one key for the score (`q4o_qsa_attn_lpk`: lane j takes the whole 256-dim dot of key kb + j against q held in threadgroup memory, so a chunk of 32 keys needs no per-key `simd_sum`; the value pass keeps 8 dims per lane and reads each key's weight and position from threadgroup memory). Ops bench, us at L = 128 / 512 / 2048 / 2048 T=4 / 8000:

| Variant | us |
| --- | --- |
| lpk | 47.6 / 46.7 / 68.9 / 150.6 / 200.0 |
| lpk, value pass left out | 16.7 / 32.4 / 35.0 / 99.3 / 104.4 |
| lpk, keys read from q instead of the cache | 54.3 / 49.2 / 70.2 / 232.6 / 252.5 |
| lpk, values read from q instead of the cache | 34.0 / 41.5 / 46.9 / 216.7 / 226.2 |
| lpk, values of 8 keys loaded before use (kept) | 42.0 / 38.6 / 58.0 / 168.8 / 199.9 |
| same, 16 keys | 44.4 / 50.3 / 62.7 / 245.4 / 270.7 |
| same, 4 partial sums per lane | 37.1 / 39.2 / 58.0 / 177.7 / 215.8 |
| same, 8 partial sums per lane | 54.0 / 52.2 / 74.4 / 249.5 / 293.6 |
| q4o_qsa_attn U=1 | 53.6 / 58.5 / 82.7 / 192.0 / 276.7 |

The score pass is cheap once each lane owns a key; the value pass, a serial walk over keys, is where the time goes, and it is latency (values from threadgroup memory still cost 17 us at L=128). Loading 8 keys' values ahead helps; more partial sums or more keys in flight do not, since registers run out. The kernel's score sums run in another order than q4o_qsa_attn, so the bits differ; each token still depends only on its own keys and split, so token t of a window matches a 1-token call (`qsa_attn_dense_matches_cpu_and_is_token_invariant` passes, CPU f32 relative error 9.8e-8 dense and 2.4e-7 sparse against 1.5e-6 for the CPU f32 reference itself).

`env_ab_fx.sh fx_lpk "LOOPY_Q4O_ATTN_U=4" "LOOPY_Q4O_ATTN_U=104"` (U=4 control, the kept lpk form as candidate), MTP mean per process: C 68.20, X 68.59, C 68.11, X 68.69, C 68.08 (+0.7%). Per prompt: long_context 68.83 to 70.50 (+2.4%, 16 splits of 128 keys over 2048 selected keys), code_refactor +0.5%, short_qa and story_gen +0.1%. Off mode 54.39 to 54.90, tg128 56.2 both. Made the default (`LOOPY_Q4O_ATTN_LPK=0` goes back to q4o_qsa_attn). Prefill keeps q4o_qsa_attn for its sparse tokens: the one-split form is slower with lpk (16.3 against 14.2 ms for 512 tokens).

### 2026-12-07 21:36 UTC: 256 keys per attention split (rejected)

Every prompt passes 128 keys during decode (short_qa does after 92 tokens), and from then on each QSA layer pays a merge dispatch and its barrier. With 256 keys per split (`LOOPY_QWEN4_ATTN_SPLIT=256`, an engine knob for the experiment) short_qa and story_gen never split. `env_ab_fx.sh fx_split` on the lpk head: MTP mean C 68.81, X 68.71, C 68.90, X 68.66, C 68.91. code_refactor loses 1.2% (fewer threadgroups for its 571 to 700 keys), the short prompts and long_context are flat, off mode -1.1%, tg128 +0.5%. Rejected, knob removed.

### 2026-12-07 21:38 UTC: census and gates on the FUSE head (7c8a308)

Same sweep as the first census, on the head (route in gate/up, lpk attention):

| Stage | n=1 dispatches | n=2 dispatches | skip, n=1 ms | skip, n=2 ms |
| --- | ---: | ---: | ---: | ---: |
| router GEMV | 40 | 40 | -0.75 | -0.73 |
| router top-k | 0 (in gate/up) | 0 | | |
| moe_gate_up | 40 | 40 | -2.68 | -4.52 |
| moe_down | 40 | 40 | -1.65 | -2.71 |
| gdn | 30 | 30 | -1.06 | -0.90 |
| qsa_attn | 10 | 10 | -0.23 | -0.23 |
| qsa_prep | 10 | 10 | -0.07 | -0.09 |
| total | 417 (416 barriers) | 498 (497 barriers) | 17.94 ms base | 23.91 ms base |

The draft is 17 dispatches and 16 barriers (1.19 ms). Going back to the select dispatch (`route:0`) costs +0.16 / +0.05 ms in this sweep, going back to q4o_qsa_attn U=4 (`attn:4`) +0.01 / +0.05 ms (the sweep's short_qa context is short; the decode A/B above is the measure).

Gates on this tree: `cargo test -p loopy-metal --release --test qwen4_quant_test --test qwen4_ops_test` with the real GGUF, 20 and 16 passed (1 ignored bench). `qwen4_spec_parity.sh fxg1_spec "off mtp1 auto"`: all three modes give the same 128 tokens on all 4 prompts; first divergence from the f64 reference none / none / none / 107 (short_qa / code_refactor / long_context / story_gen), against 92 / none / none / 107 before the track, so agreement is no worse (short_qa now matches f64 for all 128 tokens). `qwen4_batch_parity.sh fxg1_batch fxg1_spec 8,16`: 8 of 8 and 16 of 16 slots match single-stream.

### STATUS 2026-12-07 23:45 UTC: FUSE track (branch qwen4-d3-fuse)

Head against the pre-track kernels, one build, the old paths switched back on by env for the control (`LOOPY_QWEN4_ROUTE_GU=0 LOOPY_Q4O_ATTN_LPK=0 LOOPY_Q4O_ATTN_U=1`, which runs exactly the a8481f0 dispatches), `env_ab_fx.sh fx_final ... db,tg,pp,bs`, medians:

| Metric | before | after | change |
| --- | ---: | ---: | ---: |
| MTP short_qa tok/s | 74.33 | 75.97 | +2.2% |
| MTP code_refactor | 66.27 | 67.93 | +2.5% |
| MTP long_context | 68.31 | 70.56 | +3.3% |
| MTP story_gen | 59.69 | 61.12 | +2.4% |
| MTP mean of 4, per process | 67.24 / 67.11 / 67.16 | 68.96 / 68.83 | +2.6% |
| off mode (code_refactor / long_context / story_gen) | 53.86 / 51.20 / 54.62 | 55.76 / 53.41 / 56.47 | +3.5 to +4.3% |
| tg128 | 55.5 | 56.8 | +2.3% |
| 1-token window, GPU ms | 18.59 | 18.05 | -0.54 |
| 2-token window, GPU ms | 24.46 | 23.97 | -0.49 |
| draft, wall ms | 1.27 | 1.21 | -0.06 |
| pp128 / pp512 / pp2048 | 487.7 / 558.1 / 548.2 | 486.0 / 557.6 / 545.8 | -0.3% / -0.1% / -0.4% (noise) |
| batch-8 / batch-16 step tok/s | 122.1 / 116.9 | 127.0 / 120.0 | +4.0% / +2.7%, same step hashes |

Accepted, one commit each: router top-k inside the per-token MoE gate/up (f16fa2d, 40 dispatches and barriers fewer per window), 4 keys per load step in q4o_qsa_attn (cd3338f, same bits), one key per lane in the decode attention scores (7c8a308, new bits, gates rerun). The census tooling is 2aa42ec. Rejected: replay dispatches spread over the draft's barrier segments (noise), 256 keys per attention split (-0.2%, code_refactor -1.2%). Gates on 7c8a308 all pass (see the census entry above).

Why it stops: what is left in this track's scope is under 2% of a step. On the head the 2-token window is 23.9 ms. The small kernels left cost 0.23 ms (QSA attention) and 0.09 ms (QSA prep) when skipped outright, 1.3% together; the embed, PLE and lm_head reduce steps are one dispatch each per window. The GDN recurrence (0.9 to 1.06 ms) streams 30 states of about 4 MB at 230 GB/s, the box's bandwidth. Everything else on the critical path is the weight kernels (gate/up 4.5 ms, down 2.7 ms, router GEMV 0.7 ms, the projections) and HC, which belong to other tracks, and the barriers between dependent weight stages. Those barriers (router GEMV to gate/up to down, about 120 per window) are true data dependencies; removing them needs threadgroups of one dispatch to wait on each other, which Metal does not guarantee to make progress, and a hang would wedge the shared box. Not tried. Two encoders do not overlap on this GPU (SCHED track), so there is no other way to fill the gaps.

Left on the table, each under 0.5% of a step: folding QSA prep into the attention prologue (each threadgroup would normalise and rope its window's new keys itself; at most 0.09 ms), a last-threadgroup merge for split attention (saves the merge dispatch once a prompt passes 128 keys), and more parallel indexer scoring (long_context only, 10 dispatches of about 30 us).

### 2026-12-07 17:00 UTC: SPEC track (branch qwen4-d3-spec), draft confidence against acceptance

This track owns the speculation policy, the MTP draft code and the inner loops of the MoE weight kernels for 2-token windows. It runs in `~/loopy-sp` on the box.

Measurement first. `q4o_argmax_merge` can now also write the draft's confidence from the LM-head partials it already merges (one more pass over about 2100 partials, a few microseconds): the best logit, the best logit of any other partial, and the sum of `exp(v - best)` over the partial maxima, so `p = 1 / sum` is the softmax of the best draft over the partial maxima (an upper bound of its real probability). `LOOPY_QWEN4_SPEC_LOG=1` prints one `SPECLOG` line per MTP step with these values, the verify token and how many drafts were accepted; `=2` also computes each draft's full-vocabulary logits for comparison (`fp1`, the real top-1 probability, and the full argmax). The verify path does not change, so the tokens do not either.

Job `speclog1`: decode_bench, 384 tokens per prompt, k=1 and k=2, one generation each. 876 k=1 steps and 751 k=2 steps. Acceptance of the first draft by `p` bucket (all prompts):

| p | <0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | >=0.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| steps | 34 | 54 | 50 | 60 | 66 | 64 | 62 | 67 | 419 |
| accepted | 9% | 20% | 34% | 48% | 52% | 69% | 81% | 88% | 97% |

The partial-based `p` sorts drafts as well as the real top-1 probability does (`fp1` buckets give 18%, 20%, 42%, 56%, 49%, 74%, 78%, 89%, 97%), so the cheap signal is enough. The margin to the second partial is noisier (a 0-0.5 margin still accepts 39% on short_qa). Most low-confidence drafts are on story_gen: 87 of its 249 steps have p < 0.4, against 26 of 213 on short_qa.

A step that verifies a draft costs the draft (1.3 ms) and a 2-token window (24.4 ms) for 1 + q tokens, where q is the chance the draft is accepted. Verifying nothing costs the draft and a 1-token window (18.4 ms) for 1 token. Skipping the verify pays when q < (24.4 - 18.4) / (18.4 + 1.3) = 0.30, which is the p < 0.3 to 0.4 range.

Second draft (k=2): given the first was accepted, the second is accepted 22% of the time with margin < 1 and 96% with margin >= 6, but only 27 of 553 steps reach that. Over all steps that reach the highest bucket of both drafts, 76% to 92%. A 3-token window costs 34.8 ms against 24.4, so the third row has to be accepted more than about 82% of the time, and k=2 also pays a second draft (+1.1 ms) on every step. Replaying the k=2 log with every pair of thresholds (first draft gated at t1, second at t2) never beats plain k=1 on any prompt: the best settings reach 0.95 to 1.0 of k=1. Confidence-gated k=2 and k=3 are rejected from the log, without an engine run.

Shortlist cost: the full-vocabulary argmax differs from the 32768-row shortlist plus context rows on 6 / 12 / 3 / 18 of 213 / 211 / 203 / 249 steps, always with a winner past id 32768, and the full head would have been accepted on 5 / 10 / 2 / 7 of them. That is 0.5% to 2.6% of tokens per prompt, against 1.45 ms (5.6% of a step) for the full head, so the shortlist stays.

### 2026-12-07 18:40 UTC: SPEC track, MoE pair form for 2-token windows (rejected)

The verify window's two tokens pick 3.4 of 8 routed experts in common on average (`LOOPY_QWEN4_SPEC_LOG=3` overlap log), and both use the shared expert. The pair form (`LOOPY_Q4_MOE_PAIR=1`, n_tok function constant 2, constant-memory grid only) read each common expert once for both tokens: in gate_up the two threadgroups of a common expert each took 8 of the tile's 16 rows for both tokens, and down_combine walked token 0's slots, paired each with token 1's slot of the same expert, then did token 1's leftovers. Same bits as the per-token form; the MoE kernel tests gained 2-token cases with no common expert, common experts at different slots, and all 8 common, and passed on the box.

Job `pair1`, class bench at n=2 with 3 common experts per window (`LOOPY_CB_OVERLAP=3`), two runs each:

| ms per 40 layers | per-token, barriers | pair, barriers | per-token, no barriers | pair, no barriers |
| --- | ---: | ---: | ---: | ---: |
| moe_gu | 4.53 / 4.52 | 4.62 / 4.60 | 4.17 / 4.18 | 3.51 / 3.51 |
| moe_dn | 2.98 / 2.95 | 3.59 / 3.58 | 2.53 / 2.52 | 2.75 / 2.75 |
| moe | 7.29 / 7.25 | 7.35 / 7.30 | 6.42 / 6.42 | 6.04 / 6.03 |

decode_bench mtp1 mean, C X C X C: 67.36, 67.23, 67.29, 67.25, 67.33 tok/s. Plain decode does not use it (n=1) and did not move.

Why it loses: the second read of a common expert is already cheap, because the two tokens' threadgroups of that expert run at about the same time and the second one hits the cache. Bytes are not what a 2-token MoE dispatch waits on. Without barriers the pair gate_up is 16% faster (fewer instructions per byte), but in the real chain every dispatch waits on its slowest threadgroup, and the pair form makes the common-expert threadgroups twice as long while the rest stay the same. Rejected and removed. Splitting the paired work finer (4 rows per half) would bring back the per-threadgroup length but also the duplicate x loads it was meant to save; not tried.

### 2026-12-07 19:15 UTC: SPEC track, confidence gate on the MTP verify (accepted)

`LOOPY_QWEN4_SPEC_GATE=p:<t>`: after the draft command buffer finishes, the CPU reads the draft's `p` (above) and verifies the draft only if `p >= t`. Otherwise the verify window is one row (a plain decode step that also feeds the next draft). Part A (embed and layer 0) was already committed for 2 rows, so the 1-row tail first replays layer 0's recurrent state for the kept row from the old arena, the same replay a rejected draft takes. The 1-row tail is encoded next to the 2-row one while the draft runs (`LOOPY_QWEN4_SPEC_GATE_PRE`, default on), so a gated step commits 1.49 ms after the step starts instead of 1.64.

Step timing from the `SPECLOG` lines (gate p:0.3, short_qa and story_gen): a gated step takes 19.9 ms wall (draft 1.42, part A 0.45, 1-row part B 17.9 GPU ms), a verified one 25.5 ms (part B 23.5).

Job `gate2`, decode_bench mtp1, C X1 X2 C X1 X2 C with X1 = p:0.3 and X2 = p:0.25:

| run | short_qa | code_refactor | long_context | story_gen | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| control | 74.64 | 66.66 | 68.38 | 59.75 | 67.36 |
| p:0.3 | 74.83 | 66.79 | 68.57 | 62.62 | 68.20 |
| p:0.25 | 74.91 | 66.95 | 69.19 | 61.63 | 68.17 |
| control | 74.45 | 66.57 | 68.46 | 59.83 | 67.33 |
| p:0.3 | 74.78 | 67.02 | 68.74 | 62.56 | 68.28 |
| p:0.25 | 74.76 | 66.90 | 69.18 | 61.59 | 68.11 |
| control | 74.66 | 66.72 | 68.40 | 59.85 | 67.41 |

p:0.3 beats both adjacent controls twice, +1.3% on the mean, every prompt up, story_gen +4.6%. p:0.25 helps long_context more and story_gen less; p:0.4 (job `gate1`) cost short_qa 1.8%. Tokens are the same in every run. Made the default, `LOOPY_QWEN4_SPEC_GATE=off` turns it off. It applies to `--spec mtp` and `--spec auto` in the pipelined MTP loop; the profiling path (`spec_step`) still verifies every draft.

Draft cost: the standalone 1-draft call is 1.25 to 1.31 ms wall, and 1.42 GPU ms inside a pipelined step, where it also runs the merged MTP refresh (2 or 3 MTP rows). The per-stage profile (`LOOPY_QWEN4_PROFILE=1`, one command buffer per stage) is dominated by per-buffer overhead (6.9 ms per draft) and does not split it usefully. The 32768-row shortlist head reads 55 MB of Q6_K rows, 0.3 to 0.4 ms of it; a smaller shortlist is the one draft knob left in this track and is tried next. The rest is one MTP decoder layer on 2 to 3 rows, made of the same kernels as the trunk.

### 2026-12-07 19:45 UTC: SPEC track, where the 2-token window's extra time goes, and three policy levers rejected from the logs

Job `cb1`, class bench at n=1 and n=2 (3 common experts for the MoE classes), ms per 40 layers with barriers:

| class | n=1 | n=2 | delta | GB/s n=1 (bytes of one token) |
| --- | ---: | ---: | ---: | ---: |
| hc (hc_down + hc_up) | 3.62 | 5.92 | +2.30 | 64 |
| proj | 3.89 | 4.36 | +0.47 | 201 |
| out | 1.84 | 2.39 | +0.56 | 150 |
| router | 1.14 | 1.28 | +0.14 | 74 |
| moe_gu | 2.57 | 4.50 | +1.93 | 104 |
| moe_dn | 1.88 | 2.98 | +1.10 | 78 |
| lm | 2.00 | 2.16 | +0.16 | 209 |

The second token costs most in hc (+2.3 ms, the kernel track's) and the MoE (+3.0 ms). Bytes against issue for the MoE: a 2-token window with 3 common routed experts reads 14 distinct experts per layer against 9 for one token (1.56x the bytes), and gate_up takes 1.75x and down 1.59x. Even at n=1 the MoE runs at 78 to 104 GB/s against the 200 GB/s that proj and the head reach, so it is bound by issue and per-dispatch latency, not by bytes. Reading the common experts once (the pair form above) saves at most the gate_up gap between 1.75x and 1.56x, about 0.5 ms per window, and the barrier-bound chain did not let it through.

Three more policy ideas, each replayed on the `speclog1` log with the measured step costs (25.5 ms verified, 19.9 ms gated) before any engine run:

- Gate refinements. A stricter threshold after a rejected draft (p 0.3 after an accepted step, 0.4 or 0.5 after a rejected one), or p combined with the margin (or, and), all land within 0.1% of plain p >= 0.3 in the replay (69.55 tok/s modelled mean for p:0.3, 69.30 to 69.64 for the variants). Inside noise; not run.
- Skipping the next draft after a gated step. Only 22% to 28% of gated steps are followed by another gated step (story_gen 18 of 65), so the skip would drop a draft worth verifying about 3 times in 4. Loses; not run.
- Suffix drafts after the MTP draft (a 3-row window when the context repeats). Over the 128-token outputs, a suffix match of 8 or more tokens exists at 21 of 127 positions on code_refactor (18 of them predict the next token), and none on the other prompts (long_context has 15 matches of 4 to 7 tokens, 7 of them right). The third row of a window costs 10.3 ms and pays only above about 72% acceptance given the second, and the MTP draft already takes most of these positions. At most about 3% on code_refactor, under 1% on the mean, for a 3-row pipelined path; not built.

### 2026-12-07 20:25 UTC: SPEC track, smaller draft shortlist (rejected)

Job `sl1`, decode_bench mtp1 with the gate on, C X1 X2 C X1 X2 C with X1 = `LOOPY_QWEN4_DRAFT_VOCAB=16384` and X2 = 24576 (default 32768):

| run | short_qa | code_refactor | long_context | story_gen | mean | draft ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 77.52 | 66.80 | 68.51 | 62.42 | 68.81 | 1.25 |
| 16384 | 73.15 | 67.12 | 68.68 | 61.42 | 67.59 | 1.11 |
| 24576 | 72.94 | 66.95 | 68.51 | 61.98 | 67.59 | 1.20 |
| control | 74.76 | 66.92 | 68.59 | 62.43 | 68.17 | 1.32 |
| 16384 | 73.15 | 67.16 | 68.60 | 61.34 | 67.56 | 1.18 |
| 24576 | 73.12 | 66.97 | 68.57 | 62.01 | 67.67 | 1.22 |
| control | 74.84 | 66.90 | 68.64 | 62.52 | 68.23 | 1.30 |

(The first control's short_qa 77.52 is one fast process; the other two agree with job `gate2`.) Halving the shortlist saves about 0.12 ms of draft and costs short_qa 2% of acceptance (1.91 to 1.87 tokens per step) and story_gen 1.5%. Both sizes lose on the mean. 32768 stays. Tokens the same in all runs.

That is five levers in a row after the gate that lost or stayed in noise (pair form, gate refinements, skipping the draft after a gated step, suffix extension, smaller shortlist), which is this track's stop rule.

### 2026-12-07 22:40 UTC: SPEC track STATUS

Branch `qwen4-d3-spec` on `a8481f0`, box dir `~/loopy-sp`. One accepted change: the confidence gate on the MTP verify (`a3fa75f`), default `p:0.3`. Everything else tried in this track lost or stayed in noise and is logged above.

MTP k=1 decode, decode_bench medians, short_qa / code_refactor / long_context / story_gen (job `gate2`, adjacent controls in one lock):

| | short_qa | code_refactor | long_context | story_gen | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| before (median of 3 controls) | 74.64 | 66.66 | 68.40 | 59.83 | 67.38 |
| after (2 runs) | 74.83 / 74.78 | 66.79 / 67.02 | 68.57 / 68.74 | 62.62 / 62.56 | 68.20 / 68.28 |
| final head (job `spfinal`) | 74.76 | 66.62 | 68.80 | 62.59 | 68.19 |

`--spec auto` on the final head: 74.64 / 66.58 / 68.69 / 62.54 (68.11). Accept length per verified step 1.91 / 1.74 / 1.92 / 1.69; gated steps are no longer counted as rejected drafts. The 1-token window (18.2 to 18.6 ms GPU), the 2-token window (24.5 to 24.7 ms) and the draft (1.25 to 1.31 ms wall) did not change; the gain is all in policy.

Everything else on the final head (job `spfinal`, same box, compared with the merge measurements above): plain decode (off) 54.79 / 53.79 / 51.24 / 54.78, mean 53.65 against 53.64 to 53.73 for this session's pre-gate controls; tg128 55.2 / 55.7 / 55.6 (55.5 at the merge); pp128 / pp512 / pp2048 486 / 557 / 551 (486 / 557 / 541). Against a build of the base `a8481f0` in one lock (`dir_ab.sh sp_base_ab`, base tree in `~/loopy-sp/target/base`, medians): tg128 55.6 against 55.6; batch_step_bench batch 8 122.5 against 122.7 tok/s and batch 16 117.1 against 116.7, token hashes identical (`1add4d0679699fa2`, `f2d6b953809d6484`). The single batch run in `spfinal` (117.0 at batch 8) was one slow process.

Gates on the final head (job `spfinal`): kernel suites pass (19 quant, 15 ops). `qwen4_spec_parity.sh` body for off, mtp1 and auto: all three give the same 128 tokens on all 4 prompts, f64 first divergence 92 / none / none / 107 (code_refactor and long_context agree 128/128). `qwen4_batch_parity.sh` body: batch 8 8/8 and batch 16 16/16 slots match single-stream. No weights changed; f32 activations and accumulation throughout; the gate only picks the window length, and a 1-row window is the plain decode step.

Rejected: gated k=2 and k=3 (log replay never beats k=1), full-vocabulary draft head (0.5% to 2.6% more acceptance for 1.45 ms), the MoE pair form for 2-token windows (-0.1% to -0.2%, kernel removed), gate refinements (within 0.1% in replay), skipping the draft after a gated step (a skip would drop a good draft 3 times in 4), suffix extension past the MTP draft (under 1% on the mean at best), and a 16384- or 24576-row shortlist (-0.9%).

Where it stops. A verified step is 25.5 ms wall: draft 1.42, part A 0.45, part B 23.5 GPU ms. A gated one is 19.9 ms. In this track's scope: the policy has no variant left in the log worth more than 0.1%; the draft's shortlist head is 0.3 to 0.4 ms (1.5% of a step) and cutting it costs more acceptance than it saves; the rest of the draft is one MTP layer of trunk kernels. The second token of a window costs 5.4 to 5.9 ms, of which hc is 2.3 ms (kernel track, not touched here) and the MoE 3.0 ms. The MoE part is mostly the extra distinct experts the second token reads; the part a shared read could save is at most 0.5 ms (2% of a step), and the barrier-bound chain did not let the pair form reach it. So what is left in this track is under 2% of the step per lever. The bigger levers are outside it: hc at 2 rows, and per-dispatch latency in the MoE kernels at 1 and 2 rows (78 to 104 GB/s against 200).

### 2026-12-08 02:20 UTC: third decode round merged (HC, then FUSE, then SPEC)

Merged into `t3/qwen-mac-mini-speedup` in that order, one merge commit per track (`aa757fd`, `c0cc812`, `ae2e4dd`). The only code conflict was in `enc_moe`: FUSE split the router into a GEMV and a select (and folds the select into the per-token gate/up), while SPEC had added a debug copy of the top-k ids for `LOOPY_QWEN4_SPEC_LOG=3` after the old fused router dispatch. The merge keeps FUSE's encoding and moves the debug copy into `spec_dbg_copy_topk`, called after whichever dispatch writes the ids (the select, or the routed gate/up). It only runs with `SPEC_LOG=3`. PLAN.md conflicts were three appended sections, all kept.

Kernel suites after each merge, in `~/loopy` on the box: HC merge 20 quant and 15 ops passed (1 ignored bench); HC+FUSE 21 and 16; full merge 21 and 16. A sync note: tar keeps each file's mtime, so syncing an older checkout over a newer build can leave cargo thinking nothing changed. The first HC+FUSE run reused the HC build (15 ops tests). I touched the sources and reran it. Every later sync in this round touches the sources first.

Gates on the full merge: `qwen4_spec_parity.sh d3_spec "off mtp1 auto"`: off, mtp1 and auto give the same 128 tokens on all 4 prompts, f64 first divergence 92 / none / none / 107 (unchanged; FUSE alone had moved short_qa to none, the merge has the HC summation order too and lands back on the old near-tie at 92). `qwen4_batch_parity.sh d3_batch d3_spec 8,16`: 8/8 and 16/16 slots match single-stream.

Merged tree against `a8481f0`, `dir_ab.sh d3_ab ~/loopy-d3base ~/loopy`, C X C X C, medians:

| Metric | a8481f0 | merged | change |
| --- | ---: | ---: | ---: |
| MTP short_qa tok/s | 74.34 | 77.84 | +4.7% |
| MTP code_refactor | 66.38 | 69.60 | +4.9% |
| MTP long_context | 68.38 | 72.25 | +5.7% |
| MTP story_gen | 59.82 | 65.23 | +9.0% |
| MTP mean of 4 | 67.23 | 71.23 | +5.9% |
| auto mean of 4 | 67.21 | 71.20 | +5.9% |
| off code_refactor / long_context / story_gen | 53.82 / 51.30 / 54.71 | 56.39 / 53.97 / 57.15 | +4.5 to +5.2% |
| tg128 | 55.5 | 57.4 | +3.4% |
| 1-token window, GPU ms | 18.58 | 17.78 | -0.80 |
| 2-token window, GPU ms | 24.52 | 23.45 | -1.07 |
| 3-token window, GPU ms | 33.77 | 32.39 | -1.38 |
| draft, wall ms | 1.29 | 1.22 | -0.07 |
| pp128 / pp512 / pp2048 | 487.5 / 557.7 / 540.2 | 487.0 / 557.8 / 536.1 | flat (pp2048 -0.8%, inside its spread of 533 to 549) |
| batch-8 / batch-16 step tok/s | 122.5 / 116.1 | 130.4 / 122.0 | +6.5% / +5.1%, same step hashes |

Accept lengths: 1.90 / 1.73 / 1.88 / 1.54 before, 1.91 / 1.74 / 1.92 / 1.69 after. The gate stops counting gated steps as rejected drafts, so most of story_gen's change there is bookkeeping, not better drafts.

The three tracks measured +3.5%, +2.6% and +1.3% on their own, about +7.4% if they simply added; the merge gives +5.9%. To check that none of them stopped paying on the merged tree, `env_ab.sh d3_loo` ran the merged build with each track switched off by its env knob (control: merged defaults, 7 control processes against 2 of each candidate, medians):

| Variant | MTP mean | tg128 | 1-token ms | 2-token ms |
| --- | ---: | ---: | ---: | ---: |
| merged defaults | 71.19 | 57.4 | 17.77 | 23.45 |
| HC off (`LOOPY_QWEN4_HC_S=0`) | 69.42 (-2.5%) | 56.8 | 18.00 | 24.01 |
| FUSE off (`ROUTE_GU=0 ATTN_LPK=0 ATTN_U=1`) | 69.55 (-2.3%) | 56.1 | 18.22 | 23.79 |
| gate off (`LOOPY_QWEN4_SPEC_GATE=off`) | 70.23 (-1.3%) | 57.4 | 17.74 | 23.48 |

All three still pay on every prompt. HC and FUSE each lose a little next to the other, because both take time out of the same 2-token window: HC now saves 0.56 ms of it, against 1.29 alone, and FUSE 0.34, against 0.49 alone. Nothing is reverted.

Gate threshold: not retuned. The break-even draft acceptance is (2-token window - 1-token window) / (1-token window + draft) = (23.45 - 17.77) / (17.77 + 1.22) = 0.30 on the merged tree, the same as the 0.30 the SPEC track derived from the old costs, and p:0.25 tied p:0.3 on the mean there.

### 2026-12-08 04:20 UTC: barrier-free bound on the merged tree

`LOOPY_QWEN4_NOBARRIER=1` (timing only) against the defaults, decode_bench window timing after short_qa, C N C N in one lock: 1-token window 17.58 to 17.80 ms with barriers, 14.68 to 15.00 without; 2-token window 23.24 to 23.95 with, 19.16 to 19.35 without. Before this round the barrier-free numbers were 13.8 and 18.5 ms. The bound went up because the one-dispatch HC (windows of 1 to 7 rows) waits on a device counter inside the dispatch, which the knob does not remove. What barriers cost now is about 2.9 ms of the 1-token window and 4.1 ms of the 2-token window, against 4.4 and 6 before.

### STATUS 2026-12-08 04:25 UTC: after the third decode round

Head `t3/qwen-mac-mini-speedup` with the HC, FUSE and SPEC tracks merged. Gates on the merged tree: kernel suites 21 quant and 16 ops passed; off, mtp1 and auto identical on all 4 prompts, f64 first divergence 92 / none / none / 107; batch 8 and 16 slots match single-stream 8/8 and 16/16, step hashes identical to `a8481f0`. Teacher-forced agreement rerun (`qwen4_teacher_forced.sh` on the new comparison): loopy 509/512 (127 / 128 / 128 / 126, the same three misses at short_qa 92, story_gen 107 and 120), llama.cpp 494/512.

Final 5-round comparison, `bench/results/mac/comparison_qwen4_mac.{md,json}`. The previous run is kept as `comparison_qwen4_mac_v3.*`.

| Metric | llama.cpp | start of round (v3) | final | vs llama.cpp | ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| MTP decode, mean of 4 prompts | 45.3 | 67.3 | 71.6 | 1.58x | about 87 barrier-free, about 130 at 200 GB/s |
| MTP short_qa / code_refactor / long_context / story_gen | 46.5 / 51.3 / 48.1 / 35.5 | 74.4 / 66.6 / 68.4 / 59.6 | 78.3 / 70.2 / 72.5 / 65.3 | | |
| accepted tokens per verified step | | 1.90 / 1.73 / 1.88 / 1.54 | 1.91 / 1.74 / 1.92 / 1.69 | | |
| auto, mean of 4 | | 67.2 | 71.6 | | |
| plain decode, mean of 4 | 43.7 | 53.7 | 56.2 | 1.29x | 88.7 |
| tg128 | 43.6 | 55.3 | 57.3 | 1.31x | 88.7 |
| pp128 / pp512 / pp2048 | 268.8 / 315.0 / 474.3 | 486.3 / 557.6 / 549.2 | 486.7 / 558.1 / 547.5 | 1.81x / 1.77x / 1.15x | pp512 about 650 to 700 |
| batch-8 aggregate decode | 79.1 | 114.3 | 118.7 | 1.50x | |
| batch-16 aggregate decode | 3.6 | 112.8 | 116.4 | 32x | |
| short_qa TTFT ms | 528 | 168 | 171 | 3.10x | |

In the same-lock A/B against `a8481f0` (entry above) the gains are MTP +5.9%, plain decode +4.5 to +5.2%, tg128 +3.4%, batch +5.1 to +6.5%, prefill flat. GPU time: 1-token window 17.8 ms (was 18.6), 2-token window 23.45 ms (was 24.5), draft 1.22 ms (was 1.29). The 2-token window is still 1.85x its 12.7 ms bytes floor, and plain decode runs at 129 GB/s of 200.

What limits decode now:

- Barriers between truly dependent stages: about 4.1 ms of the 2-token window and 2.9 ms of the 1-token window. Most of them sit in the MoE chain (router GEMV, routed gate/up, down) and around the attention and GDN blocks. Removing them needs threadgroups of one dispatch to wait on each other. The HC track does that for HC with a spin wait capped at 2^22 polls, which relies on threadgroups launching in order (not promised by Metal) and on relaxed atomics plus `threadgroup_barrier(mem_device)` for ordering. Every gate passes, but extending the same trick to the MoE chain carries the hang risk FUSE declined to take on the shared box.
- The weight kernels at 1 and 2 rows: MoE gate/up and down at 50 to 100 GB/s, HC at about 70 GB/s (3.3 ms of a 1-token forward). They are bound by issue and per-dispatch latency, not bytes. Two encoders do not overlap on this GPU.
- Acceptance: about 1.8 tokens per verified step. The confidence gate saves the second row on low-confidence drafts; gated k=2 and k=3, a full-vocabulary draft head and a smaller shortlist all lost.

Open items carried forward: R=2 at n=1 in the HC kernel (+2.2% plain decode, flat MTP), explicit release/acquire fences in the HC counter handoff, reading the HC overrun flag in the engine, folding the next layer's HC into the combine kernels that write res_hc, folding QSA prep into the attention prologue, and a last-threadgroup merge for split attention. Each of the last two is under 0.5% of a step.

### 2026-12-08 04:30 UTC: the engine reads the HC overrun flag

The one-dispatch split HC (`q4q_hcs_fused`) has its up threadgroups spin on a device counter until the down threadgroups of the same dispatch finish. Metal does not promise that the down threadgroups run first, so the wait is capped at `HC_SPIN_CAP` (2^22) polls and a capped wait sets word 2 of its sync slot. Until now nothing read that flag, so a capped wait would have returned tokens computed from unfinished partials.

`read_out_tok` and `read_logits` now check every slot's flag first and return an error naming `LOOPY_QWEN4_HC_FUSE=0` (the two-dispatch form, no wait). The flag is never cleared, so one overrun ends the engine. `LOOPY_QWEN4_HC_SPIN_CAP` sets the cap, for testing only.

Checks on the box (~/loopy, decode_bench): with the default cap, MTP k=1 77.88 / 69.91 / 72.20 / 65.25 tok/s and off 57.37 / 56.80 / 54.21 / 57.22, the same as the merged head (reading 256 words per output adds nothing measurable), with the same tokens. With `LOOPY_QWEN4_HC_SPIN_CAP=1` the first generate fails with "one-dispatch HC wait overran in sync slot 0". No overrun was seen at the default cap in any run on this VM. The ordering itself still relies on relaxed atomics plus `threadgroup_barrier(mem_device)`; explicit fences remain open.
