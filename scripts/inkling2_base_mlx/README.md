# Inkling 2 Mini Base for MLX on a 16 GB Mac

These scripts turn `thinkingmachines/Inkling-2-Mini-Base` into an MLX model small enough for a 16 GB Mac, and measure what the smaller model loses against the original.

The original checkpoint is one 19.5 GB file. The target machine has 16 GB of memory and about 12 GiB of free disk, so it can neither load nor store it. Everything here reads tensors out of the remote file with HTTP range requests and holds one layer of experts at a time.

## Result

The build is at `~/mlx-models/Inkling-2-Mini-Base-3bit-mlx` on the box, 11.83 GB in 25 shards. `mlx_lm.load` opens it like any other MLX model.

| | Original | This build |
|---|---|---|
| Size | 19.53 GB | 11.83 GB |
| Experts | NVFP4, 4.5 bits per weight, and MXFP8 in layers 20 to 23 | affine 3 bits, 3.25 bits per weight |
| Attention | bf16 | 8 bits |
| Embedding and head | bf16 | 6 bits |
| Vision tower | bf16 | 8 bits |
| Perplexity, 8,188 eval tokens | 4.917 | 5.026 |
| KL divergence from the original | 0 | 0.0407 |
| KL, worst 1% of tokens | 0 | above 0.319 |
| Same top token as the original | 100% | 92.2% |

Measured on the box, an M4 Pro VM with 16 GB, with 256 token prefill steps:

| | |
|---|---|
| Decode | 20 tokens/s |
| Prompt, 512 tokens | 285 tokens/s |
| Prompt, 2048 tokens | 298 tokens/s |
| Load | 5 s |
| Wired memory, peak | 12.9 GiB |
| Wired memory, peak with 512 token prefill steps | 13.3 GiB |

The original cannot run on this machine at all, so there is no speed to compare against.

For scale, the published GGUF tables for this model list AD-IQ2_S at 11.64 GB with KL 0.0439 and AD-IQ3_XXS at 12.66 GB with KL 0.0256. Those files hold no vision tower, which is 0.34 GB of this build, and they score all 83 eval chunks where I score 4. Read it as "on the same curve", not as a win.

The vision tower was checked only on its own. On four synthetic test images its output tokens differ from the original tower's by 0.01% to 0.6% of their energy. Nothing here runs an image through the language model.

## Running the model

```bash
~/mlxenv/bin/python -m mlx_lm generate \
  --model ~/mlx-models/Inkling-2-Mini-Base-3bit-mlx \
  --prefill-step-size 256 \
  --prompt "The capital of France is" --max-tokens 64
```

This is a base model. It continues text and has no chat template.

Keep `--prefill-step-size 256`, or `prefill_step_size=256` from Python. mlx-lm evaluates a whole prefill step as one graph, and on this model that costs about 2.3 MB of transient memory per prompt token. The default step of 2048 tokens pushes a 16 GB machine past its GPU memory limit. With 256 the wired memory stays under 13 GiB.

## Setup

All of it runs on the target Mac. It needs `mlx`, `requests`, `scipy` and the mlx-lm branch that adds this architecture:

```bash
python3 -m venv ~/mlxenv
~/mlxenv/bin/pip install mlx requests scipy \
  "git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2086/head"
```

| Script | What it does |
|---|---|
| `remote.py` | Reads single tensors from the remote safetensors file |
| `stream.py` | Runs the original model one layer at a time, with the experts streamed in |
| `quant.py` | Affine quantizers that write MLX's packed layout |
| `calib.py` | Quantizes one layer of experts against the inputs the original model gives it |
| `lab.py`, `run_trials.py` | Score a quantization choice end to end without writing a model |
| `local_test.py` | Compare quantizers on one layer |
| `build.py` | Write the MLX model, one shard per layer |
| `verify.py`, `score.py` | Load the result with mlx-lm, time it, and score it against the original |
| `vision_check.py` | Compare the quantized vision tower with the original on test images |
| `size.py` | Size of a build plan, before building it |
| `smoke.py` | First check that the streamed reference writes sensible text |
| `fast_kernels.py` | Custom Metal kernels for convs, int8 message gates, GQA split-K decode attention, small-M quantized matmul, and expert-coalesced 3-bit MoE |
| `fast_model.py` | Fused static-cache MLX runner with `mx.compile`, in-place `slice_update`, and distinct-prompt batching |
| `fast_dspark.py` | Native 4-bit MLX DSpark + n-gram suffix speculative decoder with expected-throughput DP draft-length selection |

To rebuild:

```bash
cd scripts/inkling2_base_mlx
python run_trials.py WORK 4 ref                      # reference hidden states, 6 minutes
INK_EXPERT_CHUNK=8 python build.py WORK OUT plans/fit16.json 24
python verify.py WORK OUT 4 && python score.py WORK OUT 4 && python vision_check.py WORK OUT
```

`results/` holds what those wrote for the build described here, and `results/trials.jsonl` holds every trial.

## How the reference runs on a machine that cannot hold it

The routed experts are 93% of the weights. Attention, embeddings, the head, the routers and the loop controllers are 3.2 GB in bf16 and stay in memory. A sweep walks the 48 layer applications in order (6 layers, then 12 layers three times, then 6 more), fetches the checkpoint's own NVFP4 or MXFP8 experts for the current layer, runs every sequence through it, and drops them. One sweep downloads 32.6 GB and takes about five minutes.

`mlx-lm` executes the checkpoint's packed experts directly, so the reference is the released model and not a conversion of it.

The sweep is my own loop over mlx-lm's layers, so I checked it against mlx-lm's forward pass. The first build scored KL 0.0446 when mlx-lm ran it with a KV cache, 256 tokens at a time. The same expert shards pushed through the sweep, with the original attention, embedding and head, scored 0.0439. The 0.0007 between them is about what those three cost at 8 and 6 bits, so the two paths agree.

## How fidelity is measured

Text and rule match the published GGUF numbers for this model: the `eval/neutral` text of `AtomicChat/calib-corpora`, cut into 4096 token chunks, scored on the second half of each chunk. Calibration uses that dataset's `builds/inkling2-mini-moe/calib_train.txt`. The two files do not overlap.

For each scored token the scripts compare the original model's next-token distribution with the build's: KL divergence, how often the top token agrees, and perplexity.

I score the first 4 chunks, 8,188 tokens. The published GGUF tables use all 83, so the two sets of numbers are close cousins and not the same measurement. The original model's perplexity is 4.917 on my 4 chunks and 4.490 on the full set.

## What the trials showed

Every row quantizes one part of the model and leaves the rest original. Experts use 3 bits with one scale and offset per 128 weights, fitted by least squares, unless the row says otherwise.

| What is quantized | KL | Top-1 | PPL |
|---|---|---|---|
| Nothing (reference) | 0 | 100% | 4.917 |
| All experts | 0.0438 | 91.3% | 5.050 |
| Experts of layers 0 to 5 | 0.0096 | 96.3% | 4.937 |
| Experts of layers 6 to 17, the looped core | 0.0232 | 93.5% | 4.966 |
| Experts of layers 18 to 23 | 0.0181 | 95.1% | 5.008 |
| Experts of layers 18 and 19 | 0.0038 | 97.7% | 4.934 |
| Experts of layers 20 and 21 | 0.0067 | 97.0% | 4.936 |
| Experts of layers 22 and 23 | 0.0077 | 97.1% | 4.961 |
| Gate/up matrices only, all layers | 0.0273 | 93.0% | 4.988 |
| Down matrices only, all layers | 0.0208 | 94.5% | 4.989 |
| Everything but the experts at 6 bits | 0.0049 | 97.3% | 4.925 |
| Everything but the experts at 4 bits | 0.0198 | 94.0% | 4.976 |
| Attention at 6 bits | 0.0045 | 97.1% | 4.924 |
| Head at 6 bits | 0.0003 | 99.3% | 4.919 |
| Embedding at 4 bits | 0.0061 | 96.6% | 4.931 |

What I take from it:

- A layer of the first 20 costs about 0.0017 to 0.0019 at 3 bits. Layers 20 to 23 cost about twice that. Those are the four layers the authors kept at 8 bits.
- Attention is where the non-expert loss sits, so it gets 8 bits. The head is fine at 6. The embedding is not fine at 4.
- 2 bits is out. On one layer it triples the output error of 3 bits.

### Calibrated rounding helps less than its own error measure says

`calib.py` implements GPTQ: it rounds a matrix column by column and pushes each rounding error onto the columns not yet rounded, guided by the second moments of the layer's inputs. An expert sees about 1,200 calibration tokens for 2,304 input dimensions, so each expert's statistics are mixed with the layer average.

Measured on one layer, by the error of the expert block's output on text the quantizer did not see, it looks strong for the gate/up matrix and useless for the down matrix:

| Layer 8, 3 bits, eval text | Output error | Weight error |
|---|---|---|
| Gate/up, fitted rounding | 0.0286 | 0.0341 |
| Gate/up, GPTQ, damping 0.01 | 0.0228 | 0.0494 |
| Gate/up, GPTQ, damping 0.3 | 0.0219 | 0.0396 |
| Gate/up, GPTQ, damping 1.0 | 0.0222 | 0.0364 |
| Gate/up, GPTQ, damping 3.0 | 0.0232 | 0.0349 |
| Down, fitted rounding | 0.0270 | 0.0341 |
| Down, GPTQ, damping 0.01 | 0.0275 | 0.0370 |

End to end the picture changes. A full build with GPTQ on both matrices at the usual damping of 0.01 scored KL 0.0439, the same as fitted rounding at 0.0438. Split by matrix:

| Experts, end to end | KL | Top-1 |
|---|---|---|
| Gate/up, fitted rounding | 0.0273 | 93.0% |
| Gate/up, GPTQ, damping 0.01 | 0.0259 | 93.3% |
| Down, fitted rounding | 0.0208 | 94.5% |
| Down, GPTQ, damping 0.01 | 0.0217 | 94.0% |

A 20% drop in local output error became a 5% drop in KL for gate/up, and GPTQ made the down matrix worse. My reading is that the inputs of an expert block are very uneven. One direction carries 12% of their energy and the top 100 of 2,304 carry 46%. GPTQ buys its local gain by protecting those few directions and pays with 45% more weight error everywhere else, and the rest of the network cares about everywhere else.

So the final plan uses GPTQ with damping 1.0 for gate/up, which keeps the local gain for 7% more weight error, and fitted rounding for down. That build scores 0.0407 where the first one scored 0.0446.

### Other things that did not help

- Refitting scales and offsets after GPTQ, up to three rounds: 2.5% less local error for three times the time.
- Rescaling the down matrix's columns against the matching up rows, so that each group of 128 weights spans a tighter range: 1 to 3%. The columns are already even, within 5 to 8%.
- 3 bits with a group of 64: 15% less local error for 0.25 more bits per weight. Going to 4 bits buys 75% for one bit.

## Limits of the 16 GB box

Two limits set the size, and disk was the tighter one.

- Memory. The GPU of this VM stalls near 14.0 GiB of wired memory, and `verify.py` stops itself at 13.6. Idle wired memory is 1.2 GiB, the weights add 11.0 GiB, and a 256 token prefill step adds 0.7 GiB. That leaves room for a model of about 12.5 GB with no margin.
- Disk. The box had 8.8 GiB free next to 79 GB of GGUF files and loopy packs. The build leaves 0.8 GiB. A first build attempt used 13 GB of memory, the system added a 1 GB swap file, and the last shard would not have fit. `build.py` now drops the embedding and the head during the sweep and stays near 10 GB.

The next step up is 4 bits for the down matrices, which costs 42.5 MB per layer and removes about three quarters of that layer's down error. With 0.4 GB more disk, nine layers could have it, starting with 20 to 23, and I estimate a KL near 0.035. 4 bits for every down matrix is a 12.9 GB model and does not fit this machine's memory.

## Fast MLX runner (`fast_model.py` and `fast_dspark.py`)

Stock `mlx_lm` ran this checkpoint at 19.8 to 20.6 tok/s decode and 285 to 298 tok/s prefill on `loopy-macmini`, per `results/verify.json`. The biggest bottleneck was a dtype mismatch in `quant.py` and `calib.py`: expert scales and biases were stored as `float16` while activations were `bfloat16`, forcing MLX's `gather_qmm` off its fast Metal kernel (95.5 ms for 48 MoE visits vs 8.3 ms after converting scales/biases to `bfloat16`). Both scripts and all 24 expert shards on `loopy-macmini` now store `bfloat16` scales and biases.

On top of that fix, `fast_kernels.py`, `fast_model.py`, and `fast_dspark.py` redesign the runtime around Inkling 2 Mini's 48-visit looped architecture:

- **Fused attention projections and optional 6-bit attention.** Concatenates `q/r/gate/sink` (plus `k/v` on sliding-window layers) into one quantized matmul and skips the 340 MB vision tower for text runs. Re-quantizing attention projections to 6 bits (`group_size=64`, `bfloat16` scales) saves 182 MB of RAM and 342 MB of active reads per token for `+0.0006` KL (`+0.0005` PPL).
- **Per-row int8 message gates.** Compresses the 24 looped `MessageGate` blocks from fp32/bf16 (170 MB active, 6.59 ms) to int8 with a 2-stage Metal kernel for decode (`0.51 ms`) and tiled `mx.matmul` for prefill.
- **Custom Metal kernels for convs, GQA split-K decode attention, MMA/small-M QMM, and 2-bucket 3-bit MoE.** Replaces 192 short convs (`4.20 ms -> 1.73 ms`), groups 3 Q heads per KV head with 4-way split-K for `B * L <= 2` and single-pass GQA above that, uses `simdgroup_half8x8` MMA for `M = 5..16` and threadgroup-cached scalar unpack for `M = 2..4` on attention projections, and runs a dedicated low-register `M = 1` 3-bit MoE kernel (`8.10 ms -> 7.04 ms`) plus a 2-bucket (`cnt == 1` low-register + `cnt >= 2` threadgroup-cached `shX`) expert-coalesced 3-bit MoE pipeline for `M = 2..16`.
- **Static preallocated KV/conv caches with refcount-1 `mx.slice_update` donation and `mx.compile`.** Eliminates per-step KV copies in both the target model (`2.91 ms -> 0.92 ms`) and the DSpark drafter, and skips `lm_head` on intermediate prefill chunks.
- **Native 4-bit MLX DSpark + n-gram suffix speculative decoding.** Loads `dspark-Inkling-2-Mini-Q8_0.gguf` into MLX at 4 bits (~208 MB extra RAM), compiles the 3-layer drafter and Markov RNN, overlaps `inject_taps` with `mx.async_eval` (`16 ms -> 4 ms`), calibrates the verify `cost_table` during warmup for expected-throughput DP draft-length selection, and applies exponential backoff on high-entropy prose.

### Speed and fidelity on `loopy-macmini` (M4 Pro VM, 16 GB)

Both columns start from the `Inkling-2-Mini-Base-3bit-mlx` build on `loopy-macmini`, but they do not run the same weights. The stock column is `mlx_lm` with 8-bit attention, measured before the expert scales and biases were re-stored as `bfloat16`. Its numbers come from `results/verify.json`. The fast column re-quantizes attention projections to 6 bits with `--attn-bits 6` and keeps the 6-bit `lm_head`. The fast-runner numbers were read off the box and typed in here. Their raw output is not in the repo.

Stock `mlx_lm` has no drafter, so the speculative rows compare against its plain decode at the nearest context length. It has no batch run, so the two batch rows carry no ratio.

| Workload | Stock `mlx_lm`, 8-bit attention | Fast MLX runner | Speedup | Peak wired |
|---|---:|---:|---:|---:|
| Plain decode, short | 20.55 tok/s | 58.1 tok/s | 2.83x | 11.89 GiB |
| Plain decode, 512 ctx | 20.33 tok/s | 54.4 tok/s | 2.68x | 11.66 GiB |
| Plain decode, 2048 ctx | 19.81 tok/s | 49.7 tok/s | 2.51x | 11.67 GiB |
| Speculative decode, factual | 20.55 tok/s plain | 66.2 tok/s | 3.22x | 12.09 GiB |
| Speculative decode, `eval_neutral` prose (512 ctx) | 20.33 tok/s plain | 60.2 tok/s | 2.96x | 11.92 GiB |
| Speculative decode, Python code | 20.55 tok/s plain | 75.8 tok/s | 3.69x | 12.00 GiB |
| Speculative decode, RAG copy | 20.55 tok/s plain | 102.8 tok/s | 5.00x | 11.93 GiB |
| Prefill, 512 tokens (`step=256`) | 285 tok/s | 364 tok/s | 1.28x | 11.66 GiB |
| Prefill, 2048 tokens (`step=256`) | 298 tok/s | 353 tok/s | 1.18x | 11.66 GiB |
| 8 users at once (distinct prompts) | not run | 136.6 agg tok/s | n/a | 12.07 GiB |
| 16 users at once (distinct prompts) | not run | 149.1 agg tok/s | n/a | 12.54 GiB |

Fidelity on the same 4 `eval_neutral` chunks (8,188 tokens) against the original checkpoint (`PPL = 4.9175`). The stock row is `results/fidelity.json`. The `fast_model.py` rows have no raw output in the repo.

| Configuration | KL | PPL | Top-1 |
|---|---:|---:|---:|
| Stock `mlx_lm` (8-bit attn) | 0.04074 | 5.0259 | 92.24% |
| `fast_model.py` (8-bit attn, int8 msg gates) | 0.04096 | 5.0307 | 92.01% |
| `fast_model.py` (`--attn-bits 6`, int8 msg gates) | 0.04159 | 5.0312 | 91.98% |
| Optional `--lm-head-bits 4` (`gs=64` on 8-bit attn) | 0.04370 | 5.0431 | 91.76% |

Passing `--lm-head-bits 4` adds another 1 to 2.5 tok/s (`58.9` to `59.3 tok/s` plain, `68.8 tok/s` factual, `76.7 tok/s` Python code, `103.6 tok/s` RAG copy) for `+0.0030` KL. Quantizing `gate_proj` and `o_proj` to 4 bits was rejected (`KL = 0.0626`, `+0.021` loss).

Why single-user plain decode plateaus near 58 tok/s on this box: raw `uint4` reads on the expert buffers measure `248` to `256 GB/s`, and one token reads `2.70 GB` of active weights (`1.24 GB` 3-bit experts, `1.03 GB` 6-bit attention, `0.38 GB` 6-bit head, `0.06 GB` int8 loop gates). That sets a DRAM-read ceiling near `92 tok/s`, and at `58.1 tok/s` (`17.2 ms/tok`, `157 GB/s` effective including graph overhead and tiny-matrix dispatch) plain decode is largely memory-bound. In speculative decode, verifying 6 to 8 tokens touches 25 to 31 unique experts per layer (`~4 to 5 GB` of active weights), so RAG copy breaks `100 tok/s` when mean accepted length reaches `7.1`, while lower-acceptance prose stays near `60 tok/s`.

### Commands

```bash
# Kernel unit tests
PYTHONPATH=scripts/inkling2_base_mlx ~/mlxenv/bin/python scripts/inkling2_base_mlx/fast_kernels.py

# Plain decode, prefill, and distinct-prompt batching
PYTHONPATH=scripts/inkling2_base_mlx ~/mlxenv/bin/python scripts/inkling2_base_mlx/fast_model.py --attn-bits 6 --batch 16

# Native MLX DSpark + suffix speculative decoding
PYTHONPATH=scripts/inkling2_base_mlx ~/mlxenv/bin/python scripts/inkling2_base_mlx/fast_dspark.py --attn-bits 6 --max-draft 7
```
