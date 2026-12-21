# Qwen4-35B-A3B technical specification for Loopy (Rust + CUDA)

This document specifies the exact architecture, GGUF schema, tensor layout, forward-pass mathematics, tokenizer rules, memory placement, and Loopy codebase integration plan for **Qwen4-35B-A3B** (`general.architecture = "qwen4exp"`). Every formula and constant below is verified directly against `ggml-org/llama.cpp` (`src/models/qwen4exp.cpp`, `src/models/delta-net-base.cpp`, `src/llama-memory-hybrid-idx.cpp`, `src/llama-graph.cpp`, `src/llama-vocab.cpp`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/gated_delta_net.cu`) and against live GGUF file headers on HuggingFace so the Rust + CUDA implementation achieves 100% greedy token parity with `llama.cpp` and maximizes decode throughput on an NVIDIA RTX 5090 (32 GB / 31.84 GiB VRAM).

---

## 1. HuggingFace GGUF inventory, Ollama status, and 5090 target

### Base model and Ollama support

- **Base HuggingFace repo**: `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, `model_type = "qwen4_moe"`, Apache-2.0, `vocab_size = 248320`, 1,048,576 native context).
- **Ollama support**: Live as `ollama run qwen4:35b-a3b`. Its registry manifest (`registry.ollama.ai/v2/library/qwen4/manifests/35b-a3b`) serves `qwen4-35b-a3b-q4_K_M.gguf` (36.08 GB / 33.60 GiB) plus `mmproj-qwen4-35b-a3b-bf16.gguf` (903 MB) using `runner: "llamacpp"` (`llama.cpp` b12973).

### Verified HuggingFace GGUF repositories and files

All sizes and tensor breakdowns below were inspected directly from the HuggingFace API and GGUF headers (using HTTP Range reads).

| Repo | Quant / file(s) | Shards | Total size | Trunk VRAM | MTP (`blk.40`) | PLE (`per_layer_token_embd`) | Built-in MTP? |
|---|---|---:|---:|---:|---:|---:|---|
| `bartowski/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q4_K_M.gguf` | 1 | 34.746 GiB (37.31 GB) | **21.169 GiB** | **0.453 GiB** | 13.113 GiB (`Q5_0`) | Yes (`block_count=41`) |
| `bartowski/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q4_0.gguf` | 1 | 29.962 GiB (32.17 GB) | **18.769 GiB** | **0.453 GiB** | 10.729 GiB (`Q4_0`) | Yes (`block_count=41`) |
| `bartowski/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q4_K_S.gguf` | 1 | 33.336 GiB (35.79 GB) | ~19.7 GiB | 0.453 GiB | ~13.1 GiB | Yes |
| `bartowski/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q4_K_L.gguf` | 1 | 36.349 GiB (39.03 GB) | ~22.8 GiB | 0.453 GiB | ~13.1 GiB | Yes |
| `bartowski/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-IQ4_XS.gguf` | 1 | 30.014 GiB (32.23 GB) | ~18.8 GiB | 0.453 GiB | ~10.7 GiB | Yes |
| `bartowski/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q5_K_M.gguf` | 1 | 40.186 GiB (43.15 GB) | ~26.6 GiB | 0.453 GiB | ~13.1 GiB | Yes |
| `ggml-org/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q4_K_M-0000{1..3}-of-00003.gguf` | 3 | 30.638 GiB (32.90 GB) | 19.899 GiB | None | 10.729 GiB (`IQ4_NL`) | No (`block_count=40`; sidecars `mtp-*-{Q4_0,Q8_0,BF16}.gguf`: 0.996 / 1.869 / 3.505 GiB) |
| `ggml-org/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q4_K-0000{1..3}-of-00003.gguf` | 3 | 30.638 GiB (32.90 GB) | 19.899 GiB | None | 10.729 GiB (`IQ4_NL`) | No (identical shard sizes to `Q4_K_M`) |
| `ggml-org/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q8_0-0000{1..3}-of-00003.gguf` | 3 | 45.638 GiB (49.00 GB) | ~34.9 GiB | None | 10.729 GiB | No (exceeds 32 GB VRAM) |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` | 2 | 32.768 GiB (35.18 GB) | 21.476 GiB | 0.553 GiB | 10.729 GiB (`IQ4_NL`) | Yes (`IQ4_XS`+`Q4_K`+`Q5_K`+`Q6_K`+`Q8_0`) |
| `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` | 2 | 33.750 GiB (36.24 GB) | 22.458 GiB | 0.553 GiB | 10.729 GiB (`IQ4_NL`) | Yes (`IQ4_NL`+`Q4_K`+`Q5_K`+`Q6_K`+`Q8_0`) |

### Recommended target GGUF for RTX 5090 (32 GB VRAM)

1. **Primary benchmark target**: `bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf` (34.746 GiB single file).
   - **Single file**: loads directly with `loopy-gguf`'s existing single-file `mmap` loader (no multi-shard stitching required for bring-up).
   - **Built-in MTP**: includes `blk.40.*` (`0.453 GiB`, `Q4_0` + `BF16`/`F32`) in the same file for speculative decoding.
   - **Fits RTX 5090 with 10+ GiB headroom**: `21.169 GiB` trunk + `0.453 GiB` MTP = **`21.622 GiB`** resident in GPU VRAM. The `13.113 GiB` PLE table stays mmap'd on host CPU RAM.
   - **Clean GPU quant set**: every GPU weight is one of `Q4_K`, `Q6_K`, `Q8_0`, `Q4_0` (MTP only), `BF16`, `F16` (1 conv tensor), or `F32`. No `IQ4_NL`, `IQ4_XS`, `Q4_1`, `Q5_0`, or `Q5_K` kernels are needed on GPU. Only CPU row dequantization needs `Q5_0` for PLE gather.
   - **Apples-to-apples comparison**: matches the `Q4_K_M` quant used by `ollama run qwen4:35b-a3b` and standard `llama.cpp` benchmarks.
2. **Optional fast-bring-up / peak-tok/s secondary target**: `bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_0.gguf` (29.962 GiB single file; `18.769 GiB` trunk + `0.453 GiB` MTP = `19.222 GiB` VRAM; `10.729 GiB` `Q4_0` PLE on host mmap). Uses `Q4_0`, `Q4_1`, `Q5_0`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`.

### PLE table memory placement (`llama.cpp` vs Loopy)

`per_layer_token_embd.weight` has shape `[128, 160_003_584]` (`20.48B` parameters): `10.729 GiB` in `Q4_0`/`IQ4_NL` or `13.113 GiB` in `Q5_0`.

- In `llama.cpp`, `per_layer_token_embd.weight` is created with `TENSOR_READ_LAZY`. It is never uploaded to GPU VRAM; it stays backed by the host `mmap()` of the GGUF file, and `llm_graph_input_qwen4exp_ple::set_input()` calls `llama_prefetch_rows()` before CPU `ggml_get_rows`.
- Per decoded token, PLE hashes only **16 rows of 128 elements**: `16 * 72 = 1,152 bytes` (`Q4_0`) or `16 * 88 = 1,408 bytes` (`Q5_0`).
- **Loopy design**: keep `per_layer_token_embd.weight` mmap'd on host memory via `GgufFile`. On every token, compute the 16 row indices on CPU, dequantize those 16 rows directly into a pinned `2048`-element `f32` staging buffer (`8 KiB`), and `cudaMemcpyAsync` that `8 KiB` vector to GPU (overlapped with layer 0 execution, since PLE is only consumed at the start of layer `il = 1`!). Total PLE lookup + H2D latency is under 3 microseconds when resident in host page cache, while saving 11 to 13 GiB of GPU VRAM.

---

## 2. GGUF metadata schema (`qwen4exp`)

Exact metadata keys read by `llama_model_qwen4exp::load_arch_hparams` (`src/models/qwen4exp.cpp`) and observed in both `bartowski/Qwen4-35B-A3B-Q4_K_M.gguf` and `ggml-org/Qwen4-35B-A3B-Q4_K_M`:

| GGUF key | Type | Qwen4-35B-A3B value | Meaning / notes |
|---|---|---|---|
| `general.architecture` | string | `"qwen4exp"` | Architecture prefix `%s` |
| `qwen4exp.block_count` | u32 | `41` (with MTP) or `40` (no MTP) | `n_layer_all`. Trunk layers `n_layer = block_count - nextn_predict_layers = 40` |
| `qwen4exp.nextn_predict_layers` | u32 | `1` (optional, default `0`) | Built-in MTP layer count (`blk.40.*`) |
| `qwen4exp.context_length` | u32 | `1048576` | Native 1M context |
| `qwen4exp.embedding_length` | u32 | `2048` | `n_embd` (single stream width) |
| `qwen4exp.attention.head_count` | u32 | `16` | QSA query head count (`n_head`) |
| `qwen4exp.attention.head_count_kv` | u32 | `2` | QSA KV head count (`n_head_kv`, GQA 8:1) |
| `qwen4exp.attention.key_length` | u32 | `256` | `head_dim` (K) |
| `qwen4exp.attention.value_length` | u32 | `256` | `head_dim` (V, must equal K) |
| `qwen4exp.attention.layer_norm_rms_epsilon` | f32 | `1e-6` | `f_norm_rms_eps` (used by all RMSNorms and GDN L2 norm) |
| `qwen4exp.attention.recurrent_layers` | bool[N] | `[T,T,T,F, ..., T,T,T,F(,F)]` | `true` = Gated DeltaNet, `false` = QSA full attention. Fallback if absent: `(i < n_layer) && ((i + 1) % full_attention_interval != 0)` |
| `qwen4exp.full_attention_interval` | u32 | `4` | Every 4th trunk layer (`3, 7, 11, ..., 39`) is QSA |
| `qwen4exp.rope.dimension_count` | u32 | `64` | Partial RoPE (`0.25 * 256 = 64`; first 64 dims rotated) |
| `qwen4exp.rope.freq_base` | f32 | `10000000.0` | RoPE theta = `1e7` |
| `qwen4exp.rope.dimension_sections` | i32[4] | `[11, 11, 10, 0]` | IMRoPE section counts (`11 + 11 + 10 = 32` pairs = 64 dims) |
| `qwen4exp.expert_count` | u32 | `256` | Routed experts (`n_expert`) |
| `qwen4exp.expert_used_count` | u32 | `8` | Active routed experts per token (`n_expert_used`) |
| `qwen4exp.expert_feed_forward_length` | u32 | `512` | Per-expert SwiGLU intermediate dim (`n_ff_exp`) |
| `qwen4exp.expert_shared_feed_forward_length` | u32 | `512` | Shared-expert SwiGLU intermediate dim (`n_ff_shexp`) |
| `qwen4exp.ssm.conv_kernel` | u32 | `4` | GDN depthwise causal conv kernel (`ssm_d_conv`) |
| `qwen4exp.ssm.state_size` | u32 | `128` | GDN per-head key/value dim (`head_k_dim = head_v_dim = 128`) |
| `qwen4exp.ssm.group_count` | u32 | `16` | GDN key/query head count (`num_k_heads = 16`) |
| `qwen4exp.ssm.time_step_rank` | u32 | `32` | GDN value/state head count (`num_v_heads = 32`) |
| `qwen4exp.ssm.inner_size` | u32 | `4096` | `head_v_dim * num_v_heads = 128 * 32 = 4096` |
| `qwen4exp.hyper_connection.count` | u32 | `4` | Parallel residual streams (`hc = 4`, `hc_dim = 8192`) |
| `qwen4exp.hyper_connection.low_rank` | u32 | `256` | HC gate bottleneck rank (`hc_lr = 256`) |
| `qwen4exp.attention.indexer.head_count` | u32 | `4` | QSA indexer query heads (`indexer_n_head = 4`) |
| `qwen4exp.attention.indexer.key_length` | u32 | `128` | QSA indexer head dim (`indexer_head_size = 128`, 1 KV head) |
| `qwen4exp.attention.indexer.top_k` | u32 | `2048` | QSA sparse token budget (`indexer_top_k = 2048`, = 512 blocks of 4) |
| `qwen4exp.attention.compress_ratios` | u32[N] | `[0,0,0,4, ..., 0,0,0,4(,4)]` | `4` on QSA layers (and MTP layer 40), `0` on GDN layers |
| `qwen4exp.ple.layers` | u32[] | `[1]` | **0-indexed** layer list where PLE runs (HF `ple_layer_ids: [2]` converts to `[1]`) |
| `qwen4exp.ple.ngram_size` | u32 | `3` | Max n-gram length (hashes 2-grams and 3-grams; also PLE conv dilation) |
| `qwen4exp.ple.heads_per_ngram` | u32 | `8` | Heads per n-gram order (`ple_n_heads = (3 - 1) * 8 = 16`) |
| `qwen4exp.ple.conv_kernel` | u32 | `4` | PLE dilated causal conv kernel size |
| `qwen4exp.ple.eos_token_id` | u32 | `248044` | `<|endoftext|>` token id that resets the n-gram window |
| `qwen4exp.ple.image_token_id` | u32 | `248056` | `<|image_pad|>` stand-in token id for non-token embd slots (optional, fallback `ple_eos_token_id`) |
| `qwen4exp.embedding_length_per_layer_input` | u32 | `128` | Per-head PLE table width (`ple_head_dim = 128`; `16 * 128 = 2048`) |
| `qwen4exp.ple.layer_multipliers` | u64[3] | `[23703573157769, 20109073645365, 8052911324071]` | Multiplicative XOR hash constants |
| `qwen4exp.ple.head_offsets` | u64[16] | `[0, 10000019, 20000098, ..., 150002747]` | Row offset in `per_layer_token_embd.weight` per head |
| `qwen4exp.ple.head_vocab_sizes` | u64[16] | `[10000019, 10000079, ..., 10000339]` | Prime modulus per head |
| `general.sampling.{temp,top_k,top_p}` | f32/u32 | `temp=1.0`, `top_k=20`, `top_p=0.95` | Recommended sampling defaults |

Note: `qwen4exp` does **not** set `expert_weights_scale` (defaults to `0.0`, meaning no extra scaling), does **not** have `output_norm.weight` (replaced by `output_hc_*`), and does **not** use logit softcapping.

---

## 3. Complete tensor inventory, shapes, and quant types

GGUF shapes are listed in GGML column-major order `[ne0, ne1, ...]` where `ne0` is the contiguous inner (dot-product / input) dimension for 2D/3D matrix weights `[in_dim, out_dim]` (or `[in_dim, out_dim, n_expert]` for 3D expert stacks).

### Global tensors

| Tensor name | GGML dims | `bartowski Q4_K_M` type | `bartowski Q4_0` type | Notes |
|---|---|---|---|---|
| `token_embd.weight` | `[2048, 248320]` | `Q8_0` | `Q4_0` | Shared by trunk and MTP |
| `per_layer_token_embd.weight` | `[128, 160003584]` | `Q5_0` (13.11 GiB) | `Q4_0` (10.73 GiB) | Host mmap only; optional `per_layer_token_embd.scale` (`[1]`, `F32`) for FP8 |
| `output_hc_norm.weight` | `[8192]` | `F32` | `F32` | Reshaped to `[2048, 4]` |
| `output_hc_down.weight` | `[8192, 256]` | `BF16` | `BF16` | Final HC gate down-proj |
| `output_hc_up.weight` | `[256, 8192]` | `BF16` | `BF16` | Final HC gate up-proj |
| `output.weight` | `[2048, 248320]` | `Q8_0` | `Q6_K` | Untied LM head (fallback `token_embd.weight` if absent) |

### Common per-layer tensors (all 40 trunk layers `blk.0..39` and MTP `blk.40`)

| Tensor name | GGML dims | `Q4_K_M` (trunk / MTP) | `Q4_0` (trunk / MTP) | Notes |
|---|---|---|---|---|
| `blk.L.hc_attn_norm.weight` | `[8192]` | `F32` | `F32` | Reshaped to `[2048, 4]` |
| `blk.L.hc_attn_down_inject.weight` | `[8192, 260]` | `Q8_0` / `Q4_0` | `Q4_0` | Merged `[down(256) \| inject(4)]`; fallback separate `hc_attn_down` `[8192,256]` + `hc_attn_inject` `[8192,4]` |
| `blk.L.hc_attn_up.weight` | `[256, 8192]` | `Q8_0` / `Q4_0` | `Q4_0` | HC attention gate up-proj |
| `blk.L.hc_ffn_norm.weight` | `[8192]` | `F32` | `F32` | Reshaped to `[2048, 4]` |
| `blk.L.hc_ffn_down_inject.weight` | `[8192, 260]` | `Q8_0` / `Q4_0` | `Q4_0` (36), `Q4_1` (5) | Merged `[down(256) \| inject(4)]` |
| `blk.L.hc_ffn_up.weight` | `[256, 8192]` | `Q8_0` / `Q4_0` | `Q4_0` | HC FFN gate up-proj |
| `blk.L.ffn_gate_inp.weight` | `[2048, 256]` | `F32` | `F32` | MoE router logits |
| `blk.L.ffn_gate_exps.weight` | `[2048, 512, 256]` | `Q4_K` (39), `Q6_K` (1) / `Q4_0` | `Q4_0` | Routed expert gate projections (may also appear merged as `ffn_gate_up_exps` `[2048, 1024, 256]`) |
| `blk.L.ffn_up_exps.weight` | `[2048, 512, 256]` | `Q4_K` (29), `Q6_K` (10), `Q8_0` (1) / `Q4_0` | `Q4_0` | Routed expert up projections |
| `blk.L.ffn_down_exps.weight` | `[512, 2048, 256]` | `Q4_K` (32), `Q6_K` (7), `Q8_0` (1) / `Q4_0` | `Q4_0` (36), `Q4_1` (5) | Routed expert down projections |
| `blk.L.ffn_gate_inp_shexp.weight` | `[2048]` | `F32` | `F32` | Shared expert scalar sigmoid gate |
| `blk.L.ffn_gate_shexp.weight` | `[2048, 512]` | `Q8_0` / `Q4_0` | `Q8_0` (20), `Q5_0` (20) / `Q4_0` | Shared expert gate |
| `blk.L.ffn_up_shexp.weight` | `[2048, 512]` | `Q8_0` / `Q4_0` | `Q8_0` (20), `Q5_0` (20) / `Q4_0` | Shared expert up |
| `blk.L.ffn_down_shexp.weight` | `[512, 2048]` | `Q8_0` / `Q4_0` | `Q8_0` (20), `Q5_0` (20) / `Q4_0` | Shared expert down |

### Gated DeltaNet layer tensors (`blk.L` where `L % 4 != 3`, 30 layers)

| Tensor name | GGML dims | `Q4_K_M` type | `Q4_0` type | Notes |
|---|---|---|---|---|
| `blk.L.attn_qkv_gate.weight` | `[2048, 12288]` | `Q8_0` | `Q4_0` | Merged `[q(2048) \| k(2048) \| v(4096) \| z(4096)]`; fallback `attn_qkv` `[2048,8192]` + `attn_gate` `[2048,4096]` |
| `blk.L.ssm_beta_alpha.weight` | `[2048, 64]` | `F32` | `Q4_0` | Merged `[beta(32) \| alpha(32)]`; fallback `ssm_beta` `[2048,32]` + `ssm_alpha` `[2048,32]` |
| `blk.L.ssm_conv1d.weight` | `[4, 8192]` | `F32` | `F32` | Depthwise causal conv1d weights |
| `blk.L.ssm_dt.bias` | `[32]` | `F32` | `F32` | Added to `alpha` before softplus |
| `blk.L.ssm_a` | `[32]` | `F32` | `F32` | Pre-negated `-exp(A_log)` (< 0) |
| `blk.L.ssm_norm.weight` | `[128]` | `F32` | `F32` | Per-V-head output RMSNorm gamma |
| `blk.L.ssm_out.weight` | `[4096, 2048]` | `Q8_0` | `Q8_0` (14), `Q4_0` (16) | Output projection |

### PLE fusion tensors (ONLY `blk.1`, since `qwen4exp.ple.layers = [1]`)

| Tensor name | GGML dims | `Q4_K_M` type | `Q4_0` type | Notes |
|---|---|---|---|---|
| `blk.1.ple_key.weight` | `[2048, 8192]` | `Q8_0` | `Q4_0` | Projects `ple_emb` -> 4-stream key |
| `blk.1.ple_value.weight` | `[2048, 2048]` | `Q8_0` | `Q4_0` | Projects `ple_emb` -> shared value |
| `blk.1.ple_norm_key.weight` | `[8192]` | `F32` | `F32` | Reshaped `[2048, 4]` |
| `blk.1.ple_norm_query.weight` | `[8192]` | `F32` | `F32` | Reshaped `[2048, 4]` |
| `blk.1.ple_norm_conv.weight` | `[8192]` | `F32` | `F32` | Reshaped `[2048, 4]` |
| `blk.1.ple_conv1d.weight` | `[4, 8192]` | `F16` | `F16` | **Note `F16`!** Reshaped `[4, 1, 8192]` |

### QSA Full Attention layer tensors (`blk.L` where `L % 4 == 3`, 10 trunk layers + MTP `blk.40`)

| Tensor name | GGML dims | `Q4_K_M` (trunk / MTP) | `Q4_0` (trunk / MTP) | Notes |
|---|---|---|---|---|
| `blk.L.attn_q.weight` | `[2048, 8192]` | `Q8_0` / `Q4_0` | `Q6_K` (4), `Q4_0` (7) | Interleaved per head: `[q_h(256) \| gate_h(256)]` for `h=0..15` |
| `blk.L.attn_k.weight` | `[2048, 512]` | `Q8_0` / `Q4_0` | `Q8_0` / `Q4_0` | 2 KV heads x 256 |
| `blk.L.attn_v.weight` | `[2048, 512]` | `Q8_0` / `Q4_0` | `Q8_0` / `Q4_0` | 2 KV heads x 256 |
| `blk.L.attn_q_norm.weight` | `[256]` | `F32` | `F32` | Per-head Q RMSNorm |
| `blk.L.attn_k_norm.weight` | `[256]` | `F32` | `F32` | Per-head K RMSNorm |
| `blk.L.attn_output.weight` | `[4096, 2048]` | `Q8_0` / `Q4_0` | `Q4_0` | O-proj |
| `blk.L.indexer.q_proj.weight` | `[2048, 512]` | `BF16` | `BF16` | 4 indexer Q heads x 128 |
| `blk.L.indexer.k_proj.weight` | `[2048, 128]` | `BF16` | `BF16` | 1 indexer K head x 128 |
| `blk.L.indexer.q_norm.weight` | `[128]` | `F32` | `F32` | Indexer Q RMSNorm |
| `blk.L.indexer.k_norm.weight` | `[128]` | `F32` | `F32` | Indexer pooled-K RMSNorm |

### Built-in MTP extra tensors (`blk.40` only, when `nextn_predict_layers == 1`)

| Tensor name | GGML dims | `Q4_K_M` / `Q4_0` type | Notes |
|---|---|---|---|
| `blk.40.nextn.enorm.weight` | `[2048]` | `F32` | RMSNorm on next-token embedding |
| `blk.40.nextn.hnorm.weight` | `[8192]` | `F32` | Reshaped `[2048, 4]` grouped RMSNorm on trunk `h` |
| `blk.40.nextn.eh_proj.weight` | `[4096, 2048]` | `Q4_0` | Projects `[enorm(e) ; hnorm(h)_s]` per stream `s=0..3` |
| `blk.40.nextn.hc_head_norm.weight` | `[8192]` | `F32` | Reshaped `[2048, 4]` MTP head HC norm |
| `blk.40.nextn.hc_head_down.weight` | `[8192, 256]` | `Q4_0` | MTP head HC down-proj |
| `blk.40.nextn.hc_head_up.weight` | `[256, 8192]` | `Q4_0` | MTP head HC up-proj |

---

## 4. Exact forward pass (verbatim `llama.cpp` math)

All RMSNorm weights in GGUF already have `(1 + w)` folded in by the converter. Every RMSNorm uses:

```text
RMSNorm(x, w, eps=1e-6)[i] = (x[i] / sqrt((1 / D) * sum_{j=0..D-1} x[j]^2 + eps)) * w[i]
```

Grouped RMSNorm over a 4-stream tensor `X[D, hc, T]` (`D = 2048`, `hc = 4`) with weight `W[D, hc]` applies independent `D`-dimensional RMSNorm to each stream `s in 0..4` and scales by `W[:, s]`.

### 4.1 Token embedding and Hyper-Connection stream initialization

Given input token IDs `tok[0..T]`:

1. Gather `inpL[:, t] = token_embd.weight[:, tok[t]]` (`[2048, T]`). There is **no** `sqrt(n_embd)` scaling (unlike Gemma).
2. Replicate identically across the `hc = 4` residual streams:
   ```text
   res_hc[d, s, t] = inpL[d, t]    for d in 0..2048, s in 0..4, t in 0..T
   ```

### 4.2 PLE n-gram hashing and lookup (host CPU)

Run once per forward pass (for all tokens in the batch) using the sequence's historical tokens:

- Constants: `ngram_size = 3`, `heads_per_ngram = 8`, `n_heads = 16`, `eos = 248044`, `m = [23703573157769, 20109073645365, 8052911324071]`.
- For each token at sequence position `p` with token ID `t_cur = tok[p]`:
  1. `ctx[0] = t_cur` (an EOS at `p` itself does **not** cut its own context).
  2. Set `cut = false`. For `s = 1, 2`:
     - Let `prev_tok` be the token at sequence position `p - s` (or `-1` if `p < s`).
     - `cut = cut || (prev_tok < 0) || (prev_tok == eos)`
     - `ctx[s] = cut ? eos : prev_tok`
  3. Compute wrapping `uint64_t` hashes:
     ```text
     mixed_2 = (u64(ctx[0]) *% m[0]) ^ (u64(ctx[1]) *% m[1])
     mixed_3 = mixed_2 ^ (u64(ctx[2]) *% m[2])
     ```
  4. Map to 16 table row indices (`i32`):
     ```text
     for g in 0..8:
         row[g]     = (mixed_2 % head_vocab_sizes[g])     + head_offsets[g]
         row[8 + g] = (mixed_3 % head_vocab_sizes[8 + g]) + head_offsets[8 + g]
     ```
  5. Gather and dequantize the 16 rows of 128 floats from `per_layer_token_embd.weight` (applying `per_layer_token_embd.scale` if present), and concatenate head-slowest into `ple_emb[:, t]` of shape `[2048, T]` where head `h` occupies `[h*128 .. (h+1)*128]`.

### 4.3 PLE fusion block (ONLY at the start of layer `il = 1`, before `hc_attn_mix`)

Inputs: `ple_emb [2048, T]` and `res_hc [2048, 4, T]`.

1. Projections:
   - `key = blk.1.ple_key.weight @ ple_emb` -> `[8192, T]`
   - `value = blk.1.ple_value.weight @ ple_emb` -> `[2048, T]`
2. Grouped RMSNorm (`eps = 1e-6`):
   - `key = GroupedRMSNorm(reshape(key, [2048, 4, T]), blk.1.ple_norm_key)`
   - `query = GroupedRMSNorm(res_hc, blk.1.ple_norm_query)`
3. Signed-sqrt sigmoid gate per stream `s in 0..4`:
   ```text
   dot[s, t]  = (1 / sqrt(2048)) * sum_{d=0..2047} key[d, s, t] * query[d, s, t]
   sgn(x)     = +1.0 if x > 0.0, -1.0 if x < 0.0, 0.0 if x == 0.0
   gate[s, t] = sigmoid(sgn(dot[s, t]) * sqrt(max(|dot[s, t]|, 1e-6)))
   ```
4. Broadcast `value` across all 4 streams and gate:
   ```text
   gated[d, s, t] = value[d, t] * gate[s, t]    // [2048, 4, T]
   ```
5. Pre-conv grouped RMSNorm:
   ```text
   normed = reshape(GroupedRMSNorm(gated, blk.1.ple_norm_conv), [8192, T])
   ```
6. Dilated causal depthwise conv1d (`kern = 4`, `dil = 3`, `hist = (4 - 1) * 3 = 9` slots, zero-initialized state `ple_conv_state[9, 8192]`):
   - Form `padded[0..9+T, c] = concat(ple_conv_state[0..9, c], normed[c, 0..T])` (index 0 is oldest `t - 9`, index 8 is `t - 1`).
   - Store the last 9 entries `padded[T..T+9, c]` back into `ple_conv_state`.
   - Convolve with `w = blk.1.ple_conv1d.weight` (`[4, 8192]`, `F16` cast to `f32`):
     ```text
     conv_raw[c, t] = sum_{k=0..3} w[k, c] * padded[t + k * 3, c]
     conv_out[c, t] = SiLU(conv_raw[c, t])
     ```
     (Tap `k=0` reads `t - 9`, `k=1` reads `t - 6`, `k=2` reads `t - 3`, `k=3` reads `t`.)
7. Residual add:
   ```text
   res_hc = res_hc + gated + reshape(conv_out, [2048, 4, T])
   ```

### 4.4 Hyper-Connection pre-mix and post-combine (twice per layer + final head)

**Pre-mix (`build_hc_mix`)** collapses `res_hc [2048, 4, T]` into `cur [2048, T]` and optional `inject [4, T]`:

```text
xn     = reshape(GroupedRMSNorm(res_hc, w_norm, eps=1e-6), [8192, T])
lo     = SiLU((1 / 4.0) * (W_down @ xn))                     // [256, T]
inject = (1 / 4.0) * (W_inject @ xn)                         // [4, T] (omitted on final head)
gate   = W_up @ lo                                           // [8192, T]
cur[d, t] = (1 / 4.0) * sum_{s=0..3} xn[d + 2048*s, t] * sigmoid(gate[d + 2048*s, t])
```

When the GGUF has the merged `hc_*_down_inject.weight` (`[8192, 260]`), compute one matmul `lo_inject = (1 / 4.0) * (W_down_inject @ xn)`, then slice `lo = SiLU(lo_inject[0..256, :])` and `inject = lo_inject[256..260, :]`.

**Post-combine (`build_hc_combine`)** scatters `block_out [2048, T]` back into `res_hc [2048, 4, T]`:

```text
w[s, t] = 2.0 * sigmoid(inject[s, t])                        // [4, T], centered on 1.0
res_hc[d, s, t] = res_hc[d, s, t] + w[s, t] * block_out[d, t]
```

Note: `llama.cpp` uses identity stream mixing (`comb == nullptr`), so each stream keeps its own residual without cross-stream matrix mixing on post-combine.

### 4.5 Gated DeltaNet layer (`il % 4 != 3`, 30 trunk layers)

Dimensions: `head_k_dim = head_v_dim = 128`, `H_k = 16`, `H_v = 32`, `key_dim = 2048`, `value_dim = 4096`, `conv_channels = 8192`, `d_conv = 4` (history = 3 rows).
Recurrent state per layer (zero-initialized):
- `conv_state`: `[3, 8192]` f32 (`96 KiB` / layer; `2.8 MiB` total across 30 layers).
- `ssm_state`: `[128, 128, 32]` f32 (`2 MiB` / layer; `60 MiB` total across 30 layers).

Step-by-step forward pass given `cur [2048, T]` from `hc_attn_mix`:

1. **QKV + Z projection**:
   - Single merged matmul `qkvz = blk.L.attn_qkv_gate.weight @ cur` (`[12288, T]`), split into `qkv_mixed = qkvz[0..8192, :]` and `z = qkvz[8192..12288, :]` (or separate `attn_qkv` and `attn_gate`).
2. **Beta and decay gate `g`**:
   - Merged matmul `ba = blk.L.ssm_beta_alpha.weight @ cur` (`[64, T]`), split into `beta_raw = ba[0..32, :]` and `alpha_raw = ba[32..64, :]`.
   - `beta[h, t] = sigmoid(beta_raw[h, t])`
   - `g[h, t] = softplus(alpha_raw[h, t] + ssm_dt.bias[h]) * ssm_a[h]`
     where `softplus(x) = ln(1 + exp(x))` (for large `x > 20`, `x`) and `ssm_a[h] = -exp(A_log[h]) < 0`, so `g[h, t] <= 0`.
3. **Causal depthwise conv1d + SiLU**:
   - `padded[0..3+T, c] = concat(conv_state[0..3, c], qkv_mixed[c, 0..T])`.
   - Update `conv_state[0..3, c] = padded[T..T+3, c]`.
   - `conv_out[c, t] = SiLU(sum_{k=0..3} ssm_conv1d.weight[k, c] * padded[t + k, c])`.
   - Split along channel axis:
     - `q_conv`: channels `0..2048` -> reshape `[128, 16, T]`
     - `k_conv`: channels `2048..4096` -> reshape `[128, 16, T]`
     - `v_conv`: channels `4096..8192` -> reshape `[128, 32, T]`
4. **L2 normalization on Q and K** (`build_gdn_l2_norm`, **not** RMSNorm):
   ```text
   q_norm[:, h, t] = q_conv[:, h, t] / sqrt(sum_{i=0..127} q_conv[i, h, t]^2 + 1e-6)
   k_norm[:, h, t] = k_conv[:, h, t] / sqrt(sum_{i=0..127} k_conv[i, h, t]^2 + 1e-6)
   ```
   (In `llama.cpp`, `ggml_scale(ggml_rms_norm(x, eps / 128), 1 / sqrt(128))` computes this exact L2 norm.)
5. **Gated DeltaNet recurrence** (single-token decode AND multi-token exact semantics):
   - **CRITICAL head mapping**: V-head `h in 0..32` pairs with K/Q-head **`hk = h % 16`** (`iv1 % neq1` in `ggml_compute_forward_gated_delta_net` and `fastmodulo(h_idx, neqk1_magic)` in `gated_delta_net.cu`, modulo 16, NOT `h / 2`!).
   - State `S_h` has shape `[128, 128]` (`S_h[i, j]` where `i` indexes key dim and `j` indexes value dim; stored transposed `M[j][i] = S[i][j]` in `ggml` so row `j` is contiguous).
   - Scale: `scale = 1.0 / sqrt(128.0)`.
   - For `t = 0..T-1`, independently for each `h in 0..32` (`hk = h % 16`):
     ```text
     decay        = exp(g[h, t])
     S_h[i, j]   *= decay                                     // all i, j in 0..127
     kv[j]        = sum_{i=0..127} S_h[i, j] * k_norm[i, hk, t]
     delta[j]     = (v_conv[j, h, t] - kv[j]) * beta[h, t]
     S_h[i, j]   += k_norm[i, hk, t] * delta[j]               // rank-1 update
     out[j, h, t] = scale * sum_{i=0..127} S_h[i, j] * q_norm[i, hk, t]
     ```
   - **Chunked prefill equivalence (`T > 1`)**: for prompt prefill, partition `T` into chunks of `B = 64` tokens. Within each chunk, compute prefix cumsum `G[t] = sum_{u<=t} g[u]`, lower-triangular matrix `A[t, u] = beta[t] * exp(G[t] - G[u]) * dot(k[t], k[u])` (`u < t`), solve `(I + A) W = beta * diag(exp(G)) K` and `(I + A) U = beta * V` by forward substitution, then update `S` and compute chunk outputs `O` via Tensor Core GEMMs (`CUBLAS` / WMMA). This is algebraically identical to the token-by-token recurrence up to FP32 associativity and matches `ggml-cuda/gated-delta-net-mma`.
6. **Sigmoid-gated RMSNorm** (**CRITICAL Qwen4 difference from Qwen3.5**):
   - Reshape `z` to `[128, 32, T]`.
   - For each V-head `h in 0..32` and token `t`:
     ```text
     attn_out_norm[:, h, t] = RMSNorm(out[:, h, t], blk.L.ssm_norm, eps=1e-6) * sigmoid(z[:, h, t])
     ```
     (Qwen3.5 used `SiLU(z)`; Qwen4 uses **`sigmoid(z)`**, verified at `qwen4exp.cpp:729`.)
7. **Output projection**:
   - `cur = blk.L.ssm_out.weight @ reshape(attn_out_norm, [4096, T])` -> `[2048, T]`.

### 4.6 QSA / Full Attention layer (`il % 4 == 3`, 10 trunk layers + MTP `blk.40`)

Dimensions: `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `n_rot = 64`, `freq_base = 10_000_000.0`, `kq_scale = 1 / sqrt(256) = 0.0625`.
Indexer: `indexer_n_head = 4`, `indexer_head_size = 128`, `kpool = 4`, `indexer_top_k = 2048` (`n_top_pool = 512` blocks).

Given `cur [2048, T]` from `hc_attn_mix` and integer token positions `pos[0..T]`:

1. **Q + Gate, K, V projections**:
   - `Qcur_full = blk.L.attn_q.weight @ cur` (`[8192, T]`).
   - Interleaved per-head split (each head `h in 0..15` owns a `512`-float stride):
     - `Q[:, h, t] = Qcur_full[h*512 .. h*512 + 256, t]`
     - `gate[:, h, t] = Qcur_full[h*512 + 256 .. h*512 + 512, t]`
   - `K = reshape(blk.L.attn_k.weight @ cur, [256, 2, T])`
   - `V = reshape(blk.L.attn_v.weight @ cur, [256, 2, T])`
2. **Per-head Q/K RMSNorm (`eps = 1e-6`)**:
   - `Q[:, h, t] = RMSNorm(Q[:, h, t], blk.L.attn_q_norm, 1e-6)`
   - `K[:, kv, t] = RMSNorm(K[:, kv, t], blk.L.attn_k_norm, 1e-6)`
3. **Partial IMRoPE (`n_rot = 64`, `freq_base = 1e7`, NeoX half-split)**:
   - For text-only inputs, all 4 M-RoPE position channels equal the scalar token position (`p_t = p_h = p_w = p_e = p`). In `ggml_mrope_cache_init` + `rotate_pairs(..., n_dims/2)`, this reduces **bit-for-bit identically** to standard NeoX partial RoPE on the first `64` dimensions:
     ```text
     for j in 0..32:
         theta = float(p) * powf(10000000.0f, -2.0f * j / 64.0f)
         c = cosf(theta);  s = sinf(theta)
         (x[j], x[j + 32]) = (x[j]*c - x[j + 32]*s, x[j]*s + x[j + 32]*c)
     // dims 64..head_dim remain unchanged
     ```
   - Apply to `Q` and `K`. Store `(K, V)` into the layer's KV cache at `pos[t]`.
4. **Qwen Sparse Attention (QSA) indexer and key selection**:
   - Always compute and cache the raw (pre-norm, pre-RoPE) indexer key for every token:
     ```text
     k_raw[:, t] = blk.L.indexer.k_proj.weight @ cur[:, t]    // [128]
     ```
   - For a single contiguous sequence with causal length `L = pos + 1` (positions `0..=pos`):
     - Complete 4-token blocks: `n_complete = L / 4` (block `b` owns tokens `4b, 4b+1, 4b+2, 4b+3`).
     - Incomplete tail: `n_tail = L % 4` (tokens `4*n_complete .. L`, always kept).
     - **Short-context exact equivalence (`L <= 2051`)**:
       Since `n_top_pool = 2048 / 4 = 512`, whenever `n_complete <= 512` (every sequence position `pos <= 2050`, i.e., `L <= 2051` tokens), `min(n_complete, 512) == n_complete`. Every visible complete block plus the tail is selected, so **all `L` causal tokens are attended**. Attention is **100% mathematically identical to dense causal GQA** (no indexer query or top-k mask needed when `L <= 2051`, though `k_raw` must still be cached if the sequence can exceed `2051` tokens).
     - **Long-context (`L > 2051`)**:
       1. Whenever a 4-token block `b` completes, compute and cache its pooled key once:
          ```text
          k_mean[b] = 0.25 * (k_raw[4b] + k_raw[4b+1] + k_raw[4b+2] + k_raw[4b+3])
          k_pool[b] = IMRoPE_64(RMSNorm(k_mean[b], blk.L.indexer.k_norm, 1e-6), pos = 4*b)
          ```
          (Rotated to the position of the **first** token `4b` of block `b`, leaving dims `64..128` unrotated.)
       2. Compute the indexer query for the current token at `pos`:
          ```text
          q_idx = reshape(blk.L.indexer.q_proj.weight @ cur, [128, 4])
          q_idx[:, h] = IMRoPE_64(RMSNorm(q_idx[:, h], blk.L.indexer.q_norm, 1e-6), pos)
          ```
       3. Score every visible complete block `b in 0..n_complete` (Lightning Indexer):
          ```text
          score[b] = (1 / sqrt(128)) * sum_{h=0..3} max(0.0, dot(q_idx[:, h], k_pool[b]))
          ```
       4. Select the top `512` blocks `B_top` by `score[b]`.
       5. Attend over the `2048` tokens `{4b + m : b in B_top, m in 0..4}` union the `n_tail` tail tokens `{4*n_complete .. L}` (at most `2051` KV entries total, regardless of whether `L` is 4K or 1M).
5. **GQA attention + sigmoid output gate + O-proj**:
   - Standard GQA (`kv_head = q_head / 8`, `scale = 1 / 16 = 0.0625`, no logit softcap) over the selected causal positions -> `attn_out [256, 16, T]`.
   - Apply gate: `attn_gated[d, h, t] = attn_out[d, h, t] * sigmoid(gate[d, h, t])`.
   - Output projection: `cur = blk.L.attn_output.weight @ reshape(attn_gated, [4096, T])` -> `[2048, T]`.

### 4.7 MoE + Shared Expert FFN block (all 40 trunk layers + MTP `blk.40`)

Given `cur [2048, T]` from `hc_ffn_mix`:

1. **Router** (`n_expert = 256`, `n_expert_used = 8`):
   ```text
   logits = blk.L.ffn_gate_inp.weight @ cur                     // [256, T], F32
   probs  = softmax(logits)                                     // [256, T]
   top_idx[0..8] = argsort_desc(probs)[0..8]                    // ties broken by lower expert id
   w_raw[k] = probs[top_idx[k]]                                 // k in 0..8
   w_sum    = max(sum_{k=0..7} w_raw[k], 6.103515625e-5)        // 2^-14, exact ggml_clamp
   w[k]     = w_raw[k] / w_sum
   ```
2. **Routed SwiGLU experts**:
   ```text
   for k in 0..8:
       e   = top_idx[k]
       g_e = ffn_gate_exps[e] @ cur                             // [512]
       u_e = ffn_up_exps[e]   @ cur                             // [512]
       y_e = ffn_down_exps[e] @ (SiLU(g_e) * u_e)               // [2048]
   moe_out = sum_{k=0..7} w[k] * y_k
   ```
3. **Shared expert + scalar sigmoid gate**:
   ```text
   sh_g    = ffn_gate_shexp @ cur                               // [512]
   sh_u    = ffn_up_shexp   @ cur                               // [512]
   sh_out  = ffn_down_shexp @ (SiLU(sh_g) * sh_u)               // [2048]
   sh_gate = sigmoid(dot(ffn_gate_inp_shexp, cur))              // scalar per token
   ffn_out = moe_out + sh_gate * sh_out
   ```

### 4.8 Final head (trunk output)

After layer 39's `hc_ffn_combine`:

1. Save `h_nextn = reshape(res_hc, [8192, T])` (consumed by MTP if speculative decoding is active).
2. Collapse the 4 streams with the final HC mixer (no `inject`):
   ```text
   cur = build_hc_mix(res_hc, output_hc_norm, output_hc_down, output_hc_up, inject=None)
   ```
3. Compute logits: `logits = output.weight @ cur` (`[248320, T]`).

### 4.9 Built-in MTP speculative drafter (`blk.40`, `nextn_predict_layers == 1`)

Given target-accepted token `tok` (or previous draft token) and pre-head hidden state `h [8192]` (`[2048, 4]`) at draft position `pos`:

1. `e_norm = RMSNorm(token_embd[:, tok], blk.40.nextn.enorm, 1e-6)` replicated to `[2048, 4]`.
2. `h_norm = GroupedRMSNorm(reshape(h, [2048, 4]), blk.40.nextn.hnorm, 1e-6)` (`[2048, 4]`).
3. Concatenate **`[e_norm ; h_norm]`** (`e_norm` first!) along dim 0 -> `[4096, 4]`, then project each stream independently:
   ```text
   res_hc[:, s] = blk.40.nextn.eh_proj.weight @ concat(e_norm[:, s], h_norm[:, s])   // s in 0..4
   ```
4. Run `blk.40` through `hc_attn_mix` -> QSA Full Attention (own KV + indexer cache) -> `hc_attn_combine` -> `hc_ffn_mix` -> MoE + Shared Expert FFN -> `hc_ffn_combine`.
5. Save new `h_nextn = reshape(res_hc, [8192])` for multi-step draft chaining.
6. Collapse with `blk.40.nextn.hc_head_{norm,down,up}` (`inject=None`) -> shared `output.weight` -> draft logits.

Note on MTP draft acceptance and GDN state rollback: when verifying `K` draft tokens in one trunk forward pass, GDN conv states (`3 * 8192` f32/layer) and recurrent states (`128 * 128 * 32` f32/layer) must snapshot/rollback to the accepted prefix (either by checkpointing before the `K`-token verify pass and replaying accepted `k, v, g, beta` inputs as `llama.cpp`'s `rs_replay` does, or storing per-layer state snapshots).

---

## 5. Tokenizer and chat template

Exact metadata observed in Qwen4 GGUFs:
- `tokenizer.ggml.model = "gpt2"`
- `tokenizer.ggml.pre = "qwen4"`
- `vocab_size = 248320`
- `tokenizer.ggml.eos_token_id = 248046` (`<|im_end|>`)
- `tokenizer.ggml.padding_token_id = 248044` (`<|endoftext|>`)
- `tokenizer.ggml.add_bos_token = false`, `tokenizer.ggml.add_eos_token = false`, `tokenizer.ggml.clean_spaces = false`

### Required `llama.cpp`-exact GPT-2 BPE rules (`src/llama-vocab.cpp`)

1. **Special tokens**: split special/control tokens (`token_type == 3 || 4`) longest-first before pre-tokenization (e.g., `<|im_start|>` = `248045`, `<|im_end|>` = `248046`, `<|endoftext|>` = `248044`, `<think>` = `248068`, `</think>` = `248069`).
2. **Pre-tokenization regex** (`LLAMA_VOCAB_PRE_TYPE_QWEN35`, used by `tokenizer_pre == "qwen4"`):
   ```regex
   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
   ```
3. **GPT-2 byte-to-unicode mapping**: map every raw UTF-8 byte of each regex chunk to its GPT-2 unicode code point (`0x21..=0x7E`, `0xA1..=0xAC`, `0xAE..=0xFF` map to themselves; all other bytes `0x00..=0x20`, `0x7F..=0xA0`, `0xAD` map sequentially starting at `U+0100`, e.g., `' ' -> 'Ġ' (U+0120)`, `'\n' -> 'Ċ' (U+010A)`). Do **not** replace spaces with `▁`.
4. **`ignore_merges = true`** (critical `qwen4` rule at `llama-vocab.cpp:110820` and `llama-vocab.cpp:35225`):
   - Before running the BPE merge loop on a byte-encoded chunk `word`, check if `word` exists directly in `token_to_id`. If it does, emit that single token ID immediately and skip BPE merges!
   - Otherwise, split into byte-level unicode characters and iteratively merge the adjacent pair with the lowest rank in `tokenizer.ggml.merges`.
5. **Decode**: invert the GPT-2 unicode-to-byte table back to raw bytes and stream through UTF-8 decoding.
6. **Stop / EOG tokens**: `248046` (`<|im_end|>`) and `248044` (`<|endoftext|>`).

### Chat template (ChatML with `<think>` control)

From `Qwen/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja`:
- System/developer turn: `<|im_start|>system\n{content}<|im_end|>\n`
- User turn: `<|im_start|>user\n{content}<|im_end|>\n`
- Assistant history turn: `<|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n`
- Generation prompt:
  - Thinking enabled: `<|im_start|>assistant\n<think>`
  - Thinking disabled (`effort == 'off'`): `<|im_start|>assistant\n<think></think>`

---

## 6. RTX 5090 memory budget and active-bandwidth analysis

For `bartowski/Qwen4-35B-A3B-Q4_K_M.gguf` on RTX 5090 (32 GB / 31.84 GiB VRAM, 1,792 GB/s HBM/GDDR7 bandwidth):

### VRAM footprint

| Component | Size | Location |
|---|---:|---|
| Trunk weights (40 layers + `token_embd` + `output` + `output_hc_*`) | 21.169 GiB | GPU VRAM |
| Built-in MTP weights (`blk.40.*`, optional) | 0.453 GiB | GPU VRAM |
| GDN recurrent states (30 layers x `(3*8192 + 32*128*128)` f32) | 0.062 GiB | GPU VRAM |
| PLE conv state (layer 1: `9 * 8192` f32) | 0.0003 GiB | GPU VRAM |
| QSA KV cache at `L = 16,384` (10 layers x 2 KV heads x 256 x 2 x F16) | 0.313 GiB | GPU VRAM |
| QSA indexer key cache at `L = 16,384` (10 layers x `128 * 2` f32/f16) | 0.080 GiB | GPU VRAM |
| Scratch + CUDA Graph buffers | ~0.50 GiB | GPU VRAM |
| **Total GPU VRAM** | **~22.58 GiB** | **~9.26 GiB free** |
| PLE table (`per_layer_token_embd.weight`, `Q5_0`) | 13.113 GiB | Host RAM (`mmap`) |

### Active bytes read per decoded token (roofline)

Per token at short context (`L <= 2048`), the active parameter count is ~3.8B, reading:
- 40 layers x 8 routed experts (`Q4_K`/`Q6_K`, `3 * 2048 * 512` each): `~0.60 GB`
- 40 layers x shared expert (`Q8_0`, `3 * 2048 * 512`) + routers (`F32`, `2048 * 256`): `~0.22 GB`
- 40 layers x 2 HC modules (`Q8_0`, `2 * 8192 * 256`): `~0.35 GB`
- 30 GDN layers (`attn_qkv_gate` + `ssm_out` in `Q8_0` + `2 MiB` state R/W): `~1.12 GB`
- 10 QSA layers (`attn_q` + `attn_k` + `attn_v` + `attn_output` in `Q8_0` + indexer `BF16`): `~0.29 GB`
- Final `output.weight` (`[2048, 248320]` in `Q8_0`): `~0.54 GB`
- **Total active bytes/token (`Q4_K_M`)**: **~3.12 GB/token** -> **574 tok/s theoretical bandwidth ceiling** on RTX 5090 (1,792 GB/s), and **~2.25 GB/token** on `Q4_0` -> **~796 tok/s ceiling**!
- With built-in MTP (`blk.40` reads only ~0.045 GB + LM head, or shortlist LM head) plus CUDA Graph capture over the entire 40-layer step, Loopy can strongly outperform `llama.cpp` and `ollama`.

---

## 7. Loopy codebase gap analysis and parallel worker split

This section is the plan written before the port. It stays here as a record. The port landed with other file names and without the parity result that step 6 asks for.

- The CUDA quant kernels are in `crates/loopy-cuda/kernels/qwen4_quant.cu`. The planned files `q4k_q8_gemv.cu`, `moe_q4k.cu` and `lm_head_q8.cu` were never created.
- The MTP draft kernels are in `crates/loopy-cuda/kernels/qwen4_spec.cu`.
- `CudaQwen4Engine` is in `crates/loopy-engine/src/cuda/qwen4.rs`, not `cuda_qwen4.rs`.
- Step 6 asks for 100% exact greedy token parity with `llama.cpp`. The port did not reach it. In `bench/results/loopy_qwen4_5090_final.md`, `loopy:off` differs from `llama:none` on all 4 prompts. Against the f64 reference in that report, `loopy:off` matches on 1 of 4 prompts and `llama:none` on 0 of 4.

### What Loopy already has vs what must be added

| Crate | Already present | Needed for Qwen4-35B-A3B |
|---|---|---|
| `loopy-gguf` | `GgufFile` mmap reader, `GgmlType` enum (all types including `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`, `Q4_1`, `BF16`, `F16`, `F32`), CPU row dequant for `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `BF16`, `F16`, `F32`; `Tokenizer` (Gemma4Bpe + SentencePiece) | 1. Add `Q5_0` (and `Q4_1`) CPU row dequant in `quant.rs` (for `Q4_K_M`'s `Q5_0` PLE table and `Q4_0` fallback). 2. Add `TokenizerKind::Gpt2Bpe` in `tokenizer.rs` (GPT-2 byte-unicode map, `qwen4` regex, `ignore_merges = true`, `<\|im_end\|>` / `<\|endoftext\|>` stop IDs). 3. Add `format_qwen4_chat` in `chat_template.rs`. |
| `loopy-core` | `GemmaConfig`, `cpu_ref.rs` (Gemma 3/4 reference), `sampling.rs`, `ops.rs`, `shortlist.rs` | 1. Add `Qwen4Config` (and `ModelArchitecture` enum / dispatch alongside `GemmaConfig`). 2. Add exact `qwen4_cpu_ref.rs` (full 40-layer + PLE + HC + GDN + QSA + MoE + MTP FP32 reference) for unit & synthetic parity verification against `llama.cpp`. |
| `loopy-cuda` | Fast `Q4_0` (`lop3` swizzled) & `Q6_K` (SoA) packers + GEMV/GEMM/MoE/LM-head kernels, `gemv_raw`/`gemm_raw`, `flash_decoding_splitk`, `flash_attention_prefill`, CUDA Graph support | 1. Fast **`Q4_K`** and **`Q8_0`** (and `BF16`) GPU weight packers + fused GEMV/GEMM/MoE/LM-head kernels (critical for `Q4_K_M`, where attention/GDN/HC/LM-head are `Q8_0` and MoE experts are `Q4_K`/`Q6_K`!). 2. Fused **Hyper-Connection** kernels (`hc_pre_mix` grouped RMSNorm + sigmoid stream mean, `hc_post_combine`). 3. **Gated DeltaNet** CUDA kernels: causal conv1d+SiLU + L2 norm, fused single-token recurrent GDN kernel (register-tiled per state column, `h_k = h_v % 16`), chunked prefill GDN kernel, and sigmoid-gated output RMSNorm. 4. **PLE** fusion kernel (grouped RMSNorm + signed-sqrt sigmoid gate + dilated `d=3` causal conv1d + SiLU + residual add). 5. **QSA** kernels: interleaved `[Q\|gate]` split + partial NeoX/IMRoPE (`n_rot=64`) + sigmoid output gate; Lightning Indexer block pooling + ReLU dot scoring + top-512 block selection for `L > 2051`. 6. **Qwen4 MoE** kernels: softmax top-8 router with `max(sum, 2^-14)` renorm, SwiGLU (`SiLU(gate)*up`) grouped MoE (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`), and sigmoid-gated shared expert. |
| `loopy-engine` & `loopy-cli` | `Gemma4Engine`, `CudaGemma4Engine`, `AssistantSpeculator`, CLI | Add `CudaQwen4Engine` (trunk + host-mmap PLE overlap + CUDA Graph decode + optional built-in `blk.40` MTP speculative loop with GDN state rollback) and wire architecture auto-detection in `loopy-cli`. |

### Recommended parallel worker split

1. **`qwen4-gguf-tok`** (owns `crates/loopy-gguf/src/{quant.rs,tokenizer.rs,chat_template.rs,tests.rs}`):
   - Implement `Q5_0` + `Q4_1` CPU dequantization, `TokenizerKind::Gpt2Bpe` with exact `qwen4` pre-tokenization + `ignore_merges = true` + GPT-2 byte-unicode encode/decode, and `format_qwen4_chat`. Unit-test against golden token IDs from `llama.cpp` / HuggingFace.
2. **`qwen4-core-ref`** (owns `crates/loopy-core/src/{qwen4_config.rs,qwen4_cpu_ref.rs,lib.rs}`):
   - Implement `Qwen4Config::from_gguf`, host PLE n-gram hasher, and bit-accurate FP32 CPU reference for HC, PLE, GDN (single-token & chunked), QSA (short & long context), MoE + shared expert, and MTP. Build synthetic mini-Qwen4 GGUF parity tests so CUDA kernels can be validated locally before touching the 5090.
3. **`qwen4-cuda-quant`** (owns `crates/loopy-cuda/src/pack.rs`, `crates/loopy-cuda/kernels/q4k_q8_gemv.cu` / `moe_q4k.cu` / `lm_head_q8.cu`):
   - Implement high-bandwidth Blackwell (`sm_120`) `Q4_K`, `Q8_0`, and `BF16` GEMV, GEMM, grouped MoE SwiGLU (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`), and `Q8_0` LM-head argmax/logits kernels.
4. **`qwen4-cuda-ops`** (owns `crates/loopy-cuda/kernels/qwen4_ops.cu` + FFI wrappers in `crates/loopy-cuda/src/{ffi.rs,kernels.rs}`):
   - Implement fused CUDA kernels for HC pre-mix/post-combine, PLE fusion + dilated conv1d, GDN conv1d + L2 norm + recurrent/chunked state update + sigmoid-gated norm, QSA `[Q|gate]` split + partial IMRoPE + Lightning Indexer + sparse attention + sigmoid gate, and softmax top-8 router.
5. **`qwen4-engine`** (owns `crates/loopy-engine/src/cuda_qwen4.rs`, `crates/loopy-cli/src/main.rs`):
   - Integrate `CudaQwen4Engine` with host-mmap PLE prefetch/H2D overlap, CUDA Graph single-token decode, prefill, CLI dispatch on `general.architecture == "qwen4exp"`, and built-in `blk.40` MTP speculative decoding.
6. **`qwen4-verify`** (runs on RTX 5090 once the above compile and pass synthetic CPU-vs-CUDA unit tests):
   - Download `bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf`, verify 100% exact greedy token parity against `llama.cpp` across short and >2051-token prompts, and benchmark tok/s against `llama.cpp` and `ollama`.
