# Qwen4-35B-A3B on Metal: design contract

This is the contract for the Metal port of `qwen4exp` (Qwen4-35B-A3B IQ2_XS GGUF) on the instabox Mac VM. The kernel work is split into two parts, QUANT and OPS, that proceed in parallel. A third part, ENGINE, wires their kernels into a decode/verify/prefill engine. The forward-pass math is in [qwen4_35b_a3b_spec.md](qwen4_35b_a3b_spec.md). The CPU reference `CpuQwen4Model` (`crates/loopy-core/src/qwen4_cpu_ref.rs`) is the executable definition of every formula below. When this document and the CPU reference disagree, the CPU reference wins.

## 1. Ownership and registration

The foundation commit already registered everything shared, so no part edits a shared file.

| Owner | Files it may edit |
| --- | --- |
| QUANT | `crates/loopy-metal/shaders/qwen4_quant.metal`, `crates/loopy-metal/src/qwen4_quant.rs`, `crates/loopy-metal/tests/qwen4_quant_test.rs` |
| OPS | `crates/loopy-metal/shaders/qwen4_ops.metal`, `crates/loopy-metal/src/qwen4_ops.rs`, `crates/loopy-metal/tests/qwen4_ops_test.rs` |
| ENGINE | `crates/loopy-engine/src/qwen4.rs`, `qwen4_weights.rs`, `qwen4_batch.rs` (new), one `pub mod` line each in `crates/loopy-engine/src/lib.rs`, the macOS branch of the qwen4 dispatch in `crates/loopy-cli` |

Already in place (foundation):

- `pipeline.rs`: `ShaderSuite::Qwen4Quant` and `ShaderSuite::Qwen4Ops`. They compile as `common.metal + qwen4_quant.metal` and `common.metal + qwen4_ops.metal`. Both use `MTLMathMode::Safe` and precise math functions, so there is no reassociation, no implicit FMA contraction, and `exp`/`sqrt`/`sincos` are precise. Write `fma()` explicitly where you want one.
- `QuantType` has `Q5K = 13`, `IQ2XS = 17`, `IQ3XXS = 18`, `IQ2S = 22` with block sizes.
- `lib.rs` declares `pub mod qwen4_quant; pub mod qwen4_ops;`. Users import from `loopy_metal::qwen4_quant::*` and `loopy_metal::qwen4_ops::*`. Do not add re-exports to `lib.rs`.

Rules for QUANT and OPS:

- Kernel function names start with `q4q_` (QUANT) or `q4o_` (OPS).
- Each module exports one struct, `Qwen4QuantKernels` / `Qwen4OpsKernels`, built by `new(cache: Arc<PipelineCache>) -> Self`. Wrappers take `&self, cmd: &CommandBatch<'_>`, `&BufferView` arguments and a params struct. They only encode: no commit, no wait, no allocation, no readback. They return `Result<(), MetalError>`.
- Params structs are `#[repr(C)]`, `Copy`, are passed with `cmd.set_bytes`, and are mirrored field for field in the `.metal` file. They live in the owner's `.rs` file.
- Specialize with the existing `PipelineKey` function constants: `quant_type` (index 0), `n_tok` (index 4), `quant_type_2` (index 5). Keep the number of distinct pipelines small, and do not specialize on `n_tok` above 2 unless it measures faster.
- If you need a helper from `quant.metal` or `kernels.rs`, copy it into your own file with your prefix. Do not edit Gemma code.
- Grids and sign tables: port `ksigns_iq2xs`, `kmask_iq2xs`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid` from ggml (`~/llama.cpp/ggml/src/ggml-common.h`, MIT) with a one-line credit. The Rust copies are in `crates/loopy-gguf/src/iq_grids.rs`. Put the grids in `constant` memory, or copy them into threadgroup memory per threadgroup as ggml does.

## 2. Shapes

From `Qwen4Config` (read them from the config, never hard-code them in the engine):

| Symbol | Value | Symbol | Value |
| --- | ---: | --- | ---: |
| `d` hidden | 2048 | `hc`, `hc_dim`, `hc_lr` | 4, 8192, 256 |
| vocab | 248320 | experts, top-k, `expert_ff`, `sh_ff` | 256, 8, 512, 512 |
| GDN `H_k`, `H_v`, `d_k = d_v` | 16, 32, 128 | GDN conv channels, value dim, `d_conv` | 8192, 4096, 4 |
| QSA heads, kv heads, head dim | 16, 2, 256 | rope dims, theta | 64 (NeoX half split), 1e7 |
| indexer heads x dim | 4 x 128 | indexer top-k, `kpool` | 2048 tokens = 512 blocks, 4 |
| PLE | layer 1 only, 16 x 128 rows | MTP | `blk.40`: QSA + MoE |

Layer `il` is QSA when `il % 4 == 3` (10 layers), otherwise GDN (30 layers). Use `config.layers[il]`.

## 3. Weights on the GPU

### File layout

`Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf` (24,229,947,680 bytes), absolute offsets:

| Range | Content | On GPU |
| --- | --- | --- |
| 11,006,752 .. 431,657,760 | `output.weight` (Q6_K), `output_hc_{down,norm,up}` | yes |
| 431,657,760 .. 11,951,915,808 | `per_layer_token_embd.weight` (Q4_0, 10.73 GiB) | **never** |
| 11,951,915,808 .. 12,237,980,448 | `token_embd.weight` (Q4_0) | yes (embedding and MTP gather on the GPU) |
| 12,237,980,448 .. 23,743,155,488 | `blk.0` .. `blk.39` | yes |
| 23,743,155,488 .. end | `blk.40` (MTP) | yes |

### Chunking

`maxBufferLength` is 8 GiB, so the GPU set (11.8 GiB) needs several no-copy `MTLBuffer`s. Do not use `MmapWeightBacking::view_range` for this file. It wraps `max_buf_len` bytes from the first requested page, which would pull PLE pages into a resident buffer. ENGINE builds an explicit chunk list instead:

1. Sort the GPU tensors by offset. Start a new chunk when adding the next tensor would make the chunk (from `align_down(first.offset, 16384)` to `align_up(last.end, 16384)`) larger than `min(device.max_buffer_length(), 8 GiB) - 16384`, or when the next tensor lies on the other side of the PLE range. A tensor never straddles two chunks.
2. Wrap each chunk with `wrap_bytes_nocopy_raw` over the `GgufFile` mmap (page-aligned start). That gives three chunks for this file: output head (0.40 GiB), then `token_embd` through roughly `blk.29`, then the rest.
3. **`MTLResidencySet` creation fails on the paravirtual GPU** (`newResidencySetWithDescriptor` returns an error; `test_mmap_nocopy_and_residency_set` fails for this reason). Call `device.new_residency_set` once, and if it errors, run without it: pass `None` to `CommandBatch::begin`. Buffers bound with `set_buffer`/`set_view` are made resident by the encoder, so nothing else changes. Never put weights behind argument buffers, which would need `useResource`. The wired limit must be `iogpu.wired_limit_mb=14336`.
4. Each tensor becomes a `Qwen4Tensor { view: BufferView, ty: QuantType, ne: [u64; 3], row_bytes, expert_stride }`, where `row_bytes = ty.row_bytes(ne0)` and `expert_stride = ne1 * row_bytes` (3-D tensors only).

Kernels read raw GGUF blocks in place. Tensor offsets are 32-byte aligned, but blocks are not 4-byte aligned in general (Q6_K is 210 bytes, IQ2_XS 74, IQ2_S 82, IQ3_XXS 98, Q5_K 176, Q4_K 144). Read through `device const uchar*` / `ushort*` at the natural alignment of each field, or with `packed_` types. Never use a 4-byte load on a 2-byte-aligned field.

Repacking is allowed only as a lossless byte rearrangement. It costs a private copy, and RAM is 16 GB with 11.8 GiB already wired, so do not repack expert tensors in this phase. Small dense tensors may be repacked if a kernel measures more than 10% faster that way.

### Tensor types (this file)

| Tensors | Type |
| --- | --- |
| `attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`, `attn_q/k/v/output`, `ffn_{gate,up,down}_shexp`, `ple_key`, `ple_value`, `output`, `output_hc_down/up` | Q6_K |
| `hc_{attn,ffn}_down_inject` `[8192, 260]`, `hc_{attn,ffn}_up` `[256, 8192]` | Q5_K |
| `ffn_{gate,up}_exps` `[2048, 512, 256]`, `ffn_down_exps` `[512, 2048, 256]` | layers 0-2 and 33-39: IQ2_S / IQ2_S / IQ3_XXS; layers 3-32: IQ2_XS / IQ2_XS / IQ2_S |
| `ffn_gate_inp` (router), norms, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d` `[4, 8192]` | F32 |
| `indexer.{q,k}_proj`, `ple_conv1d` `[4, 8192]` | BF16 |
| `token_embd`, `per_layer_token_embd` | Q4_0 |
| `blk.40` matrices (MTP, incl. experts and `nextn.*`) | Q4_K |

Expert `e` of a 3-D tensor starts at `view.offset + e * expert_stride`. Gate and up are separate tensors with the same type in every layer.

## 4. Activation buffers

ENGINE owns the allocations. Kernels take views plus strides. All buffers are f32 and token-major (`[T][...]`, row `t` at `t * stride`) unless noted. `T` is 1 for decode, 2..16 for verify, and up to the prefill chunk for prefill.

| Buffer | Layout | Notes |
| --- | --- | --- |
| `res_hc` | `[T][4][2048]` | stream `s` of token `t` at `(t*4 + s)*2048` |
| `hc_li` | `[T][260]` | `0.25 * (W_down_inject @ xn)`, before SiLU; `[256..260]` is `inject` |
| `cur`, `block_out` | `[T][2048]` | |
| `ple_emb` | `[T][2048]` | shared storage, written by the CPU (16 rows x 128, head-major) |
| `ple_key`, `ple_val` | `[T][8192]`, `[T][2048]` | raw projections |
| `gdn_qkvz[il]` | `[T][12288]` | q 0..2048, k ..4096, v ..8192, z ..12288; one per GDN layer, kept for replay |
| `gdn_ba[il]` | `[T][64]` | beta_raw 0..32, alpha_raw 32..64; one per GDN layer, kept for replay |
| `gdn_out` | `[T][4096]` | after the sigmoid-gated RMSNorm, input of `ssm_out` |
| `qsa_qg` | `[T][8192]` | raw `attn_q` output, per head `[q(256) | gate(256)]` |
| `qsa_k`, `qsa_v` | `[T][512]` | raw projections |
| `idx_q`, `idx_k` | `[T][512]`, `[T][128]` | raw indexer projections |
| `qsa_q` | `[T][16][256]` | normed and roped |
| `attn_out` | `[T][4096]` | attention times `sigmoid(gate)`, input of `attn_output` |
| `topk_ids` (u32), `topk_w` | `[T][8]` | rank order, weights already renormalized |
| `moe_inter` | `[T][9][512]` | `SiLU(g) * u` for the 8 routed slots, then the shared expert |
| `sh_gate` | `[T]` | `sigmoid(dot(ffn_gate_inp_shexp, cur))` |
| `out_tok` (u32) | `[T]` | greedy argmax, shared storage |
| `tok_ids` (u32) | `[T]` | input tokens, shared storage |

## 5. State and caches

### GDN (30 layers)

- `conv_state`: f32 `[3][8192]`, oldest row first.
- `ssm_state`: f32 `[32][128][128]`, `M[h][j][i] = S_h[i][j]`, so row `j` is contiguous over the key index `i`. This is the CPU reference layout.
- Both live in two arenas, A and B (126 MiB in total for 30 layers). ENGINE keeps one parity bit `p`. **Every** GDN kernel reads arena `p` and writes arena `1-p`, and ENGINE flips `p` after a committed step. No kernel writes its input state, so decode needs no barrier between threadgroups and verify needs no snapshot copy.
- Verify of `n` tokens writes the state after all `n` tokens into `1-p`. On commit with `n_keep`:
  - `n_keep == n`: flip `p`.
  - `n_keep < n`: run the same GDN kernel in replay mode (outputs disabled) over the saved `gdn_qkvz[il]` / `gdn_ba[il]` rows `0..n_keep`, from arena `p` into `1-p`, then flip. Replay uses the same per-token arithmetic, so the state is bitwise the state that decode of those tokens would give.
- PLE conv state (layer 1): f32 `[9][8192]`, oldest first, same A/B scheme. Its replay input is the saved `normed` rows `[T][8192]`.

### QSA (10 trunk layers + MTP)

- K and V cache: **f16**, head-major `[2][cap][256]` each. Values are rounded once with round-to-nearest-even (`half(x)`) on store, after RMSNorm and RoPE for K, raw for V. Attention reads them back as f32. This matches the CUDA engine and `LOOPY_REF_KV_F16=1` in the CPU reference.
- Indexer caches (when `compress_ratio > 0`): `k_raw` f32 `[rows][128]` (raw `indexer.k_proj` output) and `k_pool` f32 `[cap/4][128]`. `k_pool[b]` is written when position `4b+3` is processed: the mean of `k_raw[4b..4b+4]` times 0.25, then RMSNorm with `indexer.k_norm`, then RoPE at position `4b`. A pooled key only reads raw rows of its own block, at most 3 rows before a call's first position, so `k_raw` is a ring indexed by `pos % rows`, with `rows` = the largest call plus 64, rounded up to 128. It does not grow with the context.
- `cap` = max context rounded up to a multiple of 128, fixed at engine creation (default 8192, `--ctx-size` or `LOOPY_QWEN4_KV_CAP`). Positions past `seq_len` hold garbage after a rejected verify and are overwritten later. A block pool completed by rejected tokens is rewritten when its last position is processed again.
- MTP `blk.40` has its own K/V and indexer caches, indexed by its own positions.
- Per position the caches cost 2 KiB of K/V per layer (22 KiB for 11 layers) plus 32 B of `k_pool` per layer. The prefill scratch adds `chunk` bytes per position for the indexer scores, which is why the default chunk drops from 2048 to 1024 above 49152 positions and to 512 above 131072.
- With a selection, a token never has `sparse_min_len` (2052) keys or more: at most 512 blocks plus a tail shorter than a block. So a sparse attention call dispatches 17 splits however long the context is, and the split partials are sized for 17.

### K/V offload (`--kv-offload [DIR]`)

Sparse attention reads 2048 selected keys plus a tail per token, so the trunk K/V rows do not all have to sit in wired GPU memory. With offload on (single stream only):

- The trunk rows live in a host store (`kv_offload.rs`): an unlinked temporary file in `DIR` mapped into memory, or anonymous memory with no `DIR`. The store is position-major, `[layer][pos][head]` with a K row then a V row, so one key block is 8 KiB of contiguous file.
- The 10 trunk layers share one GPU scratch cache of the usual shape. Its rows are only valid for the layer that is running.
- In `enc_qsa`, after prep and the indexer and before attention, the engine commits what it has encoded and waits for the GPU (`CommandBatch::sync_point`). It saves the rows prep just wrote, then copies in the rows the call's tokens read: rows `0..pos` for dense tokens, the selected blocks and the tail for sparse ones, each block once per call. Then attention runs on the scratch cache.
- The kernels and their inputs are the same, so the tokens are the tokens of the in-GPU engine. `bench/mac/jobs/qwen4_offload_check.sh` compares both.
- The MTP layer keeps its own resident cache, because a draft step would need a sync of its own.
- Pipelined decode and the pre-encoded MTP step are off in this mode: a token has 10 sync points, one per attention layer.
- Cost on the 16 GB Mac mini VM: plain decode goes from 59 to 52 tok/s at short context (the syncs) and from 49 to 41 at 12K (the syncs plus about 4 MiB of row copies per layer and token, on 4 threads). Prefill loses 3 to 8% up to 25K. Numbers up to 153K are in `bench/results/mac/long_ctx/qwen4_kv_offload_mac.json`.
- Not done: a per-layer cache of recently selected blocks with the selection remapped to its slots. It would drop the shared scratch cache and most of the row copies.

### RoPE

ENGINE uploads `inv_freq[32]` once, computed on the CPU exactly as `rope_neox_inplace` does (`1.0f32 / theta.powf(2.0 * i as f32 / 64.0)`). Kernels compute `angle = float(pos) * inv_freq[i]` and `precise::sincos(angle)`, then rotate `(x[i], x[i+32])`. Dims 64..255 (64..127 for the indexer) stay as they are.

## 6. Kernel list

Notation: `x[t]` is token `t`'s input row, `W @ x` is the GGML matvec (`W` has `ne0` = input dim). `T = n_tok`. Every kernel that has a 1-token and an n-token form must give **bitwise identical** results for token `t` in both forms. The per-row reduction order must not depend on `T`. Speculative decoding relies on this to emit exactly the tokens of `spec=off`.

Accumulation is f32 everywhere. Weights are dequantized exactly as `loopy_gguf::dequantize_row` does (bit-exact with ggml, see `crates/loopy-gguf/tests/ggml_dequant.rs`). Activations are never converted to f16 or int8 on the decode or verify path.

### QUANT (weight-reading kernels)

| Kernel / wrapper | Types | Semantics |
| --- | --- | --- |
| `gemv_multi(cmd, mats: &[Q4Mat; ≤4], x, x_stride, T, epi)` | Q6_K, Q4_K, Q5_K, BF16, F32 | Up to 4 matrices that share the input `x` in one dispatch (qkvz + ba; q + k + v + idx_k [+ idx_q]; ple_key + ple_val). `Q4Mat = {tensor view, ty, rows, cols, out: BufferView, out_stride}`. `out[t][r] = W @ x[t]`. |
| epilogue `HcCombine` on `gemv_multi` | | One matrix only (`ssm_out`, `attn_output`): `res_hc[t][s][r] += 2*sigmoid(inject[t][s]) * y[t][r]`, with `inject` read from `hc_li[t][256+s]`, in place of writing `y`. |
| `hc_down(cmd, res_hc, norm_w, w_down, hc_li, n_out, T)` | Q5_K, Q6_K (output head), Q4_K (MTP) | `xn` = grouped RMSNorm of `res_hc[t]` (eps 1e-6, per-stream `inv_rms` recomputed per threadgroup), `hc_li[t][r] = 0.25 * (W @ xn)[r]` for `r < n_out` (260, or 256 for the output and MTP heads). |
| `hc_up_collapse(cmd, res_hc, norm_w, hc_li, w_up, cur, T)` | Q5_K, Q6_K, Q4_K | `lo = SiLU(hc_li[t][0..256])`, `gate = W_up @ lo` (8192 rows), `cur[t][j] = 0.25 * Σ_{s=0..3} xn[t][s][j] * sigmoid(gate[s*2048 + j])`, summed in stream order. Recompute `xn` exactly as `hc_down` does. |
| `router_topk(cmd, w_router, cur, topk_ids, topk_w, T)` | F32 | `logits = W @ cur` (256), softmax, top-8 by probability with ties to the lower expert id, `w = p / max(Σp, 2^-14)`. At most 2 dispatches. |
| `moe_gate_up(cmd, gate_exps, up_exps, sh_gate_w, sh_up_w, sh_inp_w, cur, topk_ids, moe_inter, sh_gate, T)` | routed: IQ2_XS, IQ2_S, Q4_K; shared: Q6_K, Q4_K | For slots `k < 8`: `e = topk_ids[t][k]`, `moe_inter[t][k] = SiLU(Wg[e] @ cur[t]) * (Wu[e] @ cur[t])`. Slot 8 is the shared expert. One threadgroup also writes `sh_gate[t]`. Expert ids come from the GPU buffer. Routed type in `quant_type`, shared type in `quant_type_2`. |
| `moe_down_combine(cmd, down_exps, sh_down_w, moe_inter, topk_ids, topk_w, sh_gate, res_hc, hc_li, T)` | routed: IQ2_S, IQ3_XXS, Q4_K; shared: Q6_K, Q4_K | `ffn = Σ_{k=0..7} w[t][k] * (Wd[e_k] @ inter[t][k])` in rank order, then `+ sh_gate[t] * (Wd_sh @ inter[t][8])`, then the `HcCombine` epilogue into `res_hc` with `hc_ffn` inject. Each output row is reduced inside one threadgroup: no atomics. |
| `moe_plan` + grouped variants of the two MoE kernels | | For `T > 1`: build per-expert token lists on the GPU, then read each used expert's weights once per window. Results must be bitwise those of the per-token form. |
| `lm_head_argmax(cmd, w_out, cur, out_tok, T, n_rows)` | Q6_K | Argmax over `W_out @ cur[t]` with ties to the lower id, 2 dispatches (partials, reduce). `n_rows < vocab` scans a prefix (for the MTP draft shortlist later). |
| `lm_head_logits(cmd, w_out, cur, logits, T)` | Q6_K | Full f32 logits, for sampling and tests. |
| `gemm_prefill(cmd, mat, x, T, out)` | Q6_K, Q5_K, Q4_K, BF16 | `T` tokens with `simdgroup_float8x8`. Weights are dequantized exactly to f32 in threadgroup memory, activations stay f32. A half staging path is a separate accuracy decision for later, not part of this contract. |
| `moe_prefill_*` | all expert types | Grouped GEMM over a GPU plan (`expert -> token list`), plus HC epilogues as in decode. |

### OPS (no weight matrices)

| Kernel / wrapper | Semantics |
| --- | --- |
| `embed(cmd, token_embd, tok_ids, res_hc, T)` | Q4_0 row of `tok_ids[t]`, dequantized and written to all 4 streams of `res_hc[t]`. No scaling. |
| `ple_fusion(cmd, ple_key, ple_val, res_hc, norm_key, norm_query, norm_conv, conv1d_bf16, conv_in, conv_out, normed_save, T, replay)` | CPU `run_ple_fusion` after the two projections: grouped RMSNorm of the key and of `res_hc` (query), `dot * (1/sqrt(2048))`, the signed-sqrt sigmoid gate, `gated`, grouped RMSNorm (`norm_conv`), dilated causal conv (kernel 4, dilation 3, history 9, `w[c*4 + k]`), SiLU, then `res_hc += gated + conv`. Tokens run in order inside the kernel. Reads `conv_in`, writes `conv_out`, saves `normed[t]`. `replay = true` updates only the conv state from the saved `normed`. |
| `gdn(cmd, qkvz, ba, conv_w, dt_bias, ssm_a, ssm_norm, conv_in, conv_out, ssm_in, ssm_out, gdn_out, T, replay)` | CPU `run_gdn` after the projections, fused into one dispatch: causal conv (`w[c*4 + k]`) + SiLU, L2 norm of q and k (eps 1e-6), `beta = sigmoid`, `g = softplus(alpha + dt_bias) * ssm_a` (`x` itself when `x > 20`), recurrence with `hk = h % 16` and scale `1/sqrt(128)`, `RMSNorm(out, ssm_norm) * sigmoid(z)`. Tokens run in order and the state stays on chip across them. `replay = true` writes only the states. Suggested grid: 32 heads x 4 column slices. Each slice recomputes its head's conv, and the slice that owns a channel writes its conv state. |
| `qsa_prep(cmd, qsa_qg, qsa_k, qsa_v, idx_k, q_norm, k_norm, idx_k_norm, inv_freq, k_cache, v_cache, k_raw, k_pool, qsa_q, start_pos, T)` | Split `[q|gate]` per head, RMSNorm q and k (eps 1e-6), RoPE at `start_pos + t`, write K/V as f16 and `qsa_q`. Store `k_raw[pos]`. For every `pos` in the window with `pos % 4 == 3`, write `k_pool[pos/4]` (it may read `k_raw` rows written by earlier tokens of the same window, so order the writes inside one threadgroup). |
| `qsa_attn(cmd, qsa_q, qsa_qg, k_cache, v_cache, sel, attn_out, start_pos, T)` | GQA (`kv = h / 8`), scale 1/16, softmax in f32. Token `t` attends to positions `0..=start_pos+t`, or to the selected set `sel[t]` when the indexer is active. Then `attn_out = attn * sigmoid(gate)`. Split-K partials plus a merge, at most 2 dispatches. |
| `indexer_select(cmd, idx_q, q_norm, inv_freq, k_pool, sel, start_pos, T)` | Only when `L = start_pos + t + 1` satisfies `L >= 2052` and `L/4 > 512`. RMSNorm and RoPE of the 4 query heads, `score[b] = (1/sqrt(128)) * Σ_h max(0, q_h · k_pool[b])` for `b < L/4`, top 512 blocks (descending score, ties to the lower block), sorted ascending, then the tail `4*(L/4) .. L`. Output `sel[t]` = block list plus tail length. At most 2 dispatches (scores, select). Use radix select over the f32 key bits for the 512-th value, not a full sort. |
| `mtp_prep(cmd, token_embd, tok_ids, enorm, hnorm, h_nextn, eh_in, T)` | `eh_in[t][s] = [RMSNorm(embd(tok)) ; GroupedRMSNorm(h_nextn[t])[s]]`, a `[T][4][4096]` buffer. QUANT's `gemv_multi` with `T*4` rows of input then writes `res_hc` directly, because `[T*4][2048]` is the `res_hc` layout. |
| `copy_rows` / blit | State copies when a blit encoder is inconvenient. |
| prefill forms | The same kernels with large `T`. The GDN recurrence stays token-sequential in prefill: it is exact and costs about 0.2 s for 3029 tokens x 30 layers. No chunked GDN algebra in this phase. Attention prefill is causal flash attention with f32 accumulation. |

## 7. Decode plan (1 token)

One command buffer per token, compute encoder in concurrent mode with explicit `memory_barrier_buffers` between dependent dispatches. Per-token dispatches:

| Stage | Dispatches |
| --- | ---: |
| `embed` | 1 |
| GDN layer: `hc_down`, `hc_up_collapse`, `gemv_multi(qkvz, ba)`, `gdn`, `gemv(ssm_out)+HcCombine`, `hc_down`, `hc_up_collapse`, `router_topk` (1-2), `moe_gate_up`, `moe_down_combine` | 10-11 |
| QSA layer: 2 HC, `gemv_multi(q, k, v, idx_k[, idx_q])`, `qsa_prep`, `indexer_select` (0 or 2), `qsa_attn` (1-2), `gemv(o)+HcCombine`, FFN part (5-6) | 12-15 |
| Layer 1 PLE: `gemv_multi(ple_key, ple_val)`, `ple_fusion` | 2 |
| Head: `hc_down` (256 rows), `hc_up_collapse`, `lm_head_argmax` (2) | 4 |

The budget is **at most 500 dispatches per decode token** (about 470 at short context, 490 with the indexer). At about 2 us per dependent dispatch that is about 1 ms, against an 11.3 ms bandwidth floor (2.255 GB at 200 GB/s). Any change that adds a dispatch per layer needs a measured reason.

CPU work per token is the PLE gather only. The GPU writes `out_tok`. The CPU needs that token to hash the next PLE rows, so the next token's command buffer is committed before the CPU has the token: `embed` reads `out_tok` from GPU memory, layer 0 runs, then the buffer waits on an `MTLSharedEvent` (`encodeWaitForEvent` between encoders) that the CPU signals after it writes `ple_emb`. Layer 0 overlaps the CPU's hash and gather. There is no other CPU-GPU sync inside a token. No readback happens until the token is needed for output or EOG checks, and that read can lag one token behind.

### MoE routing stays on the GPU

`router_topk` writes `topk_ids` / `topk_w`. `moe_gate_up` and `moe_down_combine` compute expert base addresses from `topk_ids` inside the kernel (`base + e * expert_stride`). For `T > 1`, `moe_plan` writes a compact per-expert plan to a device buffer, and the grouped kernels use a fixed grid sized for the worst case (`min(256, 8T)` experts) with early exit, or `dispatch_indirect`. The CPU never reads routing data.

## 8. Verify and MTP

- A window is `n = 1 + draft_len <= 16` tokens at positions `start_pos .. start_pos+n`. Every trunk kernel above has a `T = n` form with the bitwise-identity rule. The LM head writes `out_tok[0..n]`, and the CPU reads them once per window to accept or reject.
- QSA writes K/V/`k_raw` for all `n` positions. Rejection only lowers `seq_len`.
- GDN and PLE states follow the A/B scheme in section 5. ENGINE calls `commit(n_keep)`, which flips parity or runs replay kernels (1 dispatch per GDN layer, plus 1 for PLE).
- MTP (`blk.40`): `mtp_prep`, `gemv_multi(eh_proj)`, then the QSA layer and MoE kernels with Q4_K weights (MoE routed type Q4_K), then `hc_down`/`hc_up_collapse` with the `nextn.hc_head_*` weights, then `lm_head_argmax`. Every MTP kernel is a decode kernel with different tensors. The draft chain feeds `h_nextn` (the `res_hc` before the head) back as the next `h`.
- Public API to mirror from `CudaQwen4Engine`: `new`, `reset`, `prefill(tokens, sampling) -> PrefillOutput`, `generate_with_callback`, `forward_verify_with_replay`, `commit_verify_replay`, `draft_mtp_greedy`, `has_mtp`, `seq_len`. Batched multi-slot decode is out of scope for this phase.

## 9. Tests

QUANT and OPS each test every kernel against CPU math before ENGINE uses it. Tests run on the box under the GPU lock. Build first without the lock:

```sh
LOOPY_REMOTE_REPO=<dir> scripts/instabox_mac.sh exec 'source ~/.cargo/env; cd ~/<dir> && cargo test -p loopy-metal --release --no-run'
LOOPY_REMOTE_REPO=<dir> scripts/instabox_mac.sh gpu 'cargo test -p loopy-metal --release --test qwen4_quant_test'
```

- **References.** Use `loopy_gguf::dequantize_row` for weights (bit-exact with ggml for every type in this file) and `loopy_core` (`rms_norm`, `rope_neox_inplace`, `softmax_inplace`, `matvec_quant`) or a small f64 reimplementation of a `CpuQwen4Model` step for the rest.
- **Weights.** There is no IQ quantizer in loopy. Use random block bytes with a sane f16 scale (see `tools/ggml_dequant_fixtures.c`): every grid index and sign bit is then reachable. Also use real tensors from the model through `GgufFile::open` when `LOOPY_QWEN4_GGUF` is set, and skip those tests when it is not.
- **Shapes.** Each kernel runs on a small shape (one or two blocks per row, few rows), on the real shapes from section 2, and for `T` in {1, 2, 5, 16}.
- **Tolerance.** For a GEMV, `|gpu - f64| <= 1e-5 * Σ|w*x| + 1e-6` per output. Element-wise ops must agree with the f32 CPU formula to 2 ulp, except transcendentals, which get 4 ulp.
- **Bitwise rules (hard failures).** (a) Token `t` of a `T`-token call equals the 1-token call on the same input. (b) GDN: decode t0..t3 one at a time, versus verify 4 then `commit(n_keep=2)` then decode t2, t3, gives identical states and outputs. (c) MoE grouped form equals the per-token form.
- **Speed.** Report achieved GB/s for every weight kernel on real shapes, against the 200 GB/s box figure, in `bench/mac/PLAN.md`.
- **ENGINE.** Compare per-layer `res_hc` taps with `CpuQwen4Model` (`state.taps`) on `short_qa`. Then compare greedy tokens with `bench/results/mac/llama_qwen4_mac_baseline.json` and with the f64 reference `bench/results/mac/qwen4_iq2xs_f64_reference.json` (`compare.py --precision-reference`). A divergence counts only if the reference margin at that step is not a near-tie.
