// C ABI of the Inkling 2 CUDA kernels (inkling2.cu). Mirrored in crates/loopy-cuda/src/inkling2.rs.
//
// Every pointer is a device address passed as uint64_t. Argument structs are copied by value
// into the kernel launch, so the caller may free or reuse them right after the call returns.
// All functions return a cudaError_t cast to int32_t (0 = success).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INK2_MAX_TOK 16u      // tokens per window launch
#define INK2_MAX_SEGS 8u      // row segments per dense GEMV launch
#define INK2_MAX_STATES 8u    // block states per residual mix (the current stream is one more)
#define INK2_MAX_COLS 8u      // output columns per residual mix launch
#define INK2_MAX_CTRL 4u      // loop controllers per launch
#define INK2_MAX_TOPK 16u
#define INK2_MAX_EXPERTS 256u
#define INK2_MAX_CONV 8u      // short conv taps
#define INK2_MAX_GQA 4u       // query heads per KV head
#define INK2_GEMV_MIX_COLS 3u // mix columns a dense GEMV can compute its input from
#define INK2_SYNC_WORDS 1024u // u32 completion counters per engine (see Ink2TopK.counter)

// Weight formats. Device layouts (crates/loopy-cuda/src/inkling2_layout.rs mirrors them on the
// host and documents the NVFP4 contract in full):
//   F32    rows of n_cols floats.
//   Q8_0   qs: n_cols int8 per row. scales: n_cols / 32 f16 per row (one per block).
//   NVFP4  layout v2. qs: n_cols / 2 bytes per row. Each 16-element sub-block is 8 bytes and
//          byte k holds element 2k in the low nibble and element 2k + 1 in the high nibble (the
//          packed e2m1x2 order of cvt.rn.f16x2.e2m1x2 and of the mxf4nvf4 MMA). Nibble codes
//          are standard E2M1. scales: n_cols / 16 sanitized UE4M3 bytes per row: GGML's 0x7F
//          is stored as 0x00, 0x80..0xFE as x & 0x7F, and 0xFF fails the load.
//          Element value: e2m1(code) * ue4m3(scale), equal to GGML's kvalue * ue4m3_half.
//   BF16   rows of n_cols bf16 values (u16). Used for F32 tensors whose low 16 bits are all zero,
//          so the stored value is exact.
#define INK2_FMT_F32 0u
#define INK2_FMT_Q8_0 1u
#define INK2_FMT_NVFP4 2u
#define INK2_FMT_BF16 3u

// Dense GEMV post operations.
#define INK2_POST_NONE 0u        // out[t][row] = y
#define INK2_POST_CONV_RESID 1u  // static short conv over time on y, optional residual add
#define INK2_POST_ARGMAX 2u      // per-CTA (max, row) partials of the soft-capped logits (softcap
                                 // 0 = raw), ties to the lower row. With a counter the last CTA
                                 // also reduces them into Ink2Step.out_tok (no stage 2 launch).
#define INK2_POST_SOFTCAP 3u     // out[t][row] = cap * tanh(y / cap)
#define INK2_POST_TOPK 4u        // router: out = logits, then the last CTA ranks the experts of
                                 // every token (Ink2GemvArgs.topk)

// Device-side step state. Kernels read the window start position and the input tokens from
// here, so a captured CUDA graph of the decode step stays valid for every position.
typedef struct {
    uint32_t pos0;                  // position of window token 0
    uint32_t n_tok;                 // informational, kernels take n_tok by value
    uint32_t tok[INK2_MAX_TOK];     // input token ids
    uint32_t out_tok[INK2_MAX_TOK]; // greedy next token after each window token
    float out_val[INK2_MAX_TOK];    // its logit, soft-capped when the model has a cap
} Ink2Step;

typedef struct {
    uint64_t qs;        // weights (see the format list)
    uint64_t scales;    // Q8_0 f16 block scales, NVFP4 UE4M3 bytes, unused for F32 and BF16
    uint64_t row_scale; // optional f32 per row, multiplies the row result (0 = none)
    uint32_t fmt;
    uint32_t n_rows;
    uint32_t n_cols;
    uint32_t pad;
} Ink2Mat;

typedef struct {
    uint64_t st;        // Ink2Step*
    Ink2Mat embd;       // Q8_0 or F32, n_rows = padded vocab, n_cols = d
    uint64_t gamma;     // token_embd_norm weights [d]
    uint64_t out;       // [n_tok][d]
    uint32_t n_tok;
    float eps;
} Ink2EmbedArgs;

// One output column of the residual mix. states are the already normalized block vectors in
// llama.cpp order (newest block first). The current stream `cur` is normalized in the kernel
// (weightless RMS, eps 1e-6) and appended as the last state.
typedef struct {
    uint64_t states[INK2_MAX_STATES]; // each [n_tok][d]
    uint64_t cur;                     // [n_tok][d] raw
    uint64_t query;                   // [d] weight, 0 = pass `cur` through unchanged
    uint64_t out;                     // [n_tok][d]
    uint64_t push;                    // optional [n_tok][d], receives rms(cur) (a new block)
    uint64_t gamma;                   // optional [d], out = rms_norm(out, eps_post) * gamma
    uint32_t n_states;
    uint32_t pad;
} Ink2MixCol;

typedef struct {
    Ink2MixCol col[INK2_MAX_COLS];
    uint32_t n_col;
    uint32_t n_tok;
    uint32_t d;
    float eps_post;
} Ink2MixArgs;

// Expert selection, done once per token by the last CTA of the router launch: sigmoid of the
// logits, plus the selection bias, top-k by score (ties to the lower id), weights = normalized
// sigmoid probabilities times w_scale. The MoE kernels read ids and w.
typedef struct {
    uint64_t sel_bias;  // optional [n_exp] (exp_probs_b)
    uint64_t ids;       // out: u32 [n_tok][topk]
    uint64_t w;         // out: f32 [n_tok][topk]
    uint64_t counter;   // u32 [INK2_SYNC_WORDS] completion counters. Zero between launches: the
                        // last CTA of a launch resets the words it used.
    uint32_t n_exp;
    uint32_t topk;
    float w_scale;      // expert_weights_scale (0 or 1 = none)
    uint32_t pad;
} Ink2TopK;

// Row CTAs appended to a residual mix launch (loopy_cuda_ink2_mix_tail). Each job computes
// rows of an F32 or BF16 matrix on a mix result without waiting for the column CTAs of the same
// launch.
#define INK2_TAIL_CTRL 1u    // out = W_down [rms(a); rms(b)], rows [2 d] wide (controller g)
#define INK2_TAIL_ROUTER 2u  // out = W (rms_norm(a, eps) * gamma), rows [d] wide (router logits)
#define INK2_TAIL_RPC 8u     // rows per CTA, one per warp
#define INK2_NO_COL 0xFFFFFFFFu

typedef struct {
    Ink2Mat w[INK2_MAX_CTRL];       // F32 or BF16 rows of each job (row_scale honoured)
    uint64_t b_buf[INK2_MAX_CTRL];  // CTRL: second input [n_tok][d] when b_col is INK2_NO_COL
    uint64_t out[INK2_MAX_CTRL];    // [n_tok][n_rows]
    uint64_t gamma;                 // ROUTER: norm weights [d]
    Ink2TopK topk;                  // ROUTER: expert selection by the last row CTA (ids 0 = off)
    uint32_t a_col[INK2_MAX_CTRL];  // mix column that gives the first input
    uint32_t b_col[INK2_MAX_CTRL];  // CTRL: mix column that gives the second input, or INK2_NO_COL
    uint32_t mode;
    uint32_t n_job;
    uint32_t n_rows;                // controller rank, or router rows
    uint32_t groups;                // filled by the launcher
    float eps;                      // ROUTER: norm eps
    uint32_t prefetch;              // filled by the launcher, see Ink2Seg.prefetch
} Ink2MixTail;

// Loop controllers: out = (cur - tanh(W_forget g) * cur) + tanh(W_gain g) * msg with
// g = W_down [rms(cur); rms(msg)]. ctrl_down writes g, ctrl_apply reads it and writes out.
typedef struct {
    Ink2Mat w_down[INK2_MAX_CTRL];   // F32 or BF16, n_rows = rank, n_cols = 2 d
    Ink2Mat w_gain[INK2_MAX_CTRL];   // F32 or BF16, transposed: n_rows = rank, n_cols = d
    Ink2Mat w_forget[INK2_MAX_CTRL]; // same layout as w_gain
    uint64_t cur[INK2_MAX_CTRL];     // [n_tok][d]
    uint64_t msg[INK2_MAX_CTRL];     // [n_tok][d]
    uint64_t g[INK2_MAX_CTRL];       // [n_tok][rank]
    uint64_t out[INK2_MAX_CTRL];     // [n_tok][d]
    uint32_t n_ctrl;
    uint32_t n_tok;
    uint32_t d;
    uint32_t rank;
} Ink2CtrlArgs;

typedef struct {
    Ink2Mat w;
    uint64_t x;      // [n_tok][x_stride] input vectors (unused when mix_col != 0)
    uint64_t gamma;  // optional [n_cols] norm weights (used when norm != 0)
    uint64_t out;    // [n_tok][out_stride]
    uint32_t norm;   // 1 = x is RMS normalized (eps) and scaled by gamma inside the kernel
    uint32_t out_stride;
    uint32_t mix_col; // 0 = read x. c + 1 = x is mix column c of Ink2GemvArgs.mix, computed in
                      // every CTA (the residual mix folded into the GEMV)
    // Filled by the launcher.
    uint32_t cta0;
    uint32_t n_cta;
    uint32_t planes;
    uint32_t n_units;
    uint32_t chunk_units;
    uint32_t lpr;      // lanes per row
    uint32_t prefetch; // 1 = prefetch the CTA's weight rows into L2 before the PDL wait
} Ink2Seg;

typedef struct {
    Ink2Seg seg[INK2_MAX_SEGS];
    // Folded residual mix columns (Ink2Seg.mix_col), with the same arithmetic as the mix kernel.
    // The first CTA of the first segment that uses a column writes `push` (rms(cur)) and, when
    // `out` is set, the column's result: the mixed vector, or with a column gamma the normed one.
    // A column gamma must equal the segment gamma (the segment norm is the column post norm, and
    // `eps` stands in for eps_post).
    Ink2MixCol mix[INK2_GEMV_MIX_COLS];
    Ink2TopK topk;      // TOPK
    uint64_t st;        // Ink2Step* (CONV_RESID, ARGMAX with counter)
    uint64_t conv_w;    // CONV_RESID: [n_rows][conv_k] taps, tap conv_k - 1 is the current token
    uint64_t hist;      // CONV_RESID: [hist_rows][hist_stride] conv input history by position
    uint64_t resid;     // CONV_RESID: optional [n_tok][out_stride] residual
    uint64_t part_val;  // ARGMAX: [n_tok][part_stride] f32
    uint64_t part_idx;  // ARGMAX: [n_tok][part_stride] u32
    uint64_t counter;   // ARGMAX: optional u32 counter; set = the last CTA writes out_tok
    uint64_t inv_out;   // optional f32 [n_tok]: CTA 0 writes segment 0's RMS norm scale
    uint32_t n_seg;
    uint32_t n_tok;
    uint32_t x_stride;
    uint32_t post;
    uint32_t conv_k;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t hist_off;
    uint32_t part_stride;
    uint32_t rpw;        // row steps per warp, 0 = pick (launcher fills it)
    uint32_t smem_x_f4;  // filled by the launcher
    uint32_t advance;    // ARGMAX with counter: also set tok[0] = out_tok[0] and pos0 += 1
    uint32_t tanh_guard; // ARGMAX: skip the soft cap of rows whose raw logit is below the best
    float eps;
    float conv_scale;
    float softcap;
} Ink2GemvArgs;

typedef struct {
    uint64_t st;
    // Activations, [n_tok][...].
    uint64_t q_raw;     // [n_heads * head_dim]
    uint64_t k_raw;     // [n_kv_heads * head_dim]
    uint64_t v_raw;     // [n_kv_heads * head_dim]
    uint64_t r_raw;     // [n_heads * rel_dim]
    uint64_t sink;      // [n_heads]
    uint64_t gate_raw;  // [n_heads * head_dim]
    uint64_t k_taps;    // optional [conv_k * n_kv_heads] dynamic conv taps (full layers)
    uint64_t v_taps;
    // Weights.
    uint64_t q_clip;    // [n_heads][head_dim]
    uint64_t rel_clip;  // [n_heads][rel_dim]
    uint64_t k_conv_w;  // [kv_dim][conv_k]
    uint64_t v_conv_w;
    uint64_t rel_bias;  // [extent][rel_dim]
    // State.
    uint64_t kv_k;      // f16 [kv_cap][kv_dim], row = position % kv_cap
    uint64_t kv_v;
    uint64_t hist;      // f32 [hist_rows][hist_stride], row = position % hist_rows
    uint64_t scratch;   // f32 [n_tok][n_heads][scratch_keys]
    uint64_t out;       // [n_tok][n_heads * head_dim]
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rel_dim;
    uint32_t extent;       // distances >= extent get zero bias
    uint32_t window;       // 0 = full attention, else keys at distance < window
    uint32_t kv_cap;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t k_off;        // channel offsets of the K and V conv inputs inside a hist row
    uint32_t v_off;
    uint32_t conv_k;
    uint32_t is_full;      // 1 = scale q and r by tau(position)
    uint32_t scratch_keys;
    uint32_t pad;
    float qk_clip;
    float rel_clip_t;
    float eps;             // V rms eps
    float kq_scale;        // 1 / sqrt(head_dim)
    float conv_scale;      // 1 / sqrt(conv_k + 1), or 1 / sqrt(2 conv_k + 1) with dynamic taps
    float inv_log_floor;
    float log_alpha;
    float pad2;
} Ink2AttnArgs;

// Expert-grouped MoE. Both kernels build the list of distinct experts the window selected
// (ascending id) and give each expert its own CTAs, which read its weights once for every
// window token that picked it. A token's arithmetic does not depend on the grouping: same lane
// mapping, same chains, same reductions as a single-token step.
typedef struct {
    uint64_t st;
    uint64_t ids;        // u32 [n_tok][topk] selected experts (Ink2TopK.ids)
    uint64_t wts;        // f32 [n_tok][topk] their weights (Ink2TopK.w)
    Ink2Mat gate_up;     // rows = n_exp * 2 ff, cols = d
    Ink2Mat down;        // rows = n_exp * d, cols = ff
    uint64_t x;          // gate_up input [n_tok][d] (pre norm)
    uint64_t gamma;      // ffn_norm weights [d]
    uint64_t act;        // SiTU activations [n_tok][topk][ff]
    uint64_t ybuf;       // down results [n_tok][topk][d]
    uint64_t counter;    // u32 [INK2_SYNC_WORDS], zero between launches
    uint64_t conv_w;     // ffn_post_conv [d][conv_k]
    uint64_t hist;       // conv history
    uint64_t resid;      // ffn_inp [n_tok][d]
    uint64_t out;        // layer output [n_tok][d]
    uint64_t xinv;       // optional f32 [n_tok]: RMS scale of x already computed (the router's)
    uint32_t n_tok;
    uint32_t n_exp;
    uint32_t topk;
    uint32_t d;
    uint32_t ff;
    uint32_t conv_k;
    uint32_t hist_rows;
    uint32_t hist_stride;
    uint32_t hist_off;
    uint32_t rpw;        // row steps per warp, 0 = default
    uint32_t lpr;        // filled by the launcher: lanes per row
    uint32_t n_groups;   // filled by the launcher: row groups per expert
    uint32_t chunk_units;// filled by the launcher: staged weight units per chunk
    uint32_t pad;
    float eps;
    float situ_beta;
    float situ_linear_beta;
    float conv_scale;
} Ink2MoeArgs;

typedef struct {
    uint64_t logits;     // [n_tok][n_exp]
    Ink2TopK topk;
    uint32_t n_tok;
    uint32_t pad;
} Ink2TopkArgs;

typedef struct {
    uint64_t st;
    uint64_t part_val;
    uint64_t part_idx;
    uint32_t n_tok;
    uint32_t n_part;
    uint32_t part_stride;
    uint32_t advance;    // 1 = also set tok[0] = out_tok[0] and pos0 += 1 (free-running decode)
} Ink2ArgmaxArgs;

// Raises the dynamic shared memory limit of the kernels that can stage more than 48 KiB (dense
// GEMV, MoE, mix tail, ctrl_down) to the device opt-in limit, capped by LOOPY_INKLING2_SMEM_KB.
// Call once per device before the first launch or graph capture.
int32_t loopy_cuda_ink2_init(void);

// Raw GGML blocks to the packed layouts. n_blocks counts Q8_0 blocks (34 bytes, 32 elements) or
// NVFP4 blocks (36 bytes, 64 elements) in row-major order. The NVFP4 repack writes layout v2
// and adds the number of 0xFF scale bytes it saw to *bad_count (u32, may be 0).
int32_t loopy_cuda_ink2_repack_q8_0(uint64_t stream, uint64_t raw, uint64_t dst_qs, uint64_t dst_scales, uint64_t n_blocks);
int32_t loopy_cuda_ink2_repack_nvfp4(
    uint64_t stream, uint64_t raw, uint64_t dst_qs, uint64_t dst_scales, uint64_t n_blocks, uint64_t bad_count
);
// Quantizes even pairs of raw GGML Q8_0 blocks (34 bytes each, 64 elements per pair) into
// NVFP4 layout v2 (32 quant bytes and 4 sanitized UE4M3 scale bytes per pair).
int32_t loopy_cuda_ink2_q8_to_nvfp4(
    uint64_t stream, uint64_t raw_q8, uint64_t dst_qs, uint64_t dst_scales, uint64_t n_q8_blocks
);
// Decodes rows row0 .. row0 + n_rows of a matrix to f32 [n_rows][n_cols] with the GEMV's unit
// decoder. Tests compare it with the host dequantization.
int32_t loopy_cuda_ink2_dequant_rows(uint64_t stream, const Ink2Mat* m, uint32_t row0, uint32_t n_rows, uint64_t out);

int32_t loopy_cuda_ink2_embed(uint64_t stream, const Ink2EmbedArgs* args);
int32_t loopy_cuda_ink2_mix(uint64_t stream, const Ink2MixArgs* args);
int32_t loopy_cuda_ink2_mix_tail(uint64_t stream, const Ink2MixArgs* args, const Ink2MixTail* tail);
int32_t loopy_cuda_ink2_ctrl_down(uint64_t stream, const Ink2CtrlArgs* args);
int32_t loopy_cuda_ink2_ctrl_apply(uint64_t stream, const Ink2CtrlArgs* args);
// out_n_cta receives the grid size (the number of ARGMAX partials per token). May be null.
int32_t loopy_cuda_ink2_gemv(uint64_t stream, const Ink2GemvArgs* args, uint32_t* out_n_cta);
int32_t loopy_cuda_ink2_attn(uint64_t stream, const Ink2AttnArgs* args);
int32_t loopy_cuda_ink2_topk(uint64_t stream, const Ink2TopkArgs* args);
int32_t loopy_cuda_ink2_moe_gate_up(uint64_t stream, const Ink2MoeArgs* args);
int32_t loopy_cuda_ink2_moe_down(uint64_t stream, const Ink2MoeArgs* args);
int32_t loopy_cuda_ink2_argmax_stage2(uint64_t stream, const Ink2ArgmaxArgs* args);

#ifdef __cplusplus
}
#endif
