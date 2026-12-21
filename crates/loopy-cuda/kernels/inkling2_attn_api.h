// C ABI of the Inkling 2 attention kernels: split-K flash decoding for decode and verify windows
// (inkling2_attn.cu) and tensor-core flash attention for prefill (inkling2_prefill_attn.cu).
// Mirrored in crates/loopy-cuda/src/inkling2_attn.rs.
#pragma once

#include <stdint.h>

#include "inkling2_api.h"
#include "inkling2_prefill_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Splits per query in the decode kernel. A split covers the keys of one block of B absolute
// positions, [b * B, (b + 1) * B). B depends only on the key count of the query (see
// ink2a_block_size), never on the window size, so a query gets the same split boundaries, the
// same per-split arithmetic and the same merge order alone or inside a verify window.
#define INK2A_MAX_SPLITS 32u
#define INK2A_MIN_BLOCK 64u

// Decode and window attention. `base` carries every field the old ink2_attn_kernel took; its
// scratch and scratch_keys fields are unused.
typedef struct {
    Ink2AttnArgs base;
    uint64_t part;     // f32 [INK2_MAX_TOK][n_heads][INK2A_MAX_SPLITS][head_dim + 2]
    uint64_t counters; // u32 [INK2_MAX_TOK][n_kv_heads], zero at allocation, reset by the kernel
} Ink2AttnSplitArgs;

// Grid width (splits per query) the launcher uses for a layer: INK2A_MAX_SPLITS on full layers,
// enough 64-key blocks for the window plus one on sliding layers.
uint32_t loopy_cuda_ink2a_n_splits(uint32_t window);

int32_t loopy_cuda_ink2a_attn_split(uint64_t stream, const Ink2AttnSplitArgs* args);

// Prefill flash attention over a chunk. Same arguments as loopy_cuda_ink2pf_attn: queries of
// chunk tokens 0..n_tok, earlier keys from the cache, chunk keys from kc and vc (written by
// loopy_cuda_ink2pf_kv_prep). Writes f32 out [n_tok][n_heads * head_dim], already multiplied by
// sigmoid(gate). Needs head_dim 128 (other sizes return cudaErrorInvalidValue so the caller can
// fall back to loopy_cuda_ink2pf_attn), rel_dim <= 16 and n_heads / n_kv_heads <= 4.
#define INK2PF_FA_SINGLE_F16 1u
#define INK2PF_FA_GQA3 2u

typedef struct {
    Ink2PfAttnArgs base;
    Ink2PfAct act_out;   // INT8 or INT16 quantized attention output when fuse_quant != 0
    uint32_t fuse_quant; // 0 = f32 base.out only, 1 = write act_out and skip f32 base.out
    uint32_t fa_flags;   // INK2PF_FA_*
} Ink2PfFaArgs;

int32_t loopy_cuda_ink2pf_fa(uint64_t stream, const Ink2PfAttnArgs* args);
int32_t loopy_cuda_ink2pf_fa_v2(uint64_t stream, const Ink2PfFaArgs* args);
int32_t loopy_cuda_ink2pf_fa_prepare_attrs(void);
// 1 when loopy_cuda_ink2pf_fa supports these shapes.
int32_t loopy_cuda_ink2pf_fa_supported(uint32_t head_dim, uint32_t rel_dim, uint32_t n_heads, uint32_t n_kv_heads);

#ifdef __cplusplus
}
#endif
