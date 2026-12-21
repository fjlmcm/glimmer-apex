// Writes dequantization fixtures for crates/loopy-gguf/tests/ggml_dequant.rs using ggml itself.
//
// For each of IQ2_XS, IQ2_S, IQ3_XXS, Q5_K, IQ2_XXS, IQ4_NL, NVFP4, IQ3_S, IQ4_XS and Q3_K it dumps raw blocks
// plus ggml's to_float output:
//   <type>_random: random block bytes (finite f16 scales), so every grid index and sign bit is hit
//   <type>_quant:  random gaussian rows quantized by ggml_quantize_chunk
//   <type>_model:  a few real rows from the GGUF given as argv[2] (optional)
// Files: <out>/<name>.blocks (raw GGUF blocks) and <out>/<name>.f32 (little-endian f32).
//
// Build on the Mac box against llama.cpp's ggml:
//   cc -O2 -I ~/llama.cpp/ggml/include crates/loopy-gguf/tools/ggml_dequant_fixtures.c \
//      -L ~/llama.cpp/build/bin -lggml-base -Wl,-rpath,$HOME/llama.cpp/build/bin -o /tmp/ggml_fx
//   /tmp/ggml_fx crates/loopy-gguf/tests/fixtures/ggml_dequant [model.gguf]
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "gguf.h"

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t next_u32(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 16);
}
static float next_gauss(void) {
    float u1 = (next_u32() + 1.0f) / 4294967296.0f, u2 = next_u32() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static void write_pair(const char *dir, const char *name, enum ggml_type t, const void *blocks,
                       size_t nbytes, int64_t n) {
    char path[1024];
    float *y = malloc(n * sizeof(float));
    ggml_get_type_traits(t)->to_float(blocks, y, n);
    snprintf(path, sizeof path, "%s/%s.blocks", dir, name);
    FILE *f = fopen(path, "wb"); fwrite(blocks, 1, nbytes, f); fclose(f);
    snprintf(path, sizeof path, "%s/%s.f32", dir, name);
    f = fopen(path, "wb"); fwrite(y, sizeof(float), n, f); fclose(f);
    printf("%-22s %-8s %6lld values %6zu bytes\n", name, ggml_type_name(t), (long long)n, nbytes);
    free(y);
}

// Offset of the block scale inside one block; random bytes elsewhere.
static void fix_scales(enum ggml_type t, uint8_t *blk, int b) {
    if (t == GGML_TYPE_NVFP4) {
        // 4 sub-blocks of 16, each with one unsigned E4M3 scale byte (0x00 and 0x7F decode to 0).
        for (int s = 0; s < 4; s++) {
            if (b == 0 && s == 0) {
                blk[s] = 0x00;
            } else if (b == 0 && s == 1) {
                blk[s] = 0x7f;
            } else {
                blk[s] = (uint8_t)(0x08 + (next_u32() % 0x70));
            }
        }
        return;
    }
    // Q5_K has d and dmin at bytes 0..4; the IQ types have d at bytes 0..2; Q3_K ends with d.
    int nscale = t == GGML_TYPE_Q5_K ? 2 : 1;
    int base = t == GGML_TYPE_Q3_K ? 108 : 0;
    for (int s = 0; s < nscale; s++) {
        // Finite, moderate f16: sign random, exponent 5..20, random mantissa.
        uint16_t h = (uint16_t)((next_u32() & 0x8000) | ((5 + next_u32() % 16) << 10) | (next_u32() & 0x3ff));
        memcpy(blk + base + 2 * s, &h, 2);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s outdir [model.gguf ...]\n", argv[0]); return 1; }
    const char *dir = argv[1];
    enum ggml_type types[] = {
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q5_K,
        GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ4_NL, GGML_TYPE_NVFP4,
        GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_Q3_K
    };
    const char *names[] = {"iq2_xs", "iq2_s", "iq3_xxs", "q5_k", "iq2_xxs", "iq4_nl", "nvfp4",
                           "iq3_s", "iq4_xs", "q3_k"};
    const int ntypes = (int)(sizeof(types) / sizeof(types[0]));

    for (int ti = 0; ti < ntypes; ti++) {
        enum ggml_type t = types[ti];
        int64_t qk = ggml_blck_size(t);
        size_t bs = ggml_type_size(t);
        char name[64];

        // Random blocks (4096 values per type, regardless of block size).
        int nb = (int)(4096 / qk);
        uint8_t *raw = malloc(nb * bs);
        for (size_t i = 0; i < nb * bs; i++) raw[i] = (uint8_t)next_u32();
        for (int b = 0; b < nb; b++) fix_scales(t, raw + b * bs, b);
        snprintf(name, sizeof name, "%s_random", names[ti]);
        write_pair(dir, name, t, raw, nb * bs, nb * qk);
        free(raw);

        // Quantized gaussian rows: 2 rows of 1024.
        int64_t n_per_row = 1024, nrows = 2;
        float *x = malloc(n_per_row * nrows * sizeof(float));
        for (int64_t i = 0; i < n_per_row * nrows; i++) x[i] = next_gauss() * 0.05f;
        float *imat = NULL;
        if (ggml_quantize_requires_imatrix(t)) {
            imat = malloc(n_per_row * sizeof(float));
            for (int64_t i = 0; i < n_per_row; i++) imat[i] = 0.5f + (next_u32() % 1000) / 1000.0f;
        }
        size_t qbytes = ggml_row_size(t, n_per_row) * nrows;
        uint8_t *q = malloc(qbytes);
        ggml_quantize_chunk(t, x, q, 0, nrows, n_per_row, imat);
        snprintf(name, sizeof name, "%s_quant", names[ti]);
        write_pair(dir, name, t, q, qbytes, n_per_row * nrows);
        free(x); free(q); free(imat);
    }

    if (argc < 3) return 0;
    int found[16] = {0};
    for (int ai = 2; ai < argc; ai++) {
        struct ggml_context *meta = NULL;
        struct gguf_init_params p = {.no_alloc = true, .ctx = &meta};
        struct gguf_context *g = gguf_init_from_file(argv[ai], p);
        if (!g) { fprintf(stderr, "cannot open %s\n", argv[ai]); return 1; }
        FILE *mf = fopen(argv[ai], "rb");
        size_t data_off = gguf_get_data_offset(g);
        for (int ti = 0; ti < ntypes; ti++) {
            if (found[ti]) continue;
            enum ggml_type t = types[ti];
            for (int64_t id = 0; id < gguf_get_n_tensors(g); id++) {
                if (gguf_get_tensor_type(g, id) != t) continue;
                const char *tname = gguf_get_tensor_name(g, id);
                struct ggml_tensor *tt = ggml_get_tensor(meta, tname);
                int64_t ne0 = tt->ne[0], nrows = ggml_nrows(tt);
                size_t rb = ggml_row_size(t, ne0);
                int64_t rows[3] = {0, nrows / 2 + 7, nrows - 1};
                uint8_t *buf = malloc(3 * rb);
                for (int r = 0; r < 3; r++) {
                    fseeko(mf, (off_t)(data_off + gguf_get_tensor_offset(g, id) + rows[r] * rb), SEEK_SET);
                    if (fread(buf + r * rb, 1, rb, mf) != rb) { fprintf(stderr, "short read\n"); return 1; }
                }
                char name[64];
                snprintf(name, sizeof name, "%s_model", names[ti]);
                printf("  model rows %lld,%lld,%lld of %s (ne0 %lld)\n", (long long)rows[0],
                       (long long)rows[1], (long long)rows[2], tname, (long long)ne0);
                write_pair(dir, name, t, buf, 3 * rb, 3 * ne0);
                free(buf);
                found[ti] = 1;
                break;
            }
        }
        fclose(mf);
        gguf_free(g);
    }
    return 0;
}
