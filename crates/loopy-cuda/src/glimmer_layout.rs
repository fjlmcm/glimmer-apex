//! Host mirror of the Muse Glimmer device weight layouts (`kernels/glimmer_api.h`). Pure
//! functions, no CUDA, so they build and test on every platform.
//!
//! The INT4 checkpoints store every matmul weight as Q4_K in "G256" form: all eight sub-block
//! scales of a superblock are 1 and the eight sub-block mins are equal, so 256 consecutive
//! weights of a row share one step and one offset, `w = scale * q - offset`. The repack keeps
//! the 4-bit codes and reorders them:
//!
//! * [`pack_g256_tiles`] cuts a matrix into tiles of 16 rows by 256 columns with the codes in
//!   tensor-core operand order, followed by the 16 `(scale, 8 * scale - offset)` pairs.
//! * [`pack_g256_embedding`] stores a row as its `(scale, offset)` pairs followed by the codes
//!   in column order, so one token's row is a single contiguous read.
//!
//! [`g256_matvec_ref`] evaluates a tile matrix with the arithmetic of the GEMM kernel.

use half::f16;
use loopy_gguf::{
    dequantize_row, q4_k_g256_block, ue4m3_to_fp32_half, GgmlType, KVALUES_MXFP4,
    NVFP4_BLOCK_BYTES,
};

/// Bytes of one 16 x 256 G256 INT4 tile (`GLM_WMODE_G256`).
pub const GLM_TILE_BYTES: usize = 2176;
/// Bytes of one 16 x 256 Native QAT NVFP4 tile (`GLM_WMODE_NVFP4`).
pub const GLM_NVFP4_TILE_BYTES: usize = 2368;
/// Bytes of one 16 x 256 64-col sub-block 4-bit tile (`GLM_WMODE_G64_4B`).
pub const GLM_G64_4B_TILE_BYTES: usize = 2304;
/// Bytes of one 16 x 256 64-col sub-block 3-bit tile (`GLM_WMODE_G64_3B`).
pub const GLM_G64_3B_TILE_BYTES: usize = 1792;
/// Bytes of one 16 x 256 64-col sub-block 2-bit tile (`GLM_WMODE_G64_2B`).
pub const GLM_G64_2B_TILE_BYTES: usize = 1280;
/// Bytes of one raw Q4_K superblock (256 weights).
pub const Q4K_BLOCK_BYTES: usize = 144;
const TILE_ROWS: usize = 16;
const GROUP_COLS: usize = 256;
const SUB_COLS: usize = 64;

/// Errors of the Glimmer layout helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum G256Error {
    /// Rows must be a multiple of 16 and columns a multiple of 256.
    BadShape { rows: usize, cols: usize },
    /// A part's raw length does not match its row count.
    BadLength { part: usize, len: usize, want: usize },
    /// A superblock whose sub-block scales are not all 1 or whose mins differ.
    NotG256 { part: usize, block: usize },
    /// Unsupported or malformed GGML row data during mixed-precision / NVFP4 packing.
    Dequant { part: usize, message: String },
}

impl std::fmt::Display for G256Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadShape { rows, cols } => write!(
                f,
                "{rows} x {cols} matrix: rows must be a multiple of 16 and columns of 256"
            ),
            Self::BadLength { part, len, want } => {
                write!(f, "part {part} has {len} raw bytes, expected {want}")
            }
            Self::NotG256 { part, block } => write!(
                f,
                "Q4_K superblock {block} of part {part} is not in shared-scale (G256) form"
            ),
            Self::Dequant { part, message } => {
                write!(f, "failed to decode part {part}: {message}")
            }
        }
    }
}

impl std::error::Error for G256Error {}

/// Rows of one matrix: raw Q4_K bytes, row-major, `cols / 256` superblocks per row.
#[derive(Clone, Copy, Debug)]
pub struct G256Part<'a> {
    pub raw: &'a [u8],
    pub rows: usize,
}

/// Bytes of the tile form of a `rows` x `cols` matrix.
pub fn g256_tiles_len(rows: usize, cols: usize) -> usize {
    (rows / TILE_ROWS) * (cols / GROUP_COLS) * GLM_TILE_BYTES
}

/// Bytes of one embedding row.
pub fn g256_embedding_row_bytes(cols: usize) -> usize {
    (cols / GROUP_COLS) * 8 + cols / 2
}

/// The 256 codes of a superblock in column order, four columns per u16 (column `c` in nibble
/// `c % 4` of word `c / 4`).
#[inline]
fn block_nibbles(qs: &[u8], out: &mut [u16; 64]) {
    #[inline(always)]
    fn squeeze(x: u32) -> u16 {
        let x = x & 0x0F0F_0F0F;
        let x = (x | (x >> 4)) & 0x00FF_00FF;
        (x | (x >> 8)) as u16
    }
    // Q4_K keeps 64 weights in 32 bytes: byte l holds weight l low and weight l + 32 high.
    for j in 0..4 {
        for i in 0..8 {
            let at = j * 32 + i * 4;
            let b = u32::from_le_bytes([qs[at], qs[at + 1], qs[at + 2], qs[at + 3]]);
            out[j * 16 + i] = squeeze(b);
            out[j * 16 + 8 + i] = squeeze(b >> 4);
        }
    }
}

fn check_parts(parts: &[G256Part<'_>], cols: usize) -> Result<usize, G256Error> {
    let rows: usize = parts.iter().map(|p| p.rows).sum();
    if rows == 0 || cols == 0 || !rows.is_multiple_of(TILE_ROWS) || !cols.is_multiple_of(GROUP_COLS) {
        return Err(G256Error::BadShape { rows, cols });
    }
    let row_bytes = cols / GROUP_COLS * Q4K_BLOCK_BYTES;
    for (i, p) in parts.iter().enumerate() {
        if p.raw.len() != p.rows * row_bytes {
            return Err(G256Error::BadLength { part: i, len: p.raw.len(), want: p.rows * row_bytes });
        }
    }
    Ok(rows)
}

fn worker_count(units: usize) -> usize {
    if let Ok(v) = std::env::var("LOOPY_GLIMMER_PACK_WORKERS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n > 0 {
                return n.min(64).min(units.max(1));
            }
        }
    }
    let hw = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    hw.min(32).min(units.max(1))
}

/// Packs the rows of `parts`, stacked in order, into tiles. Every part has `cols` columns.
pub fn pack_g256_tiles(parts: &[G256Part<'_>], cols: usize) -> Result<Vec<u8>, G256Error> {
    let rows = check_parts(parts, cols)?;
    let n_groups = cols / GROUP_COLS;
    let n_rt = rows / TILE_ROWS;
    let row_bytes = n_groups * Q4K_BLOCK_BYTES;
    // (part, row slice) of every stacked row.
    let mut row_src: Vec<(usize, usize, &[u8])> = Vec::with_capacity(rows);
    for (pi, p) in parts.iter().enumerate() {
        for r in 0..p.rows {
            row_src.push((pi, r, &p.raw[r * row_bytes..(r + 1) * row_bytes]));
        }
    }
    let mut out = vec![0u8; n_rt * n_groups * GLM_TILE_BYTES];
    let rt_bytes = n_groups * GLM_TILE_BYTES;
    let workers = worker_count(n_rt);
    let per = n_rt.div_ceil(workers);
    let row_src = &row_src;
    let results: Vec<Result<(), G256Error>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (w, chunk) in out.chunks_mut(per * rt_bytes).enumerate() {
            handles.push(s.spawn(move || {
                let mut nib = [0u16; 64];
                for (i, rt_out) in chunk.chunks_mut(rt_bytes).enumerate() {
                    let rt = w * per + i;
                    for rr in 0..TILE_ROWS {
                        let (part, prow, raw) = row_src[rt * TILE_ROWS + rr];
                        let grp = rr % 8;
                        let half = rr / 8;
                        for g in 0..n_groups {
                            let blk = &raw[g * Q4K_BLOCK_BYTES..(g + 1) * Q4K_BLOCK_BYTES];
                            let info = q4_k_g256_block(blk)
                                .ok_or(G256Error::NotG256 { part, block: prow * n_groups + g })?;
                            block_nibbles(&blk[16..], &mut nib);
                            let tile = &mut rt_out[g * GLM_TILE_BYTES..(g + 1) * GLM_TILE_BYTES];
                            for (u, word) in nib.iter().enumerate() {
                                let step = u / 8;
                                let h = (u / 4) & 1;
                                let tig = u % 4;
                                let at = (grp * 4 + tig) * 64 + step * 8 + (2 * h + half) * 2;
                                tile[at..at + 2].copy_from_slice(&word.to_le_bytes());
                            }
                            let scale = info.scale;
                            let c = 8.0f32 * scale - info.offset();
                            let at = 2048 + grp * 16 + half * 8;
                            tile[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                            tile[at + 4..at + 8].copy_from_slice(&c.to_le_bytes());
                        }
                    }
                }
                Ok(())
            }));
        }
        handles.into_iter().map(|h| h.join().expect("tile pack worker panicked")).collect()
    });
    for r in results {
        r?;
    }
    Ok(out)
}

/// Packs a `rows` x `cols` Q4_K matrix into the embedding layout.
pub fn pack_g256_embedding(raw: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, G256Error> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(GROUP_COLS) {
        return Err(G256Error::BadShape { rows, cols });
    }
    let n_groups = cols / GROUP_COLS;
    let src_row = n_groups * Q4K_BLOCK_BYTES;
    if raw.len() != rows * src_row {
        return Err(G256Error::BadLength { part: 0, len: raw.len(), want: rows * src_row });
    }
    let dst_row = g256_embedding_row_bytes(cols);
    let mut out = vec![0u8; rows * dst_row];
    let workers = worker_count(rows);
    let per = rows.div_ceil(workers);
    let results: Vec<Result<(), G256Error>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (w, chunk) in out.chunks_mut(per * dst_row).enumerate() {
            handles.push(s.spawn(move || {
                let mut nib = [0u16; 64];
                for (i, dst) in chunk.chunks_mut(dst_row).enumerate() {
                    let r = w * per + i;
                    let src = &raw[r * src_row..(r + 1) * src_row];
                    let (table, codes) = dst.split_at_mut(n_groups * 8);
                    for g in 0..n_groups {
                        let blk = &src[g * Q4K_BLOCK_BYTES..(g + 1) * Q4K_BLOCK_BYTES];
                        let info = q4_k_g256_block(blk)
                            .ok_or(G256Error::NotG256 { part: 0, block: r * n_groups + g })?;
                        table[g * 8..g * 8 + 4].copy_from_slice(&info.scale.to_le_bytes());
                        table[g * 8 + 4..g * 8 + 8].copy_from_slice(&info.offset().to_le_bytes());
                        block_nibbles(&blk[16..], &mut nib);
                        for (u, word) in nib.iter().enumerate() {
                            let at = g * 128 + u * 2;
                            codes[at..at + 2].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                }
                Ok(())
            }));
        }
        handles.into_iter().map(|h| h.join().expect("embedding pack worker panicked")).collect()
    });
    for r in results {
        r?;
    }
    Ok(out)
}

/// Code of (`row`, `col`) in a tile matrix.
pub fn g256_tile_code(tiles: &[u8], cols: usize, row: usize, col: usize) -> u8 {
    let n_groups = cols / GROUP_COLS;
    let tile = &tiles[((row / TILE_ROWS) * n_groups + col / GROUP_COLS) * GLM_TILE_BYTES..];
    let rr = row % TILE_ROWS;
    let c = col % GROUP_COLS;
    let lane = (rr % 8) * 4 + (c % 16) / 4;
    let nibble = (c % 4) + 4 * (rr / 8) + 8 * ((c % 32) / 16);
    let at = lane * 64 + (c / 32) * 8;
    let word = u64::from_le_bytes(tile[at..at + 8].try_into().unwrap());
    ((word >> (4 * nibble)) & 15) as u8
}

/// `(scale, c)` of `row` and column group `group` in a tile matrix, `c = 8 * scale - offset`.
pub fn g256_tile_scale(tiles: &[u8], cols: usize, row: usize, group: usize) -> (f32, f32) {
    let n_groups = cols / GROUP_COLS;
    let tile = &tiles[((row / TILE_ROWS) * n_groups + group) * GLM_TILE_BYTES..];
    let rr = row % TILE_ROWS;
    let at = 2048 + (rr % 8) * 16 + (rr / 8) * 8;
    (
        f32::from_le_bytes(tile[at..at + 4].try_into().unwrap()),
        f32::from_le_bytes(tile[at + 4..at + 8].try_into().unwrap()),
    )
}

/// One row of an embedding-layout table, dequantized as the kernel does (`scale * q - offset`).
pub fn g256_embedding_row(table: &[u8], cols: usize, row: usize, out: &mut [f32]) {
    let n_groups = cols / GROUP_COLS;
    let dst_row = g256_embedding_row_bytes(cols);
    let src = &table[row * dst_row..(row + 1) * dst_row];
    let (params, codes) = src.split_at(n_groups * 8);
    for (e, o) in out.iter_mut().enumerate().take(cols) {
        let g = e / GROUP_COLS;
        let scale = f32::from_le_bytes(params[g * 8..g * 8 + 4].try_into().unwrap());
        let offset = f32::from_le_bytes(params[g * 8 + 4..g * 8 + 8].try_into().unwrap());
        let q = (codes[e / 2] >> (4 * (e % 2))) & 15;
        *o = scale * q as f32 - offset;
    }
}

/// `W . codes * act_scale` with the arithmetic of `glm_gemm_kernel`: exact integer sums per 256
/// columns, one fused multiply-add pair per group, `split` partial sums over runs of column
/// groups that are scaled and then added in order.
pub fn g256_matvec_ref(
    tiles: &[u8],
    rows: usize,
    cols: usize,
    codes: &[i32],
    act_scale: f32,
    split: usize,
) -> Vec<f32> {
    assert_eq!(codes.len(), cols);
    let n_groups = cols / GROUP_COLS;
    let split = split.clamp(1, n_groups);
    let sums: Vec<i32> = codes.chunks(GROUP_COLS).map(|c| c.iter().sum()).collect();
    let mut out = vec![0.0f32; rows];
    for (row, o) in out.iter_mut().enumerate() {
        let mut total = 0.0f32;
        for seg in 0..split {
            let g0 = seg * n_groups / split;
            let g1 = (seg + 1) * n_groups / split;
            let mut acc = 0.0f32;
            for g in g0..g1 {
                let mut dot = 0i32;
                for (k, &a) in codes[g * GROUP_COLS..(g + 1) * GROUP_COLS].iter().enumerate() {
                    dot += g256_tile_code(tiles, cols, row, g * GROUP_COLS + k) as i32 * a;
                }
                let (scale, c) = g256_tile_scale(tiles, cols, row, g);
                let s = sums[g];
                acc = scale.mul_add((dot - 8 * s) as f32, c.mul_add(s as f32, acc));
            }
            let part = acc * act_scale;
            total = if seg == 0 { part } else { total + part };
        }
        *o = total;
    }
    out
}

/// Rows of one native QAT `NVFP4` matrix: raw `GgmlType::NVFP4` bytes (`(cols / 64) * 36` B/row)
/// paired with its per-tensor `F32` `.scale` multiplier.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4Part<'a> {
    pub raw: &'a [u8],
    pub rows: usize,
    pub global_scale: f32,
}

/// Rows of a general GGML matrix part for dynamic mixed-precision `G64` packing.
#[derive(Clone, Copy, Debug)]
pub struct MixedPart<'a> {
    pub ggml_type: GgmlType,
    pub raw: &'a [u8],
    pub rows: usize,
    pub global_scale: f32,
}

/// Target bit-width (`2`, `3`, or `4`) in `G64` tile layout for a given `GgmlType`, preserving
/// Unsloth Dynamic (`UD-*`) per-tensor precision allocation so 2-bit/3-bit models fit in 16 GB VRAM.
pub const fn g64_bits_for_type(ty: GgmlType) -> u8 {
    match ty {
        GgmlType::Q2_K
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ2_S
        | GgmlType::Q1_0
        | GgmlType::Q2_0
        | GgmlType::IQ1_S
        | GgmlType::IQ1_M
        | GgmlType::TQ1_0
        | GgmlType::TQ2_0 => 2,
        GgmlType::Q3_K | GgmlType::IQ3_XXS | GgmlType::IQ3_S => 3,
        _ => 4,
    }
}

/// Bytes of one `G64_4B` embedding row (`(cols / 64) * 4` FP16 `(scale, offset)` bytes + `cols / 2` nibble bytes).
pub const fn g64_embedding_row_bytes(cols: usize) -> usize {
    (cols / SUB_COLS) * 4 + cols / 2
}

/// Slices column range `[col0 .. col0 + col_len)` (`256`-column aligned) out of any GGML matrix
/// (`rows` rows of `full_cols` columns) for Row-Parallel `TP=2` sharding.
pub fn slice_ggml_cols(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    full_cols: usize,
    col0: usize,
    col_len: usize,
) -> Result<Vec<u8>, G256Error> {
    let bs = ty.block_size();
    let ts = ty.type_size();
    if rows == 0
        || full_cols == 0
        || col_len == 0
        || col0 + col_len > full_cols
        || !full_cols.is_multiple_of(GROUP_COLS)
        || !col0.is_multiple_of(GROUP_COLS)
        || !col_len.is_multiple_of(GROUP_COLS)
        || !GROUP_COLS.is_multiple_of(bs)
    {
        return Err(G256Error::BadShape {
            rows,
            cols: full_cols,
        });
    }
    let src_rb = (full_cols / bs) * ts;
    if raw.len() != rows * src_rb {
        return Err(G256Error::BadLength {
            part: 0,
            len: raw.len(),
            want: rows * src_rb,
        });
    }
    let dst_rb = (col_len / bs) * ts;
    let off_b = (col0 / bs) * ts;
    let mut out = vec![0u8; rows * dst_rb];
    for r in 0..rows {
        let src_row = &raw[r * src_rb + off_b..r * src_rb + off_b + dst_rb];
        out[r * dst_rb..(r + 1) * dst_rb].copy_from_slice(src_row);
    }
    Ok(out)
}

/// Losslessly repacks stacked `GgmlType::NVFP4` matrix parts into `GLM_WMODE_NVFP4` (`2,368` B/tile)
/// hardware `m16n8k64` `E2M1` + `UE4M3` + per-row `F32` `.scale` tiles.
pub fn pack_nvfp4_tiles(parts: &[Nvfp4Part<'_>], cols: usize) -> Result<Vec<u8>, G256Error> {
    let rows: usize = parts.iter().map(|p| p.rows).sum();
    if rows == 0 || cols == 0 || !rows.is_multiple_of(TILE_ROWS) || !cols.is_multiple_of(GROUP_COLS)
    {
        return Err(G256Error::BadShape { rows, cols });
    }
    let n_groups = cols / GROUP_COLS;
    let n_rt = rows / TILE_ROWS;
    let row_bytes = (cols / 64) * NVFP4_BLOCK_BYTES;
    for (i, p) in parts.iter().enumerate() {
        if p.raw.len() != p.rows * row_bytes {
            return Err(G256Error::BadLength {
                part: i,
                len: p.raw.len(),
                want: p.rows * row_bytes,
            });
        }
    }
    let mut row_src: Vec<(&[u8], f32)> = Vec::with_capacity(rows);
    for p in parts {
        for r in 0..p.rows {
            row_src.push((&p.raw[r * row_bytes..(r + 1) * row_bytes], p.global_scale));
        }
    }

    let mut out = vec![0u8; n_rt * n_groups * GLM_NVFP4_TILE_BYTES];
    let rt_bytes = n_groups * GLM_NVFP4_TILE_BYTES;
    let workers = worker_count(n_rt);
    let per = n_rt.div_ceil(workers);
    let row_src = &row_src;
    std::thread::scope(|s| {
        for (w, chunk) in out.chunks_mut(per * rt_bytes).enumerate() {
            s.spawn(move || {
                let mut nib64 = [0u8; 64];
                for (i, rt_out) in chunk.chunks_mut(rt_bytes).enumerate() {
                    let rt = w * per + i;
                    for rr in 0..TILE_ROWS {
                        let (raw, gscale) = row_src[rt * TILE_ROWS + rr];
                        let grp = rr % 8;
                        let half = rr / 8;
                        for g in 0..n_groups {
                            let tile = &mut rt_out
                                [g * GLM_NVFP4_TILE_BYTES..(g + 1) * GLM_NVFP4_TILE_BYTES];
                            for m in 0..4 {
                                let blk = &raw[(g * 4 + m) * NVFP4_BLOCK_BYTES
                                    ..(g * 4 + m + 1) * NVFP4_BLOCK_BYTES];
                                // 4 raw UE4M3 scale bytes for the 4 x 16-element sub-blocks of step64 `m`.
                                let sfa_at = 2048 + (grp * 2 + half) * 16 + m * 4;
                                tile[sfa_at..sfa_at + 4].copy_from_slice(&blk[0..4]);

                                // Unpack split-8 E2M1 nibbles of the 4 x 16-element sub-blocks.
                                for sb in 0..4 {
                                    let qs = &blk[4 + sb * 8..4 + (sb + 1) * 8];
                                    for j in 0..8 {
                                        nib64[sb * 16 + j] = qs[j] & 0x0F;
                                        nib64[sb * 16 + 8 + j] = qs[j] >> 4;
                                    }
                                }
                                let mut w8 = [0u32; 8];
                                for k in 0..8 {
                                    let mut word = 0u32;
                                    for j in 0..8 {
                                        word |= (nib64[k * 8 + j] as u32) << (4 * j);
                                    }
                                    w8[k] = word;
                                }
                                for tig in 0..4 {
                                    let lane = grp * 4 + tig;
                                    let base = (lane * 4 + m) * 16;
                                    tile[base + half * 4..base + half * 4 + 4]
                                        .copy_from_slice(&w8[tig].to_le_bytes());
                                    tile[base + 8 + half * 4..base + 8 + half * 4 + 4]
                                        .copy_from_slice(&w8[4 + tig].to_le_bytes());
                                }
                            }
                            let gs_at = 2304 + grp * 8 + half * 4;
                            tile[gs_at..gs_at + 4].copy_from_slice(&gscale.to_le_bytes());
                        }
                    }
                }
            });
        }
    });
    Ok(out)
}

#[inline]
fn quantize_subblock_64(vals: &[f32; 64], bits: u8) -> ([u8; 64], u32) {
    let max_q = ((1u32 << bits) - 1) as f32;
    let mut vmin = vals[0];
    let mut vmax = vals[0];
    for &v in &vals[1..] {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    // Branchless `(x.clamp(0.0, max_q) + 0.5) as u8` avoids external `libm::roundf` calls and
    // auto-vectorizes across 8-wide SIMD lanes. Only 2-bit (`max_q = 3`) needs a 2-point outlier clip.
    let (best_min, best_max) = if bits == 2 && vmax > vmin {
        let mid = 0.5 * (vmin + vmax);
        let half_span = 0.5 * (vmax - vmin);
        let mut b_min = vmin;
        let mut b_max = vmax;
        let mut b_err = f32::INFINITY;
        for alpha in [1.0f32, 0.90] {
            let cmin = mid - half_span * alpha;
            let cmax = mid + half_span * alpha;
            let sc = (cmax - cmin) / max_q;
            if sc <= 0.0 {
                continue;
            }
            let inv = 1.0 / sc;
            let mut err = 0.0f32;
            for &v in vals {
                let q = (((v - cmin) * inv).clamp(0.0, max_q) + 0.5) as u8 as f32;
                let d = sc.mul_add(q, cmin) - v;
                err += d * d;
            }
            if err < b_err {
                b_err = err;
                b_min = cmin;
                b_max = cmax;
            }
        }
        (b_min, b_max)
    } else {
        (vmin, vmax)
    };

    let raw_scale = if best_max > best_min {
        (best_max - best_min) / max_q
    } else {
        0.0
    };
    let raw_offset = -best_min; // w ~= scale * q - offset (so q=0 -> -offset = best_min)
    let sc64_h = f16::from_f32((raw_scale * 64.0).clamp(-65500.0, 65500.0));
    let neg_off64_h = f16::from_f32((-raw_offset * 64.0).clamp(-65500.0, 65500.0));

    let sc_exact = sc64_h.to_f32() * (1.0 / 64.0);
    let off_exact = -neg_off64_h.to_f32() * (1.0 / 64.0);
    let mut codes = [0u8; 64];
    if sc_exact > 0.0 {
        let inv = 1.0 / sc_exact;
        for (i, &v) in vals.iter().enumerate() {
            codes[i] = (((v + off_exact) * inv).clamp(0.0, max_q) + 0.5) as u8;
        }
    }
    let meta_bits = (sc64_h.to_bits() as u32) | ((neg_off64_h.to_bits() as u32) << 16);
    (codes, meta_bits)
}

/// Dequantizes and packs arbitrary homogeneous or mixed-precision GGML matrix parts into
/// `GLM_WMODE_G64_{4B,3B,2B}` (`2304`, `1792`, or `1280` B/tile) Tensor-Core tiles.
pub fn pack_g64_mixed_tiles(
    parts: &[MixedPart<'_>],
    cols: usize,
    force_bits: Option<u8>,
) -> Result<Vec<u8>, G256Error> {
    let rows: usize = parts.iter().map(|p| p.rows).sum();
    if rows == 0 || cols == 0 || !rows.is_multiple_of(TILE_ROWS) || !cols.is_multiple_of(GROUP_COLS)
    {
        return Err(G256Error::BadShape { rows, cols });
    }
    let mut auto_bits = 2u8;
    for (pi, p) in parts.iter().enumerate() {
        let bs = p.ggml_type.block_size();
        let ts = p.ggml_type.type_size();
        if !cols.is_multiple_of(bs) {
            return Err(G256Error::BadShape { rows: p.rows, cols });
        }
        let want = p.rows * (cols / bs) * ts;
        if p.raw.len() != want {
            return Err(G256Error::BadLength {
                part: pi,
                len: p.raw.len(),
                want,
            });
        }
        auto_bits = auto_bits.max(g64_bits_for_type(p.ggml_type));
    }
    let bits = force_bits.unwrap_or(auto_bits).clamp(2, 4);
    let (code_bytes, tile_bytes) = match bits {
        2 => (1024usize, GLM_G64_2B_TILE_BYTES),
        3 => (1536usize, GLM_G64_3B_TILE_BYTES),
        _ => (2048usize, GLM_G64_4B_TILE_BYTES),
    };

    let n_groups = cols / GROUP_COLS;
    let n_rt = rows / TILE_ROWS;
    let mut row_src: Vec<(usize, GgmlType, &[u8], f32)> = Vec::with_capacity(rows);
    for (pi, p) in parts.iter().enumerate() {
        let rb = (cols / p.ggml_type.block_size()) * p.ggml_type.type_size();
        for r in 0..p.rows {
            row_src.push((
                pi,
                p.ggml_type,
                &p.raw[r * rb..(r + 1) * rb],
                p.global_scale,
            ));
        }
    }

    let mut out = vec![0u8; n_rt * n_groups * tile_bytes];
    let rt_bytes = n_groups * tile_bytes;
    let workers = worker_count(n_rt);
    let per = n_rt.div_ceil(workers);
    let row_src = &row_src;
    let results: Vec<Result<(), G256Error>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (w, chunk) in out.chunks_mut(per * rt_bytes).enumerate() {
            handles.push(s.spawn(move || {
                let mut f_rows = vec![0.0f32; TILE_ROWS * cols];
                let mut tile_q = vec![0u8; TILE_ROWS * GROUP_COLS];
                for (i, rt_out) in chunk.chunks_mut(rt_bytes).enumerate() {
                    let rt = w * per + i;
                    for rr in 0..TILE_ROWS {
                        let (pi, ty, raw, gscale) = row_src[rt * TILE_ROWS + rr];
                        let dst_f = &mut f_rows[rr * cols..(rr + 1) * cols];
                        dequantize_row(ty, raw, dst_f).map_err(|e| G256Error::Dequant {
                            part: pi,
                            message: e.to_string(),
                        })?;
                        if gscale != 1.0 {
                            for v in dst_f.iter_mut() {
                                *v *= gscale;
                            }
                        }
                    }

                    for g in 0..n_groups {
                        let tile = &mut rt_out[g * tile_bytes..(g + 1) * tile_bytes];
                        for rr in 0..TILE_ROWS {
                            let grp = rr % 8;
                            let half = rr / 8;
                            let row_g =
                                &f_rows[rr * cols + g * GROUP_COLS..rr * cols + (g + 1) * GROUP_COLS];
                            for sub in 0..4 {
                                let sub_slice: &[f32; 64] = row_g[sub * 64..(sub + 1) * 64]
                                    .try_into()
                                    .expect("64 slice");
                                let (q64, meta_u32) = quantize_subblock_64(sub_slice, bits);
                                tile_q[rr * GROUP_COLS + sub * 64..rr * GROUP_COLS + (sub + 1) * 64]
                                    .copy_from_slice(&q64);
                                let meta_at = code_bytes + grp * 32 + sub * 8 + half * 4;
                                tile[meta_at..meta_at + 4]
                                    .copy_from_slice(&meta_u32.to_le_bytes());
                            }
                        }

                        // Pack `16 x 256` integer codes into exact lane/step Tensor-Core order.
                        for lane in 0..32usize {
                            let grp = lane / 4;
                            let tig = lane % 4;
                            for step in 0..8usize {
                                let mut q16 = [0u8; 16];
                                for n in 0..16usize {
                                    let rr = grp + 8 * ((n / 4) & 1);
                                    let c = 32 * step + 16 * (n / 8) + 4 * tig + (n % 4);
                                    q16[n] = tile_q[rr * GROUP_COLS + c];
                                }
                                match bits {
                                    4 => {
                                        let mut word = 0u64;
                                        for (n, &qv) in q16.iter().enumerate() {
                                            word |= (qv as u64) << (4 * n);
                                        }
                                        let at = lane * 64 + step * 8;
                                        tile[at..at + 8].copy_from_slice(&word.to_le_bytes());
                                    }
                                    3 => {
                                        let mut w2 = 0u32;
                                        let mut h1 = 0u16;
                                        for (n, &qv) in q16.iter().enumerate() {
                                            w2 |= ((qv & 3) as u32) << (2 * n);
                                            h1 |= ((qv >> 2) as u16) << n;
                                        }
                                        let at2 = lane * 32 + step * 4;
                                        tile[at2..at2 + 4].copy_from_slice(&w2.to_le_bytes());
                                        let at1 = 1024 + lane * 16 + step * 2;
                                        tile[at1..at1 + 2].copy_from_slice(&h1.to_le_bytes());
                                    }
                                    _ => {
                                        let mut w2 = 0u32;
                                        for (n, &qv) in q16.iter().enumerate() {
                                            w2 |= ((qv & 3) as u32) << (2 * n);
                                        }
                                        let at2 = lane * 32 + step * 4;
                                        tile[at2..at2 + 4].copy_from_slice(&w2.to_le_bytes());
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("mixed tile pack worker panicked"))
            .collect()
    });
    for r in results {
        r?;
    }
    Ok(out)
}

/// Packs any GGML `rows x cols` embedding matrix into compact `G64_4B` rows (`mode = 2` in `glm_embed_kernel`).
pub fn pack_g64_4b_embedding(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    global_scale: f32,
) -> Result<Vec<u8>, G256Error> {
    let bs = ty.block_size();
    let ts = ty.type_size();
    if rows == 0 || cols == 0 || !cols.is_multiple_of(GROUP_COLS) || !cols.is_multiple_of(bs) {
        return Err(G256Error::BadShape { rows, cols });
    }
    let src_row = (cols / bs) * ts;
    if raw.len() != rows * src_row {
        return Err(G256Error::BadLength {
            part: 0,
            len: raw.len(),
            want: rows * src_row,
        });
    }
    let n_sub = cols / SUB_COLS;
    let dst_row = g64_embedding_row_bytes(cols);
    let mut out = vec![0u8; rows * dst_row];
    let workers = worker_count(rows);
    let per = rows.div_ceil(workers);
    let results: Vec<Result<(), G256Error>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (w, chunk) in out.chunks_mut(per * dst_row).enumerate() {
            handles.push(s.spawn(move || {
                let mut f_row = vec![0.0f32; cols];
                for (i, dst) in chunk.chunks_mut(dst_row).enumerate() {
                    let r = w * per + i;
                    dequantize_row(ty, &raw[r * src_row..(r + 1) * src_row], &mut f_row).map_err(
                        |e| G256Error::Dequant {
                            part: 0,
                            message: e.to_string(),
                        },
                    )?;
                    if global_scale != 1.0 {
                        for v in &mut f_row {
                            *v *= global_scale;
                        }
                    }
                    let (table, nib) = dst.split_at_mut(n_sub * 4);
                    for sub in 0..n_sub {
                        let vals = &f_row[sub * SUB_COLS..(sub + 1) * SUB_COLS];
                        let mut vmin = vals[0];
                        let mut vmax = vals[0];
                        for &v in &vals[1..] {
                            if v < vmin {
                                vmin = v;
                            }
                            if v > vmax {
                                vmax = v;
                            }
                        }
                        let sc_h = f16::from_f32(if vmax > vmin {
                            (vmax - vmin) / 15.0
                        } else {
                            0.0
                        });
                        let off_h = f16::from_f32(-vmin);
                        table[sub * 4..sub * 4 + 2].copy_from_slice(&sc_h.to_le_bytes());
                        table[sub * 4 + 2..sub * 4 + 4].copy_from_slice(&off_h.to_le_bytes());
                        let sc = sc_h.to_f32();
                        let off = off_h.to_f32();
                        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                        for pair in 0..(SUB_COLS / 2) {
                            let q0 = if sc > 0.0 {
                                (((vals[2 * pair] + off) * inv).clamp(0.0, 15.0) + 0.5) as u8
                            } else {
                                0
                            };
                            let q1 = if sc > 0.0 {
                                (((vals[2 * pair + 1] + off) * inv).clamp(0.0, 15.0) + 0.5) as u8
                            } else {
                                0
                            };
                            nib[sub * 32 + pair] = q0 | (q1 << 4);
                        }
                    }
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("g64 embedding pack worker panicked"))
            .collect()
    });
    for r in results {
        r?;
    }
    Ok(out)
}

/// Dequantizes one row of a `G64_4B` embedding table identically to `glm_embed_kernel` (`mode == 2`).
pub fn g64_embedding_row(table: &[u8], cols: usize, row: usize, out: &mut [f32]) {
    let n_sub = cols / SUB_COLS;
    let dst_row = g64_embedding_row_bytes(cols);
    let src = &table[row * dst_row..(row + 1) * dst_row];
    let (params, codes) = src.split_at(n_sub * 4);
    for (e, o) in out.iter_mut().enumerate().take(cols) {
        let sub = e / SUB_COLS;
        let sc = f16::from_le_bytes([params[sub * 4], params[sub * 4 + 1]]).to_f32();
        let off = f16::from_le_bytes([params[sub * 4 + 2], params[sub * 4 + 3]]).to_f32();
        let q = (codes[e / 2] >> (4 * (e % 2))) & 15;
        *o = sc * (q as f32) - off;
    }
}

/// Reference evaluation of `glm_gemm_g64_kernel` / `glm_fast_g64_tiled_kernel` (`bits` in `2..=4`).
pub fn g64_matvec_ref(
    tiles: &[u8],
    rows: usize,
    cols: usize,
    bits: u8,
    codes: &[i32],
    act_scale: f32,
) -> Vec<f32> {
    fn expand2(b16: u32) -> u32 {
        let mut v = b16 & 0xFFFF;
        v = (v | (v << 8)) & 0x00FF_00FF;
        v = (v | (v << 4)) & 0x0F0F_0F0F;
        (v | (v << 2)) & 0x3333_3333
    }
    fn expand1_b2(b8: u32) -> u32 {
        let mut v = b8 & 0xFF;
        v = (v | (v << 12)) & 0x000F_000F;
        v = (v | (v << 6)) & 0x0303_0303;
        ((v | (v << 3)) & 0x1111_1111) << 2
    }

    assert_eq!(codes.len(), cols);
    let (code_bytes, tile_bytes) = match bits {
        2 => (1024usize, GLM_G64_2B_TILE_BYTES),
        3 => (1536usize, GLM_G64_3B_TILE_BYTES),
        _ => (2048usize, GLM_G64_4B_TILE_BYTES),
    };
    let n_groups = cols / GROUP_COLS;
    let sums64: Vec<i32> = codes.chunks(SUB_COLS).map(|c| c.iter().sum()).collect();
    let mut out = vec![0.0f32; rows];

    for rt in 0..(rows / TILE_ROWS) {
        let mut acc = [0.0f32; TILE_ROWS];
        for g in 0..n_groups {
            let tile = &tiles[(rt * n_groups + g) * tile_bytes..(rt * n_groups + g + 1) * tile_bytes];
            // Unpack codes using the exact CUDA bit-expansion functions.
            let mut uq = [[0i32; GROUP_COLS]; TILE_ROWS];
            for lane in 0..32usize {
                let grp = lane / 4;
                let tig = lane % 4;
                for s in 0..8usize {
                    let (lo, hi) = match bits {
                        4 => {
                            let at = lane * 64 + s * 8;
                            let lo = u32::from_le_bytes(tile[at..at + 4].try_into().unwrap());
                            let hi = u32::from_le_bytes(tile[at + 4..at + 8].try_into().unwrap());
                            (lo, hi)
                        }
                        3 => {
                            let at2 = lane * 32 + s * 4;
                            let w2 = u32::from_le_bytes(tile[at2..at2 + 4].try_into().unwrap());
                            let at1 = 1024 + lane * 16 + s * 2;
                            let h16 = u16::from_le_bytes(tile[at1..at1 + 2].try_into().unwrap()) as u32;
                            (
                                expand2(w2) | expand1_b2(h16),
                                expand2(w2 >> 16) | expand1_b2(h16 >> 8),
                            )
                        }
                        _ => {
                            let at2 = lane * 32 + s * 4;
                            let w2 = u32::from_le_bytes(tile[at2..at2 + 4].try_into().unwrap());
                            (expand2(w2), expand2(w2 >> 16))
                        }
                    };
                    let word = (lo as u64) | ((hi as u64) << 32);
                    for n in 0..16usize {
                        let rr = grp + 8 * ((n / 4) & 1);
                        let c = 32 * s + 16 * (n / 8) + 4 * tig + (n % 4);
                        uq[rr][c] = ((word >> (4 * n)) & 0xF) as i32;
                    }
                }
            }
            for rr in 0..TILE_ROWS {
                let grp = rr % 8;
                let half = rr / 8;
                for sub in 0..4usize {
                    let meta_at = code_bytes + grp * 32 + sub * 8 + half * 4;
                    let sc64 = f16::from_le_bytes([tile[meta_at], tile[meta_at + 1]]).to_f32();
                    let neg_off64 =
                        f16::from_le_bytes([tile[meta_at + 2], tile[meta_at + 3]]).to_f32();
                    let mut dot = 0i32;
                    for k in 0..SUB_COLS {
                        dot += uq[rr][sub * SUB_COLS + k] * codes[g * GROUP_COLS + sub * SUB_COLS + k];
                    }
                    let sg = sums64[g * 4 + sub];
                    acc[rr] = sc64.mul_add(dot as f32, neg_off64.mul_add(sg as f32, acc[rr]));
                }
            }
        }
        for rr in 0..TILE_ROWS {
            out[rt * TILE_ROWS + rr] = acc[rr] * (act_scale * (1.0 / 64.0));
        }
    }
    out
}

/// Reference evaluation of `glm_gemm_nvfp4_s8_kernel` on `GLM_WMODE_NVFP4` (`2,368` B/tile).
pub fn nvfp4_matvec_ref(
    tiles: &[u8],
    rows: usize,
    cols: usize,
    codes: &[i32],
    act_scale: f32,
) -> Vec<f32> {
    assert_eq!(codes.len(), cols);
    let n_groups = cols / GROUP_COLS;
    let mut out = vec![0.0f32; rows];
    for rt in 0..(rows / TILE_ROWS) {
        let mut acc = [0.0f32; TILE_ROWS];
        for g in 0..n_groups {
            let tile = &tiles[(rt * n_groups + g) * GLM_NVFP4_TILE_BYTES
                ..(rt * n_groups + g + 1) * GLM_NVFP4_TILE_BYTES];
            for rr in 0..TILE_ROWS {
                let grp = rr % 8;
                let half = rr / 8;
                let gs_at = 2304 + grp * 8 + half * 4;
                let gscale = f32::from_le_bytes(tile[gs_at..gs_at + 4].try_into().unwrap());
                for m in 0..4usize {
                    let sfa_at = 2048 + (grp * 2 + half) * 16 + m * 4;
                    let sfa_bytes = &tile[sfa_at..sfa_at + 4];
                    for q in 0..4usize {
                        let sc = ue4m3_to_fp32_half(sfa_bytes[q]) * gscale;
                        let mut dot = 0i32;
                        for j in 0..16usize {
                            let col_in_m = q * 16 + j;
                            let k8 = col_in_m / 8;
                            let j_in_8 = col_in_m % 8;
                            let tig = k8 % 4;
                            let second_half = k8 / 4;
                            let lane = grp * 4 + tig;
                            let w_at = (lane * 4 + m) * 16 + second_half * 8 + half * 4;
                            let word = u32::from_le_bytes(tile[w_at..w_at + 4].try_into().unwrap());
                            let nib = ((word >> (4 * j_in_8)) & 0xF) as usize;
                            let s8_val = KVALUES_MXFP4[nib] as i32;
                            dot += s8_val * codes[g * GROUP_COLS + m * 64 + col_in_m];
                        }
                        acc[rr] = sc.mul_add(dot as f32, acc[rr]);
                    }
                }
            }
        }
        for rr in 0..TILE_ROWS {
            out[rt * TILE_ROWS + rr] = acc[rr] * act_scale;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{dequantize_row, q4_k_block_codes, quantize_row_q4_k_g256, GgmlType};

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn random_matrix(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
        let mut st = seed;
        let mut raw = Vec::new();
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row: Vec<f32> = (0..cols).map(|_| lcg(&mut st) * 0.07 + 0.01).collect();
            let m = [1u8, 9, 21, 63][r % 4];
            let q = quantize_row_q4_k_g256(&row, m).unwrap();
            dequantize_row(GgmlType::Q4_K, &q, &mut deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&q);
        }
        (raw, deq)
    }

    #[test]
    fn tiles_hold_every_code_and_scale() {
        let (rows, cols) = (32usize, 768usize);
        let (raw, _) = random_matrix(rows, cols, 7);
        // Two stacked parts must give the same tiles as one matrix.
        let cut = 16 * (cols / 256) * Q4K_BLOCK_BYTES;
        let whole = pack_g256_tiles(&[G256Part { raw: &raw, rows }], cols).unwrap();
        let parts = pack_g256_tiles(
            &[G256Part { raw: &raw[..cut], rows: 16 }, G256Part { raw: &raw[cut..], rows: 16 }],
            cols,
        )
        .unwrap();
        assert_eq!(whole, parts);
        assert_eq!(whole.len(), g256_tiles_len(rows, cols));

        let mut codes = [0u8; 256];
        for r in 0..rows {
            for g in 0..cols / 256 {
                let blk = &raw[(r * (cols / 256) + g) * 144..][..144];
                q4_k_block_codes(blk, &mut codes);
                let info = q4_k_g256_block(blk).unwrap();
                for (k, &q) in codes.iter().enumerate() {
                    assert_eq!(g256_tile_code(&whole, cols, r, g * 256 + k), q, "row {r} col {}", g * 256 + k);
                }
                let (scale, c) = g256_tile_scale(&whole, cols, r, g);
                assert_eq!(scale.to_bits(), info.scale.to_bits());
                assert_eq!(c.to_bits(), (8.0f32 * info.scale - info.offset()).to_bits());
            }
        }
    }

    #[test]
    fn tile_nibble_order_matches_the_documented_operand_order() {
        // glimmer_api.h: in the u64 of lane L and step s, nibble n is row (L / 4) + 8 * ((n / 4) & 1),
        // column 32 s + 16 * (n / 8) + 4 * (L % 4) + (n % 4).
        let (rows, cols) = (16usize, 256usize);
        let (raw, _) = random_matrix(rows, cols, 11);
        let tiles = pack_g256_tiles(&[G256Part { raw: &raw, rows }], cols).unwrap();
        let mut codes = [0u8; 256];
        for lane in 0..32 {
            for step in 0..8 {
                let at = lane * 64 + step * 8;
                let word = u64::from_le_bytes(tiles[at..at + 8].try_into().unwrap());
                for n in 0..16 {
                    let row = lane / 4 + 8 * ((n / 4) & 1);
                    let col = 32 * step + 16 * (n / 8) + 4 * (lane % 4) + (n % 4);
                    q4_k_block_codes(&raw[row * 144..(row + 1) * 144], &mut codes);
                    assert_eq!(((word >> (4 * n)) & 15) as u8, codes[col]);
                }
            }
        }
    }

    #[test]
    fn embedding_rows_dequantize_bit_exactly() {
        let (rows, cols) = (9usize, 512usize);
        let (raw, deq) = random_matrix(rows, cols, 3);
        let table = pack_g256_embedding(&raw, rows, cols).unwrap();
        assert_eq!(table.len(), rows * g256_embedding_row_bytes(cols));
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            g256_embedding_row(&table, cols, r, &mut row);
            for c in 0..cols {
                assert_eq!(row[c].to_bits(), deq[r * cols + c].to_bits(), "row {r} col {c}");
            }
        }
    }

    #[test]
    fn integer_matvec_matches_the_float_form() {
        let (rows, cols) = (48usize, 1024usize);
        let (raw, deq) = random_matrix(rows, cols, 5);
        let tiles = pack_g256_tiles(&[G256Part { raw: &raw, rows }], cols).unwrap();
        let mut st = 99u64;
        for (lim, act_scale) in [(127i32, 0.0123f32), (32639, 4.1e-5)] {
            let codes: Vec<i32> = (0..cols).map(|_| (lcg(&mut st) * lim as f32).round() as i32).collect();
            for split in [1usize, 2, 4] {
                let got = g256_matvec_ref(&tiles, rows, cols, &codes, act_scale, split);
                for r in 0..rows {
                    let mut want = 0.0f64;
                    let mut mag = 0.0f64;
                    for k in 0..cols {
                        let term = deq[r * cols + k] as f64 * (codes[k] as f64 * act_scale as f64);
                        want += term;
                        mag += term.abs();
                    }
                    assert!(
                        (got[r] as f64 - want).abs() <= 2e-5 * mag + 1e-6,
                        "lim {lim} split {split} row {r}: {} vs {want}",
                        got[r]
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_bad_shapes_and_other_q4k() {
        let (raw, _) = random_matrix(16, 256, 1);
        assert!(matches!(
            pack_g256_tiles(&[G256Part { raw: &raw[..8 * 144], rows: 8 }], 256),
            Err(G256Error::BadShape { .. })
        ));
        assert!(matches!(
            pack_g256_tiles(&[G256Part { raw: &raw[..100], rows: 16 }], 256),
            Err(G256Error::BadLength { .. })
        ));
        // A sub-block scale other than 1.
        let mut bad = raw.clone();
        bad[5 * 144 + 4] = (bad[5 * 144 + 4] & 0xC0) | 2;
        assert_eq!(
            pack_g256_tiles(&[G256Part { raw: &bad, rows: 16 }], 256),
            Err(G256Error::NotG256 { part: 0, block: 5 })
        );
        assert_eq!(pack_g256_embedding(&bad, 16, 256), Err(G256Error::NotG256 { part: 0, block: 5 }));
    }

    #[test]
    fn nvfp4_tiles_match_dequantized_nvfp4_dot_product() {
        use loopy_gguf::quantize_row_nvfp4;
        let (rows, cols) = (32usize, 512usize);
        let mut st = 42u64;
        let mut raw0 = Vec::new();
        let mut raw1 = Vec::new();
        let gs0 = 7.5e-5f32;
        let gs1 = 1.2e-4f32;
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let gs = if r < 16 { gs0 } else { gs1 };
            let unscaled: Vec<f32> = (0..cols).map(|_| lcg(&mut st) * 120.0).collect();
            let q = quantize_row_nvfp4(&unscaled).unwrap();
            dequantize_row(GgmlType::NVFP4, &q, &mut deq[r * cols..(r + 1) * cols]).unwrap();
            for v in &mut deq[r * cols..(r + 1) * cols] {
                *v *= gs;
            }
            if r < 16 {
                raw0.extend_from_slice(&q);
            } else {
                raw1.extend_from_slice(&q);
            }
        }
        let tiles = pack_nvfp4_tiles(
            &[
                Nvfp4Part { raw: &raw0, rows: 16, global_scale: gs0 },
                Nvfp4Part { raw: &raw1, rows: 16, global_scale: gs1 },
            ],
            cols,
        )
        .unwrap();
        assert_eq!(tiles.len(), (rows / 16) * (cols / 256) * GLM_NVFP4_TILE_BYTES);

        let codes: Vec<i32> = (0..cols).map(|_| (lcg(&mut st) * 127.0).round() as i32).collect();
        let act_scale = 0.015f32;
        let got = nvfp4_matvec_ref(&tiles, rows, cols, &codes, act_scale);
        for r in 0..rows {
            let want: f64 = (0..cols)
                .map(|c| deq[r * cols + c] as f64 * (codes[c] as f64 * act_scale as f64))
                .sum();
            assert!(
                (got[r] as f64 - want).abs() < 1e-5,
                "row {r}: got {} vs want {want}",
                got[r]
            );
        }
    }

    #[test]
    fn g64_mixed_2_3_4_bit_tiles_and_embedding_reconstruct_accurately() {
        use loopy_gguf::quantize_row_q8_0;
        let (rows, cols) = (16usize, 512usize);
        let mut st = 12345u64;
        let mut f_orig = vec![0.0f32; rows * cols];
        let mut q8_raw = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                f_orig[r * cols + c] = lcg(&mut st) * 0.08;
            }
            q8_raw.extend_from_slice(&quantize_row_q8_0(&f_orig[r * cols..(r + 1) * cols]).unwrap());
        }

        let codes: Vec<i32> = (0..cols).map(|_| (lcg(&mut st) * 127.0).round() as i32).collect();
        let act_scale = 0.02f32;
        let want: Vec<f32> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| f_orig[r * cols + c] * (codes[c] as f32 * act_scale))
                    .sum()
            })
            .collect();

        // 1/15 = 0.0667 (4-bit), 1/7 = 0.1429 (3-bit), 1/3 = 0.3333 (2-bit) on Uniform[-A, A].
        for (bits, want_tile_b, rel_tol) in [
            (4u8, GLM_G64_4B_TILE_BYTES, 0.075f32),
            (3u8, GLM_G64_3B_TILE_BYTES, 0.155f32),
            (2u8, GLM_G64_2B_TILE_BYTES, 0.355f32),
        ] {
            let tiles = pack_g64_mixed_tiles(
                &[MixedPart {
                    ggml_type: GgmlType::Q8_0,
                    raw: &q8_raw,
                    rows,
                    global_scale: 1.0,
                }],
                cols,
                Some(bits),
            )
            .unwrap();
            assert_eq!(tiles.len(), (rows / 16) * (cols / 256) * want_tile_b);
            let got = g64_matvec_ref(&tiles, rows, cols, bits, &codes, act_scale);
            let norm_want: f32 = want.iter().map(|x| x * x).sum::<f32>().sqrt();
            let norm_err: f32 = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            assert!(
                norm_err <= rel_tol * norm_want,
                "bits={bits}: relative L2 error {:.4} exceeded {rel_tol}",
                norm_err / norm_want
            );
        }

        // G64_4B embedding roundtrip
        let emb_table = pack_g64_4b_embedding(GgmlType::Q8_0, &q8_raw, rows, cols, 1.0).unwrap();
        assert_eq!(emb_table.len(), rows * g64_embedding_row_bytes(cols));
        let mut r_out = vec![0.0f32; cols];
        g64_embedding_row(&emb_table, cols, 3, &mut r_out);
        for c in 0..cols {
            assert!(
                (r_out[c] - f_orig[3 * cols + c]).abs() < 0.015,
                "col {c}: {} vs {}",
                r_out[c],
                f_orig[3 * cols + c]
            );
        }
    }

    #[test]
    fn nvfp4_shortlist_repack_formula_matches_direct_pack() {
        let (full_rows, cols) = (64usize, 512usize);
        let n_groups = cols / GROUP_COLS;
        let blocks_per_row = cols / 64;
        let row_bytes = blocks_per_row * NVFP4_BLOCK_BYTES;
        let mut st = 0x5090_120Au64;
        let mut raw_rows: Vec<(Vec<u8>, f32)> = Vec::with_capacity(full_rows);
        for r in 0..full_rows {
            let mut row = vec![0u8; row_bytes];
            for b in &mut row {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (st >> 33) as u8;
            }
            let gscale = 0.25f32 + (r as f32) * 0.03125f32;
            raw_rows.push((row, gscale));
        }

        let full_parts: Vec<Nvfp4Part<'_>> = raw_rows
            .iter()
            .map(|(raw, gs)| Nvfp4Part {
                raw: raw.as_slice(),
                rows: 1,
                global_scale: *gs,
            })
            .collect();
        let full_tiles = pack_nvfp4_tiles(&full_parts, cols).unwrap();

        // Pick 32 sorted rows mixing odd/even `src_grp` and `src_half` (`0` vs `1`) across all 4 source tiles.
        let row_map: Vec<u32> = vec![
            0, 1, 3, 7, 8, 9, 12, 15,
            16, 18, 21, 23, 24, 27, 30, 31,
            33, 35, 36, 39, 40, 42, 45, 47,
            48, 50, 52, 55, 57, 59, 61, 63,
        ];
        assert_eq!(row_map.len(), 32);
        let sub_parts: Vec<Nvfp4Part<'_>> = row_map
            .iter()
            .map(|&idx| {
                let (ref raw, gs) = raw_rows[idx as usize];
                Nvfp4Part {
                    raw: raw.as_slice(),
                    rows: 1,
                    global_scale: gs,
                }
            })
            .collect();
        let want_tiles = pack_nvfp4_tiles(&sub_parts, cols).unwrap();

        // Simulate `glm_repack_head_shortlist_kernel` (`GLM_WMODE_NVFP4`) across `grid(n_rt=2, n_groups=2)` and `block(256)`.
        let dst_n_rt = row_map.len() / TILE_ROWS;
        let mut got_tiles = vec![0u8; dst_n_rt * n_groups * GLM_NVFP4_TILE_BYTES];
        let read_u32 = |buf: &[u8], word_idx: usize| -> u32 {
            let off = word_idx * 4;
            u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
        };
        let write_u32 = |buf: &mut [u8], word_idx: usize, val: u32| {
            let off = word_idx * 4;
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        for dst_rt in 0..dst_n_rt {
            for g in 0..n_groups {
                for tid in 0..256usize {
                    let dst_rr = tid >> 4;
                    let sub = tid & 15;
                    let full_row = row_map[dst_rt * 16 + dst_rr] as usize;
                    let src_rt = full_row >> 4;
                    let src_rr = full_row & 15;
                    let src_grp = src_rr & 7;
                    let src_half = src_rr >> 3;
                    let dst_grp = dst_rr & 7;
                    let dst_half = dst_rr >> 3;

                    let st_off = (src_rt * n_groups + g) * GLM_NVFP4_TILE_BYTES;
                    let dt_off = (dst_rt * n_groups + g) * GLM_NVFP4_TILE_BYTES;
                    let st_slice = &full_tiles[st_off..st_off + GLM_NVFP4_TILE_BYTES];
                    let dt_slice = &mut got_tiles[dt_off..dt_off + GLM_NVFP4_TILE_BYTES];

                    let tig = sub >> 2;
                    let m = sub & 3;
                    let s_base = ((src_grp * 4 + tig) * 4 + m) * 4 + src_half;
                    let d_base = ((dst_grp * 4 + tig) * 4 + m) * 4 + dst_half;
                    write_u32(dt_slice, d_base, read_u32(st_slice, s_base));
                    write_u32(dt_slice, d_base + 2, read_u32(st_slice, s_base + 2));
                    if sub < 4 {
                        let s_sf = 512 + (src_grp * 2 + src_half) * 4 + sub;
                        let d_sf = 512 + (dst_grp * 2 + dst_half) * 4 + sub;
                        write_u32(dt_slice, d_sf, read_u32(st_slice, s_sf));
                    }
                    if sub == 0 {
                        let s_gs = 576 + src_grp * 2 + src_half;
                        let d_gs = 576 + dst_grp * 2 + dst_half;
                        write_u32(dt_slice, d_gs, read_u32(st_slice, s_gs));
                    }
                }
            }
        }
        assert_eq!(got_tiles, want_tiles);
    }

    #[test]
    fn nvfp4_unit_scale_block16_kv_lut_roundtrip_and_2m_budget() {
        // 1. Exact VRAM byte budget: (64B E2M1 + 8B UE4M3) * 2 KV heads * 2 (K+V) = 288 B/layer/tok.
        //    Across Muse-Glimmer-1.5-30B's 13 Global NoPE layers: 3,744 B/tok (3.65625 KiB/tok).
        let head_dim = 128usize;
        let n_kv_heads = 2usize;
        let n_global_layers = 13usize;
        let bytes_per_layer_tok = n_kv_heads * 2 * (head_dim / 2 + head_dim / 16);
        assert_eq!(bytes_per_layer_tok, 288);
        let bytes_per_tok = n_global_layers * bytes_per_layer_tok;
        assert_eq!(bytes_per_tok, 3_744);
        let tokens_in_8_gib = (8usize << 30) / bytes_per_tok;
        assert!(
            tokens_in_8_gib > 2_200_000,
            "8 GiB Global NVFP4 KV pool holds {tokens_in_8_gib} tokens (> 2.0M target)"
        );

        // 2. Host mirror of `e2m1x4_to_h2_unit` 4-instruction `__byte_perm` LUT in `glimmer_internal.cuh`.
        let byte_perm = |a: u32, b: u32, sel: u32| -> u32 {
            let bytes = [
                (a & 0xFF) as u8,
                ((a >> 8) & 0xFF) as u8,
                ((a >> 16) & 0xFF) as u8,
                ((a >> 24) & 0xFF) as u8,
                (b & 0xFF) as u8,
                ((b >> 8) & 0xFF) as u8,
                ((b >> 16) & 0xFF) as u8,
                ((b >> 24) & 0xFF) as u8,
            ];
            let b0 = bytes[(sel & 7) as usize] as u32;
            let b1 = bytes[((sel >> 4) & 7) as usize] as u32;
            let b2 = bytes[((sel >> 8) & 7) as usize] as u32;
            let b3 = bytes[((sel >> 12) & 7) as usize] as u32;
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        };
        for nib in 0u32..16u32 {
            let c16 = nib | ((nib ^ 5) << 4) | ((nib ^ 10) << 8) | ((nib ^ 15) << 12);
            let m4 = c16 & 0x7777;
            let hi_pos = byte_perm(0x3E3C_3800, 0x4644_4240, m4);
            let hi_neg = byte_perm(0xBEBC_B800, 0xC6C4_C2C0, m4);
            let hi4 = byte_perm(hi_pos, hi_neg, 0x3210 | ((c16 & 0x8888) >> 1));
            let b01 = byte_perm(0, hi4, 0x5140);
            let b23 = byte_perm(0, hi4, 0x7362);
            let got = [
                f16::from_bits((b01 & 0xFFFF) as u16).to_f32(),
                f16::from_bits((b01 >> 16) as u16).to_f32(),
                f16::from_bits((b23 & 0xFFFF) as u16).to_f32(),
                f16::from_bits((b23 >> 16) as u16).to_f32(),
            ];
            let codes = [nib, nib ^ 5, nib ^ 10, nib ^ 15];
            for (g, &c) in got.iter().zip(&codes) {
                let want = (KVALUES_MXFP4[c as usize] as f32) * 0.5f32;
                assert_eq!(g.to_bits(), want.to_bits(), "nibble {c}: got {g} vs want {want}");
            }
        }

        // 3. Roundtrip Block-16 `NVFP4` (`E2M1 + ceil UE4M3`) quantization on `head_dim = 128`.
        let ue4m3_up = |s: f32| -> u8 {
            if !(s > 0.0) {
                return 0;
            }
            if s >= 448.0 {
                return 0x7E;
            }
            let bits = s.to_bits();
            let be = ((bits >> 23) & 0xFF) as i32;
            let mant = bits & 0x007F_FFFF;
            let e_unbiased = be - 127;
            if e_unbiased < -9 {
                return 1;
            }
            if e_unbiased < -6 {
                let shift = (-6 - e_unbiased) as u32;
                let full_m = 0x0080_0000u32 | mant;
                let step = 1u32 << (20 + shift);
                let mut m = (full_m + (step - 1)) >> (20 + shift);
                if m >= (1u32 << (3 - shift)) {
                    return 0x08;
                }
                if m == 0 {
                    m = 1;
                }
                return m as u8;
            }
            let mut e4 = (e_unbiased + 7) as u32;
            let mut m3 = (mant + 0x000F_FFFF) >> 20;
            if m3 >= 8 {
                m3 = 0;
                e4 += 1;
            }
            if e4 > 15 || (e4 == 15 && m3 >= 7) {
                return 0x7E;
            }
            ((e4 << 3) | m3) as u8
        };
        let quant_e2m1 = |x: f32| -> u8 {
            let sgn = if x < 0.0 { 8u8 } else { 0u8 };
            let a = x.abs();
            let mag = if a <= 0.25 {
                0
            } else if a < 0.75 {
                1
            } else if a <= 1.25 {
                2
            } else if a < 1.75 {
                3
            } else if a <= 2.5 {
                4
            } else if a < 3.5 {
                5
            } else if a <= 5.0 {
                6
            } else {
                7
            };
            sgn | mag
        };

        let mut st = 0x2026_0700u64;
        let orig: Vec<f32> = (0..head_dim).map(|_| lcg(&mut st) * 3.2).collect();
        let mut recon = vec![0.0f32; head_dim];
        for blk in 0..(head_dim / 16) {
            let slice = &orig[blk * 16..(blk + 1) * 16];
            let amax = slice.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
            let sf_u8 = ue4m3_up(amax / 6.0);
            let sf = ue4m3_to_fp32_half(sf_u8) * 2.0;
            assert!(sf * 6.0 + 1e-6 >= amax, "ceil UE4M3 scale prevents clipping ({sf}*6 < {amax})");
            let inv_sf = if sf > 0.0 { 1.0 / sf } else { 0.0 };
            for i in 0..16 {
                let c = quant_e2m1(slice[i] * inv_sf);
                recon[blk * 16 + i] = ((KVALUES_MXFP4[c as usize] as f32) * 0.5f32) * sf;
            }
        }
        let dot: f32 = orig.iter().zip(&recon).map(|(a, b)| a * b).sum();
        let n_orig: f32 = orig.iter().map(|a| a * a).sum::<f32>().sqrt();
        let n_rec: f32 = recon.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos = dot / (n_orig * n_rec);
        assert!(cos > 0.992, "expected Block-16 NVFP4 KV cosine similarity > 0.992, got {cos:.5}");
    }

    #[test]
    fn g256_intrak_preseeded_s8_tensor_core_matches_matvec_ref_bit_exactly() {
        let (rows, cols) = (32usize, 1536usize); // 6 groups -> exact 6-warp Intra-CTA Split-K
        let (raw, _) = random_matrix(rows, cols, 77);
        let tiles = pack_g256_tiles(&[G256Part { raw: &raw, rows }], cols).unwrap();
        let mut st = 0x3090_4090u64;
        let codes: Vec<i32> = (0..cols)
            .map(|_| (lcg(&mut st) * 127.0).round().clamp(-127.0, 127.0) as i32)
            .collect();
        let act_scale = 0.01875f32;

        // Simulate `glm_gemm_g256_intrak_s8_kernel` (`KWARPS = 6`, `spread4` unsigned nibbles in `s8`,
        // pre-seeded `c_init = -8 * gsum` in `mma.s32.s8.s8.s32`, and SMEM reduction over `w = 0..6`).
        const KWARPS: usize = 6;
        let n_groups = cols / GROUP_COLS;
        let mut got = vec![0.0f32; rows];
        for (row, out_r) in got.iter_mut().enumerate() {
            let mut sm_red = [0.0f32; KWARPS];
            for (warp, warp_out) in sm_red.iter_mut().enumerate() {
                let g0 = warp * n_groups / KWARPS;
                let g1 = (warp + 1) * n_groups / KWARPS;
                let mut acc = 0.0f32;
                for g in g0..g1 {
                    let gsum: i32 = codes[g * GROUP_COLS..(g + 1) * GROUP_COLS].iter().sum();
                    // Pre-seeded s32 Tensor Core accumulator (`c = -8 * gsum`) + unsigned 4-bit `s8` MMA:
                    let mut tc_acc: i32 = -8 * gsum;
                    for k in 0..GROUP_COLS {
                        let w_u4_as_s8 = g256_tile_code(&tiles, cols, row, g * GROUP_COLS + k) as i8 as i32;
                        let a_s8 = codes[g * GROUP_COLS + k] as i8 as i32;
                        tc_acc += w_u4_as_s8 * a_s8;
                    }
                    let (scale, c_bias) = g256_tile_scale(&tiles, cols, row, g);
                    acc = scale.mul_add(tc_acc as f32, c_bias.mul_add(gsum as f32, acc));
                }
                *warp_out = acc;
            }
            let sum_all: f32 = sm_red.iter().sum();
            *out_r = sum_all * act_scale;
        }

        let ref_split1 = g256_matvec_ref(&tiles, rows, cols, &codes, act_scale, 1);
        for r in 0..rows {
            assert!(
                (got[r] - ref_split1[r]).abs() <= 1e-5 * ref_split1[r].abs() + 1e-6,
                "row {r}: intrak={} vs ref={}",
                got[r],
                ref_split1[r]
            );
        }
    }
}
