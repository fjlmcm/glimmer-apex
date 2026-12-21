use half::f16;
use serde::{Deserialize, Serialize};

use crate::error::{CudaError, Result};

pub const CUDA_Q4_BLOCK_SIZE: usize = 32;
pub const CUDA_Q4_QS_BYTES: usize = 16; // 4 x u32 = uint4
pub const CUDA_Q4_SCALE_BYTES: usize = 2; // f16
pub const CUDA_Q4_BLOCK_BYTES: usize = CUDA_Q4_QS_BYTES + CUDA_Q4_SCALE_BYTES;

pub const CUDA_Q6K_BLOCK_SIZE: usize = 256;
pub const CUDA_Q6K_QL_BYTES: usize = 128;
pub const CUDA_Q6K_QH_BYTES: usize = 64;
pub const CUDA_Q6K_SCALES_BYTES: usize = 16;
pub const CUDA_Q6K_D_BYTES: usize = 2;

/// Swizzled CUDA `Q4_0` matrix split into contiguous `qs` (`[N_rows, K_blocks] uint4`)
/// and `scales` (`[N_rows, K_blocks] f16`) for single-instruction `lop3.b32` unpacking.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CudaPackedQ4_0 {
    pub n_rows: usize,
    pub n_cols: usize,
    pub n_blocks: usize,
    pub qs_words: Vec<u32>,
    pub scales_bits: Vec<u16>,
}

/// Structure-of-arrays `Q6_K` layout split into 16B-friendly coalesced arrays:
/// `ql [N_rows, K_blocks, 128]`, `qh [N_rows, K_blocks, 64]`,
/// `scales [N_rows, K_blocks, 16]`, `d [N_rows, K_blocks] f16`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CudaPackedQ6K {
    pub n_rows: usize,
    pub n_cols: usize,
    pub n_blocks: usize,
    pub ql: Vec<u8>,
    pub qh: Vec<u8>,
    pub scales: Vec<u8>,
    pub d_bits: Vec<u16>,
}

/// Packs one 18-byte GGUF `Q4_0` block into `(scale_f16_bits, [u32; 4])` for Blackwell `lop3.b32`.
///
/// GGUF `Q4_0` stores `d` (2 bytes LE) followed by `qs[16]` where low nibbles are `q[0..16]`
/// and high nibbles are `q[16..32]`. We re-interleave consecutive pairs `(q[2k], q[2k+1])` into
/// low/high 16-bit lanes across four `u32` words so `(w >> (4*k)) & 0x000F000F | 0x64006400`
/// decodes straight to IEEE FP16 `[1024 + q_lo, 1024 + q_hi]`.
#[inline]
pub fn pack_q4_0_block_to_cuda(gguf_blk: &[u8]) -> (u16, [u32; 4]) {
    debug_assert_eq!(gguf_blk.len(), 18);
    let d_bits = u16::from_le_bytes([gguf_blk[0], gguf_blk[1]]);
    let qs = &gguf_blk[2..18];

    let mut q = [0u8; 32];
    for j in 0..16 {
        let b = qs[j];
        q[j] = b & 0x0F;
        q[j + 16] = b >> 4;
    }

    let mut w = [0u32; 4];
    for (g, slot) in w.iter_mut().enumerate() {
        let base = g * 8;
        let e0 = q[base] as u32;
        let e1 = q[base + 1] as u32;
        let e2 = q[base + 2] as u32;
        let e3 = q[base + 3] as u32;
        let e4 = q[base + 4] as u32;
        let e5 = q[base + 5] as u32;
        let e6 = q[base + 6] as u32;
        let e7 = q[base + 7] as u32;
        *slot = e0
            | (e2 << 4)
            | (e4 << 8)
            | (e6 << 12)
            | (e1 << 16)
            | (e3 << 20)
            | (e5 << 24)
            | (e7 << 28);
    }
    (d_bits, w)
}

/// Exact CPU simulation of `lop3.b32 ((w >> (4*k)) & 0x000F000F) | 0x64006400`
/// followed by `half2 - half2(1032.0, 1032.0)` yielding signed nibbles `(q_even - 8, q_odd - 8)`.
#[inline]
pub fn unpack_cuda_q4_pair_f16_bits(w_shifted: u32) -> (f16, f16) {
    let packed = (w_shifted & 0x000F_000F) | 0x6400_6400;
    let lo_bits = (packed & 0xFFFF) as u16;
    let hi_bits = (packed >> 16) as u16;
    let bias = f16::from_f32(1032.0);
    let a = f16::from_f32(f16::from_bits(lo_bits).to_f32() - bias.to_f32());
    let b = f16::from_f32(f16::from_bits(hi_bits).to_f32() - bias.to_f32());
    (a, b)
}

/// Dequantizes one `CudaQ4_0` block using the exact `lop3` FP16 magic-bias formula into 32 `f32`s.
pub fn dequant_cuda_q4_block_ref(d_bits: u16, w: [u32; 4], out: &mut [f32; 32]) {
    let d = f16::from_bits(d_bits).to_f32();
    for g in 0..4 {
        let word = w[g];
        for k in 0..4 {
            let (q0, q1) = unpack_cuda_q4_pair_f16_bits(word >> (4 * k));
            out[g * 8 + k * 2] = d * q0.to_f32();
            out[g * 8 + k * 2 + 1] = d * q1.to_f32();
        }
    }
}

/// Packs an entire GGUF `Q4_0` matrix (`[n_rows, n_cols]`) on CPU into `CudaPackedQ4_0`.
pub fn pack_q4_0_matrix_to_cuda(
    raw_gguf: &[u8],
    n_rows: usize,
    n_cols: usize,
) -> Result<CudaPackedQ4_0> {
    if !n_cols.is_multiple_of(CUDA_Q4_BLOCK_SIZE) {
        return Err(CudaError::InvalidArgument(format!(
            "Q4_0 n_cols={n_cols} must be a multiple of {CUDA_Q4_BLOCK_SIZE}"
        )));
    }
    let n_blocks = n_cols / CUDA_Q4_BLOCK_SIZE;
    let expected = n_rows * n_blocks * 18;
    if raw_gguf.len() != expected {
        return Err(CudaError::InvalidArgument(format!(
            "Q4_0 raw byte len {} != expected {expected} ({n_rows}x{n_cols})",
            raw_gguf.len()
        )));
    }
    let total_blocks = n_rows * n_blocks;
    let mut qs_words = Vec::with_capacity(total_blocks * 4);
    let mut scales_bits = Vec::with_capacity(total_blocks);
    for blk in raw_gguf.as_chunks::<18>().0 {
        let (d, w) = pack_q4_0_block_to_cuda(blk);
        scales_bits.push(d);
        qs_words.extend_from_slice(&w);
    }
    Ok(CudaPackedQ4_0 {
        n_rows,
        n_cols,
        n_blocks,
        qs_words,
        scales_bits,
    })
}

/// Packs an entire GGUF `Q6_K` matrix (`[n_rows, n_cols]`) into Structure-of-Arrays buffers.
pub fn pack_q6_k_matrix_to_cuda(
    raw_gguf: &[u8],
    n_rows: usize,
    n_cols: usize,
) -> Result<CudaPackedQ6K> {
    if !n_cols.is_multiple_of(CUDA_Q6K_BLOCK_SIZE) {
        return Err(CudaError::InvalidArgument(format!(
            "Q6_K n_cols={n_cols} must be a multiple of {CUDA_Q6K_BLOCK_SIZE}"
        )));
    }
    let n_blocks = n_cols / CUDA_Q6K_BLOCK_SIZE;
    let expected = n_rows * n_blocks * 210;
    if raw_gguf.len() != expected {
        return Err(CudaError::InvalidArgument(format!(
            "Q6_K raw byte len {} != expected {expected} ({n_rows}x{n_cols})",
            raw_gguf.len()
        )));
    }
    let total_blocks = n_rows * n_blocks;
    let mut ql = Vec::with_capacity(total_blocks * CUDA_Q6K_QL_BYTES);
    let mut qh = Vec::with_capacity(total_blocks * CUDA_Q6K_QH_BYTES);
    let mut scales = Vec::with_capacity(total_blocks * CUDA_Q6K_SCALES_BYTES);
    let mut d_bits = Vec::with_capacity(total_blocks);

    for blk in raw_gguf.as_chunks::<210>().0 {
        ql.extend_from_slice(&blk[0..128]);
        qh.extend_from_slice(&blk[128..192]);
        scales.extend_from_slice(&blk[192..208]);
        d_bits.push(u16::from_le_bytes([blk[208], blk[209]]));
    }

    Ok(CudaPackedQ6K {
        n_rows,
        n_cols,
        n_blocks,
        ql,
        qh,
        scales,
        d_bits,
    })
}

/// Dequantizes one `CudaQ6K` block simulating the exact 32-lane CUDA warp indexing.
pub fn dequant_cuda_q6_k_block_ref(
    ql: &[u8],
    qh: &[u8],
    scales: &[u8],
    d_bits: u16,
    out: &mut [f32; 256],
) {
    debug_assert_eq!(ql.len(), 128);
    debug_assert_eq!(qh.len(), 64);
    debug_assert_eq!(scales.len(), 16);
    let d = f16::from_bits(d_bits).to_f32();
    for half_idx in 0..2 {
        let n = half_idx * 128;
        let ql_p = &ql[half_idx * 64..];
        let qh_p = &qh[half_idx * 32..];
        let sc_p = &scales[half_idx * 8..];
        for lane in 0..32 {
            let is = lane >> 4;
            let h = qh_p[lane];
            let lo0 = ql_p[lane];
            let lo1 = ql_p[lane + 32];
            let q1 = (((lo0 & 0x0F) | ((h & 0x03) << 4)) as i32) - 32;
            let q2 = (((lo1 & 0x0F) | (((h >> 2) & 0x03) << 4)) as i32) - 32;
            let q3 = (((lo0 >> 4) | (((h >> 4) & 0x03) << 4)) as i32) - 32;
            let q4 = (((lo1 >> 4) | (((h >> 6) & 0x03) << 4)) as i32) - 32;
            out[n + lane] = d * (sc_p[is] as i8 as f32) * (q1 as f32);
            out[n + lane + 32] = d * (sc_p[is + 2] as i8 as f32) * (q2 as f32);
            out[n + lane + 64] = d * (sc_p[is + 4] as i8 as f32) * (q3 as f32);
            out[n + lane + 96] = d * (sc_p[is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

/// Converts a GGUF `Q8_0` row directly into `Q4_0` blocks (18 B each) and CUDA packed words.
pub fn pack_q8_0_row_to_cuda_q4_0(raw_q8: &[u8], n_cols: usize) -> Result<(Vec<u16>, Vec<u32>)> {
    if !n_cols.is_multiple_of(32) {
        return Err(CudaError::InvalidArgument(format!(
            "Q8_0->Q4_0 n_cols={n_cols} must be divisible by 32"
        )));
    }
    let nb = n_cols / 32;
    if raw_q8.len() != nb * 34 {
        return Err(CudaError::InvalidArgument(format!(
            "Q8_0 byte len {} != expected {}",
            raw_q8.len(),
            nb * 34
        )));
    }
    let mut scales = Vec::with_capacity(nb);
    let mut words = Vec::with_capacity(nb * 4);
    let mut tmp_f = [0.0f32; 32];
    let mut gguf_q4 = [0u8; 18];

    for b in 0..nb {
        let blk = &raw_q8[b * 34..(b + 1) * 34];
        let d8 = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut amax = 0.0f32;
        for j in 0..32 {
            let v = d8 * (blk[2 + j] as i8 as f32);
            tmp_f[j] = v;
            amax = amax.max(v.abs());
        }
        let d4 = if amax > 0.0 { amax / 7.5 } else { 0.0 };
        let inv_d4 = if d4 != 0.0 { 1.0 / d4 } else { 0.0 };
        let d4_h = f16::from_f32(d4);
        gguf_q4[0..2].copy_from_slice(&d4_h.to_le_bytes());
        for j in 0..16 {
            let q0 = ((tmp_f[j] * inv_d4 + 8.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((tmp_f[j + 16] * inv_d4 + 8.5).floor() as i32).clamp(0, 15) as u8;
            gguf_q4[2 + j] = q0 | (q1 << 4);
        }
        let (d_bits, w) = pack_q4_0_block_to_cuda(&gguf_q4);
        scales.push(d_bits);
        words.extend_from_slice(&w);
    }

    Ok((scales, words))
}

/// Converts an F32 slice into little-endian IEEE FP16 bytes (for F16 router matrices).
pub fn pack_f32_to_f16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{dequantize_row_q4_0, dequantize_row_q6_k, dequantize_row_q8_0};

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn test_cuda_q4_0_lop3_unpack_bit_exact() {
        // Test all 16 nibble values across every lane position + random scales & Gemma widths.
        let widths = [32usize, 704, 2112, 2816, 4096, 8192];
        let mut rng = 0x1234_5678_9ABC_DEF0u64;

        for &cols in &widths {
            let rows = if cols <= 704 { 8 } else { 2 };
            let n_blocks = cols / 32;
            let mut raw = vec![0u8; rows * n_blocks * 18];

            for (bi, blk) in raw.as_chunks_mut::<18>().0.iter_mut().enumerate() {
                let d_val = match bi % 5 {
                    0 => 0.0f32,
                    1 => -0.03125f32,
                    2 => 1.0e-5f32, // subnormal in f16!
                    _ => {
                        let u = ((lcg_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32);
                        (u - 0.5) * 0.25
                    }
                };
                blk[0..2].copy_from_slice(&f16::from_f32(d_val).to_le_bytes());
                for j in 0..16 {
                    if bi == 0 {
                        let q0 = (j as u8) & 0x0F;
                        let q1 = ((j + 7) as u8) & 0x0F;
                        blk[2 + j] = q0 | (q1 << 4);
                    } else {
                        blk[2 + j] = (lcg_next(&mut rng) >> 56) as u8;
                    }
                }
            }

            let packed = pack_q4_0_matrix_to_cuda(&raw, rows, cols).unwrap();
            assert_eq!(packed.n_blocks, n_blocks);
            assert_eq!(packed.qs_words.len(), rows * n_blocks * 4);
            assert_eq!(packed.scales_bits.len(), rows * n_blocks);

            let mut ref_row = vec![0.0f32; cols];
            let mut cuda_blk = [0.0f32; 32];
            for r in 0..rows {
                let row_raw = &raw[r * n_blocks * 18..(r + 1) * n_blocks * 18];
                dequantize_row_q4_0(row_raw, &mut ref_row).unwrap();
                for b in 0..n_blocks {
                    let gi = r * n_blocks + b;
                    let w = [
                        packed.qs_words[gi * 4],
                        packed.qs_words[gi * 4 + 1],
                        packed.qs_words[gi * 4 + 2],
                        packed.qs_words[gi * 4 + 3],
                    ];
                    dequant_cuda_q4_block_ref(packed.scales_bits[gi], w, &mut cuda_blk);
                    for j in 0..32 {
                        let got = cuda_blk[j];
                        let exp = ref_row[b * 32 + j];
                        assert_eq!(
                            got.to_bits(),
                            exp.to_bits(),
                            "Q4_0 bit mismatch at cols={cols} row={r} blk={b} j={j}: got {got} ({:#x}) != exp {exp} ({:#x})",
                            got.to_bits(),
                            exp.to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_cuda_q6_k_soa_bit_exact() {
        let rows = 3usize;
        let cols = 2816usize; // Exact Gemma 4 26B hidden_size (11 Q6_K blocks)
        let n_blocks = cols / 256;
        let mut raw = vec![0u8; rows * n_blocks * 210];
        let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;

        for (bi, blk) in raw.as_chunks_mut::<210>().0.iter_mut().enumerate() {
            for byte in &mut blk[0..208] {
                *byte = (lcg_next(&mut rng) >> 56) as u8;
            }
            let d = if bi == 0 {
                0.0f32
            } else {
                (((lcg_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.1
            };
            blk[208..210].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        }

        let packed = pack_q6_k_matrix_to_cuda(&raw, rows, cols).unwrap();
        assert_eq!(packed.n_blocks, n_blocks);

        let mut ref_row = vec![0.0f32; cols];
        let mut cuda_blk = [0.0f32; 256];
        for r in 0..rows {
            let row_raw = &raw[r * n_blocks * 210..(r + 1) * n_blocks * 210];
            dequantize_row_q6_k(row_raw, &mut ref_row).unwrap();
            for b in 0..n_blocks {
                let gi = r * n_blocks + b;
                dequant_cuda_q6_k_block_ref(
                    &packed.ql[gi * 128..(gi + 1) * 128],
                    &packed.qh[gi * 64..(gi + 1) * 64],
                    &packed.scales[gi * 16..(gi + 1) * 16],
                    packed.d_bits[gi],
                    &mut cuda_blk,
                );
                for j in 0..256 {
                    assert_eq!(
                        cuda_blk[j].to_bits(),
                        ref_row[b * 256 + j].to_bits(),
                        "Q6_K bit mismatch at row={r} blk={b} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_cuda_q8_0_to_q4_0_repack_accuracy() {
        let cols = 1024usize;
        let n_blocks = cols / 32;
        let mut raw_q8 = vec![0u8; n_blocks * 34];
        let mut rng = 0x5555_AAAA_1111_9999u64;

        for blk in raw_q8.as_chunks_mut::<34>().0 {
            let d = 0.015f32;
            blk[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            for j in 0..32 {
                let q = (((lcg_next(&mut rng) >> 56) as i32) % 120) - 60;
                blk[2 + j] = (q as i8) as u8;
            }
        }

        let mut ref_q8 = vec![0.0f32; cols];
        dequantize_row_q8_0(&raw_q8, &mut ref_q8).unwrap();

        let (scales, words) = pack_q8_0_row_to_cuda_q4_0(&raw_q8, cols).unwrap();
        assert_eq!(scales.len(), n_blocks);
        assert_eq!(words.len(), n_blocks * 4);

        let mut max_err = 0.0f32;
        let mut cuda_blk = [0.0f32; 32];
        for b in 0..n_blocks {
            dequant_cuda_q4_block_ref(
                scales[b],
                [words[b * 4], words[b * 4 + 1], words[b * 4 + 2], words[b * 4 + 3]],
                &mut cuda_blk,
            );
            for j in 0..32 {
                max_err = max_err.max((cuda_blk[j] - ref_q8[b * 32 + j]).abs());
            }
        }
        assert!(max_err < 0.25, "unexpectedly high Q8->Q4 error: {max_err}");
    }
}
