//! Host mirror of the Inkling 2 device weight layouts. Pure functions, no CUDA, so they build and
//! test on every platform. The repack kernels in `kernels/inkling2.cu` produce the same bytes.
//!
//! NVFP4 layout v2 (the contract the decode, prefill, attention and DSpark kernels share):
//! * Quant plane: `n_cols / 2` bytes per row. Each 16-element sub-block is 8 bytes, and byte `k`
//!   holds element `2k` in the low nibble and element `2k + 1` in the high nibble. This is the
//!   packed e2m1x2 order of `cvt.rn.f16x2.e2m1x2` and of the `mxf4nvf4` MMA. GGML stores byte
//!   `j` with element `j` low and element `j + 8` high, so the repack swaps nibbles. Nibble codes
//!   stay as they are: GGML's 4-bit codes already are standard E2M1.
//! * Scale plane: `n_cols / 16` bytes per row, one sanitized UE4M3 byte per sub-block.
//!   `0x7F` becomes `0x00` (GGML decodes it as zero), `0x80..=0xFE` become `x & 0x7F` (GGML ignores
//!   bit 7 for these), and `0xFF` is rejected: GGML reads it as 240, which no UE4M3 code holds.
//! * Value of element `e`: `kvalue(code) * ue4m3_half(scale)`, where `kvalue` is GGML's doubled
//!   E2M1 table. Equivalently `e2m1(code) * ue4m3(scale)` with the hardware decodings.
//!
//! BF16 storage: an F32 matmul weight whose every element has zero low 16 bits is stored as BF16
//! (`INK2_FMT_BF16`), which is exact. Controller gain and forget matrices are stored transposed,
//! `[rank][d]`, so a thread per channel reads coalesced rows.

/// Raw GGML NVFP4 block: 4 UE4M3 scale bytes then 32 quant bytes, 64 elements.
pub const NVFP4_RAW_BLOCK_BYTES: usize = 36;
pub const NVFP4_BLOCK_ELEMS: usize = 64;
pub const NVFP4_SUB_ELEMS: usize = 16;
/// Raw GGML Q8_0 block: 2-byte f16 scale then 32 signed bytes.
pub const Q8_0_RAW_BLOCK_BYTES: usize = 34;

/// Errors of the host layout helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    /// The raw data length is not a whole number of blocks.
    BadLength { len: usize, block: usize },
    /// A UE4M3 scale byte of `0xFF`, which the device format cannot carry. `index` counts
    /// sub-blocks from the start of the tensor.
    UnrepresentableScale { index: usize },
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadLength { len, block } => {
                write!(f, "{len} bytes is not a whole number of {block}-byte blocks")
            }
            Self::UnrepresentableScale { index } => write!(
                f,
                "NVFP4 scale byte 0xFF at sub-block {index} (ggml reads it as 240, no UE4M3 code holds that)"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

/// Sanitized UE4M3 byte, or `None` for `0xFF`. See the module docs.
#[inline]
pub fn sanitize_ue4m3(x: u8) -> Option<u8> {
    match x {
        0x7F => Some(0),
        0xFF => None,
        _ => Some(x & 0x7F),
    }
}

/// Half the value of a UE4M3 byte, as `ggml_ue4m3_to_fp32` returns it. Same function as
/// `loopy_gguf::ue4m3_to_fp32_half`, repeated here so the mirror is self-contained.
#[inline]
pub fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 7) as f32;
    let raw = if exp == 0 {
        man * (1.0 / 512.0)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    };
    raw * 0.5
}

/// GGML's doubled E2M1 table, indexed by the 4-bit code.
pub const KVALUES_E2M1X2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Swaps one 8-byte GGML sub-block (element `j` low, `j + 8` high) to the v2 pair order.
#[inline]
pub fn nvfp4_sub_to_v2(src: &[u8; 8]) -> [u8; 8] {
    let nib = |e: usize| -> u8 {
        if e < 8 {
            src[e] & 0x0F
        } else {
            src[e - 8] >> 4
        }
    };
    let mut out = [0u8; 8];
    for (k, o) in out.iter_mut().enumerate() {
        *o = nib(2 * k) | (nib(2 * k + 1) << 4);
    }
    out
}

/// Repacks raw GGML NVFP4 blocks (row-major) into the v2 quant plane and the sanitized scale
/// plane. Rows are contiguous runs of blocks, so the planes come out row-major too.
pub fn repack_nvfp4_v2(raw: &[u8]) -> Result<(Vec<u8>, Vec<u8>), LayoutError> {
    if !raw.len().is_multiple_of(NVFP4_RAW_BLOCK_BYTES) {
        return Err(LayoutError::BadLength {
            len: raw.len(),
            block: NVFP4_RAW_BLOCK_BYTES,
        });
    }
    let nb = raw.len() / NVFP4_RAW_BLOCK_BYTES;
    let mut qs = Vec::with_capacity(nb * 32);
    let mut sc = Vec::with_capacity(nb * 4);
    for b in 0..nb {
        let blk = &raw[b * NVFP4_RAW_BLOCK_BYTES..(b + 1) * NVFP4_RAW_BLOCK_BYTES];
        for s in 0..4 {
            sc.push(sanitize_ue4m3(blk[s]).ok_or(LayoutError::UnrepresentableScale { index: b * 4 + s })?);
            let mut sub = [0u8; 8];
            sub.copy_from_slice(&blk[4 + s * 8..4 + (s + 1) * 8]);
            qs.extend_from_slice(&nvfp4_sub_to_v2(&sub));
        }
    }
    Ok((qs, sc))
}

/// Decodes a v2 row (quant plane slice and scale plane slice of one row) to f32.
pub fn dequant_nvfp4_v2_row(qs: &[u8], sc: &[u8], out: &mut [f32]) {
    assert_eq!(qs.len() * 2, out.len());
    assert_eq!(sc.len() * NVFP4_SUB_ELEMS, out.len());
    for (s, chunk) in out.chunks_mut(NVFP4_SUB_ELEMS).enumerate() {
        let d = ue4m3_half(sc[s]);
        for k in 0..8 {
            let byte = qs[s * 8 + k];
            chunk[2 * k] = KVALUES_E2M1X2[(byte & 0x0F) as usize] as f32 * d;
            chunk[2 * k + 1] = KVALUES_E2M1X2[(byte >> 4) as usize] as f32 * d;
        }
    }
}

/// True when every value is exactly representable in BF16 (low 16 bits zero). NaN payloads in
/// the low half count as not exact.
pub fn f32_is_exact_bf16(data: &[f32]) -> bool {
    data.iter().all(|v| v.to_bits() & 0xFFFF == 0)
}

/// Upper 16 bits of each value. Exact only when `f32_is_exact_bf16` holds.
pub fn f32_to_bf16_bits(data: &[f32]) -> Vec<u16> {
    data.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
}

/// BF16 bits back to f32.
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Transposes a row-major `[rows][cols]` matrix to `[cols][rows]`.
pub fn transpose<T: Copy>(data: &[T], rows: usize, cols: usize) -> Vec<T> {
    assert_eq!(data.len(), rows * cols);
    let mut out = Vec::with_capacity(data.len());
    for c in 0..cols {
        for r in 0..rows {
            out.push(data[r * cols + c]);
        }
    }
    out
}

/// Converts IEEE-754 binary16 bits to f32.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let mant = (m & 0x03FF) << 13;
            let exp_bits = ((e + 127) as u32) << 23;
            f32::from_bits(sign | exp_bits | mant)
        }
    } else if exp == 0x1F {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

/// Smallest sanitized UE4M3 scale code in `0..=0x7E` whose full hardware value `2 * ue4m3_half`
/// is `>= s`, or `0` for `s <= 0`. Matches `ink2_ue4m3_up` / `pf_ue4m3_up`.
#[inline]
pub fn ue4m3_up(s: f32) -> u8 {
    if s <= 0.0 || s.is_nan() {
        return 0;
    }
    if s >= 448.0 {
        return 0x7E;
    }
    if s < 0.015625 {
        return (s * 512.0).ceil() as u8;
    }
    let b = s.to_bits();
    let mut e = ((b >> 23) & 0xFF) as i32 - 127;
    let mut m = ((b & 0x7F_FFFF) + 0xF_FFFF) >> 20;
    if m == 8 {
        m = 0;
        e += 1;
    }
    let c = (((e + 7) as u32) << 3) | m;
    (c.min(0x7E)) as u8
}

/// E2M1 code of `v` (sign in bit 3), rounded to nearest with ties to the even code. Values past
/// 6 saturate to 6; zero always encodes as `0`.
#[inline]
pub fn e2m1_code(v: f32) -> u8 {
    let a = v.abs();
    let c = u8::from(a > 0.25)
        + u8::from(a >= 0.75)
        + u8::from(a > 1.25)
        + u8::from(a >= 1.75)
        + u8::from(a > 2.5)
        + u8::from(a >= 3.5)
        + u8::from(a > 5.0);
    if c != 0 && v < 0.0 {
        c | 8
    } else {
        c
    }
}

/// Converts even pairs of raw GGML Q8_0 blocks (34 bytes each, 64 elements per pair) to NVFP4
/// layout v2 (`qs`, `scales`), matching `ink2_q8_to_nvfp4_kernel`.
pub fn repack_q8_0_to_nvfp4_v2(raw_q8: &[u8]) -> Result<(Vec<u8>, Vec<u8>), LayoutError> {
    if !raw_q8.len().is_multiple_of(2 * Q8_0_RAW_BLOCK_BYTES) {
        return Err(LayoutError::BadLength {
            len: raw_q8.len(),
            block: 2 * Q8_0_RAW_BLOCK_BYTES,
        });
    }
    let n_pairs = raw_q8.len() / (2 * Q8_0_RAW_BLOCK_BYTES);
    let mut qs = Vec::with_capacity(n_pairs * 32);
    let mut sc = Vec::with_capacity(n_pairs * 4);
    for pair in 0..n_pairs {
        let base = pair * 2 * Q8_0_RAW_BLOCK_BYTES;
        for b in 0..2 {
            let blk = &raw_q8[base + b * Q8_0_RAW_BLOCK_BYTES..base + (b + 1) * Q8_0_RAW_BLOCK_BYTES];
            let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qbytes = &blk[2..34];
            for h in 0..2 {
                let mut w = [0.0f32; 16];
                let mut amax = 0.0f32;
                for i in 0..16 {
                    let val = (qbytes[h * 16 + i] as i8 as f32) * d;
                    w[i] = val;
                    amax = amax.max(val.abs());
                }
                let code = ue4m3_up(amax / 6.0);
                let inv = if code != 0 { 1.0f32 / (2.0 * ue4m3_half(code)) } else { 0.0 };
                sc.push(code);
                for k in 0..8 {
                    let b0 = e2m1_code(w[2 * k] * inv);
                    let b1 = e2m1_code(w[2 * k + 1] * inv);
                    qs.push(b0 | (b1 << 4));
                }
            }
        }
    }
    Ok((qs, sc))
}

/// Controller gain or forget weights in GGUF order (`[d][rank]`, row `c` holds the rank inputs of
/// channel `c`) to the device order `[rank][d]`.
pub fn ctrl_to_device_order(w: &[f32], d: usize, rank: usize) -> Vec<f32> {
    transpose(w, d, rank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{dequantize_row_nvfp4, quantize_row_nvfp4};

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    #[test]
    fn v2_repack_decodes_like_ggml() {
        let mut seed = 7u64;
        let cols = 256;
        let rows = 5;
        let src: Vec<f32> = (0..rows * cols).map(|i| lcg(&mut seed) * (1.0 + (i % 37) as f32)).collect();
        let raw = quantize_row_nvfp4(&src).unwrap();
        let mut want = vec![0.0f32; src.len()];
        dequantize_row_nvfp4(&raw, &mut want).unwrap();
        let (qs, sc) = repack_nvfp4_v2(&raw).unwrap();
        assert_eq!(qs.len(), rows * cols / 2);
        assert_eq!(sc.len(), rows * cols / 16);
        for r in 0..rows {
            let mut got = vec![0.0f32; cols];
            dequant_nvfp4_v2_row(
                &qs[r * cols / 2..(r + 1) * cols / 2],
                &sc[r * cols / 16..(r + 1) * cols / 16],
                &mut got,
            );
            for c in 0..cols {
                assert_eq!(got[c].to_bits(), want[r * cols + c].to_bits(), "row {r} col {c}");
            }
        }
    }

    #[test]
    fn v2_pair_order_is_explicit() {
        // GGML sub-block: byte j = element j (low) | element j + 8 (high). Element e has code e.
        let mut sub = [0u8; 8];
        for (j, s) in sub.iter_mut().enumerate() {
            *s = (j as u8) | (((j + 8) as u8) << 4);
        }
        let v2 = nvfp4_sub_to_v2(&sub);
        for (k, &b) in v2.iter().enumerate() {
            assert_eq!(b & 0x0F, (2 * k) as u8);
            assert_eq!(b >> 4, (2 * k + 1) as u8);
        }
    }

    #[test]
    fn scale_sanitizer_keeps_ggml_values() {
        for x in 0u8..=0xFE {
            let s = sanitize_ue4m3(x).unwrap();
            assert_eq!(ue4m3_half(s).to_bits(), ue4m3_half(x).to_bits(), "byte {x:#x}");
            assert_eq!(ue4m3_half(x).to_bits(), loopy_gguf::ue4m3_to_fp32_half(x).to_bits());
            assert!(s < 0x7F, "sanitized byte {s:#x} must be a finite UE4M3 code");
        }
        assert_eq!(sanitize_ue4m3(0xFF), None);
        let mut raw = vec![0u8; 36];
        raw[2] = 0xFF;
        assert_eq!(repack_nvfp4_v2(&raw), Err(LayoutError::UnrepresentableScale { index: 2 }));
    }

    /// The device decodes nibbles with the standard E2M1 table (`cvt.rn.f16x2.e2m1x2` or a byte
    /// table) and scales with the full UE4M3 value. E2M1 is half of ggml's doubled table and the
    /// full scale is twice ggml's half scale, so every product matches ggml bit for bit.
    #[test]
    fn hardware_decode_matches_ggml_products() {
        const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        for code in 0..16usize {
            assert_eq!(E2M1[code] * 2.0, KVALUES_E2M1X2[code] as f32, "code {code}");
        }
        for x in 0u8..=0xFE {
            let s = sanitize_ue4m3(x).unwrap();
            let full = 2.0 * ue4m3_half(s);
            for code in 0..16usize {
                let hw = E2M1[code] * full;
                let gg = KVALUES_E2M1X2[code] as f32 * ue4m3_half(x);
                // Signed zero aside (both are zero), the products are the same floats.
                assert!(hw == gg, "scale {x:#x} code {code}: {hw} vs {gg}");
                if gg != 0.0 {
                    assert_eq!(hw.to_bits(), gg.to_bits(), "scale {x:#x} code {code}");
                }
            }
        }
    }

    #[test]
    fn bf16_exactness_and_transpose() {
        let exact = [1.0f32, -0.5, 0.099609375, 0.0, -0.0];
        assert!(f32_is_exact_bf16(&exact));
        let bits = f32_to_bf16_bits(&exact);
        for (v, b) in exact.iter().zip(bits) {
            assert_eq!(bf16_bits_to_f32(b).to_bits(), v.to_bits());
        }
        assert!(!f32_is_exact_bf16(&[0.1f32]));
        let m: Vec<u32> = (0..6).collect();
        assert_eq!(transpose(&m, 2, 3), vec![0, 3, 1, 4, 2, 5]);
        // GGUF ctrl gain [d = 3][rank = 2]: row c holds W[c][r].
        let w = [10.0f32, 11.0, 20.0, 21.0, 30.0, 31.0];
        assert_eq!(ctrl_to_device_order(&w, 3, 2), vec![10.0, 20.0, 30.0, 11.0, 21.0, 31.0]);
    }

    #[test]
    fn q8_0_to_nvfp4_v2_roundtrip_and_fidelity() {
        let mut seed = 19u64;
        let cols = 128usize;
        let rows = 3usize;
        let src: Vec<f32> = (0..rows * cols).map(|i| lcg(&mut seed) * (0.2 + (i % 13) as f32 * 0.1)).collect();
        let raw_q8 = loopy_gguf::quantize_row_q8_0(&src).unwrap();
        let mut q8_ref = vec![0.0f32; src.len()];
        loopy_gguf::dequantize_row_q8_0(&raw_q8, &mut q8_ref).unwrap();

        let (qs, sc) = repack_q8_0_to_nvfp4_v2(&raw_q8).unwrap();
        assert_eq!(qs.len(), rows * cols / 2);
        assert_eq!(sc.len(), rows * cols / 16);
        for &s in &sc {
            assert!(s < 0x7F, "invalid scale byte {s:#x}");
        }
        for r in 0..rows {
            let mut got = vec![0.0f32; cols];
            let rqs = &qs[r * cols / 2..(r + 1) * cols / 2];
            let rsc = &sc[r * cols / 16..(r + 1) * cols / 16];
            dequant_nvfp4_v2_row(rqs, rsc, &mut got);
            let want_row = &q8_ref[r * cols..(r + 1) * cols];
            let mut dot_gw = 0.0f64;
            let mut norm_g = 0.0f64;
            let mut norm_w = 0.0f64;
            for s in 0..cols / 16 {
                let scale = 2.0 * ue4m3_half(rsc[s]);
                let amax = want_row[s * 16..(s + 1) * 16].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                assert!(scale * 6.0 >= amax - 1e-5, "sub-block {s} overflows scale: amax={amax}, 6*scale={}", scale * 6.0);
                for i in 0..16 {
                    let g = got[s * 16 + i];
                    let w = want_row[s * 16 + i];
                    // Max E2M1 spacing is 2.0 * scale (between 4 and 6), so nearest rounding error <= scale.
                    assert!((g - w).abs() <= scale + 1e-5, "row {r} sub {s} i {i}: got {g}, want {w}, scale {scale}");
                    dot_gw += (g as f64) * (w as f64);
                    norm_g += (g as f64) * (g as f64);
                    norm_w += (w as f64) * (w as f64);
                }
            }
            let cos = dot_gw / (norm_g.sqrt() * norm_w.sqrt());
            assert!(cos > 0.985, "row {r} cosine similarity too low: {cos}");
        }
        assert!(repack_q8_0_to_nvfp4_v2(&raw_q8[..34]).is_err());
    }
}
