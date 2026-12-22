//! Platform-independent Muse Glimmer 1.5 Multimodal Vision image preprocessing, layout math,
//! and embedding span types (shared across CLI, HTTP server, and CUDA vision runtime).

use std::io::Cursor;
use std::sync::Arc;

use base64::Engine as _;
use half::bf16;
use image::imageops::FilterType;
use image::ImageReader;

use crate::error::{EngineError, Result};

pub const GLIMMER_PATCH_SIZE: u32 = 14;
pub const GLIMMER_MERGE_SIZE: u32 = 2;
pub const GLIMMER_POS_GRID: u32 = 32;
pub const GLIMMER_MAX_IMAGE_TOKENS: u32 = 4096;
pub const GLIMMER_MAX_PATCHES: u32 =
    GLIMMER_MAX_IMAGE_TOKENS * GLIMMER_MERGE_SIZE * GLIMMER_MERGE_SIZE; // 16384
pub const GLIMMER_PATCH_IN_RAW: usize = 3 * 14 * 14; // 588
pub const GLIMMER_PATCH_IN_PAD: usize = 640; // padded to multiple of 64 for Tensor Core GEMM

/// Effective max merged image tokens (`LOOPY_GLIMMER_MAX_IMAGE_TOKENS`, default 2048 on >=28 GiB
/// GPUs and 1024 on <=24 GiB GPUs to save ~310 MiB of ViT workspace, up to 4096).
pub fn default_glimmer_max_image_tokens() -> u32 {
    if let Some(v) = std::env::var("LOOPY_GLIMMER_MAX_IMAGE_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
    {
        return v.clamp(64, GLIMMER_MAX_IMAGE_TOKENS);
    }
    #[cfg(not(target_os = "macos"))]
    {
        static DEFAULT_TOKS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *DEFAULT_TOKS.get_or_init(|| match loopy_cuda::CudaDevice::new(0) {
            Ok(dev) if dev.info().total_global_mem_bytes < (28usize << 30) => 1024,
            _ => 2048,
        })
    }
    #[cfg(target_os = "macos")]
    {
        2048
    }
}

/// Raw (unencoded) image span attached to a tokenized prompt before GPU ViT encoding.
#[derive(Clone, Debug)]
pub struct GlimmerRawImage {
    /// Index in `prompt_tokens` where the `n_merged` `<|patch|>` (`200092`) tokens start.
    pub token_offset: usize,
    /// Number of merged vision tokens (`(grid_h / 2) * (grid_w / 2)`).
    pub n_merged: usize,
    /// Original compressed image bytes (PNG / JPEG / WebP / GIF / BMP).
    pub bytes: Arc<Vec<u8>>,
}

/// GPU-encoded image embedding span (`[n_tokens * llm_dim]` F32, already `perception_emb_norm`ed).
#[derive(Clone, Debug)]
pub struct GlimmerImageSpan {
    /// Index in `prompt_tokens` where the `n_tokens` `<|patch|>` (`200092`) tokens start.
    pub token_offset: usize,
    /// Number of merged vision tokens (`embeds.len() / llm_dim`).
    pub n_tokens: usize,
    /// Flattened `[n_tokens, llm_dim]` F32 embeddings.
    pub embeds: Arc<Vec<f32>>,
}

/// Prepared host-side inputs for `loopy_glm_vis_encode`, ordered in `32x32` sparse window order.
#[derive(Clone, Debug)]
pub struct GlimmerPreparedImage {
    pub grid_h: u32,
    pub grid_w: u32,
    pub n_patches: u32,
    pub n_merged: usize,
    pub n_windows: u32,
    pub win_offsets: Vec<u32>,
    pub inv_perm: Vec<u32>,
    pub patches_bf16: Vec<u16>,
    pub pos_emb_f32: Vec<f32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

/// Decoded raw RGB8 image + target patch grid for GPU-side Lanczos3 resize & batched ViT execution.
#[derive(Clone, Debug)]
pub struct GlimmerDecodedRgb {
    pub rgb: Vec<u8>,
    pub orig_h: u32,
    pub orig_w: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub n_patches: u32,
    pub n_merged: usize,
}

/// Decodes compressed image bytes into raw RGB8 pixels and computes target `grid_h x grid_w`
/// without CPU resizing or patch extraction (all performed on GPU by `loopy_glm_vis_encode_rgb_batch`).
pub fn decode_glimmer_rgb(image_bytes: &[u8], max_image_tokens: u32) -> Result<GlimmerDecodedRgb> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| EngineError::InvalidArgument(format!("failed to decode image: {e}")))?;
    let (orig_w, orig_h) = (img.width(), img.height());
    if orig_w == 0 || orig_h == 0 {
        return Err(EngineError::InvalidArgument(
            "image has zero width or height".into(),
        ));
    }
    let factor = GLIMMER_PATCH_SIZE * GLIMMER_MERGE_SIZE;
    let (target_h, target_w) = smart_resize(orig_h, orig_w, factor, max_image_tokens);
    let grid_h = target_h / GLIMMER_PATCH_SIZE;
    let grid_w = target_w / GLIMMER_PATCH_SIZE;
    let n_patches = grid_h * grid_w;
    let n_merged = ((grid_h / GLIMMER_MERGE_SIZE) * (grid_w / GLIMMER_MERGE_SIZE)) as usize;
    let rgb = img.into_rgb8().into_raw();
    Ok(GlimmerDecodedRgb {
        rgb,
        orig_h,
        orig_w,
        grid_h,
        grid_w,
        n_patches,
        n_merged,
    })
}

/// Decodes a batch of compressed images into raw RGB8 in parallel across CPU threads.
pub fn decode_glimmer_rgb_batch(
    payloads: &[&[u8]],
    max_image_tokens: u32,
) -> Result<Vec<GlimmerDecodedRgb>> {
    if payloads.len() <= 1 {
        return payloads
            .iter()
            .map(|b| decode_glimmer_rgb(b, max_image_tokens))
            .collect();
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(payloads.len())
        .min(16);
    if workers <= 1 {
        return payloads
            .iter()
            .map(|b| decode_glimmer_rgb(b, max_image_tokens))
            .collect();
    }
    let per = payloads.len().div_ceil(workers);
    let chunk_results: Vec<Result<Vec<GlimmerDecodedRgb>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in payloads.chunks(per) {
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .map(|b| decode_glimmer_rgb(b, max_image_tokens))
                    .collect::<Result<Vec<_>>>()
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("image decode worker panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(payloads.len());
    for res in chunk_results {
        out.extend(res?);
    }
    Ok(out)
}

/// Decodes a `data:image/...;base64,...` data URL into raw image bytes.
pub fn decode_data_url_image(url: &str) -> Result<Vec<u8>> {
    let trimmed = url.trim();
    let rest = trimmed.strip_prefix("data:").ok_or_else(|| {
        EngineError::InvalidArgument(
            "image_url must be a base64 data URL (data:image/<ext>;base64,...)".into(),
        )
    })?;
    let (meta, b64) = rest.split_once(',').ok_or_else(|| {
        EngineError::InvalidArgument("malformed data:image URL (missing comma)".into())
    })?;
    let meta_lower = meta.to_ascii_lowercase();
    if !meta_lower.starts_with("image/") || !meta_lower.ends_with(";base64") {
        return Err(EngineError::InvalidArgument(format!(
            "unsupported image data URL header 'data:{meta}' (expected data:image/*;base64,...)"
        )));
    }
    let cleaned: Vec<u8> = b64
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .map_err(|e| EngineError::InvalidArgument(format!("invalid base64 image payload: {e}")))
}

/// Exact port of `_smart_resize(height, width, factor, max_tokens)` from `muse_glimmer.py`.
pub fn smart_resize(height: u32, width: u32, factor: u32, max_tokens: u32) -> (u32, u32) {
    let h = height.max(1) as f64;
    let w = width.max(1) as f64;
    let f = factor.max(1) as f64;
    let max_t = max_tokens.max(1) as f64;

    let mut ideal_h = h / f;
    let mut ideal_w = w / f;
    let ratio = if ideal_h > 0.0 { ideal_w / ideal_h } else { 1.0 };
    if ideal_h * ideal_w > max_t {
        ideal_h = (max_t / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }

    let hs = [ideal_h.floor() as i64, ideal_h.ceil() as i64];
    let ws = [ideal_w.floor() as i64, ideal_w.ceil() as i64];
    let mut candidates: Vec<(u32, u32)> = Vec::with_capacity(4);
    for &ph in &hs {
        for &pw in &ws {
            if ph >= 1 && pw >= 1 && (ph as u64) * (pw as u64) <= max_tokens as u64 {
                let pair = (ph as u32, pw as u32);
                if !candidates.contains(&pair) {
                    candidates.push(pair);
                }
            }
        }
    }
    if candidates.is_empty() {
        let rh = (ideal_h.round() as i64).max(1) as u32;
        let rw = (ideal_w.round() as i64).max(1) as u32;
        candidates.push((rh, rw));
    }

    let orig_aspect = h / w;
    let mut best = candidates[0];
    let mut best_diff = ((best.0 as f64) / (best.1 as f64) - orig_aspect).abs();
    for &cand in &candidates[1..] {
        let diff = ((cand.0 as f64) / (cand.1 as f64) - orig_aspect).abs();
        if diff < best_diff {
            best = cand;
            best_diff = diff;
        }
    }
    (best.0 * factor, best.1 * factor)
}

/// Fast header-only inspection returning `(orig_w, orig_h, grid_h, grid_w, n_merged_tokens)`
/// without decoding pixel data.
pub fn inspect_glimmer_image_tokens(image_bytes: &[u8], max_image_tokens: u32) -> Result<(u32, u32, u32, u32, usize)> {
    let reader = ImageReader::new(Cursor::new(image_bytes))
        .with_guessed_format()
        .map_err(|e| EngineError::InvalidArgument(format!("failed to read image header: {e}")))?;
    let (orig_w, orig_h) = reader
        .into_dimensions()
        .map_err(|e| EngineError::InvalidArgument(format!("invalid image dimensions: {e}")))?;
    if orig_w == 0 || orig_h == 0 {
        return Err(EngineError::InvalidArgument("image has zero width or height".into()));
    }
    let factor = GLIMMER_PATCH_SIZE * GLIMMER_MERGE_SIZE; // 28
    let (target_h, target_w) = smart_resize(orig_h, orig_w, factor, max_image_tokens);
    let grid_h = target_h / GLIMMER_PATCH_SIZE;
    let grid_w = target_w / GLIMMER_PATCH_SIZE;
    let n_merged = ((grid_h / GLIMMER_MERGE_SIZE) * (grid_w / GLIMMER_MERGE_SIZE)) as usize;
    Ok((orig_w, orig_h, grid_h, grid_w, n_merged))
}

/// Computes `(window_order, win_offsets, inv_perm)` for `32x32` non-overlapping spatial windows.
pub fn sparse_window_permutation(grid_h: u32, grid_w: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n_patches = (grid_h * grid_w) as usize;
    let nb_h = grid_h.div_ceil(GLIMMER_POS_GRID);
    let nb_w = grid_w.div_ceil(GLIMMER_POS_GRID);

    let mut window_order = Vec::with_capacity(n_patches);
    let mut win_offsets = Vec::with_capacity((nb_h * nb_w + 1) as usize);

    for bh in 0..nb_h {
        for bw in 0..nb_w {
            win_offsets.push(window_order.len() as u32);
            let r_end = ((bh + 1) * GLIMMER_POS_GRID).min(grid_h);
            let c_end = ((bw + 1) * GLIMMER_POS_GRID).min(grid_w);
            for r in (bh * GLIMMER_POS_GRID)..r_end {
                for c in (bw * GLIMMER_POS_GRID)..c_end {
                    window_order.push(r * grid_w + c);
                }
            }
        }
    }
    win_offsets.push(window_order.len() as u32);

    let mut inv_perm = vec![0u32; n_patches];
    for (sparse_idx, &orig_idx) in window_order.iter().enumerate() {
        inv_perm[orig_idx as usize] = sparse_idx as u32;
    }
    (window_order, win_offsets, inv_perm)
}

/// Decodes, Lanczos3-resizes, normalizes, extracts CHW `14x14` BF16 patches, interpolates the
/// `32x32` `ij` position embedding table, and builds 1-indexed 2D NEOX RoPE tables in sparse order.
pub fn prepare_glimmer_image(
    image_bytes: &[u8],
    pos_table: &[f32],
    hidden: usize,
    head_dim: usize,
    max_image_tokens: u32,
) -> Result<GlimmerPreparedImage> {
    if pos_table.len() != (GLIMMER_POS_GRID as usize) * (GLIMMER_POS_GRID as usize) * hidden {
        return Err(EngineError::InvalidArgument(format!(
            "pos_table expected {} floats, got {}",
            32 * 32 * hidden,
            pos_table.len()
        )));
    }
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| EngineError::InvalidArgument(format!("failed to decode image: {e}")))?;
    let (orig_w, orig_h) = (img.width(), img.height());
    let factor = GLIMMER_PATCH_SIZE * GLIMMER_MERGE_SIZE;
    let (target_h, target_w) = smart_resize(orig_h, orig_w, factor, max_image_tokens);
    let rgb = if orig_w == target_w && orig_h == target_h {
        img.to_rgb8()
    } else {
        img.resize_exact(target_w, target_h, FilterType::Lanczos3)
            .to_rgb8()
    };
    let raw_rgb = rgb.as_raw();

    let grid_h = target_h / GLIMMER_PATCH_SIZE;
    let grid_w = target_w / GLIMMER_PATCH_SIZE;
    let n_patches = grid_h * grid_w;
    let n_merged = ((grid_h / GLIMMER_MERGE_SIZE) * (grid_w / GLIMMER_MERGE_SIZE)) as usize;

    let (window_order, win_offsets, inv_perm) = sparse_window_permutation(grid_h, grid_w);
    let n_windows = (win_offsets.len() - 1) as u32;

    // Precompute 1D bilinear interpolation coords/weights along H and W (`use_ij_pos_encoding = true`).
    let build_axis = |grid_n: u32| -> Vec<(usize, usize, f32, f32, bool, bool)> {
        let pos_n = GLIMMER_POS_GRID as i64;
        let scale = (GLIMMER_POS_GRID as f32) / (grid_n as f32);
        (0..grid_n)
            .map(|i| {
                let g = (i as f32 + 0.5) * scale - 0.5;
                let fl = g.floor() as i64;
                let cl = fl + 1;
                let frac = g - fl as f32;
                let fl_ok = fl >= 0 && fl < pos_n;
                let cl_ok = cl >= 0 && cl < pos_n;
                let fl_c = fl.clamp(0, pos_n - 1) as usize;
                let cl_c = cl.clamp(0, pos_n - 1) as usize;
                (fl_c, cl_c, 1.0 - frac, frac, fl_ok, cl_ok)
            })
            .collect()
    };
    let h_axis = build_axis(grid_h);
    let w_axis = build_axis(grid_w);

    // Precompute 2D RoPE inverse frequencies (spatial_dim = head_dim / 2, quarter = head_dim / 4).
    let half_hd = head_dim / 2;
    let quarter = half_hd / 2;
    let inv_freq: Vec<f32> = (0..quarter)
        .map(|k| 1.0 / 10000.0f32.powf((2 * k) as f32 / (half_hd as f32)))
        .collect();

    let np = n_patches as usize;
    let mut patches_bf16 = vec![0u16; np * GLIMMER_PATCH_IN_PAD];
    let mut pos_emb_f32 = vec![0.0f32; np * hidden];
    let mut rope_cos = vec![0.0f32; np * half_hd];
    let mut rope_sin = vec![0.0f32; np * half_hd];

    let tw = target_w as usize;
    let ps = GLIMMER_PATCH_SIZE as usize;
    let norm_scale = 2.0f32 / 255.0f32;

    for (sparse_idx, &orig_idx) in window_order.iter().enumerate() {
        let pr = (orig_idx / grid_w) as usize;
        let pc = (orig_idx % grid_w) as usize;

        // 1. CHW normalized BF16 patch extraction (zero-padded from 588 to 640).
        let p_dst = &mut patches_bf16[sparse_idx * GLIMMER_PATCH_IN_PAD..sparse_idx * GLIMMER_PATCH_IN_PAD + GLIMMER_PATCH_IN_RAW];
        let y0 = pr * ps;
        let x0 = pc * ps;
        for dy in 0..ps {
            let row_off = ((y0 + dy) * tw + x0) * 3;
            for dx in 0..ps {
                let px = row_off + dx * 3;
                let hw = dy * ps + dx;
                let r = bf16::from_f32(raw_rgb[px] as f32 * norm_scale - 1.0).to_bits();
                let g = bf16::from_f32(raw_rgb[px + 1] as f32 * norm_scale - 1.0).to_bits();
                let b = bf16::from_f32(raw_rgb[px + 2] as f32 * norm_scale - 1.0).to_bits();
                p_dst[hw] = r;
                p_dst[196 + hw] = g;
                p_dst[392 + hw] = b;
            }
        }

        // 2. Bilinear 32x32 position embedding (rounded to BF16 as in muse_glimmer.py).
        let (hf, hc, wh0, wh1, hf_ok, hc_ok) = h_axis[pr];
        let (wf, wc, ww0, ww1, wf_ok, wc_ok) = w_axis[pc];
        let w00 = if hf_ok && wf_ok { wh0 * ww0 } else { 0.0 };
        let w01 = if hf_ok && wc_ok { wh0 * ww1 } else { 0.0 };
        let w10 = if hc_ok && wf_ok { wh1 * ww0 } else { 0.0 };
        let w11 = if hc_ok && wc_ok { wh1 * ww1 } else { 0.0 };
        let r00 = &pos_table[(hf * 32 + wf) * hidden..(hf * 32 + wf + 1) * hidden];
        let r01 = &pos_table[(hf * 32 + wc) * hidden..(hf * 32 + wc + 1) * hidden];
        let r10 = &pos_table[(hc * 32 + wf) * hidden..(hc * 32 + wf + 1) * hidden];
        let r11 = &pos_table[(hc * 32 + wc) * hidden..(hc * 32 + wc + 1) * hidden];
        let pe_dst = &mut pos_emb_f32[sparse_idx * hidden..(sparse_idx + 1) * hidden];
        for d in 0..hidden {
            let v = r00[d] * w00 + r01[d] * w01 + r10[d] * w10 + r11[d] * w11;
            pe_dst[d] = bf16::from_f32(v).to_f32();
        }

        // 3. 1-indexed 2D RoPE (width = col + 1 in 0..quarter, height = row + 1 in quarter..half_hd).
        let width_1 = (pc + 1) as f32;
        let height_1 = (pr + 1) as f32;
        let cs_dst = &mut rope_cos[sparse_idx * half_hd..(sparse_idx + 1) * half_hd];
        let sn_dst = &mut rope_sin[sparse_idx * half_hd..(sparse_idx + 1) * half_hd];
        for k in 0..quarter {
            let aw = width_1 * inv_freq[k];
            let ah = height_1 * inv_freq[k];
            cs_dst[k] = aw.cos();
            sn_dst[k] = aw.sin();
            cs_dst[quarter + k] = ah.cos();
            sn_dst[quarter + k] = ah.sin();
        }
    }

    Ok(GlimmerPreparedImage {
        grid_h,
        grid_w,
        n_patches,
        n_merged,
        n_windows,
        win_offsets,
        inv_perm,
        patches_bf16,
        pos_emb_f32,
        rope_cos,
        rope_sin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_preserves_divisibility_and_token_cap() {
        let (h, w) = smart_resize(1080, 1920, 28, 4096);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 4096);

        let (h2, w2) = smart_resize(8000, 6000, 28, 4096);
        assert_eq!(h2 % 28, 0);
        assert_eq!(w2 % 28, 0);
        assert!((h2 / 28) * (w2 / 28) <= 4096);
    }

    #[test]
    fn sparse_permutation_roundtrips_edge_windows() {
        let (order, offsets, inv) = sparse_window_permutation(36, 50);
        assert_eq!(order.len(), 36 * 50);
        assert_eq!(offsets.len(), 2 * 2 + 1);
        assert_eq!(*offsets.last().unwrap(), 36 * 50);
        for (sparse_i, &orig_i) in order.iter().enumerate() {
            assert_eq!(inv[orig_i as usize] as usize, sparse_i);
        }
    }

    #[test]
    fn data_url_roundtrip_and_header_inspect() {
        let mut img = image::RgbImage::new(300, 150);
        img.put_pixel(10, 20, image::Rgb([255, 128, 0]));
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png)
        );
        let raw = decode_data_url_image(&url).unwrap();
        let (ow, oh, gh, gw, n_merged) = inspect_glimmer_image_tokens(&raw, 4096).unwrap();
        assert_eq!((ow, oh), (300, 150));
        assert_eq!(gh % 2, 0);
        assert_eq!(gw % 2, 0);
        assert_eq!(n_merged, ((gh / 2) * (gw / 2)) as usize);
    }
}
