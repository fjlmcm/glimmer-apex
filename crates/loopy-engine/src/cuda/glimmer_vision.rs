//! CUDA Multimodal Vision runtime for Muse Glimmer 1.5 (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`).

use half::bf16;
use loopy_cuda::glimmer::{
    GlmVisBatchInput, GlmVisDesc, GlmVisionContext, GLM_VIS_F32_FFN_DN_B, GLM_VIS_F32_FFN_UP_B,
    GLM_VIS_F32_LN1_B, GLM_VIS_F32_LN1_W, GLM_VIS_F32_LN2_B, GLM_VIS_F32_LN2_W, GLM_VIS_F32_OUT_B,
    GLM_VIS_F32_POS_TABLE, GLM_VIS_F32_POST_LN_B, GLM_VIS_F32_POST_LN_W, GLM_VIS_F32_PRE_LN_B,
    GLM_VIS_F32_PRE_LN_W, GLM_VIS_F32_QKV_B, GLM_VIS_FLAG_DYNAMIC, GLM_VIS_MAT_FFN_DN,
    GLM_VIS_MAT_FFN_UP, GLM_VIS_MAT_MM0, GLM_VIS_MAT_MM1, GLM_VIS_MAT_MM2, GLM_VIS_MAT_OUT,
    GLM_VIS_MAT_PATCH, GLM_VIS_MAT_PATCH_T0, GLM_VIS_MAT_PATCH_T1, GLM_VIS_MAT_QKV,
};
use loopy_gguf::{dequantize_tensor_to_f32, GgmlType, GgufFile};

use crate::error::{EngineError, Result};
use crate::glimmer_mm::{
    decode_glimmer_rgb_batch, default_glimmer_max_image_tokens, prepare_glimmer_image,
    GlimmerDecodedRgb, GlimmerRawImage, GLIMMER_MERGE_SIZE, GLIMMER_PATCH_IN_PAD,
    GLIMMER_PATCH_IN_RAW, GLIMMER_POS_GRID,
};

fn vis_tensor_err(name: &str, reason: impl Into<String>) -> EngineError {
    EngineError::TensorError {
        name: name.to_string(),
        reason: reason.into(),
    }
}

fn read_f32_vec(gguf: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != expected {
        return Err(vis_tensor_err(
            name,
            format!("expected {expected} elements, got {:?}", info.dims),
        ));
    }
    Ok(dequantize_tensor_to_f32(
        info.ggml_type,
        gguf.tensor_data(info),
        expected,
    )?)
}

fn read_bf16_mat(gguf: &GgufFile, name: &str, rows: usize, cols: usize) -> Result<Vec<u16>> {
    let info = gguf.require_tensor(name)?;
    let expected = rows * cols;
    if info.dims[0] as usize != cols || info.n_elements() != expected {
        return Err(vis_tensor_err(
            name,
            format!("expected GGML [{cols}, {rows}], got {:?}", info.dims),
        ));
    }
    let raw = gguf.tensor_data(info);
    if info.ggml_type == GgmlType::BF16 {
        return Ok(raw
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect());
    }
    let vals = dequantize_tensor_to_f32(info.ggml_type, raw, expected)?;
    Ok(vals
        .into_iter()
        .map(|v| bf16::from_f32(v).to_bits())
        .collect())
}

pub struct CudaGlimmerVision {
    ctx: GlmVisionContext,
    pos_table: Vec<f32>,
    hidden: usize,
    head_dim: usize,
    llm_dim: usize,
    max_image_tokens: u32,
    max_patches: u32,
}

impl CudaGlimmerVision {
    pub fn load(mmproj: &GgufFile, llm_dim: usize, llm_rms_eps: f32) -> Result<Self> {
        Self::load_with_mode(mmproj, llm_dim, llm_rms_eps, false)
    }

    pub fn load_with_mode(
        mmproj: &GgufFile,
        llm_dim: usize,
        llm_rms_eps: f32,
        dynamic: bool,
    ) -> Result<Self> {
        let n_layers = mmproj
            .get_u32("clip.vision.block_count")
            .unwrap_or(50) as usize;
        let hidden = mmproj
            .get_u32("clip.vision.embedding_length")
            .unwrap_or(1536) as usize;
        let ff = mmproj
            .get_u32("clip.vision.feed_forward_length")
            .unwrap_or(8960) as usize;
        let n_heads = mmproj
            .get_u32("clip.vision.attention.head_count")
            .unwrap_or(16) as usize;
        if n_heads == 0 || hidden % n_heads != 0 {
            return Err(EngineError::InvalidConfig(format!(
                "invalid vision hidden={hidden} / n_heads={n_heads}"
            )));
        }
        let head_dim = hidden / n_heads;
        let ln_eps = mmproj
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-5);
        let merge_size = mmproj
            .get_u32("clip.vision.spatial_merge_size")
            .unwrap_or(GLIMMER_MERGE_SIZE);
        if merge_size != GLIMMER_MERGE_SIZE {
            return Err(EngineError::Unsupported(format!(
                "unsupported spatial_merge_size={merge_size} (expected {GLIMMER_MERGE_SIZE})"
            )));
        }

        let mm0_info = mmproj.require_tensor("mm.0.weight")?;
        if mm0_info.ndims != 2 {
            return Err(vis_tensor_err("mm.0.weight", "expected 2D matrix"));
        }
        let proj_dim = mm0_info.dims[1] as usize;
        let max_image_tokens = default_glimmer_max_image_tokens();
        let batch_tokens = std::env::var("LOOPY_GLIMMER_VIS_BATCH_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(max_image_tokens)
            .max(max_image_tokens);
        let max_patches = batch_tokens * merge_size * merge_size;

        let desc = GlmVisDesc {
            n_layers: n_layers as u32,
            hidden: hidden as u32,
            ff: ff as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            patch_in_pad: GLIMMER_PATCH_IN_PAD as u32,
            merge_size,
            proj_dim: proj_dim as u32,
            llm_dim: llm_dim as u32,
            max_patches,
            flags: if dynamic { GLM_VIS_FLAG_DYNAMIC } else { 0 },
            ln_eps,
            rms_eps: llm_rms_eps,
        };

        // Muse Glimmer 1.5 ViT pattern: every 4th layer (3, 7, ..., 47) and the final layer (49)
        // run full global attention; all other layers run 32x32 sparse window attention.
        let layer_is_full: Vec<bool> = (0..n_layers)
            .map(|il| (il + 1) % 4 == 0 || il + 1 == n_layers)
            .collect();
        let mut ctx = GlmVisionContext::new(&desc, &layer_is_full)?;

        // Static image temporal patch sum: W_static = v.patch_embd.weight + v.patch_embd.weight.1
        let w_p0 = read_f32_vec(mmproj, "v.patch_embd.weight", hidden * GLIMMER_PATCH_IN_RAW)?;
        let w_p1 = if mmproj.tensor("v.patch_embd.weight.1").is_some() {
            Some(read_f32_vec(
                mmproj,
                "v.patch_embd.weight.1",
                hidden * GLIMMER_PATCH_IN_RAW,
            )?)
        } else {
            None
        };
        let mut patch_mat = vec![0u16; hidden * GLIMMER_PATCH_IN_PAD];
        let mut patch_t0_mat = vec![0u16; hidden * GLIMMER_PATCH_IN_PAD];
        let mut patch_t1_mat = vec![0u16; hidden * GLIMMER_PATCH_IN_PAD];
        for r in 0..hidden {
            let src0 = &w_p0[r * GLIMMER_PATCH_IN_RAW..(r + 1) * GLIMMER_PATCH_IN_RAW];
            let dst = &mut patch_mat[r * GLIMMER_PATCH_IN_PAD..r * GLIMMER_PATCH_IN_PAD + GLIMMER_PATCH_IN_RAW];
            let dst0 =
                &mut patch_t0_mat[r * GLIMMER_PATCH_IN_PAD..r * GLIMMER_PATCH_IN_PAD + GLIMMER_PATCH_IN_RAW];
            let dst1 =
                &mut patch_t1_mat[r * GLIMMER_PATCH_IN_PAD..r * GLIMMER_PATCH_IN_PAD + GLIMMER_PATCH_IN_RAW];
            for c in 0..GLIMMER_PATCH_IN_RAW {
                dst0[c] = bf16::from_f32(src0[c]).to_bits();
            }
            if let Some(ref p1) = w_p1 {
                let src1 = &p1[r * GLIMMER_PATCH_IN_RAW..(r + 1) * GLIMMER_PATCH_IN_RAW];
                for c in 0..GLIMMER_PATCH_IN_RAW {
                    dst[c] = bf16::from_f32(src0[c] + src1[c]).to_bits();
                    dst1[c] = bf16::from_f32(src1[c]).to_bits();
                }
            } else {
                for c in 0..GLIMMER_PATCH_IN_RAW {
                    dst[c] = bf16::from_f32(src0[c]).to_bits();
                }
            }
        }
        ctx.set_bf16_mat(
            0,
            GLM_VIS_MAT_PATCH,
            &patch_mat,
            hidden as u32,
            GLIMMER_PATCH_IN_PAD as u32,
        )?;
        ctx.set_bf16_mat(
            0,
            GLM_VIS_MAT_PATCH_T0,
            &patch_t0_mat,
            hidden as u32,
            GLIMMER_PATCH_IN_PAD as u32,
        )?;
        ctx.set_bf16_mat(
            0,
            GLM_VIS_MAT_PATCH_T1,
            &patch_t1_mat,
            hidden as u32,
            GLIMMER_PATCH_IN_PAD as u32,
        )?;
        drop(patch_mat);
        drop(patch_t0_mat);
        drop(patch_t1_mat);

        let pos_elems = (GLIMMER_POS_GRID as usize) * (GLIMMER_POS_GRID as usize) * hidden;
        let pos_table = read_f32_vec(mmproj, "v.position_embd.weight", pos_elems)?;
        ctx.set_f32_vec(0, GLM_VIS_F32_POS_TABLE, &pos_table)?;

        ctx.set_f32_vec(0, GLM_VIS_F32_PRE_LN_W, &read_f32_vec(mmproj, "v.pre_ln.weight", hidden)?)?;
        ctx.set_f32_vec(0, GLM_VIS_F32_PRE_LN_B, &read_f32_vec(mmproj, "v.pre_ln.bias", hidden)?)?;
        ctx.set_f32_vec(0, GLM_VIS_F32_POST_LN_W, &read_f32_vec(mmproj, "v.post_ln.weight", hidden)?)?;
        ctx.set_f32_vec(0, GLM_VIS_F32_POST_LN_B, &read_f32_vec(mmproj, "v.post_ln.bias", hidden)?)?;

        for il in 0..n_layers {
            let l = il as u32;
            ctx.set_f32_vec(
                l,
                GLM_VIS_F32_LN1_W,
                &read_f32_vec(mmproj, &format!("v.blk.{il}.ln1.weight"), hidden)?,
            )?;
            ctx.set_f32_vec(
                l,
                GLM_VIS_F32_LN1_B,
                &read_f32_vec(mmproj, &format!("v.blk.{il}.ln1.bias"), hidden)?,
            )?;
            ctx.set_f32_vec(
                l,
                GLM_VIS_F32_LN2_W,
                &read_f32_vec(mmproj, &format!("v.blk.{il}.ln2.weight"), hidden)?,
            )?;
            ctx.set_f32_vec(
                l,
                GLM_VIS_F32_LN2_B,
                &read_f32_vec(mmproj, &format!("v.blk.{il}.ln2.bias"), hidden)?,
            )?;

            let mut qkv_w = Vec::with_capacity(3 * hidden * hidden);
            qkv_w.extend_from_slice(&read_bf16_mat(
                mmproj,
                &format!("v.blk.{il}.attn_q.weight"),
                hidden,
                hidden,
            )?);
            qkv_w.extend_from_slice(&read_bf16_mat(
                mmproj,
                &format!("v.blk.{il}.attn_k.weight"),
                hidden,
                hidden,
            )?);
            qkv_w.extend_from_slice(&read_bf16_mat(
                mmproj,
                &format!("v.blk.{il}.attn_v.weight"),
                hidden,
                hidden,
            )?);
            ctx.set_bf16_mat(l, GLM_VIS_MAT_QKV, &qkv_w, (3 * hidden) as u32, hidden as u32)?;

            let mut qkv_b = Vec::with_capacity(3 * hidden);
            qkv_b.extend_from_slice(&read_f32_vec(mmproj, &format!("v.blk.{il}.attn_q.bias"), hidden)?);
            qkv_b.extend_from_slice(&read_f32_vec(mmproj, &format!("v.blk.{il}.attn_k.bias"), hidden)?);
            qkv_b.extend_from_slice(&read_f32_vec(mmproj, &format!("v.blk.{il}.attn_v.bias"), hidden)?);
            ctx.set_f32_vec(l, GLM_VIS_F32_QKV_B, &qkv_b)?;

            let out_w = read_bf16_mat(mmproj, &format!("v.blk.{il}.attn_out.weight"), hidden, hidden)?;
            ctx.set_bf16_mat(l, GLM_VIS_MAT_OUT, &out_w, hidden as u32, hidden as u32)?;
            ctx.set_f32_vec(
                l,
                GLM_VIS_F32_OUT_B,
                &read_f32_vec(mmproj, &format!("v.blk.{il}.attn_out.bias"), hidden)?,
            )?;

            let up_w = read_bf16_mat(mmproj, &format!("v.blk.{il}.ffn_up.weight"), ff, hidden)?;
            ctx.set_bf16_mat(l, GLM_VIS_MAT_FFN_UP, &up_w, ff as u32, hidden as u32)?;
            ctx.set_f32_vec(
                l,
                GLM_VIS_F32_FFN_UP_B,
                &read_f32_vec(mmproj, &format!("v.blk.{il}.ffn_up.bias"), ff)?,
            )?;

            let dn_w = read_bf16_mat(mmproj, &format!("v.blk.{il}.ffn_down.weight"), hidden, ff)?;
            ctx.set_bf16_mat(l, GLM_VIS_MAT_FFN_DN, &dn_w, hidden as u32, ff as u32)?;
            ctx.set_f32_vec(
                l,
                GLM_VIS_F32_FFN_DN_B,
                &read_f32_vec(mmproj, &format!("v.blk.{il}.ffn_down.bias"), hidden)?,
            )?;
        }

        let merge_sq = (merge_size * merge_size) as usize;
        let mm0_w = read_bf16_mat(mmproj, "mm.0.weight", proj_dim, hidden * merge_sq)?;
        ctx.set_bf16_mat(
            0,
            GLM_VIS_MAT_MM0,
            &mm0_w,
            proj_dim as u32,
            (hidden * merge_sq) as u32,
        )?;
        let mm1_w = read_bf16_mat(mmproj, "mm.1.weight", proj_dim, proj_dim)?;
        ctx.set_bf16_mat(0, GLM_VIS_MAT_MM1, &mm1_w, proj_dim as u32, proj_dim as u32)?;
        let mm2_w = read_bf16_mat(mmproj, "mm.2.weight", llm_dim, proj_dim)?;
        ctx.set_bf16_mat(0, GLM_VIS_MAT_MM2, &mm2_w, llm_dim as u32, proj_dim as u32)?;

        ctx.finalize()?;

        Ok(Self {
            ctx,
            pos_table,
            hidden,
            head_dim,
            llm_dim,
            max_image_tokens,
            max_patches,
        })
    }

    pub fn max_image_tokens(&self) -> u32 {
        self.max_image_tokens
    }

    pub fn device_bytes(&self) -> Result<u64> {
        Ok(self.ctx.device_bytes()?)
    }

    pub fn set_scratch(&mut self, ptr: *mut u8, n_bytes: u64) -> Result<()> {
        Ok(self.ctx.set_scratch(ptr, n_bytes)?)
    }

    fn encode_image_cpu_prep(&mut self, image_bytes: &[u8]) -> Result<(usize, Vec<f32>)> {
        let prep = prepare_glimmer_image(
            image_bytes,
            &self.pos_table,
            self.hidden,
            self.head_dim,
            self.max_image_tokens,
        )?;
        let mut out = vec![0.0f32; prep.n_merged * self.llm_dim];
        self.ctx.encode(
            prep.n_patches,
            prep.grid_h,
            prep.grid_w,
            prep.n_windows,
            &prep.win_offsets,
            &prep.inv_perm,
            &prep.patches_bf16,
            &prep.pos_emb_f32,
            &prep.rope_cos,
            &prep.rope_sin,
            &mut out,
        )?;
        Ok((prep.n_merged, out))
    }

    /// Preprocesses and encodes `image_bytes` on the GPU, returning `(n_merged, embeds_f32)`.
    pub fn encode_image(&mut self, image_bytes: &[u8]) -> Result<(usize, Vec<f32>)> {
        let mut batch = self.encode_images_batch(&[image_bytes])?;
        Ok(batch.pop().expect("single image batch result"))
    }

    /// Preprocesses (GPU Lanczos3 + patch extraction + 2D RoPE) and batch-encodes `payloads`
    /// through the 50-layer ViT in minimal passes (`sum(n_patches) <= max_patches` per pass).
    /// Setting `LOOPY_GLIMMER_VIS_SERIAL=1` forces the legacy CPU-prep + serial single-image path.
    pub fn encode_images_batch(&mut self, payloads: &[&[u8]]) -> Result<Vec<(usize, Vec<f32>)>> {
        if payloads.is_empty() {
            return Ok(Vec::new());
        }
        let force_serial = std::env::var("LOOPY_GLIMMER_VIS_SERIAL")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"));
        if force_serial {
            return payloads
                .iter()
                .map(|b| self.encode_image_cpu_prep(b))
                .collect();
        }

        let decoded = decode_glimmer_rgb_batch(payloads, self.max_image_tokens)?;
        let mut results = Vec::with_capacity(decoded.len());
        let mut batch_buf: Vec<f32> = Vec::new();
        let mut idx = 0usize;
        while idx < decoded.len() {
            let mut end = idx;
            let mut sum_patches = 0u32;
            let mut sum_merged = 0usize;
            while end < decoded.len() {
                let np = decoded[end].n_patches;
                if end > idx && sum_patches.saturating_add(np) > self.max_patches {
                    break;
                }
                sum_patches = sum_patches.saturating_add(np);
                sum_merged += decoded[end].n_merged;
                end += 1;
            }
            let slice = &decoded[idx..end];
            let items: Vec<(&[u8], u32, u32, u32, u32)> = slice
                .iter()
                .map(|d| (d.rgb.as_slice(), d.orig_h, d.orig_w, d.grid_h, d.grid_w))
                .collect();
            batch_buf.resize(sum_merged * self.llm_dim, 0.0);
            self.ctx.encode_rgb_batch(&items, &mut batch_buf)?;

            let mut m_off = 0usize;
            for d in slice {
                let len = d.n_merged * self.llm_dim;
                results.push((d.n_merged, batch_buf[m_off..m_off + len].to_vec()));
                m_off += len;
            }
            idx = end;
        }
        Ok(results)
    }

    /// Batch-encodes mixed static images and 2-frame video temporal groups (`GlimmerRawImage`)
    /// through the 50-layer ViT on the GPU in minimal batched passes (`sum(n_patches) <= max_patches`).
    pub fn encode_raw_media_batch(
        &mut self,
        media: &[GlimmerRawImage],
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        if media.is_empty() {
            return Ok(Vec::new());
        }
        if media.iter().all(|m| m.temporal_pair.is_none()) {
            let payloads: Vec<&[u8]> = media.iter().map(|m| m.bytes.as_slice()).collect();
            return self.encode_images_batch(&payloads);
        }

        // Decode any static images in parallel first while borrowing pre-decoded video RGB pairs.
        let mut static_indices = Vec::new();
        let mut static_payloads = Vec::new();
        for (i, m) in media.iter().enumerate() {
            if m.temporal_pair.is_none() {
                static_indices.push(i);
                static_payloads.push(m.bytes.as_slice());
            }
        }
        let decoded_statics = if static_payloads.is_empty() {
            Vec::new()
        } else {
            decode_glimmer_rgb_batch(&static_payloads, self.max_image_tokens)?
        };
        let mut static_slots: Vec<Option<GlimmerDecodedRgb>> = vec![None; media.len()];
        for (idx, dec) in static_indices.into_iter().zip(decoded_statics) {
            static_slots[idx] = Some(dec);
        }

        let mut results = Vec::with_capacity(media.len());
        let mut batch_buf: Vec<f32> = Vec::new();
        let mut idx = 0usize;
        while idx < media.len() {
            let mut end = idx;
            let mut sum_patches = 0u32;
            let mut sum_merged = 0usize;
            while end < media.len() {
                let (np, nm) = if let Some(ref tp) = media[end].temporal_pair {
                    (tp.n_patches, media[end].n_merged)
                } else {
                    let d = static_slots[end].as_ref().expect("decoded static image");
                    (d.n_patches, d.n_merged)
                };
                if end > idx && sum_patches.saturating_add(np) > self.max_patches {
                    break;
                }
                sum_patches = sum_patches.saturating_add(np);
                sum_merged += nm;
                end += 1;
            }

            let mut inputs: Vec<GlmVisBatchInput<'_>> = Vec::with_capacity(end - idx);
            let mut merged_counts: Vec<usize> = Vec::with_capacity(end - idx);
            for slot_i in idx..end {
                if let Some(ref tp) = media[slot_i].temporal_pair {
                    inputs.push(GlmVisBatchInput {
                        rgb: tp.rgb_t0.as_slice(),
                        rgb_t1: Some(tp.rgb_t1.as_slice()),
                        orig_h: tp.orig_h,
                        orig_w: tp.orig_w,
                        grid_h: tp.grid_h,
                        grid_w: tp.grid_w,
                        pool_factor: tp.pool_factor,
                    });
                    merged_counts.push(media[slot_i].n_merged);
                } else {
                    let d = static_slots[slot_i].as_ref().expect("decoded static image");
                    inputs.push(GlmVisBatchInput {
                        rgb: d.rgb.as_slice(),
                        rgb_t1: None,
                        orig_h: d.orig_h,
                        orig_w: d.orig_w,
                        grid_h: d.grid_h,
                        grid_w: d.grid_w,
                        pool_factor: 1,
                    });
                    merged_counts.push(d.n_merged);
                }
            }
            batch_buf.resize(sum_merged * self.llm_dim, 0.0);
            self.ctx.encode_media_batch(&inputs, &mut batch_buf)?;

            let mut m_off = 0usize;
            for nm in merged_counts {
                let len = nm * self.llm_dim;
                results.push((nm, batch_buf[m_off..m_off + len].to_vec()));
                m_off += len;
            }
            idx = end;
        }
        Ok(results)
    }
}
