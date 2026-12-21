//! Inkling 2 DSpark speculative drafter kernels (`ShaderSuite::Inkling2DSpark`).

#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputePipelineState;

use crate::buffer::BufferView;
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, QuantType, ShaderSuite};

pub const DSPARK_SPLIT_KEYS: u32 = 128;
pub const DSPARK_MAX_GQA: usize = 8;
pub const DSPARK_VOCAB_ROWS_PER_TG: u32 = 16;

const TPG_128: [u32; 3] = [128, 1, 1];
const TPG_256: [u32; 3] = [256, 1, 1];

pub const fn dspark_attn_partial_floats(
    len: usize,
    max_splits: usize,
    n_heads: usize,
    hd: usize,
) -> usize {
    len * max_splits * n_heads * (hd + 2)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DSparkCopyParams {
    pub n_elems: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DSparkCtxMixParams {
    pub n_tok: u32,
    pub d: u32,
    pub n_feats: u32,
    pub tap_feat_stride: u32,
    pub tok_off: u32,
    pub out_stride: u32,
    pub pos0: u32,
    pub out_ring_cap: u32,
    pub eps: f32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DSparkHeadNormRopeParams {
    pub n_tok: u32,
    pub n_heads: u32,
    pub hd: u32,
    pub rope_dim: u32,
    pub pos0: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub out_stride: u32,
    pub kv_cap: u32,
    pub kv_dim: u32,
    pub dst_is_f16: u32,
    pub copy_v: u32,
    pub rope_theta: f32,
    pub eps: f32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DSparkFillMaskParams {
    pub len: u32,
    pub d: u32,
    pub has_scale: u32,
    pub embedding_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DSparkAddNormParams {
    pub n_tok: u32,
    pub d: u32,
    pub x_stride: u32,
    pub add_stride: u32,
    pub out_stride: u32,
    pub eps: f32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DSparkBlockAttnParams {
    pub n_ctx: u32,
    pub len: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub hd: u32,
    pub sliding_window: u32,
    pub is_swa: u32,
    pub kv_cap: u32,
    pub split_keys: u32,
    pub max_splits: u32,
    pub part_stride: u32,
    pub attn_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DSparkMarkovParams {
    pub r: u32,
    pub d: u32,
    pub vocab_size: u32,
    pub n_tg: u32,
    pub j_step: u32,
    pub anchor: u32,
    pub f_rnn_row: u32,
    pub w1_row_bytes: u32,
    pub w2_row_bytes: u32,
    pub has_w2_b: u32,
    pub write_logits: u32,
    pub softcap: f32,
}

fn dispatch<T: Copy>(
    batch: &CommandBatch<'_>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    views: &[&BufferView],
    params: &T,
    grid: [u32; 3],
    tpg: [u32; 3],
) {
    batch.set_pipeline(pso);
    for (i, v) in views.iter().enumerate() {
        batch.set_view(i, v);
    }
    batch.set_bytes(views.len(), params);
    batch.dispatch_threadgroups(grid, tpg);
}

fn check_markov_qt(op: &str, ty: QuantType, r: u32, allow_q4_0: bool) -> Result<(), MetalError> {
    let ok_ty = matches!(
        ty,
        QuantType::F32 | QuantType::F16 | QuantType::BF16 | QuantType::Q8_0
    ) || (allow_q4_0 && ty == QuantType::Q4_0);
    if !ok_ty {
        return Err(MetalError::InvalidParams(format!(
            "{op}: unsupported DSpark Markov quant type {ty:?}"
        )));
    }
    let be = ty.block_elems() as u32;
    if be > 1 && !r.is_multiple_of(be) {
        return Err(MetalError::InvalidParams(format!(
            "{op}: r={r} must be a multiple of {be} for {ty:?}"
        )));
    }
    Ok(())
}

pub struct Inkling2DSparkKernels {
    pipelines: Arc<PipelineCache>,
    dummy: BufferView,
}

impl Inkling2DSparkKernels {
    pub fn new(pipelines: Arc<PipelineCache>) -> Result<Self, MetalError> {
        let dummy = pipelines
            .device()
            .alloc_shared_zeroed(64, Some("ink2_dspark_dummy"))?
            .full_view();
        Ok(Self { pipelines, dummy })
    }

    pub fn pso(
        &self,
        fn_name: &'static str,
        quant_type: QuantType,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
        self.pipelines.get_pipeline(PipelineKey {
            suite: ShaderSuite::Inkling2DSpark,
            fn_name,
            quant_type,
            ..Default::default()
        })
    }

    pub fn copy_f32(
        &self,
        batch: &CommandBatch<'_>,
        src: &BufferView,
        dst: &BufferView,
        n_elems: u32,
    ) -> Result<(), MetalError> {
        if n_elems == 0 {
            return Ok(());
        }
        let pso = self.pso("dspark_copy_f32", QuantType::F32)?;
        let p = DSparkCopyParams {
            n_elems,
            _pad: [0; 3],
        };
        dispatch(batch, &pso, &[src, dst], &p, [n_elems.div_ceil(256), 1, 1], TPG_256);
        Ok(())
    }

    pub fn ctx_mix_norm(
        &self,
        batch: &CommandBatch<'_>,
        taps: &BufferView,
        mix: &BufferView,
        norm: &BufferView,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        n_feats: u32,
        tap_feat_stride: u32,
        tok_off: u32,
        out_stride: u32,
        pos0: u32,
        out_ring_cap: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let pso = self.pso("dspark_ctx_mix_norm", QuantType::F32)?;
        let p = DSparkCtxMixParams {
            n_tok,
            d,
            n_feats,
            tap_feat_stride,
            tok_off,
            out_stride,
            pos0,
            out_ring_cap,
            eps,
            _pad: [0; 3],
        };
        dispatch(batch, &pso, &[taps, mix, norm, out], &p, [n_tok, 1, 1], TPG_256);
        Ok(())
    }

    pub fn head_norm_rope(
        &self,
        batch: &CommandBatch<'_>,
        src_k: &BufferView,
        src_v: Option<&BufferView>,
        norm_w: &BufferView,
        dst_k: &BufferView,
        dst_v_f16: Option<&BufferView>,
        n_tok: u32,
        n_heads: u32,
        hd: u32,
        rope_dim: u32,
        pos0: u32,
        k_stride: u32,
        v_stride: u32,
        out_stride: u32,
        kv_cap: u32,
        dst_is_f16: bool,
        rope_theta: f32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if hd > 256 || !rope_dim.is_multiple_of(2) || rope_dim > hd {
            return Err(MetalError::InvalidParams(format!(
                "dspark_head_norm_rope: invalid hd={hd}, rope_dim={rope_dim}"
            )));
        }
        let copy_v = dst_is_f16 && src_v.is_some() && dst_v_f16.is_some();
        let pso = self.pso("dspark_head_norm_rope", QuantType::F32)?;
        let p = DSparkHeadNormRopeParams {
            n_tok,
            n_heads,
            hd,
            rope_dim,
            pos0,
            k_stride,
            v_stride,
            out_stride,
            kv_cap,
            kv_dim: n_heads * hd,
            dst_is_f16: u32::from(dst_is_f16),
            copy_v: u32::from(copy_v),
            rope_theta,
            eps,
            _pad: [0; 2],
        };
        dispatch(
            batch,
            &pso,
            &[
                src_k,
                src_v.unwrap_or(&self.dummy),
                norm_w,
                dst_k,
                dst_v_f16.unwrap_or(&self.dummy),
            ],
            &p,
            [n_heads, n_tok, 1],
            TPG_128,
        );
        Ok(())
    }

    pub fn fill_mask_scale(
        &self,
        batch: &CommandBatch<'_>,
        mask_embd: &BufferView,
        x: &BufferView,
        len: u32,
        d: u32,
        embedding_scale: f32,
    ) -> Result<(), MetalError> {
        if len == 0 || d == 0 {
            return Ok(());
        }
        let pso = self.pso("dspark_fill_mask_scale", QuantType::F32)?;
        let p = DSparkFillMaskParams {
            len,
            d,
            has_scale: u32::from(embedding_scale != 0.0),
            embedding_scale,
        };
        dispatch(
            batch,
            &pso,
            &[mask_embd, x],
            &p,
            [d.div_ceil(256), len, 1],
            TPG_256,
        );
        Ok(())
    }

    pub fn add_rms_norm(
        &self,
        batch: &CommandBatch<'_>,
        x: &BufferView,
        add_in: &BufferView,
        norm_w: &BufferView,
        out: &BufferView,
        n_tok: u32,
        d: u32,
        x_stride: u32,
        add_stride: u32,
        out_stride: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let pso = self.pso("dspark_add_rms_norm", QuantType::F32)?;
        let p = DSparkAddNormParams {
            n_tok,
            d,
            x_stride,
            add_stride,
            out_stride,
            eps,
            _pad: [0; 2],
        };
        dispatch(
            batch,
            &pso,
            &[x, add_in, norm_w, out],
            &p,
            [n_tok, 1, 1],
            TPG_256,
        );
        Ok(())
    }

    pub fn silu_mul(
        &self,
        batch: &CommandBatch<'_>,
        gate: &BufferView,
        up: &BufferView,
        out: &BufferView,
        n_elems: u32,
    ) -> Result<(), MetalError> {
        if n_elems == 0 {
            return Ok(());
        }
        let pso = self.pso("dspark_silu_mul", QuantType::F32)?;
        let p = DSparkCopyParams {
            n_elems,
            _pad: [0; 3],
        };
        dispatch(
            batch,
            &pso,
            &[gate, up, out],
            &p,
            [n_elems.div_ceil(256), 1, 1],
            TPG_256,
        );
        Ok(())
    }

    pub fn add_inplace(
        &self,
        batch: &CommandBatch<'_>,
        dst: &BufferView,
        rhs: &BufferView,
        n_elems: u32,
    ) -> Result<(), MetalError> {
        if n_elems == 0 {
            return Ok(());
        }
        let pso = self.pso("dspark_add_inplace", QuantType::F32)?;
        let p = DSparkCopyParams {
            n_elems,
            _pad: [0; 3],
        };
        dispatch(
            batch,
            &pso,
            &[dst, rhs],
            &p,
            [n_elems.div_ceil(256), 1, 1],
            TPG_256,
        );
        Ok(())
    }

    pub fn block_attn(
        &self,
        batch: &CommandBatch<'_>,
        q: &BufferView,
        ctx_k: &BufferView,
        ctx_v: &BufferView,
        blk_k: &BufferView,
        blk_v: &BufferView,
        part: &BufferView,
        out: &BufferView,
        n_ctx: u32,
        len: u32,
        n_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        sliding_window: u32,
        is_swa: bool,
        kv_cap: u32,
        attn_scale: f32,
    ) -> Result<(), MetalError> {
        if len == 0 {
            return Ok(());
        }
        if hd > 128
            || n_kv_heads == 0
            || !n_heads.is_multiple_of(n_kv_heads)
            || (n_heads / n_kv_heads) as usize > DSPARK_MAX_GQA
        {
            return Err(MetalError::InvalidParams(format!(
                "dspark_block_attn: unsupported dims n_heads={n_heads}, n_kv_heads={n_kv_heads}, hd={hd}"
            )));
        }
        let n_drop = if is_swa && sliding_window > 0 && n_ctx >= sliding_window {
            n_ctx - (sliding_window - 1)
        } else {
            0
        };
        let n_keys = (n_ctx - n_drop) + len;
        let max_splits = n_keys.div_ceil(DSPARK_SPLIT_KEYS).max(1);
        let p = DSparkBlockAttnParams {
            n_ctx,
            len,
            n_heads,
            n_kv_heads,
            hd,
            sliding_window,
            is_swa: u32::from(is_swa),
            kv_cap,
            split_keys: DSPARK_SPLIT_KEYS,
            max_splits,
            part_stride: hd + 2,
            attn_scale,
        };
        let p_split = self.pso("dspark_block_attn_split", QuantType::F32)?;
        dispatch(
            batch,
            &p_split,
            &[q, ctx_k, ctx_v, blk_k, blk_v, part, out],
            &p,
            [max_splits, n_kv_heads, len],
            TPG_128,
        );
        if max_splits > 1 {
            batch.memory_barrier_buffers();
            let p_merge = self.pso("dspark_block_attn_merge", QuantType::F32)?;
            dispatch(
                batch,
                &p_merge,
                &[part, out],
                &p,
                [n_heads, len, 1],
                TPG_128,
            );
        }
        Ok(())
    }

    pub fn markov_init(
        &self,
        batch: &CommandBatch<'_>,
        s_buf: &BufferView,
        prev_tok: &BufferView,
        r: u32,
        anchor: u32,
    ) -> Result<(), MetalError> {
        let pso = self.pso("dspark_markov_init", QuantType::F32)?;
        let p = DSparkMarkovParams {
            r,
            anchor,
            ..Default::default()
        };
        dispatch(batch, &pso, &[s_buf, prev_tok], &p, [1, 1, 1], TPG_256);
        Ok(())
    }

    pub fn markov_joint_prep(
        &self,
        batch: &CommandBatch<'_>,
        w1_ty: QuantType,
        s_buf: &BufferView,
        markov_w1: &BufferView,
        prev_tok: &BufferView,
        hid: &BufferView,
        f_rnn: &BufferView,
        joint: &BufferView,
        r: u32,
        d: u32,
        j_step: u32,
        f_rnn_row: u32,
    ) -> Result<(), MetalError> {
        check_markov_qt("dspark_markov_joint_prep", w1_ty, r, false)?;
        let pso = self.pso("dspark_markov_joint_prep", w1_ty)?;
        let p = DSparkMarkovParams {
            r,
            d,
            j_step,
            f_rnn_row,
            w1_row_bytes: w1_ty.row_bytes(r as usize) as u32,
            ..Default::default()
        };
        dispatch(
            batch,
            &pso,
            &[s_buf, markov_w1, prev_tok, hid, f_rnn, joint],
            &p,
            [1, 1, 1],
            TPG_256,
        );
        Ok(())
    }

    pub fn markov_gru_step(
        &self,
        batch: &CommandBatch<'_>,
        s_buf: &BufferView,
        j_raw: &BufferView,
        joint_b: &BufferView,
        m_buf: &BufferView,
        r: u32,
    ) -> Result<(), MetalError> {
        let pso = self.pso("dspark_markov_gru_step", QuantType::F32)?;
        let p = DSparkMarkovParams {
            r,
            ..Default::default()
        };
        dispatch(
            batch,
            &pso,
            &[s_buf, j_raw, joint_b, m_buf],
            &p,
            [1, 1, 1],
            TPG_256,
        );
        Ok(())
    }

    pub fn markov_vocab_step(
        &self,
        batch: &CommandBatch<'_>,
        w2_ty: QuantType,
        w2: &BufferView,
        w2_b: Option<&BufferView>,
        base_logits: &BufferView,
        m_buf: &BufferView,
        part_out: &BufferView,
        debug_logits: Option<&BufferView>,
        draft_toks: &BufferView,
        draft_conf: &BufferView,
        prev_tok: &BufferView,
        r: u32,
        vocab_size: u32,
        j_step: u32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        check_markov_qt("dspark_markov_vocab_s1", w2_ty, r, true)?;
        let n_tg = vocab_size.div_ceil(DSPARK_VOCAB_ROWS_PER_TG).max(1);
        let p = DSparkMarkovParams {
            r,
            d: 0,
            vocab_size,
            n_tg,
            j_step,
            anchor: 0,
            f_rnn_row: 0,
            w1_row_bytes: 0,
            w2_row_bytes: w2_ty.row_bytes(r as usize) as u32,
            has_w2_b: u32::from(w2_b.is_some()),
            write_logits: u32::from(debug_logits.is_some()),
            softcap,
        };
        let s1 = self.pso("dspark_markov_vocab_s1", w2_ty)?;
        dispatch(
            batch,
            &s1,
            &[
                w2,
                w2_b.unwrap_or(&self.dummy),
                base_logits,
                m_buf,
                part_out,
                debug_logits.unwrap_or(&self.dummy),
            ],
            &p,
            [n_tg, 1, 1],
            TPG_128,
        );
        batch.memory_barrier_buffers();
        let s2 = self.pso("dspark_markov_vocab_s2", QuantType::F32)?;
        dispatch(
            batch,
            &s2,
            &[part_out, draft_toks, draft_conf, prev_tok],
            &p,
            [1, 1, 1],
            TPG_256,
        );
        Ok(())
    }
}
