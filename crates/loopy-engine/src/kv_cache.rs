use std::sync::Arc;

use half::f16;
use loopy_core::GemmaConfig;
use loopy_metal::{BufferView, MetalBuffer, MetalDevice, ResidencySet};

use crate::error::{EngineError, Result};

/// Extra ring slots beyond `sliding_window` so batched prefill chunks (`<= 512`) and
/// speculative verify + `truncate_to` rollback never overwrite live window positions.
pub const DEFAULT_SWA_SLACK: usize = 512;

#[derive(Debug)]
struct LayerKv {
    is_swa: bool,
    capacity: usize,
    n_kv_heads: usize,
    head_dim: usize,
    k_buf: Arc<MetalBuffer>,
    v_buf: Arc<MetalBuffer>,
    k_view: BufferView,
    v_view: BufferView,
}

impl LayerKv {
    fn new(
        device: &MetalDevice,
        layer_idx: usize,
        is_swa: bool,
        capacity: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let bytes = capacity
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(std::mem::size_of::<u16>()))
            .ok_or_else(|| EngineError::InvalidConfig("KV buffer size overflow".into()))?;
        let k_label = format!("kv_k_L{layer_idx}");
        let v_label = format!("kv_v_L{layer_idx}");
        let k_buf = device.alloc_shared_zeroed(bytes, Some(&k_label))?;
        let v_buf = device.alloc_shared_zeroed(bytes, Some(&v_label))?;
        let k_view = k_buf.full_view();
        let v_view = v_buf.full_view();
        Ok(Self {
            is_swa,
            capacity,
            n_kv_heads,
            head_dim,
            k_buf,
            v_buf,
            k_view,
            v_view,
        })
    }

    fn stride_elems(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    fn byte_size(&self) -> usize {
        self.k_buf.len() + self.v_buf.len()
    }

    fn grow(&mut self, device: &MetalDevice, layer_idx: usize, new_cap: usize, valid_len: usize) -> Result<()> {
        debug_assert!(!self.is_swa, "SWA ring buffers must never grow");
        if new_cap <= self.capacity {
            return Ok(());
        }
        let stride_bytes = self.stride_elems() * std::mem::size_of::<u16>();
        let new_bytes = new_cap * stride_bytes;
        let k_label = format!("kv_k_L{layer_idx}");
        let v_label = format!("kv_v_L{layer_idx}");
        let new_k = device.alloc_shared_zeroed(new_bytes, Some(&k_label))?;
        let new_v = device.alloc_shared_zeroed(new_bytes, Some(&v_label))?;

        let copy_bytes = valid_len.min(self.capacity) * stride_bytes;
        if copy_bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(self.k_buf.contents_ptr(), new_k.contents_ptr(), copy_bytes);
                std::ptr::copy_nonoverlapping(self.v_buf.contents_ptr(), new_v.contents_ptr(), copy_bytes);
            }
        }

        self.k_view = new_k.full_view();
        self.v_view = new_v.full_view();
        self.k_buf = new_k;
        self.v_buf = new_v;
        self.capacity = new_cap;
        Ok(())
    }
}

/// GPU FP16 KV cache supporting:
/// - O(1)-memory SWA ring buffers (`sliding_window + slack`)
/// - Full-attention KV buffers with on-demand growth
/// - Shared-KV layer resolution (`kv_source_layer` and `gemma4-assistant`)
/// - Instant `truncate_to(pos)` rollback for rejected speculative tokens
pub struct KvCache {
    device: MetalDevice,
    layers: Vec<Option<LayerKv>>,
    kv_sources: Vec<usize>,
    sliding_window: usize,
    swa_capacity: usize,
    full_capacity: usize,
    max_context_length: usize,
    seq_len: usize,
    residency: ResidencySet,
}

impl Drop for KvCache {
    fn drop(&mut self) {
        self.residency.end_residency();
        self.device.detach_residency_set(&self.residency);
    }
}

impl KvCache {
    pub fn new(
        device: MetalDevice,
        config: &GemmaConfig,
        initial_full_capacity: usize,
        swa_slack: usize,
    ) -> Result<Self> {
        let max_context_length = config.context_length.max(1);
        let swa_capacity = if config.sliding_window > 0 {
            config.sliding_window + swa_slack.max(8)
        } else {
            0
        };
        let full_capacity = initial_full_capacity.clamp(1, max_context_length);

        let mut layers = Vec::with_capacity(config.n_layers);
        let mut kv_sources = Vec::with_capacity(config.n_layers);

        for l in &config.layers {
            if let Some(src) = l.kv_source_layer {
                layers.push(None);
                kv_sources.push(src);
            } else {
                let cap = if l.is_swa && swa_capacity > 0 {
                    swa_capacity
                } else {
                    full_capacity
                };
                layers.push(Some(LayerKv::new(
                    &device,
                    l.layer_idx,
                    l.is_swa && swa_capacity > 0,
                    cap,
                    l.n_kv_heads,
                    l.head_dim,
                )?));
                kv_sources.push(l.layer_idx);
            }
        }

        let residency = Self::build_residency(&device, &layers)?;
        Ok(Self {
            device,
            layers,
            kv_sources,
            sliding_window: config.sliding_window,
            swa_capacity,
            full_capacity,
            max_context_length,
            seq_len: 0,
            residency,
        })
    }

    fn build_residency(device: &MetalDevice, layers: &[Option<LayerKv>]) -> Result<ResidencySet> {
        let count = layers.iter().flatten().count() * 2;
        let rs = device.new_residency_set_or_null(count.max(4), Some("loopy_kv_residency"));
        for lkv in layers.iter().flatten() {
            rs.add_buffer(&lkv.k_buf);
            rs.add_buffer(&lkv.v_buf);
        }
        rs.commit_and_pin();
        device.attach_residency_set(&rs);
        Ok(rs)
    }

    pub fn ensure_capacity(&mut self, needed_seq_len: usize) -> Result<()> {
        if needed_seq_len <= self.full_capacity {
            return Ok(());
        }
        let has_full = self.layers.iter().flatten().any(|l| !l.is_swa);
        if !has_full {
            return Ok(());
        }
        let target = needed_seq_len
            .next_power_of_two()
            .max(self.full_capacity * 2)
            .min(self.max_context_length.max(needed_seq_len));
        for (i, slot) in self.layers.iter_mut().enumerate() {
            if let Some(lkv) = slot {
                if !lkv.is_swa {
                    lkv.grow(&self.device, i, target, self.seq_len)?;
                }
            }
        }
        self.full_capacity = target;

        self.residency.end_residency();
        self.device.detach_residency_set(&self.residency);
        self.residency = Self::build_residency(&self.device, &self.layers)?;
        Ok(())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    #[inline]
    pub fn sliding_window(&self) -> usize {
        self.sliding_window
    }

    #[inline]
    pub fn swa_capacity(&self) -> usize {
        self.swa_capacity
    }

    #[inline]
    pub fn full_capacity(&self) -> usize {
        self.full_capacity
    }

    #[inline]
    pub fn resolve_layer(&self, layer: usize) -> usize {
        self.kv_sources[layer]
    }

    #[inline]
    pub fn has_own_kv(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    #[inline]
    pub fn layer_capacity(&self, layer: usize) -> usize {
        let src = self.kv_sources[layer];
        self.layers[src].as_ref().expect("resolved KV layer").capacity
    }

    #[inline]
    pub fn k_view(&self, layer: usize) -> &BufferView {
        let src = self.kv_sources[layer];
        &self.layers[src].as_ref().expect("resolved KV layer").k_view
    }

    #[inline]
    pub fn v_view(&self, layer: usize) -> &BufferView {
        let src = self.kv_sources[layer];
        &self.layers[src].as_ref().expect("resolved KV layer").v_view
    }

    #[inline]
    pub fn clear(&mut self) {
        self.seq_len = 0;
    }

    /// Instant O(1) rollback for rejected speculative tokens or prefix reuse.
    #[inline]
    pub fn truncate_to(&mut self, pos: usize) {
        if pos < self.seq_len {
            self.seq_len = pos;
        }
    }

    #[inline]
    pub fn set_len(&mut self, new_len: usize) {
        self.seq_len = new_len;
    }

    pub fn residency_set(&self) -> &ResidencySet {
        &self.residency
    }

    pub fn swa_allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .filter(|l| l.is_swa)
            .map(LayerKv::byte_size)
            .sum()
    }

    pub fn full_allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .filter(|l| !l.is_swa)
            .map(LayerKv::byte_size)
            .sum()
    }

    pub fn total_allocated_bytes(&self) -> usize {
        self.layers.iter().flatten().map(LayerKv::byte_size).sum()
    }

    pub fn read_k_f32(&self, layer: usize, pos: usize) -> Vec<f32> {
        let src = self.kv_sources[layer];
        let lkv = self.layers[src].as_ref().expect("resolved KV layer");
        let slot = if lkv.is_swa { pos % lkv.capacity } else { pos };
        let stride = lkv.stride_elems();
        let all = lkv.k_buf.read_vec::<f16>((slot + 1) * stride);
        all[slot * stride..(slot + 1) * stride]
            .iter()
            .map(|h| h.to_f32())
            .collect()
    }

    pub fn read_v_f32(&self, layer: usize, pos: usize) -> Vec<f32> {
        let src = self.kv_sources[layer];
        let lkv = self.layers[src].as_ref().expect("resolved KV layer");
        let slot = if lkv.is_swa { pos % lkv.capacity } else { pos };
        let stride = lkv.stride_elems();
        let all = lkv.v_buf.read_vec::<f16>((slot + 1) * stride);
        all[slot * stride..(slot + 1) * stride]
            .iter()
            .map(|h| h.to_f32())
            .collect()
    }
}

struct BatchedLayerKv {
    k_buf: Arc<MetalBuffer>,
    v_buf: Arc<MetalBuffer>,
    k_view: BufferView,
    v_view: BufferView,
    slot_k_views: Vec<BufferView>,
    slot_v_views: Vec<BufferView>,
    slot_capacity: usize,
    n_kv_heads: usize,
    head_dim: usize,
    is_swa: bool,
}

impl BatchedLayerKv {
    fn alloc(
        device: &MetalDevice,
        layer_idx: usize,
        max_batch: usize,
        slot_capacity: usize,
        n_kv_heads: usize,
        head_dim: usize,
        is_swa: bool,
    ) -> Result<Self> {
        let stride_bytes = n_kv_heads * head_dim * std::mem::size_of::<f16>();
        let slot_bytes = slot_capacity * stride_bytes;
        let total_bytes = max_batch * slot_bytes;
        let k_buf = device.alloc_shared_zeroed(total_bytes, Some(&format!("bkv_k_L{layer_idx}")))?;
        let v_buf = device.alloc_shared_zeroed(total_bytes, Some(&format!("bkv_v_L{layer_idx}")))?;
        let k_view = k_buf.full_view();
        let v_view = v_buf.full_view();
        let mut slot_k_views = Vec::with_capacity(max_batch);
        let mut slot_v_views = Vec::with_capacity(max_batch);
        for b in 0..max_batch {
            slot_k_views.push(k_buf.view(b * slot_bytes, slot_bytes));
            slot_v_views.push(v_buf.view(b * slot_bytes, slot_bytes));
        }
        Ok(Self {
            k_buf,
            v_buf,
            k_view,
            v_view,
            slot_k_views,
            slot_v_views,
            slot_capacity,
            n_kv_heads,
            head_dim,
            is_swa,
        })
    }

    #[inline]
    fn byte_size(&self) -> usize {
        self.k_buf.len() + self.v_buf.len()
    }
}

/// Multi-sequence FP16 KV cache backing `BatchGemma4Engine` (`B = 1..=16`).
/// Each active slot occupies a contiguous `[slot_capacity, n_kv_heads, head_dim]` region inside a
/// single per-layer Metal buffer so `qk_v_norm_rope_kv_write_batched` and `attn_decode_batched`
/// process all active sequences in one dispatch while single-slot prefill writes directly via
/// per-slot `BufferView` slices with zero copies.
pub struct BatchedKvCache {
    device: MetalDevice,
    config: GemmaConfig,
    layers: Vec<Option<BatchedLayerKv>>,
    kv_sources: Vec<usize>,
    residency: ResidencySet,
    max_batch: usize,
    swa_slot_capacity: usize,
    full_slot_capacity: usize,
    slot_lens: Vec<usize>,
}

impl Drop for BatchedKvCache {
    fn drop(&mut self) {
        self.residency.end_residency();
        self.device.detach_residency_set(&self.residency);
    }
}

impl BatchedKvCache {
    pub fn new(
        device: MetalDevice,
        config: &GemmaConfig,
        max_batch: usize,
        initial_full_capacity: usize,
        swa_slack: usize,
    ) -> Result<Self> {
        if max_batch == 0 {
            return Err(EngineError::InvalidConfig(
                "BatchedKvCache max_batch must be >= 1".to_string(),
            ));
        }
        let full_cap = initial_full_capacity.max(256).next_multiple_of(16);
        let swa_cap = if config.sliding_window > 0 {
            (config.sliding_window + swa_slack).next_multiple_of(16)
        } else {
            full_cap
        };

        let mut kv_sources = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let mut src = i;
            while let Some(parent) = config.layers[src].kv_source_layer {
                src = parent;
            }
            kv_sources.push(src);
        }

        let mut layers = Vec::with_capacity(config.n_layers);
        let mut unique_bufs = 0usize;
        for (i, lcfg) in config.layers.iter().enumerate() {
            if lcfg.kv_source_layer.is_some() {
                layers.push(None);
            } else {
                let cap = if lcfg.is_swa { swa_cap } else { full_cap };
                let lkv = BatchedLayerKv::alloc(
                    &device,
                    i,
                    max_batch,
                    cap,
                    lcfg.n_kv_heads,
                    lcfg.head_dim,
                    lcfg.is_swa,
                )?;
                unique_bufs += 2;
                layers.push(Some(lkv));
            }
        }

        let residency = device.new_residency_set_or_null(unique_bufs.max(2), Some("loopy_batch_kv"));
        for lkv in layers.iter().flatten() {
            residency.add_buffers([&*lkv.k_buf, &*lkv.v_buf]);
        }
        residency.commit_and_pin();
        device.attach_residency_set(&residency);

        Ok(Self {
            device,
            config: config.clone(),
            layers,
            kv_sources,
            residency,
            max_batch,
            swa_slot_capacity: swa_cap,
            full_slot_capacity: full_cap,
            slot_lens: vec![0; max_batch],
        })
    }

    #[inline]
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    #[inline]
    pub fn swa_slot_capacity(&self) -> usize {
        self.swa_slot_capacity
    }

    #[inline]
    pub fn full_slot_capacity(&self) -> usize {
        self.full_slot_capacity
    }

    #[inline]
    pub fn slot_len(&self, slot: usize) -> usize {
        self.slot_lens[slot]
    }

    #[inline]
    pub fn set_slot_len(&mut self, slot: usize, len: usize) {
        self.slot_lens[slot] = len;
    }

    #[inline]
    pub fn reset_slot(&mut self, slot: usize) {
        self.slot_lens[slot] = 0;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.slot_lens.fill(0);
    }

    #[inline]
    pub fn resolve_layer(&self, layer: usize) -> usize {
        self.kv_sources[layer]
    }

    #[inline]
    pub fn layer_slot_capacity(&self, layer: usize) -> usize {
        let src = self.kv_sources[layer];
        self.layers[src].as_ref().expect("resolved KV layer").slot_capacity
    }

    #[inline]
    pub fn k_view(&self, layer: usize) -> &BufferView {
        let src = self.kv_sources[layer];
        &self.layers[src].as_ref().expect("resolved KV layer").k_view
    }

    #[inline]
    pub fn v_view(&self, layer: usize) -> &BufferView {
        let src = self.kv_sources[layer];
        &self.layers[src].as_ref().expect("resolved KV layer").v_view
    }

    #[inline]
    pub fn slot_k_view(&self, layer: usize, slot: usize) -> &BufferView {
        let src = self.kv_sources[layer];
        &self.layers[src].as_ref().expect("resolved KV layer").slot_k_views[slot]
    }

    #[inline]
    pub fn slot_v_view(&self, layer: usize, slot: usize) -> &BufferView {
        let src = self.kv_sources[layer];
        &self.layers[src].as_ref().expect("resolved KV layer").slot_v_views[slot]
    }

    pub fn residency_set(&self) -> &ResidencySet {
        &self.residency
    }

    pub fn total_allocated_bytes(&self) -> usize {
        self.layers.iter().flatten().map(BatchedLayerKv::byte_size).sum()
    }

    pub fn ensure_slot_capacity(&mut self, needed_len: usize) -> Result<()> {
        let needs_full_grow = needed_len > self.full_slot_capacity;
        let needs_swa_grow = self.config.sliding_window == 0 && needed_len > self.swa_slot_capacity;
        if !needs_full_grow && !needs_swa_grow {
            return Ok(());
        }

        let old_full = self.full_slot_capacity;
        let new_cap = needed_len
            .next_power_of_two()
            .max(old_full * 2)
            .next_multiple_of(16);

        for (i, lkv_opt) in self.layers.iter_mut().enumerate() {
            let Some(lkv) = lkv_opt else { continue };
            if lkv.is_swa && self.config.sliding_window > 0 {
                continue;
            }
            let grown = BatchedLayerKv::alloc(
                &self.device,
                i,
                self.max_batch,
                new_cap,
                lkv.n_kv_heads,
                lkv.head_dim,
                lkv.is_swa,
            )?;
            let old_slot_elems = lkv.slot_capacity * lkv.n_kv_heads * lkv.head_dim;
            let new_slot_bytes = new_cap * lkv.n_kv_heads * lkv.head_dim * std::mem::size_of::<f16>();
            let old_k = lkv.k_buf.read_vec::<f16>(self.max_batch * old_slot_elems);
            let old_v = lkv.v_buf.read_vec::<f16>(self.max_batch * old_slot_elems);
            for b in 0..self.max_batch {
                let s = b * old_slot_elems;
                let e = (b + 1) * old_slot_elems;
                grown.k_buf.write_slice(b * new_slot_bytes, &old_k[s..e]);
                grown.v_buf.write_slice(b * new_slot_bytes, &old_v[s..e]);
            }
            *lkv = grown;
        }

        self.full_slot_capacity = new_cap;
        if self.config.sliding_window == 0 {
            self.swa_slot_capacity = new_cap;
        }

        let count = self.layers.iter().flatten().count() * 2;
        let new_residency = self
            .device
            .new_residency_set_or_null(count.max(2), Some("loopy_batch_kv"));
        for lkv in self.layers.iter().flatten() {
            new_residency.add_buffers([&*lkv.k_buf, &*lkv.v_buf]);
        }
        new_residency.commit_and_pin();
        self.device.attach_residency_set(&new_residency);
        self.residency.end_residency();
        self.device.detach_residency_set(&self.residency);
        self.residency = new_residency;
        Ok(())
    }
}
