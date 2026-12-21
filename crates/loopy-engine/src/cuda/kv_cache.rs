use std::sync::Arc;

use half::f16;
use loopy_core::GemmaConfig;
use loopy_cuda::{CudaBuffer, CudaBufferView, CudaDevice, CudaStream, MAX_BATCH_SEQS};

use crate::error::{EngineError, Result};

pub const DEFAULT_SWA_SLACK: usize = 512;

struct LayerKv {
    k_buf: Arc<CudaBuffer>,
    v_buf: Arc<CudaBuffer>,
    k_view: CudaBufferView,
    v_view: CudaBufferView,
    n_kv_heads: usize,
    head_dim: usize,
    value_dim: usize,
    is_swa: bool,
    sliding_window: usize,
    capacity: usize,
}

impl LayerKv {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        device: &CudaDevice,
        n_kv_heads: usize,
        head_dim: usize,
        value_dim: usize,
        is_swa: bool,
        sliding_window: usize,
        capacity: usize,
        batch_multiplier: usize,
    ) -> Result<Self> {
        let total_slots = capacity * batch_multiplier;
        let k_bytes = total_slots * n_kv_heads * head_dim * 2;
        let v_bytes = total_slots * n_kv_heads * value_dim * 2;
        let k_buf = device.alloc_zeroed(k_bytes.max(16), Some("kv_k"))?;
        let v_buf = device.alloc_zeroed(v_bytes.max(16), Some("kv_v"))?;
        let k_view = k_buf.full_view();
        let v_view = v_buf.full_view();
        Ok(Self {
            k_buf,
            v_buf,
            k_view,
            v_view,
            n_kv_heads,
            head_dim,
            value_dim,
            is_swa,
            sliding_window,
            capacity,
        })
    }

    fn grow_single(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        new_cap: usize,
        valid_len: usize,
    ) -> Result<()> {
        let next = Self::alloc(
            device,
            self.n_kv_heads,
            self.head_dim,
            self.value_dim,
            self.is_swa,
            self.sliding_window,
            new_cap,
            1,
        )?;
        let copy_len = valid_len.min(self.capacity);
        if copy_len > 0 {
            let k_copy_bytes = copy_len * self.n_kv_heads * self.head_dim * 2;
            let v_copy_bytes = copy_len * self.n_kv_heads * self.value_dim * 2;
            next.k_buf
                .copy_d2d_async(0, self.k_buf.dev_ptr(), k_copy_bytes, stream)?;
            next.v_buf
                .copy_d2d_async(0, self.v_buf.dev_ptr(), v_copy_bytes, stream)?;
            stream.synchronize()?;
        }
        *self = next;
        Ok(())
    }

    fn grow_batched(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        max_batch: usize,
        new_cap: usize,
        slot_lens: &[usize],
    ) -> Result<()> {
        let next = Self::alloc(
            device,
            self.n_kv_heads,
            self.head_dim,
            self.value_dim,
            self.is_swa,
            self.sliding_window,
            new_cap,
            max_batch,
        )?;
        let old_slot_k_bytes = self.capacity * self.n_kv_heads * self.head_dim * 2;
        let old_slot_v_bytes = self.capacity * self.n_kv_heads * self.value_dim * 2;
        let new_slot_k_bytes = new_cap * self.n_kv_heads * self.head_dim * 2;
        let new_slot_v_bytes = new_cap * self.n_kv_heads * self.value_dim * 2;

        for (slot, &valid_len) in slot_lens.iter().enumerate().take(max_batch) {
            let copy_len = valid_len.min(self.capacity);
            if copy_len > 0 {
                let k_bytes = copy_len * self.n_kv_heads * self.head_dim * 2;
                let v_bytes = copy_len * self.n_kv_heads * self.value_dim * 2;
                next.k_buf.copy_d2d_async(
                    slot * new_slot_k_bytes,
                    self.k_buf.dev_ptr() + (slot * old_slot_k_bytes) as u64,
                    k_bytes,
                    stream,
                )?;
                next.v_buf.copy_d2d_async(
                    slot * new_slot_v_bytes,
                    self.v_buf.dev_ptr() + (slot * old_slot_v_bytes) as u64,
                    v_bytes,
                    stream,
                )?;
            }
        }
        stream.synchronize()?;
        *self = next;
        Ok(())
    }
}

/// GPU FP16 KV Cache for CUDA supporting SWA ring buffers and shared KV layers.
pub struct KvCache {
    device: CudaDevice,
    layers: Vec<Option<LayerKv>>,
    kv_source_layer: Vec<Option<usize>>,
    sliding_window: usize,
    swa_capacity: usize,
    full_capacity: usize,
    seq_len: usize,
    generation: u64,
}

impl KvCache {
    pub fn new(
        device: CudaDevice,
        cfg: &GemmaConfig,
        initial_full_capacity: usize,
        swa_slack: usize,
    ) -> Result<Self> {
        let swa_window = cfg.sliding_window;
        let swa_cap = if swa_window > 0 {
            swa_window + swa_slack.max(16)
        } else {
            0
        };
        let full_cap = initial_full_capacity.max(256);

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut kv_source_layer = Vec::with_capacity(cfg.n_layers);
        for lcfg in &cfg.layers {
            kv_source_layer.push(lcfg.kv_source_layer);
            if lcfg.kv_source_layer.is_some() {
                layers.push(None);
                continue;
            }
            let cap = if lcfg.is_swa && swa_cap > 0 {
                swa_cap
            } else {
                full_cap
            };
            layers.push(Some(LayerKv::alloc(
                &device,
                lcfg.n_kv_heads,
                lcfg.head_dim,
                lcfg.value_dim,
                lcfg.is_swa,
                lcfg.sliding_window.unwrap_or(swa_window),
                cap,
                1,
            )?));
        }

        Ok(Self {
            device,
            layers,
            kv_source_layer,
            sliding_window: swa_window,
            swa_capacity: swa_cap,
            full_capacity: full_cap,
            seq_len: 0,
            generation: 1,
        })
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn ensure_capacity(&mut self, needed_seq_len: usize) -> Result<()> {
        if needed_seq_len <= self.full_capacity {
            return Ok(());
        }
        let mut new_cap = self.full_capacity.max(256);
        while new_cap < needed_seq_len {
            new_cap *= 2;
        }
        let stream = self.device.default_stream();
        for lkv in self.layers.iter_mut().flatten() {
            if !lkv.is_swa {
                lkv.grow_single(&self.device, stream, new_cap, self.seq_len)?;
            }
        }
        self.full_capacity = new_cap;
        self.generation += 1;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    pub fn sliding_window(&self) -> usize {
        self.sliding_window
    }

    pub fn swa_capacity(&self) -> usize {
        self.swa_capacity
    }

    pub fn full_capacity(&self) -> usize {
        self.full_capacity
    }

    pub fn resolve_layer(&self, layer: usize) -> usize {
        self.kv_source_layer[layer].unwrap_or(layer)
    }

    pub fn has_own_kv(&self, layer: usize) -> bool {
        self.layers[layer].is_some()
    }

    pub fn layer_capacity(&self, layer: usize) -> usize {
        let src = self.resolve_layer(layer);
        self.layers[src].as_ref().expect("kv source").capacity
    }

    pub fn k_view(&self, layer: usize) -> &CudaBufferView {
        let src = self.resolve_layer(layer);
        &self.layers[src].as_ref().expect("kv source").k_view
    }

    pub fn v_view(&self, layer: usize) -> &CudaBufferView {
        let src = self.resolve_layer(layer);
        &self.layers[src].as_ref().expect("kv source").v_view
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
    }

    pub fn truncate_to(&mut self, pos: usize) {
        if pos < self.seq_len {
            self.seq_len = pos;
        }
    }

    pub fn set_len(&mut self, new_len: usize) {
        self.seq_len = new_len;
    }

    pub fn swa_allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|o| o.as_ref())
            .filter(|l| l.is_swa)
            .map(|l| l.k_buf.len() + l.v_buf.len())
            .sum()
    }

    pub fn full_allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|o| o.as_ref())
            .filter(|l| !l.is_swa)
            .map(|l| l.k_buf.len() + l.v_buf.len())
            .sum()
    }

    pub fn total_allocated_bytes(&self) -> usize {
        self.swa_allocated_bytes() + self.full_allocated_bytes()
    }

    pub fn read_k_f32(&self, layer: usize, pos: usize) -> Vec<f32> {
        let src = self.resolve_layer(layer);
        let lkv = self.layers[src].as_ref().expect("kv source");
        let slot = if lkv.is_swa && lkv.capacity > 0 {
            pos % lkv.capacity
        } else {
            pos
        };
        let n = lkv.n_kv_heads * lkv.head_dim;
        let byte_off = slot * n * 2;
        let mut raw = vec![0u8; n * 2];
        let mut tmp = vec![0u8; byte_off + n * 2];
        self.device.synchronize().ok();
        lkv.k_buf
            .download_sync(self.device.default_stream(), &mut tmp)
            .unwrap();
        raw.copy_from_slice(&tmp[byte_off..byte_off + n * 2]);
        raw.chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect()
    }

    pub fn read_v_f32(&self, layer: usize, pos: usize) -> Vec<f32> {
        let src = self.resolve_layer(layer);
        let lkv = self.layers[src].as_ref().expect("kv source");
        let slot = if lkv.is_swa && lkv.capacity > 0 {
            pos % lkv.capacity
        } else {
            pos
        };
        let n = lkv.n_kv_heads * lkv.value_dim;
        let byte_off = slot * n * 2;
        let mut tmp = vec![0u8; byte_off + n * 2];
        self.device.synchronize().ok();
        lkv.v_buf
            .download_sync(self.device.default_stream(), &mut tmp)
            .unwrap();
        tmp[byte_off..byte_off + n * 2]
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect()
    }
}

/// Multi-sequence batched FP16 KV Cache (`1..=MAX_BATCH_SEQS`).
pub struct BatchedKvCache {
    device: CudaDevice,
    layers: Vec<Option<LayerKv>>,
    kv_source_layer: Vec<Option<usize>>,
    max_batch: usize,
    _sliding_window: usize,
    swa_slot_capacity: usize,
    full_slot_capacity: usize,
    slot_lens: Vec<usize>,
    generation: u64,
}

impl BatchedKvCache {
    pub fn new(
        device: CudaDevice,
        cfg: &GemmaConfig,
        max_batch: usize,
        initial_full_slot_capacity: usize,
        swa_slack: usize,
    ) -> Result<Self> {
        if max_batch == 0 || max_batch > MAX_BATCH_SEQS {
            return Err(EngineError::InvalidArgument(format!(
                "max_batch must be 1..={MAX_BATCH_SEQS}, got {max_batch}"
            )));
        }
        let swa_window = cfg.sliding_window;
        let swa_cap = if swa_window > 0 {
            swa_window + swa_slack.max(16)
        } else {
            0
        };
        let full_cap = initial_full_slot_capacity.max(256);

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut kv_source_layer = Vec::with_capacity(cfg.n_layers);
        for lcfg in &cfg.layers {
            kv_source_layer.push(lcfg.kv_source_layer);
            if lcfg.kv_source_layer.is_some() {
                layers.push(None);
                continue;
            }
            let cap = if lcfg.is_swa && swa_cap > 0 {
                swa_cap
            } else {
                full_cap
            };
            layers.push(Some(LayerKv::alloc(
                &device,
                lcfg.n_kv_heads,
                lcfg.head_dim,
                lcfg.value_dim,
                lcfg.is_swa,
                lcfg.sliding_window.unwrap_or(swa_window),
                cap,
                max_batch,
            )?));
        }

        Ok(Self {
            device,
            layers,
            kv_source_layer,
            max_batch,
            _sliding_window: swa_window,
            swa_slot_capacity: swa_cap,
            full_slot_capacity: full_cap,
            slot_lens: vec![0; max_batch],
            generation: 1,
        })
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn swa_slot_capacity(&self) -> usize {
        self.swa_slot_capacity
    }

    pub fn full_slot_capacity(&self) -> usize {
        self.full_slot_capacity
    }

    pub fn slot_len(&self, slot: usize) -> usize {
        self.slot_lens[slot]
    }

    pub fn set_slot_len(&mut self, slot: usize, len: usize) {
        self.slot_lens[slot] = len;
    }

    pub fn reset_slot(&mut self, slot: usize) {
        self.slot_lens[slot] = 0;
    }

    pub fn clear(&mut self) {
        self.slot_lens.fill(0);
    }

    pub fn resolve_layer(&self, layer: usize) -> usize {
        self.kv_source_layer[layer].unwrap_or(layer)
    }

    pub fn layer_slot_capacity(&self, layer: usize) -> usize {
        let src = self.resolve_layer(layer);
        self.layers[src].as_ref().expect("kv source").capacity
    }

    pub fn k_view(&self, layer: usize) -> &CudaBufferView {
        let src = self.resolve_layer(layer);
        &self.layers[src].as_ref().expect("kv source").k_view
    }

    pub fn v_view(&self, layer: usize) -> &CudaBufferView {
        let src = self.resolve_layer(layer);
        &self.layers[src].as_ref().expect("kv source").v_view
    }

    pub fn slot_k_elem_offset(&self, layer: usize, slot: usize) -> u64 {
        let src = self.resolve_layer(layer);
        let lkv = self.layers[src].as_ref().expect("kv source");
        (slot * lkv.capacity * lkv.n_kv_heads * lkv.head_dim) as u64
    }

    pub fn slot_v_elem_offset(&self, layer: usize, slot: usize) -> u64 {
        let src = self.resolve_layer(layer);
        let lkv = self.layers[src].as_ref().expect("kv source");
        (slot * lkv.capacity * lkv.n_kv_heads * lkv.value_dim) as u64
    }

    pub fn total_allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|o| o.as_ref())
            .map(|l| l.k_buf.len() + l.v_buf.len())
            .sum()
    }

    pub fn ensure_slot_capacity(&mut self, needed_len: usize) -> Result<()> {
        if needed_len <= self.full_slot_capacity {
            return Ok(());
        }
        let mut new_cap = self.full_slot_capacity.max(256);
        while new_cap < needed_len {
            new_cap *= 2;
        }
        let stream = self.device.default_stream();
        for lkv in self.layers.iter_mut().flatten() {
            if !lkv.is_swa {
                lkv.grow_batched(
                    &self.device,
                    stream,
                    self.max_batch,
                    new_cap,
                    &self.slot_lens,
                )?;
            }
        }
        self.full_slot_capacity = new_cap;
        self.generation += 1;
        Ok(())
    }
}
