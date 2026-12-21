use crate::config::GemmaConfig;
use crate::error::{CoreError, Result};

const SWA_ROLLBACK_SLACK: usize = 128;

#[derive(Clone, Debug)]
struct LayerKv {
    is_swa: bool,
    sliding_window: usize,
    ring_cap: usize,
    stride: usize, // n_kv_heads * dim
    n_kv_heads: usize,
    k_dim: usize,
    v_dim: usize,
    len: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl LayerKv {
    fn new(
        is_swa: bool,
        sliding_window: usize,
        n_kv_heads: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Self {
        let k_stride = n_kv_heads * k_dim;
        let v_stride = n_kv_heads * v_dim;
        let ring_cap = if is_swa && sliding_window > 0 {
            sliding_window + SWA_ROLLBACK_SLACK
        } else {
            0
        };
        let (k, v) = if ring_cap > 0 {
            (vec![0.0; ring_cap * k_stride], vec![0.0; ring_cap * v_stride])
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            is_swa,
            sliding_window,
            ring_cap,
            stride: k_stride,
            n_kv_heads,
            k_dim,
            v_dim,
            len: 0,
            k,
            v,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        if self.ring_cap == 0 {
            self.k.clear();
            self.v.clear();
        }
    }

    fn truncate_to(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
            if self.ring_cap == 0 {
                self.k.truncate(new_len * self.n_kv_heads * self.k_dim);
                self.v.truncate(new_len * self.n_kv_heads * self.v_dim);
            }
        }
    }

    fn push(&mut self, pos: usize, k_vec: &[f32], v_vec: &[f32]) -> Result<()> {
        let k_stride = self.n_kv_heads * self.k_dim;
        let v_stride = self.n_kv_heads * self.v_dim;
        if k_vec.len() != k_stride || v_vec.len() != v_stride {
            return Err(CoreError::InvalidArgument(format!(
                "KV push stride mismatch: expected ({k_stride}, {v_stride}), got ({}, {})",
                k_vec.len(),
                v_vec.len()
            )));
        }
        if pos != self.len {
            return Err(CoreError::PositionOutOfRange { pos, len: self.len });
        }
        if self.ring_cap > 0 {
            let slot = pos % self.ring_cap;
            self.k[slot * k_stride..(slot + 1) * k_stride].copy_from_slice(k_vec);
            self.v[slot * v_stride..(slot + 1) * v_stride].copy_from_slice(v_vec);
        } else {
            self.k.extend_from_slice(k_vec);
            self.v.extend_from_slice(v_vec);
        }
        self.len += 1;
        Ok(())
    }

    fn get_k_head(&self, pos: usize, kv_head: usize) -> &[f32] {
        let slot = if self.ring_cap > 0 {
            pos % self.ring_cap
        } else {
            pos
        };
        let off = slot * self.stride + kv_head * self.k_dim;
        &self.k[off..off + self.k_dim]
    }

    fn get_v_head(&self, pos: usize, kv_head: usize) -> &[f32] {
        let slot = if self.ring_cap > 0 {
            pos % self.ring_cap
        } else {
            pos
        };
        let v_stride = self.n_kv_heads * self.v_dim;
        let off = slot * v_stride + kv_head * self.v_dim;
        &self.v[off..off + self.v_dim]
    }

    fn window_range(&self, query_pos: usize) -> std::ops::RangeInclusive<usize> {
        let end = query_pos.min(self.len.saturating_sub(1));
        let start = if self.is_swa && self.sliding_window > 0 {
            (query_pos + 1).saturating_sub(self.sliding_window)
        } else {
            0
        };
        start..=end
    }
}

/// CPU FP32 KV cache supporting SWA ring buffers, full attention, shared-KV resolution, and rollback.
#[derive(Clone, Debug)]
pub struct CpuKvCache {
    layers: Vec<Option<LayerKv>>,
    kv_sources: Vec<usize>,
    seq_len: usize,
}

impl CpuKvCache {
    pub fn new(config: &GemmaConfig) -> Self {
        let mut layers = Vec::with_capacity(config.n_layers);
        let mut kv_sources = Vec::with_capacity(config.n_layers);

        for l in &config.layers {
            if let Some(src) = l.kv_source_layer {
                layers.push(None);
                kv_sources.push(src);
            } else {
                layers.push(Some(LayerKv::new(
                    l.is_swa,
                    config.sliding_window,
                    l.n_kv_heads,
                    l.head_dim,
                    l.value_dim,
                )));
                kv_sources.push(l.layer_idx);
            }
        }

        Self {
            layers,
            kv_sources,
            seq_len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        for layer in self.layers.iter_mut().flatten() {
            layer.clear();
        }
    }

    pub fn truncate_to(&mut self, new_len: usize) {
        if new_len >= self.seq_len {
            return;
        }
        self.seq_len = new_len;
        for layer in self.layers.iter_mut().flatten() {
            layer.truncate_to(new_len);
        }
    }

    pub fn has_own_kv(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    pub fn push_kv(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<()> {
        let src = self.kv_sources[layer];
        if src != layer {
            return Ok(());
        }
        let lkv = self.layers[layer]
            .as_mut()
            .ok_or_else(|| CoreError::InvalidArgument(format!("missing KV buffer for layer {layer}")))?;
        lkv.push(pos, k, v)?;
        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
        Ok(())
    }

    pub fn window_range(&self, layer: usize, query_pos: usize) -> std::ops::RangeInclusive<usize> {
        let src = self.kv_sources[layer];
        let lkv = self.layers[src].as_ref().expect("resolved KV layer exists");
        lkv.window_range(query_pos)
    }

    pub fn k_head(&self, layer: usize, pos: usize, kv_head: usize) -> &[f32] {
        let src = self.kv_sources[layer];
        let lkv = self.layers[src].as_ref().expect("resolved KV layer exists");
        lkv.get_k_head(pos, kv_head)
    }

    pub fn v_head(&self, layer: usize, pos: usize, kv_head: usize) -> &[f32] {
        let src = self.kv_sources[layer];
        let lkv = self.layers[src].as_ref().expect("resolved KV layer exists");
        lkv.get_v_head(pos, kv_head)
    }
}
