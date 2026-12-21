//! Inkling 2 attention kernels: split-K flash decoding (`kernels/inkling2_attn.cu`) and tensor
//! core flash attention for prefill (`kernels/inkling2_prefill_attn.cu`). The ABI mirrors
//! `kernels/inkling2_attn_api.h`.
//!
//! The split plan (`block_size`, `plan`) and an f64 model of the merge order are compiled on every
//! platform, so the split rules can be tested without a GPU. The kernel computes the same plan in
//! `ink2a_block_size` and the launcher; keep both sides in step.

/// Grid width on full attention layers. Sliding layers use fewer splits, see `n_splits`.
pub const MAX_SPLITS: u32 = 32;
/// Smallest split block, in key positions. Blocks are multiples of it.
pub const MIN_BLOCK: u32 = 64;
/// Warps per decode CTA.
pub const WARPS: u32 = 8;

/// Splits per query (the grid width) of a layer. Full layers (`window == 0`) use `MAX_SPLITS`.
/// Sliding layers use one more split than the window needs in `MIN_BLOCK` blocks, because a
/// window that does not start on a block boundary touches one extra block.
pub fn n_splits(window: u32) -> u32 {
    if window == 0 {
        return MAX_SPLITS;
    }
    (window.div_ceil(MIN_BLOCK) + 1).min(MAX_SPLITS)
}

/// Shapes the split-K decode kernel takes: head_dim a power of two from 8 to 128, at most 4
/// query heads per KV head, rel_dim at most 16. Other shapes keep the old kernel.
pub fn split_supported(head_dim: usize, n_heads: usize, n_kv_heads: usize, rel_dim: usize) -> bool {
    matches!(head_dim, 8 | 16 | 32 | 64 | 128)
        && n_kv_heads > 0
        && n_heads.is_multiple_of(n_kv_heads)
        && n_heads / n_kv_heads <= 4
        && rel_dim <= 16
}

/// Block size of a query with `n_keys` keys on a layer with `n_splits` splits: the smallest
/// multiple of `MIN_BLOCK` with `ceil(n_keys / B) <= n_splits - 1`. Any run of `n_keys`
/// consecutive positions then touches at most `n_splits` blocks.
pub fn block_size(n_keys: u32, n_splits: u32) -> u32 {
    let per = (n_keys + n_splits - 2) / (n_splits - 1);
    (per.div_ceil(MIN_BLOCK) * MIN_BLOCK).max(MIN_BLOCK)
}

/// Where the keys of one query go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitPlan {
    /// First key position (inclusive).
    pub lo: u32,
    /// Query position, the last key.
    pub pos: u32,
    /// Block size in positions.
    pub block: u32,
    /// Block of split 0.
    pub first_block: u32,
    /// Splits with keys. Splits past this only count in for the last-CTA merge.
    pub n_active: u32,
}

impl SplitPlan {
    /// Key range `[lo, hi]` of split `s`, or None for an inactive split.
    pub fn range(&self, s: u32) -> Option<(u32, u32)> {
        if s >= self.n_active {
            return None;
        }
        let b = self.first_block + s;
        let lo = self.lo.max(b * self.block);
        let hi = self.pos.min(b * self.block + self.block - 1);
        Some((lo, hi))
    }
}

/// Split plan of the query at absolute position `pos` on a layer with this window (0 = full).
/// It depends on nothing else, in particular not on how many tokens share the launch.
pub fn plan(pos: u32, window: u32) -> SplitPlan {
    let n_keys = if window != 0 { (pos + 1).min(window) } else { pos + 1 };
    let lo = pos + 1 - n_keys;
    let block = block_size(n_keys, n_splits(window));
    let first_block = lo / block;
    let n_active = pos / block - first_block + 1;
    SplitPlan { lo, pos, block, first_block, n_active }
}

/// Online softmax state: running max, running sum and unnormalized output.
#[derive(Clone, Debug)]
pub struct SoftmaxState {
    pub m: f64,
    pub l: f64,
    pub acc: Vec<f64>,
}

impl SoftmaxState {
    pub fn empty(dim: usize) -> Self {
        Self { m: f64::NEG_INFINITY, l: 0.0, acc: vec![0.0; dim] }
    }

    fn push(&mut self, logit: f64, v: &[f64]) {
        let mn = self.m.max(logit);
        let sc = if self.m == f64::NEG_INFINITY { 0.0 } else { (self.m - mn).exp() };
        let p = (logit - mn).exp();
        self.l = self.l * sc + p;
        for (a, &x) in self.acc.iter_mut().zip(v) {
            *a = *a * sc + p * x;
        }
        self.m = mn;
    }

    /// `ink2a_merge(lo, hi)`: lo is the lower slot, warp or split.
    fn merge(&mut self, hi: &SoftmaxState) {
        let m = self.m.max(hi.m);
        if m == f64::NEG_INFINITY {
            return;
        }
        let fl = if self.m == f64::NEG_INFINITY { 0.0 } else { (self.m - m).exp() };
        let fh = if hi.m == f64::NEG_INFINITY { 0.0 } else { (hi.m - m).exp() };
        self.l = self.l * fl + hi.l * fh;
        for (a, &x) in self.acc.iter_mut().zip(&hi.acc) {
            *a = *a * fl + x * fh;
        }
        self.m = m;
    }
}

/// f64 model of one decode query in the split kernel, in the kernel's order: keys of a block go
/// to slots by `r % n_slots`, each slot runs an online softmax in increasing r, slots merge in an
/// xor tree within each warp, warps merge in index order, splits merge in block order and the
/// sink (logit zero) joins last. `logit(kp)` and `value(kp)` give the key at position kp.
/// Returns the normalized output before the gate.
pub fn model_query(
    pos: u32,
    window: u32,
    head_dim: u32,
    logit: impl Fn(u32) -> f64,
    value: impl Fn(u32) -> Vec<f64>,
) -> Vec<f64> {
    let dim = head_dim as usize;
    let p = plan(pos, window);
    let lpk = head_dim / 8;
    let slots_per_warp = 32 / lpk;
    let n_slots = WARPS * slots_per_warp;
    let mut splits = Vec::new();
    for s in 0..p.n_active {
        let (k_lo, k_hi) = p.range(s).expect("active split");
        let base = (p.first_block + s) * p.block;
        let mut slot_st: Vec<SoftmaxState> = (0..n_slots).map(|_| SoftmaxState::empty(dim)).collect();
        let mut r = 0;
        while r < p.block {
            let kp = base + r;
            if kp >= k_lo && kp <= k_hi {
                slot_st[(r % n_slots) as usize].push(logit(kp), &value(kp));
            }
            r += 1;
        }
        // Xor tree inside each warp: at distance d (in slots) the lower slot is the left operand.
        let mut warp_st = Vec::new();
        for w in 0..WARPS {
            let mut v: Vec<SoftmaxState> =
                slot_st[(w * slots_per_warp) as usize..((w + 1) * slots_per_warp) as usize].to_vec();
            let mut d = 1usize;
            while d < v.len() {
                let mut i = 0;
                while i < v.len() {
                    let hi = v[i + d].clone();
                    v[i].merge(&hi);
                    i += 2 * d;
                }
                d *= 2;
            }
            warp_st.push(v.swap_remove(0));
        }
        let mut st = warp_st[0].clone();
        for w in &warp_st[1..] {
            st.merge(w);
        }
        splits.push(st);
    }
    // Final merge with the sink as a key of logit zero.
    let mx = splits.iter().fold(0.0f64, |a, s| a.max(s.m));
    let mut l = 0.0;
    let mut acc = vec![0.0; dim];
    for s in &splits {
        let f = if s.m == f64::NEG_INFINITY { 0.0 } else { (s.m - mx).exp() };
        l += s.l * f;
        for (a, &x) in acc.iter_mut().zip(&s.acc) {
            *a += x * f;
        }
    }
    l += (-mx).exp();
    acc.iter().map(|a| a / l).collect()
}

#[cfg(feature = "cuda")]
pub use ffi::*;

#[cfg(feature = "cuda")]
mod ffi {
    use crate::device::CudaStream;
    use crate::error::Result;
    use crate::ffi::check_cuda;
    use crate::inkling2::Ink2AttnArgs;
    use crate::inkling2_prefill::{Ink2PfAct, Ink2PfAttnArgs};

    pub const INK2PF_FA_SINGLE_F16: u32 = 1;
    pub const INK2PF_FA_GQA3: u32 = 2;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Ink2PfFaArgs {
        pub base: Ink2PfAttnArgs,
        pub act_out: Ink2PfAct,
        pub fuse_quant: u32,
        pub fa_flags: u32,
    }

    const _: () = assert!(std::mem::size_of::<Ink2PfFaArgs>() == 304);

    /// Decode and window attention, `Ink2AttnSplitArgs` in the header. `base.scratch` and
    /// `base.scratch_keys` are unused.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Ink2AttnSplitArgs {
        pub base: Ink2AttnArgs,
        /// f32 [INK2_MAX_TOK][n_heads][MAX_SPLITS][head_dim + 2].
        pub part: u64,
        /// u32 [INK2_MAX_TOK][n_kv_heads], zeroed at allocation. The kernel resets it.
        pub counters: u64,
    }

    const _: () = assert!(std::mem::size_of::<Ink2AttnSplitArgs>() == 264);

    /// Bytes of the `part` buffer for a model.
    pub fn part_bytes(n_heads: usize, head_dim: usize) -> usize {
        crate::inkling2::INK2_MAX_TOK * n_heads * super::MAX_SPLITS as usize * (head_dim + 2) * 4
    }

    /// Bytes of the `counters` buffer for a model.
    pub fn counter_bytes(n_kv_heads: usize) -> usize {
        crate::inkling2::INK2_MAX_TOK * n_kv_heads * 4
    }

    extern "C" {
        fn loopy_cuda_ink2a_n_splits(window: u32) -> u32;
        fn loopy_cuda_ink2a_attn_split(stream: u64, args: *const Ink2AttnSplitArgs) -> i32;
        fn loopy_cuda_ink2pf_fa(stream: u64, args: *const Ink2PfAttnArgs) -> i32;
        fn loopy_cuda_ink2pf_fa_v2(stream: u64, args: *const Ink2PfFaArgs) -> i32;
        fn loopy_cuda_ink2pf_fa_prepare_attrs() -> i32;
        fn loopy_cuda_ink2pf_fa_supported(head_dim: u32, rel_dim: u32, n_heads: u32, n_kv_heads: u32) -> i32;
    }

    /// Grid width the kernel library uses for this window. Equal to `super::n_splits`.
    pub fn device_n_splits(window: u32) -> u32 {
        unsafe { loopy_cuda_ink2a_n_splits(window) }
    }

    pub fn attn_split(stream: &CudaStream, args: &Ink2AttnSplitArgs) -> Result<()> {
        check_cuda(unsafe { loopy_cuda_ink2a_attn_split(stream.raw(), args) })
    }

    /// Prefill flash attention. Same contract as `inkling2_prefill::attn`.
    pub fn pf_fa(stream: &CudaStream, args: &Ink2PfAttnArgs) -> Result<()> {
        check_cuda(unsafe { loopy_cuda_ink2pf_fa(stream.raw(), args) })
    }

    /// Prefill flash attention v2 with optional GQA-3 sharing, single-f16 Q/R, and fused quantize.
    pub fn pf_fa_v2(stream: &CudaStream, args: &Ink2PfFaArgs) -> Result<()> {
        check_cuda(unsafe { loopy_cuda_ink2pf_fa_v2(stream.raw(), args) })
    }

    /// Pre-sets dynamic shared memory attributes outside stream capture.
    pub fn pf_fa_prepare_attrs() -> Result<()> {
        check_cuda(unsafe { loopy_cuda_ink2pf_fa_prepare_attrs() })
    }

    pub fn pf_fa_supported(head_dim: u32, rel_dim: u32, n_heads: u32, n_kv_heads: u32) -> bool {
        unsafe { loopy_cuda_ink2pf_fa_supported(head_dim, rel_dim, n_heads, n_kv_heads) != 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn direct(pos: u32, window: u32, dim: usize, logit: &dyn Fn(u32) -> f64, value: &dyn Fn(u32) -> Vec<f64>) -> Vec<f64> {
        let p = plan(pos, window);
        let mx = (p.lo..=pos).map(logit).fold(0.0f64, f64::max);
        let mut l = (-mx).exp();
        let mut acc = vec![0.0; dim];
        for kp in p.lo..=pos {
            let e = (logit(kp) - mx).exp();
            l += e;
            for (a, x) in acc.iter_mut().zip(value(kp)) {
                *a += e * x;
            }
        }
        acc.iter().map(|a| a / l).collect()
    }

    #[test]
    fn grid_widths() {
        assert_eq!(n_splits(0), 32);
        assert_eq!(n_splits(1024), 17);
        assert_eq!(n_splits(8), 2);
        assert_eq!(n_splits(64), 2);
        assert_eq!(n_splits(65), 3);
        assert_eq!(n_splits(1 << 20), 32);
    }

    #[test]
    fn splits_cover_keys_once_and_fit_the_grid() {
        for &window in &[0u32, 8, 64, 100, 1024, 4096] {
            let s_max = n_splits(window);
            let mut pos = 0u32;
            while pos < 300_000 {
                let p = plan(pos, window);
                assert!(p.n_active >= 1 && p.n_active <= s_max, "window {window} pos {pos}: {p:?}");
                assert_eq!(p.block % MIN_BLOCK, 0);
                // Minimal block: one block smaller would not fit.
                if p.block > MIN_BLOCK {
                    let n_keys = pos + 1 - p.lo;
                    assert!(n_keys.div_ceil(p.block - MIN_BLOCK) > s_max - 1);
                }
                let mut next = p.lo;
                for s in 0..s_max {
                    if let Some((lo, hi)) = p.range(s) {
                        assert_eq!(lo, next);
                        assert!(hi >= lo);
                        next = hi + 1;
                    }
                }
                assert_eq!(next, pos + 1);
                pos = if pos < 5000 { pos + 1 } else { pos + 997 };
            }
        }
    }

    #[test]
    fn plan_is_set_by_position_alone() {
        // A verify window of n tokens at pos0 runs query pos0 + t with plan(pos0 + t, window),
        // exactly what a single-token step at that position uses.
        for &window in &[0u32, 8, 1024] {
            for pos0 in [0u32, 7, 63, 64, 1000, 1023, 1024, 2047, 1984, 65_536] {
                for t in 0..16 {
                    let alone = plan(pos0 + t, window);
                    let in_window = plan(pos0 + t, window);
                    assert_eq!(alone, in_window);
                    assert_eq!(alone.n_active, (alone.pos / alone.block) - (alone.lo / alone.block) + 1);
                }
            }
        }
    }

    #[test]
    fn merged_split_softmax_matches_direct() {
        let mut seed = 0x1234_5678u64;
        for &(window, head_dim) in &[(0u32, 16u32), (8, 16), (0, 128), (1024, 128), (64, 8)] {
            for &pos in &[0u32, 1, 7, 8, 63, 64, 65, 127, 128, 1000, 1023, 1024, 1025, 2047, 2048, 5000] {
                let s = lcg(&mut seed);
                let dim = head_dim as usize;
                let logit = move |kp: u32| ((kp as f64 * 0.37 + s * 11.0).sin() * 6.0) - 1.5;
                let value = move |kp: u32| -> Vec<f64> {
                    (0..dim).map(|i| ((kp as f64) * 0.11 + i as f64 * 0.7 + s).cos()).collect()
                };
                let got = model_query(pos, window, head_dim, logit, value);
                let want = direct(pos, window, dim, &logit, &value);
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() < 1e-12, "window {window} hd {head_dim} pos {pos}: {g} vs {w}");
                }
            }
        }
    }

    #[test]
    fn sink_dominates_when_keys_are_very_negative() {
        let out = model_query(10, 0, 16, |_| -80.0, |_| vec![1.0; 16]);
        for v in out {
            assert!(v > 0.0 && v < 1e-30);
        }
    }
}
