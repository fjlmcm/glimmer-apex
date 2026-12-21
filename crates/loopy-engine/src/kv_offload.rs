//! Host-side store for attention K/V rows kept out of GPU memory.
//!
//! Qwen4's sparse attention reads only the indexer's selected key blocks per token, so the K/V
//! rows of its trunk layers do not all have to sit in wired GPU memory. With offload on, the
//! rows live in this store (a file-backed or anonymous mapping, which the OS can page out), and
//! every trunk attention layer shares one GPU scratch cache. Before a layer's attention the
//! engine waits for the GPU, saves the rows the layer just wrote and copies in the rows its
//! tokens will read. The kernels and their arithmetic are unchanged.

use std::sync::Mutex;
use std::path::{Path, PathBuf};

use crate::error::{EngineError, Result};

/// Where the store lives.
#[derive(Clone, Debug)]
pub enum KvOffloadTarget {
    /// Anonymous memory (swap-backed).
    Memory,
    /// An unlinked temporary file in this directory.
    Dir(PathBuf),
}

impl KvOffloadTarget {
    /// `LOOPY_QWEN4_KV_OFFLOAD`: unset, empty or `0` is off, `1` or `mem` is anonymous memory,
    /// anything else is a directory for the backing file.
    pub fn from_env(name: &str) -> Option<Self> {
        Self::parse(&std::env::var(name).ok()?)
    }

    /// Same values as [`Self::from_env`].
    pub fn parse(v: &str) -> Option<Self> {
        match v.trim() {
            "" | "0" | "off" => None,
            "1" | "mem" | "memory" => Some(Self::Memory),
            dir => Some(Self::Dir(PathBuf::from(dir))),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KvOffloadStats {
    /// Times the engine waited for the GPU to page rows.
    pub syncs: u64,
    /// Rows copied from the store into the GPU scratch cache.
    pub rows_in: u64,
    /// Rows copied from the GPU scratch cache into the store.
    pub rows_out: u64,
    /// Time spent waiting for the GPU at those syncs.
    pub wait_ns: u64,
    /// Time spent copying rows.
    pub copy_ns: u64,
    /// The same three counters for decode-sized calls only (16 tokens or fewer).
    pub decode_syncs: u64,
    pub decode_wait_ns: u64,
    pub decode_copy_ns: u64,
}

/// The GPU cache is head-major (`[head][cap][row]`, K and V in separate buffers). The store is
/// position-major (`[layer][pos][head]`, each entry a K row then a V row), so the rows of one
/// key block sit together in the file.
pub(crate) struct KvOffload {
    _map: memmap2::MmapMut,
    base: *mut u8,
    n_layers: usize,
    n_heads: usize,
    cap: usize,
    row_k: usize,
    row_v: usize,
    state: Mutex<State>,
}

struct State {
    /// Per block: the epoch of the last page-in that copied it (dedupes blocks within one call).
    stamp: Vec<u32>,
    epoch: u32,
    stats: KvOffloadStats,
}

// Safety: the mapping is owned by this struct. The row copies are `unsafe fn`s whose callers
// keep them to one thread at a time; the bookkeeping is behind a mutex.
unsafe impl Send for KvOffload {}
unsafe impl Sync for KvOffload {}

impl KvOffload {
    /// `row_k` and `row_v` are the bytes of one head's K and V row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(target: &KvOffloadTarget, n_layers: usize, n_heads: usize, cap: usize, row_k: usize, row_v: usize, block_rows: usize) -> Result<Self> {
        let len = (n_layers * cap * n_heads * (row_k + row_v)).max(1);
        let io = |what: &str, p: &Path, e: std::io::Error| EngineError::InvalidConfig(format!("kv offload: {what} {}: {e}", p.display()));
        let mut map = match target {
            KvOffloadTarget::Memory => memmap2::MmapMut::map_anon(len).map_err(|e| EngineError::InvalidConfig(format!("kv offload: map {len} bytes: {e}")))?,
            KvOffloadTarget::Dir(dir) => {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let path = dir.join(format!("loopy-kv-{}-{n}.bin", std::process::id()));
                let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path).map_err(|e| io("create", &path, e))?;
                // The mapping keeps the file alive; unlinking it now means it cannot outlive the process.
                let _ = std::fs::remove_file(&path);
                file.set_len(len as u64).map_err(|e| io("size", &path, e))?;
                // Safety: the file is private to this process (created exclusively, already unlinked).
                unsafe { memmap2::MmapMut::map_mut(&file) }.map_err(|e| io("map", &path, e))?
            }
        };
        // No `madvise(MADV_RANDOM)`: at 85K context it cost 12% of decode speed on the 16 GB box.
        let base = map.as_mut_ptr();
        Ok(Self {
            _map: map,
            base,
            n_layers,
            n_heads,
            cap,
            row_k,
            row_v,
            state: Mutex::new(State { stamp: vec![0; n_layers * (cap.div_ceil(block_rows.max(1)) + 1)], epoch: 0, stats: KvOffloadStats::default() }),
        })
    }

    pub(crate) fn stats(&self) -> KvOffloadStats {
        self.state.lock().unwrap().stats
    }

    pub(crate) fn bytes(&self) -> usize {
        self.n_layers * self.cap * self.n_heads * (self.row_k + self.row_v)
    }

    /// Store address of position `row` of `layer` (its first head's K row).
    fn ptr(&self, layer: usize, row: usize) -> *mut u8 {
        debug_assert!(layer < self.n_layers && row <= self.cap);
        // Safety: in bounds of the mapping by the assert above.
        unsafe { self.base.add((layer * self.cap + row) * self.n_heads * (self.row_k + self.row_v)) }
    }

    fn bump(&self, f: impl FnOnce(&mut KvOffloadStats)) {
        f(&mut self.state.lock().unwrap().stats);
    }

    /// Counts one sync that waited `wait` for the GPU and copied rows for `copy`. `decode`
    /// marks a decode-sized call.
    pub(crate) fn note_sync(&self, wait: std::time::Duration, copy: std::time::Duration, decode: bool) {
        self.bump(|s| {
            s.syncs += 1;
            s.wait_ns += wait.as_nanos() as u64;
            s.copy_ns += copy.as_nanos() as u64;
            if decode {
                s.decode_syncs += 1;
                s.decode_wait_ns += wait.as_nanos() as u64;
                s.decode_copy_ns += copy.as_nanos() as u64;
            }
        });
    }

    /// Starts a page-in call: blocks copied by `load_block_once` are remembered until the next one.
    pub(crate) fn begin_page_in(&self) {
        let mut st = self.state.lock().unwrap();
        st.epoch = st.epoch.wrapping_add(1);
        if st.epoch == 0 {
            st.stamp.fill(0);
            st.epoch = 1;
        }
    }

    /// Copies positions `row0..row0 + n` between the GPU cache (`k`, `v` point at its start) and
    /// the store, towards the store if `save`.
    unsafe fn copy(&self, layer: usize, row0: usize, n: usize, k: *mut u8, v: *mut u8, save: bool) -> usize {
        let n = n.min(self.cap.saturating_sub(row0));
        let (rk, rv) = (self.row_k, self.row_v);
        for r in row0..row0 + n {
            let mut st = self.ptr(layer, r);
            for h in 0..self.n_heads {
                let gk = k.add((h * self.cap + r) * rk);
                let gv = v.add((h * self.cap + r) * rv);
                if save {
                    std::ptr::copy_nonoverlapping(gk, st, rk);
                    std::ptr::copy_nonoverlapping(gv, st.add(rk), rv);
                } else {
                    std::ptr::copy_nonoverlapping(st, gk, rk);
                    std::ptr::copy_nonoverlapping(st.add(rk), gv, rv);
                }
                st = st.add(rk + rv);
            }
        }
        n
    }

    /// Copies positions `row0..row0 + n` of the GPU cache into the store.
    ///
    /// # Safety
    /// `k` and `v` must be valid for `n_heads * cap` rows and no GPU work may be using them.
    pub(crate) unsafe fn save_rows(&self, layer: usize, row0: usize, n: usize, k: *mut u8, v: *mut u8) {
        let n = self.copy(layer, row0, n, k, v, true);
        self.bump(|s| s.rows_out += n as u64);
    }

    /// Copies positions `row0..row0 + n` of the store into the GPU cache.
    ///
    /// # Safety
    /// As for `save_rows`.
    pub(crate) unsafe fn load_rows(&self, layer: usize, row0: usize, n: usize, k: *mut u8, v: *mut u8) {
        let n = self.copy(layer, row0, n, k, v, false);
        self.bump(|s| s.rows_in += n as u64);
    }

    /// Of `blocks`, appends to `out` those not yet claimed since `begin_page_in`, and claims them.
    pub(crate) fn claim_blocks(&self, layer: usize, blocks: &[u32], out: &mut Vec<u32>) {
        let mut st = self.state.lock().unwrap();
        let e = st.epoch;
        let per = st.stamp.len() / self.n_layers.max(1);
        for &b in blocks {
            if (b as usize) < per {
                let s = &mut st.stamp[layer * per + b as usize];
                if *s != e {
                    *s = e;
                    out.push(b);
                }
            }
        }
    }

    /// `load_rows` for each `(row0, n)` of `jobs`, on up to `threads` threads when there are
    /// enough rows to pay for starting them.
    ///
    /// # Safety
    /// As for `save_rows`, and the jobs must not overlap.
    pub(crate) unsafe fn load_jobs(&self, layer: usize, jobs: &[(u32, u32)], k: *mut u8, v: *mut u8, threads: usize) {
        let rows: usize = jobs.iter().map(|j| j.1 as usize).sum();
        let threads = threads.min(rows / 512).max(1);
        if threads == 1 {
            for &(r0, n) in jobs {
                self.copy(layer, r0 as usize, n as usize, k, v, false);
            }
        } else {
            struct Ptrs(*mut u8, *mut u8);
            // Safety: the threads write disjoint rows of the GPU cache (the jobs do not overlap).
            unsafe impl Send for Ptrs {}
            unsafe impl Sync for Ptrs {}
            let p = Ptrs(k, v);
            let p = &p;
            std::thread::scope(|sc| {
                for part in jobs.chunks(jobs.len().div_ceil(threads)) {
                    sc.spawn(move || {
                        for &(r0, n) in part {
                            // Safety: as the caller promised.
                            unsafe { self.copy(layer, r0 as usize, n as usize, p.0, p.1, false) };
                        }
                    });
                }
            });
        }
        self.bump(|s| s.rows_in += rows as u64);
    }
}

impl Drop for KvOffload {
    fn drop(&mut self) {
        // `LOOPY_KV_OFFLOAD_STATS=1` prints the counters when the store goes away.
        if std::env::var("LOOPY_KV_OFFLOAD_STATS").is_ok_and(|v| v.trim() == "1") {
            let s = self.stats();
            let n = s.syncs.max(1) as f64;
            let d = s.decode_syncs.max(1) as f64;
            eprintln!(
                "kv offload: {:.2} GiB store, {} syncs ({:.0} rows in, {:.1} rows out per sync), decode-sized: {} syncs, wait {:.1} us and copy {:.1} us per sync",
                self.bytes() as f64 / (1u64 << 30) as f64,
                s.syncs,
                s.rows_in as f64 / n,
                s.rows_out as f64 / n,
                s.decode_syncs,
                s.decode_wait_ns as f64 / d / 1e3,
                s.decode_copy_ns as f64 / d / 1e3,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_round_trip_and_blocks_load_once() {
        let (layers, heads, cap, rk, rv, blk) = (2usize, 2usize, 64usize, 8usize, 4usize, 4usize);
        for target in [KvOffloadTarget::Memory, KvOffloadTarget::Dir(std::env::temp_dir())] {
            let off = KvOffload::new(&target, layers, heads, cap, rk, rv, blk).unwrap();
            assert_eq!(off.bytes(), layers * heads * cap * (rk + rv));
            let mut k: Vec<u8> = (0..heads * cap * rk).map(|i| (i * 7 + 1) as u8).collect();
            let mut v: Vec<u8> = (0..heads * cap * rv).map(|i| (i * 5 + 3) as u8).collect();
            let mut k2 = vec![0u8; heads * cap * rk];
            let mut v2 = vec![0u8; heads * cap * rv];
            unsafe {
                off.save_rows(1, 8, 12, k.as_mut_ptr(), v.as_mut_ptr());
                off.begin_page_in();
                // Block 2 (rows 8..12) is claimed once; rows 12..20 go in as plain jobs.
                let mut blocks = Vec::new();
                off.claim_blocks(1, &[2], &mut blocks);
                off.claim_blocks(1, &[2], &mut blocks);
                assert_eq!(blocks, [2]);
                off.load_jobs(1, &[(8, 4), (12, 4), (16, 4)], k2.as_mut_ptr(), v2.as_mut_ptr(), 1);
            }
            // Positions 8..20 of both heads came back; every other byte is untouched.
            for h in 0..heads {
                for r in 0..cap {
                    let (a, b) = ((h * cap + r) * rk, (h * cap + r) * rv);
                    if (8..20).contains(&r) {
                        assert_eq!(&k2[a..a + rk], &k[a..a + rk]);
                        assert_eq!(&v2[b..b + rv], &v[b..b + rv]);
                    } else {
                        assert!(k2[a..a + rk].iter().all(|x| *x == 0) && v2[b..b + rv].iter().all(|x| *x == 0));
                    }
                }
            }
            let s = off.stats();
            assert_eq!((s.rows_out, s.rows_in), (12, 12));
            // The same block of layer 0 is tracked apart from layer 1's, and layer 0 is empty.
            let mut k3 = vec![1u8; heads * cap * rk];
            let mut v3 = vec![1u8; heads * cap * rv];
            let mut blocks = Vec::new();
            off.claim_blocks(0, &[2], &mut blocks);
            assert_eq!(blocks, [2]);
            unsafe { off.load_rows(0, 8, 4, k3.as_mut_ptr(), v3.as_mut_ptr()) };
            assert!(k3[8 * rk..12 * rk].iter().all(|x| *x == 0));
            assert_eq!(off.stats().rows_in, 16);

            // Many jobs on several threads give the rows a plain copy gives.
            let big = KvOffload::new(&target, 1, heads, 4096, rk, rv, blk).unwrap();
            let mut k: Vec<u8> = (0..heads * 4096 * rk).map(|i| (i * 13 + 5) as u8).collect();
            let mut v: Vec<u8> = (0..heads * 4096 * rv).map(|i| (i * 11 + 7) as u8).collect();
            let mut k4 = vec![0u8; k.len()];
            let mut v4 = vec![0u8; v.len()];
            let jobs: Vec<(u32, u32)> = (0..1024u32).map(|b| (b * 4, 4)).collect();
            unsafe {
                big.save_rows(0, 0, 4096, k.as_mut_ptr(), v.as_mut_ptr());
                big.load_jobs(0, &jobs, k4.as_mut_ptr(), v4.as_mut_ptr(), 4);
            }
            assert!(k4 == k && v4 == v);
        }
    }
}
