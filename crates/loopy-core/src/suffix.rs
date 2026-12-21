const EMPTY_HEAD: u32 = u32::MAX;
const NUM_BUCKETS: usize = 65_536;
const MAX_PROBES: usize = 16;

#[derive(Copy, Clone, Debug)]
pub struct SuffixDrafterConfig {
    pub max_draft_len: usize,
    pub min_match_len: usize,
    pub max_match_len: usize,
    pub max_history: usize,
}

impl Default for SuffixDrafterConfig {
    fn default() -> Self {
        Self {
            max_draft_len: 5,
            min_match_len: 2,
            max_match_len: 4,
            max_history: 16_384,
        }
    }
}

/// Zero-allocation prompt/output n-gram suffix drafter with adaptive acceptance cutoff.
pub struct SuffixDrafter {
    cfg: SuffixDrafterConfig,
    history: Vec<u32>,
    /// Linked list heads per hash bucket (`NUM_BUCKETS`), storing index into `history`.
    buckets: Vec<u32>,
    /// Previous occurrence index per position in `history` for each n-gram order (`2..=max_match_len`).
    /// Flat layout: `prev[order_idx * max_history + pos]`.
    prev: Vec<u32>,
    n_orders: usize,
    ema_accept: f32,
    consec_zero_accepts: u32,
    cooldown_steps: u32,
    current_limit: usize,
}

impl SuffixDrafter {
    pub fn new(cfg: SuffixDrafterConfig) -> Self {
        let min_n = cfg.min_match_len.max(1);
        let max_n = cfg.max_match_len.max(min_n);
        let n_orders = max_n - min_n + 1;
        let cfg = SuffixDrafterConfig {
            min_match_len: min_n,
            max_match_len: max_n,
            ..cfg
        };
        Self {
            cfg,
            history: Vec::with_capacity(cfg.max_history),
            buckets: vec![EMPTY_HEAD; NUM_BUCKETS],
            prev: vec![EMPTY_HEAD; n_orders * cfg.max_history],
            n_orders,
            ema_accept: 0.5,
            consec_zero_accepts: 0,
            cooldown_steps: 0,
            current_limit: cfg.max_draft_len,
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.buckets.fill(EMPTY_HEAD);
        self.ema_accept = 0.5;
        self.consec_zero_accepts = 0;
        self.cooldown_steps = 0;
        self.current_limit = self.cfg.max_draft_len;
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    pub fn current_draft_limit(&self) -> usize {
        self.current_limit
    }

    pub fn ema_acceptance(&self) -> f32 {
        self.ema_accept
    }

    /// Rolls back the history cursor (used when speculative tokens were pushed optimistically).
    /// Note: does not re-index overwritten bucket links; preferred usage is pushing only accepted tokens.
    pub fn truncate_history(&mut self, len: usize) {
        if len < self.history.len() {
            self.history.truncate(len);
        }
    }

    #[inline]
    fn hash_ngram(slice: &[u32], order_idx: usize) -> usize {
        let mut h: u64 = 0x517C_C1B7_2722_0A95 ^ (order_idx as u64);
        for &tok in slice {
            h ^= tok as u64;
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 27;
        }
        (h as usize) & (NUM_BUCKETS - 1)
    }

    /// Pushes one accepted token into history without allocating on the heap.
    #[inline]
    pub fn push_token(&mut self, tok: u32) {
        let pos = self.history.len();
        if pos >= self.cfg.max_history {
            return;
        }
        self.history.push(tok);
        let new_len = pos + 1;

        for order_idx in 0..self.n_orders {
            let n = self.cfg.min_match_len + order_idx;
            if new_len >= n {
                let b = Self::hash_ngram(&self.history[new_len - n..new_len], order_idx);
                let prev_slot = order_idx * self.cfg.max_history + pos;
                self.prev[prev_slot] = self.buckets[b];
                self.buckets[b] = pos as u32;
            }
        }
    }

    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push_token(t);
        }
    }

    /// Returns true if a high-confidence (`>= 3`-gram or longest configured) suffix match exists.
    pub fn has_high_confidence_match(&self) -> bool {
        if self.cooldown_steps > 0 || self.current_limit == 0 {
            return false;
        }
        let min_high = self.cfg.min_match_len.max(3).min(self.cfg.max_match_len);
        self.find_match_end(min_high, self.cfg.max_match_len).is_some()
    }

    fn find_match_end(&self, min_n: usize, max_n: usize) -> Option<usize> {
        let len = self.history.len();
        if len <= min_n {
            return None;
        }
        for n in (min_n..=max_n).rev() {
            if len <= n {
                continue;
            }
            let order_idx = n - self.cfg.min_match_len;
            let suffix = &self.history[len - n..len];
            let bucket = Self::hash_ngram(suffix, order_idx);
            let mut cur = self.buckets[bucket];
            let mut probes = 0usize;

            while cur != EMPTY_HEAD && probes < MAX_PROBES {
                probes += 1;
                let end_pos = cur as usize;
                // Must be strictly earlier than the current end so >= 1 continuation token exists.
                if end_pos + 1 < len && end_pos + 1 >= n {
                    let cand_start = end_pos + 1 - n;
                    if &self.history[cand_start..=end_pos] == suffix {
                        return Some(end_pos);
                    }
                }
                cur = self.prev[order_idx * self.cfg.max_history + end_pos];
            }
        }
        None
    }

    /// Proposes up to `out.len().min(current_draft_limit())` continuation tokens with zero allocations.
    pub fn propose(&mut self, out: &mut [u32]) -> usize {
        if self.cooldown_steps > 0 {
            self.cooldown_steps -= 1;
            return 0;
        }
        let cap = self.current_limit.min(out.len());
        if cap == 0 {
            return 0;
        }
        let Some(end_pos) = self.find_match_end(self.cfg.min_match_len, self.cfg.max_match_len)
        else {
            return 0;
        };
        let len = self.history.len();
        let avail = (len - 1) - end_pos;
        let count = avail.min(cap);
        out[..count].copy_from_slice(&self.history[end_pos + 1..end_pos + 1 + count]);
        count
    }

    /// Updates adaptive draft cutoff from the result of verifying `drafted` proposed tokens.
    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let rate = (accepted as f32) / (drafted as f32);
        self.ema_accept = 0.75 * self.ema_accept + 0.25 * rate;

        if accepted == 0 {
            self.consec_zero_accepts += 1;
            if self.consec_zero_accepts >= 4 {
                self.current_limit = (self.current_limit / 2).max(1);
                if self.ema_accept < 0.12 && self.consec_zero_accepts >= 6 {
                    // Brief probe cooldown on pure prose before re-testing matches.
                    self.cooldown_steps = 4;
                }
            }
        } else {
            self.consec_zero_accepts = 0;
            self.cooldown_steps = 0;
            if accepted >= 2 || self.ema_accept >= 0.45 {
                self.current_limit = (self.current_limit + 1).min(self.cfg.max_draft_len);
            }
        }
    }
}
