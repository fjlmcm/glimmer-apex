use loopy_gguf::Tokenizer;

pub const DEFAULT_SHORTLIST_SIZE: usize = 16_384;
const DYNAMIC_RESERVE_FRACTION: usize = 4; // 1/4 of capacity reserved as a rotating dynamic tail

/// Precomputed static shortlist base (control, byte, single-char, and top ranked tokens)
/// combined with a rotating dynamic tail of active prompt/history token IDs.
#[derive(Clone)]
pub struct DraftShortlist {
    vocab_size: usize,
    capacity: usize,
    static_keep: usize,
    base_tail: Vec<u32>,
    ids: Vec<u32>,
    bitset: Vec<u64>,
    dyn_cursor: usize,
}

impl DraftShortlist {
    pub fn from_tokenizer(tokenizer: &Tokenizer, requested_capacity: usize) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let capacity = if vocab_size == 0 {
            0
        } else {
            requested_capacity.clamp(1, vocab_size)
        };
        let word_count = vocab_size.div_ceil(64);
        let mut bitset = vec![0u64; word_count];
        let mut ids = Vec::with_capacity(capacity);

        let push_unique = |tid: u32, ids: &mut Vec<u32>, bitset: &mut [u64]| -> bool {
            let idx = tid as usize;
            if idx >= vocab_size || ids.len() >= capacity {
                return false;
            }
            let word = idx >> 6;
            let mask = 1u64 << (idx & 63);
            if (bitset[word] & mask) != 0 {
                return false;
            }
            bitset[word] |= mask;
            ids.push(tid);
            true
        };

        // 1. Essential special/control and byte-fallback tokens.
        for tid in 0..vocab_size as u32 {
            if matches!(tokenizer.token_type(tid), Some(3 | 4 | 6)) {
                push_unique(tid, &mut ids, &mut bitset);
            }
        }

        // 2. Top single-character base tokens (e.g. '▁', ASCII letters, digits, punctuation)
        //    and short whitespace runs (\n, \t, ▁) which live at higher IDs in Gemma 4 BPE.
        let mut single_chars = 0usize;
        for tid in 0..vocab_size as u32 {
            if let Some(s) = tokenizer.token_str(tid) {
                if !s.is_empty() && s.chars().count() == 1 && tokenizer.token_type(tid) == Some(1) {
                    if push_unique(tid, &mut ids, &mut bitset) {
                        single_chars += 1;
                    }
                    if single_chars >= 512 {
                        break;
                    }
                }
            }
        }
        for tid in 0..vocab_size as u32 {
            if let Some(s) = tokenizer.token_str(tid) {
                if !s.is_empty() && s.len() <= 24 && s.chars().all(|c| matches!(c, '\n' | '\t' | '▁')) {
                    push_unique(tid, &mut ids, &mut bitset);
                }
            }
        }

        // 3. Fill remaining capacity using ranked vocabulary order.
        //    If SentencePiece scores vary across tokens, sort by descending score;
        //    otherwise (Gemma 4 BPE with uniform -1000.0 scores), ascending ID IS merge-rank order.
        let has_score_variance = has_meaningful_scores(tokenizer, vocab_size);
        if has_score_variance {
            let mut scored: Vec<(u32, f32)> = Vec::with_capacity(vocab_size);
            for tid in 0..vocab_size as u32 {
                if let Some(s) = tokenizer.token_str(tid) {
                    if !s.starts_with("<unused") {
                        scored.push((tid, token_score_or_neg_inf(tokenizer, tid)));
                    }
                }
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (tid, _) in scored {
                if ids.len() >= capacity {
                    break;
                }
                push_unique(tid, &mut ids, &mut bitset);
            }
        } else {
            for tid in 0..vocab_size as u32 {
                if ids.len() >= capacity {
                    break;
                }
                if let Some(s) = tokenizer.token_str(tid) {
                    if !s.starts_with("<unused") {
                        push_unique(tid, &mut ids, &mut bitset);
                    }
                }
            }
        }

        // Fill any remaining slots if <unused*> tokens are needed to reach exact `capacity`.
        for tid in 0..vocab_size as u32 {
            if ids.len() >= capacity {
                break;
            }
            push_unique(tid, &mut ids, &mut bitset);
        }

        let dyn_reserve = (ids.len() / DYNAMIC_RESERVE_FRACTION).min(4096);
        let static_keep = ids.len().saturating_sub(dyn_reserve);
        let base_tail = ids[static_keep..].to_vec();

        Self {
            vocab_size,
            capacity: ids.len(),
            static_keep,
            base_tail,
            ids,
            bitset,
            dyn_cursor: 0,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    #[inline]
    pub fn contains(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return false;
        }
        (self.bitset[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Restores the shortlist back to its static base tokens (clearing dynamic context overrides).
    pub fn reset_dynamic(&mut self) {
        for &old_id in &self.ids[self.static_keep..] {
            bitset_clear(&mut self.bitset, self.vocab_size, old_id);
        }
        self.ids[self.static_keep..].copy_from_slice(&self.base_tail);
        for &base_id in &self.base_tail {
            bitset_set(&mut self.bitset, self.vocab_size, base_id);
        }
        self.dyn_cursor = 0;
    }

    /// Inserts one token into the rotating dynamic tail if not already present.
    /// Returns `Some((slot_idx, token_id))` when a shortlist slot was updated.
    #[inline]
    pub fn push_token(&mut self, token_id: u32) -> Option<(usize, u32)> {
        if token_id as usize >= self.vocab_size || self.contains(token_id) {
            return None;
        }
        let dyn_len = self.ids.len().saturating_sub(self.static_keep);
        if dyn_len == 0 {
            return None;
        }
        let slot = self.static_keep + (self.dyn_cursor % dyn_len);
        self.dyn_cursor += 1;
        let evicted = self.ids[slot];
        bitset_clear(&mut self.bitset, self.vocab_size, evicted);
        self.ids[slot] = token_id;
        bitset_set(&mut self.bitset, self.vocab_size, token_id);
        Some((slot, token_id))
    }

    /// Merges all unique tokens from the active prompt/history into the dynamic tail,
    /// optionally adding common space/case sibling forms when `tokenizer` is provided.
    /// Returns all `(slot_idx, token_id)` updates made.
    pub fn merge_context_tokens(
        &mut self,
        tokens: &[u32],
        tokenizer: Option<&Tokenizer>,
    ) -> Vec<(usize, u32)> {
        let mut updates = Vec::new();
        for &tok in tokens {
            if let Some(upd) = self.push_token(tok) {
                updates.push(upd);
            }
        }
        if let Some(tok_ref) = tokenizer {
            for &tok in tokens {
                if let Some(s) = tok_ref.token_str(tok) {
                    let bare = s.trim_start_matches('▁');
                    if bare.len() >= 2 && bare.is_ascii() {
                        let lower = bare.to_ascii_lowercase();
                        let cap = capitalize_ascii(bare);
                        let candidates = [
                            bare.to_string(),
                            format!("▁{bare}"),
                            lower.clone(),
                            format!("▁{lower}"),
                            cap.clone(),
                            format!("▁{cap}"),
                            format!("{bare}s"),
                            format!("▁{bare}s"),
                        ];
                        for cand in &candidates {
                            if let Some(sib_id) = tok_ref.token_to_id(cand) {
                                if let Some(upd) = self.push_token(sib_id) {
                                    updates.push(upd);
                                }
                            }
                        }
                    }
                }
            }
        }
        updates
    }

}

#[inline]
fn bitset_set(bitset: &mut [u64], vocab_size: usize, tid: u32) {
    let idx = tid as usize;
    if idx < vocab_size {
        bitset[idx >> 6] |= 1u64 << (idx & 63);
    }
}

#[inline]
fn bitset_clear(bitset: &mut [u64], vocab_size: usize, tid: u32) {
    let idx = tid as usize;
    if idx < vocab_size {
        bitset[idx >> 6] &= !(1u64 << (idx & 63));
    }
}

fn capitalize_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    if let Some(first) = chars.next() {
        out.push(first.to_ascii_uppercase());
        for c in chars {
            out.push(c);
        }
    }
    out
}

fn token_score_or_neg_inf(tok: &Tokenizer, tid: u32) -> f32 {
    tok.token_score(tid).unwrap_or(f32::NEG_INFINITY)
}

fn has_meaningful_scores(tok: &Tokenizer, vocab_size: usize) -> bool {
    let mut first: Option<f32> = None;
    let step = (vocab_size / 256).max(1);
    let mut tid = 0usize;
    while tid < vocab_size {
        if let Some(sc) = tok.token_score(tid as u32) {
            if sc.is_finite() {
                match first {
                    None => first = Some(sc),
                    Some(prev) if (sc - prev).abs() > 1e-6 => return true,
                    _ => {}
                }
            }
        }
        tid += step;
    }
    false
}
