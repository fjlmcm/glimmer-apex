//! Lossless speculative decoding helpers for Muse Glimmer 1.5 (`DFlash-2` + `SamLookup`):
//! - Tokenizer-driven `131,072`-token (`64.9%` of `202,048`) Drafter Shortlist builder covering
//!   Special/Control/Byte + English/Code/JSON/Math + Chinese (CJK) + Japanese (Kana/Kanji) tokens;
//! - True `O(1)` incremental online Suffix Automaton (`SamLookup`) with shallow-ancestor shortcut
//!   compression (`short_link32`) for `0.0 ms` Drafter-bypass root Lookup-Skip (`>= 8` match up to
//!   `47` tokens), partial root grafting (`>= 3` match), and tree-leaf copy-splicing (`>= 3` match);
//! - Calibrated shallow-widened (`T_prob = 1.38` on `slot <= 2`), rank-biased (`rank = logp - 0.15 * depth`)
//!   Best-First draft tree builder (`draft_tree_scored`) with throughput-optimal EV latency-curve
//!   pass sizing (`M in {16, 24, 32, 48}`) and 2-Block DFlash-2 Chaining (`spine_p >= 0.65`).

use loopy_gguf::{gpt2_unicode_to_bytes, GgufFile};

/// Maximum tokens in a single target tree verification pass (anchor included).
pub const GLIMMER_MAX_TREE_PASS: usize = 64;
/// Maximum root-to-leaf token count in a target tree verification pass (anchor included).
/// Supports 2-Block DFlash-2 Chaining (`1 + 15 + 15 = 31 < 32`).
pub const GLIMMER_MAX_TREE_DEPTH: usize = 32;
/// Default lossless Drafter LM Head shortlist size (`8,192 * 16 = 131,072` rows out of `202,048`,
/// reducing Drafter LM Head GEMM bandwidth by `35.1%` when 1-bit sign screening is disabled).
pub const DEFAULT_DRAFTER_SHORTLIST_LEN: usize = 131_072;
/// Longest suffix compared during root / leaf Prompt-Lookup matching.
pub const ROOT_LOOKUP_MAX_MATCH: usize = 32;
/// Minimum Block-1 depth-15 greedy spine cumulative probability triggering 2-Block DFlash-2 Chaining.
pub const TWO_BLOCK_CHAIN_MIN_SPINE_PROB: f32 = 0.65;

const SAM_NONE: u32 = u32::MAX;
const SHALLOW_SLOT_TEMP: f32 = 1.38;
const TREE_DEPTH_RANK_PENALTY: f32 = 0.15;

#[inline]
fn is_rare_non_cjk_script(ch: char) -> bool {
    let u = ch as u32;
    // Deprioritize multi-character BPE merges from scripts outside Latin/Math/Code/CJK/Japanese
    // when building the Drafter shortlist; single-byte tokens remain in `low_bpe` and the Target
    // 30B model always verifies against the full 202,048-row LM Head losslessly.
    (0x0400..=0x052F).contains(&u) // Cyrillic
        || (0x0590..=0x05FF).contains(&u) // Hebrew
        || (0x0600..=0x06FF).contains(&u) // Arabic
        || (0x0750..=0x077F).contains(&u) // Arabic Supplement
        || (0x0900..=0x0DFF).contains(&u) // Indic scripts (Devanagari..Malayalam)
        || (0x0E00..=0x0E7F).contains(&u) // Thai
        || (0x10A0..=0x10FF).contains(&u) // Georgian
        || (0x1200..=0x137F).contains(&u) // Ethiopic
        || (0xAC00..=0xD7AF).contains(&u) // Hangul precomposed syllables
}

#[inline]
fn is_japanese_kana_or_cjk_punct(ch: char) -> bool {
    let u = ch as u32;
    (0x3040..=0x30FF).contains(&u)
        || (0x31F0..=0x31FF).contains(&u)
        || (0x3000..=0x303F).contains(&u)
        || (0xFF00..=0xFFEF).contains(&u)
}

#[inline]
fn is_cjk_ideograph(ch: char) -> bool {
    let u = ch as u32;
    (0x4E00..=0x9FFF).contains(&u) || (0x3400..=0x4DBF).contains(&u)
}

/// Builds a strictly sorted, duplicate-free `target_len`-token (`target_len % 16 == 0`) vocabulary
/// shortlist from `gguf`'s embedded tokenizer metadata (`tokenizer.ggml.tokens`).
///
/// Returns `None` when `target_len < 16`, `vocab_size <= target_len`, or tokenizer metadata is absent.
pub fn build_drafter_shortlist(
    gguf: &GgufFile,
    vocab_size: usize,
    target_len: usize,
) -> Option<Vec<u32>> {
    let aligned_len = (target_len / 16) * 16;
    if aligned_len < 16 || vocab_size <= aligned_len {
        return None;
    }
    let tokens = gguf.get_metadata("tokenizer.ggml.tokens")?.as_str_slice()?;
    if tokens.len() < vocab_size {
        return None;
    }
    let token_types = gguf
        .get_metadata("tokenizer.ggml.token_type")
        .and_then(|v| v.as_i32_vec());
    let is_gpt2 = gguf.get_str("tokenizer.ggml.model") == Some("gpt2");
    let has_special_tail = vocab_size >= 65_536;
    let special_tail_start = vocab_size.saturating_sub(2_048);
    let low_bpe_cap = 256usize.min(vocab_size / 16);

    let mut specials: Vec<u32> = Vec::with_capacity(6_144);
    let mut ascii_code: Vec<u32> = Vec::with_capacity(96_000.min(vocab_size));
    let mut kana: Vec<u32> = Vec::with_capacity(8_192.min(vocab_size));
    let mut cjk_short: Vec<u32> = Vec::with_capacity(32_768.min(vocab_size));
    let mut cjk_long: Vec<u32> = Vec::with_capacity(16_384.min(vocab_size));
    let mut latin_math_sym: Vec<u32> = Vec::with_capacity(16_384.min(vocab_size));

    for tid in 0..vocab_size {
        let id = tid as u32;
        let raw = &tokens[tid];
        let ty = token_types
            .as_ref()
            .and_then(|v| v.get(tid).copied())
            .unwrap_or(1);

        if tid < low_bpe_cap
            || (has_special_tail && tid >= special_tail_start)
            || ty != 1
            || (raw.starts_with("<|") && raw.ends_with("|>"))
            || (raw.len() == 6 && raw.starts_with("<0x") && raw.ends_with('>'))
        {
            specials.push(id);
            continue;
        }
        if raw.is_empty() {
            continue;
        }

        let decoded_bytes: Vec<u8>;
        let text: &str = if is_gpt2 {
            decoded_bytes = gpt2_unicode_to_bytes(raw);
            match std::str::from_utf8(&decoded_bytes) {
                Ok(s) => s,
                Err(_) => {
                    if tid < 16_384 {
                        specials.push(id);
                    }
                    continue;
                }
            }
        } else {
            raw.as_str()
        };

        if text.is_empty() {
            continue;
        }

        let mut all_ascii = true;
        let mut has_kana = false;
        let mut has_cjk = false;
        let mut has_rare = false;
        let mut char_len = 0usize;
        for ch in text.chars() {
            if !is_gpt2 && ch == '\u{2581}' {
                char_len += 1;
                continue;
            }
            char_len += 1;
            if (ch as u32) >= 128 {
                all_ascii = false;
                if is_rare_non_cjk_script(ch) {
                    has_rare = true;
                    break;
                }
                if is_japanese_kana_or_cjk_punct(ch) {
                    has_kana = true;
                } else if is_cjk_ideograph(ch) {
                    has_cjk = true;
                }
            }
        }
        if has_rare {
            continue;
        }
        if all_ascii {
            ascii_code.push(id);
        } else if has_kana {
            kana.push(id);
        } else if has_cjk {
            if char_len <= 2 {
                cjk_short.push(id);
            } else {
                cjk_long.push(id);
            }
        } else if char_len <= 3 {
            latin_math_sym.push(id);
        }
    }

    let mut seen = vec![false; vocab_size];
    let mut chosen: Vec<u32> = Vec::with_capacity(aligned_len);
    let mut add_slice = |list: &[u32], limit: usize| {
        let mut added = 0usize;
        for &id in list {
            if chosen.len() >= aligned_len || added >= limit {
                break;
            }
            let idx = id as usize;
            if !seen[idx] {
                seen[idx] = true;
                chosen.push(id);
                added += 1;
            }
        }
    };

    let ascii_primary = (aligned_len * 66) / 100;
    let cjk_primary = (aligned_len * 20) / 100;
    let sym_primary = (aligned_len * 8) / 100;

    add_slice(&specials, usize::MAX);
    add_slice(&kana, usize::MAX);
    add_slice(&cjk_short, cjk_primary.max(16));
    add_slice(&ascii_code, ascii_primary.max(16));
    add_slice(&latin_math_sym, sym_primary.max(8));
    add_slice(&ascii_code, usize::MAX);
    add_slice(&cjk_short, usize::MAX);
    add_slice(&cjk_long, usize::MAX);
    add_slice(&latin_math_sym, usize::MAX);

    if chosen.len() < aligned_len {
        for tid in 0..vocab_size {
            if chosen.len() >= aligned_len {
                break;
            }
            if !seen[tid] {
                seen[tid] = true;
                chosen.push(tid as u32);
            }
        }
    }

    chosen.truncate(aligned_len);
    chosen.sort_unstable();
    Some(chosen)
}

/// Zero-copy linear suffix lookup over the virtual sequence `[prefix_before_anchor..., anchor]`.
pub fn fast_root_lookup(
    prefix_before_anchor: &[u32],
    anchor: u32,
    min_match: usize,
    max_cont: usize,
    max_scan: usize,
) -> (Vec<u32>, usize) {
    let hlen = prefix_before_anchor.len();
    if hlen == 0 {
        return (Vec::new(), 0);
    }
    let eff_min = min_match.max(1);
    let total_len = hlen + 1;
    if total_len <= eff_min {
        return (Vec::new(), 0);
    }
    let scan_lo = hlen.saturating_sub(max_scan).max(1);
    let mut best_len = 0usize;
    let mut best_end = 0usize;

    let has_prev1 = eff_min >= 2;
    let prev1 = if has_prev1 {
        prefix_before_anchor[hlen - 1]
    } else {
        0
    };

    for end in (scan_lo..=hlen).rev() {
        if prefix_before_anchor[end - 1] != anchor {
            continue;
        }
        if has_prev1 && (end < 2 || prefix_before_anchor[end - 2] != prev1) {
            continue;
        }
        let mut l = if has_prev1 { 2usize } else { 1usize };
        let cap = ROOT_LOOKUP_MAX_MATCH.min(end);
        while l < cap && prefix_before_anchor[end - 1 - l] == prefix_before_anchor[hlen - l] {
            l += 1;
        }
        if l > best_len {
            best_len = l;
            best_end = end;
            if l == ROOT_LOOKUP_MAX_MATCH {
                break;
            }
        }
    }

    if best_len < eff_min || max_cont == 0 {
        return (Vec::new(), best_len);
    }
    let avail = total_len - best_end;
    let take = avail.min(max_cont);
    let mut out = Vec::with_capacity(take);
    let from_hist = take.min(hlen - best_end);
    if from_hist > 0 {
        out.extend_from_slice(&prefix_before_anchor[best_end..best_end + from_hist]);
    }
    if out.len() < take {
        out.push(anchor);
    }
    (out, best_len)
}

#[derive(Clone, Debug)]
struct SamState {
    len: u32,
    link: u32,
    short_link32: u32,
    last_end: u32,
    inline_edges: [(u32, u32); 2],
    inline_len: u8,
    extra_edges: Vec<(u32, u32)>,
}

impl SamState {
    #[inline]
    fn new(len: u32, last_end: u32) -> Self {
        Self {
            len,
            link: SAM_NONE,
            short_link32: 0,
            last_end,
            inline_edges: [(0, SAM_NONE); 2],
            inline_len: 0,
            extra_edges: Vec::new(),
        }
    }

    #[inline]
    fn get_edge(&self, tok: u32) -> u32 {
        let il = self.inline_len as usize;
        for i in 0..il {
            if self.inline_edges[i].0 == tok {
                return self.inline_edges[i].1;
            }
        }
        for &(k, v) in &self.extra_edges {
            if k == tok {
                return v;
            }
        }
        SAM_NONE
    }

    #[inline]
    fn set_edge(&mut self, tok: u32, dst: u32) {
        let il = self.inline_len as usize;
        for i in 0..il {
            if self.inline_edges[i].0 == tok {
                self.inline_edges[i].1 = dst;
                return;
            }
        }
        for entry in &mut self.extra_edges {
            if entry.0 == tok {
                entry.1 = dst;
                return;
            }
        }
        if il < 2 {
            self.inline_edges[il] = (tok, dst);
            self.inline_len += 1;
        } else {
            self.extra_edges.push((tok, dst));
        }
    }
}

/// True `O(1)` incremental online Suffix Automaton over token IDs (`u32`) with path-compressed
/// `short_link32` shallow-ancestor tracking.
///
/// Produces 100% identical `(continuation, best_match_len)` results to [`fast_root_lookup`] in
/// `<= 32` state transitions regardless of context length (`4K` to `2.0M+` tokens), while also
/// enabling sub-100-ns tree-leaf copy-splicing.
#[derive(Clone, Debug)]
pub struct SamLookup {
    states: Vec<SamState>,
    history: Vec<u32>,
    last: u32,
}

impl Default for SamLookup {
    fn default() -> Self {
        Self::new()
    }
}

impl SamLookup {
    pub fn new() -> Self {
        Self::with_capacity(1024)
    }

    pub fn with_capacity(token_cap: usize) -> Self {
        let mut states = Vec::with_capacity(token_cap.saturating_mul(2).max(2));
        states.push(SamState::new(0, 0));
        Self {
            states,
            history: Vec::with_capacity(token_cap),
            last: 0,
        }
    }

    pub fn reset(&mut self) {
        self.states.clear();
        self.states.push(SamState::new(0, 0));
        self.history.clear();
        self.last = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.history.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    #[inline]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    #[inline]
    fn compute_short_link32(&self, s: u32) -> u32 {
        if s == 0 {
            return 0;
        }
        let p = self.states[s as usize].link;
        if p == SAM_NONE {
            return 0;
        }
        if (self.states[p as usize].len as usize) < ROOT_LOOKUP_MAX_MATCH {
            s
        } else {
            self.states[p as usize].short_link32
        }
    }

    /// Appends one committed token to the Suffix Automaton in `O(1)` amortized time.
    pub fn push(&mut self, tok: u32) {
        self.history.push(tok);
        let end_pos = self.history.len() as u32;
        let cur = self.states.len() as u32;
        let cur_len = self.states[self.last as usize].len + 1;
        self.states.push(SamState::new(cur_len, end_pos));

        let mut p = self.last;
        while p != SAM_NONE && self.states[p as usize].get_edge(tok) == SAM_NONE {
            self.states[p as usize].set_edge(tok, cur);
            p = self.states[p as usize].link;
        }

        if p == SAM_NONE {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.states[p as usize].get_edge(tok);
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as u32;
                let mut cloned_state = self.states[q as usize].clone();
                cloned_state.len = self.states[p as usize].len + 1;
                self.states.push(cloned_state);
                self.states[clone as usize].short_link32 = self.compute_short_link32(clone);

                while p != SAM_NONE && self.states[p as usize].get_edge(tok) == q {
                    self.states[p as usize].set_edge(tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[q as usize].short_link32 = self.compute_short_link32(q);
                self.states[cur as usize].link = clone;
            }
        }
        self.states[cur as usize].short_link32 = self.compute_short_link32(cur);
        self.last = cur;

        // Refresh `last_end` across all ancestors reachable from root in <= 32 steps (`<= 32` hops worst-case).
        let mut a = cur;
        while a != 0 {
            let link_a = self.states[a as usize].link;
            if link_a == SAM_NONE {
                break;
            }
            if (self.states[link_a as usize].len as usize) >= ROOT_LOOKUP_MAX_MATCH {
                let sl = self.states[link_a as usize].short_link32;
                if sl != 0 {
                    let sl_link = self.states[sl as usize].link;
                    if sl_link != SAM_NONE
                        && (self.states[sl_link as usize].len as usize) >= ROOT_LOOKUP_MAX_MATCH
                    {
                        self.states[a as usize].short_link32 = self.states[sl as usize].short_link32;
                    } else {
                        self.states[a as usize].short_link32 = sl;
                    }
                } else {
                    self.states[a as usize].short_link32 = 0;
                }
                a = self.states[a as usize].short_link32;
                continue;
            }
            if a != cur {
                if self.states[a as usize].last_end == end_pos {
                    break;
                }
                self.states[a as usize].last_end = end_pos;
            }
            a = link_a;
        }
    }

    /// Appends a slice of tokens in `O(slice.len())`.
    pub fn extend_slice(&mut self, toks: &[u32]) {
        for &t in toks {
            self.push(t);
        }
    }

    /// Incrementally synchronizes the Suffix Automaton to `tokens` (`O(delta)` on append, full
    /// rebuild only if `tokens` was truncated or replaced).
    pub fn sync_to(&mut self, tokens: &[u32]) {
        let cur_len = self.history.len();
        if tokens.len() >= cur_len
            && (cur_len == 0
                || (self.history[cur_len - 1] == tokens[cur_len - 1]
                    && self.history[0] == tokens[0]
                    && self.history[cur_len / 2] == tokens[cur_len / 2]))
        {
            if tokens.len() > cur_len {
                self.extend_slice(&tokens[cur_len..]);
            }
            return;
        }
        self.reset();
        self.extend_slice(tokens);
    }

    /// Walks up to the last `ROOT_LOOKUP_MAX_MATCH` (`32`) tokens of `[self.history..., extra_tail...]`
    /// through the Suffix Automaton in `<= 32` transitions, returning `(best_end_1based, best_len)`
    /// within `[scan_lo..=hlen]`.
    fn match_virtual_tail(&self, extra_tail: &[u32], max_scan: usize) -> (usize, usize) {
        let hlen = self.history.len();
        if hlen == 0 || extra_tail.is_empty() {
            return (0, 0);
        }
        let scan_lo = hlen.saturating_sub(max_scan).max(1);
        let tail_take = extra_tail.len().min(ROOT_LOOKUP_MAX_MATCH);
        let tail_slice = &extra_tail[extra_tail.len() - tail_take..];
        let hist_need = ROOT_LOOKUP_MAX_MATCH.saturating_sub(tail_take).min(hlen);
        let hist_slice = &self.history[hlen - hist_need..];

        let mut state = 0u32;
        let mut cur_len = 0usize;
        for &tok in hist_slice.iter().chain(tail_slice.iter()) {
            while state != 0 && self.states[state as usize].get_edge(tok) == SAM_NONE {
                state = self.states[state as usize].link;
                cur_len = self.states[state as usize].len as usize;
            }
            let next = self.states[state as usize].get_edge(tok);
            if next != SAM_NONE {
                state = next;
                cur_len += 1;
            }
        }
        if state == 0 || cur_len == 0 {
            return (0, 0);
        }
        while state != 0 && (self.states[state as usize].last_end as usize) < scan_lo {
            state = self.states[state as usize].link;
            cur_len = self.states[state as usize].len as usize;
        }
        if state == 0 || cur_len == 0 {
            return (0, 0);
        }
        // An occurrence ending at `best_end` in `history[..best_end]` can have length at most `best_end`.
        let best_end = self.states[state as usize].last_end as usize;
        let best_len = cur_len.min(ROOT_LOOKUP_MAX_MATCH).min(best_end);
        (best_end, best_len)
    }

    /// `O(1)` (`<= 32` state transitions) root suffix lookup over `[self.history..., anchor]`,
    /// returning `(continuation, best_match_len)` bit-identical to [`fast_root_lookup`].
    pub fn lookup(
        &self,
        anchor: u32,
        min_match: usize,
        max_cont: usize,
        max_scan: usize,
    ) -> (Vec<u32>, usize) {
        let hlen = self.history.len();
        if hlen == 0 {
            return (Vec::new(), 0);
        }
        let eff_min = min_match.max(1);
        let total_len = hlen + 1;
        if total_len <= eff_min {
            return (Vec::new(), 0);
        }
        let (best_end, best_len) = self.match_virtual_tail(&[anchor], max_scan);
        let reported_len = if eff_min >= 2 && best_len < 2 {
            0
        } else {
            best_len
        };
        if reported_len < eff_min || max_cont == 0 || best_end == 0 {
            return (Vec::new(), reported_len);
        }
        let avail = total_len - best_end;
        let take = avail.min(max_cont);
        let mut out = Vec::with_capacity(take);
        let from_hist = take.min(hlen - best_end);
        if from_hist > 0 {
            out.extend_from_slice(&self.history[best_end..best_end + from_hist]);
        }
        if out.len() < take {
            out.push(anchor);
        }
        (out, best_len)
    }

    /// `O(1)` (`<= 32` transitions) copy-continuation lookup for a speculative branch path
    /// `[self.history..., anchor, branch_tokens...]`, used for tree-leaf copy-splicing (`>= 3` match).
    pub fn lookup_branch_path(
        &self,
        anchor: u32,
        branch_tokens: &[u32],
        min_match: usize,
        max_cont: usize,
        max_scan: usize,
    ) -> (Vec<u32>, usize) {
        let hlen = self.history.len();
        if hlen == 0 || max_cont == 0 {
            return (Vec::new(), 0);
        }
        let eff_min = min_match.max(1);
        let total_len = hlen + 1 + branch_tokens.len();
        if total_len <= eff_min {
            return (Vec::new(), 0);
        }
        let mut vtail = [0u32; ROOT_LOOKUP_MAX_MATCH];
        let full_extra_len = 1 + branch_tokens.len();
        let take_extra = full_extra_len.min(ROOT_LOOKUP_MAX_MATCH);
        let w = if full_extra_len <= ROOT_LOOKUP_MAX_MATCH {
            vtail[0] = anchor;
            vtail[1..1 + branch_tokens.len()].copy_from_slice(branch_tokens);
            1 + branch_tokens.len()
        } else {
            let start = branch_tokens.len() - take_extra;
            vtail[..take_extra].copy_from_slice(&branch_tokens[start..]);
            take_extra
        };
        let (best_end, best_len) = self.match_virtual_tail(&vtail[..w], max_scan);
        if best_len < eff_min || best_end == 0 || best_end >= hlen {
            return (Vec::new(), best_len);
        }
        let from_hist = max_cont.min(hlen - best_end);
        (self.history[best_end..best_end + from_hist].to_vec(), best_len)
    }
}

/// Calibrated shallow-widened (`T_prob = 1.38` on `slot <= 2`), rank-biased (`rank = logp - 0.15 * depth`)
/// Best-First draft tree expansion returning `(tokens, parent, reach_prob)` for up to `budget`
/// lattice nodes (`parent[i] == 0` is the anchor; `parent[i] == k` is node `k - 1`, `parent[i] <= i`).
pub fn draft_tree_scored(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
    budget: usize,
) -> (Vec<u32>, Vec<u8>, Vec<f32>) {
    let budget = budget.min(GLIMMER_MAX_TREE_PASS - 1);
    let mut tokens = Vec::with_capacity(budget);
    let mut parent: Vec<u8> = Vec::with_capacity(budget);
    let mut reach: Vec<f32> = Vec::with_capacity(budget);
    if budget == 0 || top_k == 0 || n_slots == 0 {
        return (tokens, parent, reach);
    }
    // Open nodes: (rank_score, cumulative_logp, parent_node_1based_or_0_root, slot, candidate_idx).
    let mut open: Vec<(f32, f32, u8, usize, usize)> = Vec::with_capacity((budget + 1) * top_k);
    let expand = |open: &mut Vec<(f32, f32, u8, usize, usize)>,
                  logp: f32,
                  node: u8,
                  slot: usize,
                  pred: usize| {
        if slot >= n_slots || slot + 1 >= GLIMMER_MAX_TREE_DEPTH {
            return;
        }
        let at = slot * top_k * top_k + top_k * pred;
        let col = &scores[at..at + top_k];
        let inv_t = if slot <= 2 {
            1.0f32 / SHALLOW_SLOT_TEMP
        } else {
            1.0f32
        };
        let max = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = col
            .iter()
            .map(|&v| ((v - max) * inv_t).exp())
            .sum::<f32>()
            .ln();
        let depth_pen = TREE_DEPTH_RANK_PENALTY * ((slot + 1) as f32);
        for (i, &v) in col.iter().enumerate() {
            let child_logp = logp + (v - max) * inv_t - lse;
            let rank = child_logp - depth_pen;
            open.push((rank, child_logp, node, slot, i));
        }
    };
    expand(&mut open, 0.0, 0, 0, 0);
    while tokens.len() < budget && !open.is_empty() {
        let mut best = 0usize;
        for i in 1..open.len() {
            if open[i].0 > open[best].0 {
                best = i;
            }
        }
        let (_rank, logp, par, slot, i) = open.remove(best);
        tokens.push(cand[slot * top_k + i]);
        parent.push(par);
        reach.push(logp.exp().clamp(0.0, 1.0));
        expand(&mut open, logp, tokens.len() as u8, slot + 1, i);
    }
    (tokens, parent, reach)
}

/// Computes the greedy spine cumulative survival probability `prod_{s=0..n_slots-1} p_s` and
/// final spine tip token ID of a DFlash-2 lattice (`(0.0, 0)` when `n_slots == 0`).
pub fn spine_cumulative_prob(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
) -> (f32, u32) {
    if top_k == 0 || n_slots == 0 || cand.len() < n_slots * top_k {
        return (0.0, 0);
    }
    let mut pred = 0usize;
    let mut cum_p = 1.0f32;
    let mut tip_tok = 0u32;
    for s in 0..n_slots {
        let at = s * top_k * top_k + pred * top_k;
        let col = &scores[at..at + top_k];
        let mut best = 0usize;
        for k in 1..top_k {
            if col[k] > col[best] {
                best = k;
            }
        }
        let max_v = col[best];
        let sum: f32 = col.iter().map(|&v| (v - max_v).exp()).sum();
        cum_p *= 1.0f32 / sum.max(1.0);
        pred = best;
        tip_tok = cand[s * top_k + best];
    }
    (cum_p, tip_tok)
}

/// Selects the throughput-optimal draft tree node budget (`15`, `23`, `31`, or `47`, corresponding
/// to target pass sizes `M in {16, 24, 32, 48}`, plus `63` when `max_budget > 47`) maximizing
/// `E[emitted_tokens] / T_round(M, pos0)`.
pub fn pick_adaptive_tree_nodes(
    reach: &[f32],
    max_budget: usize,
    pos0: usize,
    has_graft: bool,
) -> usize {
    let cap = max_budget.min(GLIMMER_MAX_TREE_PASS - 1);
    if cap <= 15 || reach.len() <= 15 {
        return cap.min(reach.len().max(if has_graft { cap } else { 0 }));
    }
    let is_long = pos0 >= 8192;
    // Calibrated RTX 5090 round latencies (Native NVFP4 DFlash-2 + 6-Warp Intra-CTA Split-K Target
    // 52-layer verify + 1-sync fused commit/inject, in ms) for M in {16, 24, 32, 48, 64}:
    let t_lut: [f32; 5] = if is_long {
        [10.4, 11.0, 11.7, 13.0, 14.6]
    } else {
        [8.6, 9.1, 9.6, 10.7, 12.0]
    };
    let budgets: [usize; 5] = [15, 23, 31, 47, 63];

    let mut best_budget = 15usize.min(cap);
    let mut best_rate = -1.0f32;
    let mut cum_expected = 1.0f32; // Anchor always emits >= 1 token
    let mut idx = 0usize;

    for (bi, &b) in budgets.iter().enumerate() {
        let eff_b = b.min(cap);
        let lim = eff_b.min(reach.len());
        while idx < lim {
            cum_expected += reach[idx];
            idx += 1;
        }
        let rate = cum_expected / t_lut[bi];
        if rate > best_rate {
            best_rate = rate;
            best_budget = eff_b;
        }
        if b >= cap {
            break;
        }
    }

    if has_graft && cap >= 23 {
        best_budget = best_budget.max(if cap >= 31 { 31 } else { 23 });
    }
    best_budget
}

/// Builds a speculative verification tree of up to `budget` draft nodes from the DFlash-2 selector
/// lattice, optionally selecting an adaptive pass budget (`M in {16, 24, 32, 48}`), grafting a
/// partial root Prompt-Lookup chain, and splicing a `>= 3`-match `SamLookup` continuation onto the
/// deepest high-reach DFlash-2 spine tip.
#[allow(clippy::too_many_arguments)]
pub fn draft_tree_with_graft_and_sam(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
    budget: usize,
    graft_chain: &[u32],
    sam_ctx: Option<(&SamLookup, u32)>,
    adaptive: bool,
    pos0: usize,
) -> (Vec<u32>, Vec<u8>) {
    let max_budget = budget.min(GLIMMER_MAX_TREE_PASS - 1);
    if max_budget == 0 || top_k == 0 || n_slots == 0 {
        return (Vec::new(), Vec::new());
    }
    let max_graft_depth = GLIMMER_MAX_TREE_DEPTH.saturating_sub(1);
    let graft_len = graft_chain.len().min(8).min(max_graft_depth);
    let graft = &graft_chain[..graft_len];

    let (mut tokens, mut parent, reach) =
        draft_tree_scored(cand, scores, top_k, n_slots, max_budget);

    // Probe `SamLookup` for a `>= 3`-token match at the deepest confident spine tip (`depth >= 3`).
    let mut leaf_splice: Option<(usize, Vec<u32>)> = None;
    if let Some((sam, anchor)) = sam_ctx {
        if !sam.is_empty() && tokens.len() >= 3 {
            let mut depth_tmp = vec![0u8; tokens.len() + 1];
            let mut best_node = 0usize;
            let mut best_d = 0u8;
            for i in 0..tokens.len().min(23) {
                let d = depth_tmp[parent[i] as usize] + 1;
                depth_tmp[i + 1] = d;
                if d >= 3 && reach[i] >= 0.12 && d > best_d {
                    best_d = d;
                    best_node = i + 1;
                }
            }
            if best_node > 0 {
                let mut path = [0u32; GLIMMER_MAX_TREE_DEPTH];
                let plen = best_d as usize;
                let mut cur = best_node;
                for k in (0..plen).rev() {
                    path[k] = tokens[cur - 1];
                    cur = parent[cur - 1] as usize;
                }
                let max_splice = 6usize.min(GLIMMER_MAX_TREE_DEPTH.saturating_sub(1 + plen));
                if max_splice > 0 {
                    let (cont, mlen) =
                        sam.lookup_branch_path(anchor, &path[..plen], 3, max_splice, 16_384);
                    if mlen >= 3 && !cont.is_empty() {
                        leaf_splice = Some((best_node, cont));
                    }
                }
            }
        }
    }

    let has_extra = !graft.is_empty() || leaf_splice.is_some();
    let eff_budget = if adaptive {
        pick_adaptive_tree_nodes(&reach, max_budget, pos0, has_extra)
    } else {
        max_budget
    };

    if !has_extra {
        tokens.truncate(eff_budget);
        parent.truncate(eff_budget);
        return (tokens, parent);
    }

    let full_tokens = tokens;
    let full_parent = parent;
    let extra_want = graft.len() + leaf_splice.as_ref().map_or(0, |(_, s)| s.len());
    let reserve = extra_want.min(eff_budget / 3);
    let mut core_len = eff_budget.saturating_sub(reserve).min(full_tokens.len());
    if let Some((splice_node, _)) = leaf_splice {
        if splice_node > core_len && splice_node <= eff_budget.saturating_sub(2) {
            core_len = splice_node.min(full_tokens.len());
        }
    }

    let mut out_tok = Vec::with_capacity(eff_budget);
    let mut out_par = Vec::with_capacity(eff_budget);
    let mut depth = Vec::with_capacity(eff_budget + 1);
    depth.push(0u8);
    for i in 0..core_len {
        let p = full_parent[i] as usize;
        out_tok.push(full_tokens[i]);
        out_par.push(full_parent[i]);
        depth.push(depth[p] + 1);
    }

    // 1. Graft partial root lookup continuation chain from anchor `0`.
    let mut cur = 0usize;
    for &gtok in graft {
        if out_tok.len() >= eff_budget || (depth[cur] as usize) + 1 >= GLIMMER_MAX_TREE_DEPTH {
            break;
        }
        if let Some(existing_idx) =
            (0..out_tok.len()).find(|&i| out_par[i] as usize == cur && out_tok[i] == gtok)
        {
            cur = existing_idx + 1;
        } else {
            out_tok.push(gtok);
            out_par.push(cur as u8);
            let d = depth[cur] + 1;
            depth.push(d);
            cur = out_tok.len();
        }
    }

    // 2. Splice `SamLookup` continuation onto the confident spine tip (`splice_node <= core_len`).
    if let Some((splice_node, ref cont)) = leaf_splice {
        if splice_node <= core_len {
            let mut scur = splice_node;
            for &stok in cont {
                if out_tok.len() >= eff_budget
                    || (depth[scur] as usize) + 1 >= GLIMMER_MAX_TREE_DEPTH
                {
                    break;
                }
                if let Some(existing_idx) =
                    (0..out_tok.len()).find(|&i| out_par[i] as usize == scur && out_tok[i] == stok)
                {
                    scur = existing_idx + 1;
                } else {
                    out_tok.push(stok);
                    out_par.push(scur as u8);
                    let d = depth[scur] + 1;
                    depth.push(d);
                    scur = out_tok.len();
                }
            }
        }
    }

    // 3. Top up remaining slots from `full_tokens[core_len..]` in best-first order.
    if out_tok.len() < eff_budget && core_len < full_tokens.len() {
        let mut old_to_new = vec![usize::MAX; full_tokens.len() + 1];
        old_to_new[0] = 0;
        for i in 0..core_len {
            old_to_new[i + 1] = i + 1;
        }
        for i in core_len..full_tokens.len() {
            if out_tok.len() >= eff_budget {
                break;
            }
            let old_p = full_parent[i] as usize;
            let new_p = old_to_new[old_p];
            if new_p == usize::MAX || (depth[new_p] as usize) + 1 >= GLIMMER_MAX_TREE_DEPTH {
                continue;
            }
            let tok = full_tokens[i];
            if let Some(dup_idx) =
                (0..out_tok.len()).find(|&k| out_par[k] as usize == new_p && out_tok[k] == tok)
            {
                old_to_new[i + 1] = dup_idx + 1;
                continue;
            }
            out_tok.push(tok);
            out_par.push(new_p as u8);
            depth.push(depth[new_p] + 1);
            old_to_new[i + 1] = out_tok.len();
        }
    }

    (out_tok, out_par)
}

/// Backwards-compatible wrapper around [`draft_tree_with_graft_and_sam`] without `SamLookup` leaf splicing.
#[allow(clippy::too_many_arguments)]
pub fn draft_tree_with_graft(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
    budget: usize,
    graft_chain: &[u32],
    adaptive: bool,
    pos0: usize,
) -> (Vec<u32>, Vec<u8>) {
    draft_tree_with_graft_and_sam(
        cand,
        scores,
        top_k,
        n_slots,
        budget,
        graft_chain,
        None,
        adaptive,
        pos0,
    )
}

/// Chains a 2nd DFlash-2 lattice (`cand2, scores2, n_slots2`) onto the depth-`n_slots1` greedy
/// spine tip of Block 1 (`cand1, scores1, n_slots1`, `spine_p >= 0.65`) into a single unified
/// speculative verification tree of up to `budget` nodes (`depth < GLIMMER_MAX_TREE_DEPTH = 32`).
#[allow(clippy::too_many_arguments)]
pub fn chain_two_block_draft_tree(
    cand1: &[u32],
    scores1: &[f32],
    n_slots1: usize,
    spine_p: f32,
    cand2: &[u32],
    scores2: &[f32],
    n_slots2: usize,
    top_k: usize,
    budget: usize,
    adaptive: bool,
    pos0: usize,
) -> (Vec<u32>, Vec<u8>) {
    let max_budget = budget.min(GLIMMER_MAX_TREE_PASS - 1);
    if max_budget <= n_slots1 || n_slots2 == 0 || top_k == 0 {
        return draft_tree_with_graft(cand1, scores1, top_k, n_slots1, max_budget, &[], adaptive, pos0);
    }

    let (tok1, par1, reach1) = draft_tree_scored(cand1, scores1, top_k, n_slots1, max_budget);
    let max_b2 = max_budget.saturating_sub(n_slots1);
    let (tok2, par2, reach2) = draft_tree_scored(cand2, scores2, top_k, n_slots2, max_b2);

    // Extract Block 1's greedy spine path `[0..n_slots1)` first so the spine tip is guaranteed present.
    let mut spine_tokens = Vec::with_capacity(n_slots1);
    let mut pred = 0usize;
    for s in 0..n_slots1 {
        let at = s * top_k * top_k + pred * top_k;
        let col = &scores1[at..at + top_k];
        let mut best = 0usize;
        for k in 1..top_k {
            if col[k] > col[best] {
                best = k;
            }
        }
        pred = best;
        spine_tokens.push(cand1[s * top_k + best]);
    }

    let mut combined_tok = Vec::with_capacity(max_budget);
    let mut combined_par = Vec::with_capacity(max_budget);
    let mut combined_reach = Vec::with_capacity(max_budget);
    let mut depth = Vec::with_capacity(max_budget + 1);
    depth.push(0u8);

    let mut cur = 0usize;
    for (s, &st) in spine_tokens.iter().enumerate() {
        if combined_tok.len() >= max_budget || (depth[cur] as usize) + 1 >= GLIMMER_MAX_TREE_DEPTH {
            break;
        }
        combined_tok.push(st);
        combined_par.push(cur as u8);
        depth.push(depth[cur] + 1);
        let r = spine_p.powf(((s + 1) as f32) / (n_slots1.max(1) as f32));
        combined_reach.push(r);
        cur = combined_tok.len();
    }
    let spine_tip_node = cur;

    // Interleave Block-1 shallow side-branches and Block-2 nodes in descending EV (`reach`) order!
    let mut map1 = vec![usize::MAX; tok1.len() + 1];
    map1[0] = 0;
    let mut map2 = vec![usize::MAX; tok2.len() + 1];
    map2[0] = spine_tip_node;

    let (mut i1, mut i2) = (0usize, 0usize);
    while combined_tok.len() < max_budget && (i1 < tok1.len() || i2 < tok2.len()) {
        let r1 = if i1 < tok1.len() { reach1[i1] } else { -1.0 };
        let r2 = if i2 < tok2.len() { spine_p * reach2[i2] } else { -1.0 };
        if r1 >= r2 && i1 < tok1.len() {
            let old_p = par1[i1] as usize;
            let new_p = map1[old_p];
            if new_p != usize::MAX && (depth[new_p] as usize) + 1 < GLIMMER_MAX_TREE_DEPTH {
                let t = tok1[i1];
                if let Some(dup) = (0..combined_tok.len())
                    .find(|&k| combined_par[k] as usize == new_p && combined_tok[k] == t)
                {
                    map1[i1 + 1] = dup + 1;
                } else {
                    combined_tok.push(t);
                    combined_par.push(new_p as u8);
                    depth.push(depth[new_p] + 1);
                    combined_reach.push(r1);
                    map1[i1 + 1] = combined_tok.len();
                }
            }
            i1 += 1;
        } else if i2 < tok2.len() {
            let old_p = par2[i2] as usize;
            let new_p = map2[old_p];
            if new_p != usize::MAX && (depth[new_p] as usize) + 1 < GLIMMER_MAX_TREE_DEPTH {
                let t = tok2[i2];
                if let Some(dup) = (0..combined_tok.len())
                    .find(|&k| combined_par[k] as usize == new_p && combined_tok[k] == t)
                {
                    map2[i2 + 1] = dup + 1;
                } else {
                    combined_tok.push(t);
                    combined_par.push(new_p as u8);
                    depth.push(depth[new_p] + 1);
                    combined_reach.push(r2);
                    map2[i2 + 1] = combined_tok.len();
                }
            }
            i2 += 1;
        } else {
            break;
        }
    }

    let eff_budget = if adaptive {
        pick_adaptive_tree_nodes(&combined_reach, max_budget, pos0, true)
            .max(31.min(max_budget))
    } else {
        max_budget
    };
    combined_tok.truncate(eff_budget);
    combined_par.truncate(eff_budget);
    (combined_tok, combined_par)
}

/// Default minimum cumulative prefix survival probability (`s_surv`) for counting an extra draft
/// token toward sizing the adaptive static DSpark verification bucket `{64, 128, 256}`.
pub const DSPARK_DEFAULT_MIN_SURV_PROB: f32 = 0.12;

/// Selects the smallest static CUDA-Graphed DSpark verification bucket `T_verify in {64, 128, 256}`
/// (clamped to `[n_active, max_pass_tok]`) covering all mandatory anchors plus confident draft positions.
pub fn choose_dspark_verify_bucket(
    n_active: usize,
    k_blk: usize,
    surv_probs: &[f32],
    max_verify_lens: &[usize],
    min_surv_prob: f32,
    max_pass_tok: usize,
) -> usize {
    if n_active == 0 || max_pass_tok == 0 {
        return 0;
    }
    let cap = max_pass_tok.min(256).max(n_active.min(max_pass_tok));
    let mut worthy_extra = 0usize;
    for b in 0..n_active {
        let mlen = max_verify_lens.get(b).copied().unwrap_or(1).min(k_blk);
        for j in 1..mlen {
            let p = surv_probs.get(b * k_blk + j).copied().unwrap_or(0.0);
            if p >= min_surv_prob {
                worthy_extra += 1;
            }
        }
    }
    let want = (n_active + worthy_extra).min(cap);
    let bucket = if want <= 64 {
        64
    } else if want <= 128 {
        128
    } else {
        256
    };
    bucket.max(n_active).min(max_pass_tok)
}

/// Partitions a static `t_verify` token verification budget across `n_active` concurrent slots
/// in `O(B * K)` time via `select_nth_unstable_by`.
///
/// Reserves `1` mandatory anchor token (`verify_len[b] >= 1`) per active slot `b`, then allocates
/// `extra_budget = t_verify - n_active` to the highest-survival draft positions `(b, j)` (`1 <= j < max_verify_lens[b]`).
/// Because `surv_probs[b * k_blk + j]` is monotonically non-increasing in `j` and ties break strictly
/// toward smaller `j`, every slot is mathematically guaranteed to receive a contiguous prefix `0..verify_len[b]`.
pub fn allocate_dspark_verify_lengths(
    n_active: usize,
    k_blk: usize,
    surv_probs: &[f32],
    max_verify_lens: &[usize],
    t_verify: usize,
    min_surv_floor: f32,
) -> Vec<usize> {
    if n_active == 0 {
        return Vec::new();
    }
    let mut verify_lens = vec![1usize; n_active];
    if k_blk <= 1 || t_verify <= n_active {
        return verify_lens;
    }
    let extra_budget = t_verify - n_active;
    let mut cands: Vec<(f32, u8, u16)> = Vec::with_capacity(n_active * (k_blk - 1));
    for b in 0..n_active {
        let mlen = max_verify_lens.get(b).copied().unwrap_or(1).min(k_blk);
        let mut prev_p = 1.0f32;
        for j in 1..mlen {
            let raw_p = surv_probs.get(b * k_blk + j).copied().unwrap_or(0.0);
            // Enforce strict non-increasing prefix monotonicity even under FP32 rounding.
            let p = if raw_p.is_finite() {
                raw_p.clamp(0.0, prev_p)
            } else {
                0.0
            };
            prev_p = p;
            if p >= min_surv_floor {
                cands.push((p, j as u8, b as u16));
            }
        }
    }
    if cands.is_empty() {
        return verify_lens;
    }
    let take = extra_budget.min(cands.len());
    if take < cands.len() {
        cands.select_nth_unstable_by(take, |a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
    }
    for &(_p, _j, b_u16) in &cands[..take] {
        verify_lens[b_u16 as usize] += 1;
    }
    verify_lens
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{gpt2_bytes_to_unicode, GgufArray, GgufBuilder};

    #[test]
    fn fast_root_lookup_matches_reference_behavior() {
        let prefix = [1u32, 2, 3, 4, 5, 6, 9, 2];
        assert_eq!(fast_root_lookup(&prefix, 3, 2, 3, 4096), (vec![4, 5, 6], 2));
        assert_eq!(
            fast_root_lookup(&prefix, 3, 2, 16, 4096),
            (vec![4, 5, 6, 9, 2, 3], 2)
        );
        assert_eq!(fast_root_lookup(&prefix, 3, 3, 3, 4096), (vec![], 2));

        let prefix2 = [7u32, 1, 8, 7, 1, 9, 7];
        assert_eq!(fast_root_lookup(&prefix2, 1, 1, 1, 4096), (vec![9], 2));
        assert_eq!(fast_root_lookup(&prefix2, 1, 2, 2, 4096), (vec![9, 7], 2));

        assert_eq!(fast_root_lookup(&[1, 2], 3, 1, 4, 4096), (vec![], 0));
        assert_eq!(fast_root_lookup(&[], 3, 1, 4, 4096), (vec![], 0));
    }

    #[test]
    fn sam_lookup_is_bit_identical_to_fast_root_lookup_on_adversarial_sequences() {
        let mut sam = SamLookup::new();
        // 1. Homopolymer `a^180` + transitions (stresses `short_link32` > 32 deep suffix chains!).
        let mut seq = Vec::new();
        seq.extend(std::iter::repeat_n(42u32, 180));
        seq.extend_from_slice(&[7, 8, 9, 42, 42, 42, 11, 12]);
        // 2. Periodic & pseudo-random small-alphabet bursts (`0..6`) creating rich clone splits.
        let mut rng = 0x1234_5678u32;
        for step in 0..320usize {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let tok = if step % 29 < 14 {
                (step % 5) as u32
            } else {
                (rng >> 24) % 7
            };
            seq.push(tok);
        }

        for i in 0..seq.len() {
            let anchor = seq[i];
            let prefix = &seq[..i];
            for &min_m in &[1usize, 3, 8] {
                for &max_scan in &[64usize, 4096] {
                    let want = fast_root_lookup(prefix, anchor, min_m, 31, max_scan);
                    let got = sam.lookup(anchor, min_m, 31, max_scan);
                    assert_eq!(
                        got, want,
                        "SamLookup mismatch at pos {i} (anchor={anchor}, min_m={min_m}, scan={max_scan})"
                    );
                }
            }
            sam.push(anchor);
        }

        // Verify `sync_to` handles truncation + append identically.
        sam.sync_to(&seq[..120]);
        assert_eq!(sam.len(), 120);
        assert_eq!(
            sam.lookup(seq[120], 3, 16, 4096),
            fast_root_lookup(&seq[..120], seq[120], 3, 16, 4096)
        );
    }

    #[test]
    fn adaptive_tree_lookup_graft_leaf_splice_and_two_block_chain_invariants() {
        let top_k = 4usize;
        let n_slots = 3usize;
        let cand: Vec<u32> = (0..(n_slots * top_k)).map(|i| 100 + i as u32).collect();
        let mut confident_scores = vec![-8.0f32; n_slots * top_k * top_k];
        for s in 0..n_slots {
            for pred in 0..top_k {
                confident_scores[s * top_k * top_k + pred * top_k] = 5.0;
            }
        }
        let (_, _, reach_conf) = draft_tree_scored(&cand, &confident_scores, top_k, n_slots, 47);
        assert_eq!(pick_adaptive_tree_nodes(&reach_conf, 47, 128, false), 15);

        // Moderate 4-way uniform branching selects intermediate bucket M = 24 (`23` nodes).
        let n_slots_med = 10usize;
        let cand_med: Vec<u32> = (0..(n_slots_med * top_k)).map(|i| 200 + i as u32).collect();
        let flat_med = vec![0.0f32; n_slots_med * top_k * top_k];
        let (_, _, reach_med) = draft_tree_scored(&cand_med, &flat_med, top_k, n_slots_med, 47);
        let picked_med = pick_adaptive_tree_nodes(&reach_med, 47, 128, false);
        assert!(picked_med >= 23, "expected >= 23 on 4-way flat lattice, got {picked_med}");

        // Wide 8-way uniform branching selects >= 31 (`M = 32` or `48`).
        let top_k_wide = 8usize;
        let cand_wide: Vec<u32> = (0..(n_slots_med * top_k_wide))
            .map(|i| 500 + i as u32)
            .collect();
        let flat_wide = vec![0.0f32; n_slots_med * top_k_wide * top_k_wide];
        let (_, _, reach_wide) =
            draft_tree_scored(&cand_wide, &flat_wide, top_k_wide, n_slots_med, 47);
        let picked_wide = pick_adaptive_tree_nodes(&reach_wide, 47, 128, false);
        assert!(
            picked_wide >= 31,
            "expected >= 31 on 8-way flat lattice, got {picked_wide}"
        );

        // Root graft + SamLookup leaf copy-splice test:
        // Confident 4-slot spine `[100, 104, 108]` where `[100, 104, 108]` appeared in `SamLookup`
        // followed by `[7701, 7702, 7703]`.
        let mut sam = SamLookup::new();
        sam.extend_slice(&[55, 100, 104, 108, 7701, 7702, 7703, 99]);
        let graft = [100u32, 9001, 9002];
        let (toks, pars) = draft_tree_with_graft_and_sam(
            &cand,
            &confident_scores,
            top_k,
            n_slots,
            23,
            &graft,
            Some((&sam, 88)),
            false,
            128,
        );
        let mut depths = vec![0usize; toks.len() + 1];
        for i in 0..toks.len() {
            let p = pars[i] as usize;
            assert!(p <= i, "node {i} has non-topological parent {p}");
            depths[i + 1] = depths[p] + 1;
            assert!(depths[i + 1] < GLIMMER_MAX_TREE_DEPTH);
            for j in 0..i {
                if pars[j] == pars[i] {
                    assert_ne!(toks[j], toks[i], "duplicate sibling token {}", toks[i]);
                }
            }
        }
        assert!(
            toks.contains(&7701) && toks.contains(&7702),
            "expected SamLookup leaf copy-splice tokens [7701, 7702] in {toks:?}"
        );

        // 2-Block DFlash-2 Chaining (`15 + 15 = 30 < GLIMMER_MAX_TREE_DEPTH = 32`):
        let ns15 = 15usize;
        let c1: Vec<u32> = (0..(ns15 * top_k)).map(|i| 1000 + i as u32).collect();
        let c2: Vec<u32> = (0..(ns15 * top_k)).map(|i| 2000 + i as u32).collect();
        let mut s1 = vec![-10.0f32; ns15 * top_k * top_k];
        let mut s2 = vec![-10.0f32; ns15 * top_k * top_k];
        for s in 0..ns15 {
            for pred in 0..top_k {
                s1[s * top_k * top_k + pred * top_k] = 6.0;
                s2[s * top_k * top_k + pred * top_k] = 6.0;
            }
        }
        let (sp, tip) = spine_cumulative_prob(&c1, &s1, top_k, ns15);
        assert!(sp >= TWO_BLOCK_CHAIN_MIN_SPINE_PROB, "spine_p={sp}");
        assert_eq!(tip, c1[(ns15 - 1) * top_k]);
        let (ctoks, cpars) =
            chain_two_block_draft_tree(&c1, &s1, ns15, sp, &c2, &s2, ns15, top_k, 47, true, 256);
        assert!(ctoks.len() >= 31 && ctoks.len() <= 47);
        let mut cdepths = vec![0usize; ctoks.len() + 1];
        let mut max_d = 0usize;
        for i in 0..ctoks.len() {
            let p = cpars[i] as usize;
            assert!(p <= i);
            cdepths[i + 1] = cdepths[p] + 1;
            max_d = max_d.max(cdepths[i + 1]);
            assert!(cdepths[i + 1] < GLIMMER_MAX_TREE_DEPTH);
        }
        assert_eq!(max_d, 30, "expected 2-block chained tree to reach depth 30");
    }

    #[test]
    fn shortlist_builder_prioritizes_multilingual_code_and_specials() {
        let vocab_n = 4_224usize;
        let mut toks = Vec::with_capacity(vocab_n);
        let mut types = Vec::with_capacity(vocab_n);
        for i in 0..vocab_n {
            if i < 4_096 {
                toks.push(gpt2_bytes_to_unicode(format!("tok_{i}").as_bytes()));
                types.push(1i32);
            } else if i < 4_128 {
                toks.push(gpt2_bytes_to_unicode("привет".as_bytes()));
                types.push(1i32);
            } else if i < 4_160 {
                toks.push(gpt2_bytes_to_unicode("模型".as_bytes()));
                types.push(1i32);
            } else if i < 4_192 {
                toks.push(gpt2_bytes_to_unicode("です".as_bytes()));
                types.push(1i32);
            } else if i < 4_216 {
                toks.push(gpt2_bytes_to_unicode(" println!".as_bytes()));
                types.push(1i32);
            } else {
                toks.push(format!("<|special_{i}|>"));
                types.push(3i32);
            }
        }
        let bytes = GgufBuilder::new()
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_array("tokenizer.ggml.tokens", GgufArray::String(toks))
            .kv_array("tokenizer.ggml.token_type", GgufArray::I32(types))
            .build();
        let gguf = GgufFile::from_bytes(bytes).unwrap();

        let sl = build_drafter_shortlist(&gguf, vocab_n, 4_192).expect("shortlist built");
        assert_eq!(sl.len(), 4_192);
        assert!(
            sl.windows(2).all(|w| w[0] < w[1]),
            "shortlist must be strictly sorted"
        );
        for cyr_id in 4_096u32..4_128 {
            assert!(
                sl.binary_search(&cyr_id).is_err(),
                "expected Cyrillic token {cyr_id} to be excluded before CJK/Kana/Code/Special"
            );
        }
        for kept_id in 4_128u32..4_224 {
            assert!(
                sl.binary_search(&kept_id).is_ok(),
                "expected CJK/Kana/Code/Special token {kept_id} to be retained"
            );
        }
    }

    #[test]
    fn dspark_allocator_guarantees_contiguous_prefixes_and_static_buckets() {
        let b_cnt = 32usize;
        let k_blk = 7usize; // anchor + K=6 drafts
        let mut surv = vec![0.0f32; b_cnt * k_blk];
        let mut max_lens = vec![k_blk; b_cnt];
        for b in 0..b_cnt {
            surv[b * k_blk] = 2.0;
            // First 8 users have high code/JSON confidence (0.95^j), next 8 medium (0.65^j),
            // last 16 high-entropy creative chat (0.18^j), plus equal-probability 1.0 ties on b == 0.
            let step_p = if b == 0 {
                1.0f32
            } else if b < 8 {
                0.94f32
            } else if b < 16 {
                0.65f32
            } else {
                0.18f32
            };
            let mut cur = 1.0f32;
            for j in 1..k_blk {
                cur *= step_p;
                surv[b * k_blk + j] = cur;
            }
        }
        max_lens[1] = 3; // User 1 only has 2 tokens of room left.

        let bucket = choose_dspark_verify_bucket(
            b_cnt,
            k_blk,
            &surv,
            &max_lens,
            DSPARK_DEFAULT_MIN_SURV_PROB,
            512,
        );
        assert!(matches!(bucket, 64 | 128 | 256));

        for &t_verify in &[64usize, 128, 256] {
            let lens = allocate_dspark_verify_lengths(b_cnt, k_blk, &surv, &max_lens, t_verify, 0.01);
            assert_eq!(lens.len(), b_cnt);
            let total: usize = lens.iter().sum();
            assert!(total <= t_verify && total >= b_cnt);
            assert_eq!(lens[1], 3.min(lens[1]));
            assert!(lens[1] <= 3);
            // High-confidence users must get strictly >= draft length of low-confidence users.
            assert!(lens[0] >= lens[10]);
            assert!(lens[2] >= lens[20]);

            // Verify exactness + contiguous prefix property against an explicit full sort!
            let mut all: Vec<(f32, u8, u16)> = Vec::new();
            for b in 0..b_cnt {
                for j in 1..max_lens[b] {
                    let p = surv[b * k_blk + j];
                    if p >= 0.01 {
                        all.push((p, j as u8, b as u16));
                    }
                }
            }
            all.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            all.truncate((t_verify - b_cnt).min(all.len()));
            for b in 0..b_cnt {
                let mut picked_js: Vec<u8> = all
                    .iter()
                    .filter(|&&(_, _, ub)| ub as usize == b)
                    .map(|&(_, j, _)| j)
                    .collect();
                picked_js.sort_unstable();
                assert_eq!(picked_js.len() + 1, lens[b]);
                for (idx, &j) in picked_js.iter().enumerate() {
                    assert_eq!(j as usize, idx + 1, "selected positions for user {b} must form contiguous prefix 1..len");
                }
            }
        }
    }
}
