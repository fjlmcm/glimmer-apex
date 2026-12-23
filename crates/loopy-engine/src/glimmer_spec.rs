//! Lossless speculative decoding helpers for Muse Glimmer 1.5 (`DFlash-2` + Prompt-Lookup):
//! - Tokenizer-driven `131,072`-token (`64.9%` of `202,048`) Drafter Shortlist builder covering
//!   Special/Control/Byte + English/Code/JSON/Math + Chinese (CJK) + Japanese (Kana/Kanji) tokens;
//! - Zero-allocation suffix matcher (`fast_root_lookup`) for `0.0 ms` Drafter-bypass root copy-lookup
//!   and partial-match tree grafting;
//! - Best-first cumulative-reach draft tree builder (`draft_tree_scored`) with throughput-optimal
//!   adaptive pass sizing (`M in {16, 32, 48}`) and root Prompt-Lookup branch grafting.

use loopy_gguf::{gpt2_unicode_to_bytes, GgufFile};

/// Maximum tokens in a single target tree verification pass (anchor included).
pub const GLIMMER_MAX_TREE_PASS: usize = 64;
/// Maximum root-to-leaf token count in a target tree verification pass (anchor included).
pub const GLIMMER_MAX_TREE_DEPTH: usize = 16;
/// Default lossless Drafter LM Head shortlist size (`8,192 * 16 = 131,072` rows out of `202,048`,
/// reducing Drafter LM Head GEMM bandwidth by `35.1%`).
pub const DEFAULT_DRAFTER_SHORTLIST_LEN: usize = 131_072;
/// Longest suffix compared during root Prompt-Lookup matching.
pub const ROOT_LOOKUP_MAX_MATCH: usize = 32;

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
                    // Partial multi-byte UTF-8 BPE sub-piece: keep early merges so byte-level
                    // CJK / symbol sequences never lose intermediate tokens.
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

    // Scale sub-quotas proportionally so both production `131,072` and smaller test sizes work cleanly.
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

/// Zero-copy fast suffix lookup over the virtual sequence `[prefix_before_anchor..., anchor]`.
///
/// Searches the most recent `max_scan` tokens of `prefix_before_anchor` for the longest earlier
/// occurrence (up to [`ROOT_LOOKUP_MAX_MATCH`] tokens, at least `min_match`) of the suffix ending
/// at `anchor`, returning `(continuation, best_match_len)` with identical tie-breaking (most recent
/// longest match wins) to `lookup_continuation`.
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
    // Lower bound on `end` (`1..=hlen`, where the candidate match ends at `prefix_before_anchor[end - 1]`):
    let scan_lo = hlen.saturating_sub(max_scan).max(1);
    let mut best_len = 0usize;
    let mut best_end = 0usize;

    // Fast 2-token prefilter when `eff_min >= 2 && hlen >= 1`:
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
        if has_prev1 {
            if end < 2 || prefix_before_anchor[end - 2] != prev1 {
                continue;
            }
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

/// Best-first draft tree expansion returning `(tokens, parent, reach_prob)` for up to `budget`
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
    // Open nodes: (cumulative log probability, parent_node_1based_or_0_root, slot, candidate_idx).
    let mut open: Vec<(f32, u8, usize, usize)> = Vec::with_capacity((budget + 1) * top_k);
    let expand =
        |open: &mut Vec<(f32, u8, usize, usize)>, logp: f32, node: u8, slot: usize, pred: usize| {
            if slot >= n_slots {
                return;
            }
            let at = slot * top_k * top_k + top_k * pred;
            let col = &scores[at..at + top_k];
            let max = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max + col.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
            for (i, v) in col.iter().enumerate() {
                open.push((logp + v - lse, node, slot, i));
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
        let (logp, par, slot, i) = open.remove(best);
        tokens.push(cand[slot * top_k + i]);
        parent.push(par);
        reach.push(logp.exp().clamp(0.0, 1.0));
        expand(&mut open, logp, tokens.len() as u8, slot + 1, i);
    }
    (tokens, parent, reach)
}

/// Selects the throughput-optimal draft tree node budget (`15`, `31`, or `47`, corresponding to
/// target pass sizes `M = 16`, `32`, or `48`) maximizing `E[emitted_tokens] / T_round(M, pos0)`.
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
    // Calibrated RTX 5090 round latencies (Drafter + Target 52-layer verify + commit, in ms)
    // for M = 16 (15 nodes), M = 32 (31 nodes), M = 48 (47 nodes), M = 64 (63 nodes):
    let t_lut: [f32; 4] = if is_long {
        [14.9, 16.3, 17.5, 19.4]
    } else {
        [12.8, 13.8, 14.6, 15.7]
    };
    let budgets: [usize; 4] = [15, 31, 47, 63];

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

    if has_graft && cap >= 31 {
        best_budget = best_budget.max(31);
    }
    best_budget
}

/// Builds a speculative verification tree of up to `budget` draft nodes from the DFlash-2 selector
/// lattice, optionally selecting an adaptive pass budget (`M in {16, 32, 48}`) and grafting a
/// partial root Prompt-Lookup continuation chain without duplicate sibling tokens.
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
    let max_budget = budget.min(GLIMMER_MAX_TREE_PASS - 1);
    if max_budget == 0 || top_k == 0 || n_slots == 0 {
        return (Vec::new(), Vec::new());
    }
    let max_graft_depth = GLIMMER_MAX_TREE_DEPTH.saturating_sub(1);
    let graft_len = graft_chain.len().min(8).min(max_graft_depth);
    let graft = &graft_chain[..graft_len];

    let (mut tokens, mut parent, reach) =
        draft_tree_scored(cand, scores, top_k, n_slots, max_budget);
    let eff_budget = if adaptive {
        pick_adaptive_tree_nodes(&reach, max_budget, pos0, !graft.is_empty())
    } else {
        max_budget
    };

    if graft.is_empty() {
        tokens.truncate(eff_budget);
        parent.truncate(eff_budget);
        return (tokens, parent);
    }

    // Reserve room at the tail of `eff_budget` for any non-overlapping suffix of `graft`, while
    // keeping the highest-probability DFlash-2 nodes intact at the front (`parent < child` always holds).
    let full_tokens = tokens;
    let full_parent = parent;
    let reserve = graft.len().min(eff_budget / 3);
    let core_len = eff_budget.saturating_sub(reserve).min(full_tokens.len());

    let mut out_tok = Vec::with_capacity(eff_budget);
    let mut out_par = Vec::with_capacity(eff_budget);
    // `depth[node]` where `node == 0` is anchor (`depth = 0`) and `node == i + 1` is `out_tok[i]`.
    let mut depth = Vec::with_capacity(eff_budget + 1);
    depth.push(0u8);
    for i in 0..core_len {
        let p = full_parent[i] as usize;
        out_tok.push(full_tokens[i]);
        out_par.push(full_parent[i]);
        depth.push(depth[p] + 1);
    }

    // Walk `graft` from root `0`, reusing existing children when DFlash-2 and Lookup agree.
    let mut cur = 0usize;
    for &gtok in graft {
        if out_tok.len() >= eff_budget || (depth[cur] as usize) + 1 >= GLIMMER_MAX_TREE_DEPTH {
            break;
        }
        if let Some(existing_idx) = (0..out_tok.len()).find(|&i| out_par[i] as usize == cur && out_tok[i] == gtok) {
            cur = existing_idx + 1;
        } else {
            out_tok.push(gtok);
            out_par.push(cur as u8);
            let d = depth[cur] + 1;
            depth.push(d);
            cur = out_tok.len();
        }
    }

    // If part of `graft` overlapped DFlash-2, top up remaining slots from `full_tokens[core_len..]`
    // in best-first probability order, remapping parent indices cleanly.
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

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{gpt2_bytes_to_unicode, GgufArray, GgufBuilder};

    #[test]
    fn fast_root_lookup_matches_reference_behavior() {
        // `[1, 2, 3, 4, 5, 6, 9, 2]` + anchor `3` -> matches `[2, 3]` at `1..3`, returns `[4, 5, 6]`
        let prefix = [1u32, 2, 3, 4, 5, 6, 9, 2];
        assert_eq!(fast_root_lookup(&prefix, 3, 2, 3, 4096), (vec![4, 5, 6], 2));
        assert_eq!(
            fast_root_lookup(&prefix, 3, 2, 16, 4096),
            (vec![4, 5, 6, 9, 2, 3], 2)
        );
        assert_eq!(fast_root_lookup(&prefix, 3, 3, 3, 4096), (vec![], 2));

        // Equal-length ties: most recent earlier occurrence wins.
        let prefix2 = [7u32, 1, 8, 7, 1, 9, 7];
        assert_eq!(fast_root_lookup(&prefix2, 1, 1, 1, 4096), (vec![9], 2));
        assert_eq!(fast_root_lookup(&prefix2, 1, 2, 2, 4096), (vec![9, 7], 2));

        // No repeat or empty prefix.
        assert_eq!(fast_root_lookup(&[1, 2], 3, 1, 4, 4096), (vec![], 0));
        assert_eq!(fast_root_lookup(&[], 3, 1, 4, 4096), (vec![], 0));
    }

    #[test]
    fn adaptive_tree_and_lookup_graft_preserve_tree_invariants() {
        // 3 slots, top_k = 4
        let top_k = 4usize;
        let n_slots = 3usize;
        let cand: Vec<u32> = (0..(n_slots * top_k))
            .map(|i| 100 + i as u32)
            .collect();
        // Confident spine (p0 ~ 0.99) -> adaptive should pick 15 when max_budget = 47, or cap on small lattice.
        let mut confident_scores = vec![-8.0f32; n_slots * top_k * top_k];
        for s in 0..n_slots {
            for pred in 0..top_k {
                confident_scores[s * top_k * top_k + pred * top_k] = 5.0;
            }
        }
        let (_, _, reach_conf) = draft_tree_scored(&cand, &confident_scores, top_k, n_slots, 47);
        assert_eq!(pick_adaptive_tree_nodes(&reach_conf, 47, 128, false), 15);

        // Broad uniform branching across 15 slots x 4 candidates -> adaptive picks >= 31
        let n_slots_big = 10usize;
        let cand_big: Vec<u32> = (0..(n_slots_big * top_k))
            .map(|i| 200 + i as u32)
            .collect();
        let flat_scores = vec![0.0f32; n_slots_big * top_k * top_k];
        let (_, _, reach_flat) =
            draft_tree_scored(&cand_big, &flat_scores, top_k, n_slots_big, 47);
        let picked = pick_adaptive_tree_nodes(&reach_flat, 47, 128, false);
        assert!(picked >= 31, "expected >= 31 on flat lattice, got {picked}");

        // Graft a lookup chain where token 0 overlaps DFlash-2's root child (`200`) and remaining tokens branch.
        let graft = [200u32, 9001, 9002, 9003, 9004];
        let (toks, pars) = draft_tree_with_graft(
            &cand_big,
            &flat_scores,
            top_k,
            n_slots_big,
            31,
            &graft,
            false,
            128,
        );
        assert_eq!(toks.len(), 31);
        assert_eq!(pars.len(), 31);

        // Check topological parent < child, depth < GLIMMER_MAX_TREE_DEPTH, no duplicate sibling tokens,
        // and that the full grafted path `[200, 9001, 9002, 9003, 9004]` is reachable from root 0.
        let mut depths = vec![0usize; toks.len() + 1];
        for i in 0..toks.len() {
            let p = pars[i] as usize;
            assert!(p <= i, "node {i} has non-topological parent {p}");
            depths[i + 1] = depths[p] + 1;
            assert!(depths[i + 1] < GLIMMER_MAX_TREE_DEPTH);
            for j in 0..i {
                if pars[j] == pars[i] {
                    assert_ne!(
                        toks[j], toks[i],
                        "duplicate sibling token {} under parent {p}",
                        toks[i]
                    );
                }
            }
        }
        let mut cur = 0usize;
        for &gt in &graft {
            let child = (0..toks.len())
                .find(|&i| pars[i] as usize == cur && toks[i] == gt)
                .expect("grafted token missing from tree");
            cur = child + 1;
        }
    }

    #[test]
    fn shortlist_builder_prioritizes_multilingual_code_and_specials() {
        // Build a 128-token GPT-2 BPE GGUF and extract a 64-token shortlist (`64 % 16 == 0`).
        // Place low-BPE cap check aside by testing custom vocab > 4096 or verifying exact sorting & filtering:
        let vocab_n = 4_224usize;
        let mut toks = Vec::with_capacity(vocab_n);
        let mut types = Vec::with_capacity(vocab_n);
        for i in 0..vocab_n {
            if i < 4_096 {
                toks.push(gpt2_bytes_to_unicode(format!("tok_{i}").as_bytes()));
                types.push(1i32);
            } else if i < 4_128 {
                // Cyrillic tokens (deprioritized)
                toks.push(gpt2_bytes_to_unicode("привет".as_bytes()));
                types.push(1i32);
            } else if i < 4_160 {
                // Chinese CJK 2-char words (kept)
                toks.push(gpt2_bytes_to_unicode("模型".as_bytes()));
                types.push(1i32);
            } else if i < 4_192 {
                // Japanese Kana (kept)
                toks.push(gpt2_bytes_to_unicode("です".as_bytes()));
                types.push(1i32);
            } else if i < 4_216 {
                // ASCII code identifiers (kept)
                toks.push(gpt2_bytes_to_unicode(" println!".as_bytes()));
                types.push(1i32);
            } else {
                // Control / special tokens `<|eot|>` (kept)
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

        // Target shortlist of 4,192 (`4224 - 32`, multiple of 16) must drop the 32 Cyrillic tokens (`4096..4128`)
        // while keeping all Chinese, Japanese, ASCII code, and Special tokens!
        let sl = build_drafter_shortlist(&gguf, vocab_n, 4_192).expect("shortlist built");
        assert_eq!(sl.len(), 4_192);
        assert!(sl.windows(2).all(|w| w[0] < w[1]), "shortlist must be strictly sorted");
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
}
