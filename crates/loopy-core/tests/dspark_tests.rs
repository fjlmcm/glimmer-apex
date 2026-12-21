//! DSpark drafter config, CPU reference and CPU speculative loop tests.
//!
//! `StraightDrafter` below is a second implementation of the drafter. It shares no code with
//! `CpuDSparkDrafter`: it reads hyperparameters straight from the metadata, dequantizes every
//! tensor to dense f64, keeps the context as plain feature rows and recomputes the context K/V
//! of every position on each draft, with the sliding-window mask written out as its own
//! inequality.

use std::sync::Arc;
use std::time::Instant;

use loopy_core::{
    generate_greedy_dspark, generate_greedy_dspark_with, CpuDSparkDrafter, CpuInkling2Model,
    DSparkConfig,
};
use loopy_gguf::{
    build_mini_dspark_gguf, build_mini_inkling2_gguf, GgufFile, MiniDSparkSpec, MiniInkling2Spec,
};

fn open_target() -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_inkling2_gguf(&MiniInkling2Spec::default())).unwrap())
}

fn open_drafter(spec: &MiniDSparkSpec) -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_dspark_gguf(spec)).unwrap())
}

fn test_tokens(n: usize, vocab: usize, seed: u32) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) % vocab as u32
        })
        .collect()
}

fn rand_vec(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------

#[test]
fn mini_config_parses_and_fits_target() {
    let spec = MiniDSparkSpec::default();
    let g = open_drafter(&spec);
    let cfg = DSparkConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_layers, 3);
    assert_eq!(cfg.hidden_size, 64);
    assert_eq!(cfg.ff_dim, 128);
    assert_eq!((cfg.n_heads, cfg.n_kv_heads, cfg.head_dim), (4, 2, 16));
    assert_eq!(cfg.block_size, 8);
    assert_eq!(cfg.max_draft(), 7);
    assert_eq!(cfg.target_layers, vec![1, 6, 11, 16]);
    assert_eq!(cfg.markov_rank, 8);
    assert_eq!(cfg.vocab_size, 300);
    assert_eq!(cfg.sliding_window, 6);
    assert_eq!(cfg.layer_is_swa, vec![true, false, true]);
    assert_eq!(cfg.joint_dim(), 2 * 8 + 2 * 64);
    assert_eq!(cfg.final_logit_softcap, 30.0);
    assert!((cfg.attn_scale - 0.25).abs() < 1e-7);

    let target = open_target();
    let tcfg = loopy_core::Inkling2Config::from_gguf(&target).unwrap();
    assert_eq!(tcfg.n_visits(), 16);
    cfg.check_target(&tcfg).unwrap();

    // Window: anchor 10 sees context keys 5..=9 on sliding layers, all keys on layer 1.
    assert!(cfg.key_masked(0, 10, 4));
    assert!(!cfg.key_masked(0, 10, 5));
    assert!(!cfg.key_masked(1, 10, 0));
    assert!(cfg.key_masked(2, 10, 0));

    // A target that is too narrow is rejected.
    let mut bad = spec.clone();
    bad.target_layers = vec![1, 6, 11, 17];
    let cfg_bad = DSparkConfig::from_gguf(&open_drafter(&bad)).unwrap();
    assert!(cfg_bad.check_target(&tcfg).is_err());
    // The target is not a drafter.
    assert!(DSparkConfig::from_gguf(&target).is_err());
}

/// Parses the real drafter header when it is on disk.
#[test]
fn real_config_parses_when_present() {
    let path = std::env::var("LOOPY_INKLING2_DSPARK_GGUF").unwrap_or_else(|_| {
        format!(
            "{}/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipping: {path} not found");
        return;
    }
    let g = GgufFile::open(&path).unwrap();
    let cfg = DSparkConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_layers, 3);
    assert_eq!(cfg.hidden_size, 2304);
    assert_eq!(cfg.ff_dim, 9216);
    assert_eq!(
        (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim),
        (24, 8, 128, 128)
    );
    assert_eq!(cfg.rope_theta, 1.0e6);
    assert_eq!(cfg.sliding_window, 1025);
    assert_eq!(cfg.layer_is_swa, vec![true, false, true]);
    assert_eq!(cfg.block_size, 8);
    assert_eq!(cfg.target_layers, vec![5, 23, 41, 48]);
    assert_eq!(cfg.markov_rank, 256);
    assert_eq!(cfg.vocab_size, 200_058);
    assert_eq!(cfg.joint_dim(), 5120);
    assert_eq!(cfg.final_logit_softcap, 30.0);
    assert_eq!(cfg.eos_token_id, Some(200_006));
    assert_eq!(cfg.mask_token_id, 0);
}

// ---------------------------------------------------------------------------------------------
// Independent straight-line drafter
// ---------------------------------------------------------------------------------------------

struct Dense {
    g: Arc<GgufFile>,
}

impl Dense {
    fn get(&self, name: &str) -> Vec<f64> {
        self.g
            .dequantize_tensor(name)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .into_iter()
            .map(|x| x as f64)
            .collect()
    }

    /// `[cols, rows]` tensor times `x`, first `n_rows` rows.
    fn mm(&self, name: &str, x: &[f64], n_rows: usize) -> Vec<f64> {
        let w = self.get(name);
        let cols = x.len();
        (0..n_rows)
            .map(|r| {
                w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x)
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect()
    }

    fn row(&self, name: &str, r: usize, cols: usize) -> Vec<f64> {
        self.get(name)[r * cols..(r + 1) * cols].to_vec()
    }
}

fn rms(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * s * b).collect()
}

fn rope(head: &mut [f64], pos: usize, theta: f64) {
    let n = head.len();
    let half = n / 2;
    for i in 0..half {
        let freq = theta.powf(-2.0 * i as f64 / n as f64);
        let (s, c) = (pos as f64 * freq).sin_cos();
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

struct StraightDrafter {
    dr: Dense,
    tg: Dense,
    d: usize,
    hd: usize,
    nh: usize,
    nkv: usize,
    ff: usize,
    r: usize,
    vocab: usize,
    eps: f64,
    theta: f64,
    window: usize,
    swa: Vec<bool>,
    cap: f64,
}

impl StraightDrafter {
    fn new(drafter: Arc<GgufFile>, target: Arc<GgufFile>) -> Self {
        let u = |k: &str| drafter.get_u32(&format!("dflash.{k}")).unwrap() as usize;
        let f = |k: &str| drafter.get_f32(&format!("dflash.{k}")).unwrap() as f64;
        let swa = drafter
            .get_metadata("dflash.attention.sliding_window_pattern")
            .unwrap()
            .as_bool_vec()
            .unwrap();
        let w1 = drafter.tensor("markov_w1.weight").unwrap().dims;
        Self {
            d: u("embedding_length"),
            hd: u("attention.key_length"),
            nh: u("attention.head_count"),
            nkv: u("attention.head_count_kv"),
            ff: u("feed_forward_length"),
            r: w1[0] as usize,
            vocab: w1[1] as usize,
            eps: f("attention.layer_norm_rms_epsilon"),
            theta: f("rope.freq_base"),
            window: u("attention.sliding_window"),
            swa,
            cap: f("final_logit_softcapping"),
            dr: Dense { g: drafter },
            tg: Dense { g: target },
        }
    }

    fn mix(&self, w: &[f64], feats: &[Vec<f64>]) -> Vec<f64> {
        (0..self.d)
            .map(|j| feats.iter().zip(w).map(|(f, m)| m * f[j]).sum())
            .collect()
    }

    fn head_rms(&self, x: &mut [f64], w: &[f64]) {
        for h in x.chunks_mut(self.hd) {
            let y = rms(h, w, self.eps);
            h.copy_from_slice(&y);
        }
    }

    /// `ctx[p]` holds the feature rows of position `p`. Returns `(tokens, final columns)`.
    fn draft(&self, ctx: &[Vec<Vec<f64>>], anchor: u32, k: usize) -> (Vec<u32>, Vec<Vec<f64>>) {
        let (d, hd, nh, nkv) = (self.d, self.hd, self.nh, self.nkv);
        let n = ctx.len();
        let len = k + 1;
        let mask = self.dr.get("mask_embd.weight");
        let mut x: Vec<Vec<f64>> = vec![rms(
            &self.tg.row("token_embd.weight", anchor as usize, d),
            &self.dr.get("token_embd_norm.weight"),
            self.eps,
        )];
        for j in 1..len {
            x.push(mask[(j - 1) * d..j * d].to_vec());
        }
        for il in 0..self.swa.len() {
            let p = |s: &str| format!("blk.{il}.{s}.weight");
            // Context K/V of every position, recomputed from the features.
            let mut keys: Vec<(usize, Vec<f64>, Vec<f64>)> = Vec::new();
            for (pos, f) in ctx.iter().enumerate() {
                if self.swa[il] && n - pos >= self.window {
                    continue;
                }
                let c = rms(
                    &self.mix(&self.dr.get(&p("ctx_mix")), f),
                    &self.dr.get(&p("ctx_norm")),
                    self.eps,
                );
                let mut kk = self.dr.mm(&p("attn_k_ctx"), &c, nkv * hd);
                self.head_rms(&mut kk, &self.dr.get(&p("attn_k_ctx_norm")));
                for h in kk.chunks_mut(hd) {
                    rope(h, pos, self.theta);
                }
                keys.push((pos, kk, self.dr.mm(&p("attn_v_ctx"), &c, nkv * hd)));
            }
            for (t, xt) in x.iter().enumerate() {
                let nn = rms(xt, &self.dr.get(&p("attn_norm")), self.eps);
                let mut kk = self.dr.mm(&p("attn_k"), &nn, nkv * hd);
                self.head_rms(&mut kk, &self.dr.get(&p("attn_k_norm")));
                for h in kk.chunks_mut(hd) {
                    rope(h, n + t, self.theta);
                }
                keys.push((n + t, kk, self.dr.mm(&p("attn_v"), &nn, nkv * hd)));
            }
            let mut next = Vec::with_capacity(len);
            for (t, xt) in x.iter().enumerate() {
                let nn = rms(xt, &self.dr.get(&p("attn_norm")), self.eps);
                let mut q = self.dr.mm(&p("attn_q"), &nn, nh * hd);
                self.head_rms(&mut q, &self.dr.get(&p("attn_q_norm")));
                for h in q.chunks_mut(hd) {
                    rope(h, n + t, self.theta);
                }
                let mut attn = vec![0.0f64; nh * hd];
                for h in 0..nh {
                    let kh = h / (nh / nkv);
                    let qh = &q[h * hd..(h + 1) * hd];
                    let sc: Vec<f64> = keys
                        .iter()
                        .map(|(_, k, _)| {
                            qh.iter()
                                .zip(&k[kh * hd..(kh + 1) * hd])
                                .map(|(a, b)| a * b)
                                .sum::<f64>()
                                / (hd as f64).sqrt()
                        })
                        .collect();
                    let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for (w, (_, _, v)) in e.iter().zip(&keys) {
                        for j in 0..hd {
                            attn[h * hd + j] += w / z * v[kh * hd + j];
                        }
                    }
                }
                let o = self.dr.mm(&p("attn_output"), &attn, d);
                let fi: Vec<f64> = o.iter().zip(xt).map(|(a, b)| a + b).collect();
                let hn = rms(&fi, &self.dr.get(&p("ffn_norm")), self.eps);
                let g = self.dr.mm(&p("ffn_gate"), &hn, self.ff);
                let u = self.dr.mm(&p("ffn_up"), &hn, self.ff);
                let a: Vec<f64> = g
                    .iter()
                    .zip(&u)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let y = self.dr.mm(&p("ffn_down"), &a, d);
                next.push(y.iter().zip(&fi).map(|(a, b)| a + b).collect());
            }
            x = next;
        }
        let hid: Vec<Vec<f64>> = x
            .iter()
            .map(|xt| rms(xt, &self.dr.get("output_norm.weight"), self.eps))
            .collect();

        let f_rnn = rms(
            &self.mix(&self.dr.get("markov_ctx_mix.weight"), &ctx[n - 1]),
            &self.dr.get("markov_ctx_norm.weight"),
            self.eps,
        );
        let r = self.r;
        let jb = self.dr.get("joint_proj.bias");
        let w2b = self.dr.get("markov_w2.bias");
        let mut s = vec![0.0f64; r];
        let mut prev = anchor;
        let mut toks = Vec::new();
        let mut cols = Vec::new();
        for h in hid.iter().skip(1) {
            let mut joint = s.clone();
            joint.extend(self.dr.row("markov_w1.weight", prev as usize, r));
            joint.extend(h.iter());
            joint.extend(f_rnn.iter());
            let j: Vec<f64> = self
                .dr
                .mm("joint_proj.weight", &joint, 3 * r)
                .iter()
                .zip(&jb)
                .map(|(a, b)| a + b)
                .collect();
            for i in 0..r {
                let g = 1.0 / (1.0 + (-j[i]).exp());
                let c = j[r + i].tanh();
                s[i] = g * s[i] + (1.0 - g) * c;
            }
            let m: Vec<f64> = j[2 * r..].iter().map(|v| v.tanh()).collect();
            let bias = self.dr.mm("markov_w2.weight", &m, self.vocab);
            let base = self.tg.mm("output.weight", h, self.vocab);
            let col: Vec<f64> = base
                .iter()
                .zip(&bias)
                .zip(&w2b)
                .map(|((a, b), c)| self.cap * ((a + b + c) / self.cap).tanh())
                .collect();
            let mut best = 0usize;
            for (i, &v) in col.iter().enumerate() {
                if v > col[best] {
                    best = i;
                }
            }
            toks.push(best as u32);
            cols.push(col);
            prev = best as u32;
        }
        (toks, cols)
    }
}

fn random_ctx(n: usize, nf: usize, d: usize, seed: u64) -> Vec<Vec<Vec<f32>>> {
    let mut s = seed;
    (0..n)
        .map(|_| (0..nf).map(|_| rand_vec(d, &mut s, 1.5)).collect())
        .collect()
}

#[test]
fn cpu_drafter_matches_straight_line_reference() {
    let spec = MiniDSparkSpec::default();
    let dg = open_drafter(&spec);
    let tg = open_target();
    let drafter = CpuDSparkDrafter::from_gguf(dg.clone(), tg.clone()).unwrap();
    let straight = StraightDrafter::new(dg, tg);
    let nf = spec.target_layers.len();

    // 9 positions is past the window of 6, so layers 0 and 2 hide the oldest keys.
    for (n, anchor, k) in [(1usize, 7u32, 7usize), (4, 123, 3), (9, 299, 7), (12, 0, 1)] {
        let ctx = random_ctx(n, nf, spec.hidden_size, 0xC0FFEE + n as u64);
        let mut st = drafter.new_state();
        for (p, f) in ctx.iter().enumerate() {
            let refs: Vec<&[f32]> = f.iter().map(Vec::as_slice).collect();
            drafter.inject(&mut st, p, &refs).unwrap();
        }
        assert_eq!(st.len(), n);
        let got = drafter.draft(&st, anchor, k).unwrap();
        let ctx64: Vec<Vec<Vec<f64>>> = ctx
            .iter()
            .map(|f| {
                f.iter()
                    .map(|v| v.iter().map(|&x| x as f64).collect())
                    .collect()
            })
            .collect();
        let (want_toks, want_cols) = straight.draft(&ctx64, anchor, k);
        assert_eq!(got.tokens.len(), k);
        assert_eq!(got.hidden.len(), k + 1);
        let mut max_err = 0.0f64;
        for (gc, wc) in got.logits.iter().zip(&want_cols) {
            for (&a, &b) in gc.iter().zip(wc) {
                max_err = max_err.max((a as f64 - b).abs());
            }
        }
        assert!(max_err < 2e-3, "n={n} k={k}: max logit error {max_err}");
        assert_eq!(got.tokens, want_toks, "n={n} k={k}");
        for (&c, col) in got.confidence.iter().zip(&got.logits) {
            assert!(c > 0.0 && c <= 1.0);
            let m = col.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f64 = col.iter().map(|&v| ((v - m) as f64).exp()).sum();
            assert!((c as f64 - 1.0 / z).abs() < 1e-6);
        }
    }
}

#[test]
fn block_length_changes_earlier_slots() {
    // Attention inside the block is not causal, so the mask slots after slot j change slot j.
    let spec = MiniDSparkSpec::default();
    let drafter = CpuDSparkDrafter::from_gguf(open_drafter(&spec), open_target()).unwrap();
    let ctx = random_ctx(5, 4, 64, 11);
    let mut st = drafter.new_state();
    for (p, f) in ctx.iter().enumerate() {
        let refs: Vec<&[f32]> = f.iter().map(Vec::as_slice).collect();
        drafter.inject(&mut st, p, &refs).unwrap();
    }
    let short = drafter.draft(&st, 42, 2).unwrap();
    let long = drafter.draft(&st, 42, 7).unwrap();
    assert_ne!(short.hidden[1], long.hidden[1]);
    assert!(drafter.draft(&st, 42, 0).is_err());
    assert!(drafter.draft(&st, 42, 8).is_err());
    assert!(drafter.draft(&drafter.new_state(), 42, 3).is_err());
}

#[test]
fn truncate_restores_exact_state() {
    let spec = MiniDSparkSpec::default();
    let drafter = CpuDSparkDrafter::from_gguf(open_drafter(&spec), open_target()).unwrap();
    let ctx = random_ctx(10, 4, 64, 99);
    let mut a = drafter.new_state();
    let mut b = drafter.new_state();
    for (p, f) in ctx.iter().enumerate() {
        let refs: Vec<&[f32]> = f.iter().map(Vec::as_slice).collect();
        drafter.inject(&mut a, p, &refs).unwrap();
        if p < 7 {
            drafter.inject(&mut b, p, &refs).unwrap();
        }
    }
    a.truncate(7);
    assert_eq!(a.len(), 7);
    let da = drafter.draft(&a, 5, 7).unwrap();
    let db = drafter.draft(&b, 5, 7).unwrap();
    assert_eq!(da.tokens, db.tokens);
    assert_eq!(da.logits, db.logits);
    // Positions must stay contiguous.
    let refs: Vec<&[f32]> = ctx[0].iter().map(Vec::as_slice).collect();
    assert!(drafter.inject(&mut a, 9, &refs).is_err());
}

// ---------------------------------------------------------------------------------------------
// Target taps and the CPU speculative loop
// ---------------------------------------------------------------------------------------------

#[test]
fn features_come_from_the_right_visits() {
    let spec = MiniDSparkSpec::default();
    let tg = open_target();
    let target = CpuInkling2Model::from_gguf(tg.clone()).unwrap();
    let drafter = CpuDSparkDrafter::from_gguf(open_drafter(&spec), tg).unwrap();
    let tcfg = target.config().clone();
    let sched = tcfg.visit_schedule();
    assert!(sched[6].resets_to_prelude);

    let mut st = target.new_state();
    st.taps = Some(Vec::new());
    for (p, &tok) in [5u32, 17, 250].iter().enumerate() {
        let out = target.forward_token(tok, p, &mut st).unwrap();
        let taps = st.taps.as_ref().unwrap();
        let f = drafter
            .features_from_taps(&tcfg, &sched, taps, tok)
            .unwrap();
        assert_eq!(f.len(), 4);
        assert_eq!(f[0], taps[1], "visit 1 reads the output of visit 0");
        assert_eq!(
            f[1],
            taps[3],
            "visit 6 restarts from the prelude output (visit 1)"
        );
        assert_eq!(
            f[2],
            taps[2 * 10 + 1],
            "visit 11 reads the output of visit 10"
        );
        assert_eq!(f[3], out.h_nextn, "index 16 is the final norm output");
    }
    // Without taps the call fails instead of reading stale data.
    assert!(drafter.features_from_taps(&tcfg, &sched, &[], 0).is_err());
}

#[test]
fn spec_loop_matches_plain_greedy() {
    let spec = MiniDSparkSpec::default();
    let tg = open_target();
    let target = CpuInkling2Model::from_gguf(tg.clone()).unwrap();
    let drafter = CpuDSparkDrafter::from_gguf(open_drafter(&spec), tg).unwrap();
    let prompt = test_tokens(6, 300, 0x51);
    let max_new = 20;

    let mut st = target.new_state();
    let plain = target
        .generate_greedy(&prompt, max_new, &[], &mut st)
        .unwrap();
    assert_eq!(plain.len(), max_new);

    // The drafter as is. Random weights accept little, but the output must still match.
    for n_draft in [1usize, 3, 7] {
        let (got, stats) =
            generate_greedy_dspark(&target, &drafter, &prompt, max_new, &[], n_draft).unwrap();
        assert_eq!(got, plain, "n_draft {n_draft}");
        assert!(stats.steps > 0);
        assert_eq!(stats.hist.iter().sum::<usize>(), stats.steps);
    }

    // Drafts replaced by the true continuation with one wrong token at a varying slot, so every
    // accepted length from 0 to 7 shows up, including full blocks.
    let (got, stats) = generate_greedy_dspark_with(
        &target,
        &drafter,
        &prompt,
        max_new,
        &[],
        7,
        |step, done, d| {
            let k = d.len();
            for (i, t) in d.iter_mut().enumerate() {
                *t = plain.get(done + i).copied().unwrap_or(0);
            }
            let bad = step % (k + 2);
            if bad < k {
                d[bad] = (d[bad] + 1) % 300;
            }
        },
    )
    .unwrap();
    assert_eq!(got, plain);
    assert!(stats.accepted > 0);
    assert!(stats.mean_accepted_len() > 1.5, "{stats:?}");

    // Stop tokens: stop at the first occurrence of a token from the middle of the output, both
    // when it arrives as an accepted draft and as the target's own token.
    let stop = plain[9];
    let first = plain.iter().position(|&t| t == stop).unwrap();
    let mut st = target.new_state();
    let plain_stop = target
        .generate_greedy(&prompt, max_new, &[stop], &mut st)
        .unwrap();
    assert_eq!(plain_stop.len(), first + 1);
    for oracle in [false, true] {
        let (got, _) = generate_greedy_dspark_with(
            &target,
            &drafter,
            &prompt,
            max_new,
            &[stop],
            5,
            |_, done, d| {
                if oracle {
                    for (i, t) in d.iter_mut().enumerate() {
                        *t = plain.get(done + i).copied().unwrap_or(0);
                    }
                }
            },
        )
        .unwrap();
        assert_eq!(got, plain_stop, "oracle {oracle}");
    }
}

// ---------------------------------------------------------------------------------------------
// Real model acceptance on the CPU
// ---------------------------------------------------------------------------------------------

/// Real target plus real drafter on short chat prompts. Prints mean accepted length, step count
/// and CPU tok/s. Run with
/// `cargo test --release -p loopy-core --test dspark_tests real_dspark_cpu_acceptance -- --ignored --nocapture`.
/// `LOOPY_INKLING2_GGUF` and `LOOPY_INKLING2_DSPARK_GGUF` override the default paths,
/// `LOOPY_DSPARK_MAX_NEW` (default 48), `LOOPY_DSPARK_N_DRAFT` (default 7) and
/// `LOOPY_DSPARK_PROMPTS` (default 3) set the size of the run.
#[test]
#[ignore]
fn real_dspark_cpu_acceptance() {
    let home = std::env::var("HOME").unwrap_or_default();
    let tpath = std::env::var("LOOPY_INKLING2_GGUF")
        .unwrap_or_else(|_| format!("{home}/.cache/loopy/models/Inkling-2-Mini-NVFP4.gguf"));
    let dpath = std::env::var("LOOPY_INKLING2_DSPARK_GGUF")
        .unwrap_or_else(|_| format!("{home}/.cache/loopy/models/dspark-Inkling-2-Mini-Q8_0.gguf"));
    let env_usize = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let max_new = env_usize("LOOPY_DSPARK_MAX_NEW", 48);
    let n_draft = env_usize("LOOPY_DSPARK_N_DRAFT", 7);
    let n_prompts = env_usize("LOOPY_DSPARK_PROMPTS", 3);
    loopy_core::set_ref_compute(
        std::thread::available_parallelism().map_or(8, |n| n.get()),
        false,
    );

    let tg = Arc::new(GgufFile::open(&tpath).expect("target gguf"));
    let dg = Arc::new(GgufFile::open(&dpath).expect("drafter gguf"));
    let target = CpuInkling2Model::from_gguf(tg.clone()).unwrap();
    let drafter = CpuDSparkDrafter::from_gguf(dg, tg.clone()).unwrap();
    let tok = loopy_gguf::Tokenizer::from_gguf(&tg).unwrap();
    let eos = drafter.config().eos_token_id.unwrap_or(200_006);

    let prompts = [
        "Write a short poem about the ocean.",
        "Explain how a hash map works in two paragraphs.",
        "List five fruits and one fact about each.",
        "What is the capital of France? Answer in one sentence.",
    ];
    let (mut steps, mut acc, mut drafted, mut toks) = (0usize, 0usize, 0usize, 0usize);
    let mut secs = 0.0f64;
    for p in prompts.iter().take(n_prompts) {
        // Effort 0 is the template's "none" level, so the answer starts right away.
        let text =
            loopy_gguf::format_inkling2_chat_with_effort(&[loopy_gguf::ChatMessage::user(*p)], 0.0);
        let ids = tok.encode(&text, false).unwrap();
        let t0 = Instant::now();
        let (out, stats) =
            generate_greedy_dspark(&target, &drafter, &ids, max_new, &[eos], n_draft).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "prompt {:?}: {} tokens, {} steps, mean accepted len {:.3}, accept rate {:.3}, hist {:?}, {:.2} tok/s ({:.1}s)",
            p,
            out.len(),
            stats.steps,
            stats.mean_accepted_len(),
            stats.acceptance_rate(),
            stats.hist,
            out.len() as f64 / dt,
            dt
        );
        eprintln!("  text: {:?}", tok.decode(&out, false));
        steps += stats.steps;
        acc += stats.accepted;
        drafted += stats.drafted;
        toks += out.len();
        secs += dt;
    }
    eprintln!(
        "TOTAL: {toks} tokens, {steps} draft steps, mean accepted len {:.3}, accept rate {:.3}, {:.2} tok/s",
        (acc + steps) as f64 / steps.max(1) as f64,
        acc as f64 / drafted.max(1) as f64,
        toks as f64 / secs
    );
}
