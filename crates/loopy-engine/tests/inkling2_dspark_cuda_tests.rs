#![cfg(not(target_os = "macos"))]
//! DSpark drafter on CUDA. These need a CUDA device, so they only run on the GPU box.
//!
//! The synthetic tests pair the mini Inkling 2 target with the mini DSpark drafter and check
//! the GPU drafter against `loopy_core::CpuDSparkDrafter`, then the speculative loop against
//! plain greedy decode. The real-model test is ignored by default:
//! `LOOPY_INKLING2_GGUF=... LOOPY_INKLING2_DSPARK_GGUF=... cargo test --release -p loopy-engine
//! --test inkling2_dspark_cuda_tests -- --ignored --nocapture`.

use std::sync::Arc;

use loopy_core::{
    CpuDSparkDrafter, CpuInkling2Model, DSparkPolicy, DSparkPolicyConfig, SamplingParams,
};
use loopy_engine::{
    dspark_policy_from_env, generate_dspark, generate_dspark_with, CudaDSparkDrafter,
    CudaInkling2Engine, DSparkCudaOptions, DSparkRunStats, Device, EngineConfig, GenerateConfig,
    Inkling2Weights, SamplingMode, SpecMode,
};
use loopy_gguf::{
    build_mini_dspark_gguf, build_mini_inkling2_gguf, GgufFile, MiniDSparkSpec, MiniInkling2Spec,
};

const COL_TOL: f32 = 5e-3;
const HIDDEN_TOL: f32 = 2e-3;

/// Same switch as `inkling2_cuda_tests`: the CPU target rounds K and V to f16 like the engine.
fn ref_kv_f16() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::env::set_var("LOOPY_REF_KV_F16", "1"));
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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

fn test_tokens(n: usize, seed: usize, vocab: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 7 + 3 + seed * 13) % (vocab - 8)) as u32)
        .collect()
}

fn greedy_cfg(max_tokens: usize, stop: Vec<u32>) -> GenerateConfig {
    GenerateConfig {
        max_tokens,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        stop_token_ids: stop,
        eos_token_id: None,
        ..GenerateConfig::default()
    }
}

struct Pair {
    target: Arc<GgufFile>,
    drafter: Arc<GgufFile>,
    engine: CudaInkling2Engine,
}

/// The CUDA drafter maps head dims onto 32-lane warps, so the GPU tests use head dim 32 where
/// the CPU tests use the default 16.
fn drafter_spec() -> MiniDSparkSpec {
    MiniDSparkSpec {
        head_dim: 32,
        ..MiniDSparkSpec::default()
    }
}

fn synthetic_pair() -> Pair {
    ref_kv_f16();
    let target = Arc::new(
        GgufFile::from_bytes(build_mini_inkling2_gguf(&MiniInkling2Spec::default())).unwrap(),
    );
    let drafter =
        Arc::new(GgufFile::from_bytes(build_mini_dspark_gguf(&drafter_spec())).unwrap());
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Inkling2Weights::load_from_gguf_file(device, Arc::clone(&target)).expect("weights"),
    );
    let engine = CudaInkling2Engine::new(weights, EngineConfig::default()).expect("engine");
    Pair {
        target,
        drafter,
        engine,
    }
}

fn opts(_engine: &CudaInkling2Engine, use_graph: bool) -> DSparkCudaOptions {
    DSparkCudaOptions {
        shortlist: 0,
        extra_rows: 0,
        max_context: 256,
        debug_cols: true,
        use_graph,
        nvfp4: false,
    }
}

/// Random target features injected on both sides, then drafts of several lengths. Context
/// lengths cross the sliding window (6) and a 16 position injection chunk.
#[test]
fn test_cuda_dspark_matches_cpu_drafter() {
    let p = synthetic_pair();
    let cpu = CpuDSparkDrafter::from_gguf(Arc::clone(&p.drafter), Arc::clone(&p.target)).unwrap();
    let cfg = cpu.config().clone();
    let (d, nf) = (cfg.hidden_size, cfg.n_feats());
    for use_graph in [false, true] {
        let mut gpu = CudaDSparkDrafter::load(
            &p.engine,
            Arc::clone(&p.drafter),
            &opts(&p.engine, use_graph),
        )
        .unwrap();
        let device = gpu.device().clone();
        let stream = device.default_stream();
        for (n, anchor, k) in [
            (1usize, 7u32, 7usize),
            (4, 123, 3),
            (9, 299, 7),
            (21, 0, 1),
            (21, 42, 5),
        ] {
            let mut seed = 0xD5_9A_4E + n as u64;
            // feats[i][t] for tap i at position t.
            let feats: Vec<Vec<Vec<f32>>> = (0..nf)
                .map(|_| (0..n).map(|_| rand_vec(d, &mut seed, 1.5)).collect())
                .collect();
            let mut st = cpu.new_state();
            for t in 0..n {
                let refs: Vec<&[f32]> = feats.iter().map(|f| f[t].as_slice()).collect();
                cpu.inject(&mut st, t, &refs).unwrap();
            }
            gpu.reset();
            let mut pos = 0;
            while pos < n {
                let m = (n - pos).min(16);
                let mut ptrs = Vec::new();
                let mut keep = Vec::new();
                for f in &feats {
                    let flat: Vec<f32> = f[pos..pos + m].concat();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4)
                    };
                    let buf = device.alloc_uninit(bytes.len(), Some("test.feat")).unwrap();
                    device.ensure_staging_upload(&buf, bytes).unwrap();
                    ptrs.push(buf.dev_ptr());
                    keep.push(buf);
                }
                gpu.inject(stream, &ptrs, pos, m).unwrap();
                stream.synchronize().unwrap();
                pos += m;
            }
            let want = cpu.draft(&st, anchor, k).unwrap();
            let (toks, conf) = gpu.draft(stream, anchor, k).unwrap();
            let hidden = gpu.read_hidden(stream, k).unwrap();
            let cols = gpu.read_cols(stream, k).unwrap();
            for (s, (g, w)) in hidden.iter().zip(&want.hidden).enumerate() {
                let e = max_abs_diff(g, w);
                assert!(
                    e < HIDDEN_TOL,
                    "graph={use_graph} n={n} k={k} slot {s}: hidden error {e}"
                );
            }
            for (s, (g, w)) in cols.iter().zip(&want.logits).enumerate() {
                let e = max_abs_diff(g, w);
                assert!(
                    e < COL_TOL,
                    "graph={use_graph} n={n} k={k} slot {}: column error {e}",
                    s + 1
                );
            }
            for s in 0..k {
                if toks[s] != want.tokens[s] {
                    // Only a near tie may flip, and then every later slot sees a different prev.
                    let col = &want.logits[s];
                    let gap = (col[want.tokens[s] as usize] - col[toks[s] as usize]).abs();
                    assert!(
                        gap < COL_TOL,
                        "graph={use_graph} n={n} k={k} slot {}: {} vs {}",
                        s + 1,
                        toks[s],
                        want.tokens[s]
                    );
                    break;
                }
                assert!(
                    (conf[s] - want.confidence[s]).abs() < 1e-3,
                    "confidence of slot {}",
                    s + 1
                );
            }
        }
    }
}

/// Context from the engine's own taps: prefill on the GPU injects what the CPU target's taps
/// give for the same prompt. Catches a wrong tap buffer or a visit off by one.
#[test]
fn test_cuda_dspark_taps_match_cpu_target() {
    let mut p = synthetic_pair();
    p.engine.fast_prefill.set_enabled(false);
    let cpu_target = CpuInkling2Model::from_gguf(Arc::clone(&p.target)).unwrap();
    let cpu = CpuDSparkDrafter::from_gguf(Arc::clone(&p.drafter), Arc::clone(&p.target)).unwrap();
    let vocab = cpu.config().vocab_size;
    let prompt = test_tokens(19, 3, vocab);
    let k = 5;

    let mut gpu =
        CudaDSparkDrafter::load(&p.engine, Arc::clone(&p.drafter), &opts(&p.engine, false))
            .unwrap();
    let mut policy = DSparkPolicy::new(
        DSparkPolicyConfig {
            min_draft: k,
            max_draft: k,
            gate: 0.0,
            first_gate: 0.0,
            ..DSparkPolicyConfig::default()
        },
        cpu.config().max_draft(),
    );
    let mut stats = DSparkRunStats::default();
    // One emitted token: prefill and the first greedy token, no decode step.
    let out = generate_dspark(
        &mut p.engine,
        &mut gpu,
        &prompt,
        &greedy_cfg(1, Vec::new()),
        &mut policy,
        &mut stats,
        |_| true,
    )
    .unwrap();
    assert_eq!(gpu.n_ctx(), prompt.len());
    let anchor = out.token_ids[0];

    let tcfg = cpu_target.config().clone();
    let schedule = tcfg.visit_schedule();
    let mut ts = cpu_target.new_state();
    ts.taps = Some(Vec::new());
    let mut st = cpu.new_state();
    for (pos, &tok) in prompt.iter().enumerate() {
        cpu_target
            .forward_token_no_logits(tok, pos, &mut ts)
            .unwrap();
        let feats = cpu
            .features_from_taps(&tcfg, &schedule, ts.taps.as_ref().unwrap(), tok)
            .unwrap();
        let refs: Vec<&[f32]> = feats.iter().map(Vec::as_slice).collect();
        cpu.inject(&mut st, pos, &refs).unwrap();
    }
    let want = cpu.draft(&st, anchor, k).unwrap();
    let device = gpu.device().clone();
    let stream = device.default_stream();
    gpu.draft(stream, anchor, k).unwrap();
    let cols = gpu.read_cols(stream, k).unwrap();
    // The target's own f16 KV rounding sits under these features, so the bound is looser.
    for (s, (g, w)) in cols.iter().zip(&want.logits).enumerate() {
        let e = max_abs_diff(g, w);
        assert!(e < 5e-2, "slot {}: column error {e}", s + 1);
    }
}

fn plain_greedy(
    engine: &mut CudaInkling2Engine,
    prompt: &[u32],
    n: usize,
    stop: Vec<u32>,
) -> Vec<u32> {
    engine
        .generate_with_callback(prompt, &greedy_cfg(n, stop), |_| true)
        .unwrap()
        .token_ids
}

/// The speculative loop emits plain greedy's tokens with real drafts, with drafts rewritten to
/// accept a forced prefix, with stop tokens, and with and without graphs.
#[test]
fn test_cuda_dspark_spec_matches_plain_greedy() {
    let mut p = synthetic_pair();
    let vocab = p.engine.model_config().vocab_size_unpadded;
    for (seed, n_gen) in [(1usize, 40usize), (2, 23), (5, 64)] {
        let prompt = test_tokens(11 + 7 * seed, seed, vocab);
        let want = plain_greedy(&mut p.engine, &prompt, n_gen, Vec::new());
        for use_graph in [false, true] {
            let mut dopts = opts(&p.engine, use_graph);
            dopts.debug_cols = false;
            dopts.nvfp4 = false;
            let mut gpu =
                CudaDSparkDrafter::load(&p.engine, Arc::clone(&p.drafter), &dopts).unwrap();
            // Real drafts.
            let mut policy = dspark_policy_from_env(gpu.config());
            let mut stats = DSparkRunStats::default();
            let out = generate_dspark(
                &mut p.engine,
                &mut gpu,
                &prompt,
                &greedy_cfg(n_gen, Vec::new()),
                &mut policy,
                &mut stats,
                |_| true,
            )
            .unwrap();
            assert_eq!(
                out.token_ids, want,
                "seed {seed} graph={use_graph}: real drafts"
            );

            // Oracle drafts: the first `a` tokens of each draft are right, the rest wrong, with
            // `a` cycling through 0..=k so every accept length and the full accept happen.
            let mut policy = DSparkPolicy::new(
                DSparkPolicyConfig {
                    min_draft: 7,
                    max_draft: 7,
                    gate: 0.0,
                    first_gate: 0.0,
                    ..DSparkPolicyConfig::default()
                },
                gpu.config().max_draft(),
            );
            let mut stats = DSparkRunStats::default();
            let oracle = want.clone();
            let out = generate_dspark_with(
                &mut p.engine,
                &mut gpu,
                &prompt,
                &greedy_cfg(n_gen, Vec::new()),
                &mut policy,
                &mut stats,
                |_| true,
                |step, done, draft| {
                    let a = step % (draft.len() + 1);
                    for (i, t) in draft.iter_mut().enumerate() {
                        let right = oracle.get(done + i).copied().unwrap_or(0);
                        *t = if i < a {
                            right
                        } else {
                            (right + 1) % vocab as u32
                        };
                    }
                },
            )
            .unwrap();
            assert_eq!(
                out.token_ids, want,
                "seed {seed} graph={use_graph}: oracle drafts"
            );
            assert!(
                out.spec_stats.accepted > 0,
                "oracle drafts must be accepted"
            );
            assert!(stats.hist[7] > 0 || n_gen < 40, "a full accept must happen");

            // A stop token inside an accepted draft ends the output before it.
            let stop = want[n_gen / 2];
            let want_stop = plain_greedy(&mut p.engine, &prompt, n_gen, vec![stop]);
            let mut stats = DSparkRunStats::default();
            let oracle = want.clone();
            let out = generate_dspark_with(
                &mut p.engine,
                &mut gpu,
                &prompt,
                &greedy_cfg(n_gen, vec![stop]),
                &mut policy,
                &mut stats,
                |_| true,
                |_, done, draft| {
                    for (i, t) in draft.iter_mut().enumerate() {
                        *t = oracle.get(done + i).copied().unwrap_or(0);
                    }
                },
            )
            .unwrap();
            assert_eq!(
                out.token_ids, want_stop,
                "seed {seed} graph={use_graph}: stop token"
            );
        }
    }
}

/// Real target and drafter: acceptance and tok/s against plain decode on chat prompts.
#[test]
#[ignore]
fn test_real_inkling2_dspark_cuda() {
    let (Ok(tpath), Ok(dpath)) = (
        std::env::var("LOOPY_INKLING2_GGUF"),
        std::env::var("LOOPY_INKLING2_DSPARK_GGUF"),
    ) else {
        eprintln!("LOOPY_INKLING2_GGUF and LOOPY_INKLING2_DSPARK_GGUF must both be set, skipping");
        return;
    };
    let n_gen: usize = std::env::var("LOOPY_DSPARK_MAX_NEW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let target = Arc::new(GgufFile::open(&tpath).expect("open target"));
    let drafter_gguf = Arc::new(GgufFile::open(&dpath).expect("open drafter"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Inkling2Weights::load_from_gguf_file(device, Arc::clone(&target)).expect("weights"),
    );
    let mut engine =
        CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("engine");
    let shortlist = std::env::var("LOOPY_DSPARK_SHORTLIST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut drafter = CudaDSparkDrafter::load(
        &engine,
        Arc::clone(&drafter_gguf),
        &DSparkCudaOptions::for_engine(&engine, shortlist),
    )
    .expect("drafter");
    eprintln!(
        "drafter: {:.1} MiB on device, shortlist {}",
        drafter.vram_bytes() as f64 / (1u64 << 20) as f64,
        drafter.n_short()
    );
    let tok = loopy_gguf::Tokenizer::from_gguf(&target).expect("tokenizer");
    let prompts = [
        "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
        "Explain how a hash map handles collisions. Keep it to two paragraphs.",
        "List the planets of the solar system in order with one fact about each.",
        "Translate to French: The weather is nice today and we are going to the park.",
    ];
    let eos = drafter.config().eos_token_id;
    let (mut plain_tok, mut plain_ms, mut spec_tok, mut spec_ms) = (0usize, 0f64, 0usize, 0f64);
    let (mut drafted, mut accepted, mut steps) = (0usize, 0usize, 0usize);
    for text in prompts {
        let chat = loopy_gguf::format_inkling2_chat_with_effort(
            &[loopy_gguf::ChatMessage::user(text)],
            0.0,
        );
        let ids = tok.encode(&chat, false).expect("encode");
        let mut cfg = greedy_cfg(n_gen, Vec::new());
        cfg.eos_token_id = eos;
        let plain = engine
            .generate_with_callback(&ids, &cfg, |_| true)
            .expect("plain");
        let mut policy = dspark_policy_from_env(drafter.config());
        let mut stats = DSparkRunStats::default();
        let spec = generate_dspark(
            &mut engine,
            &mut drafter,
            &ids,
            &cfg,
            &mut policy,
            &mut stats,
            |_| true,
        )
        .expect("spec");
        assert_eq!(
            spec.token_ids, plain.token_ids,
            "spec output differs from plain greedy for {text:?}"
        );
        let s = &spec.spec_stats;
        eprintln!(
            "{:>4} tok  plain {:6.1} tok/s  dspark {:6.1} tok/s  accept {:.2}/step over {} steps  rate {:.2}  draft {:.1} ms  verify {:.1} ms  inject {:.1} ms  gated {}  hist {:?}",
            spec.token_ids.len(),
            plain.decode_tok_s,
            spec.decode_tok_s,
            s.accepted as f64 / s.verify_steps.max(1) as f64,
            s.verify_steps,
            s.accepted as f64 / s.drafted.max(1) as f64,
            stats.draft_ms,
            stats.verify_ms,
            stats.inject_ms,
            stats.gated,
            stats.hist,
        );
        plain_tok += plain.token_ids.len();
        plain_ms += plain.decode_ms;
        spec_tok += spec.token_ids.len();
        spec_ms += spec.decode_ms;
        drafted += s.drafted;
        accepted += s.accepted;
        steps += s.verify_steps;
    }
    eprintln!(
        "TOTAL plain {:.1} tok/s, dspark {:.1} tok/s, mean accepted {:.2} per step over {steps} steps, rate {:.2}",
        plain_tok as f64 / (plain_ms / 1000.0),
        spec_tok as f64 / (spec_ms / 1000.0),
        accepted as f64 / steps.max(1) as f64,
        accepted as f64 / drafted.max(1) as f64,
    );
}

/// Real model: the target engine is deterministic and position-indexed, so any window size and
/// any rollback reproduce plain greedy decode token for token. When spec output differs from
/// plain output, this test tells an engine fault apart from a fault in the spec loop.
#[test]
#[ignore]
fn test_real_inkling2_windows_match_plain() {
    let Ok(tpath) = std::env::var("LOOPY_INKLING2_GGUF") else {
        eprintln!("LOOPY_INKLING2_GGUF is not set, skipping");
        return;
    };
    let target = Arc::new(GgufFile::open(&tpath).expect("open target"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Inkling2Weights::load_from_gguf_file(device, Arc::clone(&target)).expect("weights"));
    let tok = loopy_gguf::Tokenizer::from_gguf(&target).expect("tokenizer");
    let chat = loopy_gguf::format_inkling2_chat_with_effort(
        &[loopy_gguf::ChatMessage::user("Explain how a hash map handles collisions. Keep it to two paragraphs.")],
        0.0,
    );
    let ids = tok.encode(&chat, false).expect("encode");
    let mut engine = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("engine");
    let cfg = greedy_cfg(256, Vec::new());
    let plain = engine.generate_with_callback(&ids, &cfg, |_| true).expect("plain");
    let again = engine.generate_with_callback(&ids, &cfg, |_| true).expect("plain again");
    assert_eq!(plain.token_ids, again.token_ids, "plain greedy is not deterministic");
    engine.set_graph_enabled(false);
    let direct = engine.generate_with_callback(&ids, &cfg, |_| true).expect("plain, no graph");
    engine.set_graph_enabled(true);
    assert_eq!(plain.token_ids, direct.token_ids, "graph on vs off");

    // Teacher-forced windows of each size over the plain continuation.
    let seq = &plain.token_ids;
    for t in [1usize, 2, 4, 8, 16] {
        let pre = engine.prefill(&ids, SamplingMode::Greedy).expect("prefill");
        assert_eq!(pre.next_token_id, seq[0], "T={t}: first token");
        let mut i = 0;
        while i + t < seq.len() {
            let out = engine.forward_window(&seq[i..i + t], SamplingMode::Greedy).expect("window");
            for j in 0..t {
                assert_eq!(out.token_ids[j], seq[i + j + 1], "T={t}: output {}", i + j + 1);
            }
            i += t;
        }
    }

    // Spec-style rollback: a window of the true token and 7 rejected drafts, keep one.
    let pre = engine.prefill(&ids, SamplingMode::Greedy).expect("prefill");
    assert_eq!(pre.next_token_id, seq[0]);
    for i in 0..seq.len() - 8 {
        let mut w = vec![seq[i]];
        w.extend(std::iter::repeat_n(13u32, 7));
        let out = engine.forward_window(&w, SamplingMode::Greedy).expect("window");
        assert_eq!(out.token_ids[0], seq[i + 1], "rollback step {i}");
        engine.truncate(ids.len() + i + 1).expect("truncate");
    }
}
