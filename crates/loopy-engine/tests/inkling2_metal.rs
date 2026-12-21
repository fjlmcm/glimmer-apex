#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use loopy_core::{
    CpuDSparkDrafter, CpuInkling2Model, CpuInkling2State, SamplingParams,
};
use loopy_engine::{
    BatchEngineConfig, BatchInkling2Engine, DSparkWeights, EngineConfig, GenerateConfig,
    Inkling2Weights, MetalDSparkDrafter, MetalInkling2Engine, SamplingMode, SpecMode, StopReason,
};
use loopy_gguf::{
    build_mini_dspark_gguf, build_mini_inkling2_gguf, GgufFile, LoopyPack, MiniDSparkSpec,
    MiniInkling2Spec,
};
use loopy_metal::MetalDevice;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "loopy_ink2_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xd, yd) = (x as f64, y as f64);
        ab += xd * yd;
        aa += xd * xd;
        bb += yd * yd;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn load_gguf_and_weights(
    tag: &str,
    spec: &MiniInkling2Spec,
    build_pack: bool,
) -> (TempDir, Arc<GgufFile>, Arc<Inkling2Weights>) {
    let dir = TempDir::new(tag);
    let gguf_path = dir.path.join("model.gguf");
    std::fs::write(&gguf_path, build_mini_inkling2_gguf(spec)).unwrap();
    let gguf = Arc::new(GgufFile::open(&gguf_path).unwrap());
    let pack = if build_pack {
        let pack_path = dir.path.join("model.loopy-pack");
        LoopyPack::build_to_path(&gguf, &pack_path).unwrap();
        Some(Arc::new(LoopyPack::open(&pack_path).unwrap()))
    } else {
        None
    };
    let dev = MetalDevice::system_default().unwrap();
    let w = Arc::new(Inkling2Weights::load_from_gguf_with_pack(dev, gguf.clone(), pack).unwrap());
    (dir, gguf, w)
}

fn verify_against_cpu_ref(tag: &str, spec: &MiniInkling2Spec) {
    let (_dir, gguf, weights) = load_gguf_and_weights(tag, spec, false);
    assert!(!weights.is_packed());
    let cpu = CpuInkling2Model::from_gguf(gguf).unwrap();
    let mut eng = MetalInkling2Engine::new(
        weights,
        EngineConfig {
            initial_full_kv_capacity: 128,
            ..EngineConfig::default()
        },
    )
    .unwrap();

    // 1. Token-by-token forward_window over prompt + 12 decode tokens vs CpuInkling2Model.
    let prompt: Vec<u32> = (0..10).map(|i| 15 + (i * 19) % 250).collect();
    let mut cpu_st = CpuInkling2State::new(cpu.config());
    let mut cpu_last_logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let out = cpu.forward_token(tok, pos, &mut cpu_st).unwrap();
        if pos + 1 == prompt.len() {
            cpu_last_logits = out.logits;
        }
    }
    let mut gpu_last_logits = Vec::new();
    for (i, &tok) in prompt.iter().enumerate() {
        let out = eng.forward_window(&[tok], SamplingMode::Logits).unwrap();
        if i + 1 == prompt.len() {
            gpu_last_logits = out.logits.unwrap();
        }
    }
    let cos = cosine(&gpu_last_logits, &cpu_last_logits);
    let diff = max_abs_diff(&gpu_last_logits, &cpu_last_logits);
    assert!(cos >= 0.9999, "{tag} step-by-step prompt cosine {cos} < 0.9999");
    assert!(diff < 0.05, "{tag} step-by-step prompt max_diff {diff} >= 0.05");

    let mut cur_tok = argmax(&cpu_last_logits);
    assert_eq!(argmax(&gpu_last_logits), cur_tok, "{tag} first greedy token mismatch");
    let mut step_generated = vec![cur_tok];
    for step in 0..11 {
        let c_out = cpu
            .forward_token(cur_tok, prompt.len() + step, &mut cpu_st)
            .unwrap();
        let g_out = eng.forward_window(&[cur_tok], SamplingMode::Logits).unwrap();
        let g_l = g_out.logits.unwrap();
        let c_cos = cosine(&g_l, &c_out.logits);
        let c_diff = max_abs_diff(&g_l, &c_out.logits);
        assert!(c_cos >= 0.9999, "{tag} decode step {step} cosine {c_cos} < 0.9999");
        assert!(c_diff < 0.05, "{tag} decode step {step} max_diff {c_diff} >= 0.05");
        let next_c = argmax(&c_out.logits);
        let next_g = argmax(&g_l);
        assert_eq!(next_g, next_c, "{tag} greedy divergence at step {step}");
        cur_tok = next_c;
        step_generated.push(cur_tok);
    }

    // 2. Chunked prefill (len=24 > 16 and > sliding_window=8) vs CpuInkling2Model + decode.
    let long_prompt: Vec<u32> = (0..24).map(|i| 12 + (i * 23) % 260).collect();
    let mut cpu_pf_st = CpuInkling2State::new(cpu.config());
    let mut cpu_pf_logits = Vec::new();
    for (pos, &tok) in long_prompt.iter().enumerate() {
        let out = cpu.forward_token(tok, pos, &mut cpu_pf_st).unwrap();
        if pos + 1 == long_prompt.len() {
            cpu_pf_logits = out.logits;
        }
    }
    let pf = eng.prefill(&long_prompt, SamplingMode::Logits).unwrap();
    let pf_l = pf.logits.unwrap();
    let pf_cos = cosine(&pf_l, &cpu_pf_logits);
    let pf_diff = max_abs_diff(&pf_l, &cpu_pf_logits);
    assert!(pf_cos >= 0.9999, "{tag} prefill cosine {pf_cos} < 0.9999");
    assert!(pf_diff < 0.05, "{tag} prefill max_diff {pf_diff} >= 0.05");

    let mut pf_tok = argmax(&cpu_pf_logits);
    assert_eq!(pf.next_token_id, pf_tok, "{tag} prefill first greedy token mismatch");
    let mut expected_long_gen = vec![pf_tok];
    for step in 0..11 {
        let c_out = cpu
            .forward_token(pf_tok, long_prompt.len() + step, &mut cpu_pf_st)
            .unwrap();
        let g_out = eng.forward_window(&[pf_tok], SamplingMode::Logits).unwrap();
        let g_l = g_out.logits.unwrap();
        let c_cos = cosine(&g_l, &c_out.logits);
        let c_diff = max_abs_diff(&g_l, &c_out.logits);
        assert!(c_cos >= 0.9999, "{tag} post-prefill decode step {step} cosine {c_cos}");
        assert!(c_diff < 0.05, "{tag} post-prefill decode step {step} diff {c_diff}");
        let next_c = argmax(&c_out.logits);
        let next_g = argmax(&g_l);
        assert_eq!(next_g, next_c, "{tag} post-prefill greedy mismatch step {step}");
        pf_tok = next_c;
        expected_long_gen.push(pf_tok);
    }

    // 3. Pipelined generate_with_callback matches step-by-step greedy generation identically.
    let mut cb_toks = Vec::new();
    let gcfg = GenerateConfig {
        max_tokens: 12,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        stop_token_ids: Vec::new(),
        eos_token_id: None,
        ..GenerateConfig::default()
    };
    let out = eng
        .generate_with_callback(&long_prompt, &gcfg, |ts| {
            cb_toks.extend_from_slice(ts);
            true
        })
        .unwrap();
    assert_eq!(out.token_ids, expected_long_gen, "{tag} pipelined generate mismatch");
    assert_eq!(cb_toks, expected_long_gen, "{tag} callback tokens mismatch");
    let _ = step_generated;
}

#[test]
fn inkling2_loop_raw_matches_cpu_ref() {
    verify_against_cpu_ref("loop_raw", &MiniInkling2Spec::default());
}

#[test]
fn inkling2_no_loop_raw_matches_cpu_ref() {
    verify_against_cpu_ref("no_loop_raw", &MiniInkling2Spec::no_loop());
}

#[test]
fn inkling2_packed_matches_raw_and_cpu_ref() {
    let spec = MiniInkling2Spec::default();
    let (_dir_raw, _g_raw, w_raw) = load_gguf_and_weights("raw_cmp", &spec, false);
    let (_dir_pk, gguf, w_pk) = load_gguf_and_weights("packed_cmp", &spec, true);
    assert!(w_pk.is_packed(), "expected .loopy-pack to be loaded");

    let cpu = CpuInkling2Model::from_gguf(gguf).unwrap();
    let mut eng_raw = MetalInkling2Engine::new(
        w_raw,
        EngineConfig {
            initial_full_kv_capacity: 128,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let mut eng_pk = MetalInkling2Engine::new(
        w_pk,
        EngineConfig {
            initial_full_kv_capacity: 128,
            ..EngineConfig::default()
        },
    )
    .unwrap();

    let prompt: Vec<u32> = (0..24).map(|i| 20 + (i * 17) % 250).collect();
    let pf_raw = eng_raw.prefill(&prompt, SamplingMode::Logits).unwrap();
    let pf_pk = eng_pk.prefill(&prompt, SamplingMode::Logits).unwrap();
    assert_eq!(pf_pk.next_token_id, pf_raw.next_token_id);
    let d_pf = max_abs_diff(pf_pk.logits.as_ref().unwrap(), pf_raw.logits.as_ref().unwrap());
    assert!(d_pf < 1e-3, "packed vs raw prefill logits diff {d_pf} >= 1e-3");

    let mut cpu_st = CpuInkling2State::new(cpu.config());
    let mut cpu_last = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let out = cpu.forward_token(tok, pos, &mut cpu_st).unwrap();
        if pos + 1 == prompt.len() {
            cpu_last = out.logits;
        }
    }
    assert_eq!(pf_pk.next_token_id, argmax(&cpu_last));

    let mut cur = pf_pk.next_token_id;
    for step in 0..10 {
        let o_raw = eng_raw.forward_window(&[cur], SamplingMode::Logits).unwrap();
        let o_pk = eng_pk.forward_window(&[cur], SamplingMode::Logits).unwrap();
        let d = max_abs_diff(o_pk.logits.as_ref().unwrap(), o_raw.logits.as_ref().unwrap());
        assert!(d < 1e-3, "packed vs raw decode step {step} diff {d} >= 1e-3");
        assert_eq!(o_pk.token_ids[0], o_raw.token_ids[0]);
        let c_out = cpu.forward_token(cur, prompt.len() + step, &mut cpu_st).unwrap();
        assert_eq!(o_pk.token_ids[0], argmax(&c_out.logits));
        cur = o_pk.token_ids[0];
    }
}

#[test]
fn inkling2_batch_matches_single_stream_bitwise() {
    let spec = MiniInkling2Spec::default();
    let (_dir, _gguf, weights) = load_gguf_and_weights("batch_cmp", &spec, true);
    let mut single = MetalInkling2Engine::new(
        weights.clone(),
        EngineConfig {
            initial_full_kv_capacity: 128,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let mut batch = BatchInkling2Engine::from_weights(
        weights,
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 128,
            ..BatchEngineConfig::default()
        },
    )
    .unwrap();

    let p0: Vec<u32> = (0..6).map(|i| 11 + i * 7).collect();
    let p1: Vec<u32> = (0..14).map(|i| 25 + i * 11).collect(); // > sliding_window=8
    let p2: Vec<u32> = p0.clone(); // duplicate exercises copy_seq donor path
    let p3: Vec<u32> = (0..20).map(|i| 31 + i * 9).collect(); // > 16 exercises prefill MMA
    let p4: Vec<u32> = (0..9).map(|i| 43 + i * 13).collect();
    let prompts: Vec<&[u32]> = vec![&p0, &p1, &p2, &p3, &p4];
    let max_tokens = 12;

    let mut expected: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    let gcfg = GenerateConfig {
        max_tokens,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        stop_token_ids: Vec::new(),
        eos_token_id: None,
        ..GenerateConfig::default()
    };
    for p in &prompts {
        let out = single.generate_with_callback(p, &gcfg, |_| true).unwrap();
        expected.push(out.token_ids);
    }

    let stats = batch
        .generate_batch_greedy(&prompts, max_tokens, None, &[], 256)
        .unwrap();
    assert!(
        batch.shared_prefills > 0,
        "expected duplicate prompt to exercise shared_prefills copy_seq"
    );
    assert_eq!(stats.streams.len(), prompts.len());
    for (idx, st) in stats.streams.iter().enumerate() {
        assert_eq!(
            st.generated, expected[idx],
            "batch stream {idx} diverged from single-stream"
        );
    }
}

static DSPARK_ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard<'a> {
    _lock: MutexGuard<'a, ()>,
    saved: Vec<(&'static str, Option<String>)>,
}

impl<'a> EnvGuard<'a> {
    fn lock(vars: &[(&'static str, &str)]) -> Self {
        let _lock = DSPARK_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut saved = Vec::with_capacity(vars.len());
        for &(k, v) in vars {
            saved.push((k, std::env::var(k).ok()));
            std::env::set_var(k, v);
        }
        Self { _lock, saved }
    }
}

impl Drop for EnvGuard<'_> {
    fn drop(&mut self) {
        for (k, prev) in self.saved.drain(..).rev() {
            match prev {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }
}

fn det_features(n_feats: usize, d: usize, seed: &mut u64) -> Vec<Vec<f32>> {
    (0..n_feats)
        .map(|_| {
            (0..d)
                .map(|_| {
                    *seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.25
                })
                .collect()
        })
        .collect()
}

#[test]
fn dspark_drafter_matches_cpu_ref() {
    let target_spec = MiniInkling2Spec::default();
    let dspark_spec = MiniDSparkSpec::default();
    let (_dir, target_gguf, target_weights) = load_gguf_and_weights("dspark_ref", &target_spec, false);
    let dspark_gguf = Arc::new(GgufFile::from_bytes(build_mini_dspark_gguf(&dspark_spec)).unwrap());

    let cpu_drafter = CpuDSparkDrafter::from_gguf(dspark_gguf.clone(), target_gguf).unwrap();
    let mut cpu_st = cpu_drafter.new_state();
    let ds_weights = Arc::new(
        DSparkWeights::load_from_gguf_file(
            target_weights.device().clone(),
            dspark_gguf,
            &target_weights,
        )
        .unwrap(),
    );
    let mut gpu_drafter = MetalDSparkDrafter::new(ds_weights, 64, 16).unwrap();

    let n_feats = cpu_drafter.config().n_feats();
    let d = cpu_drafter.config().hidden_size;
    let vocab = cpu_drafter.config().vocab_size as u32;
    let mut seed = 0xD59A_2C00_1234_5678u64;

    let inject_one = |cpu_drafter: &CpuDSparkDrafter,
                      cpu_st: &mut loopy_core::CpuDSparkState,
                      gpu_drafter: &mut MetalDSparkDrafter,
                      pos: usize,
                      s: &mut u64| {
        let feats = det_features(n_feats, d, s);
        let refs: Vec<&[f32]> = feats.iter().map(Vec::as_slice).collect();
        cpu_drafter.inject(cpu_st, pos, &refs).unwrap();
        gpu_drafter.inject_host(pos, &refs).unwrap();
    };

    let check_drafts = |cpu_st: &loopy_core::CpuDSparkState,
                        gpu_drafter: &mut MetalDSparkDrafter,
                        anchor_base: u32,
                        tag: &str| {
        for &k in &[1usize, 3, 7] {
            let anchor = (anchor_base + k as u32 * 13) % vocab;
            let c = cpu_drafter.draft(cpu_st, anchor, k).unwrap();
            let g = gpu_drafter.draft_full(&target_weights, anchor, k).unwrap();
            assert_eq!(g.tokens, c.tokens, "{tag} n_ctx={} k={k} tokens", cpu_st.len());
            for j in 0..k {
                let ld = max_abs_diff(&g.logits[j], &c.logits[j]);
                assert!(
                    ld < 2e-2,
                    "{tag} n_ctx={} k={k} j={j} logits diff {ld} >= 2e-2",
                    cpu_st.len()
                );
                let cd = (g.confidence[j] - c.confidence[j]).abs();
                assert!(
                    cd < 5e-3,
                    "{tag} n_ctx={} k={k} j={j} conf diff {cd} >= 5e-3",
                    cpu_st.len()
                );
            }
        }
    };

    let mut pos = 0usize;
    for &target_ctx in &[1usize, 4, 9, 12] {
        while pos < target_ctx {
            inject_one(&cpu_drafter, &mut cpu_st, &mut gpu_drafter, pos, &mut seed);
            pos += 1;
        }
        assert_eq!(cpu_st.len(), target_ctx);
        assert_eq!(gpu_drafter.len(), target_ctx);
        check_drafts(&cpu_st, &mut gpu_drafter, (target_ctx as u32) * 19 + 5, "forward");
    }

    // Rollback to n_ctx=4, re-inject new features, and verify parity again.
    cpu_st.truncate(4);
    gpu_drafter.truncate(4).unwrap();
    assert_eq!(cpu_st.len(), 4);
    assert_eq!(gpu_drafter.len(), 4);
    for p in 4..6 {
        inject_one(&cpu_drafter, &mut cpu_st, &mut gpu_drafter, p, &mut seed);
    }
    check_drafts(&cpu_st, &mut gpu_drafter, 101, "post-truncate");
}

#[test]
fn dspark_spec_loop_matches_plain_greedy() {
    let _env = DSPARK_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let target_spec = MiniInkling2Spec::default();
    let dspark_spec = MiniDSparkSpec::default();
    let (_dir, _target_gguf, target_weights) = load_gguf_and_weights("dspark_loop", &target_spec, true);
    let dspark_gguf = Arc::new(GgufFile::from_bytes(build_mini_dspark_gguf(&dspark_spec)).unwrap());

    let mut eng = MetalInkling2Engine::with_prefill_chunk(
        target_weights.clone(),
        EngineConfig {
            initial_full_kv_capacity: 128,
            default_chunk_size: 16,
            ..EngineConfig::default()
        },
        16,
    )
    .unwrap();

    // Prompt len 25 forces 2 chunks (16 + 9) and crosses SWA sliding window.
    let prompt: Vec<u32> = (0..25).map(|i| 13 + (i * 19) % 270).collect();
    let max_tokens = 24;
    let plain_cfg = GenerateConfig {
        max_tokens,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        stop_token_ids: Vec::new(),
        eos_token_id: None,
        ..GenerateConfig::default()
    };
    let plain = eng.generate_with_callback(&prompt, &plain_cfg, |_| true).unwrap();
    assert_eq!(plain.token_ids.len(), max_tokens);

    let ds_weights = Arc::new(
        DSparkWeights::load_from_gguf_file(
            target_weights.device().clone(),
            dspark_gguf,
            &target_weights,
        )
        .unwrap(),
    );
    let drafter = MetalDSparkDrafter::new(ds_weights, 128, 32).unwrap();
    eng.attach_dspark(drafter).unwrap();
    assert!(eng.has_dspark());

    for (mode, conf) in [
        (SpecMode::Mtp { draft_len: 1 }, 0.0f32),
        (SpecMode::Mtp { draft_len: 3 }, 0.0f32),
        (SpecMode::Mtp { draft_len: 7 }, 0.0f32),
        (SpecMode::Auto, GenerateConfig::default().draft_conf),
    ] {
        let cfg = GenerateConfig {
            max_tokens,
            sampling: SamplingParams::greedy(),
            spec_mode: mode,
            auto_mtp_draft_len: 7,
            draft_conf: conf,
            stop_token_ids: Vec::new(),
            eos_token_id: None,
            ..GenerateConfig::default()
        };
        let got = eng.generate_with_callback(&prompt, &cfg, |_| true).unwrap();
        assert_eq!(got.token_ids, plain.token_ids, "parity mismatch for {mode:?} conf={conf}");
        assert_eq!(got.stop_reason, StopReason::Length);
        assert!(got.spec_stats.verify_steps > 0, "expected verify steps for {mode:?}");
        if conf == 0.0 {
            assert!(got.spec_stats.drafted > 0, "expected drafted tokens for {mode:?}");
        }
    }

    // Stop token & EOS token stopping parity.
    let stop_tok = plain.token_ids[9];
    let plain_stop = eng
        .generate_with_callback(
            &prompt,
            &GenerateConfig {
                max_tokens,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                stop_token_ids: vec![stop_tok],
                eos_token_id: None,
                ..GenerateConfig::default()
            },
            |_| true,
        )
        .unwrap();
    let dspark_stop = eng
        .generate_with_callback(
            &prompt,
            &GenerateConfig {
                max_tokens,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp { draft_len: 5 },
                draft_conf: 0.0,
                stop_token_ids: vec![stop_tok],
                eos_token_id: None,
                ..GenerateConfig::default()
            },
            |_| true,
        )
        .unwrap();
    assert_eq!(dspark_stop.token_ids, plain_stop.token_ids);
    assert_eq!(dspark_stop.stop_reason, StopReason::Stop);

    let plain_eos = eng
        .generate_with_callback(
            &prompt,
            &GenerateConfig {
                max_tokens,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                stop_token_ids: Vec::new(),
                eos_token_id: Some(stop_tok),
                ..GenerateConfig::default()
            },
            |_| true,
        )
        .unwrap();
    let dspark_eos = eng
        .generate_with_callback(
            &prompt,
            &GenerateConfig {
                max_tokens,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp { draft_len: 5 },
                draft_conf: 0.0,
                stop_token_ids: Vec::new(),
                eos_token_id: Some(stop_tok),
                ..GenerateConfig::default()
            },
            |_| true,
        )
        .unwrap();
    assert_eq!(dspark_eos.token_ids, plain_eos.token_ids);
    assert_eq!(dspark_eos.stop_reason, StopReason::Eos);
}

#[test]
fn dspark_rollback_matches_plain_greedy() {
    let _env = EnvGuard::lock(&[("LOOPY_DSPARK_FIXED_K", "1")]);
    let target_spec = MiniInkling2Spec::default();
    let dspark_spec = MiniDSparkSpec::default();
    let (_dir, _target_gguf, target_weights) =
        load_gguf_and_weights("dspark_rollback", &target_spec, false);
    let dspark_gguf = Arc::new(GgufFile::from_bytes(build_mini_dspark_gguf(&dspark_spec)).unwrap());

    let mut eng = MetalInkling2Engine::new(
        target_weights.clone(),
        EngineConfig {
            initial_full_kv_capacity: 128,
            ..EngineConfig::default()
        },
    )
    .unwrap();

    let prompt: Vec<u32> = (0..10).map(|i| 17 + (i * 23) % 270).collect();
    let max_tokens = 24;
    let plain = eng
        .generate_with_callback(
            &prompt,
            &GenerateConfig {
                max_tokens,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                stop_token_ids: Vec::new(),
                eos_token_id: None,
                ..GenerateConfig::default()
            },
            |_| true,
        )
        .unwrap();

    let ds_weights = Arc::new(
        DSparkWeights::load_from_gguf_file(
            target_weights.device().clone(),
            dspark_gguf,
            &target_weights,
        )
        .unwrap(),
    );
    let drafter = MetalDSparkDrafter::new(ds_weights, 128, 32).unwrap();
    eng.attach_dspark(drafter).unwrap();

    let got = eng
        .generate_with_callback(
            &prompt,
            &GenerateConfig {
                max_tokens,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp { draft_len: 7 },
                stop_token_ids: Vec::new(),
                eos_token_id: None,
                ..GenerateConfig::default()
            },
            |_| true,
        )
        .unwrap();
    assert_eq!(got.token_ids, plain.token_ids);
    assert!(
        got.spec_stats.drafted >= 20,
        "expected fixed k=7 drafts across 24 tokens to force rollbacks, got {:?}",
        got.spec_stats
    );
}
