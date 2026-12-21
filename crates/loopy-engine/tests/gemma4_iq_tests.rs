#![cfg(target_os = "macos")]
//! Dense Gemma 4 with the weight-type mix of gemma-4-31B-it-UD-IQ3_XXS: IQ2_S / IQ2_XS / IQ3_XXS
//! attention, IQ3_S output projection, IQ3_XXS / IQ4_XS MLP and a Q3_K tied embedding. The Metal
//! engine runs these matrices on the Qwen4 quant kernels; the CPU reference decides what is right.

use std::sync::Arc;

use half::f16;
use loopy_core::{greedy_argmax, CpuGemma4Model, CpuKvCache, SamplingParams};
use loopy_engine::{
    generate_with_callback, EngineConfig, Gemma4Engine, GenerateConfig, ModelWeights, SamplingMode,
    SpecMode,
};
use loopy_gguf::{GgufArray, GgufBuilder, GgufFile, GgmlType};
use loopy_metal::MetalDevice;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for c in buf.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
}

fn block_bytes(ty: GgmlType) -> usize {
    match ty {
        GgmlType::IQ2_XS => 74,
        GgmlType::IQ2_S => 82,
        GgmlType::IQ3_XXS => 98,
        GgmlType::IQ3_S => 110,
        GgmlType::IQ4_XS => 136,
        GgmlType::Q3_K => 110,
        GgmlType::Q6_K => 210,
        GgmlType::Q8_0 => 34,
        GgmlType::IQ4_NL => 18,
        _ => unreachable!(),
    }
}

fn block_elems(ty: GgmlType) -> usize {
    match ty {
        GgmlType::Q8_0 | GgmlType::IQ4_NL => 32,
        _ => 256,
    }
}

/// Random raw blocks with a sane f16 block scale.
fn rand_blocks(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    assert_eq!(cols % block_elems(ty), 0);
    let mut rng = Rng::new(seed);
    let bb = block_bytes(ty);
    let nblk = rows * cols / block_elems(ty);
    let mut out = vec![0u8; nblk * bb];
    rng.fill(&mut out);
    for b in 0..nblk {
        let s = 0.5 + rng.uniform();
        let (off, d) = match ty {
            GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS => (0, 0.004 * s),
            GgmlType::IQ3_S => (0, 0.002 * s),
            GgmlType::IQ4_XS => (0, 0.0002 * s),
            GgmlType::Q3_K => (108, 0.002 * s),
            GgmlType::Q6_K => (208, 0.00005 * s),
            GgmlType::Q8_0 | GgmlType::IQ4_NL => (0, 0.001 * s),
            _ => unreachable!(),
        };
        out[b * bb + off..b * bb + off + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn cpu_greedy_run(model: &CpuGemma4Model, prompt: &[u32], max_tokens: usize) -> (Vec<f32>, Vec<u32>) {
    let mut kv = CpuKvCache::new(model.config());
    let outs = model.forward_tokens(prompt, 0, &mut kv).unwrap();
    let prompt_logits = outs.last().unwrap().logits.clone();
    let mut cur = greedy_argmax(&prompt_logits);
    let mut generated = vec![cur];
    let mut pos = prompt.len();
    while generated.len() < max_tokens {
        let out = model.forward_token(cur, pos, &mut kv).unwrap();
        cur = greedy_argmax(&out.logits);
        generated.push(cur);
        pos += 1;
    }
    (prompt_logits, generated)
}

struct Spec {
    d: usize,
    ff: usize,
    vocab: usize,
    n_heads: usize,
    n_kv_swa: usize,
    hd_swa: usize,
    n_kv_full: usize,
    hd_full: usize,
    is_swa: Vec<bool>,
    window: u32,
}

impl Spec {
    /// 4 layers (swa, swa, full, swa) at toy size.
    fn mini() -> Self {
        Spec { d: 512, ff: 1024, vocab: 512, n_heads: 4, n_kv_swa: 2, hd_swa: 64, n_kv_full: 1, hd_full: 128, is_swa: vec![true, true, false, true], window: 12 }
    }
    /// 2 layers with the matrix shapes of gemma-4-31B (about 1 GB of weights).
    fn shape_31b() -> Self {
        Spec { d: 5376, ff: 21504, vocab: 262144, n_heads: 32, n_kv_swa: 16, hd_swa: 256, n_kv_full: 4, hd_full: 512, is_swa: vec![true, false], window: 1024 }
    }
}

/// Full layers have no attn_v (K doubles as V), as in the 31B file.
fn build_gguf(spec: &Spec, embd_ty: GgmlType) -> Vec<u8> {
    let Spec { d, ff, vocab, n_heads, n_kv_swa, hd_swa, n_kv_full, hd_full, .. } = *spec;
    let is_swa = spec.is_swa.clone();
    let kv_counts: Vec<i32> = is_swa.iter().map(|&s| if s { n_kv_swa as i32 } else { n_kv_full as i32 }).collect();
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_u32("gemma4.block_count", is_swa.len() as u32)
        .kv_u32("gemma4.context_length", 4096)
        .kv_u32("gemma4.embedding_length", d as u32)
        .kv_u32("gemma4.feed_forward_length", ff as u32)
        .kv_u32("gemma4.attention.head_count", n_heads as u32)
        .kv_array("gemma4.attention.head_count_kv", GgufArray::I32(kv_counts))
        .kv_u32("gemma4.attention.key_length", hd_full as u32)
        .kv_u32("gemma4.attention.value_length", hd_full as u32)
        .kv_u32("gemma4.attention.key_length_swa", hd_swa as u32)
        .kv_u32("gemma4.attention.value_length_swa", hd_swa as u32)
        .kv_u32("gemma4.rope.dimension_count", hd_full as u32)
        .kv_u32("gemma4.rope.dimension_count_swa", hd_swa as u32)
        .kv_f32("gemma4.rope.freq_base", 1_000_000.0)
        .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("gemma4.final_logit_softcapping", 30.0)
        .kv_u32("gemma4.attention.sliding_window", spec.window)
        .kv_array("gemma4.attention.sliding_window_pattern", GgufArray::Bool(is_swa.clone()));

    let norm = |n: usize, s: u64| -> Vec<f32> {
        let mut r = Rng::new(s);
        (0..n).map(|_| 0.8 + 0.5 * r.uniform()).collect()
    };
    b.add_f32_tensor("output_norm.weight", &[d as u64], &norm(d, 1));
    b.add_raw_tensor("token_embd.weight", &[d as u64, vocab as u64], embd_ty, rand_blocks(embd_ty, vocab, d, 2));
    for (i, &swa) in is_swa.iter().enumerate() {
        let s = 100 * (i as u64 + 1);
        let (hd, n_kv) = if swa { (hd_swa, n_kv_swa) } else { (hd_full, n_kv_full) };
        let (q_rows, kv_rows) = (n_heads * hd, n_kv * hd);
        // Layer 0 takes the common 31B types; later layers take the rarer ones.
        let (qk_ty, v_ty, down_ty) = match i {
            0 => (GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_XXS),
            1 => (GgmlType::IQ2_XS, GgmlType::IQ3_S, GgmlType::IQ4_XS),
            2 => (GgmlType::IQ3_XXS, GgmlType::IQ3_XXS, GgmlType::IQ3_XXS),
            _ => (GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ4_XS),
        };
        let mut raw = |name: &str, rows: usize, cols: usize, ty: GgmlType, seed: u64| {
            b.add_raw_tensor(format!("blk.{i}.{name}.weight"), &[cols as u64, rows as u64], ty, rand_blocks(ty, rows, cols, seed));
        };
        raw("attn_q", q_rows, d, qk_ty, s + 1);
        raw("attn_k", kv_rows, d, qk_ty, s + 2);
        if swa {
            raw("attn_v", kv_rows, d, v_ty, s + 3);
        }
        raw("attn_output", d, q_rows, GgmlType::IQ3_S, s + 4);
        raw("ffn_gate", ff, d, GgmlType::IQ3_XXS, s + 5);
        raw("ffn_up", ff, d, GgmlType::IQ3_XXS, s + 6);
        raw("ffn_down", d, ff, down_ty, s + 7);
        b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &norm(d, s + 10));
        b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &norm(hd, s + 11));
        b.add_f32_tensor(format!("blk.{i}.attn_k_norm.weight"), &[hd as u64], &norm(hd, s + 12));
        b.add_f32_tensor(format!("blk.{i}.post_attention_norm.weight"), &[d as u64], &norm(d, s + 13));
        b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &norm(d, s + 14));
        b.add_f32_tensor(format!("blk.{i}.post_ffw_norm.weight"), &[d as u64], &norm(d, s + 15));
        b.add_f32_tensor(format!("blk.{i}.layer_output_scale.weight"), &[1], &[0.8]);
    }
    b.build()
}

#[test]
fn dense_iq_mix_matches_cpu_reference() {
    let dev = MetalDevice::system_default().expect("Metal device required");
    let gguf = Arc::new(GgufFile::from_bytes(build_gguf(&Spec::mini(), GgmlType::Q3_K)).unwrap());
    let cpu = CpuGemma4Model::from_gguf(Arc::clone(&gguf)).unwrap();

    // Short prompt: every window stays within the 16-token GEMV path.
    // Long prompt: 40 tokens in chunks of 32 runs the prefill GEMM, then an 8-token GEMV chunk.
    // Longest prompt: two 64-token chunks on the half-staged GEMM (f16 inputs), then 22 tokens on
    // the f32 MMA kernel.
    for (prompt_len, chunk) in [(10usize, 16usize), (40, 32), (150, 64)] {
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| 3 + (i * 37) % 500).collect();
        let (cpu_logits, cpu_tokens) = cpu_greedy_run(&cpu, &prompt, 20);

        let weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&gguf)).unwrap();
        let mut engine = Gemma4Engine::from_weights(
            weights,
            EngineConfig { swa_slack: 64, max_batch_tokens: chunk.max(32), ..EngineConfig::default() },
        )
        .unwrap();
        let pre = engine.prefill(&prompt, chunk, SamplingMode::Logits).unwrap();
        let diff = max_abs_diff(pre.logits.as_ref().unwrap(), &cpu_logits);
        assert!(diff < 5e-2, "prompt {prompt_len}: prefill logits differ from the CPU reference by {diff}");
        assert_eq!(pre.next_token_id, cpu_tokens[0], "prompt {prompt_len}: first token");

        let weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&gguf)).unwrap();
        let mut engine = Gemma4Engine::from_weights(
            weights,
            EngineConfig { swa_slack: 64, max_batch_tokens: chunk.max(32), ..EngineConfig::default() },
        )
        .unwrap();
        let out = generate_with_callback(
            &mut engine,
            None,
            &prompt,
            GenerateConfig {
                max_tokens: 20,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                chunk_size: chunk,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(out.token_ids, cpu_tokens, "prompt {prompt_len}: greedy tokens");
    }
}

/// Same check at the 31B matrix shapes. Slow on the CPU side, so it only runs on request:
/// `cargo test -p loopy-engine --release --test gemma4_iq_tests -- --ignored`.
#[test]
#[ignore]
fn dense_iq_mix_31b_shapes_match_cpu_reference() {
    let dev = MetalDevice::system_default().expect("Metal device required");
    let gguf = Arc::new(GgufFile::from_bytes(build_gguf(&Spec::shape_31b(), GgmlType::Q3_K)).unwrap());
    let cpu = CpuGemma4Model::from_gguf(Arc::clone(&gguf)).unwrap();
    let prompt: Vec<u32> = (0..5u32).map(|i| 3 + (i * 7919) % 262000).collect();
    let (cpu_logits, cpu_tokens) = cpu_greedy_run(&cpu, &prompt, 4);

    let weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&gguf)).unwrap();
    let mut engine = Gemma4Engine::from_weights(weights, EngineConfig::default()).unwrap();
    let pre = engine.prefill(&prompt, 16, SamplingMode::Logits).unwrap();
    let gpu_logits = pre.logits.as_ref().unwrap();
    let n_bad = gpu_logits.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(n_bad, 0, "{n_bad} non-finite GPU logits");
    let diff = max_abs_diff(gpu_logits, &cpu_logits);
    assert!(diff < 5e-2, "prefill logits differ from the CPU reference by {diff}");
    assert_eq!(pre.next_token_id, cpu_tokens[0], "first token");

    let weights = ModelWeights::from_gguf(dev, Arc::clone(&gguf)).unwrap();
    let mut engine = Gemma4Engine::from_weights(weights, EngineConfig::default()).unwrap();
    let out = generate_with_callback(
        &mut engine,
        None,
        &prompt,
        GenerateConfig { max_tokens: 4, sampling: SamplingParams::greedy(), spec_mode: SpecMode::Off, chunk_size: 16, ..Default::default() },
        |_| {},
    )
    .unwrap();
    assert_eq!(out.token_ids, cpu_tokens, "greedy tokens");
}

/// Sizes and weight types of a toy MoE Gemma 4 in the mix of gemma-4-26B-A4B-it-UD-IQ3_XXS.
struct MoeSpec {
    d: usize,
    ff: usize,
    moe_ff: usize,
    n_exp: usize,
    top_k: usize,
    vocab: usize,
    n_heads: usize,
    n_kv_swa: usize,
    hd_swa: usize,
    n_kv_full: usize,
    hd_full: usize,
    is_swa: Vec<bool>,
    window: u32,
    /// Amplitude of the router weights. The long-window router computes in half precision, so a
    /// near-uniform router (small amplitude, wide model) lets rank 8 and 9 trade places.
    router_amp: f32,
}

impl MoeSpec {
    /// The dense and expert widths are not multiples of 256, as in the 26B file (2112 and 704).
    fn mini() -> Self {
        MoeSpec { d: 512, ff: 160, moe_ff: 96, n_exp: 12, top_k: 3, vocab: 512, n_heads: 4, n_kv_swa: 2, hd_swa: 64, n_kv_full: 1, hd_full: 128, is_swa: vec![true, true, false, true], window: 12, router_amp: 0.2 }
    }
    /// 2 layers with the matrix shapes of gemma-4-26B-A4B, 16 experts in place of 128 and a
    /// 4096-token vocabulary.
    fn shape_26b() -> Self {
        MoeSpec { d: 2816, ff: 2112, moe_ff: 704, n_exp: 16, top_k: 8, vocab: 4096, n_heads: 16, n_kv_swa: 8, hd_swa: 256, n_kv_full: 2, hd_full: 512, is_swa: vec![true, false], window: 1024, router_amp: 8.0 }
    }
}

/// Q6_K attention and dense gate/up, Q8_0 dense down, fused IQ2_S expert gate/up and IQ4_NL expert
/// down. Layer 1 takes the rare types of the 26B file: Q8_0 attention, IQ3_S gate/up, Q8_0 down.
fn build_moe_gguf(spec: &MoeSpec) -> Vec<u8> {
    let MoeSpec { d, ff, moe_ff, n_exp, top_k, vocab, n_heads, n_kv_swa, hd_swa, n_kv_full, hd_full, .. } = *spec;
    let is_swa = spec.is_swa.clone();
    let kv_counts: Vec<i32> = is_swa.iter().map(|&s| if s { n_kv_swa as i32 } else { n_kv_full as i32 }).collect();
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_u32("gemma4.block_count", is_swa.len() as u32)
        .kv_u32("gemma4.context_length", 4096)
        .kv_u32("gemma4.embedding_length", d as u32)
        .kv_u32("gemma4.feed_forward_length", ff as u32)
        .kv_u32("gemma4.attention.head_count", n_heads as u32)
        .kv_array("gemma4.attention.head_count_kv", GgufArray::I32(kv_counts))
        .kv_u32("gemma4.attention.key_length", hd_full as u32)
        .kv_u32("gemma4.attention.value_length", hd_full as u32)
        .kv_u32("gemma4.attention.key_length_swa", hd_swa as u32)
        .kv_u32("gemma4.attention.value_length_swa", hd_swa as u32)
        .kv_u32("gemma4.rope.dimension_count", hd_full as u32)
        .kv_u32("gemma4.rope.dimension_count_swa", hd_swa as u32)
        .kv_f32("gemma4.rope.freq_base", 1_000_000.0)
        .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("gemma4.final_logit_softcapping", 30.0)
        .kv_u32("gemma4.attention.sliding_window", spec.window)
        .kv_array("gemma4.attention.sliding_window_pattern", GgufArray::Bool(is_swa.clone()));
    // No experts makes a dense model with the same attention and MLP types.
    if n_exp > 0 {
        b = b
            .kv_u32("gemma4.expert_feed_forward_length", moe_ff as u32)
            .kv_u32("gemma4.expert_count", n_exp as u32)
            .kv_u32("gemma4.expert_used_count", top_k as u32);
    }
    // LOOPY_SYN_OLD=1 gives every layer Q8_0 experts, which the Gemma expert kernels decode.
    let old_types = std::env::var("LOOPY_SYN_OLD").is_ok();

    let norm = |n: usize, s: u64| -> Vec<f32> {
        let mut r = Rng::new(s);
        (0..n).map(|_| 0.8 + 0.5 * r.uniform()).collect()
    };
    let sym = |n: usize, amp: f32, s: u64| -> Vec<f32> {
        let mut r = Rng::new(s);
        (0..n).map(|_| amp * (2.0 * r.uniform() - 1.0)).collect()
    };
    b.add_f32_tensor("output_norm.weight", &[d as u64], &norm(d, 1));
    b.add_raw_tensor("token_embd.weight", &[d as u64, vocab as u64], GgmlType::Q6_K, rand_blocks(GgmlType::Q6_K, vocab, d, 2));
    for (i, &swa) in is_swa.iter().enumerate() {
        let s = 100 * (i as u64 + 1);
        let (hd, n_kv) = if swa { (hd_swa, n_kv_swa) } else { (hd_full, n_kv_full) };
        let (q_rows, kv_rows) = (n_heads * hd, n_kv * hd);
        let rare = i == 1;
        let attn_ty = if rare { GgmlType::Q8_0 } else { GgmlType::Q6_K };
        let (gu_ty, dn_ty) = if old_types {
            (GgmlType::Q8_0, GgmlType::Q8_0)
        } else if rare {
            (GgmlType::IQ3_S, GgmlType::Q8_0)
        } else {
            (GgmlType::IQ2_S, GgmlType::IQ4_NL)
        };
        let mut raw = |name: &str, dims: &[usize], rows: usize, cols: usize, ty: GgmlType, seed: u64| {
            let dims: Vec<u64> = dims.iter().map(|&v| v as u64).collect();
            b.add_raw_tensor(format!("blk.{i}.{name}.weight"), &dims, ty, rand_blocks(ty, rows, cols, seed));
        };
        raw("attn_q", &[d, q_rows], q_rows, d, attn_ty, s + 1);
        raw("attn_k", &[d, kv_rows], kv_rows, d, attn_ty, s + 2);
        if swa {
            raw("attn_v", &[d, kv_rows], kv_rows, d, attn_ty, s + 3);
        }
        raw("attn_output", &[q_rows, d], d, q_rows, attn_ty, s + 4);
        raw("ffn_gate", &[d, ff], ff, d, GgmlType::Q6_K, s + 5);
        raw("ffn_up", &[d, ff], ff, d, GgmlType::Q6_K, s + 6);
        raw("ffn_down", &[ff, d], d, ff, GgmlType::Q8_0, s + 7);
        if n_exp > 0 {
            raw("ffn_gate_up_exps", &[d, 2 * moe_ff, n_exp], n_exp * 2 * moe_ff, d, gu_ty, s + 8);
            raw("ffn_down_exps", &[moe_ff, d, n_exp], n_exp * d, moe_ff, dn_ty, s + 9);
        }
        b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &norm(d, s + 10));
        b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &norm(hd, s + 11));
        b.add_f32_tensor(format!("blk.{i}.attn_k_norm.weight"), &[hd as u64], &norm(hd, s + 12));
        b.add_f32_tensor(format!("blk.{i}.post_attention_norm.weight"), &[d as u64], &norm(d, s + 13));
        b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &norm(d, s + 14));
        b.add_f32_tensor(format!("blk.{i}.post_ffw_norm.weight"), &[d as u64], &norm(d, s + 15));
        if n_exp > 0 {
            b.add_f32_tensor(format!("blk.{i}.post_ffw_norm_1.weight"), &[d as u64], &norm(d, s + 16));
            b.add_f32_tensor(format!("blk.{i}.pre_ffw_norm_2.weight"), &[d as u64], &norm(d, s + 17));
            b.add_f32_tensor(format!("blk.{i}.post_ffw_norm_2.weight"), &[d as u64], &norm(d, s + 18));
            b.add_f32_tensor(format!("blk.{i}.ffn_gate_inp.scale"), &[d as u64], &norm(d, s + 19));
            b.add_f32_tensor(format!("blk.{i}.ffn_gate_inp.weight"), &[d as u64, n_exp as u64], &sym(d * n_exp, spec.router_amp, s + 20));
            b.add_f32_tensor(format!("blk.{i}.ffn_down_exps.scale"), &[n_exp as u64], &norm(n_exp, s + 21));
        }
        b.add_f32_tensor(format!("blk.{i}.layer_output_scale.weight"), &[1], &[0.8]);
    }
    b.build()
}

/// The Gemma expert kernels cannot decode IQ2_S, IQ3_S or IQ4_NL, so these experts run on the
/// Inkling 2 kernels. Decode, 16-token prefill windows and long prefill chunks all have to agree
/// with the CPU reference.
#[test]
fn moe_iq_mix_matches_cpu_reference() {
    moe_iq_mix_check(&MoeSpec::mini(), &[(10, 16), (40, 16), (40, 32), (150, 64)], 20, 5e-2);
}

/// Same check at the 26B matrix shapes. Slow on the CPU side, so it only runs on request:
/// `cargo test -p loopy-engine --release --test gemma4_iq_tests -- --ignored`.
#[test]
#[ignore]
fn moe_iq_mix_26b_shapes_match_cpu_reference() {
    moe_iq_mix_check(&MoeSpec::shape_26b(), &[(5, 16), (40, 16), (150, 16), (150, 48), (150, 128)], 6, 1e-1);
}

/// The 26B shapes with all 128 experts, so a long window spreads its tokens thinly: most experts
/// get a handful of tokens (GEMV) and a few get more (partial GEMM tiles). About 7 GB of CPU
/// reference weights. Each case repeats to catch results that change between runs.
#[test]
#[ignore]
fn moe_iq_mix_26b_all_experts_match_cpu_reference() {
    let spec = MoeSpec { n_exp: 128, ..MoeSpec::shape_26b() };
    moe_iq_mix_check(&spec, &[(33, 32), (64, 32), (150, 128)], 4, 1e-1);
}

fn moe_iq_mix_check(spec: &MoeSpec, cases: &[(usize, usize)], max_tokens: usize, tol: f32) {
    let dev = MetalDevice::system_default().expect("Metal device required");
    let gguf = Arc::new(GgufFile::from_bytes(build_moe_gguf(spec)).unwrap());
    let cpu = CpuGemma4Model::from_gguf(Arc::clone(&gguf)).unwrap();
    let vocab = spec.vocab as u32;

    for &(prompt_len, chunk) in cases {
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| 3 + (i * 37) % (vocab - 12)).collect();
        let (cpu_logits, cpu_tokens) = cpu_greedy_run(&cpu, &prompt, max_tokens);

        let weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&gguf)).unwrap();
        let mut engine = Gemma4Engine::from_weights(
            weights,
            EngineConfig { swa_slack: 64, max_batch_tokens: chunk.max(32), ..EngineConfig::default() },
        )
        .unwrap();
        let pre = engine.prefill(&prompt, chunk, SamplingMode::Logits).unwrap();
        let diff = max_abs_diff(pre.logits.as_ref().unwrap(), &cpu_logits);
        let peak = cpu_logits.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!("prompt {prompt_len} chunk {chunk}: max logit diff {diff}, peak |logit| {peak}");
        assert!(diff < tol, "prompt {prompt_len} chunk {chunk}: prefill logits differ from the CPU reference by {diff}");
        assert_eq!(pre.next_token_id, cpu_tokens[0], "prompt {prompt_len} chunk {chunk}: first token");

        let weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&gguf)).unwrap();
        let mut engine = Gemma4Engine::from_weights(
            weights,
            EngineConfig { swa_slack: 64, max_batch_tokens: chunk.max(32), ..EngineConfig::default() },
        )
        .unwrap();
        let out = generate_with_callback(
            &mut engine,
            None,
            &prompt,
            GenerateConfig {
                max_tokens,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Off,
                chunk_size: chunk,
                ..Default::default()
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(out.token_ids, cpu_tokens, "prompt {prompt_len} chunk {chunk}: greedy tokens");
    }
}

/// Teacher-forced check of a real model against another engine's greedy tokens. Reads
/// `LOOPY_GEMMA4_GGUF` and `LOOPY_TF_FILE`, a text file with one prompt per line:
/// `name|prompt ids, comma separated|reference ids, comma separated`. `LOOPY_TF_CHUNK` sets the
/// prefill window of the prompt (default 16). It feeds the reference
/// tokens and prints every step where this engine's top token differs, with the logit gap between
/// its top token and the reference token. A small gap is a near-tie, not a decode fault.
#[test]
#[ignore]
fn real_model_teacher_forced_margins() {
    let (Ok(model), Ok(tf)) = (std::env::var("LOOPY_GEMMA4_GGUF"), std::env::var("LOOPY_TF_FILE")) else {
        eprintln!("set LOOPY_GEMMA4_GGUF and LOOPY_TF_FILE");
        return;
    };
    let ids = |s: &str| -> Vec<u32> { s.split(',').filter(|t| !t.trim().is_empty()).map(|t| t.trim().parse().unwrap()).collect() };
    // Prefill window of the prompt. The reference tokens always go in one at a time.
    let chunk: usize = std::env::var("LOOPY_TF_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let dev = MetalDevice::system_default().expect("Metal device required");
    let gguf = Arc::new(GgufFile::open(&model).unwrap());
    let weights = ModelWeights::from_gguf(dev, Arc::clone(&gguf)).unwrap();
    let mut engine = Gemma4Engine::from_weights(
        weights,
        EngineConfig { max_batch_tokens: chunk, initial_full_kv_capacity: 2304, ..EngineConfig::default() },
    )
    .unwrap();
    for line in std::fs::read_to_string(&tf).unwrap().lines() {
        let parts: Vec<&str> = line.split('|').collect();
        let (name, prompt, reference) = (parts[0], ids(parts[1]), ids(parts[2]));
        let mut out = engine.prefill_at(&prompt, 0, chunk, SamplingMode::Logits).unwrap();
        let (mut agree, mut worst) = (0usize, 0.0f32);
        for (i, &want) in reference.iter().enumerate() {
            let logits = out.logits.as_ref().unwrap();
            let top = greedy_argmax(logits);
            let gap = logits[top as usize] - logits[want as usize];
            if i == 0 {
                let second = logits.iter().enumerate().filter(|&(j, _)| j as u32 != top).map(|(_, &v)| v).fold(f32::MIN, f32::max);
                println!("TF {name} step 0: top {top}, margin over the runner-up {:.4}", logits[top as usize] - second);
            }
            if top == want {
                agree += 1;
            } else {
                worst = worst.max(gap);
                println!("TF {name} step {i}: top {top} ({:.4}), reference {want} ({:.4}), gap {gap:.4}", logits[top as usize], logits[want as usize]);
            }
            if i + 1 < reference.len() {
                out = engine.prefill(&[want], 16, SamplingMode::Logits).unwrap();
            }
        }
        println!("TF {name}: top token equals the reference on {agree}/{} steps, largest gap on a differing step {worst:.4}", reference.len());
    }
}

/// Prefills each prompt of `LOOPY_TF_FILE` `LOOPY_TF_REPEAT` times (default 4) on one engine and
/// prints how far the logits of a repeat sit from the first run. Anything but 0 means a kernel
/// reads memory another kernel is still writing.
#[test]
#[ignore]
fn real_model_prefill_repeats_bit_exact() {
    let (Ok(model), Ok(tf)) = (std::env::var("LOOPY_GEMMA4_GGUF"), std::env::var("LOOPY_TF_FILE")) else {
        eprintln!("set LOOPY_GEMMA4_GGUF and LOOPY_TF_FILE");
        return;
    };
    let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (chunk, repeats) = (env_n("LOOPY_TF_CHUNK", 16), env_n("LOOPY_TF_REPEAT", 4));
    let ids = |s: &str| -> Vec<u32> { s.split(',').filter(|t| !t.trim().is_empty()).map(|t| t.trim().parse().unwrap()).collect() };
    let dev = MetalDevice::system_default().expect("Metal device required");
    let gguf = Arc::new(GgufFile::open(&model).unwrap());
    let weights = ModelWeights::from_gguf(dev, Arc::clone(&gguf)).unwrap();
    let mut engine = Gemma4Engine::from_weights(
        weights,
        EngineConfig { max_batch_tokens: chunk, initial_full_kv_capacity: 2304, ..EngineConfig::default() },
    )
    .unwrap();
    let mut worst = 0.0f32;
    for line in std::fs::read_to_string(&tf).unwrap().lines() {
        let parts: Vec<&str> = line.split('|').collect();
        let (name, prompt) = (parts[0], ids(parts[1]));
        let first = engine.prefill_at(&prompt, 0, chunk, SamplingMode::Logits).unwrap().logits.unwrap();
        let mut diffs = Vec::new();
        for _ in 1..repeats {
            let again = engine.prefill_at(&prompt, 0, chunk, SamplingMode::Logits).unwrap().logits.unwrap();
            diffs.push(max_abs_diff(&first, &again));
        }
        worst = diffs.iter().fold(worst, |m, &v| m.max(v));
        println!("REPEAT {name} ({} tokens, chunk {chunk}): top {}, diffs vs the first run {diffs:?}", prompt.len(), greedy_argmax(&first));
    }
    assert_eq!(worst, 0.0, "prefill logits changed between identical runs");
}

/// Long prompts in windows above 64 tokens at the 26B shapes, repeated on one engine. The logits
/// of every repeat have to equal the first run bit for bit.
#[test]
#[ignore]
fn moe_iq_mix_26b_long_windows_repeat_bit_exact() {
    let dev = MetalDevice::system_default().expect("Metal device required");
    let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let spec = MoeSpec { n_exp: env_n("LOOPY_SYN_EXP", 128), top_k: env_n("LOOPY_SYN_TOPK", 8), ..MoeSpec::shape_26b() };
    let gguf = Arc::new(GgufFile::from_bytes(build_moe_gguf(&spec)).unwrap());
    let mut bad = 0;
    for (prompt_len, chunk) in [(400usize, 64usize), (400, 96), (700, 96), (700, 80), (700, 112)] {
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| 3 + (i * 37) % 4000).collect();
        let weights = ModelWeights::from_gguf(dev.clone(), Arc::clone(&gguf)).unwrap();
        let mut engine = Gemma4Engine::from_weights(
            weights,
            EngineConfig { max_batch_tokens: chunk, profile: std::env::var("LOOPY_SYN_PROFILE").is_ok(), ..EngineConfig::default() },
        )
        .unwrap();
        let first = engine.prefill_at(&prompt, 0, chunk, SamplingMode::Logits).unwrap().logits.unwrap();
        let diffs: Vec<f32> = (0..3)
            .map(|_| max_abs_diff(&first, &engine.prefill_at(&prompt, 0, chunk, SamplingMode::Logits).unwrap().logits.unwrap()))
            .collect();
        println!("REPEAT prompt {prompt_len} chunk {chunk}: diffs vs the first run {diffs:?}");
        bad += diffs.iter().filter(|&&v| v != 0.0).count();
    }
    assert_eq!(bad, 0, "logits changed between identical runs");
}
