use std::path::PathBuf;
use std::sync::Arc;

fn cached_gemma4_mtp_path() -> Option<PathBuf> {
    let base = ["LOOPY_MODELS_DIR", "LOOPY_MODEL_DIR"]
        .into_iter()
        .find_map(std::env::var_os)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|h| PathBuf::from(h).join(".cache").join("loopy").join("models"))
        })?;
    [
        base.join("MTP").join("mtp-gemma-4-26B-A4B-it-Q8_0.gguf"),
        base.join("mtp-gemma-4-26B-A4B-it-Q8_0.gguf"),
    ]
    .into_iter()
    .find(|p| p.exists())
}

use loopy_core::{
    detect_architecture, gelu_tanh, greedy_argmax, rms_norm, rope_neox_inplace, softmax_inplace,
    CpuGemma4Assistant, CpuGemma4Model, CpuKvCache, CpuQwen4Model, CpuQwen4State, DraftShortlist,
    GemmaConfig, GemmaFamily, GemmaVariant, ModelArch, PleHasher, Qwen4Config, Sampler,
    SamplingParams, SuffixDrafter, SuffixDrafterConfig, DEFAULT_SHORTLIST_SIZE,
};
use loopy_gguf::{
    build_mini_gemma4_assistant_gguf, build_mini_gemma4_moe_gguf, build_mini_qwen4_gguf,
    dequantize_row, GgufArray, GgufBuilder, GgufFile, MiniGemma4AssistantSpec, MiniGemma4MoeSpec,
    MiniQwen4Spec, Tokenizer,
};

#[test]
fn test_ops_rmsnorm_gelu_rope_proportional() {
    let x = [1.0f32, -2.0, 3.0, -4.0];
    let w = [2.0f32, 0.5, 1.0, 1.5];
    let mut out = [0.0f32; 4];
    rms_norm(&x, Some(&w), 1e-6, &mut out);
    let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-6f32).sqrt();
    for i in 0..4 {
        assert!((out[i] - (x[i] / rms) * w[i]).abs() < 1e-6);
    }

    // Parameterless RMSNorm
    rms_norm(&x, None, 1e-6, &mut out);
    for i in 0..4 {
        assert!((out[i] - (x[i] / rms)).abs() < 1e-6);
    }

    assert!((gelu_tanh(0.0) - 0.0).abs() < 1e-6);
    assert!((gelu_tanh(1.0) - 0.841192).abs() < 1e-4);

    // Proportional RoPE: pairs 0..2 rotated, pairs 2..4 (rope_freqs=1e30 or inf) unrotated!
    let mut head = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let orig = head;
    let rf = [1.0f32, 1.0, 1.0e30, f32::INFINITY];
    rope_neox_inplace(&mut head, 5, 1_000_000.0, 8, Some(&rf));
    assert!((head[0] - orig[0]).abs() > 1e-4); // rotated
    assert!((head[2] - orig[2]).abs() < 1e-7); // unrotated (1e30)
    assert!((head[3] - orig[3]).abs() < 1e-7); // unrotated (inf)
    assert!((head[6] - orig[6]).abs() < 1e-7); // split half unrotated
    assert!((head[7] - orig[7]).abs() < 1e-7);

    let mut logits = [1.0f32, 2.0, 3.0];
    softmax_inplace(&mut logits);
    assert!((logits.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(logits[2] > logits[1] && logits[1] > logits[0]);
}

#[test]
fn test_gemma_config_variants_and_real_assistant() {
    let moe_spec = MiniGemma4MoeSpec::default();
    let moe_gguf = GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&moe_spec)).unwrap();
    let cfg = GemmaConfig::from_gguf(&moe_gguf).unwrap();
    assert_eq!(cfg.family, GemmaFamily::Gemma4);
    assert_eq!(cfg.variant, GemmaVariant::Gemma4MoE);
    assert!(cfg.is_moe());
    assert_eq!(cfg.n_layers, 2);
    assert_eq!(cfg.hidden_size, 256);
    assert!(!cfg.layers[0].k_eq_v);
    assert!(cfg.layers[1].k_eq_v);
    assert_eq!(cfg.attn_scale, 1.0);
    assert_eq!(cfg.final_logit_softcap, Some(30.0));
    let stats = cfg.estimate_params(&moe_gguf);
    assert!(stats.active_params < stats.total_params);

    // Gemma 4 Edge PLE + shared KV config parsing
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_u32("gemma4.block_count", 6)
        .kv_u32("gemma4.embedding_length", 128)
        .kv_u32("gemma4.feed_forward_length", 256)
        .kv_u32("gemma4.attention.head_count", 4)
        .kv_u32("gemma4.attention.head_count_kv", 2)
        .kv_u32("gemma4.attention.shared_kv_layers", 2)
        .kv_u32("gemma4.embedding_length_per_layer_input", 64)
        .kv_array(
            "gemma4.attention.sliding_window_pattern",
            GgufArray::Bool(vec![true, true, true, false, true, false]),
        );
    b.add_f32_tensor("token_embd.weight", &[128, 32], &vec![0.0; 128 * 32]);
    let ple_gguf = GgufFile::from_bytes(b.build()).unwrap();
    let ple_cfg = GemmaConfig::from_gguf(&ple_gguf).unwrap();
    assert_eq!(ple_cfg.variant, GemmaVariant::Gemma4EdgePle);
    assert!(ple_cfg.has_ple());
    assert_eq!(ple_cfg.layers[4].kv_source_layer, Some(2));
    assert_eq!(ple_cfg.layers[5].kv_source_layer, Some(3));

    // Gemma 3 config parsing
    let mut g3 = GgufBuilder::new()
        .kv_str("general.architecture", "gemma3")
        .kv_u32("gemma3.block_count", 6)
        .kv_u32("gemma3.embedding_length", 128)
        .kv_u32("gemma3.feed_forward_length", 256)
        .kv_u32("gemma3.attention.head_count", 4)
        .kv_u32("gemma3.attention.head_count_kv", 2)
        .kv_u32("gemma3.attention.key_length", 32);
    g3.add_f32_tensor("token_embd.weight", &[128, 32], &vec![0.0; 128 * 32]);
    let g3_gguf = GgufFile::from_bytes(g3.build()).unwrap();
    let g3_cfg = GemmaConfig::from_gguf(&g3_gguf).unwrap();
    assert_eq!(g3_cfg.family, GemmaFamily::Gemma3);
    assert_eq!(g3_cfg.variant, GemmaVariant::Gemma3);
    assert_eq!(
        g3_cfg.sliding_window_pattern,
        vec![true, true, true, true, true, false]
    );

    if let Some(real_mtp) = cached_gemma4_mtp_path() {
        let gguf = GgufFile::open(&real_mtp).unwrap();
        let acfg = GemmaConfig::from_gguf(&gguf).unwrap();
        assert_eq!(acfg.variant, GemmaVariant::Gemma4Assistant);
        assert_eq!(acfg.n_layers, 4);
        assert_eq!(acfg.hidden_size, 1024);
        assert_eq!(acfg.hidden_size_out, 2816);
        assert_eq!(acfg.feed_forward_length, 8192);
        assert_eq!(acfg.sliding_window_pattern, vec![true, true, true, false]);
    }
}

#[test]
fn test_cpu_gemma4_moe_and_assistant_forward_and_rollback() {
    let moe_spec = MiniGemma4MoeSpec::default();
    let moe_gguf = Arc::new(GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&moe_spec)).unwrap());
    let model = CpuGemma4Model::from_gguf(moe_gguf).unwrap();

    let asst_spec = MiniGemma4AssistantSpec::for_main(&moe_spec);
    let asst_gguf =
        Arc::new(GgufFile::from_bytes(build_mini_gemma4_assistant_gguf(&asst_spec)).unwrap());
    let assistant = CpuGemma4Assistant::from_gguf(asst_gguf).unwrap();

    let mut kv = CpuKvCache::new(model.config());
    let prompt = [2u32, 105, 120, 121, 122];
    let outputs = model.forward_tokens(&prompt, 0, &mut kv).unwrap();
    assert_eq!(outputs.len(), prompt.len());
    assert_eq!(kv.len(), prompt.len());

    let last = outputs.last().unwrap();
    assert_eq!(last.logits.len(), 256);
    assert_eq!(last.h_nextn.len(), 256);
    assert!(last.logits.iter().all(|v| v.is_finite() && v.abs() <= 30.0));

    let next_tok = greedy_argmax(&last.logits);
    assert!(next_tok < 256);

    // Run assistant MTP step using main layer 0 (SWA) and layer 1 (Full) KV caches
    let main_swa = model.config().last_swa_layer().unwrap();
    let main_full = model.config().last_full_layer().unwrap();
    let emb = model.embedding_vector(next_tok).unwrap();
    let step0 = assistant
        .forward_step(&emb, prompt.len(), &last.h_nextn, &kv, main_swa, main_full)
        .unwrap();
    assert_eq!(step0.logits.len(), 256);
    assert_eq!(step0.h_next.len(), 256);
    assert!(step0.logits.iter().all(|v| v.is_finite()));
    let draft_tok = greedy_argmax(&step0.logits);

    // Test speculative KV rollback determinism
    let saved_len = kv.len();
    let spec_out1 = model.forward_token(next_tok, saved_len, &mut kv).unwrap();
    let _spec_out2 = model
        .forward_token(draft_tok, saved_len + 1, &mut kv)
        .unwrap();
    assert_eq!(kv.len(), saved_len + 2);

    // Roll back to saved_len + 1 and re-run draft_tok -> must match bit-exact
    kv.truncate_to(saved_len + 1);
    let rerun = model
        .forward_token(draft_tok, saved_len + 1, &mut kv)
        .unwrap();
    assert_eq!(rerun.logits, _spec_out2.logits);
    assert_eq!(rerun.h_nextn, _spec_out2.h_nextn);

    // Full rollback to saved_len and re-run next_tok
    kv.truncate_to(saved_len);
    let rerun_first = model.forward_token(next_tok, saved_len, &mut kv).unwrap();
    assert_eq!(rerun_first.logits, spec_out1.logits);
}

#[test]
fn test_swa_ring_buffer_wrap_and_rollback() {
    let spec = MiniGemma4MoeSpec {
        sliding_window: 4,
        ..MiniGemma4MoeSpec::d128_q8_embd()
    };
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&spec)).unwrap());
    let model = CpuGemma4Model::from_gguf(gguf).unwrap();
    let mut kv = CpuKvCache::new(model.config());

    for pos in 0..10 {
        let out = model.forward_token((pos as u32) + 10, pos, &mut kv).unwrap();
        assert!(out.logits.iter().all(|v| v.is_finite()));
    }
    let swa_range = kv.window_range(0, 9);
    assert_eq!(swa_range, 6..=9);
    let full_range = kv.window_range(1, 9);
    assert_eq!(full_range, 0..=9);

    // Roll back 2 tokens across wrap boundary
    let o8 = model.forward_token(42, 10, &mut kv).unwrap();
    let _o9 = model.forward_token(43, 11, &mut kv).unwrap();
    kv.truncate_to(10);
    let o8_b = model.forward_token(42, 10, &mut kv).unwrap();
    assert_eq!(o8.logits, o8_b.logits);
}

#[test]
fn test_sampling_variants() {
    let logits = [0.1f32, 0.2, 5.0, 4.5, -10.0];
    assert_eq!(greedy_argmax(&logits), 2);

    let mut greedy = Sampler::new(SamplingParams::greedy());
    assert_eq!(greedy.sample(&logits), 2);

    let mut top_k = Sampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 2,
        top_p: 1.0,
        min_p: 0.0,
        seed: 123,
        ..SamplingParams::default()
    });
    for _ in 0..20 {
        let tok = top_k.sample(&logits);
        assert!(tok == 2 || tok == 3);
    }

    let mut min_p = Sampler::new(SamplingParams {
        temperature: 0.5,
        top_k: 0,
        top_p: 0.95,
        min_p: 0.9,
        seed: 99,
        ..SamplingParams::default()
    });
    for _ in 0..20 {
        let tok = min_p.sample(&logits);
        assert!(tok == 2 || tok == 3);
    }
}

#[test]
fn test_suffix_drafter_recency_and_adaptive_cutoff() {
    let mut drafter = SuffixDrafter::new(SuffixDrafterConfig {
        max_draft_len: 4,
        min_match_len: 2,
        max_match_len: 4,
        max_history: 256,
    });
    // Push pattern A: [10, 20, 30, 99, 98], then more recent pattern B: [10, 20, 30, 77, 76], then suffix [10, 20, 30]
    drafter.push_slice(&[10, 20, 30, 99, 98, 1, 2, 10, 20, 30, 77, 76, 3, 10, 20, 30]);
    let mut buf = [0u32; 4];
    let n = drafter.propose(&mut buf);
    assert!(n >= 2);
    assert_eq!(&buf[..2], &[77, 76]); // Most recent match preferred
    assert!(drafter.has_high_confidence_match());

    // Repeated 0-acceptances shrink draft limit and trigger cooldown
    for _ in 0..6 {
        drafter.record_outcome(3, 0);
    }
    assert!(drafter.current_draft_limit() < 4);
    assert_eq!(drafter.propose(&mut buf), 0); // In cooldown

    // Strong acceptances recover draft limit
    for _ in 0..4 {
        drafter.record_outcome(3, 3);
    }
    assert!(drafter.current_draft_limit() > 1);
}

#[test]
fn test_cpu_gemma4_dense_forward() {
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_u32("gemma4.block_count", 1)
        .kv_u32("gemma4.embedding_length", 32)
        .kv_u32("gemma4.feed_forward_length", 64)
        .kv_u32("gemma4.attention.head_count", 2)
        .kv_u32("gemma4.attention.head_count_kv", 1)
        .kv_u32("gemma4.attention.key_length", 16)
        .kv_u32("gemma4.attention.value_length", 16)
        .kv_u32("gemma4.attention.key_length_swa", 16)
        .kv_u32("gemma4.attention.value_length_swa", 16)
        .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("gemma4.final_logit_softcapping", 30.0)
        .kv_array(
            "gemma4.attention.sliding_window_pattern",
            GgufArray::Bool(vec![true]),
        );
    b.add_f32_tensor("output_norm.weight", &[32], &[1.0; 32]);
    b.add_f32_tensor("token_embd.weight", &[32, 16], &vec![0.1; 32 * 16]);
    b.add_f32_tensor("blk.0.attn_norm.weight", &[32], &[1.0; 32]);
    b.add_f32_tensor("blk.0.attn_q.weight", &[32, 32], &vec![0.05; 32 * 32]);
    b.add_f32_tensor("blk.0.attn_q_norm.weight", &[16], &[1.0; 16]);
    b.add_f32_tensor("blk.0.attn_k.weight", &[32, 16], &vec![0.05; 32 * 16]);
    b.add_f32_tensor("blk.0.attn_k_norm.weight", &[16], &[1.0; 16]);
    b.add_f32_tensor("blk.0.attn_v.weight", &[32, 16], &vec![0.05; 32 * 16]);
    b.add_f32_tensor("blk.0.attn_output.weight", &[32, 32], &vec![0.05; 32 * 32]);
    b.add_f32_tensor("blk.0.post_attention_norm.weight", &[32], &[1.0; 32]);
    b.add_f32_tensor("blk.0.ffn_norm.weight", &[32], &[1.0; 32]);
    b.add_f32_tensor("blk.0.ffn_gate.weight", &[32, 64], &vec![0.05; 32 * 64]);
    b.add_f32_tensor("blk.0.ffn_up.weight", &[32, 64], &vec![0.05; 32 * 64]);
    b.add_f32_tensor("blk.0.ffn_down.weight", &[64, 32], &vec![0.05; 64 * 32]);
    b.add_f32_tensor("blk.0.post_ffw_norm.weight", &[32], &[1.0; 32]);
    b.add_f32_tensor("blk.0.layer_output_scale.weight", &[1], &[1.0]);

    let gguf = Arc::new(GgufFile::from_bytes(b.build()).unwrap());
    let model = CpuGemma4Model::from_gguf(gguf).unwrap();
    assert_eq!(model.config().variant, GemmaVariant::Gemma4Dense);
    let mut kv = CpuKvCache::new(model.config());
    let out = model.forward_token(2, 0, &mut kv).unwrap();
    assert_eq!(out.logits.len(), 16);
    assert!(out.logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_draft_shortlist_dynamic_and_scores() {
    // 1. Uniform scores (Gemma 4 style): control/byte/single-char first, then ascending rank order.
    let mut b = GgufBuilder::new();
    let tokens: Vec<String> = (0..64).map(|i| format!("tok_{i}")).collect();
    let mut tokens_mut = tokens;
    tokens_mut[0] = "<pad>".into();
    tokens_mut[1] = "<eos>".into();
    tokens_mut[2] = "<bos>".into();
    tokens_mut[50] = "▁hello".into();
    tokens_mut[51] = "hello".into();
    tokens_mut[52] = "▁Hello".into();
    tokens_mut[53] = "hellos".into();
    let token_types: Vec<i32> = (0..64)
        .map(|i| if i < 3 { 3 } else { 1 })
        .collect();
    let uniform_scores = vec![-1000.0f32; 64];
    b = b
        .kv_str("general.architecture", "gemma4")
        .kv_str("tokenizer.ggml.model", "llama")
        .kv_u32("tokenizer.ggml.bos_token_id", 2)
        .kv_u32("tokenizer.ggml.eos_token_id", 1)
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens_mut))
        .kv_array("tokenizer.ggml.scores", GgufArray::F32(uniform_scores))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(token_types));
    let gguf = GgufFile::from_bytes(b.build()).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();

    let mut sl = DraftShortlist::from_tokenizer(&tok, 16);
    assert_eq!(sl.len(), 16);
    assert!(sl.contains(0) && sl.contains(1) && sl.contains(2));
    assert!(!sl.contains(50));

    // Merge "▁hello" (50) and check sibling tokens (51, 52, 53) get promoted into dynamic tail.
    let updates = sl.merge_context_tokens(&[50], Some(&tok));
    assert!(!updates.is_empty());
    assert!(sl.contains(50) && sl.contains(51) && sl.contains(52) && sl.contains(53));

    // Duplicate push is a no-op; out-of-range push is a no-op.
    assert_eq!(sl.push_token(50), None);
    assert_eq!(sl.push_token(999), None);

    // Reset restores static base shortlist.
    sl.reset_dynamic();
    assert!(!sl.contains(50));
    assert!(sl.contains(0) && sl.contains(1) && sl.contains(2));

    // 2. SentencePiece scores with meaningful variance: highest-score non-unused tokens prioritized.
    let mut b2 = GgufBuilder::new();
    let tokens2: Vec<String> = (0..32)
        .map(|i| if i == 25 { "<unused99>".into() } else { format!("sp_{i}") })
        .collect();
    let types2: Vec<i32> = (0..32).map(|i| if i < 2 { 3 } else { 1 }).collect();
    let mut scores2 = vec![-50.0f32; 32];
    scores2[25] = 100.0; // unused should be skipped
    scores2[20] = -1.0;
    scores2[21] = -2.0;
    b2 = b2
        .kv_str("general.architecture", "gemma3")
        .kv_str("tokenizer.ggml.model", "llama")
        .kv_u32("tokenizer.ggml.bos_token_id", 1)
        .kv_u32("tokenizer.ggml.eos_token_id", 0)
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens2))
        .kv_array("tokenizer.ggml.scores", GgufArray::F32(scores2))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(types2));
    let gguf2 = GgufFile::from_bytes(b2.build()).unwrap();
    let tok2 = Tokenizer::from_gguf(&gguf2).unwrap();
    let sl2 = DraftShortlist::from_tokenizer(&tok2, 8);
    assert!(sl2.contains(0) && sl2.contains(1));
    assert!(sl2.contains(20) && sl2.contains(21));
    assert!(!sl2.contains(25));
}

#[test]
fn test_draft_shortlist_real_gemma4_gguf_if_present() {
    let Some(path) = cached_gemma4_mtp_path() else {
        return;
    };
    let gguf = GgufFile::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    let mut sl = DraftShortlist::from_tokenizer(&tok, DEFAULT_SHORTLIST_SIZE);
    assert_eq!(sl.len(), DEFAULT_SHORTLIST_SIZE);
    // Essential Gemma 4 tokens: EOS(1), BOS(2), <turn|>(106), <0x00>(238), '▁' single char.
    assert!(sl.contains(1));
    assert!(sl.contains(2));
    assert!(sl.contains(106));
    assert!(sl.contains(238));
    if let Some(sp) = tok.token_to_id("▁") {
        assert!(sl.contains(sp));
    }
    let prompt_ids = tok.encode("fn main() { println!(\"hello\"); }", true).unwrap();
    sl.merge_context_tokens(&prompt_ids, Some(&tok));
    for &id in &prompt_ids {
        assert!(sl.contains(id));
    }
}

#[test]
fn test_detect_architecture_and_qwen4_config() {
    let moe_gguf =
        GgufFile::from_bytes(build_mini_gemma4_moe_gguf(&MiniGemma4MoeSpec::default())).unwrap();
    assert_eq!(detect_architecture(&moe_gguf).unwrap(), ModelArch::Gemma4);

    let asst_gguf = GgufFile::from_bytes(build_mini_gemma4_assistant_gguf(
        &MiniGemma4AssistantSpec::for_main(&MiniGemma4MoeSpec::default()),
    ))
    .unwrap();
    assert_eq!(detect_architecture(&asst_gguf).unwrap(), ModelArch::Gemma4);

    let q4_spec = MiniQwen4Spec::default();
    let q4_gguf = GgufFile::from_bytes(build_mini_qwen4_gguf(&q4_spec)).unwrap();
    assert_eq!(detect_architecture(&q4_gguf).unwrap(), ModelArch::Qwen4);

    let cfg = Qwen4Config::from_gguf(&q4_gguf).unwrap();
    assert_eq!(cfg.arch, "qwen4exp");
    assert_eq!(cfg.block_count, 5);
    assert_eq!(cfg.nextn_predict_layers, 1);
    assert_eq!(cfg.n_trunk_layers, 4);
    assert_eq!(cfg.hidden_size, 256);
    assert_eq!(cfg.hc_count, 4);
    assert_eq!(cfg.hc_dim(), 1024);
    assert_eq!(cfg.hc_low_rank, 32);
    assert_eq!(cfg.n_heads, 4);
    assert_eq!(cfg.n_kv_heads, 2);
    assert_eq!(cfg.head_dim, 32);
    assert_eq!(cfg.value_dim, 32);
    assert_eq!(cfg.rope_dim, 16);
    assert_eq!(cfg.n_experts, 8);
    assert_eq!(cfg.n_experts_used, 2);
    assert_eq!(cfg.expert_ff, 256);
    assert_eq!(cfg.shared_expert_ff, 64);
    assert_eq!(cfg.ssm_conv_kernel, 4);
    assert_eq!(cfg.ssm_state_size, 32);
    assert_eq!(cfg.ssm_group_count, 2);
    assert_eq!(cfg.ssm_time_step_rank, 4);
    assert_eq!(cfg.ssm_inner_size, 128);
    assert_eq!(cfg.indexer_n_heads, 2);
    assert_eq!(cfg.indexer_head_dim, 32);
    assert_eq!(cfg.indexer_top_k, 8);
    assert_eq!(cfg.compress_ratios, vec![0, 0, 0, 4, 4]);
    assert_eq!(cfg.ple_layers, vec![1]);
    assert_eq!(cfg.ple_ngram_size, 3);
    assert_eq!(cfg.ple_heads_per_ngram, 2);
    assert_eq!(cfg.ple_n_heads(), 4);
    assert_eq!(cfg.ple_head_dim, 64);
    assert_eq!(cfg.ple_dim(), 256);
    assert_eq!(cfg.ple_conv_kernel, 4);
    assert_eq!(cfg.ple_conv_history(), 9);
    assert_eq!(cfg.gdn_layer_count(), 3);
    assert_eq!(cfg.qsa_layer_count(), 1);
    assert!(cfg.has_ple());
    assert!(cfg.has_mtp());
    assert!(cfg.layers[0].is_recurrent && !cfg.layers[0].has_ple);
    assert!(cfg.layers[1].is_recurrent && cfg.layers[1].has_ple);
    assert!(cfg.layers[2].is_recurrent && !cfg.layers[2].has_ple);
    assert!(!cfg.layers[3].is_recurrent && cfg.layers[3].compress_ratio == 4 && !cfg.layers[3].is_mtp);
    assert!(!cfg.layers[4].is_recurrent && cfg.layers[4].compress_ratio == 4 && cfg.layers[4].is_mtp);

    let stats = cfg.estimate_params(&q4_gguf);
    assert!(stats.active_params < stats.total_params);
    assert!(stats.active_bytes_per_token < stats.total_tensor_bytes);

    // Fallback recurrent_layers / compress_ratios derivation from full_attention_interval
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "qwen4exp")
        .kv_u32("qwen4exp.block_count", 5)
        .kv_u32("qwen4exp.nextn_predict_layers", 1)
        .kv_u32("qwen4exp.embedding_length", 64)
        .kv_u32("qwen4exp.attention.head_count", 4)
        .kv_u32("qwen4exp.attention.head_count_kv", 2)
        .kv_u32("qwen4exp.attention.key_length", 16)
        .kv_u32("qwen4exp.attention.value_length", 16)
        .kv_u32("qwen4exp.full_attention_interval", 4)
        .kv_u32("qwen4exp.rope.dimension_count", 8)
        .kv_u32("qwen4exp.expert_count", 4)
        .kv_u32("qwen4exp.expert_used_count", 2)
        .kv_u32("qwen4exp.expert_feed_forward_length", 32)
        .kv_u32("qwen4exp.ssm.state_size", 16)
        .kv_u32("qwen4exp.ssm.group_count", 2)
        .kv_u32("qwen4exp.ssm.time_step_rank", 4);
    b.add_f32_tensor("token_embd.weight", &[64, 32], &vec![0.0; 64 * 32]);
    let fb_gguf = GgufFile::from_bytes(b.build()).unwrap();
    let fb_cfg = Qwen4Config::from_gguf(&fb_gguf).unwrap();
    assert_eq!(fb_cfg.gdn_layer_count(), 3);
    assert_eq!(fb_cfg.qsa_layer_count(), 1);
    assert!(!fb_cfg.layers[4].is_recurrent);
    assert_eq!(fb_cfg.compress_ratios, vec![0, 0, 0, 4, 4]);
}

#[test]
fn test_ple_hasher_exact_cut_and_gather() {
    let eos = 256u32;
    let m = [23_703_573_157_769u64, 20_109_073_645_365, 8_052_911_324_071];
    let vocab = vec![37u64, 41, 43, 47];
    let offsets = vec![0u64, 37, 78, 121];
    let hasher = PleHasher {
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 4,
        eos_token_id: eos,
        layer_multipliers: m.to_vec(),
        head_offsets: offsets.clone(),
        head_vocab_sizes: vocab.clone(),
    };

    let expected_for = |c0: u32, c1: u32, c2: u32| -> Vec<u64> {
        let mixed2 = (c0 as u64).wrapping_mul(m[0]) ^ (c1 as u64).wrapping_mul(m[1]);
        let mixed3 = mixed2 ^ (c2 as u64).wrapping_mul(m[2]);
        vec![
            (mixed2 % vocab[0]) + offsets[0],
            (mixed2 % vocab[1]) + offsets[1],
            (mixed3 % vocab[2]) + offsets[2],
            (mixed3 % vocab[3]) + offsets[3],
        ]
    };

    // Sequence with EOS at index 3:
    // pos 0: ctx = [10, eos, eos]
    // pos 1: ctx = [20, 10, eos]
    // pos 2: ctx = [30, 20, 10]
    // pos 3 (tok == eos): EOS at p does NOT cut its own context -> ctx = [eos, 30, 20]
    // pos 4 (prev at s=1 is eos): cut triggers at s=1 -> ctx = [40, eos, eos]
    // pos 5 (prev at s=2 is eos): cut triggers at s=2 -> ctx = [50, 40, eos]
    let seq = [10u32, 20, 30, eos, 40, 50];
    assert_eq!(hasher.hash_rows(&seq, 0).unwrap(), expected_for(10, eos, eos));
    assert_eq!(hasher.hash_rows(&seq, 1).unwrap(), expected_for(20, 10, eos));
    assert_eq!(hasher.hash_rows(&seq, 2).unwrap(), expected_for(30, 20, 10));
    assert_eq!(hasher.hash_rows(&seq, 3).unwrap(), expected_for(eos, 30, 20));
    assert_eq!(hasher.hash_rows(&seq, 4).unwrap(), expected_for(40, eos, eos));
    assert_eq!(hasher.hash_rows(&seq, 5).unwrap(), expected_for(50, 40, eos));

    // Verify Q5_0 host PLE gather on MiniQwen4Spec: multi-token vs single-token bit-exact parity
    let q4_gguf = GgufFile::from_bytes(build_mini_qwen4_gguf(&MiniQwen4Spec::default())).unwrap();
    let cfg = Qwen4Config::from_gguf(&q4_gguf).unwrap();
    let cfg_hasher = cfg.ple_hasher().unwrap();
    let ple_dim = cfg_hasher.output_dim();
    let mut batch_out = vec![0.0f32; seq.len() * ple_dim];
    cfg_hasher
        .gather_ple_rows_f32(&q4_gguf, &seq, 0, seq.len(), &mut batch_out)
        .unwrap();
    for pos in 0..seq.len() {
        let mut single_out = vec![0.0f32; ple_dim];
        cfg_hasher
            .gather_ple_rows_f32(&q4_gguf, &seq, pos, 1, &mut single_out)
            .unwrap();
        assert_eq!(
            &batch_out[pos * ple_dim..(pos + 1) * ple_dim],
            single_out.as_slice()
        );
    }

    // Verify optional per_layer_token_embd.scale is applied
    let total_rows: usize = vocab.iter().map(|&v| v as usize).sum();
    let mut table_vals = vec![0.0f32; total_rows * 4];
    for r in 0..total_rows {
        for j in 0..4 {
            table_vals[r * 4 + j] = (r as f32) * 0.1 + (j as f32);
        }
    }
    let mut b_unscaled = GgufBuilder::new();
    b_unscaled.add_f32_tensor("per_layer_token_embd.weight", &[4, total_rows as u64], &table_vals);
    let gguf_unscaled = GgufFile::from_bytes(b_unscaled.build()).unwrap();

    let mut b_scaled = GgufBuilder::new();
    b_scaled.add_f32_tensor("per_layer_token_embd.weight", &[4, total_rows as u64], &table_vals);
    b_scaled.add_f32_tensor("per_layer_token_embd.scale", &[1], &[2.5f32]);
    let gguf_scaled = GgufFile::from_bytes(b_scaled.build()).unwrap();

    let mut out_u = vec![0.0f32; 16];
    let mut out_s = vec![0.0f32; 16];
    hasher
        .gather_ple_rows_f32(&gguf_unscaled, &seq, 3, 1, &mut out_u)
        .unwrap();
    hasher
        .gather_ple_rows_f32(&gguf_scaled, &seq, 3, 1, &mut out_s)
        .unwrap();
    for i in 0..16 {
        assert!((out_s[i] - 2.5 * out_u[i]).abs() < 1e-6);
    }
}

#[test]
fn test_cpu_qwen4_forward_prefill_parity_sparse_qsa_rollback_and_mtp() {
    let spec = MiniQwen4Spec::default();
    let gguf = Arc::new(GgufFile::from_bytes(build_mini_qwen4_gguf(&spec)).unwrap());
    let model = CpuQwen4Model::from_gguf(gguf.clone()).unwrap();
    let cfg = model.config();

    // 1. Verify token_embd lookup has NO sqrt(d) scaling
    let tok_test = 42u32;
    let emb = model.embedding_vector(tok_test).unwrap();
    let te_info = gguf.require_tensor("token_embd.weight").unwrap();
    let row_bytes = te_info
        .ggml_type
        .row_byte_size(cfg.hidden_size as u64)
        .unwrap();
    let raw_row = &gguf.tensor_data(te_info)
        [(tok_test as usize) * row_bytes..((tok_test as usize) + 1) * row_bytes];
    let mut expected_emb = vec![0.0f32; cfg.hidden_size];
    dequantize_row(te_info.ggml_type, raw_row, &mut expected_emb).unwrap();
    assert_eq!(emb, expected_emb);

    // 2. 16-token prompt (with ple_eos_token_id embedded at index 5) exercises:
    //    - PLE EOS cut + dilated d=3 conv1d (hist=9, so 16 tokens fills full conv window)
    //    - GDN recurrent state across 3 GDN layers
    //    - QSA dense path (L <= 8 + 4 - 1 = 11) AND Lightning Indexer sparse path (L = 12..=16 > 11)
    let eos = cfg.ple_eos_token_id;
    let prompt: [u32; 16] = [
        257, 10, 20, 30, 40, eos, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140,
    ];

    let mut state_batch = CpuQwen4State::new(cfg);
    let outs_batch = model.forward_tokens(&prompt, 0, &mut state_batch).unwrap();
    assert_eq!(outs_batch.len(), prompt.len());
    assert_eq!(state_batch.seq_len(), prompt.len());

    let mut state_seq = CpuQwen4State::new(cfg);
    for (pos, &tok) in prompt.iter().enumerate() {
        let out = model.forward_token(tok, pos, &mut state_seq).unwrap();
        assert_eq!(out.logits.len(), cfg.vocab_size);
        assert_eq!(out.h_nextn.len(), cfg.hc_dim());
        assert!(out.logits.iter().all(|v| v.is_finite()));
        assert!(out.h_nextn.iter().all(|v| v.is_finite()));
        assert_eq!(out.logits, outs_batch[pos].logits);
        assert_eq!(out.h_nextn, outs_batch[pos].h_nextn);
    }

    // Verify full recurrent + QSA indexer state parity between batch and sequential paths
    for l in 0..cfg.n_trunk_layers {
        if cfg.layers[l].is_recurrent {
            let g_b = state_batch.gdn_states[l].as_ref().unwrap();
            let g_s = state_seq.gdn_states[l].as_ref().unwrap();
            assert_eq!(g_b.conv_state, g_s.conv_state);
            assert_eq!(g_b.ssm_state, g_s.ssm_state);
        } else {
            let q_b = state_batch.qsa_caches[l].as_ref().unwrap();
            let q_s = state_seq.qsa_caches[l].as_ref().unwrap();
            assert_eq!(q_b.len(), 16);
            assert_eq!(q_b.indexer_k_pool.len(), 4);
            assert_eq!(q_b.k_cache, q_s.k_cache);
            assert_eq!(q_b.v_cache, q_s.v_cache);
            assert_eq!(q_b.indexer_k_pool, q_s.indexer_k_pool);
        }
        if cfg.layers[l].has_ple {
            assert_eq!(state_batch.ple_conv_states[l], state_seq.ple_conv_states[l]);
        }
    }

    // 3. Built-in MTP (blk.4) multi-step draft chaining
    let last_trunk = outs_batch.last().unwrap();
    let next_tok = greedy_argmax(&last_trunk.logits);
    assert!((next_tok as usize) < cfg.vocab_size);

    let mtp0 = model
        .forward_mtp_step(next_tok, prompt.len(), &last_trunk.h_nextn, &mut state_batch)
        .unwrap();
    assert_eq!(mtp0.logits.len(), cfg.vocab_size);
    assert_eq!(mtp0.h_nextn.len(), cfg.hc_dim());
    assert!(mtp0.logits.iter().all(|v| v.is_finite()));
    let draft0 = greedy_argmax(&mtp0.logits);

    let mtp1 = model
        .forward_mtp_step(draft0, prompt.len() + 1, &mtp0.h_nextn, &mut state_batch)
        .unwrap();
    assert!(mtp1.logits.iter().all(|v| v.is_finite()));
    let draft1 = greedy_argmax(&mtp1.logits);
    assert_eq!(state_batch.mtp_qsa_cache.as_ref().unwrap().len(), 2);

    // 4. Snapshot / restore rollback determinism across GDN, PLE, QSA, and MTP states
    let snap = state_batch.snapshot();
    let verify_toks = [next_tok, draft0, draft1];
    let first_run = model
        .forward_tokens(&verify_toks, prompt.len(), &mut state_batch)
        .unwrap();
    assert_eq!(state_batch.seq_len(), prompt.len() + 3);

    state_batch.restore(&snap);
    assert_eq!(state_batch.seq_len(), prompt.len());
    let second_run = model
        .forward_tokens(&verify_toks, prompt.len(), &mut state_batch)
        .unwrap();
    for i in 0..3 {
        assert_eq!(first_run[i].logits, second_run[i].logits);
        assert_eq!(first_run[i].h_nextn, second_run[i].h_nextn);
    }

    // 5. Reset restores initial zero state bit-exact
    state_batch.reset();
    let rerun_0 = model.forward_token(prompt[0], 0, &mut state_batch).unwrap();
    assert_eq!(rerun_0.logits, outs_batch[0].logits);
    assert_eq!(rerun_0.h_nextn, outs_batch[0].h_nextn);
}

#[test]
fn test_qwen4_split_tensors_and_gdn_modulo_head_mapping() {
    // Build two 1-layer GDN Qwen4 models with identical F32 weights:
    // Model A uses merged tensors (hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha, split MoE exps, output.weight).
    // Model B uses split fallbacks (hc_*_down + hc_*_inject, attn_qkv + attn_gate, ssm_beta + ssm_alpha, fused ffn_gate_up_exps, tied token_embd).
    // Also verify GDN head mapping `hk = hv % H_k` (H_k = 2, H_v = 4 -> hv=2 MUST pair with hk=0, NOT hk=1!).
    let d = 8usize;
    let hc = 2usize;
    let hc_dim = d * hc;
    let hc_lr = 4usize;
    let head_dim = 4usize;
    let h_k = 2usize;
    let h_v = 4usize;
    let key_dim = h_k * head_dim; // 8
    let val_dim = h_v * head_dim; // 16
    let conv_ch = 2 * key_dim + val_dim; // 32
    let d_conv = 4usize;
    let n_exp = 2usize;
    let moe_ff = 4usize;
    let vocab = 8usize;

    let tok_embd: Vec<f32> = (0..d * vocab).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let hc_norm = vec![1.0f32; hc_dim];
    let hc_down: Vec<f32> = (0..hc_dim * hc_lr)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
        .collect();
    let hc_inj: Vec<f32> = (0..hc_dim * hc)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.15)
        .collect();
    let mut hc_down_inj = hc_down.clone();
    hc_down_inj.extend_from_slice(&hc_inj);
    let hc_up: Vec<f32> = (0..hc_lr * hc_dim)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.08)
        .collect();

    // Design qkv_w so hk=0 gets strong positive Q/K, hk=1 gets zeros, and only hv=2 gets non-zero V.
    // Under hk = hv % H_k: hv=2 pairs with hk = 2 % 2 = 0 (non-zero output!).
    // Under wrong hv / 2: hv=2 would pair with hk = 1 (zero output!).
    let mut qkv_w = vec![0.0f32; d * conv_ch];
    // q head 0 (rows 0..4) and k head 0 (rows 8..12): identity-like from d[0..4]
    for r in 0..head_dim {
        qkv_w[r * d + r] = 1.0; // q head 0
        qkv_w[(key_dim + r) * d + r] = 1.0; // k head 0
    }
    // v head 2 (rows 2*key_dim + 2*head_dim .. + head_dim = 24..28)
    for r in 0..head_dim {
        qkv_w[(2 * key_dim + 2 * head_dim + r) * d + (r + 4)] = 1.5;
    }
    let gate_w = vec![0.5f32; d * val_dim];
    let mut qkv_gate_w = qkv_w.clone();
    qkv_gate_w.extend_from_slice(&gate_w);

    let beta_w = vec![0.2f32; d * h_v];
    let alpha_w = vec![-0.1f32; d * h_v];
    let mut ba_w = beta_w.clone();
    ba_w.extend_from_slice(&alpha_w);

    // Conv1d: tap k=3 (current token) = 1.0, others 0.0
    let mut conv1d_w = vec![0.0f32; d_conv * conv_ch];
    for c in 0..conv_ch {
        conv1d_w[c * d_conv + 3] = 1.0;
    }
    let dt_bias = vec![0.1f32; h_v];
    let ssm_a = vec![-0.5f32; h_v];
    let ssm_norm = vec![1.0f32; head_dim];
    let mut ssm_out_w = vec![0.0f32; val_dim * d];
    for r in 0..d {
        ssm_out_w[r * val_dim + (2 * head_dim + (r % head_dim))] = 1.0;
    }

    let router_w: Vec<f32> = (0..d * n_exp).map(|i| (i as f32) * 0.05).collect();
    let exp_g: Vec<f32> = (0..d * moe_ff * n_exp)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
        .collect();
    let exp_u: Vec<f32> = (0..d * moe_ff * n_exp)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
        .collect();
    let mut exp_gu_fused = Vec::with_capacity(exp_g.len() + exp_u.len());
    for e in 0..n_exp {
        let stride = d * moe_ff;
        exp_gu_fused.extend_from_slice(&exp_g[e * stride..(e + 1) * stride]);
        exp_gu_fused.extend_from_slice(&exp_u[e * stride..(e + 1) * stride]);
    }
    let exp_d: Vec<f32> = (0..moe_ff * d * n_exp)
        .map(|i| ((i % 6) as f32 - 2.5) * 0.05)
        .collect();
    let shexp_inp = vec![0.1f32; d];
    let shexp_g = vec![0.05f32; d * moe_ff];
    let shexp_u = vec![0.05f32; d * moe_ff];
    let shexp_d = vec![0.05f32; moe_ff * d];

    let base_builder = || {
        GgufBuilder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_u32("qwen4exp.block_count", 1)
            .kv_u32("qwen4exp.nextn_predict_layers", 0)
            .kv_u32("qwen4exp.embedding_length", d as u32)
            .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
            .kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32)
            .kv_u32("qwen4exp.attention.head_count", 2)
            .kv_u32("qwen4exp.attention.head_count_kv", 1)
            .kv_u32("qwen4exp.attention.key_length", 4)
            .kv_u32("qwen4exp.attention.value_length", 4)
            .kv_u32("qwen4exp.rope.dimension_count", 4)
            .kv_array("qwen4exp.attention.recurrent_layers", GgufArray::Bool(vec![true]))
            .kv_array("qwen4exp.attention.compress_ratios", GgufArray::U32(vec![0]))
            .kv_u32("qwen4exp.expert_count", n_exp as u32)
            .kv_u32("qwen4exp.expert_used_count", 1)
            .kv_u32("qwen4exp.expert_feed_forward_length", moe_ff as u32)
            .kv_u32("qwen4exp.expert_shared_feed_forward_length", moe_ff as u32)
            .kv_u32("qwen4exp.ssm.conv_kernel", d_conv as u32)
            .kv_u32("qwen4exp.ssm.state_size", head_dim as u32)
            .kv_u32("qwen4exp.ssm.group_count", h_k as u32)
            .kv_u32("qwen4exp.ssm.time_step_rank", h_v as u32)
            .kv_u32("qwen4exp.ssm.inner_size", val_dim as u32)
    };

    // Model A (merged)
    let mut ba = base_builder();
    ba.add_f32_tensor("token_embd.weight", &[d as u64, vocab as u64], &tok_embd);
    ba.add_f32_tensor("output.weight", &[d as u64, vocab as u64], &tok_embd);
    ba.add_f32_tensor("output_hc_norm.weight", &[hc_dim as u64], &hc_norm);
    ba.add_f32_tensor("output_hc_down.weight", &[hc_dim as u64, hc_lr as u64], &hc_down);
    ba.add_f32_tensor("output_hc_up.weight", &[hc_lr as u64, hc_dim as u64], &hc_up);
    for p in ["hc_attn", "hc_ffn"] {
        ba.add_f32_tensor(format!("blk.0.{p}_norm.weight"), &[hc_dim as u64], &hc_norm);
        ba.add_f32_tensor(
            format!("blk.0.{p}_down_inject.weight"),
            &[hc_dim as u64, (hc_lr + hc) as u64],
            &hc_down_inj,
        );
        ba.add_f32_tensor(
            format!("blk.0.{p}_up.weight"),
            &[hc_lr as u64, hc_dim as u64],
            &hc_up,
        );
    }
    ba.add_f32_tensor(
        "blk.0.attn_qkv_gate.weight",
        &[d as u64, (conv_ch + val_dim) as u64],
        &qkv_gate_w,
    );
    ba.add_f32_tensor("blk.0.ssm_beta_alpha.weight", &[d as u64, (2 * h_v) as u64], &ba_w);
    ba.add_f32_tensor("blk.0.ssm_conv1d.weight", &[d_conv as u64, conv_ch as u64], &conv1d_w);
    ba.add_f32_tensor("blk.0.ssm_dt.bias", &[h_v as u64], &dt_bias);
    ba.add_f32_tensor("blk.0.ssm_a", &[h_v as u64], &ssm_a);
    ba.add_f32_tensor("blk.0.ssm_norm.weight", &[head_dim as u64], &ssm_norm);
    ba.add_f32_tensor("blk.0.ssm_out.weight", &[val_dim as u64, d as u64], &ssm_out_w);
    ba.add_f32_tensor("blk.0.ffn_gate_inp.weight", &[d as u64, n_exp as u64], &router_w);
    ba.add_f32_tensor("blk.0.ffn_gate_exps.weight", &[d as u64, moe_ff as u64, n_exp as u64], &exp_g);
    ba.add_f32_tensor("blk.0.ffn_up_exps.weight", &[d as u64, moe_ff as u64, n_exp as u64], &exp_u);
    ba.add_f32_tensor("blk.0.ffn_down_exps.weight", &[moe_ff as u64, d as u64, n_exp as u64], &exp_d);
    ba.add_f32_tensor("blk.0.ffn_gate_inp_shexp.weight", &[d as u64], &shexp_inp);
    ba.add_f32_tensor("blk.0.ffn_gate_shexp.weight", &[d as u64, moe_ff as u64], &shexp_g);
    ba.add_f32_tensor("blk.0.ffn_up_shexp.weight", &[d as u64, moe_ff as u64], &shexp_u);
    ba.add_f32_tensor("blk.0.ffn_down_shexp.weight", &[moe_ff as u64, d as u64], &shexp_d);

    // Model B (split fallbacks + fused ffn_gate_up_exps + tied output weight)
    let mut bb = base_builder();
    bb.add_f32_tensor("token_embd.weight", &[d as u64, vocab as u64], &tok_embd);
    bb.add_f32_tensor("output_hc_norm.weight", &[hc_dim as u64], &hc_norm);
    bb.add_f32_tensor("output_hc_down.weight", &[hc_dim as u64, hc_lr as u64], &hc_down);
    bb.add_f32_tensor("output_hc_up.weight", &[hc_lr as u64, hc_dim as u64], &hc_up);
    for p in ["hc_attn", "hc_ffn"] {
        bb.add_f32_tensor(format!("blk.0.{p}_norm.weight"), &[hc_dim as u64], &hc_norm);
        bb.add_f32_tensor(
            format!("blk.0.{p}_down.weight"),
            &[hc_dim as u64, hc_lr as u64],
            &hc_down,
        );
        bb.add_f32_tensor(
            format!("blk.0.{p}_inject.weight"),
            &[hc_dim as u64, hc as u64],
            &hc_inj,
        );
        bb.add_f32_tensor(
            format!("blk.0.{p}_up.weight"),
            &[hc_lr as u64, hc_dim as u64],
            &hc_up,
        );
    }
    bb.add_f32_tensor("blk.0.attn_qkv.weight", &[d as u64, conv_ch as u64], &qkv_w);
    bb.add_f32_tensor("blk.0.attn_gate.weight", &[d as u64, val_dim as u64], &gate_w);
    bb.add_f32_tensor("blk.0.ssm_beta.weight", &[d as u64, h_v as u64], &beta_w);
    bb.add_f32_tensor("blk.0.ssm_alpha.weight", &[d as u64, h_v as u64], &alpha_w);
    bb.add_f32_tensor("blk.0.ssm_conv1d.weight", &[d_conv as u64, conv_ch as u64], &conv1d_w);
    bb.add_f32_tensor("blk.0.ssm_dt.bias", &[h_v as u64], &dt_bias);
    bb.add_f32_tensor("blk.0.ssm_a", &[h_v as u64], &ssm_a);
    bb.add_f32_tensor("blk.0.ssm_norm.weight", &[head_dim as u64], &ssm_norm);
    bb.add_f32_tensor("blk.0.ssm_out.weight", &[val_dim as u64, d as u64], &ssm_out_w);
    bb.add_f32_tensor("blk.0.ffn_gate_inp.weight", &[d as u64, n_exp as u64], &router_w);
    bb.add_f32_tensor(
        "blk.0.ffn_gate_up_exps.weight",
        &[d as u64, (2 * moe_ff) as u64, n_exp as u64],
        &exp_gu_fused,
    );
    bb.add_f32_tensor("blk.0.ffn_down_exps.weight", &[moe_ff as u64, d as u64, n_exp as u64], &exp_d);
    bb.add_f32_tensor("blk.0.ffn_gate_inp_shexp.weight", &[d as u64], &shexp_inp);
    bb.add_f32_tensor("blk.0.ffn_gate_shexp.weight", &[d as u64, moe_ff as u64], &shexp_g);
    bb.add_f32_tensor("blk.0.ffn_up_shexp.weight", &[d as u64, moe_ff as u64], &shexp_u);
    bb.add_f32_tensor("blk.0.ffn_down_shexp.weight", &[moe_ff as u64, d as u64], &shexp_d);

    let ma = CpuQwen4Model::from_gguf(Arc::new(GgufFile::from_bytes(ba.build()).unwrap())).unwrap();
    let mb = CpuQwen4Model::from_gguf(Arc::new(GgufFile::from_bytes(bb.build()).unwrap())).unwrap();
    let mut sa = CpuQwen4State::new(ma.config());
    let mut sb = CpuQwen4State::new(mb.config());

    let oa = ma.forward_tokens(&[1, 3, 5], 0, &mut sa).unwrap();
    let ob = mb.forward_tokens(&[1, 3, 5], 0, &mut sb).unwrap();
    for i in 0..3 {
        assert_eq!(oa[i].logits, ob[i].logits);
        assert_eq!(oa[i].h_nextn, ob[i].h_nextn);
    }

    // Verify hv=2 state was updated via hk = 2 % 2 = 0 (non-zero!) whereas hv=1 (hk=1, zero K) stays zero.
    let ssm = &sa.gdn_states[0].as_ref().unwrap().ssm_state;
    let head_elems = head_dim * head_dim;
    let hv1_norm: f32 = ssm[head_elems..2 * head_elems].iter().map(|x| x.abs()).sum();
    let hv2_norm: f32 = ssm[2 * head_elems..3 * head_elems].iter().map(|x| x.abs()).sum();
    assert_eq!(hv1_norm, 0.0, "hv=1 paired with zero hk=1 must stay 0");
    assert!(hv2_norm > 1e-4, "hv=2 must pair with non-zero hk = 2 % 2 = 0");
}

#[test]
fn test_qwen4_qsa_dense_boundary_vs_lightning_indexer_sparse() {
    // Identical weights, only `indexer_top_k` differs (8 vs 32) with `kpool = 4`.
    // For L <= 8 + 4 - 1 = 11 (positions 0..=10), BOTH models must be bit-identical (exact dense GQA).
    // For L >= 12 (positions 11..=15), top_k=8 activates the Lightning Indexer (selects 2 of 3..4 blocks)
    // and must diverge from dense top_k=32.
    let spec_sparse = MiniQwen4Spec {
        indexer_top_k: 8,
        ..MiniQwen4Spec::compact_d128()
    };
    let spec_dense = MiniQwen4Spec {
        indexer_top_k: 32,
        ..MiniQwen4Spec::compact_d128()
    };
    let m_sparse =
        CpuQwen4Model::from_gguf(Arc::new(GgufFile::from_bytes(build_mini_qwen4_gguf(&spec_sparse)).unwrap()))
            .unwrap();
    let m_dense =
        CpuQwen4Model::from_gguf(Arc::new(GgufFile::from_bytes(build_mini_qwen4_gguf(&spec_dense)).unwrap()))
            .unwrap();

    let mut s_sparse = CpuQwen4State::new(m_sparse.config());
    let mut s_dense = CpuQwen4State::new(m_dense.config());

    let prompt: Vec<u32> = (0..16).map(|i| 10 + i * 7).collect();
    let o_sparse = m_sparse.forward_tokens(&prompt, 0, &mut s_sparse).unwrap();
    let o_dense = m_dense.forward_tokens(&prompt, 0, &mut s_dense).unwrap();

    for pos in 0..=10 {
        assert_eq!(
            o_sparse[pos].logits, o_dense[pos].logits,
            "L={} <= 11 must match dense GQA bit-exact",
            pos + 1
        );
    }

    let max_diff_pos11 = o_sparse[11]
        .logits
        .iter()
        .zip(o_dense[11].logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_pos11 > 1e-6,
        "L=12 > 11 must invoke Lightning Indexer sparse selection (max_diff={max_diff_pos11})"
    );
}
