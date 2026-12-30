//! Muse Glimmer paths of `loopy run` and `loopy bench`.
//!
//! The model runs on the CUDA engine with greedy decoding. With a DFlash-2 drafter (`--assistant`,
//! or a `dflash-<model file>` next to the model) and `--spec auto|mtp`, the drafter proposes up to
//! 15 tokens per step and the target checks them in one pass; the output is the plain greedy
//! output.

use std::path::{Path, PathBuf};

use loopy_gguf::{glimmer_reasoning_strength, GLIMMER_DEFAULT_REASONING_STRENGTH};

use crate::SpecArg;

/// Drafts per verify step when `--draft-len` is not given: a full DFlash-2 block.
pub const DEFAULT_GLIMMER_DRAFT_LEN: usize = 15;
/// Largest `--draft-len`: the block of 16 holds the anchor and 15 drafts.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub const MAX_GLIMMER_DRAFT_LEN: usize = 15;

#[cfg(target_os = "macos")]
pub const GLIMMER_CUDA_ONLY_MSG: &str =
    "Muse Glimmer runs on the CUDA engine only; on macOS use loopy inspect or the CPU reference tests";

/// The drafter to load: `--assistant`, else `dflash-<model file>` beside the model.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn resolve_drafter(model: &Path, assistant: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = assistant {
        return crate::models::resolve_model_arg(p)
            .ok()
            .or_else(|| Some(p.to_path_buf()));
    }
    #[cfg(not(target_os = "macos"))]
    if loopy_cuda::CudaDevice::new(0)
        .ok()
        .is_some_and(|dev| dev.info().total_global_mem_bytes < (20usize << 30))
    {
        // On <= 16 GB GPUs, omit implicit DFlash-2 drafter (~3.5-4.0 GiB with tap buffers)
        // unless `--assistant` is explicitly specified.
        return None;
    }
    let name = model.file_name()?.to_str()?;
    let mut candidates = vec![
        model.with_file_name(format!("dflash-{name}")),
        model.with_file_name(format!("dflash/dflash-{name}")),
    ];
    if name.contains("NVFP4") {
        candidates.push(model.with_file_name("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf"));
        candidates.push(model.with_file_name("dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf"));
    }
    candidates.push(model.with_file_name("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"));
    candidates.push(model.with_file_name("dflash/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"));
    candidates.into_iter().find(|p| p.exists())
}

/// The multimodal vision projector to load: `--mmproj`, `LOOPY_GLIMMER_MMPROJ`, else sibling `mmproj-*.gguf`.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn resolve_mmproj(model: &Path, mmproj: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = mmproj {
        return Some(p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var("LOOPY_GLIMMER_MMPROJ") {
        let trimmed = env_p.trim();
        if matches!(trimmed.to_ascii_lowercase().as_str(), "none" | "off" | "0" | "false") {
            return None;
        }
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let name = model.file_name()?.to_str()?;
    let candidates = [
        format!("mmproj-{name}"),
        format!("mmproj-{}", name.replace("-Q4_K", "")),
        "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf".to_string(),
    ];
    for cand in candidates {
        let p = model.with_file_name(cand);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// `(use the drafter, drafts per step)` for `--spec` and `--draft-len`.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn resolve_glimmer_spec(spec: SpecArg, draft_len: Option<usize>, has_drafter: bool) -> anyhow::Result<(bool, usize)> {
    let k = draft_len.unwrap_or(DEFAULT_GLIMMER_DRAFT_LEN).clamp(1, MAX_GLIMMER_DRAFT_LEN);
    match spec {
        SpecArg::Off => Ok((false, 0)),
        SpecArg::Suffix => anyhow::bail!("--spec suffix is not available for Muse Glimmer; use --spec mtp with a DFlash-2 drafter"),
        SpecArg::Mtp => {
            anyhow::ensure!(
                has_drafter,
                "--spec mtp needs a DFlash-2 drafter: pass --assistant <dflash-*.gguf> or place it next to the model"
            );
            Ok((true, k))
        }
        SpecArg::Auto => Ok((has_drafter, if has_drafter { k } else { 0 })),
    }
}

/// Reasoning strength for the chat template: `LOOPY_GLIMMER_REASONING` as a level name
/// (`low`, `medium`, `high`, `xhigh`) or a number, else the template default.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn reasoning_strength_from_env() -> u32 {
    match std::env::var("LOOPY_GLIMMER_REASONING") {
        Ok(v) => glimmer_reasoning_strength(&v)
            .or_else(|| v.trim().parse().ok())
            .unwrap_or(GLIMMER_DEFAULT_REASONING_STRENGTH),
        Err(_) => GLIMMER_DEFAULT_REASONING_STRENGTH,
    }
}

/// Today's UTC date as `YYYY-MM-DD` (the template's `Current date` line).
pub fn utc_date_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    civil_date(secs.div_euclid(86_400))
}

/// Stop tokens of a Muse Glimmer turn: end of text and `<|eot|>`. `<|eom|>` only ends one message
/// of the turn (`to=self` reasoning, `to=commentary`), so generation continues past it.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn glimmer_stop_ids(cfg: &loopy_core::GlimmerConfig, tokenizer: &loopy_gguf::Tokenizer) -> Vec<u32> {
    let eom = tokenizer.token_to_id("<|eom|>");
    let mut ids: Vec<u32> = tokenizer.eog_token_ids().to_vec();
    ids.extend(cfg.eos_token_id);
    ids.extend(cfg.eot_token_id);
    ids.extend(tokenizer.token_to_id("<|eot|>"));
    ids.retain(|&t| Some(t) != eom);
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Proleptic Gregorian date of a day count since 1970-01-01.
fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

#[cfg(not(target_os = "macos"))]
pub use cuda::{execute_bench, execute_run};

#[cfg(target_os = "macos")]
pub fn execute_run(_args: crate::run::RunArgs, _model: &Path, _raw_prompt: Option<String>) -> anyhow::Result<()> {
    anyhow::bail!(GLIMMER_CUDA_ONLY_MSG)
}

#[cfg(target_os = "macos")]
pub fn execute_bench(_args: crate::bench::BenchArgs, _entries: Option<&[crate::bench::PromptEntry]>) -> anyhow::Result<()> {
    anyhow::bail!(GLIMMER_CUDA_ONLY_MSG)
}

#[cfg(not(target_os = "macos"))]
mod cuda {
    use std::collections::BTreeMap;
    use std::io::{self, BufRead, Write};
    use std::path::Path;
    use std::time::Instant;

    use loopy_core::{GlimmerConfig, ModelArch};
    use loopy_engine::{CudaGlimmerEngine, GlimmerCudaOptions, GlimmerRunStats};
    use loopy_gguf::{format_glimmer_chat_with, ChatFormatOptions, ChatMessage, GgufFile, Tokenizer};
    use serde::Serialize;

    use super::{reasoning_strength_from_env, resolve_drafter, resolve_glimmer_spec, resolve_mmproj, utc_date_today};
    use crate::bench::{prepare_prompts, BenchArgs, PromptEntry};
    use crate::run::{RunArgs, TokenDump};
    use crate::sys::peak_rss_bytes;

    const DEFAULT_CTX: usize = 8192;

    struct Loaded {
        engine: CudaGlimmerEngine,
        tokenizer: Tokenizer,
        stop_ids: Vec<u32>,
        drafter: Option<String>,
        load_ms: f64,
    }

    /// Stop tokens of a turn: end of text and `<|eot|>`. `<|eom|>` only ends one message of the
    /// turn (reasoning, commentary), so generation continues past it.
    fn stop_ids(cfg: &GlimmerConfig, tokenizer: &Tokenizer) -> Vec<u32> {
        super::glimmer_stop_ids(cfg, tokenizer)
    }

    fn load(
        model: &Path,
        drafter: Option<&Path>,
        ctx_size: Option<usize>,
        ropts: &crate::common::RuntimeOpts,
        mmproj: Option<&Path>,
    ) -> anyhow::Result<Loaded> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(model)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let ctx = ctx_size
            .or_else(|| std::env::var("LOOPY_GLIMMER_CTX").ok().and_then(|v| v.trim().parse().ok()))
            .unwrap_or(DEFAULT_CTX);
        let mut opts = GlimmerCudaOptions::from_env(ctx);
        if let Some(ref p) = ropts.cvec {
            opts.cvec_path = Some(p.clone());
        }
        if let Some(s) = ropts.cvec_scale {
            opts.cvec_scale = s;
        }
        if let Some(bits) = ropts.kv_bits {
            opts.kv_bits = bits;
            opts.fp8_kv = bits <= 8;
        }
        if let Some(kvt) = ropts.kv_type {
            match kvt {
                crate::common::KvTypeArg::Fp16 | crate::common::KvTypeArg::Bf16 => {
                    opts.kv_bits = 16;
                    opts.fp8_kv = false;
                    opts.nvfp4_kv = Some(false);
                }
                crate::common::KvTypeArg::Fp8 => {
                    opts.kv_bits = 8;
                    opts.fp8_kv = true;
                    opts.nvfp4_kv = Some(false);
                }
                crate::common::KvTypeArg::Nf4 => {
                    opts.kv_bits = 4;
                    opts.fp8_kv = true;
                    opts.nvfp4_kv = Some(false);
                }
                crate::common::KvTypeArg::Nvfp4 => {
                    opts.kv_bits = 4;
                    opts.fp8_kv = true;
                    opts.nvfp4_kv = Some(true);
                }
            }
        }
        if ropts.vision_is_dynamic() {
            opts.vision_dynamic = true;
        } else if ropts.vision_is_resident_explicit() {
            opts.vision_dynamic = false;
        }
        if let Some(tp) = ropts.tp {
            opts.tp = tp;
        }
        if let Some(fp4) = ropts.nvfp4 {
            opts.nvfp4 = fp4;
        }
        if ropts.mega_pool {
            opts.mega_pool = true;
        }
        if let Some(gb) = ropts.kv_host_cache_gb {
            opts.host_kv_cache_gb = gb.max(0.0);
        }
        if !ropts.lora.is_empty() {
            opts.lora_specs.clear();
            for raw_spec in &ropts.lora {
                let spec = loopy_engine::parse_glimmer_lora_spec(raw_spec)
                    .map_err(anyhow::Error::msg)?;
                anyhow::ensure!(
                    spec.path.exists(),
                    "LoRA GGUF not found: {}",
                    spec.path.display()
                );
                opts.lora_specs.push(spec);
            }
        }
        if ropts.vision_is_off() {
            opts.mmproj_path = None;
        } else if let Some(m) = mmproj {
            anyhow::ensure!(m.exists(), "Vision mmproj GGUF not found: {}", m.display());
            opts.mmproj_path = Some(m.to_path_buf());
        }
        let mut engine = match drafter {
            Some(p) => {
                anyhow::ensure!(p.exists(), "DFlash-2 drafter GGUF not found: {}", p.display());
                let dg = GgufFile::open(p)?;
                CudaGlimmerEngine::load_with_drafter(&gguf, &dg, opts)?
            }
            None => CudaGlimmerEngine::load(&gguf, opts, &[])?,
        };
        if let Some(&(_, lid, sc)) = engine.loaded_loras().first() {
            engine.set_slot_lora(0, lid, sc)?;
        }
        let stop_ids = stop_ids(engine.config(), &tokenizer);
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[glimmer] loaded in {:.1} s: {} layers, {:.2} GiB on device, activations {}{}, context {}",
            load_ms / 1e3,
            engine.config().n_layers,
            engine.device_bytes()? as f64 / (1u64 << 30) as f64,
            engine.options().act.name(),
            match drafter {
                Some(p) => format!(", drafter {} ({})", p.display(), engine.options().drafter_act.name()),
                None => String::new(),
            },
            ctx
        );
        Ok(Loaded {
            engine,
            tokenizer,
            stop_ids,
            drafter: drafter.map(|p| p.display().to_string()),
            load_ms,
        })
    }

    fn format_chat(messages: &[ChatMessage]) -> String {
        format_glimmer_chat_with(
            messages,
            ChatFormatOptions::default(),
            reasoning_strength_from_env(),
            Some(&utc_date_today()),
        )
    }

    fn check_fits(engine: &CudaGlimmerEngine, prompt: usize, max_new: usize) -> anyhow::Result<()> {
        // A verify pass may run a full block past the last kept token.
        let need = prompt + max_new + 16;
        anyhow::ensure!(
            need <= engine.options().ctx_len,
            "prompt ({prompt} tokens) plus --max-tokens ({max_new}) exceeds the engine context of {} tokens; raise --ctx-size",
            engine.options().ctx_len
        );
        Ok(())
    }

    fn generate(
        engine: &mut CudaGlimmerEngine,
        stop: &[u32],
        prompt: &[u32],
        max_new: usize,
        draft_len: usize,
        on_token: impl FnMut(u32),
    ) -> anyhow::Result<(Vec<u32>, GlimmerRunStats)> {
        check_fits(engine, prompt.len(), max_new)?;
        engine.reset()?;
        Ok(if draft_len > 0 {
            engine.generate_dflash2(prompt, max_new, stop, draft_len, 0.0, on_token)?
        } else {
            engine.generate_greedy(prompt, max_new, stop, on_token)?
        })
    }

    fn print_stats(stats: &GlimmerRunStats, draft_len: usize) {
        eprintln!(
            "[stats] prompt {} tokens, prefill {:.1} tok/s ({:.1} ms); generated {} tokens, decode {:.1} tok/s",
            stats.prompt_tokens,
            stats.prefill_tok_per_sec(),
            stats.prefill_secs * 1e3,
            stats.generated,
            stats.decode_tok_per_sec()
        );
        if draft_len > 0 {
            eprintln!(
                "[dflash2] {} verify steps, {:.2} tokens per step, {} / {} drafts accepted ({} / {} of them lookup tokens), accept hist {:?}, draft {:.1} ms, target {:.1} ms",
                stats.spec.steps,
                stats.spec.mean_accepted_len(),
                stats.spec.accepted,
                stats.spec.drafted,
                stats.lookup_accepted,
                stats.lookup_drafted,
                stats.spec.hist,
                stats.draft_secs * 1e3,
                stats.target_secs * 1e3
            );
        }
    }

    pub fn execute_run(args: RunArgs, model: &Path, raw_prompt: Option<String>) -> anyhow::Result<()> {
        let sampling = loopy_core::SamplingParams {
            temperature: args.temp,
            top_k: args.top_k,
            top_p: args.top_p,
            min_p: args.min_p.unwrap_or(0.0),
            seed: args.seed.unwrap_or(0x5EED_1009),
            ..loopy_core::SamplingParams::default()
        };
        let drafter = resolve_drafter(model, args.assistant.as_deref());
        let mmproj = if args.runtime_opts.vision_is_off() {
            None
        } else {
            resolve_mmproj(model, args.runtime_opts.mmproj.as_deref())
        };
        let (use_drafter, draft_len) = resolve_glimmer_spec(args.spec, args.draft_len, drafter.is_some())?;
        let mut rt = load(
            model,
            drafter.as_deref().filter(|_| use_drafter),
            args.ctx_size,
            &args.runtime_opts,
            mmproj.as_deref(),
        )?;
        let spec_name = if use_drafter { "dflash2" } else { "off" };

        let run_turn = |rt: &mut Loaded, prompt: &[u32]| -> anyhow::Result<(Vec<u32>, GlimmerRunStats, String)> {
            let mut stdout = io::stdout();
            // Special tokens are shown: they carry the recipient structure of the reply.
            let mut decoder = rt.tokenizer.stream_decoder(false);
            let mut text = String::new();
            let (tokens, stats, _) = rt.engine.generate_stream(
                prompt,
                args.max_tokens,
                &rt.stop_ids,
                sampling,
                draft_len,
                args.chat,
                |t| {
                    let piece = decoder.push(t);
                    if !piece.is_empty() {
                        text.push_str(&piece);
                        let _ = stdout.write_all(piece.as_bytes());
                        let _ = stdout.flush();
                    }
                    true
                },
            )?;
            let tail = decoder.finish();
            text.push_str(&tail);
            stdout.write_all(tail.as_bytes())?;
            writeln!(stdout)?;
            stdout.flush()?;
            Ok((tokens, stats, text))
        };

        if args.chat {
            let mut messages: Vec<ChatMessage> = Vec::new();
            let system = args.system.clone().filter(|s| !s.is_empty());
            messages.extend(system.clone().map(ChatMessage::system));
            eprintln!(
                "Interactive Muse Glimmer chat ready (model={}, spec={spec_name}, /reset to clear, /exit to quit).",
                model.display()
            );
            let stdin = io::stdin();
            let mut reader = stdin.lock();
            let mut line = String::new();
            loop {
                eprint!("\n> ");
                io::stderr().flush()?;
                line.clear();
                if reader.read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if matches!(trimmed, "/exit" | "/quit") {
                    break;
                }
                if trimmed == "/reset" {
                    messages.clear();
                    messages.extend(system.clone().map(ChatMessage::system));
                    eprintln!("[chat] State cleared.");
                    continue;
                }
                messages.push(ChatMessage::user(trimmed.to_string()));
                let prompt = rt.tokenizer.encode(&format_chat(&messages), rt.tokenizer.add_bos_token())?;
                let (_, stats, text) = run_turn(&mut rt, &prompt)?;
                messages.push(ChatMessage::assistant(text));
                print_stats(&stats, draft_len);
            }
            return Ok(());
        }

        let raw_prompt = raw_prompt.unwrap_or_default();
        let formatted = if args.chat_template {
            let mut msgs = Vec::new();
            msgs.extend(args.system.clone().filter(|s| !s.is_empty()).map(ChatMessage::system));
            msgs.push(ChatMessage::user(raw_prompt));
            format_chat(&msgs)
        } else {
            raw_prompt
        };
        let prompt = rt.tokenizer.encode(&formatted, rt.tokenizer.add_bos_token())?;
        let (tokens, stats, text) = run_turn(&mut rt, &prompt)?;
        print_stats(&stats, draft_len);

        if let Some(ref dump_path) = args.dump_tokens_json {
            if let Some(parent) = dump_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let dump = TokenDump {
                model: model.display().to_string(),
                spec_mode: spec_name.to_string(),
                prompt_tokens: prompt,
                generated_tokens: tokens,
                text,
                ttft_ms: stats.prefill_secs * 1e3,
                prefill_tok_s: stats.prefill_tok_per_sec(),
                decode_tok_s: stats.decode_tok_per_sec(),
                eff_gb_s: 0.0,
                spec_accept_rate: stats.spec.acceptance_rate(),
                peak_rss_bytes: peak_rss_bytes(),
            };
            serde_json::to_writer_pretty(std::fs::File::create(dump_path)?, &dump)?;
        }
        Ok(())
    }

    #[derive(Debug, Serialize)]
    struct ModeResult {
        decode_tok_s: f64,
        decode_ms: f64,
        prefill_tok_s: f64,
        prefill_ms: f64,
        generated_tokens: usize,
        verify_steps: usize,
        plain_steps: usize,
        drafted: usize,
        accepted: usize,
        mean_tokens_per_step: f64,
        accept_hist: Vec<usize>,
        /// Lookup tokens appended after drafter blocks, and how many the target accepted. Both
        /// are included in `drafted` and `accepted`.
        lookup_drafted: usize,
        lookup_accepted: usize,
        /// Mean tokens in the target pass of a verify step, the anchor included.
        pass_tokens_per_step: f64,
        draft_ms: f64,
        target_ms: f64,
        /// Decode rate of every timed repetition.
        reps_decode_tok_s: Vec<f64>,
    }

    #[derive(Debug, Serialize)]
    struct PromptResult {
        id: String,
        prompt_tokens: usize,
        max_tokens: usize,
        plain: Option<ModeResult>,
        dflash2: Option<ModeResult>,
        /// Speculative tokens equal the plain greedy tokens (`None` when only one mode ran).
        tokens_match: Option<bool>,
        token_ids: Vec<u32>,
        text: String,
    }

    #[derive(Debug, Serialize)]
    struct SyntheticResult {
        n_prompt: usize,
        n_gen: usize,
        wall_ms: f64,
        tok_per_sec: f64,
    }

    #[derive(Debug, Serialize)]
    struct GlimmerBenchOutput {
        engine: &'static str,
        model: String,
        drafter: Option<String>,
        activations: String,
        drafter_activations: Option<String>,
        draft_len: usize,
        reps: usize,
        model_load_ms: f64,
        device_bytes: u64,
        peak_rss_bytes: u64,
        synthetic: BTreeMap<String, SyntheticResult>,
        prompts: Vec<PromptResult>,
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        if v.is_empty() {
            0.0
        } else {
            v[v.len() / 2]
        }
    }

    /// One warm-up run (it captures the launch graphs of every pass size it meets), then
    /// `reps` timed runs. Reports the repetition with the median decode rate.
    fn bench_mode(
        rt: &mut Loaded,
        prompt_id: &str,
        prompt: &[u32],
        max_new: usize,
        draft_len: usize,
        reps: usize,
    ) -> anyhow::Result<(ModeResult, Vec<u32>)> {
        let mode_label = if draft_len > 0 { "dflash2" } else { "plain" };
        let (tokens, _) = generate(&mut rt.engine, &rt.stop_ids, prompt, max_new, draft_len, |_| {})?;
        let mut runs: Vec<GlimmerRunStats> = Vec::with_capacity(reps);
        for rep in 0..reps {
            let (again, stats) = generate(&mut rt.engine, &rt.stop_ids, prompt, max_new, draft_len, |_| {})?;
            if again != tokens {
                let diff_pos = again
                    .iter()
                    .zip(tokens.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or_else(|| again.len().min(tokens.len()));
                anyhow::bail!(
                    "a repeated run produced different tokens (prompt='{prompt_id}', mode={mode_label}, rep={rep}, diff_pos={diff_pos}, want_len={}, got_len={}, want_tok={:?}, got_tok={:?})",
                    tokens.len(),
                    again.len(),
                    tokens.get(diff_pos),
                    again.get(diff_pos),
                );
            }
            runs.push(stats);
        }
        let rates: Vec<f64> = runs.iter().map(GlimmerRunStats::decode_tok_per_sec).collect();
        let mid = median(rates.clone());
        let pick = runs
            .iter()
            .min_by(|a, b| (a.decode_tok_per_sec() - mid).abs().total_cmp(&(b.decode_tok_per_sec() - mid).abs()))
            .expect("at least one repetition");
        let prefill = median(runs.iter().map(GlimmerRunStats::prefill_tok_per_sec).collect());
        Ok((
            ModeResult {
                decode_tok_s: pick.decode_tok_per_sec(),
                decode_ms: pick.decode_secs * 1e3,
                prefill_tok_s: prefill,
                prefill_ms: median(runs.iter().map(|r| r.prefill_secs * 1e3).collect()),
                generated_tokens: pick.generated,
                verify_steps: pick.spec.steps,
                plain_steps: pick.spec.plain_steps,
                drafted: pick.spec.drafted,
                accepted: pick.spec.accepted,
                mean_tokens_per_step: pick.spec.mean_accepted_len(),
                accept_hist: pick.spec.hist.clone(),
                lookup_drafted: pick.lookup_drafted,
                lookup_accepted: pick.lookup_accepted,
                pass_tokens_per_step: if pick.spec.steps > 0 {
                    pick.pass_tokens as f64 / pick.spec.steps as f64
                } else {
                    0.0
                },
                draft_ms: pick.draft_secs * 1e3,
                target_ms: pick.target_secs * 1e3,
                reps_decode_tok_s: rates,
            },
            tokens,
        ))
    }

    pub fn execute_bench(args: BenchArgs, entries: Option<&[PromptEntry]>) -> anyhow::Result<()> {
        let drafter = resolve_drafter(&args.model, args.assistant.as_deref());
        let (use_drafter, draft_len) = resolve_glimmer_spec(args.spec, args.draft_len, drafter.is_some())?;
        let bench_mmproj = if args.runtime_opts.vision_is_off() {
            None
        } else if args.runtime_opts.mmproj.is_some()
            || args.runtime_opts.vision_is_dynamic()
            || args.runtime_opts.vision_is_resident_explicit()
        {
            resolve_mmproj(&args.model, args.runtime_opts.mmproj.as_deref())
        } else {
            None
        };
        let mut rt = load(
            &args.model,
            drafter.as_deref().filter(|_| use_drafter),
            args.ctx_size,
            &args.runtime_opts,
            bench_mmproj.as_deref(),
        )?;
        let reps: usize = std::env::var("LOOPY_BENCH_REPS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(3)
            .max(1);
        let prepared = match entries {
            Some(e) if !args.skip_prompts => prepare_prompts(ModelArch::Glimmer, &rt.tokenizer, e)?,
            _ => Vec::new(),
        };

        let mut synthetic = BTreeMap::new();
        if !args.skip_synthetic {
            // Prompt-shaped tokens: the longest suite prompt repeated, else a fixed id pattern.
            let vocab = rt.engine.config().vocab_size;
            let base: Vec<u32> = prepared
                .iter()
                .map(|p| p.tokens.clone())
                .max_by_key(Vec::len)
                .unwrap_or_else(|| (0..997u32).map(|i| 1000 + (i * 7919) % (vocab as u32 / 2)).collect());
            let ctx = rt.engine.options().ctx_len;
            for n in [128usize, 512, 2048, 4096] {
                if n + 16 > ctx {
                    continue;
                }
                let toks: Vec<u32> = base.iter().copied().cycle().take(n).collect();
                rt.engine.reset()?;
                rt.engine.prefill(&toks)?;
                let mut best = f64::INFINITY;
                for _ in 0..reps {
                    rt.engine.reset()?;
                    let t = Instant::now();
                    rt.engine.prefill(&toks)?;
                    best = best.min(t.elapsed().as_secs_f64());
                }
                synthetic.insert(
                    format!("pp{n}"),
                    SyntheticResult { n_prompt: n, n_gen: 0, wall_ms: best * 1e3, tok_per_sec: n as f64 / best },
                );
            }
            // Plain decode of 128 tokens after a short prompt, stop tokens ignored.
            let toks: Vec<u32> = base.iter().copied().take(32).collect();
            let mut best = f64::INFINITY;
            for rep in 0..=reps {
                rt.engine.reset()?;
                let mut next = rt.engine.prefill(&toks)?;
                let t = Instant::now();
                for _ in 0..128 {
                    next = rt.engine.step(next)?;
                }
                if rep > 0 {
                    best = best.min(t.elapsed().as_secs_f64());
                }
            }
            synthetic.insert(
                "tg128".to_string(),
                SyntheticResult { n_prompt: 32, n_gen: 128, wall_ms: best * 1e3, tok_per_sec: 128.0 / best },
            );
        }

        let mut prompts = Vec::with_capacity(prepared.len());
        for p in &prepared {
            let max_new = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
            let (plain, plain_tokens) = bench_mode(&mut rt, &p.entry.id, &p.tokens, max_new, 0, reps)?;
            let (spec, tokens_match) = if use_drafter {
                let (m, spec_tokens) = bench_mode(&mut rt, &p.entry.id, &p.tokens, max_new, draft_len, reps)?;
                let same = spec_tokens == plain_tokens;
                if !same {
                    eprintln!("[warn] prompt '{}': speculative tokens differ from plain greedy tokens", p.entry.id);
                }
                (Some(m), Some(same))
            } else {
                (None, None)
            };
            let text = rt.tokenizer.decode(&plain_tokens, false)?;
            prompts.push(PromptResult {
                id: p.entry.id.clone(),
                prompt_tokens: p.tokens.len(),
                max_tokens: max_new,
                plain: Some(plain),
                dflash2: spec,
                tokens_match,
                token_ids: plain_tokens,
                text,
            });
        }

        let out = GlimmerBenchOutput {
            engine: "loopy-cuda",
            model: args.model.display().to_string(),
            drafter: rt.drafter.clone(),
            activations: rt.engine.options().act.name().to_string(),
            drafter_activations: rt.drafter.as_ref().map(|_| rt.engine.options().drafter_act.name().to_string()),
            draft_len,
            reps,
            model_load_ms: rt.load_ms,
            device_bytes: rt.engine.device_bytes()?,
            peak_rss_bytes: peak_rss_bytes(),
            synthetic,
            prompts,
        };
        if args.json {
            println!("{}", serde_json::to_string_pretty(&out)?);
            return Ok(());
        }
        println!("Muse Glimmer on CUDA: {}", out.model);
        for (name, s) in &out.synthetic {
            println!("  {name:<8} {:>9.1} tok/s  ({:.1} ms)", s.tok_per_sec, s.wall_ms);
        }
        println!(
            "  {:<16} {:>7} {:>12} {:>12} {:>12} {:>10} {:>7}",
            "prompt", "tokens", "prefill t/s", "plain t/s", "dflash2 t/s", "tok/step", "match"
        );
        for p in &out.prompts {
            let plain = p.plain.as_ref();
            let spec = p.dflash2.as_ref();
            println!(
                "  {:<16} {:>7} {:>12.1} {:>12.1} {:>12} {:>10} {:>7}",
                p.id,
                p.prompt_tokens,
                plain.map_or(0.0, |m| m.prefill_tok_s),
                plain.map_or(0.0, |m| m.decode_tok_s),
                spec.map_or("-".to_string(), |m| format!("{:.1}", m.decode_tok_s)),
                spec.map_or("-".to_string(), |m| format!("{:.2}", m.mean_tokens_per_step)),
                p.tokens_match.map_or("-", |b| if b { "yes" } else { "NO" })
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_resolution() {
        assert_eq!(resolve_glimmer_spec(SpecArg::Off, Some(8), true).unwrap(), (false, 0));
        assert_eq!(resolve_glimmer_spec(SpecArg::Auto, None, false).unwrap(), (false, 0));
        assert_eq!(resolve_glimmer_spec(SpecArg::Auto, None, true).unwrap(), (true, 15));
        assert_eq!(resolve_glimmer_spec(SpecArg::Mtp, Some(40), true).unwrap(), (true, 15));
        assert_eq!(resolve_glimmer_spec(SpecArg::Mtp, Some(0), true).unwrap(), (true, 1));
        assert!(resolve_glimmer_spec(SpecArg::Mtp, None, false).is_err());
        assert!(resolve_glimmer_spec(SpecArg::Suffix, None, true).is_err());
    }

    #[test]
    fn civil_dates() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(19_782), "2024-02-29");
        assert_eq!(civil_date(20_805), "2026-12-18");
        assert_eq!(civil_date(-1), "1969-12-31");
    }

    #[test]
    fn drafter_lookup() {
        let dir = std::env::temp_dir().join(format!("loopy-glimmer-drafter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("Model-INT4-Q4_K.gguf");
        assert_eq!(resolve_drafter(&model, None), None);
        let sibling = dir.join("dflash-Model-INT4-Q4_K.gguf");
        std::fs::write(&sibling, b"x").unwrap();
        assert_eq!(resolve_drafter(&model, None), Some(sibling));
        let explicit = dir.join("other.gguf");
        assert_eq!(resolve_drafter(&model, Some(&explicit)), Some(explicit));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
