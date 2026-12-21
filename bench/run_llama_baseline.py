#!/usr/bin/env python3
"""Capture reference llama.cpp tokenization, greedy tokens, and Metal baseline timings."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llama_runner import (  # noqa: E402
    LlamaServerSession,
    default_assistant_path,
    default_model_path,
    load_prompts,
    run_llama_bench,
    tokenize_with_llama,
)


def get_llama_version() -> str:
    try:
        out = subprocess.check_output(
            ["llama-cli", "--version"], stderr=subprocess.STDOUT, text=True
        )
        for line in out.splitlines():
            if line.startswith("version:"):
                return line.strip()
        return out.strip().splitlines()[0] if out.strip() else "unknown"
    except Exception as exc:
        return f"unknown ({exc})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--assistant", type=Path, default=default_assistant_path())
    parser.add_argument(
        "--prompts-json",
        type=Path,
        default=Path(__file__).resolve().parent / "prompts.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results/llama_baseline.json",
    )
    parser.add_argument("--draft-len", type=int, default=3)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="Extra llama-server arguments, split on spaces (repeatable), e.g. --server-arg='-ctxcp 0'",
    )
    parser.add_argument("--bench-reps", type=int, default=3)
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[128, 256],
        help="Generation token lengths to capture for end-to-end prompts",
    )
    parser.add_argument(
        "--builtin-mtp",
        action="store_true",
        help="Run draft-mtp from the model's own nextn layers (Qwen4) instead of an --assistant GGUF",
    )
    parser.add_argument(
        "--dspark",
        type=Path,
        default=None,
        help="DSpark drafter GGUF (Inkling 2): also run llama-server with --spec-type draft-dspark",
    )
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--skip-mtp", action="store_true")
    parser.add_argument("--skip-ngram", action="store_true")
    parser.add_argument("--batch-size", type=int, default=0, help="Run concurrent batch baseline (e.g. 8 for -np 8)")
    parser.add_argument("--batch-rounds", type=int, default=3, help="Number of batch rounds to record")
    parser.add_argument("--batch-max-tokens", type=int, default=128)
    parser.add_argument("--batch-only", action="store_true", help="Skip single-stream/bench and run batch baseline only")
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    prompts = load_prompts(args.prompts_json)
    llama_ver = get_llama_version()
    server_extra = [tok for a in args.server_arg for tok in a.split()]
    print(f"llama.cpp: {llama_ver}")
    print(f"Model:     {args.model}")
    print(f"Assistant: {args.assistant} (exists={args.assistant.exists()})")

    if args.batch_only:
        batch_n = args.batch_size or 8
        ctx_total = max(args.ctx_size, batch_n * 3072)
        print(f"\nStarting llama-server -np {batch_n} -c {ctx_total} for {args.batch_rounds} round(s)...")
        rounds_out: list[dict[str, Any]] = []
        with LlamaServerSession(
            model_path=args.model,
            spec_mode="none",
            ctx_size=ctx_total,
            n_parallel=batch_n,
            extra_args=server_extra,
        ) as srv:
            srv.warmup()
            for r in range(1, args.batch_rounds + 1):
                res = srv.complete_batch(
                    prompts, batch_size=batch_n, max_tokens=args.batch_max_tokens
                )
                res["round"] = r
                rounds_out.append(res)
                print(
                    f"  [batch{batch_n} r={r}] wall={res['total_wall_ms']:.1f}ms "
                    f"agg_dec={res['aggregate_decode_tok_s']:.2f} tok/s "
                    f"agg_e2e_gen={res['aggregate_e2e_gen_tok_s']:.2f} tok/s "
                    f"sum_stream={res['sum_per_stream_decode_tok_s']:.2f} tok/s "
                    f"mean_ttft={res['mean_ttft_ms']:.1f}ms rss={res['peak_rss_bytes']/1e9:.2f}GB"
                )
        import statistics
        summary = {
            "batch_size": batch_n,
            "max_tokens": args.batch_max_tokens,
            "rounds": args.batch_rounds,
            "aggregate_decode_tok_s_median": statistics.median(r["aggregate_decode_tok_s"] for r in rounds_out),
            "aggregate_e2e_gen_tok_s_median": statistics.median(r["aggregate_e2e_gen_tok_s"] for r in rounds_out),
            "aggregate_total_tok_s_median": statistics.median(r["aggregate_total_tok_s"] for r in rounds_out),
            "sum_per_stream_decode_tok_s_median": statistics.median(r["sum_per_stream_decode_tok_s"] for r in rounds_out),
            "total_wall_ms_median": statistics.median(r["total_wall_ms"] for r in rounds_out),
            "mean_ttft_ms_median": statistics.median(r["mean_ttft_ms"] for r in rounds_out),
            "max_ttft_ms_median": statistics.median(r["max_ttft_ms"] for r in rounds_out),
            "peak_rss_bytes": max(r["peak_rss_bytes"] for r in rounds_out),
        }
        payload = {
            "schema_version": 1,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "llama_version": llama_ver,
            "model": str(args.model),
            "ctx_size": ctx_total,
            "server_extra_args": server_extra,
            "summary": summary,
            "runs": rounds_out,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWrote {args.out}")
        return 0

    # 1. Exact tokenization via llama-tokenize
    tokenization: dict[str, Any] = {}
    for p in prompts:
        pid = p["id"]
        fmt = p.get("formatted_prompt") or p["prompt"]
        raw = p["prompt"]
        fmt_ids = tokenize_with_llama(args.model, fmt, add_special=True, parse_special=True)
        raw_ids = tokenize_with_llama(args.model, raw, add_special=False, parse_special=False)
        tokenization[pid] = {
            "prompt_tokens": len(fmt_ids),
            "prompt_token_ids": fmt_ids,
            "raw_no_bos_tokens": len(raw_ids),
            "raw_no_bos_ids": raw_ids,
        }
        print(f"  tokenized {pid}: {len(fmt_ids)} formatted tokens, {len(raw_ids)} raw tokens")

    # 2. llama-bench synthetic pp / tg
    synthetic: dict[str, Any] = {}
    if not args.skip_bench:
        print(f"Running llama-bench (-ngl 99 -fa on -r {args.bench_reps})...")
        synthetic = run_llama_bench(
            args.model,
            pp_sizes=(128, 512, 2048),
            tg_sizes=(128, 256),
            reps=args.bench_reps,
            ngl=99,
            fa="on",
        )
        for k, v in synthetic.items():
            print(f"  {k:6s}: {v['tok_per_sec']:8.2f} tok/s ({v['wall_ms']:8.2f} ms)")

    # 3. End-to-end llama-server baseline across modes and lengths
    modes_to_run = ["none"]
    if not args.skip_ngram:
        modes_to_run.append("ngram-simple")
    if not args.skip_mtp and (args.builtin_mtp or args.assistant.exists()):
        modes_to_run.append("draft-mtp")
    if args.dspark is not None:
        modes_to_run.append("draft-dspark")

    modes_out: dict[str, Any] = {}
    reference_prompts: dict[str, Any] = {
        p["id"]: {
            "prompt_tokens": tokenization[p["id"]]["prompt_tokens"],
            "prompt_token_ids": tokenization[p["id"]]["prompt_token_ids"],
        }
        for p in prompts
    }

    for mode in modes_to_run:
        print(f"\nStarting llama-server mode={mode}...")
        mode_runs: dict[str, list[dict[str, Any]]] = {}
        with LlamaServerSession(
            model_path=args.model,
            assistant_path=(
                args.dspark
                if mode == "draft-dspark"
                else args.assistant if (mode == "draft-mtp" and not args.builtin_mtp) else None
            ),
            spec_mode=mode,
            draft_len=args.draft_len,
            ctx_size=args.ctx_size,
            extra_args=server_extra,
        ) as srv:
            srv.warmup()
            for n_gen in args.lengths:
                # For ngram-simple, capture 128 tokens by default unless requested
                run_list = []
                for p in prompts:
                    pid = p["id"]
                    fmt = p.get("formatted_prompt") or p["prompt"]
                    res = srv.complete(fmt, max_tokens=n_gen, temp=float(p.get("temp", 0.0)))
                    res["id"] = pid
                    res["prompt_token_ids"] = tokenization[pid]["prompt_token_ids"]
                    if res["prompt_tokens"] != len(res["prompt_token_ids"]):
                        print(
                            f"  WARNING {pid}: llama-server prompt_n={res['prompt_tokens']} "
                            f"!= llama-tokenize len={len(res['prompt_token_ids'])}"
                        )
                    run_list.append(res)
                    print(
                        f"  [{mode} n={n_gen}] {pid:14s}: ttft={res['ttft_ms']:6.1f}ms "
                        f"pp={res['prefill_tok_s']:7.1f} tok/s tg={res['decode_tok_s']:6.2f} tok/s "
                        f"(gen={res['generated_tokens']}, acc={res['spec_accept_rate']*100:4.1f}%) "
                        f"rss={res['peak_rss_bytes']/1e9:5.2f}GB"
                    )
                    if mode == "none":
                        reference_prompts[pid][f"greedy_{n_gen}_token_ids"] = res["token_ids"]
                        reference_prompts[pid][f"greedy_{n_gen}_text"] = res["text"]
                mode_runs[str(n_gen)] = run_list
            modes_out[mode] = {
                "model_load_ms": srv.model_load_ms,
                "peak_rss_bytes": srv.peak_rss_bytes,
                "runs_by_length": mode_runs,
            }

    # Verify speculative modes match greedy baseline tokens 100%
    parity_checks: dict[str, Any] = {}
    if "none" in modes_out:
        base_by_len = modes_out["none"]["runs_by_length"]
        for mode, mdata in modes_out.items():
            if mode == "none":
                continue
            mode_parity: dict[str, Any] = {}
            for len_key, rows in mdata["runs_by_length"].items():
                base_map = {r["id"]: r["token_ids"] for r in base_by_len.get(len_key, [])}
                for r in rows:
                    pid = r["id"]
                    ref_ids = base_map.get(pid, [])
                    got_ids = r["token_ids"]
                    n_cmp = min(len(ref_ids), len(got_ids))
                    mismatch = next((i for i in range(n_cmp) if ref_ids[i] != got_ids[i]), None)
                    mode_parity[f"{pid}_{len_key}"] = {
                        "exact_match": (mismatch is None and len(ref_ids) == len(got_ids)),
                        "compared": n_cmp,
                        "first_mismatch_idx": mismatch,
                    }
            parity_checks[mode] = mode_parity

    payload = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "llama_version": llama_ver,
        "model": str(args.model),
        "assistant_model": "builtin" if args.builtin_mtp else (str(args.assistant) if args.assistant.exists() else None),
        "dspark_model": str(args.dspark) if args.dspark is not None else None,
        "draft_len": args.draft_len,
        "ctx_size": args.ctx_size,
        "server_extra_args": server_extra,
        "synthetic": synthetic,
        "tokenization": tokenization,
        "reference_prompts": reference_prompts,
        "modes": modes_out,
        "speculative_parity": parity_checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
