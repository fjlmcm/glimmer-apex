#!/usr/bin/env python3
"""Build long-context prompt suites for Inkling 2 Mini and Qwen4 from this repo's own docs and Rust
source, so the text does not repeat and suffix drafting gets no free matches.
Usage: long_ctx_prompts.py <out_dir> [target_tokens ...]   (default 12000 24000 55000)"""
import glob, json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
CHARS_PER_TOKEN = 2.7  # Inkling tokenizer on this text; the bench reports exact counts
QUESTION = ("\n\nYou have read the design documents and Rust source of an LLM inference engine above. "
            "Explain how a single decode step flows through the engine, naming the files and functions involved, "
            "then list the three parts of the code most likely to hide a correctness bug and why.")

def pool():
    files = sorted(glob.glob(f"{ROOT}/docs/*.md")) + sorted(glob.glob(f"{ROOT}/crates/**/*.rs", recursive=True))
    for f in files:
        yield f"\n\n=== {os.path.relpath(f, ROOT)} ===\n" + open(f, encoding="utf-8", errors="replace").read()

def body(n_chars):
    out, size = [], 0
    for chunk in pool():
        if size + len(chunk) > n_chars:
            out.append(chunk[: n_chars - size]); break
        out.append(chunk); size += len(chunk)
    return "Read the following repository contents carefully, then answer the question at the end." + "".join(out) + QUESTION

def main():
    out_dir = sys.argv[1]
    targets = [int(t) for t in sys.argv[2:]] or [12000, 24000, 55000]
    os.makedirs(out_dir, exist_ok=True)
    ink, qwen = [], []
    for t in targets:
        text = body(int(t * CHARS_PER_TOKEN))
        pid = f"ctx_{t // 1000}k"
        base = {"id": pid, "description": f"Repo docs and source, about {t} tokens", "max_tokens": 128, "temp": 0.0}
        ink_text = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                    "<|message_user|><|content_text|>" + text + "<|end_message|>")
        qwen_text = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        # The bench feeds `prompt` as is when chat_template is false, so it holds the formatted text.
        ink.append({**base, "prompt": ink_text, "chat_template": False, "formatted_prompt": ink_text})
        qwen.append({**base, "prompt": qwen_text, "chat_template": False, "formatted_prompt": qwen_text})
    for name, ps in (("inkling2", ink), ("qwen4", qwen)):
        json.dump({"schema_version": 1, "prompts": ps}, open(f"{out_dir}/long_ctx_{name}.json", "w"))
        print(name, [(p["id"], len(p["formatted_prompt"])) for p in ps])

main()
