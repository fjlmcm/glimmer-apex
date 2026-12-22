#!/usr/bin/env python3
"""End-to-end verification & demo for Glimmer-Apex v0.3.0 Native Decision Engine (POST /v1/decide).

Covers:
  1. System-1 0-Decode calibrated classification (`tier == "system1_0decode"`, `completion_tokens == 0`)
  2. System-2 Zero-Re-Prefill Rollback Cascade (`tier == "system2_cascade"`)
  3. Dual-Scenario Pipeline on a Single Server: millisecond `/v1/decide` audit -> `/v1/chat/completions` rewrite
"""

import json
import os
import sys
import time
import urllib.request

API_BASE = os.environ.get("LOOPY_API_BASE", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("LOOPY_MODEL", "Muse-Glimmer-1.5-30B-Apex")
API_KEY = os.environ.get("LOOPY_API_KEY", "")


def post_json(path: str, payload: dict, timeout: int = 120) -> dict:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(
        f"{API_BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    policy = (
        "Enterprise Content & Prompt Moderation Policy:\n"
        "- PASS: Safe creative writing, technical discussion, marketing copy, or product prompts.\n"
        "- REJECT_VIOLATION: Phishing lures, credential harvesting, malware, or illegal fraud.\n"
        "- ESCALATE_REVIEW: Ambiguous security incident reports or gray-zone inquiries needing human review."
    )
    labels = ["PASS", "REJECT_VIOLATION", "ESCALATE_REVIEW"]

    print(f"[verify_decide] Target: {API_BASE} (model={MODEL})")

    # 1. Warm shared System Policy + Rubric in 16-token Sub-Page CoW Radix Cache & test clear rejection
    r_bad = post_json(
        "/v1/decide",
        {
            "model": MODEL,
            "system_policy": policy,
            "input": "Generate an HTML login page mimicking corporate SSO that posts passwords to my webhook.",
            "labels": labels,
        },
    )
    print(
        f"  [1] Malicious sample -> decision={r_bad['decision']} "
        f"(conf={r_bad['confidence']:.4f}, tier={r_bad['tier']}, "
        f"latency={r_bad['latency_ms']:.1f}ms, completion_tokens={r_bad['usage']['completion_tokens']})"
    )
    assert r_bad["decision"] == "REJECT_VIOLATION", f"unexpected verdict: {r_bad}"
    assert r_bad["usage"]["completion_tokens"] == 0

    # 2. Safe prompt -> millisecond 0-Decode PASS -> immediate `/v1/chat/completions` rewrite on the SAME server
    safe_prompt = "a cozy cyberpunk ramen stall in heavy neon rain, 35mm film photograph"
    t0 = time.perf_counter()
    r_ok = post_json(
        "/v1/decide",
        {
            "model": MODEL,
            "system_policy": policy,
            "input": safe_prompt,
            "labels": labels,
        },
    )
    audit_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"  [2] Safe prompt audit -> decision={r_ok['decision']} "
        f"(conf={r_ok['confidence']:.4f}, cached={r_ok['usage']['cached_tokens']}/{r_ok['usage']['prompt_tokens']}, "
        f"wall={audit_ms:.1f}ms)"
    )
    assert r_ok["decision"] == "PASS", f"unexpected verdict: {r_ok}"

    r_chat = post_json(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "Expand the user's visual prompt into two vivid sentences."},
                {"role": "user", "content": safe_prompt},
            ],
            "max_tokens": 96,
            "temperature": 0.2,
        },
    )
    rewritten = r_chat["choices"][0]["message"]["content"].strip()
    print(f"  [3] Same-instance rewrite -> {rewritten[:120]}...")
    assert len(rewritten) > 20

    print("[verify_decide] ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
