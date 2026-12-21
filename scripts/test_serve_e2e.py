#!/usr/bin/env python3
"""Live end-to-end verification suite for `loopy serve` using Python stdlib only."""

import argparse
import concurrent.futures
import json
import sys
import urllib.error
import urllib.request


class RequestFailure(AssertionError):
    pass


def http_request(base_url, method, path, headers=None, body_obj=None, timeout=120):
    url = base_url.rstrip("/") + path
    hdrs = dict(headers or {})
    data = None
    if body_obj is not None:
        data = json.dumps(body_obj).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, dict(resp.headers.items()), raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, dict(e.headers.items()), raw


def parse_sse(base_url, path, headers, body_obj, timeout=120):
    url = base_url.rstrip("/") + path
    hdrs = dict(headers or {})
    hdrs.setdefault("Content-Type", "application/json")
    data = json.dumps(body_obj).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    events = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"expected 200, got {resp.status}"
        event_name = "message"
        data_lines = []
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if data_lines:
                    events.append((event_name, "\n".join(data_lines)))
                    event_name = "message"
                    data_lines = []
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            events.append((event_name, "\n".join(data_lines)))
    return events


def check(cond, msg):
    if not cond:
        raise RequestFailure(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--api-key", default="")
    ap.add_argument(
        "--cors-origin",
        default="",
        help="value the server was started with (`loopy serve --cors-origin ...`); "
        "leave empty when the server runs without the flag",
    )
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    auth = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    print("[1/12] Public Web UI, assets, /health, /ready...")
    st, _, body = http_request(base, "GET", "/")
    check(st == 200 and "<title>loopy</title>" in body, f"GET / failed: {st}")

    st, hdrs, body = http_request(base, "GET", "/assets/app.js")
    check(st == 200 and "LoopyMarkdown" in body, f"GET /assets/app.js failed: {st}")

    st, _, body = http_request(base, "GET", "/health")
    check(st == 200, f"/health status={st}")
    health = json.loads(body)
    check(health["status"] == "ok" and health["ready"] is True, f"bad health: {health}")
    check(health["backend"] == "cuda", f"expected backend=cuda, got {health}")
    model_id = health["model"]
    print(f"       model={model_id}, spec={health['spec_mode']}, max_batch={health['max_batch']}")

    st, _, body = http_request(base, "GET", "/ready")
    check(st == 200 and json.loads(body)["ready"] is True, f"/ready failed: {st} {body}")

    print("[2/12] CORS OPTIONS preflight...")
    st, hdrs, _ = http_request(base, "OPTIONS", "/v1/chat/completions")
    lower_hdrs = {k.lower(): v for k, v in hdrs.items()}
    check(st == 204, f"OPTIONS status={st}")
    if args.cors_origin:
        got = lower_hdrs.get("access-control-allow-origin")
        check(got == args.cors_origin, f"expected CORS origin {args.cors_origin!r}, got {got!r}")
    else:
        # The server sends CORS headers only when started with --cors-origin.
        cors = [k for k in lower_hdrs if k.startswith("access-control-")]
        check(not cors, f"unexpected CORS headers without --cors-origin: {cors}")

    print("[3/12] Auth enforcement & model discovery...")
    if args.api_key:
        for path in ["/v1/models", "/metrics", "/v1/status"]:
            st, _, _ = http_request(base, "GET", path)
            check(st == 401, f"expected 401 unauth for {path}, got {st}")
        st, _, _ = http_request(
            base, "GET", "/v1/models", headers={"Authorization": "Bearer wrong-key"}
        )
        check(st == 401, f"expected 401 bad Bearer, got {st}")

    st, _, body = http_request(base, "GET", "/v1/models", headers=auth)
    check(st == 200, f"/v1/models failed: {st} {body}")
    models_json = json.loads(body)
    check(models_json["object"] == "list" and len(models_json["data"]) >= 1, f"bad models: {models_json}")

    st, _, body = http_request(base, "GET", f"/v1/models/{model_id}", headers=auth)
    check(st == 200 and json.loads(body)["id"] == model_id, f"/v1/models/{model_id} failed: {st}")

    st, _, _ = http_request(base, "GET", "/v1/models/no-such-model", headers=auth)
    check(st == 404, f"expected 404 for unknown model, got {st}")

    if args.api_key:
        st, _, body = http_request(
            base, "GET", "/metrics", headers={"x-api-key": args.api_key}
        )
        check(st == 200 and "loopy_requests_total" in body, f"x-api-key /metrics failed: {st}")

    print("[4/12] Chat completions non-streaming (greedy, reasoning_effort=off)...")
    st, hdrs, body = http_request(
        base,
        "POST",
        "/v1/chat/completions",
        headers=auth,
        body_obj={
            "model": model_id,
            "messages": [{"role": "user", "content": "What is 2 + 2? Answer with just the number."}],
            "temperature": 0.0,
            "max_tokens": 32,
            "reasoning_effort": "off",
            "stream": False,
        },
    )
    check(st == 200, f"chat non-stream failed: {st} {body}")
    resp = json.loads(body)
    lower_hdrs = {k.lower(): v for k, v in hdrs.items()}
    check("x-loopy-ttft-ms" in lower_hdrs and "x-loopy-decode-tok-s" in lower_hdrs, f"missing telemetry headers: {hdrs}")
    content = resp["choices"][0]["message"]["content"]
    check("4" in content, f"expected '4' in {content!r}")
    check(resp["usage"]["completion_tokens"] > 0, f"bad usage: {resp['usage']}")

    print("[5/12] Chat completions streaming + include_usage...")
    events = parse_sse(
        base,
        "/v1/chat/completions",
        auth,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
            "temperature": 0.0,
            "max_tokens": 48,
            "reasoning_effort": "off",
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    check(events[-1][1] == "[DONE]", f"missing [DONE] sentinel: {events[-2:]}")
    streamed_text = []
    saw_usage = False
    for _, payload in events:
        if payload == "[DONE]":
            continue
        j = json.loads(payload)
        if j.get("usage") and j["usage"].get("completion_tokens", 0) > 0:
            saw_usage = True
        for ch in j.get("choices", []):
            delta = ch.get("delta", {})
            if delta.get("content"):
                streamed_text.append(delta["content"])
    full_stream = "".join(streamed_text)
    check(saw_usage, "expected usage chunk in SSE stream")
    check("1" in full_stream and "5" in full_stream, f"unexpected streamed text: {full_stream!r}")

    print("[6/12] Chat completions with reasoning_effort=low...")
    st, _, body = http_request(
        base,
        "POST",
        "/v1/chat/completions",
        headers=auth,
        body_obj={
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "Compute 17 * 24 step by step, then end with only the final integer.",
                }
            ],
            "temperature": 0.0,
            "max_tokens": 512,
            "reasoning_effort": "low",
            "stream": False,
        },
    )
    check(st == 200, f"thinking request failed: {st} {body}")
    msg = json.loads(body)["choices"][0]["message"]
    reasoning = msg.get("reasoning_content", "")
    ans = msg.get("content") or ""
    check(len(reasoning.strip()) > 0, f"expected non-empty reasoning_content, got msg={msg}")
    check("<think>" not in ans and "</think>" not in ans, f"raw think tags leaked into content: {ans!r}")
    check("408" in ans or "408" in reasoning, f"expected 408 in output: {msg}")

    print("[7/12] Chat completions non-greedy sampling + penalties...")
    st, _, body = http_request(
        base,
        "POST",
        "/v1/chat/completions",
        headers=auth,
        body_obj={
            "model": model_id,
            "messages": [{"role": "user", "content": "Give one concise sentence about coral reefs."}],
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.1,
            "seed": 42,
            "max_tokens": 64,
            "reasoning_effort": "off",
            "stream": False,
        },
    )
    check(st == 200, f"non-greedy sampling failed: {st} {body}")
    ng_msg = json.loads(body)["choices"][0]["message"]["content"]
    check(len((ng_msg or "").strip()) > 0, f"empty sampled content: {body}")

    print("[8/12] Real Qwen4 tool calling round-trip...")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    st, _, body = http_request(
        base,
        "POST",
        "/v1/chat/completions",
        headers=auth,
        body_obj={
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "What is the current weather in Tokyo? Use the get_weather tool with celsius.",
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "off",
            "stream": False,
        },
    )
    check(st == 200, f"tool turn 1 failed: {st} {body}")
    r_tool = json.loads(body)["choices"][0]
    tcs = r_tool["message"].get("tool_calls", [])
    check(
        r_tool["finish_reason"] == "tool_calls" and len(tcs) >= 1,
        f"expected tool_calls finish_reason & list, got: {r_tool}",
    )
    tc = tcs[0]
    check(tc["function"]["name"] == "get_weather", f"unexpected tool name: {tc}")
    tc_args = json.loads(tc["function"]["arguments"])
    check("tokyo" in str(tc_args.get("city", "")).lower(), f"bad tool args: {tc_args}")

    st, _, body = http_request(
        base,
        "POST",
        "/v1/chat/completions",
        headers=auth,
        body_obj={
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "What is the current weather in Tokyo? Use the get_weather tool with celsius.",
                },
                r_tool["message"],
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": "get_weather",
                    "content": json.dumps({"city": "Tokyo", "temperature_c": 22, "condition": "clear sky"}),
                },
            ],
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 128,
            "reasoning_effort": "off",
            "stream": False,
        },
    )
    check(st == 200, f"tool turn 2 failed: {st} {body}")
    final_ans = json.loads(body)["choices"][0]["message"]["content"] or ""
    check("22" in final_ans or "tokyo" in final_ans.lower() or "clear" in final_ans.lower(), f"unexpected turn 2 reply: {final_ans!r}")

    print("[9/12] /v1/completions non-streaming and streaming...")
    st, _, body = http_request(
        base,
        "POST",
        "/v1/completions",
        headers=auth,
        body_obj={
            "model": model_id,
            "prompt": "The capital of Japan is",
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": False,
        },
    )
    check(st == 200, f"/v1/completions failed: {st} {body}")
    cmpl = json.loads(body)
    check(cmpl["object"] == "text_completion" and len(cmpl["choices"][0]["text"].strip()) > 0, f"bad completion: {cmpl}")

    cmpl_events = parse_sse(
        base,
        "/v1/completions",
        auth,
        {
            "model": model_id,
            "prompt": "One, two, three,",
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    check(cmpl_events[-1][1] == "[DONE]", f"completions stream missing [DONE]: {cmpl_events}")

    print("[10/12] Anthropic /v1/messages non-streaming and streaming...")
    st, _, body = http_request(
        base,
        "POST",
        "/v1/messages",
        headers=auth,
        body_obj={
            "model": model_id,
            "system": "Be brief.",
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "temperature": 0.0,
            "max_tokens": 32,
            "stream": False,
        },
    )
    check(st == 200, f"/v1/messages failed: {st} {body}")
    ant = json.loads(body)
    check(ant["type"] == "message" and ant["usage"]["output_tokens"] > 0, f"bad anthropic resp: {ant}")

    ant_events = parse_sse(
        base,
        "/v1/messages",
        auth,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say hi."}],
            "temperature": 0.0,
            "max_tokens": 24,
            "stream": True,
        },
    )
    ev_names = [e[0] for e in ant_events]
    for needed in ["message_start", "content_block_start", "content_block_stop", "message_delta", "message_stop"]:
        check(needed in ev_names, f"Anthropic stream missing {needed}: {ev_names}")

    print("[11/12] 4 concurrent requests exercising Qwen4 continuous batching (greedy + non-greedy)...")
    batch_jobs = [
        {"messages": [{"role": "user", "content": "Name one planet in our solar system."}], "temperature": 0.0},
        {"messages": [{"role": "user", "content": "Name one primary color."}], "temperature": 0.6, "presence_penalty": 0.1},
        {"messages": [{"role": "user", "content": "What is 10 + 15?"}], "temperature": 0.0},
        {"messages": [{"role": "user", "content": "Write a 5-word greeting."}], "temperature": 0.5},
    ]

    def run_one(cfg):
        return http_request(
            base,
            "POST",
            "/v1/chat/completions",
            headers=auth,
            body_obj={
                "model": model_id,
                "messages": cfg["messages"],
                "temperature": cfg["temperature"],
                "presence_penalty": cfg.get("presence_penalty", 0.0),
                "max_tokens": 32,
                "reasoning_effort": "off",
                "stream": False,
            },
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_one, batch_jobs))
    for idx, (rst, _, rbody) in enumerate(results):
        check(rst == 200, f"concurrent job {idx} failed: {rst} {rbody}")
        rj = json.loads(rbody)
        check(len((rj["choices"][0]["message"]["content"] or "").strip()) > 0, f"concurrent job {idx} empty: {rj}")

    print("[12/12] Context overflow HTTP 400 and /v1/status telemetry...")
    huge = "word " * 20000
    st, _, body = http_request(
        base,
        "POST",
        "/v1/chat/completions",
        headers=auth,
        body_obj={
            "model": model_id,
            "messages": [{"role": "user", "content": huge}],
            "max_tokens": 8,
        },
    )
    check(st == 400 and "context_length_exceeded" in body, f"expected 400 context_length_exceeded, got {st} {body}")

    st, _, body = http_request(base, "GET", "/v1/status", headers=auth)
    check(st == 200, f"/v1/status failed: {st}")
    status_json = json.loads(body)
    check(status_json["total_requests"] >= 10, f"unexpected total_requests: {status_json}")
    check(status_json["total_completion_tokens"] > 0, f"unexpected token count: {status_json}")
    check(status_json["avg_decode_tok_s"] > 0.0, f"unexpected avg_decode_tok_s: {status_json}")
    print(
        f"PASS: all 12 E2E checks succeeded "
        f"(total_requests={status_json['total_requests']}, "
        f"completion_tokens={status_json['total_completion_tokens']}, "
        f"avg_decode_tok_s={status_json['avg_decode_tok_s']:.1f})."
    )


if __name__ == "__main__":
    try:
        main()
    except RequestFailure as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
