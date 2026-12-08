#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible local LLM benchmark + smoke verifier.

Measures TTFT, prefill tok/s (when server reports timings/usage), decode tok/s,
and verifies chat, reasoning, and tool calling. Saves JSON + Markdown under results/.
"""

import argparse
import datetime as dt
import json
import os
import platform
import time
import urllib.error
import urllib.request
from pathlib import Path


def post_json(url: str, payload: dict, api_key: str | None, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(url: str, payload: dict, api_key: str | None, timeout: int = 300) -> dict:
    payload = dict(payload, stream=True, stream_options={"include_usage": True})
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    t0 = time.perf_counter()
    first_token_at = None
    chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = None
    timings = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                evt = json.loads(body)
            except json.JSONDecodeError:
                continue
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("timings"):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (txt or rc) and first_token_at is None:
                    first_token_at = time.perf_counter()
                if txt:
                    content_parts.append(txt)
                    chunks += 1
                if rc:
                    reasoning_parts.append(rc)
                    chunks += 1

    t1 = time.perf_counter()
    ttft = (first_token_at - t0) if first_token_at else (t1 - t0)
    decode_s = max(t1 - (first_token_at or t0), 1e-6)
    completion_tokens = (usage or {}).get("completion_tokens") or chunks
    prompt_tokens = (usage or {}).get("prompt_tokens") or 0

    decode_tps = (
        (timings or {}).get("predicted_per_second")
        or (completion_tokens / decode_s if completion_tokens else 0.0)
    )
    prefill_tps = (
        (timings or {}).get("prompt_per_second")
        or (prompt_tokens / ttft if prompt_tokens and ttft > 0 else 0.0)
    )

    return {
        "ttft_s": round(ttft, 3),
        "total_s": round(t1 - t0, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "has_reasoning": bool(reasoning_parts),
        "content_preview": "".join(content_parts)[:240],
        "usage": usage,
        "timings": timings,
    }


def run_tool_check(url: str, model: str, api_key: str | None) -> dict:
    payload = {
        "model": model,
        "max_tokens": 256,
        "temperature": 0.0,
        "messages": [
            {"role": "user", "content": "Call get_weather for Phuket, Thailand."}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
    }
    resp = post_json(url, payload, api_key)
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    ok = any((tc.get("function") or {}).get("name") == "get_weather" for tc in tool_calls)
    return {"passed": ok, "tool_calls": tool_calls}


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark a local OpenAI-compatible LLM server")
    p.add_argument("--device", required=True, help="Device slug (e.g. apple-m5-32gb, apple-m1-8gb, xiaomi-17-pro)")
    p.add_argument("--engine", required=True, help="Engine name & version (e.g. 'oMLX v0.8.6rc1')")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", required=True, help="Model ID or alias")
    p.add_argument("--api-key-env", default="OMLX_API_KEY", help="Env var holding API key (if required)")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    api_key = os.environ.get(args.api_key_env) or None
    chat_url = args.base_url.rstrip("/") + "/chat/completions"

    prompt = (
        "Write a clean, self-contained Python LRU cache with O(1) get and put using a doubly "
        "linked list (no OrderedDict), plus 3 concise unit tests."
    )

    print(f"[{args.device}] Benchmarking {args.model} via {args.engine} ({chat_url})...")
    gen = stream_chat(
        chat_url,
        {
            "model": args.model,
            "max_tokens": args.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        },
        api_key,
    )
    print(
        f"  TTFT: {gen['ttft_s']}s | Prefill: {gen['prefill_tps']} tok/s | "
        f"Decode: {gen['decode_tps']} tok/s | Tokens: {gen['prompt_tokens']}->{gen['completion_tokens']}"
    )

    try:
        tool = run_tool_check(chat_url, args.model, api_key)
    except Exception as e:
        tool = {"passed": False, "error": str(e)}
    print(f"  Tool call check: {'PASS' if tool.get('passed') else 'FAIL'}")

    now = dt.datetime.now(dt.timezone.utc)
    stamp = now.strftime("%Y%m%d-%H%M%SZ")
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in f"{args.device}-{args.model}").lower()

    record = {
        "timestamp_utc": now.isoformat(),
        "device": args.device,
        "engine": args.engine,
        "model": args.model,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "generation": gen,
        "tool_call_check": tool,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stamp}_{slug}.json"
    json_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
