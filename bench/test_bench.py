#!/usr/bin/env python3
"""Unit and integration tests for benchnode scripts (stdlib unittest only)."""

import copy
import hashlib
import http.server
import io
import json
import re
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_openai  # noqa: E402
import check_recipes  # noqa: E402
import export_registry  # noqa: E402
import stream as bench_stream  # noqa: E402


class MockLabState:
    def __init__(
        self,
        *,
        served_model: str = "qwen4",
        think_leak: bool = False,
        disable_tokenizer: bool = False,
        low_prompt_tokens: bool = False,
        speed_delay_s: float = 0.0,
        require_model_on_tokenize: bool = False,
    ):
        self.served_model = served_model
        self.think_leak = think_leak
        self.disable_tokenizer = disable_tokenizer
        self.low_prompt_tokens = low_prompt_tokens
        self.speed_delay_s = speed_delay_s
        self.require_model_on_tokenize = require_model_on_tokenize
        self.received_max_tokens: list[object] = []
        self.chat_requests: list[dict] = []
        self.tokenize_requests: list[dict] = []


def start_mock_server(state: MockLabState) -> tuple[http.server.ThreadingHTTPServer, str, threading.Thread]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": state.served_model}]})
                return
            if self.path == "/health":
                self._send_json(
                    200,
                    {"status": "healthy", "engine_pool": {"current_model_memory": int(19.5 * (1024**3))}},
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if self.path == "/v1/messages/count_tokens":
                if state.disable_tokenizer:
                    self._send_json(404, {"error": "tokenizer disabled"})
                    return
                msgs = body.get("messages") or []
                content = msgs[0].get("content", "") if msgs else ""
                # Base chat template overhead = 12 tokens; whitespace-split word count approximates tokens
                words = len(content.split()) if content else 0
                self._send_json(200, {"input_tokens": 12 + words})
                return

            if self.path in ("/tokenize", "/v1/tokenize"):
                state.tokenize_requests.append({"path": self.path, "body": body})
                if state.require_model_on_tokenize and not state.disable_tokenizer:
                    if body.get("model") != state.served_model or "prompt" not in body:
                        self._send_json(400, {"detail": "No model specified and no default model set"})
                        return
                    words = len(str(body.get("prompt") or "").split())
                    self._send_json(200, {"count": words, "tokens": list(range(words))})
                    return
                self._send_json(404, {"error": "use /v1/messages/count_tokens"})
                return

            if self.path == "/v1/token/encode":
                self._send_json(404, {"error": "use /v1/messages/count_tokens"})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            state.chat_requests.append(body)
            if "max_tokens" in body:
                state.received_max_tokens.append(body["max_tokens"])

            messages = body.get("messages") or []
            last_msg = messages[-1] if messages else {}
            last_content = str(last_msg.get("content") or "")
            is_stream = bool(body.get("stream"))

            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                # Emit enough words (~120 tokens) quickly so decode rate >> 15 tok/s
                story_chunks = [
                    "The old lighthouse keeper climbed the iron stairs every dusk to trim the brass lamp. "
                ] * 10
                for idx, chunk in enumerate(story_chunks):
                    evt = {
                        "choices": [{"delta": {"content": chunk}}],
                        "timings": {"peak_memory": 24.5} if idx == len(story_chunks) - 1 else None,
                    }
                    if idx == len(story_chunks) - 1:
                        evt["usage"] = {"prompt_tokens": 20, "completion_tokens": 160}
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if state.speed_delay_s:
                        import time

                        time.sleep(state.speed_delay_s)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            # Gate 2: chat
            if "primary colors" in last_content:
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "Red, yellow, blue"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 14, "completion_tokens": 5},
                    },
                )
                return

            # Gate 3: reasoning
            if "14:35" in last_content and "17:10" in last_content:
                content = "<think>155 - 25 = 130</think>130" if state.think_leak else "130"
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "From 14:35 to 17:10 is 155 minutes. Minus 25 is 130.",
                                    "content": content,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 25},
                    },
                )
                return

            # Gate 4: tools (turn 1 and turn 2)
            if body.get("tools"):
                if last_msg.get("role") == "tool":
                    tool_payload = json.loads(last_content)
                    code = tool_payload["code"]
                    self._send_json(
                        200,
                        {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "Reporting Paris weather and repeating tool code.",
                                        "content": f"Paris is 17C and overcast. Code: {code}",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                        },
                    )
                    return
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_paris_1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": json.dumps({"city": "Paris"}),
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 55, "completion_tokens": 12},
                    },
                )
                return

            # Gate 5: context
            if "access code for the vault" in last_content:
                # Realistic BPE density for archive filler (~23.6 tokens per ~78-char line -> ~len/3.3)
                prompt_tokens = 100 if state.low_prompt_tokens else max(1, len(last_content) // 3)
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "58213"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 3},
                        "timings": {"peak_memory": 26.8},
                    },
                )
                return

            self._send_json(400, {"error": "unhandled prompt"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1", thread


class CheckRecipesTests(unittest.TestCase):
    def _copy_repo_to_temp(self) -> Path:
        td = Path(tempfile.mkdtemp(prefix="benchnode_test_"))
        self.addCleanup(lambda: shutil.rmtree(td, ignore_errors=True))
        shutil.copytree(ROOT_DIR / "hardware", td / "hardware")
        shutil.copytree(ROOT_DIR / "recipes", td / "recipes")
        shutil.copy2(ROOT_DIR / "README.md", td / "README.md")
        return td

    def test_current_repo_passes(self) -> None:
        count, errors = check_recipes.check_repo(ROOT_DIR)
        self.assertGreaterEqual(count, 1)
        self.assertEqual(errors, [])

    def test_fails_on_64k_on_32gb(self) -> None:
        td = self._copy_repo_to_temp()
        rpath = td / "recipes" / "apple-m5-32gb" / "qwen4-35b-a3b-oq3e-mtp.json"
        data = json.loads(rpath.read_text(encoding="utf-8"))
        data["model_settings"]["max_context_window"] = 65536
        rpath.write_text(json.dumps(data, indent=2), encoding="utf-8")

        _, errors = check_recipes.check_repo(td)
        self.assertTrue(any("below the 131072 floor" in e for e in errors), errors)

    def test_fails_on_thinking_budget_enabled(self) -> None:
        td = self._copy_repo_to_temp()
        rpath = td / "recipes" / "apple-m5-32gb" / "qwen4-35b-a3b-oq3e-mtp.json"
        data = json.loads(rpath.read_text(encoding="utf-8"))
        data["model_settings"]["thinking_budget_enabled"] = True
        data["model_settings"]["thinking_budget_tokens"] = 8192
        rpath.write_text(json.dumps(data, indent=2), encoding="utf-8")

        _, errors = check_recipes.check_repo(td)
        self.assertTrue(any("thinking_budget_enabled" in e for e in errors), errors)
        self.assertTrue(any("thinking_budget_tokens" in e for e in errors), errors)

    def test_fails_on_missing_no_hf_cache(self) -> None:
        td = self._copy_repo_to_temp()
        rpath = td / "recipes" / "apple-m5-32gb" / "qwen4-35b-a3b-oq3e-mtp.json"
        data = json.loads(rpath.read_text(encoding="utf-8"))
        data["command"] = [c for c in data["command"] if c != "--no-hf-cache"]
        rpath.write_text(json.dumps(data, indent=2), encoding="utf-8")

        _, errors = check_recipes.check_repo(td)
        self.assertTrue(any("--no-hf-cache" in e for e in errors), errors)

    def test_fails_on_markdown_em_dash(self) -> None:
        td = self._copy_repo_to_temp()
        readme = td / "README.md"
        readme.write_text(readme.read_text(encoding="utf-8") + "\nBad \u2014 dash.\n", encoding="utf-8")

        _, errors = check_recipes.check_repo(td)
        self.assertTrue(any("em dash" in e for e in errors), errors)


class ExportRegistryTests(unittest.TestCase):
    def test_export_structure_wrapping_and_pin(self) -> None:
        recipe_path = ROOT_DIR / "recipes" / "apple-m5-32gb" / "qwen4-35b-a3b-oq3e-mtp.json"
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        devices = export_registry.load_devices(ROOT_DIR / "hardware" / "devices.json")

        launch = export_registry.build_launch(recipe, devices)
        self.assertEqual(launch["id"], "omlx-qwen4-35b-a3b-oq3e-mtp-128k")
        self.assertEqual(launch["kind"], "host")
        self.assertEqual(launch["engine"], "omlx")
        self.assertEqual(launch["ctx"], 131072)
        self.assertEqual(launch["seqs"], 1)
        self.assertFalse(launch["vision"])
        self.assertEqual(launch["backend"], "metal")
        self.assertEqual(launch["port"], 8000)

        self.assertEqual(len(launch["weights"]), 1)
        w = launch["weights"][0]
        self.assertEqual(w["repo"], "mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
        self.assertRegex(w["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(w["at"], "models/mlx-community_Qwen4-35B-A3B-oQ3e-mtp")

        self.assertEqual(launch["config"]["at"], "omlx-home/model_settings.json")
        wrapped = json.loads(launch["config"]["text"])
        self.assertEqual(wrapped["version"], 3)
        self.assertEqual(
            wrapped["models"]["mlx-community_Qwen4-35B-A3B-oQ3e-mtp"],
            recipe["model_settings"],
        )
        self.assertNotIn("needs", launch)
        self.assertIn("setup", launch)
        self.assertEqual(recipe["model_settings"]["max_tokens"], recipe["model_settings"]["max_context_window"])

        # Deterministic 12-hex pin matching lab/lab.py exact hash input
        pin1 = export_registry.pin(launch)
        pin2 = export_registry.pin(launch)
        self.assertRegex(pin1, r"^[0-9a-f]{12}$")
        self.assertEqual(pin1, pin2)

        keys = (
            "command",
            "install",
            "pip",
            "env",
            "port",
            "weights",
            "ctx",
            "seqs",
            "vision",
            "wired_limit_reserve_mb",
        )
        expected_full = hashlib.sha256(
            json.dumps(
                {**{k: launch.get(k) for k in keys}, "config": launch["config"]["text"]},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(pin1, expected_full[:12])

        # Changing non-pin metadata does not change pin; changing command or cards does
        launch_about_changed = copy.deepcopy(launch)
        launch_about_changed["about"] = "Different description"
        self.assertEqual(export_registry.pin(launch_about_changed), pin1)

        launch_cmd_changed = copy.deepcopy(launch)
        launch_cmd_changed["command"] = launch["command"] + ["--extra"]
        self.assertNotEqual(export_registry.pin(launch_cmd_changed), pin1)

        launch_cards_changed = copy.deepcopy(launch)
        launch_cards_changed["cards"] = 2
        self.assertNotEqual(export_registry.pin(launch_cards_changed), pin1)


class BenchOpenAILabGatesTests(unittest.TestCase):
    def test_lab_gates_full_pass_end_to_end(self) -> None:
        state = MockLabState()
        server, base_url, _ = start_mock_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        with tempfile.TemporaryDirectory(prefix="benchnode_results_") as out_dir:
            rc = bench_openai.main(
                [
                    "--lab-gates",
                    "--device",
                    "apple-m5-32gb",
                    "--engine",
                    "oMLX v0.8.6rc1",
                    "--base-url",
                    base_url,
                    "--model",
                    "qwen4",
                    "--ctx",
                    "1024",
                    "--seqs",
                    "1",
                    "--out-dir",
                    out_dir,
                ]
            )
            self.assertEqual(rc, 0)
            # Uncapped: max_tokens must never be sent in any lab gate request
            self.assertEqual(state.received_max_tokens, [])

            json_files = list(Path(out_dir).glob("*.json"))
            md_files = list(Path(out_dir).glob("*.md"))
            self.assertEqual(len(json_files), 1)
            self.assertEqual(len(md_files), 1)

            rec = json.loads(json_files[0].read_text(encoding="utf-8"))
            self.assertEqual(rec["mode"], "lab-gates")
            self.assertTrue(rec["lab_gates"]["passed"])
            self.assertEqual(rec["lab_gates"]["proof"]["gates"], "load chat reasoning tools context speed")
            self.assertEqual(rec["lab_gates"]["evidence"]["speed"]["counted"], "tokenizer")
            self.assertGreaterEqual(rec["lab_gates"]["proof"]["tps"], 15.0)
            self.assertEqual(rec["memory"]["timings_peak_memory_gb"], 26.8)

            md_text = md_files[0].read_text(encoding="utf-8")
            self.assertNotIn("\u2014", md_text)
            self.assertIn("**PASS**", md_text)

    def test_lab_gates_fail_on_think_leak(self) -> None:
        state = MockLabState(think_leak=True)
        server, base_url, _ = start_mock_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        res = bench_openai.run_lab_gates(
            root_url=bench_openai.normalize_root_url(base_url),
            ctx=1024,
            seqs=1,
            api_key=None,
            model_hints=["qwen4"],
        )
        self.assertFalse(res["passed"])
        self.assertFalse(res["ok"]["reasoning"])
        self.assertTrue(res["evidence"]["reasoning"]["has_think_tag_in_content"])
        self.assertTrue(res["ok"]["chat"])
        self.assertTrue(res["ok"]["tools"])

    def test_lab_gates_fail_on_missing_tokenizer_endpoint(self) -> None:
        state = MockLabState(disable_tokenizer=True)
        server, base_url, _ = start_mock_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        res = bench_openai.run_lab_gates(
            root_url=bench_openai.normalize_root_url(base_url),
            ctx=1024,
            seqs=1,
            api_key=None,
            model_hints=["qwen4"],
        )
        self.assertFalse(res["passed"])
        self.assertFalse(res["ok"]["speed"])
        self.assertEqual(res["evidence"]["speed"]["counted"], "estimate")

    def test_lab_gates_fail_on_low_prompt_tokens(self) -> None:
        state = MockLabState(low_prompt_tokens=True)
        server, base_url, _ = start_mock_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        res = bench_openai.run_lab_gates(
            root_url=bench_openai.normalize_root_url(base_url),
            ctx=1024,
            seqs=1,
            api_key=None,
            model_hints=["qwen4"],
        )
        self.assertFalse(res["passed"])
        self.assertFalse(res["ok"]["context"])
        self.assertLess(res["evidence"]["context"]["prompt_tokens"], 1024 * 0.6)

    def test_quick_mode_uncapped_zero_max_tokens(self) -> None:
        state = MockLabState()
        server, base_url, _ = start_mock_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        with tempfile.TemporaryDirectory(prefix="benchnode_quick_") as out_dir:
            rc = bench_openai.main(
                [
                    "--device",
                    "apple-m5-32gb",
                    "--engine",
                    "oMLX v0.8.6rc1",
                    "--base-url",
                    base_url,
                    "--model",
                    "qwen4",
                    "--max-tokens",
                    "0",
                    "--out-dir",
                    out_dir,
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(state.received_max_tokens, [])
            self.assertEqual(len(list(Path(out_dir).glob("*.json"))), 1)
            self.assertEqual(len(list(Path(out_dir).glob("*.md"))), 1)

    def test_tokenize_passes_model_for_omlx_and_captures_server_footprint(self) -> None:
        state = MockLabState(require_model_on_tokenize=True)
        server, base_url, _ = start_mock_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        root = bench_openai.normalize_root_url(base_url)
        n, source = bench_openai.count_tokens(root, "hello world from omlx", None, model="qwen4")
        self.assertEqual(source, "tokenizer")
        self.assertEqual(n, 4)
        self.assertTrue(
            any(r["path"] == "/tokenize" and r["body"].get("model") == "qwen4" for r in state.tokenize_requests)
        )

        res = bench_openai.run_lab_gates(root_url=root, ctx=1024, seqs=1, api_key=None, model_hints=["qwen4"])
        self.assertTrue(res["passed"])
        self.assertEqual(res["memory"]["after"]["server_footprint_gib"], 19.5)
        self.assertGreaterEqual(res["memory"]["peak"]["samples"], 1)
        self.assertEqual(res["memory"]["peak"]["peak_server_footprint_gib"], 19.5)


class MockStreamState:
    def __init__(
        self,
        *,
        enable_stats: bool = True,
        stats_gib: float = 18.2,
        fail_status: int | None = None,
        fail_body: str = "",
        emit_usage: bool = True,
    ):
        self.enable_stats = enable_stats
        self.stats_gib = stats_gib
        self.fail_status = fail_status
        self.fail_body = fail_body
        self.emit_usage = emit_usage
        self.auth_headers: list[str | None] = []
        self.stats_auth_headers: list[str | None] = []
        self.chat_payloads: list[dict] = []


def start_mock_stream_server(state: MockStreamState) -> tuple[http.server.ThreadingHTTPServer, str, threading.Thread]:
    rust_code = (
        "Here is a minimal spinlock:\n\n"
        "```rust\n"
        "use std::sync::atomic::{AtomicBool, Ordering};\n"
        "\n"
        "// Acquire spinlock\n"
        "pub struct SpinLock<'a> {\n"
        "    locked: &'a AtomicBool,\n"
        "}\n"
        "\n"
        "impl<'a> SpinLock<'a> {\n"
        "    pub fn lock(&self) {\n"
        "        while self.locked.swap(true, Ordering::Acquire) {\n"
        "            core::hint::spin_loop();\n"
        "        }\n"
        "        let tag = 'x';\n"
        "        println!(\"locked {} {}\", 1, tag);\n"
        "    }\n"
        "}\n"
        "```\n"
        "Done.\n"
    )

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/admin/api/stats":
                state.stats_auth_headers.append(self.headers.get("Authorization"))
                if not state.enable_stats:
                    self._send_json(404, {"error": "not found"})
                    return
                mem_bytes = int(round(state.stats_gib * (1024**3)))
                self._send_json(
                    200,
                    {
                        "active_models": {
                            "model_memory_used": mem_bytes,
                            "memory_pressure": {"current_bytes": mem_bytes},
                        }
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if self.path == "/tokenize":
                text = str(body.get("prompt") or "")
                self._send_json(200, {"count": max(1, len(text.split()))})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            state.auth_headers.append(self.headers.get("Authorization"))
            state.chat_payloads.append(body)

            if state.fail_status is not None:
                raw = state.fail_body.encode("utf-8")
                self.send_response(state.fail_status)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            events: list[dict] = [
                {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
                {"choices": [{"delta": {"reasoning_content": "\nPlan: use AtomicBool"}}]},
                {"choices": [{"delta": {"reasoning_content": " with Acquire ordering."}}]},
            ]
            # Split content into small uneven chunks to stress incremental fence/token boundaries
            step = 7
            for i in range(0, len(rust_code), step):
                events.append({"choices": [{"delta": {"content": rust_code[i : i + step]}}]})
            events.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            if state.emit_usage:
                events.append(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 18,
                            "completion_tokens": 671,
                            "total_time": 12.1,
                            "generation_duration": 12.05,
                            "generation_tokens_per_second": 55.7,
                        },
                    }
                )
            for evt in events:
                self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1", thread


class StreamCLITests(unittest.TestCase):
    def test_aura_noir_streaming_reasoning_rust_code_stats_and_zero_key_leak(self) -> None:
        secret = "sk-super-secret-omlx-test-key-999"
        state = MockStreamState(enable_stats=True, stats_gib=18.2)
        server, base_url, _ = start_mock_stream_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        out = io.StringIO()
        err = io.StringIO()
        rc = bench_stream.main(
            [
                "--model",
                "qwen4",
                "--base-url",
                base_url,
                "--api-key-env",
                "OMLX_API_KEY",
                "--force-color",
                "Write a small spinlock in Rust",
            ],
            out_stream=out,
            err_stream=err,
            env={"OMLX_API_KEY": secret},
        )
        self.assertEqual(rc, 0, err.getvalue())
        text = out.getvalue()
        plain = bench_stream.ANSI_RE.sub("", text)

        # Auth header sent to both completions and stats, never leaked to output
        self.assertEqual(state.auth_headers, [f"Bearer {secret}"])
        self.assertIn(f"Bearer {secret}", state.stats_auth_headers)
        self.assertNotIn(secret, text)
        self.assertNotIn(secret, err.getvalue())

        # Aura Noir 24-bit Truecolor palette checks
        self.assertIn(bench_stream.C_PURPLE, text)   # #a277ff thinking header + keywords
        self.assertIn(bench_stream.C_MUTED, text)    # #736f80 thinking label + metadata
        self.assertIn(bench_stream.C_THINK, text)    # #565461 dimmed reasoning + comments
        self.assertIn(bench_stream.C_INK, text)      # #e7e5ef normal ink
        self.assertIn(bench_stream.C_GOLD, text)     # #ffca85 types + numbers
        self.assertIn(bench_stream.C_MINT, text)     # #61ffca strings
        self.assertIn(bench_stream.C_PINK, text)     # #ff6ac1 functions + macros
        self.assertIn(bench_stream.C_GREEN, text)    # #54ffbe summary checkmark

        # Specific token highlighting checks
        self.assertIn(f"{bench_stream.C_PURPLE}pub", text)
        self.assertIn(f"{bench_stream.C_GOLD}AtomicBool", text)
        self.assertIn(f"{bench_stream.C_PINK}println!", text)
        self.assertIn(f"{bench_stream.C_PINK}lock", text)
        self.assertIn(f"{bench_stream.C_COMMENT}// Acquire spinlock", text)
        self.assertIn(f"{bench_stream.C_MINT}\"locked {{}} {{}}\"", text)

        # Zero dropped characters after stripping ANSI
        self.assertIn("Plan: use AtomicBool with Acquire ordering.", plain)
        self.assertIn("pub struct SpinLock<'a> {", plain)
        self.assertIn("let tag = 'x';", plain)
        self.assertIn("println!(\"locked {} {}\", 1, tag);", plain)
        self.assertIn("Done.", plain)

        # Real server usage + oMLX Metal+CPU GiB in final summary, zero em dashes
        self.assertIn("✓ 671 tokens in 12.1s · 55.7 tok/s · 18.2 GiB Metal+CPU", plain)
        self.assertNotIn("\u2014", plain)

    def test_no_color_and_env_no_color_emit_zero_ansi(self) -> None:
        state = MockStreamState(enable_stats=True, stats_gib=18.2)
        server, base_url, _ = start_mock_stream_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        for argv, env in (
            (["--base-url", base_url, "--no-color", "--force-color", "hello"], {}),
            (["--base-url", base_url, "hello"], {"NO_COLOR": "1"}),
        ):
            out = io.StringIO()
            err = io.StringIO()
            rc = bench_stream.main(argv, out_stream=out, err_stream=err, env=env)
            self.assertEqual(rc, 0, err.getvalue())
            self.assertNotIn("\x1b", out.getvalue())
            self.assertNotIn("\x1b", err.getvalue())
            self.assertIn("✓ 671 tokens in 12.1s · 55.7 tok/s · 18.2 GiB Metal+CPU", out.getvalue())

    def test_localhost_omlx_settings_fallback_and_remote_isolation(self) -> None:
        secret = "omlx-local-fallback-key-777"
        with tempfile.TemporaryDirectory(prefix="benchnode_omlx_") as td:
            settings_file = Path(td) / "settings.json"
            settings_file.write_text(json.dumps({"auth": {"api_key": secret}}), encoding="utf-8")

            # Localhost falls back when env var is unset
            self.assertEqual(
                bench_stream.resolve_api_key("http://127.0.0.1:8000/v1", "OMLX_API_KEY", env={}, settings_path=settings_file),
                secret,
            )
            self.assertEqual(
                bench_stream.resolve_api_key("http://localhost:8000/v1", "OMLX_API_KEY", env={}, settings_path=settings_file),
                secret,
            )
            # Non-localhost NEVER reads local ~/.omlx/settings.json
            self.assertIsNone(
                bench_stream.resolve_api_key("https://api.example.com/v1", "OMLX_API_KEY", env={}, settings_path=settings_file)
            )
            # Env var takes precedence over settings.json
            self.assertEqual(
                bench_stream.resolve_api_key(
                    "http://127.0.0.1:8000/v1",
                    "OMLX_API_KEY",
                    env={"OMLX_API_KEY": "env-wins"},
                    settings_path=settings_file,
                ),
                "env-wins",
            )

            # End-to-end check: error response echoing key is scrubbed before stderr
            state = MockStreamState(fail_status=500, fail_body=f"upstream rejected {secret}")
            server, base_url, _ = start_mock_stream_server(state)
            self.addCleanup(server.shutdown)
            self.addCleanup(server.server_close)
            out = io.StringIO()
            err = io.StringIO()
            rc = bench_stream.main(
                ["--base-url", base_url, "--no-color", "hi"],
                out_stream=out,
                err_stream=err,
                env={},
                settings_path=settings_file,
            )
            self.assertEqual(rc, 1)
            self.assertNotIn(secret, out.getvalue())
            self.assertNotIn(secret, err.getvalue())
            self.assertIn("[REDACTED]", err.getvalue())

    def test_non_omlx_server_omits_mem_and_accepts_stdin_and_recipe(self) -> None:
        state = MockStreamState(enable_stats=False, emit_usage=False)
        server, base_url, _ = start_mock_stream_server(state)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        recipe_path = ROOT_DIR / "recipes" / "apple-m5-32gb" / "qwen4-35b-a3b-oq3e-mtp.json"
        out = io.StringIO()
        err = io.StringIO()
        rc = bench_stream.main(
            ["--recipe", str(recipe_path), "--base-url", base_url, "--no-color"],
            in_stream=io.StringIO("Prompt from stdin"),
            out_stream=out,
            err_stream=err,
            env={},
        )
        self.assertEqual(rc, 0, err.getvalue())
        text = out.getvalue()
        self.assertIn("benchnode · qwen4 · apple-m5-32gb · ctx 128k", text)
        self.assertNotIn("Metal+CPU", text)
        self.assertIn("✓ ", text)
        self.assertEqual(state.chat_payloads[0]["messages"][-1]["content"], "Prompt from stdin")

    def test_status_line_and_python_json_highlighting(self) -> None:
        status = bench_stream.format_status_line(
            phase="generating",
            elapsed_s=3.4,
            tokens=180,
            tps=52.9,
            mem_gib=18.2,
            pulse=True,
            use_color=True,
            max_width=80,
        )
        self.assertIn(bench_stream.C_GREEN, status)
        self.assertNotIn("\u2014", status)
        self.assertLessEqual(bench_stream.visible_len(status), 80)

        hl = bench_stream.IncrementalHighlighter(use_color=True)
        py_sample = "```python\n# note\ndef add(x: int) -> int:\n    return x + 42\n```\n"
        rendered = "".join(hl.feed(ch) for ch in py_sample) + hl.flush()
        self.assertEqual(bench_stream.ANSI_RE.sub("", rendered), py_sample)
        self.assertIn(f"{bench_stream.C_COMMENT}# note", rendered)
        self.assertIn(f"{bench_stream.C_PURPLE}def", rendered)
        self.assertIn(f"{bench_stream.C_PINK}add", rendered)
        self.assertIn(f"{bench_stream.C_GOLD}int", rendered)
        self.assertIn(f"{bench_stream.C_GOLD}42", rendered)


if __name__ == "__main__":
    unittest.main()
