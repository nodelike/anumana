#!/usr/bin/env python3
"""Unit and integration tests for benchnode scripts (stdlib unittest only)."""

import copy
import hashlib
import http.server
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


if __name__ == "__main__":
    unittest.main()
