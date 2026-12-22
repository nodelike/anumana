#!/usr/bin/env python3
"""Mock HTTP server & unit tests for bench/fleet_gate.py and bench/fleet_gate_prompts.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import fleet_gate as gate  # noqa: E402
import fleet_gate_prompts as prompts  # noqa: E402


def _build_expected_tool_call_for_messages(messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """Match incoming Gate-1 messages back to the exact expected tool call for mock testing."""
    user_texts = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
    joined = "\n".join(user_texts)
    for task in prompts.GATE1_TOOL_TASKS:
        task_user = "\n".join(
            str(m.get("content") or "") for m in task["messages"] if m.get("role") == "user"
        )
        if joined == task_user and len(messages) == len(task["messages"]):
            tool = task["expected_tool"]
            exp = dict(task["expect_args"])
            args: dict[str, Any] = {}
            if tool == "run_command":
                substr = exp.pop("CommandLine_contains", "echo ok")
                lo, hi = exp.pop("WaitMsBeforeAsync_range", (500, 10000))
                args["CommandLine"] = f"{substr} --ok"
                args["WaitMsBeforeAsync"] = min(hi, max(lo, 3000))
                args.update(exp)
            else:
                args.update(exp)
            return tool, args
    return None


def _build_expected_patch_for_messages(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    user_text = str(messages[-1].get("content") or "")
    for task in prompts.GATE2_PATCH_TASKS:
        if f"File: {task['filename']}" in user_text:
            return dict(task["reference_patch"])
    return None


def _build_expected_needle_for_messages(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    user_text = str(messages[-1].get("content") or "")
    for spec in prompts.GATE3_NEEDLE_SPECS:
        if f"modifying '{spec['file_path']}'" in user_text:
            return {
                "identifier": spec["identifier"],
                "file_path": spec["file_path"],
                "exact_new_line": spec["new_line"],
            }
    return None


class MockOpenAIServer:
    """Thread-safe local mock OpenAI + oMLX status server for deterministic Gate 1-4 tests."""

    def __init__(
        self,
        *,
        behavior: str = "perfect",
        peak_rss_gb: float = 19.8,
        stream_tokens: int = 32,
        stream_delay_s: float = 0.002,
        kv_cliff_modes: set[str] | None = None,
    ) -> None:
        self.behavior = behavior
        self.peak_rss_gb = peak_rss_gb
        self.stream_tokens = stream_tokens
        self.stream_delay_s = stream_delay_s
        self.kv_cliff_modes = set(kv_cliff_modes or set())
        self.recorded_headers: list[dict[str, str]] = []
        self.recorded_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "MockOpenAIServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with outer._lock:
                    outer.recorded_headers.append(hdrs)
                if self.path in ("/admin/api/status", "/health"):
                    body = json.dumps({"status": "ok", "peak_rss_gb": outer.peak_rss_gb}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
                req = json.loads(raw_body)
                with outer._lock:
                    outer.recorded_headers.append(hdrs)
                    outer.recorded_requests.append(req)

                messages = req.get("messages") or []
                kv_mode = hdrs.get("x-omlx-kv-quant", "affine8")

                if req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    n_toks = outer.stream_tokens
                    for idx in range(n_toks):
                        if outer.stream_delay_s > 0:
                            time.sleep(outer.stream_delay_s)
                        chunk = {
                            "id": "chatcmpl-stream",
                            "choices": [{"index": 0, "delta": {"content": f"t{idx} "}}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    final_chunk = {
                        "id": "chatcmpl-stream",
                        "choices": [],
                        "usage": {"prompt_tokens": 1024, "completion_tokens": n_toks},
                    }
                    self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                # Non-streaming: route by Gate 1 / Gate 2 / Gate 3
                if req.get("tools"):
                    matched = _build_expected_tool_call_for_messages(messages)
                    if outer.behavior == "degraded_tool":
                        resp = {
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [{
                                        "id": "bad_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"file_path": "relative/bad.py"}',
                                        },
                                    }],
                                }
                            }]
                        }
                    elif outer.behavior == "xml_tool" and matched is not None:
                        tname, targs = matched
                        params_xml = "".join(
                            f"<parameter={k}>{json.dumps(v) if not isinstance(v, str) else v}</parameter>"
                            for k, v in targs.items()
                        )
                        resp = {
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": f"<tool_call><function={tname}>{params_xml}</function></tool_call>",
                                }
                            }]
                        }
                    elif matched is not None:
                        tname, targs = matched
                        resp = {
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [{
                                        "id": "call_ok",
                                        "type": "function",
                                        "function": {
                                            "name": tname,
                                            "arguments": json.dumps(targs),
                                        },
                                    }],
                                }
                            }]
                        }
                    else:
                        resp = {"choices": [{"message": {"role": "assistant", "content": "{}"}}]}
                else:
                    patch = _build_expected_patch_for_messages(messages)
                    needle = _build_expected_needle_for_messages(messages)
                    if patch is not None:
                        if outer.behavior == "bad_patch_whitespace":
                            bad_patch = dict(patch)
                            bad_patch["Target"] = "  " + bad_patch["Target"]
                            content = json.dumps(bad_patch)
                        else:
                            content = json.dumps(patch)
                    elif needle is not None:
                        prompt_chars = len(str(messages[-1].get("content") or ""))
                        # Simulate long-context KV cliff (> 12K tokens ~= > 48K chars) for flagged KV modes.
                        is_long = prompt_chars > 48000
                        if is_long and (outer.behavior == "kv_cliff" or kv_mode in outer.kv_cliff_modes):
                            corrupted = dict(needle)
                            corrupted["exact_new_line"] = "    # hallucinated due to KV cliff"
                            content = json.dumps(corrupted)
                        else:
                            content = json.dumps(needle)
                    else:
                        content = '{"status": "ok"}'

                    resp = {"choices": [{"message": {"role": "assistant", "content": content}}]}

                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


class TestFleetGatePromptsAndGrading(unittest.TestCase):
    def test_all_gate2_tasks_fail_unpatched_and_pass_with_reference_patch(self) -> None:
        self.assertGreaterEqual(len(prompts.GATE2_PATCH_TASKS), 8)
        for task in prompts.GATE2_PATCH_TASKS:
            # Verify original code fails its own assertion test before patching.
            ns: dict[str, Any] = {}
            exec(compile(task["original_code"], task["filename"], "exec"), ns)
            with self.assertRaises((AssertionError, IndexError, KeyError), msg=f"Task {task['id']} did not fail unpatched"):
                exec(compile(task["test_code"], f"{task['id']}_orig_test.py", "exec"), ns)

            # Verify reference patch applies verbatim and passes AST + assertions.
            ok, reason = gate.grade_patch_response(task, task["reference_patch"])
            self.assertTrue(ok, f"Reference patch failed for {task['id']}: {reason}")

            # Verify wrong whitespace Target is strictly rejected.
            bad = dict(task["reference_patch"])
            bad["Target"] = " " + bad["Target"]
            ok_bad, reason_bad = gate.grade_patch_response(task, bad)
            self.assertFalse(ok_bad)
            self.assertEqual(reason_bad, "target_not_verbatim_match")

    def test_build_eval_headers_always_forces_cache_store_off(self) -> None:
        h = gate.build_eval_headers(
            api_key="secret",
            extra_headers={"X-oMLX-Cache-Store": "on", "x-omlx-cache-store": "true", "X-Custom": "1"},
        )
        self.assertEqual(h["X-oMLX-Cache-Store"], "off")
        self.assertEqual(h["Authorization"], "Bearer secret")
        self.assertEqual(h["X-Custom"], "1")


class TestFleetGateEndToEndMock(unittest.TestCase):
    def test_all_4_gates_pass_and_always_send_cache_store_off(self) -> None:
        with MockOpenAIServer(behavior="perfect", peak_rss_gb=19.8, stream_tokens=32, stream_delay_s=0.002) as srv:
            client = gate.OpenAIClient(srv.base_url, model="mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
            report = gate.run_all_gates(
                client,
                context_lengths=(8192, 32768),
                concurrency_levels=(2, 4),
                prefix_tokens=2048,
                gate4_max_tokens=32,
                memory_guard_gb=23.0,
                kv_mode="affine8",
            )

            self.assertTrue(srv.recorded_headers, "Expected mock server to record HTTP requests")
            for hdrs in srv.recorded_headers:
                self.assertEqual(
                    hdrs.get("x-omlx-cache-store"),
                    "off",
                    "Every single request (including status/warmup) must enforce X-oMLX-Cache-Store: off",
                )

            self.assertTrue(report["gates"]["gate1"]["passed_floor"])
            self.assertEqual(report["gates"]["gate1"]["schema_rate"], 1.0)
            self.assertEqual(report["gates"]["gate1"]["recovery_rate"], 1.0)
            self.assertTrue(report["gates"]["gate2"]["passed_floor"])
            self.assertEqual(report["gates"]["gate2"]["exact_apply_rate"], 1.0)
            self.assertTrue(report["gates"]["gate3"]["passed_floor"])
            self.assertEqual(report["gates"]["gate3"]["drop_vs_8k_pp"], 0.0)
            self.assertTrue(report["gates"]["gate4"]["passed_floor"])
            self.assertEqual(report["gates"]["gate4"]["peak_rss_gb"], 19.8)
            self.assertGreaterEqual(report["gates"]["gate4"]["per_agent_tps"], 8.0)
            self.assertTrue(report["summary"]["all_floors_passed"])
            self.assertEqual(report["promotion"]["decision"], "PROMOTE")

    def test_gate1_xml_fallback_and_degraded_tool_rejection(self) -> None:
        with MockOpenAIServer(behavior="xml_tool") as srv:
            client = gate.OpenAIClient(srv.base_url, model="xml-model")
            g1 = gate.run_gate1(client)
            self.assertTrue(g1["passed_floor"])
            self.assertEqual(g1["schema_rate"], 1.0)
            self.assertEqual(g1["recovery_rate"], 1.0)

        with MockOpenAIServer(behavior="degraded_tool", peak_rss_gb=15.0, stream_delay_s=0.001) as srv:
            client = gate.OpenAIClient(srv.base_url, model="degraded-tool-model")
            report = gate.run_all_gates(
                client,
                context_lengths=(8192, 32768),
                concurrency_levels=(2,),
                prefix_tokens=512,
                gate4_max_tokens=16,
                memory_guard_gb=23.0,
            )
            self.assertFalse(report["gates"]["gate1"]["passed_floor"])
            self.assertEqual(report["promotion"]["decision"], "REJECT")
            self.assertTrue(any("gate1_schema" in r for r in report["promotion"]["reasons"]))

    def test_gate3_compare_kv_modes_turboquant_vs_affine8_detects_kv_cliff(self) -> None:
        with MockOpenAIServer(
            behavior="perfect",
            kv_cliff_modes={"turboquant-3", "q4_0"},
        ) as srv:
            client = gate.OpenAIClient(srv.base_url, model="mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
            ab = gate.compare_kv_modes(
                ["affine8", "turboquant-4", "turboquant-3", "q4_0"],
                default_client=client,
                context_lengths=(8192, 32768),
            )

            by_mode = {row["kv_mode"]: row for row in ab["comparisons"]}
            self.assertEqual(by_mode["affine8"]["verdict"], "PASS")
            self.assertFalse(by_mode["affine8"]["kv_cliff_detected"])
            self.assertEqual(by_mode["turboquant-4"]["verdict"], "PASS")
            self.assertEqual(by_mode["turboquant-4"]["delta_vs_baseline_pp"], 0.0)
            self.assertEqual(by_mode["turboquant-3"]["verdict"], "FAIL")
            self.assertTrue(by_mode["turboquant-3"]["kv_cliff_detected"])
            self.assertEqual(by_mode["turboquant-3"]["drop_vs_8k_pp"], 100.0)
            self.assertEqual(by_mode["q4_0"]["verdict"], "FAIL")
            self.assertTrue(by_mode["q4_0"]["kv_cliff_detected"])

            for hdrs in srv.recorded_headers:
                self.assertEqual(hdrs.get("x-omlx-cache-store"), "off")

    def test_gate4_memory_guard_and_slow_speed_rejection(self) -> None:
        # Exceeds memory guard -> REJECT.
        with MockOpenAIServer(behavior="perfect", peak_rss_gb=26.5, stream_tokens=24, stream_delay_s=0.001) as srv:
            client = gate.OpenAIClient(srv.base_url, model="heavy-ram-model")
            g4 = gate.run_gate4(
                client,
                concurrency_levels=(2,),
                prefix_tokens=512,
                max_tokens=24,
                memory_guard_gb=23.0,
            )
            self.assertFalse(g4["memory_ok"])
            self.assertFalse(g4["passed_floor"])
            self.assertEqual(g4["score"], 0.0)

        # Too slow (< 8 tok/s/agent): 1 token taking 0.2s -> ~5 tok/s/agent -> REJECT.
        with MockOpenAIServer(behavior="perfect", peak_rss_gb=12.0, stream_tokens=1, stream_delay_s=0.18) as srv:
            client = gate.OpenAIClient(srv.base_url, model="slow-model")
            g4_slow = gate.run_gate4(
                client,
                concurrency_levels=(2,),
                prefix_tokens=512,
                max_tokens=1,
                memory_guard_gb=23.0,
            )
            self.assertFalse(g4_slow["speed_ok"])
            self.assertFalse(g4_slow["passed_floor"])


class TestPromotionRuleAndManifest(unittest.TestCase):
    def _base_summary(self, **overrides: Any) -> dict[str, Any]:
        base = {
            "model_id": "cand-v1",
            "weighted_quality": 0.90,
            "tool_schema": 0.96,
            "tool_recovery": 0.90,
            "patch_exact": 0.90,
            "kv_delta_pp": 0.0,
            "kv_drop_pp": 0.0,
            "agg_tps": 100.0,
            "per_agent_tps": 12.5,
            "p95_ttft_ms": 200.0,
            "peak_rss_gb": 20.0,
            "all_floors_passed": True,
            "floor_failures": [],
        }
        base.update(overrides)
        return base

    def test_exact_promotion_paths_and_rejections(self) -> None:
        incumbent = self._base_summary(model_id="incumbent")

        # 1. Quality win: +3.0 pp at equal tok/s -> PROMOTE.
        q_win = self._base_summary(weighted_quality=0.93, agg_tps=100.0)
        res_q = gate.evaluate_promotion(q_win, incumbent)
        self.assertEqual(res_q["decision"], "PROMOTE")
        self.assertIn("quality_win", res_q["winning_paths"])

        # Quality +3.5 pp but SLOWER tok/s -> REJECT.
        q_slower = self._base_summary(weighted_quality=0.935, agg_tps=95.0)
        self.assertEqual(gate.evaluate_promotion(q_slower, incumbent)["decision"], "REJECT")

        # 2. Speed win: +20% agg tok/s at -1.0 pp quality -> PROMOTE.
        s_win = self._base_summary(weighted_quality=0.89, agg_tps=120.0)
        res_s = gate.evaluate_promotion(s_win, incumbent)
        self.assertEqual(res_s["decision"], "PROMOTE")
        self.assertIn("speed_win", res_s["winning_paths"])

        # Speed +30% but -1.5 pp quality drop -> REJECT.
        s_drop = self._base_summary(weighted_quality=0.885, agg_tps=130.0)
        self.assertEqual(gate.evaluate_promotion(s_drop, incumbent)["decision"], "REJECT")

        # 3. Memory win: -25% RAM (20.0 -> 15.0 GB) at equal quality and speed -> PROMOTE.
        m_win = self._base_summary(weighted_quality=0.90, agg_tps=100.0, peak_rss_gb=15.0)
        res_m = gate.evaluate_promotion(m_win, incumbent)
        self.assertEqual(res_m["decision"], "PROMOTE")
        self.assertIn("memory_win", res_m["winning_paths"])

        # Marginal improvement (+1 pp, +5% speed, -10% RAM) -> REJECT.
        marginal = self._base_summary(weighted_quality=0.91, agg_tps=105.0, peak_rss_gb=18.0)
        self.assertEqual(gate.evaluate_promotion(marginal, incumbent)["decision"], "REJECT")

        # Hard floor failure overrides huge quality/speed gain -> REJECT.
        floor_fail = self._base_summary(
            weighted_quality=0.99,
            agg_tps=200.0,
            all_floors_passed=False,
            floor_failures=["gate3_kv_drop_pp:6.50>2.00"],
        )
        res_ff = gate.evaluate_promotion(floor_fail, incumbent)
        self.assertEqual(res_ff["decision"], "REJECT")
        self.assertIn("gate3_kv_drop_pp:6.50>2.00", res_ff["reasons"])

    def test_fleet_manifest_builder_and_validator(self) -> None:
        manifest = gate.build_default_fleet_manifest(updated_at="2026-12-23T05:00:00Z")
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(gate.validate_fleet_manifest(manifest), [])

        # Confirm verified oMLX TurboQuant fields are present on oMLX tiers.
        ch = manifest["tiers"]["code-heavy"]
        self.assertEqual(ch["policy"], "off_hours_only")
        self.assertEqual(ch["kv_quant"], "affine8")
        self.assertTrue(ch["kv_quant_config"]["turboquant_available"])
        self.assertIn("omlx/turboquant_kv.py", ch["kv_quant_config"]["turboquant_modules"])

        # Valid update flipping code-heavy to validated turboquant-4.
        updated = gate.update_manifest_tier(
            manifest,
            "code-heavy",
            {
                "kv_quant": "turboquant-4",
                "kv_quant_config": {
                    "turboquant_available": True,
                    "turboquant_bits": 4,
                    "turboquant_gate3_validated": True,
                },
            },
        )
        self.assertEqual(gate.validate_fleet_manifest(updated), [])

        # Invalid: putting always_on policy on SwishX-owned host `this` must fail validation.
        with self.assertRaises(ValueError):
            gate.update_manifest_tier(manifest, "code-heavy", {"policy": "always_on"})

        # Invalid schema_version, invalid kv_quant, invalid turboquant_bits.
        bad = gate.build_default_fleet_manifest()
        bad["schema_version"] = 2
        bad["tiers"]["code-heavy"]["kv_quant"] = "q4_0"
        bad["tiers"]["code-heavy"]["kv_quant_config"]["turboquant_bits"] = 2
        errs = gate.validate_fleet_manifest(bad)
        self.assertTrue(any("schema_version" in e for e in errs))
        self.assertTrue(any("invalid_kv_quant" in e for e in errs))
        self.assertTrue(any("invalid_turboquant_bits" in e for e in errs))

    def test_cli_dry_run_build_and_validate_manifest(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = gate.main(["--dry-run", "--compare-kv-modes", "affine8,turboquant-4,turboquant-3"])
        self.assertEqual(rc, 0)
        dry = json.loads(buf.getvalue())
        self.assertEqual(dry["mode"], "dry_run")
        self.assertEqual(dry["enforced_header"], {"X-oMLX-Cache-Store": "off"})
        self.assertEqual(dry["compare_kv_modes"], ["affine8", "turboquant-4", "turboquant-3"])

        with tempfile.TemporaryDirectory() as tmpdir:
            mpath = Path(tmpdir) / "models.json"
            buf_m = io.StringIO()
            with redirect_stdout(buf_m):
                rc_b = gate.main(["--build-manifest"])
            self.assertEqual(rc_b, 0)
            mpath.write_text(buf_m.getvalue(), encoding="utf-8")

            buf_v = io.StringIO()
            with redirect_stdout(buf_v):
                rc_v = gate.main(["--validate-manifest", str(mpath)])
            self.assertEqual(rc_v, 0)
            self.assertTrue(json.loads(buf_v.getvalue())["valid"])

    def test_zero_em_dashes_in_fleet_gate_files(self) -> None:
        for path in (
            BENCH_DIR / "fleet_gate.py",
            BENCH_DIR / "fleet_gate_prompts.py",
            Path(__file__).resolve(),
        ):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Em dash found in {path}")


if __name__ == "__main__":
    unittest.main()
