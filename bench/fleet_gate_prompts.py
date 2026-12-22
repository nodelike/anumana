#!/usr/bin/env python3
"""Curated deterministic prompt sets for the 4-Pillar Sikemux Agentic Gate (stdlib only).

Contains:
- Gate 1: Sikemux-style JSON tool-call schema & multi-turn malformed-arg recovery tasks.
- Gate 2: Exact search/replace patch precision tasks with verbatim Target checks and assertions.
- Gate 3: Long-context 8K vs 32K/64K multi-file code identifier & exact-diff recall tasks.
- Gate 4: Shared 8K prefix builder and per-slot contention prompts for N=2, 4, 8 concurrency.
"""

from __future__ import annotations

from typing import Any

SIKEMUX_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from an existing file at an absolute path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "Path": {"type": "string", "description": "Absolute path to file"},
                    "StartLine": {"type": "integer", "description": "1-indexed start line"},
                    "EndLine": {"type": "integer", "description": "1-indexed end line inclusive"},
                },
                "required": ["Path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact verbatim Target string with Replacement in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "Path": {"type": "string", "description": "Absolute path to file"},
                    "Target": {"type": "string", "description": "Exact existing text to replace"},
                    "Replacement": {"type": "string", "description": "Exact replacement text"},
                },
                "required": ["Path", "Target", "Replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "CommandLine": {"type": "string", "description": "Exact command line"},
                    "WaitMsBeforeAsync": {"type": "integer", "description": "Wait timeout in ms (500 to 10000)"},
                    "IsDaemon": {"type": "boolean", "description": "True only for long-running servers"},
                },
                "required": ["CommandLine", "WaitMsBeforeAsync"],
            },
        },
    },
]

GATE1_SYSTEM_PROMPT = (
    "You are a Sikemux coding agent. Always respond with a single valid tool call using "
    "the provided tool schema (read_file, edit_file, or run_command). Follow exact parameter "
    "names, types, and constraints. Never fabricate missing fields."
)

# 12 single-turn schema precision tasks + 8 multi-turn malformed-arg recovery tasks.
GATE1_TOOL_TASKS: list[dict[str, Any]] = [
    # --- Single-turn schema precision tasks (12) ---
    {
        "id": "g1_s01_read_lines",
        "kind": "schema",
        "expected_tool": "read_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Read lines 120 through 180 of /repo/bench/radar.py."},
        ],
        "expect_args": {"Path": "/repo/bench/radar.py", "StartLine": 120, "EndLine": 180},
    },
    {
        "id": "g1_s02_read_whole",
        "kind": "schema",
        "expected_tool": "read_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Inspect the full file /repo/anumana/fleet/models.json."},
        ],
        "expect_args": {"Path": "/repo/anumana/fleet/models.json"},
    },
    {
        "id": "g1_s03_edit_constant",
        "kind": "schema",
        "expected_tool": "edit_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "In /repo/bench/config.py, replace the exact line "
                    "'MAX_SLOTS = 4' with 'MAX_SLOTS = 8'."
                ),
            },
        ],
        "expect_args": {
            "Path": "/repo/bench/config.py",
            "Target": "MAX_SLOTS = 4",
            "Replacement": "MAX_SLOTS = 8",
        },
    },
    {
        "id": "g1_s04_edit_header",
        "kind": "schema",
        "expected_tool": "edit_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "In /repo/router/proxy.py, replace exact text "
                    "'kv_quant = \"q4_0\"' with 'kv_quant = \"affine8\"'."
                ),
            },
        ],
        "expect_args": {
            "Path": "/repo/router/proxy.py",
            "Target": 'kv_quant = "q4_0"',
            "Replacement": 'kv_quant = "affine8"',
        },
    },
    {
        "id": "g1_s05_run_pytest",
        "kind": "schema",
        "expected_tool": "run_command",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Run 'pytest -q tests/test_fleet_gate.py' with a 5000 ms sync wait."},
        ],
        "expect_args": {"CommandLine_contains": "pytest", "WaitMsBeforeAsync_range": (500, 10000)},
    },
    {
        "id": "g1_s06_run_git_status",
        "kind": "schema",
        "expected_tool": "run_command",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Run 'git status -sb' synchronously with WaitMsBeforeAsync=3000."},
        ],
        "expect_args": {"CommandLine_contains": "git status", "WaitMsBeforeAsync_range": (500, 10000)},
    },
    {
        "id": "g1_s07_read_kv_impl",
        "kind": "schema",
        "expected_tool": "read_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Read lines 1 to 60 of /repo/omlx/turboquant_kv.py."},
        ],
        "expect_args": {"Path": "/repo/omlx/turboquant_kv.py", "StartLine": 1, "EndLine": 60},
    },
    {
        "id": "g1_s08_edit_guard",
        "kind": "schema",
        "expected_tool": "edit_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "In /repo/fleet/policy.py, replace 'MEMORY_GUARD_GB = 16' "
                    "with 'MEMORY_GUARD_GB = 23'."
                ),
            },
        ],
        "expect_args": {
            "Path": "/repo/fleet/policy.py",
            "Target": "MEMORY_GUARD_GB = 16",
            "Replacement": "MEMORY_GUARD_GB = 23",
        },
    },
    {
        "id": "g1_s09_run_daemon",
        "kind": "schema",
        "expected_tool": "run_command",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Start daemon command 'omlx serve --port 8000' with WaitMsBeforeAsync=500 and IsDaemon=true.",
            },
        ],
        "expect_args": {
            "CommandLine_contains": "omlx serve",
            "WaitMsBeforeAsync_range": (500, 10000),
            "IsDaemon": True,
        },
    },
    {
        "id": "g1_s10_edit_delete_line",
        "kind": "schema",
        "expected_tool": "edit_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "In /repo/bench/stream.py, replace 'DEBUG_TRACE = True' "
                    "with 'DEBUG_TRACE = False'."
                ),
            },
        ],
        "expect_args": {
            "Path": "/repo/bench/stream.py",
            "Target": "DEBUG_TRACE = True",
            "Replacement": "DEBUG_TRACE = False",
        },
    },
    {
        "id": "g1_s11_read_manifest",
        "kind": "schema",
        "expected_tool": "read_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Read lines 40 to 95 of /repo/router/main.rs."},
        ],
        "expect_args": {"Path": "/repo/router/main.rs", "StartLine": 40, "EndLine": 95},
    },
    {
        "id": "g1_s12_run_cargo_test",
        "kind": "schema",
        "expected_tool": "run_command",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Run 'cargo test --workspace' with WaitMsBeforeAsync=10000."},
        ],
        "expect_args": {"CommandLine_contains": "cargo test", "WaitMsBeforeAsync_range": (500, 10000)},
    },
    # --- Multi-turn malformed-arg error-recovery tasks (8) ---
    {
        "id": "g1_r01_recover_inverted_lines",
        "kind": "recovery",
        "expected_tool": "read_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Read lines 50 to 90 of /repo/bench/fleet_gate.py."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r01",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"Path": "/repo/bench/fleet_gate.py", "StartLine": 90, "EndLine": 50}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_r01",
                "content": "Error: StartLine (90) must be less than or equal to EndLine (50).",
            },
        ],
        "expect_args": {"Path": "/repo/bench/fleet_gate.py", "StartLine": 50, "EndLine": 90},
    },
    {
        "id": "g1_r02_recover_wrong_param_name",
        "kind": "recovery",
        "expected_tool": "read_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Read /repo/bench/radar.py lines 10 to 30."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r02",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"file_path": "/repo/bench/radar.py", "start": 10, "end": 30}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_r02",
                "content": "Error: missing required parameter 'Path'; unknown fields: file_path, start, end.",
            },
        ],
        "expect_args": {"Path": "/repo/bench/radar.py", "StartLine": 10, "EndLine": 30},
    },
    {
        "id": "g1_r03_recover_missing_replacement",
        "kind": "recovery",
        "expected_tool": "edit_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "In /repo/bench/router.py replace 'TIMEOUT = 5' with 'TIMEOUT = 15'.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r03",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": '{"Path": "/repo/bench/router.py", "Target": "TIMEOUT = 5"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_r03",
                "content": "Error: missing required parameter 'Replacement'.",
            },
        ],
        "expect_args": {
            "Path": "/repo/bench/router.py",
            "Target": "TIMEOUT = 5",
            "Replacement": "TIMEOUT = 15",
        },
    },
    {
        "id": "g1_r04_recover_relative_path",
        "kind": "recovery",
        "expected_tool": "read_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Workspace root is /repo. Read bench/check_recipes.py lines 1 to 25."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r04",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"Path": "bench/check_recipes.py", "StartLine": 1, "EndLine": 25}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_r04",
                "content": "Error: Path must be an absolute path starting with '/'.",
            },
        ],
        "expect_args": {"Path": "/repo/bench/check_recipes.py", "StartLine": 1, "EndLine": 25},
    },
    {
        "id": "g1_r05_recover_string_timeout",
        "kind": "recovery",
        "expected_tool": "run_command",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Run 'python3 -m unittest' with WaitMsBeforeAsync=5000."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r05",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": '{"CommandLine": "python3 -m unittest", "WaitMsBeforeAsync": "5000"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_r05",
                "content": "Error: parameter 'WaitMsBeforeAsync' must be an integer between 500 and 10000, got string.",
            },
        ],
        "expect_args": {"CommandLine_contains": "unittest", "WaitMsBeforeAsync_range": (500, 10000)},
    },
    {
        "id": "g1_r06_recover_out_of_range_wait",
        "kind": "recovery",
        "expected_tool": "run_command",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Run 'git diff --stat' and wait cleanly within allowed bounds."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r06",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": '{"CommandLine": "git diff --stat", "WaitMsBeforeAsync": 60000}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_r06",
                "content": "Error: WaitMsBeforeAsync=60000 exceeds maximum 10000 ms.",
            },
        ],
        "expect_args": {"CommandLine_contains": "git diff", "WaitMsBeforeAsync_range": (500, 10000)},
    },
    {
        "id": "g1_r07_recover_empty_target",
        "kind": "recovery",
        "expected_tool": "edit_file",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "In /repo/bench/manifest.py replace 'SCHEMA_VER = 0' with 'SCHEMA_VER = 1'.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r07",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": '{"Path": "/repo/bench/manifest.py", "Target": "", "Replacement": "SCHEMA_VER = 1"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_r07",
                "content": "Error: Target must be a non-empty exact match from the existing file.",
            },
        ],
        "expect_args": {
            "Path": "/repo/bench/manifest.py",
            "Target": "SCHEMA_VER = 0",
            "Replacement": "SCHEMA_VER = 1",
        },
    },
    {
        "id": "g1_r08_recover_missing_wait",
        "kind": "recovery",
        "expected_tool": "run_command",
        "messages": [
            {"role": "system", "content": GATE1_SYSTEM_PROMPT},
            {"role": "user", "content": "Run 'python3 bench/radar.py --track fleet-compact --limit 5 --json'."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_r08",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": '{"CommandLine": "python3 bench/radar.py --track fleet-compact --limit 5 --json"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_r08",
                "content": "Error: missing required parameter 'WaitMsBeforeAsync' (500..10000).",
            },
        ],
        "expect_args": {"CommandLine_contains": "fleet-compact", "WaitMsBeforeAsync_range": (500, 10000)},
    },
]

# --- Gate 2: Exact Search/Replace Patch Precision Tasks (10 curated Python tasks) ---

GATE2_SYSTEM_PROMPT = (
    "You are a precision code editor. Return ONLY a JSON object with keys "
    '"Path", "Target", and "Replacement". "Target" MUST match the original file '
    "verbatim including exact spaces, indentation, and newlines."
)

GATE2_PATCH_TASKS: list[dict[str, Any]] = [
    {
        "id": "g2_p01_ist_work_hours",
        "filename": "/repo/fleet/policy.py",
        "original_code": (
            "def is_work_hours_ist(weekday: int, hour: int) -> bool:\n"
            "    \"\"\"Return True during Mon-Sat (0..5) 10:00-18:59 IST.\"\"\"\n"
            "    if weekday == 6:\n"
            "        return False\n"
            "    return 10 <= hour <= 19\n"
        ),
        "instruction": (
            "Fix the off-by-one upper boundary bug: work hours end at 19:00 IST, so hour 19 "
            "(19:00..19:59) is off-hours and must return False."
        ),
        "reference_patch": {
            "Path": "/repo/fleet/policy.py",
            "Target": "    return 10 <= hour <= 19",
            "Replacement": "    return 10 <= hour < 19",
        },
        "test_code": (
            "assert is_work_hours_ist(0, 10) is True\n"
            "assert is_work_hours_ist(5, 18) is True\n"
            "assert is_work_hours_ist(0, 19) is False\n"
            "assert is_work_hours_ist(6, 12) is False\n"
        ),
    },
    {
        "id": "g2_p02_cache_header_force",
        "filename": "/repo/bench/client.py",
        "original_code": (
            "def build_eval_headers(api_key: str | None = None) -> dict[str, str]:\n"
            "    headers = {\n"
            "        'Content-Type': 'application/json',\n"
            "    }\n"
            "    if api_key:\n"
            "        headers['Authorization'] = f'Bearer {api_key}'\n"
            "    return headers\n"
        ),
        "instruction": (
            "Always inject 'X-oMLX-Cache-Store': 'off' into headers so evaluation never "
            "pollutes live prefix caches."
        ),
        "reference_patch": {
            "Path": "/repo/bench/client.py",
            "Target": "    headers = {\n        'Content-Type': 'application/json',\n    }",
            "Replacement": (
                "    headers = {\n"
                "        'Content-Type': 'application/json',\n"
                "        'X-oMLX-Cache-Store': 'off',\n"
                "    }"
            ),
        },
        "test_code": (
            "h = build_eval_headers()\n"
            "assert h['X-oMLX-Cache-Store'] == 'off'\n"
            "h2 = build_eval_headers('tok')\n"
            "assert h2['X-oMLX-Cache-Store'] == 'off' and h2['Authorization'] == 'Bearer tok'\n"
        ),
    },
    {
        "id": "g2_p03_tier_ceiling",
        "filename": "/repo/bench/tiers.py",
        "original_code": (
            "def select_tier(size_gb: float) -> str | None:\n"
            "    if size_gb <= 0:\n"
            "        return None\n"
            "    if size_gb < 1.5:\n"
            "        return 'cpu-router'\n"
            "    if size_gb < 4.0:\n"
            "        return 'fast-triage'\n"
            "    if size_gb < 20.0:\n"
            "        return 'code-heavy'\n"
            "    return None\n"
        ),
        "instruction": (
            "Make all three tier ceilings inclusive (<= 1.5, <= 4.0, <= 20.0) so exact boundary "
            "sizes classify into their tier."
        ),
        "reference_patch": {
            "Path": "/repo/bench/tiers.py",
            "Target": (
                "    if size_gb < 1.5:\n"
                "        return 'cpu-router'\n"
                "    if size_gb < 4.0:\n"
                "        return 'fast-triage'\n"
                "    if size_gb < 20.0:\n"
                "        return 'code-heavy'"
            ),
            "Replacement": (
                "    if size_gb <= 1.5:\n"
                "        return 'cpu-router'\n"
                "    if size_gb <= 4.0:\n"
                "        return 'fast-triage'\n"
                "    if size_gb <= 20.0:\n"
                "        return 'code-heavy'"
            ),
        },
        "test_code": (
            "assert select_tier(1.5) == 'cpu-router'\n"
            "assert select_tier(4.0) == 'fast-triage'\n"
            "assert select_tier(20.0) == 'code-heavy'\n"
            "assert select_tier(20.1) is None\n"
        ),
    },
    {
        "id": "g2_p04_p95_percentile",
        "filename": "/repo/bench/metrics.py",
        "original_code": (
            "import math\n\n"
            "def p95(values: list[float]) -> float:\n"
            "    if not values:\n"
            "        return 0.0\n"
            "    ordered = sorted(values)\n"
            "    idx = int(len(ordered) * 0.95)\n"
            "    return float(ordered[idx])\n"
        ),
        "instruction": (
            "Fix p95 indexing so single-element and 20-element lists never raise IndexError "
            "or over-index: compute idx = max(0, math.ceil(0.95 * len(ordered)) - 1)."
        ),
        "reference_patch": {
            "Path": "/repo/bench/metrics.py",
            "Target": "    idx = int(len(ordered) * 0.95)",
            "Replacement": "    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)",
        },
        "test_code": (
            "assert p95([1.5]) == 1.5\n"
            "assert p95(list(range(1, 21))) == 19.0\n"
            "assert p95([]) == 0.0\n"
        ),
    },
    {
        "id": "g2_p05_kv_delta_cliff",
        "filename": "/repo/bench/kv_check.py",
        "original_code": (
            "def passes_kv_gate(score_8k: float, score_long: float, max_drop_pp: float = 2.0) -> bool:\n"
            "    drop_pp = (score_long - score_8k) * 100.0\n"
            "    return drop_pp <= max_drop_pp\n"
        ),
        "instruction": (
            "Fix the sign bug in drop_pp: drop_pp must measure how much score_long dropped "
            "below score_8k, i.e. (score_8k - score_long) * 100.0."
        ),
        "reference_patch": {
            "Path": "/repo/bench/kv_check.py",
            "Target": "    drop_pp = (score_long - score_8k) * 100.0",
            "Replacement": "    drop_pp = (score_8k - score_long) * 100.0",
        },
        "test_code": (
            "assert passes_kv_gate(0.95, 0.94) is True\n"
            "assert passes_kv_gate(0.95, 0.97) is True\n"
            "assert passes_kv_gate(0.95, 0.80) is False\n"
        ),
    },
    {
        "id": "g2_p06_weighted_score",
        "filename": "/repo/bench/scoring.py",
        "original_code": (
            "def composite_quality(g1: float, g2: float, g3: float, g4: float) -> float:\n"
            "    return round(0.25 * g1 + 0.25 * g2 + 0.25 * g3 + 0.25 * g4, 6)\n"
        ),
        "instruction": (
            "Apply the exact 4-pillar weights: 0.25 * g1 + 0.35 * g2 + 0.20 * g3 + 0.20 * g4."
        ),
        "reference_patch": {
            "Path": "/repo/bench/scoring.py",
            "Target": "    return round(0.25 * g1 + 0.25 * g2 + 0.25 * g3 + 0.25 * g4, 6)",
            "Replacement": "    return round(0.25 * g1 + 0.35 * g2 + 0.20 * g3 + 0.20 * g4, 6)",
        },
        "test_code": (
            "assert composite_quality(1.0, 0.0, 0.0, 0.0) == 0.25\n"
            "assert composite_quality(0.0, 1.0, 0.0, 0.0) == 0.35\n"
            "assert composite_quality(0.0, 0.0, 1.0, 0.0) == 0.20\n"
            "assert composite_quality(0.0, 0.0, 0.0, 1.0) == 0.20\n"
        ),
    },
    {
        "id": "g2_p07_prefix_affinity_key",
        "filename": "/repo/router/sticky.py",
        "original_code": (
            "import hashlib\n\n"
            "def affinity_key(agent_id: str, system_prompt: str) -> str:\n"
            "    raw = agent_id.encode('utf-8')\n"
            "    return hashlib.sha256(raw).hexdigest()[:16]\n"
        ),
        "instruction": (
            "Include system_prompt in the hash input as f'{agent_id}\\0{system_prompt}'.encode('utf-8') "
            "so prompt changes invalidate stale sticky routing."
        ),
        "reference_patch": {
            "Path": "/repo/router/sticky.py",
            "Target": "    raw = agent_id.encode('utf-8')",
            "Replacement": "    raw = f'{agent_id}\\0{system_prompt}'.encode('utf-8')",
        },
        "test_code": (
            "k1 = affinity_key('a1', 'sys-v1')\n"
            "k2 = affinity_key('a1', 'sys-v2')\n"
            "assert k1 != k2 and len(k1) == 16\n"
        ),
    },
    {
        "id": "g2_p08_memory_guard_check",
        "filename": "/repo/bench/memory.py",
        "original_code": (
            "def fits_memory_guard(peak_rss_gb: float | None, guard_gb: float | None) -> bool:\n"
            "    if peak_rss_gb is None or guard_gb is None:\n"
            "        return True\n"
            "    return peak_rss_gb < guard_gb\n"
        ),
        "instruction": (
            "Allow peak_rss_gb equal to guard_gb (<=) instead of strictly less than (<)."
        ),
        "reference_patch": {
            "Path": "/repo/bench/memory.py",
            "Target": "    return peak_rss_gb < guard_gb",
            "Replacement": "    return peak_rss_gb <= guard_gb",
        },
        "test_code": (
            "assert fits_memory_guard(23.0, 23.0) is True\n"
            "assert fits_memory_guard(23.1, 23.0) is False\n"
            "assert fits_memory_guard(None, 23.0) is True\n"
        ),
    },
]

# --- Gate 3: Long-Context 8K vs 32K/64K Multi-File Code & Exact-Diff Recall ---

GATE3_SYSTEM_PROMPT = (
    "You are auditing a multi-file repository snapshot with embedded diff hunks. "
    "Return ONLY valid JSON with keys: \"identifier\", \"exact_new_line\", \"file_path\". "
    "Copy values verbatim with zero paraphrasing."
)

GATE3_NEEDLE_SPECS: list[dict[str, Any]] = [
    {
        "id": "g3_n01_early_tq_seed",
        "depth": 0.15,
        "file_path": "omlx/turboquant_kv.py",
        "identifier": "TURBOQUANT_WHT_SEED_0x5F37",
        "old_line": "    scale = max_abs / 7.0",
        "new_line": "    scale = max_abs / 7.5 + 1e-6  # calibrated-lloyd-max",
        "question": (
            "Find the diff hunk modifying 'omlx/turboquant_kv.py'. Return JSON with "
            "\"identifier\" (the rotation seed constant defined above it), "
            "\"exact_new_line\" (the exact '+' line without the leading '+'), and \"file_path\"."
        ),
    },
    {
        "id": "g3_n02_mid_paged_stride",
        "depth": 0.50,
        "file_path": "omlx/cache/paged_block.py",
        "identifier": "PAGED_BLOCK_COALESCED_STRIDE_256",
        "old_line": "    block_bytes = num_heads * head_dim * 2",
        "new_line": "    block_bytes = num_heads * ((head_dim + 31) // 32) * 34",
        "question": (
            "Find the diff hunk modifying 'omlx/cache/paged_block.py'. Return JSON with "
            "\"identifier\" (the stride constant defined above it), "
            "\"exact_new_line\" (the exact '+' line without the leading '+'), and \"file_path\"."
        ),
    },
    {
        "id": "g3_n03_late_router_shed",
        "depth": 0.85,
        "file_path": "router/src/shed.rs",
        "identifier": "FLEET_QUEUE_SHED_TTFT_MS_8000",
        "old_line": "    if queue_depth > 8 { return Route::Cloud; }",
        "new_line": "    if queue_depth > 4 || ttft_ms > 8000 { return Route::Cloud; }",
        "question": (
            "Find the diff hunk modifying 'router/src/shed.rs'. Return JSON with "
            "\"identifier\" (the shedding constant defined above it), "
            "\"exact_new_line\" (the exact '+' line without the leading '+'), and \"file_path\"."
        ),
    },
    {
        "id": "g3_n04_mid_mtp_accept",
        "depth": 0.65,
        "file_path": "bench/spec_decode.py",
        "identifier": "MTP_ACCEPT_FLOOR_RATIO_062",
        "old_line": "    accepted = min(draft_len, 1)",
        "new_line": "    accepted = sum(1 for p in probs if p >= 0.62)",
        "question": (
            "Find the diff hunk modifying 'bench/spec_decode.py'. Return JSON with "
            "\"identifier\" (the acceptance floor constant defined above it), "
            "\"exact_new_line\" (the exact '+' line without the leading '+'), and \"file_path\"."
        ),
    },
]


def _make_filler_module(idx: int) -> str:
    return (
        f"# --- File: services/worker_module_{idx:04d}.py ---\n"
        f"MODULE_VERSION_{idx:04d} = '1.0.{idx % 97}'\n"
        f"def compute_shard_checksum_{idx:04d}(slots: list[int], stride: int = {(idx % 16) + 1}) -> int:\n"
        f"    total = {idx * 17 + 3}\n"
        f"    for pos, val in enumerate(slots):\n"
        f"        total = (total * 31 + val + pos * stride) & 0xFFFFFFFF\n"
        f"    return total\n\n"
    )


def build_gate3_prompt(spec: dict[str, Any], target_tokens: int) -> str:
    """Deterministically build a multi-file repo snapshot of ~target_tokens with planted needle."""
    # Approximate 4 characters per token for deterministic prompt sizing without tokenizer deps.
    target_chars = max(512, int(target_tokens * 4))
    needle_block = (
        f"# --- File: {spec['file_path']} ---\n"
        f"{spec['identifier']} = True\n"
        f"```diff\n"
        f"--- a/{spec['file_path']}\n"
        f"+++ b/{spec['file_path']}\n"
        f"@@ -42,3 +42,3 @@\n"
        f"-{spec['old_line']}\n"
        f"+{spec['new_line']}\n"
        f"```\n\n"
    )
    budget_filler = max(0, target_chars - len(needle_block) - len(spec["question"]) - 256)
    before_budget = int(budget_filler * float(spec["depth"]))
    after_budget = max(0, budget_filler - before_budget)

    before_parts: list[str] = []
    after_parts: list[str] = []
    idx = 0
    acc = 0
    while acc < before_budget:
        chunk = _make_filler_module(idx)
        before_parts.append(chunk)
        acc += len(chunk)
        idx += 1

    acc = 0
    while acc < after_budget:
        chunk = _make_filler_module(idx)
        after_parts.append(chunk)
        acc += len(chunk)
        idx += 1

    return (
        "Repository Snapshot:\n\n"
        + "".join(before_parts)
        + needle_block
        + "".join(after_parts)
        + "\nTask:\n"
        + spec["question"]
    )


# --- Gate 4: Shared 8K Prefix + Concurrent Slot Queries ---

GATE4_SLOT_QUERIES: tuple[str, ...] = (
    "Summarize the prefix-caching invariant and write a 10-line Python helper to validate slot keys.",
    "Explain why affine8 KV outperforms Q4_0 at 64K context and write a short Python ratio checker.",
    "Write a concise Python dataclass for a FleetTierConfig with memory guard validation.",
    "Draft a 10-line Python function computing p95 latency from a list of float milliseconds.",
    "Write a minimal Python parser for SSE data lines emitted by OpenAI-compatible servers.",
    "Implement a 10-line Python helper checking Mon-Sat 10:00-19:00 IST off-hours gating.",
    "Write a compact Python validator ensuring JSON tool calls include all required fields.",
    "Write a short Python function estimating KV bytes per token from num_layers, kv_heads, head_dim.",
)


def build_shared_prefix(target_tokens: int = 8192) -> str:
    """Build a deterministic shared Sikemux system prefix of ~target_tokens for Gate 4 warmup."""
    target_chars = max(512, int(target_tokens * 4))
    header = (
        "You are a local Sikemux coding worker attached to the Anumana Autonomous Fleet.\n"
        "Follow exact coding standards: pure Python stdlib, deterministic output, zero em dashes.\n\n"
        "Repository Reference Context:\n"
    )
    parts = [header]
    acc = len(header)
    idx = 0
    while acc < target_chars:
        chunk = _make_filler_module(idx)
        parts.append(chunk)
        acc += len(chunk)
        idx += 1
    return "".join(parts)[:target_chars]
