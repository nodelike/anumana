"""PrimeIntellect/verifiers compatible grading adapter for QuantCliff-128K rows."""

from __future__ import annotations

import json
from typing import Any, Callable

from .eval_runner import _grade_code_row, extract_code_candidate
from .verifier import ToolRecoverySimulator


def grade_tool_trajectory(row: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay a multi-turn tool trajectory against a Parquet/JSONL tool_recovery row."""
    tools = json.loads(row.get("tools_json") or "[]") if isinstance(row.get("tools_json"), str) else list(row.get("tools") or [])
    env_spec = (
        json.loads(row.get("env_spec_json") or "{}")
        if isinstance(row.get("env_spec_json"), str)
        else {
            "initial_state": row.get("initial_state") or {},
            "mock_tool_rules": row.get("mock_tool_rules") or [],
            "assertions": row.get("assertions") or [],
        }
    )
    sim = ToolRecoverySimulator(
        {
            "tools": tools,
            "initial_state": env_spec.get("initial_state") or {},
            "mock_tool_rules": env_spec.get("mock_tool_rules") or [],
            "assertions": env_spec.get("assertions") or [],
        }
    )
    passed, failures = sim.replay_turns(turns)
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "failures": failures,
        "faults_triggered": sim.triggered_faults(),
        "detail": "ok" if passed else "; ".join(failures)[:400],
    }


def grade_completion(row: dict[str, Any], completion_text: str) -> dict[str, Any]:
    """Grade a single model completion against a QuantCliff-128K Parquet or JSONL row.

    - For code pillars (`precision_code`, `kv128k_repo`, `spec_decode_suite`): strips `<think>`
      tags, extracts the final fenced code block, and grades in the isolated Gate 2 sandbox.
    - For `tool_recovery`: parses a JSON list of scripted turns when provided, or evaluates a
      plain-text final answer against `ToolRecoverySimulator`.
    """
    pillar = str(row.get("pillar") or "")
    if pillar == "tool_recovery":
        cleaned = (completion_text or "").strip()
        turns: list[dict[str, Any]]
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                turns = parsed
            elif isinstance(parsed, dict) and isinstance(parsed.get("turns"), list):
                turns = parsed["turns"]
            else:
                turns = [{"final_answer": cleaned}]
        except ValueError:
            turns = [{"final_answer": cleaned}]
        return grade_tool_trajectory(row, turns)

    candidate_code = extract_code_candidate(completion_text)
    passed, detail = _grade_code_row(row, candidate_code)
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "detail": detail[:400],
    }


def build_verifiers_rubric() -> Callable[[str, dict[str, Any]], float]:
    """Return a PrimeIntellect/verifiers-style scalar reward callable `(completion, info) -> float`."""

    def _score(completion: str, info: dict[str, Any]) -> float:
        return float(grade_completion(info, completion)["score"])

    return _score
