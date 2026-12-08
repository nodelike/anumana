"""Gates 1, 2, 4, and 5 local verification pipeline for QuantCliff-128K.

Gate 1: Strict schema, eval-only compliance, and language syntax/compile checks.
Gate 2: Isolated no-network subprocess sandbox + mutation kill verification
        (reference PASS, no-op FAIL, ALL mutants FAIL -> mutation_kill_rate == 1.0),
        plus deterministic stateful mock-tool replay for Pillar 3.
Gate 4: Pure-Python 5-gram MinHash LSH near-duplicate filter.
Gate 5: 13-gram contamination scanner and canary compliance verification.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .config import EVAL_ONLY_CANARY
from .schemas import (
    EM_DASH,
    check_eval_only_compliance,
    check_no_em_dash,
    validate_task_record,
)

DEFAULT_PYTHON_TIMEOUT_S = 10
DEFAULT_COMPILED_TIMEOUT_S = 30

# Sandbox bootstrap prepended to Python test runners to block outbound networking
_PYTHON_SANDBOX_BOOTSTRAP = """
import socket as _qc_socket
import urllib.request as _qc_urllib_request

def _qc_blocked(*args, **kwargs):
    raise PermissionError("Network access is disabled inside the QuantCliff sandbox")

class _QCBlockedSocket:
    def __init__(self, *args, **kwargs):
        raise PermissionError("Network access is disabled inside the QuantCliff sandbox")

_qc_socket.socket = _QCBlockedSocket
_qc_socket.create_connection = _qc_blocked
_qc_socket.getaddrinfo = _qc_blocked
_qc_urllib_request.urlopen = _qc_blocked
"""

_SECRET_ENV_PREFIXES = (
    "ANTHROPIC_",
    "OPENAI_",
    "HF_",
    "HUGGING_FACE",
    "AWS_",
    "GOOGLE_",
    "GCP_",
    "GITHUB_",
    "OMLX_",
    "VERCEL_",
    "CLOUDFLARE_",
)


def _sandbox_env(tmpdir: Path) -> dict[str, str]:
    """Build a stripped subprocess environment with zero inherited secrets and blocked proxies."""
    clean: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmpdir),
        "TMPDIR": str(tmpdir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "HTTP_PROXY": "http://127.0.0.1:0",
        "HTTPS_PROXY": "http://127.0.0.1:0",
        "ALL_PROXY": "http://127.0.0.1:0",
        "NO_PROXY": "",
    }
    for k, v in clean.items():
        for pref in _SECRET_ENV_PREFIXES:
            if k.startswith(pref):
                del clean[k]
                break
    return clean


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    timeout_s: int,
    stdin_text: str | None = None,
) -> tuple[bool, int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=_sandbox_env(cwd),
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0, proc.returncode, proc.stdout[-4000:], proc.stderr[-4000:]
    except subprocess.TimeoutExpired:
        return False, -1, "", f"timeout after {timeout_s}s"
    except Exception as exc:
        return False, -1, "", str(exc)


# ---------------------------------------------------------------------------
# Gate 1: Strict schema + syntax/compile checks
# ---------------------------------------------------------------------------


def _check_python_syntax(code: str, label: str) -> list[str]:
    try:
        ast.parse(code, filename=label)
        return []
    except SyntaxError as exc:
        return [f"{label}: Python SyntaxError at line {exc.lineno}: {exc.msg}"]


def _check_rust_syntax(code: str, label: str, *, allow_missing_compiler: bool = True) -> tuple[list[str], bool]:
    rustc = shutil.which("rustc")
    if not rustc:
        if allow_missing_compiler:
            return [], False
        return [f"{label}: rustc not found on PATH"], False
    with tempfile.TemporaryDirectory(prefix="qc_rust_g1_") as td:
        tdir = Path(td)
        src = tdir / "lib.rs"
        src.write_text(code, encoding="utf-8")
        ok, _, _, err = _run_subprocess(
            [rustc, "--edition", "2021", "--crate-type", "lib", "--emit=metadata", str(src), "-o", str(tdir / "lib.rmeta")],
            cwd=tdir,
            timeout_s=DEFAULT_COMPILED_TIMEOUT_S,
        )
        if not ok:
            return [f"{label}: rustc syntax/type check failed: {err.strip()[:300]}"], True
    return [], True


def _check_c_syntax(code: str, label: str, *, allow_missing_compiler: bool = True) -> tuple[list[str], bool]:
    cc = shutil.which("cc") or shutil.which("clang")
    if not cc:
        if allow_missing_compiler:
            return [], False
        return [f"{label}: cc compiler not found on PATH"], False
    with tempfile.TemporaryDirectory(prefix="qc_c_g1_") as td:
        tdir = Path(td)
        ok, _, _, err = _run_subprocess(
            [cc, "-std=c11", "-fsyntax-only", "-x", "c", "-"],
            cwd=tdir,
            timeout_s=DEFAULT_COMPILED_TIMEOUT_S,
            stdin_text=code,
        )
        if not ok:
            return [f"{label}: cc syntax check failed: {err.strip()[:300]}"], True
    return [], True


def _check_sqlite_syntax(sql_text: str, label: str) -> list[str]:
    cleaned = sql_text.strip()
    if not cleaned:
        return [f"{label}: SQL is empty"]
    normalized = cleaned if cleaned.endswith(";") else cleaned + ";"
    if not sqlite3.complete_statement(normalized):
        return [f"{label}: incomplete or malformed SQLite statement"]
    # Verify basic statement tokenization/syntax in memory when DDL-only
    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.executescript(normalized)
        except sqlite3.OperationalError as exc:
            # References to tables created by the test harness are valid at Gate 1 and executed in Gate 2
            msg = str(exc).lower()
            if "no such table" in msg or "no such column" in msg:
                return []
            return [f"{label}: SQLite OperationalError: {exc}"]
        except sqlite3.Error as exc:
            return [f"{label}: SQLite Error: {exc}"]
    finally:
        conn.close()
    return []


def verify_gate1(record: dict[str, Any]) -> dict[str, Any]:
    """Gate 1: Strict schema, eval-only compliance, and language syntax/compile validation."""
    errors = validate_task_record(record)
    compiler_checked = False
    if errors:
        return {"passed": False, "gate": "gate1", "errors": errors, "compiler_checked": compiler_checked}

    pillar = record.get("pillar")
    kind = record.get("kind")

    # Distractor / decoy module check
    if kind in ("distractor", "decoy"):
        lang = record.get("language")
        content = str(record.get("content") or "")
        if lang == "python":
            errors.extend(_check_python_syntax(content, record.get("file_path", "module.py")))
            compiler_checked = True
        elif lang == "rust":
            r_errs, compiler_checked = _check_rust_syntax(content, record.get("file_path", "module.rs"))
            errors.extend(r_errs)
        return {"passed": not errors, "gate": "gate1", "errors": errors, "compiler_checked": compiler_checked}

    if pillar == "tool_recovery":
        # OpenAI tool JSON Schema already validated in validate_task_record
        return {"passed": True, "gate": "gate1", "errors": [], "compiler_checked": True}

    lang = str(record.get("language") or "python")

    if lang == "python":
        compiler_checked = True
        if pillar == "kv128k_repo":
            for nf in record.get("needle_files") or []:
                errors.extend(_check_python_syntax(nf["content"], nf["path"]))
            ref = record["reference_solution"]
            if isinstance(ref, dict):
                for p, code in ref.items():
                    errors.extend(_check_python_syntax(code, f"reference:{p}"))
            else:
                errors.extend(_check_python_syntax(ref, "reference_solution"))
            errors.extend(_check_python_syntax(record["test_suite"], "test_suite"))
            for m in record.get("mutants") or []:
                if isinstance(m.get("files"), dict):
                    for p, code in m["files"].items():
                        errors.extend(_check_python_syntax(code, f"mutant:{m['id']}:{p}"))
                elif isinstance(m.get("code"), str):
                    errors.extend(_check_python_syntax(m["code"], f"mutant:{m['id']}"))
        else:
            if record.get("starter_code"):
                errors.extend(_check_python_syntax(record["starter_code"], "starter_code"))
            errors.extend(_check_python_syntax(record["reference_solution"], "reference_solution"))
            errors.extend(_check_python_syntax(record["test_suite"], "test_suite"))
            for m in record.get("mutants") or []:
                errors.extend(_check_python_syntax(m["code"], f"mutant:{m['id']}"))

    elif lang == "rust":
        if pillar == "kv128k_repo":
            ref = record["reference_solution"]
            ref_code = ref if isinstance(ref, str) else "\n".join(ref.values())
            r_errs, compiler_checked = _check_rust_syntax(ref_code, "reference_solution")
            errors.extend(r_errs)
        else:
            r_errs, compiler_checked = _check_rust_syntax(record["reference_solution"], "reference_solution")
            errors.extend(r_errs)
            for m in record.get("mutants") or []:
                m_errs, _ = _check_rust_syntax(m["code"], f"mutant:{m['id']}")
                errors.extend(m_errs)

    elif lang == "sqlite":
        compiler_checked = True
        errors.extend(_check_sqlite_syntax(record["reference_solution"], "reference_solution"))
        errors.extend(_check_python_syntax(record["test_suite"], "test_suite"))
        for m in record.get("mutants") or []:
            errors.extend(_check_sqlite_syntax(m["code"], f"mutant:{m['id']}"))

    elif lang == "c":
        c_errs, compiler_checked = _check_c_syntax(record["reference_solution"], "reference_solution")
        errors.extend(c_errs)
        for m in record.get("mutants") or []:
            m_errs, _ = _check_c_syntax(m["code"], f"mutant:{m['id']}")
            errors.extend(m_errs)

    return {"passed": not errors, "gate": "gate1", "errors": errors, "compiler_checked": compiler_checked}


# ---------------------------------------------------------------------------
# Gate 2: Isolated sandbox execution + mutation kill + Pillar 3 tool replay
# ---------------------------------------------------------------------------


def _run_python_single_file(solution_code: str, test_suite: str, timeout_s: int) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="qc_py_g2_") as td:
        tdir = Path(td)
        (tdir / "solution.py").write_text(solution_code, encoding="utf-8")
        runner = _PYTHON_SANDBOX_BOOTSTRAP + "\n" + test_suite + "\n"
        (tdir / "test_runner.py").write_text(runner, encoding="utf-8")
        ok, rc, out, err = _run_subprocess([sys.executable, "-I", "test_runner.py"], cwd=tdir, timeout_s=timeout_s)
        # Note: -I isolates user site-packages; add cwd to sys.path explicitly
        if not ok and "No module named 'solution'" in err:
            runner_with_path = (
                f"import sys; sys.path.insert(0, {str(tdir)!r})\n" + _PYTHON_SANDBOX_BOOTSTRAP + "\n" + test_suite + "\n"
            )
            (tdir / "test_runner.py").write_text(runner_with_path, encoding="utf-8")
            ok, rc, out, err = _run_subprocess([sys.executable, "-I", "test_runner.py"], cwd=tdir, timeout_s=timeout_s)
        detail = (err or out or f"rc={rc}").strip()[:400]
        return ok, detail


def _run_python_repo(
    base_files: dict[str, str],
    overrides: dict[str, str],
    test_suite: str,
    timeout_s: int,
) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="qc_repo_g2_") as td:
        tdir = Path(td)
        merged = dict(base_files)
        merged.update(overrides)
        for rel_path, content in merged.items():
            fpath = (tdir / rel_path).resolve()
            if not str(fpath).startswith(str(tdir.resolve())):
                return False, f"unsafe path escape: {rel_path}"
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")
        runner = (
            f"import sys; sys.path.insert(0, {str(tdir)!r})\n"
            + _PYTHON_SANDBOX_BOOTSTRAP
            + "\n"
            + test_suite
            + "\n"
        )
        (tdir / "_qc_test_runner.py").write_text(runner, encoding="utf-8")
        ok, rc, out, err = _run_subprocess(
            [sys.executable, "-I", "_qc_test_runner.py"],
            cwd=tdir,
            timeout_s=timeout_s,
        )
        detail = (err or out or f"rc={rc}").strip()[:400]
        return ok, detail


def _run_sqlite_task(sql_code: str, test_suite: str, timeout_s: int) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="qc_sql_g2_") as td:
        tdir = Path(td)
        (tdir / "solution_sql.py").write_text(f"SOLUTION_SQL = {sql_code!r}\n", encoding="utf-8")
        runner = (
            f"import sys; sys.path.insert(0, {str(tdir)!r})\n"
            + _PYTHON_SANDBOX_BOOTSTRAP
            + "\n"
            + test_suite
            + "\n"
        )
        (tdir / "_qc_sql_runner.py").write_text(runner, encoding="utf-8")
        ok, rc, out, err = _run_subprocess(
            [sys.executable, "-I", "_qc_sql_runner.py"],
            cwd=tdir,
            timeout_s=timeout_s,
        )
        detail = (err or out or f"rc={rc}").strip()[:400]
        return ok, detail


def _run_rust_task(solution_code: str, test_suite: str, timeout_s: int) -> tuple[bool, str]:
    rustc = shutil.which("rustc")
    if not rustc:
        return False, "rustc not installed"
    with tempfile.TemporaryDirectory(prefix="qc_rust_g2_") as td:
        tdir = Path(td)
        combined = solution_code + "\n\n" + test_suite + "\n"
        src = tdir / "lib.rs"
        bin_path = tdir / "test_bin"
        src.write_text(combined, encoding="utf-8")
        ok_c, _, _, err_c = _run_subprocess(
            [rustc, "--test", "--edition", "2021", str(src), "-o", str(bin_path)],
            cwd=tdir,
            timeout_s=timeout_s,
        )
        if not ok_c:
            return False, f"compile_error: {err_c.strip()[:300]}"
        ok_r, rc, out, err = _run_subprocess([str(bin_path)], cwd=tdir, timeout_s=timeout_s)
        detail = (err or out or f"rc={rc}").strip()[:400]
        return ok_r, detail


def _run_c_task(solution_code: str, test_suite: str, timeout_s: int) -> tuple[bool, str]:
    cc = shutil.which("cc") or shutil.which("clang")
    if not cc:
        return False, "cc compiler not installed"
    with tempfile.TemporaryDirectory(prefix="qc_c_g2_") as td:
        tdir = Path(td)
        combined = solution_code + "\n\n" + test_suite + "\n"
        src = tdir / "main.c"
        bin_path = tdir / "test_bin"
        src.write_text(combined, encoding="utf-8")
        ok_c, _, _, err_c = _run_subprocess(
            [cc, "-std=c11", "-O2", "-Wall", "-Werror", str(src), "-lm", "-o", str(bin_path)],
            cwd=tdir,
            timeout_s=timeout_s,
        )
        if not ok_c:
            return False, f"compile_error: {err_c.strip()[:300]}"
        ok_r, rc, out, err = _run_subprocess([str(bin_path)], cwd=tdir, timeout_s=timeout_s)
        detail = (err or out or f"rc={rc}").strip()[:400]
        return ok_r, detail


def validate_args_against_schema(args: Any, schema: dict[str, Any], path: str = "arguments") -> list[str]:
    """Strict Draft 2020-12 runtime validator for tool call arguments."""
    errors: list[str] = []
    stype = schema.get("type")

    def _matches_type(val: Any, t: str) -> bool:
        if t == "object":
            return isinstance(val, dict)
        if t == "array":
            return isinstance(val, list)
        if t == "string":
            return isinstance(val, str)
        if t == "integer":
            return isinstance(val, int) and not isinstance(val, bool)
        if t == "number":
            return isinstance(val, (int, float)) and not isinstance(val, bool)
        if t == "boolean":
            return isinstance(val, bool)
        if t == "null":
            return val is None
        return True

    if isinstance(stype, str) and not _matches_type(args, stype):
        return [f"{path}: expected {stype}, got {type(args).__name__}"]
    if isinstance(stype, list) and not any(_matches_type(args, t) for t in stype):
        return [f"{path}: expected one of {stype}, got {type(args).__name__}"]

    if "enum" in schema and args not in schema["enum"]:
        errors.append(f"{path}: value {args!r} not in enum {schema['enum']!r}")

    if isinstance(args, dict):
        props = schema.get("properties") or {}
        for req_key in schema.get("required") or []:
            if req_key not in args:
                errors.append(f"{path}: missing required property {req_key!r}")
        ap = schema.get("additionalProperties", True)
        for k, v in args.items():
            if k in props:
                errors.extend(validate_args_against_schema(v, props[k], f"{path}.{k}"))
            elif ap is False:
                errors.append(f"{path}: unexpected additional property {k!r}")
            elif isinstance(ap, dict):
                errors.extend(validate_args_against_schema(v, ap, f"{path}.{k}"))

    if isinstance(args, list) and isinstance(schema.get("items"), dict):
        for idx, elem in enumerate(args):
            errors.extend(validate_args_against_schema(elem, schema["items"], f"{path}[{idx}]"))

    return errors


class ToolRecoverySimulator:
    """Deterministic stateful mock-tool replay engine for Pillar 3 (tool_recovery)."""

    def __init__(self, task: dict[str, Any]) -> None:
        self.task = task
        self.tools_by_name: dict[str, dict[str, Any]] = {}
        for t in task.get("tools") or []:
            fn = (t or {}).get("function") or {}
            if fn.get("name"):
                self.tools_by_name[str(fn["name"])] = fn
        self.rules: list[dict[str, Any]] = list(task.get("mock_tool_rules") or [])
        self.assertions: list[dict[str, Any]] = list(task.get("assertions") or [])
        self.reset()

    def reset(self) -> None:
        self.state: dict[str, Any] = copy.deepcopy(self.task.get("initial_state") or {})
        self.call_counts: dict[str, int] = {}
        self.call_log: list[dict[str, Any]] = []
        self.schema_errors: list[str] = []
        self.final_answer: str = ""

    def invoke_tool(self, name: str, arguments: Any) -> dict[str, Any]:
        """Execute one deterministic mock tool call, enforcing JSON Schema and state rules."""
        if name not in self.tools_by_name:
            err = f"unknown tool {name!r}"
            self.schema_errors.append(err)
            self.call_log.append({"tool": name, "arguments": arguments, "ok": False, "error": err})
            return {"error": "unknown_tool", "message": err}

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError as exc:
                err = f"tool {name!r}: invalid JSON arguments ({exc})"
                self.schema_errors.append(err)
                self.call_log.append({"tool": name, "arguments": arguments, "ok": False, "error": err})
                return {"error": "invalid_json", "message": err}

        # Detect quoted <function= parser trap leaking into argument values
        serialized_args = json.dumps(arguments, sort_keys=True)
        if "<function=" in serialized_args:
            err = f"tool {name!r}: quoted <function= trap leaked into arguments"
            self.schema_errors.append(err)
            self.call_log.append({"tool": name, "arguments": arguments, "ok": False, "error": err})
            return {"error": "parser_trap", "message": err}

        fn_spec = self.tools_by_name[name]
        val_errs = validate_args_against_schema(arguments, fn_spec.get("parameters") or {}, path=name)
        if val_errs:
            self.schema_errors.extend(val_errs)
            self.call_log.append({"tool": name, "arguments": arguments, "ok": False, "error": "; ".join(val_errs)})
            return {"error": "schema_validation_failed", "details": val_errs}

        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        call_num = self.call_counts[name]

        matched_rule: dict[str, Any] | None = None
        for rule in self.rules:
            if rule.get("tool") != name:
                continue
            if rule.get("on_call") is not None and int(rule["on_call"]) != call_num:
                continue
            when_args = rule.get("when_args")
            if isinstance(when_args, dict) and any(arguments.get(k) != v for k, v in when_args.items()):
                continue
            when_state = rule.get("when_state")
            if isinstance(when_state, dict) and any(self.state.get(k) != v for k, v in when_state.items()):
                continue
            matched_rule = rule
            break

        if matched_rule is None:
            resp = {"status": "ok", "tool": name, "call_index": call_num, "note": "default_no_rule_match"}
            fault = "none"
        else:
            resp = copy.deepcopy(matched_rule.get("response") or {"status": "ok"})
            fault = str(matched_rule.get("fault") or "none")
            updates = matched_rule.get("state_updates")
            if isinstance(updates, dict):
                for k, v in updates.items():
                    self.state[k] = copy.deepcopy(v)

        self.call_log.append(
            {
                "tool": name,
                "call_index": call_num,
                "arguments": copy.deepcopy(arguments),
                "ok": True,
                "fault": fault,
                "response": resp,
            }
        )
        return resp

    def evaluate_assertions(self, final_answer: str) -> tuple[bool, list[str]]:
        self.final_answer = final_answer
        failures: list[str] = []
        if self.schema_errors:
            failures.append(f"schema/tool errors occurred: {self.schema_errors}")
        if "<function=" in final_answer:
            failures.append("final_answer contains raw <function= parser trap leak")

        called_sequence = [entry["tool"] for entry in self.call_log if entry.get("ok")]

        for idx, chk in enumerate(self.assertions):
            ctype = chk.get("type")
            if ctype == "state_equals":
                key = chk["key"]
                expected = chk["expected"]
                if self.state.get(key) != expected:
                    failures.append(f"assertion[{idx}] state[{key!r}]={self.state.get(key)!r} != {expected!r}")
            elif ctype == "state_contains":
                key = chk["key"]
                expected = chk["expected"]
                val = self.state.get(key)
                if not isinstance(val, (list, str, dict)) or expected not in val:
                    failures.append(f"assertion[{idx}] state[{key!r}] does not contain {expected!r}")
            elif ctype == "tool_called_min":
                tool = chk["tool"]
                min_count = int(chk.get("count", 1))
                actual = self.call_counts.get(tool, 0)
                if actual < min_count:
                    failures.append(f"assertion[{idx}] tool {tool!r} called {actual} < {min_count}")
            elif ctype == "tool_called_exact":
                tool = chk["tool"]
                expected_count = int(chk.get("count", 1))
                actual = self.call_counts.get(tool, 0)
                if actual != expected_count:
                    failures.append(f"assertion[{idx}] tool {tool!r} called {actual} != {expected_count}")
            elif ctype == "tool_sequence_contains":
                seq = list(chk.get("sequence") or [])
                pos = 0
                for tool_name in called_sequence:
                    if pos < len(seq) and tool_name == seq[pos]:
                        pos += 1
                if pos != len(seq):
                    failures.append(f"assertion[{idx}] sequence {seq!r} not found in {called_sequence!r}")
            elif ctype == "answer_contains":
                sub = str(chk["substring"])
                haystack = final_answer.lower() if chk.get("case_insensitive") else final_answer
                needle = sub.lower() if chk.get("case_insensitive") else sub
                if needle not in haystack:
                    failures.append(f"assertion[{idx}] final_answer missing substring {sub!r}")
            elif ctype == "answer_json_matches":
                expected_obj = chk.get("expected") or {}
                try:
                    parsed = json.loads(final_answer)
                except ValueError:
                    failures.append(f"assertion[{idx}] final_answer is not valid JSON")
                    continue
                if not isinstance(parsed, dict) or any(parsed.get(k) != v for k, v in expected_obj.items()):
                    failures.append(f"assertion[{idx}] final_answer JSON does not match {expected_obj!r}")
            elif ctype == "no_forbidden_calls":
                forbidden = set(chk.get("tools") or [])
                hit = [entry["tool"] for entry in self.call_log if entry["tool"] in forbidden]
                if hit:
                    failures.append(f"assertion[{idx}] forbidden tool(s) called: {hit}")
            elif ctype == "no_schema_errors":
                if self.schema_errors:
                    failures.append(f"assertion[{idx}] schema errors present")
            else:
                failures.append(f"assertion[{idx}] unknown assertion type {ctype!r}")

        return (len(failures) == 0), failures

    def replay_turns(self, turns: list[dict[str, Any]]) -> tuple[bool, list[str]]:
        """Replay a scripted sequence of tool_call and final_answer turns from initial_state."""
        self.reset()
        answer = ""
        for turn in turns:
            if not isinstance(turn, dict):
                return False, ["turn must be a dict"]
            if "tool_call" in turn:
                tc = turn["tool_call"]
                self.invoke_tool(str(tc.get("name") or ""), tc.get("arguments"))
            elif "tool_calls" in turn:
                for tc in turn["tool_calls"]:
                    self.invoke_tool(str(tc.get("name") or ""), tc.get("arguments"))
            if "final_answer" in turn:
                answer = str(turn["final_answer"] or "")
        return self.evaluate_assertions(answer)


def verify_gate2(
    record: dict[str, Any],
    *,
    python_timeout_s: int = DEFAULT_PYTHON_TIMEOUT_S,
    compiled_timeout_s: int = DEFAULT_COMPILED_TIMEOUT_S,
) -> dict[str, Any]:
    """Gate 2: Sandbox execution + mutation kill verification (mutation_kill_rate == 1.0 required)."""
    pillar = str(record.get("pillar") or "")

    # Pillar 3: Deterministic stateful mock-tool replay
    if pillar == "tool_recovery":
        sim = ToolRecoverySimulator(record)
        ref_ok, ref_errs = sim.replay_turns(record.get("reference_turns") or [])
        noop_ok, _ = sim.replay_turns([{"final_answer": ""}])
        noop_failed = not noop_ok

        neg_trajs = record.get("negative_trajectories") or []
        mutant_results: list[dict[str, Any]] = []
        killed = 0
        for traj in neg_trajs:
            ok_m, errs_m = sim.replay_turns(traj.get("turns") or [])
            is_killed = not ok_m
            if is_killed:
                killed += 1
            mutant_results.append(
                {
                    "id": traj.get("id", "unknown"),
                    "killed": is_killed,
                    "detail": "; ".join(errs_m)[:300] if errs_m else "SURVIVED",
                }
            )
        kill_rate = (killed / len(neg_trajs)) if neg_trajs else 0.0
        passed = ref_ok and noop_failed and (kill_rate == 1.0)
        return {
            "passed": passed,
            "gate": "gate2",
            "reference_passed": ref_ok,
            "reference_detail": "; ".join(ref_errs)[:400] if ref_errs else "ok",
            "noop_failed": noop_failed,
            "mutation_kill_rate": round(kill_rate, 4),
            "mutants": mutant_results,
        }

    # Code pillars: precision_code, kv128k_repo, spec_decode_suite
    lang = str(record.get("language") or "python")
    test_suite = str(record.get("test_suite") or "")
    mutants = list(record.get("mutants") or [])

    if pillar == "kv128k_repo" and lang == "python":
        base_files = {nf["path"]: nf["content"] for nf in record.get("needle_files") or []}
        target_file = str(record["target_file"])
        ref = record["reference_solution"]
        ref_overrides = ref if isinstance(ref, dict) else {target_file: str(ref)}

        ref_ok, ref_detail = _run_python_repo(base_files, ref_overrides, test_suite, python_timeout_s)
        # No-op check: both the original unfixed buggy repo AND empty target file must fail
        orig_ok, _ = _run_python_repo(base_files, {}, test_suite, python_timeout_s)
        empty_ok, _ = _run_python_repo(base_files, {target_file: ""}, test_suite, python_timeout_s)
        noop_failed = (not orig_ok) and (not empty_ok)

        mutant_results = []
        killed = 0
        for m in mutants:
            m_over = m["files"] if isinstance(m.get("files"), dict) else {target_file: str(m.get("code") or "")}
            m_ok, m_detail = _run_python_repo(base_files, m_over, test_suite, python_timeout_s)
            is_killed = not m_ok
            if is_killed:
                killed += 1
            mutant_results.append({"id": m["id"], "killed": is_killed, "detail": m_detail if is_killed else "SURVIVED"})
        kill_rate = (killed / len(mutants)) if mutants else 0.0
        return {
            "passed": ref_ok and noop_failed and (kill_rate == 1.0),
            "gate": "gate2",
            "reference_passed": ref_ok,
            "reference_detail": ref_detail,
            "noop_failed": noop_failed,
            "mutation_kill_rate": round(kill_rate, 4),
            "mutants": mutant_results,
        }

    # Dispatch runner by language
    def _exec_candidate(code: str) -> tuple[bool, str]:
        if lang == "python":
            return _run_python_single_file(code, test_suite, python_timeout_s)
        if lang == "sqlite":
            return _run_sqlite_task(code, test_suite, python_timeout_s)
        if lang == "rust":
            return _run_rust_task(code, test_suite, compiled_timeout_s)
        if lang == "c":
            return _run_c_task(code, test_suite, compiled_timeout_s)
        return False, f"unsupported language {lang!r}"

    ref_code = record["reference_solution"]
    if isinstance(ref_code, dict):
        ref_code = "\n".join(ref_code.values())

    ref_ok, ref_detail = _exec_candidate(str(ref_code))
    noop_code = "SELECT 1;" if lang == "sqlite" else ""
    noop_ok, _ = _exec_candidate(noop_code)
    noop_failed = not noop_ok

    mutant_results = []
    killed = 0
    for m in mutants:
        m_code = m.get("code")
        if m_code is None and isinstance(m.get("files"), dict):
            m_code = "\n".join(m["files"].values())
        m_ok, m_detail = _exec_candidate(str(m_code or ""))
        is_killed = not m_ok
        if is_killed:
            killed += 1
        mutant_results.append({"id": m["id"], "killed": is_killed, "detail": m_detail if is_killed else "SURVIVED"})

    kill_rate = (killed / len(mutants)) if mutants else 0.0
    return {
        "passed": ref_ok and noop_failed and (kill_rate == 1.0),
        "gate": "gate2",
        "reference_passed": ref_ok,
        "reference_detail": ref_detail,
        "noop_failed": noop_failed,
        "mutation_kill_rate": round(kill_rate, 4),
        "mutants": mutant_results,
    }


# ---------------------------------------------------------------------------
# Gate 4: Pure-Python 5-gram MinHash LSH near-duplicate filter
# ---------------------------------------------------------------------------

_MERSENNE_PRIME = (1 << 61) - 1
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _normalized_ngrams(text: str, n: int = 5) -> set[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) >= n:
        return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}
    # Fallback for very short strings: character n-grams
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _shingle_hash64(shingle: str) -> int:
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _MERSENNE_PRIME


class MinHashDeduplicator:
    """Pure-Python 5-gram MinHash LSH near-duplicate filter with exact Jaccard confirmation."""

    def __init__(
        self,
        *,
        ngram_size: int = 5,
        num_perm: int = 128,
        bands: int = 16,
        threshold: float = 0.75,
    ) -> None:
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        self.ngram_size = ngram_size
        self.num_perm = num_perm
        self.bands = bands
        self.rows_per_band = num_perm // bands
        self.threshold = threshold

        # Deterministic permutation coefficients (a_i, b_i) derived from SHA-256
        self._coeffs: list[tuple[int, int]] = []
        for i in range(num_perm):
            h = hashlib.sha256(f"quantcliff_minhash_{i}".encode("utf-8")).digest()
            a = (int.from_bytes(h[:8], "big") % (_MERSENNE_PRIME - 1)) + 1
            b = int.from_bytes(h[8:16], "big") % _MERSENNE_PRIME
            self._coeffs.append((a, b))

        self._buckets: list[dict[tuple[int, ...], list[str]]] = [{} for _ in range(bands)]
        self._shingles_by_id: dict[str, set[str]] = {}

    def signature(self, shingles: set[str]) -> tuple[int, ...]:
        if not shingles:
            return tuple([0] * self.num_perm)
        hashed = [_shingle_hash64(s) for s in shingles]
        sig: list[int] = []
        for a, b in self._coeffs:
            m = min((a * x + b) % _MERSENNE_PRIME for x in hashed)
            sig.append(m)
        return tuple(sig)

    @staticmethod
    def exact_jaccard(a: set[str], b: set[str]) -> float:
        if not a and not b:
            return 1.0
        union = len(a | b)
        return (len(a & b) / union) if union else 0.0

    def check_and_add(self, item_id: str, text: str) -> dict[str, Any]:
        """Return duplicate verdict; indexes item only if it is unique."""
        shingles = _normalized_ngrams(text, self.ngram_size)
        sig = self.signature(shingles)

        candidates: set[str] = set()
        band_keys: list[tuple[int, ...]] = []
        for b_idx in range(self.bands):
            start = b_idx * self.rows_per_band
            key = sig[start : start + self.rows_per_band]
            band_keys.append(key)
            for existing_id in self._buckets[b_idx].get(key, ()):
                candidates.add(existing_id)

        best_match: str | None = None
        best_jaccard = 0.0
        for cid in candidates:
            j = self.exact_jaccard(shingles, self._shingles_by_id[cid])
            if j > best_jaccard:
                best_jaccard = j
                best_match = cid

        is_dup = best_match is not None and best_jaccard >= self.threshold
        if not is_dup:
            self._shingles_by_id[item_id] = shingles
            for b_idx, key in enumerate(band_keys):
                self._buckets[b_idx].setdefault(key, []).append(item_id)

        return {
            "passed": not is_dup,
            "gate": "gate4",
            "item_id": item_id,
            "duplicate_of": best_match if is_dup else None,
            "jaccard": round(best_jaccard, 4),
        }

    def filter_records(self, records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Deduplicate a list of task records on prompt + title + entrypoint/tools."""
        kept: list[dict[str, Any]] = []
        dropped: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            rid = str(rec.get("task_id") or rec.get("module_id") or f"item_{idx}")
            text = " ".join(
                [
                    str(rec.get("title") or ""),
                    str(rec.get("prompt") or ""),
                    str(rec.get("entrypoint") or ""),
                    json.dumps(rec.get("tools") or [], sort_keys=True) if rec.get("pillar") == "tool_recovery" else "",
                ]
            )
            res = self.check_and_add(rid, text)
            if res["passed"]:
                kept.append(rec)
            else:
                dropped.append(res)
        return kept, dropped


# ---------------------------------------------------------------------------
# Gate 5: 13-gram substring contamination scanner + canary verification
# ---------------------------------------------------------------------------

# Built-in sentinel 13-grams from canonical public benchmarks to detect accidental memorization
BUILTIN_CONTAMINATION_SENTINELS: dict[str, list[str]] = {
    "humaneval_sentinel": [
        "check if in given list of numbers are any two numbers closer to each other than given threshold",
        "return length of given string return list of all prefixes from shortest to longest of the input string",
    ],
    "mbpp_sentinel": [
        "write a function to find the minimum cost path to reach m n from 0 0 for the given cost matrix",
        "write a python function to remove first and last occurrence of a given character from the string",
    ],
    "swebench_sentinel": [
        "django queryset filter fails when combining annotate with distinct on postgresql backend",
    ],
}


class ContaminationScanner:
    """13-gram normalized substring contamination scanner + eval-only canary verifier."""

    def __init__(self, *, ngram_size: int = 13) -> None:
        self.ngram_size = ngram_size
        self._index: dict[str, str] = {}
        for source, texts in BUILTIN_CONTAMINATION_SENTINELS.items():
            for t in texts:
                self.add_reference_text(source, t)

    def _word_ngrams(self, text: str) -> list[str]:
        tokens = _TOKEN_RE.findall(text.lower())
        if len(tokens) < self.ngram_size:
            return []
        return [" ".join(tokens[i : i + self.ngram_size]) for i in range(len(tokens) - self.ngram_size + 1)]

    def add_reference_text(self, source_name: str, text: str) -> int:
        added = 0
        for ng in self._word_ngrams(text):
            digest = hashlib.blake2b(ng.encode("utf-8"), digest_size=12).hexdigest()
            if digest not in self._index:
                self._index[digest] = source_name
                added += 1
        return added

    def load_reference_corpus(self, path: Path | str, source_name: str | None = None) -> int:
        p = Path(path)
        label = source_name or p.stem
        added = 0
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    added += self.add_reference_text(label, " ".join(str(v) for v in obj.values() if isinstance(v, str)))
                elif isinstance(obj, str):
                    added += self.add_reference_text(label, obj)
        elif p.suffix == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                for item in obj:
                    added += self.add_reference_text(label, json.dumps(item))
            else:
                added += self.add_reference_text(label, json.dumps(obj))
        else:
            added += self.add_reference_text(label, p.read_text(encoding="utf-8"))
        return added

    def scan_record(self, record: dict[str, Any]) -> dict[str, Any]:
        compliance_errors = check_eval_only_compliance(record) + check_no_em_dash(record)
        text_parts = [
            str(record.get("title") or ""),
            str(record.get("prompt") or ""),
            str(record.get("reference_solution") or ""),
        ]
        combined = "\n".join(text_parts)
        hits: list[dict[str, str]] = []
        for ng in self._word_ngrams(combined):
            digest = hashlib.blake2b(ng.encode("utf-8"), digest_size=12).hexdigest()
            src = self._index.get(digest)
            if src is not None:
                hits.append({"source": src, "ngram": ng})
                if len(hits) >= 5:
                    break

        passed = (not compliance_errors) and (not hits)
        return {
            "passed": passed,
            "gate": "gate5",
            "canary_ok": record.get("canary") == EVAL_ONLY_CANARY and record.get("eval_only") is True,
            "compliance_errors": compliance_errors,
            "contamination_hits": hits,
        }


def verify_task_gates_1_2_5(
    record: dict[str, Any],
    *,
    scanner: ContaminationScanner | None = None,
    python_timeout_s: int = DEFAULT_PYTHON_TIMEOUT_S,
    compiled_timeout_s: int = DEFAULT_COMPILED_TIMEOUT_S,
) -> dict[str, Any]:
    """Run Gates 1, 2, and 5 sequentially on a single task record."""
    g1 = verify_gate1(record)
    if not g1["passed"]:
        return {"passed": False, "task_id": record.get("task_id"), "gate1": g1, "gate2": None, "gate5": None}

    if record.get("kind") in ("distractor", "decoy"):
        active_scanner = scanner if scanner is not None else ContaminationScanner()
        g5 = active_scanner.scan_record(record)
        return {"passed": g5["passed"], "task_id": record.get("module_id"), "gate1": g1, "gate2": None, "gate5": g5}

    g2 = verify_gate2(record, python_timeout_s=python_timeout_s, compiled_timeout_s=compiled_timeout_s)
    if not g2["passed"]:
        return {"passed": False, "task_id": record.get("task_id"), "gate1": g1, "gate2": g2, "gate5": None}

    active_scanner = scanner if scanner is not None else ContaminationScanner()
    g5 = active_scanner.scan_record(record)
    return {
        "passed": g5["passed"],
        "task_id": record.get("task_id"),
        "gate1": g1,
        "gate2": g2,
        "gate5": g5,
        "mutation_kill_rate": g2["mutation_kill_rate"],
    }
