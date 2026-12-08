"""Gates 1, 2, 4, and 5 local verification pipeline for QuantCliff-128K.

Gate 1: Strict schema, eval-only compliance, and language syntax/compile checks
        (including multi-file Rust repos and compact-patch mutants).
Gate 2: Isolated no-network subprocess sandbox (with process-group kill on timeout
        and macOS sandbox-exec when available) + semantic mutation kill verification
        (reference PASS, no-op FAIL, ALL compilable mutants FAIL at runtime),
        plus deterministic stateful mock-tool replay for Pillar 3.
Gate 4: Pure-Python 5-gram MinHash LSH near-duplicate filter (including distractors/decoys).
Gate 5: 13-gram contamination scanner (including distractor/decoy & needle content) + canary check.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .config import EVAL_ONLY_CANARY
from .schemas import (
    apply_mutant_patches,
    check_eval_only_compliance,
    check_no_em_dash,
    normalize_rust_spec_decode_record,
    validate_task_record,
)

DEFAULT_PYTHON_TIMEOUT_S = 10
DEFAULT_COMPILED_TIMEOUT_S = 30

# Wrapper runner executed in a single subprocess spawn; keeps test_suite unmodified so
# `from __future__ import annotations` works cleanly in both solution and test_suite.
_PYTHON_WRAPPER_TEMPLATE = """import runpy
import socket as _qc_socket
import sys
import urllib.request as _qc_urllib_request

sys.path.insert(0, {tdir!r})

def _qc_blocked(*args, **kwargs):
    raise PermissionError("Network access is disabled inside the QuantCliff sandbox")

class _QCBlockedSocket:
    def __init__(self, *args, **kwargs):
        raise PermissionError("Network access is disabled inside the QuantCliff sandbox")

_qc_socket.socket = _QCBlockedSocket
_qc_socket.create_connection = _qc_blocked
_qc_socket.getaddrinfo = _qc_blocked
_qc_urllib_request.urlopen = _qc_blocked

runpy.run_path({suite_path!r}, run_name="__main__")
"""


def _sandbox_env(tmpdir: Path) -> dict[str, str]:
    """Build a minimal allowlisted subprocess environment with zero inherited secrets."""
    return {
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


def _wrap_macos_sandbox(cmd: list[str]) -> list[str]:
    """Wrap Gate 2 execution in macOS sandbox-exec when available (blocks outbound net and ~/.config)."""
    if platform.system() != "Darwin":
        return cmd
    sb = shutil.which("sandbox-exec")
    if not sb:
        return cmd
    real_home = os.path.expanduser("~")
    cfg_dir = os.path.join(real_home, ".config").replace('"', '\\"')
    profile = (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network-outbound)\n"
        f'(deny file-read* (subpath "{cfg_dir}"))\n'
    )
    return [sb, "-p", profile, *cmd]


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    timeout_s: int,
    stdin_text: str | None = None,
    use_sandbox_exec: bool = False,
) -> tuple[bool, int, str, str]:
    """Run a child command in its own process group and SIGKILL the whole group on timeout."""
    full_cmd = _wrap_macos_sandbox(cmd) if use_sandbox_exec else cmd
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            full_cmd,
            cwd=str(cwd),
            env=_sandbox_env(cwd),
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        out, err = proc.communicate(input=stdin_text, timeout=timeout_s)
        return proc.returncode == 0, int(proc.returncode), (out or "")[-4000:], (err or "")[-4000:]
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                proc.kill()
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
        return False, -1, "", f"timeout after {timeout_s}s"
    except Exception as exc:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
        return False, -1, "", str(exc)


def _write_repo_tree(tdir: Path, files: dict[str, str]) -> str | None:
    """Safely write relative paths inside tdir using Path.is_relative_to."""
    root_resolved = tdir.resolve()
    for rel_path, content in files.items():
        fpath = (tdir / rel_path).resolve()
        if not fpath.is_relative_to(root_resolved):
            return f"unsafe path escape: {rel_path}"
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
    return None


def resolve_mutant_code(record: dict[str, Any], mutant: dict[str, Any]) -> tuple[str | None, list[str]]:
    """Resolve a mutant's effective code, supporting compact `patches` or direct `code`."""
    if isinstance(mutant.get("patches"), list) and mutant["patches"]:
        ref = record.get("reference_solution")
        if not isinstance(ref, str):
            return None, ["mutant patches require string reference_solution"]
        return apply_mutant_patches(ref, mutant["patches"])
    if isinstance(mutant.get("code"), str) and mutant["code"].strip():
        return mutant["code"], []
    return None, ["mutant missing valid code or patches"]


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


def _check_rust_repo_syntax(
    base_files: dict[str, str],
    overrides: dict[str, str],
    label: str,
    *,
    allow_missing_compiler: bool = True,
) -> tuple[list[str], bool]:
    rustc = shutil.which("rustc")
    if not rustc:
        if allow_missing_compiler:
            return [], False
        return [f"{label}: rustc not found on PATH"], False
    with tempfile.TemporaryDirectory(prefix="qc_rust_repo_g1_") as td:
        tdir = Path(td)
        merged = dict(base_files)
        merged.update(overrides)
        path_err = _write_repo_tree(tdir, merged)
        if path_err:
            return [f"{label}: {path_err}"], True
        lib_rs = tdir / "src" / "lib.rs"
        if not lib_rs.is_file():
            return [f"{label}: missing src/lib.rs"], True
        ok, _, _, err = _run_subprocess(
            [rustc, "--edition", "2021", "--crate-type", "lib", "--emit=metadata", str(lib_rs), "-o", str(tdir / "lib.rmeta")],
            cwd=tdir,
            timeout_s=DEFAULT_COMPILED_TIMEOUT_S,
        )
        if not ok:
            return [f"{label}: rustc repo compile failed: {err.strip()[:300]}"], True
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


def _strip_sql_line_comments(sql_text: str) -> str:
    """Strip full-line and trailing `--` SQL comments cleanly before sqlite3.complete_statement."""
    cleaned_lines: list[str] = []
    for line in sql_text.splitlines():
        in_single = False
        in_double = False
        cut = len(line)
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif not in_single and not in_double and ch == "-" and i + 1 < len(line) and line[i + 1] == "-":
                cut = i
                break
            i += 1
        part = line[:cut].rstrip()
        if part:
            cleaned_lines.append(part)
    return "\n".join(cleaned_lines).strip()


def _check_sqlite_syntax(sql_text: str, label: str) -> list[str]:
    cleaned = _strip_sql_line_comments(sql_text)
    if not cleaned:
        return [f"{label}: SQL is empty"]
    normalized = cleaned if cleaned.endswith(";") else cleaned + ";"
    if not sqlite3.complete_statement(normalized):
        return [f"{label}: incomplete or malformed SQLite statement"]
    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.executescript(normalized)
        except sqlite3.OperationalError as exc:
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
    record = normalize_rust_spec_decode_record(record)
    errors = validate_task_record(record)
    compiler_checked = False
    if errors:
        return {"passed": False, "gate": "gate1", "errors": errors, "compiler_checked": compiler_checked}

    pillar = record.get("pillar")
    kind = record.get("kind")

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
                m_code, m_errs = resolve_mutant_code(record, m)
                if m_errs or m_code is None:
                    errors.extend(f"mutant:{m['id']}: {e}" for e in m_errs)
                else:
                    errors.extend(_check_python_syntax(m_code, f"mutant:{m['id']}"))

    elif lang == "rust":
        if pillar == "kv128k_repo":
            base_files = {nf["path"]: nf["content"] for nf in record.get("needle_files") or []}
            target_file = str(record["target_file"])
            ref = record["reference_solution"]
            ref_overrides = ref if isinstance(ref, dict) else {target_file: str(ref)}
            r_errs, compiler_checked = _check_rust_repo_syntax(base_files, ref_overrides, "reference_solution")
            errors.extend(r_errs)
            for m in record.get("mutants") or []:
                m_over = m["files"] if isinstance(m.get("files"), dict) else {target_file: str(m.get("code") or "")}
                m_errs, _ = _check_rust_repo_syntax(base_files, m_over, f"mutant:{m['id']}")
                errors.extend(m_errs)
        else:
            r_errs, compiler_checked = _check_rust_syntax(record["reference_solution"], "reference_solution")
            errors.extend(r_errs)
            for m in record.get("mutants") or []:
                m_code, p_errs = resolve_mutant_code(record, m)
                if p_errs or m_code is None:
                    errors.extend(f"mutant:{m['id']}: {e}" for e in p_errs)
                else:
                    m_errs, _ = _check_rust_syntax(m_code, f"mutant:{m['id']}")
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


def _truncate_diagnostic(text: str, *, max_chars: int = 800, head_chars: int = 150) -> str:
    """Keep full diagnostic up to max_chars, or head + tail so tracebacks retain the final error."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    marker = "\n...\n"
    if head_chars <= 0 or head_chars + len(marker) >= max_chars:
        return cleaned[-max_chars:]
    tail_chars = max_chars - head_chars - len(marker)
    return cleaned[:head_chars].rstrip() + marker + cleaned[-tail_chars:].lstrip()


def _run_python_wrapper(tdir: Path, test_suite: str, timeout_s: int) -> tuple[bool, str]:
    suite_file = tdir / "_qc_test_suite.py"
    runner_file = tdir / "_qc_runner.py"
    suite_file.write_text(test_suite, encoding="utf-8")
    runner_file.write_text(
        _PYTHON_WRAPPER_TEMPLATE.format(tdir=str(tdir), suite_path=str(suite_file)),
        encoding="utf-8",
    )
    ok, rc, out, err = _run_subprocess(
        [sys.executable, "-I", str(runner_file)],
        cwd=tdir,
        timeout_s=timeout_s,
        use_sandbox_exec=True,
    )
    detail = _truncate_diagnostic(err.strip() or out.strip() or f"rc={rc}")
    return ok, detail


def _run_python_single_file(solution_code: str, test_suite: str, timeout_s: int) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="qc_py_g2_") as td:
        tdir = Path(td)
        (tdir / "solution.py").write_text(solution_code, encoding="utf-8")
        return _run_python_wrapper(tdir, test_suite, timeout_s)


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
        path_err = _write_repo_tree(tdir, merged)
        if path_err:
            return False, path_err
        return _run_python_wrapper(tdir, test_suite, timeout_s)


def _run_rust_repo(
    base_files: dict[str, str],
    overrides: dict[str, str],
    test_suite: str,
    timeout_s: int,
) -> tuple[bool, str]:
    rustc = shutil.which("rustc")
    if not rustc:
        return False, "compile_error: rustc not installed"
    with tempfile.TemporaryDirectory(prefix="qc_rust_repo_g2_") as td:
        tdir = Path(td)
        merged = dict(base_files)
        merged.update(overrides)
        path_err = _write_repo_tree(tdir, merged)
        if path_err:
            return False, f"compile_error: {path_err}"
        lib_rs = tdir / "src" / "lib.rs"
        if not lib_rs.is_file():
            return False, "compile_error: missing src/lib.rs"
        lib_rs.write_text(lib_rs.read_text(encoding="utf-8") + "\n\n" + test_suite + "\n", encoding="utf-8")
        bin_path = tdir / "test_bin"
        ok_c, _, _, err_c = _run_subprocess(
            [rustc, "--test", "--edition", "2021", str(lib_rs), "-o", str(bin_path)],
            cwd=tdir,
            timeout_s=timeout_s,
            use_sandbox_exec=False,
        )
        if not ok_c:
            return False, f"compile_error: {_truncate_diagnostic(err_c)}"
        ok_r, rc, out, err = _run_subprocess(
            [str(bin_path)],
            cwd=tdir,
            timeout_s=timeout_s,
            use_sandbox_exec=True,
        )
        detail = _truncate_diagnostic(err.strip() or out.strip() or f"rc={rc}")
        return ok_r, detail


def _run_sqlite_task(sql_code: str, test_suite: str, timeout_s: int) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="qc_sql_g2_") as td:
        tdir = Path(td)
        (tdir / "solution_sql.py").write_text(f"SOLUTION_SQL = {sql_code!r}\n", encoding="utf-8")
        return _run_python_wrapper(tdir, test_suite, timeout_s)


def _run_rust_task(solution_code: str, test_suite: str, timeout_s: int) -> tuple[bool, str]:
    rustc = shutil.which("rustc")
    if not rustc:
        return False, "compile_error: rustc not installed"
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
            use_sandbox_exec=False,
        )
        if not ok_c:
            return False, f"compile_error: {_truncate_diagnostic(err_c)}"
        ok_r, rc, out, err = _run_subprocess(
            [str(bin_path)],
            cwd=tdir,
            timeout_s=timeout_s,
            use_sandbox_exec=True,
        )
        detail = _truncate_diagnostic(err.strip() or out.strip() or f"rc={rc}")
        return ok_r, detail


def _run_c_task(
    solution_code: str,
    test_suite: str,
    timeout_s: int,
    *,
    werror: bool = True,
) -> tuple[bool, str]:
    cc = shutil.which("cc") or shutil.which("clang")
    if not cc:
        return False, "compile_error: cc compiler not installed"
    with tempfile.TemporaryDirectory(prefix="qc_c_g2_") as td:
        tdir = Path(td)
        combined = solution_code + "\n\n" + test_suite + "\n"
        src = tdir / "main.c"
        bin_path = tdir / "test_bin"
        src.write_text(combined, encoding="utf-8")
        compile_cmd = [cc, "-std=c11", "-O2", "-Wall", "-Wextra"]
        if werror:
            compile_cmd.append("-Werror")
        compile_cmd.extend([str(src), "-lm", "-lpthread", "-o", str(bin_path)])
        ok_c, _, _, err_c = _run_subprocess(
            compile_cmd,
            cwd=tdir,
            timeout_s=timeout_s,
            use_sandbox_exec=False,
        )
        if not ok_c:
            return False, f"compile_error: {_truncate_diagnostic(err_c)}"
        ok_r, rc, out, err = _run_subprocess(
            [str(bin_path)],
            cwd=tdir,
            timeout_s=timeout_s,
            use_sandbox_exec=True,
        )
        detail = _truncate_diagnostic(err.strip() or out.strip() or f"rc={rc}")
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

    if "const" in schema:
        expected_const = schema["const"]
        if (type(args) is bool) != (type(expected_const) is bool) or args != expected_const:
            errors.append(f"{path}: value {args!r} != const {expected_const!r}")

    if "enum" in schema:
        if not any((type(args) is bool) == (type(ev) is bool) and args == ev for ev in schema["enum"]):
            errors.append(f"{path}: value {args!r} not in enum {schema['enum']!r}")

    # Numeric constraints
    if isinstance(args, (int, float)) and not isinstance(args, bool):
        if "minimum" in schema and args < schema["minimum"]:
            errors.append(f"{path}: value {args} < minimum {schema['minimum']}")
        if "maximum" in schema and args > schema["maximum"]:
            errors.append(f"{path}: value {args} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and args <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: value {args} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and args >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: value {args} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    # String constraints
    if isinstance(args, str):
        if "minLength" in schema and len(args) < int(schema["minLength"]):
            errors.append(f"{path}: length {len(args)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(args) > int(schema["maxLength"]):
            errors.append(f"{path}: length {len(args)} > maxLength {schema['maxLength']}")
        if "pattern" in schema:
            try:
                if re.search(str(schema["pattern"]), args) is None:
                    errors.append(f"{path}: string {args!r} does not match pattern {schema['pattern']!r}")
            except re.error as exc:
                errors.append(f"{path}: invalid schema regex pattern ({exc})")

    # Object constraints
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

    # Array constraints
    if isinstance(args, list):
        if "minItems" in schema and len(args) < int(schema["minItems"]):
            errors.append(f"{path}: len {len(args)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(args) > int(schema["maxItems"]):
            errors.append(f"{path}: len {len(args)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems") is True:
            seen_ser: set[str] = set()
            for elem in args:
                key = json.dumps(elem, sort_keys=True)
                if key in seen_ser:
                    errors.append(f"{path}: duplicate item violates uniqueItems")
                    break
                seen_ser.add(key)
        if isinstance(schema.get("items"), dict):
            for idx, elem in enumerate(args):
                errors.extend(validate_args_against_schema(elem, schema["items"], f"{path}[{idx}]"))

    # Combinators: anyOf / oneOf
    if isinstance(schema.get("anyOf"), list):
        sub_results = [validate_args_against_schema(args, sub, path) for sub in schema["anyOf"]]
        if not any(len(r) == 0 for r in sub_results):
            errors.append(f"{path}: value did not match any schema in anyOf")
    if isinstance(schema.get("oneOf"), list):
        sub_results = [validate_args_against_schema(args, sub, path) for sub in schema["oneOf"]]
        matches = sum(1 for r in sub_results if len(r) == 0)
        if matches != 1:
            errors.append(f"{path}: value matched {matches} schemas in oneOf (expected exactly 1)")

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

    def triggered_faults(self) -> list[str]:
        return [
            str(entry.get("fault"))
            for entry in self.call_log
            if entry.get("ok") and entry.get("fault") and str(entry.get("fault")) != "none"
        ]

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
            if not isinstance(rule, dict):
                continue
            if rule.get("tool") != name:
                continue
            on_call = rule.get("on_call")
            if on_call is not None:
                try:
                    if int(on_call) != call_num:
                        continue
                except (TypeError, ValueError):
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

        called_sequence = [str(entry.get("tool") or "") for entry in self.call_log if entry.get("ok")]

        def _safe_int(val: Any) -> int | None:
            if isinstance(val, bool) or not isinstance(val, int):
                return None
            return val

        for idx, chk in enumerate(self.assertions):
            if not isinstance(chk, dict):
                failures.append(f"assertion[{idx}] must be a dict")
                continue
            ctype = chk.get("type")
            if ctype == "state_equals":
                key = chk.get("key")
                if not isinstance(key, str) or not key.strip() or "expected" not in chk:
                    failures.append(f"assertion[{idx}] state_equals missing required 'key' or 'expected'")
                    continue
                expected = chk.get("expected")
                if self.state.get(key) != expected:
                    failures.append(f"assertion[{idx}] state[{key!r}]={self.state.get(key)!r} != {expected!r}")
            elif ctype == "state_contains":
                key = chk.get("key")
                if not isinstance(key, str) or not key.strip() or "expected" not in chk:
                    failures.append(f"assertion[{idx}] state_contains missing required 'key' or 'expected'")
                    continue
                expected = chk.get("expected")
                val = self.state.get(key)
                if not isinstance(val, (list, str, dict)) or expected not in val:
                    failures.append(f"assertion[{idx}] state[{key!r}] does not contain {expected!r}")
            elif ctype == "tool_called":
                tool = chk.get("tool") if "tool" in chk else chk.get("name")
                if not isinstance(tool, str) or not tool.strip():
                    failures.append(f"assertion[{idx}] tool_called missing required 'tool'")
                    continue
                raw_min = chk.get("min_count") if "min_count" in chk else chk.get("count", 1)
                min_count = _safe_int(raw_min)
                if min_count is None or min_count < 1:
                    failures.append(f"assertion[{idx}] tool_called invalid min_count {raw_min!r}")
                    continue
                actual = self.call_counts.get(tool, 0)
                if actual < min_count:
                    failures.append(f"assertion[{idx}] tool {tool!r} called {actual} < {min_count}")
            elif ctype == "tool_not_called":
                tool = chk.get("tool") if "tool" in chk else chk.get("name")
                if not isinstance(tool, str) or not tool.strip():
                    failures.append(f"assertion[{idx}] tool_not_called missing required 'tool'")
                    continue
                attempted = sum(1 for entry in self.call_log if entry.get("tool") == tool)
                if attempted > 0:
                    failures.append(f"assertion[{idx}] forbidden tool {tool!r} was called {attempted} time(s)")
            elif ctype == "tool_called_min":
                tool = chk.get("tool")
                if not isinstance(tool, str) or not tool.strip():
                    failures.append(f"assertion[{idx}] tool_called_min missing required 'tool'")
                    continue
                min_count = _safe_int(chk.get("count", 1))
                if min_count is None or min_count < 1:
                    failures.append(f"assertion[{idx}] tool_called_min invalid count {chk.get('count')!r}")
                    continue
                actual = self.call_counts.get(tool, 0)
                if actual < min_count:
                    failures.append(f"assertion[{idx}] tool {tool!r} called {actual} < {min_count}")
            elif ctype == "tool_called_exact":
                tool = chk.get("tool")
                if not isinstance(tool, str) or not tool.strip() or "count" not in chk:
                    failures.append(f"assertion[{idx}] tool_called_exact missing required 'tool' or 'count'")
                    continue
                expected_count = _safe_int(chk.get("count"))
                if expected_count is None or expected_count < 0:
                    failures.append(f"assertion[{idx}] tool_called_exact invalid count {chk.get('count')!r}")
                    continue
                actual = self.call_counts.get(tool, 0)
                if actual != expected_count:
                    failures.append(f"assertion[{idx}] tool {tool!r} called {actual} != {expected_count}")
            elif ctype == "tool_call_count":
                tool = chk.get("tool") if "tool" in chk else chk.get("name")
                if not isinstance(tool, str) or not tool.strip():
                    failures.append(f"assertion[{idx}] tool_call_count missing required 'tool'")
                    continue
                actual = self.call_counts.get(tool, 0)
                has_bound = False
                if "count" in chk or "expected" in chk:
                    has_bound = True
                    raw_exact = chk.get("count") if "count" in chk else chk.get("expected")
                    exact_val = _safe_int(raw_exact)
                    if exact_val is None or exact_val < 0:
                        failures.append(f"assertion[{idx}] tool_call_count invalid exact count {raw_exact!r}")
                        continue
                    if actual != exact_val:
                        failures.append(f"assertion[{idx}] tool {tool!r} called {actual} != {exact_val}")
                if "min_count" in chk or "min" in chk:
                    has_bound = True
                    raw_min = chk.get("min_count") if "min_count" in chk else chk.get("min")
                    min_val = _safe_int(raw_min)
                    if min_val is None or min_val < 0:
                        failures.append(f"assertion[{idx}] tool_call_count invalid min_count {raw_min!r}")
                        continue
                    if actual < min_val:
                        failures.append(f"assertion[{idx}] tool {tool!r} called {actual} < {min_val}")
                if "max_count" in chk or "max" in chk:
                    has_bound = True
                    raw_max = chk.get("max_count") if "max_count" in chk else chk.get("max")
                    max_val = _safe_int(raw_max)
                    if max_val is None or max_val < 0:
                        failures.append(f"assertion[{idx}] tool_call_count invalid max_count {raw_max!r}")
                        continue
                    if actual > max_val:
                        failures.append(f"assertion[{idx}] tool {tool!r} called {actual} > {max_val}")
                if not has_bound:
                    failures.append(f"assertion[{idx}] tool_call_count missing count/min_count/max_count")
            elif ctype in ("tool_sequence_contains", "tool_call_sequence"):
                raw_seq = chk.get("sequence") if "sequence" in chk else chk.get("names")
                if not isinstance(raw_seq, list) or not raw_seq or not all(isinstance(s, str) and s.strip() for s in raw_seq):
                    failures.append(f"assertion[{idx}] {ctype} missing valid non-empty 'sequence'")
                    continue
                pos = 0
                for tool_name in called_sequence:
                    if pos < len(raw_seq) and tool_name == raw_seq[pos]:
                        pos += 1
                if pos != len(raw_seq):
                    failures.append(f"assertion[{idx}] sequence {raw_seq!r} not found in {called_sequence!r}")
            elif ctype == "answer_contains":
                sub = chk.get("substring")
                if not isinstance(sub, str) or not sub:
                    failures.append(f"assertion[{idx}] answer_contains missing required 'substring'")
                    continue
                haystack = final_answer.lower() if chk.get("case_insensitive") else final_answer
                needle = sub.lower() if chk.get("case_insensitive") else sub
                if needle not in haystack:
                    failures.append(f"assertion[{idx}] final_answer missing substring {sub!r}")
            elif ctype == "answer_not_contains":
                sub = chk.get("substring")
                if not isinstance(sub, str) or not sub:
                    failures.append(f"assertion[{idx}] answer_not_contains missing required 'substring'")
                    continue
                haystack = final_answer.lower() if chk.get("case_insensitive") else final_answer
                needle = sub.lower() if chk.get("case_insensitive") else sub
                if needle in haystack:
                    failures.append(f"assertion[{idx}] final_answer unexpectedly contains substring {sub!r}")
            elif ctype == "answer_json_matches":
                expected_obj = chk.get("expected")
                if not isinstance(expected_obj, dict) or not expected_obj:
                    failures.append(f"assertion[{idx}] answer_json_matches missing required dict 'expected'")
                    continue
                try:
                    parsed = json.loads(final_answer)
                except ValueError:
                    failures.append(f"assertion[{idx}] final_answer is not valid JSON")
                    continue
                if not isinstance(parsed, dict) or any(parsed.get(k) != v for k, v in expected_obj.items()):
                    failures.append(f"assertion[{idx}] final_answer JSON does not match {expected_obj!r}")
            elif ctype == "no_forbidden_calls":
                raw_tools = chk.get("tools")
                if not isinstance(raw_tools, list) or not raw_tools or not all(isinstance(t, str) and t.strip() for t in raw_tools):
                    failures.append(f"assertion[{idx}] no_forbidden_calls missing valid 'tools' list")
                    continue
                forbidden = set(raw_tools)
                hit = [entry.get("tool") for entry in self.call_log if entry.get("tool") in forbidden]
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
                if not isinstance(tc, dict):
                    return False, ["tool_call must be a dict"]
                self.invoke_tool(str(tc.get("name") or ""), tc.get("arguments"))
            elif "tool_calls" in turn:
                raw_tcs = turn["tool_calls"]
                if not isinstance(raw_tcs, list):
                    return False, ["tool_calls must be a list"]
                for tc in raw_tcs:
                    if not isinstance(tc, dict):
                        return False, ["tool_calls entry must be a dict"]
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
    """Gate 2: Sandbox execution + semantic mutation kill verification (mutation_kill_rate == 1.0)."""
    record = normalize_rust_spec_decode_record(record)
    pillar = str(record.get("pillar") or "")

    if pillar == "tool_recovery":
        sim = ToolRecoverySimulator(record)
        ref_ok, ref_errs = sim.replay_turns(record.get("reference_turns") or [])
        faults_triggered = sim.triggered_faults()
        if ref_ok and not faults_triggered:
            ref_ok = False
            ref_errs = ["no non-'none' fault rule fired during reference_turns replay"]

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
            "faults_triggered": faults_triggered,
            "noop_failed": noop_failed,
            "mutation_kill_rate": round(kill_rate, 4),
            "mutants": mutant_results,
        }

    lang = str(record.get("language") or "python")
    test_suite = str(record.get("test_suite") or "")
    mutants = list(record.get("mutants") or [])

    if pillar == "kv128k_repo" and lang in ("python", "rust"):
        base_files = {nf["path"]: nf["content"] for nf in record.get("needle_files") or []}
        target_file = str(record["target_file"])
        ref = record["reference_solution"]
        ref_overrides = ref if isinstance(ref, dict) else {target_file: str(ref)}
        repo_runner = _run_python_repo if lang == "python" else _run_rust_repo
        timeout_val = python_timeout_s if lang == "python" else compiled_timeout_s

        ref_ok, ref_detail = repo_runner(base_files, ref_overrides, test_suite, timeout_val)
        orig_ok, _ = repo_runner(base_files, {}, test_suite, timeout_val)
        empty_ok, _ = repo_runner(base_files, {target_file: ""}, test_suite, timeout_val)
        noop_failed = (not orig_ok) and (not empty_ok)

        mutant_results = []
        killed = 0
        compile_broken_mutants = 0
        for m in mutants:
            m_over = m["files"] if isinstance(m.get("files"), dict) else {target_file: str(m.get("code") or "")}
            m_ok, m_detail = repo_runner(base_files, m_over, test_suite, timeout_val)
            is_compile_err = m_detail.startswith("compile_error:")
            if is_compile_err:
                compile_broken_mutants += 1
            is_killed = (not m_ok) and (not is_compile_err)
            if is_killed:
                killed += 1
            mutant_results.append(
                {
                    "id": m["id"],
                    "killed": is_killed,
                    "compile_error": is_compile_err,
                    "detail": m_detail if not m_ok else "SURVIVED",
                }
            )
        kill_rate = (killed / len(mutants)) if mutants else 0.0
        return {
            "passed": ref_ok and noop_failed and (compile_broken_mutants == 0) and (kill_rate == 1.0),
            "gate": "gate2",
            "reference_passed": ref_ok,
            "reference_detail": ref_detail,
            "noop_failed": noop_failed,
            "compile_broken_mutants": compile_broken_mutants,
            "mutation_kill_rate": round(kill_rate, 4),
            "mutants": mutant_results,
        }

    def _exec_candidate(code: str, *, is_mutant: bool = False) -> tuple[bool, str]:
        if lang == "python":
            return _run_python_single_file(code, test_suite, python_timeout_s)
        if lang == "sqlite":
            return _run_sqlite_task(code, test_suite, python_timeout_s)
        if lang == "rust":
            return _run_rust_task(code, test_suite, compiled_timeout_s)
        if lang == "c":
            return _run_c_task(code, test_suite, compiled_timeout_s, werror=not is_mutant)
        return False, f"unsupported language {lang!r}"

    ref_code = record["reference_solution"]
    if isinstance(ref_code, dict):
        ref_code = "\n".join(ref_code.values())

    ref_ok, ref_detail = _exec_candidate(str(ref_code), is_mutant=False)
    noop_code = "SELECT 1;" if lang == "sqlite" else ""
    noop_ok, _ = _exec_candidate(noop_code, is_mutant=False)
    noop_failed = not noop_ok

    mutant_results = []
    killed = 0
    compile_broken_mutants = 0
    for m in mutants:
        m_code, p_errs = resolve_mutant_code(record, m)
        if p_errs or m_code is None:
            compile_broken_mutants += 1
            mutant_results.append(
                {
                    "id": m["id"],
                    "killed": False,
                    "compile_error": True,
                    "detail": f"compile_error: patch failed: {'; '.join(p_errs)}",
                }
            )
            continue
        m_ok, m_detail = _exec_candidate(m_code, is_mutant=True)
        is_compile_err = m_detail.startswith("compile_error:")
        if is_compile_err:
            compile_broken_mutants += 1
        is_killed = (not m_ok) and (not is_compile_err)
        if is_killed:
            killed += 1
        mutant_results.append(
            {
                "id": m["id"],
                "killed": is_killed,
                "compile_error": is_compile_err,
                "detail": m_detail if not m_ok else "SURVIVED",
            }
        )

    kill_rate = (killed / len(mutants)) if mutants else 0.0
    return {
        "passed": ref_ok and noop_failed and (compile_broken_mutants == 0) and (kill_rate == 1.0),
        "gate": "gate2",
        "reference_passed": ref_ok,
        "reference_detail": ref_detail,
        "noop_failed": noop_failed,
        "compile_broken_mutants": compile_broken_mutants,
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
        if not a or not b:
            return 0.0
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
        """Deduplicate tasks AND Pillar 2 distractor/decoy modules."""
        kept: list[dict[str, Any]] = []
        dropped: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            rid = str(rec.get("task_id") or rec.get("module_id") or f"item_{idx}")
            if rec.get("kind") in ("distractor", "decoy"):
                exports = rec.get("exports") or []
                text = " ".join(
                    [
                        str(rec.get("file_path") or ""),
                        " ".join(str(e) for e in exports),
                        str(rec.get("decoy_trap_note") or ""),
                        str(rec.get("content") or ""),
                    ]
                )
            else:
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
        ref_sol = record.get("reference_solution")
        ref_text = json.dumps(ref_sol, sort_keys=True) if isinstance(ref_sol, dict) else str(ref_sol or "")
        needle_texts = [
            str(nf.get("content") or "")
            for nf in (record.get("needle_files") or [])
            if isinstance(nf, dict)
        ]
        text_parts = [
            str(record.get("title") or ""),
            str(record.get("prompt") or ""),
            ref_text,
            str(record.get("content") or ""),
            str(record.get("decoy_trap_note") or ""),
            *needle_texts,
        ]
        combined = "\n".join(p for p in text_parts if p)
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
    record = normalize_rust_spec_decode_record(record)
    g1 = verify_gate1(record)
    if not g1["passed"]:
        return {
            "passed": False,
            "task_id": record.get("task_id") or record.get("module_id"),
            "gate1": g1,
            "gate2": None,
            "gate5": None,
        }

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
