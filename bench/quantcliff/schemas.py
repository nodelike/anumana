"""Strict schema definitions and validators for all 4 QuantCliff-128K pillars, QA critic, and Parquet rows."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .config import (
    EVAL_ONLY_CANARY,
    EVAL_ONLY_FLAG,
    EVAL_ONLY_LICENSE_NOTICE,
    KV128K_BUCKETS,
    KV128K_NEEDLE_DEPTHS,
)

EM_DASH = "\u2014"

VALID_PILLARS = ("precision_code", "kv128k_repo", "tool_recovery", "spec_decode_suite")
VALID_DIFFICULTIES = ("medium", "hard", "extreme")
VALID_PRECISION_LANGUAGES = ("python", "rust", "sqlite", "c")
VALID_REPO_LANGUAGES = ("python", "rust")
VALID_SPEC_LANGUAGES = ("python", "rust")
VALID_TOOL_SUBTIERS = ("stateful_trap", "strict_schema")
VALID_TOOL_ASSERTION_TYPES = (
    "state_equals",
    "state_contains",
    "tool_called",
    "tool_not_called",
    "tool_called_min",
    "tool_called_exact",
    "tool_call_count",
    "tool_call_sequence",
    "tool_sequence_contains",
    "answer_contains",
    "answer_not_contains",
    "answer_json_matches",
    "no_forbidden_calls",
    "no_schema_errors",
)
VALID_JSON_SCHEMA_TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")

TOOL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$")
SAFE_REL_PATH_RE = re.compile(r"^[a-zA-Z0-9_./-]+$")

_RUST_CFG_TEST_ATTR_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_RUST_MOD_HEADER_RE = re.compile(r"(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\s*\{")
_RUST_FN_HEADER_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+[A-Za-z_][A-Za-z0-9_]*"
)


def _skip_rust_ws_and_comments(code: str, pos: int) -> int:
    """Advance past Rust whitespace, // line comments, and nested /* ... */ block comments."""
    n = len(code)
    while pos < n:
        ch = code[pos]
        if ch.isspace():
            pos += 1
            continue
        if ch == "/" and pos + 1 < n and code[pos + 1] == "/":
            nl = code.find("\n", pos + 2)
            pos = n if nl == -1 else nl + 1
            continue
        if ch == "/" and pos + 1 < n and code[pos + 1] == "*":
            depth = 1
            pos += 2
            while pos < n and depth > 0:
                if code[pos] == "/" and pos + 1 < n and code[pos + 1] == "*":
                    depth += 1
                    pos += 2
                elif code[pos] == "*" and pos + 1 < n and code[pos + 1] == "/":
                    depth -= 1
                    pos += 2
                else:
                    pos += 1
            continue
        break
    return pos


def _advance_rust_non_code(code: str, pos: int) -> int:
    """If pos starts a Rust comment, string, raw string, or char literal, return index after it; else pos."""
    n = len(code)
    if pos >= n:
        return pos
    ch = code[pos]

    # Line comment
    if ch == "/" and pos + 1 < n and code[pos + 1] == "/":
        nl = code.find("\n", pos + 2)
        return n if nl == -1 else nl + 1

    # Nested block comment
    if ch == "/" and pos + 1 < n and code[pos + 1] == "*":
        depth = 1
        cur = pos + 2
        while cur < n and depth > 0:
            if code[cur] == "/" and cur + 1 < n and code[cur + 1] == "*":
                depth += 1
                cur += 2
            elif code[cur] == "*" and cur + 1 < n and code[cur + 1] == "/":
                depth -= 1
                cur += 2
            else:
                cur += 1
        return cur

    prev_is_ident = pos > 0 and (code[pos - 1].isalnum() or code[pos - 1] == "_")

    # Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
    if not prev_is_ident and (
        ch == "r" or (ch in ("b", "c") and pos + 1 < n and code[pos + 1] == "r")
    ):
        q = pos + (1 if ch == "r" else 2)
        hashes = 0
        while q + hashes < n and code[q + hashes] == "#":
            hashes += 1
        if q + hashes < n and code[q + hashes] == '"':
            delim = '"' + ("#" * hashes)
            end = code.find(delim, q + hashes + 1)
            return n if end == -1 else end + len(delim)

    # Normal, byte, or C string literals: "...", b"...", c"..."
    if ch == '"' or (not prev_is_ident and ch in ("b", "c") and pos + 1 < n and code[pos + 1] == '"'):
        cur = pos + (1 if ch == '"' else 2)
        while cur < n:
            if code[cur] == "\\":
                cur += 2
            elif code[cur] == '"':
                return cur + 1
            else:
                cur += 1
        return n

    # Char or byte-char literals (avoiding Rust lifetimes like 'a or 'static)
    if ch == "'" or (not prev_is_ident and ch == "b" and pos + 1 < n and code[pos + 1] == "'"):
        s = pos + (1 if ch == "'" else 2)
        if s < n and code[s] == "\\":
            cur = s + 2
            limit = min(n, s + 16)
            while cur < limit and code[cur] != "\n":
                if code[cur] == "'":
                    return cur + 1
                cur += 1
        elif s + 1 < n and code[s] not in ("\n", "'") and code[s + 1] == "'":
            return s + 2

    return pos


def _scan_rust_balanced(code: str, open_pos: int, open_ch: str, close_ch: str) -> int | None:
    """Scan from open_pos (pointing at open_ch) to the index right after the matching close_ch."""
    n = len(code)
    if open_pos >= n or code[open_pos] != open_ch:
        return None
    depth = 0
    pos = open_pos
    while pos < n:
        nxt = _advance_rust_non_code(code, pos)
        if nxt != pos:
            pos = nxt
            continue
        ch = code[pos]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    return None


def _find_rust_cfg_test_blocks(code: str) -> list[tuple[int, int]]:
    """Return top-level (start, end) character spans of #[cfg(test)] mod/fn blocks in Rust code."""
    n = len(code)
    blocks: list[tuple[int, int]] = []
    pos = 0
    brace_depth = 0

    while pos < n:
        nxt = _advance_rust_non_code(code, pos)
        if nxt != pos:
            pos = nxt
            continue

        ch = code[pos]
        if brace_depth == 0 and ch == "#" and pos + 1 < n and code[pos + 1] == "[":
            # Scan a contiguous run of top-level outer attributes #[...]
            attr_start = pos
            # Include leading indentation on the same line if only spaces/tabs precede it
            line_start = code.rfind("\n", 0, attr_start) + 1
            if code[line_start:attr_start].strip(" \t") == "":
                attr_start = line_start

            cur = pos
            has_cfg_test = False
            while cur < n and code[cur] == "#" and cur + 1 < n and code[cur + 1] == "[":
                bracket_end = _scan_rust_balanced(code, cur + 1, "[", "]")
                if bracket_end is None:
                    break
                attr_text = code[cur:bracket_end]
                if _RUST_CFG_TEST_ATTR_RE.fullmatch(attr_text):
                    has_cfg_test = True
                cur = _skip_rust_ws_and_comments(code, bracket_end)

            if has_cfg_test:
                open_brace: int | None = None
                m_mod = _RUST_MOD_HEADER_RE.match(code, cur)
                if m_mod:
                    open_brace = m_mod.end() - 1
                else:
                    m_fn = _RUST_FN_HEADER_RE.match(code, cur)
                    if m_fn:
                        scan = m_fn.end()
                        while scan < n:
                            n2 = _advance_rust_non_code(code, scan)
                            if n2 != scan:
                                scan = n2
                                continue
                            if code[scan] == "{":
                                open_brace = scan
                                break
                            if code[scan] == ";":
                                break
                            scan += 1

                if open_brace is not None:
                    block_end = _scan_rust_balanced(code, open_brace, "{", "}")
                    if block_end is not None:
                        blocks.append((attr_start, block_end))
                        pos = block_end
                        continue

            pos = cur if cur > pos else pos + 1
            continue

        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        pos += 1

    return blocks


def _strip_rust_spans(code: str, spans: list[tuple[int, int]]) -> str:
    """Remove non-overlapping character spans from Rust code while preserving non-test lines verbatim."""
    if not spans:
        return code
    parts: list[str] = []
    cursor = 0
    n = len(code)
    for start, end in spans:
        parts.append(code[cursor:start])
        # Consume a single trailing newline directly following the removed block
        if end < n and code[end] == "\r":
            end += 1
        if end < n and code[end] == "\n":
            end += 1
        cursor = end
    parts.append(code[cursor:])
    joined = "".join(parts).rstrip()
    return (joined + "\n") if joined else ""


def strip_rust_cfg_test_blocks(code: str) -> str:
    """Strip all top-level #[cfg(test)] mod/fn blocks from a Rust source string."""
    blocks = _find_rust_cfg_test_blocks(code)
    if not blocks:
        return code
    stripped = _strip_rust_spans(code, blocks)
    return stripped if stripped.strip() else code


def normalize_rust_spec_decode_record(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize Rust spec_decode_suite records containing inline #[cfg(test)] blocks.

    1. If test_suite is empty/whitespace and reference_solution ends with trailing #[cfg(test)]
       block(s), extract the trailing test block(s) into test_suite and remove them from
       reference_solution while keeping all non-test code (and mutant patch targets) intact.
    2. If test_suite is non-empty and reference_solution (or direct-code mutants) also embeds
       #[cfg(test)] block(s), strip the duplicate #[cfg(test)] block(s) cleanly so appending
       test_suite does not trigger E0428 duplicate module/test definitions.
    """
    if not isinstance(record, dict):
        return record
    if record.get("pillar") != "spec_decode_suite" or record.get("language") != "rust":
        return record
    ref = record.get("reference_solution")
    if not isinstance(ref, str) or not ref.strip():
        return record

    raw_ts = record.get("test_suite")
    ts_str = raw_ts if isinstance(raw_ts, str) else ""
    has_test_suite = bool(ts_str.strip())

    ref_blocks = _find_rust_cfg_test_blocks(ref)
    new_ref = ref
    new_ts = ts_str
    changed = False

    if not has_test_suite:
        if ref_blocks:
            # Verify the last #[cfg(test)] block is trailing (only whitespace/comments after it)
            after_last = ref[ref_blocks[-1][1] :]
            if _skip_rust_ws_and_comments(after_last, 0) == len(after_last):
                first_tail_idx = len(ref_blocks) - 1
                while first_tail_idx > 0:
                    gap = ref[ref_blocks[first_tail_idx - 1][1] : ref_blocks[first_tail_idx][0]]
                    if _skip_rust_ws_and_comments(gap, 0) == len(gap):
                        first_tail_idx -= 1
                    else:
                        break
                tail_start = ref_blocks[first_tail_idx][0]
                prefix = ref[:tail_start]
                extracted = ref[tail_start:].strip()
                if prefix.strip() and extracted:
                    new_ref = prefix.rstrip() + "\n"
                    new_ts = extracted + "\n"
                    has_test_suite = True
                    changed = True
    else:
        if ref_blocks:
            stripped_ref = _strip_rust_spans(ref, ref_blocks)
            if stripped_ref.strip():
                new_ref = stripped_ref
                changed = True

    # Also strip duplicate inline #[cfg(test)] blocks from any direct-code mutants
    new_mutants: list[Any] | None = None
    if has_test_suite and isinstance(record.get("mutants"), list):
        mutants_changed = False
        copied_mutants: list[Any] = []
        for m in record["mutants"]:
            if isinstance(m, dict) and isinstance(m.get("code"), str) and m["code"].strip():
                m_blocks = _find_rust_cfg_test_blocks(m["code"])
                if m_blocks:
                    cleaned_m = _strip_rust_spans(m["code"], m_blocks)
                    if cleaned_m.strip():
                        m_copy = dict(m)
                        m_copy["code"] = cleaned_m
                        copied_mutants.append(m_copy)
                        mutants_changed = True
                        continue
            copied_mutants.append(m)
        if mutants_changed:
            new_mutants = copied_mutants
            changed = True

    if not changed:
        return record

    out = dict(record)
    out["reference_solution"] = new_ref
    out["test_suite"] = new_ts
    if new_mutants is not None:
        out["mutants"] = new_mutants
    return out


@dataclass(frozen=True)
class ParquetFieldSpec:
    name: str
    arrow_type: str
    nullable: bool = False
    description: str = ""


# Final HF Dataset Viewer + PrimeIntellect/verifiers compatible Apache Parquet schema
QUANTCLIFF_PARQUET_SCHEMA: tuple[ParquetFieldSpec, ...] = (
    ParquetFieldSpec("task_id", "string", False, "Unique deterministic task identifier"),
    ParquetFieldSpec("split", "string", False, "Dataset split: full or lite_300"),
    ParquetFieldSpec("pillar", "string", False, "Benchmark pillar"),
    ParquetFieldSpec("subtier", "string", False, "Workload subtier"),
    ParquetFieldSpec("language", "string", False, "Primary programming or environment language"),
    ParquetFieldSpec("domain", "string", False, "Problem domain slug"),
    ParquetFieldSpec("difficulty", "string", False, "Difficulty tier: medium, hard, extreme"),
    ParquetFieldSpec("title", "string", False, "Short problem title"),
    ParquetFieldSpec("prompt", "string", False, "Evaluation prompt presented to the model under test"),
    ParquetFieldSpec("starter_code", "string", False, "Optional starter code or buggy repository context"),
    ParquetFieldSpec("reference_solution", "string", False, "Verified hidden reference solution (code or JSON map)"),
    ParquetFieldSpec("test_suite", "string", False, "Hidden executable test suite or replay spec"),
    ParquetFieldSpec("mutants_json", "string", False, "JSON array of verified failing buggy mutants or negative trajectories"),
    ParquetFieldSpec("tools_json", "string", False, "JSON array of OpenAI tool definitions for tool_recovery"),
    ParquetFieldSpec("env_spec_json", "string", False, "JSON deterministic mock environment and assertions"),
    ParquetFieldSpec("context_bucket_tokens", "int64", False, "Target context bucket tokens (0 if non-kv128k)"),
    ParquetFieldSpec("measured_prompt_tokens", "int64", False, "Measured prompt token count"),
    ParquetFieldSpec("tokenizer_name", "string", False, "Tokenizer identifier used to measure prompt length"),
    ParquetFieldSpec("needle_depth", "float64", False, "Normalized needle depth in [0.10, 0.90], or -1.0 if N/A"),
    ParquetFieldSpec("target_output_tokens", "int64", False, "Expected output token length for long-output tasks"),
    ParquetFieldSpec("mutation_kill_rate", "float64", False, "Verified fraction of buggy mutants killed (must be 1.0)"),
    ParquetFieldSpec("qa_score", "float64", False, "Haiku QA critic composite score in [0.0, 5.0]"),
    ParquetFieldSpec("source_model", "string", False, "Pinned generator model ID"),
    ParquetFieldSpec("eval_only", "bool", False, "Must always be true"),
    ParquetFieldSpec("canary", "string", False, "Must always equal QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612"),
    ParquetFieldSpec("license_notice", "string", False, "Explicit eval-only AUP compliance notice"),
    ParquetFieldSpec("metadata_json", "string", False, "Additional structured provenance JSON"),
)


def _walk_strings(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        found.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                found.append(k)
            found.extend(_walk_strings(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_walk_strings(item))
    return found


def check_no_em_dash(obj: Any) -> list[str]:
    """Return errors if any string field contains a forbidden em dash."""
    for s in _walk_strings(obj):
        if EM_DASH in s:
            return ["contains forbidden em dash (U+2014)"]
    return []


def check_eval_only_compliance(record: dict[str, Any]) -> list[str]:
    """Ensure eval_only: true and exact canary are present."""
    errors: list[str] = []
    if record.get("eval_only") is not True:
        errors.append("eval_only must be boolean true")
    if record.get("canary") != EVAL_ONLY_CANARY:
        errors.append(f"canary must equal {EVAL_ONLY_CANARY!r}")
    return errors


def _require_nonempty_str(record: dict[str, Any], key: str, errors: list[str]) -> str:
    val = record.get(key)
    if not isinstance(val, str) or not val.strip():
        errors.append(f"{key} must be a non-empty string")
        return ""
    return val


def validate_json_schema_node(schema: Any, path: str = "parameters") -> list[str]:
    """Validate Draft 2020-12 structural validity for OpenAI tool JSON Schema nodes."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return [f"{path}: JSON schema must be an object"]

    stype = schema.get("type")
    if stype is not None:
        if isinstance(stype, str):
            if stype not in VALID_JSON_SCHEMA_TYPES:
                errors.append(f"{path}.type: invalid JSON Schema type {stype!r}")
        elif isinstance(stype, list):
            if not stype or not all(isinstance(t, str) and t in VALID_JSON_SCHEMA_TYPES for t in stype):
                errors.append(f"{path}.type: union types must be valid JSON Schema type names")
        else:
            errors.append(f"{path}.type: must be string or list of strings")

    if stype == "object" or "properties" in schema:
        props = schema.get("properties")
        if props is not None:
            if not isinstance(props, dict):
                errors.append(f"{path}.properties: must be an object")
            else:
                for pname, pschema in props.items():
                    if not isinstance(pname, str) or not pname:
                        errors.append(f"{path}.properties: property names must be non-empty strings")
                        continue
                    errors.extend(validate_json_schema_node(pschema, f"{path}.properties.{pname}"))
        req = schema.get("required")
        if req is not None:
            if not isinstance(req, list) or not all(isinstance(r, str) and r for r in req):
                errors.append(f"{path}.required: must be a list of non-empty strings")
            elif isinstance(props, dict):
                unknown_req = [r for r in req if r not in props]
                if unknown_req:
                    errors.append(f"{path}.required: references undefined properties {unknown_req}")

    if stype == "array" or "items" in schema:
        items = schema.get("items")
        if items is not None:
            errors.extend(validate_json_schema_node(items, f"{path}.items"))

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            errors.append(f"{path}.enum: must be a non-empty list")

    if "additionalProperties" in schema:
        ap = schema["additionalProperties"]
        if not isinstance(ap, (bool, dict)):
            errors.append(f"{path}.additionalProperties: must be bool or schema object")
        elif isinstance(ap, dict):
            errors.extend(validate_json_schema_node(ap, f"{path}.additionalProperties"))

    for comb in ("oneOf", "anyOf"):
        if comb in schema:
            subschemas = schema[comb]
            if not isinstance(subschemas, list) or not subschemas:
                errors.append(f"{path}.{comb}: must be a non-empty list of schemas")
            else:
                for i, sub in enumerate(subschemas):
                    errors.extend(validate_json_schema_node(sub, f"{path}.{comb}[{i}]"))

    return errors


def validate_openai_tool_spec(tool: Any, idx: int) -> list[str]:
    errors: list[str] = []
    prefix = f"tools[{idx}]"
    if not isinstance(tool, dict):
        return [f"{prefix}: tool spec must be an object"]
    if tool.get("type") != "function":
        errors.append(f"{prefix}.type: must be 'function'")
    fn = tool.get("function")
    if not isinstance(fn, dict):
        errors.append(f"{prefix}.function: must be an object")
        return errors
    name = fn.get("name")
    if not isinstance(name, str) or not TOOL_NAME_RE.fullmatch(name):
        errors.append(f"{prefix}.function.name: invalid tool name {name!r}")
    desc = fn.get("description")
    if not isinstance(desc, str) or not desc.strip():
        errors.append(f"{prefix}.function.description: must be a non-empty string")
    params = fn.get("parameters")
    if not isinstance(params, dict) or params.get("type") != "object":
        errors.append(f"{prefix}.function.parameters: must be a JSON Schema object with type='object'")
    else:
        errors.extend(validate_json_schema_node(params, f"{prefix}.function.parameters"))
    return errors


def _validate_safe_rel_path(path: Any, label: str) -> list[str]:
    if not isinstance(path, str) or not path.strip():
        return [f"{label}: path must be a non-empty string"]
    parts = path.split("/")
    if path.startswith("/") or ".." in parts or "." in parts or "" in parts or not SAFE_REL_PATH_RE.fullmatch(path):
        return [f"{label}: unsafe relative path {path!r}"]
    return []


def apply_mutant_patches(base_code: str, patches: list[dict[str, Any]]) -> tuple[str | None, list[str]]:
    """Apply compact find/replace patches to base_code, requiring each `find` to match uniquely."""
    if not isinstance(patches, list) or not patches:
        return None, ["patches must be a non-empty list"]
    out = base_code
    errors: list[str] = []
    for idx, p in enumerate(patches):
        if not isinstance(p, dict):
            errors.append(f"patches[{idx}] must be an object")
            continue
        find_s = p.get("find")
        repl_s = p.get("replace")
        if not isinstance(find_s, str) or not find_s:
            errors.append(f"patches[{idx}].find must be a non-empty string")
            continue
        if not isinstance(repl_s, str):
            errors.append(f"patches[{idx}].replace must be a string")
            continue
        if find_s == repl_s:
            errors.append(f"patches[{idx}] is a no-op (find == replace)")
            continue
        occurrences = out.count(find_s)
        if occurrences == 0:
            errors.append(f"patches[{idx}].find not found in reference_solution")
            continue
        if occurrences > 1:
            errors.append(f"patches[{idx}].find matched {occurrences} times (must be unique)")
            continue
        out = out.replace(find_s, repl_s, 1)
    if errors:
        return None, errors
    return out, []


def _validate_mutants(
    mutants: Any,
    *,
    min_count: int = 2,
    allow_files_dict: bool = False,
    allow_patches: bool = False,
    required_target_file: str | None = None,
    reference_for_patches: str | None = None,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(mutants, list) or len(mutants) < min_count:
        return [f"mutants must be a list with at least {min_count} entries"]
    seen_ids: set[str] = set()
    for idx, m in enumerate(mutants):
        if not isinstance(m, dict):
            errors.append(f"mutants[{idx}] must be an object")
            continue
        mid = m.get("id")
        if not isinstance(mid, str) or not mid.strip():
            errors.append(f"mutants[{idx}].id must be a non-empty string")
        elif mid in seen_ids:
            errors.append(f"mutants[{idx}].id duplicate {mid!r}")
        else:
            seen_ids.add(mid)
        if not isinstance(m.get("bug_description"), str) or not m["bug_description"].strip():
            errors.append(f"mutants[{idx}].bug_description must be a non-empty string")

        has_code = isinstance(m.get("code"), str) and bool(m["code"].strip())
        has_files = (
            allow_files_dict
            and isinstance(m.get("files"), dict)
            and bool(m["files"])
            and all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in m["files"].items())
        )
        has_patches = allow_patches and isinstance(m.get("patches"), list) and bool(m["patches"])

        if has_files:
            for fpath in m["files"]:
                errors.extend(_validate_safe_rel_path(fpath, f"mutants[{idx}].files[{fpath!r}]"))
            if required_target_file and set(m["files"].keys()) != {required_target_file}:
                errors.append(
                    f"mutants[{idx}].files must strictly patch only target_file {required_target_file!r}, "
                    f"got {sorted(m['files'].keys())}"
                )

        if has_patches and reference_for_patches is not None:
            _, p_errs = apply_mutant_patches(reference_for_patches, m["patches"])
            errors.extend(f"mutants[{idx}]: {e}" for e in p_errs)

        if not (has_code or has_files or has_patches):
            allowed = ["'code'"]
            if allow_files_dict:
                allowed.append("'files'")
            if allow_patches:
                allowed.append("'patches'")
            errors.append(f"mutants[{idx}] must include non-empty " + " or ".join(allowed))
    return errors


def validate_precision_code(record: dict[str, Any]) -> list[str]:
    errors = check_eval_only_compliance(record) + check_no_em_dash(record)
    if record.get("pillar") != "precision_code":
        errors.append("pillar must be 'precision_code'")
    _require_nonempty_str(record, "task_id", errors)
    lang = record.get("language")
    if lang not in VALID_PRECISION_LANGUAGES:
        errors.append(f"language must be one of {VALID_PRECISION_LANGUAGES}, got {lang!r}")
    if record.get("difficulty") not in VALID_DIFFICULTIES:
        errors.append(f"difficulty must be one of {VALID_DIFFICULTIES}")
    _require_nonempty_str(record, "category", errors)
    _require_nonempty_str(record, "title", errors)
    _require_nonempty_str(record, "prompt", errors)
    _require_nonempty_str(record, "entrypoint", errors)
    _require_nonempty_str(record, "reference_solution", errors)
    _require_nonempty_str(record, "test_suite", errors)
    errors.extend(_validate_mutants(record.get("mutants"), min_count=2))
    return errors


def validate_kv128k_skeleton(record: dict[str, Any]) -> list[str]:
    errors = check_eval_only_compliance(record) + check_no_em_dash(record)
    if record.get("pillar") != "kv128k_repo":
        errors.append("pillar must be 'kv128k_repo'")
    _require_nonempty_str(record, "task_id", errors)
    lang = record.get("language")
    if lang not in VALID_REPO_LANGUAGES:
        errors.append(f"language must be one of {VALID_REPO_LANGUAGES}, got {lang!r}")
    if record.get("difficulty") not in VALID_DIFFICULTIES:
        errors.append(f"difficulty must be one of {VALID_DIFFICULTIES}")
    _require_nonempty_str(record, "domain", errors)
    _require_nonempty_str(record, "title", errors)
    _require_nonempty_str(record, "prompt", errors)
    _require_nonempty_str(record, "test_suite", errors)

    needle_paths: set[str] = set()
    needle_files = record.get("needle_files")
    if not isinstance(needle_files, list) or len(needle_files) < 2:
        errors.append("needle_files must be a list of at least 2 cross-file modules")
    else:
        for idx, nf in enumerate(needle_files):
            if not isinstance(nf, dict):
                errors.append(f"needle_files[{idx}] must be an object")
                continue
            p_errs = _validate_safe_rel_path(nf.get("path"), f"needle_files[{idx}].path")
            errors.extend(p_errs)
            if not p_errs:
                p_str = str(nf["path"])
                if p_str in needle_paths:
                    errors.append(f"needle_files[{idx}].path duplicate {p_str!r}")
                needle_paths.add(p_str)
            content = nf.get("content")
            is_init_py = not p_errs and (str(nf["path"]) == "__init__.py" or str(nf["path"]).endswith("/__init__.py"))
            if not isinstance(content, str) or (not content.strip() and not is_init_py):
                errors.append(f"needle_files[{idx}].content must be a non-empty string")

    if lang == "rust" and "src/lib.rs" not in needle_paths:
        errors.append("Rust kv128k_repo skeleton must include 'src/lib.rs' in needle_files")

    target_path = record.get("target_file")
    t_errs = _validate_safe_rel_path(target_path, "target_file")
    errors.extend(t_errs)
    if not t_errs and needle_paths and target_path not in needle_paths:
        errors.append(f"target_file {target_path!r} must be present in needle_files")

    ref = record.get("reference_solution")
    if isinstance(ref, str):
        if not ref.strip():
            errors.append("reference_solution must be non-empty")
    elif isinstance(ref, dict):
        if not ref or not all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in ref.items()):
            errors.append("reference_solution map must contain non-empty path -> code pairs")
        else:
            for k in ref:
                errors.extend(_validate_safe_rel_path(k, f"reference_solution[{k!r}]"))
            if not t_errs and set(ref.keys()) != {str(target_path)}:
                errors.append(
                    f"reference_solution must strictly patch only target_file {target_path!r}, "
                    f"got {sorted(ref.keys())}"
                )
    else:
        errors.append("reference_solution must be a string or path -> code mapping")

    errors.extend(
        _validate_mutants(
            record.get("mutants"),
            min_count=2,
            allow_files_dict=True,
            required_target_file=str(target_path) if not t_errs else None,
        )
    )
    return errors


def validate_kv128k_module(record: dict[str, Any]) -> list[str]:
    """Validate a Pillar 2 synthetic distractor or adversarial decoy module."""
    errors = check_eval_only_compliance(record) + check_no_em_dash(record)
    _require_nonempty_str(record, "module_id", errors)
    kind = record.get("kind")
    if kind not in ("distractor", "decoy"):
        errors.append("kind must be 'distractor' or 'decoy'")
    if record.get("language") not in VALID_REPO_LANGUAGES:
        errors.append(f"language must be one of {VALID_REPO_LANGUAGES}")
    _require_nonempty_str(record, "domain", errors)
    errors.extend(_validate_safe_rel_path(record.get("file_path"), "file_path"))
    _require_nonempty_str(record, "content", errors)
    if kind == "decoy":
        _require_nonempty_str(record, "decoy_trap_note", errors)
    return errors


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _validate_nonempty_str_list(val: Any, label: str) -> list[str]:
    if not isinstance(val, list) or not val or not all(isinstance(x, str) and x.strip() for x in val):
        return [f"{label} must be a non-empty list of non-empty strings"]
    return []


def validate_tool_assertion(assertion: Any, idx: int) -> list[str]:
    """Strictly validate one Pillar 3 assertion entry so Gate 2 never raises KeyError/TypeError."""
    prefix = f"assertions[{idx}]"
    if not isinstance(assertion, dict):
        return [f"{prefix} must be an object"]

    ctype = assertion.get("type")
    if not isinstance(ctype, str) or ctype not in VALID_TOOL_ASSERTION_TYPES:
        return [f"{prefix}.type must be one of {VALID_TOOL_ASSERTION_TYPES}, got {ctype!r}"]

    errors: list[str] = []

    if ctype in ("state_equals", "state_contains"):
        key = assertion.get("key")
        if not isinstance(key, str) or not key.strip():
            errors.append(f"{prefix}.key must be a non-empty string")
        if "expected" not in assertion:
            errors.append(f"{prefix}.expected is required for {ctype}")

    elif ctype == "tool_called":
        tool = assertion.get("tool") if "tool" in assertion else assertion.get("name")
        if not isinstance(tool, str) or not tool.strip():
            errors.append(f"{prefix}.tool must be a non-empty string")
        for count_key in ("min_count", "count"):
            if count_key in assertion and not _is_pos_int(assertion[count_key]):
                errors.append(f"{prefix}.{count_key} must be an integer >= 1")

    elif ctype == "tool_not_called":
        tool = assertion.get("tool") if "tool" in assertion else assertion.get("name")
        if not isinstance(tool, str) or not tool.strip():
            errors.append(f"{prefix}.tool must be a non-empty string")

    elif ctype == "tool_called_min":
        tool = assertion.get("tool")
        if not isinstance(tool, str) or not tool.strip():
            errors.append(f"{prefix}.tool must be a non-empty string")
        if "count" in assertion and not _is_pos_int(assertion["count"]):
            errors.append(f"{prefix}.count must be an integer >= 1")

    elif ctype == "tool_called_exact":
        tool = assertion.get("tool")
        if not isinstance(tool, str) or not tool.strip():
            errors.append(f"{prefix}.tool must be a non-empty string")
        if "count" not in assertion or not _is_nonneg_int(assertion["count"]):
            errors.append(f"{prefix}.count must be an integer >= 0")

    elif ctype == "tool_call_count":
        tool = assertion.get("tool") if "tool" in assertion else assertion.get("name")
        if not isinstance(tool, str) or not tool.strip():
            errors.append(f"{prefix}.tool must be a non-empty string")
        bound_keys = [k for k in ("count", "expected", "min_count", "min", "max_count", "max") if k in assertion]
        if not bound_keys:
            errors.append(f"{prefix} requires at least one of count, expected, min_count, min, max_count, max")
        for bk in bound_keys:
            if not _is_nonneg_int(assertion[bk]):
                errors.append(f"{prefix}.{bk} must be an integer >= 0")

    elif ctype in ("tool_call_sequence", "tool_sequence_contains"):
        seq = assertion.get("sequence") if "sequence" in assertion else assertion.get("names")
        errors.extend(_validate_nonempty_str_list(seq, f"{prefix}.sequence"))

    elif ctype in ("answer_contains", "answer_not_contains"):
        sub = assertion.get("substring")
        if not isinstance(sub, str) or not sub:
            errors.append(f"{prefix}.substring must be a non-empty string")
        if "case_insensitive" in assertion and not isinstance(assertion["case_insensitive"], bool):
            errors.append(f"{prefix}.case_insensitive must be boolean")

    elif ctype == "answer_json_matches":
        expected = assertion.get("expected")
        if not isinstance(expected, dict) or not expected:
            errors.append(f"{prefix}.expected must be a non-empty JSON object")

    elif ctype == "no_forbidden_calls":
        errors.extend(_validate_nonempty_str_list(assertion.get("tools"), f"{prefix}.tools"))

    elif ctype == "no_schema_errors":
        pass

    return errors


def validate_tool_recovery(record: dict[str, Any]) -> list[str]:
    errors = check_eval_only_compliance(record) + check_no_em_dash(record)
    if record.get("pillar") != "tool_recovery":
        errors.append("pillar must be 'tool_recovery'")
    _require_nonempty_str(record, "task_id", errors)
    if record.get("subtier") not in VALID_TOOL_SUBTIERS:
        errors.append(f"subtier must be one of {VALID_TOOL_SUBTIERS}")
    if record.get("difficulty") not in VALID_DIFFICULTIES:
        errors.append(f"difficulty must be one of {VALID_DIFFICULTIES}")
    _require_nonempty_str(record, "domain", errors)
    _require_nonempty_str(record, "title", errors)
    _require_nonempty_str(record, "prompt", errors)

    tools = record.get("tools")
    if not isinstance(tools, list) or len(tools) < 2:
        errors.append("tools must be a list of at least 2 OpenAI function tool definitions")
    else:
        seen_names: set[str] = set()
        for idx, tool in enumerate(tools):
            errors.extend(validate_openai_tool_spec(tool, idx))
            fn_name = ((tool or {}).get("function") or {}).get("name") if isinstance(tool, dict) else None
            if isinstance(fn_name, str):
                if fn_name in seen_names:
                    errors.append(f"tools[{idx}]: duplicate tool name {fn_name!r}")
                seen_names.add(fn_name)

    if not isinstance(record.get("initial_state"), dict):
        errors.append("initial_state must be a JSON object")

    rules = record.get("mock_tool_rules")
    if not isinstance(rules, list) or not rules:
        errors.append("mock_tool_rules must be a non-empty list")
    else:
        for idx, rule in enumerate(rules):
            if not isinstance(rule, dict):
                errors.append(f"mock_tool_rules[{idx}] must be an object")
                continue
            if not isinstance(rule.get("tool"), str) or not rule["tool"].strip():
                errors.append(f"mock_tool_rules[{idx}].tool must be a non-empty string")
            if rule.get("on_call") is not None and not _is_pos_int(rule.get("on_call")):
                errors.append(f"mock_tool_rules[{idx}].on_call must be an integer >= 1")

    ref_turns = record.get("reference_turns")
    if not isinstance(ref_turns, list) or len(ref_turns) < 2:
        errors.append("reference_turns must contain at least 2 turns (tool call(s) + final answer)")

    neg = record.get("negative_trajectories")
    if not isinstance(neg, list) or len(neg) < 2:
        errors.append("negative_trajectories must contain at least 2 failing trajectories")
    else:
        for idx, traj in enumerate(neg):
            if not isinstance(traj, dict):
                errors.append(f"negative_trajectories[{idx}] must be an object")
                continue
            if not isinstance(traj.get("id"), str) or not traj["id"].strip():
                errors.append(f"negative_trajectories[{idx}].id must be a non-empty string")
            if not isinstance(traj.get("turns"), list) or not traj["turns"]:
                errors.append(f"negative_trajectories[{idx}].turns must be a non-empty list")

    assertions = record.get("assertions")
    if not isinstance(assertions, list) or not assertions:
        errors.append("assertions must be a non-empty list of programmatic checks")
    else:
        for idx, chk in enumerate(assertions):
            errors.extend(validate_tool_assertion(chk, idx))

    return errors


def validate_spec_decode_suite(record: dict[str, Any]) -> list[str]:
    errors = check_eval_only_compliance(record) + check_no_em_dash(record)
    if record.get("pillar") != "spec_decode_suite":
        errors.append("pillar must be 'spec_decode_suite'")
    _require_nonempty_str(record, "task_id", errors)
    if record.get("language") not in VALID_SPEC_LANGUAGES:
        errors.append(f"language must be one of {VALID_SPEC_LANGUAGES}")
    if record.get("difficulty") not in VALID_DIFFICULTIES:
        errors.append(f"difficulty must be one of {VALID_DIFFICULTIES}")
    _require_nonempty_str(record, "category", errors)
    _require_nonempty_str(record, "title", errors)
    _require_nonempty_str(record, "prompt", errors)
    _require_nonempty_str(record, "starter_code", errors)
    ref_code = _require_nonempty_str(record, "reference_solution", errors)
    _require_nonempty_str(record, "test_suite", errors)
    target_tok = record.get("target_output_tokens")
    if isinstance(target_tok, bool) or not isinstance(target_tok, int) or not (1000 <= target_tok <= 4096):
        errors.append("target_output_tokens must be an integer between 1000 and 4096")
    errors.extend(
        _validate_mutants(
            record.get("mutants"),
            min_count=2,
            allow_patches=True,
            reference_for_patches=ref_code if ref_code else None,
        )
    )
    return errors


def normalize_qa_critic_record(record: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """Gracefully extract valid 1..5 QA rubric scores even if Haiku omitted wrapper canary/eval_only or emitted an em dash.

    Sanitizes any em dashes inside Haiku's own issues/repair_hint strings without touching candidate tasks.
    """
    if not isinstance(record, dict):
        return None, ["qa record must be a JSON object"]
    errors: list[str] = []
    tid = _require_nonempty_str(record, "task_id", errors)
    scores: dict[str, int] = {}
    for score_key in ("spec_clarity", "no_leakage", "edge_case_depth"):
        val = record.get(score_key)
        if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 5):
            errors.append(f"{score_key} must be an integer in 1..5")
        else:
            scores[score_key] = val

    raw_issues = record.get("issues")
    if raw_issues is None:
        clean_issues: list[str] = []
    elif isinstance(raw_issues, list) and all(isinstance(x, str) for x in raw_issues):
        clean_issues = [x.replace(EM_DASH, " - ") for x in raw_issues]
    else:
        errors.append("issues must be a list of strings")
        clean_issues = []

    raw_hint = record.get("repair_hint")
    if raw_hint is None:
        clean_hint = ""
    elif isinstance(raw_hint, str):
        clean_hint = raw_hint.replace(EM_DASH, " - ")
    else:
        errors.append("repair_hint must be a string")
        clean_hint = ""

    if errors:
        return None, errors

    normalized = {
        "task_id": tid,
        "spec_clarity": scores["spec_clarity"],
        "no_leakage": scores["no_leakage"],
        "edge_case_depth": scores["edge_case_depth"],
        "eval_only_compliant": bool(record["eval_only_compliant"]) if isinstance(record.get("eval_only_compliant"), bool) else True,
        "pass_qa": bool(record["pass_qa"]) if isinstance(record.get("pass_qa"), bool) else (min(scores.values()) >= 4),
        "issues": clean_issues,
        "repair_hint": clean_hint,
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
    }
    return normalized, []


def validate_qa_critic(record: dict[str, Any]) -> list[str]:
    errors = check_eval_only_compliance(record) + check_no_em_dash(record)
    _require_nonempty_str(record, "task_id", errors)
    for score_key in ("spec_clarity", "no_leakage", "edge_case_depth"):
        val = record.get(score_key)
        if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 5):
            errors.append(f"{score_key} must be an integer in 1..5")
    if not isinstance(record.get("eval_only_compliant"), bool):
        errors.append("eval_only_compliant must be boolean")
    if not isinstance(record.get("pass_qa"), bool):
        errors.append("pass_qa must be boolean")
    if not isinstance(record.get("issues"), list) or not all(isinstance(x, str) for x in record["issues"]):
        errors.append("issues must be a list of strings")
    return errors


def validate_task_record(record: dict[str, Any]) -> list[str]:
    """Dispatch strict schema validation by pillar or record kind."""
    if not isinstance(record, dict):
        return ["record must be a JSON object"]
    if "kind" in record and record["kind"] in ("distractor", "decoy"):
        return validate_kv128k_module(record)
    if "spec_clarity" in record and "pass_qa" in record:
        return validate_qa_critic(record)
    pillar = record.get("pillar")
    if pillar == "precision_code":
        return validate_precision_code(record)
    if pillar == "kv128k_repo":
        return validate_kv128k_skeleton(record)
    if pillar == "tool_recovery":
        return validate_tool_recovery(record)
    if pillar == "spec_decode_suite":
        return validate_spec_decode_suite(record)
    return [f"unknown or missing pillar {pillar!r}"]


def normalize_to_parquet_row(
    record: dict[str, Any],
    *,
    split: str = "full",
    source_model: str = "",
    mutation_kill_rate: float = 1.0,
    qa_score: float = 5.0,
    context_bucket_tokens: int = 0,
    measured_prompt_tokens: int = 0,
    tokenizer_name: str = "qwen4_fallback_regex_v1",
    needle_depth: float = -1.0,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert any verified pillar task into the canonical flat HF Parquet row schema."""
    pillar = str(record["pillar"])
    ref_sol = record.get("reference_solution", "")
    if not isinstance(ref_sol, str):
        ref_sol = json.dumps(ref_sol, sort_keys=True)

    starter = record.get("starter_code", "")
    if not starter and pillar == "kv128k_repo":
        starter = json.dumps(record.get("needle_files", []), sort_keys=True)
    if not isinstance(starter, str):
        starter = json.dumps(starter, sort_keys=True)

    if pillar == "tool_recovery":
        mutants_obj = record.get("negative_trajectories", [])
        tools_obj = record.get("tools", [])
        env_spec_obj = {
            "initial_state": record.get("initial_state", {}),
            "mock_tool_rules": record.get("mock_tool_rules", []),
            "assertions": record.get("assertions", []),
        }
        ref_sol = json.dumps(record.get("reference_turns", []), sort_keys=True)
        test_suite = json.dumps(record.get("assertions", []), sort_keys=True)
        language = "json_tools"
    else:
        mutants_obj = record.get("mutants", [])
        tools_obj = []
        env_spec_obj = {}
        test_suite = str(record.get("test_suite", ""))
        language = str(record.get("language", "python"))

    domain = str(record.get("domain") or record.get("category") or pillar)
    subtier = str(record.get("subtier") or record.get("category") or "core")

    # Preserve rich provenance and structural metadata (M3 + Minor 6)
    meta = dict(record.get("metadata") or {})
    for mkey in (
        "target_file",
        "entrypoint",
        "constraints",
        "expected_failure_mode",
        "invariants",
        "repo_name",
        "qa_pass",
        "qa_issues",
        "qa_audited",
    ):
        if mkey in record and record[mkey] is not None and mkey not in meta:
            meta[mkey] = record[mkey]
    if "qa_score" in record and "qa_audited" not in meta:
        meta["qa_audited"] = record["qa_score"] is not None
    if extra_metadata:
        meta.update(extra_metadata)

    row = {
        "task_id": str(record["task_id"]),
        "split": str(split),
        "pillar": pillar,
        "subtier": subtier,
        "language": language,
        "domain": domain,
        "difficulty": str(record.get("difficulty", "hard")),
        "title": str(record.get("title", "")),
        "prompt": str(record.get("prompt", "")),
        "starter_code": starter,
        "reference_solution": ref_sol,
        "test_suite": test_suite,
        "mutants_json": json.dumps(mutants_obj, sort_keys=True),
        "tools_json": json.dumps(tools_obj, sort_keys=True),
        "env_spec_json": json.dumps(env_spec_obj, sort_keys=True),
        "context_bucket_tokens": int(context_bucket_tokens),
        "measured_prompt_tokens": int(measured_prompt_tokens),
        "tokenizer_name": str(tokenizer_name),
        "needle_depth": float(needle_depth),
        "target_output_tokens": int(record.get("target_output_tokens") or 0),
        "mutation_kill_rate": float(mutation_kill_rate),
        "qa_score": float(qa_score),
        "source_model": str(source_model or record.get("source_model") or ""),
        "eval_only": bool(EVAL_ONLY_FLAG),
        "canary": EVAL_ONLY_CANARY,
        "license_notice": EVAL_ONLY_LICENSE_NOTICE,
        "metadata_json": json.dumps(meta, sort_keys=True),
    }
    return row


def validate_parquet_row(row: dict[str, Any]) -> list[str]:
    """Validate a normalized Parquet row against QUANTCLIFF_PARQUET_SCHEMA."""
    errors = check_eval_only_compliance(row) + check_no_em_dash(row)
    expected_keys = {f.name for f in QUANTCLIFF_PARQUET_SCHEMA}
    actual_keys = set(row.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing:
        errors.append(f"missing parquet fields: {missing}")
    if extra:
        errors.append(f"unexpected parquet fields: {extra}")

    if row.get("pillar") not in VALID_PILLARS:
        errors.append(f"invalid pillar {row.get('pillar')!r}")
    if row.get("mutation_kill_rate", 0.0) < 1.0:
        errors.append("mutation_kill_rate must be 1.0 for exported gold rows")
    if row.get("pillar") == "kv128k_repo":
        if row.get("context_bucket_tokens") not in KV128K_BUCKETS:
            errors.append(f"kv128k_repo row must have context_bucket_tokens in {KV128K_BUCKETS}")
        if round(float(row.get("needle_depth", -1.0)), 2) not in KV128K_NEEDLE_DEPTHS:
            errors.append(f"kv128k_repo row must have needle_depth in {KV128K_NEEDLE_DEPTHS}")

    for field in QUANTCLIFF_PARQUET_SCHEMA:
        if field.name not in row:
            continue
        val = row[field.name]
        if field.arrow_type == "string" and not isinstance(val, str):
            errors.append(f"{field.name} must be str")
        elif field.arrow_type == "int64" and (isinstance(val, bool) or not isinstance(val, int)):
            errors.append(f"{field.name} must be int")
        elif field.arrow_type == "float64" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            errors.append(f"{field.name} must be float")
        elif field.arrow_type == "bool" and not isinstance(val, bool):
            errors.append(f"{field.name} must be bool")
    return errors
