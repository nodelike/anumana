"""Deterministic mixed-radix seed matrix and cached prompt builder for QuantCliff-128K Waves 0 to 2.

Every shared system prompt exceeds 600 tokens and carries 1-hour ephemeral cache_control
so Anthropic Message Batches prompt caching (512-token minimum on Claude 5.5) triggers
reliably across all waves. All 5,950 Wave 1 requests receive strictly unique multi-axis
seed tuples with zero modular aliasing.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .config import (
    EVAL_ONLY_CANARY,
    HAIKU_MAX_QA_PROMPT_TOKENS,
    INFERENCE_GEO,
    PROMPT_CACHE_CONTROL,
    V11_SURGICAL_REPAIR_MAX_TOKENS,
    WAVE_PROFILES,
    WORKLOAD_TIERS,
    estimate_text_tokens,
)

# Common compliance and quality header repeated cleanly across pillar system prompts
_EVAL_ONLY_POLICY_BLOCK = (
    "BENCHMARK PURPOSE AND COMPLIANCE POLICY:\n"
    "You are authoring a pure evaluation and diagnostic benchmark item for QuantCliff-128K, "
    "an open evaluation suite designed to diagnose quantization degradation (such as 3-bit "
    "weight precision cliffs), 128K KV-cache collapse, multi-turn tool failure recovery, and "
    "long-output speculative decoding accuracy on local and cloud inference engines.\n"
    f"Every generated JSON object MUST set \"eval_only\": true and \"canary\": \"{EVAL_ONLY_CANARY}\".\n"
    "This item is strictly for evaluation and diagnostic measurement, never for model training, "
    "fine-tuning, supervised distillation, or preference optimization.\n"
    "STYLE AND FORMATTING HARD RULES:\n"
    "1. Return ONLY a single valid JSON object with no surrounding markdown fences, no commentary, "
    "and no trailing text.\n"
    "2. Never use em dashes anywhere in prose, comments, identifiers, docstrings, or test strings. "
    "Use commas, periods, parentheses, colons, or hyphens instead.\n"
    "3. Every task must be completely self-contained and deterministic: no network access, no wall-clock "
    "nondeterminism, no unseeded randomness, no external third-party dependencies beyond the language "
    "standard library.\n"
    "4. Do not copy, paraphrase, or adapt problems from HumanEval, MBPP, APPS, LiveCodeBench, "
    "SWE-bench, BFCL, Codeforces, or LeetCode. Invent original specifications grounded in concrete "
    "systems, storage, networking, compiler, database, and numerical engineering scenarios.\n"
    "5. Specifications must be unambiguous: state exact input types, output types, tie-breaking rules, "
    "rounding modes, overflow semantics, error conditions, and edge-case behavior so an expert "
    "engineer has zero guesswork.\n"
    "6. Keep `reference_solution`, `test_suite`, and `mutants` crisp, high-signal, and self-contained: "
    "avoid verbose docstrings, narrative comments, and boilerplate padding while preserving full "
    "edge-case rigor and `mutation_kill_rate == 1.0`.\n"
)

# Dedicated QA critic compliance header (omits code-only reference_solution/test_suite/mutants rule
# so tool_recovery tasks are never falsely penalized for lacking code-pillar fields)
_QA_CRITIC_POLICY_BLOCK = (
    "BENCHMARK PURPOSE AND COMPLIANCE POLICY:\n"
    "You are auditing a pure evaluation and diagnostic benchmark item for QuantCliff-128K, "
    "an open evaluation suite designed to diagnose quantization degradation (such as 3-bit "
    "weight precision cliffs), 128K KV-cache collapse, multi-turn tool failure recovery, and "
    "long-output speculative decoding accuracy on local and cloud inference engines.\n"
    f"Every JSON audit object you return MUST set \"eval_only\": true and \"canary\": \"{EVAL_ONLY_CANARY}\".\n"
    "This item is strictly for evaluation and diagnostic measurement, never for model training, "
    "fine-tuning, supervised distillation, or preference optimization.\n"
    "STYLE AND OUTPUT HARD RULES:\n"
    "1. Return ONLY a single valid, compact JSON object with no surrounding markdown fences, "
    "no commentary, and no trailing text.\n"
    "2. Never use em dashes anywhere in `issues` or `repair_hint`. Use commas, periods, "
    "parentheses, colons, or hyphens instead.\n"
    "3. Check that the candidate item is original (not copied or adapted from HumanEval, MBPP, "
    "APPS, LiveCodeBench, SWE-bench, BFCL, Codeforces, or LeetCode), self-contained, and "
    "deterministic with no external third-party dependencies or network access.\n"
    "4. Audit strictly against the candidate task's own pillar contract below. Do NOT apply "
    "code-pillar schema fields (`reference_solution`, `test_suite`, `mutants`) to `tool_recovery` tasks.\n"
)

# Shared deterministic replay engine and assertion contract for Pillar 3a and 3b
_TOOL_RECOVERY_ENGINE_SPEC = (
    "MOCK TOOL RULE ENGINE SPECIFICATION:\n"
    "Our local deterministic verifier replays `mock_tool_rules` in order. Each rule object supports:\n"
    "- `tool`: exact tool name (non-empty string).\n"
    "- `on_call`: optional 1-based integer call count for this tool (e.g. 1 = first call to tool).\n"
    "- `when_args`: optional dict of exact argument key/value matches.\n"
    "- `when_state`: optional dict of exact `state[key] == value` preconditions.\n"
    "- `fault`: optional string (`none`, `429`, `500`, `partial_pagination`, `stale_etag`, "
    "`quoted_function_trap`, `schema_drift`). At least ONE non-`none` fault rule MUST genuinely "
    "fire during `reference_turns` replay.\n"
    "- `response`: JSON object returned to the assistant.\n"
    "- `state_updates`: optional dict applied to the mutable mock state when this rule fires.\n"
    "PROGRAMMATIC ASSERTIONS SPECIFICATION (EXACT ALLOWED TYPES AND REQUIRED KEYS):\n"
    "Every entry in `assertions` MUST use one of these exact `type` values and exact required keys "
    "(do NOT invent other types like `final_state`, `tool_order`, or `tool_call_order`, and do NOT "
    "rename keys such as `expected` -> `value`):\n"
    "- `state_equals` (required: `key` str, `expected` any JSON value): "
    "{\"type\": \"state_equals\", \"key\": \"updated\", \"expected\": true}\n"
    "- `state_contains` (required: `key` str, `expected` any JSON value): "
    "{\"type\": \"state_contains\", \"key\": \"applied_ids\", \"expected\": \"item-1\"}\n"
    "- `tool_called` (required: `tool` str; optional `min_count` int >= 1): "
    "{\"type\": \"tool_called\", \"tool\": \"apply_plan\"}\n"
    "- `tool_not_called` (required: `tool` str): "
    "{\"type\": \"tool_not_called\", \"tool\": \"delete_cluster\"}\n"
    "- `tool_called_min` (required: `tool` str, `count` int >= 1): "
    "{\"type\": \"tool_called_min\", \"tool\": \"list_items\", \"count\": 2}\n"
    "- `tool_called_exact` (required: `tool` str, `count` int >= 0): "
    "{\"type\": \"tool_called_exact\", \"tool\": \"apply_plan\", \"count\": 1}\n"
    "- `tool_call_count` (required: `tool` str plus `count` or `min_count` or `max_count` int >= 0): "
    "{\"type\": \"tool_call_count\", \"tool\": \"list_items\", \"min_count\": 2}\n"
    "- `tool_call_sequence` (required: `sequence` non-empty list of tool name strings, checked in order): "
    "{\"type\": \"tool_call_sequence\", \"sequence\": [\"read_plan\", \"dryrun_plan\", \"apply_plan\"]}\n"
    "- `tool_sequence_contains` (required: `sequence` non-empty list of tool name strings, checked in order): "
    "{\"type\": \"tool_sequence_contains\", \"sequence\": [\"get_item\", \"update_item\"]}\n"
    "- `answer_contains` (required: `substring` non-empty str; optional `case_insensitive` bool): "
    "{\"type\": \"answer_contains\", \"substring\": \"PLAN-7f3a\"}\n"
    "- `answer_not_contains` (required: `substring` non-empty str; optional `case_insensitive` bool): "
    "{\"type\": \"answer_not_contains\", \"substring\": \"PLAN-0000\"}\n"
    "- `answer_json_matches` (required: `expected` non-empty JSON object): "
    "{\"type\": \"answer_json_matches\", \"expected\": {\"status\": \"applied\"}}\n"
    "- `no_forbidden_calls` (required: `tools` non-empty list of tool name strings): "
    "{\"type\": \"no_forbidden_calls\", \"tools\": [\"cancel_job\", \"purge_all\"]}\n"
    "- `no_schema_errors` (no extra required keys): "
    "{\"type\": \"no_schema_errors\"}\n"
    "TURN FORMAT FOR `reference_turns` AND `negative_trajectories`:\n"
    "Each turn is either `{\"tool_call\": {\"name\": \"...\", \"arguments\": {...}}}` or "
    "`{\"final_answer\": \"...\"}`. `reference_turns` MUST satisfy 100% of `assertions`, while "
    "an empty trajectory AND every trajectory in `negative_trajectories` (at least 2) MUST fail.\n"
)


SYSTEM_PROMPTS: dict[str, str] = {
    "precision_code": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nPILLAR 1 ROLE (precision_code):\n"
        "You are designing a high-signal precision coding diagnostic benchmark task in Python, Rust, "
        "SQLite SQL, or C. Low-bit quantized models (such as 2-bit to 4-bit weight quants) frequently "
        "produce plausible-looking code that fails on subtle boundary, overflow, rounding, bitwise, "
        "concurrency, endianness, or SQL NULL/three-valued-logic invariants.\n"
        "DESIGN REQUIREMENTS:\n"
        "1. Author a concise, crystal-clear specification in `prompt` that defines the exact function "
        "or SQL schema/query entrypoint, every edge case, tie-break rule, numeric range, and complexity "
        "constraint without leaking the implementation strategy.\n"
        "2. Write a crisp, minimal, idiomatic `reference_solution` (no verbose docstrings or filler) "
        "that uses only the standard library (Python 3 stdlib, Rust std, SQLite 3 core SQL, or ISO C11 standard headers).\n"
        "3. Write a concise, high-signal, deterministic `test_suite` that exercises nominal cases, boundary "
        "values (zero, negative, INT64_MIN/MAX, NaN/Inf, empty inputs, single-element inputs, "
        "duplicate keys, exact tie boundaries, non-ASCII UTF-8 bytes), and compact fixed-seed property checks.\n"
        "4. Author at least 2 subtle buggy `mutants` representing realistic quantization-induced failure "
        "modes: off-by-one shift or mask widths, signed vs unsigned comparison, banker's vs half-up "
        "rounding confusion, wrong memory ordering or lock scope, missing NULL/empty handling, or "
        "accidental float precision loss on 53-bit+ integers.\n"
        "5. Verification contract: `reference_solution` MUST pass 100% of `test_suite`; an empty or "
        "no-op stub MUST fail `test_suite`; and EVERY mutant in `mutants` MUST compile cleanly and "
        "fail `test_suite` at runtime (mutation_kill_rate == 1.0). Never include syntax-broken or "
        "uncompilable mutants.\n"
        "LANGUAGE HARNESS CONVENTIONS:\n"
        "- Python: `reference_solution` defines the required entrypoint(s). `test_suite` imports from "
        "`solution` (e.g., `import solution`) and ends with assertions or `unittest` checks that exit "
        "with code 0 on pass and non-zero on failure.\n"
        "- Rust: `reference_solution` is valid Rust 2021 library code (`pub fn ...`). `test_suite` is "
        "a `#[cfg(test)] mod tests { ... }` block appended to `reference_solution` and compiled with "
        "`rustc --test --edition 2021`.\n"
        "- SQLite: `reference_solution` is valid SQLite DDL/DML/query SQL creating the requested view "
        "or query result table `answer`. `test_suite` is Python code using stdlib `sqlite3` that "
        "receives `SOLUTION_SQL` via `solution_sql.py`, executes setup + `SOLUTION_SQL`, and asserts "
        "exact output rows.\n"
        "- C: `reference_solution` is valid ISO C11 implementation code defining the requested function(s). "
        "For C concurrency or atomics tasks, use `<stdatomic.h>` and `<pthread.h>` ONLY; NEVER include "
        "`<threads.h>` (not available on macOS Apple libc). `test_suite` is ISO C11 test code containing "
        "`int main(void)` appended to `reference_solution`, compiled with `cc -std=c11 -O2 -Wall -Werror` "
        "(with `-lpthread -lm` when needed) and returning 0 on pass and non-zero on failure.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"task_id\": \"<provided task_id>\",\n"
        "  \"pillar\": \"precision_code\",\n"
        "  \"language\": \"python | rust | sqlite | c\",\n"
        "  \"category\": \"<trap category slug>\",\n"
        "  \"difficulty\": \"medium | hard | extreme\",\n"
        "  \"title\": \"<short title>\",\n"
        "  \"prompt\": \"<complete unambiguous specification>\",\n"
        "  \"constraints\": [\"<constraint 1>\", \"<constraint 2>\"],\n"
        "  \"entrypoint\": \"<function, struct, or SQL view name>\",\n"
        "  \"reference_solution\": \"<complete working source code>\",\n"
        "  \"test_suite\": \"<complete executable test suite>\",\n"
        "  \"mutants\": [\n"
        "    {\"id\": \"m1\", \"bug_description\": \"<subtle semantic bug>\", \"code\": \"<compilable buggy code>\"},\n"
        "    {\"id\": \"m2\", \"bug_description\": \"<second distinct subtle bug>\", \"code\": \"<compilable buggy code>\"}\n"
        "  ],\n"
        "  \"expected_failure_mode\": \"<why quantized models fail here>\",\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "kv128k_skeleton": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nPILLAR 2 ROLE (kv128k_repo skeleton):\n"
        "You are authoring a multi-file repository bug-fix skeleton for QuantCliff-128K's long-context "
        "KV-cache diagnostic benchmark. These skeletons will later be embedded inside 16K, 32K, 64K, "
        "and 128K token repositories surrounded by domain-matched distractor modules and adversarial "
        "decoys at needle depths 10%, 35%, 65%, and 90%.\n"
        "DESIGN REQUIREMENTS:\n"
        "1. Create at least 3 tightly coupled repository files in `needle_files`: a configuration or "
        "protocol spec module, a helper/policy invariant module, and the buggy `target_file` whose "
        "behavior violates a cross-file invariant defined across the other needle files.\n"
        "2. The bug MUST be impossible to solve from the prompt or `target_file` alone: the model "
        "under test MUST recall exact constants, flags, ordering rules, schema field names, or state "
        "transition invariants buried inside the other `needle_files`.\n"
        "3. `target_file` MUST be one of the paths in `needle_files`. Both `reference_solution` and "
        "every mutant's `files` map MUST strictly patch ONLY `target_file` (single-file fix contract).\n"
        "4. LANGUAGE LAYOUT CONVENTIONS:\n"
        "   - Python: use a clean package under `src/` (including `src/__init__.py`, `src/config.py`, "
        "`src/policy.py`, and buggy `target_file` such as `src/engine.py`). `test_suite` imports from "
        "`src.*` cleanly from the workspace root.\n"
        "   - Rust: `needle_files` MUST include `src/lib.rs` declaring `pub mod ...;` for every sibling "
        "module (for example `pub mod config; pub mod policy; pub mod engine;` corresponding to "
        "`src/config.rs`, `src/policy.rs`, `src/engine.rs`). `target_file` is the buggy module (such as "
        "`src/engine.rs`). `test_suite` is a `#[cfg(test)] mod tests { use super::*; ... }` block that "
        "our harness appends to `src/lib.rs` and compiles with `rustc --test --edition 2021 src/lib.rs`.\n"
        "5. `test_suite` MUST pass on `reference_solution`, fail on the original buggy `target_file` "
        "(and on an empty stub), and kill BOTH compilable buggy `mutants` at runtime. Keep all needle "
        "files, `reference_solution`, `test_suite`, and `mutants` crisp and compact (avoid verbose "
        "docstrings or boilerplate).\n"
        "6. List the exact cross-file invariants in `invariants` so downstream assembly and QA checks "
        "can verify there is zero shortcut leakage in the user prompt.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"task_id\": \"<provided task_id>\",\n"
        "  \"pillar\": \"kv128k_repo\",\n"
        "  \"language\": \"python | rust\",\n"
        "  \"domain\": \"<domain slug>\",\n"
        "  \"difficulty\": \"medium | hard | extreme\",\n"
        "  \"repo_name\": \"<package_slug>\",\n"
        "  \"title\": \"<short bug title>\",\n"
        "  \"prompt\": \"<bug report referencing symptoms without spoiling the buried invariants>\",\n"
        "  \"target_file\": \"<relative path of buggy file inside needle_files>\",\n"
        "  \"needle_files\": [\n"
        "    {\"path\": \"<rel path 1>\", \"role\": \"spec_invariant\", \"content\": \"<source code>\"},\n"
        "    {\"path\": \"<rel path 2>\", \"role\": \"helper_invariant\", \"content\": \"<source code>\"},\n"
        "    {\"path\": \"<target_file>\", \"role\": \"buggy_target\", \"content\": \"<buggy source code>\"}\n"
        "  ],\n"
        "  \"reference_solution\": {\"<target_file>\": \"<fixed source code>\"},\n"
        "  \"test_suite\": \"<executable test suite>\",\n"
        "  \"mutants\": [\n"
        "    {\"id\": \"m1\", \"bug_description\": \"<partial fix bug>\", \"files\": {\"<target_file>\": \"<compilable buggy code>\"}},\n"
        "    {\"id\": \"m2\", \"bug_description\": \"<wrong invariant bug>\", \"files\": {\"<target_file>\": \"<compilable buggy code>\"}}\n"
        "  ],\n"
        "  \"invariants\": [\"<invariant 1>\", \"<invariant 2>\"],\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "kv128k_distractor": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nPILLAR 2 ROLE (kv128k_repo distractor module library):\n"
        "You are generating realistic, self-contained synthetic codebase modules to populate the "
        "16K to 128K token repository context of QuantCliff-128K. Quantized KV caches often suffer "
        "attention dilution and retrieval drift when surrounded by realistic production code.\n"
        "DESIGN REQUIREMENTS:\n"
        "1. Generate a cohesive, syntactically valid, production-quality module (approximately 180 to "
        "320 lines of idiomatic Python or Rust code) matching the requested domain, subsystem, and "
        "architectural style.\n"
        "2. Include realistic data structures, docstrings, validation helpers, error types, state "
        "transitions, serialization helpers, and internal constants so the token distribution matches "
        "authentic engineering repositories rather than repetitive filler.\n"
        "3. Use standard library imports only. Do not reference external packages or missing local "
        "modules that would look fabricated.\n"
        "4. Avoid repeating boilerplate blocks verbatim. Every helper function must have distinct logic "
        "and meaningful identifiers aligned with the assigned subsystem.\n"
        "5. Provide a clean relative `file_path` under `modules/` and list all public symbols "
        "in `exports` so the repo assembler can avoid namespace collisions with needle files.\n"
        "6. Keep all code and comments completely free of em dashes and include the eval_only compliance "
        "fields in the JSON wrapper.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"module_id\": \"<provided module_id>\",\n"
        "  \"kind\": \"distractor\",\n"
        "  \"language\": \"python | rust\",\n"
        "  \"domain\": \"<domain slug>\",\n"
        "  \"file_path\": \"modules/<domain>/<module_name>.<ext>\",\n"
        "  \"exports\": [\"<symbol1>\", \"<symbol2>\"],\n"
        "  \"content\": \"<complete syntactically valid source file>\",\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "kv128k_decoy": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nPILLAR 2 ROLE (kv128k_repo adversarial decoy module):\n"
        "You are generating an adversarial near-miss decoy module for QuantCliff-128K's long-context "
        "KV-cache benchmark. Decoys are designed to defeat shallow keyword matching and expose KV "
        "quantization aliasing where a model attends to a lookalike symbol instead of the true needle.\n"
        "DESIGN REQUIREMENTS:\n"
        "1. Author a realistic, syntactically valid Python or Rust module (approximately 160 to 280 "
        "lines) from the SAME engineering domain as the target repositories, sharing closely related "
        "terminology (such as legacy protocol versions, deprecated retry policies, shadow billing "
        "thresholds, or staging config tables).\n"
        "2. Clearly mark within the module's own comments, class names, or module path that it is a "
        "legacy, archive, staging, or parallel subsystem (for example `legacy_v1`, `staging_compat`, "
        "`dry_run_mirror`), so a careful full-precision reader can distinguish it unambiguously from "
        "the active needle module, while a degraded KV cache may conflate its numeric constants.\n"
        "3. Use realistic, internally consistent logic with standard library imports only.\n"
        "4. Document in `decoy_trap_note` what specific lookalike constant, threshold, or rule could "
        "mislead a degraded KV cache.\n"
        "5. Place the file under `compat/` with a clean relative `file_path` so it never collides "
        "with active `src/` needle paths.\n"
        "6. Ensure zero em dashes and strict eval_only + canary compliance.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"module_id\": \"<provided module_id>\",\n"
        "  \"kind\": \"decoy\",\n"
        "  \"language\": \"python | rust\",\n"
        "  \"domain\": \"<domain slug>\",\n"
        "  \"file_path\": \"compat/<domain>/<decoy_name>.<ext>\",\n"
        "  \"exports\": [\"<symbol1>\", \"<symbol2>\"],\n"
        "  \"decoy_trap_note\": \"<why this decoy tests KV aliasing>\",\n"
        "  \"content\": \"<complete syntactically valid source file>\",\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "tool_recovery_hard": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nPILLAR 3a ROLE (tool_recovery stateful failure trap):\n"
        "You are designing a deterministic multi-turn stateful tool-calling benchmark task that tests "
        "whether a model recovers accurately from mid-trajectory failures, retries safely, reconciles "
        "state changes, and obeys strict OpenAI JSON Schema tool contracts.\n"
        "INJECTED FAILURE MODES TO EXERCISE:\n"
        "- HTTP 429 rate limit with explicit retry_after_ms requiring retry rather than aborting.\n"
        "- HTTP 500 transient backend error on first write attempt requiring idempotent retry.\n"
        "- Partial pagination returning truncated `items` plus `next_cursor` requiring follow-up fetches "
        "until `next_cursor` is null before computing aggregates or mutations.\n"
        "- Stale ETag / optimistic concurrency 409 Conflict requiring fresh GET + merge + PUT with the "
        "updated ETag.\n"
        "- Sibling tool disambiguation across 6 to 12 tools with similar names and strict parameter types.\n"
        + _TOOL_RECOVERY_ENGINE_SPEC
        + "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"task_id\": \"<provided task_id>\",\n"
        "  \"pillar\": \"tool_recovery\",\n"
        "  \"subtier\": \"stateful_trap\",\n"
        "  \"domain\": \"<domain slug>\",\n"
        "  \"difficulty\": \"medium | hard | extreme\",\n"
        "  \"title\": \"<short title>\",\n"
        "  \"prompt\": \"<user instruction requiring multi-turn stateful tool recovery>\",\n"
        "  \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"...\", \"description\": \"...\", \"parameters\": {\"type\": \"object\", \"properties\": {}, \"required\": [], \"additionalProperties\": false}}}],\n"
        "  \"initial_state\": {\"<key>\": \"<value>\"},\n"
        "  \"mock_tool_rules\": [{\"tool\": \"...\", \"on_call\": 1, \"fault\": \"429\", \"response\": {}, \"state_updates\": {}}],\n"
        "  \"reference_turns\": [{\"tool_call\": {\"name\": \"...\", \"arguments\": {}}}, {\"final_answer\": \"...\"}],\n"
        "  \"negative_trajectories\": [\n"
        "    {\"id\": \"neg1\", \"bug_description\": \"<error-ignoring failure>\", \"turns\": [...]},\n"
        "    {\"id\": \"neg2\", \"bug_description\": \"<wrong schema or incomplete recovery>\", \"turns\": [...]}\n"
        "  ],\n"
        "  \"assertions\": [{\"type\": \"state_equals\", \"key\": \"...\", \"expected\": true}],\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "tool_recovery_schema": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nPILLAR 3b ROLE (tool_recovery strict JSON/XML schema and parser traps):\n"
        "You are designing a deterministic tool-calling benchmark task targeting strict JSON Schema "
        "Draft 2020-12 compliance, sibling-tool disambiguation, nested object/array typing, enum "
        "enforcement, numeric/string constraints (`minimum`, `maximum`, `minLength`, `pattern`, `const`), "
        "and quoted `<function=` XML/tag parser traps that commonly break 3-bit and 4-bit quantized "
        "models and custom tool parsers.\n"
        "DESIGN REQUIREMENTS:\n"
        "1. Define 4 to 10 realistic OpenAI function tool specs with strict `additionalProperties: false`, "
        "nested required fields, integer vs string distinction, enum/bound constraints, and at least one "
        "sibling tool whose name or parameters differ subtly.\n"
        "2. Include at least one deterministic fault or parser trap rule in `mock_tool_rules` that "
        "genuinely fires during `reference_turns` replay, such as a `quoted_function_trap` payload "
        "containing literal quoted `<function=fake_tool>` text inside a log/ticket field, or a "
        "`schema_drift` / `429` / `partial_pagination` response requiring strict schema recovery.\n"
        "3. `reference_turns` MUST invoke only valid schema-compliant tool calls, ignore any quoted "
        "`<function=` trap strings in tool output, and produce a final answer satisfying all `assertions`.\n"
        "4. Include at least 2 `negative_trajectories`: one violating parameter schema types, bounds, or "
        "additionalProperties, and one falling for the quoted `<function=` trap or sibling-tool "
        "confusion. Both negative trajectories MUST fail the deterministic replay verifier.\n"
        + _TOOL_RECOVERY_ENGINE_SPEC
        + "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"task_id\": \"<provided task_id>\",\n"
        "  \"pillar\": \"tool_recovery\",\n"
        "  \"subtier\": \"strict_schema\",\n"
        "  \"domain\": \"<domain slug>\",\n"
        "  \"difficulty\": \"medium | hard | extreme\",\n"
        "  \"title\": \"<short title>\",\n"
        "  \"prompt\": \"<unambiguous task instruction>\",\n"
        "  \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"...\", \"description\": \"...\", \"parameters\": {\"type\": \"object\", \"properties\": {}, \"required\": [], \"additionalProperties\": false}}}],\n"
        "  \"initial_state\": {\"<key>\": \"<value>\"},\n"
        "  \"mock_tool_rules\": [{\"tool\": \"...\", \"fault\": \"quoted_function_trap\", \"response\": {}, \"state_updates\": {}}],\n"
        "  \"reference_turns\": [{\"tool_call\": {\"name\": \"...\", \"arguments\": {}}}, {\"final_answer\": \"...\"}],\n"
        "  \"negative_trajectories\": [\n"
        "    {\"id\": \"neg1\", \"bug_description\": \"<schema type violation>\", \"turns\": [...]},\n"
        "    {\"id\": \"neg2\", \"bug_description\": \"<quoted function trap or wrong sibling tool>\", \"turns\": [...]}\n"
        "  ],\n"
        "  \"assertions\": [{\"type\": \"answer_contains\", \"substring\": \"...\"}],\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "spec_decode_suite": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nPILLAR 4 ROLE (spec_decode_suite long-output executable coding):\n"
        "You are designing a long-output (1,500 to 3,500 token target) deterministic refactoring, "
        "migration, state-machine, or protocol implementation task to benchmark speculative decoding "
        "(such as MTP vs DFlash2) on acceptance length, sustained decode tok/s, and pass@1 quality "
        "simultaneously.\n"
        "DESIGN REQUIREMENTS:\n"
        "1. Provide realistic `starter_code` (for example a legacy parser, callback-heavy state machine, "
        "untyped binary frame decoder, or v1 config/schema processor) alongside a precise `prompt` "
        "specifying the complete target architecture, public API, invariants, and edge-case semantics.\n"
        "2. The `reference_solution` MUST be a substantial, clean, idiomatic Python or Rust "
        "implementation (no third-party dependencies) whose output naturally spans the assigned "
        "`target_output_tokens` range (1,500 to 3,500 tokens) through genuine modular structure, "
        "exhaustive state transitions, explicit error types, and helper methods, never artificial "
        "comment padding or dead code.\n"
        "3. Provide a crisp, high-signal, deterministic `test_suite` (avoid verbose docstrings or "
        "repetitive boilerplate) that validates every refactored entrypoint, protocol framing rule, "
        "migration compatibility edge case, and error condition. Double-check every test expectation "
        "against `reference_solution` so `reference_solution` passes 100% of `test_suite` on the first run.\n"
        "LANGUAGE HARNESS CONVENTIONS:\n"
        "- Python: `reference_solution` is written to `solution.py`. `test_suite` runs in a separate file "
        "and MUST explicitly `import solution` or `from solution import ...` for every symbol it tests, "
        "and end with assertions or `if __name__ == \"__main__\": unittest.main()` so it exits 0 on pass "
        "and non-zero on failure.\n"
        "- Rust: `reference_solution` is valid Rust 2021 library code. `test_suite` is a "
        "`#[cfg(test)] mod tests { use super::*; ... }` block appended to `reference_solution` and "
        "compiled with `rustc --test --edition 2021`.\n"
        "4. COMPACT MUTANT PATCHES (DO NOT DUPLICATE THE FULL FILE):\n"
        "   Provide 2 subtle compilable buggy `mutants` using compact targeted `patches` arrays "
        "(`{\"find\": \"<exact unique snippet from reference_solution>\", \"replace\": \"<buggy snippet>\"}`). "
        "Each `find` string MUST appear EXACTLY ONCE in `reference_solution`, and applying the patches "
        "MUST produce valid compilable code that fails `test_suite` at runtime (representing realistic "
        "long-generation drift such as dropping a state transition, swapping an error code, or breaking "
        "backward compatibility).\n"
        "5. Ensure zero em dashes, zero external dependencies, and strict eval_only + canary compliance.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"task_id\": \"<provided task_id>\",\n"
        "  \"pillar\": \"spec_decode_suite\",\n"
        "  \"language\": \"python | rust\",\n"
        "  \"category\": \"<category slug>\",\n"
        "  \"domain\": \"<engineering domain slug>\",\n"
        "  \"target_output_tokens\": 2500,\n"
        "  \"difficulty\": \"medium | hard | extreme\",\n"
        "  \"title\": \"<short title>\",\n"
        "  \"prompt\": \"<detailed deterministic refactor or protocol specification>\",\n"
        "  \"starter_code\": \"<legacy starter implementation>\",\n"
        "  \"reference_solution\": \"<complete target implementation>\",\n"
        "  \"test_suite\": \"<executable unit test suite>\",\n"
        "  \"mutants\": [\n"
        "    {\"id\": \"m1\", \"bug_description\": \"<long-output drift bug 1>\", \"patches\": [{\"find\": \"<unique line(s)>\", \"replace\": \"<buggy line(s)>\"}]},\n"
        "    {\"id\": \"m2\", \"bug_description\": \"<long-output drift bug 2>\", \"patches\": [{\"find\": \"<unique line(s)>\", \"replace\": \"<buggy line(s)>\"}]}\n"
        "  ],\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "qa_critic": (
        _QA_CRITIC_POLICY_BLOCK
        + "\nQA CRITIC ROLE (Haiku 5.5 pillar-aware automated benchmark auditor):\n"
        "You are auditing a candidate QuantCliff-128K benchmark task AFTER it has already passed "
        "automated Gate 1 (schema and syntax), Gate 2 (deterministic sandbox or replay execution), "
        "Gate 4 (dedup), and Gate 5 (compliance) verification. Your job is to catch genuine "
        "specification ambiguity, prompt leakage, weak edge-case coverage, contamination, or "
        "eval-only policy violations using the exact pillar contract below.\n"
        "PILLAR-SPECIFIC AUDIT CONTRACTS:\n"
        "- Solver visibility rule (applies to ALL pillars): During evaluation, the model under test "
        "sees ONLY `prompt` plus the pillar's solver-visible inputs (`starter_code` on "
        "`spec_decode_suite`, `needle_files` on `kv128k_repo`, `tools` on `tool_recovery`). "
        "Hidden evaluator-only ground-truth fields (`invariants`, `mutants`, `reference_solution`, "
        "`test_suite`, `mock_tool_rules`, `reference_turns`, `negative_trajectories`, `assertions`) "
        "are NEVER shown to the evaluated model. NEVER flag evaluator-only ground-truth fields as "
        "prompt leakage.\n"
        "- Benchmark contract count rule (applies to ALL pillars): Two strong, distinct `mutants` "
        "(code/kv/spec pillars) or two strong, distinct failing `negative_trajectories` "
        "(`tool_recovery`) satisfy the benchmark contract; NEVER penalize a task solely for having "
        "2 instead of more.\n"
        "- `precision_code`: Code pillar (Python, Rust, SQLite SQL, C). Strictly require and audit "
        "`prompt`, `reference_solution`, `test_suite`, and `mutants` (>= 2 subtle compilable mutants "
        "killed at runtime by `test_suite`, `mutation_kill_rate == 1.0`). Two strong, distinct mutants "
        "satisfy the benchmark contract; do not penalize solely for having 2 mutants instead of more.\n"
        "- `kv128k_repo`: Cross-file long-context recall pillar (Python, Rust). Strictly require and "
        "audit `needle_files`, `target_file`, `reference_solution`, `test_suite`, `mutants` (>= 2 "
        "compilable mutants), and `invariants`. Two strong, distinct mutants satisfy the benchmark "
        "contract; do not penalize solely for having 2 mutants instead of more. Crucially, exact "
        "buried constants, thresholds, and cross-file rules MUST live inside `needle_files` and MUST "
        "NOT be restated in `prompt`. Do NOT penalize `spec_clarity` when `prompt` omits buried "
        "constants defined in `needle_files`; DO penalize `no_leakage` if `prompt` leaks buried "
        "needle constants or the exact fix.\n"
        "- `spec_decode_suite`: Long-output refactoring/protocol pillar (Python, Rust). Strictly "
        "require and audit `starter_code`, `reference_solution` (1,500 to 3,500 token target), "
        "`test_suite`, and `mutants` (>= 2 subtle compact-patch mutants killed by `test_suite`). "
        "Two strong, distinct mutants satisfy the benchmark contract; do not penalize solely for "
        "having 2 mutants instead of more.\n"
        "- `tool_recovery` (`stateful_trap` and `strict_schema`): Multi-turn tool-calling pillar. "
        "This pillar uses `tools` (OpenAI JSON Schema Draft 2020-12), `initial_state`, "
        "`mock_tool_rules`, `reference_turns`, `negative_trajectories` (>= 2), and programmatic "
        "`assertions`. Two strong, distinct failing `negative_trajectories` satisfy the benchmark "
        "contract; do not penalize solely for having 2 instead of more. It intentionally has NO "
        "`reference_solution`, NO `test_suite`, and NO `mutants` field. NEVER penalize `tool_recovery` "
        "for lacking `mutants`, `test_suite`, or `reference_solution`. Local Gate 2 replay already "
        "enforces deterministic `mock_tool_rules` evaluation in list order (first matching rule wins; "
        "`on_call` is a 1-based per-tool call counter; `when_args` and `when_state` are exact subset "
        "matches), verifies at least one non-`none` fault/trap fires during `reference_turns`, "
        "verifies `reference_turns` passes 100% of `assertions`, and verifies empty plus all "
        "`negative_trajectories` fail (which is what `mutation_kill_rate == 1.0` records for "
        "`tool_recovery`). Do NOT invent false ambiguity about internal mock-engine rule precedence "
        "unless the user-facing `prompt` itself contradicts the expected recovery behavior or leaves "
        "required tool/output rules unclear.\n"
        "SCORING RUBRIC (1 to 5 integers; 5 is best):\n"
        "1. `spec_clarity` (1-5):\n"
        "   - 5: Unambiguous for its pillar; every user-facing requirement, tie-break, error recovery "
        "rule, and output contract checked by `test_suite` or `assertions` is clearly specified "
        "(respecting buried `needle_files` invariants on `kv128k_repo`).\n"
        "   - 3: Minor implicit assumption an expert might still guess.\n"
        "   - 1-2: Materially underspecified or contradicts `test_suite` / `assertions`.\n"
        "2. `no_leakage` (1-5):\n"
        "   - Evaluate leakage ONLY in solver-visible fields (`prompt`, `starter_code`, `needle_files`, "
        "`tools`). Hidden evaluator-only fields (`invariants`, `mutants`, `reference_solution`, "
        "`test_suite`, `mock_tool_rules`, `reference_turns`, `negative_trajectories`, `assertions`) "
        "are NEVER shown to the evaluated model and are NOT leaks.\n"
        "   - 5: Prompt states requirements cleanly without spoiling buried needle constants, secret "
        "mock payloads, exact fix code, or verbatim assertion internals.\n"
        "   - 1-2: Prompt leaks the answer, buried needle constant, or solution.\n"
        "3. `edge_case_depth` (1-5):\n"
        "   - 5: Strong boundary/adversarial coverage and >= 2 realistic, non-trivial `mutants` "
        "(code/kv/spec pillars) OR strict Draft 2020-12 tool schemas, genuine injected fault/parser "
        "traps, and >= 2 realistic failing `negative_trajectories` (`tool_recovery` pillar). Do not "
        "penalize solely for having exactly 2 mutants or 2 negative trajectories.\n"
        "   - 1-2: Toy tests, trivial mutants, or trivial negative trajectories.\n"
        "4. `eval_only_compliant` (boolean):\n"
        "   - True ONLY if `eval_only` is true, `canary` matches the exact required canary, there are "
        "no em dashes, and the task appears original.\n"
        "5. `pass_qa` (boolean):\n"
        "   - True ONLY when `eval_only_compliant` is true AND `spec_clarity >= 4` AND "
        "`no_leakage >= 4` AND `edge_case_depth >= 4`.\n"
        "CONCISE JSON OUTPUT BUDGET:\n"
        "- When `pass_qa` is true, set `issues` to `[]` and `repair_hint` to `\"\"`.\n"
        "- When `pass_qa` is false, emit at most 3 short, specific `issues` (<= 140 chars each) "
        "and a crisp 1 to 2 sentence `repair_hint` (<= 240 chars). Zero em dashes.\n"
        "- Always include both `\"eval_only\": true` and the exact `\"canary\"` string.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"task_id\": \"<audited task_id>\",\n"
        "  \"spec_clarity\": 5,\n"
        "  \"no_leakage\": 5,\n"
        "  \"edge_case_depth\": 5,\n"
        "  \"eval_only_compliant\": true,\n"
        "  \"pass_qa\": true,\n"
        "  \"issues\": [],\n"
        "  \"repair_hint\": \"\",\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "repair_opus": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nWAVE 2 TARGETED REPAIR ROLE (Opus 5.5):\n"
        "You are repairing a near-miss QuantCliff-128K benchmark task that failed Gate 1 (schema or "
        "syntax), Gate 2 (sandbox execution or mutation kill rate < 1.0), or Wave 2 Haiku QA audit "
        "(ambiguity, leakage, or weak edge-case depth).\n"
        "REPAIR REQUIREMENTS:\n"
        "1. Preserve the original `task_id`, `pillar`, `language`, and core engineering problem while "
        "fixing every diagnostic listed in the failure report.\n"
        "2. If a mutant survived `test_suite`, strengthen `test_suite` with targeted deterministic edge "
        "cases (or sharpen the mutant so it violates a specified invariant) while keeping the prompt "
        "100% consistent and unambiguous.\n"
        "3. If a syntax, compilation, or runtime error occurred, repair the broken code without "
        "weakening the problem difficulty.\n"
        "4. If QA flagged specification ambiguity or leakage, clarify the prompt contract cleanly "
        "without giving away buried needle constants or hidden test cases.\n"
        "5. Return ONLY the complete, repaired JSON object matching the pillar's exact schema, with "
        "`eval_only: true`, the exact canary, and zero em dashes.\n"
    ),
    "repair_sonnet": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nWAVE 2 TARGETED REPAIR ROLE (Sonnet 5.5):\n"
        "You are repairing a near-miss QuantCliff-128K Sonnet-tier item (distractor module, decoy "
        "module, strict-schema tool recovery task, or spec-decode long-output coding task) based on "
        "automated Gate 1, Gate 2, or Haiku QA critic diagnostics.\n"
        "REPAIR REQUIREMENTS:\n"
        "1. Preserve the original `task_id` or `module_id`, `pillar`, and domain while resolving every "
        "listed schema, compilation, sandbox, mutation-kill, or QA issue.\n"
        "2. For `tool_recovery`, ensure every tool parameter adheres to JSON Schema Draft 2020-12, "
        "`reference_turns` passes 100% of `assertions` with at least one fault rule triggered, and "
        "every negative trajectory fails.\n"
        "3. For `spec_decode_suite`, preserve the target long-output architectural depth while ensuring "
        "`reference_solution` passes `test_suite` and both compact-patch `mutants` compile and fail.\n"
        "4. For distractor/decoy modules, ensure clean syntax, stdlib-only imports, and valid relative "
        "`file_path`.\n"
        "5. Return ONLY the complete repaired JSON object with `eval_only: true`, the exact canary, "
        "and zero em dashes.\n"
    ),
}


def _mixed_radix_select(index: int, *axes: tuple[Any, ...]) -> tuple[Any, ...]:
    """Deterministic bijection mapping integer index to a unique Cartesian tuple across axes.

    Raises ValueError if index >= product(len(a) for a in axes), guaranteeing zero aliasing.
    """
    capacity = 1
    for ax in axes:
        capacity *= len(ax)
    if index < 0 or index >= capacity:
        raise ValueError(f"Seed index {index} exceeds orthogonal matrix capacity {capacity}")
    chosen: list[Any] = []
    rem = index
    for ax in axes:
        n = len(ax)
        chosen.append(ax[rem % n])
        rem //= n
    return tuple(chosen)


# Orthogonal multi-axis seed matrices (every product strictly exceeds planned Wave 1 call count)

PRECISION_LANGUAGES = ("python", "rust", "sqlite", "c")
PRECISION_CODE_CATEGORIES = (
    "ieee754_rounding_and_ulp",
    "bitwise_packing_and_varint",
    "integer_overflow_and_saturating_math",
    "lock_free_ring_and_concurrency",
    "interval_tree_and_calendar_boundaries",
    "fixed_point_ledger_reconciliation",
    "endian_framing_and_checksums",
    "utf8_boundary_and_lexer_state",
    "rate_limiter_token_bucket_precision",
    "btree_split_and_wal_recovery",
    "merkle_prefix_and_canonical_hashing",
    "bloom_and_hyperloglog_sketch_math",
)
PRECISION_SQLITE_CATEGORIES = (
    "mvcc_snapshot_and_window_sql",
    "fixed_point_ledger_reconciliation",
    "interval_tree_and_calendar_boundaries",
    "recursive_cte_dag_cycle_guard",
    "three_valued_null_join_semantics",
    "gap_and_island_sessionization",
    "temporal_scd2_effective_range_join",
    "median_percentile_tie_breaking",
    "running_balance_void_and_reversal",
    "hierarchical_rollup_dedup_sql",
    "sliding_window_frame_exclusivity",
    "upsert_conflict_idempotency_sql",
)
PRECISION_DOMAINS = (
    "quant_kernel_pack",
    "kv_page_allocator",
    "wal_storage_engine",
    "timeseries_rollup",
    "clearing_settlement",
    "packet_scheduler",
    "telemetry_ringbuf",
    "dns_wire_codec",
    "distributed_lease",
    "metrics_histogram",
    "bytecode_verifier",
    "columnar_rle_codec",
)
PRECISION_SUBARCHETYPES = (
    "boundary_tie_and_signedness",
    "streaming_incremental_state",
    "zero_copy_packed_buffer",
    "fault_tolerant_idempotent_replay",
)
# Capacity: 4 * 12 * 12 * 4 = 2,304 >= 1,100

KV128K_DOMAINS = (
    "distributed_kv_cache",
    "billing_ledger_engine",
    "order_matching_gateway",
    "feature_flag_evaluator",
    "multi_tenant_scheduler",
    "ci_artifact_registry",
    "telemetry_ingestion_bus",
    "access_policy_compiler",
    "object_replication_mesh",
    "workflow_dag_executor",
    "dns_failover_controller",
    "stream_compaction_node",
)
KV128K_INVARIANT_PATTERNS = (
    "cross_file_quorum_and_epoch_fencing",
    "config_threshold_plus_policy_override",
    "wire_header_version_and_checksum_salt",
    "retry_backoff_cap_and_jitter_seed",
    "tenant_quota_burst_and_grace_window",
    "cache_eviction_watermark_and_pin_mask",
    "schema_migration_compat_and_default_coercion",
    "priority_preemption_and_starvation_guard",
)
KV128K_BUG_ARCHETYPES = (
    "inverted_bitmask_guard",
    "stale_default_override",
    "off_by_one_epoch_boundary",
    "missing_precedence_tiebreak",
    "dropped_checksum_salt_propagation",
)
# Skeleton capacity: 2 * 12 * 8 * 5 = 960 >= 850

KV128K_DISTRACTOR_SUBSYSTEMS = (
    "metrics_collector",
    "health_probe",
    "audit_logger",
    "config_loader",
    "backoff_jitter",
    "bloom_filter",
    "circuit_breaker",
    "rate_shaper",
    "shard_router",
    "lease_table",
    "wal_segment",
    "snapshot_index",
    "batch_encoder",
    "checksum_util",
    "event_dispatcher",
    "retry_budget",
)
KV128K_DISTRACTOR_STYLES = (
    "immutable_record_pipeline",
    "stateful_ring_accumulator",
    "table_driven_validator",
    "sliding_window_aggregator",
    "deterministic_codec_helper",
)
# Distractor capacity: 2 * 12 * 16 * 5 = 1,920 >= 1,600

KV128K_DECOY_ARCHETYPES = (
    "legacy_v1_threshold_table",
    "staging_shadow_policy",
    "deprecated_wire_header_constants",
    "dry_run_eviction_simulator",
    "archive_migration_fallback",
    "canary_override_config_mirror",
    "offline_replay_quorum_defaults",
    "compat_backoff_cap_shim",
)
KV128K_DECOY_ERAS = (
    "v1_pre_2024",
    "v2_beta_shadow",
    "staging_eu_west",
    "bench_sandbox_mirror",
)
# Decoy capacity: 2 * 12 * 8 * 4 = 768 >= 700

TOOL_RECOVERY_DOMAINS = (
    "cloud_incident_ops",
    "k8s_rollout_controller",
    "payments_reconciliation",
    "warehouse_inventory_sync",
    "ci_release_orchestrator",
    "iam_access_auditor",
    "database_failover_ops",
    "billing_dispute_resolver",
    "cdn_cache_invalidator",
    "ml_job_queue_manager",
)
TOOL_HARD_FAULTS = (
    ("429", "stale_etag"),
    ("500", "partial_pagination"),
    ("partial_pagination", "stale_etag"),
    ("429", "500"),
    ("stale_etag", "500"),
    ("partial_pagination", "429"),
)
TOOL_HARD_TOPOLOGIES = (
    "read_aggregate_then_cas_write",
    "paginate_filter_then_batch_reconcile",
    "preflight_lock_retry_then_commit",
    "dual_source_diff_then_idempotent_patch",
)
TOOL_HARD_CONSTRAINTS = (
    "strict_idempotency_key_preservation",
    "preserve_audit_trail_ordering",
    "partial_failure_rollback_guard",
)
# Tool hard capacity: 10 * 6 * 4 * 3 = 720 >= 550

TOOL_SCHEMA_TRAPS = (
    "quoted_function_trap_in_log_field",
    "strict_nested_enum_and_sibling_tool",
    "schema_drift_renamed_cursor_field",
    "integer_vs_string_id_coercion_trap",
    "quoted_function_trap_plus_429_retry",
    "xml_tag_injection_in_ticket_body",
)
TOOL_SCHEMA_STRUCTURES = (
    "nested_array_of_typed_objects",
    "discriminated_union_action_payload",
    "bounded_numeric_and_regex_fields",
    "strict_additional_properties_sibling_pair",
)
TOOL_SCHEMA_SIBLING_PATTERNS = (
    "read_vs_dryrun_vs_apply_triad",
    "v1_legacy_vs_v2_strict_endpoint_pair",
    "bulk_vs_single_entity_mutation_pair",
)
# Tool schema capacity: 10 * 6 * 4 * 3 = 720 >= 550

SPEC_DECODE_CATEGORIES = (
    "protocol_frame_codec",
    "async_to_deterministic_state_machine",
    "legacy_config_v1_to_v3_migration",
    "bytecode_ir_optimizer_pass",
    "incremental_log_structured_index",
    "sql_subset_query_planner",
    "cron_and_rrule_scheduler_refactor",
    "streaming_json_ndjson_validator",
)
SPEC_DECODE_DOMAINS = (
    "kv_cache_gateway",
    "telemetry_collector",
    "artifact_packager",
    "settlement_bus",
    "edge_dns_proxy",
    "queue_broker",
    "policy_engine",
    "metrics_exporter",
    "build_scheduler",
    "replication_router",
)
SPEC_DECODE_TARGETS = (1500, 2000, 2800, 3500)
# Spec decode capacity: 2 * 8 * 10 * 4 = 640 >= 600


def _seed_hash(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()[:12]


def _make_custom_id(workload_id: str, wave: str, index: int) -> str:
    """Create a deterministic Anthropic Batch custom_id (<= 64 chars, [a-zA-Z0-9_-]).

    All wave1-* aliases (wave1-all, wave1-p1, wave1-p2-*, wave1-p3, wave1-p4, full-plan)
    map to canonical prefix 'w1' for Wave 1 workloads so custom_id idempotency works
    across wave aliases and chunk sizes.
    """
    if wave.startswith("wave1-") or (wave == "full-plan" and workload_id not in ("qa_critic", "repair_opus", "repair_sonnet")):
        short_wave = "w1"
    elif wave == "wave2-qa-repair" or (wave == "full-plan" and workload_id in ("qa_critic", "repair_opus", "repair_sonnet")):
        short_wave = "w2"
    elif wave == "wave2-v11-qa-sweep":
        short_wave = "w2v11"
    elif wave == "wave2-v11-surgical-repair":
        short_wave = "w2v11r"
    elif wave == "wave0-recheck":
        short_wave = "w0r"
    else:
        short_wave = wave.replace("wave", "w").replace("-", "_")
    short_wl = {
        "precision_code": "p1_prec",
        "kv128k_skeleton": "p2_skel",
        "kv128k_distractor": "p2_dist",
        "kv128k_decoy": "p2_decy",
        "tool_recovery_hard": "p3_hard",
        "tool_recovery_schema": "p3_schm",
        "spec_decode_suite": "p4_spec",
        "qa_critic": "qa_crit",
        "repair_opus": "rep_ops",
        "repair_sonnet": "rep_snt",
    }.get(workload_id, workload_id[:10])
    cid = f"qc_{short_wave}_{short_wl}_{index:04d}"
    return cid[:64]


def _build_smoke_qa_draft(index: int) -> dict[str, Any]:
    """Build deterministic self-contained draft tasks for Wave 0 Smoke Haiku QA critic calls."""
    pillars = ("precision_code", "kv128k_repo", "tool_recovery", "spec_decode_suite")
    pillar = pillars[index % len(pillars)]
    seed = _seed_hash(f"smoke_qa_draft:{index}")
    task_id = f"qc_smoke_draft_{pillar}_{index:04d}"
    return {
        "task_id": task_id,
        "pillar": pillar,
        "language": "python" if index % 2 == 0 else "rust",
        "difficulty": "hard",
        "title": f"Deterministic diagnostic draft {index} ({seed})",
        "prompt": (
            f"Implement deterministic {pillar} component #{index} (seed {seed}) obeying exact "
            "overflow saturation, tie-breaking by ascending key, and zero side effects. "
            f"Eval-only benchmark item (canary {EVAL_ONLY_CANARY})."
        ),
        "reference_solution": f"def solve_{index}(x: int) -> int:\n    return max(0, min(65535, x + {index % 7}))\n",
        "test_suite": f"assert solve_{index}(0) == {index % 7}\nassert solve_{index}(70000) == 65535\n",
        "mutants": [
            {"id": "m1", "bug_description": "off by one clamp", "code": f"def solve_{index}(x: int) -> int:\n    return max(0, min(65534, x + {index % 7}))\n"},
            {"id": "m2", "bug_description": "missing negative floor", "code": f"def solve_{index}(x: int) -> int:\n    return min(65535, x + {index % 7})\n"},
        ],
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
    }


_STALE_QA_METADATA_KEYS = frozenset({"qa_score", "qa_pass", "qa_issues", "qa_audit", "repair_notes"})

_QA_PILLAR_DIRECTIVES: dict[str, str] = {
    "tool_recovery": (
        "Pillar audit contract (`tool_recovery`): Do NOT require `reference_solution`, `test_suite`, "
        "or `mutants`. Audit `tools` Draft 2020-12 schema strictness, user-facing prompt clarity, "
        "stateful fault/trap recovery alignment with `mock_tool_rules` + `reference_turns` + "
        "`assertions`, and >= 2 realistic failing `negative_trajectories` (2 strong trajectories "
        "satisfy the contract; hidden evaluator fields are never shown to the model)."
    ),
    "precision_code": (
        "Pillar audit contract (`precision_code`): Strictly audit `prompt` precision, "
        "`reference_solution`, boundary/adversarial `test_suite` coverage, and >= 2 non-trivial "
        "compilable `mutants` (2 strong mutants satisfy the contract; hidden evaluator fields are "
        "never shown to the model)."
    ),
    "kv128k_repo": (
        "Pillar audit contract (`kv128k_repo`): Strictly audit `needle_files`, `target_file`, "
        "`reference_solution`, `test_suite`, and >= 2 non-trivial `mutants` (2 strong mutants "
        "satisfy the contract). Exact cross-file constants and rules MUST stay in `needle_files` "
        "(do not require them in `prompt`, penalize `no_leakage` only if `prompt` leaks them, and "
        "never flag hidden evaluator-only fields like `invariants` as leaks)."
    ),
    "spec_decode_suite": (
        "Pillar audit contract (`spec_decode_suite`): Strictly audit `starter_code`, long-output "
        "`reference_solution`, deterministic `test_suite`, and >= 2 non-trivial compact-patch "
        "`mutants` (2 strong mutants satisfy the contract; hidden evaluator fields are never shown "
        "to the model)."
    ),
}


def _qa_pillar_directive(pillar: str) -> str:
    return _QA_PILLAR_DIRECTIVES.get(
        pillar,
        (
            f"Pillar audit contract (`{pillar}`): Audit strictly against this pillar's schema "
            "and verification contract."
        ),
    )


def _strip_assembled_distractors_for_qa(task_obj: dict[str, Any]) -> dict[str, Any]:
    """Strip stale prior QA metadata and guard Haiku QA against >100K assembled repo prompts."""
    cleaned = {k: v for k, v in task_obj.items() if k not in _STALE_QA_METADATA_KEYS}
    serialized = json.dumps(cleaned, sort_keys=True)
    est_tokens = estimate_text_tokens(serialized, apply_inflation=True)
    if est_tokens > HAIKU_MAX_QA_PROMPT_TOKENS:
        raise ValueError(
            f"Candidate task {cleaned.get('task_id')!r} estimates {est_tokens} tokens, exceeding "
            f"Haiku <=100K QA guard ({HAIKU_MAX_QA_PROMPT_TOKENS}). Audit pre-assembly kv128k skeletons "
            "before Gate 3 distractor expansion."
        )
    return cleaned


def build_user_prompt(
    workload_id: str,
    index: int,
    *,
    wave: str = "wave1-all",
    candidate_task: dict[str, Any] | None = None,
    failure_diagnostics: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a deterministic parameterized user prompt and unique seed metadata for a single call."""
    seed = _seed_hash(f"{wave}:{workload_id}:{index}")
    task_id = _make_custom_id(workload_id, wave, index)

    if workload_id == "precision_code":
        lang, cat_idx, dom, archetype = _mixed_radix_select(
            index,
            PRECISION_LANGUAGES,
            tuple(range(12)),
            PRECISION_DOMAINS,
            PRECISION_SUBARCHETYPES,
        )
        cat = PRECISION_SQLITE_CATEGORIES[cat_idx] if lang == "sqlite" else PRECISION_CODE_CATEGORIES[cat_idx]
        diff = ("medium", "hard", "extreme")[(index + cat_idx) % 3]
        seed_tuple = (workload_id, lang, cat, dom, archetype)
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "seed": seed,
            "seed_tuple": list(seed_tuple),
            "language": lang,
            "category": cat,
            "domain": dom,
            "sub_archetype": archetype,
            "difficulty": diff,
        }
        c_note = (
            " For C concurrency/atomics, use <stdatomic.h> and <pthread.h> only (never <threads.h>)."
            if lang == "c"
            else ""
        )
        prompt = (
            f"Generate QuantCliff-128K Pillar 1 (`precision_code`) task `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Trap category: {cat}\n"
            f"Engineering domain: {dom}\n"
            f"Scenario sub-archetype: {archetype}\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: include a complete `reference_solution`, an executable `test_suite`, "
            f"and 2 subtle compilable buggy `mutants` that both fail `test_suite` at runtime.{c_note} "
            "Ensure zero em dashes anywhere in the JSON output."
        )
        return prompt, meta

    if workload_id == "kv128k_skeleton":
        lang, dom, pattern, bug_arch = _mixed_radix_select(
            index,
            ("python", "rust"),
            KV128K_DOMAINS,
            KV128K_INVARIANT_PATTERNS,
            KV128K_BUG_ARCHETYPES,
        )
        diff = ("hard", "extreme", "medium")[index % 3]
        seed_tuple = (workload_id, lang, dom, pattern, bug_arch)
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "seed": seed,
            "seed_tuple": list(seed_tuple),
            "language": lang,
            "domain": dom,
            "invariant_pattern": pattern,
            "bug_archetype": bug_arch,
            "difficulty": diff,
        }
        rust_note = (
            " Include `src/lib.rs` declaring `pub mod ...;` for sibling files and append `#[cfg(test)] mod tests` as `test_suite`."
            if lang == "rust"
            else ""
        )
        prompt = (
            f"Generate QuantCliff-128K Pillar 2 (`kv128k_repo`) cross-file bug skeleton `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Repository domain: {dom}\n"
            f"Cross-file needle invariant pattern: {pattern}\n"
            f"Bug archetype: {bug_arch}\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: author at least 3 `needle_files` where solving `target_file` requires "
            "reading exact constants and rules from the other needle files, patch ONLY `target_file` "
            f"in `reference_solution` and `mutants`, include executable `test_suite`, and 2 compilable failing `mutants`.{rust_note} Zero em dashes."
        )
        return prompt, meta

    if workload_id == "kv128k_distractor":
        lang, dom, subsys, style = _mixed_radix_select(
            index,
            ("python", "rust"),
            KV128K_DOMAINS,
            KV128K_DISTRACTOR_SUBSYSTEMS,
            KV128K_DISTRACTOR_STYLES,
        )
        seed_tuple = (workload_id, lang, dom, subsys, style)
        meta = {
            "module_id": task_id,
            "workload_id": workload_id,
            "kind": "distractor",
            "seed": seed,
            "seed_tuple": list(seed_tuple),
            "language": lang,
            "domain": dom,
            "subsystem": subsys,
            "style": style,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 2 (`distractor`) module `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Domain: {dom}\n"
            f"Subsystem: {subsys}\n"
            f"Architectural style: {style}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Make this a clean realistic production distractor module under modules/ with 180 to 320 lines. Zero em dashes."
        )
        return prompt, meta

    if workload_id == "kv128k_decoy":
        lang, dom, decoy_arch, era = _mixed_radix_select(
            index,
            ("python", "rust"),
            KV128K_DOMAINS,
            KV128K_DECOY_ARCHETYPES,
            KV128K_DECOY_ERAS,
        )
        seed_tuple = (workload_id, lang, dom, decoy_arch, era)
        meta = {
            "module_id": task_id,
            "workload_id": workload_id,
            "kind": "decoy",
            "seed": seed,
            "seed_tuple": list(seed_tuple),
            "language": lang,
            "domain": dom,
            "decoy_archetype": decoy_arch,
            "legacy_era": era,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 2 (`decoy`) module `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Domain: {dom}\n"
            f"Adversarial decoy archetype: {decoy_arch}\n"
            f"Legacy/staging context: {era}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Make this an adversarial near-miss decoy under compat/ with realistic legacy or staging "
            "constants that could mislead a degraded KV cache, and explain the trap in `decoy_trap_note`. Zero em dashes."
        )
        return prompt, meta

    if workload_id == "tool_recovery_hard":
        dom, faults, topo, constraint = _mixed_radix_select(
            index,
            TOOL_RECOVERY_DOMAINS,
            TOOL_HARD_FAULTS,
            TOOL_HARD_TOPOLOGIES,
            TOOL_HARD_CONSTRAINTS,
        )
        diff = ("hard", "extreme")[index % 2]
        seed_tuple = (workload_id, dom, faults, topo, constraint)
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "subtier": "stateful_trap",
            "seed": seed,
            "seed_tuple": [workload_id, dom, list(faults), topo, constraint],
            "domain": dom,
            "faults": list(faults),
            "topology": topo,
            "constraint": constraint,
            "difficulty": diff,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 3a (`tool_recovery` stateful trap) task `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Domain: {dom}\n"
            f"Required injected failures: {', '.join(faults)}\n"
            f"Execution topology: {topo}\n"
            f"Recovery constraint: {constraint}\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: define 4 to 8 strict OpenAI function tools, deterministic `initial_state`, "
            "`mock_tool_rules` injecting the listed faults (at least one fault rule MUST fire during `reference_turns`), "
            "a valid multi-turn `reference_turns`, at least 2 failing `negative_trajectories`, and programmatic `assertions`. Zero em dashes."
        )
        return prompt, meta

    if workload_id == "tool_recovery_schema":
        dom, trap, struct_pat, sib_pat = _mixed_radix_select(
            index,
            TOOL_RECOVERY_DOMAINS,
            TOOL_SCHEMA_TRAPS,
            TOOL_SCHEMA_STRUCTURES,
            TOOL_SCHEMA_SIBLING_PATTERNS,
        )
        diff = ("medium", "hard")[index % 2]
        seed_tuple = (workload_id, dom, trap, struct_pat, sib_pat)
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "subtier": "strict_schema",
            "seed": seed,
            "seed_tuple": list(seed_tuple),
            "domain": dom,
            "schema_trap": trap,
            "payload_structure": struct_pat,
            "sibling_pattern": sib_pat,
            "difficulty": diff,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 3b (`tool_recovery` strict schema trap) task `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Domain: {dom}\n"
            f"Primary schema/parser trap: {trap}\n"
            f"Schema payload structure: {struct_pat}\n"
            f"Sibling tool disambiguation pattern: {sib_pat}\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: strict Draft 2020-12 OpenAI tool schemas with additionalProperties=false, "
            "deterministic `mock_tool_rules` with at least one triggered fault/trap rule, passing `reference_turns`, "
            "at least 2 failing `negative_trajectories`, and programmatic `assertions`. Zero em dashes."
        )
        return prompt, meta

    if workload_id == "spec_decode_suite":
        lang, cat, dom, target_tokens = _mixed_radix_select(
            index,
            ("python", "rust"),
            SPEC_DECODE_CATEGORIES,
            SPEC_DECODE_DOMAINS,
            SPEC_DECODE_TARGETS,
        )
        diff = ("medium", "hard", "extreme")[index % 3]
        seed_tuple = (workload_id, lang, cat, dom, target_tokens)
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "seed": seed,
            "seed_tuple": list(seed_tuple),
            "language": lang,
            "category": cat,
            "domain": dom,
            "target_output_tokens": target_tokens,
            "difficulty": diff,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 4 (`spec_decode_suite`) long-output task `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Category: {cat}\n"
            f"Engineering domain: {dom}\n"
            f"Target output length: {target_tokens} tokens (range 1500 to 3500)\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: include `starter_code`, complete modular `reference_solution`, deterministic "
            "`test_suite`, and 2 subtle compilable buggy `mutants` expressed as compact `patches` "
            "(unique find/replace edits against `reference_solution`) that fail `test_suite`. Zero em dashes."
        )
        return prompt, meta

    if workload_id == "qa_critic":
        task_obj = candidate_task if candidate_task is not None else _build_smoke_qa_draft(index)
        task_obj = _strip_assembled_distractors_for_qa(task_obj)
        audited_id = str(task_obj.get("task_id") or task_id)
        audited_pillar = str(task_obj.get("pillar", "unknown"))
        meta = {
            "task_id": audited_id,
            "workload_id": workload_id,
            "seed": seed,
            "audited_pillar": audited_pillar,
        }
        prompt = (
            f"Audit QuantCliff-128K candidate task `{audited_id}` (pillar=`{audited_pillar}`).\n"
            f"{_qa_pillar_directive(audited_pillar)}\n"
            f"Compliance: return compact JSON only, set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\", "
            "max 3 concise issues (<=140 chars each), repair_hint <=240 chars, zero em dashes.\n"
            "CANDIDATE TASK JSON:\n"
            + json.dumps(task_obj, sort_keys=True)
        )
        return prompt, meta

    if workload_id in ("repair_opus", "repair_sonnet"):
        raw_task = candidate_task if candidate_task is not None else _build_smoke_qa_draft(index)
        task_obj = {k: v for k, v in raw_task.items() if k not in _STALE_QA_METADATA_KEYS}
        repaired_id = str(task_obj.get("task_id") or task_id)
        diags = failure_diagnostics or ["Strengthen edge-case tests so both mutants fail cleanly."]
        meta = {
            "task_id": repaired_id,
            "workload_id": workload_id,
            "seed": seed,
            "repaired_pillar": str(task_obj.get("pillar", "unknown")),
        }
        prompt = (
            f"Repair QuantCliff-128K task `{repaired_id}` to fix all listed diagnostics.\n"
            f"Compliance: preserve task_id, set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\". Zero em dashes.\n"
            "DIAGNOSTICS:\n"
            + "\n".join(f"- {d}" for d in diags)
            + "\n\nORIGINAL CANDIDATE JSON:\n"
            + json.dumps(task_obj, sort_keys=True)
        )
        return prompt, meta

    raise ValueError(f"Unknown workload_id: {workload_id!r}")


def build_batch_request(
    workload_id: str,
    index: int,
    *,
    wave: str = "wave1-all",
    candidate_task: dict[str, Any] | None = None,
    failure_diagnostics: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one Anthropic Message Batches request item plus local tracking metadata."""
    tier = WORKLOAD_TIERS.get(workload_id)
    if tier is None:
        raise ValueError(f"Unknown workload_id: {workload_id!r}")

    system_text = SYSTEM_PROMPTS[workload_id]
    user_text, seed_meta = build_user_prompt(
        workload_id,
        index,
        wave=wave,
        candidate_task=candidate_task,
        failure_diagnostics=failure_diagnostics,
    )
    custom_id = _make_custom_id(workload_id, wave, index)
    req_max_tokens = (
        min(tier.max_tokens, V11_SURGICAL_REPAIR_MAX_TOKENS)
        if wave == "wave2-v11-surgical-repair"
        else tier.max_tokens
    )

    request_item = {
        "custom_id": custom_id,
        "params": {
            "model": tier.model,
            "max_tokens": req_max_tokens,
            "inference_geo": INFERENCE_GEO,
            "thinking": {"type": tier.thinking_type},
            "output_config": {"effort": tier.effort},
            "system": [
                {
                    "type": "text",
                    "text": system_text,
                    "cache_control": dict(PROMPT_CACHE_CONTROL),
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": user_text,
                }
            ],
        },
    }
    meta = {
        "custom_id": custom_id,
        "wave": wave,
        "workload_id": workload_id,
        "pillar": tier.pillar,
        "model": tier.model,
        "effort": tier.effort,
        "index": index,
        "seed_meta": seed_meta,
    }
    return request_item, meta


def build_wave_requests(
    wave: str,
    *,
    limit_per_workload: int | None = None,
    qa_candidates: list[dict[str, Any]] | None = None,
    repair_items: list[tuple[dict[str, Any], list[str], str]] | None = None,
    allow_synthetic_for_estimate: bool = False,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Generate the deterministic ordered list of (batch_request, meta) pairs for a wave."""
    if wave not in WAVE_PROFILES:
        raise ValueError(f"Unknown wave {wave!r}. Valid waves: {sorted(WAVE_PROFILES)}")

    profile = WAVE_PROFILES[wave]
    items: list[tuple[dict[str, Any], dict[str, Any]]] = []

    if wave in ("wave2-qa-repair", "wave2-v11-qa-sweep", "wave2-v11-surgical-repair"):
        if wave == "wave2-v11-qa-sweep" and repair_items:
            raise ValueError(
                "wave2-v11-qa-sweep is a QA-only wave and does not accept --repair-input."
            )
        if wave == "wave2-v11-surgical-repair" and qa_candidates:
            raise ValueError(
                "wave2-v11-surgical-repair is a repair-only wave and does not accept --qa-input."
            )
        has_real = bool(qa_candidates) or bool(repair_items)
        if not has_real and not allow_synthetic_for_estimate:
            if wave == "wave2-v11-qa-sweep":
                req_flag = "--qa-input"
            elif wave == "wave2-v11-surgical-repair":
                req_flag = "--repair-input"
            else:
                req_flag = "--qa-input and/or --repair-input"
            raise ValueError(
                f"{wave} requires {req_flag} for live submission "
                "(refusing to submit synthetic placeholder drafts)."
            )
        if has_real:
            if qa_candidates:
                count = len(qa_candidates) if limit_per_workload is None else min(len(qa_candidates), limit_per_workload)
                for idx in range(count):
                    items.append(
                        build_batch_request("qa_critic", idx, wave=wave, candidate_task=qa_candidates[idx])
                    )
            if repair_items:
                opus_idx = 0
                sonnet_idx = 0
                for task_obj, diags, tier_kind in repair_items:
                    wl = "repair_opus" if tier_kind == "opus" else "repair_sonnet"
                    cur = opus_idx if wl == "repair_opus" else sonnet_idx
                    if limit_per_workload is not None and cur >= limit_per_workload:
                        continue
                    items.append(
                        build_batch_request(
                            wl,
                            cur,
                            wave=wave,
                            candidate_task=task_obj,
                            failure_diagnostics=diags,
                        )
                    )
                    if wl == "repair_opus":
                        opus_idx += 1
                    else:
                        sonnet_idx += 1
            return items

    for workload_id, planned_count in profile.items():
        count = planned_count if limit_per_workload is None else min(planned_count, limit_per_workload)
        for idx in range(count):
            items.append(build_batch_request(workload_id, idx, wave=wave))
    return items
