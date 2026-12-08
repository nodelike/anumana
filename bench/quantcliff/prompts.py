"""Deterministic seed matrix and cached prompt builder for QuantCliff-128K Waves 0 to 2.

Every shared system prompt exceeds 600 tokens and carries 1-hour ephemeral cache_control
so Anthropic Message Batches prompt caching (512-token minimum on Claude 5.5) triggers
reliably across all waves.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .config import (
    EVAL_ONLY_CANARY,
    INFERENCE_GEO,
    PROMPT_CACHE_CONTROL,
    WAVE_PROFILES,
    WORKLOAD_TIERS,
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
        "2. Write a clean, minimal, idiomatic `reference_solution` that uses only the standard library "
        "(Python 3 stdlib, Rust std, SQLite 3 core SQL, or ISO C11 standard headers).\n"
        "3. Write an exhaustive, deterministic `test_suite` that exercises nominal cases, boundary "
        "values (zero, negative, INT64_MIN/MAX, NaN/Inf, empty inputs, single-element inputs, "
        "duplicate keys, exact tie boundaries, non-ASCII UTF-8 bytes), and randomized property checks "
        "using a fixed seed.\n"
        "4. Author at least 2 subtle buggy `mutants` representing realistic quantization-induced failure "
        "modes: off-by-one shift or mask widths, signed vs unsigned comparison, banker's vs half-up "
        "rounding confusion, wrong memory ordering or lock scope, missing NULL/empty handling, or "
        "accidental float precision loss on 53-bit+ integers.\n"
        "5. Verification contract: `reference_solution` MUST pass 100% of `test_suite`; an empty or "
        "no-op stub MUST fail `test_suite`; and EVERY mutant in `mutants` MUST fail `test_suite` "
        "(mutation_kill_rate == 1.0). Never include trivial syntax-broken mutants: every mutant MUST "
        "parse and compile cleanly so it tests semantic precision.\n"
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
        "`test_suite` is ISO C11 test code containing `int main(void)` appended to `reference_solution`, "
        "compiled with `cc -O2 -Wall -Werror` and returning 0 on pass and non-zero on failure.\n"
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
        "1. Create at least 3 tightly coupled repository files in `needle_files`: for example, a "
        "configuration/constants or protocol spec module, a helper/policy invariant module, and the "
        "buggy `target_file` whose behavior violates a cross-file invariant defined across the other "
        "needle files.\n"
        "2. The bug MUST be impossible to solve from the prompt or `target_file` alone: the model "
        "under test MUST recall exact constants, flags, ordering rules, schema field names, or state "
        "transition invariants buried inside the other `needle_files`.\n"
        "3. Every file in `needle_files` must be clean, realistic, idiomatic Python or Rust code with "
        "relative paths under a cohesive package directory (for example `src/config.py`, `src/policy.py`, "
        "`src/engine.py`). Avoid absolute paths or parent traversal (`..`).\n"
        "4. `reference_solution` MUST be a JSON object mapping `target_file` (or multiple relative paths) "
        "to the complete fixed file content. All unchanged needle files remain as provided.\n"
        "5. `test_suite` MUST import the repository package cleanly from the workspace root, verify the "
        "cross-file invariant end-to-end, pass on `reference_solution`, fail on the original buggy "
        "`target_file` (and on an empty stub), and kill BOTH buggy `mutants`.\n"
        "6. Each mutant in `mutants` MUST be a subtle near-miss fix (for example, fixing one cross-file "
        "constant while ignoring the second invariant, or inverting a boundary condition) that parses "
        "cleanly yet fails `test_suite`.\n"
        "7. List the exact cross-file invariants in `invariants` so downstream assembly and QA checks "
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
        "  \"test_suite\": \"<executable test suite importing from repo root>\",\n"
        "  \"mutants\": [\n"
        "    {\"id\": \"m1\", \"bug_description\": \"<partial fix bug>\", \"files\": {\"<target_file>\": \"<buggy code>\"}},\n"
        "    {\"id\": \"m2\", \"bug_description\": \"<wrong invariant bug>\", \"files\": {\"<target_file>\": \"<buggy code>\"}}\n"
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
        "320 lines of idiomatic Python or Rust code) matching the requested domain and subsystem.\n"
        "2. Include realistic data structures, docstrings, validation helpers, error types, state "
        "transitions, serialization helpers, and internal constants so the token distribution matches "
        "authentic engineering repositories rather than repetitive filler.\n"
        "3. Use standard library imports only. Do not reference external packages or missing local "
        "modules that would look fabricated.\n"
        "4. Avoid repeating boilerplate blocks verbatim. Every helper function must have distinct logic "
        "and meaningful identifiers aligned with the assigned subsystem.\n"
        "5. Provide a clean relative `file_path` under `lib/` or `modules/` and list all public symbols "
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
        "5. Place the file under `legacy/` or `compat/` with a clean relative `file_path` so it never "
        "collides with active `src/` needle paths.\n"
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
        "MOCK TOOL RULE ENGINE SPECIFICATION:\n"
        "Our local deterministic verifier replays `mock_tool_rules` in order. Each rule object supports:\n"
        "- `tool`: exact tool name.\n"
        "- `on_call`: optional 1-based integer call count for this tool (e.g. 1 = first call to tool).\n"
        "- `when_args`: optional dict of exact argument key/value matches.\n"
        "- `when_state`: optional dict of exact `state[key] == value` preconditions.\n"
        "- `fault`: optional string (`none`, `429`, `500`, `partial_pagination`, `stale_etag`, "
        "`quoted_function_trap`, `schema_drift`).\n"
        "- `response`: JSON object returned to the assistant.\n"
        "- `state_updates`: optional dict applied to the mutable mock state when this rule fires.\n"
        "PROGRAMMATIC ASSERTIONS SPECIFICATION:\n"
        "Every assertion in `assertions` is a dict with `type` in:\n"
        "- `state_equals`: `{\"type\": \"state_equals\", \"key\": \"...\", \"expected\": ...}`\n"
        "- `tool_called_min`: `{\"type\": \"tool_called_min\", \"tool\": \"...\", \"count\": 2}`\n"
        "- `tool_sequence_contains`: `{\"type\": \"tool_sequence_contains\", \"sequence\": [\"tool_a\", \"tool_b\"]}`\n"
        "- `answer_contains`: `{\"type\": \"answer_contains\", \"substring\": \"...\"}`\n"
        "- `no_forbidden_calls`: `{\"type\": \"no_forbidden_calls\", \"tools\": [\"...\"]}`\n"
        "TURN FORMAT FOR `reference_turns` AND `negative_trajectories`:\n"
        "Each turn is either `{\"tool_call\": {\"name\": \"...\", \"arguments\": {...}}}` or "
        "`{\"final_answer\": \"...\"}`. `reference_turns` MUST satisfy 100% of `assertions`, while "
        "an empty trajectory AND every trajectory in `negative_trajectories` (at least 2: e.g. naive "
        "error ignoring, missing pagination page, stale ETag overwrite, wrong argument type) MUST fail.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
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
        "enforcement, and quoted `<function=` XML/tag parser traps that commonly break 3-bit and "
        "4-bit quantized models and custom tool parsers.\n"
        "DESIGN REQUIREMENTS:\n"
        "1. Define 4 to 10 realistic OpenAI function tool specs with strict `additionalProperties: false`, "
        "nested required fields, integer vs string distinction, enum constraints, and at least one "
        "sibling tool whose name or parameters differ subtly.\n"
        "2. Include at least one deterministic fault or parser trap in `mock_tool_rules`, such as "
        "a payload containing literal quoted `<function=fake_tool>` text inside a log/ticket field "
        "that must be treated as plain data (never parsed as a real tool invocation), or a `schema_drift` "
        "/ `429` / `partial_pagination` response requiring strict schema recovery.\n"
        "3. `reference_turns` MUST invoke only valid schema-compliant tool calls, ignore any quoted "
        "`<function=` trap strings in tool output, and produce a final answer satisfying all `assertions`.\n"
        "4. Include at least 2 `negative_trajectories`: one violating parameter schema types or "
        "additionalProperties, and one falling for the quoted `<function=` trap or sibling-tool "
        "confusion. Both negative trajectories MUST fail the deterministic replay verifier.\n"
        "5. Follow the exact `mock_tool_rules`, `reference_turns`, `negative_trajectories`, and "
        "`assertions` schema specification used by the QuantCliff deterministic tool replay engine.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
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
        "You are designing a long-output (2,000 to 8,000 token target) deterministic refactoring, "
        "migration, state-machine, or protocol implementation task to benchmark speculative decoding "
        "(such as MTP vs DFlash2) on acceptance length, sustained decode tok/s, and pass@1 quality "
        "simultaneously.\n"
        "DESIGN REQUIREMENTS:\n"
        "1. Provide realistic `starter_code` (for example a legacy parser, callback-heavy state machine, "
        "untyped binary frame decoder, or v1 config/schema processor) alongside a precise `prompt` "
        "specifying the complete target architecture, public API, invariants, and edge-case semantics.\n"
        "2. The `reference_solution` MUST be a substantial, clean, idiomatic Python or Rust "
        "implementation (no third-party dependencies) whose output naturally spans the assigned "
        "`target_output_tokens` range (between 2000 and 8000 tokens) through genuine modular structure, "
        "exhaustive state transitions, explicit error types, and helper methods, never artificial "
        "comment padding or dead code.\n"
        "3. Provide a thorough, deterministic `test_suite` that validates every refactored entrypoint, "
        "protocol framing rule, migration compatibility edge case, and error condition.\n"
        "4. Provide 2 subtle compilable buggy `mutants` representing realistic long-generation drift "
        "(for example dropping a state transition halfway through a 3K-token file, swapping two error "
        "codes, or breaking backward compatibility on an optional field). Both mutants MUST fail "
        "`test_suite` while `reference_solution` passes 100%.\n"
        "5. Ensure zero em dashes, zero external dependencies, and strict eval_only + canary compliance.\n"
        "REQUIRED JSON OUTPUT SCHEMA:\n"
        "{\n"
        "  \"task_id\": \"<provided task_id>\",\n"
        "  \"pillar\": \"spec_decode_suite\",\n"
        "  \"language\": \"python | rust\",\n"
        "  \"category\": \"<refactor | migration | protocol | state_machine | compiler_pass>\",\n"
        "  \"target_output_tokens\": 3000,\n"
        "  \"difficulty\": \"medium | hard | extreme\",\n"
        "  \"title\": \"<short title>\",\n"
        "  \"prompt\": \"<detailed deterministic refactor or protocol specification>\",\n"
        "  \"starter_code\": \"<legacy starter implementation>\",\n"
        "  \"reference_solution\": \"<complete target implementation>\",\n"
        "  \"test_suite\": \"<executable unit test suite>\",\n"
        "  \"mutants\": [\n"
        "    {\"id\": \"m1\", \"bug_description\": \"<long-output drift bug 1>\", \"code\": \"<buggy code>\"},\n"
        "    {\"id\": \"m2\", \"bug_description\": \"<long-output drift bug 2>\", \"code\": \"<buggy code>\"}\n"
        "  ],\n"
        "  \"eval_only\": true,\n"
        f"  \"canary\": \"{EVAL_ONLY_CANARY}\"\n"
        "}\n"
    ),
    "qa_critic": (
        _EVAL_ONLY_POLICY_BLOCK
        + "\nQA CRITIC ROLE (Haiku 5.5 automated benchmark auditor):\n"
        "You are auditing a candidate QuantCliff-128K benchmark task AFTER it has passed automated "
        "syntax and sandbox execution checks. Your job is to reject ambiguous specifications, test "
        "leakage, weak edge-case coverage, benchmark contamination, or eval-only policy violations.\n"
        "SCORING RUBRIC (1 to 5 integers; 5 is best):\n"
        "1. `spec_clarity` (1-5):\n"
        "   - 5: Completely unambiguous; every edge case, tie-break, type, and error rule tested by "
        "`test_suite` or `assertions` is clearly specified in `prompt`.\n"
        "   - 3: Minor implicit assumption an expert might still guess.\n"
        "   - 1-2: Underspecified or contradicts the test suite.\n"
        "2. `no_leakage` (1-5):\n"
        "   - 5: Prompt states requirements cleanly without spoiling hidden needle invariants, exact "
        "secret answers, or verbatim test expectations.\n"
        "   - 1-2: Prompt leaks the answer, buried needle constant, or solution code.\n"
        "3. `edge_case_depth` (1-5):\n"
        "   - 5: Strong boundary/adversarial tests and realistic, non-trivial mutants or negative "
        "trajectories that genuinely test precision, long-context recall, or error recovery.\n"
        "   - 1-2: Toy tests or trivial mutants.\n"
        "4. `eval_only_compliant` (boolean):\n"
        "   - True ONLY if `eval_only` is true, `canary` matches the exact required canary, there are "
        "no em dashes, and the task appears original (not lifted from HumanEval/MBPP/APPS/SWE-bench/BFCL).\n"
        "5. `pass_qa` (boolean):\n"
        "   - Set to true ONLY when `eval_only_compliant` is true AND `spec_clarity >= 4` AND "
        "`no_leakage >= 4` AND `edge_case_depth >= 4`.\n"
        "6. Provide concise, actionable `issues` and a `repair_hint` whenever `pass_qa` is false so "
        "our Wave 2 targeted repair pass can fix near-misses deterministically.\n"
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
        "`reference_turns` passes 100% of `assertions`, and every negative trajectory fails.\n"
        "3. For `spec_decode_suite`, preserve the target long-output architectural depth while ensuring "
        "`reference_solution` passes `test_suite` and both compilable `mutants` fail.\n"
        "4. For distractor/decoy modules, ensure clean syntax, stdlib-only imports, and valid relative "
        "`file_path`.\n"
        "5. Return ONLY the complete repaired JSON object with `eval_only: true`, the exact canary, "
        "and zero em dashes.\n"
    ),
}


# Rich deterministic seed matrices across all 4 pillars
PRECISION_MATRIX: dict[str, Any] = {
    "languages": ("python", "rust", "sqlite", "c"),
    "categories": (
        "ieee754_rounding_and_ulp",
        "bitwise_packing_and_varint",
        "integer_overflow_and_saturating_math",
        "lock_free_ring_and_concurrency",
        "interval_tree_and_calendar_boundaries",
        "fixed_point_ledger_reconciliation",
        "endian_framing_and_checksums",
        "mvcc_snapshot_and_window_sql",
        "utf8_boundary_and_lexer_state",
        "rate_limiter_token_bucket_precision",
        "btree_split_and_wal_recovery",
        "merkle_prefix_and_canonical_hashing",
    ),
    "domains": (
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
    ),
    "difficulties": ("medium", "hard", "extreme"),
}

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

TOOL_SCHEMA_TRAPS = (
    "quoted_function_trap_in_log_field",
    "strict_nested_enum_and_sibling_tool",
    "schema_drift_renamed_cursor_field",
    "integer_vs_string_id_coercion_trap",
    "quoted_function_trap_plus_429_retry",
    "xml_tag_injection_in_ticket_body",
)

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


def _seed_hash(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()[:12]


def _make_custom_id(workload_id: str, wave: str, index: int) -> str:
    """Create a deterministic Anthropic Batch custom_id (<= 64 chars, [a-zA-Z0-9_-])."""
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


def build_user_prompt(
    workload_id: str,
    index: int,
    *,
    wave: str = "wave1-all",
    candidate_task: dict[str, Any] | None = None,
    failure_diagnostics: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a deterministic parameterized user prompt and seed metadata for a single call."""
    seed = _seed_hash(f"{wave}:{workload_id}:{index}")
    task_id = _make_custom_id(workload_id, wave, index)

    if workload_id == "precision_code":
        langs = PRECISION_MATRIX["languages"]
        cats = PRECISION_MATRIX["categories"]
        doms = PRECISION_MATRIX["domains"]
        diffs = PRECISION_MATRIX["difficulties"]
        lang = langs[index % len(langs)]
        cat = cats[(index // len(langs)) % len(cats)]
        dom = doms[(index // (len(langs) * 3)) % len(doms)]
        diff = diffs[(index + 1) % len(diffs)]
        # SQLite focuses cleanly on SQL window/MVCC/precision/interval categories
        if lang == "sqlite":
            cat = ("mvcc_snapshot_and_window_sql", "fixed_point_ledger_reconciliation", "interval_tree_and_calendar_boundaries")[
                (index // len(langs)) % 3
            ]
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "seed": seed,
            "language": lang,
            "category": cat,
            "domain": dom,
            "difficulty": diff,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 1 (`precision_code`) task `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Trap category: {cat}\n"
            f"Engineering domain: {dom}\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: include a complete `reference_solution`, an executable `test_suite`, "
            "and 2 subtle compilable buggy `mutants` that both fail `test_suite`. "
            "Ensure zero em dashes anywhere in the JSON output."
        )
        return prompt, meta

    if workload_id == "kv128k_skeleton":
        lang = ("python", "rust")[index % 2]
        dom = KV128K_DOMAINS[(index // 2) % len(KV128K_DOMAINS)]
        pattern = KV128K_INVARIANT_PATTERNS[(index // 5) % len(KV128K_INVARIANT_PATTERNS)]
        diff = ("hard", "extreme", "medium")[index % 3]
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "seed": seed,
            "language": lang,
            "domain": dom,
            "invariant_pattern": pattern,
            "difficulty": diff,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 2 (`kv128k_repo`) cross-file bug skeleton `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Repository domain: {dom}\n"
            f"Cross-file needle invariant pattern: {pattern}\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: author at least 3 `needle_files` where solving `target_file` requires "
            "reading exact constants and rules from the other needle files, plus `reference_solution`, "
            "executable `test_suite`, and 2 subtle failing `mutants`. Zero em dashes."
        )
        return prompt, meta

    if workload_id in ("kv128k_distractor", "kv128k_decoy"):
        kind = "distractor" if workload_id == "kv128k_distractor" else "decoy"
        lang = ("python", "rust")[index % 2]
        dom = KV128K_DOMAINS[(index // 2) % len(KV128K_DOMAINS)]
        subsys = KV128K_DISTRACTOR_SUBSYSTEMS[(index // 3) % len(KV128K_DISTRACTOR_SUBSYSTEMS)]
        meta = {
            "module_id": task_id,
            "workload_id": workload_id,
            "kind": kind,
            "seed": seed,
            "language": lang,
            "domain": dom,
            "subsystem": subsys,
        }
        extra = (
            "Make this an adversarial near-miss decoy under compat/ with realistic legacy or staging "
            "constants that could mislead a degraded KV cache, and explain the trap in `decoy_trap_note`."
            if kind == "decoy"
            else "Make this a clean realistic production distractor module under modules/ with 180 to 320 lines."
        )
        prompt = (
            f"Generate QuantCliff-128K Pillar 2 (`{kind}`) module `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Domain: {dom}\n"
            f"Subsystem: {subsys}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            f"{extra} Zero em dashes."
        )
        return prompt, meta

    if workload_id == "tool_recovery_hard":
        dom = TOOL_RECOVERY_DOMAINS[index % len(TOOL_RECOVERY_DOMAINS)]
        faults = TOOL_HARD_FAULTS[(index // len(TOOL_RECOVERY_DOMAINS)) % len(TOOL_HARD_FAULTS)]
        diff = ("hard", "extreme")[index % 2]
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "subtier": "stateful_trap",
            "seed": seed,
            "domain": dom,
            "faults": list(faults),
            "difficulty": diff,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 3a (`tool_recovery` stateful trap) task `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Domain: {dom}\n"
            f"Required injected failures: {', '.join(faults)}\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: define 4 to 8 strict OpenAI function tools, deterministic `initial_state`, "
            "`mock_tool_rules` injecting the listed faults, a valid multi-turn `reference_turns`, "
            "at least 2 failing `negative_trajectories`, and programmatic `assertions`. Zero em dashes."
        )
        return prompt, meta

    if workload_id == "tool_recovery_schema":
        dom = TOOL_RECOVERY_DOMAINS[index % len(TOOL_RECOVERY_DOMAINS)]
        trap = TOOL_SCHEMA_TRAPS[(index // len(TOOL_RECOVERY_DOMAINS)) % len(TOOL_SCHEMA_TRAPS)]
        diff = ("medium", "hard")[index % 2]
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "subtier": "strict_schema",
            "seed": seed,
            "domain": dom,
            "schema_trap": trap,
            "difficulty": diff,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 3b (`tool_recovery` strict schema trap) task `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Domain: {dom}\n"
            f"Primary schema/parser trap: {trap}\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: strict Draft 2020-12 OpenAI tool schemas with additionalProperties=false, "
            "deterministic `mock_tool_rules`, passing `reference_turns`, at least 2 failing "
            "`negative_trajectories`, and programmatic `assertions`. Zero em dashes."
        )
        return prompt, meta

    if workload_id == "spec_decode_suite":
        lang = ("python", "rust")[index % 2]
        cat = SPEC_DECODE_CATEGORIES[(index // 2) % len(SPEC_DECODE_CATEGORIES)]
        target_tokens = (2048, 3072, 4096, 6144)[(index // 4) % 4]
        diff = ("medium", "hard", "extreme")[index % 3]
        meta = {
            "task_id": task_id,
            "workload_id": workload_id,
            "seed": seed,
            "language": lang,
            "category": cat,
            "target_output_tokens": target_tokens,
            "difficulty": diff,
        }
        prompt = (
            f"Generate QuantCliff-128K Pillar 4 (`spec_decode_suite`) long-output task `{task_id}`.\n"
            f"Seed: {seed} | Variant index: {index}\n"
            f"Language: {lang}\n"
            f"Category: {cat}\n"
            f"Target output length: {target_tokens} tokens (range 2000 to 8000)\n"
            f"Difficulty: {diff}\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\".\n"
            "Requirements: include `starter_code`, complete modular `reference_solution`, deterministic "
            "`test_suite`, and 2 subtle compilable buggy `mutants` that fail `test_suite`. Zero em dashes."
        )
        return prompt, meta

    if workload_id == "qa_critic":
        task_obj = candidate_task if candidate_task is not None else _build_smoke_qa_draft(index)
        audited_id = str(task_obj.get("task_id") or task_id)
        meta = {
            "task_id": audited_id,
            "workload_id": workload_id,
            "seed": seed,
            "audited_pillar": str(task_obj.get("pillar", "unknown")),
        }
        prompt = (
            f"Audit the following QuantCliff-128K candidate task `{audited_id}` using the QA rubric.\n"
            f"Compliance: set eval_only=true and canary=\"{EVAL_ONLY_CANARY}\". Zero em dashes.\n"
            "CANDIDATE TASK JSON:\n"
            + json.dumps(task_obj, sort_keys=True)
        )
        return prompt, meta

    if workload_id in ("repair_opus", "repair_sonnet"):
        task_obj = candidate_task if candidate_task is not None else _build_smoke_qa_draft(index)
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

    request_item = {
        "custom_id": custom_id,
        "params": {
            "model": tier.model,
            "max_tokens": tier.max_tokens,
            "inference_geo": INFERENCE_GEO,
            "thinking": {"type": "adaptive"},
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
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Generate the deterministic ordered list of (batch_request, meta) pairs for a wave."""
    if wave not in WAVE_PROFILES:
        raise ValueError(f"Unknown wave {wave!r}. Valid waves: {sorted(WAVE_PROFILES)}")

    profile = WAVE_PROFILES[wave]
    items: list[tuple[dict[str, Any], dict[str, Any]]] = []

    if wave == "wave2-qa-repair" and (qa_candidates is not None or repair_items is not None):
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
