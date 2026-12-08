"""Gate 3: Exact 16K/32K/64K/128K token repository assembler for Pillar 2 (kv128k_repo).

Uses a local Qwen4 tokenizer via `tokenizers`, `tiktoken` (`tiktoken.model` +
`tokenizer_config.json`), or `transformers` when installed and configured, or a
deterministic documented fallback tokenizer (`qwen4_fallback_regex_v1`) that records
exact measured token counts and needle depth metadata.

Places invariant needle files at `needle_depth` and places `target_file` near the end
right before TASK INSTRUCTIONS to maximize cross-file KV recall distance.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .config import (
    EVAL_ONLY_CANARY,
    KV128K_BUCKETS,
    KV128K_NEEDLE_DEPTHS,
    KV128K_TOLERANCE_RATIO,
)

_FALLBACK_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]{0,11}|[0-9]{1,3}|[ \t]+|\n|[^\sA-Za-z0-9_]"
)

# Exact Qwen4 BPE pretokenization regex and vocabulary layout (248,044 base + 276 special/reserved = 248,320)
_QWEN4_DEFAULT_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_QWEN4_BASE_VOCAB_SIZE = 248044
_QWEN4_RESERVED_SPECIAL_TOKENS = 276


class TokenCounter:
    """Tokenizer wrapper supporting local Qwen4 tokenizer with deterministic documented fallback."""

    def __init__(self, tokenizer_path: str | Path | None = None) -> None:
        env_path = os.environ.get("QWEN4_TOKENIZER_PATH")
        chosen = str(tokenizer_path or env_path or "").strip()
        self.tokenizer_name = "qwen4_fallback_regex_v1"
        self.is_exact_qwen4 = False
        self._backend: Any = None
        self._backend_kind: str = "fallback"

        if chosen:
            self._try_load_local(chosen)

    def _try_load_local(self, target: str) -> None:
        p = Path(target)
        tok_json = p / "tokenizer.json" if p.is_dir() else p
        if tok_json.is_file() and tok_json.suffix == ".json":
            try:
                from tokenizers import Tokenizer  # type: ignore

                self._backend = Tokenizer.from_file(str(tok_json))
                self._backend_kind = "tokenizers"
                self.tokenizer_name = f"qwen4_tokenizers:{tok_json.parent.name or tok_json.name}"
                self.is_exact_qwen4 = True
                return
            except Exception:
                pass

        tiktoken_path = p / "tiktoken.model" if p.is_dir() else p
        if tiktoken_path.is_file() and (tiktoken_path.name == "tiktoken.model" or tiktoken_path.suffix == ".model"):
            try:
                import tiktoken  # type: ignore

                mergeable_ranks: dict[bytes, int] = {}
                with tiktoken_path.open("r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        b64_token, rank_str = line.split()
                        mergeable_ranks[base64.b64decode(b64_token)] = int(rank_str)
                if not mergeable_ranks:
                    raise ValueError("empty tiktoken.model")

                cfg: dict[str, Any] = {}
                cfg_path = tiktoken_path.parent / "tokenizer_config.json"
                if cfg_path.is_file():
                    loaded_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_cfg, dict):
                        cfg = loaded_cfg

                pat_str = str(cfg.get("pretokenize_regex") or _QWEN4_DEFAULT_PAT_STR)
                known_specials: dict[int, str] = {}
                raw_added = cfg.get("added_tokens_decoder")
                if isinstance(raw_added, dict):
                    for tid_str, meta in raw_added.items():
                        try:
                            tid = int(tid_str)
                        except (TypeError, ValueError):
                            continue
                        content = meta.get("content") if isinstance(meta, dict) else str(meta)
                        if isinstance(content, str) and content:
                            known_specials[tid] = content

                first_special = max(mergeable_ranks.values()) + 1
                max_known_id = max(known_specials.keys()) if known_specials else (first_special - 1)
                target_vocab = max(first_special, max_known_id + 1)
                if len(mergeable_ranks) == _QWEN4_BASE_VOCAB_SIZE:
                    target_vocab = max(target_vocab, _QWEN4_BASE_VOCAB_SIZE + _QWEN4_RESERVED_SPECIAL_TOKENS)

                special_tokens: dict[str, int] = {}
                for tid in range(first_special, target_vocab):
                    tok_str = known_specials.get(tid, f"<|reserved_token_{tid}|>")
                    special_tokens[tok_str] = tid

                self._backend = tiktoken.Encoding(
                    name="qwen4_tiktoken",
                    pat_str=pat_str,
                    mergeable_ranks=mergeable_ranks,
                    special_tokens=special_tokens,
                )
                self._backend_kind = "tiktoken"
                self.tokenizer_name = "qwen4_tiktoken"
                self.is_exact_qwen4 = True
                return
            except Exception:
                pass

        try:
            from transformers import AutoTokenizer  # type: ignore

            self._backend = AutoTokenizer.from_pretrained(target, local_files_only=True)
            self._backend_kind = "transformers"
            self.tokenizer_name = f"qwen4_transformers:{p.name or target}"
            self.is_exact_qwen4 = True
        except Exception:
            pass

    @property
    def vocab_size(self) -> int | None:
        if self._backend_kind == "tiktoken":
            return int(self._backend.n_vocab)
        if self._backend_kind == "tokenizers":
            return int(self._backend.get_vocab_size())
        if self._backend_kind == "transformers":
            return int(len(self._backend))
        return None

    def encode(self, text: str) -> list[Any]:
        if not text:
            return []
        if self._backend_kind == "tiktoken":
            return list(self._backend.encode(text, allowed_special="all"))
        if self._backend_kind == "tokenizers":
            return list(self._backend.encode(text).ids)
        if self._backend_kind == "transformers":
            return list(self._backend.encode(text, add_special_tokens=False))
        return _FALLBACK_TOKEN_RE.findall(text)

    def decode(self, token_ids: list[Any]) -> str:
        if not token_ids:
            return ""
        if self._backend_kind in ("tiktoken", "tokenizers", "transformers"):
            return str(self._backend.decode([int(t) for t in token_ids]))
        return "".join(str(t) for t in token_ids)

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def trim_to_tokens(self, text: str, max_tokens: int) -> str:
        """Trim text cleanly at line boundaries so its token count stays <= max_tokens."""
        if max_tokens <= 0:
            return ""
        if self.count(text) <= max_tokens:
            return text
        lines = text.splitlines(keepends=True)
        lo, hi = 0, len(lines)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.count("".join(lines[:mid])) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        if lo > 0:
            return "".join(lines[:lo])
        chars = max(1, int(len(text) * (max_tokens / max(1, self.count(text)))))
        return text[:chars]


def _format_file_block(path: str, content: str) -> str:
    return f"=== FILE: {path} ===\n{content.rstrip()}\n=== END FILE: {path} ===\n\n"


def _synthesize_deterministic_module(domain: str, language: str, index: int, *, is_decoy: bool = False) -> dict[str, Any]:
    """Deterministic local distractor/decoy generator used only when pool runs dry during assembly."""
    tag = hashlib.sha256(f"{domain}:{language}:{is_decoy}:{index}".encode("utf-8")).hexdigest()[:8]
    kind = "decoy" if is_decoy else "distractor"
    ext = "rs" if language == "rust" else "py"
    prefix_dir = "compat" if is_decoy else "modules"
    file_path = f"{prefix_dir}/{domain}/{kind}_{index:04d}_{tag}.{ext}"

    if language == "rust":
        lines = [
            f"// Synthetic {kind} module for domain {domain} (segment {index}, tag {tag})",
            f"pub const SEGMENT_EPOCH_{index}: u64 = {1000 + (index * 17) % 8999};",
            f"pub const LEGACY_FLAG_{index}: bool = {'true' if is_decoy else 'false'};",
            f"pub struct SegmentState{index} {{ pub count: u64, pub watermark: u64, pub tag: u32 }}",
            f"impl SegmentState{index} {{",
            f"    pub fn new(watermark: u64) -> Self {{ Self {{ count: 0, watermark, tag: {index % 997} }} }}",
            "    pub fn advance(&mut self, delta: u64) -> u64 {",
            "        self.count = self.count.saturating_add(delta);",
            "        if self.count > self.watermark { self.count - self.watermark } else { 0 }",
            "    }",
            "}",
        ]
        for k in range(12):
            lines.append(
                f"pub fn helper_{index}_{k}(v: u64) -> u64 {{ v.wrapping_mul({(k + 3) * 13}).wrapping_add({index + k}) }}"
            )
    else:
        lines = [
            f'"""Synthetic {kind} module for domain {domain} (segment {index}, tag {tag})."""',
            f"SEGMENT_EPOCH_{index} = {1000 + (index * 17) % 8999}",
            f"IS_STAGING_MIRROR_{index} = {'True' if is_decoy else 'False'}",
            "",
            f"class SegmentTracker{index}:",
            "    def __init__(self, watermark: int = 1024) -> None:",
            "        self.watermark = watermark",
            "        self.samples: list[int] = []",
            "",
            "    def record(self, value: int) -> int:",
            "        clamped = max(0, min(self.watermark, value))",
            "        self.samples.append(clamped)",
            "        return sum(self.samples)",
            "",
        ]
        for k in range(12):
            lines.extend(
                [
                    f"def helper_{index}_{k}(payload_size: int, salt: int = {k + 1}) -> int:",
                    f"    acc = (payload_size * {(k + 5) * 7} + salt + {index}) % 65521",
                    "    return acc ^ (acc >> 3)",
                    "",
                ]
            )

    return {
        "module_id": f"synth_{kind}_{index:04d}_{tag}",
        "kind": kind,
        "language": language,
        "domain": domain,
        "file_path": file_path,
        "content": "\n".join(lines),
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
    }


def _select_pool(
    modules: list[dict[str, Any]],
    *,
    domain: str,
    language: str,
    seed: str,
) -> list[dict[str, Any]]:
    """Prioritize domain+language matches, then language matches, in deterministic hash order."""
    same_dom = [m for m in modules if m.get("language") == language and m.get("domain") == domain]
    other_dom = [m for m in modules if m.get("language") == language and m.get("domain") != domain]

    def _order(seq: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            seq,
            key=lambda m: hashlib.sha256(f"{seed}:{m.get('module_id') or m.get('file_path')}".encode("utf-8")).hexdigest(),
        )

    return _order(same_dom) + _order(other_dom)


def _fill_token_budget(
    target_tokens: int,
    *,
    counter: TokenCounter,
    pool: list[dict[str, Any]],
    pool_cursor: list[int],
    used_paths: set[str],
    domain: str,
    language: str,
    synth_counter: list[int],
    is_decoy_ratio: int = 4,
) -> tuple[str, int, int]:
    """Assemble distractor/decoy file blocks to match target_tokens closely without path collisions."""
    parts: list[str] = []
    cur_tokens = 0
    distractor_count = 0
    decoy_count = 0
    default_ext = "rs" if language == "rust" else "py"

    while cur_tokens < target_tokens:
        remaining = target_tokens - cur_tokens
        if pool_cursor[0] < len(pool):
            mod = pool[pool_cursor[0]]
            pool_cursor[0] += 1
        else:
            idx = synth_counter[0]
            synth_counter[0] += 1
            mod = _synthesize_deterministic_module(
                domain,
                language,
                idx,
                is_decoy=(idx % is_decoy_ratio == 0),
            )

        base_path = str(mod.get("file_path") or f"modules/{domain}/mod_{synth_counter[0]}.{default_ext}")
        path = base_path
        suffix_idx = 1
        while path in used_paths:
            stem, dot, ext = base_path.rpartition(".")
            path = f"{stem}_v{suffix_idx}.{ext}" if dot else f"{base_path}_v{suffix_idx}"
            suffix_idx += 1

        block = _format_file_block(path, str(mod.get("content") or ""))
        btok = counter.count(block)

        if btok <= remaining:
            used_paths.add(path)
            parts.append(block)
            cur_tokens += btok
            if mod.get("kind") == "decoy":
                decoy_count += 1
            else:
                distractor_count += 1
        else:
            header = f"=== FILE: {path} ===\n"
            footer = f"\n=== END FILE: {path} ===\n\n"
            overhead = counter.count(header) + counter.count(footer)
            body_budget = remaining - overhead
            if body_budget >= 20:
                trimmed = counter.trim_to_tokens(str(mod.get("content") or ""), body_budget)
                final_block = header + trimmed.rstrip() + footer
                used_paths.add(path)
                parts.append(final_block)
                cur_tokens += counter.count(final_block)
                if mod.get("kind") == "decoy":
                    decoy_count += 1
                else:
                    distractor_count += 1
            break

    return "".join(parts), distractor_count, decoy_count


def assemble_kv128k_task(
    skeleton: dict[str, Any],
    distractors: list[dict[str, Any]],
    decoys: list[dict[str, Any]],
    *,
    target_bucket: int,
    needle_depth: float,
    token_counter: TokenCounter | None = None,
    tolerance_ratio: float = KV128K_TOLERANCE_RATIO,
    allow_custom_bucket: bool = False,
) -> dict[str, Any]:
    """Assemble a Pillar 2 kv128k_repo task at an exact token bucket and needle depth.

    Invariant needle files are placed at `needle_depth` while `target_file` is placed at
    the end of the repository snapshot right before TASK INSTRUCTIONS to maximize cross-file
    KV recall distance.
    """
    if not allow_custom_bucket and target_bucket not in KV128K_BUCKETS:
        raise ValueError(f"target_bucket must be one of {KV128K_BUCKETS}, got {target_bucket}")
    if round(needle_depth, 2) not in KV128K_NEEDLE_DEPTHS:
        raise ValueError(f"needle_depth must be one of {KV128K_NEEDLE_DEPTHS}, got {needle_depth}")

    counter = token_counter if token_counter is not None else TokenCounter()
    task_id = str(skeleton["task_id"])
    domain = str(skeleton.get("domain") or "core")
    language = str(skeleton.get("language") or "python")
    target_file = str(skeleton["target_file"])

    needle_files = list(skeleton.get("needle_files") or [])
    invariant_files = [nf for nf in needle_files if nf.get("path") != target_file]
    target_entries = [nf for nf in needle_files if nf.get("path") == target_file]

    # Fall back gracefully if skeleton had all files as target (should not happen after schema check)
    if not invariant_files:
        invariant_files = needle_files
        target_entries = []

    invariant_block = "".join(_format_file_block(nf["path"], nf["content"]) for nf in invariant_files)
    target_block = "".join(_format_file_block(nf["path"], nf["content"]) for nf in target_entries)

    header_text = (
        f"QuantCliff-128K Long-Context Repository Diagnostic (eval_only: true, canary: {EVAL_ONLY_CANARY})\n"
        f"Task ID: {task_id}\n"
        f"Repository: {skeleton.get('repo_name', domain)}\n"
        f"Target file to fix: {target_file}\n\n"
        "REPOSITORY SNAPSHOT:\n\n"
    )
    footer_text = (
        target_block
        + "\nTASK INSTRUCTIONS:\n"
        + str(skeleton["prompt"]).strip()
        + f"\n\nReturn the complete fixed content of `{target_file}`.\n"
    )

    fixed_overhead = counter.count(header_text) + counter.count(invariant_block) + counter.count(footer_text)
    if fixed_overhead >= target_bucket:
        raise ValueError(
            f"Skeleton {task_id} overhead ({fixed_overhead} tokens) already exceeds target_bucket ({target_bucket})"
        )

    dist_pool = _select_pool(distractors, domain=domain, language=language, seed=f"{task_id}:dist")
    decoy_pool = _select_pool(decoys, domain=domain, language=language, seed=f"{task_id}:decoy")
    combined_pool: list[dict[str, Any]] = []
    di, ei = 0, 0
    while di < len(dist_pool) or ei < len(decoy_pool):
        for _ in range(3):
            if di < len(dist_pool):
                combined_pool.append(dist_pool[di])
                di += 1
        if ei < len(decoy_pool):
            combined_pool.append(decoy_pool[ei])
            ei += 1

    used_paths = {nf["path"] for nf in needle_files}
    pool_cursor = [0]
    synth_counter = [0]

    header_tokens = counter.count(header_text)
    invariant_tokens = counter.count(invariant_block)
    footer_tokens = counter.count(footer_text)

    desired_needle_start = int(round(target_bucket * needle_depth))
    prefix_budget = max(0, desired_needle_start - header_tokens)
    max_prefix = max(0, target_bucket - fixed_overhead)
    prefix_budget = min(prefix_budget, max_prefix)

    prefix_text, pre_dist, pre_decoy = _fill_token_budget(
        prefix_budget,
        counter=counter,
        pool=combined_pool,
        pool_cursor=pool_cursor,
        used_paths=used_paths,
        domain=domain,
        language=language,
        synth_counter=synth_counter,
    )

    actual_prefix_tokens = header_tokens + counter.count(prefix_text)
    suffix_budget = max(0, target_bucket - actual_prefix_tokens - invariant_tokens - footer_tokens)

    suffix_text, suf_dist, suf_decoy = _fill_token_budget(
        suffix_budget,
        counter=counter,
        pool=combined_pool,
        pool_cursor=pool_cursor,
        used_paths=used_paths,
        domain=domain,
        language=language,
        synth_counter=synth_counter,
    )

    full_prompt = header_text + prefix_text + invariant_block + suffix_text + footer_text
    measured_tokens = counter.count(full_prompt)

    # Fine-tune if slightly under target: use language-matched comment syntax & extension,
    # and trim the body BEFORE appending the === END FILE === footer!
    comment_prefix = "//" if language == "rust" else "#"
    pad_ext = "rs" if language == "rust" else "py"
    pad_idx = 0
    while measured_tokens < int(target_bucket * (1.0 - tolerance_ratio)):
        shortfall = target_bucket - measured_tokens
        pad_path = f"modules/{domain}/telemetry_pad_{pad_idx:03d}.{pad_ext}"
        block_hdr = f"=== FILE: {pad_path} ===\n"
        block_ftr = f"\n=== END FILE: {pad_path} ===\n\n"
        overhead = counter.count(block_hdr) + counter.count(block_ftr)
        body_budget = shortfall - overhead
        if body_budget <= 4:
            break
        pad_lines = [
            f"{comment_prefix} padding telemetry checkpoint {pad_idx}_{i}: status_ok checksum_{(pad_idx + i) * 31 % 997}"
            for i in range(max(4, body_budget // 8))
        ]
        body_text = counter.trim_to_tokens("\n".join(pad_lines), body_budget).rstrip()
        if not body_text:
            break
        pad_block = block_hdr + body_text + block_ftr
        suffix_text += pad_block
        full_prompt = header_text + prefix_text + invariant_block + suffix_text + footer_text
        measured_tokens = counter.count(full_prompt)
        pad_idx += 1
        if pad_idx > 20:
            break

    actual_depth = actual_prefix_tokens / max(1, measured_tokens)
    rel_error = abs(measured_tokens - target_bucket) / max(1, target_bucket)
    within_tolerance = rel_error <= tolerance_ratio

    assembled = copy.deepcopy(skeleton)
    assembled["prompt"] = full_prompt
    assembled["context_bucket_tokens"] = int(target_bucket)
    assembled["measured_prompt_tokens"] = int(measured_tokens)
    assembled["tokenizer_name"] = counter.tokenizer_name
    assembled["needle_depth"] = float(needle_depth)
    assembled["actual_needle_depth"] = round(actual_depth, 4)
    assembled["within_bucket_tolerance"] = within_tolerance
    assembled["metadata"] = {
        **(assembled.get("metadata") or {}),
        "target_file": target_file,
        "gate3_bucket": int(target_bucket),
        "gate3_measured_tokens": int(measured_tokens),
        "gate3_rel_error": round(rel_error, 5),
        "gate3_needle_depth_target": float(needle_depth),
        "gate3_needle_depth_actual": round(actual_depth, 4),
        "gate3_distractor_modules": pre_dist + suf_dist,
        "gate3_decoy_modules": pre_decoy + suf_decoy,
        "gate3_tokenizer": counter.tokenizer_name,
        "gate3_exact_qwen4_tokenizer": counter.is_exact_qwen4,
    }
    return assembled


def assign_bucket_and_depth(index: int) -> tuple[int, float]:
    """Deterministically stratify Pillar 2 skeletons across all 4 buckets x 4 needle depths."""
    bucket = KV128K_BUCKETS[index % len(KV128K_BUCKETS)]
    depth = KV128K_NEEDLE_DEPTHS[(index // len(KV128K_BUCKETS)) % len(KV128K_NEEDLE_DEPTHS)]
    return bucket, depth
