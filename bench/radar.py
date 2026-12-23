#!/usr/bin/env python3
"""Frontier local-AI model drop radar for nodelike/benchnode (pure stdlib).

Monitors Hugging Face (text-generation + image-text-to-text + watched frontier orgs
+ DFlash/DSpark drafter indexes), OpenRouter, direct exllamav3 architecture registry,
mlx-lm/omlx model support, upstream engine PR leaks (transformers, llama.cpp, mlx-lm,
vllm, sglang, hyperflare-blackwell-recipes), and optional ModelScope / Artificial Analysis v2 feeds.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

DEFAULT_STATE_PATH = Path.home() / ".cache" / "benchnode" / "radar_state.json"
USER_AGENT = "benchnode-drop-radar/1.0"
SCHEMA_VERSION = 1

HF_API_BASE = "https://huggingface.co/api/models"
HF_RESOLVE_BASE = "https://huggingface.co"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
EXLLAMAV3_ARCH_URLS = (
    "https://raw.githubusercontent.com/turboderp-org/exllamav3/master/exllamav3/architecture/architectures.py",
    "https://raw.githubusercontent.com/turboderp-org/exllamav3/dev/exllamav3/architecture/architectures.py",
)
GITHUB_API_BASE = "https://api.github.com"
MODELSCOPE_DOLPHIN_URL = "https://modelscope.cn/api/v1/dolphin/models"
AA_LANGUAGE_MODELS_URL = "https://artificialanalysis.ai/api/v2/language/models"

HF_EXPAND_FIELDS = (
    "config",
    "safetensors",
    "createdAt",
    "lastModified",
    "trendingScore",
    "likes",
    "downloads",
    "tags",
    "pipeline_tag",
    "gated",
)

HF_FLEET_EXPAND_FIELDS = (
    *HF_EXPAND_FIELDS,
    "gguf",
    "siblings",
)

TRACK_CHOICES = ("frontier", "fleet-compact")

FLEET_COMPACT_ORGS = (
    "prism-ml",
    "mlx-community",
    "Qwen",
    "google",
    "zai-org",
    "mistralai",
    "deepseek-ai",
    "unsloth",
)
FLEET_COMPACT_ORGS_LOWER = frozenset(org.lower() for org in FLEET_COMPACT_ORGS)

FLEET_ENGINE_REPOS = (
    "jundot/omlx",
    "ggml-org/llama.cpp",
    "PrismML-Eng/llama.cpp",
    "ml-explore/mlx-lm",
)

FLEET_TIER_CEILINGS_GB: tuple[tuple[str, float], ...] = (
    ("cpu-router", 1.5),
    ("fast-triage", 4.0),
    ("code-heavy", 20.0),
)
FLEET_MAX_SIZE_GB = 20.0

FLEET_NON_LLM_RE = re.compile(
    r"(?<![a-z0-9])("
    r"tts|asr|ocr|svg|whisper|paddleocr|docling|embed|embedding|rerank|reranker|"
    r"medgemma|cellgemma|robotics|alpamayo|reward|guard|flux|diffusion|dit|clip|"
    r"sdxl|stable-diffusion|lora|qlora|adapter|mergekit|abliterat|uncensor|"
    r"vision-encoder|audio|speech|transcrib|dflash2?|dspark|draft"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)

FLEET_NON_LLM_PIPELINES = frozenset({
    "automatic-speech-recognition",
    "text-to-speech",
    "text-to-audio",
    "text-to-image",
    "image-to-image",
    "feature-extraction",
    "sentence-similarity",
    "image-classification",
    "object-detection",
    "zero-shot-classification",
})

FLEET_QUANT_PATTERNS: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"(?<![a-z0-9])(oq[2-8][a-z]*)(?![a-z0-9])", re.IGNORECASE), "dynamic", 3.5),
    (re.compile(r"(?<![a-z0-9])ptq1_0(?![a-z0-9])", re.IGNORECASE), "PTQ1_0", 1.75),
    (re.compile(r"(?<![a-z0-9])tq1_0(?![a-z0-9])", re.IGNORECASE), "TQ1_0", 1.75),
    (re.compile(r"(?<![a-z0-9])q1_0(?![a-z0-9])", re.IGNORECASE), "Q1_0", 1.4),
    (re.compile(r"(?<![a-z0-9])pq2_0(?![a-z0-9])", re.IGNORECASE), "PQ2_0", 2.2),
    (re.compile(r"(?<![a-z0-9])tq2_0(?![a-z0-9])", re.IGNORECASE), "TQ2_0", 2.2),
    (re.compile(r"(?<![a-z0-9])q2_0(?![a-z0-9])", re.IGNORECASE), "Q2_0", 2.3),
    (re.compile(r"(?<![a-z0-9])mlx[-_]?2bit(?![a-z0-9])", re.IGNORECASE), "mlx-2bit", 2.5),
    (re.compile(r"(?<![a-z0-9])mlx[-_]?3bit(?![a-z0-9])", re.IGNORECASE), "mlx-3bit", 3.5),
    (re.compile(r"(?<![a-z0-9])mlx[-_]?4bit(?![a-z0-9])", re.IGNORECASE), "mlx-4bit", 4.5),
    (re.compile(r"(?<![a-z0-9])mlx[-_]?5bit(?![a-z0-9])", re.IGNORECASE), "mlx-5bit", 5.5),
    (re.compile(r"(?<![a-z0-9])mlx[-_]?6bit(?![a-z0-9])", re.IGNORECASE), "mlx-6bit", 6.5),
    (re.compile(r"(?<![a-z0-9])mlx[-_]?8bit(?![a-z0-9])", re.IGNORECASE), "mlx-8bit", 8.5),
    (re.compile(r"(?<![a-z0-9])iq1(?:_[a-z0-9]+)?(?![a-z0-9])", re.IGNORECASE), "gguf-iq1", 1.8),
    (re.compile(r"(?<![a-z0-9])iq2(?:_[a-z0-9]+)?(?![a-z0-9])", re.IGNORECASE), "gguf-iq2", 2.5),
    (re.compile(r"(?<![a-z0-9])iq3(?:_[a-z0-9]+)?(?![a-z0-9])", re.IGNORECASE), "gguf-iq3", 3.4),
    (re.compile(r"(?<![a-z0-9])iq4(?:_[a-z0-9]+)?(?![a-z0-9])", re.IGNORECASE), "gguf-iq4", 4.3),
    (re.compile(r"(?<![a-z0-9])q2_k(?:_[a-z0-9]+)?(?![a-z0-9])", re.IGNORECASE), "gguf-q2_k", 2.7),
    (re.compile(r"(?<![a-z0-9])q3_k(?:_[a-z0-9]+)?(?![a-z0-9])", re.IGNORECASE), "gguf-q3_k", 3.6),
    (re.compile(r"(?<![a-z0-9])q4_k(?:_[a-z0-9]+)?(?![a-z0-9])", re.IGNORECASE), "gguf-q4_k", 4.6),
    (re.compile(r"(?<![a-z0-9])q5_k(?:_[a-z0-9]+)?(?![a-z0-9])", re.IGNORECASE), "gguf-q5_k", 5.6),
    (re.compile(r"(?<![a-z0-9])q6_k(?![a-z0-9])", re.IGNORECASE), "gguf-q6_k", 6.6),
    (re.compile(r"(?<![a-z0-9])q8_0(?![a-z0-9])", re.IGNORECASE), "gguf-q8_0", 8.5),
    (re.compile(r"(?<![a-z0-9])nvfp4(?![a-z0-9])", re.IGNORECASE), "nvfp4", 4.5),
    (re.compile(r"(?<![a-z0-9])mxfp4(?![a-z0-9])", re.IGNORECASE), "mxfp4", 4.5),
    (re.compile(r"(?<![a-z0-9])fp8(?![a-z0-9])", re.IGNORECASE), "fp8", 8.2),
    (re.compile(r"(?<![a-z0-9])fp4(?![a-z0-9])", re.IGNORECASE), "fp4", 4.5),
    (re.compile(r"(?<![a-z0-9])int4(?![a-z0-9])", re.IGNORECASE), "int4", 4.5),
    (re.compile(r"(?<![a-z0-9])int8(?![a-z0-9])", re.IGNORECASE), "int8", 8.2),
    (re.compile(r"(?<![a-z0-9])awq(?![a-z0-9])", re.IGNORECASE), "awq", 4.5),
    (re.compile(r"(?<![a-z0-9])gptq(?![a-z0-9])", re.IGNORECASE), "gptq", 4.5),
    (re.compile(r"(?<![a-z0-9])([2-8])bit(?![a-z0-9])", re.IGNORECASE), "dynamic_bit", 4.5),
    (re.compile(r"(?<![a-z0-9])ternary(?![a-z0-9])", re.IGNORECASE), "ternary", 2.1),
)

FLEET_MTP_TOKEN_RE = re.compile(r"(?<![a-z0-9])mtp(?![a-z0-9])", re.IGNORECASE)
FLEET_PARAM_NAME_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", re.IGNORECASE)

WATCHED_ORGS = (
    "Qwen",
    "deepseek-ai",
    "Nanbeige",
    "openbmb",
    "thinkingmachines",
    "zai-org",
    "moonshotai",
    "MiniMaxAI",
    "mistralai",
    "nvidia",
    "local-inference-lab",
    "google",
    "black-forest-labs",
    "stepfun-ai",
    "allenai",
    "LiquidAI",
    "RecursiveSI",
    "incoai",
    "Amazon-FMR",
    "meta-llama",
    "microsoft",
    "ByteDance-Seed",
    "XiaomiMiMo",
    "internlm",
    "tencent",
    "baidu",
)
WATCHED_ORGS_LOWER = frozenset(org.lower() for org in WATCHED_ORGS)

MODELSCOPE_CN_ORGS = (
    "Qwen",
    "OpenBMB",
    "Nanbeige",
    "deepseek-ai",
    "ZhipuAI",
)

# Stage 2: Quantizer / community repacker / abliterator org blacklist.
BLOCKED_ORGS_LOWER = frozenset({
    "unsloth",
    "bartowski",
    "mlx-community",
    "lmstudio-community",
    "redhatai",
    "ista-daslab",
    "atomicchat",
    "orcarouter",
    "davidau",
    "hauhaucs",
    "mradermacher",
    "openuncensored",
    "gryphe",
    "os-software",
    "obliteratus",
    "dealignai",
    "sc117",
    "blackfrost-ai",
    "thebloke",
    "quantfactory",
    "neuralmagic",
})

# Stage 3: Derivative & non-LLM domain-exclusion regexes on repo name.
DERIVATIVE_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])("
    r"gguf|mlx|exl[23]|awq|gptq|fp8|fp4|nvfp4|mxfp4|int[48]|[2-8]bit|"
    r"q[2-8]_[0km][a-z0-9_]*|iq[1-4](?:_[a-z0-9]+)?|w4a16|w8a8|"
    r"lora|qlora|dpo|sft|merge|gsq|rco|oq[2-8][a-z]*|"
    r"dflash2?|dspark|draft|strata|ternary|eagle3?|bf16|fp16|base|"
    r"tts|asr|ocr|svg"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)

DERIVATIVE_SUBSTR_RE = re.compile(
    r"(imatrix|abliterat|uncensor|heretic|styletune|unbound|"
    r"medgemma|cellgemma|docling|embed|rerank|robotics|alpamayo|"
    r"reward|guard|whisper|paddleocr|varloop|research|mergekit)",
    re.IGNORECASE,
)

DERIVATIVE_TAG_BLOCKLIST = frozenset({
    "gguf",
    "mlx",
    "exl2",
    "exl3",
    "awq",
    "gptq",
    "mergekit",
    "peft",
    "adapter-transformers",
})

KNOWN_STD_TYPES = frozenset({
    "llama",
    "qwen2",
    "qwen3",
    "qwen3_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "mistral",
    "gemma2",
    "gemma3",
    "gemma4",
    "phi3",
    "deepseek_v3",
})

LOOP_CONFIG_KEYS = (
    "num_loops",
    "loop_count",
    "loop_cycles",
    "loop_layers",
    "num_recurrent_steps",
    "recurrence_steps",
    "num_recurrences",
)

SPECIAL_ARCH_CONFIG_KEYS = (
    *LOOP_CONFIG_KEYS,
    "mtp_num_hidden_layers",
    "num_nextn_predict_layers",
    "dflash2",
)

LOOP_ARCH_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])loop(?:$|[^a-z0-9])", re.IGNORECASE)
LOOP_CAMEL_RE = re.compile(r"(?:^|_|(?<=[a-z0-9]))Loop(?:$|_|(?=[A-Z0-9]))")

MIN_PARAMS = 1.5e9
MAX_PARAMS = 5_000.0e9
FRONTIER_SCALE_MIN_PARAMS = 200.0e9
QUANTCLIFF_MAX_PARAMS = 70.0e9
DRAFTER_MAX_PARAMS = 70.0e9
WATCHED_ORG_STEALTH_FLIP_DAYS = 180
UNWATCHED_ORG_STEALTH_FLIP_DAYS = 60

# Pre-release upstream engine PR leak detection.
UPSTREAM_PR_TITLE_ALLOW_RE = re.compile(
    r"(\badd\s+(?:new\s+|native\s+|initial\s+)?model\b|"
    r"\badd\s+(?:native\s+|initial\s+)?support\s+for\b|"
    r"\bnew\s+model\b|"
    r"\bday-?0\b|"
    r"^model\s*:\s*(?:add|support|implement|new)\b|"
    r"\[model\]\s*(?:add|support|new|implement)\b|"
    r"\badd\s+[a-z0-9._/\- ]+\s+(?:model|inference)\s+support\b|"
    r"\badd\s+[a-z0-9._/\- ]+\s+recipe\b)",
    re.IGNORECASE,
)

UPSTREAM_PR_TITLE_NOISE_RE = re.compile(
    r"(\[perf\]|\[bugfix\]|\[misc\]|\[frontend\]|\[kernel\]|\[doc\]|\[ci\]|"
    r"\bfix(?:es|ed|ing)?\b|\bbug\b|\btypo\b|\bdoc(?:s|umentation)?\b|"
    r"\btest(?:s|ing)?\b|\bci\b|\brevert\b|\bbump\b|\brefactor\b|\bclean\s*up\b|"
    r"\bquant(?:ization)?\b|\blora\b|\badapter\b|\bwhisper\b|\btts\b|\basr\b|"
    r"\btranscrib(?:e|ing|tion)\b|\bspeech\b|\baudio\b|\bdiffusion\b|"
    r"\bembed(?:ding)?\b|\brerank\b|\bocr\b|\bclip\b|\bdit\b|\bflux\b|"
    r"\bvision\s+encoder\b|\bspeculative\b|\bbenchmark\b|\bkv\s*cache\b|"
    r"\bflash\s*attn\b|\btriton\b|\bkernel\b|\bdeprecated?\b|\bremove\b|"
    r"\bspecialized\b|\boptimi[zs](?:e|ation)\b|\bspeedup\b|\bdecode\s+attention\b|"
    r"\bunused\b|\bwarn(?:ing)?\b|\boffload\b)",
    re.IGNORECASE,
)

PR_ARCH_EXTRACT_RE = re.compile(
    r"(?:add\s+(?:new\s+|native\s+|initial\s+)?model(?:\s+support)?(?:\s+for)?|"
    r"add\s+(?:native\s+|initial\s+)?support\s+for|"
    r"new\s+model|day-?0(?:\s+support)?(?:\s+for)?|"
    r"(?:model|convert)\s*:\s*(?:add|support|implement|new)|"
    r"\[model\]\s*(?:add|support|implement|new))\s*[:\-]?\s*([A-Za-z0-9][A-Za-z0-9._/\- ]{1,48})|"
    r"\badd\s+([A-Za-z0-9][A-Za-z0-9._/\- ]{1,48}?)\s+recipe\b",
    re.IGNORECASE,
)

PR_STOP_WORDS = frozenset({
    "model", "models", "support", "inference", "architecture", "arch",
    "new", "native", "initial", "convert", "base", "for", "the", "and",
    "with", "via", "into", "from", "to", "in", "on", "of", "a", "an",
    "add", "adding", "implement", "day", "vllm", "sglang", "transformers",
    "llama", "cpp", "mlx", "lm", "moe", "vlm", "llm", "text", "vision",
    "multimodal", "causal", "recipe", "recipes",
})

LOW_VEL_ATOM_REPOS = (
    ("ml-explore/mlx-lm", "main"),
    ("turboderp-org/exllamav3", "master"),
)


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_utc(ts: dt.datetime | None = None) -> str:
    val = ts or utc_now()
    return val.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_utc(raw: str | None) -> dt.datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def normalize_arch_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def format_params(total: float | int | None) -> str:
    if not total or total <= 0:
        return "?"
    billions = float(total) / 1e9
    if billions >= 100:
        return f"{billions:.0f}B"
    return f"{billions:.1f}B"


def resolve_github_token(no_github: bool = False) -> str | None:
    """Resolve GitHub token from env or `gh auth token`. Never log or print it."""
    if no_github:
        return None
    for env_name in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    try:
        proc = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        tok = proc.stdout.strip()
        if tok:
            return tok
    return None


def resolve_hf_token() -> str | None:
    val = (os.environ.get("HF_TOKEN") or "").strip()
    return val or None


def resolve_aa_api_key() -> str | None:
    val = (os.environ.get("AA_API_KEY") or "").strip()
    return val or None


def http_fetch(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    method: str = "GET",
    body: bytes | None = None,
    timeout: float = 8.0,
) -> tuple[int, bytes]:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def http_get_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 8.0,
) -> Any:
    _, raw = http_fetch(url, headers=headers, timeout=timeout)
    return json.loads(raw.decode("utf-8", errors="replace"))


def http_get_text(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 8.0,
) -> str:
    hdrs = {"Accept": "text/plain, application/atom+xml, */*"}
    if headers:
        hdrs.update(headers)
    _, raw = http_fetch(url, headers=hdrs, timeout=timeout)
    return raw.decode("utf-8", errors="replace")


def build_hf_models_url(
    params: dict[str, str | int],
    *,
    expand_fields: tuple[str, ...] = HF_EXPAND_FIELDS,
) -> str:
    pairs: list[tuple[str, str]] = [(k, str(v)) for k, v in params.items()]
    for field in expand_fields:
        pairs.append(("expand[]", field))
    return f"{HF_API_BASE}?{urllib.parse.urlencode(pairs)}"


def parse_exllamav3_architectures(source: str) -> set[str]:
    """Extract normalized architecture identifiers from exllamav3/architecture/architectures.py."""
    supported: set[str] = set()
    if not source:
        return supported

    # 1. Parse `from .<module> import ClassA, ClassB`
    for m in re.finditer(r"^\s*from\s+\.([a-zA-Z0-9_]+)\s+import\s+(.+)$", source, re.MULTILINE):
        mod_name = m.group(1).strip()
        if mod_name:
            supported.add(mod_name.lower())
            supported.add(normalize_arch_token(mod_name))
        imports_part = m.group(2).split("#", 1)[0]
        for cls_name in imports_part.split(","):
            cls_clean = cls_name.strip().split(" as ")[0].strip()
            if cls_clean:
                _add_exl3_class_tokens(supported, cls_clean)

    # 2. Parse class names listed in ARCHITECTURES = { ... for m in [ ... ] }
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9_]*Model)\b", source):
        _add_exl3_class_tokens(supported, m.group(1))

    return supported


def _add_exl3_class_tokens(target: set[str], cls_name: str) -> None:
    low = cls_name.lower()
    target.add(low)
    target.add(normalize_arch_token(cls_name))
    stripped = re.sub(r"(?:unifiedtext|text|vltext|vl)?model$", "", low)
    if stripped:
        target.add(stripped)
        target.add(normalize_arch_token(stripped))
    stripped_plain = re.sub(r"model$", "", low)
    if stripped_plain:
        target.add(stripped_plain)
        target.add(normalize_arch_token(stripped_plain))


def exllamav3_supports_model(
    model_type: str,
    architectures: list[str] | None,
    exl3_tokens: set[str],
    *,
    has_loop: bool = False,
) -> bool:
    if not exl3_tokens:
        return False
    candidates: list[str] = []
    if model_type:
        candidates.append(model_type)
    for arch in architectures or []:
        if isinstance(arch, str) and arch:
            base = re.sub(
                r"(?:ForCausalLM|ForConditionalGeneration|ForSequenceClassification|Model)$",
                "",
                arch,
            )
            if base:
                candidates.append(base)
    for cand in candidates:
        low = cand.lower()
        norm = normalize_arch_token(cand)
        if has_loop and "loop" not in norm:
            # Looped variants require explicit loop-aware architecture (e.g. inkling2_loop).
            if f"{norm}loop" in exl3_tokens:
                return True
            continue
        if low in exl3_tokens or norm in exl3_tokens:
            return True
    return False


def omlx_supports_model(
    model_type: str,
    mlx_models: set[str],
    omlx_patches: set[str],
    *,
    has_loop: bool = False,
    custom_code: bool = False,
) -> bool:
    """Exact-match oMLX/mlx-lm support check without loose family prefix false positives."""
    if not model_type:
        return False
    low = model_type.lower()
    norm = normalize_arch_token(model_type)
    patch_norms = {normalize_arch_token(p) for p in omlx_patches}
    mlx_lows = {m.lower() for m in mlx_models}

    # Explicit oMLX patch check (exact model_type or exact patch prefix like flint_decode, inkling2).
    for patch in omlx_patches:
        p_low = patch.lower()
        p_norm = normalize_arch_token(patch)
        if p_low == low or p_norm == norm:
            return True
        if p_low.startswith(f"{low}_") or p_low.endswith(f"_{low}"):
            return True
        if has_loop and "loop" in low:
            # e.g., model_type="inkling2_loop" matched by patch "inkling2"
            base_loop = re.sub(r"_?loop$", "", low)
            if base_loop and (p_low == base_loop or p_norm == normalize_arch_token(base_loop)):
                return True

    if has_loop:
        # Dedicated loop-named architecture in mlx-lm (e.g. glm_loop.py) covers itself;
        # non-loop model_types with num_loops/loop_cycles (like Nanbeige4.3 num_loops=2)
        # are NOT covered by legacy mlx-lm files.
        if "loop" in low and low in mlx_lows:
            return True
        return f"{norm}loop" in patch_norms

    if custom_code and low not in mlx_lows:
        return False

    # Exact module name match in mlx_lm/models/ (prevents minicpm masking minicpm5_moe).
    return low in mlx_lows


def extract_base_model_relations(tags: list[str] | None) -> list[tuple[str, str]]:
    """Return list of (relation_kind, base_repo_id) from HF tags."""
    out: list[tuple[str, str]] = []
    for tag in tags or []:
        if not isinstance(tag, str) or not tag.startswith("base_model:"):
            continue
        rest = tag[len("base_model:"):]
        if ":" in rest:
            kind, target = rest.split(":", 1)
        else:
            kind, target = "base", rest
        target = target.strip()
        if target:
            out.append((kind.lower().strip(), target))
    return out


def extract_safetensors_total(model: dict[str, Any]) -> int | None:
    st = model.get("safetensors")
    if isinstance(st, dict):
        tot = st.get("total")
        if isinstance(tot, (int, float)) and not isinstance(tot, bool) and tot > 0:
            return int(tot)
    return None


def extract_model_type(model: dict[str, Any], full_config: dict[str, Any] | None = None) -> str:
    for cfg in (full_config, model.get("config")):
        if isinstance(cfg, dict):
            mt = cfg.get("model_type")
            if isinstance(mt, str) and mt.strip():
                return mt.strip()
            text_cfg = cfg.get("text_config")
            if isinstance(text_cfg, dict):
                tmt = text_cfg.get("model_type")
                if isinstance(tmt, str) and tmt.strip():
                    return tmt.strip()
    return ""


def extract_architectures(model: dict[str, Any], full_config: dict[str, Any] | None = None) -> list[str]:
    for cfg in (full_config, model.get("config")):
        if isinstance(cfg, dict):
            archs = cfg.get("architectures")
            if isinstance(archs, list):
                cleaned = [str(a) for a in archs if isinstance(a, str) and a]
                if cleaned:
                    return cleaned
    return []


def extract_max_context(full_config: dict[str, Any] | None) -> int | None:
    if not isinstance(full_config, dict):
        return None
    candidates: list[int] = []
    for cfg in (full_config, full_config.get("text_config")):
        if not isinstance(cfg, dict):
            continue
        for key in ("max_position_embeddings", "model_max_length", "max_seq_len", "seq_length"):
            val = cfg.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                candidates.append(val)
    return max(candidates) if candidates else None


def extract_special_arch_flags(full_config: dict[str, Any] | None) -> dict[str, Any]:
    flags: dict[str, Any] = {}
    if not isinstance(full_config, dict):
        return flags
    for cfg in (full_config, full_config.get("text_config")):
        if not isinstance(cfg, dict):
            continue
        for key in SPECIAL_ARCH_CONFIG_KEYS:
            val = cfg.get(key)
            if val is not None and val is not False and val != 0:
                flags[key] = val
    return flags


def detect_has_loop(
    model_type: str,
    architectures: list[str] | None = None,
    special_flags: dict[str, Any] | None = None,
) -> bool:
    """Detect Loop Transformer / recurrent-depth architectures from config flags, model_type, or class names."""
    if special_flags and any(k in special_flags for k in LOOP_CONFIG_KEYS):
        return True
    if model_type and LOOP_ARCH_TOKEN_RE.search(model_type):
        return True
    for arch in architectures or []:
        if isinstance(arch, str) and (LOOP_ARCH_TOKEN_RE.search(arch) or LOOP_CAMEL_RE.search(arch)):
            return True
    return False


def is_gated_model(model: dict[str, Any]) -> bool:
    gated = model.get("gated")
    if gated is True:
        return True
    if isinstance(gated, str) and gated.strip().lower() in ("true", "manual", "auto"):
        return True
    return False


def filter_hf_candidates(
    models: list[dict[str, Any]],
    *,
    now: dt.datetime,
    days: int = 30,
    last_modified_days: int = 14,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply the 6-stage deterministic anti-noise funnel."""
    stats = {
        "raw": len(models),
        "stage1_age": 0,
        "stage2_blocked_org": 0,
        "stage3_derivative_regex": 0,
        "stage4_lineage": 0,
        "stage5_checkpoint_bounds": 0,
        "stage6_traction": 0,
        "surviving": 0,
    }
    cutoff_created = now - dt.timedelta(days=days)
    cutoff_modified = now - dt.timedelta(days=min(days, last_modified_days))
    survivors: list[dict[str, Any]] = []

    for m in models:
        repo_id = m.get("id") or m.get("modelId") or ""
        if not isinstance(repo_id, str) or "/" not in repo_id:
            stats["stage5_checkpoint_bounds"] += 1
            continue
        org, repo_name = repo_id.split("/", 1)
        org_low = org.lower()
        is_watched = org_low in WATCHED_ORGS_LOWER

        # Stage 1: Age gate (createdAt within lookback, or stealth weight flip via lastModified + recent createdAt).
        created_dt = parse_iso_utc(m.get("createdAt"))
        modified_dt = parse_iso_utc(m.get("lastModified"))
        created_ok = created_dt is not None and created_dt >= cutoff_created
        stealth_lookback_days = (
            max(days * 2, WATCHED_ORG_STEALTH_FLIP_DAYS)
            if is_watched
            else max(days * 2, UNWATCHED_ORG_STEALTH_FLIP_DAYS)
        )
        stealth_flip_ok = (
            modified_dt is not None
            and modified_dt >= cutoff_modified
            and (created_dt is None or created_dt >= now - dt.timedelta(days=stealth_lookback_days))
        )
        if not (created_ok or stealth_flip_ok):
            stats["stage1_age"] += 1
            continue

        # Stage 2: Quantizer / repacker org blacklist.
        if org_low in BLOCKED_ORGS_LOWER:
            stats["stage2_blocked_org"] += 1
            continue

        # Stage 3: Derivative & domain-exclusion regex on repo name + derivative tags.
        tags = [t for t in (m.get("tags") or []) if isinstance(t, str)]
        tags_low = {t.lower() for t in tags}
        if (
            DERIVATIVE_TOKEN_RE.search(repo_name)
            or DERIVATIVE_SUBSTR_RE.search(repo_name)
            or (tags_low & DERIVATIVE_TAG_BLOCKLIST)
        ):
            stats["stage3_derivative_regex"] += 1
            continue

        # Stage 4: Cross-org base_model:* lineage rejection + quantized/merge/adapter rejection.
        relations = extract_base_model_relations(tags)
        lineage_rejected = False
        for rel_kind, target in relations:
            if rel_kind in ("quantized", "merge", "adapter"):
                lineage_rejected = True
                break
            if "/" in target:
                base_org = target.split("/", 1)[0].lower()
                if base_org != org_low:
                    lineage_rejected = True
                    break
        if lineage_rejected:
            stats["stage4_lineage"] += 1
            continue

        # Stage 5: Checkpoint integrity, open weights (non-gated), and [1.5B, 5T] bounds.
        if is_gated_model(m) or m.get("private") is True:
            stats["stage5_checkpoint_bounds"] += 1
            continue
        model_type = extract_model_type(m)
        params = extract_safetensors_total(m)
        if not model_type or params is None or params < MIN_PARAMS or params > MAX_PARAMS:
            stats["stage5_checkpoint_bounds"] += 1
            continue

        # Stage 6: Two-tier traction gate.
        likes = int(m.get("likes") or 0)
        trending = float(m.get("trendingScore") or 0.0)
        if is_watched:
            passed_traction = likes >= 100 or trending >= 40
        else:
            passed_traction = trending >= 100 and likes >= 250
        if not passed_traction:
            stats["stage6_traction"] += 1
            continue

        survivors.append(m)

    survivors.sort(
        key=lambda x: (float(x.get("trendingScore") or 0.0), int(x.get("likes") or 0)),
        reverse=True,
    )
    stats["surviving"] = len(survivors)
    return survivors, stats


def build_drafter_matches(repo_id: str, drafter_repos: list[dict[str, Any]]) -> list[str]:
    """Find drafter repos in an index (dflash or dspark) targeting repo_id."""
    if "/" not in repo_id:
        return []
    _, short_name = repo_id.split("/", 1)
    norm_short = normalize_arch_token(short_name)
    # Build key stems (e.g. "qwen435ba3b", "inkling2mini", "nanbeige433b", "minicpm515ba25b").
    tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", short_name) if t]
    # Primary family+size tokens (at least 2 tokens when available, else full name).
    stem_tokens = [t for t in tokens if len(t) >= 2]
    matches: list[str] = []

    for dr in drafter_repos:
        dr_id = dr.get("id") or ""
        if not isinstance(dr_id, str) or not dr_id or dr_id == repo_id:
            continue
        dr_norm = normalize_arch_token(dr_id)
        if norm_short and len(norm_short) >= 5 and norm_short in dr_norm:
            matches.append(dr_id)
            continue
        # Match if base_model tag explicitly points to repo_id.
        dr_tags = [t.lower() for t in (dr.get("tags") or []) if isinstance(t, str)]
        if any(repo_id.lower() in t for t in dr_tags if t.startswith("base_model:")):
            matches.append(dr_id)
            continue
        # Match multi-token family + size (e.g. "qwen4" + "35b" -> "Qwen4-35B-A3B-DFlash").
        if len(stem_tokens) >= 2:
            primary, secondary = stem_tokens[0], stem_tokens[1]
            if len(primary) >= 4 and primary in dr_norm and secondary in dr_norm:
                matches.append(dr_id)
    return sorted(set(matches))


def extract_recent_openrouter_open_weight(
    openrouter_models: list[dict[str, Any]],
    *,
    now: dt.datetime,
    days: int,
) -> list[dict[str, Any]]:
    """Return deduplicated recently-hosted OpenRouter open-weight models (with hugging_face_id)."""
    cutoff_ts = (now - dt.timedelta(days=days)).timestamp()
    by_hf: dict[str, dict[str, Any]] = {}
    for item in openrouter_models:
        if not isinstance(item, dict):
            continue
        hf_id = str(item.get("hugging_face_id") or "").strip()
        or_id = str(item.get("id") or "").strip()
        created = item.get("created")
        if not hf_id or "/" not in hf_id or not or_id:
            continue
        if not isinstance(created, (int, float)) or created < cutoff_ts:
            continue
        # Deduplicate :free / :tee / :nitro suffixes under canonical hf_id.
        existing = by_hf.get(hf_id.lower())
        if existing is None or (":" in existing["openrouter_id"] and ":" not in or_id):
            by_hf[hf_id.lower()] = {
                "openrouter_id": or_id,
                "hugging_face_id": hf_id,
                "created": int(created),
                "context_length": item.get("context_length"),
            }
    return sorted(by_hf.values(), key=lambda x: x["created"], reverse=True)


def match_openrouter_model(repo_id: str, openrouter_models: list[dict[str, Any]]) -> str | None:
    """Return matching OpenRouter model id if repo_id is corroborated on OpenRouter."""
    repo_low = repo_id.lower()
    _, short_name = repo_id.split("/", 1) if "/" in repo_id else ("", repo_id)
    norm_short = normalize_arch_token(short_name)

    for item in openrouter_models:
        if not isinstance(item, dict):
            continue
        hf_id = str(item.get("hugging_face_id") or "").strip().lower()
        or_id = str(item.get("id") or "").strip()
        if not or_id:
            continue
        if hf_id and hf_id == repo_low:
            return or_id
        or_short = or_id.split("/", 1)[-1].split(":", 1)[0]
        if norm_short and len(norm_short) >= 6 and normalize_arch_token(or_short) == norm_short:
            return or_id
    return None


def match_aa_model(repo_id: str, aa_models: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not aa_models:
        return None
    _, short_name = repo_id.split("/", 1) if "/" in repo_id else ("", repo_id)
    norm_short = normalize_arch_token(short_name)
    if len(norm_short) < 5:
        return None
    for item in aa_models:
        if not isinstance(item, dict):
            continue
        for field in ("slug", "name"):
            val = str(item.get(field) or "")
            if val and normalize_arch_token(val) == norm_short:
                return item
    return None


def infer_pr_arch_name(title: str) -> str:
    m = PR_ARCH_EXTRACT_RE.search(title)
    raw = (m.group(1) or m.group(2)) if m else title
    cleaned = re.sub(r"[\[\]\(\)`'\"]+", " ", raw)
    parts = [p for p in re.split(r"[\s,/]+", cleaned) if p]
    kept: list[str] = []
    for part in parts:
        low = part.lower().strip(":-")
        if not low or low in PR_STOP_WORDS:
            if kept:
                break
            continue
        kept.append(part.strip(":-"))
        if len(kept) >= 3:
            break
    return " ".join(kept) if kept else title[:40].strip()


def filter_upstream_leak_prs(
    prs: list[dict[str, Any]],
    *,
    live_hf_ids: set[str],
    live_model_types: set[str],
) -> list[dict[str, Any]]:
    """Filter GitHub search PRs down to genuine new-model pre-release leaks."""
    live_norms = {normalize_arch_token(x.split("/", 1)[-1]) for x in live_hf_ids}
    live_norms |= {normalize_arch_token(mt) for mt in live_model_types if mt}
    results: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for pr in prs:
        if not isinstance(pr, dict):
            continue
        title = str(pr.get("title") or "").strip()
        if not title:
            continue
        if not UPSTREAM_PR_TITLE_ALLOW_RE.search(title):
            continue
        if UPSTREAM_PR_TITLE_NOISE_RE.search(title):
            continue

        repo_url = str(pr.get("repository_url") or "")
        repo_slug = "/".join(repo_url.rstrip("/").split("/")[-2:]) if "/" in repo_url else str(pr.get("repo") or "")
        number = pr.get("number")
        if not repo_slug or not number:
            continue
        key = f"{repo_slug}#{number}"
        if key in seen_keys:
            continue
        seen_keys.add(key)

        inferred = infer_pr_arch_name(title)
        inf_norm = normalize_arch_token(inferred)
        if not inf_norm or len(inf_norm) < 3:
            continue

        # If this model is already covered by a live HF survivor in the same run, skip duplicate leak alert.
        already_live = any(
            (len(ln) >= 4 and (ln in inf_norm or inf_norm in ln))
            for ln in live_norms
            if ln
        )
        if already_live:
            continue

        results.append({
            "item_id": key,
            "kind": "upstream_pr",
            "repo": repo_slug,
            "number": int(number),
            "title": title,
            "inferred_model": inferred,
            "state": str(pr.get("state") or "open"),
            "created_at": str(pr.get("created_at") or ""),
            "url": str(pr.get("html_url") or ""),
            "tags": ["PRE-RELEASE-LEAK"],
        })

    results.sort(key=lambda x: x.get("created_at") or "", reverse=True)
    return results


def evaluate_hf_action_tags(
    model: dict[str, Any],
    *,
    full_config: dict[str, Any] | None,
    exl3_tokens: set[str],
    mlx_models: set[str],
    omlx_patches: set[str],
    exl3_pr_count: int | None,
    omlx_pr_count: int | None,
    dflash_repos: list[dict[str, Any]],
    dspark_repos: list[dict[str, Any]],
    openrouter_models: list[dict[str, Any]],
    aa_models: list[dict[str, Any]],
    require_verified_pr_count: bool = False,
) -> dict[str, Any]:
    """Compute crisp action tags and metadata for one surviving HF model."""
    repo_id = str(model.get("id") or "")
    tags_raw = [t for t in (model.get("tags") or []) if isinstance(t, str)]
    custom_code = "custom_code" in {t.lower() for t in tags_raw}
    model_type = extract_model_type(model, full_config)
    architectures = extract_architectures(model, full_config)
    params = extract_safetensors_total(model) or 0
    likes = int(model.get("likes") or 0)
    trending = float(model.get("trendingScore") or 0.0)
    max_ctx = extract_max_context(full_config)
    special_flags = extract_special_arch_flags(full_config)
    has_loop = detect_has_loop(model_type, architectures, special_flags)

    needs_engine_check = (
        custom_code
        or (model_type.lower() not in KNOWN_STD_TYPES)
        or bool(special_flags)
        or has_loop
    )

    exl3_supported = exllamav3_supports_model(
        model_type, architectures, exl3_tokens, has_loop=has_loop
    )
    omlx_supported = omlx_supports_model(
        model_type,
        mlx_models,
        omlx_patches,
        has_loop=has_loop,
        custom_code=custom_code,
    )

    exl3_checked = bool(exl3_tokens) or exl3_pr_count is not None
    omlx_checked = bool(mlx_models or omlx_patches) or omlx_pr_count is not None

    action_tags: list[str] = []
    if needs_engine_check:
        exl3_no_open_pr = (exl3_pr_count == 0) if require_verified_pr_count else (exl3_pr_count is None or exl3_pr_count == 0)
        omlx_no_open_pr = (omlx_pr_count == 0) if require_verified_pr_count else (omlx_pr_count is None or omlx_pr_count == 0)
        if exl3_checked and not exl3_supported and exl3_no_open_pr:
            action_tags.append("ENGINE-PR:exllamav3")
        if omlx_checked and not omlx_supported and omlx_no_open_pr:
            action_tags.append("ENGINE-PR:omlx")

    if params > FRONTIER_SCALE_MIN_PARAMS:
        action_tags.append("FRONTIER-SCALE")

    quantcliff_priority = None
    if MIN_PARAMS <= params <= QUANTCLIFF_MAX_PARAMS:
        action_tags.append("QUANTCLIFF")
        if likes >= 500 or trending >= 250 or (max_ctx is not None and max_ctx >= 262144):
            quantcliff_priority = "HIGH"
        else:
            quantcliff_priority = "NORMAL"

    dflash_matches = build_drafter_matches(repo_id, dflash_repos)
    dspark_matches = build_drafter_matches(repo_id, dspark_repos)
    if params <= DRAFTER_MAX_PARAMS and (likes >= 300 or trending >= 100) and not dflash_matches:
        action_tags.append("DRAFTER")

    or_id = match_openrouter_model(repo_id, openrouter_models)
    aa_info = match_aa_model(repo_id, aa_models)

    return {
        "item_id": repo_id,
        "kind": "hf_model",
        "url": f"https://huggingface.co/{repo_id}",
        "pipeline_tag": str(model.get("pipeline_tag") or ""),
        "created_at": str(model.get("createdAt") or ""),
        "last_modified": str(model.get("lastModified") or ""),
        "params": params,
        "params_label": format_params(params),
        "likes": likes,
        "trending_score": trending,
        "model_type": model_type,
        "architectures": architectures,
        "custom_code": custom_code,
        "has_loop": has_loop,
        "special_flags": special_flags,
        "max_context": max_ctx,
        "exllamav3_supported": exl3_supported,
        "exllamav3_prs": exl3_pr_count,
        "omlx_supported": omlx_supported,
        "omlx_prs": omlx_pr_count,
        "dflash_drafters": dflash_matches,
        "dspark_drafters": dspark_matches,
        "has_dspark": bool(dspark_matches),
        "quantcliff_priority": quantcliff_priority,
        "openrouter_id": or_id,
        "aa_intelligence_index": (
            aa_info.get("evaluations", {}).get("artificial_analysis_intelligence_index")
            if isinstance(aa_info, dict) and isinstance(aa_info.get("evaluations"), dict)
            else None
        ),
        "tags": action_tags,
    }


def _github_headers(token: str | None) -> dict[str, str]:
    hdrs = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    return hdrs


def fetch_github_dir_names(
    repo: str,
    path: str,
    *,
    token: str | None,
    timeout: float,
) -> set[str]:
    url = f"{GITHUB_API_BASE}/repos/{repo}/contents/{path}"
    data = http_get_json(url, headers=_github_headers(token), timeout=timeout)
    names: set[str] = set()
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                name = entry["name"]
                if name.endswith(".py"):
                    name = name[:-3]
                if not name.startswith("__"):
                    names.add(name)
    return names


def search_github_prs(
    query: str,
    *,
    token: str,
    per_page: int = 30,
    timeout: float = 8.0,
) -> list[dict[str, Any]]:
    qs = urllib.parse.urlencode({"q": query, "sort": "created", "order": "desc", "per_page": per_page})
    url = f"{GITHUB_API_BASE}/search/issues?{qs}"
    data = http_get_json(url, headers=_github_headers(token), timeout=timeout)
    items = data.get("items") if isinstance(data, dict) else None
    return items if isinstance(items, list) else []


def count_engine_prs(
    engine_repo: str,
    model_type: str,
    repo_id: str,
    *,
    token: str,
    timeout: float = 8.0,
) -> int:
    """Count open or merged PRs in engine_repo referencing model_type or model short name."""
    short_name = repo_id.split("/", 1)[-1]
    # Build concise title search terms (positive qualifiers only).
    terms: list[str] = []
    if model_type:
        terms.append(model_type)
    # Strip trailing parameter size suffix like -35B-A3B or -8b to catch family PRs like "Qwen4" / "MiniCPM5".
    family = re.sub(r"[-_](?:\d+(?:\.\d+)?[bBmM]|A\d+(?:\.\d+)?[bBmM]|v\d+(?:\.\d+)?).*$", "", short_name)
    for cand in (short_name, family):
        cand = cand.strip("-_")
        if cand and len(cand) >= 4 and cand.lower() not in {t.lower() for t in terms}:
            terms.append(cand)
    terms_expr = " OR ".join(f'"{t}"' for t in terms[:3])
    query = f"repo:{engine_repo} is:pr in:title ({terms_expr})"
    items = search_github_prs(query, token=token, per_page=15, timeout=timeout)
    active = 0
    for item in items:
        state = str(item.get("state") or "").lower()
        pr_meta = item.get("pull_request")
        merged = isinstance(pr_meta, dict) and bool(pr_meta.get("merged_at"))
        if state == "open" or merged:
            active += 1
    return active


def fetch_atom_commits(repo: str, branch: str, *, timeout: float = 6.0) -> list[dict[str, str]]:
    """Zero-key fallback: fetch Atom commit feed for low-velocity repos."""
    url = f"https://github.com/{repo}/commits/{branch}.atom"
    xml_text = http_get_text(url, timeout=timeout)
    root = ET.fromstring(xml_text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entries: list[dict[str, str]] = []
    for entry in root.findall("a:entry", ns):
        title_el = entry.find("a:title", ns)
        updated_el = entry.find("a:updated", ns)
        link_el = entry.find("a:link", ns)
        entries.append({
            "repo": repo,
            "title": (title_el.text or "").strip() if title_el is not None else "",
            "updated": (updated_el.text or "").strip() if updated_el is not None else "",
            "url": (link_el.attrib.get("href") or "").strip() if link_el is not None else "",
        })
    return entries


def fetch_modelscope_cn_org(org: str, *, timeout: float = 3.5) -> list[dict[str, Any]]:
    """Best-effort short-timeout ModelScope Chinese frontier org check."""
    payload = json.dumps({
        "PageSize": 5,
        "PageNumber": 1,
        "SortBy": "GmtModified",
        "Target": "",
        "SingleCriterion": [{"category": "organizations", "predicate": "equal", "StringValue": org}],
    }).encode("utf-8")
    _, raw = http_fetch(
        MODELSCOPE_DOLPHIN_URL,
        headers={"Content-Type": "application/json"},
        method="PUT",
        body=payload,
        timeout=timeout,
    )
    data = json.loads(raw.decode("utf-8", errors="replace"))
    models = ((data.get("Data") or {}).get("Model") or {}).get("Models") or []
    out: list[dict[str, Any]] = []
    for m in models:
        if isinstance(m, dict) and m.get("Path") and m.get("Name"):
            out.append({
                "id": f"{m['Path']}/{m['Name']}",
                "created_ts": m.get("CreatedTime"),
                "updated_ts": m.get("LastUpdatedTime"),
                "likes": m.get("Stars") or 0,
                "downloads": m.get("Downloads") or 0,
            })
    return out


def collect_live_signals(
    *,
    days: int,
    no_github: bool,
    no_modelscope: bool,
    timeout: float,
) -> dict[str, Any]:
    """Run all Stage 1 collectors in parallel and Stage 3 targeted survivor checks."""
    t0 = time.monotonic()
    now = utc_now()
    since_date = (now - dt.timedelta(days=min(days, 14))).strftime("%Y-%m-%d")

    gh_token = resolve_github_token(no_github=no_github)
    hf_token = resolve_hf_token()
    aa_key = resolve_aa_api_key()
    hf_headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None

    warnings: list[str] = []
    hf_by_id: dict[str, dict[str, Any]] = {}
    dflash_repos: list[dict[str, Any]] = []
    dspark_repos: list[dict[str, Any]] = []
    openrouter_models: list[dict[str, Any]] = []
    exl3_tokens: set[str] = set()
    mlx_models: set[str] = set()
    omlx_patches: set[str] = set()
    raw_upstream_prs: list[dict[str, Any]] = []
    atom_commits: list[dict[str, str]] = []
    modelscope_hits: list[dict[str, Any]] = []
    aa_models: list[dict[str, Any]] = []

    def _hf_list(params: dict[str, str | int]) -> list[dict[str, Any]]:
        url = build_hf_models_url(params)
        data = http_get_json(url, headers=hf_headers, timeout=timeout)
        return data if isinstance(data, list) else []

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        futs: dict[concurrent.futures.Future[Any], str] = {}

        # Launch slowest collectors FIRST so they overlap completely with fast HF calls.
        if gh_token:
            q_primary = (
                "repo:huggingface/transformers repo:ggml-org/llama.cpp repo:ml-explore/mlx-lm "
                f'is:pr created:>={since_date} in:title ("Add new model" OR "Add model" OR "Add support for" OR "model:" OR "inference support")'
            )
            q_fast = (
                "repo:vllm-project/vllm repo:sgl-project/sglang "
                f'is:pr created:>={since_date} in:title ("[Model]" OR "Day-0" OR "Add new model" OR "Add model support")'
            )
            q_recipes = (
                "repo:local-inference-lab/hyperflare-blackwell-recipes "
                f'is:pr created:>={since_date} in:title ("recipe" OR "Add new model" OR "Add model")'
            )
            futs[pool.submit(search_github_prs, q_primary, token=gh_token, per_page=30, timeout=timeout)] = "gh_leaks_primary"
            futs[pool.submit(search_github_prs, q_fast, token=gh_token, per_page=25, timeout=timeout)] = "gh_leaks_fast"
            futs[pool.submit(search_github_prs, q_recipes, token=gh_token, per_page=25, timeout=timeout)] = "gh_leaks_recipes"
        elif not no_github:
            warnings.append("github_search_skipped:no_token")
            for repo, br in LOW_VEL_ATOM_REPOS:
                futs[pool.submit(fetch_atom_commits, repo, br, timeout=min(timeout, 5.0))] = f"atom:{repo}"

        # Optional ModelScope best-effort check (short 2.2s timeout, runs in parallel from t=0).
        if not no_modelscope:
            ms_timeout = min(timeout, 2.2)
            for cn_org in MODELSCOPE_CN_ORGS:
                futs[pool.submit(fetch_modelscope_cn_org, cn_org, timeout=ms_timeout)] = f"modelscope:{cn_org}"

        # Optional Artificial Analysis v2 API (only when AA_API_KEY env var is set).
        if aa_key:
            futs[pool.submit(
                http_get_json,
                AA_LANGUAGE_MODELS_URL,
                headers={"x-api-key": aa_key},
                timeout=timeout,
            )] = "aa_v2"

        # OpenRouter Tier 0 corroborator (~105ms).
        futs[pool.submit(http_get_json, OPENROUTER_MODELS_URL, timeout=timeout)] = "openrouter"

        # Direct exllamav3 architecture checks (master + dev branches).
        for idx, arch_url in enumerate(EXLLAMAV3_ARCH_URLS):
            futs[pool.submit(http_get_text, arch_url, timeout=timeout)] = f"exl3_arch:{idx}"

        # mlx-lm & omlx model directories (uses GH token if available; unauth fallback if not --no-github).
        if not no_github:
            futs[pool.submit(
                fetch_github_dir_names, "ml-explore/mlx-lm", "mlx_lm/models", token=gh_token, timeout=timeout
            )] = "mlx_models"
            futs[pool.submit(
                fetch_github_dir_names, "jundot/omlx", "omlx/patches", token=gh_token, timeout=timeout
            )] = "omlx_patches"

        # HF Tier 0: BOTH text-generation AND image-text-to-text trending.
        futs[pool.submit(_hf_list, {"pipeline_tag": "text-generation", "sort": "trendingScore", "limit": 100})] = "hf_trend_txt"
        futs[pool.submit(_hf_list, {"pipeline_tag": "image-text-to-text", "sort": "trendingScore", "limit": 100})] = "hf_trend_vlm"

        # HF Tier 0: 2-call DFlash / DSpark drafter index.
        futs[pool.submit(
            http_get_json,
            f"{HF_API_BASE}?search=dflash&limit=100&expand[]=tags",
            headers=hf_headers,
            timeout=timeout,
        )] = "hf_dflash"
        futs[pool.submit(
            http_get_json,
            f"{HF_API_BASE}?search=dspark&limit=100&expand[]=tags",
            headers=hf_headers,
            timeout=timeout,
        )] = "hf_dspark"

        # HF Tier 0: Watched frontier orgs (both createdAt and lastModified to catch stealth public flips).
        for org in WATCHED_ORGS:
            futs[pool.submit(_hf_list, {"author": org, "sort": "createdAt", "limit": 5})] = f"hf_org:created:{org}"
            futs[pool.submit(_hf_list, {"author": org, "sort": "lastModified", "limit": 5})] = f"hf_org:modified:{org}"

        hf_queries_attempted = sum(
            1 for lbl in futs.values() if lbl.startswith(("hf_trend_", "hf_org:"))
        )
        hf_queries_succeeded = 0

        for fut in concurrent.futures.as_completed(futs):
            label = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                if label.startswith("modelscope:"):
                    # Best-effort only; ignore transient timeouts silently.
                    continue
                warnings.append(f"{label}:{type(exc).__name__}")
                continue

            if label.startswith("hf_trend_") or label.startswith("hf_org:"):
                hf_queries_succeeded += 1
                for item in res or []:
                    if isinstance(item, dict) and item.get("id"):
                        rid = str(item["id"])
                        prev = hf_by_id.get(rid)
                        if prev is None or (item.get("config") and not prev.get("config")):
                            hf_by_id[rid] = item
            elif label == "hf_dflash":
                dflash_repos = res if isinstance(res, list) else []
            elif label == "hf_dspark":
                dspark_repos = res if isinstance(res, list) else []
            elif label == "openrouter":
                if isinstance(res, dict) and isinstance(res.get("data"), list):
                    openrouter_models = res["data"]
            elif label.startswith("exl3_arch:"):
                exl3_tokens |= parse_exllamav3_architectures(str(res))
            elif label == "mlx_models":
                mlx_models = set(res)
            elif label == "omlx_patches":
                omlx_patches = set(res)
            elif label.startswith("gh_leaks_"):
                if isinstance(res, list):
                    raw_upstream_prs.extend(res)
            elif label.startswith("atom:"):
                if isinstance(res, list):
                    atom_commits.extend(res)
            elif label.startswith("modelscope:"):
                if isinstance(res, list):
                    modelscope_hits.extend(res)
            elif label == "aa_v2":
                if isinstance(res, dict) and isinstance(res.get("data"), list):
                    aa_models = res["data"]

    # OpenRouter open-weight discovery: pull HF metadata for newly hosted open-weight models not yet in hf_by_id.
    recent_or_open_weight = extract_recent_openrouter_open_weight(openrouter_models, now=now, days=days)
    missing_or_hf_ids = [
        item["hugging_face_id"]
        for item in recent_or_open_weight
        if item["hugging_face_id"] not in hf_by_id
    ][:8]
    if missing_or_hf_ids:
        expand_qs = urllib.parse.urlencode([("expand[]", f) for f in HF_EXPAND_FIELDS])
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            or_futs = {
                pool.submit(
                    http_get_json,
                    f"{HF_API_BASE}/{urllib.parse.quote(hid, safe='/')}?{expand_qs}",
                    headers=hf_headers,
                    timeout=min(timeout, 5.0),
                ): hid
                for hid in missing_or_hf_ids
            }
            for fut in concurrent.futures.as_completed(or_futs):
                try:
                    item = fut.result()
                except Exception:
                    continue
                if isinstance(item, dict) and item.get("id"):
                    hf_by_id[str(item["id"])] = item

    # Stage 2: 6-stage deterministic anti-noise funnel on HF candidates.
    survivors, funnel_stats = filter_hf_candidates(list(hf_by_id.values()), now=now, days=days)

    # Stage 3: Targeted config.json + exllamav3/omlx open-PR gap checks ONLY for survivors.
    configs_by_id: dict[str, dict[str, Any]] = {}
    exl3_prs_by_id: dict[str, int] = {}
    omlx_prs_by_id: dict[str, int] = {}

    if survivors:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            cfg_futs: dict[concurrent.futures.Future[Any], str] = {}
            for m in survivors:
                rid = str(m["id"])
                cfg_url = f"{HF_RESOLVE_BASE}/{urllib.parse.quote(rid, safe='/')}/resolve/main/config.json"
                cfg_futs[pool.submit(http_get_json, cfg_url, headers=hf_headers, timeout=min(timeout, 6.0))] = rid
            for fut in concurrent.futures.as_completed(cfg_futs):
                rid = cfg_futs[fut]
                try:
                    data = fut.result()
                    if isinstance(data, dict):
                        configs_by_id[rid] = data
                except Exception:
                    continue

        if gh_token:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                pr_futs: dict[concurrent.futures.Future[int], tuple[str, str]] = {}
                for m in survivors:
                    rid = str(m["id"])
                    full_cfg = configs_by_id.get(rid)
                    mtype = extract_model_type(m, full_cfg)
                    archs = extract_architectures(m, full_cfg)
                    tags_low = {str(t).lower() for t in (m.get("tags") or [])}
                    custom_code = "custom_code" in tags_low
                    special_flags = extract_special_arch_flags(full_cfg)
                    has_loop = detect_has_loop(mtype, archs, special_flags)
                    needs_check = (
                        custom_code
                        or (mtype.lower() not in KNOWN_STD_TYPES)
                        or bool(special_flags)
                        or has_loop
                    )
                    if not needs_check:
                        continue
                    if not exllamav3_supports_model(mtype, archs, exl3_tokens, has_loop=has_loop):
                        pr_futs[
                            pool.submit(count_engine_prs, "turboderp-org/exllamav3", mtype, rid, token=gh_token, timeout=timeout)
                        ] = ("exllamav3", rid)
                    if not omlx_supports_model(mtype, mlx_models, omlx_patches, has_loop=has_loop, custom_code=custom_code):
                        pr_futs[
                            pool.submit(count_engine_prs, "jundot/omlx", mtype, rid, token=gh_token, timeout=timeout)
                        ] = ("omlx", rid)

                for fut in concurrent.futures.as_completed(pr_futs):
                    eng, rid = pr_futs[fut]
                    try:
                        cnt = fut.result()
                    except Exception as exc:
                        warnings.append(f"engine_pr_check:{eng}:{rid}:{type(exc).__name__}")
                        continue
                    if eng == "exllamav3":
                        exl3_prs_by_id[rid] = cnt
                    else:
                        omlx_prs_by_id[rid] = cnt

    hf_alerts: list[dict[str, Any]] = []
    for m in survivors:
        rid = str(m["id"])
        alert = evaluate_hf_action_tags(
            m,
            full_config=configs_by_id.get(rid),
            exl3_tokens=exl3_tokens,
            mlx_models=mlx_models,
            omlx_patches=omlx_patches,
            exl3_pr_count=exl3_prs_by_id.get(rid),
            omlx_pr_count=omlx_prs_by_id.get(rid),
            dflash_repos=dflash_repos,
            dspark_repos=dspark_repos,
            openrouter_models=openrouter_models,
            aa_models=aa_models,
            require_verified_pr_count=bool(gh_token),
        )
        if alert["tags"]:
            hf_alerts.append(alert)

    live_hf_ids = {a["item_id"] for a in hf_alerts}
    live_model_types = {a["model_type"] for a in hf_alerts if a.get("model_type")}
    pr_alerts = filter_upstream_leak_prs(
        raw_upstream_prs,
        live_hf_ids=live_hf_ids,
        live_model_types=live_model_types,
    )

    elapsed_s = round(time.monotonic() - t0, 2)
    hf_fetch_failed = hf_queries_attempted > 0 and hf_queries_succeeded == 0
    return {
        "generated_utc": iso_utc(now),
        "elapsed_s": elapsed_s,
        "tier": 2 if (gh_token and aa_key) else (1 if gh_token else 0),
        "days": days,
        "hf_fetch_failed": hf_fetch_failed,
        "funnel": funnel_stats,
        "counts": {
            "hf_candidates": len(hf_by_id),
            "hf_queries_attempted": hf_queries_attempted,
            "hf_queries_succeeded": hf_queries_succeeded,
            "hf_alerts": len(hf_alerts),
            "upstream_leak_alerts": len(pr_alerts),
            "exllamav3_arch_tokens": len(exl3_tokens),
            "mlx_models": len(mlx_models),
            "omlx_patches": len(omlx_patches),
            "openrouter_models": len(openrouter_models),
            "openrouter_recent_open_weight": len(recent_or_open_weight),
            "modelscope_hits": len(modelscope_hits),
            "atom_commits": len(atom_commits),
            "aa_models": len(aa_models),
        },
        "warnings": warnings,
        "alerts": hf_alerts + pr_alerts,
        "openrouter_ids": [str(x.get("id")) for x in openrouter_models if isinstance(x, dict) and x.get("id")],
    }


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {
            "schema_version": SCHEMA_VERSION,
            "last_run_utc": None,
            "seen_items": {},
            "seen_upstream_prs": {},
            "seen_openrouter_ids": [],
            "alert_log": [],
        }
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {
            "schema_version": SCHEMA_VERSION,
            "last_run_utc": None,
            "seen_items": {},
            "seen_upstream_prs": {},
            "seen_openrouter_ids": [],
            "alert_log": [],
        }
    if not isinstance(data, dict):
        data = {}
    data.setdefault("schema_version", SCHEMA_VERSION)
    data.setdefault("last_run_utc", None)
    data.setdefault("seen_items", {})
    data.setdefault("seen_upstream_prs", {})
    data.setdefault("seen_openrouter_ids", [])
    data.setdefault("alert_log", [])
    return data


def save_state_atomic(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_name(f"{state_path.name}.tmp.{os.getpid()}")
    payload = json.dumps(state, indent=2, sort_keys=True) + "\n"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, state_path)


def apply_state_dedup(
    alerts: list[dict[str, Any]],
    state: dict[str, Any],
    *,
    now: dt.datetime,
    openrouter_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (new_alerts, updated_state) deduplicated by (item_id, action_tag)."""
    now_iso = iso_utc(now)
    new_state = json.loads(json.dumps(state))
    seen_items: dict[str, Any] = new_state.setdefault("seen_items", {})
    seen_prs: dict[str, str] = new_state.setdefault("seen_upstream_prs", {})
    alert_log: list[str] = list(new_state.setdefault("alert_log", []))

    # Prune seen_upstream_prs older than 45 days.
    prune_cutoff = now - dt.timedelta(days=45)
    for pr_key in list(seen_prs.keys()):
        ts = parse_iso_utc(seen_prs.get(pr_key))
        if ts is not None and ts < prune_cutoff:
            del seen_prs[pr_key]

    new_alerts: list[dict[str, Any]] = []
    for alert in alerts:
        item_id = str(alert["item_id"])
        tags = list(alert.get("tags") or [])
        prev = seen_items.get(item_id)
        prev_tags = set(prev.get("tags_alerted") or []) if isinstance(prev, dict) else set()
        fresh_tags = [t for t in tags if t not in prev_tags]

        if fresh_tags:
            enriched = dict(alert)
            enriched["new_tags"] = fresh_tags
            new_alerts.append(enriched)
            merged_tags = sorted(prev_tags | set(tags))
            seen_items[item_id] = {
                "first_seen_utc": prev.get("first_seen_utc", now_iso) if isinstance(prev, dict) else now_iso,
                "last_seen_utc": now_iso,
                "tags_alerted": merged_tags,
                "kind": alert.get("kind"),
                "likes_at_alert": alert.get("likes"),
                "trending_at_alert": alert.get("trending_score"),
            }
            if alert.get("kind") == "upstream_pr":
                seen_prs[item_id] = now_iso
            # Append deterministic timestamp-free digest entry for --trigger-check.
            tag_str = " ".join(f"[{t}]" for t in fresh_tags)
            log_line = f"{item_id} | {tag_str}"
            if log_line not in alert_log:
                alert_log.append(log_line)
        elif isinstance(prev, dict):
            prev["last_seen_utc"] = now_iso

    new_state["alert_log"] = alert_log[-50:]
    if openrouter_ids is not None:
        merged_or = sorted(set(new_state.get("seen_openrouter_ids") or []) | set(openrouter_ids))
        new_state["seen_openrouter_ids"] = merged_or
    new_state["last_run_utc"] = now_iso
    return new_alerts, new_state


def detect_quant_family(
    repo_id: str,
    tags: list[str] | None = None,
    siblings: list[dict[str, Any]] | None = None,
) -> tuple[str, float]:
    """Detect quantization family and approximate bits-per-weight for compact fleet candidates."""
    _, repo_name = repo_id.split("/", 1) if "/" in repo_id else ("", repo_id)
    sib_names: list[str] = []
    for s in siblings or []:
        if isinstance(s, dict):
            rfn = str(s.get("rfilename") or "")
            if rfn.lower().endswith((".gguf", ".safetensors")) and "mmproj" not in rfn.lower():
                sib_names.append(rfn)
    tag_strs = [str(t) for t in (tags or []) if isinstance(t, str)]
    haystacks = [repo_name, " ".join(sib_names), " ".join(tag_strs)]

    for pat, label, bpw in FLEET_QUANT_PATTERNS:
        if label == "ternary":
            continue
        for text in haystacks:
            if not text:
                continue
            m = pat.search(text)
            if not m:
                continue
            if label == "dynamic":
                tok = m.group(1)
                digits = re.search(r"([2-8])", tok)
                est_bpw = (float(digits.group(1)) + 0.35) if digits else bpw
                return tok, est_bpw
            if label == "dynamic_bit":
                bits = int(m.group(1))
                prefix = "mlx-" if ("mlx" in repo_id.lower() or "mlx" in {t.lower() for t in tag_strs}) else ""
                return f"{prefix}{bits}bit", float(bits) + 0.5
            return label, bpw

    for text in haystacks:
        if text and re.search(r"(?<![a-z0-9])ternary(?![a-z0-9])", text, re.IGNORECASE):
            return "ternary", 2.1

    tags_low = {t.lower() for t in tag_strs}
    if "gguf" in tags_low or repo_name.lower().endswith("-gguf") or any(n.lower().endswith(".gguf") for n in sib_names):
        return "gguf", 4.5
    if "mlx" in tags_low or repo_id.lower().startswith("mlx-community/"):
        return "mlx-4bit", 4.5
    return "bf16", 16.0


def detect_mtp_indicator(
    model: dict[str, Any],
    full_config: dict[str, Any] | None = None,
) -> bool:
    """Detect whether a model includes a Multi-Token Prediction (MTP) draft head."""
    for cfg in (full_config, model.get("config")):
        if not isinstance(cfg, dict):
            continue
        for sub in (cfg, cfg.get("text_config")):
            if not isinstance(sub, dict):
                continue
            for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
                val = sub.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return True
    repo_id = str(model.get("id") or "")
    if FLEET_MTP_TOKEN_RE.search(repo_id):
        return True
    for s in model.get("siblings") or []:
        if isinstance(s, dict):
            rfn = str(s.get("rfilename") or "")
            if FLEET_MTP_TOKEN_RE.search(rfn):
                return True
    for tag in model.get("tags") or []:
        if isinstance(tag, str) and FLEET_MTP_TOKEN_RE.search(tag):
            return True
    return False


def detect_architecture(
    model: dict[str, Any],
    full_config: dict[str, Any] | None = None,
) -> str:
    """Detect model architecture string from HF config, GGUF metadata, or repo name."""
    mtype = extract_model_type(model, full_config)
    if mtype:
        return mtype
    gguf_meta = model.get("gguf")
    if isinstance(gguf_meta, dict):
        arch = gguf_meta.get("architecture")
        if isinstance(arch, str) and arch.strip():
            return arch.strip()
    archs = extract_architectures(model, full_config)
    if archs:
        return archs[0]
    repo_low = str(model.get("id") or "").lower()
    for token, arch_label in (
        ("qwen4", "qwen4"),
        ("qwen3.8", "qwen3_8"),
        ("qwen3.5", "qwen3_5"),
        ("qwen3", "qwen3"),
        ("qwen2.5", "qwen2"),
        ("bonsai", "qwen3_ternary"),
        ("gemma-4", "gemma4"),
        ("gemma4", "gemma4"),
        ("gemma-3", "gemma3"),
        ("glm-4", "glm4"),
        ("devstral", "mistral"),
        ("mistral", "mistral"),
        ("deepseek", "deepseek"),
        ("llama", "llama"),
    ):
        if token in repo_low:
            return arch_label
    return "unknown"


def _extract_param_count_from_name(repo_id: str) -> int | None:
    _, repo_name = repo_id.split("/", 1) if "/" in repo_id else ("", repo_id)
    matches = [float(m.group(1)) for m in FLEET_PARAM_NAME_RE.finditer(repo_name)]
    if not matches:
        return None
    # Prefer the largest parameter marker (e.g. 35B in Qwen4-35B-A3B).
    return int(max(matches) * 1e9)


def estimate_compact_size_gb(
    model: dict[str, Any],
    quant_family: str,
    approx_bpw: float,
) -> tuple[float | None, str]:
    """Estimate single-variant weight footprint in decimal GB (1e9 bytes)."""
    st = model.get("safetensors")
    if isinstance(st, dict):
        tfs = st.get("totalFileSize")
        if isinstance(tfs, (int, float)) and not isinstance(tfs, bool) and tfs > 0:
            return round(float(tfs) / 1e9, 2), "safetensors_bytes"

    gguf_meta = model.get("gguf")
    if isinstance(gguf_meta, dict):
        gguf_bytes = gguf_meta.get("totalFileSize")
        gguf_params = gguf_meta.get("total")
        # Multi-file GGUF repos sometimes report an F16 sibling in totalFileSize while also shipping compact quants.
        if (
            isinstance(gguf_bytes, (int, float))
            and not isinstance(gguf_bytes, bool)
            and gguf_bytes > 0
        ):
            gb = float(gguf_bytes) / 1e9
            if gb <= FLEET_MAX_SIZE_GB or approx_bpw >= 12.0:
                return round(gb, 2), "gguf_bytes"
            if isinstance(gguf_params, (int, float)) and gguf_params > 0 and approx_bpw < 12.0:
                est_gb = (float(gguf_params) * (approx_bpw / 8.0)) / 1e9
                return round(est_gb, 2), "gguf_params_bpw_estimate"
            return round(gb, 2), "gguf_bytes"
        if isinstance(gguf_params, (int, float)) and not isinstance(gguf_params, bool) and gguf_params > 0:
            est_gb = (float(gguf_params) * (approx_bpw / 8.0)) / 1e9
            return round(est_gb, 2), "gguf_params_bpw_estimate"

    params = extract_safetensors_total(model)
    if params and params > 0:
        est_gb = (float(params) * (approx_bpw / 8.0)) / 1e9
        return round(est_gb, 2), "params_bpw_estimate"

    name_params = _extract_param_count_from_name(str(model.get("id") or ""))
    if name_params and name_params > 0:
        est_gb = (float(name_params) * (approx_bpw / 8.0)) / 1e9
        return round(est_gb, 2), "name_bpw_estimate"

    return None, "unknown"


def classify_fleet_tier(size_gb: float | None) -> str | None:
    """Classify estimated weight size (GB) into target fleet tier, or None if over 20 GB ceiling."""
    if size_gb is None or size_gb <= 0:
        return None
    for tier_name, ceiling_gb in FLEET_TIER_CEILINGS_GB:
        if size_gb <= ceiling_gb:
            return tier_name
    return None


def filter_fleet_compact_candidates(
    models: list[dict[str, Any]],
    *,
    now: dt.datetime,
    days: int = 30,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter and enrich compact/quantized local coding candidates for the fleet-compact track."""
    stats = {
        "raw": len(models),
        "age_excluded": 0,
        "org_excluded": 0,
        "domain_excluded": 0,
        "gated_or_private": 0,
        "size_exceeded_or_unknown": 0,
        "surviving": 0,
    }
    cutoff = now - dt.timedelta(days=days)
    queue: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for m in models:
        if not isinstance(m, dict):
            continue
        repo_id = str(m.get("id") or m.get("modelId") or "").strip()
        if not repo_id or "/" not in repo_id or repo_id in seen_ids:
            continue
        seen_ids.add(repo_id)

        org, repo_name = repo_id.split("/", 1)
        if org.lower() not in FLEET_COMPACT_ORGS_LOWER:
            stats["org_excluded"] += 1
            continue

        if is_gated_model(m) or m.get("private") is True:
            stats["gated_or_private"] += 1
            continue

        created_dt = parse_iso_utc(m.get("createdAt"))
        modified_dt = parse_iso_utc(m.get("lastModified"))
        fresh = (
            (created_dt is not None and created_dt >= cutoff)
            or (modified_dt is not None and modified_dt >= cutoff)
        )
        if not fresh:
            stats["age_excluded"] += 1
            continue

        pipeline_tag = str(m.get("pipeline_tag") or "").lower()
        if pipeline_tag in FLEET_NON_LLM_PIPELINES or FLEET_NON_LLM_RE.search(repo_name):
            stats["domain_excluded"] += 1
            continue

        tags_raw = [t for t in (m.get("tags") or []) if isinstance(t, str)]
        siblings = m.get("siblings") if isinstance(m.get("siblings"), list) else None
        quant_family, approx_bpw = detect_quant_family(repo_id, tags_raw, siblings)
        size_gb, size_source = estimate_compact_size_gb(m, quant_family, approx_bpw)
        tier = classify_fleet_tier(size_gb)
        if tier is None:
            stats["size_exceeded_or_unknown"] += 1
            continue

        arch = detect_architecture(m)
        has_mtp = detect_mtp_indicator(m)
        params = extract_safetensors_total(m)
        if params is None and isinstance(m.get("gguf"), dict):
            gt = m["gguf"].get("total")
            if isinstance(gt, (int, float)) and not isinstance(gt, bool) and gt > 0:
                params = int(gt)
        if params is None:
            params = _extract_param_count_from_name(repo_id)

        cand_tags = ["FLEET-COMPACT", f"TIER:{tier}"]
        if has_mtp:
            cand_tags.append("MTP")

        queue.append({
            "item_id": repo_id,
            "kind": "fleet_candidate",
            "url": f"https://huggingface.co/{repo_id}",
            "org": org,
            "pipeline_tag": str(m.get("pipeline_tag") or ""),
            "created_at": str(m.get("createdAt") or ""),
            "last_modified": str(m.get("lastModified") or ""),
            "downloads": int(m.get("downloads") or 0),
            "likes": int(m.get("likes") or 0),
            "trending_score": float(m.get("trendingScore") or 0.0),
            "params": params or 0,
            "params_label": format_params(params),
            "detected_architecture": arch,
            "quant_family": quant_family,
            "has_mtp": has_mtp,
            "estimated_size_gb": size_gb,
            "size_source": size_source,
            "target_fleet_tier": tier,
            "tags": cand_tags,
        })

    queue.sort(
        key=lambda x: (
            float(x.get("trending_score") or 0.0),
            int(x.get("likes") or 0),
            int(x.get("downloads") or 0),
        ),
        reverse=True,
    )
    if limit is not None and limit >= 0:
        queue = queue[:limit]
    stats["surviving"] = len(queue)
    return queue, stats


def fetch_github_engine_releases(
    repos: tuple[str, ...] = FLEET_ENGINE_REPOS,
    *,
    token: str | None = None,
    timeout: float = 8.0,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Poll GitHub Releases API (with tag fallback) for local inference engines."""
    releases: list[dict[str, Any]] = []
    warnings: list[str] = []
    hdrs = _github_headers(token)

    def _fetch_one(repo: str) -> dict[str, Any] | None:
        rel_url = f"{GITHUB_API_BASE}/repos/{repo}/releases?per_page=2"
        data = http_get_json(rel_url, headers=hdrs, timeout=timeout)
        if isinstance(data, list) and data:
            top = data[0]
            if isinstance(top, dict):
                return {
                    "repo": repo,
                    "kind": "release",
                    "tag_name": str(top.get("tag_name") or ""),
                    "name": str(top.get("name") or top.get("tag_name") or ""),
                    "published_at": str(top.get("published_at") or top.get("created_at") or ""),
                    "prerelease": bool(top.get("prerelease")),
                    "html_url": str(top.get("html_url") or f"https://github.com/{repo}/releases"),
                }
        # Fallback to latest git tag when repo has no formal GitHub Releases yet.
        tag_url = f"{GITHUB_API_BASE}/repos/{repo}/tags?per_page=2"
        tags_data = http_get_json(tag_url, headers=hdrs, timeout=timeout)
        if isinstance(tags_data, list) and tags_data:
            top_tag = tags_data[0]
            if isinstance(top_tag, dict):
                tname = str(top_tag.get("name") or "")
                return {
                    "repo": repo,
                    "kind": "tag",
                    "tag_name": tname,
                    "name": tname,
                    "published_at": "",
                    "prerelease": False,
                    "html_url": f"https://github.com/{repo}/releases/tag/{tname}" if tname else f"https://github.com/{repo}",
                }
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(repos))) as pool:
        futs = {pool.submit(_fetch_one, repo): repo for repo in repos}
        for fut in concurrent.futures.as_completed(futs):
            repo = futs[fut]
            try:
                res = fut.result()
                if res:
                    releases.append(res)
            except Exception as exc:
                warnings.append(f"engine_release:{repo}:{type(exc).__name__}")

    repo_order = {r: idx for idx, r in enumerate(repos)}
    releases.sort(key=lambda r: repo_order.get(r["repo"], 999))
    return releases, warnings


def collect_fleet_compact_signals(
    *,
    days: int,
    no_github: bool,
    include_engines: bool,
    limit: int | None,
    timeout: float,
) -> dict[str, Any]:
    """Collect compact/quantized local coding model candidates and optional engine releases."""
    t0 = time.monotonic()
    now = utc_now()
    gh_token = resolve_github_token(no_github=no_github)
    hf_token = resolve_hf_token()
    hf_headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None

    warnings: list[str] = []
    hf_by_id: dict[str, dict[str, Any]] = {}
    engine_releases: list[dict[str, Any]] = []

    def _hf_fleet_list(params: dict[str, str | int]) -> list[dict[str, Any]]:
        url = build_hf_models_url(params, expand_fields=HF_FLEET_EXPAND_FIELDS)
        data = http_get_json(url, headers=hf_headers, timeout=timeout)
        return data if isinstance(data, list) else []

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs: dict[concurrent.futures.Future[Any], str] = {}
        for org in FLEET_COMPACT_ORGS:
            futs[pool.submit(
                _hf_fleet_list,
                {"author": org, "sort": "lastModified", "limit": 20},
            )] = f"hf_fleet_mod:{org}"
            futs[pool.submit(
                _hf_fleet_list,
                {"author": org, "sort": "trendingScore", "limit": 10},
            )] = f"hf_fleet_trend:{org}"

        if include_engines and not no_github:
            futs[pool.submit(
                fetch_github_engine_releases,
                FLEET_ENGINE_REPOS,
                token=gh_token,
                timeout=timeout,
            )] = "engine_releases"
        elif include_engines and no_github:
            warnings.append("engine_releases_skipped:no_github")

        hf_queries_attempted = sum(1 for lbl in futs.values() if lbl.startswith("hf_fleet_"))
        hf_queries_succeeded = 0

        for fut in concurrent.futures.as_completed(futs):
            label = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                warnings.append(f"{label}:{type(exc).__name__}")
                continue
            if label == "engine_releases":
                rels, rel_warns = res
                engine_releases.extend(rels)
                warnings.extend(rel_warns)
            else:
                hf_queries_succeeded += 1
                for item in res or []:
                    if isinstance(item, dict) and item.get("id"):
                        rid = str(item["id"])
                        prev = hf_by_id.get(rid)
                        if prev is None or (item.get("siblings") and not prev.get("siblings")):
                            hf_by_id[rid] = item

    candidates, funnel_stats = filter_fleet_compact_candidates(
        list(hf_by_id.values()),
        now=now,
        days=days,
        limit=limit,
    )

    elapsed_s = round(time.monotonic() - t0, 2)
    hf_fetch_failed = hf_queries_attempted > 0 and hf_queries_succeeded == 0
    return {
        "generated_utc": iso_utc(now),
        "track": "fleet-compact",
        "elapsed_s": elapsed_s,
        "tier": 1 if gh_token else 0,
        "days": days,
        "hf_fetch_failed": hf_fetch_failed,
        "tier_ceilings_gb": dict(FLEET_TIER_CEILINGS_GB),
        "funnel": funnel_stats,
        "counts": {
            "hf_candidates": len(hf_by_id),
            "hf_queries_attempted": hf_queries_attempted,
            "hf_queries_succeeded": hf_queries_succeeded,
            "fleet_candidates": len(candidates),
            "engine_releases": len(engine_releases),
        },
        "warnings": warnings,
        "candidates": candidates,
        "engine_releases": engine_releases,
        "alerts": candidates,
    }


def format_action_tags(alert: dict[str, Any]) -> str:
    tags = alert.get("new_tags") or alert.get("tags") or []
    parts = [f"[{t}]" for t in tags]
    if "DRAFTER" in tags and alert.get("has_dspark"):
        parts.append("(has-dspark)")
    if "QUANTCLIFF" in tags and alert.get("quantcliff_priority") == "HIGH":
        parts.append("(QC:HIGH)")
    return " ".join(parts)


def render_markdown(report: dict[str, Any], alerts: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    if report.get("track") == "fleet-compact":
        lines.append(
            f"# Anumana Fleet-Compact ModelScout ({report['generated_utc']}, "
            f"{report['elapsed_s']:.2f}s, lookback={report['days']}d)"
        )
        lines.append("")
        if alerts:
            lines.append("## Compact Fleet Candidate Queue")
            lines.append("")
            lines.append("| Model | Tier | Size (GB) | Quant | Arch | MTP | Trend | Likes |")
            lines.append("|---|---|---:|---|---|---|---:|---:|")
            for a in alerts:
                lines.append(
                    f"| `{a['item_id']}` | `{a.get('target_fleet_tier', '?')}` | "
                    f"{a.get('estimated_size_gb', '?')} | `{a.get('quant_family', '?')}` | "
                    f"`{a.get('detected_architecture', '?')}` | {'yes' if a.get('has_mtp') else 'no'} | "
                    f"{int(round(a.get('trending_score') or 0))} | {int(a.get('likes') or 0)} |"
                )
            lines.append("")
        else:
            lines.append("No matching fleet-compact candidates.")
            lines.append("")

        eng_rels = report.get("engine_releases") or []
        if eng_rels:
            lines.append("## Local Engine Releases")
            lines.append("")
            for rel in eng_rels:
                lines.append(
                    f"- `{rel['repo']}`: `{rel['tag_name']}` ({rel.get('published_at') or rel.get('kind', '')}) "
                    f"({rel.get('html_url', '')})"
                )
            lines.append("")
        if report.get("warnings"):
            lines.append(f"Warnings: {', '.join(report['warnings'])}")
        return "\n".join(lines).rstrip()

    lines.append(
        f"# Benchnode Drop Radar ({report['generated_utc']}, Tier {report['tier']}, "
        f"{report['elapsed_s']:.2f}s, lookback={report['days']}d)"
    )
    lines.append("")
    if not alerts:
        lines.append("No matching alerts.")
        return "\n".join(lines)

    hf_alerts = [a for a in alerts if a.get("kind") == "hf_model"]
    pr_alerts = [a for a in alerts if a.get("kind") == "upstream_pr"]

    if hf_alerts:
        lines.append("## Hugging Face Breakout Drops")
        lines.append("")
        lines.append("| Model | Pipeline | Params | Trend | Likes | `model_type` | Action Tags |")
        lines.append("|---|---|---:|---:|---:|---|---|")
        for a in hf_alerts:
            mtype = a.get("model_type") or "?"
            extras: list[str] = []
            if a.get("custom_code"):
                extras.append("cc")
            for k, v in (a.get("special_flags") or {}).items():
                extras.append(f"{k}={v}")
            if extras:
                mtype = f"{mtype} ({', '.join(extras)})"
            or_note = " +OR" if a.get("openrouter_id") else ""
            lines.append(
                f"| `{a['item_id']}`{or_note} | `{a.get('pipeline_tag') or '?'}` | "
                f"{a.get('params_label', '?')} | {int(round(a.get('trending_score') or 0))} | "
                f"{int(a.get('likes') or 0)} | `{mtype}` | {format_action_tags(a)} |"
            )
        lines.append("")

    if pr_alerts:
        lines.append("## Pre-Release Upstream Engine PR Leaks")
        lines.append("")
        for a in pr_alerts:
            lines.append(
                f"- `{a['item_id']}` ({a.get('inferred_model', '?')}): {a.get('title', '')} "
                f"{format_action_tags(a)} ({a.get('url', '')})"
            )
        lines.append("")

    if report.get("warnings"):
        lines.append(f"Warnings: {', '.join(report['warnings'])}")
    return "\n".join(lines).rstrip()


def render_plain(report: dict[str, Any], alerts: list[dict[str, Any]]) -> str:
    if report.get("track") == "fleet-compact":
        lines = [
            f"anumana fleet-compact radar | elapsed={report['elapsed_s']:.2f}s | "
            f"days={report['days']} | raw={report['counts']['hf_candidates']} | candidates={len(alerts)}"
        ]
        for a in alerts:
            mtp_str = " mtp=yes" if a.get("has_mtp") else ""
            lines.append(
                f"  - {a['item_id']} [{a.get('target_fleet_tier', '?')}] "
                f"({a.get('estimated_size_gb', '?')}GB, quant={a.get('quant_family', '?')}, "
                f"arch={a.get('detected_architecture', '?')}{mtp_str}, "
                f"trend={int(round(a.get('trending_score') or 0))}, likes={int(a.get('likes') or 0)})"
            )
        for rel in report.get("engine_releases") or []:
            lines.append(
                f"  * engine {rel['repo']}: {rel['tag_name']} ({rel.get('published_at') or rel.get('kind', '')})"
            )
        if report.get("warnings"):
            lines.append(f"warnings: {', '.join(report['warnings'])}")
        return "\n".join(lines)

    lines = [
        f"benchnode radar | tier={report['tier']} | elapsed={report['elapsed_s']:.2f}s | "
        f"days={report['days']} | candidates={report['counts']['hf_candidates']} | alerts={len(alerts)}"
    ]
    for a in alerts:
        if a.get("kind") == "hf_model":
            or_tag = f" OR={a['openrouter_id']}" if a.get("openrouter_id") else ""
            aa_tag = f" AA={a['aa_intelligence_index']}" if a.get("aa_intelligence_index") is not None else ""
            lines.append(
                f"  - {a['item_id']} ({a.get('params_label', '?')}, {a.get('pipeline_tag') or '?'}, "
                f"type={a.get('model_type') or '?'}, trend={int(round(a.get('trending_score') or 0))}, "
                f"likes={int(a.get('likes') or 0)}{or_tag}{aa_tag}) -> {format_action_tags(a)}"
            )
        else:
            lines.append(
                f"  - {a['item_id']} ({a.get('inferred_model', '?')}) {a.get('title', '')} -> {format_action_tags(a)}"
            )
    if report.get("warnings"):
        lines.append(f"warnings: {', '.join(report['warnings'])}")
    return "\n".join(lines)


def is_hf_total_failure(report: dict[str, Any]) -> bool:
    """Return True when all Hugging Face fetch queries failed (e.g. offline/DNS outage)."""
    if report.get("hf_fetch_failed") is True:
        return True
    counts = report.get("counts") if isinstance(report.get("counts"), dict) else {}
    warnings = report.get("warnings") if isinstance(report.get("warnings"), list) else []
    if counts.get("hf_candidates") == 0 and any(
        isinstance(w, str) and w.startswith(("hf_trend_", "hf_org:", "hf_fleet_"))
        for w in warnings
    ):
        return True
    return False


def render_trigger_check(state: dict[str, Any]) -> str:
    """Render deterministic, timestamp-free tail for Sikemux `trigger` `check` command.

    Sikemux triggers fire when the end of `check` output changes. Printing the last 10
    entries of `state['alert_log']` (append-only, no timestamps or counters) guarantees:
    - Zero output change when 0 new alerts arrive (100% silent, zero false wakes).
    - Immediate tail change when 1+ new alerts arrive (wakes chat with the new items).
    """
    log = state.get("alert_log") or []
    if not log:
        return "RADAR_IDLE"
    return "\n".join(log[-10:])


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Frontier local-AI model drop radar for benchnode (stdlib only)"
    )
    ap.add_argument(
        "--track",
        choices=TRACK_CHOICES,
        default="frontier",
        help="Discovery track: 'frontier' (default upstream base models) or 'fleet-compact' (local quantized fleet queue)",
    )
    ap.add_argument(
        "--include-engines",
        action="store_true",
        help="Poll GitHub Releases API for local inference engines (fleet-compact track)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of candidates or alerts to emit",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write state file; show all current matching hits (default lookback 30d)",
    )
    ap.add_argument(
        "--only-new",
        action="store_true",
        help="Emit only alerts with unseen (item_id, action_tag) entries and update state",
    )
    ap.add_argument(
        "--trigger-check",
        action="store_true",
        help="Sikemux trigger check mode: update state with unseen alerts and print stable timestamp-free tail",
    )
    ap.add_argument(
        "--check-exit",
        action="store_true",
        help="Exit 0 with empty stdout when 0 emitted alerts; exit 1 when 1+ alerts are emitted",
    )
    ap.add_argument("--json", action="store_true", help="Output structured JSON")
    ap.add_argument("--markdown", action="store_true", help="Output Markdown digest")
    ap.add_argument("--no-github", action="store_true", help="Skip GitHub API calls (Tier 0 zero-key mode)")
    ap.add_argument("--no-modelscope", action="store_true", help="Skip optional ModelScope Chinese org check")
    ap.add_argument(
        "--days",
        type=int,
        default=None,
        help="Lookback window in days (default: 30 with --dry-run, 14 otherwise)",
    )
    ap.add_argument(
        "--state-file",
        "--state",
        dest="state_file",
        default=str(DEFAULT_STATE_PATH),
        help=f"Path to atomic dedup state JSON (default: {DEFAULT_STATE_PATH})",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=8.0,
        help="Per-request HTTP timeout in seconds (default: 8.0)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    days = args.days if args.days is not None else (30 if (args.dry_run or args.track == "fleet-compact") else 14)
    state_path = Path(args.state_file).expanduser()
    now = utc_now()

    if args.track == "fleet-compact":
        report = collect_fleet_compact_signals(
            days=days,
            no_github=args.no_github,
            include_engines=args.include_engines,
            limit=args.limit,
            timeout=args.timeout,
        )
    else:
        report = collect_live_signals(
            days=days,
            no_github=args.no_github,
            no_modelscope=args.no_modelscope,
            timeout=args.timeout,
        )

    state = load_state(state_path)

    if args.trigger_check and is_hf_total_failure(report):
        # Offline / HF outage safety: do not mutate state or emit bogus diff noise.
        print(render_trigger_check(state))
        return 0

    all_alerts = report["alerts"]
    if args.limit is not None and args.limit >= 0 and args.track != "fleet-compact":
        all_alerts = all_alerts[: args.limit]

    use_dedup = args.only_new or args.trigger_check
    if use_dedup:
        emitted_alerts, updated_state = apply_state_dedup(
            all_alerts,
            state,
            now=now,
            openrouter_ids=report.get("openrouter_ids"),
        )
        if not args.dry_run:
            save_state_atomic(state_path, updated_state)
    else:
        emitted_alerts = all_alerts
        updated_state = state

    if args.trigger_check:
        print(render_trigger_check(updated_state))
        if args.check_exit:
            return 1 if emitted_alerts else 0
        return 0

    if args.check_exit and not emitted_alerts:
        return 0

    if args.json:
        out_payload = {k: v for k, v in report.items() if k != "openrouter_ids"}
        out_payload["alerts"] = emitted_alerts
        out_payload["alert_count"] = len(emitted_alerts)
        if report.get("track") == "fleet-compact":
            out_payload["candidates"] = emitted_alerts
        print(json.dumps(out_payload, indent=2))
    elif args.markdown:
        print(render_markdown(report, emitted_alerts))
    else:
        print(render_plain(report, emitted_alerts))

    if args.check_exit:
        return 1 if emitted_alerts else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
