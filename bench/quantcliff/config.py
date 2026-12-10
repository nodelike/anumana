"""Pinned configuration, pricing, budget guards, and API key loading for QuantCliff-128K."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Pinned Anthropic Claude 5.5 API model IDs and request headers
OPUS_MODEL = "claude-opus-5-5"
SONNET_MODEL = "claude-sonnet-5-5"
HAIKU_MODEL = "claude-haiku-5-5"

PINNED_MODELS = (OPUS_MODEL, SONNET_MODEL, HAIKU_MODEL)

ANTHROPIC_API_BASE = "https://api.anthropic.com/v1"
ANTHROPIC_API_VERSION = "2026-10-21"
INFERENCE_GEO = "global"
USER_AGENT = "benchnode-quantcliff/1"

# 1-hour prompt caching (512-token minimum on Claude 5.5 models)
PROMPT_CACHE_TTL = "1h"
PROMPT_CACHE_CONTROL = {"type": "ephemeral", "ttl": PROMPT_CACHE_TTL}
MIN_CACHEABLE_TOKENS = 512
MIN_SHARED_SYSTEM_TOKENS = 600

# Strict evaluation-only compliance markers (Anthropic Dec 8, 2026 AUP)
EVAL_ONLY_FLAG = True
EVAL_ONLY_CANARY = "QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612"
EVAL_ONLY_LICENSE_NOTICE = (
    "Evaluation and diagnostic benchmark only (eval_only: true). "
    "Canary: QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612. "
    "Prohibited for AI model training, fine-tuning, or distillation."
)

# Tokenizer and caching cost adjustments
TOKENIZER_INFLATION_FACTOR = 1.3
CACHE_READ_DISCOUNT = 0.05
HAIKU_CACHE_READ_DISCOUNT = 0.10
CACHE_WRITE_5M_MULTIPLIER = 1.25
CACHE_WRITE_1H_MULTIPLIER = 2.0

# Haiku 5.5 long-context pricing tier threshold (> 100K prompt tokens costs 5x)
HAIKU_LONG_CONTEXT_THRESHOLD = 100_000
HAIKU_MAX_QA_PROMPT_TOKENS = 100_000

# Hard budget guards (USD)
CREDIT_TOTAL_USD = 200.00
BUDGET_BUFFER_USD = 8.00
DEFAULT_FULL_BUDGET_USD = 192.00
DEFAULT_SMOKE_BUDGET_USD = 3.50
DEFAULT_RECHECK_BUDGET_USD = 2.00
DEFAULT_V11_QA_SWEEP_BUDGET_USD = 2.10
DEFAULT_V11_SURGICAL_REPAIR_BUDGET_USD = 1.25
V11_SURGICAL_REPAIR_MAX_TOKENS = 12288

# Context buckets and needle depths for Pillar 2 (kv128k_repo)
KV128K_BUCKETS = (16384, 32768, 65536, 131072)
KV128K_NEEDLE_DEPTHS = (0.10, 0.35, 0.65, 0.90)
KV128K_TOLERANCE_RATIO = 0.03

# Default paths
DEFAULT_KEY_FILE = Path.home() / ".config" / "benchnode" / "anthropic.key"
DEFAULT_STATE_DIR = Path("results") / "quantcliff"


@dataclass(frozen=True)
class ModelBatchPricing:
    """Batch API pricing (already 50% off standard rates) in USD per 1M tokens."""

    model_id: str
    input_per_mtok_usd: float
    output_per_mtok_usd: float
    cache_read_multiplier: float = CACHE_READ_DISCOUNT
    cache_write_5m_multiplier: float = CACHE_WRITE_5M_MULTIPLIER
    cache_write_1h_multiplier: float = CACHE_WRITE_1H_MULTIPLIER
    long_context_threshold: int | None = None
    long_input_per_mtok_usd: float | None = None
    long_output_per_mtok_usd: float | None = None

    @property
    def cache_read_per_mtok_usd(self) -> float:
        return self.input_per_mtok_usd * self.cache_read_multiplier

    @property
    def cache_write_5m_per_mtok_usd(self) -> float:
        return self.input_per_mtok_usd * self.cache_write_5m_multiplier

    @property
    def cache_write_1h_per_mtok_usd(self) -> float:
        return self.input_per_mtok_usd * self.cache_write_1h_multiplier


# Exact 50%-off Batch pricing table matching Anthropic Claude 5.5 rates
BATCH_PRICING: dict[str, ModelBatchPricing] = {
    OPUS_MODEL: ModelBatchPricing(
        model_id=OPUS_MODEL,
        input_per_mtok_usd=2.00,
        output_per_mtok_usd=10.00,
        cache_read_multiplier=CACHE_READ_DISCOUNT,
    ),
    SONNET_MODEL: ModelBatchPricing(
        model_id=SONNET_MODEL,
        input_per_mtok_usd=1.00,
        output_per_mtok_usd=5.00,
        cache_read_multiplier=CACHE_READ_DISCOUNT,
    ),
    HAIKU_MODEL: ModelBatchPricing(
        model_id=HAIKU_MODEL,
        input_per_mtok_usd=0.05,
        output_per_mtok_usd=0.25,
        cache_read_multiplier=HAIKU_CACHE_READ_DISCOUNT,
        long_context_threshold=HAIKU_LONG_CONTEXT_THRESHOLD,
        long_input_per_mtok_usd=0.25,
        long_output_per_mtok_usd=1.25,
    ),
}


def normalize_model_id(model: str) -> str:
    """Normalize dated Anthropic snapshot IDs (e.g. claude-opus-5-5-20261021) to pinned base IDs."""
    cleaned = (model or "").strip()
    if cleaned in BATCH_PRICING:
        return cleaned
    for pinned in PINNED_MODELS:
        if cleaned.startswith(pinned + "-") or cleaned.startswith(pinned + "@"):
            return pinned
    raise ValueError(f"Unsupported or unpinned model ID: {model!r}")


def resolve_model_pricing(model: str) -> ModelBatchPricing:
    """Resolve Batch pricing for a pinned model ID or dated snapshot variant."""
    return BATCH_PRICING[normalize_model_id(model)]


@dataclass(frozen=True)
class WorkloadTier:
    """Pinned model, effort, call volume, and token budgets per QuantCliff workload."""

    workload_id: str
    pillar: str
    subtier: str
    model: str
    effort: str
    planned_calls: int
    target_gold: int
    est_base_output_tokens: int
    max_tokens: int
    description: str
    thinking_type: str = "adaptive"

    @property
    def est_inflated_output_tokens(self) -> int:
        return int(round(self.est_base_output_tokens * TOKENIZER_INFLATION_FACTOR))


# Explicit effort, generous max_tokens ceiling (adaptive thinking + JSON), and empirically calibrated token budgets (from live Wave 0 + Wave 0 Recheck)
WORKLOAD_TIERS: dict[str, WorkloadTier] = {
    "precision_code": WorkloadTier(
        workload_id="precision_code",
        pillar="precision_code",
        subtier="core",
        model=OPUS_MODEL,
        effort="low",
        planned_calls=950,
        target_gold=850,
        est_base_output_tokens=3850,
        max_tokens=24576,
        description="Python, Rust, SQLite SQL, C bit-level precision, boundary, and concurrency traps with 2 mutants",
    ),
    "kv128k_skeleton": WorkloadTier(
        workload_id="kv128k_skeleton",
        pillar="kv128k_repo",
        subtier="skeleton",
        model=OPUS_MODEL,
        effort="low",
        planned_calls=600,
        target_gold=550,
        est_base_output_tokens=5000,
        max_tokens=24576,
        description="Multi-file cross-file needle invariant bug skeletons with tests and 2 mutants",
    ),
    "kv128k_distractor": WorkloadTier(
        workload_id="kv128k_distractor",
        pillar="kv128k_repo",
        subtier="distractor",
        model=SONNET_MODEL,
        effort="low",
        planned_calls=750,
        target_gold=0,
        est_base_output_tokens=5400,
        max_tokens=10240,
        description="Domain-matched realistic synthetic codebase distractor modules",
    ),
    "kv128k_decoy": WorkloadTier(
        workload_id="kv128k_decoy",
        pillar="kv128k_repo",
        subtier="decoy",
        model=SONNET_MODEL,
        effort="low",
        planned_calls=320,
        target_gold=0,
        est_base_output_tokens=5400,
        max_tokens=10240,
        description="Adversarial near-miss decoy modules sharing vocabulary without matching target invariants",
    ),
    "tool_recovery_hard": WorkloadTier(
        workload_id="tool_recovery_hard",
        pillar="tool_recovery",
        subtier="stateful_trap",
        model=OPUS_MODEL,
        effort="low",
        planned_calls=380,
        target_gold=350,
        est_base_output_tokens=4600,
        max_tokens=24576,
        description="Multi-turn stateful tool-calling failure recovery traps (429/500, partial pagination, stale ETag)",
    ),
    "tool_recovery_schema": WorkloadTier(
        workload_id="tool_recovery_schema",
        pillar="tool_recovery",
        subtier="strict_schema",
        model=SONNET_MODEL,
        effort="low",
        planned_calls=450,
        target_gold=400,
        est_base_output_tokens=3850,
        max_tokens=12288,
        description="Strict JSON/XML schema, sibling-tool disambiguation, and quoted <function= traps",
    ),
    "spec_decode_suite": WorkloadTier(
        workload_id="spec_decode_suite",
        pillar="spec_decode_suite",
        subtier="long_output",
        model=SONNET_MODEL,
        effort="low",
        planned_calls=260,
        target_gold=245,
        est_base_output_tokens=8850,
        max_tokens=24576,
        description="Long-output (1.5K-3.5K token) deterministic refactors, migrations, and protocol implementations",
    ),
    "qa_critic": WorkloadTier(
        workload_id="qa_critic",
        pillar="qa_critic",
        subtier="audit",
        model=HAIKU_MODEL,
        effort="low",
        planned_calls=2632,
        target_gold=0,
        est_base_output_tokens=1060,
        max_tokens=1536,
        description="Pillar-aware spec ambiguity, leakage, edge-case depth, and eval-only compliance critic",
        thinking_type="disabled",
    ),
    "repair_opus": WorkloadTier(
        workload_id="repair_opus",
        pillar="repair",
        subtier="opus_repair",
        model=OPUS_MODEL,
        effort="low",
        planned_calls=110,
        target_gold=0,
        est_base_output_tokens=4200,
        max_tokens=24576,
        description="Targeted Opus repair pass for Gate 1/2/QA near-misses",
    ),
    "repair_sonnet": WorkloadTier(
        workload_id="repair_sonnet",
        pillar="repair",
        subtier="sonnet_repair",
        model=SONNET_MODEL,
        effort="low",
        planned_calls=70,
        target_gold=0,
        est_base_output_tokens=4200,
        max_tokens=24576,
        description="Targeted Sonnet repair pass for Gate 1/2/QA near-misses",
    ),
}


# Named wave schedules mapping wave name -> dict[workload_id, call_count]
WAVE_PROFILES: dict[str, dict[str, int]] = {
    # Wave 0 Smoke: 30 Opus + 30 Sonnet + 30 Haiku = 90 calls (<= $3.50)
    "wave0-smoke": {
        "precision_code": 10,
        "kv128k_skeleton": 10,
        "tool_recovery_hard": 10,
        "kv128k_distractor": 10,
        "tool_recovery_schema": 10,
        "spec_decode_suite": 10,
        "qa_critic": 30,
    },
    # Wave 0 Recheck: 9 Opus low + 3 Sonnet low = 12 micro-calibration calls (<= $2.00)
    "wave0-recheck": {
        "precision_code": 3,
        "kv128k_skeleton": 3,
        "tool_recovery_hard": 3,
        "spec_decode_suite": 3,
    },
    # Wave 1 All: empirically calibrated to fit inside remaining ~$193 credit with ~$10-12 Wave 2 reserve
    "wave1-all": {
        "precision_code": 950,
        "kv128k_skeleton": 600,
        "kv128k_distractor": 750,
        "kv128k_decoy": 320,
        "tool_recovery_hard": 380,
        "tool_recovery_schema": 450,
        "spec_decode_suite": 260,
    },
    # Granular Wave 1 sub-waves
    "wave1-p1": {"precision_code": 950},
    "wave1-p2-distractors": {"kv128k_distractor": 750, "kv128k_decoy": 320},
    "wave1-p2-skeletons": {"kv128k_skeleton": 600},
    "wave1-p3": {"tool_recovery_hard": 380, "tool_recovery_schema": 450},
    "wave1-p4": {"spec_decode_suite": 260},
    # Wave 2: QA Critic + targeted repair reserve
    "wave2-qa-repair": {
        "qa_critic": 2500,
        "repair_opus": 110,
        "repair_sonnet": 70,
    },
    # Wave 2 v1.1: Final kishore.sensei pillar-aware Haiku QA hygiene sweep (all 2,632 rows, <= $2.10 hard cap)
    "wave2-v11-qa-sweep": {
        "qa_critic": 2632,
    },
    # Wave 2 v1.1: Final kishore.sensei surgical non-Lite repair pass (8 Opus + 10 Sonnet, <= $1.25 hard cap)
    "wave2-v11-surgical-repair": {
        "repair_opus": 8,
        "repair_sonnet": 10,
    },
    # Full planned budget projection across all waves
    "full-plan": {
        "precision_code": 950,
        "kv128k_skeleton": 600,
        "kv128k_distractor": 750,
        "kv128k_decoy": 320,
        "tool_recovery_hard": 380,
        "tool_recovery_schema": 450,
        "spec_decode_suite": 260,
        "qa_critic": 2500,
        "repair_opus": 110,
        "repair_sonnet": 70,
    },
}


def default_budget_for_wave(wave: str) -> float:
    """Return the default hard USD budget guard for a named wave."""
    if wave == "wave0-smoke":
        return DEFAULT_SMOKE_BUDGET_USD
    if wave == "wave0-recheck":
        return DEFAULT_RECHECK_BUDGET_USD
    if wave == "wave2-v11-qa-sweep":
        return DEFAULT_V11_QA_SWEEP_BUDGET_USD
    if wave == "wave2-v11-surgical-repair":
        return DEFAULT_V11_SURGICAL_REPAIR_BUDGET_USD
    return DEFAULT_FULL_BUDGET_USD


def estimate_text_tokens(text: str, *, apply_inflation: bool = True) -> int:
    """Deterministic Claude 5.5 token count estimate with optional 1.3x inflation."""
    if not text:
        return 0
    base = max(len(text) / 4.0, len(text.split()) * 1.25)
    if apply_inflation:
        base *= TOKENIZER_INFLATION_FACTOR
    return max(1, int(round(base)))


def load_anthropic_api_key(
    *,
    env: dict[str, str] | None = None,
    key_file: Path | None = None,
) -> str:
    """Load ANTHROPIC_API_KEY from env or ~/.config/benchnode/anthropic.key without logging it."""
    env_map = os.environ if env is None else env
    raw = (env_map.get("ANTHROPIC_API_KEY") or "").strip()
    if raw:
        return raw

    path = DEFAULT_KEY_FILE if key_file is None else Path(key_file)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            candidate = line.strip()
            if not candidate or candidate.startswith("#"):
                continue
            if candidate.startswith("ANTHROPIC_API_KEY="):
                candidate = candidate.split("=", 1)[1].strip().strip('"').strip("'")
            if candidate:
                return candidate

    raise RuntimeError(
        "ANTHROPIC_API_KEY is not set in environment and no key was found at "
        f"{path}. Export ANTHROPIC_API_KEY or write the key to {path} (chmod 600)."
    )


def redact_secret(text: str, secret: str | None) -> str:
    """Scrub any accidental occurrence of an API key from error or log strings."""
    if not secret:
        return text
    return text.replace(secret, "[REDACTED_API_KEY]")


def compute_usage_cost_usd(
    model: str,
    *,
    uncached_input_tokens: int,
    cache_write_5m_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    cache_read_tokens: int = 0,
    output_tokens: int = 0,
    prompt_tokens_for_tier: int | None = None,
) -> float:
    """Compute exact Batch USD cost for a model (handling dated snapshots, 5m/1h cache, and >100K Haiku tier)."""
    pricing = resolve_model_pricing(model)

    total_prompt = (
        prompt_tokens_for_tier
        if prompt_tokens_for_tier is not None
        else (uncached_input_tokens + cache_write_5m_tokens + cache_write_1h_tokens + cache_read_tokens)
    )
    use_long = (
        pricing.long_context_threshold is not None
        and total_prompt > pricing.long_context_threshold
        and pricing.long_input_per_mtok_usd is not None
        and pricing.long_output_per_mtok_usd is not None
    )

    in_rate = pricing.long_input_per_mtok_usd if use_long else pricing.input_per_mtok_usd
    out_rate = pricing.long_output_per_mtok_usd if use_long else pricing.output_per_mtok_usd
    assert in_rate is not None and out_rate is not None

    cw5_rate = in_rate * pricing.cache_write_5m_multiplier
    cw1_rate = in_rate * pricing.cache_write_1h_multiplier
    cr_rate = in_rate * pricing.cache_read_multiplier

    cost = (
        (uncached_input_tokens / 1_000_000.0) * in_rate
        + (cache_write_5m_tokens / 1_000_000.0) * cw5_rate
        + (cache_write_1h_tokens / 1_000_000.0) * cw1_rate
        + (cache_read_tokens / 1_000_000.0) * cr_rate
        + (output_tokens / 1_000_000.0) * out_rate
    )
    return round(cost, 6)
