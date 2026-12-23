#!/usr/bin/env python3
"""Unit and integration tests for bench/radar.py (stdlib unittest only)."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import radar  # noqa: E402

EM_DASH = "\u2014"
FIXED_NOW = dt.datetime(2026, 12, 10, 0, 0, 0, tzinfo=dt.timezone.utc)

SAMPLE_EXL3_ARCH_PY = """
from .deepseek_v3 import DeepseekV3Model
from .inkling2_loop import Inkling2LoopModel
from .lfm3 import Lfm3Model
from .llama import LlamaModel
from .qwen4_exp import Qwen4ExpModel, Qwen4MoeVLModel, Qwen4MoeModel, Qwen4VLModel, Qwen4Model

ARCHITECTURES = {
    m.config_class.arch_string: {"model_class": m}
    for m in [
        DeepseekV3Model,
        Inkling2LoopModel,
        Lfm3Model,
        LlamaModel,
        Qwen4ExpModel,
        Qwen4Model,
        Qwen4MoeModel,
        Qwen4MoeVLModel,
        Qwen4VLModel,
    ]
}
"""


def make_hf_model(
    repo_id: str,
    *,
    pipeline_tag: str = "text-generation",
    created_days_ago: int = 2,
    modified_days_ago: int = 1,
    params_b: float = 15.0,
    model_type: str = "minicpm5_moe",
    architectures: list[str] | None = None,
    likes: int = 500,
    trending: float = 300.0,
    tags: list[str] | None = None,
    gated: object = False,
    private: bool = False,
) -> dict:
    created = FIXED_NOW - dt.timedelta(days=created_days_ago)
    modified = FIXED_NOW - dt.timedelta(days=modified_days_ago)
    return {
        "id": repo_id,
        "pipeline_tag": pipeline_tag,
        "createdAt": radar.iso_utc(created),
        "lastModified": radar.iso_utc(modified),
        "likes": likes,
        "trendingScore": trending,
        "gated": gated,
        "private": private,
        "tags": list(tags or []),
        "config": {
            "model_type": model_type,
            "architectures": list(architectures or []),
        },
        "safetensors": {"total": int(params_b * 1e9)},
    }


class TestHFQueryAndFiltering(unittest.TestCase):
    def test_hf_url_uses_explicit_expand_never_full_true(self) -> None:
        url = radar.build_hf_models_url(
            {"pipeline_tag": "image-text-to-text", "sort": "trendingScore", "limit": 100}
        )
        self.assertNotIn("full=true", url)
        self.assertIn("pipeline_tag=image-text-to-text", url)
        for field in ("config", "safetensors", "createdAt", "trendingScore", "likes", "tags", "pipeline_tag"):
            self.assertIn(f"expand%5B%5D={field}", url)

    def test_six_stage_funnel_accepts_text_gen_and_image_text_to_text_breakouts(self) -> None:
        candidates = [
            make_hf_model(
                "Qwen/Qwen4-35B-A3B",
                pipeline_tag="image-text-to-text",
                params_b=56.8,
                model_type="qwen4_moe",
                likes=7452,
                trending=6182,
            ),
            make_hf_model(
                "thinkingmachines/Inkling-2-Mini",
                pipeline_tag="image-text-to-text",
                params_b=26.4,
                model_type="inkling2_loop",
                likes=4157,
                trending=362,
            ),
            make_hf_model(
                "openbmb/MiniCPM5-15B-A2.5B",
                pipeline_tag="text-generation",
                params_b=15.0,
                model_type="minicpm5_moe",
                likes=1154,
                trending=562,
            ),
            make_hf_model(
                "Nanbeige/Nanbeige4.3-3B",
                pipeline_tag="text-generation",
                params_b=4.2,
                model_type="nanbeige",
                likes=391,
                trending=249,
                tags=["custom_code", "base_model:finetune:Nanbeige/Nanbeige4.2-3B"],
            ),
            make_hf_model(
                "black-forest-labs/flung-8b",
                pipeline_tag="text-generation",
                params_b=9.0,
                model_type="flung",
                likes=471,
                trending=279,
                tags=["custom_code"],
            ),
            make_hf_model(
                "RecursiveSI/flint-v1.1",
                pipeline_tag="text-generation",
                params_b=39.8,
                model_type="flint",
                likes=408,
                trending=120,
            ),
        ]
        survivors, stats = radar.filter_hf_candidates(candidates, now=FIXED_NOW, days=30)
        self.assertEqual(stats["surviving"], 6)
        self.assertEqual(
            [s["id"] for s in survivors],
            [
                "Qwen/Qwen4-35B-A3B",
                "openbmb/MiniCPM5-15B-A2.5B",
                "thinkingmachines/Inkling-2-Mini",
                "black-forest-labs/flung-8b",
                "Nanbeige/Nanbeige4.3-3B",
                "RecursiveSI/flint-v1.1",
            ],
        )

    def test_six_stage_funnel_rejects_slop_requants_merges_gated_and_oversized(self) -> None:
        slop = [
            # Stage 1: too old (>60d created, >14d modified)
            make_hf_model("Qwen/Qwen2-7B-Old", created_days_ago=90, modified_days_ago=40),
            # Stage 2: blocked repacker org
            make_hf_model("unsloth/Qwen4-35B-A3B-Instruct", params_b=56.8),
            make_hf_model("bartowski/MiniCPM5-15B", params_b=15.0),
            make_hf_model("mlx-community/flint-v1.1", params_b=39.8),
            # Stage 3: re-quants, merges, abliterated, drafters, non-LLM domains
            make_hf_model("Qwen/Qwen4-35B-A3B-GGUF", params_b=56.8),
            make_hf_model("Qwen/Qwen4-35B-A3B-FP8", params_b=56.8),
            make_hf_model("Qwen/Qwen4-35B-A3B-AWQ", params_b=56.8),
            make_hf_model("Qwen/Qwen4-35B-A3B-EXL3", params_b=56.8),
            make_hf_model("Qwen/Qwen4-35B-A3B-INT4", params_b=56.8),
            make_hf_model("Qwen/Qwen4-35B-A3B-GPTQ", params_b=56.8),
            make_hf_model("Qwen/Qwen4-35B-A3B-MLX-4bit", params_b=56.8),
            make_hf_model("indie-lab/SuperModel-Abliterated-14B", params_b=14.0),
            make_hf_model("indie-lab/SuperModel-Merge-14B", params_b=14.0),
            make_hf_model("indie-lab/SuperModel-DFlash2", params_b=2.0),
            make_hf_model("google/medgemma-27b", params_b=27.0),
            make_hf_model("Qwen/Qwen4-35B-A3B-Tagged", tags=["gguf"]),
            # Stage 4: cross-org base_model derivative or quantized/merge relation
            make_hf_model(
                "random-org/MyCool-35B",
                params_b=35.0,
                tags=["base_model:Qwen/Qwen4-35B-A3B"],
            ),
            make_hf_model(
                "Qwen/Qwen4-35B-Quantized",
                params_b=35.0,
                tags=["base_model:quantized:Qwen/Qwen4-35B-A3B"],
            ),
            # Stage 5: gated / private / too small (<1.5B) / too huge (>5T) / missing model_type
            make_hf_model("meta-llama/Llama-5-8B", params_b=8.0, gated="manual"),
            make_hf_model("google/Gemma-5-9B", params_b=9.0, gated=True),
            make_hf_model("google/Gemma-5-Auto", params_b=9.0, gated="auto"),
            make_hf_model("Qwen/Tiny-0.5B", params_b=0.5),
            make_hf_model("Amazon-FMR/Oversized-6T", params_b=6000.0, model_type="ergo", likes=2500, trending=9000),
            make_hf_model("Qwen/NoConfig-8B", params_b=8.0, model_type=""),
            # Stage 6: insufficient traction (watched org vs unknown org)
            make_hf_model("Qwen/LowTraction-8B", params_b=8.0, likes=12, trending=5),
            make_hf_model("unknown-stealth/Model-8B", params_b=8.0, likes=150, trending=80),
        ]
        survivors, stats = radar.filter_hf_candidates(slop, now=FIXED_NOW, days=30)
        self.assertEqual(survivors, [])
        self.assertEqual(stats["surviving"], 0)
        self.assertGreater(stats["stage1_age"], 0)
        self.assertGreater(stats["stage2_blocked_org"], 0)
        self.assertGreater(stats["stage3_derivative_regex"], 0)
        self.assertGreater(stats["stage4_lineage"], 0)
        self.assertGreater(stats["stage5_checkpoint_bounds"], 0)
        self.assertGreater(stats["stage6_traction"], 0)

    def test_stealth_unknown_org_passes_high_traction_gate(self) -> None:
        stealth = make_hf_model(
            "brand-new-lab/Breakout-7B",
            params_b=7.2,
            model_type="breakout",
            likes=310,
            trending=145,
        )
        survivors, _ = radar.filter_hf_candidates([stealth], now=FIXED_NOW, days=30)
        self.assertEqual([s["id"] for s in survivors], ["brand-new-lab/Breakout-7B"])


class TestEngineParsersAndActionTags(unittest.TestCase):
    def test_parse_exllamav3_architectures(self) -> None:
        tokens = radar.parse_exllamav3_architectures(SAMPLE_EXL3_ARCH_PY)
        self.assertTrue(radar.exllamav3_supports_model("qwen4_moe", ["Qwen4MoeForConditionalGeneration"], tokens))
        self.assertTrue(
            radar.exllamav3_supports_model("inkling2_loop", ["Inkling2LoopForConditionalGeneration"], tokens, has_loop=True)
        )
        self.assertTrue(radar.exllamav3_supports_model("lfm3", ["Lfm3ForCausalLM"], tokens))
        self.assertFalse(radar.exllamav3_supports_model("minicpm5_moe", ["MiniCPM5MoeForCausalLM"], tokens))
        self.assertFalse(radar.exllamav3_supports_model("flung", ["FlungForCausalLM"], tokens))
        self.assertFalse(radar.exllamav3_supports_model("flint", ["FlintForCausalLM"], tokens))
        # Looped variant on a non-looped architecture must NOT falsely match.
        self.assertFalse(radar.exllamav3_supports_model("llama", ["LlamaForCausalLM"], tokens, has_loop=True))

    def test_omlx_exact_support_check_no_loose_prefix_masking(self) -> None:
        mlx_models = {"flint", "minicpm", "minicpm3", "nanbeige", "qwen4_exp"}
        omlx_patches = {"flint_decode", "inkling2", "mlx_vlm_qwen4_exp_compat"}

        # minicpm in mlx_lm must NOT mask minicpm5_moe
        self.assertFalse(radar.omlx_supports_model("minicpm5_moe", mlx_models, omlx_patches))
        # legacy nanbeige in mlx_lm must NOT mask looped Nanbeige4.3 (num_loops=2)
        self.assertFalse(
            radar.omlx_supports_model("nanbeige", mlx_models, omlx_patches, has_loop=True, custom_code=True)
        )
        # inkling2 patch covers inkling2_loop
        self.assertTrue(
            radar.omlx_supports_model("inkling2_loop", mlx_models, omlx_patches, has_loop=True)
        )
        # flint exact match + flint_decode patch
        self.assertTrue(radar.omlx_supports_model("flint", mlx_models, omlx_patches))
        # flung absent everywhere
        self.assertFalse(radar.omlx_supports_model("flung", mlx_models, omlx_patches, custom_code=True))

    def test_action_tags_assignment_matrix(self) -> None:
        exl3_tokens = radar.parse_exllamav3_architectures(SAMPLE_EXL3_ARCH_PY)
        mlx_models = {"flint", "minicpm", "nanbeige"}
        omlx_patches = {"flint_decode", "inkling2"}
        dflash_repos = [
            {"id": "RadixArk/Qwen4-35B-A3B-DFlash2", "tags": ["base_model:Qwen/Qwen4-35B-A3B"]},
            {"id": "Nanbeige/Nanbeige4.3-3B-DFlash", "tags": []},
        ]
        dspark_repos = [
            {"id": "openbmb/MiniCPM5-15B-A2.5B-DSpark", "tags": []},
        ]
        openrouter_models = [
            {"id": "qwen/qwen4-35b-a3b", "hugging_face_id": "Qwen/Qwen4-35B-A3B", "created": int(FIXED_NOW.timestamp())},
        ]

        # 1. Qwen4-35B-A3B: supported in exl3 + merged omlx PR (#5921 -> count=1), has DFlash -> [QUANTCLIFF] only
        qwen = make_hf_model(
            "Qwen/Qwen4-35B-A3B",
            pipeline_tag="image-text-to-text",
            params_b=56.8,
            model_type="qwen4_moe",
            likes=7452,
            trending=6182,
        )
        a_qwen = radar.evaluate_hf_action_tags(
            qwen,
            full_config={"model_type": "qwen4_moe", "mtp_num_hidden_layers": 1, "max_position_embeddings": 1048576},
            exl3_tokens=exl3_tokens,
            mlx_models=mlx_models,
            omlx_patches=omlx_patches,
            exl3_pr_count=0,
            omlx_pr_count=1,
            dflash_repos=dflash_repos,
            dspark_repos=dspark_repos,
            openrouter_models=openrouter_models,
            aa_models=[],
        )
        self.assertEqual(a_qwen["tags"], ["QUANTCLIFF"])
        self.assertEqual(a_qwen["quantcliff_priority"], "HIGH")
        self.assertEqual(a_qwen["openrouter_id"], "qwen/qwen4-35b-a3b")

        # 2. MiniCPM5-15B-A2.5B: missing exl3 + omlx (0 PRs), no DFlash, has DSpark -> all 4 tags + has_dspark
        minicpm = make_hf_model(
            "openbmb/MiniCPM5-15B-A2.5B",
            params_b=15.0,
            model_type="minicpm5_moe",
            likes=1154,
            trending=562,
        )
        a_minicpm = radar.evaluate_hf_action_tags(
            minicpm,
            full_config={"model_type": "minicpm5_moe", "max_position_embeddings": 524288},
            exl3_tokens=exl3_tokens,
            mlx_models=mlx_models,
            omlx_patches=omlx_patches,
            exl3_pr_count=0,
            omlx_pr_count=0,
            dflash_repos=dflash_repos,
            dspark_repos=dspark_repos,
            openrouter_models=openrouter_models,
            aa_models=[],
        )
        self.assertEqual(a_minicpm["tags"], ["ENGINE-PR:exllamav3", "ENGINE-PR:omlx", "QUANTCLIFF", "DRAFTER"])
        self.assertTrue(a_minicpm["has_dspark"])
        self.assertIn("(has-dspark)", radar.format_action_tags(a_minicpm))

        # 3. Nanbeige4.3-3B: custom_code + num_loops=2 -> missing exl3 + omlx, has DFlash -> no DRAFTER
        nanbeige = make_hf_model(
            "Nanbeige/Nanbeige4.3-3B",
            params_b=4.2,
            model_type="nanbeige",
            likes=391,
            trending=249,
            tags=["custom_code"],
        )
        a_nan = radar.evaluate_hf_action_tags(
            nanbeige,
            full_config={"model_type": "nanbeige", "num_loops": 2, "max_position_embeddings": 524288},
            exl3_tokens=exl3_tokens,
            mlx_models=mlx_models,
            omlx_patches=omlx_patches,
            exl3_pr_count=0,
            omlx_pr_count=0,
            dflash_repos=dflash_repos,
            dspark_repos=dspark_repos,
            openrouter_models=openrouter_models,
            aa_models=[],
        )
        self.assertEqual(a_nan["tags"], ["ENGINE-PR:exllamav3", "ENGINE-PR:omlx", "QUANTCLIFF"])

        # 4. 120B model (>70B <=200B): eligible for ENGINE-PR, NOT QUANTCLIFF or DRAFTER
        big_moe = make_hf_model(
            "stepfun-ai/Step-120B-MoE",
            params_b=120.0,
            model_type="step4_moe",
            likes=800,
            trending=400,
        )
        a_big = radar.evaluate_hf_action_tags(
            big_moe,
            full_config={"model_type": "step4_moe"},
            exl3_tokens=exl3_tokens,
            mlx_models=mlx_models,
            omlx_patches=omlx_patches,
            exl3_pr_count=0,
            omlx_pr_count=0,
            dflash_repos=[],
            dspark_repos=[],
            openrouter_models=[],
            aa_models=[],
        )
        self.assertEqual(a_big["tags"], ["ENGINE-PR:exllamav3", "ENGINE-PR:omlx"])

        # 5. Tier 0 --no-github mode: omlx unchecked -> no false [ENGINE-PR:omlx], exl3 still checked via CDN
        a_tier0 = radar.evaluate_hf_action_tags(
            minicpm,
            full_config={"model_type": "minicpm5_moe"},
            exl3_tokens=exl3_tokens,
            mlx_models=set(),
            omlx_patches=set(),
            exl3_pr_count=None,
            omlx_pr_count=None,
            dflash_repos=[],
            dspark_repos=[],
            openrouter_models=[],
            aa_models=[],
        )
        self.assertIn("ENGINE-PR:exllamav3", a_tier0["tags"])
        self.assertNotIn("ENGINE-PR:omlx", a_tier0["tags"])

        # 6. Rate-limited GitHub PR check (require_verified_pr_count=True with None) must fail closed
        a_rate_limited = radar.evaluate_hf_action_tags(
            qwen,
            full_config={"model_type": "qwen4_moe", "mtp_num_hidden_layers": 1, "max_position_embeddings": 1048576},
            exl3_tokens=exl3_tokens,
            mlx_models=mlx_models,
            omlx_patches=omlx_patches,
            exl3_pr_count=None,
            omlx_pr_count=None,
            dflash_repos=dflash_repos,
            dspark_repos=dspark_repos,
            openrouter_models=openrouter_models,
            aa_models=[],
            require_verified_pr_count=True,
        )
        self.assertEqual(a_rate_limited["tags"], ["QUANTCLIFF"])

    def test_upstream_pr_leak_filtering_and_dedup(self) -> None:
        raw_prs = [
            {
                "number": 34041,
                "title": "model : add Quark (QuarkForCausalLM)",
                "repository_url": "https://api.github.com/repos/ggml-org/llama.cpp",
                "state": "open",
                "created_at": "2026-12-08T10:00:00Z",
                "html_url": "https://github.com/ggml-org/llama.cpp/pull/34041",
            },
            {
                "number": 73035,
                "title": "[Model] Add native support for Nex-N3-266B-Base",
                "repository_url": "https://api.github.com/repos/vllm-project/vllm",
                "state": "open",
                "created_at": "2026-12-09T10:00:00Z",
                "html_url": "https://github.com/vllm-project/vllm/pull/73035",
            },
            {
                "number": 34077,
                "title": "convert: add Mage-VL base model support",
                "repository_url": "https://api.github.com/repos/ggml-org/llama.cpp",
                "state": "open",
                "created_at": "2026-12-08T12:00:00Z",
                "html_url": "https://github.com/ggml-org/llama.cpp/pull/34077",
            },
            # Noise PRs that must be rejected:
            {
                "number": 34220,
                "title": "model: say once when NextN/MTP drafter tensors are present but unused",
                "repository_url": "https://api.github.com/repos/ggml-org/llama.cpp",
                "state": "open",
                "created_at": "2026-12-09T11:00:00Z",
                "html_url": "https://github.com/ggml-org/llama.cpp/pull/34220",
            },
            {
                "number": 73069,
                "title": "[Perf][Model] Ergo: specialized decode for several requests",
                "repository_url": "https://api.github.com/repos/vllm-project/vllm",
                "state": "open",
                "created_at": "2026-12-09T12:00:00Z",
                "html_url": "https://github.com/vllm-project/vllm/pull/73069",
            },
            {
                "number": 73094,
                "title": "[Model] Add Cohere Transcribe 2.0",
                "repository_url": "https://api.github.com/repos/vllm-project/vllm",
                "state": "open",
                "created_at": "2026-12-09T13:00:00Z",
                "html_url": "https://github.com/vllm-project/vllm/pull/73094",
            },
            # Already-live HF survivor should be suppressed from duplicate leak list:
            {
                "number": 51678,
                "title": "Add new model Qwen4-35B-A3B",
                "repository_url": "https://api.github.com/repos/huggingface/transformers",
                "state": "closed",
                "created_at": "2026-12-03T12:32:00Z",
                "html_url": "https://github.com/huggingface/transformers/pull/51678",
            },
        ]
        leaks = radar.filter_upstream_leak_prs(
            raw_prs,
            live_hf_ids={"Qwen/Qwen4-35B-A3B"},
            live_model_types={"qwen4_moe"},
        )
        self.assertEqual(
            [x["item_id"] for x in leaks],
            ["vllm-project/vllm#73035", "ggml-org/llama.cpp#34077", "ggml-org/llama.cpp#34041"],
        )
        self.assertEqual(leaks[0]["inferred_model"], "Nex-N3-266B-Base")
        self.assertEqual(leaks[1]["inferred_model"], "Mage-VL")
        self.assertEqual(leaks[2]["inferred_model"], "Quark")
        for leak in leaks:
            self.assertEqual(leak["tags"], ["PRE-RELEASE-LEAK"])

    def test_hyperflare_recipes_pr_leak_filtering_and_watched_org(self) -> None:
        self.assertIn("local-inference-lab", radar.WATCHED_ORGS)
        self.assertIn("local-inference-lab", radar.WATCHED_ORGS_LOWER)
        raw_prs = [
            {
                "number": 235,
                "title": "feat(glm53_full): add GLM 5.3 744B TP8 recipe, shared components, references, and SM120 qualification",
                "repository_url": "https://api.github.com/repos/local-inference-lab/hyperflare-recipes",
                "state": "open",
                "created_at": "2026-12-07T20:20:22Z",
                "html_url": "https://github.com/local-inference-lab/hyperflare-recipes/pull/235",
            },
            {
                "number": 24,
                "title": "feat(ernie55): add ERNIE-5.5-Flash-Preview recipe (hybrid HCA/DSA, CSF MXFP4 SiTU MoE, MultiMax, DSpark)",
                "repository_url": "https://api.github.com/repos/local-inference-lab/hyperflare-recipes",
                "state": "open",
                "created_at": "2026-12-08T20:23:14Z",
                "html_url": "https://github.com/local-inference-lab/hyperflare-recipes/pull/24",
            },
            # Diffusion and maintenance PRs in hyperflare-recipes must be rejected:
            {
                "number": 329,
                "title": "feat(recipes): add FLUX.1-schnell native Flare v0.7.4 diffusion recipe",
                "repository_url": "https://api.github.com/repos/local-inference-lab/hyperflare-recipes",
                "state": "open",
                "created_at": "2026-12-12T00:31:13Z",
                "html_url": "https://github.com/local-inference-lab/hyperflare-recipes/pull/329",
            },
            {
                "number": 320,
                "title": "chore(recipes): enforce strict CoreStorage.transient() scopes across nine paged-attention recipes",
                "repository_url": "https://api.github.com/repos/local-inference-lab/hyperflare-recipes",
                "state": "open",
                "created_at": "2026-12-11T20:02:38Z",
                "html_url": "https://github.com/local-inference-lab/hyperflare-recipes/pull/320",
            },
            {
                "number": 317,
                "title": "fix(recipes): tighten 9 paged-attention session.tune() scopes to strict CoreStorage.transient()",
                "repository_url": "https://api.github.com/repos/local-inference-lab/hyperflare-recipes",
                "state": "open",
                "created_at": "2026-12-11T19:19:14Z",
                "html_url": "https://github.com/local-inference-lab/hyperflare-recipes/pull/317",
            },
        ]
        leaks = radar.filter_upstream_leak_prs(
            raw_prs,
            live_hf_ids=set(),
            live_model_types=set(),
        )
        self.assertEqual(
            [x["item_id"] for x in leaks],
            [
                "local-inference-lab/hyperflare-recipes#24",
                "local-inference-lab/hyperflare-recipes#235",
            ],
        )
        self.assertEqual(leaks[0]["inferred_model"], "ERNIE-5.5-Flash-Preview")
        self.assertEqual(leaks[1]["inferred_model"], "GLM 5.3 744B")

    def test_openrouter_recent_open_weight_dedups_variants(self) -> None:
        now_ts = int(FIXED_NOW.timestamp())
        old_ts = int((FIXED_NOW - dt.timedelta(days=45)).timestamp())
        or_models = [
            {"id": "qwen/qwen4-35b-a3b:tee", "hugging_face_id": "Qwen/Qwen4-35B-A3B", "created": now_ts},
            {"id": "qwen/qwen4-35b-a3b", "hugging_face_id": "Qwen/Qwen4-35B-A3B", "created": now_ts},
            {"id": "openai/gpt-closed", "hugging_face_id": "", "created": now_ts},
            {"id": "old/model-7b", "hugging_face_id": "old/Model-7B", "created": old_ts},
        ]
        recent = radar.extract_recent_openrouter_open_weight(or_models, now=FIXED_NOW, days=14)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["openrouter_id"], "qwen/qwen4-35b-a3b")
        self.assertEqual(recent[0]["hugging_face_id"], "Qwen/Qwen4-35B-A3B")


class TestAtomicStateDedupAndCLI(unittest.TestCase):
    def _sample_report(self, alerts: list[dict]) -> dict:
        return {
            "generated_utc": radar.iso_utc(FIXED_NOW),
            "elapsed_s": 3.42,
            "tier": 1,
            "days": 14,
            "funnel": {"raw": 100, "surviving": len(alerts)},
            "counts": {
                "hf_candidates": 100,
                "hf_alerts": sum(1 for a in alerts if a.get("kind") == "hf_model"),
                "upstream_leak_alerts": sum(1 for a in alerts if a.get("kind") == "upstream_pr"),
                "exllamav3_arch_tokens": 200,
                "mlx_models": 120,
                "omlx_patches": 90,
                "openrouter_models": 470,
                "openrouter_recent_open_weight": 5,
                "modelscope_hits": 0,
                "atom_commits": 0,
                "aa_models": 0,
            },
            "warnings": [],
            "alerts": alerts,
            "openrouter_ids": ["qwen/qwen4-35b-a3b"],
        }

    def test_atomic_state_dedup_re_alerts_only_on_new_tags_and_prunes_old_prs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "nested" / "radar_state.json"
            initial_state = radar.load_state(state_path)
            initial_state["seen_upstream_prs"]["old/repo#1"] = "2026-09-01T00:00:00Z"

            alert_v1 = {
                "item_id": "Nanbeige/Nanbeige4.3-3B",
                "kind": "hf_model",
                "params_label": "4.2B",
                "pipeline_tag": "text-generation",
                "model_type": "nanbeige",
                "likes": 391,
                "trending_score": 249,
                "tags": ["ENGINE-PR:exllamav3", "QUANTCLIFF"],
            }
            new1, st1 = radar.apply_state_dedup([alert_v1], initial_state, now=FIXED_NOW)
            self.assertEqual(len(new1), 1)
            self.assertEqual(new1[0]["new_tags"], ["ENGINE-PR:exllamav3", "QUANTCLIFF"])
            self.assertNotIn("old/repo#1", st1["seen_upstream_prs"])

            radar.save_state_atomic(state_path, st1)
            self.assertTrue(state_path.exists())
            leftovers = list(state_path.parent.glob("*.tmp.*"))
            self.assertEqual(leftovers, [])

            # Run 2: same tags -> 0 new alerts
            reloaded = radar.load_state(state_path)
            new2, st2 = radar.apply_state_dedup([alert_v1], reloaded, now=FIXED_NOW)
            self.assertEqual(new2, [])
            self.assertEqual(st2["alert_log"], st1["alert_log"])

            # Run 3: model gains a brand-new [DRAFTER] tag -> re-emits ONLY [DRAFTER]
            alert_v2 = dict(alert_v1, tags=["ENGINE-PR:exllamav3", "QUANTCLIFF", "DRAFTER"])
            new3, st3 = radar.apply_state_dedup([alert_v2], st2, now=FIXED_NOW)
            self.assertEqual(len(new3), 1)
            self.assertEqual(new3[0]["new_tags"], ["DRAFTER"])
            self.assertEqual(len(st3["alert_log"]), 2)

    def test_cli_dry_run_only_new_check_exit_and_trigger_check(self) -> None:
        alert = {
            "item_id": "black-forest-labs/flung-8b",
            "kind": "hf_model",
            "url": "https://huggingface.co/black-forest-labs/flung-8b",
            "pipeline_tag": "text-generation",
            "params": int(9.0e9),
            "params_label": "9.0B",
            "likes": 471,
            "trending_score": 279.0,
            "model_type": "flung",
            "custom_code": True,
            "special_flags": {},
            "quantcliff_priority": "HIGH",
            "has_dspark": False,
            "openrouter_id": None,
            "aa_intelligence_index": None,
            "tags": ["ENGINE-PR:exllamav3", "ENGINE-PR:omlx", "QUANTCLIFF", "DRAFTER"],
        }
        report = self._sample_report([alert])

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "radar_state.json"

            with mock.patch.object(radar, "collect_live_signals", return_value=report):
                # 1. --dry-run must NOT create state file
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = radar.main(["--dry-run", "--markdown", "--state-file", str(state_path)])
                self.assertEqual(rc, 0)
                self.assertFalse(state_path.exists())
                self.assertIn("black-forest-labs/flung-8b", buf.getvalue())
                self.assertNotIn(EM_DASH, buf.getvalue())

                # 2. --only-new --check-exit first run: emits alert, writes state, exits 1
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = radar.main(["--only-new", "--check-exit", "--json", "--state-file", str(state_path)])
                self.assertEqual(rc, 1)
                self.assertTrue(state_path.exists())
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["alert_count"], 1)

                # 3. --only-new --check-exit second run: silent empty stdout, exits 0
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = radar.main(["--only-new", "--check-exit", "--state-file", str(state_path)])
                self.assertEqual(rc, 0)
                self.assertEqual(buf.getvalue(), "")

                # 4. --trigger-check produces identical timestamp-free output on consecutive 0-new-alert runs
                buf_a = io.StringIO()
                with contextlib.redirect_stdout(buf_a):
                    rc_a = radar.main(["--trigger-check", "--state-file", str(state_path)])
                buf_b = io.StringIO()
                with contextlib.redirect_stdout(buf_b):
                    rc_b = radar.main(["--trigger-check", "--state-file", str(state_path)])
                self.assertEqual(rc_a, 0)
                self.assertEqual(rc_b, 0)
                self.assertEqual(buf_a.getvalue(), buf_b.getvalue())
                self.assertIn("black-forest-labs/flung-8b", buf_a.getvalue())
                self.assertNotIn("2026-", buf_a.getvalue())

                # 5. New alert arrives -> --trigger-check tail changes!
                alert2 = dict(alert, item_id="Nanbeige/Nanbeige4.3-3B", tags=["ENGINE-PR:exllamav3", "QUANTCLIFF"])
                report2 = self._sample_report([alert, alert2])
                with mock.patch.object(radar, "collect_live_signals", return_value=report2):
                    buf_c = io.StringIO()
                    with contextlib.redirect_stdout(buf_c):
                        rc_c = radar.main(["--trigger-check", "--state-file", str(state_path)])
                self.assertEqual(rc_c, 0)
                self.assertNotEqual(buf_b.getvalue(), buf_c.getvalue())
                self.assertTrue(buf_c.getvalue().strip().endswith("Nanbeige/Nanbeige4.3-3B | [ENGINE-PR:exllamav3] [QUANTCLIFF]"))

    def test_no_tokens_leaked_and_zero_em_dashes_in_code_and_outputs(self) -> None:
        fake_gh = "ghp_SUPERSECRETTOKEN1234567890"
        fake_aa = "aa_SUPERSECRETKEY9876543210"
        fake_hf = "hf_SUPERSECRETHFTOKEN000000"

        for src_path in (BENCH_DIR / "radar.py", BENCH_DIR / "test_radar.py"):
            content = src_path.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, content, f"Forbidden em dash in {src_path}")

        report = self._sample_report([
            {
                "item_id": "openbmb/MiniCPM5-15B-A2.5B",
                "kind": "hf_model",
                "url": "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B",
                "pipeline_tag": "text-generation",
                "params": int(15.0e9),
                "params_label": "15.0B",
                "likes": 1154,
                "trending_score": 562.0,
                "model_type": "minicpm5_moe",
                "custom_code": False,
                "special_flags": {},
                "quantcliff_priority": "HIGH",
                "has_dspark": True,
                "openrouter_id": None,
                "aa_intelligence_index": 11,
                "tags": ["ENGINE-PR:exllamav3", "QUANTCLIFF", "DRAFTER"],
            },
            {
                "item_id": "ggml-org/llama.cpp#34041",
                "kind": "upstream_pr",
                "repo": "ggml-org/llama.cpp",
                "number": 34041,
                "title": "model : add Quark (QuarkForCausalLM)",
                "inferred_model": "Quark",
                "state": "open",
                "created_at": "2026-12-08T10:00:00Z",
                "url": "https://github.com/ggml-org/llama.cpp/pull/34041",
                "tags": ["PRE-RELEASE-LEAK"],
            },
        ])
        with mock.patch.dict(
            os.environ,
            {"GITHUB_TOKEN": fake_gh, "AA_API_KEY": fake_aa, "HF_TOKEN": fake_hf},
        ):
            self.assertEqual(radar.resolve_github_token(no_github=False), fake_gh)
            self.assertIsNone(radar.resolve_github_token(no_github=True))
            self.assertEqual(radar.resolve_aa_api_key(), fake_aa)
            self.assertEqual(radar.resolve_hf_token(), fake_hf)

            for rendered in (
                radar.render_plain(report, report["alerts"]),
                radar.render_markdown(report, report["alerts"]),
                json.dumps(report),
            ):
                self.assertNotIn(EM_DASH, rendered)
                for secret in (fake_gh, fake_aa, fake_hf):
                    self.assertNotIn(secret, rendered)


if __name__ == "__main__":
    unittest.main()
