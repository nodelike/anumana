#!/usr/bin/env python3
"""Unit tests for bench/radar.py --track fleet-compact and engine release polling."""

from __future__ import annotations

import datetime as dt
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import radar  # noqa: E402


class TestFleetCompactRadar(unittest.TestCase):
    def test_default_track_remains_frontier(self) -> None:
        parser = radar.build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.track, "frontier")
        self.assertFalse(args.include_engines)
        self.assertIsNone(args.limit)

    def test_detect_quant_family_priority_and_variants(self) -> None:
        # Specific quant token in siblings must win over generic "ternary" in repo name.
        q_fam, bpw = radar.detect_quant_family(
            "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            tags=["gguf"],
            siblings=[
                {"rfilename": "Ternary-Bonsai-2.5-27B-PQ2_0.gguf"},
                {"rfilename": "Ternary-Bonsai-2.5-27B-Q2_0.gguf"},
            ],
        )
        self.assertEqual(q_fam, "PQ2_0")
        self.assertAlmostEqual(bpw, 2.2, places=2)

        q_oq, bpw_oq = radar.detect_quant_family(
            "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
            tags=["mlx"],
            siblings=[],
        )
        self.assertEqual(q_oq, "oQ3e")
        self.assertAlmostEqual(bpw_oq, 3.35, places=2)

        q_mlx, bpw_mlx = radar.detect_quant_family(
            "mlx-community/Qwen3.5-4B-4bit",
            tags=["mlx"],
            siblings=[],
        )
        self.assertEqual(q_mlx, "mlx-4bit")
        self.assertAlmostEqual(bpw_mlx, 4.5, places=2)

        q_ptq, _ = radar.detect_quant_family(
            "prism-ml/Ternary-Bonsai-8B-gguf",
            tags=["gguf"],
            siblings=[{"rfilename": "Bonsai-8B-PTQ1_0.gguf"}],
        )
        self.assertEqual(q_ptq, "PTQ1_0")

        q_iq, _ = radar.detect_quant_family(
            "unsloth/Qwen4-35B-A3B-GGUF",
            tags=["gguf"],
            siblings=[{"rfilename": "Qwen4-35B-A3B-UD-IQ2_XXS.gguf"}],
        )
        self.assertEqual(q_iq, "gguf-iq2")

        q_tern, _ = radar.detect_quant_family(
            "prism-ml/Experimental-Ternary-7B",
            tags=["transformers"],
            siblings=[],
        )
        self.assertEqual(q_tern, "ternary")

    def test_detect_mtp_indicator_sources(self) -> None:
        self.assertTrue(
            radar.detect_mtp_indicator(
                {"id": "Qwen/Qwen4-35B-A3B", "config": {"mtp_num_hidden_layers": 1}}
            )
        )
        self.assertTrue(
            radar.detect_mtp_indicator(
                {"id": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp"}
            )
        )
        self.assertTrue(
            radar.detect_mtp_indicator(
                {
                    "id": "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit",
                    "siblings": [{"rfilename": "mtp/mtp-v2-head.safetensors"}],
                }
            )
        )
        self.assertFalse(
            radar.detect_mtp_indicator(
                {"id": "mlx-community/Qwen3.5-4B-4bit", "siblings": [{"rfilename": "model.safetensors"}]}
            )
        )

    def test_estimate_size_and_tier_classification(self) -> None:
        self.assertEqual(radar.classify_fleet_tier(1.5), "cpu-router")
        self.assertEqual(radar.classify_fleet_tier(1.51), "fast-triage")
        self.assertEqual(radar.classify_fleet_tier(4.0), "fast-triage")
        self.assertEqual(radar.classify_fleet_tier(4.01), "code-heavy")
        self.assertEqual(radar.classify_fleet_tier(20.0), "code-heavy")
        self.assertIsNone(radar.classify_fleet_tier(20.01))
        self.assertIsNone(radar.classify_fleet_tier(None))

        # Safetensors exact byte size.
        sz, src = radar.estimate_compact_size_gb(
            {"id": "mlx-community/Qwen3.5-4B-4bit", "safetensors": {"totalFileSize": 3_030_000_000}},
            "mlx-4bit",
            4.5,
        )
        self.assertEqual(sz, 3.03)
        self.assertEqual(src, "safetensors_bytes")
        self.assertEqual(radar.classify_fleet_tier(sz), "fast-triage")

        # Multi-file GGUF repo where HF reports an F16 sibling (>20GB) in totalFileSize,
        # while compact quant sibling exists: falls back to gguf.total * bpw estimate.
        sz_gguf, src_gguf = radar.estimate_compact_size_gb(
            {
                "id": "unsloth/Qwen4-35B-A3B-GGUF",
                "gguf": {"totalFileSize": 70_000_000_000, "total": 35_000_000_000},
            },
            "gguf-q3_k",
            3.6,
        )
        self.assertEqual(src_gguf, "gguf_params_bpw_estimate")
        self.assertAlmostEqual(sz_gguf, 15.75, places=2)
        self.assertEqual(radar.classify_fleet_tier(sz_gguf), "code-heavy")

    def test_filter_fleet_compact_candidates_enforces_orgs_domains_tiers_and_limit(self) -> None:
        now = dt.datetime(2026, 12, 23, 5, 0, tzinfo=dt.timezone.utc)
        fresh_ts = "2026-12-20T00:00:00Z"
        stale_ts = "2026-09-01T00:00:00Z"

        models = [
            # Valid code-heavy with MTP
            {
                "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                "pipeline_tag": "text-generation",
                "lastModified": fresh_ts,
                "trendingScore": 90,
                "likes": 500,
                "downloads": 200000,
                "gguf": {"totalFileSize": 7_490_000_000, "total": 26_900_000_000, "architecture": "qwen35"},
                "siblings": [
                    {"rfilename": "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf"},
                ],
                "tags": ["gguf"],
            },
            # Valid fast-triage
            {
                "id": "mlx-community/Qwen3.5-4B-4bit",
                "pipeline_tag": "text-generation",
                "lastModified": fresh_ts,
                "trendingScore": 60,
                "likes": 250,
                "downloads": 50000,
                "safetensors": {"totalFileSize": 3_030_000_000, "total": 4_200_000_000},
                "config": {"model_type": "qwen3_5"},
                "tags": ["mlx"],
            },
            # Valid cpu-router
            {
                "id": "prism-ml/Bonsai-8B-gguf",
                "pipeline_tag": "text-generation",
                "lastModified": fresh_ts,
                "trendingScore": 40,
                "likes": 120,
                "downloads": 30000,
                "gguf": {"totalFileSize": 1_150_000_000, "total": 8_000_000_000, "architecture": "qwen3"},
                "siblings": [{"rfilename": "Bonsai-8B-Q1_0.gguf"}],
                "tags": ["gguf"],
            },
            # Excluded: over 20 GB ceiling
            {
                "id": "Qwen/Qwen4-120B-BF16",
                "pipeline_tag": "text-generation",
                "lastModified": fresh_ts,
                "trendingScore": 100,
                "safetensors": {"totalFileSize": 240_000_000_000, "total": 120_000_000_000},
            },
            # Excluded: non-LLM domain
            {
                "id": "mlx-community/whisper-large-v3-4bit",
                "pipeline_tag": "automatic-speech-recognition",
                "lastModified": fresh_ts,
                "safetensors": {"totalFileSize": 1_200_000_000},
            },
            # Excluded: unwatched org
            {
                "id": "random-org/TinyCoder-4bit",
                "pipeline_tag": "text-generation",
                "lastModified": fresh_ts,
                "safetensors": {"totalFileSize": 2_000_000_000},
            },
            # Excluded: gated
            {
                "id": "google/gemma-4-E4B-it",
                "pipeline_tag": "text-generation",
                "lastModified": fresh_ts,
                "gated": "manual",
                "safetensors": {"totalFileSize": 4_500_000_000},
            },
            # Excluded: stale
            {
                "id": "mistralai/Old-Coder-7B-4bit",
                "pipeline_tag": "text-generation",
                "lastModified": stale_ts,
                "safetensors": {"totalFileSize": 3_800_000_000},
            },
        ]

        queue, stats = radar.filter_fleet_compact_candidates(models, now=now, days=30, limit=2)
        self.assertEqual(len(queue), 2)
        self.assertEqual(queue[0]["item_id"], "prism-ml/Ternary-Bonsai-2.5-27B-GGUF")
        self.assertEqual(queue[0]["target_fleet_tier"], "code-heavy")
        self.assertEqual(queue[0]["quant_family"], "PQ2_0")
        self.assertEqual(queue[0]["detected_architecture"], "qwen35")
        self.assertTrue(queue[0]["has_mtp"])
        self.assertEqual(queue[1]["item_id"], "mlx-community/Qwen3.5-4B-4bit")
        self.assertEqual(queue[1]["target_fleet_tier"], "fast-triage")
        self.assertEqual(stats["org_excluded"], 1)
        self.assertEqual(stats["gated_or_private"], 1)
        self.assertEqual(stats["age_excluded"], 1)
        self.assertEqual(stats["domain_excluded"], 1)
        self.assertEqual(stats["size_exceeded_or_unknown"], 1)

        # Without limit, cpu-router candidate also survives.
        full_q, _ = radar.filter_fleet_compact_candidates(models, now=now, days=30, limit=None)
        self.assertEqual([c["target_fleet_tier"] for c in full_q], ["code-heavy", "fast-triage", "cpu-router"])

    def test_fetch_github_engine_releases_with_tag_fallback(self) -> None:
        def fake_http_get_json(url: str, headers=None, timeout=8.0):
            if "jundot/omlx/releases" in url:
                return [
                    {
                        "tag_name": "v0.8.8",
                        "name": "v0.8.8",
                        "published_at": "2026-12-21T10:00:00Z",
                        "prerelease": False,
                        "html_url": "https://github.com/jundot/omlx/releases/tag/v0.8.8",
                    }
                ]
            if "PrismML-Eng/llama.cpp/releases" in url:
                return []
            if "PrismML-Eng/llama.cpp/tags" in url:
                return [{"name": "prism-b12389"}]
            return []

        with mock.patch.object(radar, "http_get_json", side_effect=fake_http_get_json):
            rels, warns = radar.fetch_github_engine_releases(
                ("jundot/omlx", "PrismML-Eng/llama.cpp"),
                token=None,
                timeout=4.0,
            )

        self.assertEqual(warns, [])
        self.assertEqual(len(rels), 2)
        self.assertEqual(rels[0]["repo"], "jundot/omlx")
        self.assertEqual(rels[0]["kind"], "release")
        self.assertEqual(rels[0]["tag_name"], "v0.8.8")
        self.assertEqual(rels[1]["repo"], "PrismML-Eng/llama.cpp")
        self.assertEqual(rels[1]["kind"], "tag")
        self.assertEqual(rels[1]["tag_name"], "prism-b12389")

    def test_cli_fleet_compact_json_and_renderers(self) -> None:
        fake_report = {
            "generated_utc": "2026-12-23T05:00:00Z",
            "track": "fleet-compact",
            "elapsed_s": 0.42,
            "tier": 1,
            "days": 30,
            "tier_ceilings_gb": dict(radar.FLEET_TIER_CEILINGS_GB),
            "funnel": {"raw": 2, "surviving": 1},
            "counts": {"hf_candidates": 2, "fleet_candidates": 1, "engine_releases": 1},
            "warnings": [],
            "candidates": [
                {
                    "item_id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                    "kind": "fleet_candidate",
                    "target_fleet_tier": "code-heavy",
                    "estimated_size_gb": 7.49,
                    "quant_family": "PQ2_0",
                    "detected_architecture": "qwen35",
                    "has_mtp": True,
                    "trending_score": 85.0,
                    "likes": 400,
                    "tags": ["FLEET-COMPACT", "TIER:code-heavy", "MTP"],
                }
            ],
            "engine_releases": [
                {
                    "repo": "jundot/omlx",
                    "kind": "release",
                    "tag_name": "v0.8.8",
                    "published_at": "2026-12-21T10:00:00Z",
                    "html_url": "https://github.com/jundot/omlx/releases/tag/v0.8.8",
                }
            ],
            "alerts": [
                {
                    "item_id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                    "kind": "fleet_candidate",
                    "target_fleet_tier": "code-heavy",
                    "estimated_size_gb": 7.49,
                    "quant_family": "PQ2_0",
                    "detected_architecture": "qwen35",
                    "has_mtp": True,
                    "trending_score": 85.0,
                    "likes": 400,
                    "tags": ["FLEET-COMPACT", "TIER:code-heavy", "MTP"],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = str(Path(tmpdir) / "state.json")
            buf = io.StringIO()
            with mock.patch.object(radar, "collect_fleet_compact_signals", return_value=fake_report):
                with redirect_stdout(buf):
                    rc = radar.main([
                        "--track", "fleet-compact",
                        "--include-engines",
                        "--limit", "5",
                        "--json",
                        "--state-file", state_file,
                    ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["track"], "fleet-compact")
            self.assertEqual(payload["alert_count"], 1)
            self.assertEqual(len(payload["candidates"]), 1)
            self.assertEqual(len(payload["engine_releases"]), 1)

        md = radar.render_markdown(fake_report, fake_report["candidates"])
        self.assertIn("Compact Fleet Candidate Queue", md)
        self.assertIn("jundot/omlx", md)
        plain = radar.render_plain(fake_report, fake_report["candidates"])
        self.assertIn("anumana fleet-compact radar", plain)
        self.assertIn("PQ2_0", plain)

    def test_zero_em_dashes_in_radar_and_tests(self) -> None:
        for path in (BENCH_DIR / "radar.py", Path(__file__).resolve()):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Em dash found in {path}")


if __name__ == "__main__":
    unittest.main()
