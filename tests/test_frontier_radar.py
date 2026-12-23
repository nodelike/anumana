#!/usr/bin/env python3
"""Regression tests for bench/radar.py frontier >200B MoE, stealth flips, loop arch, and offline safety."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import radar  # noqa: E402

FIXED_NOW = dt.datetime(2026, 12, 23, 18, 0, 0, tzinfo=dt.timezone.utc)


def make_glm54_model() -> dict:
    """Exact reproduction of zai-org/GLM-5.4 (754B glm_loop, created 22d earlier, flipped public today)."""
    return {
        "id": "zai-org/GLM-5.4",
        "pipeline_tag": "text-generation",
        "createdAt": "2026-12-01T12:44:53.000Z",
        "lastModified": "2026-12-23T15:32:13.000Z",
        "likes": 279,
        "trendingScore": 270.0,
        "gated": False,
        "private": False,
        "tags": [
            "transformers",
            "safetensors",
            "glm_loop",
            "text-generation",
            "conversational",
            "mxfp8",
        ],
        "config": {
            "architectures": ["GlmLoopForConditionalGeneration"],
            "model_type": "glm_loop",
        },
        "safetensors": {
            "total": 753_985_860_610,
        },
    }


def make_glm54_full_config() -> dict:
    return {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "text_config": {
            "model_type": "glm_loop_text",
            "loop_cycles": 2,
            "loop_layers": 28,
            "loop_prelude_layers": 26,
            "loop_coda_layers": 24,
            "max_position_embeddings": 1048576,
            "num_nextn_predict_layers": 1,
        },
    }


class TestFrontierRadarGLM54AndStealthFlips(unittest.TestCase):
    def test_glm54_survives_filter_and_gets_frontier_scale_without_quantcliff_or_drafter(self) -> None:
        glm54 = make_glm54_model()

        # Must survive both default 14d trigger lookback (via stealth_flip_ok) and 30d dry-run lookback.
        for days in (14, 30):
            survivors, stats = radar.filter_hf_candidates([glm54], now=FIXED_NOW, days=days)
            self.assertEqual(stats["surviving"], 1, f"GLM-5.4 dropped with days={days}: {stats}")
            self.assertEqual(survivors[0]["id"], "zai-org/GLM-5.4")

        alert = radar.evaluate_hf_action_tags(
            glm54,
            full_config=make_glm54_full_config(),
            exl3_tokens={"glm4", "glm4_moe", "glm5_next", "glm_moe_dsa", "inkling2_loop"},
            mlx_models={"glm", "glm4", "glm4_moe", "glm_moe_dsa"},
            omlx_patches={"glm5_next_mlx_lm", "glm_moe_dsa"},
            exl3_pr_count=0,
            omlx_pr_count=0,
            dflash_repos=[],
            dspark_repos=[],
            openrouter_models=[
                {"id": "z-ai/glm-5.4", "hugging_face_id": "zai-org/GLM-5.4", "created": int(FIXED_NOW.timestamp())}
            ],
            aa_models=[],
        )

        self.assertTrue(alert["has_loop"])
        self.assertEqual(alert["special_flags"]["loop_cycles"], 2)
        self.assertEqual(alert["special_flags"]["loop_layers"], 28)
        self.assertEqual(alert["special_flags"]["num_nextn_predict_layers"], 1)
        self.assertIn("FRONTIER-SCALE", alert["tags"])
        self.assertIn("ENGINE-PR:exllamav3", alert["tags"])
        self.assertIn("ENGINE-PR:omlx", alert["tags"])
        self.assertNotIn("QUANTCLIFF", alert["tags"])
        self.assertNotIn("DRAFTER", alert["tags"])
        self.assertIsNone(alert["quantcliff_priority"])
        self.assertEqual(alert["params_label"], "754B")

    def test_frontier_scale_tag_keeps_supported_gt_200b_model_and_respects_5t_ceiling(self) -> None:
        # >200B model already supported in both engines still surfaces via FRONTIER-SCALE.
        supported_big = {
            "id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "pipeline_tag": "image-text-to-text",
            "createdAt": "2026-12-14T00:00:00Z",
            "lastModified": "2026-12-22T00:00:00Z",
            "likes": 4800,
            "trendingScore": 1060.0,
            "gated": False,
            "tags": ["transformers", "safetensors"],
            "config": {"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"]},
            "safetensors": {"total": int(763.0e9)},
        }
        over_5t = dict(
            supported_big,
            id="deepseek-ai/DeepSeek-6T-Hypothetical",
            safetensors={"total": int(5_500.0e9)},
        )
        survivors, stats = radar.filter_hf_candidates([supported_big, over_5t], now=FIXED_NOW, days=30)
        self.assertEqual([s["id"] for s in survivors], ["deepseek-ai/DeepSeek-V4.1-Flash-1214"])
        self.assertEqual(stats["stage5_checkpoint_bounds"], 1)

        alert = radar.evaluate_hf_action_tags(
            supported_big,
            full_config={"model_type": "deepseek_v41"},
            exl3_tokens={"deepseek_v41", "deepseekv41"},
            mlx_models={"deepseek_v41"},
            omlx_patches=set(),
            exl3_pr_count=1,
            omlx_pr_count=1,
            dflash_repos=[],
            dspark_repos=[],
            openrouter_models=[],
            aa_models=[],
        )
        self.assertEqual(alert["tags"], ["FRONTIER-SCALE"])

    def test_watched_org_stealth_flip_180d_vs_unwatched_60d(self) -> None:
        def make_flip(repo_id: str, created_days_ago: int, modified_days_ago: int, likes: int, trending: float) -> dict:
            return {
                "id": repo_id,
                "pipeline_tag": "text-generation",
                "createdAt": radar.iso_utc(FIXED_NOW - dt.timedelta(days=created_days_ago)),
                "lastModified": radar.iso_utc(FIXED_NOW - dt.timedelta(days=modified_days_ago)),
                "likes": likes,
                "trendingScore": trending,
                "gated": False,
                "tags": ["transformers", "safetensors"],
                "config": {"model_type": "glm_loop"},
                "safetensors": {"total": int(300.0e9)},
            }

        models = [
            # Watched org created 150d ago privately, flipped public 1d ago -> MUST SURVIVE (<= 180d).
            make_flip("zai-org/GLM-Stealth-150d", 150, 1, likes=300, trending=120.0),
            # Watched org created 200d ago -> REJECTED (> 180d).
            make_flip("zai-org/GLM-TooOld-200d", 200, 1, likes=300, trending=120.0),
            # Unwatched org created 90d ago, modified 1d ago -> REJECTED (> 60d).
            make_flip("unknown-lab/Stealth-90d", 90, 1, likes=500, trending=200.0),
            # Unwatched org created 45d ago, modified 1d ago -> SURVIVES (<= 60d).
            make_flip("unknown-lab/Stealth-45d", 45, 1, likes=500, trending=200.0),
        ]
        survivors, stats = radar.filter_hf_candidates(models, now=FIXED_NOW, days=14)
        self.assertEqual(
            sorted(s["id"] for s in survivors),
            ["unknown-lab/Stealth-45d", "zai-org/GLM-Stealth-150d"],
        )
        self.assertEqual(stats["stage1_age"], 2)

    def test_detect_has_loop_from_config_model_type_and_architectures(self) -> None:
        self.assertTrue(radar.detect_has_loop("glm_loop", [], {}))
        self.assertTrue(radar.detect_has_loop("glm", ["GlmLoopForConditionalGeneration"], {}))
        self.assertTrue(radar.detect_has_loop("nanbeige", [], {"loop_cycles": 2}))
        self.assertTrue(radar.detect_has_loop("nanbeige", [], {"loop_layers": 28}))
        self.assertTrue(radar.detect_has_loop("custom_arch", [], {"num_recurrent_steps": 4}))
        self.assertFalse(radar.detect_has_loop("llama", ["LlamaForCausalLM"], {}))
        self.assertFalse(radar.detect_has_loop("blooper", ["BlooperForCausalLM"], {}))

        # Dedicated mlx-lm loop model file covers itself; legacy glm does NOT cover glm_loop.
        self.assertFalse(
            radar.omlx_supports_model("glm_loop", {"glm", "glm4"}, {"glm_moe_dsa"}, has_loop=True)
        )
        self.assertTrue(
            radar.omlx_supports_model("glm_loop", {"glm", "glm_loop"}, set(), has_loop=True)
        )

    def test_collect_live_signals_fetches_watched_orgs_by_last_modified_and_uses_renamed_recipes_repo(self) -> None:
        seen_urls: list[str] = []
        glm54 = make_glm54_model()
        glm54_cfg = make_glm54_full_config()

        def fake_http_get_json(url: str, headers=None, timeout=8.0):
            seen_urls.append(url)
            if url.startswith(radar.HF_API_BASE):
                parsed = urllib.parse.urlparse(url)
                qs = urllib.parse.parse_qs(parsed.query)
                # Return GLM-5.4 ONLY from the lastModified watched-org query, not createdAt or trending!
                if qs.get("author") == ["zai-org"] and qs.get("sort") == ["lastModified"]:
                    return [glm54]
                return []
            if url.endswith("/zai-org/GLM-5.4/resolve/main/config.json"):
                return glm54_cfg
            if url == radar.OPENROUTER_MODELS_URL:
                return {"data": []}
            if "/search/issues" in url:
                return {"items": []}
            if "/contents/" in url:
                return []
            return {}

        with (
            mock.patch.object(radar, "utc_now", return_value=FIXED_NOW),
            mock.patch.object(radar, "resolve_github_token", return_value="fake-token"),
            mock.patch.object(radar, "resolve_hf_token", return_value=None),
            mock.patch.object(radar, "resolve_aa_api_key", return_value=None),
            mock.patch.object(radar, "http_get_json", side_effect=fake_http_get_json),
            mock.patch.object(radar, "http_get_text", return_value=""),
        ):
            report = radar.collect_live_signals(days=14, no_github=False, no_modelscope=True, timeout=4.0)

        self.assertEqual(report["warnings"], [])
        self.assertFalse(report["hf_fetch_failed"])
        self.assertEqual([a["item_id"] for a in report["alerts"]], ["zai-org/GLM-5.4"])
        self.assertIn("FRONTIER-SCALE", report["alerts"][0]["tags"])

        # Verify watched orgs are queried by BOTH createdAt and lastModified.
        zai_urls = [u for u in seen_urls if "author=zai-org" in u]
        self.assertTrue(any("sort=createdAt" in u for u in zai_urls))
        self.assertTrue(any("sort=lastModified" in u for u in zai_urls))

        # Verify renamed hyperflare-blackwell-recipes repo is queried (never stale hyperflare-recipes).
        search_urls = [urllib.parse.unquote_plus(u) for u in seen_urls if "/search/issues" in u]
        self.assertTrue(any("repo:local-inference-lab/hyperflare-blackwell-recipes" in u for u in search_urls))
        self.assertFalse(any("repo:local-inference-lab/hyperflare-recipes " in u for u in search_urls))

    def test_trigger_check_offline_safety_preserves_state_and_avoids_diff_noise(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "radar_state.json"

            # Seed existing state from a prior healthy run.
            initial_state = {
                "schema_version": radar.SCHEMA_VERSION,
                "last_run_utc": "2026-12-23T00:00:00Z",
                "seen_items": {
                    "zai-org/GLM-5.4": {
                        "first_seen_utc": "2026-12-23T00:00:00Z",
                        "last_seen_utc": "2026-12-23T00:00:00Z",
                        "tags_alerted": ["FRONTIER-SCALE"],
                    }
                },
                "seen_upstream_prs": {},
                "seen_openrouter_ids": [],
                "alert_log": ["zai-org/GLM-5.4 | [FRONTIER-SCALE]"],
            }
            radar.save_state_atomic(state_path, initial_state)
            before_bytes = state_path.read_text(encoding="utf-8")

            # Simulate complete offline / DNS failure across all HTTP requests.
            def offline_fail(*args, **kwargs):
                raise urllib.error.URLError("Temporary failure in name resolution")

            buf = io.StringIO()
            with (
                mock.patch.object(radar, "resolve_github_token", return_value=None),
                mock.patch.object(radar, "http_get_json", side_effect=offline_fail),
                mock.patch.object(radar, "http_get_text", side_effect=offline_fail),
                contextlib.redirect_stdout(buf),
            ):
                rc = radar.main(["--trigger-check", "--no-modelscope", "--state-file", str(state_path)])

            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), "zai-org/GLM-5.4 | [FRONTIER-SCALE]")
            self.assertEqual(state_path.read_text(encoding="utf-8"), before_bytes)

            # Also verify fresh state file is NOT created when offline on first run.
            fresh_state_path = Path(tmpdir) / "fresh_state.json"
            buf_fresh = io.StringIO()
            with (
                mock.patch.object(radar, "resolve_github_token", return_value=None),
                mock.patch.object(radar, "http_get_json", side_effect=offline_fail),
                mock.patch.object(radar, "http_get_text", side_effect=offline_fail),
                contextlib.redirect_stdout(buf_fresh),
            ):
                rc_fresh = radar.main(["--trigger-check", "--no-modelscope", "--state-file", str(fresh_state_path)])

            self.assertEqual(rc_fresh, 0)
            self.assertEqual(buf_fresh.getvalue().strip(), "RADAR_IDLE")
            self.assertFalse(fresh_state_path.exists())

            # Verify partial outage where HF fails completely while GitHub leaks return a PR does not emit noise.
            hf_down_report = {
                "generated_utc": radar.iso_utc(FIXED_NOW),
                "elapsed_s": 1.0,
                "tier": 1,
                "days": 14,
                "hf_fetch_failed": True,
                "funnel": {"raw": 0, "surviving": 0},
                "counts": {"hf_candidates": 0, "hf_queries_attempted": 54, "hf_queries_succeeded": 0},
                "warnings": ["hf_trend_txt:URLError"],
                "alerts": [
                    {
                        "item_id": "vllm-project/vllm#99999",
                        "kind": "upstream_pr",
                        "tags": ["PRE-RELEASE-LEAK"],
                    }
                ],
            }
            buf_hf_down = io.StringIO()
            with (
                mock.patch.object(radar, "collect_live_signals", return_value=hf_down_report),
                contextlib.redirect_stdout(buf_hf_down),
            ):
                rc_hf_down = radar.main(["--trigger-check", "--state-file", str(state_path)])
            self.assertEqual(rc_hf_down, 0)
            self.assertEqual(buf_hf_down.getvalue().strip(), "zai-org/GLM-5.4 | [FRONTIER-SCALE]")
            self.assertEqual(state_path.read_text(encoding="utf-8"), before_bytes)

    def test_zero_em_dashes_in_frontier_tests(self) -> None:
        text = Path(__file__).resolve().read_text(encoding="utf-8")
        self.assertNotIn("\u2014", text)


if __name__ == "__main__":
    unittest.main()
