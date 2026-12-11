"""CPU-runnable unit tests for the Anumana-KernelLab standalone CLI and helpers.

Covers:
  - CLI subcommand parsing (verify, bench, archive, evolve, remote-eval, status)
  - Repeated-trial statistics (median, std, IQR, 95% Student-t CI, 95% bootstrap CI)
  - Geomean + per-shape min/max and explicit L2-resident vs HBM-streaming split
  - Zero-leak VRAM audit (live_before_mib, peak_mib, live_after_mib)
  - ptxas and SASS register-spill gate (including real Campaign 02 ptxas_final.log)
  - Archive lineage inspection, ranking, ladder, and exports on real Campaign 01 & 02 logs
  - Model-agnostic evolve --cmd dry-run proposer hook + held-out anti-leakage check
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.kernellab.cli import build_parser, main as cli_main
from bench.kernellab.evolve import extract_python_block
from bench.kernellab.heldout_shapes import HELDOUT_SHAPES
from bench.kernellab.lineage import (
    build_attribution_ladder,
    export_archive,
    load_campaign_archive,
    rank_candidates,
)
from bench.kernellab.stats import (
    audit_vram_records,
    bootstrap_ci95_median,
    check_fp64_parity,
    check_register_spill_gate,
    classify_memory_regime,
    geometric_mean,
    parse_ptxas_log,
    parse_sass_spills,
    summarize_shape_speedups,
    summarize_trials,
    t_critical_95,
)

RESULTS_ROOT = REPO_ROOT / "results" / "kernellab"


class TestCLISubcommandParsing(unittest.TestCase):
    def test_parser_accepts_all_subcommands(self) -> None:
        parser = build_parser()

        a_ver = parser.parse_args(
            [
                "verify",
                "--task",
                "gdn_recurrent_sm120",
                "--candidate",
                "cand.py",
                "--fp64-ref",
                "--max-spills",
                "0",
                "--json",
            ]
        )
        self.assertEqual(a_ver.command, "verify")
        self.assertTrue(a_ver.fp64_ref)
        self.assertEqual(a_ver.max_spills, 0)

        a_bn = parser.parse_args(
            [
                "bench",
                "--from-json",
                "trials.json",
                "--l2-cache-mib",
                "96",
                "--l2-fit-ratio",
                "0.75",
                "--json",
            ]
        )
        self.assertEqual(a_bn.command, "bench")
        self.assertEqual(a_bn.l2_cache_mib, 96.0)

        a_ar = parser.parse_args(
            [
                "archive",
                "--archive",
                "archive.jsonl",
                "--mode",
                "ladder",
                "--format",
                "markdown",
            ]
        )
        self.assertEqual(a_ar.command, "archive")
        self.assertEqual(a_ar.mode, "ladder")
        self.assertEqual(a_ar.format, "markdown")

        a_ev = parser.parse_args(
            [
                "evolve",
                "--task",
                "gdn_recurrent_sm120",
                "--seed",
                "seed.py",
                "--archive",
                "arch.jsonl",
                "--out-dir",
                "/tmp/out",
                "--cmd",
                "echo hi",
                "--dry-run",
            ]
        )
        self.assertEqual(a_ev.command, "evolve")
        self.assertTrue(a_ev.dry_run)

        a_st = parser.parse_args(["status", "--archive", "arch.jsonl"])
        self.assertEqual(a_st.command, "status")

    def test_module_entrypoint_help_runs_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "bench.kernellab", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for cmd in ("verify", "bench", "archive", "evolve", "remote-eval", "status"):
            self.assertIn(cmd, proc.stdout)


class TestStatsConfidenceIntervalsAndRegime(unittest.TestCase):
    def test_trial_summary_and_95pct_confidence_intervals(self) -> None:
        samples = [1.00, 1.02, 1.04, 1.06, 1.08]
        s = summarize_trials(samples, unit="ms", n_bootstrap=1000, seed=7)
        self.assertEqual(s["n_trials"], 5)
        self.assertAlmostEqual(s["median"], 1.04, places=6)
        self.assertAlmostEqual(s["mean"], 1.04, places=6)
        self.assertAlmostEqual(s["iqr"], 0.04, places=6)

        # Sample std for [1.00, 1.02, 1.04, 1.06, 1.08] = sqrt(0.004 / 4) = sqrt(0.001)
        expected_std = math.sqrt(0.001)
        self.assertAlmostEqual(s["std"], expected_std, places=5)

        # Two-tailed 95% t-CI for df=4 uses t=2.776445
        expected_half = t_critical_95(4) * expected_std / math.sqrt(5)
        self.assertAlmostEqual(s["ci95_t"][0], 1.04 - expected_half, places=5)
        self.assertAlmostEqual(s["ci95_t"][1], 1.04 + expected_half, places=5)

        # Bootstrap 95% CI must bracket median and stay within [min, max]
        lo_b, hi_b = s["ci95_bootstrap"]
        self.assertGreaterEqual(lo_b, 1.00)
        self.assertLessEqual(hi_b, 1.08)
        self.assertLessEqual(lo_b, s["median"])
        self.assertGreaterEqual(hi_b, s["median"])

        # Deterministic bootstrap seed gives identical intervals
        self.assertEqual(
            bootstrap_ci95_median(samples, n_resamples=500, seed=123),
            bootstrap_ci95_median(samples, n_resamples=500, seed=123),
        )

    def test_l2_resident_vs_hbm_streaming_flagging_and_split(self) -> None:
        # 96 MiB L2 * 0.75 = 72 MiB threshold
        small = classify_memory_regime(16 * 1024 * 1024, l2_cache_mib=96.0, l2_fit_ratio=0.75)
        large = classify_memory_regime(256 * 1024 * 1024, l2_cache_mib=96.0, l2_fit_ratio=0.75)
        self.assertEqual(small["regime"], "l2_resident")
        self.assertEqual(large["regime"], "hbm_streaming")

        per_shape = {
            "small_a": {"bytes_moved": 8 * 1024 * 1024, "speedup_vs_baseline": 1.2},
            "small_b": {"bytes_moved": 32 * 1024 * 1024, "speedup_vs_baseline": 0.9},
            "large_a": {"bytes_moved": 128 * 1024 * 1024, "speedup_vs_baseline": 2.0},
            "large_b": {"bytes_moved": 512 * 1024 * 1024, "speedup_vs_baseline": 4.5},
        }
        agg = summarize_shape_speedups(per_shape, l2_cache_mib=96.0, l2_fit_ratio=0.75)
        self.assertEqual(agg["regime_counts"]["l2_resident"], 2)
        self.assertEqual(agg["regime_counts"]["hbm_streaming"], 2)
        self.assertAlmostEqual(agg["l2_resident"]["geomean_speedup"], math.sqrt(1.2 * 0.9), places=4)
        self.assertAlmostEqual(agg["hbm_streaming"]["geomean_speedup"], math.sqrt(2.0 * 4.5), places=4)
        self.assertEqual(agg["all"]["min_shape"], "small_b")
        self.assertEqual(agg["all"]["max_shape"], "large_b")
        self.assertEqual(len(agg["all"]["regressions_lt_1x"]), 1)
        self.assertAlmostEqual(geometric_mean([1.2, 0.9, 2.0, 4.5]), agg["all"]["geomean_speedup"], places=4)

    def test_vram_audit_and_bench_from_json_cli(self) -> None:
        clean_records = [
            {"label": "mode_a", "live_before_mib": 12.0, "peak_mib": 512.0, "live_after_mib": 12.1},
            {"label": "mode_b", "live_before_mib": 12.1, "peak_mib": 1024.0, "live_after_mib": 12.2},
        ]
        ok = audit_vram_records(clean_records, max_leak_mib=1.0)
        self.assertTrue(ok["zero_leak_passed"])
        self.assertEqual(ok["checked_entries"], 2)

        leaked_records = [
            {"label": "mode_a", "live_before_mib": 12.0, "peak_mib": 512.0, "live_after_mib": 12.0},
            {"label": "mode_b", "live_before_mib": 4620.0, "peak_mib": 5120.0, "live_after_mib": 4620.0},
        ]
        bad = audit_vram_records(leaked_records, max_leak_mib=1.0)
        self.assertFalse(bad["zero_leak_passed"])
        self.assertEqual(bad["leaks"][0]["kind"], "cross_mode_carryover")

        # Exercise `bench --from-json` end-to-end
        payload = {
            "shapes": [
                {
                    "name": "l2_small",
                    "bytes_moved": 16 * 1024 * 1024,
                    "baseline_ms": 0.10,
                    "trial_ms": [0.050, 0.051, 0.049, 0.050, 0.052],
                    "live_before_mib": 10.0,
                    "peak_mib": 64.0,
                    "live_after_mib": 10.0,
                },
                {
                    "name": "hbm_large",
                    "bytes_moved": 256 * 1024 * 1024,
                    "baseline_ms": 0.80,
                    "trial_ms": [0.200, 0.202, 0.198, 0.201, 0.199],
                    "live_before_mib": 10.0,
                    "peak_mib": 320.0,
                    "live_after_mib": 10.0,
                },
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "raw_trials.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["bench", "--from-json", str(in_path), "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["vram_audit"]["zero_leak_passed"])
            self.assertEqual(out["summary"]["l2_resident"]["n_shapes"], 1)
            self.assertEqual(out["summary"]["hbm_streaming"]["n_shapes"], 1)
            self.assertAlmostEqual(out["summary"]["hbm_streaming"]["geomean_speedup"], 4.0, places=3)

    def test_ptxas_sass_spill_gate_and_fp64_parity(self) -> None:
        # Test against real Campaign 02 ptxas_final.log if present
        real_ptxas = RESULTS_ROOT / "c02_exl3_nvfp4" / "ptxas_final.log"
        self.assertTrue(real_ptxas.is_file(), f"Expected real ptxas log: {real_ptxas}")
        parsed = parse_ptxas_log(real_ptxas.read_text(encoding="utf-8"))
        self.assertGreater(parsed["n_kernels"], 0)
        self.assertEqual(parsed["total_spill_bytes"], 0)

        gate_ok = check_register_spill_gate(
            ptxas_text=real_ptxas.read_text(encoding="utf-8"),
            sass_text="FMA R1, R2, R3, R4;\nLDG.E.128 R4, [R8];\n",
            max_spill_bytes=0,
        )
        self.assertTrue(gate_ok["passed"])

        # Catch both ptxas spill bytes and SASS STL/LDL instructions
        dirty_ptxas = (
            "ptxas info : Function properties for bad_kernel\n"
            "    64 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads\n"
            "ptxas info : Used 255 registers, used 1 barriers, 4096 bytes smem\n"
        )
        dirty_sass = "STL.64 [R1+0x10], R4;\nLDL.64 R6, [R1+0x10];\n"
        self.assertEqual(parse_sass_spills(dirty_sass)["total_local_mem_ops"], 2)
        gate_bad = check_register_spill_gate(
            ptxas_text=dirty_ptxas,
            sass_text=dirty_sass,
            max_spill_bytes=0,
        )
        self.assertFalse(gate_bad["passed"])
        self.assertEqual(len(gate_bad["violations"]), 2)

        # FP64 parity pass & NaN rejection
        p_ok = check_fp64_parity([1.0, 2.0, 3.0], [1.0, 2.0001, 2.9999])
        self.assertTrue(p_ok["passed"])
        p_nan = check_fp64_parity([1.0, float("nan")], [1.0, 2.0])
        self.assertFalse(p_nan["passed"])
        self.assertEqual(p_nan["nans"], 1)


class TestRealCampaignArchives(unittest.TestCase):
    def test_campaign_01_gdn_and_kv4_real_jsonl_archives(self) -> None:
        gdn_path = RESULTS_ROOT / "gdn_recurrent_sm120" / "archive.jsonl"
        kv4_path = RESULTS_ROOT / "kv4_paged_decode_sm120" / "archive.jsonl"
        self.assertTrue(gdn_path.is_file())
        self.assertTrue(kv4_path.is_file())

        gdn_view = load_campaign_archive(gdn_path)
        self.assertEqual(gdn_view.format, "c01_jsonl")
        self.assertEqual(len(gdn_view.entries), 25)
        gdn_ladder = build_attribution_ladder(gdn_view)
        self.assertGreaterEqual(len(gdn_ladder), 2)
        self.assertEqual(gdn_ladder[0].entry_id, "gdn_gen0_seed")
        self.assertEqual(gdn_ladder[-1].entry_id, "gdn_gen2_i2_bv32_alg_stream")

        kv4_view = load_campaign_archive(kv4_path)
        self.assertEqual(kv4_view.format, "c01_jsonl")
        self.assertEqual(len(kv4_view.entries), 30)
        top_kv4 = rank_candidates(kv4_view, only_passed=True, top_k=3)
        self.assertEqual(len(top_kv4), 3)
        self.assertEqual(top_kv4[0].entry_id, "kv4_gen12_i3_cuda_sm120_1stage_lb16_nospill")

        # Export formats (markdown, csv, json)
        md = export_archive(kv4_view, mode="rank", fmt="markdown", only_passed=True, top_k=3)
        self.assertIn("| id | gen | status |", md)
        csv_txt = export_archive(kv4_view, mode="rank", fmt="csv", only_passed=True, top_k=3)
        self.assertEqual(len(csv_txt.splitlines()), 4)
        js_txt = export_archive(gdn_view, mode="ladder", fmt="json")
        js_obj = json.loads(js_txt)
        self.assertEqual(js_obj["format"], "c01_jsonl")
        self.assertEqual(js_obj["entries"][-1]["entry_id"], "gdn_gen2_i2_bv32_alg_stream")

    def test_campaign_02_evolution_log_json_and_cli(self) -> None:
        c02_path = RESULTS_ROOT / "c02_exl3_nvfp4" / "evolution_log.json"
        self.assertTrue(c02_path.is_file())

        view = load_campaign_archive(c02_path)
        self.assertEqual(view.format, "c02_evolution_json")
        self.assertEqual(len(view.entries), 6)
        self.assertEqual([e.entry_id for e in view.entries], ["gen0", "gen1", "gen2", "gen3", "gen4", "gen5"])
        self.assertEqual(view.entries[0].primary_speedup, 1.0)
        self.assertGreater(view.entries[-1].primary_speedup, 3.5)
        self.assertEqual(view.entries[-1].ptxas_spills, 0)
        self.assertEqual(view.entries[-1].sanitizer, "PASS")
        self.assertFalse(view.entries[4].passed)  # gen4 rejected_vs_gen3

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["archive", "--archive", str(c02_path), "--mode", "ladder", "--format", "json"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["task"], "c02_exl3_nvfp4")
        self.assertEqual(len(out["entries"]), 6)
        self.assertIn("gen5", out["baseline_summaries"])


class TestEvolveDryRunAndVerifyCLI(unittest.TestCase):
    def test_evolve_cmd_dry_run_proposer_hook_and_no_heldout_leak(self) -> None:
        seed_path = REPO_ROOT / "bench" / "kernellab" / "seeds" / "gdn_recurrent_triton.py"
        self.assertTrue(seed_path.is_file())

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive_path = td_path / "evolve_archive.jsonl"
            out_dir = td_path / "run_out"
            marker_log = td_path / "hook_called.txt"

            # Portable Python one-liner as external --cmd agent hook
            hook_script = td_path / "mock_agent.py"
            hook_script.write_text(
                "import os, pathlib, shutil, sys\n"
                "prompt = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')\n"
                "assert 'KERNELLAB_GENERATION' in os.environ\n"
                "shutil.copy2(sys.argv[2], sys.argv[3])\n"
                "with open(sys.argv[4], 'a', encoding='utf-8') as f:\n"
                "    f.write(f\"gen={os.environ['KERNELLAB_GENERATION']} len={len(prompt)}\\n\")\n",
                encoding="utf-8",
            )
            cmd_tmpl = (
                f"{sys.executable} {hook_script} "
                '"{prompt_file}" "{candidate_in}" "{candidate_out}" '
                f'"{marker_log}"'
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "evolve",
                        "--task",
                        "gdn_recurrent_sm120",
                        "--seed",
                        str(seed_path),
                        "--archive",
                        str(archive_path),
                        "--out-dir",
                        str(out_dir),
                        "--max-gens",
                        "2",
                        "--cmd",
                        cmd_tmpl,
                        "--dry-run",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, buf.getvalue())
            res = json.loads(buf.getvalue())
            self.assertTrue(res["dry_run"])
            self.assertEqual(len(res["generations"]), 2)
            self.assertTrue((out_dir / "gen1_candidate.py").is_file())
            self.assertTrue((out_dir / "gen2_candidate.py").is_file())

            hook_lines = marker_log.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(hook_lines), 2)
            self.assertTrue(hook_lines[0].startswith("gen=1 "))
            self.assertTrue(hook_lines[1].startswith("gen=2 "))

            # Verify generated prompt never leaks held-out shape identifiers
            prompt_text = (out_dir / "gen1_prompt.md").read_text(encoding="utf-8")
            for ho_list in HELDOUT_SHAPES.values():
                for ho_cfg in ho_list:
                    self.assertNotIn(ho_cfg["name"], prompt_text)
            self.assertNotIn("heldout_shapes", prompt_text)

    def test_extract_python_block_helper(self) -> None:
        raw = "Here is the kernel:\n```python\ndef f(x):\n    return x + 1\n```\nDone."
        self.assertEqual(extract_python_block(raw), "def f(x):\n    return x + 1\n")

    def test_verify_cli_with_fp64_ref_and_ptxas_log(self) -> None:
        real_ptxas = RESULTS_ROOT / "c02_exl3_nvfp4" / "ptxas_final.log"
        cand_src = """
import math

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

def kv4_paged_decode(
    q, k_cache_packed, v_cache_packed, k_scales, v_scales, block_tables, seq_lens,
    *, k_zeros=None, v_zeros=None, sm_scale=None, quant_mode="e2m1", group_size=16,
):
    B, H_q, D = q.shape
    _, page_size, H_kv, half_d = k_cache_packed.shape
    gqa = H_q // H_kv
    inv_sqrt = (D ** -0.5) if sm_scale is None else float(sm_scale)
    out_vals = [0.0] * (B * H_q * D)
    for b in range(B):
        sl = int(seq_lens.get(b))
        if sl <= 0:
            continue
        for hkv in range(H_kv):
            k_rows, v_rows = [], []
            for t in range(sl):
                pp = int(block_tables.get(b, t // page_size))
                off = t % page_size
                kv, vv = [0.0] * D, [0.0] * D
                for dp in range(half_d):
                    kb = int(k_cache_packed.get(pp, off, hkv, dp))
                    vb = int(v_cache_packed.get(pp, off, hkv, dp))
                    d0 = dp * 2
                    g0 = d0 // group_size
                    ks = float(k_scales.get(pp, off, hkv, g0))
                    vs = float(v_scales.get(pp, off, hkv, g0))
                    k0, k1 = kb & 0xF, (kb >> 4) & 0xF
                    v0, v1 = vb & 0xF, (vb >> 4) & 0xF
                    if quant_mode == "e2m1":
                        kv[d0], kv[d0 + 1] = _E2M1[k0] * ks, _E2M1[k1] * ks
                        vv[d0], vv[d0 + 1] = _E2M1[v0] * vs, _E2M1[v1] * vs
                    else:
                        kz = float(k_zeros.get(pp, off, hkv, g0)) if k_zeros is not None else 0.0
                        vz = float(v_zeros.get(pp, off, hkv, g0)) if v_zeros is not None else 0.0
                        kv[d0], kv[d0 + 1] = (k0 - 8.0) * ks + kz, (k1 - 8.0) * ks + kz
                        vv[d0], vv[d0 + 1] = (v0 - 8.0) * vs + vz, (v1 - 8.0) * vs + vz
                k_rows.append(kv)
                v_rows.append(vv)
            for gq in range(gqa):
                hq = hkv * gqa + gq
                qv = [float(q.get(b, hq, d)) for d in range(D)]
                sc = [sum(qv[d] * k_rows[t][d] for d in range(D)) * inv_sqrt for t in range(sl)]
                mv = max(sc)
                ex = [math.exp(s - mv) for s in sc]
                dn = sum(ex)
                pr = [e / dn for e in ex]
                base = (b * H_q + hq) * D
                for d in range(D):
                    out_vals[base + d] = sum(pr[t] * v_rows[t][d] for t in range(sl))
    out_t = q.clone()
    out_t._storage = out_vals
    out_t._offset = 0
    return out_t
"""
        with tempfile.TemporaryDirectory() as td:
            cand_file = Path(td) / "kv4_cpu_cand.py"
            cand_file.write_text(cand_src, encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "verify",
                        "--task",
                        "kv4_paged_decode_sm120",
                        "--candidate",
                        str(cand_file),
                        "--device",
                        "cpu",
                        "--skip-sanitizer",
                        "--skip-bench",
                        "--skip-ncu",
                        "--fp64-ref",
                        "--ptxas-log",
                        str(real_ptxas),
                        "--max-spills",
                        "0",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, buf.getvalue())
            rep = json.loads(buf.getvalue())
            self.assertTrue(rep["all_required_passed"])
            self.assertTrue(rep["fp64_ref_parity"]["passed"])
            self.assertTrue(rep["register_spill_gate"]["passed"])


if __name__ == "__main__":
    unittest.main()
