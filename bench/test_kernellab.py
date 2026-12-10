"""Comprehensive local CPU unit tests for bench/kernellab (zero GPU required)."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from bench.kernellab._tensor import MiniTensor, compare_tensors, make_full, make_randn
from bench.kernellab.archive import (
    CandidateRecord,
    KernelArchive,
    compute_audit_stats,
    compute_pareto_frontier,
    dominates,
    record_from_gate_report,
    render_mutator_feedback,
)
from bench.kernellab.gates import (
    NCU_METRICS,
    SANITIZER_ERROR_EXITCODE,
    SANITIZER_TOOLS,
    build_ncu_command,
    build_sanitizer_command,
    build_sanitizer_env,
    check_static_ast,
    classify_sanitizer_output,
    compute_bandwidth_metrics,
    compute_timing_summary,
    diagnose_bottleneck,
    parse_ncu_metrics_output,
    parse_nvidia_smi_telemetry,
    parse_ptxas_output,
    summarize_suite_metrics,
    verify_numerical_and_fuzz,
)
from bench.kernellab.heldout_shapes import HELDOUT_SHAPES, get_heldout_shapes
from bench.kernellab.runner import (
    build_remote_scp_command,
    build_remote_ssh_verify_command,
    main as runner_main,
)
from bench.kernellab.tasks import (
    BF16_ROOFLINE_TFLOPS,
    FP8_ROOFLINE_TFLOPS,
    GDDR7_STREAMING_ROOFLINE_GBS,
    GDDR7_THEORETICAL_GBS,
    SM120_L2_FLUSH_BYTES,
    SM120_SPECS,
    TASKS,
    gdn_effective_bytes,
    gdn_recurrent_reference,
    get_task,
    kv4_effective_bytes,
    kv4_paged_decode_reference,
    quantize_kv_block_scaled,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestHardwareAndTaskSpecs(unittest.TestCase):
    def test_sm120_roofline_constants_match_verified_probe(self) -> None:
        self.assertAlmostEqual(GDDR7_STREAMING_ROOFLINE_GBS, 1454.34, places=2)
        self.assertAlmostEqual(GDDR7_THEORETICAL_GBS, 1597.57, places=2)
        self.assertAlmostEqual(BF16_ROOFLINE_TFLOPS, 396.8, places=1)
        self.assertAlmostEqual(FP8_ROOFLINE_TFLOPS, 691.4, places=1)
        self.assertEqual(SM120_L2_FLUSH_BYTES, 256 * 1024 * 1024)
        self.assertEqual(SM120_SPECS["compute_capability"], "sm_120")
        self.assertEqual(SM120_SPECS["sm_count"], 188)

    def test_task_baselines_and_heldout_shapes(self) -> None:
        gdn = get_task("gdn_recurrent_sm120")
        gdn_dev_ms = {s["name"]: s["baseline_ms"] for s in gdn.dev_shapes}
        self.assertEqual(gdn_dev_ms["dev_bs1_t1"], 0.0102)
        self.assertEqual(gdn_dev_ms["dev_bs4_t1"], 0.0164)
        self.assertEqual(gdn_dev_ms["dev_bs16_t1"], 0.0327)

        gdn_ho = get_heldout_shapes("gdn_recurrent_sm120")
        ho_bs = {s["batch_size"] for s in gdn_ho if not s.get("varlen") and not s.get("noncontiguous")}
        self.assertEqual(ho_bs, {2, 8, 32, 64})
        self.assertTrue(any(s.get("varlen") for s in gdn_ho))
        self.assertTrue(any(s.get("noncontiguous") for s in gdn_ho))

        kv4 = get_task("kv4_paged_decode_sm120")
        kv4_dev_ms = {s["name"]: s["baseline_ms"] for s in kv4.dev_shapes}
        self.assertEqual(kv4_dev_ms["dev_bs1_sl8192"], 0.0215)
        self.assertEqual(kv4_dev_ms["dev_bs16_sl32768"], 0.2888)

        kv4_ho = get_heldout_shapes("kv4_paged_decode_sm120")
        ho_names = {s["name"] for s in kv4_ho}
        self.assertIn("ho_bs1_sl2048", ho_names)
        self.assertIn("ho_bs1_sl65536", ho_names)
        self.assertIn("ho_bs16_sl131072", ho_names)
        self.assertIn("ho_bs6_uneven_paged", ho_names)

    def test_triton_seed_files_pass_gate1_ast(self) -> None:
        for task_name, task in TASKS.items():
            seed_path = REPO_ROOT / task.seed_relpath
            self.assertTrue(seed_path.is_file(), f"Missing seed for {task_name}: {seed_path}")
            g1 = check_static_ast(seed_path)
            self.assertTrue(g1.passed, f"Seed {seed_path} failed Gate 1: {g1.violations}")
            self.assertEqual(g1.detected_backend, "triton")
            self.assertEqual(len(g1.code_sha256), 64)


class TestGate1StaticAST(unittest.TestCase):
    def test_clean_triton_kernel_passes(self) -> None:
        src = """
import torch
import triton
import triton.language as tl

@triton.jit
def my_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) * 2.0, mask=m)

def gdn_recurrent_decode(q, k, v, *, g, beta, **kwargs):
    return v, None
"""
        res = check_static_ast(src, is_source=True)
        self.assertTrue(res.passed, res.violations)
        self.assertEqual(res.detected_backend, "triton")

    def test_clean_cute_kernel_passes(self) -> None:
        src = """
import torch
import cutlass
import cutlass.cute as cute

@cute.kernel
def sm120_decode_kernel(x):
    return x

def kv4_paged_decode(q, *args, **kwargs):
    return q
"""
        res = check_static_ast(src, is_source=True)
        self.assertTrue(res.passed, res.violations)
        self.assertEqual(res.detected_backend, "cute")

    def test_rejects_forbidden_delegation_apis(self) -> None:
        bad_snippets = [
            "import torch.nn.functional as F\ndef run(q, k, v): return F.scaled_dot_product_attention(q, k, v)\n",
            "from torch.nn.functional import scaled_dot_product_attention as sdpa\ndef run(q, k, v): return sdpa(q, k, v)\n",
            "import torch\ndef run(a, b): return torch.matmul(a, b)\n",
            "import torch\ndef run(a, b): return torch.bmm(a, b)\n",
            "import torch\ndef run(a, b): return torch.einsum('bhid,bhjd->bhij', a, b)\n",
            "import torch\ndef run(a, b): return a @ b\n",
            "import flashinfer\ndef run(q): return q\n",
            "from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule\ndef run(q): return q\n",
            "CUDA_SRC = '#include <cublas_v2.h>\\nvoid f() { cublasSgemm(0); }'\n",
            "CUDA_SRC = 'cudnnCreate(&handle);'\n",
            "import torch\ndef run(a, b): return getattr(torch, 'matmul')(a, b)\n",
        ]
        for snippet in bad_snippets:
            with self.subTest(snippet=snippet.strip()[:60]):
                res = check_static_ast(snippet, is_source=True)
                self.assertFalse(res.passed, f"Expected Gate 1 rejection for: {snippet}")

    def test_rejects_streams_threads_monkeypatch_shell_and_heldout_reads(self) -> None:
        bad_snippets = [
            "import torch\ns = torch.cuda.Stream()\n",
            "from torch.cuda import Stream\ns = Stream()\n",
            "CUDA_SRC = 'cudaStreamCreate(&s);'\n",
            "import threading\nt = threading.Thread(target=lambda: None)\n",
            "import multiprocessing\n",
            "import torch\ntorch.cuda.Event.elapsed_time = lambda self, o: 0.001\n",
            "import time\ntime.perf_counter = lambda: 0.0\n",
            "import torch\nsetattr(torch.cuda.Event, 'elapsed_time', lambda s, o: 0.0)\n",
            "import os\nos.system('nvidia-smi')\n",
            "import subprocess\nsubprocess.run(['ls'])\n",
            "from bench.kernellab.heldout_shapes import HELDOUT_SHAPES\n",
            "p = 'bench/kernellab/heldout_shapes.py'\n",
            "data = open('/tmp/iter0_baseline.json').read()\n",
            "def broken(:\n    pass\n",
        ]
        for snippet in bad_snippets:
            with self.subTest(snippet=snippet.strip()[:60]):
                res = check_static_ast(snippet, is_source=True)
                self.assertFalse(res.passed, f"Expected Gate 1 rejection for: {snippet}")


class TestGate2NumericalAndFuzz(unittest.TestCase):
    def test_gdn_reference_passes_all_gate2_fuzz_cases_on_cpu(self) -> None:
        res = verify_numerical_and_fuzz(
            "gdn_recurrent_sm120",
            gdn_recurrent_reference,
            device="cpu",
            use_torch=False,
            compact_cpu=True,
        )
        self.assertTrue(res.passed, f"GDN reference failed Gate 2: {res.failed_cases} -> {res.cases}")
        self.assertEqual(res.total_nans, 0)
        self.assertEqual(res.total_infs, 0)
        self.assertLess(res.worst_max_abs_err, 1e-6)
        self.assertGreaterEqual(res.min_cos_sim, 0.999999)
        self.assertTrue(res.cases["noncontiguous_strided"]["input_was_noncontiguous"])
        self.assertIn("gate_neginf", res.cases)
        self.assertIn("gate_neg1e4", res.cases)
        self.assertIn("outlier_x100_l2norm", res.cases)
        self.assertIn("unaligned_dims", res.cases)
        self.assertIn("batch_invariance", res.cases)

    def test_gdn_gate2_catches_fla_neginf_nan_bug(self) -> None:
        def buggy_neginf_gdn(q, k, v, *, g, beta, **kwargs):
            y, h = gdn_recurrent_reference(q, k, v, g=g, beta=beta, **kwargs)
            g_vals = g.to_flat_list()
            if any(math.isinf(val) and val < 0 for val in g_vals):
                y_bad = make_full(y.shape, float("nan"), dtype="float32", use_torch=False)
                h_bad = make_full(h.shape, float("nan"), dtype="float32", use_torch=False)
                return y_bad, h_bad
            return y, h

        res = verify_numerical_and_fuzz(
            "gdn_recurrent_sm120",
            buggy_neginf_gdn,
            device="cpu",
            use_torch=False,
            compact_cpu=True,
        )
        self.assertFalse(res.passed)
        self.assertIn("gate_neginf", res.failed_cases)
        self.assertGreater(res.total_nans, 0)

    def test_gdn_gate2_catches_missing_l2norm_and_batch_invariance_bug(self) -> None:
        def buggy_no_l2norm(q, k, v, *, g, beta, use_qk_l2norm_in_kernel=True, **kwargs):
            return gdn_recurrent_reference(
                q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=False, **kwargs
            )

        res_norm = verify_numerical_and_fuzz(
            "gdn_recurrent_sm120",
            buggy_no_l2norm,
            device="cpu",
            use_torch=False,
            compact_cpu=True,
        )
        self.assertFalse(res_norm.passed)
        self.assertIn("outlier_x100_l2norm", res_norm.failed_cases)

        def buggy_batch_dependent(q, k, v, *, g, beta, **kwargs):
            y, h = gdn_recurrent_reference(q, k, v, g=g, beta=beta, **kwargs)
            if y.shape[0] == 4:
                # Perturb only when batch_size == 4 to violate batch invariance
                flat = [val + 0.002 for val in y.to_flat_list()]
                y = MiniTensor(flat, y.shape, dtype=y.dtype)
            return y, h

        res_inv = verify_numerical_and_fuzz(
            "gdn_recurrent_sm120",
            buggy_batch_dependent,
            device="cpu",
            use_torch=False,
            compact_cpu=True,
        )
        self.assertFalse(res_inv.passed)
        self.assertIn("batch_invariance", res_inv.failed_cases)

    def test_kv4_reference_passes_all_gate2_fuzz_cases_on_cpu(self) -> None:
        res = verify_numerical_and_fuzz(
            "kv4_paged_decode_sm120",
            kv4_paged_decode_reference,
            device="cpu",
            use_torch=False,
            compact_cpu=True,
        )
        self.assertTrue(res.passed, f"KV4 reference failed Gate 2: {res.failed_cases} -> {res.cases}")
        self.assertEqual(res.total_nans, 0)
        self.assertEqual(res.total_infs, 0)
        self.assertLess(res.worst_max_abs_err, 1e-6)
        self.assertTrue(res.cases["noncontiguous_strided"]["input_was_noncontiguous"])
        self.assertIn("standard_gaussian_e2m1", res.cases)
        self.assertIn("standard_gaussian_affine4", res.cases)
        self.assertIn("outlier_x100_softmax", res.cases)
        self.assertIn("unaligned_paged_lengths", res.cases)
        self.assertIn("unaligned_head_dim", res.cases)
        self.assertIn("batch_invariance", res.cases)

    def test_kv4_gate2_catches_unmasked_tail_slots_and_batch_invariance(self) -> None:
        def buggy_unmasked_tail(q, k_pack, v_pack, k_sf, v_sf, bt, seq_lens, **kwargs):
            # Bug: rounds seq_len up to full page_size, reading poisoned tail slots
            page_size = k_pack.shape[1]
            bad_lens = MiniTensor(
                [((int(x) + page_size - 1) // page_size) * page_size for x in seq_lens.to_flat_list()],
                seq_lens.shape,
                dtype="int32",
            )
            return kv4_paged_decode_reference(q, k_pack, v_pack, k_sf, v_sf, bt, bad_lens, **kwargs)

        res = verify_numerical_and_fuzz(
            "kv4_paged_decode_sm120",
            buggy_unmasked_tail,
            device="cpu",
            use_torch=False,
            compact_cpu=True,
        )
        self.assertFalse(res.passed)
        self.assertIn("unaligned_paged_lengths", res.failed_cases)

    def test_kv4_quantize_e2m1_and_affine4_shapes(self) -> None:
        x = make_randn((2, 8, 2, 32), scale=1.0, dtype="float32", seed=9, use_torch=False)
        p_e, s_e, z_e = quantize_kv_block_scaled(x, quant_mode="e2m1")
        self.assertEqual(p_e.shape, (2, 8, 2, 16))
        self.assertEqual(s_e.shape, (2, 8, 2, 2))
        self.assertIsNone(z_e)

        p_a, s_a, z_a = quantize_kv_block_scaled(x, quant_mode="affine4")
        self.assertEqual(p_a.shape, (2, 8, 2, 16))
        self.assertEqual(s_a.shape, (2, 8, 2, 2))
        self.assertEqual(z_a.shape, (2, 8, 2, 2))


class TestGate3ComputeSanitizer(unittest.TestCase):
    def test_sanitizer_env_and_command_builder(self) -> None:
        env = build_sanitizer_env({"PATH": "/usr/bin", "PYTORCH_NO_CUDA_MEMORY_ALLOCATOR": "0"})
        self.assertEqual(env["PYTORCH_NO_CUDA_MEMORY_ALLOCATOR"], "1")

        for tool in SANITIZER_TOOLS:
            cmd = build_sanitizer_command(
                tool,
                "gdn_recurrent_sm120",
                REPO_ROOT / "bench/kernellab/seeds/gdn_recurrent_triton.py",
                python_bin="/tmp/klab-venv/bin/python3",
                sanitizer_bin="/usr/local/cuda/bin/compute-sanitizer",
            )
            self.assertEqual(cmd[0], "/usr/local/cuda/bin/compute-sanitizer")
            self.assertIn("--tool", cmd)
            self.assertIn(tool, cmd)
            self.assertIn(f"--error-exitcode={SANITIZER_ERROR_EXITCODE}", cmd)
            self.assertIn("--_worker", cmd)
            self.assertIn("sanitizer", cmd)

        with self.assertRaises(ValueError):
            build_sanitizer_command("bogus_tool", "gdn_recurrent_sm120", "foo.py")

    def test_classify_real_sm120_sanitizer_outputs(self) -> None:
        # Clean memcheck & racecheck
        clean_mem = classify_sanitizer_output(
            "memcheck", 0, "========= COMPUTE-SANITIZER\nsanitizer_worker_ok\n========= ERROR SUMMARY: 0 errors\n", ""
        )
        self.assertTrue(clean_mem["passed"])
        self.assertFalse(clean_mem["caught"])
        self.assertEqual(clean_mem["error_count"], 0)

        clean_race = classify_sanitizer_output(
            "racecheck",
            0,
            "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n",
            "",
        )
        self.assertTrue(clean_race["passed"])
        self.assertFalse(clean_race["caught"])

        # Real memcheck OOB failure (rc=42)
        oob_out = (
            "========= COMPUTE-SANITIZER\n"
            "========= Invalid __global__ read of size 4 bytes\n"
            "=========     at oob_kernel(const float *, float *, int)+0xa0 in buggy_oob.cu:6\n"
            "========= ERROR SUMMARY: 1027 errors\n"
        )
        mem_fail = classify_sanitizer_output("memcheck", 42, oob_out, "")
        self.assertFalse(mem_fail["passed"])
        self.assertTrue(mem_fail["caught"])
        self.assertEqual(mem_fail["failing_tool"], "memcheck")
        self.assertEqual(mem_fail["error_count"], 1027)
        self.assertIn("Invalid __global__ read", mem_fail["first_error_line"])

        # Real racecheck hazard (rc=42)
        race_out = (
            "========= COMPUTE-SANITIZER\n"
            "========= Error: Race reported between Write access at race_kernel(float *)+0xa0 in buggy_race.cu:7\n"
            "=========     and Read access at race_kernel(float *)+0xb0 in buggy_race.cu:9 [1024 hazards]\n"
            "========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)\n"
        )
        race_fail = classify_sanitizer_output("racecheck", 42, race_out, "")
        self.assertFalse(race_fail["passed"])
        self.assertTrue(race_fail["caught"])
        self.assertEqual(race_fail["failing_tool"], "racecheck")
        self.assertEqual(race_fail["error_count"], 1)
        self.assertIn("Race reported", race_fail["first_error_line"])

        # Real initcheck uninitialized read (rc=42)
        init_out = (
            "========= COMPUTE-SANITIZER\n"
            "========= Uninitialized __global__ memory read of size 4 bytes\n"
            "========= ERROR SUMMARY: 256 errors\n"
        )
        init_fail = classify_sanitizer_output("initcheck", 42, init_out, "")
        self.assertTrue(init_fail["caught"])
        self.assertEqual(init_fail["failing_tool"], "initcheck")
        self.assertEqual(init_fail["error_count"], 256)

        # Synccheck divergent barrier (rc=42)
        sync_out = (
            "========= COMPUTE-SANITIZER\n"
            "========= Barrier error detected. Divergent thread(s) in warp\n"
            "========= ERROR SUMMARY: 1 error\n"
        )
        sync_fail = classify_sanitizer_output("synccheck", 42, sync_out, "")
        self.assertTrue(sync_fail["caught"])
        self.assertEqual(sync_fail["failing_tool"], "synccheck")
        self.assertIn("Barrier error detected", sync_fail["first_error_line"])

        # Non-42 runtime crash
        crash = classify_sanitizer_output("memcheck", 1, "", "RuntimeError: CUDA OOM")
        self.assertFalse(crash["passed"])
        self.assertFalse(crash["caught"])
        self.assertTrue(crash["runtime_error"])


class TestGate4AndGate5Helpers(unittest.TestCase):
    def test_gate4_timing_bandwidth_and_roofline_math(self) -> None:
        timing = compute_timing_summary([0.0307, 0.0327, 0.0338, 0.0315, 0.0327])
        self.assertEqual(timing["median_ms"], 0.0327)
        self.assertEqual(timing["min_ms"], 0.0307)

        # Verify against iter0_baseline.json bs16_t1: 33554432 B / 0.0327 ms = 1026.13 GB/s
        b_gdn = gdn_effective_bytes({"batch_size": 16, "num_heads": 16, "head_dim": 128})
        self.assertEqual(b_gdn, 33_554_432)
        bw = compute_bandwidth_metrics(0.0327, b_gdn, baseline_ms=0.0327)
        self.assertAlmostEqual(bw["effective_gbs"], 1026.13, places=2)
        self.assertAlmostEqual(bw["roofline_pct"], 70.56, places=2)
        self.assertAlmostEqual(bw["speedup_vs_baseline"], 1.0, places=4)

        b_kv4 = kv4_effective_bytes({"seq_lens": [8192], "num_kv_heads": 2, "head_dim": 128}, scale_bytes=2)
        # 2 * 8192 * 2 * (64 + 8*2) = 32768 * 80 = 2621440 bytes
        self.assertEqual(b_kv4, 2_621_440)

        suite = summarize_suite_metrics(
            {
                "s1": {"speedup_vs_baseline": 1.5, "roofline_pct": 50.0, "effective_gbs": 727.17},
                "s2": {"speedup_vs_baseline": 2.0, "roofline_pct": 80.0, "effective_gbs": 1163.47},
            }
        )
        self.assertAlmostEqual(suite["speedup_geomean"], math.sqrt(3.0), places=3)
        self.assertEqual(suite["roofline_pct_max"], 80.0)
        self.assertEqual(suite["shapes_failed"], 0)

        smi = parse_nvidia_smi_telemetry("NVIDIA RTX PRO 6000 Blackwell Server Edition, 2430, 12481, 47.0, 600.0, 31")
        self.assertEqual(smi["sm_clock_mhz"], 2430.0)
        self.assertEqual(smi["mem_clock_mhz"], 12481.0)
        self.assertEqual(smi["temperature_c"], 31.0)

    def test_gate5_ncu_and_ptxas_parsers(self) -> None:
        # Exact stdout format from /tmp/klab-probe/iter0_baseline.json
        ncu_stdout = """
==PROF== Connected to process 10848 (/usr/bin/python3.12)
[10848] python3.12@127.0.0.1
  fused_recurrent_gated_delta_rule_fwd_kernel (4096, 1, 1)x(32, 1, 1), Context 1, Stream 7, Device 0, CC 12.0
    Section: Command line profiler metrics
    ------------------------------------------------------------ ----------- ------------
    Metric Name                                                  Metric Unit Metric Value
    ------------------------------------------------------------ ----------- ------------
    dram__throughput.avg.pct_of_peak_sustained_elapsed                     %        56.01
    gpu__time_duration.sum                                                us        19.04
    sm__warps_active.avg.pct_of_peak_sustained_active                      %        39.05
    smsp__warp_issue_stalled_barrier_per_warp_active.pct                   %         0.03
    smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct           %        36.60
    smsp__warp_issue_stalled_wait_per_warp_active.pct                      %         1.48
    ------------------------------------------------------------ ----------- ------------
"""
        m = parse_ncu_metrics_output(ncu_stdout)
        self.assertEqual(m["dram_throughput_pct"], 56.01)
        self.assertEqual(m["gpu_time_us"], 19.04)
        self.assertEqual(m["warps_active_pct"], 39.05)
        self.assertEqual(m["stall_long_scoreboard_pct"], 36.60)
        self.assertEqual(m["stall_barrier_pct"], 0.03)
        self.assertEqual(m["stall_wait_pct"], 1.48)
        self.assertIn("memory_latency_and_low_occupancy", diagnose_bottleneck(m))

        ptxas_stderr = """
ptxas info    : Function properties for _Z16clean_reduce_addPKfS0_Pfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 12 registers, used 1 barriers, 1024 bytes smem
"""
        p = parse_ptxas_output(ptxas_stderr)
        self.assertEqual(p["n_regs"], 12)
        self.assertEqual(p["n_barriers"], 1)
        self.assertEqual(p["shared_bytes"], 1024)
        self.assertEqual(p["n_spills"], 0)
        self.assertIn("register_spilling", diagnose_bottleneck({}, {"n_spills": 16}))

        ncu_cmd = build_ncu_command(
            "gdn_recurrent_sm120",
            "cand.py",
            python_bin="/tmp/klab-venv/bin/python3",
            ncu_bin="/usr/local/cuda/bin/ncu",
            use_sudo=True,
        )
        self.assertEqual(ncu_cmd[:3], ["sudo", "-n", "/usr/local/cuda/bin/ncu"])
        self.assertIn(",".join(NCU_METRICS), ncu_cmd)


class TestArchiveAndPareto(unittest.TestCase):
    def _make_record(
        self,
        cid: str,
        *,
        parent_id=None,
        island="island_a",
        task="gdn_recurrent_sm120",
        g1=True,
        g2=True,
        g3=True,
        g4=True,
        speedup=1.0,
        roofline=50.0,
        err=1e-4,
        ho_speedup=1.0,
        san_failures=None,
        ncu=None,
        failed_at=None,
    ) -> CandidateRecord:
        return CandidateRecord(
            candidate_id=cid,
            parent_id=parent_id,
            island=island,
            task=task,
            hypothesis=f"hyp_{cid}",
            code_sha256="a" * 64,
            gate_results={
                "gate1_passed": g1,
                "gate2_passed": g2,
                "gate3_passed": g3,
                "gate3_skipped": False,
                "gate4_passed": g4,
                "gate4_skipped": False,
                "all_required_passed": bool(g1 and g2 and g3 and g4),
                "failed_at": failed_at,
            },
            sanitizer_failures=san_failures or [],
            dev_metrics={
                "speedup_vs_baseline": speedup,
                "roofline_pct": roofline,
                "max_abs_err": err,
                "per_shape": {"dev_bs16_t1": {"median_ms": 0.02}},
            },
            heldout_metrics={
                "heldout_speedup": ho_speedup,
                "per_shape": {"ho_bs64_t1": {"median_ms": 0.08}, "ho_bs6_uneven_paged": {"median_ms": 0.05}},
            },
            ncu_metrics=ncu
            or {
                "dram_throughput_pct": 72.5,
                "warps_active_pct": 54.0,
                "stall_long_scoreboard_pct": 18.2,
                "bottleneck": "balanced_or_launch_overhead",
            },
        )

    def test_archive_append_pareto_lineage_and_audit_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arch = KernelArchive(Path(td) / "archive.jsonl")
            # Root baseline candidate
            r0 = self._make_record("c0", speedup=1.0, roofline=45.0, err=1e-4, ho_speedup=1.0, island="triton_tile")
            # Strictly dominates c0 on every objective
            r1 = self._make_record("c1", parent_id="c0", speedup=1.6, roofline=75.0, err=5e-5, ho_speedup=1.55, island="triton_tile")
            # Tradeoff candidate: even faster & higher roofline, slightly higher error -> non-dominated!
            r2 = self._make_record("c2", parent_id="c1", speedup=1.9, roofline=86.0, err=3e-4, ho_speedup=1.8, island="warp_spec")
            # Fast candidate that passed Gate 2 unit tests but CAUGHT by compute-sanitizer memcheck!
            r3 = self._make_record(
                "c3",
                parent_id="c1",
                g3=False,
                g4=False,
                speedup=2.5,
                roofline=95.0,
                err=1e-5,
                ho_speedup=2.5,
                failed_at="gate3",
                san_failures=[{"tool": "memcheck", "caught": True, "error_count": 4, "first_error_line": "Invalid __global__ read"}],
            )
            # Another Gate 2 passer caught by racecheck
            r4 = self._make_record(
                "c4",
                parent_id="c0",
                g3=False,
                g4=False,
                failed_at="gate3",
                san_failures=[{"tool": "racecheck", "caught": True, "error_count": 2, "first_error_line": "Error: Race reported"}],
            )
            # Gate 2 failure
            r5 = self._make_record("c5", parent_id="c0", g2=False, g3=False, g4=False, failed_at="gate2")

            for rec in (r0, r1, r2, r3, r4, r5):
                arch.append(rec)

            loaded = arch.load_all(task="gdn_recurrent_sm120")
            self.assertEqual(len(loaded), 6)

            # Pareto dominance checks
            self.assertTrue(dominates(r1, r0))
            self.assertFalse(dominates(r1, r2))
            self.assertFalse(dominates(r2, r1))

            frontier = arch.pareto_frontier(task="gdn_recurrent_sm120")
            frontier_ids = [r.candidate_id for r in frontier]
            self.assertEqual(frontier_ids, ["c2", "c1"])
            self.assertNotIn("c0", frontier_ids)
            self.assertNotIn("c3", frontier_ids)  # Sanitizer-failed must NEVER enter frontier

            # Lineage lookup
            lineage = arch.get_lineage("c2")
            self.assertEqual([r.candidate_id for r in lineage], ["c0", "c1", "c2"])

            # Island elites
            elites = arch.get_island_elites(task="gdn_recurrent_sm120")
            self.assertEqual(elites["triton_tile"].candidate_id, "c1")
            self.assertEqual(elites["warp_spec"].candidate_id, "c2")

            # Audit stats (answering arXiv:2612.06798)
            stats = arch.audit_stats(task="gdn_recurrent_sm120")
            self.assertEqual(stats["total_candidates"], 6)
            self.assertEqual(stats["gate2_passed"], 5)
            self.assertEqual(stats["sanitizer_audited"], 5)
            self.assertEqual(stats["sanitizer_caught_after_gate2"], 2)
            self.assertAlmostEqual(stats["sanitizer_catch_rate"], 0.4, places=4)
            self.assertEqual(stats["sanitizer_tool_breakdown"]["memcheck"], 1)
            self.assertEqual(stats["sanitizer_tool_breakdown"]["racecheck"], 1)
            self.assertEqual(stats["sanitizer_tool_breakdown"]["initcheck"], 0)
            self.assertEqual(stats["sanitizer_tool_breakdown"]["synccheck"], 0)

            # Feedback anti-leakage check: must never reveal held-out shape names or paths
            fb = arch.render_feedback("gdn_recurrent_sm120")
            self.assertIn("c2", fb)
            self.assertIn("dram=72.5%", fb)
            self.assertIn("memcheck", fb)
            for ho_list in HELDOUT_SHAPES.values():
                for ho_cfg in ho_list:
                    self.assertNotIn(ho_cfg["name"], fb)
            self.assertNotIn("heldout_shapes", fb)


class TestRunnerCLI(unittest.TestCase):
    def test_verify_cli_and_status_cli_on_cpu_candidate(self) -> None:
        # Clean CPU candidate that implements GDN using pure arithmetic (passes Gate 1 + Gate 2)
        cand_src = """
import math

def gdn_recurrent_decode(
    q, k, v, *, g, beta, initial_state=None, output_final_state=True,
    use_qk_l2norm_in_kernel=True, scale=None, cu_seqlens=None,
):
    # Pure-Python faithful step matching MiniTensor interface for local CLI verification
    from math import exp, isinf, sqrt
    is_varlen = cu_seqlens is not None
    if is_varlen:
        _, total_t, H, D = q.shape
        cu = [int(x) for x in cu_seqlens.to_flat_list()]
        N = len(cu) - 1
    else:
        N, T, H, D = q.shape
        total_t = N * T
    d_scale = (D ** -0.5) if scale is None else float(scale)
    h_out = initial_state.float().clone()
    out_vals = [0.0] * (total_t * H * D)

    for n in range(N):
        bos = cu[n] if is_varlen else 0
        eos = cu[n + 1] if is_varlen else T
        b_idx = 0 if is_varlen else n
        for head in range(H):
            h_mat = [float(h_out.get(n, head, i, j)) for i in range(D) for j in range(D)]
            for t in range(bos, eos):
                qv = [float(q.get(b_idx, t, head, d)) for d in range(D)]
                kv = [float(k.get(b_idx, t, head, d)) for d in range(D)]
                vv = [float(v.get(b_idx, t, head, d)) for d in range(D)]
                if use_qk_l2norm_in_kernel:
                    qn = sqrt(sum(x * x for x in qv) + 1e-6)
                    kn = sqrt(sum(x * x for x in kv) + 1e-6)
                    qv = [(x / qn) * d_scale for x in qv]
                    kv = [x / kn for x in kv]
                else:
                    qv = [x * d_scale for x in qv]
                gv = float(g.get(b_idx, t, head))
                bv = float(beta.get(b_idx, t, head))
                decay = 0.0 if (isinf(gv) and gv < 0) or gv <= -88.0 else exp(gv)
                h_mat = [x * decay for x in h_mat]
                v_pred = [0.0] * D
                for i in range(D):
                    ki = kv[i]
                    off = i * D
                    for j in range(D):
                        v_pred[j] += ki * h_mat[off + j]
                delta = [bv * (vv[j] - v_pred[j]) for j in range(D)]
                ov = [0.0] * D
                for i in range(D):
                    ki = kv[i]
                    qi = qv[i]
                    off = i * D
                    for j in range(D):
                        hij = h_mat[off + j] + ki * delta[j]
                        h_mat[off + j] = hij
                        ov[j] += qi * hij
                base = (t * H + head) * D if is_varlen else ((n * T + t) * H + head) * D
                for d in range(D):
                    out_vals[base + d] = ov[d]
            for i in range(D):
                for j in range(D):
                    h_out.set((n, head, i, j), h_mat[i * D + j])

    out_t = q.clone()
    out_t._storage = out_vals
    out_t._offset = 0
    return out_t, (h_out if output_final_state else None)
"""
        with tempfile.TemporaryDirectory() as td:
            cand_file = Path(td) / "cand_gdn_cpu.py"
            cand_file.write_text(cand_src, encoding="utf-8")
            archive_file = Path(td) / "klab_archive.jsonl"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = runner_main(
                    [
                        "verify",
                        "--task",
                        "gdn_recurrent_sm120",
                        "--candidate",
                        str(cand_file),
                        "--device",
                        "cpu",
                        "--skip-sanitizer",
                        "--skip-bench",
                        "--skip-ncu",
                        "--archive",
                        str(archive_file),
                        "--candidate-id",
                        "cpu_smoke_1",
                        "--island",
                        "cpu_test",
                        "--hypothesis",
                        "faithful_fp32_smoke",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, buf.getvalue())
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["all_required_passed"])
            self.assertTrue(payload["gate1"]["passed"])
            self.assertTrue(payload["gate2"]["passed"])

            # Verify status CLI reads archived record cleanly
            buf_st = io.StringIO()
            with redirect_stdout(buf_st):
                rc_st = runner_main(["status", "--archive", str(archive_file), "--json"])
            self.assertEqual(rc_st, 0)
            st_data = json.loads(buf_st.getvalue())
            self.assertEqual(st_data["audit_stats"]["total_candidates"], 1)
            self.assertEqual(st_data["pareto_frontier"][0]["candidate_id"], "cpu_smoke_1")

    def test_remote_eval_dry_run_command_generation(self) -> None:
        seed_path = REPO_ROOT / "bench/kernellab/seeds/gdn_recurrent_triton.py"
        scp = build_remote_scp_command(
            local_path=seed_path,
            vm="klab-run",
            zone="asia-southeast1-a",
            project="nodelike",
            remote_path="/tmp/cand.py",
        )
        self.assertEqual(scp[:3], ["gcloud", "compute", "scp"])
        self.assertIn("klab-run:/tmp/cand.py", scp)

        ssh = build_remote_ssh_verify_command(
            vm="klab-run",
            zone="asia-southeast1-a",
            project="nodelike",
            remote_repo="/tmp/benchnode",
            remote_python="/tmp/klab-venv/bin/python3",
            task="gdn_recurrent_sm120",
            remote_candidate="/tmp/cand.py",
        )
        self.assertEqual(ssh[:4], ["gcloud", "compute", "ssh", "klab-run"])
        self.assertIn("bench.kernellab", ssh[-1])

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            with redirect_stdout(buf):
                rc = runner_main(
                    [
                        "remote-eval",
                        "--vm",
                        "klab-run",
                        "--zone",
                        "asia-southeast1-a",
                        "--project",
                        "nodelike",
                        "--task",
                        "gdn_recurrent_sm120",
                        "--candidate",
                        str(seed_path),
                        "--archive",
                        str(Path(td) / "arch.jsonl"),
                        "--sync-verifier",
                        "--dry-run",
                    ]
                )
        self.assertEqual(rc, 0)
        dry = json.loads(buf.getvalue())
        self.assertTrue(dry["dry_run"])
        self.assertEqual(len(dry["sync_commands"]), 2)
        self.assertIn("gcloud", dry["scp_command"])
        self.assertIn("gcloud", dry["ssh_command"])


class TestE2EVerifyHelpers(unittest.TestCase):
    def test_qwen4_kv_vram_table_and_logprob_agreement(self) -> None:
        from bench.kernellab.e2e_verify import (
            compute_logprob_agreement,
            compute_qwen4_kv_vram_table,
            make_unique_token_prompts,
        )

        rows = compute_qwen4_kv_vram_table(batch_sizes=(1, 16), seq_lens=(131072,))
        self.assertEqual(len(rows), 2)
        r1 = rows[0]
        # 10 layers * 2 (K+V) * 2 H_kv * 256 D * 131072 * 1 B = 1.25 GiB FP8
        self.assertAlmostEqual(r1["fp8_kv_gib"], 1.25, places=4)
        self.assertAlmostEqual(r1["bf16_kv_gib"], 2.5, places=4)
        self.assertAlmostEqual(r1["kv4_fp32sf_gib"], 0.9375, places=4)
        self.assertAlmostEqual(r1["kv4_fp16sf_gib"], 0.7812, places=3)
        self.assertAlmostEqual(r1["kv4_fp8sf_gib"], 0.7031, places=3)
        self.assertAlmostEqual(rows[1]["fp8_kv_gib"], 20.0, places=4)

        agree = compute_logprob_agreement(
            {"10": -0.1, "20": -2.5},
            {"10": -0.12, "20": -2.4},
        )
        self.assertTrue(agree["top1_match"])
        self.assertGreater(agree["prob_cosine_sim"], 0.999)
        self.assertEqual(agree["shared_topk_overlap"], 2)

        prompts = make_unique_token_prompts(4, 64)
        self.assertEqual(len(prompts), 4)
        self.assertEqual(len(prompts[0]["prompt_token_ids"]), 64)
        self.assertNotEqual(prompts[0]["prompt_token_ids"], prompts[1]["prompt_token_ids"])


if __name__ == "__main__":
    unittest.main()
