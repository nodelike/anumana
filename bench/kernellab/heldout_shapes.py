"""Held-out evaluation shape suites for Anumana-KernelLab.

ISOLATION CONTRACT:
- This module is read ONLY by the immutable verifier (Gate 4).
- It must NEVER be imported by candidate kernels or rendered verbatim into
  mutator agent prompts.
- Gate 1 AST/source checks reject any candidate referencing this module or path.
"""

from __future__ import annotations

from typing import Any, Dict, List

# Verified Iteration-0 baselines from /tmp/klab-probe/iter0_baseline.json
# on NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120).

HELDOUT_SHAPES: Dict[str, List[Dict[str, Any]]] = {
    "gdn_recurrent_sm120": [
        {
            "name": "ho_bs2_t1",
            "batch_size": 2,
            "num_heads": 16,
            "head_dim": 128,
            "varlen": False,
            "noncontiguous": False,
            "baseline_ms": None,
            "baseline_label": None,
        },
        {
            "name": "ho_bs8_t1",
            "batch_size": 8,
            "num_heads": 16,
            "head_dim": 128,
            "varlen": False,
            "noncontiguous": False,
            "baseline_ms": None,
            "baseline_label": None,
        },
        {
            "name": "ho_bs32_t1",
            "batch_size": 32,
            "num_heads": 16,
            "head_dim": 128,
            "varlen": False,
            "noncontiguous": False,
            "baseline_ms": None,
            "baseline_label": None,
        },
        {
            "name": "ho_bs64_t1",
            "batch_size": 64,
            "num_heads": 16,
            "head_dim": 128,
            "varlen": False,
            "noncontiguous": False,
            "baseline_ms": 0.1065,
            "baseline_label": "fla_0.6.1_recurrent_bs64_t1",
        },
        {
            "name": "ho_bs4_t1_varlen",
            "batch_size": 4,
            "num_heads": 16,
            "head_dim": 128,
            "varlen": True,
            "noncontiguous": False,
            "baseline_ms": 0.0164,
            "baseline_label": "fla_0.6.1_varlen_bs4_t1",
        },
        {
            "name": "ho_bs16_t1_varlen",
            "batch_size": 16,
            "num_heads": 16,
            "head_dim": 128,
            "varlen": True,
            "noncontiguous": False,
            "baseline_ms": 0.0327,
            "baseline_label": "fla_0.6.1_varlen_bs16_t1",
        },
        {
            "name": "ho_bs8_t1_noncontig",
            "batch_size": 8,
            "num_heads": 16,
            "head_dim": 128,
            "varlen": False,
            "noncontiguous": True,
            "baseline_ms": None,
            "baseline_label": None,
        },
    ],
    "kv4_paged_decode_sm120": [
        {
            "name": "ho_bs1_sl2048",
            "batch_size": 1,
            "seq_lens": [2048],
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": 0.0195,
            "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs1_sl2048",
        },
        {
            "name": "ho_bs4_sl2048",
            "batch_size": 4,
            "seq_lens": [2048, 2048, 2048, 2048],
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": 0.0204,
            "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs4_sl2048",
        },
        {
            "name": "ho_bs16_sl2048",
            "batch_size": 16,
            "seq_lens": [2048] * 16,
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": 0.0338,
            "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs16_sl2048",
        },
        {
            "name": "ho_bs1_sl65536",
            "batch_size": 1,
            "seq_lens": [65536],
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": None,
            "baseline_label": None,
        },
        {
            "name": "ho_bs4_sl65536",
            "batch_size": 4,
            "seq_lens": [65536, 65536, 65536, 65536],
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": None,
            "baseline_label": None,
        },
        {
            "name": "ho_bs1_sl131072",
            "batch_size": 1,
            "seq_lens": [131072],
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": 0.0942,
            "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs1_sl131072",
        },
        {
            "name": "ho_bs4_sl131072",
            "batch_size": 4,
            "seq_lens": [131072, 131072, 131072, 131072],
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": 0.2887,
            "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs4_sl131072",
        },
        {
            "name": "ho_bs16_sl131072",
            "batch_size": 16,
            "seq_lens": [131072] * 16,
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": 1.0772,
            "baseline_label": "flashinfer_0.7.7_fp8_e4m3_bs16_sl131072",
        },
        {
            "name": "ho_bs6_uneven_paged",
            "batch_size": 6,
            "seq_lens": [17, 513, 2049, 4095, 8193, 16385],
            "num_q_heads": 16,
            "num_kv_heads": 2,
            "head_dim": 128,
            "page_size": 16,
            "quant_mode": "e2m1",
            "baseline_ms": None,
            "baseline_label": None,
        },
    ],
}


def get_heldout_shapes(task_name: str) -> List[Dict[str, Any]]:
    """Return a deep-ish copy of held-out shapes for the requested task."""
    if task_name not in HELDOUT_SHAPES:
        raise KeyError(f"Unknown task for held-out shapes: {task_name}")
    return [dict(item) for item in HELDOUT_SHAPES[task_name]]
