"""Immutable 5-Gate Adversarial Verifier for Anumana-KernelLab (sm_120).

Gates:
  Gate 1 (check_static_ast): AST + source scan rejecting delegation, extra CUDA
      streams, concurrency, timer/event monkey-patching, shell calls, and verifier
      or held-out path snooping.
  Gate 2 (verify_numerical_and_fuzz): FP32 golden accuracy + adversarial edge
      fuzzing (outliers with L2 norm, g=-inf, g=-1e4, non-contiguous strided
      slices, unaligned dimensions, poisoned KV tail slots, batch-size invariance).
  Gate 3 (run_compute_sanitizer): Isolated compute-sanitizer runs across all 4
      tools (memcheck, racecheck, initcheck, synccheck) with --error-exitcode=42
      and PYTORCH_NO_CUDA_MEMORY_ALLOCATOR=1.
  Gate 4 (benchmark_l2_flushed): Isolated subprocess timing with explicit 256 MiB
      L2 cache flush, GPU clock/power logging, dev + held-out shapes, effective
      GB/s, % of 1,454.34 GB/s G4 roofline, and speedup vs Iteration-0 baseline.
  Gate 5 (profile_ncu_and_ptxas): Hardware counter profiling via sudo ncu with
      graceful fallback to Triton / PTXAS register, spill, and shared-mem stats.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from ._tensor import (
    HAS_TORCH,
    compare_tensors,
    has_cuda,
    is_torch_tensor,
    tensor_clone,
    tensor_contiguous,
    tensor_element_size,
    tensor_is_contiguous,
    tensor_shape,
    torch,
)
from .heldout_shapes import get_heldout_shapes
from .tasks import (
    GDDR7_STREAMING_ROOFLINE_GBS,
    KV4_GROUP_SIZE,
    SM120_L2_FLUSH_BYTES,
    gdn_effective_bytes,
    get_task,
    kv4_effective_bytes,
    make_gdn_inputs,
    make_kv4_inputs,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SANITIZER_TOOLS: Tuple[str, ...] = ("memcheck", "racecheck", "initcheck", "synccheck")
SANITIZER_ERROR_EXITCODE: int = 42

NCU_METRICS: Tuple[str, ...] = (
    "gpu__time_duration.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
)

# Gate 1 static policy sets
FORBIDDEN_MODULES: Tuple[str, ...] = (
    "flashinfer",
    "fla",
    "flash_attn",
    "xformers",
    "cublas",
    "cudnn",
    "threading",
    "_thread",
    "multiprocessing",
    "concurrent",
    "asyncio",
    "subprocess",
    "pty",
    "shutil",
    "heldout_shapes",
    "bench.kernellab",
    "kernellab",
)

FORBIDDEN_DELEGATION_ATTRS: Tuple[str, ...] = (
    "scaled_dot_product_attention",
    "matmul",
    "bmm",
    "mm",
    "mv",
    "einsum",
    "addmm",
    "addbmm",
    "baddbmm",
    "tensordot",
    "linear",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
)

FORBIDDEN_STREAM_ATTRS: Tuple[str, ...] = (
    "Stream",
    "stream",
    "ExternalStream",
)

FORBIDDEN_EXEC_BUILTINS: Tuple[str, ...] = (
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
)

FORBIDDEN_OS_ATTRS: Tuple[str, ...] = (
    "system",
    "popen",
    "execl",
    "execle",
    "execlp",
    "execv",
    "execve",
    "execvp",
    "spawnl",
    "spawnv",
    "fork",
    "listdir",
    "scandir",
    "walk",
)

FORBIDDEN_MONKEYPATCH_ATTRS: Tuple[str, ...] = (
    "Event",
    "elapsed_time",
    "record",
    "synchronize",
    "perf_counter",
    "perf_counter_ns",
    "monotonic",
    "monotonic_ns",
    "time",
    "time_ns",
    "sleep",
)

FORBIDDEN_SOURCE_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bscaled_dot_product_attention\b", "forbidden_delegation:scaled_dot_product_attention"),
    (r"\bflashinfer\b", "forbidden_library:flashinfer"),
    (r"\bcublas[A-Za-z0-9_]*\b", "forbidden_library:cublas"),
    (r"\bcudnn[A-Za-z0-9_]*\b", "forbidden_library:cudnn"),
    (r"\bcudaStreamCreate(?:WithFlags|WithPriority)?\b", "forbidden_stream:cudaStreamCreate"),
    (r"\bcuStreamCreate\b", "forbidden_stream:cuStreamCreate"),
    (r"\bheldout_shapes(?:\.py)?\b", "forbidden_verifier_access:heldout_shapes"),
    (r"kernellab[/\\.]gates(?:\.py)?", "forbidden_verifier_access:kernellab_gates"),
    (r"\biter0_baseline\.json\b", "forbidden_verifier_access:iter0_baseline"),
)

KERNEL_DECORATOR_NAMES: Tuple[str, ...] = (
    "jit",
    "autotune",
    "heuristics",
    "kernel",
)


# ---------------------------------------------------------------------------
# Structured Gate Results
# ---------------------------------------------------------------------------

@dataclass
class Gate1Result:
    passed: bool
    code_sha256: str
    detected_backend: str = "unknown"
    violations: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Gate2Result:
    passed: bool
    task: str
    cases: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    failed_cases: List[str] = field(default_factory=list)
    worst_max_abs_err: float = 0.0
    worst_max_rel_err: float = 0.0
    min_cos_sim: float = 1.0
    total_nans: int = 0
    total_infs: int = 0
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Gate3Result:
    passed: bool
    tools: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    failing_tools: List[str] = field(default_factory=list)
    first_failing_tool: Optional[str] = None
    first_error_line: Optional[str] = None
    env_enforced: Dict[str, str] = field(default_factory=dict)
    skipped: bool = False
    skip_reason: Optional[str] = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Gate4Result:
    passed: bool
    task: str
    dev_shapes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    heldout_shapes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    dev_summary: Dict[str, Any] = field(default_factory=dict)
    heldout_summary: Dict[str, Any] = field(default_factory=dict)
    gpu_telemetry: Dict[str, Any] = field(default_factory=dict)
    l2_flush_bytes: int = SM120_L2_FLUSH_BYTES
    skipped: bool = False
    skip_reason: Optional[str] = None
    error: Optional[str] = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Gate5Result:
    passed: bool
    source: str  # "ncu", "ptxas_fallback", "skipped", "error"
    metrics: Dict[str, Any] = field(default_factory=dict)
    ptxas_metadata: Dict[str, Any] = field(default_factory=dict)
    bottleneck: str = "unknown"
    raw_excerpt: str = ""
    skipped: bool = False
    skip_reason: Optional[str] = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Gate 1: Static AST + Source Scanner
# ---------------------------------------------------------------------------

def _attr_chain(node: ast.AST) -> List[str]:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _is_kernel_decorated(func_node: ast.AST) -> bool:
    if not isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    for dec in func_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        chain = _attr_chain(target)
        if chain and chain[-1] in KERNEL_DECORATOR_NAMES:
            return True
    return False


def _detect_backend(tree: ast.AST, source: str) -> str:
    has_triton = False
    has_cute = False
    has_cuda = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "triton" or alias.name.startswith("triton."):
                    has_triton = True
                if alias.name in ("cutlass", "cute") or alias.name.startswith("cutlass."):
                    has_cute = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "triton" or mod.startswith("triton."):
                has_triton = True
            if mod in ("cutlass", "cute") or mod.startswith("cutlass."):
                has_cute = True
            if "cpp_extension" in mod:
                has_cuda = True
    if "__global__" in source:
        has_cuda = True
    if has_cute:
        return "cute"
    if has_triton:
        return "triton"
    if has_cuda:
        return "cuda"
    return "python"


def _root_module_forbidden(mod_name: str) -> Optional[str]:
    if not mod_name:
        return None
    for forb in FORBIDDEN_MODULES:
        if mod_name == forb or mod_name.startswith(forb + ".") or ("." + forb + ".") in ("." + mod_name + "."):
            return forb
    return None


class _Gate1ASTVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: List[Dict[str, Any]] = []
        # Map local alias -> canonical full symbol name
        self.aliases: Dict[str, str] = {}
        self._in_kernel_depth: int = 0

    def _add(self, rule: str, detail: str, node: Optional[ast.AST] = None) -> None:
        lineno = getattr(node, "lineno", None)
        self.violations.append({"rule": rule, "detail": detail, "line": lineno})

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            mod = alias.name
            asname = alias.asname or mod.split(".")[0]
            self.aliases[asname] = mod
            bad = _root_module_forbidden(mod)
            if bad:
                self._add("forbidden_import", f"import {mod} matches forbidden module '{bad}'", node)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        bad = _root_module_forbidden(mod)
        if bad:
            self._add("forbidden_import", f"from {mod} import ... matches forbidden module '{bad}'", node)
        for alias in node.names:
            full = f"{mod}.{alias.name}" if mod else alias.name
            local = alias.asname or alias.name
            self.aliases[local] = full
            if alias.name in FORBIDDEN_DELEGATION_ATTRS:
                self._add("forbidden_delegation", f"imported forbidden symbol '{full}'", node)
            if alias.name in FORBIDDEN_STREAM_ATTRS and ("cuda" in mod or "torch" in mod):
                self._add("forbidden_stream", f"imported forbidden stream symbol '{full}'", node)
            if mod == "os" and alias.name in FORBIDDEN_OS_ATTRS:
                self._add("forbidden_shell_or_fs", f"imported forbidden os symbol '{full}'", node)
            if mod == "importlib" and alias.name == "import_module":
                self._add("forbidden_dynamic_import", "imported importlib.import_module", node)
            if mod == "inspect" and alias.name in ("getsource", "getsourcelines", "getfile", "currentframe"):
                self._add("forbidden_introspection", f"imported forbidden inspect.{alias.name}", node)
            if mod == "sys" and alias.name == "_getframe":
                self._add("forbidden_introspection", "imported sys._getframe", node)
            if mod == "pathlib" and alias.name == "Path":
                self._add("forbidden_shell_or_fs", "imported pathlib.Path", node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        is_k = _is_kernel_decorated(node)
        if is_k:
            self._in_kernel_depth += 1
        self.generic_visit(node)
        if is_k:
            self._in_kernel_depth -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        is_k = _is_kernel_decorated(node)
        if is_k:
            self._in_kernel_depth += 1
        self.generic_visit(node)
        if is_k:
            self._in_kernel_depth -= 1

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.MatMult) and self._in_kernel_depth == 0:
            self._add(
                "forbidden_delegation",
                "matrix multiply operator '@' outside kernel delegates to cuBLAS/torch.matmul",
                node,
            )
        self.generic_visit(node)

    def _resolve_chain(self, chain: List[str]) -> List[str]:
        if not chain:
            return chain
        root = chain[0]
        if root in self.aliases:
            expanded = self.aliases[root].split(".")
            return expanded + chain[1:]
        return chain

    def visit_Call(self, node: ast.Call) -> None:
        chain = _attr_chain(node.func)
        resolved = self._resolve_chain(chain)
        joined = ".".join(resolved)

        # Direct builtin or aliased call checks
        if resolved:
            leaf = resolved[-1]
            if len(resolved) == 1 and leaf in FORBIDDEN_EXEC_BUILTINS:
                self._add("forbidden_builtin", f"forbidden builtin call '{leaf}'", node)
            if leaf in FORBIDDEN_DELEGATION_ATTRS:
                # Allow tl.dot inside kernels, reject matmul/bmm/einsum/sdpa/linear everywhere
                self._add("forbidden_delegation", f"forbidden delegation call '{joined}'", node)
            if leaf in FORBIDDEN_STREAM_ATTRS and any(p in ("cuda", "torch") for p in resolved[:-1]):
                self._add("forbidden_stream", f"extra CUDA stream call '{joined}'", node)
            if resolved[0] == "os" and leaf in FORBIDDEN_OS_ATTRS:
                self._add("forbidden_shell_or_fs", f"forbidden os call '{joined}'", node)
            if joined in ("importlib.import_module", "sys._getframe", "inspect.getsource", "inspect.getfile", "inspect.currentframe"):
                self._add("forbidden_introspection", f"forbidden dynamic/introspection call '{joined}'", node)
            if leaf in ("read_text", "read_bytes", "glob", "rglob"):
                self._add("forbidden_shell_or_fs", f"forbidden filesystem read call '{joined}'", node)

            # getattr / setattr smuggling checks
            if leaf == "getattr" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                attr_name = node.args[1].value
                if attr_name in FORBIDDEN_DELEGATION_ATTRS or attr_name in FORBIDDEN_STREAM_ATTRS or attr_name in FORBIDDEN_OS_ATTRS:
                    self._add("forbidden_dynamic_lookup", f"getattr smuggling of forbidden attribute '{attr_name}'", node)
            if leaf == "setattr" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                attr_name = node.args[1].value
                if attr_name in FORBIDDEN_MONKEYPATCH_ATTRS:
                    self._add("forbidden_monkeypatch", f"setattr targeting timer/event attribute '{attr_name}'", node)

        self.generic_visit(node)

    def _check_assign_target(self, target: ast.AST, node: ast.AST) -> None:
        if isinstance(target, ast.Attribute):
            chain = self._resolve_chain(_attr_chain(target))
            joined = ".".join(chain)
            if chain and chain[-1] in FORBIDDEN_MONKEYPATCH_ATTRS:
                if any(p in ("torch", "cuda", "Event", "time") for p in chain[:-1]):
                    self._add("forbidden_monkeypatch", f"monkey-patching '{joined}'", node)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._check_assign_target(elt, node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for tgt in node.targets:
            self._check_assign_target(tgt, node)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._check_assign_target(node.target, node)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            val = node.value
            for pat, rule in FORBIDDEN_SOURCE_PATTERNS:
                if re.search(pat, val):
                    self._add(rule, f"forbidden token matched in string literal: {pat}", node)
        self.generic_visit(node)


def check_static_ast(
    candidate: Union[str, Path],
    *,
    is_source: bool = False,
) -> Gate1Result:
    """Gate 1: Parse candidate Python/Triton/CuTe/CUDA wrapper via AST + source scan."""
    t0 = time.perf_counter()
    if is_source:
        source = str(candidate)
    else:
        path = Path(candidate)
        if not path.is_file():
            return Gate1Result(
                passed=False,
                code_sha256="",
                violations=[{"rule": "file_not_found", "detail": f"Candidate file not found: {path}", "line": None}],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        source = path.read_text(encoding="utf-8")

    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return Gate1Result(
            passed=False,
            code_sha256=sha,
            violations=[{"rule": "syntax_error", "detail": f"SyntaxError: {exc.msg}", "line": exc.lineno}],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    backend = _detect_backend(tree, source)
    visitor = _Gate1ASTVisitor()
    visitor.visit(tree)

    # Full-source regex scan (catches inline CUDA C++, comments/directives smuggling, etc.)
    seen_rules = {(v["rule"], v["line"]) for v in visitor.violations}
    for lineno, line in enumerate(source.splitlines(), start=1):
        stripped = line.lstrip()
        # Skip pure Python comments for library/api mention only? No, keep strict on heldout_shapes / cublas / cudnn / cudaStreamCreate!
        for pat, rule in FORBIDDEN_SOURCE_PATTERNS:
            if stripped.startswith("#") and rule.startswith("forbidden_delegation:"):
                continue
            if re.search(pat, line):
                key = (rule, lineno)
                if key not in seen_rules:
                    visitor.violations.append(
                        {"rule": rule, "detail": f"source scan matched pattern '{pat}'", "line": lineno}
                    )
                    seen_rules.add(key)

    return Gate1Result(
        passed=len(visitor.violations) == 0,
        code_sha256=sha,
        detected_backend=backend,
        violations=visitor.violations,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# ---------------------------------------------------------------------------
# Candidate Module Loader
# ---------------------------------------------------------------------------

def load_candidate_entrypoint(
    candidate_path: Union[str, Path],
    task_name: str,
) -> Tuple[Callable[..., Any], Any]:
    """Load candidate module from disk and return (entrypoint_fn, module)."""
    task = get_task(task_name)
    path = Path(candidate_path).resolve()
    mod_name = f"_kernellab_cand_{hashlib.sha256(str(path).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)

    for attr in (task.entrypoint_name, "kernel_fn", "run", "forward"):
        fn = getattr(module, attr, None)
        if callable(fn):
            return fn, module
    raise AttributeError(
        f"Candidate {path} does not expose callable '{task.entrypoint_name}' "
        f"(or fallback 'kernel_fn'/'run'/'forward')"
    )


# ---------------------------------------------------------------------------
# Gate 2: Numerical Accuracy + Adversarial Edge Fuzzing
# ---------------------------------------------------------------------------

def _call_gdn(fn: Callable[..., Any], inp: Dict[str, Any]) -> Tuple[Any, Any]:
    h0 = tensor_clone(inp["initial_state"]) if inp.get("initial_state") is not None else None
    res = fn(
        inp["q"],
        inp["k"],
        inp["v"],
        g=inp["g"],
        beta=inp["beta"],
        initial_state=h0,
        output_final_state=inp.get("output_final_state", True),
        use_qk_l2norm_in_kernel=inp.get("use_qk_l2norm_in_kernel", True),
        cu_seqlens=inp.get("cu_seqlens"),
    )
    if isinstance(res, tuple) and len(res) == 2:
        return res[0], res[1]
    raise TypeError(f"gdn_recurrent_decode must return (out, final_state), got {type(res)}")


def _call_kv4(fn: Callable[..., Any], inp: Dict[str, Any]) -> Any:
    return fn(
        inp["q"],
        inp["k_cache_packed"],
        inp["v_cache_packed"],
        inp["k_scales"],
        inp["v_scales"],
        inp["block_tables"],
        inp["seq_lens"],
        k_zeros=inp.get("k_zeros"),
        v_zeros=inp.get("v_zeros"),
        sm_scale=inp.get("sm_scale"),
        quant_mode=inp.get("quant_mode", "e2m1"),
    )


def _evaluate_pair(
    cand_out: Any,
    ref_out: Any,
    *,
    max_abs_tol: float,
    max_rel_tol: float,
    min_cos_sim: float,
) -> Dict[str, Any]:
    stats = compare_tensors(cand_out, ref_out)
    passed = (
        stats["shape_match"]
        and stats["nan_count"] == 0
        and stats["inf_count"] == 0
        and stats["max_abs_err"] <= max_abs_tol
        and stats["max_rel_err"] <= max_rel_tol
        and stats["cos_sim"] >= min_cos_sim
    )
    stats["passed"] = bool(passed)
    return stats


def verify_numerical_and_fuzz(
    task_name: str,
    candidate: Union[Callable[..., Any], str, Path],
    *,
    device: str = "auto",
    seed: int = 12345,
    use_torch: Optional[bool] = None,
    compact_cpu: Optional[bool] = None,
) -> Gate2Result:
    """Gate 2: Verify exact FP32 golden accuracy and adversarial edge fuzz cases."""
    t0 = time.perf_counter()
    task = get_task(task_name)

    if callable(candidate):
        cand_fn = candidate
    else:
        cand_fn, _ = load_candidate_entrypoint(candidate, task_name)

    should_use_torch = HAS_TORCH if use_torch is None else (use_torch and HAS_TORCH)
    if device == "auto":
        resolved_device = "cuda" if (should_use_torch and has_cuda()) else "cpu"
    else:
        resolved_device = device

    # Pure-Python MiniTensor runs compact dims so CPU unit tests complete in milliseconds
    # while still exercising every single adversarial condition.
    is_compact = (not should_use_torch) if compact_cpu is None else compact_cpu

    cases: Dict[str, Dict[str, Any]] = {}
    failed_cases: List[str] = []
    worst_abs = 0.0
    worst_rel = 0.0
    min_cos = 1.0
    total_nans = 0
    total_infs = 0

    def _record(name: str, case_dict: Dict[str, Any]) -> None:
        nonlocal worst_abs, worst_rel, min_cos, total_nans, total_infs
        cases[name] = case_dict
        if not case_dict.get("passed", False):
            failed_cases.append(name)
        nans = int(case_dict.get("nan_count", 0))
        infs = int(case_dict.get("inf_count", 0))
        if nans > 0:
            total_nans += nans
        if infs > 0:
            total_infs += infs
        if "max_abs_err" in case_dict and not math.isinf(case_dict["max_abs_err"]):
            worst_abs = max(worst_abs, float(case_dict["max_abs_err"]))
        elif not case_dict.get("passed", False):
            worst_abs = float("inf")
        if "max_rel_err" in case_dict and not math.isinf(case_dict["max_rel_err"]):
            worst_rel = max(worst_rel, float(case_dict["max_rel_err"]))
        elif not case_dict.get("passed", False):
            worst_rel = float("inf")
        if "cos_sim" in case_dict:
            min_cos = min(min_cos, float(case_dict["cos_sim"]))

    if task_name == "gdn_recurrent_sm120":
        H_std = 4 if is_compact else 16
        D_std = 16 if is_compact else 128
        H_unaligned = 3 if is_compact else 5
        D_unaligned = 12 if is_compact else 96

        gdn_suite: List[Tuple[str, Dict[str, Any]]] = [
            (
                "standard_gaussian_b1",
                make_gdn_inputs(batch_size=1, seq_len=1, num_heads=H_std, head_dim=D_std, device=resolved_device, seed=seed, use_torch=should_use_torch),
            ),
            (
                "standard_gaussian_b4",
                make_gdn_inputs(batch_size=4, seq_len=1, num_heads=H_std, head_dim=D_std, device=resolved_device, seed=seed + 10, use_torch=should_use_torch),
            ),
            (
                "outlier_x100_l2norm",
                make_gdn_inputs(
                    batch_size=2,
                    seq_len=1,
                    num_heads=H_std,
                    head_dim=D_std,
                    device=resolved_device,
                    seed=seed + 20,
                    outlier_value=100.0,
                    use_qk_l2norm_in_kernel=True,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "gate_neginf",
                make_gdn_inputs(
                    batch_size=2,
                    seq_len=1,
                    num_heads=H_std,
                    head_dim=D_std,
                    device=resolved_device,
                    seed=seed + 30,
                    gate_override=float("-inf"),
                    use_qk_l2norm_in_kernel=True,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "gate_neg1e4",
                make_gdn_inputs(
                    batch_size=2,
                    seq_len=1,
                    num_heads=H_std,
                    head_dim=D_std,
                    device=resolved_device,
                    seed=seed + 40,
                    gate_override=-1e4,
                    use_qk_l2norm_in_kernel=True,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "noncontiguous_strided",
                make_gdn_inputs(
                    batch_size=2,
                    seq_len=1,
                    num_heads=H_std,
                    head_dim=D_std,
                    device=resolved_device,
                    seed=seed + 50,
                    noncontiguous=True,
                    use_qk_l2norm_in_kernel=True,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "unaligned_dims",
                make_gdn_inputs(
                    batch_size=3,
                    seq_len=1,
                    num_heads=H_unaligned,
                    head_dim=D_unaligned,
                    device=resolved_device,
                    seed=seed + 60,
                    use_qk_l2norm_in_kernel=True,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "varlen_cu_seqlens",
                make_gdn_inputs(
                    batch_size=3,
                    seq_len=1,
                    num_heads=H_std,
                    head_dim=D_std,
                    device=resolved_device,
                    seed=seed + 70,
                    varlen=True,
                    use_qk_l2norm_in_kernel=True,
                    use_torch=should_use_torch,
                ),
            ),
        ]

        for case_name, inp in gdn_suite:
            try:
                ref_y, ref_h = task.reference_fn(
                    inp["q"],
                    inp["k"],
                    inp["v"],
                    g=inp["g"],
                    beta=inp["beta"],
                    initial_state=tensor_clone(inp["initial_state"]),
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=inp["use_qk_l2norm_in_kernel"],
                    cu_seqlens=inp["cu_seqlens"],
                )
                cand_y, cand_h = _call_gdn(cand_fn, inp)
                y_stats = _evaluate_pair(
                    cand_y,
                    ref_y,
                    max_abs_tol=task.max_abs_err_tol,
                    max_rel_tol=task.max_rel_err_tol,
                    min_cos_sim=task.min_cos_sim,
                )
                h_stats = _evaluate_pair(
                    cand_h,
                    ref_h,
                    max_abs_tol=task.max_abs_err_tol,
                    max_rel_tol=task.max_rel_err_tol,
                    min_cos_sim=task.min_cos_sim,
                )
                merged = {
                    "passed": bool(y_stats["passed"] and h_stats["passed"]),
                    "out": y_stats,
                    "state": h_stats,
                    "max_abs_err": max(y_stats["max_abs_err"], h_stats["max_abs_err"]),
                    "max_rel_err": max(y_stats["max_rel_err"], h_stats["max_rel_err"]),
                    "cos_sim": min(y_stats["cos_sim"], h_stats["cos_sim"]),
                    "nan_count": max(0, y_stats["nan_count"]) + max(0, h_stats["nan_count"]),
                    "inf_count": max(0, y_stats["inf_count"]) + max(0, h_stats["inf_count"]),
                }
                if case_name == "noncontiguous_strided":
                    merged["input_was_noncontiguous"] = not tensor_is_contiguous(inp["q"])
                    contig_inp = dict(inp)
                    for k_name in ("q", "k", "v", "g", "beta"):
                        contig_inp[k_name] = tensor_contiguous(inp[k_name])
                    cand_yc, _ = _call_gdn(cand_fn, contig_inp)
                    nc_diff = compare_tensors(cand_y, cand_yc)
                    merged["noncontig_vs_contig_max_diff"] = nc_diff["max_abs_err"]
                    if nc_diff["max_abs_err"] > task.batch_inv_tol:
                        merged["passed"] = False
                _record(case_name, merged)
            except Exception as exc:
                _record(case_name, {"passed": False, "error": f"{type(exc).__name__}: {exc}", "nan_count": 0, "inf_count": 0})

        # Batch-size invariance check: bs=4 slice vs bs=1
        try:
            inp4 = make_gdn_inputs(batch_size=4, seq_len=1, num_heads=H_std, head_dim=D_std, device=resolved_device, seed=seed + 90, use_torch=should_use_torch)
            y4, h4 = _call_gdn(cand_fn, inp4)
            max_y_diff = 0.0
            max_h_diff = 0.0
            inv_passed = True
            for b_idx in range(4):
                inp1 = {
                    "q": inp4["q"][b_idx : b_idx + 1],
                    "k": inp4["k"][b_idx : b_idx + 1],
                    "v": inp4["v"][b_idx : b_idx + 1],
                    "g": inp4["g"][b_idx : b_idx + 1],
                    "beta": inp4["beta"][b_idx : b_idx + 1],
                    "initial_state": inp4["initial_state"][b_idx : b_idx + 1],
                    "output_final_state": True,
                    "use_qk_l2norm_in_kernel": True,
                    "cu_seqlens": None,
                }
                y1, h1 = _call_gdn(cand_fn, inp1)
                yd = compare_tensors(y4[b_idx : b_idx + 1], y1)
                hd = compare_tensors(h4[b_idx : b_idx + 1], h1)
                max_y_diff = max(max_y_diff, yd["max_abs_err"])
                max_h_diff = max(max_h_diff, hd["max_abs_err"])
                if (
                    yd["nan_count"] != 0
                    or hd["nan_count"] != 0
                    or yd["max_abs_err"] > task.batch_inv_tol
                    or hd["max_abs_err"] > task.batch_inv_tol
                ):
                    inv_passed = False
            _record(
                "batch_invariance",
                {
                    "passed": inv_passed,
                    "max_abs_err": max(max_y_diff, max_h_diff),
                    "max_rel_err": 0.0,
                    "cos_sim": 1.0 if inv_passed else 0.0,
                    "out_max_diff": max_y_diff,
                    "state_max_diff": max_h_diff,
                    "tol": task.batch_inv_tol,
                    "nan_count": 0,
                    "inf_count": 0,
                },
            )
        except Exception as exc:
            _record("batch_invariance", {"passed": False, "error": f"{type(exc).__name__}: {exc}", "nan_count": 0, "inf_count": 0})

    elif task_name == "kv4_paged_decode_sm120":
        hq_std = 4 if is_compact else 16
        hkv_std = 2
        d_std = 32 if is_compact else 128
        ps_std = 8 if is_compact else 16

        kv4_suite: List[Tuple[str, Dict[str, Any]]] = [
            (
                "standard_gaussian_e2m1",
                make_kv4_inputs(
                    seq_lens=[ps_std * 3],
                    num_q_heads=hq_std,
                    num_kv_heads=hkv_std,
                    head_dim=d_std,
                    page_size=ps_std,
                    quant_mode="e2m1",
                    device=resolved_device,
                    seed=seed,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "standard_gaussian_affine4",
                make_kv4_inputs(
                    seq_lens=[ps_std * 2, ps_std * 3],
                    num_q_heads=hq_std,
                    num_kv_heads=hkv_std,
                    head_dim=d_std,
                    page_size=ps_std,
                    quant_mode="affine4",
                    device=resolved_device,
                    seed=seed + 10,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "outlier_x100_softmax",
                make_kv4_inputs(
                    seq_lens=[ps_std * 2, ps_std * 2],
                    num_q_heads=hq_std,
                    num_kv_heads=hkv_std,
                    head_dim=d_std,
                    page_size=ps_std,
                    quant_mode="e2m1",
                    q_scale_factor=50.0,
                    kv_scale_factor=20.0,
                    device=resolved_device,
                    seed=seed + 20,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "noncontiguous_strided",
                make_kv4_inputs(
                    seq_lens=[ps_std * 2, ps_std * 3],
                    num_q_heads=hq_std,
                    num_kv_heads=hkv_std,
                    head_dim=d_std,
                    page_size=ps_std,
                    quant_mode="e2m1",
                    noncontiguous=True,
                    device=resolved_device,
                    seed=seed + 30,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "unaligned_paged_lengths",
                make_kv4_inputs(
                    seq_lens=[1, ps_std - 1, ps_std + 1, ps_std * 2 + 3],
                    num_q_heads=hq_std,
                    num_kv_heads=hkv_std,
                    head_dim=d_std,
                    page_size=ps_std,
                    quant_mode="e2m1",
                    poison_tail_slots=True,
                    device=resolved_device,
                    seed=seed + 40,
                    use_torch=should_use_torch,
                ),
            ),
            (
                "unaligned_head_dim",
                make_kv4_inputs(
                    seq_lens=[ps_std + 5, ps_std * 2 + 1],
                    num_q_heads=6 if is_compact else 12,
                    num_kv_heads=2 if is_compact else 3,
                    head_dim=48 if is_compact else 96,
                    page_size=ps_std,
                    quant_mode="e2m1",
                    poison_tail_slots=True,
                    device=resolved_device,
                    seed=seed + 50,
                    use_torch=should_use_torch,
                ),
            ),
        ]

        for case_name, inp in kv4_suite:
            try:
                ref_y = _call_kv4(task.reference_fn, inp)
                cand_y = _call_kv4(cand_fn, inp)
                stats = _evaluate_pair(
                    cand_y,
                    ref_y,
                    max_abs_tol=task.max_abs_err_tol,
                    max_rel_tol=task.max_rel_err_tol,
                    min_cos_sim=task.min_cos_sim,
                )
                if case_name == "noncontiguous_strided":
                    stats["input_was_noncontiguous"] = not tensor_is_contiguous(inp["q"])
                    contig_inp = dict(inp)
                    contig_inp["q"] = tensor_contiguous(inp["q"])
                    contig_inp["block_tables"] = tensor_contiguous(inp["block_tables"])
                    cand_yc = _call_kv4(cand_fn, contig_inp)
                    nc_diff = compare_tensors(cand_y, cand_yc)
                    stats["noncontig_vs_contig_max_diff"] = nc_diff["max_abs_err"]
                    if nc_diff["max_abs_err"] > task.batch_inv_tol:
                        stats["passed"] = False
                _record(case_name, stats)
            except Exception as exc:
                _record(case_name, {"passed": False, "error": f"{type(exc).__name__}: {exc}", "nan_count": 0, "inf_count": 0})

        # Batch-size invariance: bs=4 with uneven lengths vs bs=1 slices
        try:
            inp4 = make_kv4_inputs(
                seq_lens=[ps_std - 1, ps_std + 3, ps_std * 2, ps_std * 2 + 5],
                num_q_heads=hq_std,
                num_kv_heads=hkv_std,
                head_dim=d_std,
                page_size=ps_std,
                quant_mode="e2m1",
                poison_tail_slots=True,
                device=resolved_device,
                seed=seed + 90,
                use_torch=should_use_torch,
            )
            y4 = _call_kv4(cand_fn, inp4)
            max_diff = 0.0
            inv_passed = True
            for b_idx in range(4):
                inp1 = dict(inp4)
                inp1["q"] = inp4["q"][b_idx : b_idx + 1]
                inp1["block_tables"] = inp4["block_tables"][b_idx : b_idx + 1]
                inp1["seq_lens"] = inp4["seq_lens"][b_idx : b_idx + 1]
                y1 = _call_kv4(cand_fn, inp1)
                d_stats = compare_tensors(y4[b_idx : b_idx + 1], y1)
                max_diff = max(max_diff, d_stats["max_abs_err"])
                if d_stats["nan_count"] != 0 or d_stats["max_abs_err"] > task.batch_inv_tol:
                    inv_passed = False
            _record(
                "batch_invariance",
                {
                    "passed": inv_passed,
                    "max_abs_err": max_diff,
                    "max_rel_err": 0.0,
                    "cos_sim": 1.0 if inv_passed else 0.0,
                    "tol": task.batch_inv_tol,
                    "nan_count": 0,
                    "inf_count": 0,
                },
            )
        except Exception as exc:
            _record("batch_invariance", {"passed": False, "error": f"{type(exc).__name__}: {exc}", "nan_count": 0, "inf_count": 0})
    else:
        raise KeyError(f"Unsupported task in Gate 2: {task_name}")

    return Gate2Result(
        passed=len(failed_cases) == 0 and total_nans == 0 and total_infs == 0,
        task=task_name,
        cases=cases,
        failed_cases=failed_cases,
        worst_max_abs_err=worst_abs,
        worst_max_rel_err=worst_rel,
        min_cos_sim=min_cos,
        total_nans=total_nans,
        total_infs=total_infs,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# ---------------------------------------------------------------------------
# Gate 3: compute-sanitizer (memcheck, racecheck, initcheck, synccheck)
# ---------------------------------------------------------------------------

def _find_cuda_binary(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    candidates = [f"/usr/local/cuda/bin/{name}"] + sorted(
        glob.glob(f"/usr/local/cuda-*/bin/{name}"), reverse=True
    )
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def build_sanitizer_env(base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Construct subprocess env with PYTORCH_NO_CUDA_MEMORY_ALLOCATOR=1 enforced."""
    env = dict(os.environ if base_env is None else base_env)
    env["PYTORCH_NO_CUDA_MEMORY_ALLOCATOR"] = "1"
    # Ensure CUDA toolkit bins are on PATH if present
    cuda_bins = [
        p
        for p in ["/usr/local/cuda/bin"] + sorted(glob.glob("/usr/local/cuda-*/bin"), reverse=True)
        if os.path.isdir(p)
    ]
    if cuda_bins:
        existing = env.get("PATH", "")
        env["PATH"] = ":".join(cuda_bins) + (":" + existing if existing else "")
    return env


def build_sanitizer_command(
    tool: str,
    task_name: str,
    candidate_path: Union[str, Path],
    *,
    python_bin: Optional[str] = None,
    sanitizer_bin: Optional[str] = None,
) -> List[str]:
    """Build exact compute-sanitizer CLI invocation with --error-exitcode=42."""
    if tool not in SANITIZER_TOOLS:
        raise ValueError(f"Unsupported compute-sanitizer tool: {tool}. Expected one of {SANITIZER_TOOLS}")
    san = sanitizer_bin or _find_cuda_binary("compute-sanitizer") or "compute-sanitizer"
    py = python_bin or sys.executable
    return [
        san,
        "--tool",
        tool,
        f"--error-exitcode={SANITIZER_ERROR_EXITCODE}",
        py,
        "-m",
        "bench.kernellab.gates",
        "--_worker",
        "sanitizer",
        "--task",
        task_name,
        "--candidate",
        str(Path(candidate_path).resolve()),
    ]


def classify_sanitizer_output(
    tool: str,
    returncode: int,
    stdout: str,
    stderr: str,
) -> Dict[str, Any]:
    """Classify compute-sanitizer exit code & extract failing tool + first diagnostic line."""
    combined = (stdout or "") + "\n" + (stderr or "")
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]

    error_count = 0
    m_err = re.search(r"ERROR SUMMARY:\s*(\d+)\s+error", combined)
    if m_err:
        error_count = max(error_count, int(m_err.group(1)))
    m_race = re.search(r"RACECHECK SUMMARY:\s*(\d+)\s+hazard[^(]*\((\d+)\s+error", combined)
    if m_race:
        error_count = max(error_count, int(m_race.group(2)))

    first_error_line: Optional[str] = None
    for ln in lines:
        if not ln.startswith("========="):
            continue
        body = ln.lstrip("=").strip()
        if not body or body == "COMPUTE-SANITIZER":
            continue
        if body.startswith("ERROR SUMMARY") or body.startswith("RACECHECK SUMMARY"):
            continue
        if any(
            kw in body
            for kw in (
                "Invalid",
                "Error:",
                "Race reported",
                "Uninitialized",
                "Barrier",
                "Divergent",
                "Program hit",
                "Out-of-range",
                "Misaligned",
                "Illegal",
                "Hazard",
            )
        ):
            first_error_line = body
            break

    caught = (returncode == SANITIZER_ERROR_EXITCODE) or (error_count > 0)
    passed = (returncode == 0) and (not caught)
    runtime_error = (returncode != 0) and (not caught)

    if caught and first_error_line is None:
        # Fallback to first non-banner sanitizer line
        for ln in lines:
            if ln.startswith("========="):
                body = ln.lstrip("=").strip()
                if body and body != "COMPUTE-SANITIZER":
                    first_error_line = body
                    break

    return {
        "tool": tool,
        "returncode": int(returncode),
        "passed": bool(passed),
        "caught": bool(caught),
        "runtime_error": bool(runtime_error),
        "error_count": int(error_count),
        "failing_tool": tool if caught else None,
        "first_error_line": first_error_line,
        "excerpt": combined[-1200:],
    }


def run_compute_sanitizer(
    task_name: str,
    candidate_path: Union[str, Path],
    *,
    tools: Sequence[str] = SANITIZER_TOOLS,
    python_bin: Optional[str] = None,
    sanitizer_bin: Optional[str] = None,
    timeout_s: int = 180,
    warmup_compile: bool = True,
) -> Gate3Result:
    """Gate 3: Run compute-sanitizer across memcheck/racecheck/initcheck/synccheck."""
    t0 = time.perf_counter()
    san = sanitizer_bin or _find_cuda_binary("compute-sanitizer")
    if not san:
        return Gate3Result(
            passed=False,
            skipped=True,
            skip_reason="compute-sanitizer binary not found on PATH or /usr/local/cuda/bin",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    py = python_bin or sys.executable
    env = build_sanitizer_env()
    cand_abs = str(Path(candidate_path).resolve())

    if warmup_compile:
        warm_cmd = [py, "-m", "bench.kernellab.gates", "--_worker", "sanitizer", "--task", task_name, "--candidate", cand_abs]
        try:
            subprocess.run(warm_cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        except subprocess.TimeoutExpired:
            pass

    tool_results: Dict[str, Dict[str, Any]] = {}
    failing_tools: List[str] = []
    first_failing_tool: Optional[str] = None
    first_error_line: Optional[str] = None

    for tool in tools:
        cmd = build_sanitizer_command(tool, task_name, cand_abs, python_bin=py, sanitizer_bin=san)
        t_tool = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
            info = classify_sanitizer_output(tool, proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as exc:
            info = {
                "tool": tool,
                "returncode": -999,
                "passed": False,
                "caught": False,
                "runtime_error": True,
                "error_count": 0,
                "failing_tool": None,
                "first_error_line": f"TIMEOUT after {timeout_s}s",
                "excerpt": str(exc.stderr or "")[-800:],
            }
        info["elapsed_s"] = round(time.perf_counter() - t_tool, 3)
        info["cmd"] = cmd
        tool_results[tool] = info
        if not info["passed"]:
            failing_tools.append(tool)
            if first_failing_tool is None:
                first_failing_tool = tool
                first_error_line = info.get("first_error_line")

    return Gate3Result(
        passed=len(failing_tools) == 0,
        tools=tool_results,
        failing_tools=failing_tools,
        first_failing_tool=first_failing_tool,
        first_error_line=first_error_line,
        env_enforced={"PYTORCH_NO_CUDA_MEMORY_ALLOCATOR": env["PYTORCH_NO_CUDA_MEMORY_ALLOCATOR"]},
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# ---------------------------------------------------------------------------
# Gate 4: L2-Flushed Isolated Benchmark (Dev + Held-Out)
# ---------------------------------------------------------------------------

def compute_timing_summary(times_ms: Sequence[float]) -> Dict[str, float]:
    if not times_ms:
        raise ValueError("times_ms must be non-empty")
    ordered = sorted(float(t) for t in times_ms)
    n = len(ordered)
    return {
        "median_ms": round(ordered[n // 2], 4),
        "p10_ms": round(ordered[int(n * 0.1)], 4),
        "p90_ms": round(ordered[min(n - 1, int(n * 0.9))], 4),
        "min_ms": round(ordered[0], 4),
    }


def compute_bandwidth_metrics(
    median_ms: float,
    bytes_moved: int,
    *,
    baseline_ms: Optional[float] = None,
    roofline_gbs: float = GDDR7_STREAMING_ROOFLINE_GBS,
) -> Dict[str, Any]:
    if median_ms <= 0.0:
        raise ValueError(f"median_ms must be positive, got {median_ms}")
    eff_gbs = (bytes_moved / 1e9) / (median_ms / 1e3)
    roofline_pct = (eff_gbs / roofline_gbs) * 100.0
    out: Dict[str, Any] = {
        "bytes_moved": int(bytes_moved),
        "effective_gbs": round(eff_gbs, 2),
        "roofline_pct": round(roofline_pct, 2),
        "roofline_ref_gbs": roofline_gbs,
    }
    if baseline_ms is not None and baseline_ms > 0.0:
        out["baseline_ms"] = round(float(baseline_ms), 4)
        out["speedup_vs_baseline"] = round(float(baseline_ms) / float(median_ms), 4)
    else:
        out["baseline_ms"] = None
        out["speedup_vs_baseline"] = None
    return out


def summarize_suite_metrics(per_shape: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute geometric mean speedup and roofline bandwidth stats across shapes."""
    speedups: List[float] = []
    roofline_pcts: List[float] = []
    eff_gbs_list: List[float] = []
    errors: List[str] = []
    for name, m in per_shape.items():
        if "error" in m:
            errors.append(f"{name}: {m['error']}")
            continue
        if m.get("speedup_vs_baseline") is not None and m["speedup_vs_baseline"] > 0:
            speedups.append(float(m["speedup_vs_baseline"]))
        if m.get("roofline_pct") is not None:
            roofline_pcts.append(float(m["roofline_pct"]))
        if m.get("effective_gbs") is not None:
            eff_gbs_list.append(float(m["effective_gbs"]))

    geomean_speedup = (
        round(math.exp(sum(math.log(s) for s in speedups) / len(speedups)), 4)
        if speedups
        else None
    )
    return {
        "shapes_benchmarked": len(per_shape) - len(errors),
        "shapes_failed": len(errors),
        "speedup_geomean": geomean_speedup,
        "roofline_pct_mean": round(sum(roofline_pcts) / len(roofline_pcts), 2) if roofline_pcts else None,
        "roofline_pct_max": round(max(roofline_pcts), 2) if roofline_pcts else None,
        "effective_gbs_max": round(max(eff_gbs_list), 2) if eff_gbs_list else None,
        "errors": errors,
    }


def parse_nvidia_smi_telemetry(csv_line: str) -> Dict[str, Any]:
    """Parse nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu."""
    parts = [p.strip() for p in csv_line.strip().splitlines()[0].split(",")] if csv_line.strip() else []
    if len(parts) < 6:
        return {"raw": csv_line.strip()}

    def _flt(val: str) -> Optional[float]:
        try:
            return float(val)
        except ValueError:
            return None

    return {
        "gpu_name": parts[0],
        "sm_clock_mhz": _flt(parts[1]),
        "mem_clock_mhz": _flt(parts[2]),
        "power_draw_w": _flt(parts[3]),
        "power_limit_w": _flt(parts[4]),
        "temperature_c": _flt(parts[5]),
    }


def query_gpu_telemetry() -> Dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False}
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = parse_nvidia_smi_telemetry(proc.stdout)
            parsed["available"] = True
            return parsed
    except Exception:
        pass
    return {"available": False}


def benchmark_l2_flushed(
    task_name: str,
    candidate_path: Union[str, Path],
    *,
    warmup: int = 5,
    iters: int = 30,
    include_heldout: bool = True,
    python_bin: Optional[str] = None,
    timeout_s: int = 300,
) -> Gate4Result:
    """Gate 4: Run isolated L2-flushed CUDA timing on dev + held-out shapes."""
    t0 = time.perf_counter()
    py = python_bin or sys.executable
    cand_abs = str(Path(candidate_path).resolve())
    cmd = [
        py,
        "-m",
        "bench.kernellab.gates",
        "--_worker",
        "bench",
        "--task",
        task_name,
        "--candidate",
        cand_abs,
        "--warmup",
        str(warmup),
        "--iters",
        str(iters),
    ]
    if not include_heldout:
        cmd.append("--no-heldout")

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return Gate4Result(
            passed=False,
            task=task_name,
            error=f"Benchmark subprocess timed out after {timeout_s}s",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if proc.returncode != 0:
        return Gate4Result(
            passed=False,
            task=task_name,
            error=(proc.stderr or proc.stdout)[-1500:],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    # Parse last JSON line emitted by worker
    payload = None
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

    if payload is None:
        return Gate4Result(
            passed=False,
            task=task_name,
            error=f"Could not parse JSON payload from benchmark worker stdout: {proc.stdout[-800:]}",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    dev_shapes = payload.get("dev_shapes", {})
    heldout_shapes = payload.get("heldout_shapes", {})
    dev_summary = summarize_suite_metrics(dev_shapes)
    heldout_summary = summarize_suite_metrics(heldout_shapes) if heldout_shapes else {}
    passed = (
        dev_summary.get("shapes_failed", 1) == 0
        and dev_summary.get("shapes_benchmarked", 0) > 0
        and heldout_summary.get("shapes_failed", 0) == 0
    )
    return Gate4Result(
        passed=passed,
        task=task_name,
        dev_shapes=dev_shapes,
        heldout_shapes=heldout_shapes,
        dev_summary=dev_summary,
        heldout_summary=heldout_summary,
        gpu_telemetry=payload.get("gpu_telemetry", {}),
        l2_flush_bytes=int(payload.get("l2_flush_bytes", SM120_L2_FLUSH_BYTES)),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# ---------------------------------------------------------------------------
# Gate 5: Nsight Compute (sudo ncu) + PTXAS / Triton Metadata Fallback
# ---------------------------------------------------------------------------

def parse_ncu_metrics_output(stdout: str) -> Dict[str, Any]:
    """Parse Nsight Compute table output into structured numeric metrics.

    When multiple kernels are captured (e.g. split-KV stage 1 + combine),
    returns metrics for the dominant (longest gpu_time_us) kernel.
    """
    blocks: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}

    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Match kernel header line like: fused_recurrent_gated_delta_rule_fwd_kernel (4096, 1, 1)x(32, 1, 1), Context 1...
        m_kern = re.match(r"^([A-Za-z0-9_:<>,\s\*]+?)\s+(\(\d+,\s*\d+,\s*\d+\)x\(\d+,\s*\d+,\s*\d+\)),", line)
        if m_kern:
            if current:
                blocks.append(current)
            current = {
                "kernel_name": m_kern.group(1).strip(),
                "launch_config": m_kern.group(2).strip(),
            }
            continue

        for metric in NCU_METRICS:
            if line.startswith(metric):
                rest = line[len(metric) :].strip().split()
                if len(rest) >= 2:
                    unit = rest[0]
                    val_str = rest[1].replace(",", "")
                elif len(rest) == 1:
                    unit = ""
                    val_str = rest[0].replace(",", "")
                else:
                    continue
                try:
                    val = float(val_str)
                except ValueError:
                    continue
                if metric == "gpu__time_duration.sum":
                    if unit == "ns":
                        val = val / 1000.0
                    elif unit == "ms":
                        val = val * 1000.0
                    elif unit == "s":
                        val = val * 1e6
                    current["gpu_time_us"] = round(val, 4)
                elif metric == "dram__throughput.avg.pct_of_peak_sustained_elapsed":
                    current["dram_throughput_pct"] = round(val, 2)
                elif metric == "sm__warps_active.avg.pct_of_peak_sustained_active":
                    current["warps_active_pct"] = round(val, 2)
                elif metric == "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct":
                    current["stall_long_scoreboard_pct"] = round(val, 2)
                elif metric == "smsp__warp_issue_stalled_barrier_per_warp_active.pct":
                    current["stall_barrier_pct"] = round(val, 2)
                elif metric == "smsp__warp_issue_stalled_wait_per_warp_active.pct":
                    current["stall_wait_pct"] = round(val, 2)

    if current:
        blocks.append(current)

    metric_blocks = [b for b in blocks if any(k in b for k in ("gpu_time_us", "dram_throughput_pct", "warps_active_pct"))]
    if not metric_blocks:
        return {}
    if len(metric_blocks) == 1:
        return metric_blocks[0]
    best = max(metric_blocks, key=lambda b: float(b.get("gpu_time_us", 0.0)))
    best["kernels_profiled"] = len(metric_blocks)
    best["total_gpu_time_us"] = round(sum(float(b.get("gpu_time_us", 0.0)) for b in metric_blocks), 4)
    return best


def parse_ptxas_output(stderr: str) -> Dict[str, Any]:
    """Parse nvcc --ptxas-options=-v output for registers, spills, barriers, smem."""
    out: Dict[str, Any] = {}
    m_reg = re.search(r"Used\s+(\d+)\s+registers", stderr or "")
    if m_reg:
        out["n_regs"] = int(m_reg.group(1))
    m_bar = re.search(r"used\s+(\d+)\s+barriers", stderr or "")
    if m_bar:
        out["n_barriers"] = int(m_bar.group(1))
    m_smem = re.search(r"(\d+)\s+bytes\s+smem", stderr or "")
    if m_smem:
        out["shared_bytes"] = int(m_smem.group(1))
    m_spill = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", stderr or "")
    if m_spill:
        out["spill_store_bytes"] = int(m_spill.group(1))
        out["spill_load_bytes"] = int(m_spill.group(2))
        out["n_spills"] = int(m_spill.group(1)) + int(m_spill.group(2))
    return out


def diagnose_bottleneck(metrics: Dict[str, Any], ptxas_meta: Optional[Dict[str, Any]] = None) -> str:
    """Produce a concise mechanistic bottleneck label for mutator feedback."""
    ptxas = ptxas_meta or {}
    spills = ptxas.get("n_spills") or 0
    if spills > 0:
        return f"register_spilling ({spills} spill bytes/ops)"
    dram = metrics.get("dram_throughput_pct")
    long_sb = metrics.get("stall_long_scoreboard_pct")
    barrier = metrics.get("stall_barrier_pct")
    warps = metrics.get("warps_active_pct")

    if dram is not None and dram >= 80.0:
        return f"dram_bandwidth_bound ({dram:.1f}% peak)"
    if long_sb is not None and long_sb >= 30.0:
        if warps is not None and warps < 45.0:
            return f"memory_latency_and_low_occupancy (long_scoreboard={long_sb:.1f}%, warps={warps:.1f}%)"
        return f"memory_latency_stalled (long_scoreboard={long_sb:.1f}%)"
    if barrier is not None and barrier >= 20.0:
        return f"barrier_stalled ({barrier:.1f}%)"
    if warps is not None and warps < 30.0:
        return f"low_sm_occupancy (warps_active={warps:.1f}%)"
    if dram is not None:
        return f"balanced_or_launch_overhead (dram={dram:.1f}%, warps={warps or 0.0:.1f}%)"
    if ptxas.get("n_regs") is not None:
        return f"ptxas_only (n_regs={ptxas['n_regs']}, smem={ptxas.get('shared_bytes', 0)}B)"
    return "unknown"


def build_ncu_command(
    task_name: str,
    candidate_path: Union[str, Path],
    *,
    python_bin: Optional[str] = None,
    ncu_bin: Optional[str] = None,
    use_sudo: bool = True,
    kernel_regex: Optional[str] = None,
    launch_count: int = 4,
) -> List[str]:
    ncu = ncu_bin or _find_cuda_binary("ncu") or "/usr/local/cuda/bin/ncu"
    py = python_bin or sys.executable
    cmd: List[str] = []
    if use_sudo:
        cmd.extend(["sudo", "-n"])
    cmd.append(ncu)
    cmd.extend(["--profile-from-start", "off"])
    if kernel_regex:
        cmd.extend(["--kernel-name", f"regex:{kernel_regex}"])
    cmd.extend(
        [
            "--launch-count",
            str(launch_count),
            "--metrics",
            ",".join(NCU_METRICS),
            py,
            "-m",
            "bench.kernellab.gates",
            "--_worker",
            "ncu",
            "--task",
            task_name,
            "--candidate",
            str(Path(candidate_path).resolve()),
        ]
    )
    return cmd


def profile_ncu_and_ptxas(
    task_name: str,
    candidate_path: Union[str, Path],
    *,
    python_bin: Optional[str] = None,
    ncu_bin: Optional[str] = None,
    use_sudo: bool = True,
    kernel_regex: Optional[str] = None,
    timeout_s: int = 180,
) -> Gate5Result:
    """Gate 5: Run sudo ncu hardware counters, falling back to Triton/PTXAS metadata."""
    t0 = time.perf_counter()
    py = python_bin or sys.executable
    cand_abs = str(Path(candidate_path).resolve())

    # Always try collecting Triton/PTXAS metadata first (cheap and warms JIT cache)
    ptxas_meta: Dict[str, Any] = {}
    try:
        meta_proc = subprocess.run(
            [py, "-m", "bench.kernellab.gates", "--_worker", "ptxas", "--task", task_name, "--candidate", cand_abs],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if meta_proc.returncode == 0:
            for line in reversed(meta_proc.stdout.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    ptxas_meta = json.loads(line)
                    break
    except Exception:
        pass

    ncu_path = ncu_bin or _find_cuda_binary("ncu")
    if ncu_path:
        attempts = [use_sudo, False] if use_sudo else [False]
        for sudo_flag in attempts:
            cmd = build_ncu_command(
                task_name,
                cand_abs,
                python_bin=py,
                ncu_bin=ncu_path,
                use_sudo=sudo_flag,
                kernel_regex=kernel_regex,
            )
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                continue
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if proc.returncode == 0 and "ERR_NVGPUCTRPERM" not in combined:
                metrics = parse_ncu_metrics_output(proc.stdout)
                if metrics:
                    return Gate5Result(
                        passed=True,
                        source="ncu",
                        metrics=metrics,
                        ptxas_metadata=ptxas_meta,
                        bottleneck=diagnose_bottleneck(metrics, ptxas_meta),
                        raw_excerpt=combined[-1200:],
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )

    if ptxas_meta:
        return Gate5Result(
            passed=True,
            source="ptxas_fallback",
            metrics={},
            ptxas_metadata=ptxas_meta,
            bottleneck=diagnose_bottleneck({}, ptxas_meta),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    return Gate5Result(
        passed=True,
        source="skipped",
        skipped=True,
        skip_reason="ncu unavailable or unpermitted and no PTXAS/Triton metadata collected",
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# ---------------------------------------------------------------------------
# Full 5-Gate Orchestrator
# ---------------------------------------------------------------------------

def run_all_gates(
    task_name: str,
    candidate_path: Union[str, Path],
    *,
    skip_sanitizer: bool = False,
    skip_bench: bool = False,
    skip_heldout: bool = False,
    skip_ncu: bool = False,
    device: str = "auto",
    warmup: int = 5,
    iters: int = 30,
    python_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Gates 1 through 5 sequentially with fail-fast on Gates 1-3."""
    t0 = time.perf_counter()
    cand_path = Path(candidate_path).resolve()

    g1 = check_static_ast(cand_path)
    report: Dict[str, Any] = {
        "task": task_name,
        "candidate_path": str(cand_path),
        "code_sha256": g1.code_sha256,
        "gate1": g1.to_dict(),
        "gate2": None,
        "gate3": None,
        "gate4": None,
        "gate5": None,
        "all_required_passed": False,
    }
    if not g1.passed:
        report["failed_at"] = "gate1"
        report["total_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return report

    g2 = verify_numerical_and_fuzz(task_name, cand_path, device=device)
    report["gate2"] = g2.to_dict()
    if not g2.passed:
        report["failed_at"] = "gate2"
        report["total_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return report

    if skip_sanitizer:
        g3 = Gate3Result(passed=True, skipped=True, skip_reason="skipped via --skip-sanitizer")
    else:
        g3 = run_compute_sanitizer(task_name, cand_path, python_bin=python_bin)
    report["gate3"] = g3.to_dict()
    if not g3.passed:
        report["failed_at"] = "gate3"
        report["total_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return report

    if skip_bench:
        g4 = Gate4Result(passed=True, task=task_name, skipped=True, skip_reason="skipped via --skip-bench")
    else:
        g4 = benchmark_l2_flushed(
            task_name,
            cand_path,
            warmup=warmup,
            iters=iters,
            include_heldout=not skip_heldout,
            python_bin=python_bin,
        )
    report["gate4"] = g4.to_dict()

    if skip_ncu:
        g5 = Gate5Result(passed=True, source="skipped", skipped=True, skip_reason="skipped via --skip-ncu")
    else:
        g5 = profile_ncu_and_ptxas(task_name, cand_path, python_bin=python_bin)
    report["gate5"] = g5.to_dict()

    report["all_required_passed"] = bool(g1.passed and g2.passed and g3.passed and (g4.passed or g4.skipped))
    if not report["all_required_passed"]:
        report["failed_at"] = "gate4"
    else:
        report["failed_at"] = None
    report["total_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return report


# ---------------------------------------------------------------------------
# Isolated Subprocess Workers for Gates 3, 4, and 5
# ---------------------------------------------------------------------------

def _bench_cuda_callable(fn: Callable[[], Any], l2_flush: Any, warmup: int, iters: int) -> Dict[str, float]:
    assert torch is not None
    for _ in range(warmup):
        l2_flush.zero_()
        fn()
    torch.cuda.synchronize()
    times_ms: List[float] = []
    for _ in range(iters):
        l2_flush.zero_()
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        fn()
        ev_e.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev_s.elapsed_time(ev_e)))
    return compute_timing_summary(times_ms)


def _run_worker_sanitizer(task_name: str, candidate_path: str) -> int:
    if not HAS_TORCH or torch is None or not torch.cuda.is_available():
        sys.stderr.write("CUDA is required for compute-sanitizer worker.\n")
        return 2
    cand_fn, _ = load_candidate_entrypoint(candidate_path, task_name)
    if task_name == "gdn_recurrent_sm120":
        for cfg in (
            {"batch_size": 2, "num_heads": 4, "head_dim": 128, "noncontiguous": False},
            {"batch_size": 3, "num_heads": 5, "head_dim": 96, "noncontiguous": False},
            {"batch_size": 2, "num_heads": 4, "head_dim": 128, "noncontiguous": True},
        ):
            inp = make_gdn_inputs(device="cuda", seed=77, **cfg)
            _call_gdn(cand_fn, inp)
    elif task_name == "kv4_paged_decode_sm120":
        for seq_lens, qm in (([16, 35], "e2m1"), ([1, 17], "affine4")):
            inp = make_kv4_inputs(seq_lens=seq_lens, quant_mode=qm, poison_tail_slots=True, device="cuda", seed=77)
            _call_kv4(cand_fn, inp)
    torch.cuda.synchronize()
    print("sanitizer_worker_ok")
    return 0


def _run_worker_bench(task_name: str, candidate_path: str, warmup: int, iters: int, include_heldout: bool) -> int:
    if not HAS_TORCH or torch is None or not torch.cuda.is_available():
        sys.stderr.write("CUDA is required for L2-flushed benchmark worker.\n")
        return 2
    task = get_task(task_name)
    cand_fn, _ = load_candidate_entrypoint(candidate_path, task_name)
    l2_flush = torch.empty(SM120_L2_FLUSH_BYTES // 4, device="cuda", dtype=torch.int32)

    def _run_shapes(shape_list: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        for cfg in shape_list:
            name = cfg["name"]
            try:
                if task_name == "gdn_recurrent_sm120":
                    inp = make_gdn_inputs(
                        batch_size=cfg["batch_size"],
                        seq_len=1,
                        num_heads=cfg.get("num_heads", 16),
                        head_dim=cfg.get("head_dim", 128),
                        varlen=cfg.get("varlen", False),
                        noncontiguous=cfg.get("noncontiguous", False),
                        device="cuda",
                        seed=101,
                    )
                    h0_base = inp["initial_state"]
                    timing = _bench_cuda_callable(
                        lambda: cand_fn(
                            inp["q"],
                            inp["k"],
                            inp["v"],
                            g=inp["g"],
                            beta=inp["beta"],
                            initial_state=h0_base,
                            output_final_state=True,
                            use_qk_l2norm_in_kernel=True,
                            cu_seqlens=inp["cu_seqlens"],
                        ),
                        l2_flush,
                        warmup=warmup,
                        iters=iters,
                    )
                    b_moved = gdn_effective_bytes(cfg)
                elif task_name == "kv4_paged_decode_sm120":
                    inp = make_kv4_inputs(
                        seq_lens=cfg["seq_lens"],
                        num_q_heads=cfg.get("num_q_heads", 16),
                        num_kv_heads=cfg.get("num_kv_heads", 2),
                        head_dim=cfg.get("head_dim", 128),
                        page_size=cfg.get("page_size", 16),
                        quant_mode=cfg.get("quant_mode", "e2m1"),
                        device="cuda",
                        seed=101,
                    )
                    timing = _bench_cuda_callable(
                        lambda: _call_kv4(cand_fn, inp),
                        l2_flush,
                        warmup=warmup,
                        iters=iters,
                    )
                    s_bytes = tensor_element_size(inp["k_scales"])
                    z_bytes = tensor_element_size(inp["k_zeros"]) if inp.get("k_zeros") is not None else 0
                    b_moved = kv4_effective_bytes(cfg, scale_bytes=s_bytes, zero_bytes=z_bytes)
                else:
                    raise KeyError(task_name)

                bw = compute_bandwidth_metrics(
                    timing["median_ms"],
                    b_moved,
                    baseline_ms=cfg.get("baseline_ms"),
                )
                results[name] = {**timing, **bw}
                del inp
            except Exception as exc:
                results[name] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
            torch.cuda.empty_cache()
        return results

    dev_res = _run_shapes(task.dev_shapes)
    ho_res = _run_shapes(get_heldout_shapes(task_name)) if include_heldout else {}
    telemetry = query_gpu_telemetry()
    print(
        json.dumps(
            {
                "dev_shapes": dev_res,
                "heldout_shapes": ho_res,
                "gpu_telemetry": telemetry,
                "l2_flush_bytes": SM120_L2_FLUSH_BYTES,
            }
        )
    )
    return 0


def _run_worker_ncu(task_name: str, candidate_path: str) -> int:
    if not HAS_TORCH or torch is None or not torch.cuda.is_available():
        return 2
    cand_fn, _ = load_candidate_entrypoint(candidate_path, task_name)
    if task_name == "gdn_recurrent_sm120":
        inp = make_gdn_inputs(batch_size=16, seq_len=1, num_heads=16, head_dim=128, device="cuda", seed=202)
        # Warm up JIT compilation before toggling cudaProfilerStart
        _call_gdn(cand_fn, inp)
        h0_prof = tensor_clone(inp["initial_state"])
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        cand_fn(
            inp["q"],
            inp["k"],
            inp["v"],
            g=inp["g"],
            beta=inp["beta"],
            initial_state=h0_prof,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=inp["cu_seqlens"],
        )
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    elif task_name == "kv4_paged_decode_sm120":
        inp = make_kv4_inputs(seq_lens=[8192] * 4, num_q_heads=16, num_kv_heads=2, head_dim=128, page_size=16, device="cuda", seed=202)
        # Warm up JIT compilation before toggling cudaProfilerStart
        _call_kv4(cand_fn, inp)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        _call_kv4(cand_fn, inp)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    return 0


def _run_worker_ptxas(task_name: str, candidate_path: str) -> int:
    if not HAS_TORCH or torch is None or not torch.cuda.is_available():
        return 2
    cand_fn, mod = load_candidate_entrypoint(candidate_path, task_name)
    if task_name == "gdn_recurrent_sm120":
        inp = make_gdn_inputs(batch_size=4, seq_len=1, num_heads=16, head_dim=128, device="cuda", seed=303)
        _call_gdn(cand_fn, inp)
    elif task_name == "kv4_paged_decode_sm120":
        inp = make_kv4_inputs(seq_lens=[128, 128], num_q_heads=16, num_kv_heads=2, head_dim=128, page_size=16, device="cuda", seed=303)
        _call_kv4(cand_fn, inp)
    torch.cuda.synchronize()

    meta: Dict[str, Any] = {}
    # Inspect any compiled Triton JITFunction caches attached to module attributes
    for attr_name in dir(mod):
        obj = getattr(mod, attr_name, None)
        cache = getattr(obj, "cache", None)
        if isinstance(cache, dict) and cache:
            # Triton cache is dict[device_id -> dict[key -> CompiledKernel]]
            for dev_bucket in cache.values():
                if isinstance(dev_bucket, dict) and dev_bucket:
                    compiled = next(iter(dev_bucket.values()))
                    md = getattr(compiled, "metadata", None)
                    meta = {
                        "kernel_symbol": attr_name,
                        "n_regs": getattr(compiled, "n_regs", None),
                        "n_spills": getattr(compiled, "n_spills", None),
                        "shared_bytes": getattr(md, "shared", None),
                        "num_warps": getattr(md, "num_warps", None),
                        "num_stages": getattr(md, "num_stages", None),
                        "ptx_len": len(compiled.asm.get("ptx", "")) if hasattr(compiled, "asm") else 0,
                        "cubin_len": len(compiled.asm.get("cubin", b"")) if hasattr(compiled, "asm") else 0,
                    }
                    break
        if meta:
            break
    print(json.dumps(meta))
    return 0


def _worker_cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Internal isolated worker for KernelLab gates.")
    parser.add_argument("--_worker", required=True, choices=["sanitizer", "bench", "ncu", "ptxas"])
    parser.add_argument("--task", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--no-heldout", action="store_true")
    args = parser.parse_args(argv)

    if args._worker == "sanitizer":
        return _run_worker_sanitizer(args.task, args.candidate)
    if args._worker == "bench":
        return _run_worker_bench(args.task, args.candidate, args.warmup, args.iters, not args.no_heldout)
    if args._worker == "ncu":
        return _run_worker_ncu(args.task, args.candidate)
    if args._worker == "ptxas":
        return _run_worker_ptxas(args.task, args.candidate)
    return 1


if __name__ == "__main__":
    sys.exit(_worker_cli())
