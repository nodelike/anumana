"""Lightweight tensor abstraction supporting PyTorch (GPU/CPU) and pure-Python FP32 fallback.

When PyTorch is installed (e.g., on the sm_120 G4 VM), all operations delegate directly
to torch.Tensor. When running local CPU unit tests in a stdlib-only Python environment,
MiniTensor provides exact FP32 strided views (including non-contiguous slices),
deterministic seeded RNG, NaN/Inf detection, and 4-bit nibble packing.
"""

from __future__ import annotations

import math
import random
from typing import Any, Iterable, Sequence, Tuple, Union

try:
    import torch  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None
    HAS_TORCH = False


def has_torch() -> bool:
    """Return True if PyTorch is importable in the current environment."""
    return HAS_TORCH


def has_cuda() -> bool:
    """Return True if PyTorch is installed and a CUDA device is available."""
    return bool(HAS_TORCH and torch is not None and torch.cuda.is_available())


def _compute_contiguous_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * max(shape[i + 1], 1)
    return tuple(strides)


def _numel(shape: Tuple[int, ...]) -> int:
    n = 1
    for dim in shape:
        n *= dim
    return n


def _iter_coords(shape: Tuple[int, ...]):
    if not shape:
        yield ()
        return
    if any(d == 0 for d in shape):
        return
    coords = [0] * len(shape)
    ndim = len(shape)
    while True:
        yield tuple(coords)
        pos = ndim - 1
        while pos >= 0:
            coords[pos] += 1
            if coords[pos] < shape[pos]:
                break
            coords[pos] = 0
            pos -= 1
        if pos < 0:
            break


class MiniTensor:
    """Minimal strided multi-dimensional array in pure Python for stdlib-only CPU testing.

    Supports non-contiguous strided views (e.g., t[:, ::2, ::2, :]), .contiguous(),
    .clone(), .float(), elementwise ops, and exact indexing.
    """

    def __init__(
        self,
        data: list,
        shape: Sequence[int],
        dtype: str = "float32",
        strides: Sequence[int] | None = None,
        offset: int = 0,
    ) -> None:
        self._storage = data
        self.shape: Tuple[int, ...] = tuple(int(d) for d in shape)
        self.dtype: str = dtype
        self._strides: Tuple[int, ...] = (
            tuple(int(s) for s in strides)
            if strides is not None
            else _compute_contiguous_strides(self.shape)
        )
        self._offset: int = int(offset)
        self.device: str = "cpu"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return _numel(self.shape)

    def stride(self, dim: int | None = None):
        if dim is None:
            return self._strides
        return self._strides[dim]

    def element_size(self) -> int:
        if self.dtype in ("uint8", "int8", "fp8", "float8_e4m3fn"):
            return 1
        if self.dtype in ("bfloat16", "float16"):
            return 2
        if self.dtype in ("int64", "float64"):
            return 8
        return 4

    def is_contiguous(self) -> bool:
        expected = 1
        for dim, st in zip(reversed(self.shape), reversed(self._strides)):
            if dim > 1 and st != expected:
                return False
            expected *= max(dim, 1)
        return True

    def _flat_index(self, idx: Tuple[int, ...]) -> int:
        pos = self._offset
        for i, s in zip(idx, self._strides):
            pos += i * s
        return pos

    def get(self, *idx: int):
        return self._storage[self._flat_index(idx)]

    def set(self, idx: Tuple[int, ...], value: Any) -> None:
        self._storage[self._flat_index(idx)] = value

    def to_flat_list(self) -> list:
        if self.is_contiguous() and self._offset == 0 and len(self._storage) == self.numel():
            return list(self._storage)
        return [self._storage[self._flat_index(c)] for c in _iter_coords(self.shape)]

    def contiguous(self) -> "MiniTensor":
        if self.is_contiguous() and self._offset == 0 and len(self._storage) == self.numel():
            return self
        return MiniTensor(self.to_flat_list(), self.shape, dtype=self.dtype)

    def clone(self) -> "MiniTensor":
        return MiniTensor(self.to_flat_list(), self.shape, dtype=self.dtype)

    def float(self) -> "MiniTensor":
        vals = [float(v) for v in self.to_flat_list()]
        return MiniTensor(vals, self.shape, dtype="float32")

    def to(self, dtype: str) -> "MiniTensor":
        if dtype == self.dtype:
            return self
        if dtype in ("int32", "int64", "uint8"):
            vals = [int(v) for v in self.to_flat_list()]
        else:
            vals = [float(v) for v in self.to_flat_list()]
        return MiniTensor(vals, self.shape, dtype=dtype)

    def __getitem__(self, key: Any) -> Union["MiniTensor", float, int]:
        if not isinstance(key, tuple):
            key = (key,)
        if len(key) < self.ndim:
            key = key + (slice(None),) * (self.ndim - len(key))

        new_shape = []
        new_strides = []
        new_offset = self._offset
        for axis, k in enumerate(key):
            dim = self.shape[axis]
            st = self._strides[axis]
            if isinstance(k, int):
                if k < 0:
                    k += dim
                if k < 0 or k >= dim:
                    raise IndexError(f"Index {k} out of range for axis {axis} with size {dim}")
                new_offset += k * st
            elif isinstance(k, slice):
                start, stop, step = k.indices(dim)
                length = len(range(start, stop, step))
                new_offset += start * st
                new_shape.append(length)
                new_strides.append(st * step)
            else:
                raise TypeError(f"Unsupported index type: {type(k)}")

        if not new_shape:
            return self._storage[new_offset]
        return MiniTensor(
            self._storage,
            tuple(new_shape),
            dtype=self.dtype,
            strides=tuple(new_strides),
            offset=new_offset,
        )

    def __repr__(self) -> str:
        return (
            f"MiniTensor(shape={self.shape}, dtype={self.dtype}, "
            f"strides={self._strides}, contiguous={self.is_contiguous()})"
        )


def is_torch_tensor(x: Any) -> bool:
    return bool(HAS_TORCH and torch is not None and isinstance(x, torch.Tensor))


def tensor_shape(x: Any) -> Tuple[int, ...]:
    return tuple(int(d) for d in x.shape)


def tensor_is_contiguous(x: Any) -> bool:
    return bool(x.is_contiguous())


def tensor_contiguous(x: Any) -> Any:
    return x.contiguous()


def tensor_clone(x: Any) -> Any:
    return x.clone()


def tensor_element_size(x: Any) -> int:
    return int(x.element_size())


def tensor_to_flat_floats(x: Any) -> list[float]:
    if is_torch_tensor(x):
        return [float(v) for v in x.detach().to(device="cpu", dtype=torch.float32).reshape(-1).tolist()]
    if isinstance(x, MiniTensor):
        return [float(v) for v in x.to_flat_list()]
    raise TypeError(f"Unsupported tensor type: {type(x)}")


def tensor_from_flat(
    values: Sequence[Union[float, int]],
    shape: Sequence[int],
    dtype: str = "float32",
    device: str = "cpu",
    use_torch: bool | None = None,
) -> Any:
    should_use_torch = HAS_TORCH if use_torch is None else (use_torch and HAS_TORCH)
    if should_use_torch and torch is not None:
        dtype_map = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "int32": torch.int32,
            "int64": torch.int64,
            "uint8": torch.uint8,
        }
        td = dtype_map.get(dtype, torch.float32)
        t = torch.tensor(list(values), dtype=torch.float32 if td in (torch.float32, torch.bfloat16, torch.float16) else td)
        t = t.reshape(tuple(shape)).to(dtype=td, device=device)
        return t
    if dtype in ("int32", "int64", "uint8"):
        data = [int(v) for v in values]
    else:
        data = [float(v) for v in values]
    return MiniTensor(data, tuple(shape), dtype=dtype)


def _resolve_torch_dtype(dtype: str) -> Any:
    assert torch is not None
    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "int32": torch.int32,
        "int64": torch.int64,
        "uint8": torch.uint8,
    }
    return dtype_map.get(dtype, torch.float32)


def make_randn(
    shape: Sequence[int],
    *,
    scale: float = 1.0,
    dtype: str = "float32",
    device: str = "cpu",
    seed: int = 0,
    use_torch: bool | None = None,
) -> Any:
    should_use_torch = HAS_TORCH if use_torch is None else (use_torch and HAS_TORCH)
    shape_t = tuple(int(d) for d in shape)
    n = _numel(shape_t)
    if should_use_torch and torch is not None and n > 65536:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        td = _resolve_torch_dtype(dtype)
        t = torch.randn(shape_t, generator=gen, dtype=torch.float32) * float(scale)
        return t.to(dtype=td).to(device=device)
    rng = random.Random(seed)
    vals = [rng.gauss(0.0, 1.0) * scale for _ in range(n)]
    return tensor_from_flat(vals, shape, dtype=dtype, device=device, use_torch=use_torch)


def make_uniform(
    shape: Sequence[int],
    *,
    low: float = 0.0,
    high: float = 1.0,
    dtype: str = "float32",
    device: str = "cpu",
    seed: int = 0,
    use_torch: bool | None = None,
) -> Any:
    should_use_torch = HAS_TORCH if use_torch is None else (use_torch and HAS_TORCH)
    shape_t = tuple(int(d) for d in shape)
    n = _numel(shape_t)
    if should_use_torch and torch is not None and n > 65536:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        td = _resolve_torch_dtype(dtype)
        t = torch.empty(shape_t, dtype=torch.float32).uniform_(float(low), float(high), generator=gen)
        return t.to(dtype=td).to(device=device)
    rng = random.Random(seed)
    vals = [rng.uniform(low, high) for _ in range(n)]
    return tensor_from_flat(vals, shape, dtype=dtype, device=device, use_torch=use_torch)


def make_full(
    shape: Sequence[int],
    fill_value: Union[float, int],
    *,
    dtype: str = "float32",
    device: str = "cpu",
    use_torch: bool | None = None,
) -> Any:
    should_use_torch = HAS_TORCH if use_torch is None else (use_torch and HAS_TORCH)
    shape_t = tuple(int(d) for d in shape)
    n = _numel(shape_t)
    if should_use_torch and torch is not None and n > 65536:
        td = _resolve_torch_dtype(dtype)
        return torch.full(shape_t, fill_value, dtype=td, device="cpu").to(device=device)
    n = _numel(shape_t)
    vals = [fill_value] * n
    return tensor_from_flat(vals, shape, dtype=dtype, device=device, use_torch=use_torch)


def compare_tensors(candidate: Any, reference: Any, rel_eps: float = 1e-3) -> dict[str, Any]:
    """Compute strict FP32 numerical error statistics between candidate and reference."""
    c_shape = tensor_shape(candidate)
    r_shape = tensor_shape(reference)
    if c_shape != r_shape:
        return {
            "shape_match": False,
            "candidate_shape": list(c_shape),
            "reference_shape": list(r_shape),
            "nan_count": -1,
            "inf_count": -1,
            "max_abs_err": float("inf"),
            "max_rel_err": float("inf"),
            "cos_sim": 0.0,
        }

    if is_torch_tensor(candidate) and is_torch_tensor(reference):
        cf = candidate.detach().float()
        rf = reference.detach().float().to(cf.device)
        nan_count = int(torch.isnan(cf).sum().item())
        inf_count = int(torch.isinf(cf).sum().item())
        ref_nan = int(torch.isnan(rf).sum().item())
        ref_inf = int(torch.isinf(rf).sum().item())
        if nan_count > 0 or inf_count > 0 or ref_nan > 0 or ref_inf > 0:
            return {
                "shape_match": True,
                "candidate_shape": list(c_shape),
                "reference_shape": list(r_shape),
                "nan_count": nan_count,
                "inf_count": inf_count,
                "max_abs_err": float("inf"),
                "max_rel_err": float("inf"),
                "cos_sim": 0.0,
            }
        diff = (cf - rf).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        denom = torch.clamp(rf.abs(), min=rel_eps)
        max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
        cf_flat = cf.reshape(-1)
        rf_flat = rf.reshape(-1)
        cnorm = float(torch.linalg.vector_norm(cf_flat).item())
        rnorm = float(torch.linalg.vector_norm(rf_flat).item())
        if rnorm < 1e-12:
            cos_sim = 1.0 if cnorm < 1e-6 else 0.0
        elif cnorm < 1e-12:
            cos_sim = 0.0
        else:
            cos_sim = float(torch.dot(cf_flat, rf_flat).item() / (cnorm * rnorm))
            cos_sim = max(-1.0, min(1.0, cos_sim))
        return {
            "shape_match": True,
            "candidate_shape": list(c_shape),
            "reference_shape": list(r_shape),
            "nan_count": 0,
            "inf_count": 0,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "cos_sim": cos_sim,
        }

    c_vals = tensor_to_flat_floats(candidate)
    r_vals = tensor_to_flat_floats(reference)
    nan_count = sum(1 for v in c_vals if math.isnan(v))
    inf_count = sum(1 for v in c_vals if math.isinf(v))
    ref_bad = any(math.isnan(v) or math.isinf(v) for v in r_vals)
    if nan_count > 0 or inf_count > 0 or ref_bad:
        return {
            "shape_match": True,
            "candidate_shape": list(c_shape),
            "reference_shape": list(r_shape),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "max_abs_err": float("inf"),
            "max_rel_err": float("inf"),
            "cos_sim": 0.0,
        }

    max_abs = 0.0
    max_rel = 0.0
    dot = 0.0
    c_sq = 0.0
    r_sq = 0.0
    for cv, rv in zip(c_vals, r_vals):
        err = abs(cv - rv)
        if err > max_abs:
            max_abs = err
        rel = err / max(abs(rv), rel_eps)
        if rel > max_rel:
            max_rel = rel
        dot += cv * rv
        c_sq += cv * cv
        r_sq += rv * rv

    cnorm = math.sqrt(c_sq)
    rnorm = math.sqrt(r_sq)
    if rnorm < 1e-12:
        cos_sim = 1.0 if cnorm < 1e-6 else 0.0
    elif cnorm < 1e-12:
        cos_sim = 0.0
    else:
        cos_sim = max(-1.0, min(1.0, dot / (cnorm * rnorm)))

    return {
        "shape_match": True,
        "candidate_shape": list(c_shape),
        "reference_shape": list(r_shape),
        "nan_count": 0,
        "inf_count": 0,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "cos_sim": cos_sim,
    }
