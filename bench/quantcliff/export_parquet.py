"""Apache Parquet + HF Dataset Viewer + PrimeIntellect/verifiers exporter for QuantCliff-128K."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from .config import EVAL_ONLY_CANARY, EVAL_ONLY_LICENSE_NOTICE
from .schemas import (
    QUANTCLIFF_PARQUET_SCHEMA,
    normalize_to_parquet_row,
    validate_parquet_row,
)


class ParquetDependencyError(RuntimeError):
    """Raised when Apache Parquet export is requested without pyarrow installed."""


def _import_pyarrow(
    pa_module: Any = None,
    pq_module: Any = None,
) -> tuple[Any, Any]:
    if pa_module is not None and pq_module is not None:
        return pa_module, pq_module
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        return pa, pq
    except ImportError as exc:
        raise ParquetDependencyError(
            "pyarrow is required to read or write Apache Parquet files. "
            "Install it with `pip install pyarrow` or `uv pip install pyarrow`, "
            "or pass --allow-jsonl-fallback for JSONL output."
        ) from exc


def _build_arrow_schema(pa: Any) -> Any:
    type_map = {
        "string": pa.string(),
        "int64": pa.int64(),
        "float64": pa.float64(),
        "bool": pa.bool_(),
    }
    fields = [
        pa.field(spec.name, type_map[spec.arrow_type], nullable=spec.nullable)
        for spec in QUANTCLIFF_PARQUET_SCHEMA
    ]
    metadata = {
        b"dataset": b"QuantCliff-128K",
        b"eval_only": b"true",
        b"canary": EVAL_ONLY_CANARY.encode("utf-8"),
        b"license_notice": EVAL_ONLY_LICENSE_NOTICE.encode("utf-8"),
    }
    return pa.schema(fields, metadata=metadata)


def _write_parquet_rows(
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    pa_module: Any = None,
    pq_module: Any = None,
) -> None:
    pa, pq = _import_pyarrow(pa_module, pq_module)
    schema = _build_arrow_schema(pa)
    columns = {spec.name: [row[spec.name] for row in rows] for spec in QUANTCLIFF_PARQUET_SCHEMA}
    table = pa.table(columns, schema=schema)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(out_path), compression="snappy")


def _write_jsonl_rows(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_eval_rows(
    path: Path | str,
    *,
    pa_module: Any = None,
    pq_module: Any = None,
) -> list[dict[str, Any]]:
    """Load exported QuantCliff rows from either a .parquet or .jsonl file."""
    p = Path(path)
    if p.suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    if p.suffix == ".parquet":
        _, pq = _import_pyarrow(pa_module, pq_module)
        table = pq.read_table(str(p))
        return table.to_pylist()
    raise ValueError(f"Unsupported dataset format {p.suffix!r}; expected .parquet or .jsonl")


def build_stratified_lite_split(
    rows: list[dict[str, Any]],
    *,
    target_size: int = 300,
    seed: str = "202612",
) -> list[dict[str, Any]]:
    """Deterministically stratify QuantCliff-Lite-300 across pillar, subtier, language, bucket, and depth."""
    if not rows or target_size <= 0:
        return []
    if len(rows) <= target_size:
        out = [dict(r, split="lite_300") for r in rows]
        return sorted(out, key=lambda r: (r["pillar"], r["task_id"]))

    strata: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["pillar"],
            row.get("subtier", ""),
            row["language"],
            row["context_bucket_tokens"],
            round(float(row["needle_depth"]), 2),
        )
        strata.setdefault(key, []).append(row)

    for key, items in strata.items():
        items.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['task_id']}".encode("utf-8")).hexdigest())

    total = len(rows)
    allocations: dict[tuple[Any, ...], int] = {}
    remainders: list[tuple[float, tuple[Any, ...]]] = []
    allocated = 0
    for key, items in sorted(strata.items()):
        exact = (len(items) / total) * target_size
        base = min(len(items), max(1, int(exact))) if target_size >= len(strata) else min(len(items), int(exact))
        allocations[key] = base
        allocated += base
        remainders.append((exact - base, key))

    if allocated < target_size:
        remainders.sort(reverse=True)
        while allocated < target_size:
            progressed = False
            for _, key in remainders:
                if allocated >= target_size:
                    break
                if allocations[key] < len(strata[key]):
                    allocations[key] += 1
                    allocated += 1
                    progressed = True
            if not progressed:
                break
    elif allocated > target_size:
        # Unbounded deterministic trim: first reduce strata with >1 item, then >=1 if needed
        while allocated > target_size:
            by_alloc = sorted(strata.keys(), key=lambda k: (allocations[k], len(strata[k]), k), reverse=True)
            trimmed = False
            for key in by_alloc:
                if allocated <= target_size:
                    break
                if allocations[key] > 1:
                    allocations[key] -= 1
                    allocated -= 1
                    trimmed = True
            if not trimmed:
                for key in by_alloc:
                    if allocated <= target_size:
                        break
                    if allocations[key] > 0:
                        allocations[key] -= 1
                        allocated -= 1
                        trimmed = True
            if not trimmed:
                break

    selected: list[dict[str, Any]] = []
    for key in sorted(strata.keys()):
        take = allocations[key]
        for row in strata[key][:take]:
            copy_row = dict(row)
            copy_row["split"] = "lite_300"
            selected.append(copy_row)

    selected.sort(key=lambda r: (r["pillar"], r["task_id"]))
    return selected[:target_size]


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_pillar: dict[str, int] = {}
    by_subtier: dict[str, int] = {}
    by_language: dict[str, int] = {}
    by_bucket: dict[str, int] = {}
    for r in rows:
        p = str(r["pillar"])
        by_pillar[p] = by_pillar.get(p, 0) + 1
        st = str(r.get("subtier") or "")
        by_subtier[st] = by_subtier.get(st, 0) + 1
        lang = str(r["language"])
        by_language[lang] = by_language.get(lang, 0) + 1
        b = int(r["context_bucket_tokens"])
        if b > 0:
            by_bucket[str(b)] = by_bucket.get(str(b), 0) + 1
    return {
        "row_count": len(rows),
        "by_pillar": by_pillar,
        "by_subtier": by_subtier,
        "by_language": by_language,
        "kv128k_buckets": by_bucket,
    }


def _build_verifiers_metadata(full_rel: str, lite_rel: str) -> dict[str, Any]:
    """Metadata descriptor compatible with PrimeIntellect/verifiers and HF Dataset Viewer."""
    return {
        "name": "QuantCliff-128K",
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
        "license_notice": EVAL_ONLY_LICENSE_NOTICE,
        "hf_dataset_viewer_configs": [
            {
                "config_name": "QuantCliff-128K",
                "default": True,
                "data_files": [{"split": "test", "path": full_rel}],
            },
            {
                "config_name": "QuantCliff-Lite-300",
                "data_files": [{"split": "test", "path": lite_rel}],
            },
        ],
        "verifiers_interface": {
            "prompt_column": "prompt",
            "info_columns": [
                "task_id",
                "pillar",
                "subtier",
                "language",
                "starter_code",
                "reference_solution",
                "test_suite",
                "tools_json",
                "env_spec_json",
                "context_bucket_tokens",
                "needle_depth",
                "metadata_json",
            ],
            "eval_only_column": "eval_only",
            "canary_column": "canary",
            "rubric": "bench.quantcliff.verifiers_adapter:grade_completion",
            "tool_rubric": "bench.quantcliff.verifiers_adapter:grade_tool_trajectory",
        },
    }


def _build_hf_dataset_card(full_rel: str, lite_rel: str, full_summary: dict[str, Any], lite_summary: dict[str, Any]) -> str:
    """Build HF Dataset Card README.md with YAML configs so HF Viewer separates full and lite splits."""
    return (
        "---\n"
        "pretty_name: QuantCliff-128K\n"
        "license: other\n"
        "task_categories:\n"
        "  - text-generation\n"
        "tags:\n"
        "  - evaluation\n"
        "  - benchmark\n"
        "  - quantization\n"
        "  - long-context\n"
        "  - eval-only\n"
        "configs:\n"
        "  - config_name: QuantCliff-128K\n"
        "    default: true\n"
        "    data_files:\n"
        "      - split: test\n"
        f"        path: {full_rel}\n"
        "  - config_name: QuantCliff-Lite-300\n"
        "    data_files:\n"
        "      - split: test\n"
        f"        path: {lite_rel}\n"
        "---\n\n"
        "# QuantCliff-128K\n\n"
        f"**Evaluation and Diagnostic Benchmark Only** (`eval_only: true`, canary: `{EVAL_ONLY_CANARY}`).\n\n"
        f"{EVAL_ONLY_LICENSE_NOTICE}\n\n"
        "## Dataset Configurations\n\n"
        f"- `QuantCliff-128K` (`{full_rel}`): {full_summary['row_count']} verified rows.\n"
        f"- `QuantCliff-Lite-300` (`{lite_rel}`): {lite_summary['row_count']} stratified rows.\n\n"
        "## Verifiers Integration\n\n"
        "Programmatic grading is exposed via `bench.quantcliff.verifiers_adapter:grade_completion` "
        "and `bench.quantcliff.verifiers_adapter:grade_tool_trajectory`.\n"
    )


def export_dataset(
    verified_records: list[dict[str, Any]],
    out_dir: Path | str,
    *,
    lite_size: int = 300,
    require_parquet: bool = True,
    write_jsonl_mirror: bool = False,
    pa_module: Any = None,
    pq_module: Any = None,
) -> dict[str, Any]:
    """Validate and export QuantCliff-128K (full) and QuantCliff-Lite-300 (stratified) splits."""
    if not verified_records:
        raise ValueError("Cannot export empty verified_records list")

    full_rows: list[dict[str, Any]] = []
    for rec in verified_records:
        if "mutants_json" in rec and "eval_only" in rec and "canary" in rec and "license_notice" in rec:
            row = dict(rec)
            row["split"] = "full"
        else:
            row = normalize_to_parquet_row(
                rec,
                split="full",
                source_model=str(rec.get("source_model") or ""),
                mutation_kill_rate=float(rec.get("mutation_kill_rate", 1.0)),
                qa_score=float(
                    0.0
                    if ("qa_score" in rec and rec["qa_score"] is None)
                    else rec.get("qa_score", 5.0)
                ),
                context_bucket_tokens=int(rec.get("context_bucket_tokens") or 0),
                measured_prompt_tokens=int(rec.get("measured_prompt_tokens") or 0),
                tokenizer_name=str(rec.get("tokenizer_name") or "qwen4_fallback_regex_v1"),
                needle_depth=float(rec.get("needle_depth", -1.0)),
            )
        errs = validate_parquet_row(row)
        if errs:
            raise ValueError(f"Task {row.get('task_id')!r} failed Parquet row validation: {errs}")
        full_rows.append(row)

    full_rows.sort(key=lambda r: (r["pillar"], r["task_id"]))
    lite_rows = build_stratified_lite_split(full_rows, target_size=lite_size)

    root = Path(out_dir)
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    parquet_written = False
    full_parquet = data_dir / "quantcliff_128k-test.parquet"
    lite_parquet = data_dir / "quantcliff_lite_300-test.parquet"
    full_jsonl = data_dir / "quantcliff_128k-test.jsonl"
    lite_jsonl = data_dir / "quantcliff_lite_300-test.jsonl"

    try:
        _write_parquet_rows(full_rows, full_parquet, pa_module=pa_module, pq_module=pq_module)
        _write_parquet_rows(lite_rows, lite_parquet, pa_module=pa_module, pq_module=pq_module)
        parquet_written = True
    except ParquetDependencyError:
        if require_parquet:
            raise

    if write_jsonl_mirror or not parquet_written:
        _write_jsonl_rows(full_rows, full_jsonl)
        _write_jsonl_rows(lite_rows, lite_jsonl)

    files_meta: dict[str, Any] = {}
    for label, p in (
        ("full_parquet", full_parquet),
        ("lite_parquet", lite_parquet),
        ("full_jsonl", full_jsonl),
        ("lite_jsonl", lite_jsonl),
    ):
        if p.exists():
            files_meta[label] = {
                "path": str(p.relative_to(root)),
                "bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            }

    full_rel = "data/quantcliff_128k-test.parquet" if parquet_written else "data/quantcliff_128k-test.jsonl"
    lite_rel = "data/quantcliff_lite_300-test.parquet" if parquet_written else "data/quantcliff_lite_300-test.jsonl"

    full_summary = _summarize_rows(full_rows)
    lite_summary = _summarize_rows(lite_rows)

    verifiers_cfg = _build_verifiers_metadata(full_rel, lite_rel)
    (root / "verifiers_config.json").write_text(json.dumps(verifiers_cfg, indent=2) + "\n", encoding="utf-8")

    readme_text = _build_hf_dataset_card(full_rel, lite_rel, full_summary, lite_summary)
    (root / "README.md").write_text(readme_text, encoding="utf-8")

    manifest = {
        "dataset": "QuantCliff-128K",
        "exported_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
        "license_notice": EVAL_ONLY_LICENSE_NOTICE,
        "parquet_written": parquet_written,
        "full": full_summary,
        "lite_300": lite_summary,
        "files": files_meta,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
