"""Minimal, model-agnostic single-loop evolutionary runner for Anumana-KernelLab.

Plugs any coding agent or LLM API into the immutable KernelLab verify + bench gates:
  - OpenAI-compatible HTTP endpoint (--provider openai, OPENAI_API_KEY / OPENAI_BASE_URL)
  - Anthropic Messages API (--provider anthropic, ANTHROPIC_API_KEY)
  - Any external CLI agent or script (--cmd "<command template>") such as Claude Code,
    Codex, Antigravity, Aider, Cursor, or a local mutator script.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .archive import KernelArchive, record_from_gate_report
from .gates import run_all_gates
from .tasks import get_task

SYSTEM_PROMPT = (
    "You are an expert GPU kernel engineer. Modify the candidate kernel to improve "
    "verified performance while passing all static AST, numerical fuzz, and "
    "compute-sanitizer gates. Return ONLY complete valid Python source code inside "
    "one fenced ```python block. Do not touch verifier or held-out files."
)


def extract_python_block(text: str) -> str:
    """Extract the largest fenced ```python block, or fall back to raw text."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", flags=re.DOTALL)
    return (max(blocks, key=len).strip() if blocks else (text or "").strip()) + "\n"


def build_evolution_prompt(
    *, task: str, generation: int, parent_id: str, candidate_code: str, feedback_text: str
) -> str:
    spec = get_task(task)
    return (
        f"# Anumana-KernelLab Generation {generation}\n"
        f"Task: {spec.name} | Entrypoint: {spec.entrypoint_name}\n"
        f"Description: {spec.description}\nParent candidate: {parent_id}\n\n"
        f"## Redacted Verifier & Archive Feedback\n{feedback_text}\n\n"
        f"## Current Best Candidate Source\n```python\n{candidate_code.rstrip()}\n```\n\n"
        f"Propose one targeted optimization and output the complete module implementing `{spec.entrypoint_name}`."
    )


def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int = 180) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_provider(provider: str, prompt: str, *, model: str, base_url: Optional[str]) -> str:
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        data = _post_json(
            f"{url}/chat/completions",
            {"model": model, "temperature": 0.2, "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]},
            {"Authorization": f"Bearer {key}"},
        )
        return extract_python_block(data["choices"][0]["message"]["content"])
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        url = (base_url or os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")).rstrip("/")
        data = _post_json(
            f"{url}/v1/messages",
            {"model": model, "max_tokens": 8192, "temperature": 0.2, "system": SYSTEM_PROMPT, "messages": [{"role": "user", "content": prompt}]},
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return extract_python_block("\n".join(parts))
    raise ValueError(f"Unsupported provider: {provider!r}")


def _invoke_external_cmd(
    cmd_template: str, *, prompt_file: Path, feedback_file: Path, candidate_in: Path, candidate_out: Path, generation: int, timeout: int = 300
) -> None:
    fmt_vars = {
        "prompt_file": str(prompt_file),
        "feedback_file": str(feedback_file),
        "candidate_in": str(candidate_in),
        "candidate_out": str(candidate_out),
        "generation": str(generation),
    }
    env = {**os.environ, **{f"KERNELLAB_{k.upper()}": v for k, v in fmt_vars.items()}}
    proc = subprocess.run(cmd_template.format(**fmt_vars), shell=True, env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Proposer --cmd failed (rc={proc.returncode}): {proc.stderr[-800:]}")
    if not candidate_out.is_file():
        if proc.stdout.strip():
            candidate_out.write_text(extract_python_block(proc.stdout), encoding="utf-8")
        else:
            shutil.copy2(candidate_in, candidate_out)


def _score_report(report: Dict[str, Any]) -> float:
    ds = (report.get("gate4") or {}).get("dev_summary") or {}
    if ds.get("speedup_geomean") is not None:
        return float(ds["speedup_geomean"])
    return 1.0 if report.get("all_required_passed") else -1.0


def run_evolution_loop(
    *,
    task: str,
    seed_path: str | Path,
    archive_path: str | Path,
    out_dir: str | Path,
    max_gens: int = 3,
    provider: Optional[str] = None,
    model: str = "gpt-4.1",
    base_url: Optional[str] = None,
    cmd: Optional[str] = None,
    device: str = "auto",
    skip_sanitizer: bool = False,
    skip_bench: bool = False,
    skip_heldout: bool = False,
    skip_ncu: bool = True,
    warmup: int = 5,
    iters: int = 30,
    dry_run: bool = False,
    island: str = "single_loop",
) -> Dict[str, Any]:
    """Run closed-loop kernel evolution against the immutable KernelLab verifier."""
    if not cmd and not provider and not dry_run:
        raise ValueError("Specify --cmd '<external agent>' or --provider openai|anthropic.")
    seed = Path(seed_path).resolve()
    if not seed.is_file():
        raise FileNotFoundError(f"Seed candidate not found: {seed}")

    work_dir = Path(out_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    archive = KernelArchive(archive_path)
    best_path = work_dir / "best_candidate.py"
    shutil.copy2(seed, best_path)
    best_id, best_score = f"{task}_gen0_seed", -1.0
    history: List[Dict[str, Any]] = []

    for gen in range(1, max_gens + 1):
        cand_id = f"{task}_gen{gen}"
        feedback_text = archive.render_feedback(task)
        prompt_text = build_evolution_prompt(
            task=task, generation=gen, parent_id=best_id,
            candidate_code=best_path.read_text(encoding="utf-8"), feedback_text=feedback_text,
        )
        prompt_file, feedback_file, cand_out = (
            work_dir / f"gen{gen}_prompt.md",
            work_dir / f"gen{gen}_feedback.txt",
            work_dir / f"gen{gen}_candidate.py",
        )
        prompt_file.write_text(prompt_text, encoding="utf-8")
        feedback_file.write_text(feedback_text, encoding="utf-8")

        if cmd:
            _invoke_external_cmd(cmd, prompt_file=prompt_file, feedback_file=feedback_file, candidate_in=best_path, candidate_out=cand_out, generation=gen)
        elif dry_run:
            shutil.copy2(best_path, cand_out)
        else:
            cand_out.write_text(_call_provider(str(provider), prompt_text, model=model, base_url=base_url), encoding="utf-8")

        if dry_run:
            history.append({"gen": gen, "candidate_id": cand_id, "parent_id": best_id, "candidate_path": str(cand_out), "prompt_path": str(prompt_file), "dry_run": True, "kept": False})
            continue

        report = run_all_gates(
            task, cand_out, skip_sanitizer=skip_sanitizer, skip_bench=skip_bench,
            skip_heldout=skip_heldout, skip_ncu=skip_ncu, device=device, warmup=warmup, iters=iters,
        )
        rec = record_from_gate_report(report, candidate_id=cand_id, parent_id=best_id, island=island, hypothesis=f"gen{gen} via {cmd or provider}")
        archive.append(rec)

        passed, score = bool(report.get("all_required_passed")), _score_report(report)
        kept = passed and score > best_score
        if kept:
            shutil.copy2(cand_out, best_path)
            best_id, best_score = cand_id, score
        history.append({"gen": gen, "candidate_id": cand_id, "parent_id": rec.parent_id, "passed": passed, "failed_at": report.get("failed_at"), "score": score, "kept": kept, "candidate_path": str(cand_out)})

    return {
        "task": task,
        "provider": provider or ("cmd" if cmd else "dry_run"),
        "dry_run": dry_run,
        "archive_path": str(archive.path),
        "best_candidate_id": best_id,
        "best_candidate_path": str(best_path),
        "best_score": best_score,
        "generations": history,
    }
