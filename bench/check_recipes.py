#!/usr/bin/env python3
"""Validate hardware/devices.json, recipes/**/*.json, and Markdown docs for registry compliance."""

import argparse
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import export_registry  # noqa: E402

ROOT = SCRIPT_DIR.parent
KV_FLOOR_TOKENS = 131072
KV_FLOOR_ABOVE_VRAM_GB = 8
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
EM_DASH = "\u2014"


def validate_devices(devices_path: Path) -> tuple[dict[str, dict], list[str]]:
    errors: list[str] = []
    devices_map: dict[str, dict] = {}
    if not devices_path.exists():
        return devices_map, [f"{devices_path}: missing devices file"]
    try:
        raw = json.loads(devices_path.read_text(encoding="utf-8"))
    except ValueError as e:
        return devices_map, [f"{devices_path}: invalid JSON ({e})"]

    items = raw.get("devices")
    if not isinstance(items, list) or not items:
        return devices_map, [f"{devices_path}: expected non-empty 'devices' list"]

    required_keys = {
        "id",
        "device",
        "os",
        "chip",
        "gpu_cores",
        "vendor",
        "backend",
        "vram_gb",
        "bandwidth_gb_s",
        "match",
        "notes",
    }

    for idx, d in enumerate(items):
        label = f"{devices_path}[{idx}]"
        if not isinstance(d, dict):
            errors.append(f"{label}: device entry must be an object")
            continue
        missing = sorted(required_keys - set(d))
        if missing:
            errors.append(f"{label} ({d.get('id', '?')}): missing keys {missing}")
            continue
        dev_id = d["id"]
        if not isinstance(dev_id, str) or not dev_id:
            errors.append(f"{label}: id must be a non-empty string")
            continue
        if dev_id in devices_map:
            errors.append(f"{label}: duplicate device id {dev_id!r}")
            continue
        devices_map[dev_id] = d

        if d["gpu_cores"] is not None and (isinstance(d["gpu_cores"], bool) or not isinstance(d["gpu_cores"], int) or d["gpu_cores"] <= 0):
            errors.append(f"{dev_id}: gpu_cores must be a positive int or null")
        if d["vram_gb"] is not None and (isinstance(d["vram_gb"], bool) or not isinstance(d["vram_gb"], (int, float)) or d["vram_gb"] <= 0):
            errors.append(f"{dev_id}: vram_gb must be a positive number or null")
        if d["bandwidth_gb_s"] is not None and (
            isinstance(d["bandwidth_gb_s"], bool) or not isinstance(d["bandwidth_gb_s"], (int, float)) or d["bandwidth_gb_s"] <= 0
        ):
            errors.append(f"{dev_id}: bandwidth_gb_s must be a positive number or null")
        if not isinstance(d["vendor"], str) or not d["vendor"]:
            errors.append(f"{dev_id}: vendor must be a non-empty string")
        if not isinstance(d["backend"], str) or not d["backend"]:
            errors.append(f"{dev_id}: backend must be a non-empty string")

        m = d["match"]
        if not isinstance(m, dict) or not {"backend", "name", "names", "vramGb"} <= set(m):
            errors.append(f"{dev_id}: match must contain backend, name, names, vramGb")
        else:
            if m["backend"] != d["backend"]:
                errors.append(f"{dev_id}: match.backend ({m['backend']!r}) != backend ({d['backend']!r})")
            if m["vramGb"] != d["vram_gb"]:
                errors.append(f"{dev_id}: match.vramGb ({m['vramGb']!r}) != vram_gb ({d['vram_gb']!r})")
            if not isinstance(m["names"], list) or not m["names"] or not all(isinstance(x, str) and x for x in m["names"]):
                errors.append(f"{dev_id}: match.names must be a non-empty list of strings")

    return devices_map, errors


def validate_recipe(recipe_path: Path, devices_map: dict[str, dict], root: Path) -> list[str]:
    errors: list[str] = []
    rel = recipe_path.relative_to(root)
    try:
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    except ValueError as e:
        return [f"{rel}: invalid JSON ({e})"]

    if not isinstance(recipe, dict):
        return [f"{rel}: recipe must be a JSON object"]

    device_id = recipe.get("device")
    if device_id not in devices_map:
        return [f"{rel}: unknown device {device_id!r} (not in hardware/devices.json)"]
    device = devices_map[device_id]

    ms = recipe.get("model_settings")
    if not isinstance(ms, dict):
        return [f"{rel}: missing model_settings object"]

    ctx = ms.get("max_context_window")
    seqs = recipe.get("seqs", 1)
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx <= 0:
        errors.append(f"{rel}: model_settings.max_context_window must be a positive integer")
        ctx = 0
    if isinstance(seqs, bool) or not isinstance(seqs, int) or seqs <= 0:
        errors.append(f"{rel}: seqs must be a positive integer")
        seqs = 1

    # 1. 128K KV floor for devices with > 8 GB VRAM
    vram_gb = device.get("vram_gb")
    kv_tokens = ctx * seqs + 1024 * seqs
    if vram_gb is not None and vram_gb > KV_FLOOR_ABOVE_VRAM_GB and kv_tokens < KV_FLOOR_TOKENS:
        errors.append(
            f"{rel}: KV tokens {kv_tokens} (ctx={ctx}, seqs={seqs}) on {vram_gb} GB VRAM "
            f"is below the {KV_FLOOR_TOKENS} floor for devices > {KV_FLOOR_ABOVE_VRAM_GB} GB"
        )

    # 2. No output or thinking caps
    if ms.get("thinking_budget_enabled") is True:
        errors.append(f"{rel}: thinking_budget_enabled must be false or absent")
    if "thinking_budget_tokens" in ms:
        errors.append(f"{rel}: thinking_budget_tokens must not be set")
    if "max_tokens" in ms and ms["max_tokens"] is not None:
        mt = ms["max_tokens"]
        if isinstance(mt, bool) or not isinstance(mt, int) or mt < ctx:
            errors.append(f"{rel}: max_tokens ({mt!r}) must be absent or >= max_context_window ({ctx})")

    # 3. Pinned 40-char hex weights_revision
    rev = recipe.get("weights_revision")
    if not isinstance(rev, str) or not SHA40_RE.fullmatch(rev):
        errors.append(f"{rel}: weights_revision must be a 40-char lowercase hex SHA (got {rev!r})")

    # 4. oMLX cache isolation and pinned pip wheels
    engine = str(recipe.get("engine") or "").lower()
    if engine == "omlx":
        cmd = recipe.get("command")
        if not isinstance(cmd, list) or not all(isinstance(x, str) for x in cmd):
            errors.append(f"{rel}: oMLX recipe must define command as a list of strings")
        else:
            for flag in ("--no-hf-cache", "--no-cache", "--headless"):
                if flag not in cmd:
                    errors.append(f"{rel}: oMLX command missing required isolation flag {flag}")
        env = recipe.get("env")
        if not isinstance(env, dict):
            errors.append(f"{rel}: oMLX recipe must define env object")
        else:
            if env.get("HF_HUB_OFFLINE") != "1":
                errors.append(f"{rel}: oMLX env must set HF_HUB_OFFLINE='1'")
            if str(env.get("OMLX_HF_CACHE_ENABLED", "")).lower() != "false":
                errors.append(f"{rel}: oMLX env must set OMLX_HF_CACHE_ENABLED='false'")
        pip_specs = recipe.get("pip")
        if not isinstance(pip_specs, list) or not pip_specs or not all(isinstance(x, str) and "https://" in x and ".whl" in x for x in pip_specs):
            errors.append(f"{rel}: oMLX recipe must pin at least one https wheel URL in pip")

    # 5. Verify export_registry.py produces a valid host launch JSON and deterministic 12-hex pin
    if not errors:
        try:
            launch = export_registry.build_launch(recipe, devices_map)
            if launch.get("kind") != "host":
                errors.append(f"{rel}: exported launch kind must be 'host'")
            cfg = launch.get("config") or {}
            if cfg.get("at") != "omlx-home/model_settings.json":
                errors.append(f"{rel}: exported config.at must be 'omlx-home/model_settings.json'")
            parsed_cfg = json.loads(cfg.get("text") or "{}")
            expected_dir = export_registry.model_dir_name(recipe["model_repo"])
            expected_ver = int(recipe.get("model_settings_version", 3))
            if parsed_cfg.get("version") != expected_ver or (parsed_cfg.get("models") or {}).get(expected_dir) != ms:
                errors.append(
                    f"{rel}: exported config.text did not wrap model_settings under version={expected_ver} / {expected_dir}"
                )
            pin1 = export_registry.pin(launch)
            pin2 = export_registry.pin(launch)
            if not HEX12_RE.fullmatch(pin1) or pin1 != pin2:
                errors.append(f"{rel}: exported host pin is invalid or non-deterministic ({pin1!r})")
        except Exception as e:
            errors.append(f"{rel}: export_registry failed ({e})")

    return errors


def validate_markdown_files(root: Path) -> list[str]:
    errors: list[str] = []
    for md_path in sorted(root.rglob("*.md")):
        if any(part == ".git" for part in md_path.parts):
            continue
        text = md_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if EM_DASH in line:
                rel = md_path.relative_to(root)
                errors.append(f"{rel}:{lineno}: contains forbidden em dash (Rule #77)")
    return errors


def check_repo(root: Path = ROOT) -> tuple[int, list[str]]:
    devices_map, errors = validate_devices(root / "hardware" / "devices.json")

    recipes_dir = root / "recipes"
    recipe_files = sorted(recipes_dir.rglob("*.json")) if recipes_dir.exists() else []
    if not recipe_files:
        errors.append("recipes/: no recipe JSON files found")
    for rf in recipe_files:
        errors.extend(validate_recipe(rf, devices_map, root))

    errors.extend(validate_markdown_files(root))
    return len(recipe_files), errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate benchnode devices, recipes, and docs")
    ap.add_argument("--root", default=str(ROOT), help="Repository root directory")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    recipe_count, errors = check_repo(root)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: validated hardware/devices.json, {recipe_count} recipe(s), export_registry, and all Markdown files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
