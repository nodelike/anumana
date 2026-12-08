#!/usr/bin/env python3
"""Export a benchnode recipe into a sybil-solutions/local-ai-registry host launch JSON.

Also computes the deterministic 12-hex host pin matching upstream lab/lab.py:pin().
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEVICES = ROOT / "hardware" / "devices.json"

PIN_KEYS = (
    "command",
    "install",
    "pip",
    "env",
    "port",
    "weights",
    "ctx",
    "seqs",
    "vision",
    "wired_limit_reserve_mb",
)


def load_devices(devices_path: Path = DEFAULT_DEVICES) -> dict[str, dict]:
    data = json.loads(devices_path.read_text(encoding="utf-8"))
    return {d["id"]: d for d in data.get("devices", [])}


def model_dir_name(model_repo: str) -> str:
    return model_repo.replace("/", "_")


def config_text(launch: dict) -> str | None:
    cfg = launch.get("config")
    if not cfg:
        return None
    return cfg.get("text")


def pin_full(launch: dict) -> str:
    """Compute the full 64-hex SHA-256 host pin matching sybil-solutions/local-ai-registry lab/lab.py."""
    topology = {k: launch[k] for k in ("cards", "machines") if launch.get(k, 1) != 1}
    material = {
        **{k: launch.get(k) for k in PIN_KEYS},
        **topology,
        "config": config_text(launch),
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()


def pin(launch: dict) -> str:
    """Compute the deterministic 12-hex host pin prefix used in registry engine refs."""
    return pin_full(launch)[:12]


def build_launch(
    recipe: dict,
    devices: dict[str, dict],
    host_ram_gb_override: float | None = None,
) -> dict:
    """Convert a benchnode recipe JSON + devices map into an upstream host launch JSON."""
    device_id = recipe["device"]
    if device_id not in devices:
        raise ValueError(f"Unknown device id in recipe: {device_id!r}")
    device = devices[device_id]

    ms = recipe.get("model_settings")
    if not isinstance(ms, dict):
        raise ValueError("Recipe is missing model_settings object")
    ctx = int(ms["max_context_window"])
    seqs = int(recipe.get("seqs", 1))
    vision = bool(recipe.get("vision", False))
    backend = recipe.get("backend") or device.get("backend")
    engine = str(recipe["engine"]).lower()
    model_repo = recipe["model_repo"]
    weights_rev = recipe["weights_revision"]
    dir_name = model_dir_name(model_repo)

    launch_id = recipe.get("launch_id") or f"{engine}-{recipe.get('model_id', dir_name.lower())}-{ctx // 1024}k"
    about = recipe.get("about") or (
        f"{recipe.get('model_id', model_repo)} ({model_repo.rsplit('/', 1)[-1]}) "
        f"on {recipe['engine']} {recipe.get('engine_version', '')} for {device_id}".strip()
    )
    pip_specs = list(recipe.get("pip") or [])
    install = recipe.get("install") or (
        f"python3 -m pip install '{pip_specs[0]}'" if pip_specs else None
    )

    wrapped_settings = {
        "version": int(recipe.get("model_settings_version", 3)),
        "models": {
            dir_name: ms,
        },
    }
    wrapped_text = json.dumps(wrapped_settings, indent=2) + "\n"

    launch: dict = {
        "id": launch_id,
        "kind": "host",
        "engine": engine,
        "about": about,
        "command": list(recipe["command"]),
        "install": install,
        "pip": pip_specs,
        "env": dict(recipe.get("env") or {}),
        "port": int(recipe.get("port", 8000)),
        "weights": [
            {
                "repo": model_repo,
                "revision": weights_rev,
                "at": f"models/{dir_name}",
                "layout": "dir",
                "files": None,
            }
        ],
        "config": {
            "at": "omlx-home/model_settings.json",
            "text": wrapped_text,
        },
        "ctx": ctx,
        "seqs": seqs,
        "vision": vision,
        "backend": backend,
    }

    if recipe.get("cards", 1) != 1:
        launch["cards"] = int(recipe["cards"])
    if recipe.get("machines", 1) != 1:
        launch["machines"] = int(recipe["machines"])
    if "wired_limit_reserve_mb" in recipe and recipe["wired_limit_reserve_mb"] is not None:
        launch["wired_limit_reserve_mb"] = int(recipe["wired_limit_reserve_mb"])
    if recipe.get("variant"):
        launch["variant"] = recipe["variant"]
    if recipe.get("setup"):
        launch["setup"] = recipe["setup"]

    if "needs" in recipe and recipe["needs"] is not None:
        needs = dict(recipe["needs"])
        if host_ram_gb_override is not None:
            needs["host_ram_gb"] = host_ram_gb_override
        launch["needs"] = needs

    return launch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export a benchnode recipe to upstream registry/launches JSON")
    ap.add_argument("recipe", help="Path to benchnode recipe JSON")
    ap.add_argument("--devices", default=str(DEFAULT_DEVICES), help="Path to hardware/devices.json")
    ap.add_argument("--out", default=None, help="Optional output path (defaults to stdout)")
    ap.add_argument("--host-ram-gb", type=float, default=None, help="Optional measured host_ram_gb override")
    ap.add_argument("--print-pin", action="store_true", help="Print only <launch_id>@<12-hex-pin>")
    args = ap.parse_args(argv)

    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    devices = load_devices(Path(args.devices))
    launch = build_launch(recipe, devices, host_ram_gb_override=args.host_ram_gb)
    short_pin = pin(launch)

    if args.print_pin:
        print(f"{launch['id']}@{short_pin}")
        return 0

    rendered = json.dumps(launch, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote {out_path} (engine ref: {launch['id']}@{short_pin})")
    else:
        sys.stdout.write(rendered)
        print(f"# engine ref: {launch['id']}@{short_pin}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
