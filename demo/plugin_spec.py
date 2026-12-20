"""Shared, dependency-free plugin contract used by Studio and the replay worker."""
from __future__ import annotations

import json
from pathlib import Path

# Installation order matters: planner and control guards capture earlier callbacks.
NATIVE = (
    ("wide_rgb", "_install_wide_rgb_vision"),
    ("calibration", "_install_calibration_fallbacks"),
    ("grasp_pitch", "_install_adaptive_freedrag_pitch"),
    ("inventory_planner", "_install_universal_prefill_and_planner"),
    ("control_guards", "_install_control_guards"),
)
STAGES = ("appearance", "geometry", "inventory", "grasp", "placement", "motion", "verification")
VISION = STAGES[:3]
# Same-shape refinements use these outputs. A program may replace the producing module.
OUTPUTS = {
    "geometry": ("boxes", "valid"),
    "inventory": ("source_occupancy", "target_occupancy"),
    "grasp": ("source_center",),
    "placement": ("target_center", "placement_local_y", "release_limit", "target_yaw"),
    "verification": ("profile", "before_profile"),
}


def default_spec(kind):
    stage = "appearance" if kind == "vision" else "motion"
    return {"schema": 1, "analysis": "", "plugins": [
        {"id": stage + ".custom", "stage": stage, "module": "rule", "change": "algorithm"}
    ]}


def lifetime(spec):
    """Program definitions apply across batches unless the author narrows their scope."""
    return spec.get("lifetime", "episode" if spec.get("program") else "batch")


def load_spec(directory, kind):
    file = Path(directory) / "candidate" / "plugin.json"
    if not file.exists():
        return default_spec(kind)  # Pre-plugin rule packages.
    spec = json.loads(file.read_text(encoding="utf-8-sig"))
    if not isinstance(spec, dict) or spec.get("schema") != 1 or not isinstance(spec.get("analysis"), str):
        raise ValueError("expected plugin schema 1 and a written analysis")
    if not isinstance(spec.get("review", {}), dict):
        spec["review"] = {}
    items = spec.setdefault("plugins", [])
    program = spec.get("program", {})
    if not isinstance(program, dict):
        raise ValueError("program must be a mapping")
    core = file.parent / "core"
    if core.is_dir():
        modules = sorted(".".join(src.relative_to(core).with_suffix("").parts)
                         for folder in ("demo", "native_nn") for src in (core / folder).rglob("*.py"))
        if modules:
            program["modules"] = modules
            spec["program"] = program
    if not isinstance(items, list) or not (items or program):
        raise ValueError("plugin.json needs plugins or a control program")
    if lifetime(spec) not in ("batch", "episode"):
        raise ValueError("plugin lifetime must be batch or episode")
    names = set()
    order = -1
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("plugin must be an object")
        name, stage, module = (item.get(k) for k in ("id", "stage", "module"))
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("plugin ids must be distinct")
        names.add(name)
        extension = spec.get("scope") == "pipeline"
        if stage not in STAGES or not extension and (stage in VISION) != (kind == "vision"):
            raise ValueError(f"invalid {kind} stage {stage!r}")
        if STAGES.index(stage) < order:
            raise ValueError("list plugins in execution order: " + ", ".join(STAGES))
        order = STAGES.index(stage)
        if not isinstance(module, str) or not all(s.isidentifier() for s in module.split(".")):
            raise ValueError("module must be a Python module relative to candidate/")
        if item.get("change") not in ("data", "parameter", "algorithm"):
            raise ValueError("change must be data, parameter or algorithm")
    return spec
