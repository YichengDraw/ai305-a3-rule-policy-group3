"""Standalone replay checker and bounded-lifetime runtime for a generated Python package."""
from __future__ import annotations

import base64
import importlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np

if __package__:
    from .plugin_spec import OUTPUTS, load_spec
    from .public_contract import IMAGES as CAMERAS, SENSORS, check_candidate, install_boundary
else:  # python check.py, inside a coding workspace
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plugin_spec import OUTPUTS, load_spec
    from public_contract import IMAGES as CAMERAS, SENSORS, check_candidate, install_boundary

IMAGES = CAMERAS[:2]
PUBLIC = IMAGES + SENSORS


def encode(array):
    a = np.asarray(array)
    if a.dtype.kind not in "buif":
        raise ValueError("expected numerical sensor data")
    return [a.dtype.str, a.shape, base64.b64encode(a.tobytes()).decode("ascii")]


def decode(value):
    dtype, shape, data = value
    if np.dtype(dtype).kind not in "buif":
        raise ValueError("invalid sensor dtype")
    return np.frombuffer(base64.b64decode(data), dtype=dtype).reshape(shape).copy()


class Package:
    """One warm worker for the whole composition, including multi-file plugins."""
    def __init__(self, directory, kind):
        self.stages = {}
        for entry in load_spec(directory, kind)["plugins"]:
            stage = entry["stage"]
            module = importlib.import_module("candidate." + entry["module"])
            name = {"appearance": "adapt", "motion": "control"}.get(stage, "refine")
            self.stages.setdefault(stage, []).append(getattr(module, name))

    def adapt(self, obs, ctx):
        for fn in self.stages.get("appearance", ()):
            obs = fn(obs, dict(ctx, stage="appearance"))
        return obs

    def control(self, action, obs, ctx):
        for fn in self.stages.get("motion", ()):
            action = fn(action, obs, dict(ctx, stage="motion"))
        return action

    def refine(self, stage, data, ctx):
        changed = {}
        for fn in self.stages[stage]:
            result = fn({k: v.copy() for k, v in data.items()}, dict(ctx, stage=stage))
            if not isinstance(result, dict):
                raise ValueError(f"{stage} must return a dictionary")
            for key, value in result.items():
                if key not in OUTPUTS[stage] or key not in data:
                    raise ValueError(f"{stage} cannot replace {key}")
                array = np.asarray(value, dtype=data[key].dtype)
                if array.shape != data[key].shape or not np.isfinite(array).all():
                    raise ValueError(f"bad {key} shape or non-finite values")
                if key in ("valid", "source_occupancy", "target_occupancy", "profile", "before_profile"):
                    if (array < 0).any() or (array > 1).any():
                        raise ValueError(f"{key} must stay in [0,1]")
                data[key] = changed[key] = array
        return changed


def adapt(rule, obs, ctx):
    updated = rule.adapt(dict(obs), dict(ctx))
    images = {}
    for key in IMAGES:
        if key not in obs:
            continue
        rgb = np.asarray(updated[key])
        if rgb.shape != obs[key].shape or rgb.dtype != np.uint8:
            raise ValueError(f"{key} must keep its uint8 RGB shape")
        images[key] = rgb
    return images


def control(rule, action, obs, ctx):
    result = np.asarray(rule.control(action.copy(), obs, dict(ctx)), dtype=float)
    if result.shape != (14,) or not np.isfinite(result).all() or np.abs(result).max() > 1:
        raise ValueError("expected 14 finite commands in [-1, 1]")
    return result


def check(rule, directory):
    """Quick independent tests. Final selection also requires live controller feedback."""
    ctx = json.loads((directory / "incident.json").read_text(encoding="utf-8"))
    with np.load(directory / "frame.npz", allow_pickle=False) as f:
        sample = dict(f)
    path = directory / "stages.npz"
    snapshots = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            for key in f.files:
                stage, field = key.split(".", 1)
                snapshots.setdefault(stage, {})[field] = f[key]
    for stage in rule.stages.keys() & OUTPUTS.keys():
        if stage in snapshots:
            recorded = snapshots[stage]
            changed = rule.refine(stage, dict(recorded), ctx)
            if stage == "verification" and "before_profile" in recorded:
                # A static scene and a blank frame cannot be positive release evidence.
                for baseline in (recorded["before_profile"], np.zeros_like(recorded["before_profile"])):
                    static = dict(recorded, profile=baseline, before_profile=baseline)
                    if "before_valid" in static:
                        static["profile_valid"] = static["before_valid"]
                    rule.refine(stage, static, ctx)
                    if np.any((static["profile"] > .34) & (static["before_profile"] < .25)):
                        raise ValueError("verification invents new material on an unchanged profile")
            if stage == "inventory" and "source_occupancy" in changed and "source_wrist_empty" in recorded:
                if np.any((changed["source_occupancy"].reshape(-1) > .5)
                          & (recorded["source_wrist_empty"].reshape(-1) > .5)):
                    raise ValueError("occupied slot contradicted by empty wrist observation")
            print(stage, "replayed", sorted(changed))
        elif ctx["kind"] == "motion":
            raise ValueError(f"No recorded {stage} sample. Use an available stage.")
    if "motion" in rule.stages:
        raw = sample.pop("action")
        signals = {k: v for k, v in sample.items() if k not in IMAGES}
        adjusted = control(rule, raw, signals, ctx)
        if np.allclose(raw[:6], adjusted[:6]):
            raise ValueError("motion rule did not change the recorded failure")
        print("motion test passed", adjusted.tolist())
    if "appearance" not in rule.stages:
        return
    for light in (1., .90):
        obs = dict(sample)
        for key in IMAGES:
            obs[key] = (sample[key] * light).astype("B")
        ref = obs[IMAGES[0]].copy()
        rgb = adapt(rule, obs, ctx)[IMAGES[0]]
        changed = np.any(rgb != ref, axis=-1).mean()
        if not 0 < changed < .50:
            raise ValueError(f"front changed {changed:.1%}, expected localized repair")
        hi = rgb.max(-1)
        gray = (hi - rgb.min(-1) < 38) & (hi > 65) & (hi < 250)
        chroma = rgb / np.maximum(1, rgb.sum(-1, keepdims=True))
        gold = (np.linalg.norm(chroma - np.array([.549, .378, .073]), axis=-1) < .075) & (hi > 35)
        print(f"light={light} changed={changed:.2%} neutral={gray.sum()} gold={gold.sum()}")
    print("replay tests passed")


def main():
    directory = Path.cwd()
    install_boundary(Path(__file__).resolve().parents[1])
    sys.path.insert(0, str(directory))
    stream = sys.stdout
    if "--serve" in sys.argv:
        sys.stdout = sys.stderr
    kind = sys.argv[sys.argv.index("--serve")+1] if "--serve" in sys.argv else json.loads(
        (directory / "incident.json").read_text(encoding="utf-8"))["kind"]
    try:
        check_candidate(directory / "candidate")
        rule = Package(directory, kind)
    except Exception as exc:
        if "--serve" not in sys.argv:
            raise
        # Consume the initial request before replying so a failed import is
        # reported as useful feedback rather than a broken pipe.
        if sys.stdin.buffer.readline():
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=stream, flush=True)
        return
    if "--serve" not in sys.argv:
        check(rule, directory)
        return
    for line in sys.stdin.buffer:
        try:
            req = json.loads(line)
            obs = {k: decode(v) for k, v in req["obs"].items()}
            if req["op"] == "vision":
                out = {k: encode(v) for k, v in adapt(rule, obs, req["ctx"]).items()}
            elif req["op"] in OUTPUTS:
                out = {k: encode(v) for k, v in rule.refine(req["op"], obs, req["ctx"]).items()}
            else:
                out = control(rule, np.asarray(req["action"]), obs, req["ctx"]).tolist()
            response = {"out": out, "has_control": "motion" in rule.stages}
        except Exception:
            response = {"error": traceback.format_exc()[-1600:]}
        print(json.dumps(response), file=stream, flush=True)


if __name__ == "__main__":
    main()
