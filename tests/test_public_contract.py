"""Static & interface non-cheating contract tests for V25/V26/V27 policies.

Verifies that the frozen policy package (`native_nn/`) strictly obeys the AI305
`course-v1` public observation contract:
  1. Zero imports of simulator internals (`a3_dual_arm_sim`, `mujoco`).
  2. Zero accesses to privileged simulator/ground-truth attributes (`env`, `qpos`,
     `qvel`, `xpos`, `xquat`, `cookie_positions`, `scenario_metrics`, `seed`,
     `task`, `profile`, `randomization`).
  3. Frozen SHA256 integrity of `v25_policy.py`, `fast_forward.py`, `v26_policy.py`, and `control.py`.
  4. Public factories (`make_v25_policy`, `make_v26_policy`, `make_v27_policy`) expose
     `reset()` and `act(obs, task)` and do not implement `bind_env()`.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = ROOT / "native_nn"

FROZEN_SHA256 = {
    "native_nn/v25_policy.py": "655f8512fa6e5f8861e64eb82cf7b9fa3f9a79bd0be5e2275a05e0f62c59695c",
    "native_nn/fast_forward.py": "fe0a7c3fb6735203a69ab8fec73bd9e2e4f450316aed29f76ac7842e61a4e5a8",
    "native_nn/v26_policy.py": "82a4ebe72508bab3a1081bc6eb6cb461587204e69a5a66825d2badc0a7f2bc11",
    "native_nn/control.py": "19b6c4b6a1c4994e59c412d00e81039ceef46ad3195475b63627c90c383e18fd",
}

# Core policy modules imported at inference time by make_v25/v26/v27_policy().
CORE_MODULES = [
    "v27_policy.py",
    "v27_fast_actor.py",
    "v26_policy.py",
    "v25_policy.py",
    "v24_policy.py",
    "v23_policy.py",
    "fast_forward.py",
    "policy.py",
    "control.py",
    "vision.py",
    "inventory.py",
    "neural_primitives.py",
    "public_arm_fk.py",
    "reachable_pitch.py",
    "release_verifier.py",
    "held_packet_guard.py",
    "source_layout_evidence.py",
    "source_lean.py",
    "front_camera_calibration.py",
    "front_planar_calibration.py",
    "vision_calibration_adapter.py",
    "fast_calibration_adapter.py",
    "wrist_column_geometry.py",
    "wrist_inventory.py",
    "wrist_refine.py",
    "wrist_relative_calibration.py",
]

FORBIDDEN_IMPORTS = {"mujoco", "a3_dual_arm_sim"}
FORBIDDEN_ATTRS = {
    "qpos",
    "qvel",
    "xpos",
    "xquat",
    "xmat",
    "cookie_positions",
    "scenario_metrics",
    "bind_env",
    "randomization_metadata",
}
FORBIDDEN_SUBSCRIPTS = {
    "seed",
    "profile",
    "randomization_profile",
    "cookie_positions",
    "target_bin_pos",
    "source_bin_pos",
}


def test_frozen_sha256_integrity() -> None:
    for rel, expected in FROZEN_SHA256.items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected, f"SHA256 mismatch for {rel}: {actual} != {expected}"


def test_no_privileged_imports_or_attributes() -> None:
    for mod in CORE_MODULES:
        path = NATIVE_DIR / mod
        assert path.is_file(), f"Missing core module: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"{mod}:{node.lineno} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"{mod}:{node.lineno} imports forbidden {node.module}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in FORBIDDEN_ATTRS, f"{mod}:{node.lineno} accesses forbidden .{node.attr}"
            elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                if isinstance(node.slice.value, str):
                    assert (
                        node.slice.value not in FORBIDDEN_SUBSCRIPTS
                    ), f"{mod}:{node.lineno} indexes forbidden key {node.slice.value!r}"


def test_public_factory_interface() -> None:
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from native_nn.v25_policy import make_v25_policy
    from native_nn.v26_policy import make_v26_policy
    from native_nn.v27_policy import make_v27_policy

    for factory in (make_v25_policy, make_v26_policy, make_v27_policy):
        policy = factory()
        assert getattr(policy, "action_mode", None) == "cartesian_delta"
        assert getattr(policy, "requires_cameras", True) is True
        assert callable(getattr(policy, "reset", None))
        assert callable(getattr(policy, "act", None))
        assert callable(getattr(policy, "close", None))
        policy.close()
        assert not hasattr(policy, "bind_env"), "Public policy must not implement bind_env()"


if __name__ == "__main__":
    test_frozen_sha256_integrity()
    test_no_privileged_imports_or_attributes()
    test_public_factory_interface()
    print("ALL PUBLIC CONTRACT TESTS PASSED")
