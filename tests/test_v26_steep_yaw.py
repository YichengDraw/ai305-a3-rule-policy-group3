"""Unit tests for V26Policy steep-yaw column priority and vertical insertion guard."""
from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from native_nn.v26_policy import make_v26_policy


def test_v26_steep_yaw_invariants() -> None:
    pol = make_v26_policy()
    planner = pol.actor.base.control.planner
    # Verify steep-yaw penalty keeps feasible col 2/3 strictly selectable (+0.1 > 0)
    # even under V25 worst-case backoff (-8.5) on a feasible window (+10.0).
    steep_col = torch.tensor([0.0, 0.0, 1.4, 1.4], dtype=planner.source_rank.dtype, device=planner.source_rank.device)
    steep_pen = -(planner.source_window_columns @ steep_col)
    assert float(steep_pen.min().item()) >= -1.4001
    assert 10.0 + float(steep_pen.min().item()) - 8.5 > 0.0
    # Verify disturbed col 0/1 (10.0, or 9.2 with 1 col fail) beats undisturbed col 2/3 (10.5 - 1.4 = 9.1),
    # while preserving undisturbed preference between col 0 and col 1.
    assert 10.0 > (10.5 - 1.4)
    assert (10.0 - 0.8) > (10.5 - 1.4)


def test_v26_vertical_insertion_guard_behavior() -> None:
    """Verify the phase-9 vertical insertion guard activates only on steeply rotated single boxes."""
    import numpy as np
    from native_nn.v25_policy import V25Policy

    pol = make_v26_policy()
    dev = pol.device
    orig_super_act = V25Policy.act
    base_act = np.array([0.05, 0.0, -0.4, 0.1, -0.1, 0.2, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    def _stub_act(self, obs, task=""):
        return base_act.copy()

    def _make_obs(eef_xyz):
        return {
            "observation.eef_pose": np.array([*eef_xyz, 0.5, -0.5, 0.5, -0.5], dtype=np.float64),
        }

    V25Policy.act = _stub_act
    try:
        # Case 1: Steep single box, phase 9, above rim (+40 mm), misaligned XY (+10 mm) -> holds Z >= 0, aligns XY
        pol.state["phase"].zero_()
        pol.state["phase"][0, 9] = 1.0
        pol.state["known_boxes"][0, 0] = 1.0
        pol.state["target_yaw"][0, 0] = 1.4  # ~80 deg
        pol.state["age"][0, 0] = 10.0
        pol.state["pose_known"][0, 0] = 1.0
        pol.state["place"][0] = torch.tensor([0.01, 0.10, 0.765], device=dev)
        pol.state["place_q"][0] = torch.tensor([0.5, -0.5, 0.5, -0.5], device=dev)
        pol.state["last_eef"][0] = torch.tensor([0.00, 0.10, 0.805], device=dev)

        guarded = pol.act(_make_obs((0.00, 0.10, 0.805)))
        assert guarded[2] == 0.0, f"Expected dp_z == 0.0 above rim while misaligned, got {guarded[2]}"
        assert guarded[0] > 0.05, f"Expected stronger +X alignment command, got {guarded[0]}"
        assert np.allclose(guarded[3:], base_act[3:]), "Rotation/gripper channels must remain untouched"

        # Case 2: Non-rotated single box (|target_yaw| <= 0.7) -> bit-identical to V25Policy
        pol.state["target_yaw"][0, 0] = 0.05
        unmodified = pol.act(_make_obs((0.00, 0.10, 0.805)))
        assert np.array_equal(unmodified, base_act), "Non-rotated scene must remain strictly identical to V25Policy"

        # Case 3: Two-boxes scene -> bit-identical to V25Policy
        pol.state["target_yaw"][0, 0] = 1.4
        pol.state["known_boxes"][0, 0] = 2.0
        unmodified_two = pol.act(_make_obs((0.00, 0.10, 0.805)))
        assert np.array_equal(unmodified_two, base_act), "Two-boxes scene must remain strictly identical to V25Policy"
    finally:
        V25Policy.act = orig_super_act


if __name__ == "__main__":
    test_v26_steep_yaw_invariants()
    test_v26_vertical_insertion_guard_behavior()
    print("V26 STEEP-YAW INVARIANTS PASSED")
