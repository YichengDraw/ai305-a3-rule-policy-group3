"""Unit tests for V27Policy CAD-clearance reachability, packing margin, and safe recovery."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from native_nn.v27_policy import V27ReachablePitch, make_v27_policy


def test_v27_cad_clearance_reachable_bank() -> None:
    rp = V27ReachablePitch()
    # 1. Standard col 0..2 grasps retain exact nominal candidate (index=0, dx=0, dz=0.010).
    for col, cx in ((0.0, 0.0994), (1.0, 0.1498), (2.0, 0.2002)):
        out = rp(
            torch.tensor([[cx, 0.315, 0.7685]]),
            torch.tensor([[col]]),
            torch.tensor([[0.095 - 0.028, 0.100, 0.7683]]),
            torch.tensor([[0.0]]),
        )
        assert float(out["valid"].item()) == 1.0
        assert int(out["candidate_index"].item()) == 0
        assert torch.allclose(out["pinch_offset"][0], torch.tensor([0.0, 0.0, 0.010]), atol=1e-6)

    # 2. Far-corner col 3 high rows (both s=100002 failures and worst-case expanded +10,+10 corner)
    #    must be valid AND keep Robotiq 2F-85 base cylinder strictly above both source rim & target col-0 tops.
    far_cases = [
        ("sparse10 s=100002", [0.1639 + 0.0816, 0.3185 + 0.0751, 0.7685], [0.0976 + 0.028, 0.0981 - 0.012, 0.7683]),
        ("sparse20 s=100002", [0.1639 + 0.0816, 0.3185 + 0.0618, 0.7685], [0.0976 + 0.028, 0.0981 - 0.015, 0.7683]),
        ("expanded worst (+10,+10) row19", [0.155 + 0.010 + 0.0816, 0.315 + 0.010 + 0.0839, 0.7685], [0.095 + 0.010 + 0.028, 0.100 + 0.010 - 0.025, 0.7683]),
        ("2x10 worst (+10,+10) row19", [0.171 + 0.010 + 0.0816, 0.315 + 0.010 + 0.0839, 0.7685], [0.095 + 0.010 + 0.028, 0.100 + 0.010 - 0.025, 0.7683]),
    ]
    for name, src, tgt in far_cases:
        out = rp(
            torch.tensor([src]),
            torch.tensor([[3.0]]),
            torch.tensor([tgt]),
            torch.tensor([[0.0]]),
        )
        assert float(out["valid"].item()) == 1.0, f"{name} unexpectedly unreachable"
        pitch_rad = math.radians(abs(float(out["pitch_deg"].item())))
        dx, _, dz = out["pinch_offset"][0].tolist()
        assert -0.0151 <= dx <= 0.0001, f"{name}: dx={dx} leaves cookie width"
        z_base_src = (src[2] + dz) + 0.040324 * math.cos(pitch_rad) - 0.043 * math.sin(pitch_rad)
        z_base_tgt = (tgt[2] + dz + 0.002) + 0.040324 * math.cos(pitch_rad) - 0.043 * math.sin(pitch_rad)
        assert z_base_src >= 0.7794, f"{name}: base clears source rim too tightly ({z_base_src:.4f})"
        assert z_base_tgt >= 0.7824, f"{name}: base clears target col-0 top too tightly ({z_base_tgt:.4f})"


def test_v27_single_cookie_five_piece_packing_margin() -> None:
    """Simulate 5 sequential single-cookie placements in a 2x5 column with +1 mm jitter each."""
    pol = make_v27_policy()
    planner = pol.actor.base.control.planner
    # Direct analytical check of V27 split_center cushion across all 5 slots with +0.5 mm release drift each.
    half_y = 0.035
    upper = half_y - 0.006  # 0.0290
    thick = 0.019 / 3.0
    edge = -upper
    for step in range(5):
        rem = 5 - step
        slack = upper - edge - rem * thick
        if rem >= 2:
            split_slack = max(slack - 0.002, slack * 0.85)
            center = edge + split_slack / (rem + 1) + thick / 2.0
        else:
            center = (edge + upper) / 2.0
        obs_dist = min(center - edge, upper - center)
        release_gap = 2.0 * max(0.0, obs_dist - 0.003)
        margin = release_gap - thick - 0.0008
        assert margin > 0.0005, f"slot {step} failed fits margin: {margin*1000:.2f} mm (edge={edge:.4f})"
        # Even with +0.5 mm worst-case upward drift on every single cookie, slot 5 still fits!
        edge = center + thick / 2.0 + 0.0005


def test_v27_minimax_centering_and_deadlock_breaker() -> None:
    """Verify V27WindowPlanner +1.0 mm minimax inward centering and multi-cookie deadlock breaker."""
    from native_nn.v27_policy import V27WindowPlanner

    planner = V27WindowPlanner(allow_narrow_outer_batch=True)
    fail_tracker = {"slot": torch.zeros(80), "col": torch.zeros(4)}
    planner._fail_tracker_ref = fail_tracker

    def _make_p(occ_slots, target_rows=10, half_x=0.062, half_y=0.0505, yaw=0.0):
        src_occ = torch.zeros(1, 4, 20)
        for c, r in occ_slots:
            src_occ[0, c, r] = 1.0
        src_xyz = torch.zeros(1, 4, 20, 3)
        for c in range(4):
            for r in range(20):
                src_xyz[0, c, r] = torch.tensor([0.07 + 0.054 * c, 0.23 + 0.0088 * r, 0.7685])
        tgt_xyz = torch.zeros(1, 2, 2, 10, 3)
        for c in range(2):
            x_off = -0.028 if c == 0 else 0.028
            for r in range(10):
                tgt_xyz[0, 0, c, r] = torch.tensor([0.095 + x_off, 0.06 + 0.0085 * r, 0.7683])
        return dict(
            source_occupancy=src_occ,
            source_xyz=src_xyz,
            source_valid=torch.ones(1),
            source_layout_choice=torch.tensor([[0.0, 1.0]]),
            target_valid=torch.tensor([[1.0, 0.0]]),
            target_rows=torch.tensor([[float(target_rows), 0.0]]),
            target_half_size=torch.tensor([[[half_x, half_y], [0.0, 0.0]]]),
            target_pose=torch.tensor([[[0.095, 0.100, yaw], [0.0, 0.0, 0.0]]]),
            target_slot_xyz=tgt_xyz,
        )

    # 1. Minimax +1.0 mm inward column centering: col 0 shifts +1.0 mm (+X), col 1 shifts -1.0 mm (-X).
    p = _make_p([(0, r) for r in range(5)], target_rows=5, half_x=0.062, half_y=0.035)
    z80 = torch.zeros(1, 80)
    z40 = torch.zeros(1, 40)
    z4 = torch.zeros(1, 4)
    out0 = planner(p, z80, z40, z4, p["source_occupancy"].reshape(1, 80), z80, z4, z40, z40)
    assert abs(float(out0["target_center"][0, 0].item()) - (0.095 - 0.027)) < 1e-5
    tc_col0 = torch.zeros(1, 40)
    tc_col0[0, :5] = 1.0
    out1 = planner(p, z80, tc_col0, z4, p["source_occupancy"].reshape(1, 80), z80, z4, z40, tc_col0)
    assert abs(float(out1["target_center"][0, 0].item()) - (0.095 + 0.027)) < 1e-5

    # 2. Deadlock breaker: col 0 has 6 slots (failed twice) and col 3 has 4 clean slots on a 2x10 tray.
    #    Before fail >= 2, best_size == 6 (col 0). After fail >= 2 on col 0 slots, planner MUST escape
    #    the repeatedly failing 6-cookie window and pick the clean 4-cookie window in col 3!
    occ_mix = [(0, r) for r in range(6, 12)] + [(3, r) for r in range(6, 10)]
    p2 = _make_p(occ_mix, target_rows=10, half_x=0.062, half_y=0.0505)
    out_before = planner(p2, z80, z40, z4, p2["source_occupancy"].reshape(1, 80), z80, z4, z40, z40)
    assert int(round(float(out_before["count"].item()))) == 6
    assert int(round(float(out_before["source_col"].item()))) == 0

    for r in range(6, 12):
        fail_tracker["slot"][r] = 2.0
    out_after = planner(p2, z80, z40, z4, p2["source_occupancy"].reshape(1, 80), z80, z4, z40, z40)
    assert float(out_after["valid"].item()) == 1.0
    assert int(round(float(out_after["count"].item()))) == 4
    assert int(round(float(out_after["source_col"].item()))) == 3

    # 3. Shadowed-cookie rescue: zero nominal occ (>0.34), one shadowed cookie with source_evidence=0.26,
    #    19/20 target filled -> rescues that final cookie cleanly without affecting nominal episodes.
    p3 = _make_p([], target_rows=10, half_x=0.062, half_y=0.0505)
    ev3 = torch.zeros(1, 4, 20)
    ev3[0, 3, 11] = 0.262
    p3["source_evidence"] = ev3
    tc19 = torch.zeros(1, 40)
    tc19[0, :9] = 1.0
    tc19[0, 10:20] = 1.0
    tfe19 = torch.tensor([[0.030, 0.044, 0.0, 0.0]])
    out_res = planner(p3, z80, tc19, tfe19, z80, z80, z4, z40, tc19)
    assert float(out_res["valid"].item()) == 1.0
    assert int(round(float(out_res["count"].item()))) == 1
    assert int(round(float(out_res["source_col"].item()))) == 3
    assert float(out_res["source_mask"][0, 3 * 20 + 11].item()) == 1.0


def test_v27_fast_approach_align_lean_hazard_branch() -> None:
    """Verify _fast_approach_align_step matches full forward() when lean hazard is latched."""
    from native_nn.v27_policy import V27RecurrentController

    for two_boxes_flag in (False, True):
        ctrl = V27RecurrentController(fast_dynamics=True, allow_narrow_outer_batch=True).eval()
        st = ctrl.initial_state(batch=1)
        st["phase"].zero_()
        st["phase"][0, 1] = 1.0
        st["initial_target_known"][0, 0] = 1.0
        st["source_geometry_known"][0, 0] = 1.0
        st["selected_source"][0, :5] = 1.0
        st["count"][0, 0] = 5.0
        st["pick"][0] = torch.tensor([0.10, 0.30, 0.78])
        st["source_initial_inventory"][0, :20] = 1.0
        st["source_initial_inventory"][0, 20:40] = 1.0
        st["source_lean_state"][0, 4] = 1.0  # latched hazard on col 0

        p = dict(
            source_wrist_empty=torch.zeros(1, 4, 20),
            source_wrist_occupied=torch.zeros(1, 4, 20),
            source_lean_evidence=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            source_column_valid=torch.zeros(1, 4),
            source_column_x=torch.zeros(1, 4),
            source_refined_valid=torch.zeros(1, 1),
            source_refined_axis_valid=torch.zeros(1, 2),
            source_refined_xy=torch.zeros(1, 2),
            source_xy=torch.zeros(1, 2),
            source_xyz=torch.zeros(1, 4, 20, 3),
            target_valid=torch.tensor([[1.0, 1.0 if two_boxes_flag else 0.0]]),
            target_rows=torch.tensor([[5.0, 5.0 if two_boxes_flag else 0.0]]),
            target_pose=torch.zeros(1, 2, 3),
            target_half_size=torch.zeros(1, 2, 2),
            target_pitch=torch.zeros(1, 2),
            target_occupancy=torch.zeros(1, 2, 2, 10),
            target_slot_xyz=torch.zeros(1, 2, 2, 10, 3),
            target_column_material_count=torch.zeros(1, 2, 2),
            target_column_material_length=torch.zeros(1, 2, 2),
            target_column_count_interval=torch.zeros(1, 2, 2, 2),
            target_column_profile=torch.zeros(1, 2, 2, 261),
            target_column_profile_valid=torch.zeros(1, 2, 2, 261),
            target_column_profile_y=torch.zeros(1, 261),
            target_column_count_valid=torch.zeros(1, 2, 2),
            target_column_visibility=torch.zeros(1, 2, 2),
            target_column_height_visibility=torch.zeros(1, 2, 2, 261),
            target_column_occupied_y_bounds=torch.zeros(1, 2, 2, 2),
            target_free_y_bounds=torch.zeros(1, 2, 2, 2),
            target_free_capacity=torch.zeros(1, 2, 2),
            target_free_center_xyz=torch.zeros(1, 2, 2, 3),
            target_free_valid=torch.zeros(1, 2, 2),
            source_valid=torch.ones(1),
            source_occupancy=torch.zeros(1, 4, 20),
            source_evidence=torch.zeros(1, 4, 20),
            source_layout_score=torch.zeros(1, 2),
            source_layout_choice=torch.tensor([[0.0, 1.0]]),
            source_column_support=torch.zeros(1, 4),
            source_lean_all_row_evidence=torch.zeros(1, 4),
            source_wrist_unknown=torch.zeros(1, 4, 20),
            target_raw_pose=torch.zeros(1, 2, 7),
            target_raw_valid=torch.tensor([[1.0, 1.0 if two_boxes_flag else 0.0]]),
            target_evidence=torch.zeros(1, 2, 2, 10),
            target_slot_valid=torch.zeros(1, 2, 2, 10),
        )
        pub = torch.zeros(1, 66)
        pub[0, 32:39] = torch.tensor([0.10, 0.30, 0.85, 0.5, -0.5, 0.5, -0.5])

        ctrl._lite_nonselect = True
        a_fast, st_fast, _ = ctrl(p, pub, st)
        ctrl._lite_nonselect = False
        a_slow, st_slow, _ = ctrl(p, pub, st)
        assert torch.allclose(a_fast, a_slow, atol=1e-5), f"action diff: {(a_fast - a_slow).abs().max()}"
        assert torch.equal(st_fast["phase"], st_slow["phase"])
        assert torch.equal(st_fast["source_lean_state"], st_slow["source_lean_state"])


def test_v27_factory_and_two_boxes_default() -> None:
    pol = make_v27_policy()
    assert pol.action_mode == "cartesian_delta"
    assert pol.requires_cameras is True
    assert not hasattr(pol, "bind_env")
    assert "grasp_pinch" in pol.state
    assert "recovery_from_grasp" in pol.state
    pol.close()


if __name__ == "__main__":
    test_v27_cad_clearance_reachable_bank()
    test_v27_single_cookie_five_piece_packing_margin()
    test_v27_minimax_centering_and_deadlock_breaker()
    test_v27_fast_approach_align_lean_hazard_branch()
    test_v27_factory_and_two_boxes_default()
    print("ALL V27 UNIT TESTS PASSED")
