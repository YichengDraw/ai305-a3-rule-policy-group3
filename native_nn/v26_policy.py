"""V26 Unified Policy (Public Observations Only):
Builds on frozen V25Policy (542/542 across Dev140, DoveDev100, BlindA140, BlindB140,
and Official CLI 22) and adds two general kinematic hardening rules discovered during
independent CPU+OSMesa and extended 30-seed rotated-target cross-checking
(`rotated-target@basic s=95000`, target_yaw = +80.65 deg; `s=95006`, +74.06 deg):

1. Steep-yaw low-pitch column priority: when a single target box is steeply rotated
   (|target_yaw| > 0.7 rad ≈ 40 deg), penalize steep-pitch source columns
   (col 2/3, grasp pitch -35 deg, wrist Y-swing ~120 mm) by -1.4 relative to
   low-pitch columns (col 0/1, grasp pitch 0/-15 deg). This preserves the
   undisturbed-column preference between col 0 and col 1 while preventing steep
   wrist-pitch offset from driving shoulder Joint 2 into its +90 deg URDF limit
   during extreme-yaw placement (and keeps col 2/3 strictly selectable, +0.1 > 0
   even under worst-case backoff, if col 0/1 are empty).

2. Steep-yaw vertical insertion guard: during place descent (phase 9) on steeply
   rotated single target boxes (|target_yaw| > 0.7 rad), wrist-roll joint-limit
   unwinding (`q5 -> -180 deg`) can transiently pull the TCP >5-10 mm off-center
   in XY while descending toward the narrow 55.5 mm rotated target column, causing
   a cookie corner to clip the rim and wedge at >20 deg tilt. Whenever the TCP is
   still safely above the rim (`eef_z > place_z + 22 mm`) with `||eef_xy - place_xy|| > 2.0 mm`
   or `rot_err > 1.5 deg`, hold Z above the rim and finish XY + orientation alignment
   before vertical insertion.

When |target_yaw| <= 0.7 rad (all non-rotated scenes) or on two-boxes scenes, the
execution path is strictly identical (bit-for-bit) to frozen V25Policy.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .control import bit, qerr_local
from .v25_policy import V25Policy


def _patch_steep_yaw_column_priority(planner) -> None:
    """Prefer low-pitch source columns (col 0/1) on steeply rotated single target boxes."""
    v25_forward = planner.forward

    def _v26_forward(
        p: dict[str, Tensor],
        source_used: Tensor,
        target_committed: Tensor,
        target_fill_edge: Tensor,
        source_inventory: Tensor,
        source_rejected: Tensor,
        source_hazard: Tensor,
        target_quota_mask: Tensor,
        target_confirmed: Tensor,
    ):
        two_boxes = bit(p["target_valid"].sum(-1, keepdim=True) - 1.5)
        is_two = bool((two_boxes > 0.5).any().item())
        has_box0 = bool((p["target_valid"][:, 0] > 0.5).all().item())
        if (not is_two) and has_box0:
            tyaw = p["target_pose"][:, 0, 2:3]
            if bool((tyaw.abs() > 0.7).any().item()):
                saved_s_rank = planner.source_rank
                try:
                    steep_col = torch.tensor(
                        [0.0, 0.0, 1.4, 1.4],
                        device=saved_s_rank.device,
                        dtype=saved_s_rank.dtype,
                    )
                    steep_pen = -(planner.source_window_columns @ steep_col)
                    planner.source_rank = saved_s_rank + steep_pen
                    return v25_forward(
                        p,
                        source_used,
                        target_committed,
                        target_fill_edge,
                        source_inventory,
                        source_rejected,
                        source_hazard,
                        target_quota_mask,
                        target_confirmed,
                    )
                finally:
                    planner.source_rank = saved_s_rank

        return v25_forward(
            p,
            source_used,
            target_committed,
            target_fill_edge,
            source_inventory,
            source_rejected,
            source_hazard,
            target_quota_mask,
            target_confirmed,
        )

    planner.forward = _v26_forward


class V26Policy(V25Policy):
    """V26 unified public-observation policy (V25 + steep-yaw column priority & vertical insertion guard)."""

    name = "course_v26_unified"

    def __init__(self, device=None, *, enable_dual_quota_two_boxes: bool = True):
        super().__init__(device=device, enable_dual_quota_two_boxes=enable_dual_quota_two_boxes)
        _patch_steep_yaw_column_priority(self.actor.base.control.planner)

    @torch.inference_mode()
    def act(self, observation, task=""):
        prev_ph = int(self.state["phase"][0].argmax().item())
        prev_pose_known = bool(self.state["pose_known"][0, 0].item() > 0.5)
        prev_eef = self.state["last_eef"][0].detach().clone()

        act = super().act(observation, task)

        new_ph = int(self.state["phase"][0].argmax().item())
        if prev_ph == 9 and new_ph == 9:
            is_two = bool(self.state["known_boxes"][0, 0].item() > 1.5)
            tyaw = float(self.state["target_yaw"][0, 0].item())
            age = float(self.state["age"][0, 0].item())
            if (not is_two) and (abs(tyaw) > 0.7) and (age < 140.0):
                eef_arr = np.asarray(observation["observation.eef_pose"], dtype=np.float32)
                eef_pos = torch.as_tensor(eef_arr[:3], device=self.device, dtype=torch.float32)
                eef_quat = torch.as_tensor(eef_arr[3:7], device=self.device, dtype=torch.float32)[None]
                place = self.state["place"][0]
                place_q = self.state["place_q"]
                dz = float((eef_pos[2] - place[2]).item())
                err_xy = place[:2] - eef_pos[:2]
                xy_err = float(torch.linalg.vector_norm(err_xy).item())
                rot_err = float(torch.linalg.vector_norm(qerr_local(eef_quat, place_q)).item())
                if dz > 0.022 and (xy_err > 0.0020 or rot_err > 0.026):
                    obs_dxy = (eef_pos[:2] - prev_eef[:2]) if prev_pose_known else torch.zeros_like(err_xy)
                    inc_xy = 0.55 * err_xy - 0.20 * obs_dxy
                    n_xy = torch.linalg.vector_norm(inc_xy).clamp_min(1e-8)
                    dp_xy = inc_xy * torch.minimum(torch.ones_like(n_xy), 0.0022 / n_xy) / 0.025
                    dp_z = (min(0.0010, max(0.0, 0.55 * (0.038 - dz))) / 0.025) if dz < 0.036 else 0.0
                    act = np.asarray(act, dtype=np.float64).copy()
                    act[0] = float(np.clip(dp_xy[0].item(), -1.0, 1.0))
                    act[1] = float(np.clip(dp_xy[1].item(), -1.0, 1.0))
                    act[2] = float(np.clip(dp_z, -1.0, 1.0))
                    self.state["last_action"][0, :3] = torch.as_tensor(
                        act[:3], device=self.device, dtype=self.state["last_action"].dtype
                    )
        return act


def make_v26_policy():
    return V26Policy()
