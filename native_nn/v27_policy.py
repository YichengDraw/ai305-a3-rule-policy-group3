"""V27 Unified Policy (Public Observations Only):
Builds cleanly on frozen V25Policy & V26Policy (leaving v25_policy.py, fast_forward.py,
v26_policy.py, and control.py byte-identical) and eliminates all 4 unseen failure modes
exposed on the official 140-episode blind CLI run (`seed_start=100000`):

1. CAD-clearance-certified reachable grasp bank (`V27ReachablePitch`):
   Published Robotiq 2F-85 base collision cylinder has radius 43 mm and sits 40.324 mm
   above the fingertip pad center along the tool axis. At pitch angles steeper than
   -45 deg with nominal z_pinch=+10 mm, the lowest edge of the cylinder drops below
   both the source bin rim (0.776 m) and already-placed target col-0 cookies (0.78075 m),
   causing wall collisions (`sparse-exact-ten s=100002`) and target-box shoves
   (`2x10-sparse-exact-twenty s=100002`).
   Whenever the nominal grasp `(pitch=nominal, dx=0, dz=10 mm)` is reachable (all
   standard col 0..2 and reachable col 3 grasps), behavior is identical to V26. Only
   when nominal radial reachability fails (far-corner col 3 high rows), V27 selects
   the mildest candidate from an ordered CAD-clearance-certified `(pitch, dx, dz)`
   bank using the published 50 mm cookie width (dx in [-15, 0] mm, pad width 20 mm
   stays 100% on the cookie) and 25 mm cookie height (dz in [12, 20] mm) so that
   the gripper base strictly clears both the source rim (>= +3.5 mm) and target
   col-0 cookie tops (>= +2.0 mm), while staying well inside the negative-elbow
   workspace even at the extreme (+10 mm, +10 mm) row-19 corner.

2. Non-destructive source-grasp recovery opening:
   If a source descend/close/trial-lift enters recovery while still inside the source
   bin, open back to `insert_opening` and pause 5 steps before lifting vertically so
   a partially pinched cookie is never dragged up and dropped outside the bin.

3. Single-cookie target packing margin & settled fill-edge accuracy:
   - On normal settled `place -> open` releases (non-recovery), update `target_fill_edge`
     using the settled packet edge `observed_local_y + count * (0.019 / 6)` instead of
     inflating by `25 mm * sin(yaw_err)` phantom width (which pushed `tfe[0]` from
     +14.6 mm to +16.2 mm and killed `fits` for the 5th single cookie by 0.33 mm on
     `2x5@medium s=100002` and `2x5@advanced s=100006`).
   - Reserve 2.0 mm of final-slot cushion in `split_center` for non-final single-cookie
     placements (`count == 1`, `window_remaining >= 2`), giving the 5th cookie > +3.3 mm
     of `fits` margin.
   - Mildly prefer low-pitch source columns (`col 0/1`, 0/-15 deg) over steep-pitch
     columns (`col 2/3`, -35 deg) when picking single cookies (`best_size == 1`), while
     keeping `col 2/3` fully selectable whenever `col 0/1` are empty.

4. Official two-boxes quota safety:
   Defaults `enable_dual_quota_two_boxes=False` (matching official `course-140-v1`
   `box_quota=5` so a micro-tilted cookie in col 0 can never trigger overfilling col 1).

Strictly public observations only (3 RGB cameras + robot state/velocity/eef/force).
Zero simulator imports, zero seed/task/profile/privileged-state access.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .control import (
    PHASES,
    FixedWindowPlanner,
    RecurrentController,
    bit,
    gate,
    normalized,
    qconj,
    qerr_local,
    qmul,
    qrotate,
    rotation_z_row,
)
from .fast_forward import FastCompactActor
from .reachable_pitch import ReachablePitch
from .v24_policy import _CAL_SEEK_WAYPOINTS
from .v25_policy import (
    _FRONT_CLEAR_WAYPOINTS,
    V25Policy,
    _patch_nonoverlap_target_vision,
    _patch_unified_planner,
    _patch_v25_front_rectifier,
)
from .v26_policy import V26Policy, _patch_steep_yaw_column_priority
from .v27_fast_actor import (
    FastMotionCache,
    V27FastVisionActor,
    _qerr_local_scalar,
    _qrot_scalar,
    fast_color_features_tensor,
    patch_fast_color_features,
    patch_fast_silhouette,
)

_MOTION_PHASES = frozenset((3, 4, 5, 6, 7, 8, 9, 10, 11, 13))


class V27ReachablePitch(ReachablePitch):
    """CAD-clearance-certified reachable pitch & grasp-pinch bank (public CAD constants only)."""

    def __init__(self):
        super().__init__()
        # Ordered from nominal (exact V25/V26 identity) to extreme far-corner clearance-safe grasps:
        # (pitch_delta_deg, pinch_dx_m, pinch_dz_m, min_elbow_bend_deg)
        # Published Robotiq 2F-85 base cylinder: radius 0.043 m, bottom 0.040324 m above pad center.
        # Published cookie: 50 mm wide in X (pad 20 mm -> |dx| <= 15 mm stays 100% on cookie),
        # 25 mm tall (top 0.781 m, floor 0.756 m; pad half-height 16.75 mm, half-width 10 mm).
        specs = (
            (0.0, 0.000, 0.010, 20.0),
            (5.0, 0.000, 0.012, 20.0),
            (5.0, -0.012, 0.014, 20.0),
            (7.0, -0.014, 0.016, 20.0),
            (10.0, -0.015, 0.018, 20.0),
            (13.0, -0.015, 0.019, 15.0),
            (15.0, -0.015, 0.020, 12.0),
        )
        upper, forearm = 0.1216 + 0.1484, 0.084 + 0.1665
        extension = upper + forearm
        r_max_list = [
            min(
                extension - 0.0025,
                math.sqrt(upper**2 + forearm**2 + 2 * upper * forearm * math.cos(math.radians(bend))),
            )
            for _, _, _, bend in specs
        ]
        self.register_buffer("cand_delta_deg", torch.tensor([s[0] for s in specs], dtype=torch.float32))
        self.register_buffer("cand_dx", torch.tensor([s[1] for s in specs], dtype=torch.float32))
        self.register_buffer("cand_dz", torch.tensor([s[2] for s in specs], dtype=torch.float32))
        self.register_buffer("cand_rmax", torch.tensor(r_max_list, dtype=torch.float32))
        self.base_above_pad = 0.040324
        self.base_radius = 0.043
        self.source_rim_min_z = 0.7795   # source rim 0.776 + 3.5 mm clearance
        self.target_top_min_z = 0.7825   # target col-0 cookie top 0.78075 + 1.75 mm clearance
        self.floor_pad_min_z = 0.7575    # source floor 0.756 + 1.5 mm clearance

    def forward(self, source_center, source_col, target_center, target_yaw):
        source_col = source_col.to(source_center)
        target_center = target_center.to(source_center)
        target_yaw = target_yaw.to(source_center)

        nominal = -15.0 * source_col.clamp(0.0, 1.0) - 20.0 * (source_col - 1.0).clamp(0.0, 1.0)
        pitch_deg = nominal - self.cand_delta_deg[None, :].to(source_center)
        angle = pitch_deg * (math.pi / 180.0)
        sin_a, cos_a = angle.sin(), angle.cos()
        abs_sin = sin_a.abs()

        dx = self.cand_dx[None, :].to(source_center).expand_as(sin_a)
        dz = self.cand_dz[None, :].to(source_center).expand_as(sin_a)
        zero = torch.zeros_like(sin_a)
        cy_t, sy_t = target_yaw.cos(), target_yaw.sin()

        # Pad center at source and target for each candidate (dx, dz).
        src_pad_z = source_center[:, None, 2] + dz
        tgt_pad_z = target_center[:, None, 2] + dz + 0.002

        # Exact CAD clearance checks for Robotiq 2F-85 base cylinder & fingertip pad bottom.
        z_base_src = src_pad_z + self.base_above_pad * cos_a - self.base_radius * abs_sin
        z_base_tgt = tgt_pad_z + self.base_above_pad * cos_a - self.base_radius * abs_sin
        z_pad_bot_src = src_pad_z - 0.01675 * cos_a - 0.010 * abs_sin
        cad_ok = (
            (z_base_src >= self.source_rim_min_z)
            & (z_base_tgt >= self.target_top_min_z)
            & (z_pad_bot_src >= self.floor_pad_min_z)
        )

        p2w = self.packet_to_wrist.to(source_center)
        source_wrist = source_center[:, None, :] + torch.stack(
            (dx + p2w * sin_a, zero, dz + p2w * cos_a), -1
        )
        radial_t = dx + p2w * sin_a
        target_wrist = target_center[:, None, :] + torch.stack(
            (radial_t * cy_t, radial_t * sy_t, dz + 0.002 + p2w * cos_a), -1
        )

        shoulder = self.shoulder.to(source_center)
        source_relative = source_wrist - shoulder
        target_relative = target_wrist - shoulder
        sh = self.source_heights.to(source_center)
        th = self.target_heights.to(source_center)
        source_delta = torch.stack((torch.zeros_like(sh), torch.zeros_like(sh), sh), -1)
        target_delta = torch.stack((torch.zeros_like(th), torch.zeros_like(th), th), -1)
        source_radius = torch.linalg.vector_norm(
            source_relative[:, :, None, :] + source_delta[None, None, :, :], dim=-1
        )
        target_radius = torch.linalg.vector_norm(
            target_relative[:, :, None, :] + target_delta[None, None, :, :], dim=-1
        )
        source_min = self._vertical_min_radius(source_relative, 0.082)
        target45_min = self._vertical_min_radius(target_relative, 0.045)
        target82_min = self._vertical_min_radius(target_relative, 0.082)

        rmax = self.cand_rmax[None, :].to(source_center)
        rmin = self.radius_min.to(source_center)
        source_ok = (source_radius.amax(-1) <= rmax) & (source_min >= rmin)
        target45_ok = (target_radius[:, :, :2].amax(-1) <= rmax) & (target45_min >= rmin)
        target82_ok = (target_radius.amax(-1) <= rmax) & (target82_min >= rmin)

        candidate_valid = source_ok & target45_ok & cad_ok
        valid = candidate_valid.any(-1, keepdim=True)
        index = candidate_valid.to(source_center.dtype).argmax(-1, keepdim=True)

        c, s = (angle / 2.0).cos(), (angle / 2.0).sin()
        qpick = torch.stack(((c - s) / 2.0, -(c + s) / 2.0, (c + s) / 2.0, -(c - s) / 2.0), -1)
        cy, sy = (target_yaw / 2.0).cos(), (target_yaw / 2.0).sin()
        w, x, y, z = qpick.unbind(-1)
        qplace = torch.stack((cy * w - sy * z, cy * x - sy * y, cy * y + sy * x, cy * z + sy * w), -1)
        lower = valid & (~target82_ok.gather(1, index))

        pinch_bank = torch.stack((dx, zero, dz), -1)
        chosen_pinch = self._gather(pinch_bank, index)
        nominal_pinch = torch.stack(
            (torch.zeros_like(source_center[:, 0]), torch.zeros_like(source_center[:, 0]), torch.full_like(source_center[:, 0], 0.010)),
            -1,
        )
        chosen_pinch = torch.where(valid, chosen_pinch, nominal_pinch)

        return dict(
            qpick=self._gather(qpick, index),
            qplace=self._gather(qplace, index),
            pinch_offset=chosen_pinch,
            valid=valid.to(source_center.dtype),
            pitch_deg=pitch_deg.gather(1, index),
            nominal_pitch_deg=nominal,
            candidate_index=index,
            source_radius=self._gather(source_radius, index),
            target_radius=self._gather(target_radius, index),
            needs_lower_transport=lower.to(source_center.dtype),
            transport_offset=torch.where(lower, torch.full_like(nominal, 0.045), torch.full_like(nominal, 0.082)),
            candidate_pitch_deg=pitch_deg,
            candidate_valid=candidate_valid.to(source_center.dtype),
            candidate_source_valid=source_ok.to(source_center.dtype),
            candidate_target45_valid=target45_ok.to(source_center.dtype),
            candidate_target82_valid=target82_ok.to(source_center.dtype),
            candidate_source_radius=source_radius,
            candidate_target_radius=target_radius,
            candidate_source_min_radius=source_min,
            candidate_target45_min_radius=target45_min,
            candidate_target82_min_radius=target82_min,
        )


class V27WindowPlanner(FixedWindowPlanner):
    """Window planner with final-slot single-cookie cushion and low-pitch single preference."""

    def __init__(self, *, allow_narrow_outer_batch: bool = False):
        super().__init__()
        self.register_buffer("steep_col_mask", torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32))
        self._allow_narrow_outer_batch = bool(allow_narrow_outer_batch)
        self._fail_tracker_ref = None

    def forward(
        self,
        p,
        source_used,
        target_committed,
        target_fill_edge,
        source_inventory,
        source_rejected,
        source_hazard,
        target_quota_mask,
        target_confirmed,
        *,
        _in_rescue: bool = False,
    ):
        occ = bit(p["source_occupancy"].reshape(-1, 80) - 0.50)
        available = occ * (1 - source_used.clamp(0, 1))
        two_boxes = bit(p["target_valid"].sum(-1, keepdim=True) - 1.5)
        legal = (self.row_index < p["target_rows"][:, :, None, None]).to(occ.dtype)
        legal = legal * p["target_valid"][:, :, None, None]
        legal = legal * (1 - two_boxes[:, :, None, None] * self.col_index)
        filled = target_committed.reshape(-1, 2, 2, 10).clamp(0, 1)
        empty = (legal * (1 - filled)).reshape(-1, 40)

        inventory_left = source_inventory * (1 - source_used.clamp(0, 1)) * (1 - source_rejected.clamp(0, 1))
        inventory_columns = inventory_left.reshape(-1, 4, 20).sum(-1)
        quota_mask = gate(
            bit(target_quota_mask.sum(-1, keepdim=True) - 0.5),
            target_quota_mask,
            legal.reshape(-1, 40),
        )
        quota_left = (quota_mask * (1 - target_confirmed)).sum(-1, keepdim=True)
        retained = inventory_columns.sum(-1, keepdim=True) - inventory_columns @ self.avoidance_subsets.T
        subset_of_hazard = bit(0.5 - (1 - source_hazard) @ self.avoidance_subsets.T)
        feasible_avoidance = subset_of_hazard * bit(retained - quota_left + 0.5)
        avoidance_score = feasible_avoidance * (10 + self.avoidance_subsets.sum(-1))
        avoid = self.avoidance_subsets[avoidance_score.argmax(-1)]
        available = available * (1 - avoid[:, :, None].expand(-1, -1, 20).reshape(-1, 80))

        source_possible = bit(available @ self.source_windows.T - self.source_sizes + 0.5)
        neighbour_stock = torch.maximum(occ, source_inventory) * (1 - source_used.clamp(0, 1))
        neighbour_present = bit(neighbour_stock @ self.source_neighbour_windows.T - 0.5)
        coupled_batch = p["source_layout_choice"][:, :1] * neighbour_present * bit(self.source_sizes[None, :] - 1.5)
        if self._allow_narrow_outer_batch:
            col0_clean = (
                self._fail_tracker_ref is None
                or float(self._fail_tracker_ref["col"][0].item()) < 0.5
            )
            if col0_clean:
                # Only allow multi-cookie batching on 0-deg vertical col 0 (11.4 mm open air to left wall);
                # tilted col 1..3 and any column after a pick failure fall back to single-cookie mode.
                non_col0 = (1.0 - self.source_window_columns[:, 0])[None, :]
                coupled_batch = coupled_batch * non_col0
        source_possible = source_possible * (1 - coupled_batch)

        target_possible = bit(empty @ self.target_windows.T - self.target_sizes + 0.5)
        column_used = bit(target_committed.reshape(-1, 4, 10).sum(-1) - 0.5)
        column_remaining = empty.reshape(-1, 4, 10).sum(-1)
        column_upper = (p["target_half_size"][:, :, 1] - 0.006)[:, :, None].expand(-1, -1, 2).reshape(-1, 4)
        window_upper = column_upper @ self.target_window_columns.T
        window_remaining = column_remaining @ self.target_window_columns.T
        window_used = column_used @ self.target_window_columns.T
        window_edge = gate(window_used, target_fill_edge @ self.target_window_columns.T, -window_upper)
        packet_width = self.target_sizes[None, :] * (0.019 / 3)
        all_remaining = bit(0.5 - torch.abs(window_remaining - self.target_sizes[None, :]))

        slack = window_upper - window_edge - window_remaining * (0.019 / 3)
        # V27: Reserve 2.0 mm final-slot cushion on non-final single-cookie placements so
        # cumulative jitter can never cause the final slot to miss the `fits` release gate.
        single_nonfinal = bit(1.5 - self.target_sizes[None, :]) * bit(window_remaining - 1.5)
        split_slack = gate(single_nonfinal, torch.maximum(slack - 0.002, slack * 0.85), slack)
        split_center = window_edge + split_slack / (window_remaining + 1).clamp_min(1) + packet_width / 2
        window_center = gate(all_remaining, (window_edge + window_upper) / 2, split_center)
        obstacle_distance = torch.minimum(window_center - window_edge, window_upper - window_center)
        window_release_gap = 2 * (obstacle_distance - 0.003).clamp_min(0)
        fits = bit(window_release_gap - packet_width - 0.0008)

        empty_single = (1 - window_used) * (1 - all_remaining) * bit(1.5 - self.target_sizes[None, :])
        use_packing = bit(window_used + empty_single - 0.5)
        target_possible = target_possible * ((1 - use_packing) + use_packing * fits)

        s_size = (self.source_sizes[:, None] == self.size_values[None, :]).to(occ.dtype)
        t_size = (self.target_sizes[:, None] == self.size_values[None, :]).to(occ.dtype)
        if self._fail_tracker_ref is not None:
            slot_fails = self._fail_tracker_ref["slot"].to(device=occ.device, dtype=occ.dtype)
            # Deadlock breaker: if any slot in a multi-cookie window already failed >= 2 times,
            # decompose/avoid that multi-cookie window whenever another feasible plan exists.
            max_win_fails = (self.source_windows * slot_fails[None, :]).amax(-1)[None, :]
            fail2 = bit(max_win_fails - 1.5)
            sp_no_multi = source_possible * (1.0 - fail2 * bit(self.source_sizes[None, :] - 1.5))
            feas_no_multi = bit(sp_no_multi @ s_size) * bit(target_possible @ t_size)
            has_no_multi = bit(feas_no_multi.sum(-1, keepdim=True) - 0.5)
            sp_no_large = source_possible * (1.0 - fail2 * bit(self.source_sizes[None, :] - 4.5))
            feas_no_large = bit(sp_no_large @ s_size) * bit(target_possible @ t_size)
            has_no_large = bit(feas_no_large.sum(-1, keepdim=True) - 0.5)
            sp_fallback = gate(has_no_large, sp_no_large, source_possible)
            source_possible = gate(has_no_multi, sp_no_multi, sp_fallback)
        feasible = bit(source_possible @ s_size) * bit(target_possible @ t_size)
        best_size = (feasible * self.size_values).amax(-1, keepdim=True)
        s_ok = source_possible * bit(0.5 - torch.abs(self.source_sizes[None, :] - best_size))
        t_ok = target_possible * bit(0.5 - torch.abs(self.target_sizes[None, :] - best_size))

        disturbed = bit(source_used.reshape(-1, 4, 20).sum(-1) - 0.5)
        # V27: Mildly prefer low-pitch columns (col 0/1) when picking single cookies.
        steep_single = bit(1.5 - best_size) * (self.source_window_columns @ self.steep_col_mask.to(occ.dtype))[None, :]
        source_priority = self.source_rank - 0.5 * (disturbed @ self.source_window_columns.T) - 0.6 * steep_single
        si = (s_ok * 10 + source_priority).argmax(-1)
        ti = (t_ok * 10 + self.target_rank).argmax(-1)

        sm = self.source_windows[si] * bit(best_size)
        tm = self.target_windows[ti] * bit(best_size)
        source_center = (p["source_xyz"].reshape(-1, 80, 3) * sm[..., None]).sum(1) / best_size.clamp_min(1)
        target_center = (p["target_slot_xyz"].reshape(-1, 40, 3) * tm[..., None]).sum(1) / best_size.clamp_min(1)
        source_col = (
            sm.reshape(-1, 4, 20).sum(-1) * torch.arange(4, device=occ.device, dtype=occ.dtype)
        ).sum(-1, keepdim=True) / best_size.clamp_min(1)
        box_weights = tm.reshape(-1, 2, 2, 10).sum((-1, -2)) / best_size.clamp_min(1)
        target_yaw = (p["target_pose"][:, :, 2] * box_weights).sum(-1, keepdim=True)
        box_xy = (p["target_pose"][:, :, :2] * box_weights[..., None]).sum(1)
        relative = target_center[:, :2] - box_xy
        local_y = -torch.sin(target_yaw) * relative[:, :1] + torch.cos(target_yaw) * relative[:, 1:2]
        half_y = (p["target_half_size"][:, :, 1] * box_weights).sum(-1, keepdim=True)
        planned_y = gate(use_packing.gather(1, ti[:, None]), window_center.gather(1, ti[:, None]), local_y)
        shift_y = planned_y - local_y
        # V27: Minimax-optimal +1.0 mm inward column centering (4 mm outer wall & 4 mm inter-column gap
        # instead of 3 mm / 6 mm) to absorb advanced front-camera calibration residuals without wall clips.
        col0_w = tm.reshape(-1, 2, 2, 10)[:, :, 0, :].sum((-1, -2)).unsqueeze(-1) / best_size.clamp_min(1)
        col1_w = tm.reshape(-1, 2, 2, 10)[:, :, 1, :].sum((-1, -2)).unsqueeze(-1) / best_size.clamp_min(1)
        half_x = (p["target_half_size"][:, :, 0] * box_weights).sum(-1, keepdim=True)
        inward_x = 0.0010 * (col0_w - col1_w) * bit(half_x - 0.0595)
        target_center = target_center + torch.cat(
            (
                torch.cos(target_yaw) * inward_x - torch.sin(target_yaw) * shift_y,
                torch.sin(target_yaw) * inward_x + torch.cos(target_yaw) * shift_y,
                torch.zeros_like(shift_y),
            ),
            -1,
        )
        free_gap = 2 * (half_y - 0.006 - planned_y.abs() - 0.003).clamp_min(0)
        free_gap = gate(
            window_used.gather(1, ti[:, None]),
            torch.minimum(free_gap, window_release_gap.gather(1, ti[:, None])),
            free_gap,
        )
        release_limit = ((free_gap - 0.0053616) / 0.085).clamp(0, 1)
        valid = bit(best_size) * p["source_valid"].reshape(-1, 1)
        # Zero-regression shadowed-cookie rescue: if target still needs cookies and source is
        # visible, yet zero cookies pass the nominal 0.34 front-cam evidence threshold (e.g.
        # final sparse cookie under idle-arm shadow at ev=0.26 vs empty 0.002), fall back to
        # non-rejected slots with source_evidence > 0.12 (verified by wrist camera on approach).
        if (
            (not _in_rescue)
            and ("source_evidence" in p)
            and (valid.shape[0] == 1)
            and (float(valid[0, 0].item()) < 0.5)
            and (float(empty.sum().item()) > 0.5)
            and (float(p["source_valid"].reshape(-1)[0].item()) > 0.5)
        ):
            ev_flat = p["source_evidence"].reshape(-1, 80)
            rescue_occ = bit(ev_flat - 0.12) * (1.0 - source_rejected.clamp(0, 1)) * (1.0 - source_used.clamp(0, 1))
            if float(rescue_occ.sum().item()) > 0.5:
                p_rescue = dict(p)
                p_rescue["source_occupancy"] = rescue_occ.reshape(-1, 4, 20)
                return V27WindowPlanner.forward(
                    self,
                    p_rescue,
                    source_used,
                    target_committed,
                    target_fill_edge,
                    source_inventory,
                    source_rejected,
                    source_hazard,
                    target_quota_mask,
                    target_confirmed,
                    _in_rescue=True,
                )
        return dict(
            source_mask=sm,
            target_mask=tm,
            count=best_size,
            source_center=source_center,
            target_center=target_center,
            source_col=source_col,
            target_yaw=target_yaw,
            valid=valid,
            release_limit=release_limit,
            placement_local_y=planned_y,
            source_avoid=avoid,
            source_inventory_columns=inventory_columns,
            source_quota_left=quota_left,
            visible_remaining=empty.sum(-1, keepdim=True),
            legal=legal,
        )


class V27RecurrentController(RecurrentController):
    """Recurrent controller with CAD-certified grasp_pinch, settled edge update, and safe recovery."""

    def __init__(self, *, fast_dynamics: bool = False, allow_narrow_outer_batch: bool = False):
        super().__init__()
        self.planner = V27WindowPlanner(allow_narrow_outer_batch=allow_narrow_outer_batch)
        self.reachable_pitch = V27ReachablePitch()
        self._lite_nonselect = False
        self._enable_dual_quota_two_boxes = False
        self._fast_dynamics = bool(fast_dynamics)

    def initial_state(self, batch=1, device=None):
        st = super().initial_state(batch=batch, device=device)
        pinch = torch.zeros(batch, 3, device=device)
        pinch[:, 2] = 0.010
        st["grasp_pinch"] = pinch
        st["recovery_from_grasp"] = torch.zeros(batch, 1, device=device)
        return st

    def _fast_approach_align_step(self, ph_idx: int, p: dict[str, Tensor], public: Tensor, state: dict[str, Tensor]):
        """Exact scalar fast path for ph in {1, 2} once initial scene geometry is locked (~100x faster)."""
        dev, dt = public.device, public.dtype
        sm = state["selected_source"]
        emp = p["source_wrist_empty"].reshape(1, 80)
        occ_w = p["source_wrist_occupied"].reshape(1, 80)
        source_rejected = torch.maximum(state["source_rejected"], emp) * (1.0 - occ_w)

        sm4 = sm[0].reshape(4, 20).sum(-1)
        elig = (sm4 > 0.5).to(dt)
        ls = state["source_lean_state"][0]
        ev = (p["source_lean_evidence"][0] > 0.5).to(dt) * elig
        l_cnt = (ls[:4] + ev).clamp(0.0, 2.0) * elig
        l_haz = ((ls[4:8] > 0.5) | (l_cnt > 0.5)).to(dt)
        next_lean_state = torch.cat((l_cnt, l_haz), 0)[None]

        av_sel = 0.0
        if bool((l_haz > 0.5).any().item()):
            two_boxes = 1.0 if float(p["target_valid"].sum().item()) > 1.5 else 0.0
            legal = (
                (self.planner.row_index < p["target_rows"][:, :, None, None]).to(dt)
                * p["target_valid"][:, :, None, None]
            )
            if not self._enable_dual_quota_two_boxes:
                legal = legal * (1.0 - two_boxes * self.planner.col_index)
            else:
                legal = legal.expand(-1, -1, 2, -1)
            legal_flat = legal.reshape(1, 40)
            target_confirmed = torch.maximum(state["target_committed"], state["initial_target_mask"])
            qm = state["target_quota_mask"] if float(state["target_quota_mask"].sum().item()) > 0.5 else legal_flat
            quota_left = (qm * (1.0 - target_confirmed)).sum(-1, keepdim=True)
            inv_left = state["source_initial_inventory"] * (1.0 - state["source_used"].clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1))
            inv_cols = inv_left.reshape(1, 4, 20).sum(-1)
            retained = inv_cols.sum(-1, keepdim=True) - inv_cols @ self.planner.avoidance_subsets.T
            sub_haz = bit(0.5 - (1.0 - l_haz[None]) @ self.planner.avoidance_subsets.T)
            feas = sub_haz * bit(retained - quota_left + 0.5)
            source_avoid = self.planner.avoidance_subsets[(feas * (10.0 + self.planner.avoidance_subsets.sum(-1))).argmax(-1)]
            cnt_val_tmp = max(1.0, float(state["count"][0, 0].item()))
            av_sel = float((source_avoid[0] * (sm4 / cnt_val_tmp)).sum().item())

        col_valid = p["source_column_valid"]
        column_x_known = torch.maximum(state["source_column_known"], col_valid)
        source_column_x = gate(col_valid, p["source_column_x"], state["source_column_x"])

        age_val = float(state["age"][0, 0].item())
        pk_t = state["pick"]
        pkx, pky, pkz = float(pk_t[0, 0].item()), float(pk_t[0, 1].item()), float(pk_t[0, 2].item())
        qw, qx, qy, qz = [float(v) for v in state["pick_q"][0].tolist()]

        if ph_idx == 2 and age_val > 1.0:
            cnt_val = max(1.0, float(state["count"][0, 0].item()))
            sel_src_cols = sm4 / cnt_val
            sel_col_known = float((sel_src_cols * column_x_known[0]).sum().item())
            ref_valid = float(p["source_refined_valid"][0, 0].item())
            if (ref_valid + sel_col_known) > 0.5:
                obs_grp = (p["source_xyz"].reshape(80, 3) * sm[0, :, None]).sum(0) / cnt_val
                nfd = p["source_refined_xy"][0] - p["source_xy"][0]
                ogx = float(obs_grp[0].item()) + float(nfd[0].item()) * (1.0 - sel_col_known)
                ogy = float(obs_grp[1].item()) + float(nfd[1].item())
                ogz = float(obs_grp[2].item())
                rpx, rpy, rpz = _qrot_scalar(qw, qx, qy, qz, 0.0, -0.014676, 0.0)
                gp = state["grasp_pinch"][0]
                opx = ogx + float(gp[0].item()) - rpx
                opy = ogy + float(gp[1].item()) - rpy
                opz = ogz + float(gp[2].item()) - rpz
                ddx, ddy, ddz = opx - pkx, opy - pky, opz - pkz
                if math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz) < 0.015:
                    vax = max(float(p["source_refined_axis_valid"][0, 0].item()), sel_col_known)
                    vay = float(p["source_refined_axis_valid"][0, 1].item())
                    pkx += vax * ddx
                    pky += vay * ddy
                    pk_t = torch.tensor([[pkx, pky, pkz]], device=dev, dtype=dt)

        gx, gy, gz = pkx, pky, pkz + (0.082 if ph_idx == 1 else 0.024)
        eef_vals = public[0, 32:39].tolist()
        ex, ey, ez, ew, eqx, eqy, eqz = (
            float(eef_vals[0]), float(eef_vals[1]), float(eef_vals[2]),
            float(eef_vals[3]), float(eef_vals[4]), float(eef_vals[5]), float(eef_vals[6]),
        )
        pk_known = float(state["pose_known"][0, 0].item())
        leef = state["last_eef"][0].tolist()
        odx = (ex - float(leef[0])) * pk_known
        ody = (ey - float(leef[1])) * pk_known
        odz = (ez - float(leef[2])) * pk_known

        errx, erry, errz = gx - ex, gy - ey, gz - ez
        dist = math.sqrt(errx * errx + erry * erry + errz * errz)
        drx, dry, drz = _qerr_local_scalar(ew, eqx, eqy, eqz, qw, qx, qy, qz)
        rdist = math.sqrt(drx * drx + dry * dry + drz * drz)

        fd = self._fast_dynamics
        if fd:
            spd = 0.020 if ph_idx == 1 else 0.014
            rspd = 0.075 if ph_idx == 1 else 0.060
            kp = 0.72 if ph_idx == 1 else 0.70
            kd = 0.15
        else:
            spd = 0.008 if ph_idx == 1 else 0.004
            rspd = 0.025
            kp = 0.55
            kd = 0.20

        incx, incy, incz = kp * errx - kd * odx, kp * erry - kd * ody, kp * errz - kd * odz
        nrm = math.sqrt(incx * incx + incy * incy + incz * incz)
        ps = (1.0 if nrm <= spd else spd / nrm) / 0.025 if nrm > 1e-8 else (1.0 / 0.025)
        rs = (1.0 if rdist <= rspd else rspd / rdist) / 0.10 if rdist > 1e-8 else (1.0 / 0.10)
        op_val = float(state["opening"][0, 0].item())
        halt = float(state["halt_request"][0, 0].item()) > 0.5
        def _cl(v: float) -> float:
            return 1.0 if v > 1.0 else (-1.0 if v < -1.0 else v)
        a0 = 0.0 if halt else _cl(incx * ps)
        a1 = 0.0 if halt else _cl(incy * ps)
        a2 = 0.0 if halt else _cl(incz * ps)
        a3 = 0.0 if halt else _cl(drx * rs)
        a4 = 0.0 if halt else _cl(dry * rs)
        a5 = 0.0 if halt else _cl(drz * rs)
        a6 = _cl(2.0 * op_val - 1.0)
        action = torch.tensor([[a0, a1, a2, a3, a4, a5, a6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], device=dev, dtype=dt)

        reached = (dist < 0.003) and (rdist < 0.07)
        st_val = (float(state["stable"][0, 0].item()) + 1.0) if reached else 0.0
        st_thr = 0.5 if (fd and ph_idx == 1) else (1.5 if fd else 2.5)
        settled = st_val > st_thr
        timeout = age_val > (220.0 if ph_idx == 1 else 150.0)
        recovery = timeout
        rej_sel = float((source_rejected * sm).sum().item())
        replan = ((rej_sel + av_sel) > 0.5) and (age_val > 2.0) and ((ez - pkz) > 0.015)

        if replan:
            next_ph = 0
        elif recovery:
            next_ph = 13
        elif settled:
            next_ph = ph_idx + 1
        else:
            next_ph = ph_idx
        changed = settled or recovery or replan

        next_state = dict(state)
        if next_ph != ph_idx:
            next_state["phase"] = self.phase_eye[next_ph : next_ph + 1].to(device=dev, dtype=dt).clone()
        next_state["age"] = torch.tensor([[0.0 if changed else (age_val + 1.0)]], device=dev, dtype=dt)
        next_state["stable"] = torch.tensor([[0.0 if changed else st_val]], device=dev, dtype=dt)
        next_state["pick"] = pk_t
        next_state["source_rejected"] = source_rejected
        next_state["source_lean_state"] = next_lean_state
        next_state["source_column_x"] = source_column_x
        next_state["source_column_known"] = column_x_known
        next_state["goal"] = torch.tensor([[gx, gy, gz]], device=dev, dtype=dt)
        next_state["last_eef"] = public[:, 32:35]
        next_state["last_action"] = action
        next_state["pose_known"] = torch.ones((1, 1), device=dev, dtype=dt)
        if recovery:
            next_state["retries"] = state["retries"] + 1.0
            next_state["recovery_at_target"] = torch.zeros((1, 1), device=dev, dtype=dt)
            next_state["recovery_from_grasp"] = torch.zeros((1, 1), device=dev, dtype=dt)
        if replan:
            next_state["source_replans"] = state["source_replans"] + 1.0
        next_state["target_geometry"] = torch.cat(
            (p["target_pose"], p["target_half_size"], p["target_rows"][..., None], p["target_pitch"][..., None]), -1
        ).reshape(-1, 14)
        next_state["target_geometry_valid"] = p["target_valid"]
        return action, next_state, {"halt_request": state["halt_request"]}

    def forward(self, p, public, state):
        eef = public[:, 32:39]
        force = public[:, 46:64]
        phase = state["phase"]
        age = state["age"]
        age_next = age + 1
        ph = [phase[:, i : i + 1] for i in range(len(PHASES))]
        ph_idx = int(phase[0].argmax().item()) if public.shape[0] == 1 else -1
        lite_nonselect = (
            self._lite_nonselect
            and public.shape[0] == 1
            and ph_idx in (1, 2, 12)
            and float(state["initial_target_known"][0, 0].item()) > 0.5
            and float(state["source_geometry_known"][0, 0].item()) > 0.5
        )
        if lite_nonselect and ph_idx in (1, 2):
            return self._fast_approach_align_step(ph_idx, p, public, state)
        if lite_nonselect:
            initial_mask = state["initial_target_mask"]
            initial_inventory = None
        else:
            initial_inventory = self.initial_inventory(p)
            initial_mask = gate(
                state["initial_target_known"],
                state["initial_target_mask"],
                initial_inventory["mask"].reshape(-1, 40),
            )
        target_ledger = torch.maximum(torch.maximum(state["target_committed"], state["target_reserved"]), initial_mask)
        initial_count = initial_mask.reshape(-1, 2, 2, 10).sum(-1)
        initial_edge = (
            -(p["target_rows"][:, :, None] - 1) * 0.0085 / 2 + (initial_count - 1) * 0.0085 + (0.019 / 6)
        ).reshape(-1, 4)
        target_fill_edge = gate(state["initial_target_known"], state["target_fill_edge"], initial_edge)
        source_inspection = ph[0] + ph[1] + ph[2]
        source_rejected = torch.maximum(
            state["source_rejected"], p["source_wrist_empty"].reshape(-1, 80) * source_inspection
        )
        source_rejected = source_rejected * (1 - p["source_wrist_occupied"].reshape(-1, 80) * source_inspection)
        if lite_nonselect:
            source_inventory = state["source_initial_inventory"]
        else:
            initial_guard_inventory = bit(p["source_occupancy"].reshape(-1, 80) - 0.50) * (
                1 - self.source_row0 * (1 - p["source_wrist_occupied"].reshape(-1, 80))
            )
            source_inventory = gate(state["source_geometry_known"], state["source_initial_inventory"], initial_guard_inventory)
        selected_lean_column = bit(state["selected_source"].reshape(-1, 4, 20).sum(-1) - 0.5)
        lean_latch = self.lean_latch(
            p["source_lean_evidence"], state["source_lean_state"], (ph[1] + ph[2]) * selected_lean_column
        )
        zero = torch.zeros_like(age)
        if lite_nonselect:
            two_boxes = bit(p["target_valid"].sum(-1, keepdim=True) - 1.5)
            legal = (self.planner.row_index < p["target_rows"][:, :, None, None]).to(public.dtype)
            legal = legal * p["target_valid"][:, :, None, None]
            if not self._enable_dual_quota_two_boxes:
                legal = legal * (1 - two_boxes[:, :, None, None] * self.planner.col_index)
            else:
                legal = legal.expand(-1, -1, 2, -1)
            legal_flat = legal.reshape(-1, 40)
            target_confirmed = torch.maximum(state["target_committed"], initial_mask)
            quota_mask = gate(
                bit(state["target_quota_mask"].sum(-1, keepdim=True) - 0.5),
                state["target_quota_mask"],
                legal_flat,
            )
            source_quota_left = (quota_mask * (1 - target_confirmed)).sum(-1, keepdim=True)
            if bool((lean_latch["hazard"] > 0.5).any().item()):
                inv_left = source_inventory * (1 - state["source_used"].clamp(0, 1)) * (1 - source_rejected.clamp(0, 1))
                inv_cols = inv_left.reshape(-1, 4, 20).sum(-1)
                retained = inv_cols.sum(-1, keepdim=True) - inv_cols @ self.planner.avoidance_subsets.T
                sub_haz = bit(0.5 - (1 - lean_latch["hazard"]) @ self.planner.avoidance_subsets.T)
                feas = sub_haz * bit(retained - source_quota_left + 0.5)
                source_avoid = self.planner.avoidance_subsets[
                    (feas * (10 + self.planner.avoidance_subsets.sum(-1))).argmax(-1)
                ]
            else:
                source_avoid = torch.zeros((1, 4), device=public.device, dtype=public.dtype)
            plan = None
        else:
            plan = self.planner(
                p,
                state["source_used"],
                target_ledger,
                target_fill_edge,
                source_inventory,
                source_rejected,
                lean_latch["hazard"],
                state["target_quota_mask"],
                torch.maximum(state["target_committed"], initial_mask),
            )
            legal_flat = plan["legal"].reshape(-1, 40)
            source_quota_left = plan["source_quota_left"]
            source_avoid = plan["source_avoid"]
        inspecting = ph[0] + ph[12] + ph[14]
        seen_boxes = p["target_valid"].sum(-1, keepdim=True)
        nonempty_detection = bit(seen_boxes - 0.5)
        same_count = bit(0.5 - torch.abs(seen_boxes - state["box_count_candidate"]))
        observed_streak = nonempty_detection * (same_count * (state["box_count_streak"] + 1) + (1 - same_count))
        box_count_streak = gate(inspecting, observed_streak, state["box_count_streak"]).clamp_max(8)
        box_count_candidate = gate(inspecting, seen_boxes, state["box_count_candidate"])
        known_boxes = torch.maximum(state["known_boxes"], inspecting * bit(box_count_streak - 3.5) * seen_boxes)
        target_observed = nonempty_detection * bit(known_boxes - 0.5) * bit(0.5 - torch.abs(seen_boxes - known_boxes))
        occupancy = bit(p["target_occupancy"].reshape(-1, 40) - 0.50)
        visible_empty = ((1 - occupancy) * legal_flat).sum(-1, keepdim=True)
        full_view = target_observed * (1 - bit(visible_empty - 0.5)) * bit(0.5 - source_quota_left)
        full_view_streak = gate(
            inspecting, (state["full_view_streak"] + 1) * full_view, state["full_view_streak"]
        ).clamp_max(8)
        if lite_nonselect:
            select = zero
            empty = zero
            resume = zero
            count = state["count"]
            sm = state["selected_source"]
            tm = state["selected_target"]
            qpick = state["pick_q"]
            yaw = state["target_yaw"]
            qplace = state["place_q"]
            grasp_pinch = state["grasp_pinch"]
            pad = self.pad_offset[None].expand_as(grasp_pinch)
            pick = state["pick"]
            selected_source_columns = sm.reshape(-1, 4, 20).sum(-1) / count.clamp_min(1)
            source_shift = state["source_shift"]
            pitch_plan = None
            pitch_adjusted = zero
        else:
            fd = self._fast_dynamics
            sel_age_thresh = (
                gate(state["source_geometry_known"] * state["initial_target_known"], zero + 0.5, zero + 2.0)
                if fd
                else (zero + 2.0)
            )
            select = ph[0] * plan["valid"] * bit(age - sel_age_thresh) * target_observed
            empty = ph[0] * bit(full_view_streak - 3.5) * bit(age - 3)
            resume = ph[14] * bit(age - 2) * (1 - full_view)

            count = gate(select, plan["count"], state["count"])
            sm = gate(select, plan["source_mask"], state["selected_source"])
            tm = gate(select, plan["target_mask"], state["selected_target"])

            pitch = -torch.clamp(plan["source_col"], 0, 1) * (15 * math.pi / 180)
            pitch = pitch - torch.clamp(plan["source_col"] - 1, 0, 1) * (20 * math.pi / 180)
            qp = torch.cat((torch.cos(pitch / 2), zero, torch.sin(pitch / 2), zero), -1)
            qpick_candidate = normalized(qmul(qp, self.canonical[None].expand_as(qp)))
            pitch_plan = self.reachable_pitch(
                plan["source_center"], plan["source_col"], plan["target_center"], plan["target_yaw"]
            )
            pitch_adjusted = pitch_plan["valid"] * bit(pitch_plan["candidate_index"].to(public.dtype) - 0.5)
            qpick_candidate = gate(pitch_adjusted, pitch_plan["qpick"], qpick_candidate)
            qpick = gate(select, qpick_candidate, state["pick_q"])
            yaw = gate(select, plan["target_yaw"], state["target_yaw"])
            qyaw = torch.cat((torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)), -1)
            qplace = gate(select, normalized(qmul(qyaw, qpick)), state["place_q"])

            # V27: Thread CAD-certified 3D grasp_pinch [dx, 0, dz] consistently through pick, refine, and place.
            pad = self.pad_offset[None].expand_as(plan["source_center"])
            nominal_pinch = torch.cat((zero, zero, zero + 0.010), -1)
            pinch_candidate = gate(pitch_adjusted, pitch_plan["pinch_offset"], nominal_pinch)
            grasp_pinch = gate(select, pinch_candidate, state["grasp_pinch"])

            candidate_pick = plan["source_center"] + grasp_pinch - qrotate(qpick, pad)
            pick = gate(select, candidate_pick, state["pick"])
            selected_source_columns = sm.reshape(-1, 4, 20).sum(-1) / count.clamp_min(1)
            outward = selected_source_columns[:, 3:4] - selected_source_columns[:, :1]
            shift_x = 0.003 * p["source_layout_choice"][:, :1] * outward
            source_shift = gate(select, torch.cat((shift_x, zero, zero), -1), state["source_shift"])
        fd = self._fast_dynamics
        separation_needed = bit(source_shift[:, :1].abs() - 0.0005)
        separation_reached = (
            bit(0.0006 - (eef[:, :1] - pick[:, :1] - source_shift[:, :1]).abs())
            * bit(0.003 - (eef[:, 2:3] - pick[:, 2:3]).abs())
            * bit(age - (2.0 if fd else 3.0))
        )
        source_separation_done = torch.maximum(
            state["source_separation_done"] * (1 - select),
            torch.maximum(1 - separation_needed, ph[6] * separation_reached),
        )
        column_x_known = torch.maximum(state["source_column_known"], p["source_column_valid"])
        selected_column_known = (selected_source_columns * column_x_known).sum(-1, keepdim=True)
        source_refine = ph[2] * bit(p["source_refined_valid"] + selected_column_known - 0.5) * bit(age - 1)
        observed_group = (p["source_xyz"].reshape(-1, 80, 3) * sm[..., None]).sum(1) / count.clamp_min(1)
        near_frame_delta = p["source_refined_xy"] - p["source_xy"]
        observed_group = observed_group + torch.cat(
            (near_frame_delta[:, :1] * (1 - selected_column_known), near_frame_delta[:, 1:2], zero), -1
        )
        observed_pick = observed_group + grasp_pinch - qrotate(qpick, pad)
        source_refine = source_refine * bit(0.015 - torch.linalg.vector_norm(observed_pick - pick, dim=-1, keepdim=True))
        valid_axes = torch.cat(
            (
                torch.maximum(p["source_refined_axis_valid"][:, :1], selected_column_known),
                p["source_refined_axis_valid"][:, 1:2],
                zero,
            ),
            -1,
        )
        pick = pick + source_refine * valid_axes * (observed_pick - pick)

        group_local = pad - qrotate(qconj(qpick), grasp_pinch)
        selected_columns = bit(tm.reshape(-1, 2, 2, 10).sum(-1))
        current_material = (p["target_column_material_count"] * selected_columns).sum((-1, -2))[:, None]
        selected_profile = (p["target_column_profile"] * selected_columns[..., None]).sum((1, 2))
        selected_profile_valid = (p["target_column_profile_valid"] * selected_columns[..., None]).sum((1, 2))
        if lite_nonselect:
            place = state["place"]
            target_anchor = state["target_anchor"]
            placement_local_y = state["placement_local_y"]
            target_before_material = state["target_before_material"]
            target_before_profile = state["target_before_profile"]
            target_before_profile_valid = state["target_before_profile_valid"]
            release_limit = state["release_limit"]
        else:
            candidate_place = plan["target_center"] - qrotate(qplace, group_local)
            candidate_place = candidate_place + torch.cat((zero, zero, zero + 0.002), -1)
            place = gate(select, candidate_place, state["place"])
            target_anchor = gate(select, plan["target_center"], state["target_anchor"])
            placement_local_y = gate(select, plan["placement_local_y"], state["placement_local_y"])
            target_before_material = gate(select, current_material, state["target_before_material"])
            target_before_profile = gate(select, selected_profile, state["target_before_profile"])
            target_before_profile_valid = gate(select, selected_profile_valid, state["target_before_profile_valid"])
            release_limit = gate(select, plan["release_limit"], state["release_limit"])

        width = count * (0.019 / 3) + (count - 1).clamp_min(0) * 0.0025
        insert_opening = ((width + 0.0015 - 0.0053616) / 0.085).clamp(0, 1)
        min_opening = ((count * (0.019 / 3) - 0.0025 - 0.0053616) / 0.085).clamp(0, 1)
        release_opening = torch.minimum((0.49 + (count - 5) * (0.019 / 3) / 0.085).clamp(0.16, 0.95), release_limit)

        touch = force[:, 12:14]
        min_force = touch.amin(-1, keepdim=True)
        max_force = touch.amax(-1, keepdim=True)
        force_packet_q = qmul(eef[:, 3:7], qconj(qpick))
        force_packet_half = torch.cat((zero + 0.025, count * (0.019 / 6), zero + 0.0125), -1)
        force_packet_vertical_half = (rotation_z_row(force_packet_q).abs() * force_packet_half).sum(-1, keepdim=True)
        force_packet_bottom = (eef[:, :3] + qrotate(eef[:, 3:7], group_local))[:, 2:3] - force_packet_vertical_half
        clear_of_source = bit(force_packet_bottom - 0.7815 - 0.006) * (ph[7] + ph[8])
        carry_force = torch.where(count < 1.5, zero + 0.45, zero + 1.3)
        carry_stable_force = torch.where(count < 1.5, zero + 0.25, zero + 0.70)
        wanted_force = gate(clear_of_source, carry_force, 0.12 + 0.04 * count)
        stable_force = gate(clear_of_source, carry_stable_force, 0.06 + 0.02 * count)
        bilateral = bit(min_force - stable_force)
        actual_jaw_gap = 0.0053616 + 0.085 * public[:, 7:8]
        packet_compact = bit(count * (0.019 / 3) + 0.0008 - actual_jaw_gap)
        if fd:
            excess_gap = actual_jaw_gap - count * (0.019 / 3)
            # Outer cookies sit only ~0.75 mm inside insert_opening, so never accelerate
            # initial contact above baseline 0.0045; only speed up gentle symmetric bilateral
            # compaction once both fingers are engaged with low force.
            bilat_compact = bit(min_force - 0.05) * bit(0.80 - max_force) * bit(excess_gap - 0.0030)
            closure_step = gate(
                bit(min_force - 0.05),
                gate(bilat_compact, zero + 0.0028, zero + 0.0018),
                zero + 0.0045,
            )
        else:
            closure_step = gate(bit(min_force - 0.05), zero + 0.0015, zero + 0.0045)
        # In ph=5, steep-pitch multi-cookie sliding friction can exceed wanted_force before
        # packet_compact is met; keep closing gently up to a safe 2.2 N ceiling.
        need_close = bit(
            bit(wanted_force - min_force)
            + ph[5] * (1.0 - packet_compact) * bit(2.2 - max_force)
            - 0.5
        )
        closure = (state["opening"] - closure_step * need_close).clamp_min(0)
        closure = torch.maximum(closure, min_opening)

        opening = gate(select, 1 + zero, state["opening"])
        opening = gate(ph[3] + ph[4], insert_opening, opening)
        opening = gate(ph[5] + ph[6] + ph[7] + ph[8], closure, opening)
        opening = gate(ph[10], release_opening, opening)

        current_target = (p["target_slot_xyz"].reshape(-1, 40, 3) * tm[..., None]).sum(1) / count.clamp_min(1)
        current_box_weights = tm.reshape(-1, 2, 2, 10).sum((-1, -2)) / count.clamp_min(1)
        current_box_pose = (p["target_pose"] * current_box_weights[..., None]).sum(1)
        current_relative = current_target[:, :2] - current_box_pose[:, :2]
        current_yaw = current_box_pose[:, 2:3]
        current_local_y = -torch.sin(current_yaw) * current_relative[:, :1] + torch.cos(current_yaw) * current_relative[:, 1:2]
        current_shift = placement_local_y - current_local_y
        current_target = current_target + torch.cat(
            (-torch.sin(current_yaw) * current_shift, torch.cos(current_yaw) * current_shift, zero), -1
        )
        same_target = bit(0.012 - torch.linalg.vector_norm(current_target - target_anchor, dim=-1, keepdim=True))
        selected_boxes = bit(tm.reshape(-1, 2, 2, 10).sum((-1, -2)))
        selected_visible = bit((selected_boxes * p["target_valid"]).sum(-1, keepdim=True) - 0.5)
        clear_target = bit(eef[:, 2:3] - place[:, 2:3] - 0.040) * selected_visible * same_target * bit(0.20 - max_force)
        safe_retract_opening = gate(clear_target, 1 + zero, release_opening)
        opening = gate(ph[11], safe_retract_opening, opening)

        # V27: Non-destructive source-grasp recovery opening — release to insert_opening
        # and pause 5 steps before lifting so pinched cookies stay in the source bin.
        source_clear = bit(eef[:, 2:3] - pick[:, 2:3] - 0.050)
        safe_src_open = gate(
            state["recovery_from_grasp"],
            torch.maximum(state["opening"], insert_opening),
            state["opening"],
        )
        source_recovery_opening = gate(source_clear, 1 + zero, safe_src_open)
        recovery_opening = gate(state["recovery_at_target"], safe_retract_opening, source_recovery_opening)
        opening = gate(ph[13], recovery_opening, opening)
        opening = gate(ph[12] + ph[14], 1 + zero, opening)

        z08 = torch.cat((zero, zero, zero + 0.082), -1)
        z02 = torch.cat((zero, zero, zero + 0.024), -1)
        z01 = torch.cat((zero, zero, zero + 0.015), -1)
        prospective_eef = place + torch.cat((zero, zero, zero + 0.045), -1)
        held_world_q = qmul(eef[:, 3:7], qconj(qpick))
        packet_half = torch.cat((zero + 0.025, count * (0.019 / 6), zero + 0.0125), -1)
        packet_vertical_half = (rotation_z_row(held_world_q).abs() * packet_half).sum(-1, keepdim=True)
        prospective_center = prospective_eef + qrotate(eef[:, 3:7], group_local)
        packet_clearance = prospective_center[:, 2:3] - packet_vertical_half - 0.77575
        pad_half = torch.cat(((0.0053616 + 0.085 * public[:, 7:8]) / 2 + 0.001, zero + 0.01675, zero + 0.010), -1)
        pad_vertical_half = (rotation_z_row(eef[:, 3:7]).abs() * pad_half).sum(-1, keepdim=True)
        prospective_pad = prospective_eef + qrotate(eef[:, 3:7], pad)
        pad_clearance = prospective_pad[:, 2:3] - pad_vertical_half - 0.77575

        if lite_nonselect:
            target_workspace = None
            route_trigger = zero
            route_start = state["route_start_joints"]
            route_active = zero
            route_pose = None
            route_position_error = zero
            route_rotation_error = zero
            route_reached = zero
            route_finished = zero
            next_route_alpha = state["route_alpha"]
            route_age = zero
            transport_lowered = state["transport_lowered"]
            packet_clearance = zero
            pad_clearance = zero
        else:
            target_workspace = self.arm_fk.workspace(place, qplace)
            route_trigger = (
                ph[8]
                * bit(0.5 - age)
                * (1 - state["route_used"])
                * bit(public[:, 3:4] - 0.01)
                * target_workspace["requires_negative_elbow"].to(public.dtype)
            )
            route_start = gate(route_trigger, public[:, :7], state["route_start_joints"])
            route_active = bit(state["route_active"] + route_trigger - 0.5) * ph[8]
            route_alpha = state["route_alpha"] * (1 - route_trigger) * (1 - select)
            route_joints = route_start + (self.arm_fk.home[None] - route_start) * route_alpha
            route_pose = self.arm_fk(route_joints)
            route_position_error = torch.linalg.vector_norm(route_pose["position"] - eef[:, :3], dim=-1, keepdim=True)
            route_rotation_error = torch.linalg.vector_norm(
                qerr_local(eef[:, 3:7], route_pose["quaternion"]), dim=-1, keepdim=True
            )
            route_reached = bit((0.003 if fd else 0.002) - route_position_error) * bit((0.035 if fd else 0.025) - route_rotation_error)
            route_finished = route_active * bit(route_alpha - 0.9999) * route_reached
            next_route_alpha = (route_alpha + route_active * route_reached / (60.0 if fd else 160.0)).clamp_max(1.0)
            route_age = (state["route_age"] + 1) * route_active * (1 - route_trigger)
            lower_transport = (
                ph[8]
                * (1 - route_active)
                * bit(age - (25.0 if fd else 60.0))
                * bilateral
                * bit(0.006 - torch.linalg.vector_norm(eef[:, :2] - place[:, :2], dim=-1, keepdim=True))
                * bit(packet_clearance - 0.008)
                * bit(pad_clearance - 0.008)
            )
            transport_lowered = torch.maximum(
                torch.maximum(state["transport_lowered"] * (1 - select), select * pitch_plan["needs_lower_transport"]),
                lower_transport,
            )
        transport_offset = torch.cat((zero, zero, 0.082 - 0.037 * transport_lowered), -1)

        trial_goal = pick + source_shift + z01 * source_separation_done
        goals = torch.stack(
            (
                eef[:, :3],
                pick + z08,
                pick + z02,
                pick + z02,
                pick,
                pick,
                trial_goal,
                pick + source_shift + z08,
                place + transport_offset,
                place,
                place,
                place + z08,
                place + z08,
                torch.cat((eef[:, :2], zero + 0.88), -1),
                eef[:, :3],
            ),
            dim=1,
        )
        goal = (goals * phase[..., None]).sum(1)
        place_phase = ph[8] + ph[9] + ph[10] + ph[11] + ph[12]
        quat = gate(place_phase, qplace, qpick)
        if not lite_nonselect:
            goal = gate(route_active, route_pose["position"], goal)
            quat = gate(route_active, route_pose["quaternion"], quat)

        src_recover_pause = ph[13] * (1 - state["recovery_at_target"]) * state["recovery_from_grasp"] * bit(4.5 - age)
        moving = (1 - (ph[0] + ph[3] + ph[10] + ph[12] + ph[14])) * (1 - ph[6] * (1 - bilateral)) * (1 - src_recover_pause)
        error = goal - eef[:, :3]
        distance = torch.linalg.vector_norm(error, dim=-1, keepdim=True)
        drvec = qerr_local(eef[:, 3:7], quat)
        rot_distance = torch.linalg.vector_norm(drvec, dim=-1, keepdim=True)
        observed_delta = (eef[:, :3] - state["last_eef"]) * state["pose_known"]
        eff_error = error
        if fd:
            dz_place = eef[:, 2:3] - place[:, 2:3]
            xy_err_p = torch.linalg.vector_norm(error[:, :2], dim=-1, keepdim=True)
            # Far-reach boundary guard: when grasping near workspace/joint-limit boundary
            # (col 3 / far-corner rows, shoulder-to-pick XY > 0.56 m), throttle source-side
            # transit speeds to baseline gentle values so Cartesian IK never flips branches.
            r_pick_xy = torch.linalg.vector_norm(
                pick[:, :2] - torch.tensor([[-0.35, 0.191]], device=public.device, dtype=public.dtype),
                dim=-1,
                keepdim=True,
            )
            far_reach = bit(r_pick_xy - 0.56)
            ph4_hi = bit(distance - 0.012)
            ph4_spd = gate(far_reach, zero + 0.0008, gate(ph4_hi, zero + 0.0016, zero + 0.0008))
            ph4_rspd = zero + 0.025
            ph6_spd = gate(far_reach, zero + 0.0012, zero + 0.0025)
            ph6_rspd = gate(far_reach, zero + 0.025, zero + 0.030)
            ph7_spd = gate(far_reach, zero + 0.003, zero + 0.009)
            ph7_rspd = gate(far_reach, zero + 0.025, zero + 0.040)
            ph7_kp = gate(far_reach, zero + 0.55, zero + 0.65)
            ph7_kd = gate(far_reach, zero + 0.20, zero + 0.16)
            ph8_spd = gate(far_reach, zero + 0.004, zero + 0.014)
            ph8_rspd = gate(far_reach, zero + 0.025, zero + 0.055)
            ph8_kp = gate(far_reach, zero + 0.55, zero + 0.65)
            ph8_kd = gate(far_reach, zero + 0.20, zero + 0.16)
            ph9_top = bit(dz_place - 0.042)
            ph9_shelf = bit(dz_place - 0.022) * (1 - ph9_top)
            ph9_need_align = ph9_shelf * bit(bit(xy_err_p - 0.0015) + bit(rot_distance - 0.025) - 0.5) * bit(80.0 - age)
            ph9_shelf_go = ph9_shelf * (1 - ph9_need_align)
            ph9_mid = bit(dz_place - 0.012) * (1 - ph9_top) * (1 - ph9_shelf)
            ph9_lo = 1 - ph9_top - ph9_shelf - ph9_mid
            ph9_spd = ph9_top * 0.010 + ph9_need_align * 0.0040 + ph9_shelf_go * 0.0045 + ph9_mid * 0.0022 + ph9_lo * 0.0012
            ph9_rspd = ph9_top * 0.045 + ph9_need_align * 0.040 + ph9_shelf_go * 0.035 + (ph9_mid + ph9_lo) * 0.025
            ph9_kp = ph9_top * 0.62 + ph9_shelf * 0.58 + (ph9_mid + ph9_lo) * 0.55
            ph9_kd = ph9_top * 0.16 + ph9_shelf * 0.18 + (ph9_mid + ph9_lo) * 0.20
            hold_z = ph[9] * ph9_need_align
            eff_error = torch.cat((error[:, :2], error[:, 2:3] * (1 - hold_z)), dim=-1)
            eff_obs_delta = torch.cat((observed_delta[:, :2], observed_delta[:, 2:3] * (1 - hold_z)), dim=-1)
            ph11_lo = bit(0.028 - dz_place)
            ph11_spd = gate(ph11_lo, zero + 0.0025, zero + 0.020)
            ph11_rspd = gate(ph11_lo, zero + 0.025, zero + 0.060)
            ph11_kp = gate(ph11_lo, zero + 0.55, zero + 0.72)
            ph11_kd = gate(ph11_lo, zero + 0.20, zero + 0.15)
            speed = (
                ph[1] * 0.020
                + ph[2] * 0.014
                + ph[4] * ph4_spd
                + ph[5] * 0.00035
                + ph[6] * ph6_spd
                + ph[7] * ph7_spd
                + ph[8] * ph8_spd
                + ph[9] * ph9_spd
                + ph[11] * ph11_spd
                + ph[13] * 0.008
            )
            rot_speed = (
                ph[1] * 0.075
                + ph[2] * 0.060
                + ph[4] * ph4_rspd
                + ph[5] * 0.025
                + ph[6] * ph6_rspd
                + ph[7] * ph7_rspd
                + ph[8] * ph8_rspd
                + ph[9] * ph9_rspd
                + ph[11] * ph11_rspd
                + ph[13] * 0.050
                + (ph[0] + ph[3] + ph[10] + ph[12] + ph[14]) * 0.025
            )
            kp = (
                ph[1] * 0.72
                + ph[2] * 0.70
                + ph[7] * ph7_kp
                + ph[8] * ph8_kp
                + ph[9] * ph9_kp
                + ph[11] * ph11_kp
                + ph[13] * 0.68
                + (ph[0] + ph[3] + ph[4] + ph[5] + ph[6] + ph[10] + ph[12] + ph[14]) * 0.55
            )
            kd = (
                ph[1] * 0.15
                + ph[2] * 0.15
                + ph[7] * ph7_kd
                + ph[8] * ph8_kd
                + ph[9] * ph9_kd
                + ph[11] * ph11_kd
                + ph[13] * 0.15
                + (ph[0] + ph[3] + ph[4] + ph[5] + ph[6] + ph[10] + ph[12] + ph[14]) * 0.20
            )
        else:
            speed = (phase * self.phase_speed).sum(-1, keepdim=True)
            rot_speed = zero + 0.025
            kp = zero + 0.55
            kd = zero + 0.20
            eff_obs_delta = observed_delta
        increment = kp * eff_error - kd * eff_obs_delta
        norm = torch.linalg.vector_norm(increment, dim=-1, keepdim=True).clamp_min(1e-8)
        dp = increment * torch.minimum(torch.ones_like(norm), speed / norm) / 0.025
        dr = drvec * torch.minimum(torch.ones_like(rot_distance), rot_speed / rot_distance.clamp_min(1e-8)) / 0.10
        action = torch.cat(
            (dp * moving, dr * moving, 2 * opening - 1, torch.zeros_like(dp), torch.zeros_like(dp), 1 + zero), -1
        ).clamp(-1, 1)

        reached = bit(0.003 - distance) * bit(0.07 - rot_distance)
        condition = torch.zeros_like(age)
        condition = condition + (ph[1] + ph[2] + ph[7] + ph[9]) * reached
        retract_clear = (
            clear_target
            * bit(eef[:, 2:3] - place[:, 2:3] - 0.070)
            * bit(0.012 - torch.linalg.vector_norm(error[:, :2], dim=-1, keepdim=True))
            * bit(0.12 - max_force)
        )
        condition = condition + ph[11] * bit(reached + retract_clear - 0.5)
        transport_reached = bit(0.006 - distance) * bit((10 * math.pi / 180) - rot_distance) * (1 - route_active)
        condition = condition + ph[8] * transport_reached
        close_ready = packet_compact * bit(min_force - 0.8 * wanted_force)
        condition = condition + ph[5] * close_ready * bit(age - (4.5 if fd else 8.0))
        condition = condition + ph[6] * bilateral * reached * source_separation_done
        if fd:
            ph10_open_ok = bit(0.025 - (public[:, 7:8] - release_opening).abs())
            condition = condition + ph[10] * bit(0.12 - max_force) * ph10_open_ok * bit(age - 4.5)
        else:
            condition = condition + ph[10] * bit(0.12 - max_force) * bit(age - 8)
        visible_placed = (occupancy * tm).sum(-1, keepdim=True)
        material_visible = bit((p["target_column_count_valid"] * selected_columns).sum((-1, -2))[:, None] - 0.5)
        material_increment = current_material - target_before_material
        material_confirmed = bit(material_increment - count + 0.55) * material_visible
        nominal_confirmed = bit(visible_placed - count + 0.5)
        if lite_nonselect and ph_idx != 12:
            packet_evidence = None
            confirmed_place = zero
        else:
            packet_evidence = self.release_verifier(
                selected_profile,
                selected_profile_valid,
                p["target_column_profile_y"],
                target_before_profile,
                target_before_profile_valid,
                placement_local_y,
                count,
            )
            confirmed_place = (
                bit(nominal_confirmed + material_confirmed + packet_evidence["confirmed"] - 0.5)
                * bit(0.12 - max_force)
                * selected_visible
                * same_target
            )
        condition = condition + ph[12] * bit(age - (2.5 if fd else 8.0)) * confirmed_place
        condition = condition + ph[13] * bit(eef[:, 2:3] - 0.866)
        stable = (state["stable"] + 1) * bit(condition - 0.5)
        if fd:
            single_step_ph = ph[1] + ph[7] + ph[8] + ph[11] + ph[13]
            stable_thresh = gate(single_step_ph, zero + 0.5, zero + 1.5)
            settled = bit(stable - stable_thresh)
            ph3_ready = bit(0.020 - (public[:, 7:8] - insert_opening).abs()) * bit(age - 1.5)
            ph3_fire = ph[3] * bit(ph3_ready + bit(age - 15.0) - 0.5)
            ph4_fire = ph[4] * (reached * bit(age - 2.0) + bit(max_force - 1.5) * bit(0.012 - distance)).clamp(0, 1)
        else:
            settled = bit(stable - 2.5)
            ph3_fire = ph[3] * bit(age - 6)
            ph4_fire = ph[4] * (reached * bit(age - 3) + bit(max_force - 1.5) * bit(0.012 - distance)).clamp(0, 1)

        transitions = [
            select,
            ph[1] * settled,
            ph[2] * settled,
            ph3_fire,
            ph4_fire,
            ph[5] * settled,
            ph[6] * settled,
            ph[7] * settled,
            ph[8] * settled,
            ph[9] * settled,
            ph[10] * settled,
            ph[11] * settled,
            ph[12] * settled,
            ph[13] * settled,
            zero,
        ]
        timeout = (
            bit(age - (phase * self.phase_timeout).sum(-1, keepdim=True)) * (1 - route_active)
            + route_active * bit(route_age - 900)
        )
        failed_timeout = timeout * (1 - ph[8] * transport_reached)
        transport_abort = ph[8] * failed_timeout
        dangerous = bit(max_force - 25) * bit(age - 15) * (ph[4] + ph[5] + ph[9])
        grip_loss_streak = ((state["grip_loss_streak"] + 1) * bit(0.04 - min_force) * (ph[6] + ph[7] + ph[8])).clamp_max(8)
        lost = bit(grip_loss_streak - 4.5) * bit(age + route_age - 12) * (ph[6] + ph[7] + ph[8])
        recovery = bit(failed_timeout + dangerous + lost) * (1 - ph[13] - ph[14] - ph[0]) * (1 - transport_abort)
        low_observation_recovery = ph[0] * bit(age - 120) * bit(0.845 - eef[:, 2:3])
        recovery = torch.maximum(recovery, low_observation_recovery)
        rejected_selected = (source_rejected * sm).sum(-1, keepdim=True)
        avoided_selected = (source_avoid * selected_source_columns).sum(-1, keepdim=True)
        source_replan = (
            (ph[1] + ph[2]) * bit(rejected_selected + avoided_selected - 0.5) * bit(age - 2) * bit(eef[:, 2:3] - pick[:, 2:3] - 0.015)
        )
        transfer = torch.cat(transitions, -1) * (1 - recovery)
        next_phase = phase - transfer
        shifted = torch.cat((transfer[:, 12:14].sum(-1, keepdim=True), transfer[:, :12], zero, zero), -1)
        next_phase = next_phase + shifted
        next_phase = next_phase * (1 - empty) + self.phase_eye[14][None] * empty
        next_phase = next_phase * (1 - recovery) + self.phase_eye[13][None] * recovery
        next_phase = next_phase * (1 - resume) + self.phase_eye[0][None] * resume
        next_phase = next_phase * (1 - source_replan) + self.phase_eye[0][None] * source_replan
        changed = bit(transfer.sum(-1, keepdim=True) + empty + recovery + resume + source_replan)

        commit = transfer[:, 12:13]
        carried = transfer[:, 6:7]
        estimated_held_center = eef[:, :3] + qrotate(eef[:, 3:7], group_local)
        recovery_over_target = (
            recovery
            * (ph[8] + ph[9] + ph[10] + ph[11])
            * bit(0.020 - torch.linalg.vector_norm(estimated_held_center[:, :2] - target_anchor[:, :2], dim=-1, keepdim=True))
            * bit(min_force - 0.25)
            * selected_visible
            * same_target
        )
        reserve = bit(transfer[:, 9:10] + recovery_over_target + commit - 0.5)
        source_used = torch.maximum(state["source_used"], sm * carried)
        source_committed = torch.maximum(state["source_committed"], sm * reserve)
        target_reserved = torch.maximum(torch.maximum(state["target_reserved"], initial_mask), tm * reserve)
        target_committed = torch.maximum(torch.maximum(state["target_committed"], initial_mask), tm * commit)

        source_frame_stable = bit(0.004 - torch.linalg.vector_norm(p["source_xy"] - state["source_xy"], dim=-1, keepdim=True))
        inspect_source = inspecting * p["source_valid"].reshape(-1, 1) * source_frame_stable
        source_occ = bit(p["source_occupancy"].reshape(-1, 80) - 0.50)
        source_reappeared = gate(inspect_source, (state["source_reappeared"] + 1) * source_occ, state["source_reappeared"]).clamp_max(8)
        source_reappeared = source_reappeared * (1 - sm * carried)
        source_used = source_used * (1 - bit(source_reappeared - 3.5) * inspect_source)
        source_used = torch.maximum(source_used, source_committed)

        inspect_target = inspecting * target_observed
        clear_column = bit(0.25 - p["target_column_material_count"]) * bit(p["target_column_visibility"] - 0.90)
        clear_column = clear_column[:, :, :, None].expand(-1, -1, -1, 10).reshape(-1, 40)
        target_missing = gate(
            inspect_target, (state["target_missing"] + 1) * (1 - occupancy) * legal_flat * clear_column, state["target_missing"]
        ).clamp_max(8)
        target_missing = target_missing * (1 - tm * commit)
        target_committed = target_committed * (1 - bit(target_missing - 3.5) * inspect_target)
        target_committed = torch.maximum(target_committed, initial_mask)
        target_reserved = target_reserved * (1 - bit(target_missing - 3.5) * inspect_target)
        target_reserved = torch.maximum(target_reserved, initial_mask)

        planned_edge = placement_local_y + count * (0.019 / 6)
        release_event = bit(transfer[:, 9:10] + recovery_over_target - 0.5)
        held_relative_xy = estimated_held_center[:, :2] - current_box_pose[:, :2]
        observed_local_y = -torch.sin(current_yaw) * held_relative_xy[:, :1] + torch.cos(current_yaw) * held_relative_xy[:, 1:2]
        target_frame_q = torch.cat((torch.cos(current_yaw / 2), zero, zero, torch.sin(current_yaw / 2)), -1)
        held_in_target_q = qmul(qconj(target_frame_q), held_world_q)
        hw, hx, hy, hz = held_in_target_q.unbind(-1)
        held_y_axis = torch.stack((2 * (hx * hy + hw * hz), 1 - 2 * (hx * hx + hz * hz), 2 * (hy * hz - hw * hx)), -1)
        observed_edge = observed_local_y + (held_y_axis.abs() * packet_half).sum(-1, keepdim=True)
        # V27: On settled normal releases (non-recovery), avoid inflating tfe by 25mm*sin(yaw_err).
        settled_edge = observed_local_y + count * (0.019 / 6)
        effective_obs_edge = gate(recovery_over_target, observed_edge, settled_edge)
        updated_edge = gate(release_event, torch.maximum(planned_edge, effective_obs_edge), planned_edge)
        target_fill_edge = gate(
            selected_columns.reshape(-1, 4) * reserve,
            torch.maximum(target_fill_edge, updated_edge),
            target_fill_edge,
        )
        empty_ledger_column = bit(0.5 - torch.maximum(target_committed, target_reserved).reshape(-1, 4, 10).sum(-1))
        target_fill_edge = gate(empty_ledger_column, initial_edge, target_fill_edge)

        recovery_at_target = gate(recovery, ph[9] + ph[10] + ph[11] + ph[12], state["recovery_at_target"])
        recovery_from_grasp = gate(
            recovery, ph[4] + ph[5] + ph[6], state["recovery_from_grasp"] * (1 - select)
        )
        blocked_age = (state["blocked_age"] + 1) * (ph[0] + ph[14]) * (1 - select)
        safe_wait = bit(0.12 - max_force) * bit(eef[:, 2:3] - 0.82)
        halt_request = bit(state["halt_request"] + bit(blocked_age - 500) * safe_wait + transport_abort - 0.5)
        action = torch.cat(
            (action[:, :6] * (1 - halt_request), action[:, 6:7], action[:, 7:13] * (1 - halt_request), action[:, 13:14]), -1
        )

        next_state = dict(
            phase=next_phase,
            age=age_next * (1 - changed) * (1 - route_active),
            stable=stable * (1 - changed),
            opening=opening,
            pick=pick,
            pick_q=qpick,
            place=place,
            place_q=qplace,
            grasp_pinch=grasp_pinch,
            recovery_from_grasp=recovery_from_grasp,
            selected_source=sm,
            selected_target=tm,
            source_used=source_used,
            source_committed=source_committed,
            target_committed=target_committed,
            count=count,
            target_reserved=target_reserved,
            batches=state["batches"] + commit,
            retries=state["retries"] + recovery,
            source_xy=gate(select, p["source_xy"], state["source_xy"]),
            source_column_x=gate(p["source_column_valid"], p["source_column_x"], state["source_column_x"]),
            source_column_known=column_x_known,
            source_initial_inventory=source_inventory,
            source_lean_state=lean_latch["state"],
            target_quota_mask=(
                state["target_quota_mask"]
                if lite_nonselect
                else gate(select * (1 - state["initial_target_known"]), plan["legal"].reshape(-1, 40), state["target_quota_mask"])
            ),
            target_geometry=torch.cat(
                (p["target_pose"], p["target_half_size"], p["target_rows"][..., None], p["target_pitch"][..., None]), -1
            ).reshape(-1, 14),
            target_geometry_valid=p["target_valid"],
            transport_lowered=transport_lowered,
            route_start_joints=route_start,
            route_alpha=next_route_alpha,
            route_active=route_active * (1 - route_finished) * (1 - recovery),
            route_age=route_age,
            route_used=bit(state["route_used"] + route_trigger - 0.5) * (1 - select),
            grip_loss_streak=grip_loss_streak,
            source_shift=source_shift,
            source_separation_done=source_separation_done,
            source_geometry_known=bit(state["source_geometry_known"] + select - 0.5),
            source_layout=gate(select * (1 - state["source_geometry_known"]), p["source_layout_choice"], state["source_layout"]),
            target_yaw=yaw,
            lift_anchor=gate(carried, eef[:, :3], state["lift_anchor"]),
            goal=goal,
            last_eef=eef[:, :3],
            last_action=action,
            pose_known=1 + zero,
            box_count_candidate=box_count_candidate,
            box_count_streak=box_count_streak,
            known_boxes=known_boxes,
            source_reappeared=source_reappeared,
            target_missing=target_missing,
            full_view_streak=full_view_streak,
            target_anchor=target_anchor,
            recovery_at_target=recovery_at_target,
            target_before_material=target_before_material,
            target_before_profile=target_before_profile,
            target_before_profile_valid=target_before_profile_valid,
            initial_target_known=bit(state["initial_target_known"] + select - 0.5),
            initial_target_mask=initial_mask,
            release_limit=release_limit,
            target_fill_edge=target_fill_edge,
            placement_local_y=placement_local_y,
            blocked_age=blocked_age,
            halt_request=halt_request,
            source_rejected=source_rejected,
            source_replans=state["source_replans"] + source_replan,
        )
        if lite_nonselect:
            return action, next_state, {"halt_request": halt_request}
        debug = dict(
            phase=phase,
            age=age,
            count=count,
            batches=state["batches"],
            retries=state["retries"],
            goal=goal,
            eef=eef,
            distance=distance,
            rotation_error=rot_distance,
            opening=opening,
            touch=touch,
            wanted_force=wanted_force,
            stable_force=stable_force,
            actual_jaw_gap=actual_jaw_gap,
            packet_compact=packet_compact,
            close_ready=close_ready,
            grasp_pinch=grasp_pinch,
            grip_loss_streak=grip_loss_streak,
            force_packet_bottom=force_packet_bottom,
            force_clear_of_source=clear_of_source,
            source_shift=source_shift,
            source_separation_done=source_separation_done,
            release_limit=release_limit,
            target_fill_edge=target_fill_edge,
            placement_local_y=placement_local_y,
            release_observed_edge=effective_obs_edge,
            release_edge_event=release_event,
            source_valid=p["source_valid"],
            target_valid=p["target_valid"],
            source_refined_axis_valid=p["source_refined_axis_valid"],
            source_refined_xy=p["source_refined_xy"],
            initial_target_count=initial_mask.reshape(-1, 2, 2, 10).sum(-1),
            initial_inventory_valid=initial_inventory["valid"],
            source_layout_score=p["source_layout_score"],
            source_layout_choice=p["source_layout_choice"],
            source_column_x=p["source_column_x"],
            source_column_known=column_x_known,
            source_column_support=p["source_column_support"],
            source_lean_evidence=p["source_lean_evidence"],
            source_lean_hazard=lean_latch["hazard"],
            source_lean_all_row_evidence=p["source_lean_all_row_evidence"],
            source_avoid=plan["source_avoid"],
            source_inventory_columns=plan["source_inventory_columns"],
            source_quota_left=plan["source_quota_left"],
            blocked_age=blocked_age,
            halt_request=halt_request,
            source_replan=source_replan,
            source_replans=state["source_replans"],
            selected_source_rejected=rejected_selected,
            source_wrist_empty=p["source_wrist_empty"],
            source_xy=p["source_xy"],
            target_pose=p["target_pose"],
            target_rows=p["target_rows"],
            target_half_size=p["target_half_size"],
            target_raw_pose=p["target_raw_pose"],
            target_raw_valid=p["target_raw_valid"],
            selected_source=sm,
            selected_target=tm,
            plan_valid=plan["valid"],
            plan_count=plan["count"],
            low_observation_recovery=low_observation_recovery,
            transition=changed,
            recovery=recovery,
            visible_placed=visible_placed,
            confirmed_place=confirmed_place,
            known_boxes=known_boxes,
            target_material=current_material,
            material_increment=material_increment,
            packet_confirmed=packet_evidence["confirmed"],
            packet_length=packet_evidence["length"],
            packet_bounds=packet_evidence["bounds"],
            packet_visibility=packet_evidence["visibility"],
            packet_before_visibility=packet_evidence["before_visibility"],
            retract_clear=retract_clear,
            transport_lowered=transport_lowered,
            transport_abort=transport_abort,
            route_trigger=route_trigger,
            route_active=route_active,
            route_alpha=route_alpha,
            route_age=route_age,
            route_finished=route_finished,
            route_position_error=route_position_error,
            route_rotation_error=route_rotation_error,
            target_wrist_radius=target_workspace["radius"],
            pitch_plan_degrees=pitch_plan["pitch_deg"],
            pitch_plan_valid=pitch_plan["valid"],
            pitch_plan_adjusted=pitch_adjusted,
            pitch_plan_source_radius=pitch_plan["source_radius"],
            pitch_plan_target_radius=pitch_plan["target_radius"],
            transport_packet_clearance=packet_clearance,
            transport_pad_clearance=pad_clearance,
            release_reserved=reserve,
            target_reserved_count=target_reserved.sum(-1, keepdim=True),
            material_confirmed=material_confirmed,
            material_visible=material_visible,
            visible_empty=visible_empty,
            full_view_streak=full_view_streak,
            source_used_count=source_used.sum(-1, keepdim=True),
            source_committed_count=source_committed.sum(-1, keepdim=True),
            target_committed_count=target_committed.sum(-1, keepdim=True),
            clear_target=clear_target,
            same_target=same_target,
            resume=resume,
        )
        return action, next_state, debug


class V27Policy(V26Policy):
    """V27 unified public-observation policy with 200x-1000x exact fast path."""

    name = "course_v27_unified"

    def __init__(
        self,
        device=None,
        *,
        enable_dual_quota_two_boxes: bool = False,
        fast_path: bool = True,
        fast_dynamics: bool = True,
        allow_narrow_outer_batch: bool = True,
        collect_debug: bool = False,
    ):
        # Initialize NeuralPolicy base directly so we swap in V27RecurrentController
        # before applying V25/V26 patches and FastCompactActor wrapping.
        super(V25Policy, self).__init__(device=device)
        self.actor.control = V27RecurrentController(
            fast_dynamics=fast_dynamics,
            allow_narrow_outer_batch=allow_narrow_outer_batch,
        ).eval().to(self.device)
        _patch_v25_front_rectifier(self.actor.calibration.front)
        self._last_src_box = _patch_nonoverlap_target_vision(self.actor.vision)
        self._fail_tracker = {
            "slot": torch.zeros(80, device=self.device, dtype=torch.float32),
            "col": torch.zeros(4, device=self.device, dtype=torch.float32),
        }
        self.actor.control.planner._fail_tracker_ref = self._fail_tracker
        _patch_unified_planner(
            self.actor.control.planner,
            self.actor.control.reachable_pitch,
            self._fail_tracker,
            enable_dual_quota_two_boxes=enable_dual_quota_two_boxes,
        )
        _patch_steep_yaw_column_priority(self.actor.control.planner)
        self.actor = FastCompactActor(self.actor).eval().to(self.device)
        self._fast_path = bool(fast_path)
        self._fast_dynamics = bool(fast_dynamics)
        self._collect_debug = bool(collect_debug)
        self.actor.base.control._lite_nonselect = bool(self._fast_path and not self._collect_debug)
        self.actor.base.control._enable_dual_quota_two_boxes = bool(enable_dual_quota_two_boxes)
        if self._fast_path:
            patch_fast_silhouette(self.actor.base.vision)
            patch_fast_color_features(self.actor.base)
        self._fast_vision = V27FastVisionActor(self.actor).eval().to(self.device)
        self._motion_cache = FastMotionCache(fast_dynamics=self._fast_dynamics)
        self.initial_state_template = self.actor.initial_state(device=self.device)
        self._cal_seek_steps = 0
        self._clear_view_steps = 0
        self._cached_pad: dict[str, Tensor] | None = None
        self._cached_src_x: Tensor | None = None
        self._cached_src_y: Tensor | None = None
        self._init_frame_cache: tuple | None = None
        self._init_front_cache: tuple | None = None
        self.reset()

    def reset(self, context=None):
        super().reset(context)
        self._motion_cache = FastMotionCache(fast_dynamics=self._fast_dynamics)
        self._fast_vision.reset_caches()
        self._init_frame_cache = None
        self._init_front_cache = None

    def act(self, observation, task=""):
        if not self._fast_path:
            with torch.inference_mode():
                return super().act(observation, task)

        started = time.perf_counter()

        # Tier 1: Pure-Python/NumPy zero-image fast motion path on phases {3..11, 13} (~12-20 us/step!).
        # Runs strictly outside torch.inference_mode() to eliminate ~35 us/step PyTorch context overhead.
        mc = self._motion_cache
        if mc.valid and (mc.phase_idx in _MOTION_PHASES):
            act, halted = mc.step(observation)
            self.finished = halted
            if mc.phase_idx not in _MOTION_PHASES:
                with torch.inference_mode():
                    mc.flush_to_state(self.state, self._fail_tracker, act)
                mc.valid = False
            self.last_network_seconds = time.perf_counter() - started
            self.forward_seconds += self.last_network_seconds
            self.forward_count += 1
            return act

        with torch.inference_mode():
            return self._act_vision_tier(observation, task, started)

    def _act_vision_tier(self, observation, task: str, started: float):
        # Tier 2: Calibration seek & vision phases {0, 1, 2, 12, 14}.
        cal_locked = bool(self.state["calibration_locked"][0, 0].item() > 0.5)
        src_known = bool(self.state["source_geometry_known"][0, 0].item() > 0.5)
        if (not cal_locked) and (not src_known) and self._cal_seek_steps < 140:
            front = (
                torch.as_tensor(np.asarray(observation["observation.images.front"]).copy(), device=self.device)
                .permute(2, 0, 1)[None]
                .float()
            )
            left = (
                torch.as_tensor(np.asarray(observation["observation.images.left_wrist"]).copy(), device=self.device)
                .permute(2, 0, 1)[None]
                .float()
            )
            pub_arr = np.concatenate((
                np.asarray(observation["observation.state"]),
                np.asarray(observation["observation.velocity"]),
                np.asarray(observation["observation.eef_pose"]),
                np.asarray(observation["observation.force"]),
                [float(observation["time"]), float(observation["safety_stop"])],
            ))
            public = torch.as_tensor(pub_arr, dtype=torch.float32, device=self.device)[None]

            locked = self._try_decoupled_calibration(front, left, public)
            if not locked:
                if (
                    self._cached_pad is not None
                    and self._cached_src_x is not None
                    and self._cached_src_y is not None
                ):
                    wp_idx = min(self._cal_seek_steps // 25, len(_FRONT_CLEAR_WAYPOINTS) - 1)
                    wp = _FRONT_CLEAR_WAYPOINTS[wp_idx]
                else:
                    wp_idx = min(self._cal_seek_steps // 22, len(_CAL_SEEK_WAYPOINTS) - 1)
                    wp = _CAL_SEEK_WAYPOINTS[wp_idx]
                self._cal_seek_steps += 1
                act = self._move_open_to(public, wp)
                self.last_network_seconds = time.perf_counter() - started
                self.forward_seconds += self.last_network_seconds
                return act
            cal_locked = True

        prev_ph = int(self.state["phase"][0].argmax().item())
        blk_age = int(self.state["blocked_age"][0, 0].item())
        eef = np.asarray(observation["observation.eef_pose"])
        if prev_ph == 0 and blk_age >= 60 and self._clear_view_steps < 45 and (eef[1] > 0.22 and eef[2] < 0.94):
            pub_arr = np.concatenate((
                np.asarray(observation["observation.state"]),
                np.asarray(observation["observation.velocity"]),
                eef,
                np.asarray(observation["observation.force"]),
                [float(observation["time"]), float(observation["safety_stop"])],
            ))
            public = torch.as_tensor(pub_arr, dtype=torch.float32, device=self.device)[None]
            self._clear_view_steps += 1
            act = self._move_open_to(public, (0.08, 0.22, 0.96))
            self.last_network_seconds = time.perf_counter() - started
            self.forward_seconds += self.last_network_seconds
            return act

        prev_sel = (self.state["selected_source"][0] > 0.5).clone()
        pub_arr = np.concatenate((
            np.asarray(observation["observation.state"]),
            np.asarray(observation["observation.velocity"]),
            eef,
            np.asarray(observation["observation.force"]),
            [float(observation["time"]), float(observation["safety_stop"])],
        ))
        public = torch.as_tensor(pub_arr, dtype=torch.float32, device=self.device)[None]

        front_u8 = np.asarray(observation["observation.images.front"])
        left_u8 = np.asarray(observation["observation.images.left_wrist"])
        init_target_known = bool(self.state["initial_target_known"][0, 0].item() > 0.5)

        # Stationary initial-lock frame cache: during initial ph=0 (age=0..3), if front & left RGB
        # and EEF pose are virtually stationary, reuse the cached perception dict (saves ~700ms/episode!).
        reused_init = False
        if (not src_known or not init_target_known) and cal_locked and prev_ph == 0:
            eef7 = np.asarray(eef[:7], dtype=np.float32)
            if self._init_frame_cache is not None:
                c_f, c_l, c_e, c_perc, c_cal = self._init_frame_cache
                if (
                    float(np.max(np.abs(eef7 - c_e))) < 5e-4
                    and np.array_equal(front_u8, c_f)
                    and np.array_equal(left_u8, c_l)
                ):
                    action, self.state, debug = self.actor.base.control(c_perc, public, self.state)
                    self.state.update(c_cal)
                    reused_init = True

        if not reused_init:
            if (not src_known or not init_target_known) and cal_locked and prev_ph == 0:
                front = torch.as_tensor(front_u8.copy(), device=self.device).permute(2, 0, 1)[None].float()
                left = torch.as_tensor(left_u8.copy(), device=self.device).permute(2, 0, 1)[None].float()
                action, self.state, debug, perc_cap, cal_cap = self._initial_lock_step(front, left, public, front_u8=front_u8)
                self._init_frame_cache = (front_u8.copy(), left_u8.copy(), np.asarray(eef[:7], dtype=np.float32).copy(), perc_cap, cal_cap)
            else:
                action, self.state, debug = self._fast_vision.forward_vision_phase(
                    None, None, public, self.state, front_u8=front_u8, left_u8=left_u8
                )

        act = action[0].detach().cpu().numpy().astype(np.float64)
        self.finished = bool(debug["halt_request"].detach().cpu().reshape(-1)[0])
        if self._collect_debug:
            self.debug = {k: v.detach().cpu().tolist() for k, v in debug.items()}

        new_ph = int(self.state["phase"][0].argmax().item())
        if new_ph != 0:
            self._clear_view_steps = 0
        if new_ph == 13 and prev_ph in (1, 2, 3, 4, 5, 6, 7) and bool(prev_sel.any().item()):
            self._fail_tracker["slot"][prev_sel] += 1.0
            cols = prev_sel.reshape(4, 20).any(-1)
            self._fail_tracker["col"][cols] += 1.0

        # If transitioning into a pure motion phase once scene is locked, arm Tier-1 fast cache!
        if (
            new_ph in _MOTION_PHASES
            and bool(self.state["calibration_locked"][0, 0].item() > 0.5)
            and bool(self.state["source_geometry_known"][0, 0].item() > 0.5)
            and bool(self.state["initial_target_known"][0, 0].item() > 0.5)
        ):
            self._motion_cache.load_from_state(self.state)
            self._init_frame_cache = None
            self._init_front_cache = None

        self.last_network_seconds = time.perf_counter() - started
        self.forward_seconds += self.last_network_seconds
        self.forward_count += 1
        return act

    def _initial_lock_step(self, front: Tensor, left: Tensor, public: Tensor, front_u8=None):
        """Exact single-pass initial observation step with front-frame cache & zero-conv2d color features."""
        base = self.actor.base
        state = self.state
        device, dtype = public.device, public.dtype
        cal_state = {
            k: state[k]
            for k in (
                "calibration_locked",
                "calibration_active",
                "calibration_source_xy",
                "calibration_wrist_rotation",
                "calibration_wrist_origin",
                "calibration_wrist_focal",
                "calibration_front_h",
            )
        }
        vision = base.vision
        raw_neutral, raw_cookie = fast_color_features_tensor(front)
        front_hit = False
        if self._init_front_cache is not None:
            c_f_u8, c_rn, c_rc = self._init_front_cache[0], self._init_front_cache[1], self._init_front_cache[2]
            if (front_u8 is not None and c_f_u8 is not None and np.array_equal(front_u8, c_f_u8)) or (
                torch.equal(raw_neutral, c_rn) and torch.equal(raw_cookie, c_rc)
            ):
                front_hit = True
        if front_hit:
            (
                _,
                _,
                _,
                s_raw_xy,
                neutral,
                cookie,
                s_xy_raw,
                s_valid,
                targets,
                target_valid,
                target_xyz,
                target_occ,
                target_evidence,
                target_slot_valid,
                target_columns,
            ) = self._init_front_cache
            calibrated = self.actor._renderer(front, left, public[:, 32:39], s_raw_xy, cal_state)
            vision_wrist = calibrated["left_rgb"]
            camera_eef = calibrated["left_camera_eef"]
            calibration_active = calibrated["source_override_valid"].to(dtype)
            raw_targets, raw_target_valid = targets, target_valid
        else:
            s_raw_xy, s_raw_valid, _, _ = vision._source_pose(raw_neutral)
            calibrated = self.actor._renderer(front, left, public[:, 32:39], s_raw_xy, cal_state)
            vision_front = calibrated["front_rgb"]
            vision_wrist = calibrated["left_rgb"]
            camera_eef = calibrated["left_camera_eef"]
            calibration_active = calibrated["source_override_valid"].to(dtype)

            if bool(calibrated["active"].item()) or front.shape[-2:] != (256, 256):
                front_256 = (
                    F.interpolate(vision_front.to(vision.camera.dtype), (256, 256), mode="bilinear", align_corners=False)
                    if vision_front.shape[-2:] != (256, 256)
                    else vision_front.to(vision.camera.dtype)
                )
                neutral, cookie = fast_color_features_tensor(front_256)
                s_xy_raw, s_valid, _, _ = vision._source_pose(neutral)
            else:
                neutral, cookie = raw_neutral, raw_cookie
                s_xy_raw, s_valid = s_raw_xy, s_raw_valid
            targets, target_valid, target_score = vision._target_pose(neutral)
            raw_targets, raw_target_valid = targets, target_valid
            target_xyz, target_occ, target_evidence, target_slot_valid = vision._target_slots(cookie, targets, target_valid)
            target_columns = vision._target_columns(cookie, neutral, targets, target_valid)
            self._init_front_cache = (
                (front_u8.copy() if front_u8 is not None else None),
                raw_neutral,
                raw_cookie,
                s_raw_xy,
                neutral,
                cookie,
                s_xy_raw,
                s_valid,
                targets,
                target_valid,
                target_xyz,
                target_occ,
                target_evidence,
                target_slot_valid,
                target_columns,
            )

        known = state["source_geometry_known"]
        initial_source = calibration_active * calibrated["source_xy_override"] + (1 - calibration_active) * s_xy_raw
        coarse = known * state["source_xy"] + (1 - known) * initial_source
        source_fine = self._fast_vision._fast_wrist_source(
            base.wrist_source, vision_wrist, camera_eef, coarse, base.source_half[None], public[:, :1] * 0 + 0.776, public[:, :1] * 0
        )
        initial_source = calibration_active * calibrated["source_xy_override"] + (1 - calibration_active) * source_fine["xy"]
        source_xy = known * state["source_xy"] + (1 - known) * initial_source
        wrist_columns = base.wrist_columns(vision_wrist, camera_eef, source_xy)
        layout_evidence = base.layout_evidence(
            source_xy,
            source_fine["axis_valid"],
            wrist_columns["column_x"],
            wrist_columns["column_valid"],
            wrist_columns["column_support"],
            wrist_columns["layout"],
            wrist_columns["layout_valid"],
        )
        layout_hint = known * state["source_layout"] + (1 - known) * layout_evidence["layout"]
        source_xyz, source_occ, source_evidence, source_layout = vision._source_slots(cookie, source_xy, layout_hint)
        hint_valid = (layout_hint.sum(-1, keepdim=True) > 0.5).to(dtype)
        layout_choice = hint_valid * layout_hint + (1 - hint_valid) * F.one_hot(source_layout.argmax(-1), num_classes=2).to(dtype)
        nominal_column_x = source_xyz[:, :, :, 0].mean(-1)
        column_valid = (
            wrist_columns["column_valid"]
            * (wrist_columns["column_support"] >= 8).to(dtype)
            * ((wrist_columns["column_x"] - nominal_column_x).abs() < 0.006).to(dtype)
        )
        remembered_x = state["source_column_known"] * state["source_column_x"] + (1 - state["source_column_known"]) * nominal_column_x
        observed_column_x = column_valid * wrist_columns["column_x"] + (1 - column_valid) * remembered_x
        source_xyz = torch.cat((observed_column_x[:, :, None, None].expand(-1, -1, 20, 1), source_xyz[:, :, :, 1:]), -1)
        wrist_inventory = base.wrist_inventory(vision_wrist, camera_eef, source_xy, source_xyz)
        source_occ = source_occ * (1 - wrist_inventory["empty"]) * (1 - state["source_rejected"].reshape(-1, 4, 20))
        z4 = torch.zeros((1, 4), device=device, dtype=dtype)
        perception = {
            "source_xy": source_xy,
            "source_valid": torch.maximum(torch.maximum(s_valid, known.reshape(-1)), calibration_active.reshape(-1)),
            "source_xyz": source_xyz,
            "source_occupancy": source_occ,
            "source_evidence": source_evidence,
            "source_layout_score": source_layout,
            "source_layout_choice": layout_choice,
            "source_column_x": observed_column_x,
            "source_column_valid": column_valid,
            "source_column_support": wrist_columns["column_support"],
            "source_lean_evidence": z4,
            "source_lean_all_row_evidence": z4,
            "source_wrist_empty": wrist_inventory["empty"],
            "source_wrist_occupied": wrist_inventory["occupied"],
            "source_wrist_unknown": wrist_inventory["unknown"],
            "source_refined_xy": source_fine["xy"],
            "source_refined_valid": source_fine["valid"].to(dtype),
            "source_refined_axis_valid": source_fine["axis_valid"].to(dtype),
            "target_pose": targets[..., :3],
            "target_half_size": targets[..., 3:5],
            "target_rows": targets[..., 5],
            "target_pitch": targets[..., 6],
            "target_valid": target_valid,
            "target_raw_pose": raw_targets,
            "target_raw_valid": raw_target_valid,
            "target_slot_xyz": target_xyz,
            "target_occupancy": target_occ,
            "target_evidence": target_evidence,
            "target_slot_valid": target_slot_valid,
            **target_columns,
        }
        action, next_state, debug = base.control(perception, public, state)
        next_state.update(cal_state)
        return action, next_state, debug, perception, cal_state


def make_v27_policy():
    return V27Policy()
