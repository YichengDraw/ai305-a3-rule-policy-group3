"""V25 Unified Policy (Public Observations Only):
1. 2D Hough-consensus outermost-rim front-camera calibration (from V24).
2. Decoupled persistent wrist/source calibration cache + active wrist calibration seek.
3. Rigid-body source-bin non-interpenetration constraint in target box detection
   (prevents false 2x10 candidates from borrowing the source bin's front wall).
4. Unified interleaved two-boxes target scheduling (supports both official
   box_quota=5 and extended box_quota=10 with zero mode flags).
5. Kinematic reachability-aware planning (ReachablePitch window scoring +
   sparse far-corner routing to target col 1 + pick-failure backoff + clear-view
   observation retreat).
6. Bit-exact phase-gated fast path (FastCompactActor).

Strictly public observations only (3 RGB cameras + robot state/velocity/eef/force).
No seed, task id, profile name, or simulator ground truth is ever accessed.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .control import bit, qerr_local
from .fast_forward import FastCompactActor
from .front_camera_calibration import FrontSourceCameraRectifier
from .policy import NeuralPolicy
from .v24_policy import _CAL_SEEK_WAYPOINTS, _patch_hough_front_rectifier
from .vision import SIZE, SOURCE_HALF, WALL_HALF

_FRONT_CLEAR_WAYPOINTS = (
    (-0.04, 0.18, 0.97),
    (-0.02, 0.15, 0.96),
)


def _patch_v25_front_rectifier(rect: FrontSourceCameraRectifier) -> None:
    """V25 Hough front rectifier: adds final 0.75px outlier trim + partial-occlusion span tolerance."""
    _patch_hough_front_rectifier(rect)
    base_hough_lines = rect._outer_lines

    def _v25_outer_lines(rgb: Tensor, seed_xy: Tensor) -> dict[str, Tensor]:
        # Re-run exact Hough line finder, then tolerate arm-occluded half-edge spans
        # (count >= 12, span > 0.36 * expected_span, rms < 0.52) while keeping
        # _fit_camera's strict 4-corner reprojection residual check (< 0.45 px RMS).
        res = base_hough_lines(rgb, seed_xy)
        if bool(res["edge_valid"].all().item()):
            return res
        scan = rect.scan.to(rgb)
        offset = torch.cat((seed_xy, torch.zeros_like(seed_xy[:, :1])), -1)
        uv = rect._project(rect.edge_points_local.to(rgb)[None] + offset[:, None, None])
        expected_span = (uv[:, :, -1] - uv[:, :, 0]).norm(dim=-1)
        relaxed = (
            (res["edge_support"] >= 12.0)
            & (res["edge_span_px"] > 0.36 * expected_span)
            & (res["edge_residual_px"] < 0.52)
            & (res["edge_angle_tangent"].abs() < 0.14)
            & (res["edge_displacement_px"].abs() < 23.5)
        )
        res["edge_valid"] = res["edge_valid"] | relaxed
        return res

    rect._outer_lines = _v25_outer_lines
    # Re-bind forward so it uses _v25_outer_lines via rect._outer_lines!
    orig_fit = rect._fit_camera

    def _v25_forward(rgb: Tensor, coarse_source_xy: Tensor, world_source_xy: Tensor, source_valid: Tensor) -> dict[str, Tensor]:
        rgb_f = rgb.float() if not rgb.is_floating_point() else rgb
        seed_xy = torch.where(source_valid.reshape(-1, 1).bool(), world_source_xy.to(rgb_f), coarse_source_xy.to(rgb_f))
        edges = rect._outer_lines(rgb_f, seed_xy)
        estimate = orig_fit(edges["lines"], world_source_xy)
        valid = edges["edge_valid"].all(-1, keepdim=True) & estimate["camera_fit_valid"] & source_valid.reshape(-1, 1).bool()
        if bool((~valid & source_valid.reshape(-1, 1).bool()).any().item()):
            edges2 = rect._outer_lines(rgb_f, coarse_source_xy.to(rgb_f))
            est2 = orig_fit(edges2["lines"], world_source_xy)
            valid2 = edges2["edge_valid"].all(-1, keepdim=True) & est2["camera_fit_valid"] & source_valid.reshape(-1, 1).bool()
            take2 = (~valid) & valid2
            if bool(take2.any().item()):
                for k in edges:
                    t = take2.reshape(-1, *([1] * (edges[k].ndim - 1)))
                    edges[k] = torch.where(t, edges2[k], edges[k])
                for k in estimate:
                    t = take2.reshape(-1, *([1] * (estimate[k].ndim - 1)))
                    estimate[k] = torch.where(t, est2[k], estimate[k])
                valid = valid | valid2
        using_nominal = valid & (estimate["nominal_reprojection_rms_px"] < 0.55)
        apply = valid & (~using_nominal)
        rotation = torch.where(apply[..., None], estimate["camera_from_world"], rect.camera_nominal_rotation[None]).to(rgb_f)
        origin = torch.where(apply, estimate["camera_origin_world"], rect.camera_origin[None]).to(rgb_f)
        focal = torch.where(apply, estimate["focal_px"], rect.focal.expand_as(estimate["focal_px"])).to(rgb_f)
        world = torch.cat((rect.nominal_world_xy.to(rgb_f), torch.ones_like(rect.nominal_world_xy.to(rgb_f)[..., :1]) * 0.776), -1)
        camera = torch.einsum("bij,bhwj->bhwi", rotation, world[None] - origin[:, None, None])
        grid = focal[:, None, None] * camera[..., :2] / camera[..., 2:3].clamp_min(0.1) / 127.5
        grid = torch.where(apply[:, None, None], grid, rect.identity_grid.to(rgb_f)[None])
        warped = F.grid_sample(rgb_f, grid, align_corners=True, padding_mode="zeros")
        warped = torch.where(apply[..., None, None], warped, rgb_f)
        pixel_valid = (grid.abs().amax(-1) <= 1.0) & (camera[..., 2] > 0.1)
        translation = rotation[:, :, 2] * 0.776 - (rotation @ origin[..., None]).squeeze(-1)
        H = torch.stack((rotation[:, :, 0], rotation[:, :, 1], translation), -1)
        multiplier = torch.cat((focal / 127.5, focal / 127.5, torch.ones_like(focal)), -1)
        H = H * multiplier[..., None]
        result = dict(
            rgb=warped,
            valid=valid,
            using_nominal=using_nominal,
            source_world_xy=world_source_xy,
            pixel_valid=pixel_valid,
            source_grid=grid,
            homography_worldplane_to_image=H,
            metric_certified=torch.zeros_like(valid),
        )
        result.update(edges)
        result.update(estimate)
        return result

    rect.forward = _v25_forward


def _patch_nonoverlap_target_vision(vision) -> dict[str, Tensor | None]:
    """Enforce rigid-body non-interpenetration between target boxes and source bin."""
    orig_source = vision._source_pose
    last_src: dict[str, Tensor | None] = {"xy": None, "valid": None}

    def _wrapped_source(neutral: Tensor):
        res = orig_source(neutral)
        last_src["xy"] = res[0].detach()
        last_src["valid"] = res[1].detach()
        return res

    def _source_collision(poses: Tensor) -> Tensor:
        # poses: [B, N, 7] -> bool [B, N]
        if last_src["xy"] is None:
            return torch.zeros(poses.shape[:2], dtype=torch.bool, device=poses.device)
        sxy = last_src["xy"].to(poses)
        sv = (last_src["valid"].to(poses) > 0.5).reshape(-1, 1)
        c = torch.cos(poses[..., 2]).abs()
        s = torch.sin(poses[..., 2]).abs()
        hx = poses[..., 3] + WALL_HALF
        hy = poses[..., 4] + WALL_HALF
        wx = c * hx + s * hy
        wy = s * hx + c * hy
        sx_half = SOURCE_HALF[0] + WALL_HALF
        sy_half = SOURCE_HALF[1] + WALL_HALF
        # 1 mm margin accommodates front-view source pose quantization.
        ov_x = (poses[..., 0] - sxy[:, None, 0]).abs() < (wx + sx_half - 0.001)
        ov_y = (poses[..., 1] - sxy[:, None, 1]).abs() < (wy + sy_half - 0.001)
        return sv & ov_x & ov_y

    def _wrapped_refine(neutral: Tensor, index: Tensor):
        base = vision.target_candidates[index]
        poses = base[:, None].expand(-1, vision.target_refine_count, -1)
        changed = poses[..., :3] + vision.target_refine_delta[None]
        poses = torch.cat((changed, poses[..., 3:]), dim=-1)
        local = vision.target_local_samples[index][:, None]
        tangent = vision.target_local_tangents[index][:, None]
        pix = vision.project(vision._rotate_local(local, poses))
        pix2 = vision.project(vision._rotate_local(local + 0.01 * tangent, poses))
        direction = F.normalize(pix2 - pix, dim=-1, eps=1e-8)
        normal = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        uv = pix[:, :, None] + vision.edge_pixel_offsets[None, None, :, None, None] * normal[:, :, None]
        grid = (2 * uv / (SIZE - 1) - 1).reshape(neutral.shape[0], -1, 48 * 4, 2)
        sample = F.grid_sample(neutral, grid, mode="bilinear", align_corners=True)[:, 0].reshape(
            neutral.shape[0], -1, 4, 48
        )
        score = sample[:, :, :2].mean((-1, -2)) - sample[:, :, 2:].mean((-1, -2))
        col = _source_collision(poses)
        score = score - col.to(score.dtype) * 10.0
        best = score.argmax(-1)
        pose = torch.gather(poses, 1, best[:, None, None].expand(-1, 1, 7))[:, 0]
        return pose, score.amax(-1)

    def _wrapped_target(neutral: Tensor):
        grid = vision.target_grid.unsqueeze(0).expand(neutral.shape[0], -1, -1, -1)
        sample = F.grid_sample(neutral, grid, mode="bilinear", align_corners=True)[:, 0]
        sample = sample.reshape(neutral.shape[0], -1, 4, 48)
        score = sample[:, :, :2].mean((-1, -2)) - sample[:, :, 2:].mean((-1, -2))
        cand = vision.target_candidates[None].expand(neutral.shape[0], -1, -1)
        col = _source_collision(cand)
        score = score - col.to(score.dtype) * 10.0
        first = score.argmax(-1)
        pose1, value1 = _wrapped_refine(neutral, first)
        distance = (vision.target_candidates[None, :, :2] - pose1[:, None, :2]).square().sum(-1)
        separate = distance > 0.065**2
        score2 = score - (~separate).to(score.dtype) * 10.0
        second = score2.argmax(-1)
        pose2, value2 = _wrapped_refine(neutral, second)
        poses = torch.stack((pose1, pose2), dim=1)
        values = torch.stack((value1, value2), dim=1)
        yaw1, yaw2 = pose1[:, 2], pose2[:, 2]
        u1 = torch.stack((torch.cos(yaw1), torch.sin(yaw1)), dim=-1)
        v1 = torch.stack((-torch.sin(yaw1), torch.cos(yaw1)), dim=-1)
        u2 = torch.stack((torch.cos(yaw2), torch.sin(yaw2)), dim=-1)
        v2 = torch.stack((-torch.sin(yaw2), torch.cos(yaw2)), dim=-1)
        axes = torch.stack((u1, v1, u2, v2), dim=1)
        delta = pose2[:, :2] - pose1[:, :2]
        separation = (axes * delta[:, None]).sum(-1).abs()
        extent1 = (axes * u1[:, None]).sum(-1).abs() * (pose1[:, 3:4] + WALL_HALF) + (
            axes * v1[:, None]
        ).sum(-1).abs() * (pose1[:, 4:5] + WALL_HALF)
        extent2 = (axes * u2[:, None]).sum(-1).abs() * (pose2[:, 3:4] + WALL_HALF) + (
            axes * v2[:, None]
        ).sum(-1).abs() * (pose2[:, 4:5] + WALL_HALF)
        separation_ratio = (separation / (extent1 + extent2).clamp_min(0.01)).amax(-1)
        valid1 = value1 > 0.32
        valid2 = (value2 > 0.42) & (value2 > 0.55 * value1) & (separation_ratio > 0.85) & valid1
        valid = torch.stack((valid1, valid2), dim=1).to(values.dtype)
        swap = (
            (valid[:, 1] > valid[:, 0])
            | ((valid[:, 1] == valid[:, 0]) & (poses[:, 1, 1] < poses[:, 0, 1]))
        ).to(torch.long)
        order = torch.stack((swap, 1 - swap), dim=1)
        poses = torch.gather(poses, 1, order[..., None].expand(-1, -1, 7))
        values = torch.gather(values, 1, order)
        valid = torch.gather(valid, 1, order)
        return poses, valid, values

    vision._source_pose = _wrapped_source
    vision._refine_target = _wrapped_refine
    vision._target_pose = _wrapped_target
    return last_src


def _patch_unified_planner(
    planner,
    reachable_pitch,
    fail_tracker: dict[str, Tensor],
    *,
    enable_dual_quota_two_boxes: bool = True,
) -> None:
    """Unified planner combining dual-quota two-boxes, reachability guard, and pick backoff."""
    tw = planner.target_windows.reshape(-1, 2, 2, 10)  # [M, box, col, row]
    is_col1 = (tw[:, :, 1, :].sum((-1, -2)) > 0.5).to(planner.target_rank.dtype)
    planner.register_buffer("target_window_is_col1", is_col1)
    orig_forward = planner.forward

    def _source_penalty(p: dict[str, Tensor], target_ref: Tensor, target_yaw: Tensor) -> Tensor:
        """Compute per-source-window reachability + pick-failure backoff penalty [W]."""
        dev = planner.source_rank.device
        dt = planner.source_rank.dtype
        slot_fails = fail_tracker["slot"].to(device=dev, dtype=dt)
        col_fails = fail_tracker["col"].to(device=dev, dtype=dt)

        # Evaluate ReachablePitch for all 80 source slots (including +3mm outward shift
        # applied by RecurrentController on narrow-layout col 3).
        src_xyz = p["source_xyz"].reshape(-1, 80, 3)[0].to(device=dev, dtype=dt)
        cols_flat = (torch.arange(80, device=dev, dtype=dt) // 20).unsqueeze(-1)
        narrow = p["source_layout_choice"][0, :1].to(device=dev, dtype=dt)
        shift_x = 0.003 * narrow * (cols_flat > 2.5).to(dt)
        shifted_src = src_xyz + torch.cat((shift_x, torch.zeros_like(shift_x), torch.zeros_like(shift_x)), -1)
        rp_out = reachable_pitch(
            shifted_src,
            cols_flat,
            target_ref.to(device=dev, dtype=dt).expand(80, 3),
            target_yaw.to(device=dev, dtype=dt).expand(80, 1),
        )
        unreach_slot = (rp_out["valid"].squeeze(-1) < 0.5).to(dt)  # [80]
        win_unreach = ((planner.source_windows @ unreach_slot) > 0.5).to(dt)  # [W]
        win_slot_pen = (planner.source_windows @ slot_fails).clamp_max(3.0)
        win_col_pen = (planner.source_window_columns @ col_fails).clamp_max(3.0)
        # Keep total penalty strictly < 9.0 so feasible windows (score +10) remain selectable if no alternative exists.
        return -(3.0 * win_unreach + 1.5 * win_slot_pen + 0.8 * win_col_pen).clamp_max(8.5)

    def _unified_forward(
        p,
        source_used,
        target_committed,
        target_fill_edge,
        source_inventory,
        source_rejected,
        source_hazard,
        target_quota_mask,
        target_confirmed,
    ):
        two_boxes = bit(p["target_valid"].sum(-1, keepdim=True) - 1.5)
        is_two = bool((two_boxes > 0.5).any().item())
        has_box0 = bool((p["target_valid"][:, 0] > 0.5).all().item())

        # Case 1: Two-boxes interleaved scheduling (+ pick-failure backoff).
        if is_two and enable_dual_quota_two_boxes:
            saved_col_idx = planner.col_index
            saved_t_rank = planner.target_rank
            saved_s_rank = planner.source_rank
            try:
                planner.col_index = torch.zeros_like(saved_col_idx)
                planner.target_rank = saved_t_rank - 0.05 * planner.target_window_is_col1
                dev = saved_s_rank.device
                dt = saved_s_rank.dtype
                slot_fails = fail_tracker["slot"].to(device=dev, dtype=dt)
                col_fails = fail_tracker["col"].to(device=dev, dtype=dt)
                backoff = -(
                    1.5 * (planner.source_windows @ slot_fails).clamp_max(3.0)
                    + 0.8 * (planner.source_window_columns @ col_fails).clamp_max(3.0)
                ).clamp_max(6.0)
                planner.source_rank = saved_s_rank + backoff
                return orig_forward(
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
                planner.col_index = saved_col_idx
                planner.target_rank = saved_t_rank
                planner.source_rank = saved_s_rank

        # Case 2: Single-box reachability-aware planning + sparse far-corner col-1 routing.
        if (not is_two) and has_box0:
            occ = bit(p["source_occupancy"].reshape(-1, 80) - 0.50)
            avail = occ * (1.0 - source_used.clamp(0, 1))
            inv_left = source_inventory * (1.0 - source_used.clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1))
            legal = (
                (planner.row_index < p["target_rows"][:, :, None, None]).to(occ.dtype)
                * p["target_valid"][:, :, None, None]
            ).expand(-1, -1, 2, -1)
            filled = target_committed.reshape(-1, 2, 2, 10).clamp(0, 1)
            empty = legal * (1.0 - filled)  # [B, 2, 2, 10]
            col0_empty = empty[:, 0, 0, :].sum(-1)
            col1_empty = empty[:, 0, 1, :].sum(-1)
            total_empty = empty.reshape(-1, 40).sum(-1)

            t_xyz = p["target_slot_xyz"]  # [B, 2, 2, 10, 3]
            c0_mask = legal[:, 0, 0, :]
            c1_mask = legal[:, 0, 1, :]
            c0_ref = (t_xyz[:, 0, 0] * c0_mask[..., None]).sum(1) / c0_mask.sum(1, keepdim=True).clamp_min(1.0)
            c1_ref = (t_xyz[:, 0, 1] * c1_mask[..., None]).sum(1) / c1_mask.sum(1, keepdim=True).clamp_min(1.0)
            tyaw = p["target_pose"][:, 0, 2:3]

            # 2a) Sparse far-corner routing: when remaining stock strictly requires a far-corner
            #     cookie that is unreachable for target col 0 yet reachable for target col 1,
            #     place it into target col 1 while col 1 still has free capacity.
            if bool((col1_empty > 0.5).all().item()) and bool((avail[:, 40:].sum(-1) > 0.5).all().item()):
                src_xyz = p["source_xyz"].reshape(-1, 80, 3)[0]
                cols_flat = (torch.arange(80, device=src_xyz.device, dtype=src_xyz.dtype) // 20).unsqueeze(-1)
                rp0 = reachable_pitch(src_xyz, cols_flat, c0_ref.expand(80, 3), tyaw.expand(80, 1))["valid"].squeeze(-1)
                rp1 = reachable_pitch(src_xyz, cols_flat, c1_ref.expand(80, 3), tyaw.expand(80, 1))["valid"].squeeze(-1)
                needs_col1 = (avail[0] > 0.5) & (rp0 < 0.5) & (rp1 > 0.5)
                n_far = float(needs_col1.float().sum().item())
                inv_without_far = float((inv_left[0] * (~needs_col1).to(inv_left.dtype)).sum().item())
                if n_far > 0.5 and inv_without_far < float(total_empty[0].item()) - 0.5:
                    p_sub = dict(p)
                    p_sub["source_occupancy"] = p["source_occupancy"] * needs_col1.reshape(1, 4, 20).to(
                        p["source_occupancy"].dtype
                    )
                    tc_sub = target_committed.clone()
                    tc_sub[:, :10] = 1.0
                    out_sub = orig_forward(
                        p_sub,
                        source_used,
                        tc_sub,
                        target_fill_edge,
                        source_inventory,
                        source_rejected,
                        source_hazard,
                        target_quota_mask,
                        target_confirmed,
                    )
                    if bool((out_sub["valid"] > 0.5).all().item()):
                        return out_sub

            # 2b) Reachability + pick-failure backoff priority for active target column.
            active_ref = c0_ref if bool((col0_empty > 0.5).all().item()) else c1_ref
            pen = _source_penalty(p, active_ref, tyaw)
            if bool((pen.abs() > 1e-6).any().item()):
                saved_s_rank = planner.source_rank
                try:
                    planner.source_rank = saved_s_rank + pen
                    return orig_forward(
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

        return orig_forward(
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

    planner.forward = _unified_forward


class V25Policy(NeuralPolicy):
    """V25 unified public-observation policy."""

    name = "course_v25_unified"

    def __init__(self, device=None, *, enable_dual_quota_two_boxes: bool = True):
        super().__init__(device=device)
        _patch_v25_front_rectifier(self.actor.calibration.front)
        self._last_src_box = _patch_nonoverlap_target_vision(self.actor.vision)
        self._fail_tracker = {
            "slot": torch.zeros(80, device=self.device, dtype=torch.float32),
            "col": torch.zeros(4, device=self.device, dtype=torch.float32),
        }
        _patch_unified_planner(
            self.actor.control.planner,
            self.actor.control.reachable_pitch,
            self._fail_tracker,
            enable_dual_quota_two_boxes=enable_dual_quota_two_boxes,
        )
        self.actor = FastCompactActor(self.actor).eval().to(self.device)
        self.initial_state_template = self.actor.initial_state(device=self.device)
        self._cal_seek_steps = 0
        self._clear_view_steps = 0
        self._cached_pad: dict[str, Tensor] | None = None
        self._cached_src_x: Tensor | None = None
        self._cached_src_y: Tensor | None = None
        self.reset()

    def reset(self, context=None):
        super().reset(context)
        self._cal_seek_steps = 0
        self._clear_view_steps = 0
        self._cached_pad = None
        self._cached_src_x = None
        self._cached_src_y = None
        self._last_src_box["xy"] = None
        self._last_src_box["valid"] = None
        self._fail_tracker["slot"].zero_()
        self._fail_tracker["col"].zero_()

    def _try_decoupled_calibration(self, front: Tensor, left_wrist: Tensor, public: Tensor) -> bool:
        base = self.actor.base
        est = self.actor._estimator
        real_eef = public[:, 32:39]
        opening = public[:, 7:8]
        front_f = front.to(real_eef)
        left_f = left_wrist.to(real_eef)

        rn, _ = base.vision.features(front_f)
        coarse_source = base.vision._source_pose(rn)[0]

        c = est.pad(left_f, opening)
        if bool(c["valid"].item()):
            self._cached_pad = {
                "camera_from_eef": c["camera_from_eef"].detach().clone(),
                "camera_origin_eef": c["camera_origin_eef"].detach().clone(),
                "focal_px": c["focal_px"].detach().clone(),
                "valid": c["valid"].detach().clone(),
            }
        pad = self._cached_pad if self._cached_pad is not None else c
        if not bool(pad["valid"].item()):
            return False

        s = est.source(
            left_f,
            real_eef,
            coarse_source,
            pad["camera_from_eef"],
            pad["camera_origin_eef"],
            pad["focal_px"],
            pad["valid"],
        )
        if bool(s["axis_valid"][0, 0].item()):
            self._cached_src_x = s["xy"][:, :1].detach().clone()
        if bool(s["axis_valid"][0, 1].item()):
            self._cached_src_y = s["xy"][:, 1:2].detach().clone()
        if self._cached_src_x is None or self._cached_src_y is None:
            return False

        fused_xy = torch.cat((self._cached_src_x, self._cached_src_y), -1)
        full_valid = torch.ones((1, 1), dtype=torch.bool, device=self.device)
        f = est.front(front_f, coarse_source, fused_xy, full_valid)
        if not bool(f["valid"].item()):
            return False

        active = ~f["using_nominal"]
        st = self.state
        st["calibration_locked"] = torch.ones_like(st["calibration_locked"])
        st["calibration_active"] = active.to(st["calibration_active"])
        st["calibration_source_xy"] = fused_xy.to(st["calibration_source_xy"])
        st["calibration_wrist_rotation"] = pad["camera_from_eef"].reshape(1, 9).to(st["calibration_wrist_rotation"])
        st["calibration_wrist_origin"] = pad["camera_origin_eef"].to(st["calibration_wrist_origin"])
        st["calibration_wrist_focal"] = pad["focal_px"].to(st["calibration_wrist_focal"])
        st["calibration_front_h"] = f["homography_worldplane_to_image"].reshape(1, 9).to(st["calibration_front_h"])
        st["age"] = torch.zeros_like(st["age"])
        st["blocked_age"] = torch.zeros_like(st["blocked_age"])
        st["box_count_streak"] = torch.zeros_like(st["box_count_streak"])
        st["known_boxes"] = torch.zeros_like(st["known_boxes"])
        return True

    def _move_open_to(self, public: Tensor, waypoint: tuple[float, float, float]) -> np.ndarray:
        wp = torch.tensor(waypoint, device=self.device, dtype=torch.float32)[None]
        eef_pos = public[:, 32:35]
        eef_quat = public[:, 35:39]
        canon = self.actor.base.control.canonical[None].to(self.device)
        err = wp - eef_pos
        dist = torch.linalg.vector_norm(err, dim=-1, keepdim=True).clamp_min(1e-8)
        dp = (0.55 * err) * torch.minimum(torch.ones_like(dist), 0.008 / dist) / 0.025
        drvec = qerr_local(eef_quat, canon)
        rdist = torch.linalg.vector_norm(drvec, dim=-1, keepdim=True).clamp_min(1e-8)
        dr = drvec * torch.minimum(torch.ones_like(rdist), 0.025 / rdist) / 0.10
        out = torch.zeros(14, device=self.device, dtype=torch.float32)
        out[:3] = dp[0]
        out[3:6] = dr[0]
        out[6] = 1.0
        out[13] = 1.0
        self.forward_count += 1
        return out.clamp(-1.0, 1.0).detach().cpu().numpy().astype(np.float64)

    @torch.inference_mode()
    def act(self, observation, task=""):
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
                # If wrist pad + source_x + source_y are already locked, move arm clear of the
                # front camera's view of the source bin rim instead of hovering over the rim.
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
                return self._move_open_to(public, wp)

        # Clear-view retreat if observe phase is blocked with arm parked over the source bin.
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
            return self._move_open_to(public, (0.08, 0.22, 0.96))

        prev_sel = (self.state["selected_source"][0] > 0.5).clone()
        act = super().act(observation, task)
        new_ph = int(self.state["phase"][0].argmax().item())
        if new_ph != 0:
            self._clear_view_steps = 0
        # Record pick-phase failures so the planner immediately switches away from stuck/unreachable slots.
        if new_ph == 13 and prev_ph in (1, 2, 3, 4, 5, 6, 7) and bool(prev_sel.any().item()):
            self._fail_tracker["slot"][prev_sel] += 1.0
            cols = prev_sel.reshape(4, 20).any(-1)
            self._fail_tracker["col"][cols] += 1.0
        return act


def make_v25_policy():
    return V25Policy()
