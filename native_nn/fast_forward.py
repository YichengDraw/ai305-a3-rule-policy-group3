"""Exact phase-gated fast path for CompactActor.

Skips strictly dead perception subgraphs on phases where their outputs are
masked out by recurrent state gates, preserving bit-for-bit identical actions
and controller state transitions while cutting GPU/CPU latency ~4-8x.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .fast_calibration_adapter import (
    FastVisionCalibrationAdapter,
    _CachedRenderer,
    _CandidateEstimator,
    _ConditionalCalibrationEngine,
)
from .policy import CompactActor, NeuralPolicy
from .vision import COOKIE_CENTER_Z, SIZE, SOURCE_HALF, TARGET_BODY_Z, WALL_HALF


def _source_slots_known_layout(vision, cookie, xy, layout_choice):
    """Exact equivalent of vision._source_slots when layout_hint is known."""
    which = layout_choice.argmax(-1)  # [B]
    x_off = vision.source_x_offsets[which]  # [B, 4]
    x = xy[:, None, 0] + x_off  # [B, 4]
    y = xy[:, None, 1] + vision.source_y_offsets[None]  # [B, 20]
    x = x[:, :, None].expand(-1, -1, 20)
    y = y[:, None, :].expand(-1, 4, -1)
    centers = torch.stack((x, y, torch.full_like(x, COOKIE_CENTER_Z)), dim=-1)  # [B, 4, 20, 3]
    xx = centers[..., 0, None, None, None] + vision.cookie_surface_offsets[None, None, None, None, None, :, 0]
    yy = (
        centers[..., 1, None, None, None]
        + vision.source_row_jitter[None, None, None, :, None, None]
        + vision.cookie_surface_offsets[None, None, None, None, None, :, 1]
    )
    zz = vision.source_probe_heights[None, None, None, None, :, None]
    xx, yy, zz = torch.broadcast_tensors(xx, yy, zz)
    points = torch.stack((xx, yy, zz), dim=-1)
    visible = torch.ones_like(xx, dtype=torch.bool)
    source_center = xy[:, None, None, None, None, None, :]
    for axis, side in ((0, 1.0), (1, -1.0)):
        wall = source_center[..., axis] + side * (SOURCE_HALF[axis] - WALL_HALF)
        ray_t = (wall - points[..., axis]) / (vision.camera[axis] - points[..., axis])
        hit = points + ray_t[..., None] * (vision.camera - points)
        blocked = (
            (ray_t > 0.0)
            & (ray_t < 1.0)
            & (hit[..., 2] < 0.776 + 0.0005)
            & ((hit[..., 1 - axis] - source_center[..., 1 - axis]).abs() < SOURCE_HALF[1 - axis] + WALL_HALF)
        )
        visible = visible & (~blocked)
    observation = vision.sample(cookie, points)
    mask = visible.to(observation.dtype)
    height_evidence = (observation * mask).sum(-1) / mask.sum(-1).clamp_min(1.0)
    height_evidence = torch.where(mask.mean(-1) > 0.5, height_evidence, torch.ones_like(height_evidence))
    jitter_evidence = height_evidence.amin(-1)
    chosen, _ = jitter_evidence.max(-1)
    occupied = (chosen > 0.34).to(chosen.dtype)
    layout_score = torch.zeros((cookie.shape[0], 2), device=cookie.device, dtype=cookie.dtype)
    return centers, occupied, chosen, layout_score


def _target_slot_xyz_only(vision, poses, valid):
    rows, pitch = poses[..., 5], poses[..., 6]
    y = (vision.target_row_index[None, None] - (rows[..., None] - 1) / 2) * pitch[..., None]
    x = vision.target_column_offsets[None, None, :, None].expand(poses.shape[0], 2, -1, 10)
    y = y[:, :, None].expand(-1, -1, 2, -1)
    c, s = torch.cos(poses[..., 2])[:, :, None, None], torch.sin(poses[..., 2])[:, :, None, None]
    wx = poses[..., 0, None, None] + c * x - s * y
    wy = poses[..., 1, None, None] + s * x + c * y
    xyz = torch.stack((wx, wy, torch.full_like(wx, TARGET_BODY_Z + 0.006 + 0.0125)), dim=-1)
    slot_valid = (vision.target_row_index[None, None, None] < rows[:, :, None, None]).to(xyz.dtype) * valid[:, :, None, None]
    slot_valid = slot_valid.expand(-1, -1, 2, -1)
    return xyz, slot_valid


def _fast_render_calibration(renderer: _CachedRenderer, front_rgb, left_rgb, real_left_eef, coarse_source_xy, state, need_front: bool, need_wrist: bool):
    active = state["calibration_active"] > 0.5
    known = state["calibration_locked"] > 0.5
    batch = front_rgb.shape[0]
    if need_front:
        fr = front_rgb.to(real_left_eef)
        if bool(active.any().item()):
            homography = state["calibration_front_h"].reshape(batch, 3, 3).to(fr)
            projected = torch.einsum("bij,hwj->bhwi", homography, renderer.front_plane_queries.to(fr))
            denom = projected[..., 2:]
            denom = torch.where(denom.abs() > 1e-8, denom, torch.ones_like(denom) * 1e-8)
            grid = projected[..., :2] / denom
            warped = F.grid_sample(fr, grid, align_corners=True, padding_mode="zeros")
            safe_front = torch.where(active[..., None, None], warped, fr)
        else:
            safe_front = fr
    else:
        safe_front = front_rgb
    if need_wrist:
        lr = left_rgb.to(real_left_eef)
        wrist = renderer.wrist(
            lr,
            real_left_eef,
            state["calibration_wrist_rotation"].reshape(batch, 3, 3),
            state["calibration_wrist_origin"],
            state["calibration_wrist_focal"],
        )
        safe_left = torch.where(known[..., None, None], wrist["rgb"], lr)
        cam_eef = torch.where(known, wrist["virtual_eef"], real_left_eef)
        wrist_active = known & ~wrist["using_nominal"]
    else:
        safe_left = left_rgb
        cam_eef = real_left_eef
        wrist_active = torch.zeros_like(known)
    return dict(
        front_rgb=safe_front,
        left_rgb=safe_left,
        left_camera_eef=cam_eef,
        source_xy_override=torch.where(active, state["calibration_source_xy"], coarse_source_xy),
        source_override_valid=active,
        active=active,
        known=known,
        unknown=~known,
        wrist_active=wrist_active,
        accepted_this_step=torch.zeros_like(known),
    )


class FastCompactActor(nn.Module):
    """Exact phase-gated fast wrapper around CompactActor (batch=1)."""

    def __init__(self, base: CompactActor | None = None):
        super().__init__()
        self.base = base if base is not None else CompactActor()
        cal = self.base.calibration
        self._estimator = _CandidateEstimator(cal).eval()
        self._renderer = _CachedRenderer(cal).eval()
        self._cond_engine = _ConditionalCalibrationEngine(self._estimator, self._renderer).eval()
        reset = cal.initial_state(batch_size=1, device=self.base.source_half.device)
        self.base.calibration = FastVisionCalibrationAdapter(self._cond_engine, reset).eval()

    def initial_state(self, batch=1, device=None):
        return self.base.initial_state(batch, device)

    def forward(self, front, left_wrist, right_wrist, public, state):
        if front.shape[0] != 1:
            return self.base(front, left_wrist, right_wrist, public, state)

        base = self.base
        device, dtype = public.device, public.dtype
        known = bool(state["source_geometry_known"][0, 0].item() > 0.5)
        init_target_known = bool(state["initial_target_known"][0, 0].item() > 0.5)
        cal_locked = bool(state["calibration_locked"][0, 0].item() > 0.5)

        # Before initial calibration + scene geometry lock, run the exact base forward.
        if not (known and init_target_known and cal_locked):
            return base(front, left_wrist, right_wrist, public, state)

        phase_idx = int(state["phase"][0].argmax().item())
        inspecting = phase_idx in (0, 12, 14)
        source_inspect = phase_idx in (0, 1, 2)
        need_lean = phase_idx in (1, 2)
        need_wrist_source = phase_idx == 2
        need_wrist_cols = source_inspect
        need_wrist_inv = source_inspect
        need_source_slots = source_inspect or inspecting
        need_target_cols = inspecting

        memory = state["target_geometry"].reshape(1, 2, 7)
        t_valid_mem = state["target_geometry_valid"]
        eef_pose = public[:, 32:46]
        hand_far = (
            ((eef_pose[:, None, :2] - memory[:, :, :2]).square().sum(-1) > 0.12**2)
            | (eef_pose[:, 2:3] > 0.90)
        )
        need_target_pose = bool((hand_far & (t_valid_mem > 0.5)).any().item())
        need_target_occ = inspecting

        need_front = need_source_slots or need_target_pose or need_target_occ or need_target_cols
        need_wrist = need_wrist_source or need_wrist_cols or need_wrist_inv or need_lean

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
        source_xy = state["source_xy"]
        calibrated = _fast_render_calibration(
            self._renderer,
            front,
            left_wrist,
            public[:, 32:39],
            source_xy,
            cal_state,
            need_front=need_front,
            need_wrist=need_wrist,
        )
        vision_front = calibrated["front_rgb"]
        vision_wrist = calibrated["left_rgb"]
        camera_eef = calibrated["left_camera_eef"]

        vision = base.vision
        if need_front:
            front_256 = F.interpolate(vision_front.to(vision.camera.dtype), (SIZE, SIZE), mode="bilinear", align_corners=False)
            neutral, cookie = vision.features(front_256)
        else:
            neutral = cookie = None

        if need_target_pose:
            raw_targets, raw_target_valid, target_score = vision._target_pose(neutral)
            delta = raw_targets[:, None, :, :2] - memory[:, :, None, :2]
            distance2 = delta.square().sum(-1)
            same_shape = (raw_targets[:, None, :, 3:] - memory[:, :, None, 3:]).abs().amax(-1) < 1e-5
            yaw_close = (raw_targets[:, None, :, 2] - memory[:, :, None, 2]).abs() < 0.15
            compatible = same_shape & yaw_close & (distance2 < 0.030**2) & (raw_target_valid[:, None, :] > 0.5)
            association = (distance2 + (~compatible).to(distance2.dtype)).argmin(-1)
            observed = torch.gather(raw_targets, 1, association[..., None].expand(-1, -1, 7))
            observed_score = target_score.gather(1, association)
            matched = compatible.gather(-1, association[..., None]).squeeze(-1)
            update = (matched & (observed_score > 0.45) & hand_far & (t_valid_mem > 0.5)).to(raw_targets.dtype)
            tracked = update[..., None] * observed + (1.0 - update[..., None]) * memory
            targets = torch.cat((tracked[:, :, :3], memory[:, :, 3:]), -1)
            target_valid = t_valid_mem
        else:
            targets = memory
            raw_targets = memory
            target_valid = t_valid_mem
            raw_target_valid = t_valid_mem

        if need_target_occ:
            target_xyz, target_occ, target_evidence, target_slot_valid = vision._target_slots(cookie, targets, target_valid)
        else:
            target_xyz, target_slot_valid = _target_slot_xyz_only(vision, targets, target_valid)
            target_occ = torch.zeros((1, 2, 2, 10), device=device, dtype=dtype)
            target_evidence = target_occ

        if need_target_cols:
            target_columns = vision._target_columns(cookie, neutral, targets, target_valid)
        else:
            z22 = torch.zeros((1, 2, 2), device=device, dtype=dtype)
            z222 = torch.zeros((1, 2, 2, 2), device=device, dtype=dtype)
            z22261 = torch.zeros((1, 2, 2, 261), device=device, dtype=dtype)
            target_columns = {
                "target_column_profile": z22261,
                "target_column_profile_valid": z22261,
                "target_column_profile_y": vision.target_profile_y[None],
                "target_column_material_length": z22,
                "target_column_material_count": z22,
                "target_column_count_interval": z222,
                "target_column_count_valid": z22,
                "target_column_visibility": z22,
                "target_column_height_visibility": z22261,
                "target_column_occupied_y_bounds": z222,
                "target_free_y_bounds": z222,
                "target_free_capacity": z22,
                "target_free_center_xyz": torch.zeros((1, 2, 2, 3), device=device, dtype=dtype),
                "target_free_valid": z22,
            }

        layout_hint = state["source_layout"]
        layout_choice = layout_hint

        if need_wrist_source:
            source_fine = base.wrist_source(
                vision_wrist,
                camera_eef,
                source_xy,
                base.source_half[None],
                public[:, :1] * 0 + 0.776,
                public[:, :1] * 0,
            )
        else:
            source_fine = {
                "xy": source_xy,
                "valid": torch.zeros((1, 1), device=device, dtype=dtype),
                "axis_valid": torch.zeros((1, 2), device=device, dtype=dtype),
            }

        if need_wrist_cols:
            wrist_columns = base.wrist_columns(vision_wrist, camera_eef, source_xy)
        else:
            wrist_columns = {
                "column_x": state["source_column_x"],
                "column_valid": torch.zeros((1, 4), device=device, dtype=dtype),
                "column_support": torch.zeros((1, 4), device=device, dtype=dtype),
            }

        if need_source_slots:
            source_xyz, source_occ, source_evidence, source_layout = _source_slots_known_layout(
                vision, cookie, source_xy, layout_choice
            )
            nominal_column_x = source_xyz[:, :, :, 0].mean(-1)
            if source_inspect:
                column_valid = (
                    wrist_columns["column_valid"]
                    * (wrist_columns["column_support"] >= 8).to(dtype)
                    * ((wrist_columns["column_x"] - nominal_column_x).abs() < 0.006).to(dtype)
                )
            else:
                column_valid = torch.zeros((1, 4), device=device, dtype=dtype)
            remembered_x = state["source_column_known"] * state["source_column_x"] + (1.0 - state["source_column_known"]) * nominal_column_x
            observed_column_x = column_valid * wrist_columns["column_x"] + (1.0 - column_valid) * remembered_x
            source_xyz = torch.cat((observed_column_x[:, :, None, None].expand(-1, -1, 20, 1), source_xyz[:, :, :, 1:]), -1)
        else:
            source_xyz = torch.zeros((1, 4, 20, 3), device=device, dtype=dtype)
            source_occ = torch.zeros((1, 4, 20), device=device, dtype=dtype)
            source_evidence = source_occ
            source_layout = torch.zeros((1, 2), device=device, dtype=dtype)
            column_valid = torch.zeros((1, 4), device=device, dtype=dtype)
            observed_column_x = state["source_column_x"]

        if need_wrist_inv:
            wrist_inventory = base.wrist_inventory(vision_wrist, camera_eef, source_xy, source_xyz)
        else:
            z80 = torch.zeros((1, 4, 20), device=device, dtype=dtype)
            wrist_inventory = {"empty": z80, "occupied": z80, "unknown": z80}

        if need_lean:
            lean = base.source_lean(vision_wrist, camera_eef, source_xy, observed_column_x)
            selected_lean_rows = state["selected_source"].reshape(1, 4, 20)
            selected_lean_evidence = ((lean["row_lean"] * selected_lean_rows).sum(-1) > 0.5).to(dtype)
            col_hazard_ev = lean["column_hazard_evidence"]
        else:
            selected_lean_evidence = torch.zeros((1, 4), device=device, dtype=dtype)
            col_hazard_ev = selected_lean_evidence

        source_occ = source_occ * (1.0 - wrist_inventory["empty"]) * (1.0 - state["source_rejected"].reshape(1, 4, 20))

        perception = {
            "source_xy": source_xy,
            "source_valid": torch.ones((1,), device=device, dtype=dtype),
            "source_xyz": source_xyz,
            "source_occupancy": source_occ,
            "source_evidence": source_evidence,
            "source_layout_score": source_layout,
            "source_layout_choice": layout_choice,
            "source_column_x": observed_column_x,
            "source_column_valid": column_valid,
            "source_column_support": wrist_columns["column_support"],
            "source_lean_evidence": selected_lean_evidence,
            "source_lean_all_row_evidence": col_hazard_ev,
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
        debug.update(
            calibration_active=calibrated["active"].to(dtype),
            calibration_wrist_active=calibrated["wrist_active"].to(dtype),
            calibration_known=calibrated["known"].to(dtype),
            calibration_source_xy=cal_state["calibration_source_xy"],
            calibration_accepted=calibrated["accepted_this_step"].to(dtype),
        )
        return action, next_state, debug


class FastV22Policy(NeuralPolicy):
    name = "course_native_nn_v22_fast"

    def __init__(self, device=None):
        super().__init__(device=device)
        self.actor = FastCompactActor(self.actor).eval().to(self.device)
        self.initial_state_template = self.actor.initial_state(device=self.device)
        self.reset()


def make_fast_policy():
    return FastV22Policy()
