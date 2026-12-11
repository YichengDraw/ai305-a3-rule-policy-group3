"""V23 Policy: Robust front/wrist camera self-calibration + active wrist calibration seek
+ bit-exact phase-gated fast path built on top of v22 CompactActor.

Strictly public observations only (3 RGB cameras + robot state/velocity/eef/force).
No seed, task id, profile name, or simulator ground truth is ever accessed.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .fast_forward import FastCompactActor
from .front_camera_calibration import FrontSourceCameraRectifier
from .policy import CompactActor, NeuralPolicy


def _patch_front_rectifier(rect: FrontSourceCameraRectifier) -> None:
    """Widen outer-edge search window & rotation envelope for full advanced profile coverage."""
    dtype = torch.float64
    device = rect.endpoints_local.device
    rect.scan = torch.arange(-24.0, 24.001, 0.25, dtype=dtype, device=device)

    orig_outer = rect._outer_lines

    def _robust_outer_lines(rgb: Tensor, coarse_xy: Tensor) -> dict[str, Tensor]:
        offset = torch.cat((coarse_xy, torch.zeros_like(coarse_xy[:, :1])), -1)
        uv = rect._project(rect.edge_points_local.to(rgb)[None] + offset[:, None, None])
        tangent = uv[:, :, -1] - uv[:, :, 0]
        expected_span = tangent.norm(dim=-1, keepdim=True)
        tangent = tangent / expected_span.clamp_min(1e-6)
        normal = torch.stack((-tangent[..., 1], tangent[..., 0]), -1)
        center = uv.mean(-2)
        midpoint = rect._project(torch.cat((coarse_xy, torch.ones_like(coarse_xy[:, :1]) * 0.763), -1))
        normal = normal * torch.where(
            (normal * (midpoint[:, None] - center)).sum(-1, keepdim=True) > 0,
            torch.ones_like(expected_span),
            -torch.ones_like(expected_span),
        )
        sample_uv = uv[..., None, :] + rect.scan.to(rgb)[None, None, None, :, None] * normal[:, :, None, None]
        high, low = rgb.amax(1), rgb.amin(1)
        neutral = ((high - low < 38.0) & (high > 22.0) & (high < 250.0) & (rgb[:, 2] + 11.0 > rgb[:, 0])).to(rgb)
        batch = rgb.shape[0]
        profile = F.grid_sample(
            neutral[:, None],
            (sample_uv / 127.5 - 1.0).reshape(batch, 128, -1, 2),
            align_corners=True,
            padding_mode="zeros",
        ).reshape(batch, 4, 32, -1)
        before, after = profile[..., :-1], profile[..., 1:]
        crossing = (before < 0.5) & (after >= 0.5)
        location = rect.scan.to(rgb)[:-1] + 0.25 * (0.5 - before) / (after - before).clamp_min(1e-6)
        chosen = torch.where(crossing, location.abs(), torch.full_like(location, 1e6)).argmin(-1)
        displacement = location.gather(-1, chosen[..., None]).squeeze(-1)
        exists = crossing.any(-1)

        color_uv = uv[..., None, :] + (displacement[..., None] + rect.color_scan.to(rgb)[None, None, None])[..., None] * normal[:, :, None, None]
        color = F.grid_sample(
            rgb,
            (color_uv / 127.5 - 1.0).reshape(batch, 128, 13, 2),
            align_corners=True,
            padding_mode="zeros",
        ).reshape(batch, 3, 4, 32, 13)
        background = color[..., :1]
        foreground = color[..., -1:]
        contrast = foreground - background
        norm = contrast.square().sum(1).clamp_min(1.0)
        alpha = (((color - background) * contrast).sum(1) / norm).clamp(0.0, 1.0)
        shift = -1.5 + 0.25 * ((1.0 - alpha) * rect.quadrature_weights.to(rgb)).sum(-1)
        displacement = displacement + shift
        exists = exists & (norm.squeeze(-1) > 85.0)

        points = uv + displacement[..., None] * normal[:, :, None]
        t = ((points - center[:, :, None]) * tangent[:, :, None]).sum(-1)
        n = ((points - center[:, :, None]) * normal[:, :, None]).sum(-1)
        weight = exists.to(rgb)
        a = torch.zeros_like(t[..., :1])
        b = a
        for _ in range(3):
            count = weight.sum(-1, keepdim=True).clamp_min(1.0)
            mt = (weight * t).sum(-1, keepdim=True) / count
            mn = (weight * n).sum(-1, keepdim=True) / count
            a = (weight * (t - mt) * (n - mn)).sum(-1, keepdim=True) / (weight * (t - mt).square()).sum(-1, keepdim=True).clamp_min(1e-6)
            b = mn - a * mt
            residual = n - a * t - b
            weight = weight * (residual.abs() < 1.25).to(rgb)
        count = weight.sum(-1)
        rms = torch.sqrt((weight * residual.square()).sum(-1) / count.clamp_min(1.0))
        span = (
            torch.where(weight > 0, t, torch.full_like(t, -512.0)).amax(-1)
            - torch.where(weight > 0, t, torch.full_like(t, 512.0)).amin(-1)
        ).clamp_min(0.0)
        line_normal = normal - a * tangent
        line = torch.cat((line_normal, -(line_normal * center).sum(-1, keepdim=True) - b), -1)
        line = line / line[..., :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # Allow >= 14 sub-0.35px inliers over >= 55% edge span and up to 23.5px shift.
        valid = (
            (count >= 14.0)
            & (span > 0.55 * expected_span.squeeze(-1))
            & (rms < 0.38)
            & (a.squeeze(-1).abs() < 0.14)
            & (b.squeeze(-1).abs() < 23.5)
        )
        return dict(
            lines=line,
            edge_valid=valid,
            edge_support=count,
            edge_span_px=span,
            edge_residual_px=rms,
            edge_angle_tangent=a.squeeze(-1),
            edge_displacement_px=b.squeeze(-1),
        )

    orig_fit = rect._fit_camera

    def _robust_fit_camera(lines: Tensor, world_source_xy: Tensor) -> dict[str, Tensor]:
        est = orig_fit(lines, world_source_xy)
        residual = est["reprojection_residual_px"]
        origin = est["camera_origin_world"]
        nominal_origin = rect.camera_origin.to(lines)
        rot_vec = est["mounting_rotation_vector"]
        fovy = est["fovy_deg"]
        # Advanced profile allows +/-2 deg per axis => up to sqrt(3)*2 = 3.46 deg = 0.0604 rad!
        valid = (
            (residual.square().mean(-1, keepdim=True).sqrt() < 0.45)
            & (residual.abs().amax(-1, keepdim=True) < 0.90)
            & ((origin - nominal_origin).abs().amax(-1, keepdim=True) < 0.015)
            & (rot_vec.abs().amax(-1, keepdim=True) < 0.075)
            & (fovy > 44.5)
            & (fovy < 51.5)
            & torch.isfinite(origin).all(-1, keepdim=True)
            & torch.isfinite(est["camera_from_world"]).all(-1).all(-1, keepdim=True)
        )
        est["camera_fit_valid"] = valid
        return est

    def _robust_forward(rgb: Tensor, coarse_source_xy: Tensor, world_source_xy: Tensor, source_valid: Tensor) -> dict[str, Tensor]:
        rgb_f = rgb.float() if not rgb.is_floating_point() else rgb
        edges = _robust_outer_lines(rgb_f, coarse_source_xy.to(rgb_f))
        estimate = _robust_fit_camera(edges["lines"], world_source_xy)
        valid = edges["edge_valid"].all(-1, keepdim=True) & estimate["camera_fit_valid"] & source_valid.reshape(-1, 1).bool()
        # If coarse front seed missed an edge (e.g. large camera rotation), retry seeded at wrist world_source_xy.
        if bool((~valid & source_valid.reshape(-1, 1).bool()).any().item()):
            edges2 = _robust_outer_lines(rgb_f, world_source_xy.to(rgb_f))
            est2 = _robust_fit_camera(edges2["lines"], world_source_xy)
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

    rect._outer_lines = _robust_outer_lines
    rect._fit_camera = _robust_fit_camera
    rect.forward = _robust_forward


# Active calibration vantage waypoints over the source front-left rim corner.
# Only visited if step-0 home view fails to lock camera calibration.
_CAL_SEEK_WAYPOINTS = (
    (0.08, 0.22, 0.96),
    (0.05, 0.24, 0.96),
    (0.11, 0.22, 0.96),
    (0.08, 0.27, 0.96),
    (0.04, 0.21, 0.95),
    (0.10, 0.25, 0.92),
)


class V23Policy(NeuralPolicy):
    """V23 unified public-observation policy with active calibration seek + fast path."""

    name = "course_v23_active_cal"

    def __init__(self, device=None):
        super().__init__(device=device)
        _patch_front_rectifier(self.actor.calibration.front)
        self.actor = FastCompactActor(self.actor).eval().to(self.device)
        self.initial_state_template = self.actor.initial_state(device=self.device)
        self._cal_seek_steps = 0
        self._cached_pad: dict[str, Tensor] | None = None
        self._cached_src_x: Tensor | None = None
        self._cached_src_y: Tensor | None = None
        self.reset()

    def reset(self, context=None):
        super().reset(context)
        self._cal_seek_steps = 0
        self._cached_pad = None
        self._cached_src_x = None
        self._cached_src_y = None

    def _try_decoupled_calibration(self, front: Tensor, left_wrist: Tensor, public: Tensor) -> bool:
        """Try locking calibration using independently cached wrist-pad & source-X/Y observations."""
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

        # Commit locked calibration directly into recurrent state!
        active = ~f["using_nominal"]
        st = self.state
        st["calibration_locked"] = torch.ones_like(st["calibration_locked"])
        st["calibration_active"] = active.to(st["calibration_active"])
        st["calibration_source_xy"] = fused_xy.to(st["calibration_source_xy"])
        st["calibration_wrist_rotation"] = pad["camera_from_eef"].reshape(1, 9).to(st["calibration_wrist_rotation"])
        st["calibration_wrist_origin"] = pad["camera_origin_eef"].to(st["calibration_wrist_origin"])
        st["calibration_wrist_focal"] = pad["focal_px"].to(st["calibration_wrist_focal"])
        st["calibration_front_h"] = f["homography_worldplane_to_image"].reshape(1, 9).to(st["calibration_front_h"])
        # Reset phase-0 observation age so scene perception runs fresh with locked calibration.
        st["age"] = torch.zeros_like(st["age"])
        st["blocked_age"] = torch.zeros_like(st["blocked_age"])
        st["box_count_streak"] = torch.zeros_like(st["box_count_streak"])
        st["known_boxes"] = torch.zeros_like(st["known_boxes"])
        return True

    @torch.inference_mode()
    def act(self, observation, task=""):
        # If calibration is not yet locked during initial observation, run active wrist seek.
        cal_locked = bool(self.state["calibration_locked"][0, 0].item() > 0.5)
        src_known = bool(self.state["source_geometry_known"][0, 0].item() > 0.5)
        if (not cal_locked) and (not src_known) and self._cal_seek_steps < 140:
            import numpy as np

            front = torch.as_tensor(np.asarray(observation["observation.images.front"]).copy(), device=self.device).permute(2, 0, 1)[None].float()
            left = torch.as_tensor(np.asarray(observation["observation.images.left_wrist"]).copy(), device=self.device).permute(2, 0, 1)[None].float()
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
                # Smoothly servo open gripper toward next active-calibration vantage point!
                wp_idx = min(self._cal_seek_steps // 22, len(_CAL_SEEK_WAYPOINTS) - 1)
                wp = torch.tensor(_CAL_SEEK_WAYPOINTS[wp_idx], device=self.device, dtype=torch.float32)[None]
                eef_pos = public[:, 32:35]
                eef_quat = public[:, 35:39]
                canon = self.actor.base.control.canonical[None].to(self.device)
                from .control import qerr_local

                err = wp - eef_pos
                dist = torch.linalg.vector_norm(err, dim=-1, keepdim=True).clamp_min(1e-8)
                dp = (0.55 * err) * torch.minimum(torch.ones_like(dist), 0.008 / dist) / 0.025
                drvec = qerr_local(eef_quat, canon)
                rdist = torch.linalg.vector_norm(drvec, dim=-1, keepdim=True).clamp_min(1e-8)
                dr = drvec * torch.minimum(torch.ones_like(rdist), 0.025 / rdist) / 0.10
                out = torch.zeros(14, device=self.device, dtype=torch.float32)
                out[:3] = dp[0]
                out[3:6] = dr[0]
                out[6] = 1.0  # fully open gripper for clear pad visibility
                out[13] = 1.0
                self._cal_seek_steps += 1
                self.forward_count += 1
                return out.clamp(-1.0, 1.0).detach().cpu().numpy().astype(np.float64)

        return super().act(observation, task)


def make_v23_policy():
    return V23Policy()
