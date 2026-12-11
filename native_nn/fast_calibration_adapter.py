"""Export-time compilation of the isolated RGB calibration adapter.

The expensive public-RGB estimator is traced once at export. A small scripted
module owns the runtime condition, so ``prim::If`` remains in the serialized
actor and a locked or disabled calibration never calls the estimator. No
Python observation-dependent branch is used during deployment.

This module deliberately does not modify the frozen v13 calibration readers.
Compile with one public observation matching the deployment shape and dtype.
The final actor embeds both estimator and cached rendering subgraphs; it does
not need this Python source or a separate estimator checkpoint at inference.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .vision_calibration_adapter import VisionCalibrationAdapter


_STATE_KEYS = (
    "calibration_locked",
    "calibration_active",
    "calibration_source_xy",
    "calibration_wrist_rotation",
    "calibration_wrist_origin",
    "calibration_wrist_focal",
    "calibration_front_h",
)


class _CandidateEstimator(nn.Module):
    """The original estimator and state update, without per-frame rendering."""

    def __init__(self, reference: VisionCalibrationAdapter):
        super().__init__()
        self.pad = reference.pad
        self.source = reference.source
        self.front = reference.front

    def forward(
        self, front_rgb: Tensor, left_rgb: Tensor, real_left_eef: Tensor,
        opening: Tensor, coarse_source_xy: Tensor, allow_update: Tensor,
        state: Dict[str, Tensor],
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        front_rgb = front_rgb.to(real_left_eef)
        left_rgb = left_rgb.to(real_left_eef)
        camera = self.pad(left_rgb, opening)
        source = self.source(
            left_rgb, real_left_eef, coarse_source_xy,
            camera["camera_from_eef"], camera["camera_origin_eef"],
            camera["focal_px"], camera["valid"],
        )
        front = self.front(
            front_rgb, coarse_source_xy, source["xy"], source["full_valid"],
        )
        ready = camera["valid"] & source["full_valid"] & front["valid"]
        take = allow_update.reshape(-1, 1).bool() & (state["calibration_locked"] < .5) & ready
        active_candidate = ready & ~front["using_nominal"]
        batch = front_rgb.shape[0]
        candidates = dict(
            calibration_source_xy=source["xy"],
            calibration_wrist_rotation=camera["camera_from_eef"].reshape(batch, 9),
            calibration_wrist_origin=camera["camera_origin_eef"],
            calibration_wrist_focal=camera["focal_px"],
            calibration_front_h=front["homography_worldplane_to_image"].reshape(batch, 9),
        )
        new_state = {
            key: torch.where(take, value.to(state[key]), state[key])
            for key, value in candidates.items()
        }
        new_state["calibration_locked"] = torch.maximum(
            state["calibration_locked"], take.to(state["calibration_locked"]),
        )
        new_state["calibration_active"] = torch.where(
            take, active_candidate.to(state["calibration_active"]), state["calibration_active"],
        )
        diagnostic = dict(
            accepted_this_step=take,
            candidate_evaluated=torch.ones_like(ready),
            candidate_ready=ready,
            candidate_active=active_candidate,
            candidate_wrist_valid=camera["valid"],
            candidate_source_valid=source["full_valid"],
            candidate_front_valid=front["valid"],
            candidate_front_nominal=front["using_nominal"],
            candidate_front_residual_px=front["reprojection_residual_px"],
            candidate_source_xy=source["xy"],
        )
        return diagnostic, new_state


class _CachedRenderer(nn.Module):
    """Small fixed-shape image warps and the virtual camera carrier."""

    def __init__(self, reference: VisionCalibrationAdapter):
        super().__init__()
        self.wrist = reference.wrist
        self.register_buffer("front_plane_queries", reference.front_plane_queries.detach().clone())

    def forward(
        self, front_rgb: Tensor, left_rgb: Tensor, real_left_eef: Tensor,
        coarse_source_xy: Tensor, state: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        front_rgb = front_rgb.to(real_left_eef)
        left_rgb = left_rgb.to(real_left_eef)
        active = state["calibration_active"] > .5
        known = state["calibration_locked"] > .5
        batch = front_rgb.shape[0]
        homography = state["calibration_front_h"].reshape(batch, 3, 3).to(front_rgb)
        projected = torch.einsum("bij,hwj->bhwi", homography, self.front_plane_queries.to(front_rgb))
        denominator = projected[..., 2:]
        denominator = torch.where(
            denominator.abs() > 1e-8, denominator, torch.ones_like(denominator) * 1e-8,
        )
        grid = projected[..., :2] / denominator
        warped = F.grid_sample(front_rgb, grid, align_corners=True, padding_mode="zeros")
        wrist = self.wrist(
            left_rgb, real_left_eef,
            state["calibration_wrist_rotation"].reshape(batch, 3, 3),
            state["calibration_wrist_origin"], state["calibration_wrist_focal"],
        )
        return dict(
            front_rgb=torch.where(active[..., None, None], warped, front_rgb),
            left_rgb=torch.where(known[..., None, None], wrist["rgb"], left_rgb),
            left_camera_eef=torch.where(known, wrist["virtual_eef"], real_left_eef),
            source_xy_override=torch.where(active, state["calibration_source_xy"], coarse_source_xy),
            source_override_valid=active,
            active=active, known=known, unknown=~known,
            wrist_active=known & ~wrist["using_nominal"],
            front_pixel_valid=(grid.abs().amax(-1) <= 1.),
            metric_certified=torch.zeros_like(active),
        )


class _ConditionalCalibrationEngine(nn.Module):
    """Script this class; tracing its condition would specialize the branch."""

    def __init__(self, estimator, renderer):
        super().__init__()
        self.estimator = estimator
        self.renderer = renderer

    def forward(
        self, front_rgb: Tensor, left_rgb: Tensor, real_left_eef: Tensor,
        opening: Tensor, coarse_source_xy: Tensor, allow_update: Tensor,
        state: Dict[str, Tensor],
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        eligible = (allow_update.reshape(-1, 1) != 0) & (state["calibration_locked"] < .5)
        if bool(torch.any(eligible)):
            diagnostic, new_state = self.estimator(
                front_rgb, left_rgb, real_left_eef, opening,
                coarse_source_xy, allow_update, state,
            )
        else:
            # This graph branch uses cached tensors only. Candidate diagnostic
            # validity is explicitly false because no new estimate was made.
            zero = torch.zeros_like(state["calibration_locked"], dtype=torch.bool)
            diagnostic = {
                "accepted_this_step": zero,
                "candidate_evaluated": zero,
                "candidate_ready": zero,
                "candidate_active": zero,
                "candidate_wrist_valid": zero,
                "candidate_source_valid": zero,
                "candidate_front_valid": zero,
                "candidate_front_nominal": zero,
                "candidate_front_residual_px": torch.zeros_like(state["calibration_locked"]),
                "candidate_source_xy": state["calibration_source_xy"],
            }
            new_state = {
                "calibration_locked": state["calibration_locked"],
                "calibration_active": state["calibration_active"],
                "calibration_source_xy": state["calibration_source_xy"],
                "calibration_wrist_rotation": state["calibration_wrist_rotation"],
                "calibration_wrist_origin": state["calibration_wrist_origin"],
                "calibration_wrist_focal": state["calibration_wrist_focal"],
                "calibration_front_h": state["calibration_front_h"],
            }
        outputs = self.renderer(front_rgb, left_rgb, real_left_eef, coarse_source_xy, new_state)
        for key, value in diagnostic.items():
            outputs[key] = value
        return outputs, new_state


class FastVisionCalibrationAdapter(nn.Module):
    """A compiled engine plus the same fixed reset-template interface.

    Use ``compile_fast_calibration_adapter`` to construct this module during
    export. The Python reset method only clones fixed buffers. Forward has no
    Python condition, and an enclosing actor trace retains the scripted If.
    """

    def __init__(self, engine, reset: Dict[str, Tensor]):
        super().__init__()
        self.engine = engine
        for key in _STATE_KEYS:
            self.register_buffer("reset_" + key, reset[key].detach().clone())

    def initial_state(self, batch_size: int = 1, device=None, dtype=torch.float32):
        return {
            key: getattr(self, "reset_" + key).to(device=device, dtype=dtype).expand(batch_size, -1).clone()
            for key in _STATE_KEYS
        }

    def forward(self, front_rgb, left_rgb, real_left_eef, opening, coarse_source_xy, allow_update, state):
        return self.engine(front_rgb, left_rgb, real_left_eef, opening, coarse_source_xy, allow_update, state)


def compile_fast_calibration_adapter(reference: VisionCalibrationAdapter, public_example) -> FastVisionCalibrationAdapter:
    """Compile both branches without making an observation-dependent choice.

    ``public_example`` is the original adapter's seven-element forward tuple,
    including an initial calibration state (additional actor state is allowed).
    Build once before the enclosing actor trace. Use the same float dtype,
    image shape, batch size and device as that export, and disable JIT optimized
    execution during validation and deployment as for the existing actor.
    """
    front_rgb, left_rgb, real_left_eef, opening, coarse_source_xy, allow_update, state = public_example
    reference.eval()
    with torch.inference_mode(), torch.jit.optimized_execution(False):
        estimator = torch.jit.trace(
            _CandidateEstimator(reference).eval(), public_example, check_trace=False, strict=False,
        )
        renderer = torch.jit.trace(
            _CachedRenderer(reference).eval(),
            (front_rgb, left_rgb, real_left_eef, coarse_source_xy, state),
            check_trace=False, strict=False,
        )
        engine = torch.jit.script(_ConditionalCalibrationEngine(estimator, renderer).eval())
    reset = reference.initial_state(batch_size=1, device=real_left_eef.device, dtype=real_left_eef.dtype)
    return FastVisionCalibrationAdapter(engine, reset).eval()
