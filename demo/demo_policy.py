"""Demo-only public-observation policy helpers.

Leaves ``native_nn/`` 100% untouched and frozen:
- ``make_v27_policy()`` is the exact unmodified course-v1 policy (558/560 blind CLI).
- ``DemoFreeDragV27Policy(V27Policy)`` is an opt-in Demo wrapper that uses ONLY the exact
  same public RGB observations (front + left_wrist + proprioception, ZERO simulator
  state/ground truth), adding:
  1. Full-tabletop coarse-to-fine front-RGB box detection (continuous yaw [-85, +85] deg).
  2. Wide vs narrow source-layout robustness even with missing outer columns & shifted source.
  3. Adaptive close-in grasp pitch (prevents elbow J4 saturation on left-shifted targets).
  4. Universal non-contiguous target prefill & multi-interval free-gap planner (fills ANY
     arbitrary scattered prefill pattern — below, between, or above prefilled cookies!).
  5. Phase-aware High-Speed Hardware Ablation controller (1x Official / 2x Turbo / 3x Industrial):
     100% official cookie contact physics untouched; scales free-space travel with critically
     damped zero-overshoot braking while preserving gentle precision contact in descend/close/place.
"""
from __future__ import annotations

import math
from itertools import product
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .slot_reader import initial_slots
from native_nn.control import PHASES, bit, gate, normalized, qconj, qmul, qrotate
from native_nn.v27_fast_actor import _qerr_local_scalar, _qmul_np, _qrot_np, patch_fast_silhouette
from native_nn.v27_policy import _MOTION_PHASES, V27Policy, make_v27_policy
from native_nn.vision import (
    CAMERA_POSITION,
    FOVY,
    SIZE,
    SOURCE_HALF,
    TARGET_BODY_Z,
    TARGET_PITCH,
    TARGET_RIM_Z,
    WALL_HALF,
    _hull_indices,
    _normalized_grid,
    _target_outline_local,
    camera_rotation_np,
    project_np,
)

_CAM_ROT_NP = camera_rotation_np()
_CAM_FOCAL = SIZE / (2.0 * math.tan(math.radians(FOVY / 2.0)))
_CAM_F_NP = np.array([_CAM_FOCAL, -_CAM_FOCAL], dtype=np.float64)
_HALF_SIZE_M1 = (SIZE - 1) / 2.0


def _project_np_fast(points: np.ndarray) -> np.ndarray:
    local = (np.asarray(points) - CAMERA_POSITION) @ _CAM_ROT_NP
    return _HALF_SIZE_M1 + local[..., :2] * _CAM_F_NP / (-local[..., 2:3])


def _wide_source_bank():
    """Precompute coarse 4mm-step front-RGB edge bank covering [0.105..0.225] x [0.265..0.365]."""
    source_local, source_tangent, _ = _target_outline_local(SOURCE_HALF, 0.0, (0.165, 0.315))
    xs = np.arange(0.105, 0.2251, 0.004)
    ys = np.arange(0.265, 0.3651, 0.004)
    centers = np.array(list(product(xs, ys)), dtype=np.float64)
    points = source_local[None] + np.concatenate(
        [centers, np.full((len(centers), 1), 0.750)], axis=-1
    )[:, None]
    pix = project_np(points)
    direction = project_np(points + 0.01 * source_tangent[None]) - pix
    direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-8)
    normal = direction[..., [1, 0]] * [-1.0, 1.0]
    uv = pix[:, None] + np.array([0.75, 1.75, -0.75, -1.75])[None, :, None, None] * normal[:, None]
    return (
        torch.tensor(centers, dtype=torch.float32),
        torch.tensor(_normalized_grid(uv.reshape(len(centers), -1, 2)), dtype=torch.float32),
    )


def _wide_target_coarse_bank():
    """Precompute fast 12mm / 10deg coarse front-RGB target edge bank over the full reachable tabletop."""
    shapes = (
        (0.035, 5.0, TARGET_PITCH),
        (0.0508333333333333, 10.0, TARGET_PITCH),
        (0.040, 5.0, 0.012),
        (0.070, 10.0, 0.012),
    )
    xs = np.arange(-0.045, 0.1551, 0.012)
    ys = np.arange(0.005, 0.1851, 0.012)
    yaws_deg = np.arange(-85.0, 85.1, 10.0)
    xy_grid = np.array(list(product(xs, ys)), dtype=np.float64)

    poses_list = []
    grids_list = []
    offsets = np.array([0.75, 1.75, -0.75, -1.75], dtype=np.float64)[None, :, None, None]

    for hy, rows, pitch in shapes:
        for yaw_deg in yaws_deg:
            yaw = math.radians(float(yaw_deg))
            local, local_tangent, _ = _target_outline_local((0.063, hy), yaw, (0.06, 0.10), count=16)
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rot_local = local @ rot.T
            rot_tang = 0.01 * (local_tangent @ rot.T)

            base = np.concatenate(
                [xy_grid, np.full((len(xy_grid), 1), TARGET_BODY_Z)], axis=-1
            )[:, None, :]
            world = base + rot_local[None, :, :]
            pix = project_np(world)
            pix2 = project_np(world + rot_tang[None, :, :])
            direction = pix2 - pix
            direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-8)
            normal = direction[..., [1, 0]] * [-1.0, 1.0]
            uv = pix[:, None, :, :] + offsets * normal[:, None, :, :]
            grid = _normalized_grid(uv.reshape(len(xy_grid), -1, 2))

            pose_arr = np.empty((len(xy_grid), 7), dtype=np.float32)
            pose_arr[:, 0:2] = xy_grid
            pose_arr[:, 2] = yaw
            pose_arr[:, 3] = 0.063
            pose_arr[:, 4] = hy
            pose_arr[:, 5] = rows
            pose_arr[:, 6] = pitch
            poses_list.append(pose_arr)
            grids_list.append(grid)

    poses = torch.from_numpy(np.concatenate(poses_list, axis=0))
    grids = torch.from_numpy(np.concatenate(grids_list, axis=0))
    return poses, grids


_WIDE_SOURCE_CACHE: tuple[Tensor, Tensor] | None = None
_WIDE_TARGET_CACHE: tuple[Tensor, Tensor] | None = None


def _get_wide_banks():
    global _WIDE_SOURCE_CACHE, _WIDE_TARGET_CACHE
    if _WIDE_SOURCE_CACHE is None:
        _WIDE_SOURCE_CACHE = _wide_source_bank()
    if _WIDE_TARGET_CACHE is None:
        _WIDE_TARGET_CACHE = _wide_target_coarse_bank()
    return _WIDE_SOURCE_CACHE, _WIDE_TARGET_CACHE


def _rim_strip_score(rim: Tensor, cx, cy, yaw, x, y) -> np.ndarray:
    """Mean brightness of the two gray rim strips, with contrast against their flanks."""
    c, s = np.cos(yaw), np.sin(yaw)
    wx, wy = cx + c * x - s * y, cy + s * x + c * y
    uv = _project_np_fast(np.stack((wx, wy, np.full_like(wx, TARGET_RIM_Z)), axis=-1))
    grid = torch.from_numpy(_normalized_grid(uv)).reshape(1, 1, -1, 2).to(rim)
    samples = F.grid_sample(rim, grid, align_corners=True).detach().cpu().numpy().reshape(wx.shape)

    # Edge-of-frame samples and outside the front-camera warp are black; exclude black padding
    # so partially visible trays are never shortened.
    def visible_mean(values):
        valid = values >= 5.0
        count = valid.sum(axis=(-1, -2)).clip(min=1)
        return np.where(valid, values, 0.0).sum(axis=(-1, -2)) / count

    strip = visible_mean(samples[..., :3, :])
    flanks = visible_mean(samples[..., 3:, :])
    return (strip - 0.35 * flanks).mean(axis=-1)


def _rim_probes():
    along = np.linspace(-0.83, 0.83, 17)
    offsets = np.array([-0.003, 0.0, 0.003, 0.009, -0.009])[:, None]
    sides = np.array([-1.0, 1.0])[:, None, None]
    return along, offsets, sides


def _fit_prefill_rim(front: Tensor, box: Tensor, shapes) -> Tensor:
    """Refine a partly filled tray from its gray top rim, independent of cookie color."""
    rim = front.amin(1, keepdim=True)
    along, offsets, sides = _rim_probes()
    hx = float(box[3].item())

    def search(pose, half_lengths, y_shifts, angles, x_shifts):
        cx, cy, angle = pose
        yaw = (angles + angle)[:, None, None, None, None, None]
        hy = half_lengths[:, None, None, None, None]
        ly = y_shifts[:, None, None, None] + sides * (hy + offsets)
        y_score = _rim_strip_score(rim, cx, cy, yaw, along * hx, ly)
        best_y = y_score.argmax(-1)
        dy = y_shifts[best_y][..., None, None, None, None]
        lx = x_shifts[:, None, None, None] + sides * (hx + offsets)
        x_score = _rim_strip_score(rim, cx, cy, yaw, lx, dy + hy * along)
        score = y_score.max(-1) + x_score.max(-1) - x_score.max(axis=(0, -1))[None]
        i, j = np.unravel_index(score.argmax(), score.shape)
        x, y = x_shifts[x_score[i, j].argmax()], y_shifts[best_y[i, j]]
        a = float(angle + angles[i])
        while a > 0.5 * math.pi:
            a -= math.pi
        while a < -0.5 * math.pi:
            a += math.pi
        c, s = math.cos(a), math.sin(a)
        return (cx + c * x - s * y, cy + s * x + c * y, a), j

    initial = box[:3].detach().cpu().numpy().astype(np.float64)
    candidates = [shape for shape in shapes if abs(shape[0] - float(box[4].item())) < 0.020]
    lengths = np.array([shape[0] for shape in candidates])
    coarse, j = search(
        initial,
        lengths,
        np.arange(-12, 13) * 0.002,
        np.deg2rad(np.arange(-4, 5, 2)),
        np.arange(-3, 4) * 0.002,
    )
    fine_grid = np.arange(-4, 5) * 0.0005
    fine, _ = search(
        coarse,
        lengths[j : j + 1],
        fine_grid,
        np.deg2rad(np.arange(-4, 5) * 0.5),
        fine_grid,
    )
    return box.new_tensor((*fine, hx, *candidates[j]))


def _rim_motion_visible(front: Tensor, box: Tensor, proposed: Tensor) -> bool:
    """Confirm the gray tray rim itself moved before updating a tracked prefilled tray."""
    rim = front.amin(1, keepdim=True)
    along, offsets, sides = _rim_probes()
    cx, cy, yaw = torch.stack((box[:3], proposed)).detach().cpu().numpy().T[:, :, None, None, None]
    hx, hy = float(box[3].item()), float(box[4].item())
    score = _rim_strip_score(rim, cx, cy, yaw, hx * along, sides * (hy + offsets))
    score += _rim_strip_score(rim, cx, cy, yaw, sides * (hx + offsets), hy * along)
    return bool(score[1] > score[0] + 1.0)


def _analyze_column_profile(
    prof_1d: np.ndarray,
    y_grid: np.ndarray,
    inner_hy: float,
    rows: int,
    *,
    vis: Any = None,
    front_t: Tensor | None = None,
    target_pose: np.ndarray | None = None,
    col_idx: int = 0,
    nominal_occ: float = 0.0,
    cal_active: bool = False,
) -> dict[str, Any]:
    """Analyze a single target column's 1D public-RGB profile into exact physical clusters & free intervals."""
    in_mask = np.abs(y_grid) < inner_hy
    idx_in = np.flatnonzero(in_mask)
    if len(idx_in) == 0:
        return {
            "clusters": [],
            "est_count": 0,
            "is_scattered": False,
            "free_intervals": [(-inner_hy + 0.0012, inner_hy - 0.0012)],
        }

    # Determine camera-local Y projection so we know both direction AND exact parallax fraction
    # (at yaw=0 deg, cam_y_frac ~ +0.96 -> 2.3mm bias; at yaw=+/-80 deg, cam_y_frac ~ 0.15 -> 0.35mm bias!)
    away_pos = True
    cam_y_frac = 1.0
    if vis is not None and target_pose is not None:
        cam = vis.camera.detach().cpu().numpy()
        dcx = float(cam[0]) - float(target_pose[0])
        dcy = float(cam[1]) - float(target_pose[1])
        yaw = float(target_pose[2])
        cam_local_y = -math.sin(yaw) * dcx + math.cos(yaw) * dcy
        cam_horiz = max(0.10, math.hypot(dcx, dcy))
        cam_y_frac = max(-1.0, min(1.0, -cam_local_y / cam_horiz))
        away_pos = cam_local_y < 0.0

    # Step 1: Raw multi-height occupied runs (eliminates cross-column ghosting cleanly)
    occ = (prof_1d > 0.24) & in_mask
    raw_runs: list[tuple[float, float]] = []
    in_run = False
    start_y = 0.0
    for i in idx_in:
        if occ[i] and not in_run:
            in_run = True
            start_y = float(y_grid[i]) - 0.00025
        elif (not occ[i]) and in_run:
            in_run = False
            raw_runs.append((start_y, float(y_grid[i - 1]) + 0.00025))
    if in_run:
        raw_runs.append((start_y, float(y_grid[idx_in[-1]]) + 0.00025))

    runs: list[tuple[float, float]] = []
    for lo, hi in raw_runs:
        if runs and (lo - runs[-1][1]) <= 0.0015:
            runs[-1] = (runs[-1][0], hi)
        else:
            runs.append((lo, hi))
    # Drop < 1.5mm specks and faint wall-shadow artifacts (real cookies peak >= 0.52 in prof_1d)
    filtered_runs: list[tuple[float, float]] = []
    for lo, hi in runs:
        if (hi - lo) < 0.0015:
            continue
        rm = (y_grid >= lo) & (y_grid <= hi)
        if rm.any() and float(prof_1d[rm].max()) >= 0.52:
            filtered_runs.append((lo, hi))
    runs = filtered_runs

    # Shadow-immune fallback (e.g., dark cocoa cookies under advanced/rotated DR where bottom z=0.768m
    # sits in deep tray-wall shadow and wipes out _target_columns's amin_z profile):
    # sample the upper half of upright cookies cleanly above the floor shadow (ONLY when runs is empty!).
    used_upper_fallback = False
    if (
        not runs
        and vis is not None
        and front_t is not None
        and target_pose is not None
    ):
        xs_u = np.array([-0.014, -0.007, 0.0, 0.007, 0.014], dtype=np.float32) + (-0.028 if col_idx == 0 else 0.028)
        ly_u = np.broadcast_to(y_grid[:, None].astype(np.float32), (len(y_grid), len(xs_u)))
        lx_u = np.broadcast_to(xs_u[None, :], (len(y_grid), len(xs_u)))
        yaw_u = float(target_pose[2])
        cc_u, ss_u = math.cos(yaw_u), math.sin(yaw_u)
        wx_u = float(target_pose[0]) + cc_u * lx_u - ss_u * ly_u
        wy_u = float(target_pose[1]) + ss_u * lx_u + cc_u * ly_u
        with torch.no_grad():
            ck_u = getattr(vis, "_last_front_cookie_ref", None)
            if ck_u is None or ck_u.shape[-2:] != front_t.shape[-2:]:
                _, ck_u = vis.features(front_t)
            profs_u = []
            # 3D vertical space carving: intersecting two Z planes 12mm apart cancels side-face projection aprons.
            z_levels_u = (0.760, 0.772) if cal_active else (0.768, 0.7805)
            for zu in z_levels_u:
                pts_u = torch.from_numpy(
                    np.stack((wx_u, wy_u, np.full_like(wx_u, zu)), axis=-1)
                ).to(device=front_t.device, dtype=front_t.dtype)[None]
                profs_u.append(vis.sample(ck_u, pts_u)[0].mean(-1).detach().cpu().numpy())
            upper_prof = np.minimum(profs_u[0], profs_u[1])
        occ_u = (upper_prof > 0.35) & in_mask
        raw_u: list[tuple[float, float]] = []
        in_r_u = False
        st_u = 0.0
        for i in idx_in:
            if occ_u[i] and not in_r_u:
                in_r_u, st_u = True, float(y_grid[i]) - 0.00025
            elif (not occ_u[i]) and in_r_u:
                in_r_u = False
                raw_u.append((st_u, float(y_grid[i - 1]) + 0.00025))
        if in_r_u:
            raw_u.append((st_u, float(y_grid[idx_in[-1]]) + 0.00025))
        merged_u: list[tuple[float, float]] = []
        for lo, hi in raw_u:
            if merged_u and (lo - merged_u[-1][1]) <= 0.0015:
                merged_u[-1] = (merged_u[-1][0], hi)
            else:
                merged_u.append((lo, hi))
        for lo, hi in merged_u:
            if (hi - lo) < 0.0020:
                continue
            rm = (y_grid >= lo) & (y_grid <= hi)
            if rm.any() and float(upper_prof[rm].max()) >= 0.55:
                runs.append((lo, hi))
        if runs:
            used_upper_fallback = True

    # Step 2: If any run is >= 8.5mm wide, inspect top-plane (z=0.7805m) luminance to reject
    # vertical side-face occlusion aprons and split gapped cookies cleanly across all flavors & yaws!
    top_lum: np.ndarray | None = None
    top_ck: np.ndarray | None = None
    if (
        any((hi - lo) >= 0.0085 for lo, hi in runs)
        and vis is not None
        and front_t is not None
        and target_pose is not None
    ):
        xs = np.array([-0.016, -0.008, 0.0, 0.008, 0.016], dtype=np.float32) + (-0.028 if col_idx == 0 else 0.028)
        ly = np.broadcast_to(y_grid[:, None].astype(np.float32), (len(y_grid), len(xs)))
        lx = np.broadcast_to(xs[None, :], (len(y_grid), len(xs)))
        yaw = float(target_pose[2])
        cc, ss = math.cos(yaw), math.sin(yaw)
        wx = float(target_pose[0]) + cc * lx - ss * ly
        wy = float(target_pose[1]) + ss * lx + cc * ly
        wz = np.full_like(wx, 0.7805)
        pts = torch.from_numpy(np.stack((wx, wy, wz), axis=-1)).to(device=front_t.device, dtype=front_t.dtype)[None]
        with torch.no_grad():
            _, cookie_m = vis.features(front_t)
            top_ck = vis.sample(cookie_m, pts)[0].mean(-1).detach().cpu().numpy()
            lum_map = 0.299 * front_t[:, 0:1] + 0.587 * front_t[:, 1:2] + 0.114 * front_t[:, 2:3]
            top_lum = vis.sample(lum_map, pts)[0].mean(-1).detach().cpu().numpy()

    # Step 3: Reconstruct exact physical cookie footprints (expanding clipped away-from-camera edge)
    clusters: list[tuple[float, float]] = []
    est_count = 0
    for lo, hi in runs:
        w = hi - lo
        split_done = False
        if (not used_upper_fallback) and w >= 0.0085 and top_lum is not None and top_ck is not None:
            sub_m = (y_grid >= lo - 0.001) & (y_grid <= hi + 0.001) & (top_ck > 0.62)
            if int(sub_m.sum()) >= 4:
                peak_l = float(np.percentile(top_lum[sub_m], 95))
                bright = sub_m & (top_lum > 0.82 * peak_l)
                sub_raw: list[tuple[float, float]] = []
                inr2 = False
                s0 = 0.0
                for i in idx_in:
                    if bright[i] and not inr2:
                        inr2, s0 = True, float(y_grid[i]) - 0.00025
                    elif (not bright[i]) and inr2:
                        inr2 = False
                        sub_raw.append((s0, float(y_grid[i - 1]) + 0.00025))
                if inr2:
                    sub_raw.append((s0, float(y_grid[idx_in[-1]]) + 0.00025))
                sub_cl: list[tuple[float, float]] = []
                for slo, shi in sub_raw:
                    if sub_cl and (slo - sub_cl[-1][1]) <= 0.0018:
                        sub_cl[-1] = (sub_cl[-1][0], shi)
                    else:
                        sub_cl.append((slo, shi))
                sub_cl = [(slo, shi) for slo, shi in sub_cl if (shi - slo) >= 0.0022]
                if sub_cl:
                    # Top-plane bright bevel (>0.82*peak_l rejects dark front-face aprons on A01 S0).
                    # Scale cam_bias by true 3D camera local-Y projection (cam_y_frac), and use 7.8mm
                    # multi-cookie pitch divisor (prefill pitch is 6.33..8.5mm -> fixes I07 3-cookie overcount!).
                    cam_bias = 0.0024 * cam_y_frac
                    for slo, shi in sub_cl:
                        sw = shi - slo
                        sk = max(1, int(round((sw + 0.0008) / 0.0065)))
                        est_count += sk
                        tw = max(sw, sk * 0.00635)
                        if away_pos:
                            c_lo = slo + cam_bias
                            clusters.append((c_lo, c_lo + tw))
                        else:
                            c_hi = shi + cam_bias
                            clusters.append((c_hi - tw, c_hi))
                    split_done = True
        if not split_done:
            if used_upper_fallback:
                k = max(1, int(round((w - 0.0055) / 0.0076))) if w >= 0.0145 else 1
            else:
                k = max(1, int(round((w + 0.0006) / 0.0072)))
            est_count += k
            tw = k * 0.00635 if used_upper_fallback else max(w, k * 0.00635)
            if away_pos:
                clusters.append((lo, lo + tw))
            else:
                clusters.append((hi - tw, hi))

    est_count = min(int(rows), est_count)

    # Detect non-contiguous / scattered prefill (any >= 5.0mm gap between cookies OR >= 9.5mm below lowest)
    is_scattered = False
    if clusters:
        if (clusters[0][0] - (-inner_hy)) >= 0.0095:
            is_scattered = True
        for k in range(len(clusters) - 1):
            if (clusters[k + 1][0] - clusters[k][1]) >= 0.0050:
                is_scattered = True
                break

    # Build safe physical free intervals with 1.8mm cookie pad + 1.2mm wall pad
    wall_pad = 0.0012
    cookie_pad = 0.0018
    cur_lo = -inner_hy + wall_pad
    max_hi = inner_hy - wall_pad
    free_intervals: list[tuple[float, float]] = []
    for lo, hi in clusters:
        gap_hi = min(max_hi, lo - cookie_pad)
        if gap_hi - cur_lo >= 0.0055:
            free_intervals.append((cur_lo, gap_hi))
        cur_lo = max(cur_lo, hi + cookie_pad)
    if max_hi - cur_lo >= 0.0055:
        free_intervals.append((cur_lo, max_hi))

    return {
        "clusters": clusters,
        "est_count": est_count,
        "is_scattered": is_scattered,
        "free_intervals": free_intervals,
    }


class DemoFreeDragV27Policy(V27Policy):
    """V27Policy with full-tabletop RGB vision, universal multi-gap planning & 1x/2x/3x Turbo mode."""

    name = "course_v27_demo_freedrag"

    def __init__(self, device=None, *, hw_speed: float = 1.0, **kwargs):
        self._hw_speed: float = float(np.clip(float(hw_speed), 1.0, 3.0))
        self._scattered_cols: set[tuple[int, int]] = set()
        self._initial_prefill_clusters: dict[tuple[int, int], list[tuple[float, float]]] = {}
        self._placed_intervals: dict[tuple[int, int], list[tuple[float, float]]] = {}
        self._last_committed_count: np.ndarray = np.zeros((2, 2), dtype=np.float32)
        self._pending_placement: tuple[int, int, float, float] | None = None
        self._over_gap: bool = False
        self._rim_pair: bool = False
        self._angled_packet: bool = False
        self._over_gap_lifted: bool = False
        self._place_z_lift: float = 0.0
        self._split_outer: int | None = None
        self._front_jammed: bool = False
        self._previous_back_rows: Tensor | None = None
        self._last_front_256: Tensor | None = None
        self._track_prefill_rim: bool = False
        self._last_cookie_mask: Tensor | None = None
        self._prev_eef_turbo: np.ndarray | None = None
        self._decouple_place_q: bool = False
        self._all_cols_leaning: bool = False
        self._narrow_outward_sign: float = 0.0
        self._steep_col_active: bool = False
        self._inward_pair_descend: bool = False
        self._end_packet_active: bool = False
        self._end_packet_k: int = 0
        self._align_inner_group: bool = False
        self._end_inset: float = 0.002
        self._end_compression: float = 0.008
        super().__init__(device=device, **kwargs)
        self._install_wide_rgb_vision()
        self._install_adaptive_freedrag_pitch()
        self._install_universal_prefill_and_planner()
        self._install_control_guards()

    def reset(self, context=None):
        super().reset(context)
        self._scattered_cols.clear()
        self._initial_prefill_clusters.clear()
        self._placed_intervals.clear()
        self._last_committed_count = np.zeros((2, 2), dtype=np.float32)
        self._pending_placement = None
        self._over_gap = False
        self._rim_pair = False
        self._angled_packet = False
        self._over_gap_lifted = False
        self._place_z_lift = 0.0
        self._split_outer = None
        self._front_jammed = False
        self._previous_back_rows = None
        self._last_front_256 = None
        self._track_prefill_rim = False
        self._last_cookie_mask = None
        self._prev_eef_turbo = None
        self._decouple_place_q = False
        self._all_cols_leaning = False
        self._narrow_outward_sign = 0.0
        self._steep_col_active = False
        self._inward_pair_descend = False
        self._end_packet_active = False
        self._end_packet_k = 0
        self._align_inner_group = False
        self._end_inset = 0.002
        self._end_compression = 0.008
        if hasattr(self, "_fast_vision") and hasattr(self._fast_vision, "_tgt_local_cache"):
            self._fast_vision._tgt_local_cache.clear()

    def set_hw_speed(self, hw_speed: float) -> None:
        self._hw_speed = float(np.clip(float(hw_speed), 1.0, 3.0))

    # ------------------------------------------------------------------
    # 1. Adaptive close-in pitch (prevents elbow J4 saturation on -X targets)
    # ------------------------------------------------------------------
    def _install_adaptive_freedrag_pitch(self) -> None:
        rp = self.actor.base.control.reachable_pitch
        orig_forward = rp.forward

        adaptive_specs = (
            (0.0, 0.000, 0.010, 10.0),
            (-5.0, 0.000, 0.010, 10.0),
            (-10.0, 0.000, 0.010, 10.0),
            (-15.0, 0.000, 0.010, 10.0),
            (-20.0, 0.000, 0.010, 10.0),
            (-25.0, 0.000, 0.010, 10.0),
            (-30.0, 0.000, 0.010, 10.0),
            (-35.0, 0.000, 0.010, 10.0),
            (-40.0, 0.000, 0.012, 10.0),
            (-40.0, -0.012, 0.014, 15.0),
            (-42.0, -0.014, 0.016, 15.0),
            (-45.0, -0.015, 0.018, 15.0),
            (-48.0, -0.015, 0.019, 12.0),
            (-50.0, -0.015, 0.020, 10.0),
        )
        upper, forearm = 0.1216 + 0.1484, 0.084 + 0.1665
        ext = upper + forearm
        a_pitch = torch.tensor([s[0] for s in adaptive_specs], dtype=torch.float32, device=self.device)
        a_dx = torch.tensor([s[1] for s in adaptive_specs], dtype=torch.float32, device=self.device)
        a_dz = torch.tensor([s[2] for s in adaptive_specs], dtype=torch.float32, device=self.device)
        a_rmax = torch.tensor(
            [
                min(ext - 0.0025, math.sqrt(upper**2 + forearm**2 + 2 * upper * forearm * math.cos(math.radians(s[3]))))
                for s in adaptive_specs
            ],
            dtype=torch.float32,
            device=self.device,
        )

        def _adaptive_forward(source_center, source_col, target_center, target_yaw):
            self._decouple_place_q = False
            out = orig_forward(source_center, source_col, target_center, target_yaw)
            sc = source_center
            tc = target_center
            ty = target_yaw.to(sc)
            shoulder = rp.shoulder.to(sc)
            tgt_xy_r = torch.linalg.vector_norm(tc[:, :2] - shoulder[:2], dim=-1, keepdim=True)
            need_rescue = (
                (out["valid"] < 0.5)
                | ((tgt_xy_r < 0.45) & (out["pitch_deg"] < -15.0))
                | ((tgt_xy_r < 0.39) & (out["pitch_deg"] < -1.0))
                | ((tc[:, :1] < 0.032) & (out["pitch_deg"] < -22.0))
                | (tc[:, :1] < -0.020)
                | (tc[:, 1:2] < 0.030)
            )
            if not bool(need_rescue.any().item()):
                return out

            B = sc.shape[0]
            pitch_deg = a_pitch[None, :].to(sc).expand(B, -1)
            angle = pitch_deg * (math.pi / 180.0)
            sin_a, cos_a = angle.sin(), angle.cos()
            abs_sin = sin_a.abs()
            dx = a_dx[None, :].to(sc).expand(B, -1)
            dz = a_dz[None, :].to(sc).expand(B, -1)
            zero = torch.zeros_like(sin_a)
            cy_t, sy_t = ty.cos(), ty.sin()

            src_pad_z = sc[:, None, 2] + dz
            tgt_pad_z = tc[:, None, 2] + dz + 0.002
            z_base_src = src_pad_z + rp.base_above_pad * cos_a - rp.base_radius * abs_sin
            z_base_tgt = tgt_pad_z + rp.base_above_pad * cos_a - rp.base_radius * abs_sin
            z_pad_bot_src = src_pad_z - 0.01675 * cos_a - 0.010 * abs_sin
            cad_ok = (
                (z_base_src >= rp.source_rim_min_z)
                & (z_base_tgt >= rp.target_top_min_z)
                & (z_pad_bot_src >= rp.floor_pad_min_z)
            )

            p2w = rp.packet_to_wrist.to(sc)
            source_wrist = sc[:, None, :] + torch.stack((dx + p2w * sin_a, zero, dz + p2w * cos_a), -1)
            radial_t = dx + p2w * sin_a
            target_wrist = tc[:, None, :] + torch.stack(
                (radial_t * cy_t, radial_t * sy_t, dz + 0.002 + p2w * cos_a), -1
            )
            source_rel = source_wrist - shoulder
            target_rel = target_wrist - shoulder
            sh = rp.source_heights.to(sc)
            th = rp.target_heights.to(sc)
            s_delta = torch.stack((torch.zeros_like(sh), torch.zeros_like(sh), sh), -1)
            t_delta = torch.stack((torch.zeros_like(th), torch.zeros_like(th), th), -1)
            s_rad = torch.linalg.vector_norm(source_rel[:, :, None, :] + s_delta[None, None, :, :], dim=-1)
            t_rad = torch.linalg.vector_norm(target_rel[:, :, None, :] + t_delta[None, None, :, :], dim=-1)
            s_min = rp._vertical_min_radius(source_rel, 0.082)
            t45_min = rp._vertical_min_radius(target_rel, 0.045)
            t82_min = rp._vertical_min_radius(target_rel, 0.082)

            rmax = a_rmax[None, :].to(sc)
            rmin = rp.radius_min.to(sc)
            s_ok = (s_rad.amax(-1) <= rmax) & (s_min >= rmin)
            # On Col 2/3, never pick shallower than -15 deg when near max reach (prevents E09 -5 deg stretch)
            far_col_guard = (source_col.to(sc) < 1.5) | (s_rad.amax(-1) <= 0.505) | (pitch_deg <= -15.0)
            s_ok = s_ok & far_col_guard
            t45_ok = (t_rad[:, :, :2].amax(-1) <= rmax) & (t45_min >= rmin)
            t82_ok = (t_rad.amax(-1) <= rmax) & (t82_min >= rmin)

            wrist_x_ok = (pitch_deg >= -22.0) | (target_rel[..., 0] >= 0.268)
            cand_ok = s_ok & t45_ok & cad_ok & wrist_x_ok
            has_ok = cand_ok.any(-1, keepdim=True)
            decoupled = False
            if not bool(has_ok.all().item()):
                # Disjoint source/target pitch workspace (e.g., Col 3 far-right -> target far-left):
                # pick at mildest reachable source pitch (-25..-40 deg), and relax place_q to 0 deg!
                src_only = s_ok & cad_ok
                if bool(src_only.any().item()) and B == 1:
                    cand_ok = src_only
                    has_ok = cand_ok.any(-1, keepdim=True)
                    decoupled = True
                else:
                    cand_ok = torch.where(has_ok, cand_ok, s_ok & t45_ok & cad_ok)
                    has_ok = cand_ok.any(-1, keepdim=True)
            use = need_rescue & has_ok
            if not bool(use.any().item()):
                return out

            idx = cand_ok.to(sc.dtype).argmax(-1, keepdim=True)
            c, s = (angle / 2.0).cos(), (angle / 2.0).sin()
            qpick_all = torch.stack(((c - s) / 2.0, -(c + s) / 2.0, (c + s) / 2.0, -(c - s) / 2.0), -1)
            cy, sy = (ty / 2.0).cos(), (ty / 2.0).sin()
            w, x, y, z = qpick_all.unbind(-1)
            qplace_all = torch.stack((cy * w - sy * z, cy * x - sy * y, cy * y + sy * x, cy * z + sy * w), -1)
            pinch_all = torch.stack((dx, zero, dz), -1)

            qpick_new = rp._gather(qpick_all, idx)
            qplace_new = rp._gather(qplace_all, idx)
            pinch_new = rp._gather(pinch_all, idx)
            pitch_new = pitch_deg.gather(1, idx)
            if decoupled:
                self._decouple_place_q = True
                lower_new = torch.zeros_like(pitch_new)
            else:
                lower_new = (~t82_ok.gather(1, idx)).to(sc.dtype)
            toff_new = torch.where(lower_new > 0.5, torch.full_like(pitch_new, 0.045), torch.full_like(pitch_new, 0.082))

            out = dict(out)
            out["qpick"] = torch.where(use, qpick_new, out["qpick"])
            out["qplace"] = torch.where(use, qplace_new, out["qplace"])
            out["pinch_offset"] = torch.where(use, pinch_new, out["pinch_offset"])
            out["pitch_deg"] = torch.where(use, pitch_new, out["pitch_deg"])
            out["valid"] = torch.where(use, torch.ones_like(out["valid"]), out["valid"])
            out["candidate_index"] = torch.where(
                use, torch.ones_like(out["candidate_index"]), out["candidate_index"]
            )
            out["needs_lower_transport"] = torch.where(use, lower_new, out["needs_lower_transport"])
            out["transport_offset"] = torch.where(use, toff_new, out["transport_offset"])
            return out

        rp.forward = _adaptive_forward

    # ------------------------------------------------------------------
    # 2. Universal Non-Contiguous Target Prefill & Multi-Interval Planner
    # ------------------------------------------------------------------
    def _install_universal_prefill_and_planner(self) -> None:
        ctrl = self.actor.base.control
        prefill_mod = ctrl.initial_inventory
        orig_prefill = prefill_mod.forward
        planner = ctrl.planner
        orig_planner = planner.forward
        rp = ctrl.reachable_pitch
        fail_tracker = self._fail_tracker
        scattered_cols = self._scattered_cols

        def _universal_prefill(p: dict[str, Tensor]) -> dict[str, Tensor]:
            res = orig_prefill(p)
            # Only detect initial prefill topology BEFORE the robot places any cookies!
            # Otherwise spaced singles placed by the robot (e.g. E08) get misclassified mid-episode as scattered prefill.
            if (
                float(self.state["initial_target_known"][0, 0].item()) > 0.5
                or "target_column_profile" not in p
                or p["target_column_profile"].shape[0] != 1
            ):
                return res
            # Refresh prefill topology cleanly on every pre-lock frame (steps 0..3) so stale
            # uncalibrated step-0 estimates under advanced DR are overwritten once homography activates!
            scattered_cols.clear()
            self._initial_prefill_clusters.clear()
            prof_all = p["target_column_profile"][0].detach().cpu().numpy()  # [2, 2, 261]
            y_grid = p["target_column_profile_y"][0].detach().cpu().numpy()  # [261]
            tvalid = p["target_valid"][0].detach().cpu().numpy()
            trows = p["target_rows"][0].detach().cpu().numpy()
            thalf = p["target_half_size"][0].detach().cpu().numpy()
            tpose = p["target_pose"][0].detach().cpu().numpy()
            vis = self.actor.base.vision
            front_t = self._last_front_256

            # Read per-slot occupancy directly from the rectified empty-hand public front RGB
            # whenever gray-rim localization locked a prefilled single tray.
            if self._track_prefill_rim and front_t is not None and float(tvalid.sum()) == 1.0:
                rows = int(round(float(trows[0])))
                prob = initial_slots(front_t, tpose[0], rows)
                occupied = prob > 0.5
                if occupied.any() and not occupied.all():
                    count = res["count"].clone()
                    mask = res["mask"].clone()
                    for col, slots in enumerate(occupied):
                        ids = np.flatnonzero(slots)
                        n = len(ids)
                        count[0, 0, col] = float(n)
                        mask[0, 0, col].zero_()
                        mask[0, 0, col, :n] = 1.0
                        if n:
                            centers = (ids - (rows - 1) / 2.0) * 0.0085
                            self._initial_prefill_clusters[(0, col)] = [
                                (float(y - 0.019 / 6.0), float(y + 0.019 / 6.0)) for y in centers
                            ]
                            if ids[-1] >= n:
                                scattered_cols.add((0, col))
                    return {**res, "mask": mask, "count": count}

            count_new = res["count"].clone()
            mask_new = res["mask"].clone()
            changed = False

            tocc_np = p["target_occupancy"][0].detach().cpu().numpy() if "target_occupancy" in p else None
            cal_act = float(self.state["calibration_active"][0, 0].item()) > 0.5
            for b in range(2):
                if float(tvalid[b]) <= 0.5:
                    continue
                rows_b = int(round(float(trows[b])))
                inner_hy = float(thalf[b, 1]) - 0.006
                for c in range(2):
                    nom_c = float(tocc_np[b, c].sum()) if tocc_np is not None else 0.0
                    ana = _analyze_column_profile(
                        prof_all[b, c],
                        y_grid,
                        inner_hy,
                        rows_b,
                        vis=vis,
                        front_t=front_t,
                        target_pose=tpose[b],
                        col_idx=c,
                        nominal_occ=nom_c,
                        cal_active=cal_act,
                    )
                    if ana["is_scattered"]:
                        scattered_cols.add((b, c))
                        if ana["clusters"]:
                            self._initial_prefill_clusters[(b, c)] = list(ana["clusters"])
                        true_cnt = min(rows_b, max(1, ana["est_count"]))
                        count_new[0, b, c] = float(true_cnt)
                        mask_new[0, b, c, :] = 0.0
                        mask_new[0, b, c, :true_cnt] = 1.0
                        changed = True
            if not changed:
                return res
            out = dict(res)
            out["count"] = count_new
            out["mask"] = mask_new
            return out

        prefill_mod.forward = _universal_prefill

        def _universal_planner(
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
            self._over_gap = False
            self._angled_packet = False
            self._rim_pair = False
            base_plan = orig_planner(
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
            if p["source_occupancy"].shape[0] != 1 or "target_column_profile" not in p:
                return base_plan

            device = p["source_occupancy"].device
            dtype = p["source_occupancy"].dtype
            tvalid_np = p["target_valid"][0].detach().cpu().numpy()
            trows_np = p["target_rows"][0].detach().cpu().numpy()
            thalf_np = p["target_half_size"][0].detach().cpu().numpy()
            tpose_np = p["target_pose"][0].detach().cpu().numpy()
            prof_all = p["target_column_profile"][0].detach().cpu().numpy()
            y_grid = p["target_column_profile_y"][0].detach().cpu().numpy()

            two_boxes = float(tvalid_np.sum()) > 1.5
            dual_quota = bool(getattr(ctrl, "_enable_dual_quota_two_boxes", False))
            committed = target_committed[0].detach().cpu().numpy().reshape(2, 2, 10)
            comm_counts = committed.sum(-1)
            # Record any newly committed placement interval so we NEVER double-place on top of our own cookies!
            if self._pending_placement is not None:
                pb, pc, plo, phi = self._pending_placement
                if comm_counts[pb, pc] > self._last_committed_count[pb, pc] + 0.5:
                    self._placed_intervals.setdefault((pb, pc), []).append((plo, phi))
                    self._pending_placement = None
            self._last_committed_count = comm_counts.copy()

            # Check which columns still need cookies and whether any incomplete column needs multi-gap planning
            incomplete_cols: list[tuple[int, int, int, list[tuple[float, float]]]] = []
            need_multigap = False
            tocc_np = p["target_occupancy"][0].detach().cpu().numpy() if "target_occupancy" in p else None
            cal_act_p = float(self.state["calibration_active"][0, 0].item()) > 0.5
            for b in range(2):
                if float(tvalid_np[b]) <= 0.5:
                    continue
                rows_b = int(round(float(trows_np[b])))
                inner_hy = float(thalf_np[b, 1]) - 0.006
                for c in range(2):
                    if two_boxes and (not dual_quota) and c == 1:
                        continue
                    empty_slots = [r for r in range(rows_b) if committed[b, c, r] < 0.5]
                    if not empty_slots:
                        continue
                    nom_c = float(tocc_np[b, c].sum()) if tocc_np is not None else 0.0
                    ana = _analyze_column_profile(
                        prof_all[b, c],
                        y_grid,
                        inner_hy,
                        rows_b,
                        vis=self.actor.base.vision,
                        front_t=self._last_front_256,
                        target_pose=tpose_np[b],
                        col_idx=c,
                        nominal_occ=nom_c,
                        cal_active=cal_act_p,
                    )
                    if (b, c) in scattered_cols:
                        need_multigap = True
                    # Subtract BOTH initial unobstructed prefill clusters (so arm shadows mid-episode NEVER
                    # erase a prefilled cookie like E13 S4!) AND our own committed placement footprints!
                    free_iv = list(ana["free_intervals"])
                    if self._track_prefill_rim and scattered_cols:
                        # Start from the clean unobstructed tray interval so arm shadows never hide thin gaps.
                        free_iv = [(-inner_hy + 0.0012, inner_hy - 0.0012)]
                    blocked_ivs: list[tuple[float, float]] = [
                        (clo - 0.0018, chi + 0.0018) for clo, chi in self._initial_prefill_clusters.get((b, c), [])
                    ] + [
                        (plo - 0.0022, phi + 0.0022) for plo, phi in self._placed_intervals.get((b, c), [])
                    ]
                    for blo, bhi in blocked_ivs:
                        next_iv: list[tuple[float, float]] = []
                        for ilo, ihi in free_iv:
                            if bhi <= ilo or blo >= ihi:
                                next_iv.append((ilo, ihi))
                            else:
                                if blo - ilo >= 0.0055:
                                    next_iv.append((ilo, blo))
                                if ihi - bhi >= 0.0055:
                                    next_iv.append((bhi, ihi))
                        free_iv = next_iv
                    incomplete_cols.append((b, c, len(empty_slots), free_iv))

            if not incomplete_cols:
                return base_plan

            base_valid = float(base_plan["valid"][0, 0].item()) > 0.5
            base_k = int(round(float(base_plan["count"][0, 0].item()))) if base_valid else 0

            # U10: on separated wide stacks in an empty single 2x10-sparse tray, start with a clean
            # 5-cookie packet from the middle of a strongly visible inner-column run bracketed by two
            # weaker rows, then supply 10 + 5 from the opposite outer stack.
            if source_used.sum() < 0.5 and target_committed.sum() < 0.5:
                self._split_outer = None
                if (
                    base_k >= 5
                    and (not two_boxes)
                    and (not need_multigap)
                    and int(round(float(trows_np[0]))) == 10
                    and float(thalf_np[0, 1]) > 0.060
                    and p["source_layout_choice"][0, 0] < 0.5
                    and "source_evidence" in p
                ):
                    stock_u10 = source_inventory.reshape(4, 20)
                    live_u10 = p["source_occupancy"].reshape(4, 20)
                    on_u10 = torch.maximum(stock_u10, live_u10).amax(-1) > 0.5
                    if int(on_u10.sum().item()) == 2 and not bool((on_u10[1:] & on_u10[:-1]).any().item()):
                        for c_u10 in (1, 2):
                            if not bool(on_u10[c_u10].item()) or float(fail_tracker["col"][c_u10].item()) > 0.5:
                                continue
                            line_u10 = p["source_evidence"].reshape(4, 20)[c_u10]
                            weak_u10 = np.flatnonzero(line_u10.detach().cpu().numpy() < 0.97)
                            for a_u10, z_u10 in zip(weak_u10[:-1], weak_u10[1:]):
                                if a_u10 < 2 or z_u10 > 17 or (z_u10 - a_u10 - 1) < 7:
                                    continue
                                k_u10 = 5
                                start_u10 = int((a_u10 + z_u10 + 1 - (k_u10 - 1)) // 2)
                                rows_u10 = slice(start_u10, start_u10 + k_u10)
                                if (
                                    live_u10[c_u10, rows_u10].min() < 0.5
                                    or source_used.reshape(4, 20)[c_u10, rows_u10].max() > 0.5
                                    or source_rejected.reshape(4, 20)[c_u10, rows_u10].max() > 0.5
                                ):
                                    continue
                                chosen_u10 = torch.zeros_like(live_u10)
                                chosen_u10[c_u10, rows_u10] = 1.0
                                packet_u10 = orig_planner(
                                    dict(p, source_occupancy=chosen_u10.view_as(p["source_occupancy"])),
                                    source_used,
                                    target_committed,
                                    target_fill_edge,
                                    source_inventory,
                                    source_rejected,
                                    source_hazard,
                                    target_quota_mask,
                                    target_confirmed,
                                )
                                if (
                                    float(packet_u10["valid"].item()) > 0.5
                                    and int(round(float(packet_u10["count"].item()))) == k_u10
                                ):
                                    self._split_outer = 3 if c_u10 == 1 else 0
                                    return packet_u10

            if (
                self._split_outer is not None
                and source_used.sum() > 0.5
                and float(fail_tracker["col"][self._split_outer].item()) < 0.5
            ):
                outer_u10 = self._split_outer
                live_u10 = p["source_occupancy"].reshape(4, 20)
                used_u10 = source_used.reshape(4, 20)[outer_u10]
                k_u10 = 10 if used_u10.sum() < 0.5 else 5
                free_u10 = (
                    (live_u10[outer_u10] > 0.5)
                    & (used_u10 < 0.5)
                    & (source_rejected.reshape(4, 20)[outer_u10] < 0.5)
                )
                starts_u10 = free_u10.unfold(0, k_u10, 1).all(-1).nonzero().flatten()
                if starts_u10.numel():
                    start_u10 = int(starts_u10[0] if k_u10 == 10 else starts_u10[-1])
                    chosen_u10 = torch.zeros_like(live_u10)
                    chosen_u10[outer_u10, start_u10 : start_u10 + k_u10] = 1.0
                    packet_u10 = orig_planner(
                        dict(p, source_occupancy=chosen_u10.view_as(p["source_occupancy"])),
                        source_used,
                        target_committed,
                        target_fill_edge,
                        source_inventory,
                        source_rejected,
                        source_hazard,
                        target_quota_mask,
                        target_confirmed,
                    )
                    if (
                        float(packet_u10["valid"].item()) > 0.5
                        and int(round(float(packet_u10["count"].item()))) == k_u10
                    ):
                        return packet_u10

            # A single unsupported stack in a wide tray can spread at the leading edge (e.g. M29 / SV1-3).
            # Start from an interior batch (base_k:2*base_k), then take the intact rear end (-base_k:),
            # rebuilding directly from verified stock instead of rolling so newly occluded rows never deflect batch 2.
            if (
                two_boxes
                and (not dual_quota)
                and (not need_multigap)
                and base_k == 5
                and p["source_layout_choice"][0, 0] < 0.5
            ):
                first_iso = bool(source_used.sum() < 0.5)
                stock_iso = (p["source_occupancy"] if first_iso else source_inventory).reshape(4, 20) > 0.5
                mask_iso = base_plan["source_mask"].reshape(4, 20)
                col_iso = int(mask_iso.sum(-1).argmax().item())
                act_iso = slice(0, 2 * base_k) if first_iso else slice(-base_k, None)
                used_iso = source_used.reshape(4, 20)[col_iso]
                if (
                    int(stock_iso.any(-1).sum().item()) == 1
                    and ((not first_iso) or mask_iso[col_iso, :base_k].min() > 0.5)
                    and stock_iso[col_iso, act_iso].all()
                    and used_iso[act_iso].sum() < 0.5
                    and source_rejected.reshape(4, 20)[col_iso, act_iso].sum() < 0.5
                    and fail_tracker["col"][col_iso] < 0.5
                    and (first_iso or used_iso[base_k : 2 * base_k].min() > 0.5)
                ):
                    rows_iso = slice(base_k, 2 * base_k) if first_iso else slice(-base_k, None)
                    shifted_iso = torch.zeros_like(mask_iso)
                    shifted_iso[col_iso, rows_iso] = 1.0
                    shifted_iso = shifted_iso.reshape(1, 80)
                    base_plan = dict(base_plan)
                    base_plan["source_mask"] = shifted_iso
                    base_plan["source_center"] = (
                        p["source_xyz"].reshape(1, 80, 3) * shifted_iso[..., None]
                    ).sum(1) / float(base_k)

            # COV08: one tall isolated stack on Col 3 can lean into the far wall.
            # Pick 6:11 then 11:16 so both fingertips stay inside the visible stack.
            if (
                (not two_boxes)
                and (not need_multigap)
                and int(round(float(trows_np[0]))) == 5
                and base_k == 5
                and self._hw_speed <= 1.001
                and p["source_layout_choice"][0, 0] < 0.5
                and base_plan["source_mask"][0, 60:].sum() > 4.5
                and fail_tracker["col"][3] < 0.5
            ):
                raw_08 = p["source_occupancy"].reshape(4, 20)
                stock_08 = torch.maximum(raw_08, source_inventory.reshape(4, 20))
                used_08 = source_used.reshape(4, 20)[3]
                middle_08 = base_k + 1
                first_08 = bool(used_08.sum() < 0.5)
                start_08 = middle_08 if first_08 else (middle_08 + base_k)
                rows_08 = slice(start_08, start_08 + base_k)
                if (
                    stock_08[:3].max() < 0.5
                    and stock_08[3].sum() >= 3 * base_k
                    and raw_08[3, rows_08].min() > 0.5
                    and (first_08 or used_08[middle_08 : middle_08 + base_k].min() > 0.5)
                    and used_08[rows_08].max() < 0.5
                    and source_rejected.reshape(4, 20)[3, rows_08].max() < 0.5
                ):
                    shifted_08 = torch.zeros_like(base_plan["source_mask"])
                    shifted_08.reshape(4, 20)[3, rows_08] = 1.0
                    base_plan = dict(
                        base_plan,
                        source_mask=shifted_08,
                        source_center=p["source_xyz"].reshape(4, 20, 3)[3, rows_08].mean(0, keepdim=True),
                    )

            # M23 relieve1 (tightened): on a densely filled wide two-box tray, an isolated dip in the back
            # half of Col 0 across adjacent calibrated ph=0 frames indicates a low compressed cookie.
            if (
                two_boxes
                and (not dual_quota)
                and base_k == 5
                and (not need_multigap)
                and p["source_layout_choice"][0, 0] < 0.5
                and source_used.sum() < 0.5
                and base_plan["source_mask"][0, :base_k].min() > 0.5
                and fail_tracker["col"][0] < 0.5
                and "source_evidence" in p
                and float(self.state["calibration_locked"][0, 0].item()) > 0.5
                and float(self.state["phase"][0, 0].item()) > 0.5
            ):
                cur_line = p["source_evidence"].reshape(4, 20)[0]
                prev_line = self._previous_back_rows
                self._previous_back_rows = cur_line.detach().clone()
                line_m23 = torch.minimum(cur_line, prev_line) if prev_line is not None else cur_line
                dip = 10 + int(line_m23[10:-2].argmin().item())
                rows_m23 = slice(dip - base_k - 1, dip - 1)
                if (
                    0.5 < float(line_m23[dip].item()) < 0.90
                    and float(line_m23[dip + 1].item()) > 0.95
                    and float(line_m23[dip - base_k - 1 : dip].min().item()) > 0.95
                    and float(source_rejected.reshape(4, 20)[0, rows_m23].max().item()) < 0.5
                ):
                    shifted_m23 = torch.zeros_like(base_plan["source_mask"])
                    shifted_m23[0, rows_m23] = 1.0
                    base_plan = dict(
                        base_plan,
                        source_mask=shifted_m23,
                        source_center=p["source_xyz"].reshape(4, 20, 3)[0, rows_m23].mean(0, keepdim=True),
                    )

            src_col_base = float(base_plan["source_col"][0, 0].item()) if base_valid else 0.0
            tgt_x_base = float(base_plan["target_center"][0, 0].item()) if base_valid else 1.0
            src_x_cur = float(p["source_xy"][0, 0].item())

            # E06 pair.patch (tightened): on a packed narrow single 2x5 tray where Col 0 row 5 is occluded
            # while Col 3 row 5 is clearly visible (and Col 3 is IK-safe), take two clean batches from Col 3.
            if (
                base_k == 5
                and (not two_boxes)
                and (not need_multigap)
                and int(round(float(trows_np[0]))) == 5
                and float(thalf_np[0, 1]) < 0.038
                and p["source_layout_choice"][0, 0] > 0.5
                and "source_evidence" in p
                and base_plan["source_mask"][0, :base_k].min() > 0.5
                and float(fail_tracker["col"].max().item()) < 0.5
                and tgt_x_base >= 0.045
                and src_x_cur <= 0.195
            ):
                conf_e6 = p["source_evidence"].reshape(4, 20)
                used_e6 = source_used.reshape(4, 20)
                stock_e6 = p["source_occupancy"].reshape(4, 20)
                first_e6 = (
                    used_e6.sum() < 0.5
                    and 0.34 < float(conf_e6[0, base_k].item()) < 0.80
                    and float(conf_e6[3, base_k].item()) > 0.90
                    and bool((stock_e6.sum(-1) >= 15.0).all().item())
                )
                follow_e6 = bool(used_e6[3, :base_k].min() > 0.5 and abs(float(used_e6.sum().item()) - base_k) < 0.5)
                rows_e6 = slice(0, base_k) if first_e6 else slice(base_k, 2 * base_k)
                if (
                    (first_e6 or follow_e6)
                    and stock_e6[3, rows_e6].min() > 0.5
                    and source_rejected.reshape(4, 20)[3, rows_e6].max() < 0.5
                ):
                    shifted_e6 = torch.zeros_like(base_plan["source_mask"])
                    shifted_e6.reshape(4, 20)[3, rows_e6] = 1.0
                    xyz_e6 = p["source_xyz"].reshape(1, 80, 3)
                    base_plan = dict(
                        base_plan,
                        source_mask=shifted_e6,
                        source_center=(xyz_e6 * shifted_e6[..., None]).sum(1) / float(base_k),
                        source_col=torch.full_like(base_plan["source_col"], 3.0),
                    )
                    src_col_base = 3.0

            # E04 contact.patch (tightened): after an incompressible front-group close jam (dual-finger force
            # >1.5N & wide opening), take the clean untouched rear end (-base_k:) if no column is leaning,
            # rear evidence >0.50, and reachable_pitch confirms IK reachability.
            if (
                base_k == 5
                and (not two_boxes)
                and (not need_multigap)
                and p["source_layout_choice"][0, 0] < 0.5
                and (not self._all_cols_leaning)
                and (not self._track_prefill_rim)
                and float(self.state["source_lean_state"][0].max().item()) < 0.5
                and int(round(float(trows_np[0]))) == 5
                and float(thalf_np[0, 1]) < 0.038
                and self._front_jammed
            ):
                mask_e4 = base_plan["source_mask"].reshape(4, 20)
                c_e4 = int(mask_e4.sum(-1).argmax().item())
                ev_ok_e4 = (
                    float(p["source_evidence"].reshape(4, 20)[c_e4, -base_k:].min().item()) > 0.50
                    if "source_evidence" in p
                    else True
                )
                if (
                    mask_e4[c_e4, :base_k].min() > 0.5
                    and fail_tracker["col"][c_e4] < 0.5
                    and p["source_occupancy"].reshape(4, 20)[c_e4, -base_k:].min() > 0.5
                    and ev_ok_e4
                    and source_used.reshape(4, 20)[c_e4, -base_k:].max() < 0.5
                    and source_rejected.reshape(4, 20)[c_e4, -base_k:].max() < 0.5
                ):
                    rear_c_e4 = p["source_xyz"].reshape(4, 20, 3)[c_e4, -base_k:].mean(0, keepdim=True)
                    prev_dec_e4 = self._decouple_place_q
                    rp_e4 = rp(
                        rear_c_e4,
                        torch.full((1, 1), float(c_e4), device=device, dtype=dtype),
                        base_plan["target_center"],
                        base_plan["target_yaw"],
                    )
                    self._decouple_place_q = prev_dec_e4
                    if float(rp_e4["valid"][0, 0].item()) > 0.5:
                        shifted_e4 = torch.zeros_like(mask_e4)
                        shifted_e4[c_e4, -base_k:] = 1.0
                        base_plan = dict(
                            base_plan,
                            source_mask=shifted_e4.reshape(1, 80),
                            source_center=rear_c_e4,
                        )

            # Left-shifted target Col-2/3 IK guard:
            # Col 2/3 default to steep -35 deg pitch which saturates 7-DoF left-arm IK on left-shifted
            # targets (target_center_x < 0.032m, i.e., target_x < 0.060m; Col 3 also guarded < 0.045m).
            # Whenever base_plan picks Col 2 or Col 3 while a cleaner milder column has a window of size k,
            # swap to the milder column (never swapping onto a failed/broken column like E04 Col 0!).
            if base_valid and (
                (src_col_base > 1.5 and tgt_x_base < 0.032)
                or (src_col_base > 2.5 and (tgt_x_base < 0.045 or src_x_cur > 0.195))
            ):
                occ_c3 = bit(p["source_occupancy"].reshape(-1, 80) - 0.50)
                av_c3 = base_plan.get("source_avoid")
                av_m3 = av_c3[:, :, None].expand(-1, -1, 20).reshape(-1, 80) if av_c3 is not None else torch.zeros_like(occ_c3)
                if source_hazard is not None:
                    av_m3 = torch.maximum(av_m3, bit(source_hazard - 0.5)[:, :, None].expand(-1, -1, 20).reshape(-1, 80))
                avail_c3 = occ_c3 * (1.0 - source_used.clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1)) * (1.0 - av_m3)
                sp_c3 = bit(avail_c3 @ planner.source_windows.T - planner.source_sizes + 0.5)
                if float(p["source_layout_choice"][0, 0].item()) > 0.5:
                    n_stk = torch.maximum(occ_c3, source_inventory) * (1.0 - source_used.clamp(0, 1))
                    n_prs = bit(n_stk @ planner.source_neighbour_windows.T - 0.5)
                    cpl = n_prs * bit(planner.source_sizes[None, :] - 1.5)
                    if float(fail_tracker["col"][0].item()) < 0.5:
                        cpl = cpl * (1.0 - planner.source_window_columns[:, 0])[None, :]
                    sp_c3 = sp_c3 * (1.0 - cpl)
                sp3_np = sp_c3[0].detach().cpu().numpy()
                sw_sz3 = planner.source_sizes.detach().cpu().numpy()
                sw_cl3 = planner.source_window_columns.detach().cpu().numpy()
                sw_rk3 = planner.source_rank.detach().cpu().numpy()
                sf_t3 = fail_tracker["slot"].to(device=device, dtype=dtype)
                cf_np3 = fail_tracker["col"].detach().cpu().numpy()
                mwf3 = (planner.source_windows * sf_t3[None, :]).amax(-1).detach().cpu().numpy()
                max_pref_col = 2 if (tgt_x_base < 0.032) else 3
                col_idx_3 = np.argmax(sw_cl3, axis=1)
                cand_012 = np.flatnonzero(
                    (sp3_np > 0.5)
                    & (np.abs(sw_sz3 - float(base_k)) < 0.5)
                    & (col_idx_3 < max_pref_col)
                    & (mwf3 < 1.5)
                    & (cf_np3[col_idx_3] < 0.5)
                )
                if len(cand_012) == 0 and src_col_base > 2.5 and max_pref_col == 2:
                    cand_012 = np.flatnonzero(
                        (sp3_np > 0.5)
                        & (np.abs(sw_sz3 - float(base_k)) < 0.5)
                        & (col_idx_3 < 3)
                        & (mwf3 < 1.5)
                        & (cf_np3[col_idx_3] < 0.5)
                    )
                if len(cand_012) > 0:
                    c3_arr = np.argmax(sw_cl3[cand_012], axis=1)
                    sc3 = sw_rk3[cand_012] - 2.5 * mwf3[cand_012] - 1.5 * np.minimum(cf_np3[c3_arr], 3.0) - 0.35 * c3_arr.astype(np.float32)
                    best_i3 = int(cand_012[int(np.argmax(sc3))])
                    sm3 = planner.source_windows[best_i3 : best_i3 + 1].to(device=device, dtype=dtype)
                    s_xyz3 = p["source_xyz"].reshape(1, 80, 3)
                    base_plan = dict(base_plan)
                    base_plan["source_mask"] = sm3
                    base_plan["source_center"] = (s_xyz3 * sm3[..., None]).sum(1) / float(base_k)
                    base_plan["source_col"] = (
                        sm3.reshape(1, 4, 20).sum(-1) * torch.arange(4, device=device, dtype=dtype)
                    ).sum(-1, keepdim=True) / float(base_k)

            # COV34: two independent non-adjacent stacks in narrow two-boxes-20 can each supply two
            # clean 5-cookie batches from the middle (6:11 then 11:16), avoiding a visibly low front edge.
            if (
                two_boxes
                and dual_quota
                and (not need_multigap)
                and base_k == 5
                and p["source_layout_choice"][0, 0] > 0.5
                and "source_evidence" in p
            ):
                used_34 = source_used.reshape(4, 20)
                raw_34 = p["source_occupancy"].reshape(4, 20)
                stock_34 = torch.maximum(raw_34, source_inventory.reshape(4, 20)) > 0.5
                cols_34 = stock_34.any(-1).nonzero().flatten().tolist()
                if len(cols_34) == 2 and cols_34[1] > cols_34[0] + 1:
                    middle_34 = base_k + 1
                    for c_34 in cols_34:
                        if fail_tracker["col"][c_34] > 0.5 or used_34[c_34].sum() >= 2 * base_k:
                            continue
                        first_34 = bool(used_34[c_34].sum() < 0.5)
                        if first_34:
                            edge_34 = p["source_evidence"].reshape(4, 20)[c_34, :base_k]
                            if (edge_34 < 0.95).sum() < 2 or not stock_34[c_34, middle_34 : middle_34 + 2 * base_k].all():
                                continue
                        elif used_34[c_34, middle_34 : middle_34 + base_k].min() < 0.5:
                            continue
                        start_34 = middle_34 if first_34 else (middle_34 + base_k)
                        rows_34 = slice(start_34, start_34 + base_k)
                        if (
                            raw_34[c_34, rows_34].min() > 0.5
                            and used_34[c_34, rows_34].max() < 0.5
                            and source_rejected.reshape(4, 20)[c_34, rows_34].max() < 0.5
                        ):
                            sm_34 = torch.zeros_like(raw_34)
                            sm_34[c_34, rows_34] = 1.0
                            base_plan = dict(
                                base_plan,
                                source_mask=sm_34.reshape(1, 80),
                                source_center=p["source_xyz"].reshape(4, 20, 3)[c_34, rows_34].mean(0, keepdim=True),
                                source_col=torch.full_like(base_plan["source_col"], float(c_34)),
                            )
                            break

            # Narrow-layout exposed outer-column batching when Col 0 is empty/failed, OR when taking a
            # complete k=5 batch from an exposed inner stack avoids leaving a tight tail (Y03 / COV25).
            # Any narrow column with an empty outer neighbor (Col 3 always; Col 2 if Col 3 empty;
            # Col 1 if Col 0 empty) has >=12mm open air for 3mm low outward separation before lift.
            self._narrow_outward_sign = 0.0
            is_narrow_src = float(p["source_layout_choice"][0, 0].item()) > 0.5
            complete_2x10 = False
            if (
                is_narrow_src
                and (not need_multigap)
                and (not two_boxes)
                and (not self._track_prefill_rim)
                and (1 < base_k < 5)
                and incomplete_cols[0][2] in (5, 10)
                and int(round(float(trows_np[incomplete_cols[0][0]]))) == 10
                and float(thalf_np[incomplete_cols[0][0], 1]) < 0.061
                and float(fail_tracker["col"].max().item()) < 0.5
            ):
                outer_rem_y = (
                    torch.maximum(p["source_occupancy"].reshape(4, 20), source_inventory.reshape(4, 20))
                    * (1.0 - source_used.clamp(0, 1).reshape(4, 20))
                )[[0, 3]].max()
                outer_ev_ok = (
                    float(p["source_evidence"].reshape(4, 20)[[0, 3]].max().item()) < 0.16
                    if "source_evidence" in p
                    else True
                )
                complete_2x10 = bool(float(outer_rem_y.item()) < 0.5 and outer_ev_ok)
            last_half_25 = (
                is_narrow_src
                and (not need_multigap)
                and (not two_boxes)
                and (not self._track_prefill_rim)
                and len(incomplete_cols) == 1
                and incomplete_cols[0][2] == 5
                and int(round(float(trows_np[0]))) == 10
                and float(thalf_np[0, 1]) > 0.060
                and (1 < base_k < 5)
                and float((target_committed - target_confirmed).sum().item()) >= 4.5
            )
            if (
                is_narrow_src
                and (not need_multigap)
                and (base_k <= 1 or complete_2x10 or last_half_25)
                and float(p["source_valid"].reshape(-1)[0].item()) > 0.5
            ):
                occ_n3 = bit(p["source_occupancy"].reshape(-1, 80) - 0.50)
                av_n3 = base_plan.get("source_avoid")
                av_mn3 = av_n3[:, :, None].expand(-1, -1, 20).reshape(-1, 80) if av_n3 is not None else torch.zeros_like(occ_n3)
                avail_n3 = occ_n3 * (1.0 - source_used.clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1)) * (1.0 - av_mn3)
                avail_col_cnts = avail_n3[0].reshape(4, 20).sum(-1)
                raw_col_cnts = occ_n3[0].reshape(4, 20).sum(-1)
                outer_stock_cnts = (
                    torch.maximum(occ_n3, source_inventory) * (1.0 - source_used.clamp(0, 1))
                )[0].reshape(4, 20).sum(-1)
                # On base_k <= 1 allow noisy speckles (<3.5) on empty outer cols; on base_k > 1 require strictly empty outer lane!
                empty_thresh = 3.5 if base_k <= 1 else 0.5
                outer_chk_cnts = raw_col_cnts if base_k <= 1 else outer_stock_cnts
                exposed_cols: list[tuple[int, float]] = []
                if float(outer_chk_cnts[0].item()) < empty_thresh and float(avail_col_cnts[1].item()) >= 2.0 and float(fail_tracker["col"][1].item()) < 0.5:
                    exposed_cols.append((1, -1.0))
                if float(outer_chk_cnts[3].item()) < empty_thresh and float(avail_col_cnts[2].item()) >= 2.0 and float(fail_tracker["col"][2].item()) < 0.5:
                    exposed_cols.append((2, +1.0))
                if float(avail_col_cnts[3].item()) >= 2.0 and float(fail_tracker["col"][3].item()) < 0.5:
                    exposed_cols.append((3, +1.0))
                if exposed_cols:
                    sp_n3 = bit(avail_n3 @ planner.source_windows.T - planner.source_sizes + 0.5)[0].detach().cpu().numpy()
                    sw_sz_n3 = planner.source_sizes.detach().cpu().numpy()
                    sw_cl_n3 = planner.source_window_columns.detach().cpu().numpy()
                    sw_rk_n3 = planner.source_rank.detach().cpu().numpy()
                    sf_n3 = fail_tracker["slot"].to(device=device, dtype=dtype)
                    mwf_n3 = (planner.source_windows * sf_n3[None, :]).amax(-1).detach().cpu().numpy()
                    bi_n, ci_n, rem_n, _ = incomplete_cols[0]
                    rows_n = int(round(float(trows_np[bi_n])))
                    inner_hy_n = float(thalf_np[bi_n, 1]) - 0.006
                    n_comm_n = int(round(float(committed[bi_n, ci_n, :rows_n].sum())))
                    tfe_np = target_fill_edge[0].detach().cpu().numpy().reshape(2, 2)
                    edge_n = float(tfe_np[bi_n, ci_n]) if n_comm_n > 0 else -inner_hy_n
                    max_k_n = min(5, rem_n)
                    # Prefer larger k across exposed columns (both.patch), while respecting Col-2/3 IK safety
                    # on left-shifted targets (tx_n < 0.032) or far-right sources (src_x_cur > 0.195)!
                    ik_deferred_plan: tuple[dict[str, Tensor], float] | None = None
                    for k_try in range(max_k_n, 1, -1):
                        if base_k > 1 and k_try != 5:
                            continue
                        for exp_c, exp_sign in exposed_cols:
                            cand_n = np.flatnonzero(
                                (sp_n3 > 0.5)
                                & (np.abs(sw_sz_n3 - float(k_try)) < 0.5)
                                & (np.argmax(sw_cl_n3, axis=1) == exp_c)
                                & (mwf_n3 < 1.5)
                            )
                            if len(cand_n) == 0:
                                continue
                            pkt_wn = k_try * (0.019 / 3.0)
                            if k_try == rem_n:
                                py_n = 0.5 * (edge_n + inner_hy_n)
                            else:
                                slk_n = inner_hy_n - edge_n - rem_n * (0.019 / 3.0)
                                pad_w = max(0.0040 if n_comm_n == 0 else 0.0036, slk_n / max(1, rem_n + 1))
                                py_n = edge_n + pad_w + 0.5 * pkt_wn
                            obs_dn = min(py_n - edge_n, inner_hy_n - py_n)
                            rel_gn = max(0.0, 2.0 * (obs_dn - 0.003))
                            if rel_gn <= pkt_wn + 0.0008:
                                continue
                            best_in = int(cand_n[int(np.argmax(sw_rk_n3[cand_n]))])
                            sm_n = planner.source_windows[best_in : best_in + 1].to(device=device, dtype=dtype)
                            tm_n_arr = np.zeros((1, 2, 2, 10), dtype=np.float32)
                            er_n = [r for r in range(rows_n) if committed[bi_n, ci_n, r] < 0.5][:k_try]
                            for r in er_n:
                                tm_n_arr[0, bi_n, ci_n, r] = 1.0
                            tm_n = torch.from_numpy(tm_n_arr.reshape(1, 40)).to(device=device, dtype=dtype)
                            s_xyzn = p["source_xyz"].reshape(1, 80, 3)
                            src_cn = (s_xyzn * sm_n[..., None]).sum(1) / float(k_try)
                            bx_n, by_n, yaw_n = float(tpose_np[bi_n, 0]), float(tpose_np[bi_n, 1]), float(tpose_np[bi_n, 2])
                            hx_n = float(thalf_np[bi_n, 0])
                            inw_n = (0.0010 if ci_n == 0 else -0.0010) if hx_n > 0.0595 else 0.0
                            lx_n = (-0.028 if ci_n == 0 else 0.028) + inw_n
                            cn, sn_ = math.cos(yaw_n), math.sin(yaw_n)
                            tx_n = bx_n + cn * lx_n - sn_ * py_n
                            ty_n = by_n + sn_ * lx_n + cn * py_n
                            tgt_cn = torch.tensor([[tx_n, ty_n, TARGET_BODY_Z + 0.0185]], device=device, dtype=dtype)
                            yaw_tn = torch.tensor([[yaw_n]], device=device, dtype=dtype)
                            free_gn = min(2.0 * max(0.0, inner_hy_n - abs(py_n) - 0.003), rel_gn if n_comm_n > 0 else 9.0)
                            rl_n = float(np.clip((free_gn - 0.0053616) / 0.085, 0.0, 1.0))
                            out_n = dict(base_plan)
                            out_n.update({
                                "valid": p["source_valid"].reshape(1, 1).to(dtype),
                                "count": torch.tensor([[float(k_try)]], device=device, dtype=dtype),
                                "source_mask": sm_n,
                                "target_mask": tm_n,
                                "source_center": src_cn,
                                "source_col": torch.tensor([[float(exp_c)]], device=device, dtype=dtype),
                                "target_center": tgt_cn,
                                "target_yaw": yaw_tn,
                                "placement_local_y": torch.tensor([[float(py_n)]], device=device, dtype=dtype),
                                "release_limit": torch.tensor([[rl_n]], device=device, dtype=dtype),
                            })
                            out_sign_n = exp_sign if exp_c in (1, 2) else 0.0
                            if exp_c >= 2 and (tx_n < 0.032 or src_x_cur > 0.195):
                                prev_dec_n = self._decouple_place_q
                                rp_n = rp(
                                    src_cn,
                                    torch.full((1, 1), float(exp_c), device=device, dtype=dtype),
                                    tgt_cn,
                                    yaw_tn,
                                )
                                ik_bad_n = (
                                    float(rp_n["valid"][0, 0].item()) < 0.5
                                    or self._decouple_place_q
                                    or float(rp_n["pitch_deg"][0, 0].item()) < -22.0
                                )
                                self._decouple_place_q = prev_dec_n
                                if ik_bad_n:
                                    if ik_deferred_plan is None:
                                        ik_deferred_plan = (out_n, out_sign_n)
                                    continue
                            self._narrow_outward_sign = out_sign_n
                            return out_n
                    if ik_deferred_plan is not None:
                        out_n, out_sign_n = ik_deferred_plan
                        self._narrow_outward_sign = out_sign_n
                        return out_n

            # Universal monotonic equal-pitch k=1 single-cookie packer:
            # FixedWindowPlanner spaces repeated singles ~12.5mm apart (overflowing 2x10 tight at 8/10,
            # two-boxes narrow at 9/10, and isolated-singles sparse at 9/10).
            # Whenever narrow OR isolated-singles-only source forces k=1 (or base_plan ran out of occ>0.5
            # while shadowed ev>0.16 singles remain), pack ALL slots monotonically at exact equal pitch!
            occ_chk = (p["source_occupancy"].reshape(1, 80) > 0.50).to(dtype) * (1.0 - source_used.clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1))
            occ_4x20 = occ_chk[0].detach().cpu().numpy().reshape(4, 20)
            has_adj_pair = bool(np.any((occ_4x20[:, :-1] > 0.5) & (occ_4x20[:, 1:] > 0.5)))
            singles_only_src = is_narrow_src or (not has_adj_pair)
            if (not need_multigap) and singles_only_src and (
                (base_valid and base_k == 1) or (not base_valid)
            ):
                narrow_target = None
                if base_valid:
                    tm_base = base_plan["target_mask"][0].detach().cpu().numpy().reshape(2, 2, 10)
                    if tm_base.sum() > 0.5:
                        bi_b = int(np.argmax(tm_base.sum(axis=(1, 2))))
                        ci_b = int(np.argmax(tm_base[bi_b].sum(axis=1)))
                        narrow_target = (bi_b, ci_b)
                elif incomplete_cols:
                    narrow_target = (incomplete_cols[0][0], incomplete_cols[0][1])
                if narrow_target is not None:
                    bi_b, ci_b = narrow_target
                    rows_b = int(round(float(trows_np[bi_b])))
                    inner_hy_b = float(thalf_np[bi_b, 1]) - 0.006
                    n_placed = int(round(float(committed[bi_b, ci_b, :rows_b].sum())))
                    if n_placed < rows_b:
                        end_margin = 0.0102 if rows_b >= 8 else 0.0124
                        pitch_s = (2.0 * inner_hy_b - end_margin) / max(1, rows_b - 1)
                        planned_y_s = (-inner_hy_b + 0.5 * end_margin) + n_placed * pitch_s
                        planned_y_s = float(np.clip(planned_y_s, -inner_hy_b + 0.0046, inner_hy_b - 0.0046))
                        # Tightened center.patch (Y03): center the final narrow 2x10 single midway between
                        # the live-fused fill edge and the rim so fingers never hook the end wall.
                        if (
                            is_narrow_src
                            and (not two_boxes)
                            and rows_b == 10
                            and n_placed == rows_b - 1
                            and inner_hy_b < 0.055
                        ):
                            fill_e = float(target_fill_edge[0].reshape(2, 2)[bi_b, ci_b].item())
                            vis_m_c = (
                                (prof_all[bi_b, ci_b] > 0.45)
                                & (y_grid > -inner_hy_b)
                                & (y_grid < inner_hy_b - 0.0015)
                            )
                            vis_max = float(y_grid[vis_m_c].max()) if vis_m_c.any() else -inner_hy_b
                            eff_fill = max(fill_e, vis_max)
                            if 0.012 < eff_fill < inner_hy_b - 0.0155:
                                planned_y_s = 0.5 * (eff_fill + inner_hy_b)
                        bx, by, tyaw_val = float(tpose_np[bi_b, 0]), float(tpose_np[bi_b, 1]), float(tpose_np[bi_b, 2])
                        hx_b = float(thalf_np[bi_b, 0])
                        inward_x = (0.0010 if ci_b == 0 else -0.0010) if hx_b > 0.0595 else 0.0
                        local_x = (-0.028 if ci_b == 0 else 0.028) + inward_x
                        cc_y, ss_y = math.cos(tyaw_val), math.sin(tyaw_val)
                        tx = bx + cc_y * local_x - ss_y * planned_y_s
                        ty = by + ss_y * local_x + cc_y * planned_y_s
                        # Strictly clamp single-cookie release opening by BOTH tray wall distance and neighbor pitch!
                        # Cap at 9.6mm (rl<=0.050, +3.3mm past 6.33mm cookie) so angled -35deg finger housings
                        # NEVER clip an already-placed neighbor cookie in 2x5-sparse (E08) or narrow trays!
                        wall_dist_s = inner_hy_b - abs(planned_y_s)
                        max_wall_gap = max(0.0, 2.0 * (wall_dist_s - 0.0022))
                        max_nbr_gap = max(0.0, 2.0 * (pitch_s - 0.0032 - 0.0028))
                        safe_gap_s = min(0.0096, max(0.0086, min(max_wall_gap, max_nbr_gap)))
                        rl_s = float(np.clip((safe_gap_s - 0.0053616) / 0.085, 0.038, 0.052))
                        if base_valid:
                            out_s = dict(base_plan)
                            out_s["target_center"] = torch.tensor([[tx, ty, TARGET_BODY_Z + 0.0185]], device=device, dtype=dtype)
                            out_s["placement_local_y"] = torch.tensor([[planned_y_s]], device=device, dtype=dtype)
                            out_s["release_limit"] = torch.tensor([[rl_s]], device=device, dtype=dtype)
                            return out_s
                        else:
                            occ_s = bit(p["source_occupancy"].reshape(-1, 80) - 0.50)
                            av_cols = base_plan.get("source_avoid")
                            av_m = av_cols[:, :, None].expand(-1, -1, 20).reshape(-1, 80) if av_cols is not None else torch.zeros_like(occ_s)
                            if source_hazard is not None:
                                av_m = torch.maximum(av_m, bit(source_hazard - 0.5)[:, :, None].expand(-1, -1, 20).reshape(-1, 80))
                            avail_s = occ_s * (1.0 - source_used.clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1)) * (1.0 - av_m)
                            if float(avail_s.sum().item()) < 0.5 and "source_evidence" in p:
                                ev_flat_s = p["source_evidence"].reshape(-1, 80)
                                avail_s = bit(ev_flat_s - 0.16) * (1.0 - source_used.clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1)) * (1.0 - av_m)
                                if float(avail_s.sum().item()) < 0.5:
                                    avail_s = bit(ev_flat_s - 0.16) * (1.0 - source_used.clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1))
                            sp_s = bit(avail_s @ planner.source_windows.T - planner.source_sizes + 0.5)[0].detach().cpu().numpy()
                            sw_sz = planner.source_sizes.detach().cpu().numpy()
                            sw_rk = planner.source_rank.detach().cpu().numpy()
                            sw_cl = planner.source_window_columns.detach().cpu().numpy()
                            sf_t = fail_tracker["slot"].to(device=device, dtype=dtype)
                            cf_np1 = fail_tracker["col"].detach().cpu().numpy()
                            mwf = (planner.source_windows * sf_t[None, :]).amax(-1).detach().cpu().numpy()
                            cand_1 = np.flatnonzero((sp_s > 0.5) & (np.abs(sw_sz - 1.0) < 0.5))
                            if len(cand_1) > 0:
                                clean_1 = cand_1[mwf[cand_1] < 1.5]
                                if len(clean_1) > 0:
                                    cand_1 = clean_1
                                c_arr = np.argmax(sw_cl[cand_1], axis=1)
                                sc_1 = (
                                    sw_rk[cand_1]
                                    - 2.5 * mwf[cand_1]
                                    - 2.0 * np.minimum(cf_np1[c_arr], 4.0)
                                    - 0.6 * (c_arr >= 2).astype(np.float32)
                                )
                                best_si1 = int(cand_1[int(np.argmax(sc_1))])
                                sm1 = planner.source_windows[best_si1 : best_si1 + 1].to(device=device, dtype=dtype)
                                tm1_arr = np.zeros((1, 2, 2, 10), dtype=np.float32)
                                empty_r = [r for r in range(rows_b) if committed[bi_b, ci_b, r] < 0.5]
                                tm1_arr[0, bi_b, ci_b, empty_r[0]] = 1.0
                                tm1 = torch.from_numpy(tm1_arr.reshape(1, 40)).to(device=device, dtype=dtype)
                                s_xyz1 = p["source_xyz"].reshape(1, 80, 3)
                                src_c1 = (s_xyz1 * sm1[..., None]).sum(1)
                                src_col1 = (sm1.reshape(1, 4, 20).sum(-1) * torch.arange(4, device=device, dtype=dtype)).sum(-1, keepdim=True)
                                out_s = dict(base_plan)
                                out_s.update({
                                    "valid": p["source_valid"].reshape(1, 1).to(dtype),
                                    "count": torch.tensor([[1.0]], device=device, dtype=dtype),
                                    "source_mask": sm1,
                                    "target_mask": tm1,
                                    "source_center": src_c1,
                                    "source_col": src_col1,
                                    "target_center": torch.tensor([[tx, ty, TARGET_BODY_Z + 0.0185]], device=device, dtype=dtype),
                                    "target_yaw": torch.tensor([[tyaw_val]], device=device, dtype=dtype),
                                    "placement_local_y": torch.tensor([[planned_y_s]], device=device, dtype=dtype),
                                    "release_limit": torch.tensor([[rl_s]], device=device, dtype=dtype),
                                })
                                return out_s

            # If no scattered columns and standard planner succeeded on a CLEAN (unfailed) window,
            # keep exact V27 behavior! If V27 fell back onto an already-failed window (slot_fails >= 1.5,
            # e.g. F27 looping on failed k=6 when strict fits rejected clean k=4+k=2), route through
            # the live-interval clean-window planner below to break the deadlock!
            base_on_failed = False
            if base_valid:
                sm_b = base_plan["source_mask"][0]
                sf_b = fail_tracker["slot"].to(device=sm_b.device, dtype=sm_b.dtype)
                if float((sm_b * sf_b).amax().item()) >= 1.5:
                    base_on_failed = True
            if (not need_multigap) and base_valid and (not base_on_failed):
                return base_plan

            # Otherwise, plan directly into the live RGB free intervals across ALL incomplete columns!
            # Compute feasible source windows identically to V27WindowPlanner (respecting source_rejected & source_avoid!)
            occ = bit(p["source_occupancy"].reshape(-1, 80) - 0.50)
            avoid_cols = base_plan.get("source_avoid")
            if avoid_cols is not None:
                avoid_mask = avoid_cols[:, :, None].expand(-1, -1, 20).reshape(-1, 80)
            else:
                avoid_mask = torch.zeros_like(occ)
            if source_hazard is not None:
                haz_mask = bit(source_hazard - 0.5)[:, :, None].expand(-1, -1, 20).reshape(-1, 80)
                avoid_mask = torch.maximum(avoid_mask, haz_mask)
            available = occ * (1.0 - source_used.clamp(0, 1)) * (1.0 - source_rejected.clamp(0, 1)) * (1.0 - avoid_mask)
            # Respect shadowed-cookie rescue if primary occ is empty
            if float(available.sum().item()) < 0.5 and "source_evidence" in p:
                ev_flat = p["source_evidence"].reshape(-1, 80)
                available = bit(ev_flat - 0.16) * (1.0 - source_rejected.clamp(0, 1)) * (1.0 - source_used.clamp(0, 1)) * (1.0 - avoid_mask)
                if float(available.sum().item()) < 0.5:
                    available = bit(ev_flat - 0.16) * (1.0 - source_rejected.clamp(0, 1)) * (1.0 - source_used.clamp(0, 1))

            source_possible = bit(available @ planner.source_windows.T - planner.source_sizes + 0.5)
            neighbour_stock = torch.maximum(occ, source_inventory) * (1.0 - source_used.clamp(0, 1))
            neighbour_present = bit(neighbour_stock @ planner.source_neighbour_windows.T - 0.5)
            coupled_batch = p["source_layout_choice"][:, :1] * neighbour_present * bit(planner.source_sizes[None, :] - 1.5)
            col0_clean = float(fail_tracker["col"][0].item()) < 0.5
            if col0_clean:
                non_col0 = (1.0 - planner.source_window_columns[:, 0])[None, :]
                coupled_batch = coupled_batch * non_col0
            # Narrow multi-gap exposed-column batching (R1 / MG01 / COV24) + COV26 Col-0 far-end unmask:
            # Whenever an outer lane (Col 0 or Col 3) is empty on a narrow multi-gap single tray,
            # unmask the adjacent inner column for k>=2 batching with 3mm outward separation!
            exposed_mg: dict[int, float] = {}
            if need_multigap and is_narrow_src and (not two_boxes):
                stock_mg = neighbour_stock.reshape(4, 20)
                for outer_c, inner_c, out_sign in ((0, 1, -1.0), (3, 2, +1.0)):
                    if float(stock_mg[outer_c].max().item()) < 0.5 and float(fail_tracker["col"][inner_c].item()) < 0.5:
                        exposed_mg[inner_c] = out_sign
                        coupled_batch = coupled_batch * (1.0 - planner.source_window_columns[:, inner_c])[None, :]
                if (not exposed_mg) and (not col0_clean) and float(thalf_np[0, 1]) > 0.060:
                    end_packet_mg = planner.source_windows[:, 19] * planner.source_window_columns[:, 0]
                    coupled_batch = coupled_batch * (1.0 - end_packet_mg)[None, :]
            source_possible = source_possible * (1.0 - coupled_batch)

            slot_fails = fail_tracker["slot"].to(device=device, dtype=dtype)
            max_win_fails = (planner.source_windows * slot_fails[None, :]).amax(-1)[None, :]
            fail2 = bit(max_win_fails - 1.5)
            max_win_fails_np = max_win_fails[0].detach().cpu().numpy()
            # Penalize failed windows
            sp_np = source_possible[0].detach().cpu().numpy()
            sw_sizes = planner.source_sizes.detach().cpu().numpy()
            sw_rank = planner.source_rank.detach().cpu().numpy()
            sw_cols = planner.source_window_columns.detach().cpu().numpy()
            fail2_np = fail2[0].detach().cpu().numpy()
            col_fails_np = fail_tracker["col"].detach().cpu().numpy()
            disturbed_np = (source_used[0].detach().cpu().numpy().reshape(4, 20).sum(-1) > 0.5).astype(np.float32)

            # Evaluate candidate (box, col, interval, batch_size k)
            def _pick_best(tight_slack: float, min_single_span: float, allow_failed: bool = False):
                chosen = None
                best_sc = -1e9
                for b, c, empty_n, intervals in incomplete_cols:
                    rows_b = int(round(float(trows_np[b])))
                    for lo, hi in intervals:
                        span = hi - lo
                        inner_hy_cur = float(thalf_np[b, 1]) - 0.006
                        lo_is_wall = lo <= (-inner_hy_cur + 0.0035)
                        hi_is_wall = hi >= (inner_hy_cur - 0.0035)
                        interior_gap = (not lo_is_wall) and (not hi_is_wall)
                        # Physical finger-pad clearance inside already-padded interval:
                        # - Cookie-to-cookie interior gaps (1.8mm soft pad on both sides, e.g. A01/A08) have
                        #   zero rigid tray wall -> allow tight_slack for k<=3 and 3.0mm for k=4!
                        # - Wall-bordered intervals (1.2mm rigid wall pad, e.g. E09 -35deg advanced DR) keep
                        #   6.2mm slack on k>=4 so rigid walls never jam ph=10 open!
                        max_fit = min(5, empty_n, int(math.floor((span - 0.0038) / 0.0063333)))
                        if interior_gap:
                            if max_fit < min(3, empty_n) and span >= ((max_fit + 1) * 0.0063333 + tight_slack):
                                max_fit = min(3, empty_n, int(math.floor((span - tight_slack) / 0.0063333)))
                            if max_fit == 3 and empty_n >= 4 and span >= (4 * 0.0063333 + max(0.0030, tight_slack)):
                                max_fit = 4
                            while max_fit >= 5 and (span - max_fit * 0.0063333) < 0.0046:
                                max_fit -= 1
                        else:
                            if max_fit < empty_n <= 3 and span >= (empty_n * 0.0063333 + tight_slack):
                                max_fit = empty_n
                            while max_fit >= 4 and (span - max_fit * 0.0063333) < 0.0062:
                                max_fit -= 1
                        if max_fit < 1:
                            if span >= min_single_span:
                                max_fit = 1
                            else:
                                continue
                        for k in range(max_fit, 0, -1):
                            cand_s = np.flatnonzero((sp_np > 0.5) & (np.abs(sw_sizes - k) < 0.5))
                            if len(cand_s) == 0:
                                continue
                            clean_s = cand_s[fail2_np[cand_s] < 0.5]
                            if len(clean_s) > 0:
                                cand_s = clean_s
                            elif not allow_failed:
                                # Never retry a failed multi-cookie window while smaller clean windows exist!
                                continue
                            col_idx_arr = np.argmax(sw_cols[cand_s], axis=1)
                            steep_pen = 5.0 if float(tpose_np[b, 0]) < 0.045 else (0.6 if k == 1 else 0.2)
                            # Tightened N10 fresh-column filter: avoid sweeping a disturbed column on
                            # multi-gap k>=2 ONLY when a fresh IK-safe column exists (never overriding
                            # steep_pen=5.0 onto a decoupled/unreachable Col 2/3 on left-shifted targets!).
                            if need_multigap and k >= 2:
                                fresh = col_fails_np[col_idx_arr] < 0.5
                                if float(tpose_np[b, 0]) < 0.045:
                                    fresh_mild = fresh & (col_idx_arr < 2)
                                    if fresh_mild.any():
                                        cand_s = cand_s[fresh_mild]
                                        col_idx_arr = col_idx_arr[fresh_mild]
                                    elif fresh.any():
                                        safe_fresh = np.zeros_like(fresh)
                                        s_xyz_f = p["source_xyz"].reshape(1, 80, 3)
                                        bx_f, by_f, yaw_f = float(tpose_np[b, 0]), float(tpose_np[b, 1]), float(tpose_np[b, 2])
                                        lx_f = -0.028 if c == 0 else 0.028
                                        py_f = 0.5 * (lo + hi)
                                        tx_f = bx_f + math.cos(yaw_f) * lx_f - math.sin(yaw_f) * py_f
                                        ty_f = by_f + math.sin(yaw_f) * lx_f + math.cos(yaw_f) * py_f
                                        tc_f = torch.tensor([[tx_f, ty_f, TARGET_BODY_Z + 0.0185]], device=device, dtype=dtype)
                                        ty_t_f = torch.tensor([[yaw_f]], device=device, dtype=dtype)
                                        prev_dec_f = self._decouple_place_q
                                        for fc_val in np.unique(col_idx_arr[fresh]):
                                            fi_idxs = np.flatnonzero(fresh & (col_idx_arr == fc_val))
                                            rep_si = int(cand_s[fi_idxs[int(np.argmax(sw_rank[cand_s[fi_idxs]]))]])
                                            sm_f = planner.source_windows[rep_si : rep_si + 1].to(device=device, dtype=dtype)
                                            sc_f = (s_xyz_f * sm_f[..., None]).sum(1) / float(k)
                                            rp_f = rp(
                                                sc_f,
                                                torch.full((1, 1), float(fc_val), device=device, dtype=dtype),
                                                tc_f,
                                                ty_t_f,
                                            )
                                            if float(rp_f["valid"][0, 0].item()) > 0.5 and (not self._decouple_place_q):
                                                safe_fresh |= fresh & (col_idx_arr == fc_val)
                                        self._decouple_place_q = prev_dec_f
                                        if safe_fresh.any():
                                            cand_s = cand_s[safe_fresh]
                                            col_idx_arr = col_idx_arr[safe_fresh]
                                elif fresh.any():
                                    cand_s = cand_s[fresh]
                                    col_idx_arr = col_idx_arr[fresh]
                            sc = (
                                sw_rank[cand_s]
                                - 2.5 * max_win_fails_np[cand_s]
                                - 2.0 * np.minimum(col_fails_np[col_idx_arr], 4.0)
                                - 0.5 * disturbed_np[col_idx_arr]
                                - steep_pen * (col_idx_arr >= 2).astype(np.float32)
                            )
                            best_si = int(cand_s[int(np.argmax(sc))])
                            pkt_w = k * (0.019 / 3.0)
                            inner_hy_cur = float(thalf_np[b, 1]) - 0.006
                            lo_is_wall = lo <= (-inner_hy_cur + 0.0035)
                            hi_is_wall = hi >= (inner_hy_cur - 0.0035)
                            wall_to_wall = lo_is_wall and hi_is_wall
                            has_loose_slack = (span - pkt_w) >= 0.0095
                            w_standoff = 0.0040 if wall_to_wall else (0.0034 if has_loose_slack else 0.0022)
                            if k == empty_n or (span - pkt_w) < 0.0125:
                                # Single batch in this interval: stay maximally far from prefilled cookies
                                # on tight intervals (A01/E13 = 2.2mm), while keeping 3.4-4.0mm wall standoff
                                # on loose/wall-to-wall intervals (E09/F22) so ph=10 open never touches the wall!
                                if (not lo_is_wall) and hi_is_wall:
                                    planned_y = max(0.5 * (lo + hi), hi - w_standoff - 0.5 * pkt_w)
                                elif lo_is_wall and (not hi_is_wall):
                                    planned_y = min(0.5 * (lo + hi), lo + w_standoff + 0.5 * pkt_w)
                                else:
                                    planned_y = 0.5 * (lo + hi)
                            else:
                                # Multi-batch interval (>=12.5mm spare): keep 2.0mm wall margin when cookie-bordered
                                # (A09 top-heavy) and 4.0mm wall standoff when wall-to-wall (F22)!
                                w_multi = 0.0040 if wall_to_wall else 0.0020
                                if (not lo_is_wall) and hi_is_wall:
                                    planned_y = hi - w_multi - 0.5 * pkt_w
                                else:
                                    pad_lo = w_multi if lo_is_wall else 0.0042
                                    planned_y = lo + pad_lo + 0.5 * pkt_w
                            clearance = min(planned_y - lo, hi - planned_y)
                            # Prefer larger k first, then WIDEST interval span (prevents narrow singles cramming small gaps!), then clearance
                            total_score = k * 100.0 + span * 500.0 + clearance * 300.0 - b * 2.0 - c * 0.5
                            # N10/M46: prefer a supported interior gap for the final pair on left-shifted
                            # sparse trays when the near-wall end is still empty.
                            if (
                                need_multigap
                                and inner_hy_cur > 0.060
                                and interior_gap
                                and k == empty_n == 2
                                and c == 0
                                and float(tpose_np[b, 0]) < 0.045
                                and any(
                                    a <= (-inner_hy_cur + 0.0035) and (z - a) >= (pkt_w + tight_slack)
                                    for a, z in intervals
                                )
                            ):
                                total_score += 3.0
                            # On long, steeply rotated trays (e.g. H05), prefer closer gaps over distant wrist-limit edges
                            if need_multigap and inner_hy_cur > 0.060 and abs(float(tpose_np[b, 2])) > 0.8:
                                reach_x = -math.sin(float(tpose_np[b, 2])) * planned_y
                                total_score -= 500.0 * max(0.0, reach_x - 0.018)
                            if total_score > best_sc:
                                best_sc = total_score
                                chosen = (b, c, rows_b, lo, hi, k, best_si, planned_y)
                            break
                return chosen

            best_choice = _pick_best(tight_slack=0.0026, min_single_span=0.0085, allow_failed=False)
            if best_choice is None and need_multigap:
                best_choice = _pick_best(tight_slack=0.0020, min_single_span=0.0074, allow_failed=False)
            if best_choice is None and need_multigap:
                # Tight 1-cookie hole fallback (e.g. I01 19/20 in 2x10 tight: 10.2mm physical hole -> 6.6mm padded span)
                best_choice = _pick_best(tight_slack=0.0018, min_single_span=0.0056, allow_failed=False)
            if best_choice is None:
                best_choice = _pick_best(tight_slack=0.0018, min_single_span=0.0056, allow_failed=True)

            if best_choice is None:
                if need_multigap:
                    out_empty = dict(base_plan)
                    out_empty["valid"] = torch.zeros_like(base_plan["valid"])
                    return out_empty
                return base_plan

            b, c, rows_b, lo, hi, k, best_si, planned_y = best_choice
            if k > 1 and exposed_mg:
                self._narrow_outward_sign = exposed_mg.get(int(np.argmax(sw_cols[best_si])), 0.0)
            # COV23: on a split sparse narrow tray, after taking a large group from the exposed
            # front face, take a short k=2..3 packet away from the exposed face (leaving 2 rows by
            # the far wall), or a k=2 pair from the adjacent inner stack toward the cleared gap.
            if exposed_mg and k in (2, 3) and float(thalf_np[0, 1]) > 0.060 and float(col_fails_np.max()) < 0.5:
                col_23 = int(np.argmax(sw_cols[best_si]))
                used_23 = source_used.reshape(4, 20)[col_23]
                if col_23 in exposed_mg and used_23[:4].min() > 0.5 and used_23[-5:].max() < 0.5:
                    far_win_23 = planner.source_windows[:, 20 * col_23 + 18 - k : 20 * col_23 + 18]
                    far_23 = np.flatnonzero(
                        (sp_np > 0.5)
                        & (sw_sizes == k)
                        & (far_win_23.sum(-1).detach().cpu().numpy() == k)
                    )
                    if len(far_23):
                        best_si = int(far_23[0])
            if exposed_mg and k == 2 and float(thalf_np[0, 1]) > 0.060 and float(col_fails_np.max()) < 0.5:
                col_23 = int(np.argmax(sw_cols[best_si]))
                other_23 = 3 - col_23
                if (
                    col_23 in exposed_mg
                    and source_used.reshape(4, 20)[col_23, : k + 1].min() > 0.5
                    and available.reshape(4, 20)[other_23, :k].min() > 0.5
                ):
                    win_23 = planner.source_windows[:, 20 * other_23 : 20 * other_23 + k]
                    next_pair_23 = np.flatnonzero(
                        (sw_sizes == k) & (win_23.sum(-1).detach().cpu().numpy() == k)
                    )
                    if len(next_pair_23):
                        best_si = int(next_pair_23[0])
                        self._narrow_outward_sign = exposed_mg[col_23]
            sm = planner.source_windows[best_si : best_si + 1].to(device=device, dtype=dtype)
            # Mark k empty slots in column (b, c) as selected_target
            tm_arr = np.zeros((1, 2, 2, 10), dtype=np.float32)
            picked_rows = [r for r in range(rows_b) if committed[b, c, r] < 0.5][:k]
            for r in picked_rows:
                tm_arr[0, b, c, r] = 1.0
            tm = torch.from_numpy(tm_arr.reshape(1, 40)).to(device=device, dtype=dtype)

            src_xyz = p["source_xyz"].reshape(1, 80, 3)
            source_center = (src_xyz * sm[..., None]).sum(1) / float(k)
            source_col = (
                sm.reshape(1, 4, 20).sum(-1) * torch.arange(4, device=device, dtype=dtype)
            ).sum(-1, keepdim=True) / float(k)

            # Compute exact world target_center for (b, c, planned_y)
            bx, by, tyaw_val = float(tpose_np[b, 0]), float(tpose_np[b, 1]), float(tpose_np[b, 2])
            hx_b, hy_b = float(thalf_np[b, 0]), float(thalf_np[b, 1])
            inward_x = (0.0010 if c == 0 else -0.0010) if hx_b > 0.0595 else 0.0
            local_x = (-0.028 if c == 0 else 0.028) + inward_x
            cy, sy = math.cos(tyaw_val), math.sin(tyaw_val)
            tx = bx + cy * local_x - sy * planned_y
            ty = by + sy * local_x + cy * planned_y
            tz = TARGET_BODY_Z + 0.0185

            target_center = torch.tensor([[tx, ty, tz]], device=device, dtype=dtype)
            target_yaw = torch.tensor([[tyaw_val]], device=device, dtype=dtype)

            # Compute TIGHT zero-knock, strictly wall-safe release opening limit inside [lo, hi]:
            # Cookie-bordered intervals (A01/A09/E13/E09) cap at +3.8mm past packet width so fingers
            # never disturb prefilled neighbors; wall-to-wall intervals (F22) open up to +5.5mm;
            # BOTH are strictly bounded by wall_limit = 2 * (wall_dist - 1.8mm) so ph=10 never jams!
            inner_hy_sel = hy_b - 0.006
            obs_dist = min(planned_y - lo, hi - planned_y)
            wall_dist = inner_hy_sel - abs(planned_y)
            wall_limit = max(0.0, 2.0 * (wall_dist - 0.0018))
            max_safe_gap = max(0.0, 2.0 * (min(obs_dist, wall_dist) - 0.0020))
            pkt_w = k * (0.019 / 3.0)
            # An interior gap one or two rows wide can accept the packet,
            # but not a full opening of both jaws. Seat the lower bevel
            # first, then release with the pads above neighboring cookies.
            spare_sel = (hi - lo) - pkt_w
            self._over_gap = (
                k <= 2
                and spare_sel < 0.0050
                and lo > (-inner_hy_sel + 0.0035)
                and hi < (inner_hy_sel - 0.0035)
            )
            # Original R1: when a 4-cookie packet fills a far-reaching gap on a steeply turned
            # 2x10 tight narrow tray, lift release +6mm so fingers stay clear of adjacent prefilled cookies.
            self._angled_packet = bool(
                need_multigap
                and is_narrow_src
                and k == 4
                and rows_b == 10
                and inner_hy_sel < 0.060
                and abs(float(tpose_np[b, 2])) > 0.8
                and (-math.sin(float(tpose_np[b, 2])) * planned_y) > 0.012
            )
            # COV17: side-separated narrow pair in a tight wall-adjacent gap opens +12mm above floor.
            self._rim_pair = bool(
                need_multigap
                and is_narrow_src
                and k == 2
                and spare_sel < 0.005
                and (wall_dist - 0.5 * pkt_w) < 0.004
            )
            spacious_sel = spare_sel >= 0.0095
            tight_hole = spare_sel < 0.0065
            cap_open = pkt_w + (0.0055 if spacious_sel else (0.0026 if tight_hole else 0.0038))
            min_open = pkt_w + (0.0018 if tight_hole else 0.0028)
            target_release_gap = min(cap_open, wall_limit, max(min_open, max_safe_gap))
            rel_lim = float(np.clip((target_release_gap - 0.0053616) / 0.085, 0.0, 1.0))
            if not self._track_prefill_rim:
                self._pending_placement = (b, c, planned_y - 0.5 * pkt_w, planned_y + 0.5 * pkt_w)

            out = dict(base_plan)
            out.update(
                {
                    "valid": p["source_valid"].reshape(1, 1).to(dtype),
                    "count": torch.tensor([[float(k)]], device=device, dtype=dtype),
                    "source_mask": sm,
                    "target_mask": tm,
                    "source_center": source_center,
                    "source_col": source_col,
                    "target_center": target_center,
                    "target_yaw": target_yaw,
                    "placement_local_y": torch.tensor([[float(planned_y)]], device=device, dtype=dtype),
                    "release_limit": torch.tensor([[rel_lim]], device=device, dtype=dtype),
                }
            )
            return out

        planner.forward = _universal_planner

    # ------------------------------------------------------------------
    # 2b. Control Guards: Velocity/Narrow Lean-Latch Hygiene + Disjoint-Pitch Place_q
    # ------------------------------------------------------------------
    def _install_control_guards(self) -> None:
        ctrl = self.actor.base.control
        orig_ctrl_forward = ctrl.forward

        def _guarded_ctrl_forward(p, public, state):
            p_in = p
            state_in = state
            if public.shape[0] == 1 and "source_lean_evidence" in p:
                # If ALL occupied active columns (>=2 active cols, e.g. 2, 3, or 4 cols) are latched as
                # leaning, avoidance_subsets traps the robot on one column. Clear the deadlock while
                # preserving single-column (n_active==1) lean state needed by M29/SV1-3 end-packet grasp!
                lean_sum = float(state["source_lean_state"][0, 4:8].sum().item())
                if lean_sum >= 3.5:
                    self._all_cols_leaning = True
                elif lean_sum >= 1.5 and float(state["source_geometry_known"][0, 0].item()) > 0.5:
                    occ_active = (
                        torch.maximum(
                            p["source_occupancy"].reshape(4, 20),
                            state["source_initial_inventory"].reshape(4, 20),
                        )
                        * (1.0 - state["source_used"].clamp(0, 1).reshape(4, 20))
                    ).sum(-1) > 1.5
                    n_active = int(occ_active.sum().item())
                    if n_active >= 2 and bool(((state["source_lean_state"][0, 4:8] > 0.5) | (~occ_active)).all().item()):
                        self._all_cols_leaning = True
                if self._all_cols_leaning:
                    state_in = dict(state)
                    state_in["source_lean_state"] = torch.zeros_like(state["source_lean_state"])
                ph_idx = int(state_in["phase"][0].argmax().item())
                is_narrow = (
                    (float(p["source_layout_choice"][0, 0].item()) > 0.5)
                    or (float(state_in["source_layout"][0, 0].item()) > 0.5)
                )
                if float(state_in["pose_known"][0, 0].item()) > 0.5:
                    step_dist = float(
                        torch.linalg.vector_norm(public[0, 32:35] - state_in["last_eef"][0]).item()
                    )
                else:
                    step_dist = 999.0
                # Narrow 0.4mm columns cannot lean across a 4.4mm gap, and fast ph=1 flyover
                # creates oblique motion-blur false lean triggers (E04/E05/E06/D04/F07/F17/F22).
                # Only update LeanHazardLatch on wide layout during slow stabilized ph=2 align!
                if self._all_cols_leaning or is_narrow or (ph_idx != 2) or (step_dist > 0.011):
                    p_in = dict(p)
                    p_in["source_lean_evidence"] = torch.zeros_like(p["source_lean_evidence"])

            if self._track_prefill_rim and float(state_in["initial_target_known"][0, 0].item()) < 0.5:
                state_in = dict(state_in)
                state_in["target_reserved"] = torch.zeros_like(state_in["target_reserved"])
                state_in["target_committed"] = torch.zeros_like(state_in["target_committed"])

            # U10: after a successful full-column lift on the opposite outer stack, allow reusing it
            # for the remaining half-column while preserving its lean state for the +1mm grip shift.
            outer_u10 = self._split_outer
            reuse_u10 = bool(
                public.shape[0] == 1
                and outer_u10 is not None
                and float(state["source_committed"].reshape(4, 20)[outer_u10].sum().item()) >= 9.5
                and float(torch.maximum(state["target_committed"], state["target_reserved"]).sum().item()) >= 14.5
                and float(self._fail_tracker["col"][outer_u10].item()) < 0.5
            )
            if reuse_u10:
                state_in = dict(state_in)
                state_in["source_lean_state"] = state_in["source_lean_state"].clone()
                state_in["source_lean_state"][0, [outer_u10, outer_u10 + 4]] = 0.0
                p_in = dict(p_in)
                p_in["source_lean_evidence"] = p_in["source_lean_evidence"].clone()
                p_in["source_lean_evidence"][0, outer_u10] = 0.0

            act, ns, dbg = orig_ctrl_forward(p_in, public, state_in)

            if reuse_u10:
                ns = dict(ns)
                ns["source_lean_state"] = torch.maximum(ns["source_lean_state"], state["source_lean_state"])

            # Never permanently latch noisy uncalibrated step-0 prefill counts into target_committed
            # before initial_target_known locks (fixes advanced DR step-0 overcount in H03/M07/M09/M39!).
            if (
                public.shape[0] == 1
                and float(state["initial_target_known"][0, 0].item()) < 0.5
                and float(state["batches"][0, 0].item()) < 0.5
            ):
                ns = dict(ns)
                ns["target_committed"] = ns["initial_target_mask"].clone()
                ns["target_reserved"] = ns["initial_target_mask"].clone()

            # Record exact committed placement footprint when transitioning observe -> approach
            if (
                public.shape[0] == 1
                and self._track_prefill_rim
                and self._scattered_cols
                and float(state["phase"][0, 0].item()) > 0.5
                and float(ns["phase"][0, 1].item()) > 0.5
            ):
                target_sel = ns["selected_target"][0].view(2, 2, 10).sum(-1)
                pb, pc = divmod(int(target_sel.argmax().item()), 2)
                py_c = float(ns["placement_local_y"][0, 0].item())
                half_c = float(ns["count"][0, 0].item()) * 0.019 / 6.0
                self._pending_placement = (pb, pc, py_c - half_c, py_c + half_c)

            # Apply outward 3mm separation shift for narrow exposed interior columns (Col 1 / Col 2)
            if (
                public.shape[0] == 1
                and abs(self._narrow_outward_sign) > 0.5
                and float(state["phase"][0, 0].item()) > 0.5
                and float(ns["phase"][0, 1].item()) > 0.5
            ):
                ns = dict(ns)
                sh_t = ns["source_shift"].clone()
                sh_t[0, 0] = 0.003 * self._narrow_outward_sign
                ns["source_shift"] = sh_t
                # Require trial_lift to execute the lateral 3mm separation shift on interior columns!
                ns["source_separation_done"] = torch.zeros_like(ns["source_separation_done"])
                self._narrow_outward_sign = 0.0

            # Disjoint-pitch decoupled place_q (F14/F15/F18 + tightened N12):
            # Relax place_q toward 0 deg when pick pitch is steep; for deep-pinch k>=4 packets, try a
            # 75% blended pitch ONLY if target IK reachability (t45_ok & wrist_x_ok) is re-verified,
            # else keep exact 0 deg qpl0!
            if (
                public.shape[0] == 1
                and self._decouple_place_q
                and float(state["phase"][0, 0].item()) > 0.5
                and float(ns["phase"][0, 1].item()) > 0.5
            ):
                ty = ns["target_yaw"]
                zero = torch.zeros_like(ty)
                qyaw = torch.cat((torch.cos(ty / 2.0), zero, zero, torch.sin(ty / 2.0)), -1)
                qpl0 = normalized(qmul(qyaw, ctrl.canonical[None].to(qyaw)))
                ns = dict(ns)
                if float(ns["grasp_pinch"][0, 2].item()) > 0.0115 and float(ns["count"][0, 0].item()) >= 3.5:
                    orig_q = ns["place_q"]
                    qpl0_h = -qpl0 if float((qpl0 * orig_q).sum().item()) < 0.0 else qpl0
                    q_blend = normalized(0.25 * qpl0_h + 0.75 * orig_q)
                    local_g = ctrl.pad_offset[None].to(orig_q) - qrotate(qconj(ns["pick_q"]), ns["grasp_pinch"])
                    place_blend = ns["place"] + qrotate(orig_q, local_g) - qrotate(q_blend, local_g)
                    rp_c = ctrl.reachable_pitch
                    wrist_off = place_blend.new_tensor([[0.0, -0.2265, 0.0]])
                    tgt_wrist_b = place_blend + qrotate(q_blend, wrist_off)
                    tgt_rel_b = tgt_wrist_b - rp_c.shoulder.to(place_blend)
                    th_b = rp_c.target_heights.to(place_blend)
                    t_delta_b = torch.stack((torch.zeros_like(th_b), torch.zeros_like(th_b), th_b), -1)
                    t_rad_b = torch.linalg.vector_norm(tgt_rel_b[:, None, :] + t_delta_b[None, :, :], dim=-1)
                    t45_min_b = rp_c._vertical_min_radius(tgt_rel_b, 0.045)
                    upper_b, forearm_b = 0.1216 + 0.1484, 0.084 + 0.1665
                    rmax_b = min(
                        upper_b + forearm_b - 0.0025,
                        math.sqrt(upper_b**2 + forearm_b**2 + 2.0 * upper_b * forearm_b * math.cos(math.radians(10.0))),
                    )
                    t45_ok_b = bool(
                        (float(t_rad_b[0, :2].amax().item()) <= rmax_b)
                        and (float(t45_min_b[0].item()) >= float(rp_c.radius_min.item()))
                    )
                    dot_q_b = float((q_blend * qpl0_h).sum(-1).abs().clamp(max=1.0).item())
                    blend_pitch_deg = -2.0 * math.degrees(math.acos(dot_q_b))
                    wrist_x_ok_b = (blend_pitch_deg >= -22.0) or (float(tgt_rel_b[0, 0].item()) >= 0.268)
                    if t45_ok_b and wrist_x_ok_b:
                        qpl0 = q_blend
                        ns["place"] = place_blend
                ns["place_q"] = qpl0
                self._decouple_place_q = False

            if (
                public.shape[0] == 1
                and float(state["phase"][0, 0].item()) > 0.5
                and float(ns["phase"][0, 1].item()) > 0.5
            ):
                sel_cols_g = ns["selected_source"][0].detach().cpu().reshape(4, 20).sum(-1)
                self._steep_col_active = bool(float(sel_cols_g[2:].sum().item()) > 0.5)
                sel_col_g = int(sel_cols_g.argmax().item())
                sh_x_g = float(ns["source_shift"][0, 0].item())
                self._inward_pair_descend = bool(
                    int(round(float(ns["count"][0, 0].item()))) == 2
                    and ((sel_col_g == 2 and sh_x_g < -0.002) or (sel_col_g == 1 and sh_x_g > 0.002))
                )
                self._end_packet_active = False

            return act, ns, dbg

        ctrl.forward = _guarded_ctrl_forward

    # ------------------------------------------------------------------
    # 3. Full-Tabletop Public RGB Vision + Wide/Narrow Gap Contrast
    # ------------------------------------------------------------------
    def _install_wide_rgb_vision(self) -> None:
        vision = self.actor.base.vision
        last_src = self._last_src_box
        (src_cands, src_grid), (tgt_coarse_poses, tgt_coarse_grid) = _get_wide_banks()
        src_cands = src_cands.to(self.device)
        src_grid = src_grid.to(self.device)
        tgt_coarse_poses = tgt_coarse_poses.to(self.device)
        tgt_coarse_grid = tgt_coarse_grid.to(self.device)

        # Widen silhouette pixel window so dragged source bins never clip, AND re-patch fast silhouette!
        yy, xx = np.meshgrid(np.arange(45, 205), np.arange(45, 240), indexing="ij")
        vision.silhouette_pixels = torch.tensor(
            np.stack((xx, yy), axis=-1).reshape(-1, 2), dtype=torch.float32, device=self.device
        )
        vision.silhouette_indices = torch.tensor(
            (yy * SIZE + xx).reshape(-1), dtype=torch.long, device=self.device
        )
        patch_fast_silhouette(vision)

        # Capture camera-calibrated 256x256 FRONT RGB + cookie mask ONLY (never overwritten by left_wrist!)
        orig_features_fwd = vision.features.forward
        orig_vision_fwd = vision.forward
        cap_state = {"want_front": False}

        def _capturing_features(rgb: Tensor):
            neutral_out, cookie_out = orig_features_fwd(rgb)
            if cap_state["want_front"] and rgb.shape[0] == 1 and rgb.shape[-2:] == (SIZE, SIZE):
                self._last_front_256 = rgb.detach()
                self._last_cookie_mask = cookie_out.detach()
                vision._last_front_cookie_ref = cookie_out.detach()
                cap_state["want_front"] = False
            return neutral_out, cookie_out

        def _capturing_vision_fwd(*args, **kwargs):
            cap_state["want_front"] = True
            try:
                return orig_vision_fwd(*args, **kwargs)
            finally:
                cap_state["want_front"] = False

        vision.features.forward = _capturing_features
        vision.forward = _capturing_vision_fwd

        # Photometric inter-column shadow-crevice + exposed -X edge discriminator:
        # Separates wide (4.4mm shadow crevice, lum ratio ~0.70-0.75) vs narrow (0.4mm seam, ~1.00-1.08)
        # with 100% accuracy across ALL 2^4 = 16 missing-column subsets, leaning cols, and advanced DR!
        orig_outer = vision._source_outer_edge_score

        def _photometric_crevice_outer_score(cookie: Tensor, centers: Tensor, evidence: Tensor) -> Tensor:
            base_score = orig_outer(cookie, centers, evidence)
            front_t = self._last_front_256
            if front_t is None or cookie.shape[0] != 1:
                return base_score
            lum_map = 0.299 * front_t[:, 0:1] + 0.587 * front_t[:, 1:2] + 0.114 * front_t[:, 2:3]
            # Check wide layout (index 1) adjacent occupied column pairs with 3-point canyon-width probe:
            # In wide (4.4mm canyon), ALL 3 samples (mid - 1.3mm, mid, mid + 1.3mm) sit in dark shadow (~0.72);
            # in narrow (0.4mm seam), even at ci=1 (x=0.0 shared midpoint!), +/-1.3mm land squarely on bright
            # cookie tops (~0.98), completely eliminating narrow->wide false flips (e.g. J02 matcha noC1)!
            occ_w = evidence[0, 1] > 0.34  # [4, 20]
            gap_ratios: list[float] = []
            for ci in range(3):
                both = occ_w[ci] & occ_w[ci + 1]
                if int(both.sum().item()) >= 3:
                    idx_r = torch.nonzero(both, as_tuple=False).squeeze(-1)
                    cx0 = centers[0, 1, ci, idx_r, 0]
                    cx1 = centers[0, 1, ci + 1, idx_r, 0]
                    cy = centers[0, 1, ci, idx_r, 1]
                    z_top = torch.full_like(cy, 0.7805)
                    p0 = torch.stack((cx0, cy, z_top), dim=-1)[None]
                    p1 = torch.stack((cx1, cy, z_top), dim=-1)[None]
                    xm = 0.5 * (cx0 + cx1)
                    pm_c = torch.stack((xm, cy, z_top), dim=-1)[None]
                    pm_l = torch.stack((xm - 0.0013, cy, z_top), dim=-1)[None]
                    pm_r = torch.stack((xm + 0.0013, cy, z_top), dim=-1)[None]
                    l0 = vision.sample(lum_map, p0)[0]
                    l1 = vision.sample(lum_map, p1)[0]
                    lm_c = vision.sample(lum_map, pm_c)[0]
                    lm_l = vision.sample(lum_map, pm_l)[0]
                    lm_r = vision.sample(lum_map, pm_r)[0]
                    # Require ALL 3 samples across the 2.6mm probe span to sit in shadow (max):
                    # in wide (4.4mm canyon), all 3 are dark (~0.72); in narrow (0.4mm seam), at least
                    # one flank lands on a bright cookie top (~0.98), separating wide vs narrow on all pairs!
                    lm_eff = torch.maximum(lm_c, torch.maximum(lm_l, lm_r))
                    top_l = (0.5 * (l0 + l1)).clamp_min(1.0)
                    ratios_r = (lm_eff / top_l).detach().cpu().numpy()
                    gap_ratios.append(float(np.median(ratios_r)))
            if gap_ratios:
                wide_gap_r = float(min(gap_ratios))
                delta = float(np.clip(0.86 - wide_gap_r, -0.25, 0.25))
                bonus = torch.tensor([[-6.0 * delta, +6.0 * delta]], device=base_score.device, dtype=base_score.dtype)
                return base_score + bonus
            # Fallback when NO adjacent columns exist (e.g., single isolated column C2 or C3):
            # check BOTH exposed -X and +X top edges so symmetric single-column localization matches exact center!
            exp_scores = []
            for li in (0, 1):
                occ_l = evidence[0, li] > 0.34  # [4, 20]
                e_vals = []
                for ci in range(4):
                    exp_l = occ_l[ci] & (~occ_l[ci - 1] if ci > 0 else torch.ones_like(occ_l[ci]))
                    exp_r = occ_l[ci] & (~occ_l[ci + 1] if ci < 3 else torch.ones_like(occ_l[ci]))
                    if int(exp_l.sum().item()) >= 3:
                        idx_r = torch.nonzero(exp_l, as_tuple=False).squeeze(-1)
                        cx = centers[0, li, ci, idx_r, 0]
                        cy = centers[0, li, ci, idx_r, 1]
                        z_top = torch.full_like(cy, 0.7805)
                        p_in = torch.stack((cx - 0.021, cy, z_top), dim=-1)[None]
                        p_out = torch.stack((cx - 0.0275, cy, z_top), dim=-1)[None]
                        e_vals.append(float((vision.sample(cookie, p_in) - vision.sample(cookie, p_out)).mean().item()))
                    if int(exp_r.sum().item()) >= 3:
                        idx_r = torch.nonzero(exp_r, as_tuple=False).squeeze(-1)
                        cx = centers[0, li, ci, idx_r, 0]
                        cy = centers[0, li, ci, idx_r, 1]
                        z_top = torch.full_like(cy, 0.7805)
                        p_in = torch.stack((cx + 0.021, cy, z_top), dim=-1)[None]
                        p_out = torch.stack((cx + 0.0275, cy, z_top), dim=-1)[None]
                        e_vals.append(float((vision.sample(cookie, p_in) - vision.sample(cookie, p_out)).mean().item()))
                exp_scores.append(float(np.mean(e_vals)) if e_vals else 0.0)
            return base_score + 0.55 * torch.tensor([exp_scores], device=base_score.device, dtype=base_score.dtype)

        vision._source_outer_edge_score = _photometric_crevice_outer_score

        mid_src_delta = torch.tensor(
            list(product(np.arange(-0.004, 0.0041, 0.001), repeat=2)),
            dtype=torch.float32,
            device=self.device,
        )
        fine_src_delta = torch.tensor(
            list(product(np.arange(-0.001, 0.00101, 0.0005), repeat=2)),
            dtype=torch.float32,
            device=self.device,
        )
        mid_tgt_delta = torch.tensor(
            list(
                product(
                    (-0.012, -0.006, 0.0, 0.006, 0.012),
                    (-0.012, -0.006, 0.0, 0.006, 0.012),
                    (-0.105, -0.052, 0.0, 0.052, 0.105),
                )
            ),
            dtype=torch.float32,
            device=self.device,
        )
        mid2_tgt_delta = torch.tensor(
            list(
                product(
                    (-0.003, 0.0, 0.003),
                    (-0.003, 0.0, 0.003),
                    (-0.035, 0.0, 0.035),
                )
            ),
            dtype=torch.float32,
            device=self.device,
        )
        fine_tgt_delta = vision.target_refine_delta.to(self.device)

        def _score_source_xy(neutral: Tensor, xy_batch: Tensor) -> Tensor:
            xyz = torch.cat((xy_batch, torch.full_like(xy_batch[..., :1], 0.750)), dim=-1)
            points = xyz[:, :, None] + vision.source_sample_local[None, None]
            pts_pair = torch.cat((points, points + 0.01 * vision.source_sample_tangent[None, None]), dim=2)
            pix_pair = vision.project(pts_pair)
            pix, pix2 = pix_pair[:, :, :48], pix_pair[:, :, 48:]
            direction = F.normalize(pix2 - pix, dim=-1, eps=1e-8)
            normal = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
            uv = pix[:, :, None] + vision.edge_pixel_offsets[None, None, :, None, None] * normal[:, :, None]
            grid = (2.0 * uv / (SIZE - 1) - 1.0).reshape(neutral.shape[0], -1, 48 * 4, 2)
            vals = F.grid_sample(neutral, grid, mode="bilinear", align_corners=True)[:, 0].reshape(
                neutral.shape[0], -1, 4, 4, 12
            )
            # 4-side balanced contour contrast: rejects false shifted edges on empty interior bin floor!
            side_c = vals[:, :, :2].mean((-3, -1)) - vals[:, :, 2:].mean((-3, -1))  # [B, N, 4]
            return side_c.mean(-1) + 0.30 * side_c.amin(-1)

        def _wide_source_pose(neutral: Tensor):
            B = neutral.shape[0]
            grid = src_grid.unsqueeze(0).expand(B, -1, -1, -1)
            vals = F.grid_sample(neutral, grid, mode="bilinear", align_corners=True)[:, 0]
            vals = vals.reshape(B, -1, 4, 4, 12)
            side_c = vals[:, :, :2].mean((-3, -1)) - vals[:, :, 2:].mean((-3, -1))  # [B, N, 4]
            coarse_scores = side_c.mean(-1) + 0.30 * side_c.amin(-1)

            # Refine top-6 spatially diverse coarse peaks so empty outer columns + advanced DR never lock false edges!
            s_work = coarse_scores[0].clone()
            best_pose = None
            best_score = None
            for _ in range(6):
                ci = int(s_work.argmax().item())
                if float(s_work[ci].item()) < -5.0:
                    break
                cxy = src_cands[ci : ci + 1]  # [1, 2]
                mid_xy = cxy[:, None] + mid_src_delta[None]
                mid_scores = _score_source_xy(neutral, mid_xy)
                bm = int(mid_scores[0].argmax().item())
                mxy = mid_xy[:, bm]
                fine_xy = mxy[:, None] + fine_src_delta[None]
                fine_scores = _score_source_xy(neutral, fine_xy)
                bf = int(fine_scores[0].argmax().item())
                cand_pose = fine_xy[:, bf]
                cand_score = fine_scores[:, bf]
                if best_score is None or float(cand_score[0].item()) > float(best_score[0].item()):
                    best_pose, best_score = cand_pose, cand_score
                near = (src_cands - cxy).abs().amax(-1) <= 0.015
                s_work = s_work - near.to(s_work.dtype) * 10.0

            assert best_pose is not None and best_score is not None
            pose = best_pose
            score = best_score

            far = (src_cands[None] - pose[:, None]).abs().amax(-1) > 0.010
            alternate = (coarse_scores - (~far).to(coarse_scores.dtype) * 10.0).amax(-1)
            margin = score - alternate
            valid = ((score > 0.25) & (margin > 0.015)).to(score.dtype)

            last_src["xy"] = pose.detach()
            last_src["valid"] = valid.detach()
            return pose, valid, score, margin

        def _source_collision(poses: Tensor) -> Tensor:
            """Exact 2D oriented separating-axis (SAT) collision check against axis-aligned source_bin."""
            if last_src["xy"] is None:
                return torch.zeros(poses.shape[:2], dtype=torch.bool, device=poses.device)
            sxy = last_src["xy"].to(poses)
            sv = (last_src["valid"].to(poses) > 0.5).reshape(-1, 1)
            cos_y = torch.cos(poses[..., 2])
            sin_y = torch.sin(poses[..., 2])
            ac = cos_y.abs()
            as_ = sin_y.abs()
            hx = poses[..., 3] + WALL_HALF
            hy = poses[..., 4] + WALL_HALF
            sx_half = SOURCE_HALF[0] + WALL_HALF
            sy_half = SOURCE_HALF[1] + WALL_HALF
            dx = poses[..., 0] - sxy[:, None, 0]
            dy = poses[..., 1] - sxy[:, None, 1]
            # 4 SAT axes: source X (1,0), source Y (0,1), target U (cos,sin), target V (-sin,cos)
            ov_sx = dx.abs() < (ac * hx + as_ * hy + sx_half - 0.001)
            ov_sy = dy.abs() < (as_ * hx + ac * hy + sy_half - 0.001)
            ov_tu = (cos_y * dx + sin_y * dy).abs() < (hx + ac * sx_half + as_ * sy_half - 0.001)
            ov_tv = (-sin_y * dx + cos_y * dy).abs() < (hy + as_ * sx_half + ac * sy_half - 0.001)
            return sv & ov_sx & ov_sy & ov_tu & ov_tv

        cam_np = vision.camera.detach().cpu().numpy().astype(np.float64)

        def _shadow_state_corners(hx_outer: float, hy_outer: float, yaw: float, cx: float, cy: float, z_lo: float, z_hi: float):
            """Return the 3 physically realizable illumination silhouettes {both, x_lit, y_lit} in local coords."""
            cc, ss = math.cos(yaw), math.sin(yaw)
            dcx, dcy = cam_np[0] - cx, cam_np[1] - cy
            sx = 1.0 if (cc * dcx + ss * dcy) >= 0.0 else -1.0
            sy = 1.0 if (-ss * dcx + cc * dcy) >= 0.0 else -1.0
            top4 = [
                (-hx_outer, -hy_outer, z_hi), (-hx_outer, hy_outer, z_hi),
                (hx_outer, -hy_outer, z_hi), (hx_outer, hy_outer, z_hi),
            ]
            bx2 = [(sx * hx_outer, -hy_outer, z_lo), (sx * hx_outer, hy_outer, z_lo)]
            by2 = [(-hx_outer, sy * hy_outer, z_lo), (hx_outer, sy * hy_outer, z_lo)]
            return (
                np.array(top4 + bx2 + by2, dtype=np.float64),  # both camera-facing exterior walls lit
                np.array(top4 + bx2, dtype=np.float64),        # only +/-X exterior wall lit
                np.array(top4 + by2, dtype=np.float64),        # only +/-Y exterior wall lit
            )

        def _hull_poly_uv_from_local(corners_local: np.ndarray, yaw: float, cx: float, cy: float, z_base: float = 0.0) -> np.ndarray:
            cc, ss = math.cos(yaw), math.sin(yaw)
            rot = np.array([[cc, -ss, 0.0], [ss, cc, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            world = corners_local @ rot.T + np.array([cx, cy, z_base], dtype=np.float64)
            uv = _project_np_fast(world)
            return uv[_hull_indices(uv)]

        def _outline_from_corners(corners_local: np.ndarray, yaw: float, cx: float, cy: float, count: int = 48):
            cc, ss = math.cos(yaw), math.sin(yaw)
            rot = np.array([[cc, -ss, 0.0], [ss, cc, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            uv = _project_np_fast(corners_local @ rot.T + np.array([cx, cy, TARGET_BODY_Z], dtype=np.float64))
            ids = _hull_indices(uv)
            outline = uv[ids]
            outline_next = np.empty_like(outline)
            outline_next[:-1] = outline[1:]
            outline_next[-1] = outline[0]
            edge = outline_next - outline
            length = np.maximum(np.linalg.norm(edge, axis=1), 1e-8)
            ends = np.cumsum(length)
            d = (np.arange(count) + 0.5) * ends[-1] / count
            k = np.searchsorted(ends, d)
            t = (d - (ends - length)[k]) / length[k]
            ids_arr = np.asarray(ids, dtype=np.intp)
            ids_next = np.empty_like(ids_arr)
            ids_next[:-1] = ids_arr[1:]
            ids_next[-1] = ids_arr[0]
            c0 = corners_local[ids_arr[k]]
            c1 = corners_local[ids_next[k]]
            local = c0 * (1.0 - t[:, None]) + c1 * t[:, None]
            local_tangent = c1 - c0
            return local, local_tangent

        def _hull_poly_uv(hx_outer: float, hy_outer: float, yaw: float, cx: float, cy: float, z_vals: tuple[float, ...]) -> np.ndarray:
            corners = np.array(
                list(product((-hx_outer, hx_outer), (-hy_outer, hy_outer), z_vals)),
                dtype=np.float64,
            )
            return _hull_poly_uv_from_local(corners, yaw, cx, cy, 0.0)

        def _rasterize_hull(poly: np.ndarray, pad_px: float = 0.0) -> np.ndarray:
            mask = np.zeros((SIZE, SIZE), dtype=bool)
            x0 = max(0, int(math.floor(float(poly[:, 0].min()) - pad_px - 1.0)))
            x1 = min(SIZE - 1, int(math.ceil(float(poly[:, 0].max()) + pad_px + 1.0)))
            y0 = max(0, int(math.floor(float(poly[:, 1].min()) - pad_px - 1.0)))
            y1 = min(SIZE - 1, int(math.ceil(float(poly[:, 1].max()) + pad_px + 1.0)))
            if x1 < x0 or y1 < y0:
                return mask
            edge = np.empty_like(poly)
            edge[:-1] = poly[1:] - poly[:-1]
            edge[-1] = poly[0] - poly[-1]
            elen = np.maximum(np.linalg.norm(edge, axis=1), 1e-8)
            xx = np.arange(x0, x1 + 1, dtype=np.float64)[None, None, :]
            yy = np.arange(y0, y1 + 1, dtype=np.float64)[None, :, None]
            dx = xx - poly[:, 0:1, None]
            dy = yy - poly[:, 1:2, None]
            sd = (edge[:, 0:1, None] * dy - edge[:, 1:2, None] * dx) / elen[:, None, None]
            mask[y0 : y1 + 1, x0 : x1 + 1] = np.all(sd >= -(0.5 + pad_px), axis=0)
            return mask

        def _eval_box_3d_score(
            fg: Tensor,
            fg_bool: np.ndarray,
            src_excl: np.ndarray,
            b1_mask: np.ndarray,
            pose_t: Tensor,
            lum_map: Tensor | None = None,
        ) -> float:
            """Exact 3-state shadow-aware 3D silhouette (both / x_lit / y_lit) + Lambertian vertical-wall check.

            Separates src_excl (source_bin pixels NEVER count as target TPs, and overlapping poses are rejected)
            from b1_mask (preserves 3D depth occlusion when Box 2 sits in front of Box 1).
            Also enforces Lambertian vertical-wall shading consistency: a real exterior vertical wall (z=0.763m)
            is always darker than the overhead-lit horizontal top rim (z=0.776m), preventing a smaller shifted box
            from masquerading its fake vertical wall on top of a larger box's bright horizontal rim!
            """
            if bool(_source_collision(pose_t[None, None])[0, 0].item()):
                return -10.0
            cx, cy, yaw = float(pose_t[0].item()), float(pose_t[1].item()), float(pose_t[2].item())
            hx_m = float(pose_t[3].item())
            hy_m = float(pose_t[4].item())
            hx_o = hx_m + WALL_HALF
            hy_o = hy_m + WALL_HALF
            excl_out = src_excl | b1_mask

            # Lambertian physical vertical-wall shading penalty (0.0 on all real vertical walls)
            pen_x = 0.0
            pen_y = 0.0
            if lum_map is not None:
                cc, ss = math.cos(yaw), math.sin(yaw)
                dcx, dcy = cam_np[0] - cx, cam_np[1] - cy
                sx = 1.0 if (cc * dcx + ss * dcy) >= 0.0 else -1.0
                sy = 1.0 if (-ss * dcx + cc * dcy) >= 0.0 else -1.0
                ts = np.linspace(-0.80, 0.80, 8, dtype=np.float32)
                # 32 top-rim points (z=TARGET_RIM_Z) + 8 +/-X wall + 8 +/-Y wall (z=0.763)
                pts_l = np.empty((48, 3), dtype=np.float32)
                pts_l[0:8, 0], pts_l[0:8, 1], pts_l[0:8, 2] = -hx_m, ts * hy_m, TARGET_RIM_Z
                pts_l[8:16, 0], pts_l[8:16, 1], pts_l[8:16, 2] = hx_m, ts * hy_m, TARGET_RIM_Z
                pts_l[16:24, 0], pts_l[16:24, 1], pts_l[16:24, 2] = ts * hx_m, -hy_m, TARGET_RIM_Z
                pts_l[24:32, 0], pts_l[24:32, 1], pts_l[24:32, 2] = ts * hx_m, hy_m, TARGET_RIM_Z
                pts_l[32:40, 0], pts_l[32:40, 1], pts_l[32:40, 2] = sx * hx_o, ts * hy_m, 0.763
                pts_l[40:48, 0], pts_l[40:48, 1], pts_l[40:48, 2] = ts * hx_m, sy * hy_o, 0.763
                wx = cx + cc * pts_l[:, 0] - ss * pts_l[:, 1]
                wy = cy + ss * pts_l[:, 0] + cc * pts_l[:, 1]
                pts_t = torch.from_numpy(np.stack((wx, wy, pts_l[:, 2]), axis=-1)).to(lum_map)[None]
                lv = vision.sample(lum_map, pts_t)[0].detach().cpu().numpy()
                rim_l = max(10.0, float(np.median(lv[:32])))
                xw_l = float(np.median(lv[32:40]))
                yw_l = float(np.median(lv[40:48]))
                pen_x = 0.80 * min(0.25, max(0.0, xw_l / rim_l - 0.84))
                pen_y = 0.80 * min(0.25, max(0.0, yw_l / rim_l - 0.84))

            offs = np.array([0.75, 1.75, -0.75, -1.75], dtype=np.float64)[:, None, None]
            best_sc = -10.0
            state_names = ("both", "x_lit", "y_lit")
            state_evals: list[tuple[str, float, np.ndarray]] = []
            uv_batch: list[np.ndarray] = []
            for sname, corners_loc in zip(state_names, _shadow_state_corners(hx_o, hy_o, yaw, cx, cy, TARGET_BODY_Z, TARGET_RIM_Z)):
                poly = _hull_poly_uv_from_local(corners_loc, yaw, cx, cy, 0.0)
                poly_next = np.empty_like(poly)
                poly_next[:-1] = poly[1:]
                poly_next[-1] = poly[0]
                edge = poly_next - poly
                elen = np.maximum(np.linalg.norm(edge, axis=1), 1e-8)
                x0 = max(0, int(math.floor(float(poly[:, 0].min()) - 11.0)))
                x1 = min(SIZE - 1, int(math.ceil(float(poly[:, 0].max()) + 11.0)))
                y0 = max(0, int(math.floor(float(poly[:, 1].min()) - 11.0)))
                y1 = min(SIZE - 1, int(math.ceil(float(poly[:, 1].max()) + 11.0)))
                if x1 < x0 or y1 < y0:
                    continue
                xx = np.arange(x0, x1 + 1, dtype=np.float64)[None, None, :]
                yy = np.arange(y0, y1 + 1, dtype=np.float64)[None, :, None]
                dx = xx - poly[:, 0:1, None]
                dy = yy - poly[:, 1:2, None]
                sd = (edge[:, 0:1, None] * dy - edge[:, 1:2, None] * dx) / elen[:, None, None]
                pred = np.all(sd >= -0.5, axis=0)
                halo = np.all(sd >= -10.0, axis=0)
                src_sub = src_excl[y0 : y1 + 1, x0 : x1 + 1]
                b1_sub = b1_mask[y0 : y1 + 1, x0 : x1 + 1]
                valid_pix = halo & (~src_sub) & (~(b1_sub & (~pred)))
                obs = fg_bool[y0 : y1 + 1, x0 : x1 + 1] & valid_pix
                pred_v = pred & valid_pix
                iou = float(np.count_nonzero(pred_v & obs)) / max(1.0, float(np.count_nonzero(pred_v | obs)))
                # 48-point perimeter edge contrast along polygon (masking outward samples that hit excl_out!)
                ends = np.cumsum(elen)
                d_s = (np.arange(48) + 0.5) * ends[-1] / 48.0
                kk = np.searchsorted(ends, d_s)
                tt = (d_s - (ends - elen)[kk]) / elen[kk]
                p_uv = poly[kk] * (1.0 - tt[:, None]) + poly_next[kk] * tt[:, None]
                tang = edge[kk] / elen[kk, None]
                norm = tang[:, [1, 0]] * [-1.0, 1.0]
                uv_s = p_uv[None] + offs * norm[None]
                uv_batch.append(uv_s)
                state_evals.append((sname, iou, uv_s))
            if uv_batch:
                uv_cat = np.stack(uv_batch, axis=0)  # [S, 4, 48, 2]
                grid = torch.from_numpy((2.0 * uv_cat / (SIZE - 1) - 1.0).astype(np.float32)).to(fg.device).reshape(1, len(uv_batch), -1, 2)
                smp_all = F.grid_sample(fg, grid, mode="bilinear", align_corners=True)[0, 0].reshape(len(uv_batch), 4, 48)
                for si_e, (sname, iou, uv_s) in enumerate(state_evals):
                    smp = smp_all[si_e]
                    out_u = np.clip(np.round(uv_s[2:, :, 0]).astype(int), 0, SIZE - 1)
                    out_v = np.clip(np.round(uv_s[2:, :, 1]).astype(int), 0, SIZE - 1)
                    out_ok = torch.from_numpy((~excl_out[out_v, out_u]).astype(np.float32)).to(fg.device)
                    in_mean = smp[:2].mean()
                    out_mean = (smp[2:] * out_ok).sum() / out_ok.sum().clamp_min(1.0)
                    ec = float((in_mean - out_mean).item())
                    lam_pen = (pen_x if sname in ("both", "x_lit") else 0.0) + (pen_y if sname in ("both", "y_lit") else 0.0)
                    sc = 0.55 * ec + 0.45 * iou - lam_pen
                    if sc > best_sc:
                        best_sc = sc
            return best_sc

        def _score_target_poses(fg: Tensor, base_pose: Tensor, deltas: Tensor, excl_t: Tensor | None = None):
            hy = float(base_pose[4].item())
            yaw0 = float(base_pose[2].item())
            cx, cy = float(base_pose[0].item()), float(base_pose[1].item())
            locs, tans = [], []
            for corners_loc in _shadow_state_corners(0.063 + WALL_HALF, hy + WALL_HALF, yaw0, cx, cy, 0.0, 0.026):
                l_np, t_np = _outline_from_corners(corners_loc, yaw0, cx, cy, count=48)
                locs.append(l_np)
                tans.append(t_np)
            loc_3 = torch.from_numpy(np.concatenate(locs, axis=0).astype(np.float32)).to(fg.device)[None, None]
            tan_3 = torch.from_numpy(np.concatenate(tans, axis=0).astype(np.float32)).to(fg.device)[None, None]
            loc_pair = torch.cat((loc_3, loc_3 + 0.01 * tan_3), dim=2)

            poses = base_pose[None, None, :].expand(1, deltas.shape[0], 7).clone()
            poses[..., :3] = poses[..., :3] + deltas[None]
            col = _source_collision(poses)
            keep = ~col[0]
            has_keep = bool(keep.any().item())
            eval_poses = poses[:, keep] if has_keep else poses
            pix_pair = vision.project(vision._rotate_local(loc_pair, eval_poses))
            pix, pix2 = pix_pair[:, :, :144], pix_pair[:, :, 144:]
            direction = F.normalize(pix2 - pix, dim=-1, eps=1e-8)
            normal = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
            uv = pix[:, :, None] + vision.edge_pixel_offsets[None, None, :, None, None] * normal[:, :, None]
            grid_4 = 2.0 * uv / (SIZE - 1) - 1.0
            grid = grid_4.reshape(1, -1, 144 * 4, 2)
            sample = F.grid_sample(fg, grid, mode="bilinear", align_corners=True)[:, 0].reshape(1, -1, 4, 3, 48)
            if excl_t is not None:
                grid_out = grid_4[:, :, 2:, :, :].reshape(1, -1, 144 * 2, 2)
                ex_s = F.grid_sample(excl_t, grid_out, mode="nearest", align_corners=True)[:, 0].reshape(1, -1, 2, 3, 48)
                out_w = (ex_s < 0.5).to(sample.dtype)
                out_m = (sample[:, :, 2:, :, :] * out_w).sum((-3, -1)) / out_w.sum((-3, -1)).clamp_min(1.0)
                sc_3 = sample[:, :, :2, :, :].mean((-3, -1)) - out_m  # [1, M, 3]
            else:
                sc_3 = sample[:, :, :2, :, :].mean((-3, -1)) - sample[:, :, 2:, :, :].mean((-3, -1))  # [1, M, 3]
            score = sc_3.amax(-1)
            if not has_keep:
                score = score - 10.0
            best_i = int(score.argmax(-1).item())
            best_p = eval_poses[0, best_i].clone()
            # Keep yaw strictly inside [-pi/2, +pi/2] (tray has 180-deg symmetry; prevents +/-94 deg wrap bug!)
            yv = float(best_p[2].item())
            while yv > 0.5 * math.pi:
                yv -= math.pi
            while yv < -0.5 * math.pi:
                yv += math.pi
            best_p[2] = yv
            return best_p, score[0, best_i]

        all_target_shapes = (
            (0.035, 5.0, TARGET_PITCH),
            (0.040, 5.0, 0.012),
            (0.0508333333333333, 10.0, TARGET_PITCH),
            (0.070, 10.0, 0.012),
        )

        def _refine_one_shape(
            fg: Tensor,
            fg_bool: np.ndarray,
            src_excl: np.ndarray,
            b1_mask: np.ndarray,
            peak_pose: Tensor,
            excl_t: Tensor | None = None,
            lum_map: Tensor | None = None,
        ):
            p_mid, _ = _score_target_poses(fg, peak_pose, mid_tgt_delta, excl_t)
            p_mid2, _ = _score_target_poses(fg, p_mid, mid2_tgt_delta, excl_t)
            p_fine, edge_v = _score_target_poses(fg, p_mid2, fine_tgt_delta, excl_t)
            comb = _eval_box_3d_score(fg, fg_bool, src_excl, b1_mask, p_fine, lum_map)
            return p_fine, comb, float(edge_v.item())

        def _refine_all_shapes(
            fg: Tensor,
            fg_bool: np.ndarray,
            src_excl: np.ndarray,
            b1_mask: np.ndarray,
            seed_pose: Tensor,
            seed_comb: float,
            excl_t: Tensor | None = None,
            lum_map: Tensor | None = None,
        ):
            best_p, best_c = seed_pose, seed_comb
            hy0 = float(seed_pose[4].item())
            yaw0 = float(seed_pose[2].item())
            yaw_perp = yaw0 - 0.5 * math.pi if yaw0 > 0.0 else yaw0 + 0.5 * math.pi
            for yaw_try in (yaw0, yaw_perp):
                same_yaw = abs(yaw_try - yaw0) < 1e-3
                vx, vy = -math.sin(yaw_try), math.cos(yaw_try)
                for hy_c, rows_c, pitch_c in all_target_shapes:
                    if same_yaw and abs(hy_c - hy0) < 0.001:
                        continue
                    dhy = hy_c - hy0
                    # Test center + both edge-aligned +/-dhy shifts for ALL same-yaw shape transitions
                    # (including 5mm 0.035<->0.040 transitions like E13/F14!) using local mid2->fine so
                    # already-localized boxes never jump off-target on a false wide shift!
                    shifts = (0.0, dhy, -dhy) if same_yaw else (0.0,)
                    for sh in shifts:
                        alt = seed_pose.clone()
                        alt[0] = alt[0] + sh * vx
                        alt[1] = alt[1] + sh * vy
                        alt[2] = yaw_try
                        alt[4], alt[5], alt[6] = hy_c, rows_c, pitch_c
                        if same_yaw:
                            p_m2, _ = _score_target_poses(fg, alt, mid2_tgt_delta, excl_t)
                            a_p, _ = _score_target_poses(fg, p_m2, fine_tgt_delta, excl_t)
                            a_c = _eval_box_3d_score(fg, fg_bool, src_excl, b1_mask, a_p, lum_map)
                            if a_c > best_c + 1e-4:
                                best_p, best_c = a_p, a_c
                            if abs(dhy) > 0.010:
                                a_p2, a_c2, _ = _refine_one_shape(fg, fg_bool, src_excl, b1_mask, alt, excl_t, lum_map)
                                if a_c2 > best_c + 1e-4:
                                    best_p, best_c = a_p2, a_c2
                        else:
                            a_p, a_c, _ = _refine_one_shape(fg, fg_bool, src_excl, b1_mask, alt, excl_t, lum_map)
                            if a_c > best_c + 1e-4:
                                best_p, best_c = a_p, a_c
            return best_p, torch.tensor(best_c, device=fg.device, dtype=fg.dtype)

        def _wide_target_pose(neutral: Tensor):
            assert neutral.shape[0] == 1
            ck = self._last_cookie_mask
            if ck is not None and ck.shape == neutral.shape:
                fg = torch.maximum(neutral, ck.to(neutral))
            else:
                fg = neutral
            fg_bool = (fg[0, 0] > 0.5).detach().cpu().numpy()
            ft = self._last_front_256
            lum_map = (
                (0.299 * ft[:, 0:1] + 0.587 * ft[:, 1:2] + 0.114 * ft[:, 2:3]).to(fg)
                if (ft is not None and ft.shape[-2:] == (SIZE, SIZE))
                else None
            )

            # Build source-bin exclusion mask (source pixels NEVER count as target foreground!)
            if last_src["xy"] is not None and float(last_src["valid"][0].item()) > 0.5:
                sxy_np = last_src["xy"][0].detach().cpu().numpy()
                src_poly = _hull_poly_uv(
                    SOURCE_HALF[0] + WALL_HALF, SOURCE_HALF[1] + WALL_HALF,
                    0.0, float(sxy_np[0]), float(sxy_np[1]), (0.750, 0.785),
                )
                src_excl = _rasterize_hull(src_poly, pad_px=2.5)
            else:
                src_excl = np.zeros((SIZE, SIZE), dtype=bool)
            empty_b1 = np.zeros((SIZE, SIZE), dtype=bool)
            src_excl_t = torch.from_numpy(src_excl.astype(np.float32)).to(fg)[None, None]
            fg_nosrc = fg * torch.from_numpy((~src_excl).astype(np.float32)).to(fg)[None, None]

            col = _source_collision(tgt_coarse_poses[None])
            keep1 = ~col[0]
            s_work = torch.full((tgt_coarse_poses.shape[0],), -10.0, device=fg.device, dtype=fg.dtype)
            if bool(keep1.any().item()):
                grid1 = tgt_coarse_grid[keep1].unsqueeze(0)
                sample = F.grid_sample(fg_nosrc, grid1, mode="bilinear", align_corners=True)[:, 0].reshape(1, -1, 4, 16)
                s_work[keep1] = sample[0, :, :2].mean((-1, -2)) - sample[0, :, 2:].mean((-1, -2))

            # Box 1: orientation-aware NMS so 90deg-rotated shapes at the same XY NEVER suppress each other!
            top1_cands: list[tuple[float, Tensor]] = []
            for _ in range(8):
                idx = int(s_work.argmax().item())
                if float(s_work[idx].item()) < -5.0:
                    break
                p_ref, comb, _ = _refine_one_shape(fg, fg_bool, src_excl, empty_b1, tgt_coarse_poses[idx], src_excl_t, lum_map)
                top1_cands.append((comb, p_ref))
                d_xy2 = (tgt_coarse_poses[:, :2] - tgt_coarse_poses[idx, :2][None]).square().sum(-1)
                d_yaw = (tgt_coarse_poses[:, 2] - tgt_coarse_poses[idx, 2]).abs()
                d_yaw = torch.minimum(d_yaw, math.pi - d_yaw)
                near1 = (d_xy2 <= 0.024**2) & (d_yaw <= 0.45)
                s_work = s_work - near1.to(s_work.dtype) * 10.0
            top1_cands.sort(key=lambda item: item[0], reverse=True)
            best_pose1 = None
            best_val1 = None
            for comb, p_cand in top1_cands[:2]:
                p_all, v_all = _refine_all_shapes(fg, fg_bool, src_excl, empty_b1, p_cand, comb, src_excl_t, lum_map)
                if best_val1 is None or float(v_all.item()) > float(best_val1.item()):
                    best_pose1, best_val1 = p_all, v_all
            assert best_pose1 is not None and best_val1 is not None
            pose1 = best_pose1[None]
            value1 = best_val1[None]

            # Box 2: mask Box 1 ONLY on outward edge/halo probes — NEVER erase fg inside Box 2
            # (preserves 3D depth occlusion when Box 2 sits in front of Box 1 in camera perspective!),
            # while keeping src_excl completely forbidden inside AND outside Box 2!
            b1_poly = _hull_poly_uv(
                float(best_pose1[3].item()) + WALL_HALF,
                float(best_pose1[4].item()) + WALL_HALF,
                float(best_pose1[2].item()),
                float(best_pose1[0].item()),
                float(best_pose1[1].item()),
                (TARGET_BODY_Z, TARGET_RIM_Z),
            )
            b1_mask = _rasterize_hull(b1_poly, pad_px=0.5)
            excl2 = src_excl | b1_mask
            excl2_t = torch.from_numpy(excl2.astype(np.float32)).to(fg)[None, None]
            fg2_coarse = fg_nosrc * torch.from_numpy((~b1_mask).astype(np.float32)).to(fg)[None, None]

            # Restrict Box 2 strictly to Box 1's exact tray shape AND non-overlapping 2D SAT poses
            # (prevents Box 2 from latching onto an r=10 phantom straddling Box 1 + Box 2 in M17/M35/M48/J08!).
            same_shape_c = (tgt_coarse_poses[:, 4] - pose1[0, 4]).abs() < 0.004
            y1_c = pose1[0, 2]
            c1_c, s1_c = torch.cos(y1_c), torch.sin(y1_c)
            u1_c = torch.stack((c1_c, s1_c))
            v1_c = torch.stack((-s1_c, c1_c))
            y2_c = tgt_coarse_poses[:, 2]
            c2_c, s2_c = torch.cos(y2_c), torch.sin(y2_c)
            u2_c = torch.stack((c2_c, s2_c), dim=-1)
            v2_c = torch.stack((-s2_c, c2_c), dim=-1)
            d_c = tgt_coarse_poses[:, :2] - pose1[0, :2][None]
            hx1_c, hy1_c = pose1[0, 3] + WALL_HALF, pose1[0, 4] + WALL_HALF
            hx2_c, hy2_c = tgt_coarse_poses[:, 3] + WALL_HALF, tgt_coarse_poses[:, 4] + WALL_HALF
            # Project onto 4 SAT axes
            ax_u1 = (d_c @ u1_c).abs() / (hx1_c + (u2_c @ u1_c).abs() * hx2_c + (v2_c @ u1_c).abs() * hy2_c).clamp_min(0.01)
            ax_v1 = (d_c @ v1_c).abs() / (hy1_c + (u2_c @ v1_c).abs() * hx2_c + (v2_c @ v1_c).abs() * hy2_c).clamp_min(0.01)
            ax_u2 = (d_c * u2_c).sum(-1).abs() / (hx2_c + (u2_c @ u1_c).abs() * hx1_c + (u2_c @ v1_c).abs() * hy1_c).clamp_min(0.01)
            ax_v2 = (d_c * v2_c).sum(-1).abs() / (hy2_c + (v2_c @ u1_c).abs() * hx1_c + (v2_c @ v1_c).abs() * hy1_c).clamp_min(0.01)
            sep_c = torch.maximum(torch.maximum(ax_u1, ax_v1), torch.maximum(ax_u2, ax_v2))
            keep2 = same_shape_c & (sep_c >= 0.88) & (~col[0])
            s_work2 = torch.full((tgt_coarse_poses.shape[0],), -10.0, device=fg.device, dtype=fg.dtype)
            if bool(keep2.any().item()):
                grid2 = tgt_coarse_grid[keep2].unsqueeze(0)
                sample2 = F.grid_sample(fg2_coarse, grid2, mode="bilinear", align_corners=True)[:, 0].reshape(1, -1, 4, 16)
                s_work2[keep2] = sample2[0, :, :2].mean((-1, -2)) - sample2[0, :, 2:].mean((-1, -2))
            top2_cands: list[tuple[float, Tensor]] = []
            for _ in range(8):
                idx = int(s_work2.argmax().item())
                if float(s_work2[idx].item()) < -5.0:
                    break
                p_ref, comb, _ = _refine_one_shape(fg, fg_bool, src_excl, b1_mask, tgt_coarse_poses[idx], excl2_t, lum_map)
                top2_cands.append((comb, p_ref))
                d_xy2 = (tgt_coarse_poses[:, :2] - tgt_coarse_poses[idx, :2][None]).square().sum(-1)
                d_yaw = (tgt_coarse_poses[:, 2] - tgt_coarse_poses[idx, 2]).abs()
                d_yaw = torch.minimum(d_yaw, math.pi - d_yaw)
                near2 = (d_xy2 <= 0.024**2) & (d_yaw <= 0.45)
                s_work2 = s_work2 - near2.to(s_work2.dtype) * 10.0
            top2_cands.sort(key=lambda item: item[0], reverse=True)
            best_pose2 = None
            best_val2 = None
            for comb, p_cand in top2_cands[:3]:
                # Keep Box 2 strictly within Box 1's exact tray shape; also test perpendicular yaw (90 deg flip)
                if best_val2 is None or comb > float(best_val2.item()):
                    best_pose2, best_val2 = p_cand, torch.tensor(comb, device=fg.device, dtype=fg.dtype)
                yaw_p2 = float(p_cand[2].item())
                yaw_perp2 = yaw_p2 - 0.5 * math.pi if yaw_p2 > 0.0 else yaw_p2 + 0.5 * math.pi
                alt2 = p_cand.clone()
                alt2[2] = yaw_perp2
                a_p2, a_c2, _ = _refine_one_shape(fg, fg_bool, src_excl, b1_mask, alt2, excl2_t, lum_map)
                if a_c2 > float(best_val2.item()) + 1e-4:
                    best_pose2, best_val2 = a_p2, torch.tensor(a_c2, device=fg.device, dtype=fg.dtype)
            if best_pose2 is None:
                best_pose2 = tgt_coarse_poses[0]
                best_val2 = torch.tensor(-10.0, device=neutral.device, dtype=neutral.dtype)
            pose2 = best_pose2[None]
            value2 = best_val2[None]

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

            src_col2 = _source_collision(pose2[:, None])[:, 0]
            same_family = (pose2[:, 4] - pose1[:, 4]).abs() < 0.008
            valid1 = value1 > 0.36
            valid2 = (
                (value2 > 0.40)
                & (value2 > 0.52 * value1)
                & (separation_ratio > 0.72)
                & valid1
                & (~src_col2)
                & same_family
            )
            valid = torch.stack((valid1, valid2), dim=1).to(values.dtype)
            # Confirm visible cookies inside a single tray from calibrated front RGB before refining
            # size, pose, row count, and pitch directly on the gray top rim (cookie-color invariant).
            self._track_prefill_rim = False
            # Reconsider a weak overlapping second silhouette that may reuse one side of the first tray.
            suspect_duplicate = (
                bool(valid2.item())
                and float(separation_ratio.item()) < 0.95
                and float(value2.item()) < 0.60 * float(value1.item())
            )
            if ft is not None and bool(valid1.item()) and (not bool(valid2.item()) or suspect_duplicate):
                _, material = vision.features(ft)
                inside = b1_mask & (~src_excl)
                if suspect_duplicate:
                    interior = _hull_poly_uv(
                        float(best_pose1[3]) - WALL_HALF,
                        float(best_pose1[4]) - WALL_HALF,
                        float(best_pose1[2]),
                        float(best_pose1[0]),
                        float(best_pose1[1]),
                        (TARGET_RIM_Z,),
                    )
                    inside &= _rasterize_hull(interior, pad_px=-0.5)
                if np.count_nonzero(material[0, 0].detach().cpu().numpy()[inside] > 0.5) >= (20 if suspect_duplicate else 15):
                    if suspect_duplicate:
                        valid[0, 1] = 0.0
                    fitted = _fit_prefill_rim(ft, poses[0, 0], all_target_shapes)
                    # Changing row capacity must also agree with the 3D outline score
                    if float(fitted[5]) != float(best_pose1[5]):
                        fit_score = _eval_box_3d_score(fg, fg_bool, src_excl, empty_b1, fitted, lum_map)
                        if fit_score < float(value1.item()):
                            fitted = best_pose1
                    if not bool(_source_collision(fitted[None, None]).item()):
                        poses[0, 0] = fitted
                        self._track_prefill_rim = True
            swap = (
                (valid[:, 1] > valid[:, 0])
                | ((valid[:, 1] == valid[:, 0]) & (poses[:, 1, 1] < poses[:, 0, 1]))
            ).to(torch.long)
            order = torch.stack((swap, 1 - swap), dim=1)
            poses = torch.gather(poses, 1, order[..., None].expand(-1, -1, 7))
            values = torch.gather(values, 1, order)
            valid = torch.gather(valid, 1, order)
            return poses, valid, values

        vision._source_pose = _wide_source_pose
        vision._target_pose = _wide_target_pose

        fv = self._fast_vision

        def _wide_local_target_refresh(vis, neutral: Tensor, memory: Tensor, t_valid_mem: Tensor, hand_far: Tensor):
            tracked = memory.clone()
            # Never drift target pose during initial pre-pick observation before the first batch starts
            if float(self.state["batches"][0, 0].item()) < 0.5 and float(self.state["phase"][0, 0].item()) > 0.5:
                return tracked
            ck = self._last_cookie_mask
            fg = torch.maximum(neutral, ck.to(neutral)) if (ck is not None and ck.shape == neutral.shape) else neutral
            for bi in range(2):
                if float(t_valid_mem[0, bi].item()) <= 0.5 or not bool(hand_far[0, bi].item()):
                    continue
                box = memory[0, bi]
                if bi not in fv._tgt_local_cache:
                    locs_r, tans_r = [], []
                    for corners_loc in _shadow_state_corners(
                        float(box[3].item()) + WALL_HALF,
                        float(box[4].item()) + WALL_HALF,
                        float(box[2].item()),
                        float(box[0].item()),
                        float(box[1].item()),
                        0.0,
                        0.026,
                    ):
                        l_np, t_np = _outline_from_corners(
                            corners_loc, float(box[2].item()), float(box[0].item()), float(box[1].item()), count=48
                        )
                        locs_r.append(l_np)
                        tans_r.append(t_np)
                    fv._tgt_local_cache[bi] = (
                        torch.tensor(np.concatenate(locs_r, axis=0), dtype=torch.float32, device=fg.device)[None],
                        torch.tensor(np.concatenate(tans_r, axis=0), dtype=torch.float32, device=fg.device)[None],
                    )
                local, tangent = fv._tgt_local_cache[bi]
                poses = box[None, None, :].expand(1, vis.target_refine_count, 7)
                changed = poses[..., :3] + vis.target_refine_delta[None]
                poses = torch.cat((changed, poses[..., 3:]), dim=-1)
                pix = vis.project(vis._rotate_local(local[:, None], poses))
                pix2 = vis.project(vis._rotate_local((local + 0.01 * tangent)[:, None], poses))
                direction = F.normalize(pix2 - pix, dim=-1, eps=1e-8)
                normal = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
                uv = pix[:, :, None] + vis.edge_pixel_offsets[None, None, :, None, None] * normal[:, :, None]
                grid = (2.0 * uv / (SIZE - 1) - 1.0).reshape(1, -1, 144 * 4, 2)
                sample = F.grid_sample(fg, grid, mode="bilinear", align_corners=True)[:, 0].reshape(
                    1, -1, 4, 3, 48
                )
                sc_3 = sample[:, :, :2, :, :].mean((-3, -1)) - sample[:, :, 2:, :, :].mean((-3, -1))
                score = sc_3.amax(-1) - _source_collision(poses).to(sc_3.dtype) * 10.0
                # Hysteresis vs zero-delta pose (center of symmetric target_refine_delta) prevents
                # random-walk drift on prefilled trays while snapping instantly to real nudges!
                zero_i = int((vis.target_refine_delta.abs().sum(-1)).argmin().item())
                cur_sc = float(score[0, zero_i].item())
                best_i = int(score.argmax(-1).item())
                best_sc = float(score[0, best_i].item())
                if best_sc > 0.55 and best_sc >= cur_sc + 0.018:
                    new_pose = poses[0, best_i, :3].clone()
                    if self._track_prefill_rim and self._last_front_256 is not None:
                        if not _rim_motion_visible(self._last_front_256, box, new_pose):
                            continue
                    yv = float(new_pose[2].item())
                    while yv > 0.5 * math.pi:
                        yv -= math.pi
                    while yv < -0.5 * math.pi:
                        yv += math.pi
                    new_pose[2] = yv
                    tracked[0, bi, :3] = new_pose
            return tracked

        fv._fast_local_target_refresh = _wide_local_target_refresh

    # ------------------------------------------------------------------
    # 4. Phase-Aware Critically-Damped High-Speed Turbo Controller (1x / 2x / 3x)
    # ------------------------------------------------------------------
    def act(self, observation, task=""):
        # Ultra-fast 1x Tier-1 direct path (~0.4 us overhead) when no phase hooks are active
        mc = self._motion_cache
        s = self._hw_speed
        in_t1 = mc.valid and (mc.phase_idx in _MOTION_PHASES)
        if in_t1 and s <= 1.001:
            pre_ph = mc.phase_idx
            if (
                pre_ph in (7, 10, 11, 13)
                or (pre_ph == 9 and not self._over_gap_lifted)
                or (
                    pre_ph == 8
                    and mc.age < 32.0
                    and not self._over_gap
                    and not self._rim_pair
                    and not self._angled_packet
                )
            ):
                return V27Policy.act(self, observation, task)
            if (
                pre_ph == 6
                or (pre_ph == 5 and mc.age < 75.0)
                or (pre_ph == 4 and mc.age < 85.0 and not self._end_packet_active)
            ):
                act = V27Policy.act(self, observation, task)
                if mc.valid and mc.phase_idx == 13:
                    if pre_ph == 5 and int(round(float(mc.count))) == 5:
                        frc_j = observation["observation.force"]
                        if min(float(frc_j[12]), float(frc_j[13])) > 1.5:
                            gap_j = 0.0053616 + 0.085 * float(observation["observation.state"][7])
                            if gap_j > 5 * (0.019 / 3.0) + 0.004:
                                self._front_jammed = True
                    sel_src = self.state["selected_source"][0].detach().cpu()
                    self._fail_tracker["slot"] = self._fail_tracker["slot"] + 2.0 * sel_src.to(self._fail_tracker["slot"])
                    sel_cols = (sel_src.reshape(4, 20).sum(-1) > 0.5).to(self._fail_tracker["col"])
                    self._fail_tracker["col"] = self._fail_tracker["col"] + sel_cols
                return act

        # Cache resized public front RGB [1, 3, 256, 256] when vision runs (for top-face prefill analysis)
        pre_ph = int(mc.phase_idx) if in_t1 else int(self.state["phase"][0].argmax().item())
        if (not in_t1) and (pre_ph not in (1, 2)) and ("observation.images.front" in observation):
            fr = observation["observation.images.front"]
            if fr is not None and fr.size > 0 and float(fr.max()) > 1.0:
                img_t = torch.from_numpy(np.ascontiguousarray(fr)).permute(2, 0, 1).float()[None].to(self.device)
                if float(self.state["calibration_active"][0, 0].item()) > 0.5:
                    h_mat = self.state["calibration_front_h"].reshape(1, 3, 3).to(img_t)
                    queries = self._fast_vision._renderer.front_plane_queries.to(img_t)
                    proj = torch.einsum("bij,hwj->bhwi", h_mat, queries)
                    den = proj[..., 2:]
                    den = torch.where(den.abs() > 1e-8, den, torch.ones_like(den) * 1e-8)
                    img_t = F.grid_sample(img_t, proj[..., :2] / den, align_corners=True, padding_mode="zeros")
                self._last_front_256 = (
                    img_t
                    if img_t.shape[-2:] == (SIZE, SIZE)
                    else F.interpolate(img_t, (SIZE, SIZE), mode="bilinear", align_corners=False)
                )

        if pre_ph != 0 and self._previous_back_rows is not None:
            self._previous_back_rows = None
        if s > 1.001 or (pre_ph == 8 and in_t1 and mc.age >= 58):
            eef = observation["observation.eef_pose"]
            ex, ey, ez = float(eef[0]), float(eef[1]), float(eef[2])
            if self._prev_eef_turbo is not None:
                odx = ex - self._prev_eef_turbo[0]
                ody = ey - self._prev_eef_turbo[1]
                odz = ez - self._prev_eef_turbo[2]
                self._prev_eef_turbo[0] = ex
                self._prev_eef_turbo[1] = ey
                self._prev_eef_turbo[2] = ez
            else:
                odx = ody = odz = 0.0
                self._prev_eef_turbo = np.array([ex, ey, ez], dtype=np.float64)
        if s > 1.001:
            if in_t1:
                pick = mc.pick
                place = mc.place
                pick_q = mc.pick_q
                place_q = mc.place_q
                src_shift = mc.source_shift
                t_low = mc.transport_lowered
                route_act = mc.route_active > 0.5
                # Copy place[2] before any post-step +0.021 lift could mutate mc.place[2] in-place
                place_x, place_y, place_z = float(place[0]), float(place[1]), float(place[2])
            else:
                pick = self.state["pick"][0].detach().cpu().numpy().astype(np.float64)
                place = self.state["place"][0].detach().cpu().numpy().astype(np.float64)
                pick_q = self.state["pick_q"][0].detach().cpu().numpy().astype(np.float64)
                place_q = self.state["place_q"][0].detach().cpu().numpy().astype(np.float64)
                src_shift = self.state["source_shift"][0].detach().cpu().numpy().astype(np.float64)
                t_low = float(self.state["transport_lowered"][0, 0].item())
                route_act = False
                place_x, place_y, place_z = float(place[0]), float(place[1]), float(place[2])

        # Base action computed for 1x normalization (0.025 m/step, 0.10 rad/step)
        # Fast fallen-cookie bailout:
        # - In ph=4 (descend): if stuck >5mm above pick_z after 85 steps (blocked by flat fallen cookie), bail!
        # - In ph=5 (close): healthy close finishes in 15..75 steps; bail at 85 steps (saves 135 steps/hang)!
        if pre_ph == 4:
            cur_age = float(mc.age if in_t1 else self.state["age"][0, 0].item())
            if cur_age >= 85.0:
                cur_ez = float(observation["observation.eef_pose"][2])
                cur_pz = float(mc.pick[2] if in_t1 else self.state["pick"][0, 2].item())
                if cur_ez > cur_pz + 0.005:
                    if in_t1:
                        mc.age = 225.0
                    self.state["age"] = torch.full_like(self.state["age"], 225.0)
        elif pre_ph == 5:
            cur_age = float(mc.age if in_t1 else self.state["age"][0, 0].item())
            if cur_age >= 75.0:
                frc5 = observation["observation.force"]
                min_f5 = min(float(frc5[12]), float(frc5[13]))
                cur_k5 = float(mc.count if in_t1 else self.state["count"][0, 0].item())
                if min_f5 < 0.04:
                    bail_age = 75.0 if (cur_k5 <= 5.5 or s > 1.05) else 115.0
                elif cur_k5 <= 5.5:
                    bail_age = 95.0
                else:
                    bail_age = 175.0 if s <= 1.05 else 125.0
                if cur_age >= bail_age:
                    if in_t1:
                        mc.age = 225.0
                    self.state["age"] = torch.full_like(self.state["age"], 225.0)

        # Scattered tray / exposed narrow interior column verify recovery: if hand is already clear and
        # stationary view is still inconclusive, recover cleanly with reserved footprint intact.
        if (
            pre_ph == 12
            and float(self.state["age"][0, 0].item()) >= 16.0
            and float(self.state["stable"][0, 0].item()) < 0.5
            and max(float(observation["observation.force"][12]), float(observation["observation.force"][13])) < 0.12
        ):
            lateral_12 = (
                float(self.state["source_layout"][0, 0].item()) > 0.5
                and float(self.state["count"][0, 0].item()) > 1.5
                and float(self.state["selected_source"][0, 20:60].sum().item()) > 0.5
                and abs(float(self.state["source_shift"][0, 0].item())) > 0.002
            )
            wait_12 = 16.0 if float(self.state["count"][0, 0].item()) <= 3.5 else 32.0
            split_12 = (
                self._split_outer is not None
                and float((self.state["target_reserved"] * self.state["selected_target"]).sum().item()) >= 4.5
            )
            if split_12 or lateral_12 or (
                self._track_prefill_rim
                and self._scattered_cols
                and float(self.state["age"][0, 0].item()) >= wait_12
            ):
                self.state["age"] = torch.full_like(self.state["age"], 101.0)

        # Saturated shoulder / wrist-roll stop during transport (e.g. M46 near y=0.009m at +82mm hover):
        # drop to the standard +45mm lower transport waypoint (and add -7.5 deg compensated tool tilt if
        # wrist roll q[5] is against its mechanical stop) so transport never stalls!
        if pre_ph == 8 and in_t1 and mc.age >= 32 and mc.transport_lowered < 0.5 and mc.route_active < 0.5:
            eef8 = observation["observation.eef_pose"]
            xy_t8 = math.hypot(float(eef8[0]) - mc.place[0], float(eef8[1]) - mc.place[1])
            q_st = observation["observation.state"]
            frc8 = observation["observation.force"]
            shoulder_hit = (
                0.006 <= xy_t8 < 0.020
                and float(q_st[1]) > 1.55
                and min(float(frc8[12]), float(frc8[13])) > 0.20
                and abs(float(mc.pick_q[0]) - 0.5) < 0.001
                and abs(float(np.dot(eef8[3:7], mc.place_q))) > 0.990
            )
            stalled_high = (
                mc.age >= 60
                and 0.005 <= xy_t8 < 0.022
                and math.sqrt(odx * odx + ody * ody + odz * odz) < 0.0006
            )
            if shoulder_hit or stalled_high:
                if float(q_st[5]) > 0.69:
                    half_r = math.radians(-7.5) / 2.0
                    q_tilt = _qmul_np(mc.place_q, np.array([math.cos(half_r), 0.0, 0.0, math.sin(half_r)]))
                    mc.place += _qrot_np(mc.place_q, mc.group_local) - _qrot_np(q_tilt, mc.group_local)
                    mc.place_q = q_tilt
                mc.transport_lowered = 1.0
                self.state["transport_lowered"] = torch.ones_like(self.state["transport_lowered"])
                if s > 1.001:
                    place_x, place_y, place_z = float(mc.place[0]), float(mc.place[1]), float(mc.place[2])
                    place_q = mc.place_q
                    t_low = 1.0

        # On an isolated tilted column (M29/SV1-3), nudge empty hand to split gap during preclose,
        # and adjust end-packet jaw opening/inset from wrist-RGB gap check on ph=2->3.
        entry_m29 = bool(pre_ph == 3 and in_t1 and self._align_inner_group)
        if entry_m29 and mc.age < 0.5:
            mc.pick[1] += 0.002
        end_packet = bool(in_t1 and (pre_ph == 3 or pre_ph == 4) and self._end_packet_active)
        if end_packet and pre_ph == 3 and mc.age < 0.5:
            mc.pick[1] -= self._end_inset

        act = super().act(observation, task)
        if s > 1.001 or end_packet or entry_m29:
            act = act.copy()

        if end_packet:
            mc.opening = max(0.0, min(1.0, mc.opening - self._end_compression / 0.085))
            act[6] = 2.0 * mc.opening - 1.0
        if entry_m29:
            dy_m29 = mc.pick[1] - float(observation["observation.eef_pose"][1])
            act[1] = float(np.clip(0.68 * dy_m29, -0.003, 0.003)) / 0.025

        # Instant slot + column backoff on failed source grasp (descend/close/trial_lift -> recover):
        # Immediately bump failed slots to >=2 so planner skips fallen/broken rows on the very next try!
        post_in_t1 = bool(mc.valid and (mc.phase_idx in _MOTION_PHASES))
        post_ph = int(mc.phase_idx) if post_in_t1 else int(self.state["phase"][0].argmax().item())
        if pre_ph == 2 and post_ph == 3 and post_in_t1:
            self._align_inner_group = False
            self._end_packet_active = False
            self._end_inset = 0.002
            self._end_compression = 0.008
            # U10: +1mm along-col grip shift prevents the rear finger from tipping a leaning outer stack.
            if (
                self._split_outer is not None
                and int(round(float(mc.count))) in (5, 10)
                and float(self.state["selected_source"][0].reshape(4, 20)[self._split_outer].sum().item()) > 0.5
                and float(self.state["source_lean_state"][0, 4 + self._split_outer].item()) > 0.5
            ):
                mc.pick[1] += 0.001
            if 2.0 <= mc.count <= 6.0 and float(self.state["source_layout"][0, 0].item()) < 0.5:
                selected_ep = self.state["selected_source"][0].reshape(4, 20)
                col_ep = int(selected_ep.sum(-1).argmax().item())
                k_ep = int(round(mc.count))
                is_single_lean = bool(
                    self.state["source_lean_state"][0, 4 + col_ep] > 0.5
                    and (self.state["source_initial_inventory"][0].reshape(4, 20).sum(-1) > 0.5).sum() == 1
                )
                if (
                    is_single_lean
                    and selected_ep[col_ep, -1] > 0.5
                    and self.state["source_used"][0].reshape(4, 20)[col_ep, k_ep : 2 * k_ep].min() > 0.5
                ):
                    self._end_packet_active = True
                    self._end_packet_k = k_ep
                    self._end_compression = (k_ep - 1) * 0.002
                wrist_m29 = observation.get("observation.images.left_wrist")
                if (
                    is_single_lean
                    and k_ep == 5
                    and wrist_m29 is not None
                    and wrist_m29.shape == (256, 256, 3)
                    and float(self.state["target_geometry_valid"].sum().item()) > 1.5
                ):
                    region_m29 = wrist_m29[105:150]
                    tray_m29 = ((np.ptp(region_m29, axis=-1) < 15) & (region_m29.mean(-1) > 35)).mean(0)
                    if self.state["source_used"].sum() < 0.5 and selected_ep[col_ep, 5:10].min() > 0.5:
                        self._align_inner_group = bool(tray_m29[76:94].max() < 0.75)
                    elif selected_ep[col_ep, -1] > 0.5:
                        if tray_m29[124:141].max() > 0.75:
                            self._end_compression = 0.004
                            self._end_inset = 0.002
                        elif s > 2.5 and int((tray_m29[149:160] > 0.5).sum()) >= 2:
                            self._end_inset = 0.0005
        # Raised release for ultra-tight interior holes (+21mm), wall-adjacent narrow pairs (COV17 +12mm),
        # and fast right-column inner-stack entry (Z06 +12mm), always restored cleanly when leaving ph=9!
        if post_in_t1 and pre_ph == 8 and post_ph == 9 and (not self._over_gap_lifted):
            lift_z = 0.0
            if self._over_gap:
                lift_z = 0.021
            elif self._rim_pair:
                lift_z = 0.012
            elif self._angled_packet and int(round(mc.count)) == 4:
                lift_z = 0.006
            elif (
                s > 2.5
                and int(round(mc.count)) == 5
                and float(self.state["source_layout"][0, 0].item()) > 0.5
                and float(self.state["selected_source"][0, 20:60].sum().item()) > 4.5
                and float(self.state["selected_target"][0, 10:20].sum().item()) > 4.5
                and float(self.state["placement_local_y"][0, 0].item()) < -0.018
                and float(self.state["source_initial_inventory"][0].reshape(4, 20)[[0, 3]].max().item()) < 0.5
            ):
                lift_z = 0.012
            if lift_z > 0.0:
                mc.place[2] += lift_z
                self._place_z_lift = lift_z
                self._over_gap_lifted = True
        elif self._over_gap_lifted and post_ph != 9:
            if post_in_t1 and self._place_z_lift > 0.0:
                mc.place[2] -= self._place_z_lift
            self._place_z_lift = 0.0
            self._over_gap_lifted = False
        # E04 contact.patch latch: incompressible 5-cookie front jam loads both fingertips at timeout.
        if pre_ph == 5 and post_ph == 13:
            k_jam = int(round(float(mc.count if in_t1 else self.state["count"][0, 0].item())))
            if k_jam == 5:
                frc_j = observation["observation.force"]
                if min(float(frc_j[12]), float(frc_j[13])) > 1.5:
                    gap_j = 0.0053616 + 0.085 * float(observation["observation.state"][7])
                    if gap_j > k_jam * (0.019 / 3.0) + 0.004:
                        self._front_jammed = True
        if pre_ph in (4, 5, 6) and post_ph == 13:
            sel_src = self.state["selected_source"][0].detach().cpu()
            self._fail_tracker["slot"] = self._fail_tracker["slot"] + 2.0 * sel_src.to(self._fail_tracker["slot"])
            sel_cols = (sel_src.reshape(4, 20).sum(-1) > 0.5).to(self._fail_tracker["col"])
            self._fail_tracker["col"] = self._fail_tracker["col"] + sel_cols

        if s <= 1.001:
            return act

        # env._ik.convert() multiplies act[:3] by (0.025 * s) and act[3:6] by (0.10 * s).
        # Physically matched high-speed caps (100% official cookie contact physics untouched!):
        if pre_ph == 1:  # approach (empty hand, high above source -> FULL TURBO)
            gx, gy, gz = float(pick[0]), float(pick[1]), float(pick[2]) + 0.082
            gq = pick_q
            spd_phys = 0.010 * s
            rspd_phys = 0.042 * s
            kp, kd = 0.68, 0.16
        elif pre_ph == 2:  # align (empty hand above source -> fast 2.4x)
            gx, gy, gz = float(pick[0]), float(pick[1]), float(pick[2]) + 0.024
            gq = pick_q
            spd_phys = 0.005 * min(s, 2.4)
            rspd_phys = 0.035 * min(s, 2.4)
            kp, kd = 0.62, 0.18
        elif pre_ph == 4:  # descend into source cookie bevels (100% official gentle 1.0x -> zero fallen-cookie impact kicks!)
            act[:6] /= s
            if in_t1 and self._inward_pair_descend:
                act[:6] *= 0.75
            return np.clip(act, -1.0, 1.0, out=act)
        elif pre_ph == 5:  # close pinch: fast through empty air, 100% official feather-gentle contact!
            act[:6] /= s
            frc = observation["observation.force"]
            max_f = max(float(frc[12]), float(frc[13]))
            cnt = float(mc.count if in_t1 else self.state["count"][0, 0].item())
            cur_open = float(mc.opening if in_t1 else self.state["opening"][0, 0].item())
            if max_f < 0.02:
                safe_floor = max(0.0, (cnt * (0.019 / 3.0) + 0.0022 - 0.0053616) / 0.085)
                if cur_open > safe_floor + 0.004:
                    new_open = max(safe_floor, cur_open - 0.0055 * (s - 1.0))
                    if in_t1:
                        mc.opening = new_open
                    self.state["opening"] = torch.full_like(self.state["opening"], new_open)
                    act[6] = 2.0 * new_open - 1.0
            return np.clip(act, -1.0, 1.0, out=act)
        elif pre_ph == 6:  # trial_lift (gentle on steep -35deg col 2/3, crisp on upright col 0/1)
            gain = 0.15 if self._steep_col_active else 0.35
            act[:6] *= (1.0 + gain * (s - 1.0)) / s
            return np.clip(act, -1.0, 1.0, out=act)
        elif pre_ph == 7:  # lift clear of source rim
            dz_l = ez - float(pick[2])
            if dz_l < 0.026:
                gain = 0.15 if self._steep_col_active else 0.35
                act[:6] *= (1.0 + gain * (s - 1.0)) / s
                return np.clip(act, -1.0, 1.0, out=act)
            gx = float(pick[0]) + float(src_shift[0])
            gy = float(pick[1]) + float(src_shift[1])
            gz = float(pick[2]) + float(src_shift[2]) + 0.082
            gq = pick_q
            spd_phys = 0.0065 * s
            rspd_phys = 0.040 * s
            kp, kd = 0.65, 0.16
        elif pre_ph == 8:  # transport held cookies across table (critically damped zero-overshoot 2x/3x!)
            if route_act:
                act[:6] *= min(2.0, s) / s
                return np.clip(act, -1.0, 1.0, out=act)
            gx, gy, gz = place_x, place_y, place_z + (0.082 - 0.037 * t_low)
            gq = place_q
            spd_phys = 0.0068 * s
            rspd_phys = 0.042 * s
            kp, kd = 0.52, 0.30
        elif pre_ph == 9:  # place held cookies into target box (center XY above rim first, fast drop, whisper-soft seat!)
            dz_p = ez - place_z
            xy_err = math.hypot(place_x - ex, place_y - ey)
            # Hold-Z unblock on scattered trays (strictly guarded with not _over_gap and not _rim_pair!)
            if (
                in_t1
                and post_ph == 9
                and mc.age > 20
                and act[2] == 0.0
                and self._scattered_cols
                and (not self._over_gap)
                and (not self._rim_pair)
                and (not self._angled_packet)
                and abs(mc.target_yaw) <= 0.7
                and 0.022 < dz_p <= 0.038
                and xy_err < 0.0055
                and abs(float(np.dot(eef[3:7], place_q))) > 0.999
            ):
                ux = 0.58 * (place_x - ex) - 0.18 * odx
                uy = 0.58 * (place_y - ey) - 0.18 * ody
                uz = 0.58 * (place_z - ez) - 0.18 * odz
                unorm = math.sqrt(ux * ux + uy * uy + uz * uz)
                if unorm > 1e-9:
                    usc = (0.0045 / 0.025) / unorm
                    act[0], act[1], act[2] = ux * usc, uy * usc, uz * usc
            if dz_p <= (0.038 if self._scattered_cols else 0.012):
                # Final floor seating (and full box entry on prefilled trays so fingers never sway
                # into tight prefilled neighbors at 2x/3x speed): 100% official gentle 1.0x speed!
                act[:6] /= s
                return np.clip(act, -1.0, 1.0, out=act)
            if dz_p <= 0.024:
                # Entering box cavity: crisp 1.25x-1.50x while keeping exact XY lock
                act[:6] *= (1.0 + 0.25 * (s - 1.0)) / s
                return np.clip(act, -1.0, 1.0, out=act)
            cur_age_p = float(mc.age if in_t1 else self.state["age"][0, 0].item())
            if xy_err > 0.0055 and cur_age_p < 12.0:
                # Snap genuine >5.5mm transport overshoot dead-center ABOVE the box rim (2-4 steps),
                # never hanging indefinitely on borderline 2.6-4.5mm IK steady-state residual!
                gx, gy, gz = place_x, place_y, max(ez, place_z + 0.045)
                gq = place_q
                spd_phys = 0.0060 * s
                rspd_phys = 0.038 * min(s, 2.4)
                kp, kd = 0.55, 0.25
            elif dz_p <= 0.036:
                act[:6] *= (1.0 + 0.55 * (s - 1.0)) / s
                return np.clip(act, -1.0, 1.0, out=act)
            else:
                gx, gy, gz = place_x, place_y, place_z + 0.024
                gq = place_q
                spd_phys = 0.0052 * s
                rspd_phys = 0.035 * min(s, 2.2)
                kp, kd = 0.55, 0.25
        elif pre_ph == 11:  # retract (gentle clear of box, then FULL TURBO!)
            dz_r = ez - place_z
            if dz_r < 0.028:
                act[:6] *= (1.0 + 0.40 * (s - 1.0)) / s
                return np.clip(act, -1.0, 1.0, out=act)
            gx, gy, gz = place_x, place_y, place_z + 0.082
            gq = place_q
            spd_phys = 0.012 * s
            rspd_phys = 0.050 * s
            kp, kd = 0.70, 0.16
        elif pre_ph == 13:  # recover
            gx, gy, gz = ex, ey, 0.88
            gq = pick_q
            spd_phys = 0.010 * s
            rspd_phys = 0.042 * s
            kp, kd = 0.68, 0.16
        else:
            # observe (0), preclose (3), open (10), verify (12), done (14): preserve exact 1x deltas
            act[:6] /= s
            return np.clip(act, -1.0, 1.0, out=act)

        # Compute critically-damped zero-overshoot physical delta toward (gx, gy, gz, gq)
        errx, erry, errz = gx - ex, gy - ey, gz - ez
        incx = kp * errx - kd * odx
        incy = kp * erry - kd * ody
        incz = kp * errz - kd * odz
        inorm = math.sqrt(incx * incx + incy * incy + incz * incz)
        max_step = min(spd_phys, 0.025 * s)
        if inorm > max_step and inorm > 1e-9:
            sc_p = max_step / inorm
            incx, incy, incz = incx * sc_p, incy * sc_p, incz * sc_p

        drx, dry, drz = _qerr_local_scalar(
            float(eef[3]), float(eef[4]), float(eef[5]), float(eef[6]),
            float(gq[0]), float(gq[1]), float(gq[2]), float(gq[3]),
        )
        rnorm = math.sqrt(drx * drx + dry * dry + drz * drz)
        max_r = min(rspd_phys, 0.10 * s)
        if rnorm > max_r and rnorm > 1e-9:
            sc_r = max_r / rnorm
            drx, dry, drz = drx * sc_r, dry * sc_r, drz * sc_r

        # Preserve zero-motion lock when base action was zero
        if (act[0] * act[0] + act[1] * act[1] + act[2] * act[2]) > 1e-12:
            act[0] = incx / (0.025 * s)
            act[1] = incy / (0.025 * s)
            act[2] = incz / (0.025 * s)
        if (act[3] * act[3] + act[4] * act[4] + act[5] * act[5]) > 1e-12:
            act[3] = drx / (0.10 * s)
            act[4] = dry / (0.10 * s)
            act[5] = drz / (0.10 * s)
        return np.clip(act, -1.0, 1.0, out=act)


def make_demo_policy(
    mode: str = "freedrag",
    *,
    dual_quota_two_boxes: bool = False,
    hw_speed: float = 1.0,
) -> V27Policy:
    """Create either the wide free-drag RGB policy or the exact frozen official V27Policy."""
    if mode == "frozen":
        return make_v27_policy()
    return DemoFreeDragV27Policy(enable_dual_quota_two_boxes=dual_quota_two_boxes, hw_speed=hw_speed)


def policy_needs_vision_cameras(pol: V27Policy) -> bool:
    """Return True iff the next ``pol.act()`` call will read RGB camera images."""
    mc = getattr(pol, "_motion_cache", None)
    if mc is not None and mc.valid and (mc.phase_idx in _MOTION_PHASES):
        return False
    return True


def read_policy_telemetry(pol: V27Policy) -> dict[str, Any]:
    """Read non-intrusive live HUD telemetry from V27Policy."""
    mc = getattr(pol, "_motion_cache", None)
    in_tier1 = bool(mc is not None and mc.valid and (mc.phase_idx in _MOTION_PHASES))
    if in_tier1:
        ph_idx = int(mc.phase_idx)
        tier = "Tier-1 Motion (0-img)"
    else:
        ph_idx = int(pol.state["phase"][0].argmax().item())
        tier = "Tier-2 Vision"
    ph_name = PHASES[ph_idx] if 0 <= ph_idx < len(PHASES) else f"phase_{ph_idx}"

    src_known = bool(pol.state["source_geometry_known"][0, 0].item() > 0.5)
    cal_locked = bool(pol.state["calibration_locked"][0, 0].item() > 0.5)
    src_xy = pol.state["source_xy"][0].detach().cpu().tolist() if src_known else None

    tgt_known = bool(pol.state["initial_target_known"][0, 0].item() > 0.5)
    detected_targets = []
    if tgt_known:
        tg = pol.state["target_geometry"][0].detach().cpu().numpy().reshape(2, 7)
        tv = pol.state["target_geometry_valid"][0].detach().cpu().numpy().reshape(2)
        for bi in range(2):
            if float(tv[bi]) > 0.5:
                detected_targets.append(
                    {
                        "x": round(float(tg[bi, 0]), 4),
                        "y": round(float(tg[bi, 1]), 4),
                        "yaw_deg": round(float(math.degrees(tg[bi, 2])), 1),
                        "rows": int(round(float(tg[bi, 5]))),
                    }
                )

    avg_ms = (pol.forward_seconds * 1000.0 / pol.forward_count) if pol.forward_count > 0 else 0.0
    return {
        "phase_idx": ph_idx,
        "phase_name": ph_name,
        "tier": tier,
        "in_tier1": in_tier1,
        "calibration_locked": cal_locked,
        "source_detected": src_xy,
        "targets_detected": detected_targets,
        "last_ms": round(float(pol.last_network_seconds * 1000.0), 4),
        "avg_ms": round(float(avg_ms), 4),
        "total_policy_ms": round(float(pol.forward_seconds * 1000.0), 2),
        "calls": int(pol.forward_count),
    }
