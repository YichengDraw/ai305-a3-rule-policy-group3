"""Distinguish upright cookie tops, measure actual column spacing, and synthesize exact-k grasps.

Only public RGB observations (front + left_wrist), measured EEF/joint state, public force
sensors, online RGB camera calibration, and published CAD constants are used. No simulation
object, hidden state, task label, seed, or requested stock enters this module.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from native_nn.vision import (
    CAMERA_POSITION,
    COOKIE_CENTER_Z,
    SOURCE_HALF,
    SOURCE_PITCH,
    WALL_HALF,
    project_np,
)


def stripe_features(rgb, source_xy, wide, homography=None):
    # For each source slot, average across the flat part of the top bevel.
    # Include both neighbouring rows so the model can locate narrow gaps.
    x = source_xy[0] + (np.arange(4) - 1.5) * (0.0544 if wide else 0.0504)
    y = source_xy[1] + (np.arange(20) - 9.5) * SOURCE_PITCH
    wx = x[:, None, None, None] + np.linspace(-0.016, 0.016, 17)
    wy = y[None, :, None, None] + np.linspace(-0.014, 0.010, 25)[:, None]
    xyz = np.stack(np.broadcast_arrays(wx, wy, 0.781), axis=-1)
    if homography is None:
        uv = project_np(xyz)
    else:
        # Intersect the viewing ray with the calibrated rim plane. Apply
        # its homography once to avoid a second interpolation of thin edges.
        plane = CAMERA_POSITION + (xyz - CAMERA_POSITION) * ((0.776 - 1.25) / (0.781 - 1.25))
        plane[..., 2] = 1.0
        proj = plane @ np.asarray(homography).reshape(3, 3).T
        uv = 127.5 * (1.0 + proj[..., :2] / proj[..., 2:])
    grid = torch.from_numpy((uv / 127.5 - 1.0).astype(np.float32).reshape(1, -1, 17, 2))
    samples = F.grid_sample(rgb.cpu(), grid, align_corners=True).view(3, 80, 25, 17)
    avg = samples.mean(-1).permute(1, 0, 2)
    light = avg.mean(1, keepdim=True)
    sat = avg.amax(1, keepdim=True) - avg.amin(1, keepdim=True)
    spread = samples.mean(0).std(-1, correction=0).unsqueeze(1)
    # Local normalization diminishes changes in cookie colour and shadows.
    sat_rel = sat / (sat.amax(2, keepdim=True) + 10.0)
    light_rel = light / (light.amax(2, keepdim=True) + 10.0)
    return torch.cat((avg / 255, sat / 200, sat_rel, light_rel, spread / 128), dim=1).flatten(1)


@lru_cache(maxsize=1)
def _weights():
    with np.load(Path(__file__).with_name("source_stripes.npz")) as d:
        return [torch.from_numpy(d[k]) for k in d.files]


def estimate_source(rgb, xy, wide, homography=None, *, signed=False, include_tipped=False):
    x = stripe_features(rgb, xy, wide, homography)
    mu, scale, w1, b1, w2, b2, w3, b3 = _weights()
    h = F.silu(F.linear((x - mu) / scale, w1, b1))
    h = F.silu(F.linear(h, w2, b2))
    raw = F.linear(h, w3, b3).sigmoid().reshape(4, 20, 5)
    present, stable, negative, positive, tipped = raw.unbind(-1)
    # Average signed lean over a column of visible cookies. Single-cell
    # disturbances should not mask an otherwise usable long run.
    weight = stable.square()
    support = weight.sum(1, keepdim=True).clamp_min(3.0)
    lean = (
        torch.maximum((negative * weight).sum(1, keepdim=True), (positive * weight).sum(1, keepdim=True))
        / support
    )
    risk = torch.maximum(torch.maximum(1.0 - stable, tipped), lean * 0.75)
    outputs = (present, stable, risk)
    if signed:
        tilt = ((positive - negative) * weight).sum(1, keepdim=True) / support
        outputs += (tilt.expand_as(present).contiguous(),)
    if include_tipped:
        outputs += (tipped,)
    return outputs


def initial_source(rgb, xy, wide, homography=None):
    return estimate_source(rgb, xy, wide, homography)[0]


def read_source_inventory(raw_front, p, state):
    """Fuse current public RGB with front volume probes at a planning step."""
    if (
        raw_front is None
        or raw_front.shape != (1, 3, 256, 256)
        or state["phase"][0, 0] < 0.5
        or p["source_valid"].reshape(-1)[0] < 0.5
        or "source_evidence" not in p
    ):
        # Full-frame calibration uses source_score for one tray pose. Only
        # per-slot scores belong in the inventory. If this frame cannot be
        # refined, let the planner and Survey use their occupancy fallbacks.
        if "source_score" in p and p["source_score"].numel() == 1:
            p = dict(p)
            p["source_pose_score"] = p.pop("source_score")
        return p
    h = (
        state["calibration_front_h"].detach().cpu().numpy()
        if state["calibration_active"][0, 0] > 0.5
        else None
    )
    xy = p["source_xy"][0].detach().cpu().numpy()
    wide = int(p["source_layout_choice"][0].argmax().item())
    score, stable, risk, tilt, tipped = (
        v.to(p["source_occupancy"])
        for v in estimate_source(raw_front, xy, wide, h, signed=True, include_tipped=True)
    )
    ev = p["source_evidence"].reshape(4, 20)
    p = dict(
        p,
        source_grasp_risk=risk.view_as(p["source_occupancy"]),
        source_tilt=tilt.view_as(p["source_occupancy"]),
        source_tipped=tipped.view_as(p["source_occupancy"]),
        source_score=score.view_as(p["source_occupancy"]),
        source_stable=stable.view_as(p["source_occupancy"]),
        source_raw_evidence=ev.view_as(p["source_evidence"]),
    )
    live = p["source_occupancy"].reshape(4, 20) > 0.5
    # Use upright runs preferentially when stock is ample. In sparse
    # settings keep individual pieces that could be needed to finish.
    if (stable > 0.9).sum() >= 24:
        # A tilted neighbour may cover part of an empty cell in the front view.
        present = (stable > 0.50) & ((tilt.abs() <= 0.35) | (stable > 0.60))
    else:
        present = (score > 0.50) & (risk < 0.85) & (tipped < 0.50)
    blocked = (state["source_rejected"].reshape(4, 20) > 0.5) | (p["source_wrist_empty"].reshape(4, 20) > 0.5)
    # A shadow may interrupt a continuous run of top faces. Require
    # independent agreement and some colour support in the centre.
    wrist = p["source_wrist_occupied"].reshape(4, 20) > 0.5
    supported = wrist & present
    present[:, 1:-1] |= (
        supported[:, :-2]
        & supported[:, 2:]
        & wrist[:, 1:-1]
        & (ev[:, 1:-1] > 0.9)
        & (score[:, 1:-1] > 0.12)
        & (risk[:, 1:-1] < 0.94)
    )
    ends = wrist & live & (ev > 0.70) & (score > 0.12)
    present[:, 0] |= ends[:, 0]
    present[:, -1] |= ends[:, -1]
    # Preserve whole packets on isolated untipped dense leaning stacks,
    # while still filtering interior gaps on multi-column and disordered
    # trays. Extra visual scores still guide posture, and empty wrist
    # observations remain vetoes.
    if wide:
        dense = live.sum(-1) >= 12
        leaning = tilt.mean(-1).abs() > 0.60
        dense_count = int(dense.sum().item())
        low_score_gaps = int((live & (score < 0.35)).sum().item())
        all_leaning = (
            dense_count > 0
            and not (dense & ~leaning).any()
            and live[~leaning].sum() < 5
            and (live & (tipped > 0.70)).sum() < 2
            and (dense_count == 1 or (dense_count == 2 and low_score_gaps <= 4))
        )
        if all_leaning:
            return p
    occupied = present & ~blocked
    adjusted = torch.where(occupied & ~live, ev.clamp_min(0.40), ev)
    adjusted = torch.where(~present, torch.zeros_like(ev), adjusted)
    return dict(
        p,
        source_occupancy=occupied.to(ev).view_as(p["source_occupancy"]),
        source_evidence=adjusted.view_as(p["source_evidence"]),
    )


# ---------------------------------------------------------------------------
# Continuous 1D Physical Spacing Perception, Free-Boundary Batch Planning &
# Close-Range Wrist Exact-k Grasp Synthesis
# ---------------------------------------------------------------------------

COOKIE_THICK = 0.019 / 3.0
COOKIE_HALF_X = 0.025
COOKIE_HALF_Y = 0.019 / 6.0
COOKIE_HALF_Z = 0.0125
COOKIE_TOP_SURFACE_Z = 0.781
FALLEN_TOP_Z = 0.756 + COOKIE_THICK
SOURCE_INNER_HALF_Y = float(SOURCE_HALF[1]) - float(WALL_HALF)
PAD_HALF_Y = 0.01675
PAD_HALF_Z = 0.010
PAD_THICK = 0.001

_WRIST_ORIGIN_EEF = np.array([0.0, -0.100, 0.085], dtype=np.float64)
_WRIST_FOCAL = 128.0 / math.tan(math.radians(35.0))
_back_w = np.array([0.0, -0.105, 0.085], dtype=np.float64)
_back_w /= np.linalg.norm(_back_w)
_right_w = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_up_w = np.cross(_back_w, _right_w)
_WRIST_NOMINAL_C_FROM_E = np.stack((_right_w, -_up_w, -_back_w), axis=0)

_RAW_PALETTE = np.array(
    [
        [0.90, 0.62, 0.12],
        [1.00, 0.78, 0.20],
        [0.88, 0.50, 0.04],
        [0.38, 0.18, 0.08],
        [0.40, 0.60, 0.20],
        [0.78, 0.30, 0.38],
    ],
    dtype=np.float64,
)
_PALETTE_VECS = _RAW_PALETTE / _RAW_PALETTE.sum(axis=-1, keepdims=True)


def _quat_to_rot_np(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = [float(v) / n for v in arr[:4]]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _to_rgb_hwc_f64(rgb: Any) -> np.ndarray | None:
    if rgb is None:
        return None
    if isinstance(rgb, torch.Tensor):
        arr = rgb.detach().cpu().numpy()
    else:
        arr = np.asarray(rgb)
    if arr.size == 0:
        return None
    if arr.ndim == 4:
        if arr.shape[0] < 1:
            return None
        arr = arr[0]
    if arr.ndim != 3:
        return None
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] != 3 or arr.shape[0] < 32 or arr.shape[1] < 32:
        return None
    out = np.asarray(arr, dtype=np.float64)
    if float(out.max()) <= 1.0 + 1e-6:
        out = out * 255.0
    return out


def _bilinear_sample_rgb(img_hwc: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img_hwc.shape[:2]
    u = uv[..., 0]
    v = uv[..., 1]
    in_bounds = (u >= 1.5) & (u <= w - 2.5) & (v >= 1.5) & (v <= h - 2.5)
    u_c = np.clip(u, 0.0, w - 1.0001)
    v_c = np.clip(v, 0.0, h - 1.0001)
    u0 = np.floor(u_c).astype(np.int64)
    v0 = np.floor(v_c).astype(np.int64)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    du = (u_c - u0)[..., None]
    dv = (v_c - v0)[..., None]
    val = (1.0 - dv) * ((1.0 - du) * img_hwc[v0, u0] + du * img_hwc[v0, u1]) + dv * (
        (1.0 - du) * img_hwc[v1, u0] + du * img_hwc[v1, u1]
    )
    return val, in_bounds


def classify_cookie_neutral_np(rgb_f64: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy mirror of FixedColorFeatures cookie cones, neutral tray, and dark gripper pads."""
    r = rgb_f64[..., 0]
    g = rgb_f64[..., 1]
    b = rgb_f64[..., 2]
    hi = np.max(rgb_f64, axis=-1)
    lo = np.min(rgb_f64, axis=-1)
    rgb_sum = r + g + b
    neutral = ((hi - lo) < 38.0) & (hi > 65.0) & (hi < 250.0) & ((b + 11.0) > r)
    res = rgb_f64[..., None, :] - rgb_sum[..., None, None] * _PALETTE_VECS
    dist2 = np.sum(res * res, axis=-1)
    rad2 = (0.075 * rgb_sum) ** 2
    chromatic = np.any(dist2 < rad2[..., None], axis=-1)
    cookie = chromatic & ((194.5 * hi - 255.0 * lo) > 0.0) & (hi > 35.0)
    dark = (hi < 42.0) & ((hi - lo) < 12.0)
    return cookie, neutral, dark


def _extract_runs(y_grid: np.ndarray, sig: np.ndarray, thr: float = 0.45, min_len: float = 0.0030) -> list[tuple[float, float]]:
    """Extract sub-grid interpolated [lo, hi] runs where sig > thr."""
    mask = sig > thr
    n = len(mask)
    if n < 2 or not np.any(mask):
        return []
    runs: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if i > 0:
            s0, s1 = float(sig[i - 1]), float(sig[i])
            frac = (thr - s0) / max(1e-6, s1 - s0)
            y_lo = float(y_grid[i - 1] + np.clip(frac, 0.0, 1.0) * (y_grid[i] - y_grid[i - 1]))
        else:
            y_lo = float(y_grid[0])
        if j + 1 < n:
            s0, s1 = float(sig[j]), float(sig[j + 1])
            frac = (s0 - thr) / max(1e-6, s0 - s1)
            y_hi = float(y_grid[j] + np.clip(frac, 0.0, 1.0) * (y_grid[j + 1] - y_grid[j]))
        else:
            y_hi = float(y_grid[-1])
        if (y_hi - y_lo) >= min_len:
            runs.append((y_lo, y_hi))
        i = j + 1
    return runs


def compute_fallen_clearance_dz(
    pick_q: Any,
    cur_pinch_z: float = 0.010,
    *,
    target_bot_z: float = FALLEN_TOP_Z + 0.0013,
    max_pinch_z: float = 0.0160,
) -> float:
    """Minimum +Z shift to grasp_pinch[2] so the rotated gripper pad bottom clears a fallen cookie."""
    r = _quat_to_rot_np(np.asarray(pick_q, dtype=np.float64))
    uy_z = abs(float(r[2, 1]))
    uz_z = abs(float(r[2, 2]))
    needed_pinch_z = float(target_bot_z) + uy_z * PAD_HALF_Y + uz_z * PAD_HALF_Z - float(COOKIE_CENTER_Z)
    capped = min(float(max_pinch_z), needed_pinch_z)
    return float(max(0.0, capped - float(cur_pinch_z)))


def profile_front_column(
    rgb: Any,
    source_xy: Any,
    col_x: float,
    *,
    homography: Any = None,
    left_clear: bool = True,
    right_clear: bool = True,
) -> dict[str, Any] | None:
    """Multi-height 3D-parallax front-RGB 1D profiler separating standing tops from fallen cookies."""
    img = _to_rgb_hwc_f64(rgb)
    if img is None:
        return None
    h_img, w_img = img.shape[:2]
    sxy = np.asarray(source_xy, dtype=np.float64).reshape(-1)
    if sxy.size < 2 or not np.all(np.isfinite(sxy[:2])):
        return None
    source_y = float(sxy[1])
    cx = float(col_x)

    y_lo_tray = source_y - SOURCE_INNER_HALF_Y + 0.001
    y_hi_tray = source_y + SOURCE_INNER_HALF_Y - 0.001
    y_grid = np.arange(y_lo_tray, y_hi_tray + 1e-6, 0.0005, dtype=np.float64)

    use_h = homography is not None and np.any(np.asarray(homography, dtype=np.float64))
    h_mat = np.asarray(homography, dtype=np.float64).reshape(3, 3) if use_h else None
    scale_x = (w_img - 1.0) / 255.0
    scale_y = (h_img - 1.0) / 255.0

    def _sample_front_strip(dx_arr: np.ndarray, z_plane: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        wx = cx + dx_arr[None, :]
        wy = y_grid[:, None]
        xyz = np.stack(np.broadcast_arrays(wx, wy, z_plane), axis=-1)
        if not use_h:
            uv = project_np(xyz)
            if h_img != 256 or w_img != 256:
                uv = np.stack((uv[..., 0] * scale_x, uv[..., 1] * scale_y), axis=-1)
        else:
            plane = CAMERA_POSITION + (xyz - CAMERA_POSITION) * ((0.776 - 1.25) / (z_plane - 1.25))
            plane[..., 2] = 1.0
            proj = plane @ h_mat.T
            den = np.where(np.abs(proj[..., 2:3]) > 1e-8, proj[..., 2:3], 1e-8)
            norm_xy = proj[..., :2] / den
            uv = np.stack(
                (0.5 * (w_img - 1.0) * (1.0 + norm_xy[..., 0]), 0.5 * (h_img - 1.0) * (1.0 + norm_xy[..., 1])),
                axis=-1,
            )
        rgb_s, in_b = _bilinear_sample_rgb(img, uv)
        ck, neu, dark = classify_cookie_neutral_np(rgb_s)
        valid = in_b & (~dark)
        cnt = np.maximum(1.0, valid.sum(axis=-1))
        ck_m = (ck & valid).sum(axis=-1) / cnt
        neu_m = (neu & valid).sum(axis=-1) / cnt
        vis_m = valid.mean(axis=-1)
        return ck_m, neu_m, vis_m

    ck_c, neu_c, vis_c = _sample_front_strip(np.linspace(-0.010, 0.010, 5), COOKIE_TOP_SURFACE_Z)
    away_sign = -1.0 if float(CAMERA_POSITION[0]) >= cx else 1.0
    away_clear = bool(left_clear if away_sign < 0.0 else right_clear)
    dx_edge = away_sign * (np.array([0.0185, 0.0200, 0.0215]) if away_clear else np.array([0.0155, 0.0170]))
    ck_e, neu_e, vis_e = _sample_front_strip(dx_edge, COOKIE_TOP_SURFACE_Z)
    ck_f, _, vis_f = _sample_front_strip(np.linspace(-0.010, 0.010, 5), FALLEN_TOP_Z)

    if away_clear:
        standing = np.where(vis_e > 0.25, np.minimum(ck_c, ck_e), ck_c)
    else:
        standing = np.where(vis_e > 0.25, np.minimum(ck_c, np.maximum(ck_e, 1.0 - neu_e)), ck_c)
    standing = np.where(vis_c > 0.25, standing, 0.0)
    fallen = np.where((vis_f > 0.25) & (standing < 0.40), ck_f, 0.0)

    raw_runs = _extract_runs(y_grid, standing, thr=0.42, min_len=0.0030)
    segments: list[tuple[float, float]] = []
    for lo, hi in raw_runs:
        if segments and (lo - segments[-1][1]) <= 0.0068:
            segments[-1] = (segments[-1][0], hi)
        else:
            segments.append((lo, hi))
    segments = [(lo, hi) for lo, hi in segments if (hi - lo) >= 0.0040]

    breaks: list[tuple[float, float]] = []
    break_kinds: list[str] = []
    slot0_y = source_y - 9.5 * SOURCE_PITCH
    slot19_y = source_y + 9.5 * SOURCE_PITCH

    def _classify_break(b_lo: float, b_hi: float) -> str:
        sel = (y_grid >= b_lo) & (y_grid <= b_hi)
        if np.any(sel) and float(fallen[sel].mean()) > 0.30:
            return "fallen"
        return "empty"

    if segments:
        if (segments[0][0] - (slot0_y - 0.004)) >= 0.011:
            b_lo, b_hi = slot0_y - 0.004, segments[0][0]
            breaks.append((b_lo, b_hi))
            break_kinds.append(_classify_break(b_lo, b_hi))
        for (a0, b0), (a1, b1) in zip(segments[:-1], segments[1:]):
            if (a1 - b0) >= 0.010:
                breaks.append((b0, a1))
                break_kinds.append(_classify_break(b0, a1))
        if ((slot19_y + 0.004) - segments[-1][1]) >= 0.011:
            b_lo, b_hi = segments[-1][1], slot19_y + 0.004
            breaks.append((b_lo, b_hi))
            break_kinds.append(_classify_break(b_lo, b_hi))
    else:
        breaks.append((slot0_y - 0.004, slot19_y + 0.004))
        break_kinds.append(_classify_break(slot0_y - 0.004, slot19_y + 0.004))

    slot_standing = np.zeros(20, dtype=np.float32)
    slot_standing_peak = np.zeros(20, dtype=np.float32)
    slot_fallen = np.zeros(20, dtype=np.float32)
    slot_visible = np.zeros(20, dtype=np.float32)
    for r in range(20):
        yr = source_y + (r - 9.5) * SOURCE_PITCH
        sel = (y_grid >= yr - 0.0045) & (y_grid <= yr + 0.0045)
        if np.any(sel):
            slot_standing[r] = float(standing[sel].mean())
            slot_fallen[r] = float(fallen[sel].mean())
            slot_visible[r] = float(vis_c[sel].mean())
            st_sub = standing[sel]
            if st_sub.size >= 5:
                k5 = np.convolve(st_sub, np.full(5, 0.2, dtype=np.float64), mode="valid")
                slot_standing_peak[r] = float(k5.max())
            else:
                slot_standing_peak[r] = float(st_sub.max())

    # Pure geometric signed-lean estimate from outer top-edge shift relative to nominal upright lattice.
    shifts: list[float] = []
    if segments:
        nom_lo_edge = slot0_y - COOKIE_HALF_Y
        nom_hi_edge = slot19_y + COOKIE_HALF_Y
        d_lo = float(segments[0][0]) - nom_lo_edge
        d_hi = float(segments[-1][1]) - nom_hi_edge
        if abs(d_lo) <= 0.0042:
            shifts.append(d_lo)
        if abs(d_hi) <= 0.0042:
            shifts.append(d_hi)
    mean_shift = float(np.mean(shifts)) if shifts else 0.0
    tilt_est = float(np.clip(-mean_shift / 0.00217, -1.0, 1.0)) if abs(mean_shift) >= 0.0007 else 0.0

    return {
        "y": y_grid,
        "standing": standing.astype(np.float32),
        "fallen": fallen.astype(np.float32),
        "neutral": neu_c.astype(np.float32),
        "segments": segments,
        "breaks": breaks,
        "break_kinds": break_kinds,
        "slot_standing": slot_standing,
        "slot_standing_peak": slot_standing_peak,
        "slot_fallen": slot_fallen,
        "slot_visible": slot_visible,
        "tilt_est": tilt_est,
    }


def plan_single_column_batch_detailed(
    front_prof: dict[str, Any] | None,
    *,
    score_row: np.ndarray | None = None,
    stable_row: np.ndarray | None = None,
    tipped_row: np.ndarray | None = None,
    risk_row: np.ndarray | None = None,
    tilt_mean: float = 0.0,
    occ_row: np.ndarray | None = None,
    inv_row: np.ndarray | None = None,
    used_row: np.ndarray | None = None,
    rejected_row: np.ndarray | None = None,
    slot_fails_row: np.ndarray | None = None,
    source_y: float = 0.338,
    k: int = 5,
    remaining_needed: int = 10,
) -> dict[str, Any] | None:
    """Joint free-boundary-anchored planner for leaning or disrupted columns.

    Physical principle:
      1. Avoid locked interior seams compressed by PAVA around fallen/mild cookies.
      2. Anchor each batch to a lean-trailing free boundary (wall, empty gap, or
         fallen-cookie cavity) so the interior cut lands in decompressed nominal pitch
         and remaining cookies stay mechanically supported.
      3. When two batches share one segment, jointly maximize inter-batch buffer (>= 2
         cookies when space allows) and peel in lean-trailing order.
    """
    k_int = int(k)
    if k_int < 1 or k_int > 10:
        return None

    def _row(arr: np.ndarray | None, default: float) -> np.ndarray:
        if arr is None:
            return np.full(20, default, dtype=np.float64)
        return np.asarray(arr, dtype=np.float64).reshape(20)

    occ = _row(occ_row, 1.0)
    inv = _row(inv_row, 1.0)
    used = _row(used_row, 0.0)
    rej = _row(rejected_row, 0.0)
    sfails = _row(slot_fails_row, 0.0)
    score = _row(score_row, 0.90) if score_row is not None else None
    stable = _row(stable_row, 0.85) if stable_row is not None else None
    tipped = _row(tipped_row, 0.05) if tipped_row is not None else None
    risk = _row(risk_row, min(0.75, abs(float(tilt_mean)) * 0.75)) if risk_row is not None else None

    fallen = np.zeros(20, dtype=bool)
    mild = np.zeros(20, dtype=bool)
    empty_gap = np.zeros(20, dtype=bool)

    for r in range(20):
        if used[r] > 0.5 or rej[r] > 0.5 or occ[r] < 0.5:
            empty_gap[r] = True
        if tipped is not None:
            if tipped[r] > 0.72:
                fallen[r] = True
            elif tipped[r] > 0.35:
                mild[r] = True
        if score is not None and score[r] < 0.35 and inv[r] > 0.5 and used[r] < 0.5:
            fallen[r] = True
        if stable is not None and stable[r] < 0.50 and not fallen[r]:
            if tipped is None or tipped[r] > 0.20:
                mild[r] = True

    # Map front-RGB parallax breaks to exact slot indices without falsely marking
    # standing PAVA-compressed neighbors adjacent to a single fallen cookie.
    if front_prof is not None:
        breaks = front_prof.get("breaks", [])
        kinds = front_prof.get("break_kinds", ["empty"] * len(breaks))
        for (b_lo, b_hi), b_kind in zip(breaks, kinds):
            length = float(b_hi - b_lo)
            if length < 0.010:
                continue
            if b_kind == "fallen":
                n_est = max(1, int(round(length / 0.025)))
                y_mid = 0.5 * (float(b_lo) + float(b_hi))
                r_mid = int(round((y_mid - float(source_y)) / SOURCE_PITCH + 9.5))
                r_mid = max(0, min(19, r_mid))
                matched = False
                if tipped is not None:
                    cand_t = [rr for rr in range(max(0, r_mid - 1), min(20, r_mid + 2)) if tipped[rr] > 0.55]
                    if cand_t:
                        for rr in cand_t:
                            fallen[rr] = True
                        matched = True
                if not matched:
                    lo_i = max(0, min(20 - n_est, r_mid - (n_est - 1) // 2))
                    for rr in range(lo_i, lo_i + n_est):
                        fallen[rr] = True
            else:
                for r in range(20):
                    yr = float(source_y) + (r - 9.5) * SOURCE_PITCH
                    if (b_lo + 0.0025) <= yr <= (b_hi - 0.0025):
                        empty_gap[r] = True

    live = (occ > 0.5) & (used < 0.5) & (rej < 0.5) & (sfails < 1.5)
    clean = live & (~fallen) & (~mild)

    # Identify contiguous clean standing segments [seg_lo, seg_hi].
    seg_of = [(-1, -1)] * 20
    r = 0
    while r < 20:
        if not clean[r]:
            r += 1
            continue
        j = r
        while j + 1 < 20 and clean[j + 1]:
            j += 1
        for u in range(r, j + 1):
            seg_of[u] = (r, j)
        r = j + 1

    def _bkind(idx: int) -> str:
        if idx < 0 or idx >= 20:
            return "wall"
        if fallen[idx]:
            return "fallen"
        if empty_gap[idx]:
            return "empty"
        if mild[idx]:
            return "mild"
        return "interior"

    def _dist_to_obstacle(cut_after_r: int) -> tuple[int, int]:
        """Number of standing cookies from seam (cut_after_r | cut_after_r+1) to nearest fallen and mild."""
        d_f = 99
        d_m = 99
        # Walk toward -Y
        steps = 0
        for rr in range(cut_after_r, -1, -1):
            if fallen[rr]:
                d_f = min(d_f, steps)
                break
            if mild[rr]:
                d_m = min(d_m, steps)
                break
            if empty_gap[rr]:
                break
            steps += 1
        # Walk toward +Y
        steps = 0
        for rr in range(cut_after_r + 1, 20):
            if fallen[rr]:
                d_f = min(d_f, steps)
                break
            if mild[rr]:
                d_m = min(d_m, steps)
                break
            if empty_gap[rr]:
                break
            steps += 1
        return d_f, d_m

    lean = float(tilt_mean)
    lean_pos = lean > 0.35
    lean_neg = lean < -0.35
    free_kinds = ("wall", "empty", "fallen")

    def _score_window(s: int, e: int) -> float:
        lo_k = _bkind(s - 1)
        hi_k = _bkind(e + 1)
        free_lo = lo_k in free_kinds
        free_hi = hi_k in free_kinds
        n_free = int(free_lo) + int(free_hi)
        sc = 0.0

        if n_free == 2:
            sc += 5.2
            if lo_k == "wall" or hi_k == "wall":
                sc += 0.5
        elif n_free == 1:
            if lean_pos:
                sc += 3.2 if free_hi else -1.5
            elif lean_neg:
                sc += 3.2 if free_lo else -1.5
            else:
                fk = hi_k if free_hi else lo_k
                sc += 2.8 if fk == "wall" else (2.2 if fk == "empty" else 1.5)

            # Mild preference for wall > empty > fallen when equally trailing-aligned.
            fk = hi_k if free_hi else lo_k
            if fk == "wall":
                sc += 0.8
            elif fk == "empty":
                sc += 0.5

            # Check the single non-free boundary.
            other_k = lo_k if free_hi else hi_k
            if other_k == "mild":
                sc -= 4.8
            else:
                cut_r = (s - 1) if free_hi else e
                df, dm = _dist_to_obstacle(cut_r)
                if df <= 2:
                    sc -= 0.6 * float(3 - df)
                if dm <= 1:
                    sc -= 1.0
        else:
            # Interior window: both sides have neighbors.
            sc -= 2.5
            for b_k, cut_r in ((lo_k, s - 1), (hi_k, e)):
                if b_k == "mild":
                    sc -= 5.0
                else:
                    df, dm = _dist_to_obstacle(cut_r)
                    # Locked PAVA-compressed seam inside an unanchored interior window is severe.
                    if df <= 3:
                        sc -= 3.5 * float(4 - df)
                    if dm <= 1:
                        sc -= 0.6

        if risk is not None:
            sc -= 0.6 * float(risk[s : e + 1].mean())
        if tipped is not None:
            sc -= 1.5 * float(tipped[s : e + 1].max())
        if stable is not None:
            sc += 0.4 * float(stable[s : e + 1].mean())
        sc -= 3.0 * float(sfails[s : e + 1].sum())
        return sc

    windows: list[tuple[int, int, float]] = []
    for s in range(0, 20 - k_int + 1):
        e = s + k_int - 1
        if bool(clean[s : e + 1].all()):
            windows.append((s, e, _score_window(s, e)))

    if not windows:
        return None

    chosen: tuple[int, int]
    next_batch: tuple[int, int] | None = None

    if int(remaining_needed) >= 2 * k_int and len(windows) >= 2:
        best_pair_sc = -1e9
        best_pair: tuple[tuple[int, int, float], tuple[int, int, float]] | None = None
        for i in range(len(windows)):
            s1, e1, sc1 = windows[i]
            for j in range(i + 1, len(windows)):
                s2, e2, sc2 = windows[j]
                if s2 <= e1:
                    continue
                same_seg = seg_of[e1] == seg_of[s2]
                if not same_seg:
                    inter = 2.5
                else:
                    buf = s2 - e1 - 1
                    if buf == 0:
                        inter = -3.5
                    elif buf == 1:
                        inter = -1.2
                    else:
                        inter = 1.6 + 0.30 * float(min(buf, 5))
                tot = sc1 + sc2 + inter
                if tot > best_pair_sc + 1e-9:
                    best_pair_sc = tot
                    best_pair = ((s1, e1, sc1), (s2, e2, sc2))
        if best_pair is not None:
            (s_lo, e_lo, sc_lo), (s_hi, e_hi, sc_hi) = best_pair
            if lean_pos:
                chosen, next_batch = (s_hi, e_hi), (s_lo, e_lo)
            elif lean_neg:
                chosen, next_batch = (s_lo, e_lo), (s_hi, e_hi)
            else:
                if sc_hi > sc_lo + 0.15:
                    chosen, next_batch = (s_hi, e_hi), (s_lo, e_lo)
                else:
                    chosen, next_batch = (s_lo, e_lo), (s_hi, e_hi)
        else:
            windows.sort(key=lambda w: (w[2], w[0] if lean_pos else -w[0]), reverse=True)
            chosen = (windows[0][0], windows[0][1])
    else:
        windows.sort(key=lambda w: (w[2], w[0] if lean_pos else -w[0]), reverse=True)
        chosen = (windows[0][0], windows[0][1])

    s_c, e_c = chosen
    lo_k = _bkind(s_c - 1)
    hi_k = _bkind(e_c + 1)
    free_lo = lo_k in free_kinds
    free_hi = hi_k in free_kinds
    if free_hi and not free_lo:
        anchor_side = "hi"
    elif free_lo and not free_hi:
        anchor_side = "lo"
    elif free_hi and free_lo:
        anchor_side = "hi" if (lean_pos or hi_k == "wall") else "lo"
    else:
        anchor_side = "auto"

    return {
        "window": chosen,
        "next_batch": next_batch,
        "anchor_side": anchor_side,
        "lo_kind": lo_k,
        "hi_kind": hi_k,
        "fallen_lo": lo_k == "fallen",
        "fallen_hi": hi_k == "fallen",
        "seg_lo": seg_of[s_c][0],
        "seg_hi": seg_of[e_c][1],
    }


def plan_single_column_batch(
    front_prof: dict[str, Any] | None,
    *,
    score_row: np.ndarray | None = None,
    stable_row: np.ndarray | None = None,
    tipped_row: np.ndarray | None = None,
    risk_row: np.ndarray | None = None,
    tilt_mean: float = 0.0,
    occ_row: np.ndarray | None = None,
    inv_row: np.ndarray | None = None,
    used_row: np.ndarray | None = None,
    rejected_row: np.ndarray | None = None,
    slot_fails_row: np.ndarray | None = None,
    source_y: float = 0.338,
    k: int = 5,
    remaining_needed: int = 10,
) -> tuple[int, int] | None:
    """Return the optimal (r_first, r_last) batch window for a leaning or disrupted column."""
    det = plan_single_column_batch_detailed(
        front_prof,
        score_row=score_row,
        stable_row=stable_row,
        tipped_row=tipped_row,
        risk_row=risk_row,
        tilt_mean=tilt_mean,
        occ_row=occ_row,
        inv_row=inv_row,
        used_row=used_row,
        rejected_row=rejected_row,
        slot_fails_row=slot_fails_row,
        source_y=source_y,
        k=k,
        remaining_needed=remaining_needed,
    )
    return det["window"] if det is not None else None


def calibrate_wrist_packet_span(
    wrist_rgb: Any,
    eef_pose: Any,
    *,
    col_x: float,
    source_y: float,
    y_pick_cur: float,
    r_first: int,
    r_last: int,
    tilt_mean: float = 0.0,
    left_clear: bool = True,
    right_clear: bool = True,
    cal_wrist_rot: Any = None,
    cal_wrist_orig: Any = None,
    cal_wrist_focal: float | None = None,
    anchor_hint: str = "auto",
    seg_lo: int | None = None,
    seg_hi: int | None = None,
    fallen_lo_hint: bool = False,
    fallen_hi_hint: bool = False,
    cur_pinch_z: float = 0.010,
) -> dict[str, Any] | None:
    """Measure actual continuous cookie spacing from close-range left_wrist RGB at ph=2->3.

    Combines multi-plane 3D wrist projection (top center + away-edge height parallax +
    fallen top plane) with Conservation-of-Solid-Width blob partitioning and local
    bevel-crevice refinement to compute exact (pick_y, insert_gap, pinch_z_lift) for k=1..10.
    """
    img = _to_rgb_hwc_f64(wrist_rgb)
    if img is None:
        return None
    h_img, w_img = img.shape[:2]
    eef = np.asarray(eef_pose, dtype=np.float64).reshape(-1)
    if eef.size < 7 or not np.all(np.isfinite(eef[:7])):
        return None
    k = int(r_last) - int(r_first) + 1
    if k < 1 or k > 10:
        return None

    r_eef = _quat_to_rot_np(eef[3:7])

    r_ce = _WRIST_NOMINAL_C_FROM_E
    if cal_wrist_rot is not None:
        rc_arr = np.asarray(cal_wrist_rot, dtype=np.float64)
        if rc_arr.size == 9 and np.all(np.isfinite(rc_arr)):
            rc_mat = rc_arr.reshape(3, 3)
            if abs(float(np.linalg.det(rc_mat)) - 1.0) < 0.15:
                r_ce = rc_mat

    o_e = _WRIST_ORIGIN_EEF
    if cal_wrist_orig is not None:
        oe_arr = np.asarray(cal_wrist_orig, dtype=np.float64).reshape(-1)
        if oe_arr.size >= 3 and np.all(np.isfinite(oe_arr[:3])) and float(np.linalg.norm(oe_arr[:3])) < 0.25:
            o_e = oe_arr[:3]

    foc = _WRIST_FOCAL
    if cal_wrist_focal is not None:
        f_val = float(cal_wrist_focal)
        if math.isfinite(f_val) and 100.0 <= f_val <= 300.0:
            foc = f_val

    cam_origin = eef[:3] + r_eef @ o_e
    r_cw = r_ce @ r_eef.T
    if float(cam_origin[2]) <= COOKIE_TOP_SURFACE_Z + 0.030:
        return None

    sy = float(source_y)
    cx = float(col_x)
    y_wall_lo = sy - SOURCE_INNER_HALF_Y
    y_wall_hi = sy + SOURCE_INNER_HALF_Y
    y_grid = np.arange(y_wall_lo + 0.0005, y_wall_hi - 0.0004, 0.0004, dtype=np.float64)
    ny = len(y_grid)
    if ny < 20:
        return None

    f_scale = foc * (w_img / 256.0)
    u_center = 0.5 * (w_img - 1.0)
    v_center = 0.5 * (h_img - 1.0)

    def _sample_wrist_strip(
        dx_arr: np.ndarray, z_plane: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        wx = cx + dx_arr[None, :]
        wy = y_grid[:, None]
        pts = np.stack(np.broadcast_arrays(wx, wy, z_plane), axis=-1)
        p_cam = (pts - cam_origin[None, None, :]) @ r_cw.T
        depth = p_cam[..., 2]
        pos_d = depth > 0.025
        safe_d = np.where(pos_d, depth, 1.0)
        uv = np.stack(
            (u_center + f_scale * p_cam[..., 0] / safe_d, v_center + f_scale * p_cam[..., 1] / safe_d),
            axis=-1,
        )
        rgb_s, in_b = _bilinear_sample_rgb(img, uv)
        ck, neu, dark = classify_cookie_neutral_np(rgb_s)
        valid = pos_d & in_b & (~dark)
        cnt = np.maximum(1.0, valid.sum(axis=-1))
        ck_m = (ck & valid).sum(axis=-1) / cnt
        neu_m = (neu & valid).sum(axis=-1) / cnt
        lum = 0.299 * rgb_s[..., 0] + 0.587 * rgb_s[..., 1] + 0.114 * rgb_s[..., 2]
        ck_v = ck & valid
        ck_cnt = ck_v.sum(axis=-1)
        lum_m = np.where(
            ck_cnt > 0,
            (lum * ck_v).sum(axis=-1) / np.maximum(1.0, ck_cnt),
            (lum * valid).sum(axis=-1) / cnt,
        )
        vis_m = valid.mean(axis=-1)
        return ck_m, neu_m, lum_m, vis_m

    ck_c, neu_c, lum_c, vis_c = _sample_wrist_strip(np.linspace(-0.012, 0.012, 9), COOKIE_TOP_SURFACE_Z)

    away_sign = -1.0 if float(cam_origin[0]) >= cx else 1.0
    away_clear = bool(left_clear if away_sign < 0.0 else right_clear)
    dz_cam = max(0.05, float(cam_origin[2]) - COOKIE_TOP_SURFACE_Z)
    ratio = (COOKIE_TOP_SURFACE_Z - FALLEN_TOP_Z) / dz_cam
    dx_edge_base = 0.0215
    x_escape_abs = dx_edge_base + (dx_edge_base + away_sign * (cx - float(cam_origin[0]))) * ratio
    use_edge_parallax = away_clear and (x_escape_abs >= 0.0254)

    if use_edge_parallax:
        ck_e, _, _, vis_e = _sample_wrist_strip(away_sign * np.array([0.0205, 0.0220, 0.0235]), COOKIE_TOP_SURFACE_Z)
        stand_sig = np.where(vis_e > 0.25, np.minimum(ck_c, ck_e), ck_c)
    else:
        stand_sig = ck_c
    stand_sig = np.where(vis_c > 0.25, stand_sig, 0.0)

    ck_f, _, _, vis_f = _sample_wrist_strip(np.linspace(-0.010, 0.010, 5), FALLEN_TOP_Z)
    fallen_mask = (vis_f > 0.25) & (stand_sig < 0.35) & (ck_f > 0.45)

    blobs = _extract_runs(y_grid, stand_sig, thr=0.45, min_len=0.0032)
    if not blobs:
        return None

    # Partition each standing blob via Conservation-of-Solid-Width + local bevel-crevice refinement.
    theta = abs(float(np.clip(tilt_mean, -1.0, 1.0))) * math.radians(10.0)
    w_top = COOKIE_THICK
    p_pack = (COOKIE_THICK + 0.00020) / max(0.85, math.cos(theta))
    cookies: list[tuple[float, float, float]] = []

    for a_j, b_j in blobs:
        length = b_j - a_j
        n_j = max(1, int(round((length - w_top) / p_pack)) + 1)
        if n_j == 1:
            cookies.append((0.5 * (a_j + b_j), a_j, b_j))
            continue
        w_eff = min(w_top, length / float(n_j))
        step = (length - w_eff) / float(n_j - 1)
        seams = [a_j + 0.5 * w_eff + (i + 0.5) * step for i in range(n_j - 1)]

        # Local bevel-crevice refinement inside +/-1.0 mm only when clear luminance dip exists.
        refined: list[float] = []
        for idx_s, s_nom in enumerate(seams):
            lo_w = s_nom - 0.0010
            hi_w = s_nom + 0.0010
            sel = (y_grid >= lo_w) & (y_grid <= hi_w) & (vis_c > 0.30)
            s_best = s_nom
            if int(sel.sum()) >= 3:
                ys_w = y_grid[sel]
                lum_w = lum_c[sel]
                neu_w = neu_c[sel]
                l_peak = float(np.percentile(lum_w, 85))
                if l_peak > 20.0:
                    crev = 2.0 * neu_w + np.maximum(0.0, (l_peak - lum_w) / l_peak)
                    bi = int(np.argmax(crev))
                    if float(crev[bi]) - float(np.median(crev)) >= 0.08:
                        cand_s = float(ys_w[bi])
                        prev_edge = a_j if idx_s == 0 else refined[-1]
                        min_spc = 0.0056
                        max_spc = 0.0079
                        if min_spc <= (cand_s - prev_edge) <= max_spc:
                            rem_n = n_j - 1 - idx_s
                            if rem_n * min_spc <= (b_j - cand_s) <= rem_n * max_spc:
                                s_best = cand_s
            refined.append(s_best)

        edges = [a_j] + refined + [b_j]
        for i in range(n_j):
            cookies.append((0.5 * (edges[i] + edges[i + 1]), edges[i], edges[i + 1]))

    m_cnt = len(cookies)
    if m_cnt < k:
        return None

    y_cs = np.array([c[0] for c in cookies], dtype=np.float64)
    y_los = np.array([c[1] for c in cookies], dtype=np.float64)
    y_his = np.array([c[2] for c in cookies], dtype=np.float64)

    def _vis_range(y0: float, y1: float) -> float:
        sel = (y_grid >= y0) & (y_grid <= y1)
        return float(vis_c[sel].mean()) if np.any(sel) else 0.0

    def _fallen_span(y0: float, y1: float) -> float:
        sel = (y_grid >= y0) & (y_grid <= y1)
        return float(fallen_mask[sel].sum()) * 0.0004 if np.any(sel) else 0.0

    gap_lo = np.zeros(m_cnt, dtype=np.float64)
    gap_hi = np.zeros(m_cnt, dtype=np.float64)
    is_free_lo = np.zeros(m_cnt, dtype=bool)
    is_free_hi = np.zeros(m_cnt, dtype=bool)
    is_fallen_lo = np.zeros(m_cnt, dtype=bool)
    is_fallen_hi = np.zeros(m_cnt, dtype=bool)

    for m in range(m_cnt):
        if m == 0:
            gap_lo[m] = y_los[0] - y_wall_lo
            near_wall = gap_lo[m] < 0.016
            vis_ok = _vis_range(max(y_wall_lo, y_los[0] - 0.006), y_los[0] - 0.001) > 0.30
            is_free_lo[m] = near_wall or vis_ok
        else:
            gap_lo[m] = y_los[m] - y_his[m - 1]
            is_free_lo[m] = gap_lo[m] >= 0.0055

        if m == m_cnt - 1:
            gap_hi[m] = y_wall_hi - y_his[-1]
            near_wall = gap_hi[m] < 0.016
            vis_ok = _vis_range(y_his[-1] + 0.001, min(y_wall_hi, y_his[-1] + 0.006)) > 0.30
            is_free_hi[m] = near_wall or vis_ok
        else:
            gap_hi[m] = y_los[m + 1] - y_his[m]
            is_free_hi[m] = gap_hi[m] >= 0.0055

        if is_free_lo[m]:
            f_span = _fallen_span(max(y_wall_lo, y_los[m] - 0.022), y_los[m] - 0.001)
            is_fallen_lo[m] = f_span >= 0.0060
        if is_free_hi[m]:
            f_span = _fallen_span(y_his[m] + 0.001, min(y_wall_hi, y_his[m] + 0.022))
            is_fallen_hi[m] = f_span >= 0.0060

    lean_shift = 0.00217 * float(np.clip(tilt_mean, -1.0, 1.0))
    y_nom_first = sy + (float(r_first) - 9.5) * SOURCE_PITCH - lean_shift
    y_nom_last = sy + (float(r_last) - 9.5) * SOURCE_PITCH - lean_shift
    y_nom_mid = 0.5 * (y_nom_first + y_nom_last)

    eff_anchor = str(anchor_hint)
    if eff_anchor == "auto":
        if int(r_last) == 19:
            eff_anchor = "hi"
        elif int(r_first) == 0:
            eff_anchor = "lo"

    best_m: int | None = None
    best_cost = 1e9
    max_span = min(0.086, k * 0.0125 + 0.006)
    min_span = k * COOKIE_THICK - (0.0028 if k == 1 else 0.0022)
    for m0 in range(0, m_cnt - k + 1):
        m1 = m0 + k - 1
        span = float(y_his[m1] - y_los[m0])
        if span > max_span or span < min_span:
            continue
        mid = 0.5 * float(y_cs[m0] + y_cs[m1])
        if abs(mid - y_nom_mid) > 0.018:
            continue
        # Reject any candidate that spans across an internal fallen cookie.
        has_internal_fallen = False
        n_big_gap = 0
        for mi in range(m0, m1):
            if gap_hi[mi] >= 0.0065:
                n_big_gap += 1
                if gap_hi[mi] >= 0.011 and _fallen_span(y_his[mi] + 0.001, y_los[mi + 1] - 0.001) >= 0.0060:
                    has_internal_fallen = True
                    break
        if has_internal_fallen:
            continue

        cost = math.hypot(float(y_cs[m0]) - y_nom_first, float(y_cs[m1]) - y_nom_last)
        cost += 0.020 * float(n_big_gap)
        if eff_anchor == "hi" and is_free_hi[m1] and abs(float(y_cs[m1]) - y_nom_last) <= 0.015:
            cost -= 0.030
        elif eff_anchor == "lo" and is_free_lo[m0] and abs(float(y_cs[m0]) - y_nom_first) <= 0.015:
            cost -= 0.030
        if seg_hi is not None and int(seg_hi) > int(r_last):
            d_hi = int(seg_hi) - int(r_last)
            if (m1 + d_hi) < m_cnt and is_free_hi[m1 + d_hi]:
                cost -= 0.025
        if seg_lo is not None and int(seg_lo) < int(r_first):
            d_lo = int(r_first) - int(seg_lo)
            if (m0 - d_lo) >= 0 and is_free_lo[m0 - d_lo]:
                cost -= 0.025

        if cost < best_cost:
            best_cost = cost
            best_m = m0

    if best_m is None:
        return None

    m0 = best_m
    m1 = m0 + k - 1
    free_lo = bool(is_free_lo[m0])
    free_hi = bool(is_free_hi[m1])
    y_safe_lo = y_wall_lo + PAD_THICK + 0.0025
    y_safe_hi = y_wall_hi - PAD_THICK - 0.0025

    # Compute lean-aware inner finger faces (y_L, y_R).
    if free_lo:
        if lean_shift < 0.0:
            y_L = float(y_los[m0]) - abs(lean_shift) - 0.0014
        else:
            y_L = float(y_los[m0]) - 0.0018
        if m0 > 0:
            y_L = max(y_L, float(y_his[m0 - 1]) + 0.0020)
        y_L = max(y_L, y_safe_lo)
    elif m0 > 0:
        y_seam_lo = 0.5 * (float(y_his[m0 - 1]) + float(y_los[m0]))
        if tilt_mean > 0.35 and free_hi:
            bias_lo = min(0.0009, 0.35 * max(0.0, float(y_cs[m0]) - y_seam_lo))
            y_L = y_seam_lo + bias_lo
        else:
            y_L = y_seam_lo
    else:
        y_L = float(y_los[m0]) - 0.0012

    if free_hi:
        if lean_shift > 0.0:
            y_R = float(y_his[m1]) + abs(lean_shift) + 0.0014
        else:
            y_R = float(y_his[m1]) + 0.0018
        if m1 + 1 < m_cnt:
            y_R = min(y_R, float(y_los[m1 + 1]) - 0.0020)
        y_R = min(y_R, y_safe_hi)
    elif m1 + 1 < m_cnt:
        y_seam_hi = 0.5 * (float(y_his[m1]) + float(y_los[m1 + 1]))
        if tilt_mean < -0.35 and free_lo:
            bias_hi = min(0.0009, 0.35 * max(0.0, y_seam_hi - float(y_cs[m1])))
            y_R = y_seam_hi - bias_hi
        else:
            y_R = y_seam_hi
    else:
        y_R = float(y_his[m1]) + 0.0012

    # Ensure walls are never clipped even on extreme edge slots.
    y_L = max(y_L, y_safe_lo)
    y_R = min(y_R, y_safe_hi)
    insert_gap = float(y_R - y_L)
    min_req_gap = float(k) * COOKIE_THICK + 0.0008
    if insert_gap < min_req_gap or insert_gap > 0.0885:
        return None

    pick_y = 0.5 * (y_L + y_R)
    if abs(pick_y - float(y_pick_cur)) > 0.022:
        return None

    nom_gap = float(k) * COOKIE_THICK + float(max(0, k - 1)) * 0.0025 + 0.0015
    gap_delta = insert_gap - nom_gap

    fallen_lo = bool(free_lo and (is_fallen_lo[m0] or (fallen_lo_hint and gap_lo[m0] >= 0.010)))
    fallen_hi = bool(free_hi and (is_fallen_hi[m1] or (fallen_hi_hint and gap_hi[m1] >= 0.010)))
    pinch_z_lift = compute_fallen_clearance_dz(eef[3:7], cur_pinch_z) if (fallen_lo or fallen_hi) else 0.0

    anchor_used = "both" if (free_lo and free_hi) else ("hi" if free_hi else ("lo" if free_lo else "interior"))
    return {
        "pick_y": float(pick_y),
        "insert_gap": float(insert_gap),
        "gap_delta": float(gap_delta),
        "y_lo_finger": float(y_L),
        "y_hi_finger": float(y_R),
        "fallen_adj_lo": fallen_lo,
        "fallen_adj_hi": fallen_hi,
        "pinch_z_lift": float(pinch_z_lift),
        "cookie_centers": y_cs[m0 : m1 + 1].tolist(),
        "anchor_used": anchor_used,
    }


def compute_loose_gather_opening(
    *,
    cur_open: float,
    jaw_open_obs: float,
    count: float,
    min_force: float,
    max_force: float,
    hw_speed: float,
    is_wide: bool,
) -> float | None:
    """Force- and lag-bounded loose-gather gripper closing for ph=5.

    Accelerates empty-air approach and low-force loose multi-cookie gather on wide
    layouts at >1x speed while guaranteeing 100% official 1x closing inside the final
    3.2 mm pinch zone and immediately vetoing on force spikes or actuator lag.
    """
    s = float(hw_speed)
    if s <= 1.05:
        return None
    cnt = float(count)
    compact_w = cnt * COOKIE_THICK
    actual_gap = 0.0053616 + 0.085 * float(jaw_open_obs)
    excess_gap = actual_gap - compact_w

    # Pure empty-air approach (zero pad contact): fast safe close down to +2.2 mm above compact.
    if float(max_force) < 0.02:
        safe_floor = max(0.0, (compact_w + 0.0022 - 0.0053616) / 0.085)
        if float(cur_open) > safe_floor + 0.004:
            return float(max(safe_floor, float(cur_open) - 0.0055 * (s - 1.0)))
        return None

    # Loose multi-cookie sliding gather: strictly gated on wide layout, large packet,
    # outside final 3.2 mm pinch zone, low sliding force, and tight actuator tracking.
    if (
        (not is_wide)
        or cnt < 3.5
        or excess_gap <= 0.0032
        or float(max_force) >= 0.65
        or (float(jaw_open_obs) - float(cur_open)) >= 0.014
    ):
        return None

    safe_floor_g = max(0.0, (compact_w + 0.0032 - 0.0053616) / 0.085)
    extra_step = min(0.0065, 0.0024 * (s - 1.0))
    nxt = float(max(safe_floor_g, float(cur_open) - extra_step))
    return nxt if nxt < float(cur_open) - 1e-6 else None


def detect_incompressible_jam(
    *,
    jaw_open_obs: float,
    count: float,
    min_force: float,
    max_force: float,
    age: float,
    streak: int,
    prev_gap: float | None,
) -> tuple[bool, int, float]:
    """Detect a physically incompressible (k+1)-cookie wedge early in ph=5 close.

    Returns (should_bail, next_streak, cur_gap). Only triggers after >=18 consecutive
    stalled high-force steps with actual gap >= 4.2 mm wider than k solid cookies.
    """
    cur_gap = 0.0053616 + 0.085 * float(jaw_open_obs)
    k = float(count)
    if (
        k < 1.5
        or float(age) < 22.0
        or float(min_force) <= 1.6
        or float(max_force) <= 2.0
        or cur_gap <= k * COOKIE_THICK + 0.0042
    ):
        return False, 0, cur_gap
    stalled = (prev_gap is None) or ((float(prev_gap) - cur_gap) < 0.00025)
    nxt_streak = (int(streak) + 1) if stalled else 0
    return (nxt_streak >= 18), nxt_streak, cur_gap


# ---------------------------------------------------------------------------
# Evidence-Backed Source Slot Failure Memory & Clean-Single RGB Recovery
# ---------------------------------------------------------------------------


def profile_source_upright_map(
    rgb: Any,
    source_xy: Any,
    wide: bool,
    *,
    col_x: Any = None,
    homography: Any = None,
    occ_4x20: Any = None,
    inv_4x20: Any = None,
    used_4x20: Any = None,
) -> dict[str, Any] | None:
    """Project all 4 source columns with 3D height parallax to separate upright tops from fallen cookies."""
    if rgb is None:
        return None
    sxy = np.asarray(source_xy, dtype=np.float64).reshape(-1)
    if sxy.size < 2 or not np.all(np.isfinite(sxy[:2])):
        return None
    col_step = 0.0544 if bool(wide) else 0.0504
    cx_arr = np.array([float(sxy[0]) + (c - 1.5) * col_step for c in range(4)], dtype=np.float64)
    if col_x is not None:
        cx_in = np.asarray(col_x, dtype=np.float64).reshape(-1)
        if cx_in.size >= 4:
            for c in range(4):
                if math.isfinite(float(cx_in[c])) and abs(float(cx_in[c])) > 1e-4:
                    cx_arr[c] = float(cx_in[c])

    col_active = np.ones(4, dtype=bool)
    if occ_4x20 is not None or inv_4x20 is not None:
        occ_np = (
            np.asarray(occ_4x20, dtype=np.float32).reshape(4, 20) > 0.5
            if occ_4x20 is not None
            else np.zeros((4, 20), dtype=bool)
        )
        inv_np = (
            np.asarray(inv_4x20, dtype=np.float32).reshape(4, 20) > 0.5
            if inv_4x20 is not None
            else np.zeros((4, 20), dtype=bool)
        )
        used_np = (
            np.asarray(used_4x20, dtype=np.float32).reshape(4, 20) > 0.5
            if used_4x20 is not None
            else np.zeros((4, 20), dtype=bool)
        )
        col_active = ((occ_np | inv_np) & (~used_np)).any(axis=1)

    standing = np.zeros((4, 20), dtype=np.float32)
    standing_peak = np.zeros((4, 20), dtype=np.float32)
    fallen = np.zeros((4, 20), dtype=np.float32)
    visible = np.zeros((4, 20), dtype=np.float32)
    any_ok = False
    for c in range(4):
        left_clr = bool(c == 0 or not bool(col_active[c - 1]))
        right_clr = bool(c == 3 or not bool(col_active[c + 1]))
        prof = profile_front_column(
            rgb,
            sxy,
            float(cx_arr[c]),
            homography=homography,
            left_clear=left_clr,
            right_clear=right_clr,
        )
        if prof is None:
            continue
        any_ok = True
        standing[c] = prof["slot_standing"]
        standing_peak[c] = prof["slot_standing_peak"]
        fallen[c] = prof["slot_fallen"]
        visible[c] = prof["slot_visible"]
    if not any_ok:
        return None
    return {
        "standing": standing,
        "standing_peak": standing_peak,
        "fallen": fallen,
        "visible": visible,
    }


def classify_pick_failure(
    *,
    pre_ph: int,
    count: float,
    jaw_open: float,
    min_force: float,
    max_force: float,
    eef_z: float,
    pick_z: float,
    age: float,
    empty_bail: bool = False,
) -> str:
    """Classify a grasp recovery into physically distinct failure modes from public sensors.

    Returns one of:
      - ``"empty"``: jaws closed cleanly through upright grasp height with zero contact.
      - ``"slipped"``: bilateral grip succeeded in ph=5, then lost grip during lift/transport (ph=6/7/8).
      - ``"fallen_blocked"``: single-slot grasp obstructed, unilateral contact, jammed, or stuck high.
      - ``"group_fail"``: multi-cookie grasp (k>=2) jammed, slipped, or partially closed without proving all slots empty.
    """
    ph = int(pre_ph)
    k = max(1, int(round(float(count))))
    actual_gap = 0.0053616 + 0.085 * float(jaw_open)
    if ph in (6, 7, 8):
        return "slipped"
    if ph == 5:
        at_depth = float(eef_z) <= float(pick_z) + 0.0045
        no_contact = float(max_force) < 0.08
        if at_depth and no_contact:
            if k == 1 and (bool(empty_bail) or actual_gap <= 0.00605 or float(age) >= 70.0):
                return "empty"
            if k >= 2 and actual_gap <= 0.00605:
                return "empty"
        return "fallen_blocked" if k == 1 else "group_fail"
    # ph == 4 (descend blocked/timeout/danger) or unexpected early grasp abort
    return "fallen_blocked" if k == 1 else "group_fail"


class SourceSelectionMemory:
    """Typed per-slot belief memory separating empty, fallen/blocked, slipped, collateral, and mis-excluded slots."""

    def __init__(self) -> None:
        self.empty_confirmed = np.zeros(80, dtype=np.int32)
        self.fallen_confirmed = np.zeros(80, dtype=np.int32)
        self.blocked_single = np.zeros(80, dtype=np.int32)
        self.slip_single = np.zeros(80, dtype=np.int32)
        self.dropped_after_lift = np.zeros(80, dtype=np.int32)
        self.group_fail = np.zeros(80, dtype=np.int32)
        self.mis_excl_rechecks = np.zeros(80, dtype=np.int32)
        self.wrist_reconfirmed_empty = np.zeros(80, dtype=np.int32)
        self.total_failures: int = 0
        self.last_kind: str = ""
        self.last_slots: list[int] = []

    def reset(self) -> None:
        self.empty_confirmed.fill(0)
        self.fallen_confirmed.fill(0)
        self.blocked_single.fill(0)
        self.slip_single.fill(0)
        self.dropped_after_lift.fill(0)
        self.group_fail.fill(0)
        self.mis_excl_rechecks.fill(0)
        self.wrist_reconfirmed_empty.fill(0)
        self.total_failures = 0
        self.last_kind = ""
        self.last_slots = []

    @property
    def has_failures(self) -> bool:
        return self.total_failures > 0

    @property
    def has_hard_exclusions(self) -> bool:
        return bool(np.any(self.hard_excluded_mask()))

    def hard_excluded_mask(self) -> np.ndarray:
        return (
            (self.empty_confirmed >= 1)
            | (self.fallen_confirmed >= 1)
            | (self.blocked_single >= 2)
            | (self.slip_single >= 2)
            | (self.dropped_after_lift >= 1)
            | (self.wrist_reconfirmed_empty >= 1)
        )

    def single_failed_mask(self) -> np.ndarray:
        return self.hard_excluded_mask() | (self.blocked_single >= 1) | (self.slip_single >= 1)

    def is_collateral_only(self, slot: int) -> bool:
        s = int(slot)
        if not (0 <= s < 80):
            return False
        if int(self.group_fail[s]) < 1:
            return False
        return not bool(
            self.empty_confirmed[s] >= 1
            or self.fallen_confirmed[s] >= 1
            or self.blocked_single[s] >= 1
            or self.slip_single[s] >= 1
            or self.dropped_after_lift[s] >= 1
            or self.wrist_reconfirmed_empty[s] >= 1
        )

    def record_failure(
        self,
        slots: list[int] | np.ndarray,
        *,
        pre_ph: int,
        count: float,
        jaw_open: float,
        min_force: float,
        max_force: float,
        eef_z: float,
        pick_z: float,
        age: float,
        empty_bail: bool = False,
        visual_fallen: bool = False,
        was_recheck: bool = False,
    ) -> str:
        idxs = [int(s) for s in slots if 0 <= int(s) < 80]
        if not idxs:
            return ""
        kind = classify_pick_failure(
            pre_ph=pre_ph,
            count=count,
            jaw_open=jaw_open,
            min_force=min_force,
            max_force=max_force,
            eef_z=eef_z,
            pick_z=pick_z,
            age=age,
            empty_bail=empty_bail,
        )
        self.total_failures += 1
        self.last_kind = kind
        self.last_slots = list(idxs)
        k_eff = len(idxs)
        if kind == "empty":
            for s in idxs:
                self.empty_confirmed[s] += 1
        elif kind == "slipped":
            if k_eff == 1:
                s = idxs[0]
                if int(pre_ph) in (7, 8):
                    self.dropped_after_lift[s] += 1
                else:
                    self.slip_single[s] += 1
            else:
                for s in idxs:
                    self.group_fail[s] += 1
        elif kind == "fallen_blocked":
            stuck_high = int(pre_ph) == 4 and float(eef_z) > float(pick_z) + 0.0040
            danger_hit = float(max_force) > 20.0
            for s in idxs:
                self.blocked_single[s] += 1
                if (
                    self.blocked_single[s] >= 2
                    or bool(visual_fallen)
                    or bool(was_recheck)
                    or stuck_high
                    or danger_hit
                ):
                    self.fallen_confirmed[s] += 1
        else:
            for s in idxs:
                self.group_fail[s] += 1
        return kind

    def record_mis_excl_recheck(self, slot: int) -> None:
        s = int(slot)
        if 0 <= s < 80:
            self.mis_excl_rechecks[s] += 1

    def record_wrist_reconfirmed_empty(self, slot: int) -> None:
        s = int(slot)
        if 0 <= s < 80:
            self.wrist_reconfirmed_empty[s] += 1
            self.total_failures += 1

    def record_carried(self, slots: list[int] | np.ndarray) -> None:
        # Successful lift clears any stale recheck status on lifted slots.
        for s in slots:
            si = int(s)
            if 0 <= si < 80:
                self.mis_excl_rechecks[si] = max(0, int(self.mis_excl_rechecks[si]))

    def on_live_source_edit(self, visible_80: np.ndarray, *, moved: bool = False) -> np.ndarray:
        """Clear stale failure exclusions on slots that visibly contain upright stock after a live edit."""
        vis = np.asarray(visible_80, dtype=np.float32).reshape(80) > 0.5
        cleared = vis & (
            self.hard_excluded_mask()
            | (self.blocked_single >= 1)
            | (self.slip_single >= 1)
            | (self.group_fail >= 1)
            | (self.mis_excl_rechecks >= 1)
        )
        if np.any(cleared):
            self.empty_confirmed[cleared] = 0
            self.fallen_confirmed[cleared] = 0
            self.blocked_single[cleared] = 0
            self.slip_single[cleared] = 0
            self.dropped_after_lift[cleared] = 0
            self.group_fail[cleared] = 0
            self.mis_excl_rechecks[cleared] = 0
            self.wrist_reconfirmed_empty[cleared] = 0
        if moved:
            # A translated tray invalidates stale close-range wrist recheck vetoes until re-observed.
            self.wrist_reconfirmed_empty[:] = 0
            self.mis_excl_rechecks[:] = 0
        return cleared


def compute_visual_fallen_mask(
    upright_map: dict[str, Any] | None,
    *,
    score_80: np.ndarray | None = None,
    stable_80: np.ndarray | None = None,
    tipped_80: np.ndarray | None = None,
) -> np.ndarray:
    """Identify slots visually occupied by flat/fallen cookies rather than standing upright tops."""
    vis_fallen = np.zeros(80, dtype=bool)
    if tipped_80 is not None:
        tip = np.asarray(tipped_80, dtype=np.float32).reshape(80)
        vis_fallen |= tip >= 0.55
    if upright_map is not None:
        st = np.asarray(upright_map["standing"], dtype=np.float32).reshape(80)
        pk = np.asarray(upright_map["standing_peak"], dtype=np.float32).reshape(80)
        fa = np.asarray(upright_map["fallen"], dtype=np.float32).reshape(80)
        vi = np.asarray(upright_map["visible"], dtype=np.float32).reshape(80)
        vis_ok = vi >= 0.35
        vis_fallen |= vis_ok & (fa >= 0.35) & (st < 0.32) & (pk < 0.55)
        if score_80 is not None and stable_80 is not None:
            sc = np.asarray(score_80, dtype=np.float32).reshape(80)
            sb = np.asarray(stable_80, dtype=np.float32).reshape(80)
            vis_fallen |= vis_ok & (st < 0.16) & (pk < 0.30) & (sb < 0.45) & (sc < 0.45)
    return vis_fallen


def rank_clean_single_candidates(
    memory: SourceSelectionMemory,
    *,
    occ_80: np.ndarray,
    used_80: np.ndarray,
    rejected_80: np.ndarray,
    wrist_empty_80: np.ndarray | None = None,
    avoid_4: np.ndarray | None = None,
    slot_fails_80: np.ndarray | None = None,
    col_fails_4: np.ndarray | None = None,
    score_80: np.ndarray | None = None,
    stable_80: np.ndarray | None = None,
    tipped_80: np.ndarray | None = None,
    risk_80: np.ndarray | None = None,
    raw_ev_80: np.ndarray | None = None,
    upright_map: dict[str, Any] | None = None,
    obs_age: float = 0.0,
    allow_recheck: bool = True,
    steep_col_pen: float = 0.30,
) -> list[dict[str, Any]]:
    """Rank clean upright k=1 source candidates across evidence-backed recovery tiers.

    Tiers (strictly prioritized):
      0: Primary untouched clean upright (occ=1, unrejected, non-avoided, unfailed).
      1: Untouched clean upright via relaxed avoid, collateral group_fail, or 3D-parallax RGB recovery.
      2: Bounded 1-shot re-check of stale source_rejected with strong front-RGB upright confirmation
         and Row-0 occlusion guard (never overrides live wrist_empty or tactile empty).
      3: Slipped-once single retry (gripped bilaterally then slipped in ph=6, still visually upright).
      4: Blocked-once single retry (only if visually clean upright, never fallen/empty).
    """
    occ = np.asarray(occ_80, dtype=np.float32).reshape(80) > 0.5
    used = np.asarray(used_80, dtype=np.float32).reshape(80) > 0.5
    rej = np.asarray(rejected_80, dtype=np.float32).reshape(80) > 0.5
    w_emp = (
        np.asarray(wrist_empty_80, dtype=np.float32).reshape(80) > 0.5
        if wrist_empty_80 is not None
        else np.zeros(80, dtype=bool)
    )
    av4 = (
        np.asarray(avoid_4, dtype=np.float32).reshape(4) > 0.5
        if avoid_4 is not None
        else np.zeros(4, dtype=bool)
    )
    sf = (
        np.asarray(slot_fails_80, dtype=np.float32).reshape(80)
        if slot_fails_80 is not None
        else np.zeros(80, dtype=np.float32)
    )
    cf = (
        np.asarray(col_fails_4, dtype=np.float32).reshape(4)
        if col_fails_4 is not None
        else np.zeros(4, dtype=np.float32)
    )
    sc_arr = (
        np.asarray(score_80, dtype=np.float32).reshape(80)
        if score_80 is not None
        else occ.astype(np.float32)
    )
    sb_arr = (
        np.asarray(stable_80, dtype=np.float32).reshape(80)
        if stable_80 is not None
        else sc_arr
    )
    tip_arr = (
        np.asarray(tipped_80, dtype=np.float32).reshape(80)
        if tipped_80 is not None
        else np.zeros(80, dtype=np.float32)
    )
    rsk_arr = (
        np.asarray(risk_80, dtype=np.float32).reshape(80)
        if risk_80 is not None
        else np.zeros(80, dtype=np.float32)
    )
    rev_arr = (
        np.asarray(raw_ev_80, dtype=np.float32).reshape(80)
        if raw_ev_80 is not None
        else occ.astype(np.float32)
    )

    has_prof = upright_map is not None
    st_arr = (
        np.asarray(upright_map["standing"], dtype=np.float32).reshape(80)
        if has_prof
        else np.zeros(80, dtype=np.float32)
    )
    pk_arr = (
        np.asarray(upright_map["standing_peak"], dtype=np.float32).reshape(80)
        if has_prof
        else np.zeros(80, dtype=np.float32)
    )
    fa_arr = (
        np.asarray(upright_map["fallen"], dtype=np.float32).reshape(80)
        if has_prof
        else np.zeros(80, dtype=np.float32)
    )
    vi_arr = (
        np.asarray(upright_map["visible"], dtype=np.float32).reshape(80)
        if has_prof
        else np.zeros(80, dtype=np.float32)
    )

    hard_excl = memory.hard_excluded_mask()
    single_failed = memory.single_failed_mask()
    vis_fallen = compute_visual_fallen_mask(
        upright_map,
        score_80=score_80,
        stable_80=stable_80,
        tipped_80=tipped_80,
    )

    occ_4x20 = occ.reshape(4, 20)
    used_4x20 = used.reshape(4, 20)
    rev_4x20 = rev_arr.reshape(4, 20)
    vf_4x20 = vis_fallen.reshape(4, 20)
    st_4x20 = st_arr.reshape(4, 20)

    cands: list[dict[str, Any]] = []
    for s in range(80):
        if used[s] or w_emp[s] or hard_excl[s] or vis_fallen[s]:
            continue
        c = s // 20
        r = s % 20
        is_occ = bool(occ[s])
        is_rej = bool(rej[s])
        is_av = bool(av4[c])
        collat = memory.is_collateral_only(s)
        s_failed = bool(single_failed[s])
        prof_vis = has_prof and (float(vi_arr[s]) >= 0.35)
        st_s = float(st_arr[s])
        pk_s = float(pk_arr[s])
        fa_s = float(fa_arr[s])
        tip_s = float(tip_arr[s])
        sc_s = float(sc_arr[s])
        sb_s = float(sb_arr[s])
        rev_s = float(rev_arr[s])
        rsk_s = float(rsk_arr[s])
        sf_s = float(sf[s])

        prof_upright = prof_vis and ((st_s >= 0.42) or (pk_s >= 0.72)) and (fa_s <= 0.25) and (rev_s >= 0.22)
        meta_upright = (not prof_vis) and (float(obs_age) >= 4.0) and (sc_s >= 0.35) and (rev_s >= 0.34) and (tip_s < 0.50)

        tier: int | None = None
        needs_unreject = False
        if not is_rej:
            if not s_failed:
                if is_occ and (not is_av) and (int(memory.group_fail[s]) == 0) and (sf_s < 1.5):
                    tier = 0
                elif is_occ and ((sf_s < 1.5) or collat):
                    tier = 1
                elif (not is_occ) and ((sf_s < 0.5) or collat) and (tip_s < 0.50) and (prof_upright or meta_upright):
                    tier = 1
            elif int(memory.slip_single[s]) == 1 and int(memory.blocked_single[s]) == 0:
                if (tip_s < 0.45) and (
                    is_occ or (prof_vis and ((st_s >= 0.40) or (pk_s >= 0.68)) and (fa_s <= 0.28))
                ):
                    tier = 3
            elif int(memory.blocked_single[s]) == 1 and int(memory.slip_single[s]) == 0:
                if (tip_s < 0.35) and (
                    is_occ or (prof_vis and (st_s >= 0.48) and (fa_s <= 0.22))
                ):
                    tier = 4
        else:
            # Tier 2: bounded 1-shot re-check of a stale wrist rejection when front RGB strongly confirms
            # a standing upright cookie and Row-0 is not occluded by an occupied Row-1 neighbor.
            if (
                bool(allow_recheck)
                and float(obs_age) >= 6.0
                and int(memory.mis_excl_rechecks[s]) == 0
                and int(memory.wrist_reconfirmed_empty[s]) == 0
                and (not s_failed)
                and ((sf_s < 0.5) or collat)
                and (tip_s < 0.35)
            ):
                row0_safe = (r > 0) or (float(rev_4x20[c, 1]) < 0.45 and not bool(occ_4x20[c, 1]))
                if row0_safe:
                    strong_prof = (
                        prof_vis
                        and (float(vi_arr[s]) >= 0.40)
                        and ((st_s >= 0.45) or (pk_s >= 0.75))
                        and (fa_s <= 0.22)
                        and (rev_s >= 0.30)
                    )
                    strong_meta = (
                        (not prof_vis)
                        and (sc_s >= 0.50)
                        and (sb_s >= 0.45)
                        and (rev_s >= 0.40)
                    )
                    if strong_prof or strong_meta:
                        tier = 2
                        needs_unreject = True

        if tier is None:
            continue

        # Score clean boundary clearance (prefer isolated / clear-entry upright cookies away from fallen debris).
        boundary_sc = 0.0
        for nr in (r - 1, r + 1):
            if nr < 0 or nr >= 20:
                boundary_sc += 0.35
            elif vf_4x20[c, nr]:
                boundary_sc -= 0.45
            else:
                nbr_standing = bool(occ_4x20[c, nr] and not used_4x20[c, nr]) or (
                    has_prof and float(st_4x20[c, nr]) >= 0.42
                )
                if not nbr_standing:
                    boundary_sc += 0.35

        qual_sc = (
            boundary_sc
            + 0.60 * sb_s
            + 0.40 * sc_s
            - 1.50 * tip_s
            - 0.50 * rsk_s
            - 0.60 * float(min(int(memory.group_fail[s]), 2))
            - 0.40 * float(is_av)
            - 0.35 * float(min(float(cf[c]), 3.0))
            - (float(steep_col_pen) if c >= 2 else 0.0)
            - 0.001 * float(s)
        )
        if prof_vis:
            qual_sc += 1.20 * st_s + 0.40 * pk_s - 0.80 * fa_s

        cands.append(
            {
                "slot": s,
                "col": c,
                "row": r,
                "tier": tier,
                "score": float(qual_sc),
                "needs_unreject": needs_unreject,
                "needs_relax_avoid": is_av,
                "standing": st_s,
                "fallen": fa_s,
                "tipped": tip_s,
            }
        )

    cands.sort(key=lambda d: (d["tier"], -d["score"]))
    return cands
