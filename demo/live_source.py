"""Track translated source trays from paired public RGB exposures."""

from functools import lru_cache

import cv2
import numpy as np
import torch
from native_nn.vision import SOURCE_HALF, SOURCE_RIM_Z, project_np

from .source_reader import estimate_source, stripe_features

# Rectify the source-rim plane at half-millimetre spacing for fast template matching.
_SCALE = 0.0005
_ORIGIN = np.array([-0.04, 0.14])
_SIZE = (820, 700)
_CENTER = np.array([279, 245])


@lru_cache(maxsize=1)
def _rim():
    y, x = np.mgrid[-_CENTER[1] : _CENTER[1] + 1, -_CENTER[0] : _CENTER[0] + 1]
    dx = np.abs(x) * _SCALE - SOURCE_HALF[0]
    dy = np.abs(y) * _SCALE - SOURCE_HALF[1]
    d = np.maximum(dx, dy)
    band = (np.abs(d) <= 0.005).astype(np.float32)
    outer = ((np.abs(d) >= 0.007) & (np.abs(d) < 0.0125)).astype(np.float32)
    return band / band.sum() - outer / outer.sum()


def _plane(image, h):
    xy = np.array([[0.0, 0.0], [0.4, 0.0], [0.0, 0.5], [0.4, 0.5]])
    if h is None:
        uv = project_np(np.c_[xy, np.full(len(xy), SOURCE_RIM_Z)])
    else:
        proj = np.c_[xy, np.ones(len(xy))] @ h.reshape(3, 3).T
        uv = 127.5 * (1.0 + proj[:, :2] / proj[:, 2:])
    matrix = cv2.getPerspectiveTransform(uv.astype(np.float32), ((xy - _ORIGIN) / _SCALE).astype(np.float32))
    return cv2.warpPerspective(image, matrix, _SIZE)


def _source_match(image, h):
    light = image.min(2).astype(np.float32)
    top = _plane(light, h)
    match = cv2.matchTemplate(top, _rim(), cv2.TM_CCORR)
    _, val, _, (cx, cy) = cv2.minMaxLoc(match)
    # Quadratic subpixel interpolation at the correlation peak.
    position = np.array([cx, cy], dtype=float)
    for axis in range(2):
        a = match[cy] if axis == 0 else match[:, cx]
        i = (cx, cy)[axis]
        if 0 < i < len(a) - 1:
            position[axis] += 0.5 * (a[i + 1] - a[i - 1]) / max(2 * val - a[i - 1] - a[i + 1], 1e-6)
    return _ORIGIN + _SCALE * (position + _CENTER), val


def _set_source(policy, xy, valid):
    s = policy.state
    cur = s["source_xy"]
    if valid:
        pos = cur.new_tensor(xy).reshape_as(cur)
        delta = pos - cur
        cols = s["source_column_x"]
        cols.add_((cols != 0.0).to(cols.dtype) * delta[:, :1])
        cur.copy_(pos)
        s["calibration_source_xy"].copy_(pos)
    policy._last_src_box["xy"] = cur.clone()
    policy._last_src_box["valid"] = cur.new_full((1,), float(valid))


@torch.inference_mode()
def update_source(policy, before, after):
    """Estimate the translation and visible rows without consuming an editor hint.

    A source edit can happen with the wrist over the old tray. When the rim is
    obscured we leave all inventory and pose estimates untouched and wait for
    a fresh public planning view.
    """
    s = policy.state
    h = s["calibration_front_h"].detach().cpu().numpy() if s["calibration_active"][0, 0] > 0.5 else None
    old = s["source_xy"][0].detach().cpu().numpy().copy()
    now, quality = _source_match(after, h)
    if quality < 26:
        _set_source(policy, old, False)
        if getattr(policy, "_pending_source_view", None) is None:
            policy._pending_source_view = before.copy()
        return False
    # Cancelling the bias common to both exposures improves displacement
    # estimates under randomized front-camera intrinsics.
    was, prior_quality = _source_match(before, h)
    if prior_quality >= 26 and abs(old - was).max() < 0.004:
        shift = now - was
        xy = old + shift if abs(shift).max() > 0.00055 else old
    else:
        xy = now
    _set_source(policy, xy, True)
    policy._pending_source_view = None
    if hasattr(policy,'_survey'):
        policy._survey.refresh()
        policy._aborted_windows.clear()
        policy._braced_at.clear()
    wide = int(s["source_layout"][0].argmax().item())
    raw = torch.from_numpy(np.ascontiguousarray(after)).permute(2, 0, 1).float()[None]
    policy._source_rgb = raw.to(policy.device)
    score, stable, risk = estimate_source(raw, xy, wide, h)
    visible = stable > 0.5 if (stable > 0.9).sum() >= 24 else (score > 0.5) & (risk < 0.85)
    occupied = visible.reshape(1, 80).to(s["source_initial_inventory"])
    if abs(xy - old).max() > 0.00055:
        # A moving tray may carry a previously visible row into the shadow
        # of the hand. Maintain the prior in the occluded part of the image.
        samples = stripe_features(raw, xy, wide, h).reshape(80, 7, 25)[:, :3, 12:17] * 255.0
        dim = samples.amax(1).mean(1) < 75
        neutral = (samples.amax(1) - samples.amin(1)).mean(1) < 18
        prior = (s["source_initial_inventory"] > 0.5) & (s["source_rejected"] < 0.5)
        # During transport the fast controller can still have its old
        # ledger until it flushes the motion state on the next camera step.
        motion = getattr(policy, "_motion_cache", None)
        if motion is not None and motion.valid and 7 <= motion.phase_idx <= 12:
            prior &= s["selected_source"].reshape_as(prior) < 0.5
        obscured = (dim & neutral).reshape(1, 80).to(prior.device)
        occupied = torch.maximum(occupied, (prior & obscured).to(occupied))
    s["source_initial_inventory"].copy_(torch.maximum(s["source_used"], occupied))
    s["source_rejected"].mul_(1.0 - visible.reshape(1, 80).to(occupied))
    policy._upright_map_cache = None
    src_mem = getattr(policy, "_source_memory", None)
    if src_mem is not None:
        vis_np = visible.detach().cpu().numpy().reshape(80)
        cleared = src_mem.on_live_source_edit(vis_np, moved=bool(abs(xy - old).max() > 0.00055))
        if np.any(cleared) and hasattr(policy, "_fail_tracker") and "slot" in policy._fail_tracker:
            clr_t = torch.from_numpy(cleared).to(device=policy._fail_tracker["slot"].device)
            policy._fail_tracker["slot"][clr_t] = 0.0
    return True
