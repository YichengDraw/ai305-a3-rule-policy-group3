"""Estimate lattice pitch from visible top edges in the raw front view."""

import numpy as np
import torch
from native_nn.vision import CAMERA_POSITION, SOURCE_PITCH, project_np
from torch.nn import functional as F

from .source_reader import estimate_source


def sample(raw, xy, h):
    x = xy[0] + np.linspace(-0.112, 0.112, 225)
    y = xy[1] + (np.arange(20) - 9.5) * SOURCE_PITCH
    xyz = np.stack(
        np.broadcast_arrays(
            x[None, None, :], y[:, None, None] + np.array([-0.001, 0.0, 0.001])[None, :, None], 0.781
        ),
        axis=-1,
    )
    if h is None or not np.any(h):
        uv = project_np(xyz)
    else:
        plane = CAMERA_POSITION + (xyz - CAMERA_POSITION) * ((0.776 - 1.25) / (0.781 - 1.25))
        plane[..., 2] = 1.0
        proj = plane @ h.reshape(3, 3).T
        uv = 127.5 * (1.0 + proj[..., :2] / proj[..., 2:])
    grid = torch.from_numpy((uv / 127.5 - 1.0).reshape(1, 20, -1, 2).astype(np.float32))
    v = F.grid_sample(raw.cpu(), grid, align_corners=True).reshape(3, 20, 3, 225).mean(2).numpy()
    return v


def exposed_edges(profile, seen):
    # Exposed -X top edges, sampled in millimetres relative to the box centre.
    top = profile.max(0)
    color = (top - profile.min(0)) / (top + 18.0)
    result = []
    for i, mid in enumerate((-103, -50, 2, 54)):
        active = seen[i].copy()
        if i:
            near = seen[i - 1]
            active &= ~(near | np.r_[near[1:], False] | np.r_[False, near[:-1]])
        xx = mid + np.arange(-9, 11)
        vals = color[active][:, 112 + xx]
        lo = vals[:, :3].mean(-1)
        hi = vals[:, -3:].mean(-1)
        ok = (hi - lo) > 0.20
        v = np.clip((vals[ok] - lo[ok, None]) / (hi[ok] - lo[ok])[:, None], 0, 1)
        result.append(xx[-1] + 0.5 - v.sum(-1))
    return result


def measured_pitch(edges):
    # First use the exposed outer columns, 6 mm apart between settings.
    votes = []
    left, right = edges[0], edges[3]
    if len(left) >= 3:
        if left.mean() < -102.5:
            votes.append(1)
        if left.mean() > -101:
            votes.append(0)
    if len(right) >= 3:
        if right.mean() < 54.5:
            votes.append(0)
        if right.mean() > 56.5:
            votes.append(1)
    if votes:
        return votes[0] if min(votes) == max(votes) else None

    # With scattered pieces, the absolute box centre may drift. The span
    # of exposed edges on two different columns cancels that displacement.
    active = [i for i, group in enumerate(edges) if len(group)]
    if len(active) < 2:
        return None
    first, last = active[0], active[-1]
    a, b = edges[first], edges[last]
    if last == first + 1 and min(len(a), len(b)) < 3:
        return None
    pitch = (np.median(b) - np.median(a)) / (last - first)
    for choice, expected in enumerate((50.4, 54.4)):
        if abs(pitch - expected) < 1.25:
            return choice
    return None


def exposed_pitch(raw, xy, state):
    if raw.shape != (1, 3, 256, 256) or state["source_geometry_known"][0, 0] > 0.5:
        return None
    h = (
        state["calibration_front_h"].detach().cpu().numpy()
        if state["calibration_active"][0, 0] > 0.5
        else None
    )
    profile = sample(raw, xy, h)
    # The small central strip always lies inside a present cookie for both pitches.
    _, stable, _ = estimate_source(raw, xy, True, h)
    seen = stable.detach().cpu().numpy() > 0.5
    return measured_pitch(exposed_edges(profile, seen))


def outside_wide(raw, xy, state):
    """Verify an exposed left edge when the wrist sees an irregular pile.

    The two permitted pitches put the left edge at -100.6 or -106.6 mm.
    The front camera is on the right. A flat face below the top plane
    projects to the right, so the left-most clean rows are informative.
    """
    if raw is None or raw.shape != (1, 3, 256, 256):
        return False
    h = (state["calibration_front_h"].detach().cpu().numpy()
         if state["calibration_active"][0, 0] > .5 else None)
    profile = sample(raw, xy, h)
    hi = profile.max(0)
    chroma = (hi - profile.min(0)) / (hi + 18.)
    strip = chroma[:, :24]
    floor = strip[:, 2:4].mean(1)
    face = strip[:, 18:].mean(1)
    valid = (face > .24) & (face - floor > .17)
    if not valid.any():
        return False
    level = (strip[valid] - floor[valid, None]) / (face - floor)[valid, None]
    edge = -88.5 - np.clip(level, 0., 1.).sum(1)
    return bool(np.count_nonzero(edge < -102.75) >= 2 or np.min(edge) < -103.68)
