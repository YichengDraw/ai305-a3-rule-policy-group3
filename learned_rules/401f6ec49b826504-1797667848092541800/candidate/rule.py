"""Editable robot policy plugin. Full Python, with numpy and OpenCV available.

adapt is called on public RGB observations before the existing vision pipeline.
Return a dict containing the original sensor fields, with any RGB edits.
For motion incidents add control(action, obs, context), returning 14 Cartesian
commands. This file is loaded as candidate.rule, so relative imports work.
"""
from __future__ import annotations
import cv2
import numpy as np


def _canonical(rgb):
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    out = rgb.copy()
    # Cyan tray faces and violet stock share a blue maximum. Require
    # connected saturated support before accepting mixed edge samples.
    for low, mid, ratio, base, target in (
        (r, g, .82, 230., [185, 193, 202]),
        (g, r, .57, 183., [226, 155, 30]),
    ):
        span = b - low
        hue = (mid - low) / np.maximum(span, 1)
        core = (b >= 12) & (span > .58*b) & (abs(hue-ratio) < .19)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype('B'))
        valid = (stats[:, cv2.CC_STAT_AREA] >= 6)
        valid[0] = False
        solid = valid[labels]
        near = cv2.dilate(solid.astype('B'), np.ones((3, 3), 'B')).astype(bool)
        edge = near & (span >= 6) & (abs(hue-ratio) < .31) & (mid <= b)
        mask = solid | edge
        # Retain the neutral contribution of antialiased rim pixels.
        floor = np.maximum(0, low[mask] - .08*b[mask])
        shade = (b[mask] - floor) / base
        color = floor[:, None] + shade[:, None] * np.array(target)
        out[mask] = np.clip(np.rint(color), 0, 255).astype('B')
    return out


def adapt(obs, context):
    result = dict(obs)
    for key in ('observation.images.front', 'observation.images.left_wrist'):
        if key in obs:
            result[key] = _canonical(obs[key])
    return result
