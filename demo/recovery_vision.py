"""Induce per-scene RGB rules from tabletop geometry, without modifying camera buffers."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import torch

from native_nn.vision import project_np, SOURCE_RIM_Z
from native_nn.v27_fast_actor import _PALETTE_P, fast_color_features_u8

FRONT = "observation.images.front"
WRIST = "observation.images.left_wrist"


@lru_cache(maxsize=1)
def _table_map():
    # Rectify onto the published rim plane, two millimetres per pixel.
    x, y = np.meshgrid(np.arange(-.16, .40, .002), np.arange(-.11, .53, .002))
    return project_np(np.stack((x, y, np.full_like(x, SOURCE_RIM_Z)), -1)).astype("f")


def _chroma(rgb):
    f = rgb.astype(np.float32)
    return f / np.maximum(f.sum(-1, keepdims=True), 1)


def _near(chroma, color, tolerance):
    delta = chroma - np.asarray(color, np.float32)
    return np.einsum("...i,...i->...", delta, delta) < tolerance ** 2


@dataclass(frozen=True)
class VisionRule:
    # Normalized RGB prototypes, invariant to changes in illumination.
    trays: tuple[tuple[float, ...], ...] = ()
    material: tuple[float, ...] = ()
    tolerance: float = .075
    seal: int = 0

    def apply(self, rgb):
        out = rgb.copy()
        chroma = _chroma(rgb)
        value = rgb.max(-1)
        if self.trays or self.seal:
            mask = np.zeros(value.shape, bool)
            for color in self.trays:
                core = _near(chroma, color, self.tolerance) & (value > 30)
                # Wrist calibration samples the anti-aliased rim/wood transition.
                # Include mixed edge pixels only next to a confident match.
                border = cv2.dilate(core.astype("B"), np.ones((3, 3), "B"))
                mask |= border.astype(bool) & _near(chroma, color, .22) & (value > 30)
            if self.seal:
                # Bridge small gaps in the rim only. Do not paint across contents.
                r, _, b = rgb.astype(np.int16).transpose(2, 0, 1)
                rim = mask | ((value - rgb.min(-1) < 38) & (b + 11 > r) & (value > 65))
                kernel = np.ones((self.seal, self.seal), np.uint8)
                closed = cv2.morphologyEx(rim.astype("B"), cv2.MORPH_CLOSE, kernel)
                mask |= closed.astype(bool) & ~rim
            level = np.clip(value[mask].astype("f") * .84, 75, 240)
            out[mask] = level[:, None] * [.91, .95, 1.]
        if self.material:
            mask = _near(chroma, self.material, self.tolerance) & (value > 30)
            out[mask] = np.maximum(value[mask], 45)[:, None] * [1., .69, .133]
        return out

    def transform(self, obs):
        adapted = obs.copy()
        for key in (FRONT, WRIST):
            if key in obs:
                adapted[key] = self.apply(obs[key])
        return adapted


def _components(mask):
    binary = cv2.morphologyEx(mask.astype("B"), cv2.MORPH_CLOSE, np.ones((5, 5), "B"))
    for contour in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        (x, y), sides, _ = cv2.minAreaRect(contour)
        short, long = sorted(2 * s for s in sides)
        if short < 40 or cv2.contourArea(contour) * 4 < .52 * short * long:
            continue
        yield 2 * x - 160, 2 * y - 110, short, long


def _colors(table, region):
    # Learn actual modes, not a predetermined list of acceptable new hues.
    h, s, v = cv2.split(cv2.cvtColor(table, cv2.COLOR_RGB2HSV))
    valid = region & (s > 55) & (v > 38)
    bins = np.bincount(h[valid], minlength=180)
    chroma = _chroma(table)
    for _ in range(6):
        peak = int(bins.argmax())
        if bins[peak] < 55:
            break
        group = (np.arange(peak - 2, peak + 3) % 180)
        bins[group] = 0
        pixels = chroma[valid & np.isin(h, group)]
        yield tuple(float(c) for c in np.median(pixels, axis=0))


def hypotheses(front, reasons):
    """Find tray-like outlines, then look *inside* the source for novel material."""
    table = cv2.remap(front, _table_map(), None, cv2.INTER_NEAREST)
    chroma = _chroma(table)
    value = table.max(-1)
    r, _, b = table.astype(np.int16).transpose(2, 0, 1)
    neutral = (value - table.min(-1) < 38) & (b + 11 > r) & (value > 65) & (value < 250)
    source = None
    trays = []
    for color in [(), *_colors(table, value > 0)]:
        mask = neutral if not color else _near(chroma, color, .06) & (value > 30)
        for x, y, short, long in _components(mask):
            if 75 < x < 265 and 215 < y < 420 and 195 < short < 290 and 237 < long < 315:
                if source is None:
                    source = (x, y)
                    if color:
                        trays.append(color)
            elif (-100 < x < 210 and -40 < y < 220 and 55 < short < 218
                  and 108 < long < 258 and color and ("target" in reasons or "calibration" in reasons)):
                trays.append(color)
    trays = tuple(dict.fromkeys(trays))[:3]
    material = ()
    if source is not None and ("material" in reasons or "calibration" in reasons):
        x, y = source
        iy, ix = np.indices(value.shape)
        inside = (abs(ix * 2 - 160 - x) < 94) & (abs(iy * 2 - 110 - y) < 73)
        for color in _colors(table, inside):
            if any(np.linalg.norm(np.subtract(color, t)) < .15 for t in trays):
                continue
            # Reject a tabletop color visible through gaps or behind a missing tray.
            if np.mean(_near(chroma, color, .035)) > .25:
                continue
            if np.min(np.linalg.norm(_PALETTE_P - color, axis=1)) < .065:
                break
            material = color
            break
    if trays or material:
        yield VisionRule(trays, material)
        yield VisionRule(trays, material, .105, 3)
    elif "target" in reasons or "calibration" in reasons:
        yield VisionRule(seal=3)


def support(front, source, boxes):
    """Measure mask coverage on a locked source interior and each target rim."""
    neutral, material = fast_color_features_u8(front, "cpu", torch.float32)
    x, y = np.meshgrid(np.linspace(-.098, .098, 24), np.linspace(-.075, .075, 20))

    def fraction(mask, xy):
        points = np.column_stack((xy, np.full(len(xy), SOURCE_RIM_Z)))
        u, v = np.rint(project_np(points)).astype(int).T
        ok = (u >= 0) & (u < front.shape[1]) & (v >= 0) & (v < front.shape[0])
        return float(mask[0, 0].numpy()[v[ok], u[ok]].sum()) / len(points)

    stock = fraction(material, np.column_stack((x.ravel(), y.ravel())) + source)
    rims = []
    a = np.linspace(-.85, .85, 20)
    for cx, cy, yaw, hx, hy, *_ in boxes:
        c, s = np.cos(yaw), np.sin(yaw)
        one = np.ones_like(a)
        edges = np.vstack([np.column_stack((a, one)), np.column_stack((one, a))])
        xy = (np.vstack([edges, -edges]) * [hx, hy]) @ np.array([[c, s], [-s, c]])
        rims.append(fraction(neutral, xy + [cx, cy]))
    return stock, rims
