"""Targeted leaning-interception helpers for overhanging flat stacks and flat-braced leans."""
from __future__ import annotations

import math

import numpy as np


T = 19.0 / 3.0
HALF_H = 12.5
HALF_T = T * 0.5
WALL_HALF_Y = 95.08


def _flat_like(p) -> bool:
    return p[4][4] > 0.62 or abs(p[1]) > 78.0


def _flat_spacing_mm(angle_deg: float) -> float:
    """Equilibrium center-to-center Y spacing (mm) for a cookie leaning at angle_deg on a flat neighbor."""
    a = math.radians(angle_deg)
    return HALF_H - HALF_H * math.sin(a) + HALF_T * math.cos(a) + T * math.tan(a)


def phi_from_flat_spacing(d_mm: float) -> float:
    """Invert rigid-body leaning-on-flat spacing to roll magnitude in [49.5, 71.5] deg."""
    lo, hi = 49.5, 71.5
    if d_mm <= _flat_spacing_mm(lo):
        return lo
    if d_mm >= _flat_spacing_mm(hi):
        return hi
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if _flat_spacing_mm(mid) < d_mm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def refine_leaning_on_flat(values, mid_col: float):
    """Fuse rigid-body spacing statics when a single leaning cookie rests on an adjacent flat cookie."""
    if not values or len(values) < 2:
        return values
    out = list(values)
    for i, p in enumerate(values):
        if p[3] < 0.45 or abs(p[1]) < 20.0 or abs(p[1]) > 77.5:
            continue
        if not (762.0 < p[2] < 767.2) or p[4][4] >= 0.62:
            continue
        sign = 1.0 if p[1] > 0.0 else -1.0
        # Require clearance from the wall on the leaning (-sign) side so wall-leans are untouched.
        if WALL_HALF_Y + sign * (mid_col + p[0]) < 22.0:
            continue
        # Do not alter multi-cookie leaning bundles (companion on +sign side).
        has_bundle_nbr = any(
            q is not p
            and q[3] > 0.38
            and 0.5 < (q[0] - p[0]) * sign < 12.5
            and (q[2] > 763.5 or abs(q[1]) < 65.0)
            for q in values
        )
        if has_bundle_nbr:
            continue
        # Find the immediate neighbor on the -sign (leaning) side.
        back_nbrs = [
            q for q in values
            if q is not p and q[3] > 0.35 and (q[0] - p[0]) * sign < -3.0
        ]
        if not back_nbrs:
            continue
        p_flat = min(back_nbrs, key=lambda q: abs(q[0] - p[0]))
        if p_flat[3] <= 0.45 or p_flat[2] >= 763.2:
            continue
        if not (_flat_like(p_flat) or p_flat[2] < 762.5):
            continue
        d = abs(p[0] - p_flat[0])
        if not (11.2 <= d <= 20.5):
            continue
        a_g = phi_from_flat_spacing(d)
        rad = math.radians(a_g)
        z_g = 756.0 + HALF_H * math.cos(rad) + HALF_T * math.sin(rad)
        if abs(p[2] - z_g) >= 2.6:
            continue
        raw_abs = abs(p[1])
        if abs(raw_abs - a_g) <= 2.5:
            continue
        new_abs = a_g if abs(raw_abs - a_g) > 6.5 else (0.75 * a_g + 0.25 * raw_abs)
        new_phi = math.copysign(new_abs, p[1])
        cat = p[4]
        if 0.22 < float(cat[4]) < 0.58 and new_abs <= 71.0:
            cat = np.array(cat, dtype=float, copy=True)
            shift = float(cat[4]) - 0.16
            cat[4] -= shift
            cat[3] += shift
        out[i] = (p[0], round(float(new_phi), 3), p[2], p[3], cat, p[5])
    return out
