"""Versioned geometric source-column spacing for the Live Studio editor.

Strictly editor/simulator scene-construction geometry: never imported by policy
modules, never alters physics/scoring/step-limits/official presets, never drops
cookies, and never silently alters requested tilts.

When enabled (via explicit ``source_spacing=True`` or ``A3_SOURCE_SPACING=1``),
eliminates geometric interpenetration within a source column (both at design
time and after mid-episode tilt/stock edits) by minimally projecting non-pinned,
in-source cookies along world Y inside ``env.SOURCE_INNER_HALF_SIZE[1]`` while:
  - Leaving already non-overlapping, in-bounds columns bit-for-bit unchanged.
  - Preserving cookie count, canonical column order, prefilled cookies, and
    any held/pinned cookies (zero displacement on pinned bodies).
  - Computing exact 15-axis 3D OBB SAT separation constraints along Y (handling
    arbitrary 3D tilt, whole-column lean, yaw jitter, and Z height differences
    without false AABB overlaps on parallel leaning stacks).
  - Returning an exact closest feasible tilt-angle suggestion when a column
    physically cannot fit inside the source bin without overlap.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Sequence

import numpy as np

SOURCE_SPACING_VERSION = "v1"
SOURCE_SPACING_LEGACY = "legacy"
ENV_SOURCE_SPACING = "A3_SOURCE_SPACING"

DEFAULT_COOKIE_HALF_SIZE = np.array([0.022, 0.019 / 6.0, 0.0125], dtype=np.float64)
DEFAULT_SOURCE_INNER_HALF_X = 0.1126
DEFAULT_SOURCE_INNER_HALF_Y = 0.09508333333333334
DEFAULT_SOURCE_PITCH_M = 0.008833333333333333
DEFAULT_PAIR_CLEARANCE_M = 0.0002
DEFAULT_WALL_CLEARANCE_M = 0.0002
OVERLAP_TOL_M = 1e-7
JITTER_YAW_ATTEN_LIMIT_RAD = 0.035

_ENABLED_TOKENS = frozenset({"1", "true", "yes", "on", "v1"})
_WORLD_Y = np.array([0.0, 1.0, 0.0], dtype=np.float64)


def env_inner_half_y(env: Any) -> float:
    """Return authoritative source bin inner half-Y (m) from env, or exact nominal 95.083 mm."""
    inner_half = getattr(env, "SOURCE_INNER_HALF_SIZE", None) if env is not None else None
    if inner_half is not None and len(inner_half) >= 2:
        val = float(inner_half[1])
        if math.isfinite(val) and val > 0.0:
            return val
    return DEFAULT_SOURCE_INNER_HALF_Y


def source_spacing_enabled(explicit: bool | None = None) -> bool:
    """Return whether versioned source-column spacing is enabled."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(ENV_SOURCE_SPACING, "").strip().lower()
    return raw in _ENABLED_TOKENS


def source_spacing_version(enabled: bool) -> str:
    """Return version string ('v1' when enabled, 'legacy' when disabled)."""
    return SOURCE_SPACING_VERSION if enabled else SOURCE_SPACING_LEGACY


# ---------------------------------------------------------------------------
# Exact 3D Orientation & OBB SAT Geometry
# ---------------------------------------------------------------------------
def quat_to_rotmat(quat: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert scalar-first MuJoCo quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = float(q[0] / n), float(q[1] / n), float(q[2] / n), float(q[3] / n)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def tilt_yaw_quat(tilt_deg: float, yaw_rad: float = 0.0) -> np.ndarray:
    """Compose R_x(tilt_deg) @ R_z(yaw_rad) as a unit MuJoCo quaternion (w, x, y, z)."""
    ht = 0.5 * math.radians(float(tilt_deg))
    hy = 0.5 * float(yaw_rad)
    ct, st = math.cos(ht), math.sin(ht)
    cy, sy = math.cos(hy), math.sin(hy)
    return np.array([ct * cy, st * cy, -st * sy, ct * sy], dtype=np.float64)


def _fold_half_turn_deg(deg: float) -> float:
    """Fold an X-tilt angle into [-90, +90] degrees (rectangular cookie 180-deg symmetry)."""
    val = ((float(deg) + 90.0) % 180.0) - 90.0
    if val == -90.0 and deg > 0.0:
        return 90.0
    return val


def extract_tilt_yaw_deg(quat: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Extract (tilt_deg in [-90, 90], yaw_rad) from R = R_x(tilt) @ R_z(yaw)."""
    rot = quat_to_rotmat(quat)
    raw_tilt_deg = math.degrees(math.atan2(-float(rot[1, 2]), float(rot[2, 2])))
    yaw_rad = math.atan2(-float(rot[0, 1]), float(rot[0, 0]))
    return _fold_half_turn_deg(raw_tilt_deg), yaw_rad


def obb_y_half_extent(rot: np.ndarray, half_size: np.ndarray) -> float:
    """Exact half-extent of an oriented box along world Y."""
    return (
        abs(float(rot[1, 0])) * float(half_size[0])
        + abs(float(rot[1, 1])) * float(half_size[1])
        + abs(float(rot[1, 2])) * float(half_size[2])
    )


def obb_z_half_extent(rot: np.ndarray, half_size: np.ndarray) -> float:
    """Exact half-extent of an oriented box along world Z."""
    return (
        abs(float(rot[2, 0])) * float(half_size[0])
        + abs(float(rot[2, 1])) * float(half_size[1])
        + abs(float(rot[2, 2])) * float(half_size[2])
    )


def _sat_axes(rot_a: np.ndarray, rot_b: np.ndarray, *, include_world_y: bool = False) -> list[np.ndarray]:
    """Return the 15 unit SAT candidate axes for two 3D OBBs (plus optional world Y)."""
    axes: list[np.ndarray] = [
        rot_a[:, 0],
        rot_a[:, 1],
        rot_a[:, 2],
        rot_b[:, 0],
        rot_b[:, 1],
        rot_b[:, 2],
    ]
    if include_world_y:
        axes.append(_WORLD_Y)
    for a in range(3):
        ua = rot_a[:, a]
        ux, uy, uz = float(ua[0]), float(ua[1]), float(ua[2])
        for b in range(3):
            vb = rot_b[:, b]
            vx, vy, vz = float(vb[0]), float(vb[1]), float(vb[2])
            cx = uy * vz - uz * vy
            cy = uz * vx - ux * vz
            cz = ux * vy - uy * vx
            norm = math.sqrt(cx * cx + cy * cy + cz * cz)
            if norm > 1e-9:
                inv = 1.0 / norm
                axes.append(np.array([cx * inv, cy * inv, cz * inv], dtype=np.float64))
    return axes


def _support_radius(nx: float, ny: float, nz: float, rot: np.ndarray, half_size: np.ndarray) -> float:
    return (
        float(half_size[0]) * abs(nx * float(rot[0, 0]) + ny * float(rot[1, 0]) + nz * float(rot[2, 0]))
        + float(half_size[1]) * abs(nx * float(rot[0, 1]) + ny * float(rot[1, 1]) + nz * float(rot[2, 1]))
        + float(half_size[2]) * abs(nx * float(rot[0, 2]) + ny * float(rot[1, 2]) + nz * float(rot[2, 2]))
    )


def obb_3d_separation(
    pos_a: Sequence[float] | np.ndarray,
    rot_a: np.ndarray,
    half_a: Sequence[float] | np.ndarray,
    pos_b: Sequence[float] | np.ndarray,
    rot_b: np.ndarray,
    half_b: Sequence[float] | np.ndarray,
) -> float:
    """Exact signed SAT separation (m) between two 3D OBBs (< 0 means penetration)."""
    pa = np.asarray(pos_a, dtype=np.float64)
    pb = np.asarray(pos_b, dtype=np.float64)
    ha = np.asarray(half_a, dtype=np.float64)
    hb = np.asarray(half_b, dtype=np.float64)
    dx = float(pb[0] - pa[0])
    dy = float(pb[1] - pa[1])
    dz = float(pb[2] - pa[2])
    best = -math.inf
    for axis in _sat_axes(rot_a, rot_b, include_world_y=True):
        nx, ny, nz = float(axis[0]), float(axis[1]), float(axis[2])
        rad = _support_radius(nx, ny, nz, rot_a, ha) + _support_radius(nx, ny, nz, rot_b, hb)
        sep = abs(nx * dx + ny * dy + nz * dz) - rad
        if sep > best:
            best = sep
    return best


def obbs_overlap(
    pos_a: Sequence[float] | np.ndarray,
    rot_a: np.ndarray,
    half_a: Sequence[float] | np.ndarray,
    pos_b: Sequence[float] | np.ndarray,
    rot_b: np.ndarray,
    half_b: Sequence[float] | np.ndarray,
    *,
    tol: float = OVERLAP_TOL_M,
) -> bool:
    """Return True iff two 3D OBBs interpenetrate deeper than ``tol`` (m)."""
    return obb_3d_separation(pos_a, rot_a, half_a, pos_b, rot_b, half_b) < -float(tol)


def pair_y_collision_interval(
    pos_a: Sequence[float] | np.ndarray,
    rot_a: np.ndarray,
    half_a: Sequence[float] | np.ndarray,
    pos_b: Sequence[float] | np.ndarray,
    rot_b: np.ndarray,
    half_b: Sequence[float] | np.ndarray,
    *,
    margin: float = 0.0,
) -> tuple[float, float] | None:
    """Exact Y-offset interval (dy_lo, dy_hi) where B comes closer than ``margin`` to A.

    Here ``dy = y_b - y_a`` while (x_a, z_a, rot_a) and (x_b, z_b, rot_b) stay fixed.
    Returns ``None`` if A and B stay separated by >= ``margin`` for all dy.
    Otherwise A and B violate ``margin`` iff ``dy_lo < dy < dy_hi``.
    """
    pa = np.asarray(pos_a, dtype=np.float64)
    pb = np.asarray(pos_b, dtype=np.float64)
    ha = np.asarray(half_a, dtype=np.float64)
    hb = np.asarray(half_b, dtype=np.float64)
    dx = float(pb[0] - pa[0])
    dz = float(pb[2] - pa[2])
    m = max(0.0, float(margin))
    dy_lo = -math.inf
    dy_hi = math.inf

    for axis in _sat_axes(rot_a, rot_b, include_world_y=True):
        nx, ny, nz = float(axis[0]), float(axis[1]), float(axis[2])
        if ny < 0.0:
            nx, ny, nz = -nx, -ny, -nz
        rad = _support_radius(nx, ny, nz, rot_a, ha) + _support_radius(nx, ny, nz, rot_b, hb) + m
        cn = nx * dx + nz * dz
        if ny <= 1e-12:
            if abs(cn) >= rad - 1e-12:
                return None
            continue
        lo_n = (-rad - cn) / ny
        hi_n = (rad - cn) / ny
        if lo_n > dy_lo:
            dy_lo = lo_n
        if hi_n < dy_hi:
            dy_hi = hi_n
        if dy_lo >= dy_hi - 1e-12:
            return None
    if not (math.isfinite(dy_lo) and math.isfinite(dy_hi)):
        return None
    return dy_lo, dy_hi


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ColumnCookie:
    """One active in-source cookie participating in column spacing."""

    cookie_id: int
    slot_row: int
    pos: np.ndarray
    quat: np.ndarray
    half_size: np.ndarray
    pinned: bool = False
    weight: float = 1.0
    tilt_deg: float | None = None


@dataclass(frozen=True)
class AngleSuggestion:
    """Closest feasible tilt-angle suggestion when a column cannot fit."""

    column: int
    overflow_mm: float
    requested_angle_deg: float | None
    suggested_angle_deg: float | None
    suggested_level: str | None
    scope: str
    affected_rows: tuple[int, ...]
    affected_slots: tuple[str, ...]
    per_slot_angles_deg: dict[str, float]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": int(self.column),
            "overflow_mm": round(float(self.overflow_mm), 3),
            "requested_angle_deg": (
                round(float(self.requested_angle_deg), 1)
                if self.requested_angle_deg is not None
                else None
            ),
            "suggested_angle_deg": (
                round(float(self.suggested_angle_deg), 1)
                if self.suggested_angle_deg is not None
                else None
            ),
            "suggested_level": self.suggested_level,
            "scope": self.scope,
            "affected_rows": list(self.affected_rows),
            "affected_slots": list(self.affected_slots),
            "per_slot_angles_deg": {k: round(float(v), 1) for k, v in self.per_slot_angles_deg.items()},
            "message": self.message,
        }


@dataclass(frozen=True)
class ColumnSpacingResult:
    """Result of minimum-displacement 1D Y-spacing for one source column."""

    column: int
    feasible: bool
    had_overlap: bool
    changed: bool
    cookie_ids: tuple[int, ...]
    slot_rows: tuple[int, ...]
    original_y: np.ndarray
    resolved_y: np.ndarray
    displacements: np.ndarray
    moved_count: int
    max_displacement_m: float
    applied_clearance_m: float
    overflow_m: float
    suggestion: AngleSuggestion | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": int(self.column),
            "feasible": bool(self.feasible),
            "had_overlap": bool(self.had_overlap),
            "changed": bool(self.changed),
            "cookie_count": len(self.cookie_ids),
            "moved_count": int(self.moved_count),
            "max_displacement_mm": round(float(self.max_displacement_m) * 1000.0, 3),
            "applied_clearance_mm": round(float(self.applied_clearance_m) * 1000.0, 3),
            "overflow_mm": round(float(self.overflow_m) * 1000.0, 3),
            "suggestion": self.suggestion.to_dict() if self.suggestion is not None else None,
        }


# ---------------------------------------------------------------------------
# Constraint Construction, Exact Feasibility, & Minimum-L2 Projection
# ---------------------------------------------------------------------------
def _build_constraints_and_bounds(
    cookies: Sequence[ColumnCookie],
    positions: Sequence[np.ndarray],
    rots: Sequence[np.ndarray],
    ext_y: Sequence[float],
    y_min: float,
    y_max: float,
    *,
    pair_clearance: float,
    wall_clearance: float,
    cap_existing_gaps: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, float]], float]:
    """Build exact box bounds, adjacent gaps, non-adjacent constraints, and DAG slack."""
    m = len(cookies)
    y0 = np.array([float(p[1]) for p in positions], dtype=np.float64)
    lo = np.empty(m, dtype=np.float64)
    hi = np.empty(m, dtype=np.float64)

    for i, c in enumerate(cookies):
        if c.pinned:
            lo[i] = y0[i]
            hi[i] = y0[i]
        else:
            wc_lo = wall_clearance
            wc_hi = wall_clearance
            if cap_existing_gaps and wall_clearance > 0.0:
                gap_lo = (y0[i] - ext_y[i]) - y_min
                gap_hi = y_max - (y0[i] + ext_y[i])
                if gap_lo >= -OVERLAP_TOL_M:
                    wc_lo = min(wc_lo, max(0.0, gap_lo))
                if gap_hi >= -OVERLAP_TOL_M:
                    wc_hi = min(wc_hi, max(0.0, gap_hi))
            lo[i] = y_min + ext_y[i] + wc_lo
            hi[i] = y_max - ext_y[i] - wc_hi

    adj_gaps = np.zeros(max(0, m - 1), dtype=np.float64)
    extra_constraints: list[tuple[int, int, float]] = []

    # 1. Exact adjacent pair constraints (i, i + 1)
    for i in range(m - 1):
        j = i + 1
        eff_margin = pair_clearance
        if cap_existing_gaps and pair_clearance > 0.0:
            sep0 = obb_3d_separation(
                positions[i], rots[i], cookies[i].half_size,
                positions[j], rots[j], cookies[j].half_size,
            )
            if sep0 >= -OVERLAP_TOL_M:
                eff_margin = min(eff_margin, max(0.0, sep0))
        iv = pair_y_collision_interval(
            positions[i], rots[i], cookies[i].half_size,
            positions[j], rots[j], cookies[j].half_size,
            margin=eff_margin,
        )
        if iv is not None:
            dy_lo, dy_hi = iv
            dy_curr = y0[j] - y0[i]
            if dy_lo < 0.0 or dy_curr > dy_lo:
                adj_gaps[i] = max(0.0, dy_hi)

    # 2. Exact non-adjacent pair constraints (i, j) with j > i + 1, pruned via exact Y-AABB upper bound
    prefix = np.zeros(m, dtype=np.float64)
    if m > 1:
        prefix[1:] = np.cumsum(adj_gaps)
    for i in range(m - 2):
        for j in range(i + 2, m):
            chain_min = float(prefix[j] - prefix[i])
            if ext_y[i] + ext_y[j] + pair_clearance <= chain_min + 1e-12:
                continue
            eff_margin = pair_clearance
            if cap_existing_gaps and pair_clearance > 0.0:
                sep0 = obb_3d_separation(
                    positions[i], rots[i], cookies[i].half_size,
                    positions[j], rots[j], cookies[j].half_size,
                )
                if sep0 >= -OVERLAP_TOL_M:
                    eff_margin = min(eff_margin, max(0.0, sep0))
            iv = pair_y_collision_interval(
                positions[i], rots[i], cookies[i].half_size,
                positions[j], rots[j], cookies[j].half_size,
                margin=eff_margin,
            )
            if iv is not None:
                dy_lo, dy_hi = iv
                dy_curr = y0[j] - y0[i]
                if (dy_lo < 0.0 or dy_curr > dy_lo) and dy_hi > chain_min + 1e-12:
                    extra_constraints.append((i, j, dy_hi))

    # 3. Exact DAG forward/backward bound propagation -> necessary & sufficient feasibility
    L = lo.copy()
    for j in range(1, m):
        val = L[j - 1] + adj_gaps[j - 1]
        if val > L[j]:
            L[j] = val
    if extra_constraints:
        # Sort by target index j so forward pass propagates exact longest paths in one sweep
        by_j: dict[int, list[tuple[int, float]]] = {}
        for i, j, d_ij in extra_constraints:
            by_j.setdefault(j, []).append((i, d_ij))
        for j in range(1, m):
            val = L[j - 1] + adj_gaps[j - 1]
            if val > L[j]:
                L[j] = val
            for i, d_ij in by_j.get(j, ()):
                cand = L[i] + d_ij
                if cand > L[j]:
                    L[j] = cand

    U = hi.copy()
    for i in range(m - 2, -1, -1):
        val = U[i + 1] - adj_gaps[i]
        if val < U[i]:
            U[i] = val
    if extra_constraints:
        by_i: dict[int, list[tuple[int, float]]] = {}
        for i, j, d_ij in extra_constraints:
            by_i.setdefault(i, []).append((j, d_ij))
        for i in range(m - 2, -1, -1):
            val = U[i + 1] - adj_gaps[i]
            if val < U[i]:
                U[i] = val
            for j, d_ij in by_i.get(i, ()):
                cand = U[j] - d_ij
                if cand < U[i]:
                    U[i] = cand

    min_slack = float(np.min(U - L)) if m > 0 else 0.0
    return L, U, adj_gaps, extra_constraints, min_slack


def _bounded_pava(
    y0: np.ndarray,
    weights: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    adj_gaps: np.ndarray,
) -> np.ndarray:
    """Exact weighted-L2 projection onto {y : lo <= y <= hi, y[i+1] - y[i] >= adj_gaps[i]}."""
    m = len(y0)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    G = np.zeros(m, dtype=np.float64)
    if m > 1:
        G[1:] = np.cumsum(adj_gaps)
    z0 = y0 - G
    a = (lo - G).copy()
    b = (hi - G).copy()
    for i in range(1, m):
        if a[i - 1] > a[i]:
            a[i] = a[i - 1]
    for i in range(m - 2, -1, -1):
        if b[i + 1] < b[i]:
            b[i] = b[i + 1]
    for i in range(m):
        if a[i] > b[i]:
            mid = 0.5 * (a[i] + b[i])
            a[i] = mid
            b[i] = mid

    # Stack entries: [start_idx, end_idx, sum_w, sum_wz, val]
    blocks: list[list[float | int]] = []
    for i in range(m):
        wi = float(weights[i])
        sw = wi
        swz = wi * float(z0[i])
        val = min(float(b[i]), max(float(a[i]), swz / sw))
        blocks.append([i, i, sw, swz, val])
        while len(blocks) >= 2 and float(blocks[-2][4]) > float(blocks[-1][4]):
            right = blocks.pop()
            left = blocks[-1]
            left[1] = right[1]
            left[2] = float(left[2]) + float(right[2])
            left[3] = float(left[3]) + float(right[3])
            l_idx = int(left[0])
            r_idx = int(left[1])
            raw = float(left[3]) / float(left[2])
            lo_blk = float(a[r_idx])
            hi_blk = float(b[l_idx])
            if lo_blk > hi_blk:
                lo_blk = hi_blk = 0.5 * (lo_blk + hi_blk)
            left[4] = min(hi_blk, max(lo_blk, raw))

    z = np.empty(m, dtype=np.float64)
    for blk in blocks:
        l_idx, r_idx, val = int(blk[0]), int(blk[1]), float(blk[4])
        z[l_idx : r_idx + 1] = val
    return z + G


def _dykstra_project(
    y0: np.ndarray,
    weights: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    pinned: Sequence[bool],
    constraints: Sequence[tuple[int, int, float]],
    *,
    max_iters: int = 800,
    tol: float = 1e-11,
) -> np.ndarray:
    """Exact weighted-L2 projection via Dykstra's cyclic projection for general DAG constraints."""
    m = len(y0)
    y = y0.astype(np.float64, copy=True)
    inc_box = np.zeros(m, dtype=np.float64)
    n_con = len(constraints)
    inc_i = np.zeros(n_con, dtype=np.float64)
    inc_j = np.zeros(n_con, dtype=np.float64)
    inv_w = np.array(
        [0.0 if pinned[k] else (1.0 / max(1e-12, float(weights[k]))) for k in range(m)],
        dtype=np.float64,
    )

    for _ in range(max_iters):
        max_step = 0.0
        t_box = y + inc_box
        y_new = np.clip(t_box, lo, hi)
        inc_box = t_box - y_new
        if m > 0:
            step_box = float(np.max(np.abs(y_new - y)))
            if step_box > max_step:
                max_step = step_box
        y = y_new

        for c_idx, (i, j, d_ij) in enumerate(constraints):
            ti = float(y[i]) + float(inc_i[c_idx])
            tj = float(y[j]) + float(inc_j[c_idx])
            gap = tj - ti
            if gap < d_ij:
                wi_inv = float(inv_w[i])
                wj_inv = float(inv_w[j])
                denom = wi_inv + wj_inv
                if denom > 0.0:
                    need = d_ij - gap
                    yi_new = ti - need * (wi_inv / denom)
                    yj_new = tj + need * (wj_inv / denom)
                else:
                    yi_new, yj_new = ti, tj
            else:
                yi_new, yj_new = ti, tj
            inc_i[c_idx] = ti - yi_new
            inc_j[c_idx] = tj - yj_new
            di = abs(yi_new - float(y[i]))
            dj = abs(yj_new - float(y[j]))
            if di > max_step:
                max_step = di
            if dj > max_step:
                max_step = dj
            y[i] = yi_new
            y[j] = yj_new

        if max_step <= tol:
            max_viol = 0.0
            for k in range(m):
                yk = float(y[k])
                if yk < float(lo[k]):
                    max_viol = max(max_viol, float(lo[k]) - yk)
                if yk > float(hi[k]):
                    max_viol = max(max_viol, yk - float(hi[k]))
            for i, j, d_ij in constraints:
                viol = d_ij - (float(y[j]) - float(y[i]))
                if viol > max_viol:
                    max_viol = viol
            if max_viol <= tol * 10.0:
                break

    return np.clip(y, lo, hi)


def _project_column_y(
    y0: np.ndarray,
    weights: np.ndarray,
    pinned: Sequence[bool],
    L: np.ndarray,
    U: np.ndarray,
    adj_gaps: np.ndarray,
    extra_constraints: Sequence[tuple[int, int, float]],
) -> np.ndarray:
    """Compute exact minimum-weighted-L2 feasible Y coordinates."""
    y = _bounded_pava(y0, weights, L, U, adj_gaps)
    if extra_constraints:
        violated = any(
            (float(y[j]) - float(y[i])) < d_ij - 1e-10
            for i, j, d_ij in extra_constraints
        )
        if violated:
            all_con = [(i, i + 1, float(adj_gaps[i])) for i in range(len(adj_gaps))]
            all_con.extend(extra_constraints)
            y = _dykstra_project(y0, weights, L, U, pinned, all_con)
    return y


# ---------------------------------------------------------------------------
# Closest Feasible Angle Recommendation (for Infeasible Columns)
# ---------------------------------------------------------------------------
def _infer_floor_z(
    cookies: Sequence[ColumnCookie],
    rots: Sequence[np.ndarray],
    floor_z: float | None,
) -> float:
    if floor_z is not None and math.isfinite(float(floor_z)):
        return float(floor_z)
    if not cookies:
        return 0.756
    return min(float(c.pos[2]) - obb_z_half_extent(rots[k], c.half_size) for k, c in enumerate(cookies))


def _check_override_feasible(
    cookies: Sequence[ColumnCookie],
    base_rots: Sequence[np.ndarray],
    base_ext_y: Sequence[float],
    yaws: Sequence[float],
    override_angles: dict[int, float],
    floor_z: float,
    y_min: float,
    y_max: float,
) -> bool:
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    ext_y_list: list[float] = []
    for k, c in enumerate(cookies):
        if k in override_angles:
            q = tilt_yaw_quat(override_angles[k], yaws[k])
            rot = quat_to_rotmat(q)
            hz_ext = obb_z_half_extent(rot, c.half_size)
            pos = np.array([float(c.pos[0]), float(c.pos[1]), floor_z + hz_ext + 0.0001], dtype=np.float64)
            pos_list.append(pos)
            rot_list.append(rot)
            ext_y_list.append(obb_y_half_extent(rot, c.half_size))
        else:
            pos_list.append(c.pos)
            rot_list.append(base_rots[k])
            ext_y_list.append(base_ext_y[k])
    _, _, _, _, min_slack = _build_constraints_and_bounds(
        cookies,
        pos_list,
        rot_list,
        ext_y_list,
        y_min,
        y_max,
        pair_clearance=0.0,
        wall_clearance=0.0,
        cap_existing_gaps=False,
    )
    return min_slack >= -1e-9


def _closest_common_angle(
    cand_indices: Sequence[int],
    target_deg: float,
    cookies: Sequence[ColumnCookie],
    base_rots: Sequence[np.ndarray],
    base_ext_y: Sequence[float],
    yaws: Sequence[float],
    floor_z: float,
    y_min: float,
    y_max: float,
) -> float | None:
    """Find the globally closest feasible angle in [-90, 90] deg (0.1 deg precision)."""
    target = _fold_half_turn_deg(target_deg)
    cache: dict[float, bool] = {}

    def is_ok(deg: float) -> bool:
        key = round(float(deg), 4)
        if key not in cache:
            ov = {idx: float(deg) for idx in cand_indices}
            cache[key] = _check_override_feasible(
                cookies, base_rots, base_ext_y, yaws, ov, floor_z, y_min, y_max
            )
        return cache[key]

    # Scan integer degrees ordered outward from target_deg to handle the ~75.8 deg diagonal peak.
    ordered_grid = sorted(range(-90, 91), key=lambda d: (abs(float(d) - target), abs(d)))
    feasible_int: list[int] = []
    min_dist: float | None = None
    for d in ordered_grid:
        dist = abs(float(d) - target)
        if min_dist is not None and dist > min_dist + 1.0 + 1e-9:
            break
        if is_ok(float(d)):
            feasible_int.append(d)
            if min_dist is None:
                min_dist = dist

    if not feasible_int:
        return None

    best_deg: float | None = None
    best_dist = math.inf
    for d_feas in feasible_int:
        lo = float(d_feas)
        if abs(target - lo) <= 1.0:
            hi = target
        else:
            hi = lo + (1.0 if target > lo else -1.0)
        # Invariant: lo is feasible; if hi is also feasible, snap directly to hi.
        if is_ok(hi):
            refined = round(hi, 1)
            if not is_ok(refined):
                refined = lo
        else:
            f_lo, f_hi = lo, hi
            for _ in range(7):
                mid = 0.5 * (f_lo + f_hi)
                if is_ok(mid):
                    f_lo = mid
                else:
                    f_hi = mid
            # Quantize to 0.1 deg strictly on the feasible side of the boundary.
            if f_hi > f_lo:
                refined = math.floor(f_lo * 10.0 + 1e-9) / 10.0
            else:
                refined = math.ceil(f_lo * 10.0 - 1e-9) / 10.0
            refined = max(-90.0, min(90.0, round(refined, 1)))
            if not is_ok(refined):
                step_back = -0.1 if f_hi > f_lo else 0.1
                alt = round(refined + step_back, 1)
                refined = alt if (-90.0 <= alt <= 90.0 and is_ok(alt)) else lo

        cand_dist = abs(refined - target)
        if cand_dist < best_dist - 1e-9 or (
            abs(cand_dist - best_dist) <= 1e-9 and best_deg is not None and abs(refined) < abs(best_deg)
        ):
            best_dist = cand_dist
            best_deg = refined
    return best_deg


def _closest_discrete_level(
    cand_indices: Sequence[int],
    target_deg: float,
    base_tilt_deg: float,
    cookies: Sequence[ColumnCookie],
    base_rots: Sequence[np.ndarray],
    base_ext_y: Sequence[float],
    yaws: Sequence[float],
    floor_z: float,
    y_min: float,
    y_max: float,
) -> str | None:
    presets: list[tuple[str, float]] = [("fallen", 90.0), ("mild", 26.0), ("upright", 0.0)]
    if abs(base_tilt_deg) > 1e-6:
        presets.append(("lean", float(base_tilt_deg)))
    presets.sort(key=lambda item: (abs(item[1] - target_deg), abs(item[1])))
    for name, deg in presets:
        ov = {idx: deg for idx in cand_indices}
        if _check_override_feasible(cookies, base_rots, base_ext_y, yaws, ov, floor_z, y_min, y_max):
            return name
    return None


def _suggest_closest_feasible_angle(
    column: int,
    cookies: Sequence[ColumnCookie],
    base_rots: Sequence[np.ndarray],
    base_ext_y: Sequence[float],
    y_min: float,
    y_max: float,
    overflow_m: float,
    *,
    floor_z: float | None,
    base_tilt_deg: float,
    focus_rows: Sequence[int] | None,
    tilted_rows: Sequence[int] | None,
) -> AngleSuggestion:
    fz = _infer_floor_z(cookies, base_rots, floor_z)
    tilts: list[float] = []
    yaws: list[float] = []
    for c in cookies:
        t_deg, y_rad = extract_tilt_yaw_deg(c.quat)
        tilts.append(_fold_half_turn_deg(c.tilt_deg) if c.tilt_deg is not None else t_deg)
        yaws.append(y_rad)

    overflow_mm = float(overflow_m) * 1000.0

    def _make_common_suggestion(
        cand_indices: Sequence[int],
        scope: str,
        req_deg: float,
        best_deg: float,
    ) -> AngleSuggestion:
        rows = tuple(int(cookies[k].slot_row) for k in cand_indices)
        slots = tuple(f"{column},{r}" for r in rows)
        level = _closest_discrete_level(
            cand_indices, req_deg, base_tilt_deg, cookies, base_rots, base_ext_y, yaws, fz, y_min, y_max
        )
        per_slot = {f"{column},{cookies[k].slot_row}": round(best_deg, 1) for k in cand_indices}
        slot_label = slots[0] if len(slots) == 1 else f"{len(slots)} tilted slots in col {column + 1}"
        lvl_hint = f" (preset: {level})" if level else ""
        msg = (
            f"Column {column + 1} overflows by {overflow_mm:.1f} mm; "
            f"closest feasible angle for {slot_label} is {best_deg:.1f}°{lvl_hint}"
        )
        return AngleSuggestion(
            column=column,
            overflow_mm=overflow_mm,
            requested_angle_deg=req_deg,
            suggested_angle_deg=best_deg,
            suggested_level=level,
            scope=scope,
            affected_rows=rows,
            affected_slots=slots,
            per_slot_angles_deg=per_slot,
            message=msg,
        )

    def _try_group_indices(indices: list[int], scope: str) -> AngleSuggestion | None:
        if not indices:
            return None
        req_angles = [tilts[k] for k in indices]
        # 1. If all angles in the group are identical (or within 1 deg), search a single common angle.
        if max(req_angles) - min(req_angles) <= 1.0:
            req_mean = sum(req_angles) / len(req_angles)
            best = _closest_common_angle(
                indices, req_mean, cookies, base_rots, base_ext_y, yaws, fz, y_min, y_max
            )
            if best is not None:
                return _make_common_suggestion(indices, scope, req_mean, best)
            return None

        # 2. Mixed tilts: try each distinct tilt-angle subgroup and pick the closest feasible shift.
        subgroups: dict[int, list[int]] = {}
        for k in indices:
            subgroups.setdefault(int(round(tilts[k])), []).append(k)
        if len(subgroups) > 1:
            best_sub: tuple[float, AngleSuggestion] | None = None
            for grp in subgroups.values():
                grp_req = sum(tilts[k] for k in grp) / len(grp)
                cand_deg = _closest_common_angle(
                    grp, grp_req, cookies, base_rots, base_ext_y, yaws, fz, y_min, y_max
                )
                if cand_deg is not None:
                    delta = abs(cand_deg - grp_req)
                    if best_sub is None or delta < best_sub[0] - 1e-9:
                        best_sub = (delta, _make_common_suggestion(grp, scope, grp_req, cand_deg))
            if best_sub is not None:
                return best_sub[1]

        # 3. Uniform proportional scaling of all tilts in `indices` toward base_tilt_deg.
        def _scaled_map(scale: float) -> dict[int, float]:
            out: dict[int, float] = {}
            for k in indices:
                raw = base_tilt_deg + scale * (tilts[k] - base_tilt_deg)
                # Quantize conservatively toward base_tilt_deg at 0.1 deg.
                if tilts[k] >= base_tilt_deg:
                    q = math.floor(raw * 10.0 + 1e-9) / 10.0
                else:
                    q = math.ceil(raw * 10.0 - 1e-9) / 10.0
                out[k] = round(max(-90.0, min(90.0, q)), 1)
            return out

        if not _check_override_feasible(
            cookies, base_rots, base_ext_y, yaws, _scaled_map(0.0), fz, y_min, y_max
        ):
            return None
        s_lo, s_hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (s_lo + s_hi)
            if _check_override_feasible(
                cookies, base_rots, base_ext_y, yaws, _scaled_map(mid), fz, y_min, y_max
            ):
                s_lo = mid
            else:
                s_hi = mid
        ov = _scaled_map(s_lo)
        rows = tuple(int(cookies[k].slot_row) for k in indices)
        slots = tuple(f"{column},{r}" for r in rows)
        per_slot = {f"{column},{cookies[k].slot_row}": ov[k] for k in indices}
        max_k = max(indices, key=lambda k: abs(tilts[k] - base_tilt_deg))
        req_deg = tilts[max_k]
        sugg_deg = ov[max_k]
        msg = (
            f"Column {column + 1} overflows by {overflow_mm:.1f} mm; "
            f"reduce tilted slots in col {column + 1} to <= {sugg_deg:.1f}°"
        )
        level = _closest_discrete_level(
            indices, req_deg, base_tilt_deg, cookies, base_rots, base_ext_y, yaws, fz, y_min, y_max
        )
        return AngleSuggestion(
            column=column,
            overflow_mm=overflow_mm,
            requested_angle_deg=req_deg,
            suggested_angle_deg=sugg_deg,
            suggested_level=level,
            scope=scope,
            affected_rows=rows,
            affected_slots=slots,
            per_slot_angles_deg=per_slot,
            message=msg,
        )

    # Priority 1: Focus / just-edited slot(s)
    if focus_rows:
        focus_set = set(int(r) for r in focus_rows)
        focus_idx = [k for k, c in enumerate(cookies) if not c.pinned and c.slot_row in focus_set]
        sugg = _try_group_indices(focus_idx, "edited_slot")
        if sugg is not None:
            return sugg

    # Priority 2: All individually tilted cookies in the column
    tilted_set = set(int(r) for r in (tilted_rows or ()))
    tilted_idx = [
        k for k, c in enumerate(cookies)
        if not c.pinned and (c.slot_row in tilted_set or abs(tilts[k] - base_tilt_deg) > 1.0)
    ]
    sugg = _try_group_indices(tilted_idx, "column_tilts")
    if sugg is not None:
        return sugg

    # Priority 3: All non-pinned cookies in the column (e.g. whole-column lean)
    free_idx = [k for k, c in enumerate(cookies) if not c.pinned]
    if free_idx:
        req_mean = sum(tilts[k] for k in free_idx) / len(free_idx)
        best_all = _closest_common_angle(
            free_idx, req_mean, cookies, base_rots, base_ext_y, yaws, fz, y_min, y_max
        )
        if best_all is not None:
            return _make_common_suggestion(free_idx, "column_all", req_mean, best_all)

    # No tilt angle can fit (e.g. too many cookies for bin length or conflicting pinned bodies)
    return AngleSuggestion(
        column=column,
        overflow_mm=overflow_mm,
        requested_angle_deg=None,
        suggested_angle_deg=None,
        suggested_level=None,
        scope="infeasible",
        affected_rows=tuple(int(c.slot_row) for c in cookies),
        affected_slots=tuple(f"{column},{c.slot_row}" for c in cookies),
        per_slot_angles_deg={},
        message=f"Column {column + 1} cannot fit inside the source tray at any tilt angle (overflow {overflow_mm:.1f} mm)",
    )


# ---------------------------------------------------------------------------
# Public Column Solver
# ---------------------------------------------------------------------------
def solve_column_spacing(
    cookies: Sequence[ColumnCookie],
    y_min: float,
    y_max: float,
    *,
    column: int = 0,
    pair_clearance: float = DEFAULT_PAIR_CLEARANCE_M,
    wall_clearance: float = DEFAULT_WALL_CLEARANCE_M,
    floor_z: float | None = None,
    base_tilt_deg: float = 0.0,
    focus_rows: Sequence[int] | None = None,
    tilted_rows: Sequence[int] | None = None,
) -> ColumnSpacingResult:
    """Resolve Y-overlaps for one ordered column of source cookies with minimal L2 motion.

    Guarantees:
      1. Already valid, non-overlapping, in-bounds columns are returned unchanged.
      2. Cookie count, sequence order, and pinned cookie positions are strictly preserved.
      3. Every feasible output satisfies exact 3D OBB non-overlap and inner-wall bounds.
      4. Infeasible columns are never silently altered; returns closest feasible angle suggestion.
    """
    m = len(cookies)
    ids = tuple(int(c.cookie_id) for c in cookies)
    rows = tuple(int(c.slot_row) for c in cookies)
    if m == 0:
        empty = np.empty(0, dtype=np.float64)
        return ColumnSpacingResult(
            column=column,
            feasible=True,
            had_overlap=False,
            changed=False,
            cookie_ids=ids,
            slot_rows=rows,
            original_y=empty,
            resolved_y=empty.copy(),
            displacements=empty.copy(),
            moved_count=0,
            max_displacement_m=0.0,
            applied_clearance_m=0.0,
            overflow_m=0.0,
            suggestion=None,
        )

    positions = [np.asarray(c.pos, dtype=np.float64).reshape(3) for c in cookies]
    y0 = np.array([float(p[1]) for p in positions], dtype=np.float64)
    rots = [quat_to_rotmat(c.quat) for c in cookies]
    ext_y = [obb_y_half_extent(rots[i], cookies[i].half_size) for i in range(m)]
    pinned = [bool(c.pinned) for c in cookies]
    weights = np.array([max(1e-9, float(c.weight)) for c in cookies], dtype=np.float64)

    # Step 1: Exact zero-overlap / wall-bound / order-monotonicity check (margin = 0.0).
    has_violation = False
    for i in range(m):
        if not pinned[i]:
            if (y0[i] - ext_y[i]) < y_min - OVERLAP_TOL_M or (y0[i] + ext_y[i]) > y_max + OVERLAP_TOL_M:
                has_violation = True
                break
    if not has_violation:
        for i in range(m - 1):
            if y0[i + 1] < y0[i] - OVERLAP_TOL_M:
                has_violation = True
                break
    if not has_violation:
        for i in range(m):
            for j in range(i + 1, m):
                # Fast exact Y-AABB rejection before 15-axis 3D SAT.
                if (y0[j] - ext_y[j]) >= (y0[i] + ext_y[i]) - OVERLAP_TOL_M:
                    continue
                if obbs_overlap(
                    positions[i], rots[i], cookies[i].half_size,
                    positions[j], rots[j], cookies[j].half_size,
                    tol=OVERLAP_TOL_M,
                ):
                    has_violation = True
                    break
            if has_violation:
                break

    if not has_violation:
        return ColumnSpacingResult(
            column=column,
            feasible=True,
            had_overlap=False,
            changed=False,
            cookie_ids=ids,
            slot_rows=rows,
            original_y=y0.copy(),
            resolved_y=y0.copy(),
            displacements=np.zeros(m, dtype=np.float64),
            moved_count=0,
            max_displacement_m=0.0,
            applied_clearance_m=0.0,
            overflow_m=0.0,
            suggestion=None,
        )

    # Step 2: Exact zero-margin feasibility test (never falsely reject tight feasible columns).
    L0, U0, adj0, extra0, min_slack0 = _build_constraints_and_bounds(
        cookies,
        positions,
        rots,
        ext_y,
        y_min,
        y_max,
        pair_clearance=0.0,
        wall_clearance=0.0,
        cap_existing_gaps=False,
    )
    if min_slack0 < -OVERLAP_TOL_M:
        overflow_m = -min_slack0
        suggestion = _suggest_closest_feasible_angle(
            column,
            cookies,
            rots,
            ext_y,
            y_min,
            y_max,
            overflow_m,
            floor_z=floor_z,
            base_tilt_deg=base_tilt_deg,
            focus_rows=focus_rows,
            tilted_rows=tilted_rows,
        )
        return ColumnSpacingResult(
            column=column,
            feasible=False,
            had_overlap=True,
            changed=False,
            cookie_ids=ids,
            slot_rows=rows,
            original_y=y0.copy(),
            resolved_y=y0.copy(),
            displacements=np.zeros(m, dtype=np.float64),
            moved_count=0,
            max_displacement_m=0.0,
            applied_clearance_m=0.0,
            overflow_m=overflow_m,
            suggestion=suggestion,
        )

    # Step 3: Adaptive clearance cushion (full clearance if it fits, else largest feasible fraction).
    pc = max(0.0, float(pair_clearance))
    wc = max(0.0, float(wall_clearance))
    if pc > 0.0 or wc > 0.0:
        L, U, adj, extra, min_slack = _build_constraints_and_bounds(
            cookies,
            positions,
            rots,
            ext_y,
            y_min,
            y_max,
            pair_clearance=pc,
            wall_clearance=wc,
            cap_existing_gaps=True,
        )
        if min_slack >= -1e-12:
            applied_scale = 1.0
        else:
            a_lo, a_hi = 0.0, 1.0
            best_pack = (L0, U0, adj0, extra0)
            for _ in range(10):
                mid = 0.5 * (a_lo + a_hi)
                Lm, Um, adjm, extram, slm = _build_constraints_and_bounds(
                    cookies,
                    positions,
                    rots,
                    ext_y,
                    y_min,
                    y_max,
                    pair_clearance=mid * pc,
                    wall_clearance=mid * wc,
                    cap_existing_gaps=True,
                )
                if slm >= -1e-12:
                    a_lo = mid
                    best_pack = (Lm, Um, adjm, extram)
                else:
                    a_hi = mid
            applied_scale = a_lo
            L, U, adj, extra = best_pack
    else:
        applied_scale = 0.0
        L, U, adj, extra = L0, U0, adj0, extra0

    # Step 4: Exact weighted-L2 minimum-displacement projection.
    resolved_y = _project_column_y(y0, weights, pinned, L, U, adj, extra)

    # Defensive check for synthetic elevated/floating cookies (dy_lo >= 0) that could enter an interval.
    for _ in range(3):
        new_extra: list[tuple[int, int, float]] = []
        for i in range(m):
            pi = np.array([positions[i][0], float(resolved_y[i]), positions[i][2]], dtype=np.float64)
            for j in range(i + 1, m):
                pj = np.array([positions[j][0], float(resolved_y[j]), positions[j][2]], dtype=np.float64)
                if (pj[1] - ext_y[j]) >= (pi[1] + ext_y[i]) - OVERLAP_TOL_M:
                    continue
                if obbs_overlap(pi, rots[i], cookies[i].half_size, pj, rots[j], cookies[j].half_size, tol=OVERLAP_TOL_M):
                    iv = pair_y_collision_interval(
                        positions[i], rots[i], cookies[i].half_size,
                        positions[j], rots[j], cookies[j].half_size,
                        margin=applied_scale * pc,
                    )
                    if iv is not None:
                        new_extra.append((i, j, max(0.0, iv[1])))
        if not new_extra:
            break
        extra = list(extra) + new_extra
        resolved_y = _project_column_y(y0, weights, pinned, L, U, adj, extra)

    for i in range(m):
        if pinned[i] or abs(float(resolved_y[i]) - float(y0[i])) < 1e-12:
            resolved_y[i] = y0[i]

    displacements = resolved_y - y0
    moved_count = int(np.sum(np.abs(displacements) > 1e-9))
    max_disp = float(np.max(np.abs(displacements))) if m > 0 else 0.0
    return ColumnSpacingResult(
        column=column,
        feasible=True,
        had_overlap=True,
        changed=moved_count > 0,
        cookie_ids=ids,
        slot_rows=rows,
        original_y=y0.copy(),
        resolved_y=resolved_y,
        displacements=displacements,
        moved_count=moved_count,
        max_displacement_m=max_disp,
        applied_clearance_m=applied_scale * pc,
        overflow_m=0.0,
        suggestion=None,
    )


# ---------------------------------------------------------------------------
# Environment Adapter (Design Time & Mid-Episode Live Edits)
# ---------------------------------------------------------------------------
def _read_cookie_pose_from_env(env: Any, idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Read authoritative (pos, quat) for cookie ``idx`` from env.data.qpos (or cookie_positions)."""
    pos = None
    quat = None
    joints = getattr(env, "_cookie_joints", None)
    model = getattr(env, "model", None)
    data = getattr(env, "data", None)
    if (
        joints is not None
        and model is not None
        and data is not None
        and hasattr(model, "jnt_qposadr")
        and hasattr(data, "qpos")
    ):
        qadr = int(model.jnt_qposadr[int(joints[idx])])
        qpos = data.qpos
        if qadr >= 0 and qadr + 7 <= len(qpos):
            p_raw = np.asarray(qpos[qadr : qadr + 3], dtype=np.float64).copy()
            q_raw = np.asarray(qpos[qadr + 3 : qadr + 7], dtype=np.float64).copy()
            if float(np.linalg.norm(p_raw)) > 1e-9:
                pos = p_raw
            if float(np.linalg.norm(q_raw)) > 1e-9:
                quat = q_raw
    if pos is None:
        cp = getattr(env, "cookie_positions", None)
        if cp is not None:
            pos = np.asarray(cp[idx], dtype=np.float64).copy()
        else:
            pos = np.zeros(3, dtype=np.float64)
    if quat is None:
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return pos, quat


def _spec_column_hints(spec: Any, ci: int) -> tuple[float, list[int]]:
    base_tilt_deg = 0.0
    tilted_rows: list[int] = []
    if spec is None:
        return base_tilt_deg, tilted_rows
    lean_cols = getattr(spec, "lean_cols", None)
    if lean_cols is not None and 0 <= ci < len(lean_cols):
        base_tilt_deg = 10.0 * float(int(lean_cols[ci]))
    tilted_slots = getattr(spec, "tilted_slots", None)
    if isinstance(tilted_slots, dict):
        for key_str in tilted_slots:
            parts = str(key_str).split(",")
            if len(parts) != 2:
                continue
            try:
                c_i, r_i = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if c_i == ci:
                tilted_rows.append(r_i)
    return base_tilt_deg, tilted_rows


def _with_scaled_jitter_yaw(
    col_cookies: Sequence[ColumnCookie],
    scale: float,
    floor_z: float,
) -> tuple[list[ColumnCookie], bool]:
    """Scale down small synthetic yaw jitter (<= JITTER_YAW_ATTEN_LIMIT_RAD) on non-pinned cookies."""
    out: list[ColumnCookie] = []
    any_changed = False
    for c in col_cookies:
        if c.pinned:
            out.append(c)
            continue
        t_deg, yaw_rad = extract_tilt_yaw_deg(c.quat)
        if 1e-7 < abs(yaw_rad) <= JITTER_YAW_ATTEN_LIMIT_RAD:
            new_yaw = float(scale) * yaw_rad
            new_q = tilt_yaw_quat(t_deg, new_yaw)
            old_rot = quat_to_rotmat(c.quat)
            new_rot = quat_to_rotmat(new_q)
            old_hz = obb_z_half_extent(old_rot, c.half_size)
            new_hz = obb_z_half_extent(new_rot, c.half_size)
            new_z = max(float(floor_z) + new_hz + 0.0001, float(c.pos[2]) + (new_hz - old_hz))
            new_pos = np.array([float(c.pos[0]), float(c.pos[1]), new_z], dtype=np.float64)
            out.append(
                ColumnCookie(
                    cookie_id=c.cookie_id,
                    slot_row=c.slot_row,
                    pos=new_pos,
                    quat=new_q,
                    half_size=c.half_size,
                    pinned=c.pinned,
                    weight=c.weight,
                    tilt_deg=c.tilt_deg,
                )
            )
            any_changed = True
        else:
            out.append(c)
    return out, any_changed


def resolve_env_source_spacing(
    env: Any,
    *,
    columns_to_check: Sequence[int] | None = None,
    pinned_ids: set[int] | Sequence[int] | None = None,
    focus_slots: Sequence[tuple[int, int]] | None = None,
    spec: Any = None,
    pair_clearance: float = DEFAULT_PAIR_CLEARANCE_M,
    wall_clearance: float = DEFAULT_WALL_CLEARANCE_M,
    zero_velocities: bool = True,
    allow_jitter_yaw_attenuation: bool = True,
) -> dict[str, Any]:
    """Resolve Y-overlaps directly on an env's active in-source cookies.

    Reads ``env.SOURCE_INNER_HALF_SIZE[1]`` (with fallback to the exact nominal
    0.09508333333333334 m inner half-width for minimal mocks). Never modifies
    prefilled, inactive, out-of-source, or pinned/held cookies, never alters
    cookie tilts or count, and only writes poses for cookies that actually shift.
    When ``allow_jitter_yaw_attenuation=True`` and a tight feasible column overflows
    solely due to synthetic reset yaw jitter (|yaw| <= 0.035 rad), minimally scales
    down that yaw jitter on non-pinned cookies so the column fits with zero overlap.
    """
    columns = env._source_columns()
    src_body = int(env._source_bin_body)
    source_y = float(env.model.body_pos[src_body, 1])
    inner_half_y = env_inner_half_y(env)
    y_min = source_y - inner_half_y
    y_max = source_y + inner_half_y

    cookie_half = np.asarray(
        getattr(env, "COOKIE_HALF_SIZE", DEFAULT_COOKIE_HALF_SIZE),
        dtype=np.float64,
    ).reshape(3)
    floor_z = float(getattr(env, "SOURCE_FLOOR_TOP_Z", 0.756))
    active = env._active
    prefilled = set(int(i) for i in (getattr(env, "_prefilled", ()) or ()))
    pinned_set = set(int(i) for i in (pinned_ids or ()))

    focus_by_col: dict[int, list[int]] = {}
    for ci_f, ri_f in (focus_slots or ()):
        focus_by_col.setdefault(int(ci_f), []).append(int(ri_f))

    col_indices = (
        sorted(set(int(c) for c in columns_to_check if 0 <= int(c) < len(columns)))
        if columns_to_check is not None
        else list(range(len(columns)))
    )

    col_reports: list[dict[str, Any]] = []
    infeasible_cols: list[int] = []
    suggestions: list[dict[str, Any]] = []
    moved_total = 0
    written_total = 0
    max_disp_m = 0.0

    for ci in col_indices:
        col = columns[ci]
        col_cookies: list[ColumnCookie] = []
        for ri, raw_idx in enumerate(col):
            idx = int(raw_idx)
            if not bool(active[idx]) or idx in prefilled:
                continue
            if not bool(env._cookie_inside_source(idx)):
                continue
            pos, quat = _read_cookie_pose_from_env(env, idx)
            col_cookies.append(
                ColumnCookie(
                    cookie_id=idx,
                    slot_row=ri,
                    pos=pos,
                    quat=quat,
                    half_size=cookie_half,
                    pinned=(idx in pinned_set),
                    weight=1.0,
                )
            )
        if not col_cookies:
            continue

        orig_cookies = col_cookies
        base_tilt_deg, tilted_rows = _spec_column_hints(spec, ci)
        res = solve_column_spacing(
            col_cookies,
            y_min,
            y_max,
            column=ci,
            pair_clearance=pair_clearance,
            wall_clearance=wall_clearance,
            floor_z=floor_z,
            base_tilt_deg=base_tilt_deg,
            focus_rows=focus_by_col.get(ci),
            tilted_rows=tilted_rows,
        )
        yaw_attenuated = False
        if not res.feasible and allow_jitter_yaw_attenuation:
            zero_yaw_cookies, had_jitter = _with_scaled_jitter_yaw(orig_cookies, 0.0, floor_z)
            if had_jitter:
                res0 = solve_column_spacing(
                    zero_yaw_cookies,
                    y_min,
                    y_max,
                    column=ci,
                    pair_clearance=pair_clearance,
                    wall_clearance=wall_clearance,
                    floor_z=floor_z,
                    base_tilt_deg=base_tilt_deg,
                    focus_rows=focus_by_col.get(ci),
                    tilted_rows=tilted_rows,
                )
                if res0.feasible:
                    s_lo, s_hi = 0.0, 1.0
                    best_cookies = zero_yaw_cookies
                    best_res = res0
                    for _ in range(8):
                        mid = 0.5 * (s_lo + s_hi)
                        cand_cookies, _ = _with_scaled_jitter_yaw(orig_cookies, mid, floor_z)
                        cand_res = solve_column_spacing(
                            cand_cookies,
                            y_min,
                            y_max,
                            column=ci,
                            pair_clearance=pair_clearance,
                            wall_clearance=wall_clearance,
                            floor_z=floor_z,
                            base_tilt_deg=base_tilt_deg,
                            focus_rows=focus_by_col.get(ci),
                            tilted_rows=tilted_rows,
                        )
                        if cand_res.feasible:
                            s_lo = mid
                            best_cookies = cand_cookies
                            best_res = cand_res
                        else:
                            s_hi = mid
                    col_cookies = best_cookies
                    res = best_res
                    yaw_attenuated = True

        rep_entry = res.to_dict()
        if yaw_attenuated:
            rep_entry["yaw_attenuated"] = True
        col_reports.append(rep_entry)
        if not res.feasible:
            infeasible_cols.append(ci)
            if res.suggestion is not None:
                suggestions.append(res.suggestion.to_dict())
            continue

        if res.changed or yaw_attenuated:
            moved_total += res.moved_count
            if res.max_displacement_m > max_disp_m:
                max_disp_m = res.max_displacement_m
            joints = getattr(env, "_cookie_joints", None)
            jnt_dofadr = getattr(getattr(env, "model", None), "jnt_dofadr", None)
            qvel = getattr(getattr(env, "data", None), "qvel", None)
            qacc = getattr(getattr(env, "data", None), "qacc_warmstart", None)
            for k, idx in enumerate(res.cookie_ids):
                c = col_cookies[k]
                oc = orig_cookies[k]
                moved_y = abs(float(res.displacements[k])) > 1e-12
                changed_pose = (
                    yaw_attenuated
                    and not c.pinned
                    and (
                        abs(float(c.pos[2]) - float(oc.pos[2])) > 1e-12
                        or float(np.max(np.abs(c.quat - oc.quat))) > 1e-12
                    )
                )
                if not moved_y and not changed_pose:
                    continue
                new_pos = (float(c.pos[0]), float(res.resolved_y[k]), float(c.pos[2]))
                env.set_cookie_pose(idx, new_pos, tuple(float(v) for v in c.quat))
                written_total += 1
                if zero_velocities and joints is not None and jnt_dofadr is not None:
                    v = int(jnt_dofadr[int(joints[idx])])
                    if qvel is not None and v >= 0 and v + 6 <= len(qvel):
                        qvel[v : v + 6] = 0.0
                    if qacc is not None and v >= 0 and v + 6 <= len(qacc):
                        qacc[v : v + 6] = 0.0

    warning = " | ".join(s["message"] for s in suggestions if s.get("message")) if suggestions else None
    return {
        "version": SOURCE_SPACING_VERSION,
        "feasible": len(infeasible_cols) == 0,
        "moved_total": int(moved_total),
        "written_total": int(written_total),
        "max_displacement_mm": round(max_disp_m * 1000.0, 3),
        "inner_half_y_mm": round(inner_half_y * 1000.0, 3),
        "columns": col_reports,
        "infeasible_columns": infeasible_cols,
        "suggestions": suggestions,
        "warning": warning,
    }


# ---------------------------------------------------------------------------
# Edit-Time Discrete Spec Feasibility & Nearest-Feasible Projection
# (Exact mathematical mirror of demo/static/source_spacing.js)
# ---------------------------------------------------------------------------
def _circ_deg_dist(a: float, b: float) -> float:
    """Shortest angular distance (deg) under 180-deg rectangular cookie symmetry."""
    d = abs(float(a) - float(b)) % 180.0
    return 180.0 - d if d > 90.0 else d


def _tilt_label_to_deg(label: str | None, lean: int) -> float:
    if label == "fallen":
        return 90.0
    if label == "mild":
        return 26.0
    return 10.0 * float(int(lean))


def yz_obb_half_extents(
    tilt_deg: float,
    hy: float = float(DEFAULT_COOKIE_HALF_SIZE[1]),
    hz: float = float(DEFAULT_COOKIE_HALF_SIZE[2]),
) -> tuple[float, float]:
    """Exact (ext_y, ext_z) half-extents of a yaw=0 cookie tilted around world X."""
    rad = math.radians(_fold_half_turn_deg(tilt_deg))
    c = abs(math.cos(rad))
    s = abs(math.sin(rad))
    return c * hy + s * hz, s * hy + c * hz


def pair_yz_collision_interval(
    deg_a: float,
    z_a: float,
    deg_b: float,
    z_b: float,
    *,
    hy: float = float(DEFAULT_COOKIE_HALF_SIZE[1]),
    hz: float = float(DEFAULT_COOKIE_HALF_SIZE[2]),
    margin: float = 0.0,
) -> tuple[float, float] | None:
    """Exact 2D YZ OBB SAT Y-collision interval (dy_lo, dy_hi) for yaw=0 cookies."""
    ra = math.radians(_fold_half_turn_deg(deg_a))
    rb = math.radians(_fold_half_turn_deg(deg_b))
    ca, sa = math.cos(ra), math.sin(ra)
    cb, sb = math.cos(rb), math.sin(rb)
    dz = float(z_b) - float(z_a)
    m = max(0.0, float(margin))
    dy_lo = -math.inf
    dy_hi = math.inf
    for ny, nz in ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb), (1.0, 0.0)):
        if ny < 0.0:
            ny, nz = -ny, -nz
        sup_a = hy * abs(ny * ca + nz * sa) + hz * abs(-ny * sa + nz * ca)
        sup_b = hy * abs(ny * cb + nz * sb) + hz * abs(-ny * sb + nz * cb)
        rad = sup_a + sup_b + m
        cn = nz * dz
        if ny <= 1e-12:
            if abs(cn) >= rad - 1e-12:
                return None
            continue
        lo_n = (-rad - cn) / ny
        hi_n = (rad - cn) / ny
        if lo_n > dy_lo:
            dy_lo = lo_n
        if hi_n < dy_hi:
            dy_hi = hi_n
        if dy_lo >= dy_hi - 1e-12:
            return None
    if not (math.isfinite(dy_lo) and math.isfinite(dy_hi)):
        return None
    return dy_lo, dy_hi


def _effective_prefill_count(spec: dict[str, Any]) -> int:
    mode = str(spec.get("mode", "2x5"))
    if mode in ("two-boxes", "two-boxes-20"):
        return 0
    cap = 20 if mode in ("2x10", "2x10-sparse") else 10
    raw_pf = spec.get("target_prefill") or ()
    seen: set[int] = set()
    for s in raw_pf:
        try:
            si = int(s)
        except (TypeError, ValueError):
            continue
        if 0 <= si < cap:
            seen.add(si)
    return min(len(seen), cap - 1)


def compute_reserved_slots(spec: dict[str, Any]) -> set[int]:
    """Return the exact set of slot indices (0..79) reserved for target_prefill in design mode."""
    prefill_n = _effective_prefill_count(spec)
    if prefill_n <= 0:
        return set()
    mask = spec.get("source_mask")
    empty: list[int] = []
    occupied: list[int] = []
    for ci in range(4):
        col = mask[ci] if (mask and ci < len(mask)) else None
        for ri in range(20):
            on = bool(col[ri]) if (col and ri < len(col)) else True
            slot_id = ci * 20 + ri
            if on:
                occupied.append(slot_id)
            else:
                empty.append(slot_id)
    pool = empty + list(reversed(occupied))
    return set(pool[:prefill_n])


@dataclass(frozen=True)
class _SpecColumnItem:
    row: int
    deg: float
    z_rel: float
    ext_y: float
    pinned: bool = False
    y_rel: float = 0.0


def _make_spec_item(
    row: int,
    deg: float,
    *,
    pinned: bool = False,
    y_rel: float | None = None,
    z_rel: float | None = None,
    hy: float = float(DEFAULT_COOKIE_HALF_SIZE[1]),
    hz: float = float(DEFAULT_COOKIE_HALF_SIZE[2]),
) -> _SpecColumnItem:
    ey, ez = yz_obb_half_extents(deg, hy, hz)
    zr = float(z_rel) if z_rel is not None else (ez + 0.0001)
    yr = float(y_rel) if y_rel is not None else ((int(row) - 9.5) * DEFAULT_SOURCE_PITCH_M)
    return _SpecColumnItem(row=int(row), deg=float(deg), z_rel=zr, ext_y=ey, pinned=bool(pinned), y_rel=yr)


def column_items_min_slack(
    items: Sequence[_SpecColumnItem],
    inner_half_y: float = DEFAULT_SOURCE_INNER_HALF_Y,
    *,
    hy: float = float(DEFAULT_COOKIE_HALF_SIZE[1]),
    hz: float = float(DEFAULT_COOKIE_HALF_SIZE[2]),
) -> float:
    """Exact DAG min_slack (m) for ordered 2D YZ column items; >= -OVERLAP_TOL_M iff feasible."""
    m = len(items)
    if m == 0:
        return float(2.0 * inner_half_y)
    y_min = -float(inner_half_y)
    y_max = float(inner_half_y)
    lo = [0.0] * m
    hi = [0.0] * m
    for i, it in enumerate(items):
        if it.pinned:
            lo[i] = it.y_rel
            hi[i] = it.y_rel
        else:
            lo[i] = y_min + it.ext_y
            hi[i] = y_max - it.ext_y

    adj = [0.0] * max(0, m - 1)
    for i in range(m - 1):
        iv = pair_yz_collision_interval(
            items[i].deg, items[i].z_rel, items[i + 1].deg, items[i + 1].z_rel, hy=hy, hz=hz, margin=0.0
        )
        if iv is not None:
            dy_lo, dy_hi = iv
            dy_curr = items[i + 1].y_rel - items[i].y_rel
            if dy_lo < 0.0 or dy_curr > dy_lo:
                adj[i] = max(0.0, dy_hi)

    prefix = [0.0] * m
    for i in range(1, m):
        prefix[i] = prefix[i - 1] + adj[i - 1]

    extra_by_j: dict[int, list[tuple[int, float]]] = {}
    extra_by_i: dict[int, list[tuple[int, float]]] = {}
    for i in range(m - 2):
        for j in range(i + 2, m):
            chain_min = prefix[j] - prefix[i]
            if items[i].ext_y + items[j].ext_y <= chain_min + 1e-12:
                continue
            iv = pair_yz_collision_interval(
                items[i].deg, items[i].z_rel, items[j].deg, items[j].z_rel, hy=hy, hz=hz, margin=0.0
            )
            if iv is not None:
                dy_lo, dy_hi = iv
                dy_curr = items[j].y_rel - items[i].y_rel
                if (dy_lo < 0.0 or dy_curr > dy_lo) and dy_hi > chain_min + 1e-12:
                    extra_by_j.setdefault(j, []).append((i, dy_hi))
                    extra_by_i.setdefault(i, []).append((j, dy_hi))

    L = list(lo)
    for j in range(1, m):
        v = L[j - 1] + adj[j - 1]
        if v > L[j]:
            L[j] = v
        for i, d_ij in extra_by_j.get(j, ()):
            cand = L[i] + d_ij
            if cand > L[j]:
                L[j] = cand

    U = list(hi)
    for i in range(m - 2, -1, -1):
        v = U[i + 1] - adj[i]
        if v < U[i]:
            U[i] = v
        for j, d_ij in extra_by_i.get(i, ()):
            cand = U[j] - d_ij
            if cand < U[i]:
                U[i] = cand

    return min(U[k] - L[k] for k in range(m))


def _normalize_spec_dict(spec: dict[str, Any]) -> dict[str, Any]:
    out = dict(spec)
    raw_mask = spec.get("source_mask")
    mask: list[list[int]] = []
    for ci in range(4):
        col = raw_mask[ci] if (isinstance(raw_mask, (list, tuple)) and ci < len(raw_mask)) else None
        if isinstance(col, (list, tuple)) and len(col) == 20:
            mask.append([1 if v else 0 for v in col])
        else:
            mask.append([1] * 20)
    out["source_mask"] = mask

    raw_lean = spec.get("lean_cols")
    if isinstance(raw_lean, (list, tuple)) and len(raw_lean) == 4:
        out["lean_cols"] = [max(-1, min(1, int(v))) for v in raw_lean]
    else:
        out["lean_cols"] = [0, 0, 0, 0]

    tilts: dict[str, str] = {}
    for k, v in dict(spec.get("tilted_slots") or {}).items():
        if v not in ("mild", "fallen"):
            continue
        parts = str(k).split(",")
        if len(parts) != 2:
            continue
        try:
            ci, ri = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if 0 <= ci < 4 and 0 <= ri < 20 and mask[ci][ri]:
            tilts[f"{ci},{ri}"] = str(v)
    out["tilted_slots"] = tilts
    if "target_prefill" in spec and isinstance(spec["target_prefill"], (list, tuple)):
        out["target_prefill"] = list(spec["target_prefill"])
    return out


def _build_col_items_from_spec(
    spec: dict[str, Any],
    ci: int,
    *,
    reserved_slots: set[int],
    locked_slots: set[int],
    held_slots: set[int],
    inactive_slots: set[int],
    pinned_map: dict[str, Sequence[float]],
    phys_tilts_deg: dict[str, float],
    in_episode: bool,
    previous: dict[str, Any] | None,
    lean_override: int | None = None,
    tilts_override: dict[int, str | None] | None = None,
    active_rows_override: Sequence[int] | None = None,
    hy: float = float(DEFAULT_COOKIE_HALF_SIZE[1]),
    hz: float = float(DEFAULT_COOKIE_HALF_SIZE[2]),
) -> tuple[list[_SpecColumnItem], list[int]]:
    """Build ordered _SpecColumnItem list and editable active row indices for column `ci`."""
    lean = int(spec["lean_cols"][ci]) if lean_override is None else int(lean_override)
    prev_lean = int(previous["lean_cols"][ci]) if previous is not None else lean
    lean_changed = (previous is not None) and (lean != prev_lean)
    row_filter = set(int(r) for r in active_rows_override) if active_rows_override is not None else None

    items: list[_SpecColumnItem] = []
    editable_rows: list[int] = []
    for ri in range(20):
        slot_id = ci * 20 + ri
        key = f"{ci},{ri}"
        if slot_id in reserved_slots or slot_id in locked_slots:
            continue
        if slot_id in held_slots:
            pinfo = pinned_map.get(key)
            if pinfo is not None and len(pinfo) >= 2:
                y_rel = float(pinfo[0])
                p_deg = float(pinfo[1])
                z_rel = float(pinfo[2]) if len(pinfo) >= 3 else None
            else:
                prev_t = previous["tilted_slots"].get(key) if previous is not None else spec["tilted_slots"].get(key)
                p_deg = _tilt_label_to_deg(prev_t, prev_lean)
                y_rel = (ri - 9.5) * DEFAULT_SOURCE_PITCH_M
                z_rel = None
            items.append(_make_spec_item(ri, p_deg, pinned=True, y_rel=y_rel, z_rel=z_rel, hy=hy, hz=hz))
            continue

        if row_filter is not None:
            on = ri in row_filter
        else:
            on = bool(spec["source_mask"][ci][ri])
            if on and in_episode and slot_id in inactive_slots:
                prev_on = bool(previous["source_mask"][ci][ri]) if previous is not None else True
                if prev_on:
                    on = False
        if not on:
            continue

        editable_rows.append(ri)
        if tilts_override is not None and ri in tilts_override:
            t_lbl = tilts_override[ri]
        else:
            t_lbl = spec["tilted_slots"].get(key)

        if t_lbl in ("mild", "fallen"):
            deg = _tilt_label_to_deg(t_lbl, lean)
        else:
            use_phys = False
            if in_episode and (not lean_changed) and key in phys_tilts_deg:
                if previous is None:
                    use_phys = True
                else:
                    prev_on_r = bool(previous["source_mask"][ci][ri]) and (slot_id not in inactive_slots)
                    prev_t_r = previous["tilted_slots"].get(key)
                    if prev_on_r and prev_t_r is None:
                        use_phys = True
            deg = float(phys_tilts_deg[key]) if use_phys else (10.0 * float(lean))
        items.append(_make_spec_item(ri, deg, pinned=False, hy=hy, hz=hz))

    return items, editable_rows


def _dp_project_column_tilts(
    spec: dict[str, Any],
    ci: int,
    kept_rows: Sequence[int],
    editable_set: set[int],
    cand_lean: int,
    *,
    des_lean: int,
    prev_lean: int,
    des_tilts: dict[int, str | None],
    prev_tilts: dict[int, str | None],
    has_prev: bool,
    reserved_slots: set[int],
    locked_slots: set[int],
    held_slots: set[int],
    inactive_slots: set[int],
    pinned_map: dict[str, Sequence[float]],
    phys_tilts_deg: dict[str, float],
    in_episode: bool,
    previous: dict[str, Any] | None,
    inner_half_y: float,
    hy: float = float(DEFAULT_COOKIE_HALF_SIZE[1]),
    hz: float = float(DEFAULT_COOKIE_HALF_SIZE[2]),
) -> dict[int, str | None] | None:
    """Exact Pareto-frontier DP finding minimum-angle-distance feasible discrete tilts."""
    base_items, _ = _build_col_items_from_spec(
        spec,
        ci,
        reserved_slots=reserved_slots,
        locked_slots=locked_slots,
        held_slots=held_slots,
        inactive_slots=inactive_slots,
        pinned_map=pinned_map,
        phys_tilts_deg=phys_tilts_deg,
        in_episode=in_episode,
        previous=previous,
        lean_override=cand_lean,
        tilts_override=des_tilts,
        active_rows_override=kept_rows,
        hy=hy,
        hz=hz,
    )
    if not base_items:
        return {}

    # Exclude mid-air pinned cookies lifted strictly above upright cookie tops from the floor DP chain.
    chain_items: list[_SpecColumnItem] = []
    for it in base_items:
        if it.pinned:
            _, ez_p = yz_obb_half_extents(it.deg, hy, hz)
            if it.z_rel - ez_p > 2.0 * hz + 0.002:
                continue
        chain_items.append(it)
    if not chain_items:
        return {r: des_tilts.get(r) for r in kept_rows}

    # Build discrete options for each chain item: (label, deg, z_rel, ext_y, cost, pinned, y_rel)
    base_deg = 10.0 * float(cand_lean)
    base_ey, base_ez = yz_obb_half_extents(base_deg, hy, hz)
    mild_ey, mild_ez = yz_obb_half_extents(26.0, hy, hz)
    fall_ey, fall_ez = yz_obb_half_extents(90.0, hy, hz)
    discrete_templates = (
        (None, base_deg, base_ez + 0.0001, base_ey),
        ("mild", 26.0, mild_ez + 0.0001, mild_ey),
        ("fallen", 90.0, fall_ez + 0.0001, fall_ey),
    )

    m = len(chain_items)
    lean_changed = (previous is not None) and (int(cand_lean) != int(prev_lean))
    opts: list[list[tuple[str | None, float, float, float, float, bool, float]]] = []
    for it in chain_items:
        if it.pinned or it.row not in editable_set:
            lbl = None if it.pinned else des_tilts.get(it.row)
            opts.append([(lbl, it.deg, it.z_rel, it.ext_y, 0.0, it.pinned, it.y_rel)])
        else:
            key = f"{ci},{it.row}"
            slot_id = ci * 20 + it.row
            d_lbl = des_tilts.get(it.row)
            d_deg = _tilt_label_to_deg(d_lbl, des_lean)
            p_lbl = prev_tilts.get(it.row) if has_prev else d_lbl
            p_deg = _tilt_label_to_deg(p_lbl, prev_lean) if has_prev else d_deg
            none_deg = base_deg
            none_z = base_ez + 0.0001
            none_ey = base_ey
            if in_episode and (not lean_changed) and key in phys_tilts_deg:
                if previous is None:
                    use_phys_none = True
                else:
                    prev_on_r = bool(previous["source_mask"][ci][it.row]) and (slot_id not in inactive_slots)
                    use_phys_none = prev_on_r and (previous["tilted_slots"].get(key) is None)
                if use_phys_none:
                    none_deg = float(phys_tilts_deg[key])
                    none_ey, none_ez = yz_obb_half_extents(none_deg, hy, hz)
                    none_z = none_ez + 0.0001
            row_templates = (
                (None, none_deg, none_z, none_ey),
                discrete_templates[1],
                discrete_templates[2],
            )
            row_opts: list[tuple[str | None, float, float, float, float, bool, float]] = []
            for lbl, deg, z_r, ey in row_templates:
                cost = (
                    _circ_deg_dist(deg, d_deg)
                    + 1e-3 * _circ_deg_dist(deg, p_deg)
                    + (1e-6 * float(20 - it.row) if lbl != d_lbl else 0.0)
                )
                row_opts.append((lbl, deg, z_r, ey, cost, False, 0.0))
            opts.append(row_opts)

    H = float(inner_half_y)
    tol = OVERLAP_TOL_M
    prune_eps = 1e-10

    # frontier[k][o] = list of (total_cost, min_L, prev_o, prev_idx)
    frontier: list[list[list[tuple[float, float, int, int]]]] = []
    f0: list[list[tuple[float, float, int, int]]] = []
    for opt in opts[0]:
        _, _, _, ey, cost, is_pin, y_pin = opt
        lo0 = y_pin if is_pin else (-H + ey)
        hi0 = y_pin if is_pin else (H - ey)
        if lo0 <= hi0 + tol:
            f0.append([(cost, lo0, -1, -1)])
        else:
            f0.append([])
    frontier.append(f0)

    gap_cache: dict[tuple[float, float, float, float], float] = {}

    def _pair_gap(da: float, za: float, db: float, zb: float) -> float:
        gk = (da, za, db, zb)
        val = gap_cache.get(gk)
        if val is None:
            iv = pair_yz_collision_interval(da, za, db, zb, hy=hy, hz=hz, margin=0.0)
            val = max(0.0, iv[1]) if (iv is not None and iv[0] < 0.0) else 0.0
            gap_cache[gk] = val
        return val

    for k in range(1, m):
        fk: list[list[tuple[float, float, int, int]]] = []
        prev_fk = frontier[k - 1]
        for opt in opts[k]:
            _, deg, z_r, ey, cost, is_pin, y_pin = opt
            lo_k = y_pin if is_pin else (-H + ey)
            hi_k = y_pin if is_pin else (H - ey)
            if lo_k > hi_k + tol:
                fk.append([])
                continue
            cands: list[tuple[float, float, int, int]] = []
            for po, plist in enumerate(prev_fk):
                if not plist:
                    continue
                _, pdeg, pz, _, _, _, _ = opts[k - 1][po]
                gap = _pair_gap(pdeg, pz, deg, z_r)
                for pidx, (pcost, pL, _, _) in enumerate(plist):
                    new_L = lo_k if lo_k > pL + gap else (pL + gap)
                    if new_L <= hi_k + tol:
                        cands.append((pcost + cost, new_L, po, pidx))
            if not cands:
                fk.append([])
                continue
            cands.sort(key=lambda t: (t[0], t[1]))
            pruned: list[tuple[float, float, int, int]] = []
            best_L = math.inf
            for entry in cands:
                if entry[1] < best_L - prune_eps:
                    pruned.append(entry)
                    best_L = entry[1]
            fk.append(pruned)
        frontier.append(fk)

    best_end: tuple[float, float, int, int] | None = None
    for o, flist in enumerate(frontier[m - 1]):
        if not flist:
            continue
        ec, eL, _, _ = flist[0]
        if best_end is None or ec < best_end[0] - 1e-12 or (abs(ec - best_end[0]) <= 1e-12 and eL < best_end[1]):
            best_end = (ec, eL, o, 0)
    if best_end is None:
        return None

    chosen = {int(r): des_tilts.get(int(r)) for r in kept_rows}
    cur_o, cur_idx = best_end[2], best_end[3]
    for k in range(m - 1, -1, -1):
        it = chain_items[k]
        if not it.pinned and it.row in editable_set:
            chosen[it.row] = opts[k][cur_o][0]
        _, _, prev_o, prev_idx = frontier[k][cur_o][cur_idx]
        cur_o, cur_idx = prev_o, prev_idx

    # Exact final verification including all non-adjacent & lifted-pinned constraints.
    verify_items, _ = _build_col_items_from_spec(
        spec,
        ci,
        reserved_slots=reserved_slots,
        locked_slots=locked_slots,
        held_slots=held_slots,
        inactive_slots=inactive_slots,
        pinned_map=pinned_map,
        phys_tilts_deg=phys_tilts_deg,
        in_episode=in_episode,
        previous=previous,
        lean_override=cand_lean,
        tilts_override=chosen,
        active_rows_override=kept_rows,
        hy=hy,
        hz=hz,
    )
    if column_items_min_slack(verify_items, inner_half_y, hy=hy, hz=hz) < -tol:
        return None
    return chosen


def column_feasible(
    spec: dict[str, Any],
    ci: int,
    *,
    context: dict[str, Any] | None = None,
    previous: dict[str, Any] | None = None,
    inner_half_y: float | None = None,
    in_episode: bool | None = None,
) -> bool:
    """Return True iff source column `ci` in `spec` fits without overlap inside inner_half_y."""
    norm = _normalize_spec_dict(spec)
    if norm.get("kind") == "preset" or not (0 <= int(ci) < 4):
        return True
    ctx = dict(context or {})
    ih_y = float(inner_half_y if inner_half_y is not None else ctx.get("inner_half_y", DEFAULT_SOURCE_INNER_HALF_Y))
    ep = bool(in_episode if in_episode is not None else ctx.get("in_episode", False))
    prev_norm = _normalize_spec_dict(previous) if previous is not None else None
    reserved = set(int(s) for s in (ctx.get("reserved_slots") or ())) if ep else compute_reserved_slots(norm)
    locked = set(int(s) for s in (ctx.get("locked_slots") or ())) if ep else set()
    held = set(int(s) for s in (ctx.get("held_slots") or ())) if ep else set()
    inactive = set(int(s) for s in (ctx.get("inactive_slots") or ())) if ep else set()
    pinned_map = dict(ctx.get("pinned") or {}) if ep else {}
    phys_deg = dict(ctx.get("physical_tilts_deg") or {}) if ep else {}
    items, _ = _build_col_items_from_spec(
        norm,
        int(ci),
        reserved_slots=reserved,
        locked_slots=locked,
        held_slots=held,
        inactive_slots=inactive,
        pinned_map=pinned_map,
        phys_tilts_deg=phys_deg,
        in_episode=ep,
        previous=prev_norm,
    )
    return column_items_min_slack(items, ih_y) >= -OVERLAP_TOL_M


def spec_feasible(
    spec: dict[str, Any],
    *,
    context: dict[str, Any] | None = None,
    previous: dict[str, Any] | None = None,
    inner_half_y: float | None = None,
    in_episode: bool | None = None,
) -> bool:
    """Return True iff every source column in `spec` fits without overlap inside inner_half_y."""
    norm = _normalize_spec_dict(spec)
    if norm.get("kind") == "preset":
        return True
    ctx = dict(context or {})
    ih_y = float(inner_half_y if inner_half_y is not None else ctx.get("inner_half_y", DEFAULT_SOURCE_INNER_HALF_Y))
    ep = bool(in_episode if in_episode is not None else ctx.get("in_episode", False))
    prev_norm = _normalize_spec_dict(previous) if previous is not None else None
    reserved = set(int(s) for s in (ctx.get("reserved_slots") or ())) if ep else compute_reserved_slots(norm)
    locked = set(int(s) for s in (ctx.get("locked_slots") or ())) if ep else set()
    held = set(int(s) for s in (ctx.get("held_slots") or ())) if ep else set()
    inactive = set(int(s) for s in (ctx.get("inactive_slots") or ())) if ep else set()
    pinned_map = dict(ctx.get("pinned") or {}) if ep else {}
    phys_deg = dict(ctx.get("physical_tilts_deg") or {}) if ep else {}
    for ci in range(4):
        items, _ = _build_col_items_from_spec(
            norm,
            ci,
            reserved_slots=reserved,
            locked_slots=locked,
            held_slots=held,
            inactive_slots=inactive,
            pinned_map=pinned_map,
            phys_tilts_deg=phys_deg,
            in_episode=ep,
            previous=prev_norm,
        )
        if column_items_min_slack(items, ih_y) < -OVERLAP_TOL_M:
            return False
    return True


def project_source_spec(
    previous: dict[str, Any] | None,
    desired: dict[str, Any],
    *,
    context: dict[str, Any] | None = None,
    inner_half_y: float | None = None,
    in_episode: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project `desired` source columns to the nearest physically achievable non-overlapping spec.

    Guarantees:
      - Already feasible specs and official presets are returned unchanged.
      - Never mutates non-source fields (box poses, mode, prefill, seed, etc.) or legal columns.
      - Never mutates locked, prefilled, or held (pinned) cookies.
      - Never deletes already-present cookies to satisfy tilts/leans (preserves >= goal_count).
      - Incrementally accepts newly added cookies in order (no jumps on continuous drags).
      - Globally finds minimum-angle-distance feasible tilts for over-dense batches (e.g. whole-column fallen).
    """
    des_norm = _normalize_spec_dict(desired)
    if des_norm.get("kind") == "preset":
        return des_norm, {"clamped": False, "columns": [], "notice": None}

    ctx = dict(context or {})
    ih_y = float(inner_half_y if inner_half_y is not None else ctx.get("inner_half_y", DEFAULT_SOURCE_INNER_HALF_Y))
    ep = bool(in_episode if in_episode is not None else ctx.get("in_episode", False))
    prev_norm = _normalize_spec_dict(previous) if previous is not None else None
    locked = set(int(s) for s in (ctx.get("locked_slots") or ())) if ep else set()
    held = set(int(s) for s in (ctx.get("held_slots") or ())) if ep else set()
    inactive = set(int(s) for s in (ctx.get("inactive_slots") or ())) if ep else set()
    pinned_map = dict(ctx.get("pinned") or {}) if ep else {}
    phys_deg = dict(ctx.get("physical_tilts_deg") or {}) if ep else {}
    ctx_reserved = set(int(s) for s in (ctx.get("reserved_slots") or ())) if ep else set()
    edit_order_raw = ctx.get("edit_order")
    order_rank: dict[tuple[int, int], int] = {}
    if isinstance(edit_order_raw, (list, tuple)):
        for idx_o, pair in enumerate(edit_order_raw):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                order_rank[(int(pair[0]), int(pair[1]))] = idx_o

    out = _normalize_spec_dict(des_norm)

    # Restore episode-locked / held / reserved slots so they can never be altered.
    if ep and prev_norm is not None:
        immutable = ctx_reserved | locked | held
        for slot_id in immutable:
            if 0 <= slot_id < 80:
                c_i, r_i = slot_id // 20, slot_id % 20
                k = f"{c_i},{r_i}"
                out["source_mask"][c_i][r_i] = prev_norm["source_mask"][c_i][r_i]
                pt = prev_norm["tilted_slots"].get(k)
                if pt in ("mild", "fallen") and out["source_mask"][c_i][r_i]:
                    out["tilted_slots"][k] = pt
                else:
                    out["tilted_slots"].pop(k, None)

    prev_reserved = ctx_reserved if ep else (compute_reserved_slots(prev_norm) if prev_norm is not None else set())
    max_passes = 1 if ep else 25

    for _ in range(max_passes):
        des_reserved = ctx_reserved if ep else compute_reserved_slots(out)
        any_mask_changed = False

        for ci in range(4):
            des_items, des_active_rows = _build_col_items_from_spec(
                out,
                ci,
                reserved_slots=des_reserved,
                locked_slots=locked,
                held_slots=held,
                inactive_slots=inactive,
                pinned_map=pinned_map,
                phys_tilts_deg=phys_deg,
                in_episode=ep,
                previous=prev_norm,
            )
            if column_items_min_slack(des_items, ih_y) >= -OVERLAP_TOL_M:
                continue

            des_lean = int(out["lean_cols"][ci])
            des_tilts = {r: out["tilted_slots"].get(f"{ci},{r}") for r in des_active_rows}
            if prev_norm is not None:
                _, prev_active_list = _build_col_items_from_spec(
                    prev_norm,
                    ci,
                    reserved_slots=prev_reserved,
                    locked_slots=locked,
                    held_slots=held,
                    inactive_slots=inactive,
                    pinned_map=pinned_map,
                    phys_tilts_deg=phys_deg,
                    in_episode=ep,
                    previous=None,
                )
                prev_active_set = set(prev_active_list)
                prev_lean = int(prev_norm["lean_cols"][ci])
                prev_tilts = {r: prev_norm["tilted_slots"].get(f"{ci},{r}") for r in prev_active_list}
                kept_rows = [r for r in des_active_rows if r in prev_active_set]
                added_rows = [r for r in des_active_rows if r not in prev_active_set]
                if order_rank:
                    added_rows.sort(key=lambda r: (order_rank.get((ci, r), 10**9), r))
                lean_changed = des_lean != prev_lean
                tilt_changed_rows = {r for r in kept_rows if des_tilts.get(r) != prev_tilts.get(r)}
                if ep and (not lean_changed) and (not added_rows) and (not tilt_changed_rows):
                    # Untouched or removal-only column during a live episode: never mutate due to external physics.
                    continue
            else:
                prev_lean = des_lean
                prev_tilts = {}
                kept_rows = list(des_active_rows)
                added_rows = []
                lean_changed = False
                tilt_changed_rows = set(kept_rows)

            # Stage A: ensure kept_rows + held + lean are feasible.
            chosen_lean = des_lean
            chosen_tilts = {r: des_tilts.get(r) for r in kept_rows}
            kept_items, _ = _build_col_items_from_spec(
                out,
                ci,
                reserved_slots=des_reserved,
                locked_slots=locked,
                held_slots=held,
                inactive_slots=inactive,
                pinned_map=pinned_map,
                phys_tilts_deg=phys_deg,
                in_episode=ep,
                previous=prev_norm,
                lean_override=chosen_lean,
                tilts_override=chosen_tilts,
                active_rows_override=kept_rows,
            )
            if column_items_min_slack(kept_items, ih_y) < -OVERLAP_TOL_M:
                resolved = False
                # A1: only lean changed -> revert lean to prev_lean if that fits.
                if lean_changed and not tilt_changed_rows:
                    alt_items, _ = _build_col_items_from_spec(
                        out,
                        ci,
                        reserved_slots=des_reserved,
                        locked_slots=locked,
                        held_slots=held,
                        inactive_slots=inactive,
                        pinned_map=pinned_map,
                        phys_tilts_deg=phys_deg,
                        in_episode=ep,
                        previous=prev_norm,
                        lean_override=prev_lean,
                        tilts_override=chosen_tilts,
                        active_rows_override=kept_rows,
                    )
                    if column_items_min_slack(alt_items, ih_y) >= -OVERLAP_TOL_M:
                        chosen_lean = prev_lean
                        resolved = True
                # A2: Pareto DP over edited slots only, at des_lean.
                if not resolved and tilt_changed_rows:
                    dp_res = _dp_project_column_tilts(
                        out,
                        ci,
                        kept_rows,
                        tilt_changed_rows,
                        des_lean,
                        des_lean=des_lean,
                        prev_lean=prev_lean,
                        des_tilts=des_tilts,
                        prev_tilts=prev_tilts,
                        has_prev=(prev_norm is not None),
                        reserved_slots=des_reserved,
                        locked_slots=locked,
                        held_slots=held,
                        inactive_slots=inactive,
                        pinned_map=pinned_map,
                        phys_tilts_deg=phys_deg,
                        in_episode=ep,
                        previous=prev_norm,
                        inner_half_y=ih_y,
                    )
                    if dp_res is not None:
                        chosen_tilts = dp_res
                        resolved = True
                # A3: if lean also changed, retry edited slots at prev_lean.
                if not resolved and lean_changed:
                    dp_res = _dp_project_column_tilts(
                        out,
                        ci,
                        kept_rows,
                        tilt_changed_rows,
                        prev_lean,
                        des_lean=des_lean,
                        prev_lean=prev_lean,
                        des_tilts=des_tilts,
                        prev_tilts=prev_tilts,
                        has_prev=(prev_norm is not None),
                        reserved_slots=des_reserved,
                        locked_slots=locked,
                        held_slots=held,
                        inactive_slots=inactive,
                        pinned_map=pinned_map,
                        phys_tilts_deg=phys_deg,
                        in_episode=ep,
                        previous=prev_norm,
                        inner_half_y=ih_y,
                    )
                    if dp_res is not None:
                        chosen_lean = prev_lean
                        chosen_tilts = dp_res
                        resolved = True
                # A4: fallback DP over all editable kept_rows (e.g. previous=None or drifted physics).
                if not resolved:
                    cand_leans = [des_lean]
                    if prev_lean not in cand_leans:
                        cand_leans.append(prev_lean)
                    if 0 not in cand_leans:
                        cand_leans.append(0)
                    for cl in cand_leans:
                        dp_res = _dp_project_column_tilts(
                            out,
                            ci,
                            kept_rows,
                            set(kept_rows),
                            cl,
                            des_lean=des_lean,
                            prev_lean=prev_lean,
                            des_tilts=des_tilts,
                            prev_tilts=prev_tilts,
                            has_prev=(prev_norm is not None),
                            reserved_slots=des_reserved,
                            locked_slots=locked,
                            held_slots=held,
                            inactive_slots=inactive,
                            pinned_map=pinned_map,
                            phys_tilts_deg=phys_deg,
                            in_episode=ep,
                            previous=prev_norm,
                            inner_half_y=ih_y,
                        )
                        if dp_res is not None:
                            chosen_lean = cl
                            chosen_tilts = dp_res
                            resolved = True
                            break

                out["lean_cols"][ci] = int(chosen_lean)
                for r in kept_rows:
                    k = f"{ci},{r}"
                    t_v = chosen_tilts.get(r)
                    if t_v in ("mild", "fallen"):
                        out["tilted_slots"][k] = t_v
                    else:
                        out["tilted_slots"].pop(k, None)

            # Stage B: incrementally accept newly added rows in order with closest achievable tilt.
            cur_rows = list(kept_rows)
            cur_tilts = dict(chosen_tilts)
            for r in added_rows:
                k = f"{ci},{r}"
                want_t = des_tilts.get(r)
                if want_t == "fallen":
                    cands_t: tuple[str | None, ...] = ("fallen", "mild", None)
                elif want_t == "mild":
                    cands_t = ("mild", None)
                else:
                    cands_t = (None,)
                accepted = False
                for cand_t in cands_t:
                    trial_rows = sorted(cur_rows + [r])
                    trial_tilts = dict(cur_tilts)
                    trial_tilts[r] = cand_t
                    trial_items, _ = _build_col_items_from_spec(
                        out,
                        ci,
                        reserved_slots=des_reserved,
                        locked_slots=locked,
                        held_slots=held,
                        inactive_slots=inactive,
                        pinned_map=pinned_map,
                        phys_tilts_deg=phys_deg,
                        in_episode=ep,
                        previous=prev_norm,
                        lean_override=chosen_lean,
                        tilts_override=trial_tilts,
                        active_rows_override=trial_rows,
                    )
                    if column_items_min_slack(trial_items, ih_y) >= -OVERLAP_TOL_M:
                        cur_rows = trial_rows
                        cur_tilts[r] = cand_t
                        out["source_mask"][ci][r] = 1
                        if cand_t in ("mild", "fallen"):
                            out["tilted_slots"][k] = cand_t
                        else:
                            out["tilted_slots"].pop(k, None)
                        accepted = True
                        break
                if not accepted:
                    out["source_mask"][ci][r] = 0
                    out["tilted_slots"].pop(k, None)
                    any_mask_changed = True

        if ep or not any_mask_changed:
            break

    # Summarize any clamped columns compared to requested `des_norm`.
    clamped_cols: list[dict[str, Any]] = []
    notices: list[str] = []
    for ci in range(4):
        changed_slots: list[str] = []
        for ri in range(20):
            k = f"{ci},{ri}"
            if (
                out["source_mask"][ci][ri] != des_norm["source_mask"][ci][ri]
                or out["tilted_slots"].get(k) != des_norm["tilted_slots"].get(k)
            ):
                changed_slots.append(k)
        lean_clamped = out["lean_cols"][ci] != des_norm["lean_cols"][ci]
        if changed_slots or lean_clamped:
            if lean_clamped and not changed_slots:
                msg = f"C{ci + 1} spacing limit: kept lean {out['lean_cols'][ci] * 10:+d}°"
            elif len(changed_slots) == 1:
                msg = f"C{ci + 1} spacing limit: adjusted slot {changed_slots[0]} to nearest fit"
            else:
                msg = f"C{ci + 1} spacing limit: adjusted {len(changed_slots)} slots to nearest fit"
            clamped_cols.append(
                {
                    "column": ci,
                    "changed_slots": changed_slots,
                    "lean_clamped": lean_clamped,
                    "message": msg,
                }
            )
            notices.append(msg)

    return out, {
        "clamped": len(clamped_cols) > 0,
        "columns": clamped_cols,
        "notice": " | ".join(notices) if notices else None,
    }


def build_live_spacing_context(
    env: Any,
    *,
    snap: dict[str, Any] | None = None,
    spec: Any = None,
    committed_spec: Any = None,
    held_ids: set[int] | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build exact live physical spacing context from MuJoCo env (and optional inventory_snapshot)."""
    columns = env._source_columns()
    src_body = int(env._source_bin_body)
    source_y = float(env.model.body_pos[src_body, 1])
    floor_z = float(getattr(env, "SOURCE_FLOOR_TOP_Z", 0.756))
    ih_y = env_inner_half_y(env)

    if snap is not None:
        reserved = set(int(s) for s in (snap.get("prefill_ids") or ()))
        locked = set(int(s) for s in (snap.get("locked_slots") or ()))
        held_all = set(int(s) for s in (snap.get("held_slots") or ()))
        inactive = set(int(s) for s in (snap.get("inactive_slots") or ()))
        held_in_src = held_all - locked - reserved
    else:
        active = env._active
        prefilled = set(int(i) for i in (getattr(env, "_prefilled", ()) or ()))
        held_body_set = set(int(i) for i in (held_ids or ()))
        reserved = set()
        locked = set()
        inactive = set()
        held_in_src = set()
        for ci, col in enumerate(columns):
            for ri, raw_idx in enumerate(col):
                idx = int(raw_idx)
                sid = ci * 20 + ri
                if idx in prefilled:
                    reserved.add(sid)
                elif not bool(active[idx]):
                    inactive.add(sid)
                elif not bool(env._cookie_inside_source(idx)):
                    locked.add(sid)
                elif idx in held_body_set:
                    held_in_src.add(sid)

    def _field(obj: Any, name: str, default: Any) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    pending_added: set[int] = set()
    pending_lean_cols: set[int] = set()
    pending_tilt_keys: set[str] = set()
    if committed_spec is not None and spec is not None and committed_spec is not spec:
        spec_mask = _field(spec, "source_mask", None)
        comm_mask = _field(committed_spec, "source_mask", None)
        if (
            isinstance(spec_mask, (list, tuple))
            and isinstance(comm_mask, (list, tuple))
            and len(spec_mask) >= 4
            and len(comm_mask) >= 4
        ):
            for ci in range(4):
                if len(spec_mask[ci]) >= 20 and len(comm_mask[ci]) >= 20:
                    for ri in range(20):
                        if bool(spec_mask[ci][ri]) and not bool(comm_mask[ci][ri]):
                            pending_added.add(ci * 20 + ri)
        inactive -= pending_added
        spec_lean = _field(spec, "lean_cols", [0, 0, 0, 0])
        comm_lean = _field(committed_spec, "lean_cols", [0, 0, 0, 0])
        for ci in range(min(4, len(spec_lean), len(comm_lean))):
            if int(spec_lean[ci]) != int(comm_lean[ci]):
                pending_lean_cols.add(ci)
        spec_tilts = _field(spec, "tilted_slots", {}) or {}
        comm_tilts = _field(committed_spec, "tilted_slots", {}) or {}
        if isinstance(spec_tilts, dict) and isinstance(comm_tilts, dict):
            for k in set(spec_tilts.keys()) | set(comm_tilts.keys()):
                if spec_tilts.get(k) != comm_tilts.get(k):
                    pending_tilt_keys.add(str(k))

    pinned: dict[str, list[float]] = {}
    phys_tilts_deg: dict[str, float] = {}
    lean_cols = _field(spec, "lean_cols", [0, 0, 0, 0])
    tilted_slots = _field(spec, "tilted_slots", {}) or {}

    for ci, col in enumerate(columns):
        base_deg = 10.0 * float(int(lean_cols[ci])) if ci < len(lean_cols) else 0.0
        for ri, raw_idx in enumerate(col):
            sid = ci * 20 + ri
            if sid in reserved or sid in locked or sid in inactive:
                continue
            idx = int(raw_idx)
            if not bool(env._active[idx]) or not bool(env._cookie_inside_source(idx)):
                continue
            key = f"{ci},{ri}"
            pos, quat = _read_cookie_pose_from_env(env, idx)
            t_deg, _ = extract_tilt_yaw_deg(quat)
            if sid in held_in_src:
                pinned[key] = [
                    round(float(pos[1]) - source_y, 6),
                    round(float(t_deg), 2),
                    round(float(pos[2]) - floor_z, 6),
                ]
            else:
                if ci in pending_lean_cols or key in pending_tilt_keys or sid in pending_added:
                    continue
                spec_t = tilted_slots.get(key) if isinstance(tilted_slots, dict) else None
                nom_deg = _tilt_label_to_deg(spec_t, int(lean_cols[ci]) if ci < len(lean_cols) else 0)
                if spec_t is None and _circ_deg_dist(t_deg, nom_deg) >= 12.0:
                    phys_tilts_deg[key] = round(float(t_deg), 2)

    return {
        "inner_half_y": ih_y,
        "in_episode": True,
        "reserved_slots": sorted(reserved),
        "locked_slots": sorted(locked),
        "held_slots": sorted(held_in_src),
        "inactive_slots": sorted(inactive),
        "pending_added_slots": sorted(pending_added),
        "pinned": pinned,
        "physical_tilts_deg": phys_tilts_deg,
    }


def build_ui_spacing_context(
    env: Any,
    *,
    in_episode: bool,
    snap: dict[str, Any] | None = None,
    spec: Any = None,
    committed_spec: Any = None,
) -> dict[str, Any]:
    """Return compact JSON-serializable UI spacing context (inner_half_y + live pinned/physical tilts)."""
    ih_y = float(env_inner_half_y(env))
    if not in_episode or env is None:
        return {"inner_half_y": ih_y, "pinned": {}, "physical_tilts_deg": {}, "pending_added_slots": []}
    ctx = build_live_spacing_context(env, snap=snap, spec=spec, committed_spec=committed_spec)
    return {
        "inner_half_y": ih_y,
        "pinned": ctx["pinned"],
        "physical_tilts_deg": ctx["physical_tilts_deg"],
        "pending_added_slots": ctx.get("pending_added_slots", []),
    }
