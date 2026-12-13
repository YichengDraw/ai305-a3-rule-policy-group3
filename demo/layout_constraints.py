"""Editor geometry in metres, matching static/layout_constraints.js.

No policy inputs or scene state are changed here. Supply the session's
_ik_box_error callback on commit for the original MuJoCo residual check.
"""

from __future__ import annotations

from functools import lru_cache
from math import acos, atan2, cos, floor, hypot, isfinite, pi, sin, sqrt

_DEFAULT = {
    "source_x": 0.155,
    "source_y": 0.315,
    "target_x": 0.095,
    "target_y": 0.100,
    "target_yaw_deg": 0.0,
    "spare_x": 0.070,
    "spare_y": 0.045,
    "spare_yaw_deg": 0.0,
}


def _names(spec):
    if spec.get("mode") in ("two-boxes", "two-boxes-20"):
        return ("source", "target", "spare")
    return ("source", "target")


def _js_round(x):
    # Match ES6 Math.round for finite doubles, including 0.5 - 2**-54 -> 0.
    return 0 if -0.5 <= x < 0.5 else floor(x + 0.5)


def _bound(key, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v):
        v = _DEFAULT[key]
    if key.endswith("_deg"):
        return _js_round(10 * max(-85.0, min(85.0, v))) / 10.0
    src = key.startswith("source")
    if key.endswith("_x"):
        lo, hi = (0.105, 0.220) if src else (-0.045, 0.155)
    else:
        lo, hi = (0.270, 0.360) if src else (0.005, 0.185)
    # Match Math.round, including negative numbers at half steps.
    return _js_round(10000 * max(lo, min(hi, v))) / 10000.0


def half_size(spec, key):
    """Outer dimensions including the 6 mm overhang of each wall."""
    if key == "source":
        return 0.1246, 0.10708333333333334
    heights = {"2x5-sparse": 0.046, "2x10": 0.05683333333333333, "2x10-sparse": 0.076}
    return 0.069, heights.get(spec.get("mode"), 0.041) if key == "target" else 0.041


def _norm2(a, b):
    return sqrt(a * a + b * b)


def _sincos_deg(deg):
    """Deterministic IEEE-754 sin/cos in degrees matching JS bit-for-bit on [-90, 90]."""
    if deg == 0.0:
        return 0.0, 1.0
    neg = deg < 0.0
    a = -deg if neg else deg
    swap = a > 45.0
    if swap:
        a = 90.0 - a
    x = a * (pi / 180.0)
    x2 = x * x
    s = x * (
        1.0
        + x2 * (
            -1.0 / 6.0
            + x2 * (
                1.0 / 120.0
                + x2 * (
                    -1.0 / 5040.0
                    + x2 * (
                        1.0 / 362880.0
                        + x2 * (
                            -1.0 / 39916800.0
                            + x2 * (
                                1.0 / 6227020800.0
                                + x2 * (-1.0 / 1307674368000.0 + x2 / 355687428096000.0)
                            )
                        )
                    )
                )
            )
        )
    )
    c = 1.0 + x2 * (
        -0.5
        + x2 * (
            1.0 / 24.0
            + x2 * (
                -1.0 / 720.0
                + x2 * (
                    1.0 / 40320.0
                    + x2 * (
                        -1.0 / 3628800.0
                        + x2 * (
                            1.0 / 479001600.0
                            + x2 * (-1.0 / 87178291200.0 + x2 / 20922789888000.0)
                        )
                    )
                )
            )
        )
    )
    if swap:
        s, c = c, s
    if neg:
        s = -s
    return s, c


def _box(spec, key):
    t, c = _sincos_deg(0.0 if key == "source" else spec[key + "_yaw_deg"])
    return spec[key + "_x"], spec[key + "_y"], *half_size(spec, key), ((c, t), (-t, c))


def _extent(box, u, v):
    c, t = box[4][0]
    return box[2] * abs(c * u + t * v) + box[3] * abs(c * v - t * u)


def _separated(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return any(
        abs(dx * u + dy * v) >= _extent(a, u, v) + _extent(b, u, v) + 0.002 - 1e-12 for u, v in a[4] + b[4]
    )


_UPPER, _FORE = 0.270, 0.2505
_FOLDED = sqrt(_UPPER**2 + _FORE**2 + 2 * _UPPER * _FORE * cos(1.919))
_PITCH, _LO, _HI = sin(0.698), sin(1.57), sin(1.30)
_CLO, _CHI = cos(1.57), cos(1.30)


def _reachable_point(x, y, z, c, s):
    """Intersect shoulder and wrist limits on the elbow swivel circle."""
    r, m = hypot(x, y, z), hypot(x, y)
    # The wrist centre moves as both the position and rotation residuals
    # vary. These effective slacks were calibrated on the 7-DoF model.
    if (
        r > _UPPER + _FORE + 0.0095
        or r < _FOLDED - 0.0097
        or hypot(hypot(x, z) - _UPPER, max(0.0, -y)) > _FORE + 0.009
    ):
        return False
    along = min(1.0, max(-1.0, (r * r + _FORE**2 - (_UPPER + 0.009) ** 2) / (2 * _FORE * r)))
    side = sqrt(1 - along * along)
    cuts = []
    for i, j, k, h in (
        (0, 1, 0, y / _FORE),
        (s, -c, 0, _PITCH),
        (-s, c, 0, _PITCH),
        (-_CHI * c, -_CHI * s, _HI, 0),
        (_CLO * c, _CLO * s, _LO, 0),
    ):
        f = h - along * (i * x + j * y + k * z) / r + 0.0085 / 0.25
        g = side * (-i * y + j * x) / m
        p = side * (-(i * x + j * y) * z / m + k * m) / r
        scale = hypot(g, p)
        if f >= scale:
            continue
        if f < -scale:
            return False
        center, width = atan2(p, g), acos(min(1.0, max(-1.0, f / scale)))
        cuts.append((g, p, f, center + width, center - width))
    if not cuts:
        return True
    # If closed arcs intersect, at least one endpoint survives every cut.
    for row in cuts:
        for a in row[3:]:
            u, v = cos(a), sin(a)
            if all(g * u + p * v <= f + 1e-9 for g, p, f, _, _ in cuts):
                return True
    return False


def reachable(x, y, yaw):
    """Fast screen for the same two columns and two heights as _ik_box_error."""
    a = yaw * (pi / 180.0)
    c, s = cos(a), sin(a)
    return all(
        _reachable_point(x + t * c + 0.35, y + t * s - 0.191, z + 0.2265 - 1.1, c, s)
        for t in (-0.028, 0.028)
        for z in (0.848, 0.766)
    )


def _legal(spec, key, others, check=reachable):
    b = _box(spec, key)
    return all(_separated(b, o) for o in others) and (
        key == "source" or check(b[0], b[1], spec[key + "_yaw_deg"])
    )


def _exact(ik, x, y, yaw):
    pe, re = ik(x, y, yaw)
    return pe <= 2.5 and re <= 3.0


def _separated_all(spec):
    checked = []
    for k in _names(spec):
        for suffix in ("_x", "_y") if k == "source" else ("_x", "_y", "_yaw_deg"):
            v = spec.get(k + suffix)
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not isfinite(v)
                or abs(_bound(k + suffix, v) - v) > 1e-10
            ):
                return False
        b = _box(spec, k)
        if not all(_separated(b, o) for o in checked):
            return False
        checked.append(b)
    return True


def valid(spec, ik=None):
    """Check geometry and the requested reach test. A supplied IK is authoritative."""
    checked = []
    check = reachable if ik is None else lambda x, y, a: _exact(ik, x, y, a)
    for k in _names(spec):
        for suffix in ("_x", "_y") if k == "source" else ("_x", "_y", "_yaw_deg"):
            v = spec.get(k + suffix)
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not isfinite(v)
                or abs(_bound(k + suffix, v) - v) > 1e-10
            ):
                return False
        if not _legal(spec, k, checked, check):
            return False
        checked.append(_box(spec, k))
    return True


_FAN_DEG = (8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0, 80.0, 86.0)
_ROT_RADII_COARSE = (0.0003, 0.0008, 0.0018, 0.0036, 0.0070, 0.0120, 0.0200)
_ROT_RADII_FINE = (0.0002, 0.0006, 0.0014, 0.0024)
_RECOVER_RADII = (0.0004, 0.0012, 0.0030, 0.0070, 0.0150)
_TAN_C, _TAN_S = 0.9807852804032304, 0.19509032201612825
_RING_D4 = sqrt(0.5)
_RING_C8 = sqrt(0.5 + 0.5 * _RING_D4)
_RING_S8 = sqrt(0.5 - 0.5 * _RING_D4)
_RING_DIRS = (
    (_RING_C8, _RING_S8),
    (_RING_D4, _RING_D4),
    (_RING_S8, _RING_C8),
    (-_RING_S8, _RING_C8),
    (-_RING_D4, _RING_D4),
    (-_RING_C8, _RING_S8),
    (-_RING_C8, -_RING_S8),
    (-_RING_D4, -_RING_D4),
    (-_RING_S8, -_RING_C8),
    (_RING_S8, -_RING_C8),
    (_RING_D4, -_RING_D4),
    (_RING_C8, -_RING_S8),
)


def _mtv(b, o):
    """Minimum SAT axis (nu, nv, need) separating `b` from `o`, or None if separated."""
    dx, dy = b[0] - o[0], b[1] - o[1]
    best_need = 1e9
    best_u, best_v = 0.0, 0.0
    for u, v in b[4] + o[4]:
        proj = dx * u + dy * v
        lim = _extent(b, u, v) + _extent(o, u, v) + 0.002
        if abs(proj) >= lim - 1e-12:
            return None
        need = lim - abs(proj)
        if need < best_need - 1e-12:
            best_need = need
            if proj < 0.0:
                best_u, best_v = -u, -v
            else:
                best_u, best_v = u, v
    return best_u, best_v, best_need


def _grazing_normal(b, o):
    """Outward normal when separated `b` sits within 0.1 mm of `o` on a diagonal axis."""
    dx, dy = b[0] - o[0], b[1] - o[1]
    best_gap = -1e9
    best_u, best_v = 0.0, 0.0
    for u, v in b[4] + o[4]:
        proj = dx * u + dy * v
        gap = abs(proj) - (_extent(b, u, v) + _extent(o, u, v) + 0.002)
        if gap > best_gap + 1e-12:
            best_gap = gap
            if proj < 0.0:
                best_u, best_v = -u, -v
            else:
                best_u, best_v = u, v
    if -1e-12 <= best_gap < 0.0001 and best_u != 0.0 and best_v != 0.0:
        return best_u, best_v
    return None


def _push_off_obstacles(spec, k, others, ox, oy, max_rad):
    """Push box `k` minimally off overlapping obstacle(s); return (px, py, normals) or None."""
    x, y = k + "_x", k + "_y"
    spec[x], spec[y] = ox, oy
    cx, cy = ox, oy
    normals = []
    for _ in range(3):
        b = _box(spec, k)
        worst = None
        for o in others:
            m = _mtv(b, o)
            if m is not None and (worst is None or m[2] > worst[0][2] + 1e-12):
                worst = (m, o)
        if worst is None:
            return cx, cy, normals
        (nu, nv, need), obs = worst
        if _norm2(cx + need * nu - ox, cy + need * nv - oy) > max_rad + 0.0002:
            spec[x], spec[y] = ox, oy
            return None
        pushed = False
        for extra in (0.0, 0.0001, 0.0002):
            d = need + extra
            nx, ny = _bound(x, cx + d * nu), _bound(y, cy + d * nv)
            if nx == cx and ny == cy:
                continue
            spec[x], spec[y] = nx, ny
            if _separated(_box(spec, k), obs):
                cx, cy = nx, ny
                if all(nu * du + nv * dv < 0.999 for du, dv in normals):
                    normals.append((nu, nv))
                pushed = True
                break
        if not pushed:
            spec[x], spec[y] = ox, oy
            return None
    b = _box(spec, k)
    if all(_separated(b, o) for o in others):
        return cx, cy, normals
    spec[x], spec[y] = ox, oy
    return None


def _yield_for_rot(spec, k, others, ox, oy, radii, budget=None):
    """Find the nearest legal (x, y) off a blocking wall or reach boundary."""
    x, y = k + "_x", k + "_y"
    max_rad = radii[-1]

    def in_budget(cx, cy):
        if budget is None:
            return True
        ix = _js_round((cx - budget[0]) * 10000.0)
        iy = _js_round((cy - budget[1]) * 10000.0)
        return ix * ix + iy * iy <= budget[2]

    found, best_d, best_x, best_y = False, 1e9, ox, oy
    wall_rays = []
    px, py = ox, oy
    pushed = _push_off_obstacles(spec, k, others, ox, oy, max_rad) if others else (ox, oy, [])
    if pushed is not None:
        px, py, normals = pushed
        if normals:
            push_d = _norm2(px - ox, py - oy)
            spec[x], spec[y] = px, py
            if push_d <= max_rad + 1e-9 and in_budget(px, py) and _legal(spec, k, others):
                if len(normals) == 1 and (normals[0][0] == 0.0 or normals[0][1] == 0.0):
                    return True
                found, best_d, best_x, best_y = True, push_d, px, py
        else:
            b0 = _box(spec, k)
            for o in others:
                gn = _grazing_normal(b0, o)
                if gn is not None and all(gn[0] * du + gn[1] * dv < 0.999 for du, dv in normals):
                    normals.append(gn)
        for nu, nv in normals:
            diag = nu != 0.0 and nv != 0.0
            ox_n, oy_n = (0.0001 * nu, 0.0001 * nv) if diag else (0.0, 0.0)
            wall_rays.append((-nv, nu, ox_n, oy_n))
            wall_rays.append((nv, -nu, ox_n, oy_n))
            wall_rays.append((_TAN_C * (-nv) + _TAN_S * nu, _TAN_C * nu + _TAN_S * nv, 0.0, 0.0))
            wall_rays.append((_TAN_C * nv + _TAN_S * nu, _TAN_C * (-nu) + _TAN_S * nv, 0.0, 0.0))

    spec[x], spec[y] = ox, oy
    dirs = [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)]
    for b in [_box(spec, k), *others]:
        if b[4][0][1] != 0.0:
            for u, v in b[4]:
                if all(u * du + v * dv < 0.999 for du, dv in dirs):
                    dirs.append((u, v))
                if all(-u * du - v * dv < 0.999 for du, dv in dirs):
                    dirs.append((-u, -v))
    for u, v in _RING_DIRS:
        if all(u * du + v * dv < 0.999 for du, dv in dirs):
            dirs.append((u, v))

    def try_ray(sx, sy, u, v, off_x, off_y, probe, check_mid):
        nonlocal found, best_d, best_x, best_y
        nx, ny = _bound(x, sx + probe * u + off_x), _bound(y, sy + probe * v + off_y)
        if (nx == ox and ny == oy) or (off_x == 0.0 and off_y == 0.0 and nx == sx and ny == sy):
            return
        if check_mid and probe > 0.005 and others:
            half = 0.5 * probe
            spec[x], spec[y] = _bound(x, sx + half * u + off_x), _bound(y, sy + half * v + off_y)
            mb = _box(spec, k)
            if not all(_separated(mb, o) for o in others):
                return
        spec[x], spec[y] = nx, ny
        if not _legal(spec, k, others):
            return
        use_b = in_budget(nx, ny)
        lo, hi = 0.0, probe
        bx, by = nx, ny
        for _ in range(8):
            if hi - lo <= 0.0001:
                break
            mid = (lo + hi) / 2.0
            tx, ty = _bound(x, sx + mid * u + off_x), _bound(y, sy + mid * v + off_y)
            spec[x], spec[y] = tx, ty
            if _legal(spec, k, others) and (not use_b or in_budget(tx, ty)):
                bx, by, hi = tx, ty, mid
            else:
                lo = mid
        if not use_b and not in_budget(bx, by):
            return
        d = _norm2(bx - ox, by - oy)
        if d <= max_rad + 1e-9 and (not found or d < best_d - 1e-10):
            found, best_d, best_x, best_y = True, d, bx, by

    for rad in radii:
        for u, v, off_x, off_y in wall_rays:
            probe = min(rad, best_d + 0.0001) if found else rad
            try_ray(px, py, u, v, off_x, off_y, probe, True)
            if found and best_d <= 0.000101:
                break
        if not (found and best_d <= 0.000101):
            for u, v in dirs:
                probe = min(rad, best_d + 0.0001) if found else rad
                if budget is not None and ox == budget[0] and oy == budget[1] and probe > budget[3]:
                    probe = budget[3]
                try_ray(ox, oy, u, v, 0.0, 0.0, probe, False)
                if found and best_d <= 0.000101:
                    break
        if found and best_d <= rad + 1e-9:
            break
    if found:
        spec[x], spec[y] = best_x, best_y
        return True
    spec[x], spec[y] = ox, oy
    return False


def _move(spec, want, k, rotate):
    others = [_box(spec, other) for other in _names(spec) if other != k]
    if rotate:
        a = k + "_yaw_deg"
        x, y = k + "_x", k + "_y"
        start_x, start_y, start_a = spec[x], spec[y], spec[a]
        step, fine = 1.0, 0
        while spec[a] != want[a]:
            prev_a, ox, oy = spec[a], spec[x], spec[y]
            spec[a] = _bound(a, prev_a + max(-step, min(step, want[a] - prev_a)))
            if not _legal(spec, k, others):
                lim_u = 12 * _js_round(abs(spec[a] - start_a) * 10.0) + 49
                budget = (start_x, start_y, lim_u * lim_u, lim_u / 10000.0)
                if not _yield_for_rot(
                    spec,
                    k,
                    others,
                    ox,
                    oy,
                    _ROT_RADII_COARSE if step >= 1.0 else _ROT_RADII_FINE,
                    budget,
                ):
                    spec[a], spec[x], spec[y] = prev_a, ox, oy
                    if step < 1.0:
                        break
                    step, fine = 0.1, 0
                    continue
            if step < 1.0:
                fine += 1
                if fine >= 10:
                    step, fine = 1.0, 0
        return
    x, y = k + "_x", k + "_y"
    dirs = [(1.0, 0.0), (0.0, 1.0)]
    for b in [_box(spec, k), *others]:
        if b[4][0][1] != 0.0:
            dirs.extend(b[4])
    step = 0.005
    max_failed = 0.0
    while spec[x] != want[x] or spec[y] != want[y]:
        ox, oy = spec[x], spec[y]
        dx, dy = want[x] - ox, want[y] - oy
        distance = _norm2(dx, dy)
        eff = min(step, distance)
        bx, by, best = ox, oy, distance

        def try_point(tx, ty):
            nonlocal bx, by, best
            spec[x], spec[y] = tx, ty
            d = _norm2(want[x] - tx, want[y] - ty)
            if d < best - 1e-10 and _legal(spec, k, others):
                bx, by, best = tx, ty, d
                return True
            return False

        def try_rot(deg, sign, lim, ox=ox, oy=oy, dx=dx, dy=dy, distance=distance):
            nonlocal bx, by, best
            s0, c_th = _sincos_deg(deg)
            s_th = -s0 if sign < 0.0 else s0
            ux = (dx * c_th - dy * s_th) / distance
            uy = (dy * c_th + dx * s_th) / distance
            proj = distance * c_th
            if proj <= 0.0:
                return False
            step_len = min(proj, lim)
            tx, ty = _bound(x, ox + step_len * ux), _bound(y, oy + step_len * uy)
            d = _norm2(want[x] - tx, want[y] - ty)
            if d >= distance - 1e-10:
                return False
            spec[x], spec[y] = tx, ty
            if not _legal(spec, k, others):
                return False
            if d < best - 1e-10:
                bx, by, best = tx, ty, d
            return True

        def sweep_fan(lim):
            for sign in (-1.0, 1.0):
                prev_deg = 0.0
                for deg in _FAN_DEG:
                    if try_rot(deg, sign, lim):
                        lo_d, hi_d = prev_deg, deg
                        for _ in range(3):
                            mid = (lo_d + hi_d) / 2.0
                            if try_rot(mid, sign, lim):
                                hi_d = mid
                            else:
                                lo_d = mid
                        break
                    prev_deg = deg

        scale = min(1.0, step / (distance or 1.0))
        if not try_point(_bound(x, ox + scale * dx), _bound(y, oy + scale * dy)):
            for u, v in dirs:
                dot = u * dx + v * dy
                st = max(-step, min(step, dot))
                if st != 0.0:
                    try_point(_bound(x, ox + st * u), _bound(y, oy + st * v))
            if best > distance - eff * 0.4 and distance > 0.00015:
                sweep_fan(eff)
                if best >= distance:
                    max_failed = max(max_failed, eff)
            if best >= distance and step <= 0.0001 and distance > 0.00015:
                for lim in (0.0005, 0.0015):
                    cap = min(lim, distance)
                    if cap > max_failed:
                        sweep_fan(lim)
                        max_failed = max(max_failed, cap)
                        if best < distance:
                            break
        spec[x], spec[y] = bx, by
        if best >= distance:
            if eff <= 0.0001:
                break
            step = max(0.0001, eff / 2.0)
        else:
            max_failed = 0.0
            step = min(0.005, max(step * 2.0, _norm2(bx - ox, by - oy)))


def _anchors(spec):
    s = dict(spec)
    if "spare" in _names(s):
        if s["target_y"] < s["spare_y"]:
            s.update(
                target_x=0.04, target_y=0.03, target_yaw_deg=0.0,
                spare_x=0.05, spare_y=0.115, spare_yaw_deg=0.0,
            )
        else:
            s.update(
                target_x=0.05, target_y=0.115, target_yaw_deg=0.0,
                spare_x=0.04, spare_y=0.03, spare_yaw_deg=0.0,
            )
    else:
        s.update(target_x=0.05, target_y=0.080, target_yaw_deg=0.0)
    return s


def _resume(previous, want, ik=None):
    if not previous or previous.get("mode") != want.get("mode") or not valid(previous, ik):
        return None
    s = dict(want)
    s.update({k: _bound(k, previous.get(k)) for k in _DEFAULT})
    return s if valid(s, ik) else None


def _recover_borderline(previous, want, key):
    if not previous or previous.get("mode") != want.get("mode") or not _separated_all(previous):
        return None
    s = dict(want)
    s.update({k: _bound(k, previous.get(k)) for k in _DEFAULT})
    active = _names(s)
    name, _, _ = str(key).partition("_")
    order = [k for k in active if k != "source"]
    if name in order:
        order.remove(name)
        order.insert(0, name)
    for k in order:
        others = [_box(s, other) for other in active if other != k]
        if not _legal(s, k, others) and not _yield_for_rot(
            s, k, others, s[k + "_x"], s[k + "_y"], _RECOVER_RADII
        ):
            return None
    return s if valid(s) else None


def _project(previous, want, key):
    if key == "all" and valid(want):
        return want
    s = _resume(previous, want)
    if s is None:
        s = _recover_borderline(previous, want, key)
    if s is None:
        s = _anchors(want)
        key = "all"
    if key == "all":
        active = _names(s)
        for _ in range(2):
            changed = False
            pending = False
            for k in active:
                ox, oy = s[k + "_x"], s[k + "_y"]
                _move(s, want, k, False)
                if k != "source":
                    oa = s[k + "_yaw_deg"]
                    _move(s, want, k, True)
                    if s[k + "_yaw_deg"] != oa and (s[k + "_x"] != want[k + "_x"] or s[k + "_y"] != want[k + "_y"]):
                        _move(s, want, k, False)
                    if s[k + "_yaw_deg"] != oa:
                        changed = True
                    if s[k + "_yaw_deg"] != want[k + "_yaw_deg"]:
                        pending = True
                if s[k + "_x"] != ox or s[k + "_y"] != oy:
                    changed = True
                if s[k + "_x"] != want[k + "_x"] or s[k + "_y"] != want[k + "_y"]:
                    pending = True
            if not changed or not pending:
                break
    else:
        name, _, kind = str(key).partition("_")
        if name in _names(s) and (kind == "pos" or (kind == "rot" and name != "source")):
            _move(s, want, name, kind == "rot")
    return s


def _ik_escape_dirs(spec, k, previous):
    x, y, a = spec[k + "_x"], spec[k + "_y"], spec[k + "_yaw_deg"] * (pi / 180.0)
    c, s = cos(a), sin(a)
    min_r, max_r, min_y = 1e9, 0.0, 1e9
    for t in (-0.028, 0.028):
        wx, wy = x + t * c + 0.35, y + t * s - 0.191
        if wy < min_y:
            min_y = wy
        for z in (0.848, 0.766):
            r = hypot(wx, wy, z + 0.2265 - 1.1)
            if r < min_r:
                min_r = r
            if r > max_r:
                max_r = r
    raw = []
    rx, ry = x + 0.35, y - 0.191
    if min_r < _FOLDED + 0.015:
        raw.append((rx, ry))
    if max_r > _UPPER + _FORE - 0.015:
        raw.append((-rx, -ry))
    if min_y < -0.12:
        raw.append((0.0, 1.0))
    raw.append((0.04 - x, 0.10 - y))
    if previous and previous.get("mode") == spec.get("mode"):
        px, py = _bound(k + "_x", previous.get(k + "_x")), _bound(k + "_y", previous.get(k + "_y"))
        if 0.0005 < hypot(px - x, py - y) <= 0.025:
            raw.append((px - x, py - y))
    raw.extend((
        (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
        (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
    ))
    dirs = []
    for ux, uy in raw:
        n = hypot(ux, uy)
        if n < 1e-9:
            continue
        ux, uy = ux / n, uy / n
        if all(ux * vx + uy * vy < 0.965 for vx, vy in dirs):
            dirs.append((ux, uy))
    return dirs


def _backoff_yaw(spec, k, others, previous, check):
    if not previous or previous.get("mode") != spec.get("mode"):
        return False
    a_k = k + "_yaw_deg"
    oa = spec[a_k]
    pa = _bound(a_k, previous.get(a_k))
    span = abs(pa - oa)
    if span <= 0.05:
        return False
    sgn = 1.0 if pa > oa else -1.0
    for da in (1.0, 2.5, 5.0, 10.0):
        d_try = min(span, da)
        spec[a_k] = _bound(a_k, oa + sgn * d_try)
        if _legal(spec, k, others, check):
            lo, hi = 0.0, d_try
            best_a = spec[a_k]
            for _ in range(4):
                mid = (lo + hi) / 2.0
                spec[a_k] = _bound(a_k, oa + sgn * mid)
                if _legal(spec, k, others, check):
                    best_a, hi = spec[a_k], mid
                else:
                    lo = mid
            spec[a_k] = best_a
            return True
        if d_try >= span:
            break
    spec[a_k] = oa
    return False


def _retract_box_ik(spec, k, others, previous, solve):
    x_k, y_k, a_k = k + "_x", k + "_y", k + "_yaw_deg"
    ox, oy, oa = spec[x_k], spec[y_k], spec[a_k]
    check = lambda x, y, a: reachable(x, y, a) and _exact(solve, x, y, a)
    tried_yaw = False
    if previous and previous.get("mode") == spec.get("mode"):
        px, py = _bound(x_k, previous.get(x_k)), _bound(y_k, previous.get(y_k))
        if hypot(px - ox, py - oy) <= 0.0005:
            tried_yaw = True
            if _backoff_yaw(spec, k, others, previous, check):
                return True
    dirs = _ik_escape_dirs(spec, k, previous)
    for rad in (0.002, 0.005, 0.010, 0.018):
        for ux, uy in dirs:
            nx, ny = _bound(x_k, ox + rad * ux), _bound(y_k, oy + rad * uy)
            if nx == ox and ny == oy:
                continue
            spec[x_k], spec[y_k] = nx, ny
            if not all(_separated(_box(spec, k), o) for o in others):
                continue
            if check(nx, ny, oa):
                lo, hi = 0.0, rad
                best_x, best_y = nx, ny
                for _ in range(5):
                    mid = (lo + hi) / 2.0
                    tx, ty = _bound(x_k, ox + mid * ux), _bound(y_k, oy + mid * uy)
                    spec[x_k], spec[y_k] = tx, ty
                    if all(_separated(_box(spec, k), o) for o in others) and check(tx, ty, oa):
                        best_x, best_y, hi = tx, ty, mid
                    else:
                        lo = mid
                spec[x_k], spec[y_k] = best_x, best_y
                return True
    spec[x_k], spec[y_k] = ox, oy
    if not tried_yaw and _backoff_yaw(spec, k, others, previous, check):
        return True
    spec[x_k], spec[y_k], spec[a_k] = ox, oy, oa
    return False


def project(previous, desired, key="all", ik=None):
    """Project a full scene or a single drag, preserving non-pose fields.

    Pass a calibrated session's _ik_box_error on final commit. Normally this
    costs exactly one solve per active target, with no sweep of the X axis.
    """
    want = {**(previous or {}), **desired}
    want.update({k: _bound(k, want.get(k)) for k in _DEFAULT})
    if ik is None:
        return _project(previous, want, key)
    # Scope the cache to one edit. Repeated trial checks need only re-solve
    # the moving target, and a live simulation may change between edits.
    solve = lru_cache(maxsize=128)(ik)
    if key == "all" and valid(want, solve):
        return want
    result = _project(previous, want, key)
    if valid(result, solve):
        return result

    # Retract only the failing box locally near result before falling back to
    # chord bisection, avoiding large snap-backs across concave limits or boxes.
    cand = dict(result)
    ok = True
    for k in _names(cand):
        if k == "source":
            continue
        if _exact(solve, cand[k + "_x"], cand[k + "_y"], cand[k + "_yaw_deg"]):
            continue
        others = [_box(cand, o) for o in _names(cand) if o != k]
        if not _retract_box_ik(cand, k, others, previous, solve):
            ok = False
            break
    if ok and valid(cand, solve):
        return cand

    # Preserve the closest verified pose if numerical IK disagrees at a limit.
    start = _resume(previous, result, solve) or _anchors(result)
    lo, hi = 0.0, 1.0
    best = start
    for _ in range(10):
        t = (lo + hi) / 2.0
        trial = dict(result)
        trial.update({k: _bound(k, start[k] + t * (result[k] - start[k])) for k in _DEFAULT})
        if valid(trial, solve):
            best, lo = trial, t
        else:
            hi = t
    return best
