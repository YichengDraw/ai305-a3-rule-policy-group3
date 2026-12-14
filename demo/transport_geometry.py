"""Pure 7-DoF arm kinematics and transport-pose geometry helpers.

Uses ONLY published A3 URDF link lengths, axes, joint limits, and public
quaternions/positions (zero Torch, zero vision, zero simulator access).
"""
from __future__ import annotations

import math

import numpy as np

from native_nn.v27_fast_actor import (
    _FK_HOME,
    _FK_SHOULDER,
    _FK_TOOL_OFFSET,
    _PAD_OFFSET,
    _arm_fk_np,
    _qconj_np,
    _qmul_np,
    _qnorm_np,
    _qrot_np,
    _requires_negative_elbow_np,
    _rot_z_row_np,
)

# Published A3 left-arm link lengths and joint stops (matching PublicArmFK).
_ARM_UPPER = 0.2700
_ARM_FORE = 0.2505
_ARM_EXT = _ARM_UPPER + _ARM_FORE
_ARM_FOLDED = math.sqrt(_ARM_UPPER**2 + _ARM_FORE**2 + 2.0 * _ARM_UPPER * _ARM_FORE * math.cos(1.919))
_ARM_POS_FOLDED = math.sqrt(_ARM_UPPER**2 + _ARM_FORE**2 + 2.0 * _ARM_UPPER * _ARM_FORE * math.cos(1.047))
_ARM_R_MIN = _ARM_FOLDED
_ARM_R_MAX = _ARM_EXT
_ARM_J5_LIMIT = 3.14
_ARM_SIN_J6 = math.sin(0.698)
_ARM_SIN_J7_LO, _ARM_COS_J7_LO = math.sin(1.57), math.cos(1.57)
_ARM_SIN_J7_HI, _ARM_COS_J7_HI = math.sin(1.30), math.cos(1.30)
_CANONICAL_Q = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
_FLIP_Z_Q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
_SWIVEL_GRID = tuple(
    (a, math.cos(a), math.sin(a))
    for a in (2.0 * math.pi * k / 36.0 for k in range(36))
)
_SWIVEL_ANGLES = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False, dtype=np.float64)
_SWIVEL_COS = np.cos(_SWIVEL_ANGLES)[:, None]
_SWIVEL_SIN = np.sin(_SWIVEL_ANGLES)[:, None]


def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _arm_pose_reachable_7dof(
    place: np.ndarray,
    place_q: np.ndarray,
    z_offset: float = 0.0,
    radial_slack: float = 0.0,
    cut_slack: float = 0.0,
) -> bool:
    """Analytical 7-DoF shoulder/elbow/wrist feasibility for an arbitrary 3D EEF pose."""
    q = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    w, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    # Columns of R(q): tool axes [x_t, y_t, z_t] in world frame.
    xt0, xt1, xt2 = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + w * qz), 2.0 * (qx * qz - w * qy)
    yt0, yt1, yt2 = 2.0 * (qx * qy - w * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + w * qx)
    zt0, zt1, zt2 = 2.0 * (qx * qz + w * qy), 2.0 * (qy * qz - w * qx), 1.0 - 2.0 * (qx * qx + qy * qy)

    tool_len = float(_FK_TOOL_OFFSET[1])
    x = float(place[0]) - tool_len * yt0 - float(_FK_SHOULDER[0])
    y = float(place[1]) - tool_len * yt1 - float(_FK_SHOULDER[1])
    z = float(place[2]) + float(z_offset) - tool_len * yt2 - float(_FK_SHOULDER[2])

    r = math.sqrt(x * x + y * y + z * z)
    m = math.hypot(x, y)
    if r < 1e-6 or m < 1e-6:
        return False
    if r > _ARM_EXT + radial_slack or r < _ARM_FOLDED - radial_slack:
        return False
    if y < 0.0 and math.hypot(math.hypot(x, z) - _ARM_UPPER, -y) > _ARM_FORE + radial_slack:
        return False

    upper_eff = _ARM_UPPER + max(0.0, radial_slack)
    along = max(-1.0, min(1.0, (r * r + _ARM_FORE * _ARM_FORE - upper_eff * upper_eff) / (2.0 * _ARM_FORE * r)))
    side = math.sqrt(max(0.0, 1.0 - along * along))

    er0, er1, er2 = x / r, y / r, z / r
    e10, e11 = -y / m, x / m
    e20, e21, e22 = -x * z / (m * r), -y * z / (m * r), m / r

    cuts = []
    for nx, ny, nz, h in (
        (0.0, 1.0, 0.0, y / _ARM_FORE),
        (xt0, xt1, xt2, _ARM_SIN_J6),
        (-xt0, -xt1, -xt2, _ARM_SIN_J6),
        (
            -_ARM_COS_J7_HI * zt0 - _ARM_SIN_J7_HI * yt0,
            -_ARM_COS_J7_HI * zt1 - _ARM_SIN_J7_HI * yt1,
            -_ARM_COS_J7_HI * zt2 - _ARM_SIN_J7_HI * yt2,
            0.0,
        ),
        (
            _ARM_COS_J7_LO * zt0 - _ARM_SIN_J7_LO * yt0,
            _ARM_COS_J7_LO * zt1 - _ARM_SIN_J7_LO * yt1,
            _ARM_COS_J7_LO * zt2 - _ARM_SIN_J7_LO * yt2,
            0.0,
        ),
    ):
        f = h - along * (nx * er0 + ny * er1 + nz * er2) + cut_slack
        g = side * (nx * e10 + ny * e11)
        p = side * (nx * e20 + ny * e21 + nz * e22)
        scale = math.hypot(g, p)
        if f >= scale:
            continue
        if f < -scale:
            return False
        center = math.atan2(p, g)
        width = math.acos(max(-1.0, min(1.0, f / scale)))
        cuts.append((g, p, f, center + width, center - width))

    if not cuts:
        return True
    for _, _, _, a1, a2 in cuts:
        for a in (a1, a2):
            ca, sa = math.cos(a), math.sin(a)
            if all(g * ca + p * sa <= f + 1e-9 for g, p, f, _, _ in cuts):
                return True
    return False


def _arm_pose_wrist_samples_7dof(
    place: np.ndarray,
    place_q: np.ndarray,
    z_offset: float = 0.0,
    radial_slack: float = 0.0,
    cut_slack: float = 0.0,
    elbow_sign: float = -1.0,
) -> list[tuple[float, float, float, float]]:
    """Return feasible (swivel_a, q5, q6, q7) wrist branch samples for a 3D EEF pose."""
    q = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    w, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xt0, xt1, xt2 = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + w * qz), 2.0 * (qx * qz - w * qy)
    yt0, yt1, yt2 = 2.0 * (qx * qy - w * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + w * qx)
    zt0, zt1, zt2 = 2.0 * (qx * qz + w * qy), 2.0 * (qy * qz - w * qx), 1.0 - 2.0 * (qx * qx + qy * qy)

    tool_len = float(_FK_TOOL_OFFSET[1])
    x = float(place[0]) - tool_len * yt0 - float(_FK_SHOULDER[0])
    y = float(place[1]) - tool_len * yt1 - float(_FK_SHOULDER[1])
    z = float(place[2]) + float(z_offset) - tool_len * yt2 - float(_FK_SHOULDER[2])

    r = math.sqrt(x * x + y * y + z * z)
    m = math.hypot(x, y)
    r_min = _ARM_POS_FOLDED if elbow_sign > 0.0 else _ARM_FOLDED
    if r < 1e-6 or m < 1e-6:
        return []
    if r > _ARM_EXT + radial_slack or r < r_min - radial_slack:
        return []
    if y < 0.0 and math.hypot(math.hypot(x, z) - _ARM_UPPER, -y) > _ARM_FORE + radial_slack:
        return []

    upper_eff = _ARM_UPPER + max(0.0, radial_slack)
    along = max(-1.0, min(1.0, (r * r + _ARM_FORE * _ARM_FORE - upper_eff * upper_eff) / (2.0 * _ARM_FORE * r)))
    side = math.sqrt(max(0.0, 1.0 - along * along))

    er0, er1, er2 = x / r, y / r, z / r
    e10, e11 = -y / m, x / m
    e20, e21, e22 = -x * z / (m * r), -y * z / (m * r), m / r

    cuts: list[tuple[float, float, float, float, float]] = []
    for nx, ny, nz, h in (
        (0.0, 1.0, 0.0, y / _ARM_FORE),
        (xt0, xt1, xt2, _ARM_SIN_J6),
        (-xt0, -xt1, -xt2, _ARM_SIN_J6),
        (
            -_ARM_COS_J7_HI * zt0 - _ARM_SIN_J7_HI * yt0,
            -_ARM_COS_J7_HI * zt1 - _ARM_SIN_J7_HI * yt1,
            -_ARM_COS_J7_HI * zt2 - _ARM_SIN_J7_HI * yt2,
            0.0,
        ),
        (
            _ARM_COS_J7_LO * zt0 - _ARM_SIN_J7_LO * yt0,
            _ARM_COS_J7_LO * zt1 - _ARM_SIN_J7_LO * yt1,
            _ARM_COS_J7_LO * zt2 - _ARM_SIN_J7_LO * yt2,
            0.0,
        ),
    ):
        f = h - along * (nx * er0 + ny * er1 + nz * er2) + cut_slack
        g = side * (nx * e10 + ny * e11)
        p = side * (nx * e20 + ny * e21 + nz * e22)
        scale = math.hypot(g, p)
        if f >= scale:
            continue
        if f < -scale:
            return []
        center = math.atan2(p, g)
        width = math.acos(max(-1.0, min(1.0, f / scale)))
        cuts.append((g, p, f, center + width, center - width))

    angles = list(_SWIVEL_GRID)
    for _, _, _, a1, a2 in cuts:
        angles.append((a1, math.cos(a1), math.sin(a1)))
        angles.append((a2, math.cos(a2), math.sin(a2)))

    xr = xt0 * er0 + xt1 * er1 + xt2 * er2
    x1 = xt0 * e10 + xt1 * e11
    x2 = xt0 * e20 + xt1 * e21 + xt2 * e22
    yr = yt0 * er0 + yt1 * er1 + yt2 * er2
    y1 = yt0 * e10 + yt1 * e11
    y2 = yt0 * e20 + yt1 * e21 + yt2 * e22
    zr = zt0 * er0 + zt1 * er1 + zt2 * er2
    z1 = zt0 * e10 + zt1 * e11
    z2 = zt0 * e20 + zt1 * e21 + zt2 * e22

    neg_elbow = elbow_sign <= 0.0
    samples: list[tuple[float, float, float, float]] = []
    for a, ca, sa in angles:
        if cuts and not all(g * ca + p * sa <= f + 1e-9 for g, p, f, _, _ in cuts):
            continue
        x_perp = ca * x1 + sa * x2
        x_tan = -sa * x1 + ca * x2
        fx = along * xr + side * x_perp
        fy = along * yr + side * (ca * y1 + sa * y2)
        fz = along * zr + side * (ca * z1 + sa * z2)
        q6 = math.asin(max(-1.0, min(1.0, fx)))
        q7 = math.atan2(-fz, fy)
        if neg_elbow:
            q5 = math.atan2(x_tan, -side * xr + along * x_perp)
        else:
            q5 = math.atan2(-x_tan, side * xr - along * x_perp)
        samples.append((a, q5, q6, q7))
    return samples


def _slerp_np(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between unit quaternions."""
    a = _qnorm_np(np.asarray(q0, dtype=np.float64))
    b = _qnorm_np(np.asarray(q1, dtype=np.float64))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.999995:
        return _qnorm_np((1.0 - t) * a + t * b)
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    return _qnorm_np((math.sin((1.0 - t) * theta) * a + math.sin(t * theta) * b) / sin_t)


def _arm_path_reachable_7dof(
    cur_pos: np.ndarray,
    cur_q: np.ndarray,
    cur_joints: np.ndarray,
    place: np.ndarray,
    place_q: np.ndarray,
    hover: float,
    radial_slack: float = 0.0,
    cut_slack: float = 0.0,
    q5_margin: float = 0.08,
    max_rot_rad: float = 2.70,
) -> bool:
    """Verify continuous 7-DoF branch reachability along transport + descent.

    Checks both endpoints and intermediate straight-line/SLERP waypoints while
    tracking unwrapped wrist J5 (hard limits [-3.14, +3.14]), J6, J7, and
    elbow swivel continuity from the current joint branch.
    """
    place_arr = np.asarray(place, dtype=np.float64)
    q_goal = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    if not (
        _arm_pose_reachable_7dof(place_arr, q_goal, hover, radial_slack, cut_slack)
        and _arm_pose_reachable_7dof(place_arr, q_goal, 0.0, radial_slack, cut_slack)
    ):
        return False

    j_cur = np.asarray(cur_joints, dtype=np.float64)
    if float(j_cur[3]) > 0.01:
        if _requires_negative_elbow_np(place_arr, q_goal):
            s_pos, s_q = _arm_fk_np(_FK_HOME)
            s_q5, s_q6, s_q7 = float(_FK_HOME[4]), float(_FK_HOME[5]), float(_FK_HOME[6])
            elbow_sign = -1.0
        else:
            s_pos = np.asarray(cur_pos, dtype=np.float64)
            s_q = _qnorm_np(np.asarray(cur_q, dtype=np.float64))
            s_q5, s_q6, s_q7 = float(j_cur[4]), float(j_cur[5]), float(j_cur[6])
            elbow_sign = 1.0
    else:
        s_pos = np.asarray(cur_pos, dtype=np.float64)
        s_q = _qnorm_np(np.asarray(cur_q, dtype=np.float64))
        s_q5, s_q6, s_q7 = float(j_cur[4]), float(j_cur[5]), float(j_cur[6])
        elbow_sign = -1.0

    rot_ang = 2.0 * math.acos(min(1.0, abs(float(np.dot(s_q, q_goal)))))
    if rot_ang > max_rot_rad:
        return False

    goal_hover = np.array([place_arr[0], place_arr[1], place_arr[2] + float(hover)], dtype=np.float64)
    pos_dist = float(np.linalg.norm(goal_hover - s_pos))
    t_pos_dur = pos_dist / 0.0068
    t_rot_dur = rot_ang / 0.042
    t_tot = max(t_pos_dur, t_rot_dur, 1e-6)

    mid_rad = max(radial_slack, 0.0)
    mid_cut = max(cut_slack, 0.0)
    mid_q5_lim = _ARM_J5_LIMIT - min(q5_margin, 0.04)
    end_q5_lim = _ARM_J5_LIMIT - q5_margin

    n_seg = 10
    waypoints: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []
    for k in range(1, n_seg):
        u = k / float(n_seg)
        tp = min(1.0, u * t_tot / t_pos_dur) if t_pos_dur > 1e-6 else 1.0
        tr = min(1.0, u * t_tot / t_rot_dur) if t_rot_dur > 1e-6 else 1.0
        wp_pos = (1.0 - tp) * s_pos + tp * goal_hover
        wp_q = _slerp_np(s_q, q_goal, tr)
        waypoints.append((wp_pos, wp_q, mid_rad, mid_cut, mid_q5_lim))
    waypoints.append((goal_hover, q_goal, radial_slack, cut_slack, end_q5_lim))
    waypoints.append(
        (
            np.array([place_arr[0], place_arr[1], place_arr[2] + 0.5 * float(hover)], dtype=np.float64),
            q_goal,
            radial_slack,
            cut_slack,
            end_q5_lim,
        )
    )
    waypoints.append((place_arr, q_goal, radial_slack, cut_slack, end_q5_lim))

    two_pi = 2.0 * math.pi
    frontier: list[tuple[float | None, float, float, float]] = [(None, s_q5, s_q6, s_q7)]
    for wp_pos, wp_q, w_rad, w_cut, w_q5_lim in waypoints:
        samples = _arm_pose_wrist_samples_7dof(wp_pos, wp_q, 0.0, w_rad, w_cut, elbow_sign)
        if not samples:
            return False
        next_frontier: list[tuple[float | None, float, float, float]] = []
        for a, q5, q6, q7 in samples:
            if abs(q5) > w_q5_lim:
                continue
            for a_p, q5_p, q6_p, q7_p in frontier:
                if (
                    abs(q5 - q5_p) <= 1.2
                    and abs(q6 - q6_p) <= 0.8
                    and abs(q7 - q7_p) <= 1.2
                    and (a_p is None or abs(math.remainder(a - a_p, two_pi)) <= 1.2)
                ):
                    next_frontier.append((a, q5, q6, q7))
                    break
        if not next_frontier:
            return False
        frontier = next_frontier
    return True


def _transport_hover_clear(
    place: np.ndarray,
    place_q: np.ndarray,
    pick_q: np.ndarray,
    group_local: np.ndarray,
    count: float,
    jaw_open_obs: float,
) -> bool:
    """Verify +45 mm lowered transport clears both tray rim and standing cookies."""
    q = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    peef_z = float(place[2]) + 0.045
    fpq = _qmul_np(q, _qconj_np(np.asarray(pick_q, dtype=np.float64)))
    fpw, fpx, fpy, fpz = float(fpq[0]), float(fpq[1]), float(fpq[2]), float(fpq[3])
    ph_hx = 0.025
    ph_hy = float(count) * (0.019 / 6.0)
    ph_hz = 0.0125
    pvh = (
        abs(2.0 * (fpx * fpz - fpw * fpy)) * ph_hx
        + abs(2.0 * (fpy * fpz + fpw * fpx)) * ph_hy
        + abs(1.0 - 2.0 * (fpx * fpx + fpy * fpy)) * ph_hz
    )
    rglz = float(_qrot_np(q, group_local)[2])
    pc_z = (peef_z + rglz) - pvh - 0.77575
    pad_hx = (0.0053616 + 0.085 * float(jaw_open_obs)) * 0.5 + 0.001
    ew, exq, eyq, ezq = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    pad_vh = (
        abs(2.0 * (exq * ezq - ew * eyq)) * pad_hx
        + abs(2.0 * (eyq * ezq + ew * exq)) * 0.01675
        + abs(1.0 - 2.0 * (exq * exq + eyq * eyq)) * 0.010
    )
    rpadz = float(_qrot_np(q, _PAD_OFFSET)[2])
    pp_z = (peef_z + rpadz) - pad_vh - 0.77575
    return (pc_z > 0.012) and (pp_z > 0.012)


def _resolve_transport_pose(
    place: np.ndarray,
    place_q: np.ndarray,
    nominal_q: np.ndarray,
    pick_q: np.ndarray,
    group_local: np.ndarray,
    target_yaw: float,
    count: float,
    transport_lowered: float,
    jaw_open_obs: float,
    cur_eef: np.ndarray | None = None,
    cur_joints: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, bool] | None:
    """Ensure Phase-8 transport hover and Phase-9 seat are reachable on the current branch.

    Preserves the exact held-packet centre, verifies continuous 7-DoF joint-branch
    reachability (including unwrapped wrist J5 in [-3.14, +3.14]) from the current
    arm posture, and prefers zero-tilt options only when continuously reachable
    before minimum-tilt pitch blending.
    """
    place_arr = np.asarray(place, dtype=np.float64)
    place_q_arr = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    pick_q_arr = _qnorm_np(np.asarray(pick_q, dtype=np.float64))

    if cur_eef is not None and cur_joints is not None:
        start_pos = np.asarray(cur_eef[:3], dtype=np.float64)
        start_q = _qnorm_np(np.asarray(cur_eef[3:7], dtype=np.float64))
        start_joints = np.asarray(cur_joints[:7], dtype=np.float64)
    else:
        start_pos = np.array([0.13, 0.25, 0.85], dtype=np.float64)
        start_q = pick_q_arr
        start_joints = _FK_HOME.copy()
        init_samples = _arm_pose_wrist_samples_7dof(start_pos, start_q, 0.0, 0.004, 0.034, -1.0)
        if init_samples:
            _, s5, s6, s7 = min(
                init_samples,
                key=lambda s: abs(s[1] - float(_FK_HOME[4]))
                + abs(s[2] - float(_FK_HOME[5]))
                + abs(s[3] - float(_FK_HOME[6])),
            )
            start_joints[4], start_joints[5], start_joints[6] = s5, s6, s7

    cur_hover = 0.082 - 0.037 * (1.0 if transport_lowered > 0.5 else 0.0)
    if (
        _arm_pose_reachable_7dof(place_arr, place_q_arr, cur_hover, 0.004, 0.034)
        and _arm_pose_reachable_7dof(place_arr, place_q_arr, 0.0, 0.004, 0.034)
    ):
        cur_rot = 2.0 * math.acos(min(1.0, abs(float(np.dot(start_q, place_q_arr)))))
        if (
            cur_rot <= math.radians(100.0)
            and abs(float(start_joints[4])) + cur_rot < _ARM_J5_LIMIT - 0.18
        ) or _arm_path_reachable_7dof(
            start_pos,
            start_q,
            start_joints,
            place_arr,
            place_q_arr,
            cur_hover,
            0.004,
            0.034,
            q5_margin=0.04,
            max_rot_rad=3.05,
        ):
            return None

    centre = place_arr + _qrot_np(place_q_arr, group_local)
    base_q = _qnorm_np(np.asarray(nominal_q, dtype=np.float64))
    opp_q = _qnorm_np(_qmul_np(_FLIP_Z_Q, base_q))

    half_y = 0.5 * float(target_yaw)
    qyaw = np.array([math.cos(half_y), 0.0, 0.0, math.sin(half_y)], dtype=np.float64)
    qpl0 = _qnorm_np(_qmul_np(qyaw, _CANONICAL_Q))
    qpl0_opp = _qnorm_np(_qmul_np(_FLIP_Z_Q, qpl0))

    base_place = centre - _qrot_np(base_q, group_local)
    opp_place = centre - _qrot_np(opp_q, group_local)
    candidates: list[tuple[np.ndarray, np.ndarray, float, bool, bool]] = []
    if abs(float(np.dot(place_q_arr, base_q))) < 0.999 or transport_lowered > 0.5:
        candidates.append((base_q, base_place, 0.0, False, False))
    candidates.extend(
        (
            (base_q, base_place, 1.0, False, False),
            (opp_q, opp_place, 0.0, False, True),
            (opp_q, opp_place, 1.0, False, True),
        )
    )

    qpl0_d = -qpl0 if float(np.dot(base_q, qpl0)) < 0.0 else qpl0
    qpl0_o = -qpl0_opp if float(np.dot(opp_q, qpl0_opp)) < 0.0 else qpl0_opp
    if abs(float(np.dot(base_q, qpl0_d))) < math.cos(math.radians(1.5)):
        for w in (0.85, 0.70, 0.55, 0.40, 0.25, 0.10, 0.0):
            qd = _qnorm_np(w * base_q + (1.0 - w) * qpl0_d)
            pd = centre - _qrot_np(qd, group_local)
            candidates.append((qd, pd, 0.0, True, False))
            candidates.append((qd, pd, 1.0, True, False))
            qo = _qnorm_np(w * opp_q + (1.0 - w) * qpl0_o) if w > 0.0 else qpl0_o
            po = centre - _qrot_np(qo, group_local)
            candidates.append((qo, po, 0.0, True, True))
            candidates.append((qo, po, 1.0, True, True))

    for rad_sl, cut_sl, q5_margin in (
        (-0.006, -0.015, 0.15),
        (-0.002, -0.010, 0.08),
        (0.004, 0.034, 0.04),
        (0.009, 0.034, 0.02),
    ):
        for cq, cp, low, tilted, _is_opp in candidates:
            hover = 0.082 - 0.037 * low
            if low > 0.5 and not _transport_hover_clear(cp, cq, pick_q_arr, group_local, count, jaw_open_obs):
                continue
            if _arm_path_reachable_7dof(
                start_pos,
                start_q,
                start_joints,
                cp,
                cq,
                hover,
                rad_sl,
                cut_sl,
                q5_margin=q5_margin,
            ):
                return cp, cq, low, tilted

    # Last-resort endpoint fallback: only allow same-branch candidates (never unverified 180-deg flips).
    for cq, cp, low, tilted, is_opp in candidates:
        if is_opp:
            continue
        hover = 0.082 - 0.037 * low
        if low > 0.5 and not _transport_hover_clear(cp, cq, pick_q_arr, group_local, count, jaw_open_obs):
            continue
        if (
            _arm_pose_reachable_7dof(cp, cq, hover, 0.009, 0.034)
            and _arm_pose_reachable_7dof(cp, cq, 0.0, 0.009, 0.034)
        ):
            return cp, cq, low, tilted
    return None


def _arm_pose_feasible(pos: np.ndarray, quat: np.ndarray, margin: float = 0.0) -> bool:
    """Exact 7-DoF negative-elbow swivel-circle check using public A3 URDF limits."""
    w, xq, yq, zq = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    tx_x = 1.0 - 2.0 * (yq * yq + zq * zq)
    tx_y = 2.0 * (xq * yq + w * zq)
    tx_z = 2.0 * (xq * zq - w * yq)
    ty_x = 2.0 * (xq * yq - w * zq)
    ty_y = 1.0 - 2.0 * (xq * xq + zq * zq)
    ty_z = 2.0 * (yq * zq + w * xq)
    tz_x = 2.0 * (xq * zq + w * yq)
    tz_y = 2.0 * (yq * zq - w * xq)
    tz_z = 1.0 - 2.0 * (xq * xq + yq * yq)

    rx = float(pos[0]) - 0.2265 * ty_x + 0.35
    ry = float(pos[1]) - 0.2265 * ty_y - 0.191
    rz = float(pos[2]) - 0.2265 * ty_z - 1.10

    upper, fore = _ARM_UPPER, _ARM_FORE
    folded = _ARM_FOLDED
    m = math.hypot(rx, ry)
    r = math.hypot(m, rz)
    if m < 1e-6 or r > upper + fore - 0.002 or r < folded + 0.002:
        return False
    if math.hypot(math.hypot(rx, rz) - upper, max(0.0, -ry)) > fore - 0.001:
        return False

    along = (r * r + fore * fore - upper * upper) / (2.0 * fore * r)
    if abs(along) >= 1.0:
        return False
    side = math.sqrt(1.0 - along * along)

    s_pitch = _ARM_SIN_J6
    s_lo, c_lo = _ARM_SIN_J7_LO, _ARM_COS_J7_LO
    s_hi, c_hi = _ARM_SIN_J7_HI, _ARM_COS_J7_HI

    cuts = []
    for nx, ny, nz, h in (
        (0.0, 1.0, 0.0, ry / fore),
        (tx_x, tx_y, tx_z, s_pitch),
        (-tx_x, -tx_y, -tx_z, s_pitch),
        (-c_hi * tz_x - s_hi * ty_x, -c_hi * tz_y - s_hi * ty_y, -c_hi * tz_z - s_hi * ty_z, 0.0),
        (c_lo * tz_x - s_lo * ty_x, c_lo * tz_y - s_lo * ty_y, c_lo * tz_z - s_lo * ty_z, 0.0),
    ):
        f = h - margin - along * (nx * rx + ny * ry + nz * rz) / r
        g = side * (-nx * ry + ny * rx) / m
        p = side * (-(nx * rx + ny * ry) * rz / m + nz * m) / r
        scale = math.hypot(g, p)
        if f >= scale:
            continue
        if f < -scale:
            return False
        center = math.atan2(p, g)
        width = math.acos(max(-1.0, min(1.0, f / scale)))
        cuts.append((g, p, f, center + width, center - width))
    if not cuts:
        return True
    for _, _, _, a1, a2 in cuts:
        for a in (a1, a2):
            u, v = math.cos(a), math.sin(a)
            if all(g * u + p * v <= f + 1e-9 for g, p, f, _, _ in cuts):
                return True
    return False


def _fit_reachable_place_tilt(mc, inner_hy: float):
    """Find the smallest packet-centered tray-X tilt that clears shoulder/wrist stops."""
    if inner_hy < 0.015:
        return None
    hover_dz = 0.045 if mc.transport_lowered > 0.5 else 0.082
    pad_local = _PAD_OFFSET

    def _column_ok(pos: np.ndarray, quat: np.ndarray, h_dz: float, margin: float) -> bool:
        for dz in (0.0, 0.038, h_dz):
            pt = pos.copy()
            pt[2] += dz
            if not _arm_pose_feasible(pt, quat, margin):
                return False
        return True

    def _rim_clear_45(pos: np.ndarray, quat: np.ndarray) -> bool:
        fpq = _qmul_np(quat, _qconj_np(mc.pick_q))
        rz = np.abs(_rot_z_row_np(fpq))
        pvh = float(rz[0]) * 0.025 + float(rz[1]) * (mc.count * (0.019 / 6.0)) + float(rz[2]) * 0.0125
        pc_z = float(pos[2]) + 0.045 + float(_qrot_np(quat, mc.group_local)[2]) - pvh - 0.77575
        rz_p = np.abs(_rot_z_row_np(quat))
        jaw_hx = mc.count * (0.019 / 6.0) + 0.002
        pad_vh = float(rz_p[0]) * jaw_hx + float(rz_p[1]) * 0.01675 + float(rz_p[2]) * 0.010
        pp_z = float(pos[2]) + 0.045 + float(_qrot_np(quat, pad_local)[2]) - pad_vh - 0.77575
        return pc_z > 0.008 and pp_z > 0.008

    if _column_ok(mc.place, mc.place_q, hover_dz, 0.0):
        return None

    if hover_dz > 0.05 and _rim_clear_45(mc.place, mc.place_q) and _column_ok(mc.place, mc.place_q, 0.045, 0.015):
        return mc.place.copy(), mc.place_q.copy(), True

    ux, uy = math.cos(mc.target_yaw), math.sin(mc.target_yaw)
    center_world = mc.place + _qrot_np(mc.place_q, mc.group_local)
    fpq0 = _qmul_np(mc.place_q, _qconj_np(mc.pick_q))
    rz0 = np.abs(_rot_z_row_np(fpq0))
    pvh0 = float(rz0[0]) * 0.025 + float(rz0[1]) * (mc.count * (0.019 / 6.0)) + float(rz0[2]) * 0.0125
    height_modes = ((False, hover_dz), (True, 0.045)) if hover_dz > 0.05 else ((False, hover_dz),)
    for margin in (0.020, 0.005):
        for need_lower, h_try in height_modes:
            for alpha_deg in (
                -4.0, -5.0, -6.0, -7.0, -8.0, -9.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
                -10.0, -11.0, -12.0, 10.0, 11.0, 12.0,
            ):
                rad = math.radians(abs(alpha_deg))
                tilted_half_y = 0.5 * (mc.count * (0.019 / 3.0) * math.cos(rad) + 0.025 * math.sin(rad))
                if abs(mc.placement_local_y) + tilted_half_y > inner_hy - 0.0015:
                    continue
                half = 0.5 * math.radians(alpha_deg)
                q_rot = np.array([math.cos(half), math.sin(half) * ux, math.sin(half) * uy, 0.0], dtype=np.float64)
                q_try = _qmul_np(q_rot, mc.place_q)
                q_try /= max(1e-12, float(np.linalg.norm(q_try)))
                p_try = center_world - _qrot_np(q_try, mc.group_local)
                fpq = _qmul_np(q_try, _qconj_np(mc.pick_q))
                rz = np.abs(_rot_z_row_np(fpq))
                pvh = float(rz[0]) * 0.025 + float(rz[1]) * (mc.count * (0.019 / 6.0)) + float(rz[2]) * 0.0125
                p_try[2] += max(0.0, pvh - pvh0 - 0.0010)

                pad_w = p_try + _qrot_np(q_try, pad_local)
                ty_z = 2.0 * (float(q_try[2]) * float(q_try[3]) + float(q_try[0]) * float(q_try[1]))
                cos_t = -ty_z
                if cos_t <= 0.3:
                    continue
                sin_t = math.sqrt(max(0.0, 1.0 - ty_z * ty_z))
                z_base = float(pad_w[2]) + 0.040324 * cos_t - 0.043 * sin_t
                z_pad_bot = float(pad_w[2]) - 0.01675 * cos_t - 0.010 * sin_t
                if z_base < 0.7825 or z_pad_bot < 0.7575:
                    continue
                if need_lower and not _rim_clear_45(p_try, q_try):
                    continue
                if _column_ok(p_try, q_try, h_try, margin):
                    return p_try, q_try, need_lower
    return None


def _eval_7dof_swivel(
    place: np.ndarray, place_q: np.ndarray, dz: float = 0.0
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float]:
    """Evaluate exact 7-DoF negative-elbow joint-limit slack across the swivel circle.

    Uses only published A3 URDF link lengths, axes, and joint limits from PublicArmFK.
    Returns ``(all_slack[180], wrist_slack[180], q5[180], radius)`` (or Nones if out of
    radial reach or singular). Swivel bins share a fixed world-Z reference whenever
    ``|w_hat[2]| < 0.9`` so bins stay physically aligned across vertical descent.
    """
    qn = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    R = _quat_to_mat_np(qn)
    xt, yt, zt = R[:, 0], R[:, 1], R[:, 2]
    wrist = np.asarray(place, dtype=np.float64) - 0.2265 * yt
    wrist[2] += float(dz)
    W = wrist - _FK_SHOULDER
    r = float(np.linalg.norm(W))
    if r <= _ARM_R_MIN + 1e-4 or r >= _ARM_R_MAX - 1e-4:
        return None, None, None, r

    w_hat = W / r
    a_proj = (r * r + _ARM_UPPER * _ARM_UPPER - _ARM_FORE * _ARM_FORE) / (2.0 * r)
    h_sq = _ARM_UPPER * _ARM_UPPER - a_proj * a_proj
    if h_sq <= 1e-12:
        return None, None, None, r
    h = math.sqrt(h_sq)

    ref = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(w_hat[2])) < 0.9
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    e1 = np.cross(w_hat, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(w_hat, e1)

    n = _SWIVEL_COS * e1[None, :] + _SWIVEL_SIN * e2[None, :]
    E = a_proj * w_hat[None, :] + h * n
    Y_up = E / _ARM_UPPER
    u = (W[None, :] - E) / _ARM_FORE

    # Shoulder (home positive-q2 branch): q1 in [-3.14, 3.14], q2 in [-1.57, 1.57], q3 in [-3.14, 3.14]
    y_up_y = np.clip(Y_up[:, 1], -1.0, 1.0)
    q2 = np.arccos(y_up_y)
    q2_slack = 1.57 - q2
    q1 = np.arctan2(Y_up[:, 0], Y_up[:, 2])
    q1_slack = 3.14 - np.abs(q1)

    # Negative elbow branch (q4 in [-1.919, 0)): Z4 = normalize(u x Y_up), X4 = u x Z4
    cos_q4 = max(
        -1.0,
        min(1.0, (r * r - _ARM_UPPER * _ARM_UPPER - _ARM_FORE * _ARM_FORE) / (2.0 * _ARM_UPPER * _ARM_FORE)),
    )
    q4 = -math.acos(cos_q4)
    q4_slack = 1.919 + q4

    z4_raw = np.cross(u, Y_up)
    z4_norm = np.linalg.norm(z4_raw, axis=-1, keepdims=True)
    if float(np.min(z4_norm)) < 1e-8:
        return None, None, None, r
    Z4 = z4_raw / z4_norm
    X4 = np.cross(u, Z4)

    c1, s1 = np.cos(q1), np.sin(q1)
    c2, s2 = y_up_y, np.sin(q2)
    z4_x2 = Z4[:, 0] * c1 - Z4[:, 2] * s1
    z4_z2 = Z4[:, 0] * (s1 * c2) - Z4[:, 1] * s2 + Z4[:, 2] * (c1 * c2)
    q3 = np.arctan2(z4_x2, z4_z2)
    q3_slack = 3.14 - np.abs(q3)

    # Spherical wrist R4^T R7 = Ry(q5) Rz(q6) Rx(q7): q5 in [-3.14, 3.14], q6 in [-0.698, 0.698], q7 in [-1.57, 1.30]
    u_xt = np.clip(u @ xt, -1.0, 1.0)
    q6 = np.arcsin(u_xt)
    q6_slack = 0.698 - np.abs(q6)

    q7 = np.arctan2(-(u @ zt), u @ yt)
    q7_slack = np.minimum(1.30 - q7, q7 + 1.57)

    q5 = np.arctan2(-(Z4 @ xt), X4 @ xt)
    q5_slack = 3.14 - np.abs(q5)

    wrist_slack = np.minimum(np.minimum(q2_slack, q6_slack), q7_slack)
    shoulder_elbow_slack = np.minimum(np.minimum(q1_slack, q3_slack), q4_slack)
    all_slack = np.minimum(np.minimum(wrist_slack, q5_slack), shoulder_elbow_slack)
    return all_slack, wrist_slack, q5, r


def _eval_7dof_place(
    place: np.ndarray, place_q: np.ndarray, dz: float = 0.0
) -> tuple[float, float, float, float]:
    """Return scalar summary ``(best_all_slack, best_wrist_slack, q5_at_best_all, radius)``."""
    all_slack, wrist_slack, q5, r = _eval_7dof_swivel(place, place_q, dz)
    if all_slack is None:
        return -1.0, -1.0, math.pi, r
    best_all_idx = int(np.argmax(all_slack))
    return (
        float(all_slack[best_all_idx]),
        float(np.max(wrist_slack)),
        float(q5[best_all_idx]),
        r,
    )


def _eval_7dof_descent(
    place: np.ndarray, place_q: np.ndarray, seat_dz: float = 0.0
) -> tuple[float, float, float, float, float, float, bool]:
    """Evaluate continuous swivel-aligned 7-DoF descent across dz = {seat_dz, 45, 82} mm.

    Returns ``(cont_min_s, q5_margin_045, q5_margin_all, r0, r45, s82_cont, need_lower)``.
    Allows +/-10 deg (+/-5 swivel bins) drift between consecutive heights while
    forbidding a forearm-roll q5 wrap across +/-pi along the descent corridor.
    """
    z0 = float(seat_dz)
    a0, _, q5_0, r0 = _eval_7dof_swivel(place, place_q, z0)
    a45, _, q5_45, r45 = _eval_7dof_swivel(place, place_q, max(0.045, z0))
    if a0 is None or a45 is None:
        return -1.0, 0.0, 0.0, r0, r45, -1.0, True

    best_pair = np.full(180, -2.0, dtype=np.float64)
    best_shift = np.zeros(180, dtype=np.int64)
    for sh in range(-5, 6):
        a45_s = np.roll(a45, -sh)
        q5_45_s = np.roll(q5_45, -sh)
        pair_s = np.where(np.abs(q5_0 - q5_45_s) < 2.2, np.minimum(a0, a45_s), -1.0)
        better = pair_s > best_pair
        best_pair = np.where(better, pair_s, best_pair)
        best_shift = np.where(better, sh, best_shift)

    k0 = int(np.argmax(best_pair))
    cont_min_s = float(best_pair[k0])
    k45 = (k0 + int(best_shift[k0])) % 180
    if abs(float(q5_0[k0]) - float(q5_45[k45])) >= 2.2:
        q5_margin_045 = 0.0
    else:
        q5_margin_045 = min(3.14 - abs(float(q5_0[k0])), 3.14 - abs(float(q5_45[k45])))

    a82, _, q5_82, _ = _eval_7dof_swivel(place, place_q, max(0.082, z0))
    if a82 is None:
        return cont_min_s, q5_margin_045, 0.0, r0, r45, -1.0, True

    idxs82 = (k45 + np.arange(-5, 6)) % 180
    valid82 = np.abs(q5_82[idxs82] - float(q5_45[k45])) < 2.2
    cand82 = np.where(valid82, a82[idxs82], -1.0)
    b82 = int(np.argmax(cand82))
    s82_cont = float(cand82[b82])
    if bool(valid82[b82]):
        q5_m82 = 3.14 - abs(float(q5_82[idxs82[b82]]))
    else:
        q5_m82 = 0.0
    q5_margin_all = min(q5_margin_045, q5_m82)
    need_lower = (s82_cont < 0.015) or (not bool(valid82[b82])) or (q5_m82 < 0.20)
    return cont_min_s, q5_margin_045, q5_margin_all, r0, r45, s82_cont, need_lower


def _optimize_7dof_branch(
    base_place: np.ndarray,
    base_q: np.ndarray,
    pick_qn: np.ndarray,
    gl: np.ndarray,
    count: float,
    target_yaw: float,
    placement_local_y: float,
    inner_hy: float,
    base_eval: tuple[float, float, float, float, float, float, bool] | None = None,
    gap_bounds: tuple[float, float] | None = None,
    seat_dz: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float, float, bool, int]:
    """Find the smallest compensated tool-Z tilt (0..12 deg) that clears 7-DoF limits."""
    if base_eval is None:
        base_eval = _eval_7dof_descent(base_place, base_q, seat_dz=seat_dz)
    s0, q5_045, q5_all, r0, r45, s82, need_lower = base_eval
    best = (base_place, base_q, s0, q5_045, q5_all, r0, r45, s82, need_lower, 0)
    if s0 >= 0.022 and r0 >= 0.304 and r45 >= 0.304:
        return best

    R_cur = _quat_to_mat_np(base_q)
    wrist_cur = base_place - 0.2265 * R_cur[:, 1]
    pref_sign = -1.0 if float(np.dot(R_cur[:, 0], wrist_cur - _FK_SHOULDER)) > 0.0 else 1.0
    centre_cur = base_place + _qrot_np(base_q, gl)
    ly_half = float(count) * (0.019 / 6.0)
    fp0 = _qmul_np(base_q, _qconj_np(pick_qn))
    R_fp0 = _quat_to_mat_np(_qnorm_np(fp0))
    vh0 = abs(R_fp0[2, 0]) * 0.022 + abs(R_fp0[2, 1]) * ly_half + abs(R_fp0[2, 2]) * 0.0125
    cy_box, sy_box = math.cos(target_yaw), math.sin(target_yaw)
    ey0_0 = -sy_box * R_fp0[0, 0] + cy_box * R_fp0[1, 0]
    ey0_1 = -sy_box * R_fp0[0, 1] + cy_box * R_fp0[1, 1]
    ey0_2 = -sy_box * R_fp0[0, 2] + cy_box * R_fp0[1, 2]
    hy0 = abs(ey0_0) * 0.022 + abs(ey0_1) * ly_half + abs(ey0_2) * 0.0125
    pref_max_deg = 10 if count < 1.5 else 12

    tight_gap = False
    gap_span = float("inf")
    g_lo = -inner_hy
    g_hi = inner_hy
    lo_is_nbr = False
    hi_is_nbr = False
    if gap_bounds is not None:
        g_lo, g_hi = float(gap_bounds[0]), float(gap_bounds[1])
        if g_hi > g_lo + 1e-4:
            gap_span = g_hi - g_lo
            lo_is_nbr = g_lo > (-inner_hy + 0.0020)
            hi_is_nbr = g_hi < (inner_hy - 0.0020)
            tight_gap = (lo_is_nbr or hi_is_nbr) and (gap_span < 2.0 * hy0 + 0.0080)
    stop_slack = 0.022 if tight_gap else 0.045
    wall_clear0 = inner_hy - (abs(float(placement_local_y)) + hy0)
    seated_multi_near_wall = (
        float(count) >= 1.5
        and float(seat_dz) < 0.010
        and inner_hy > 0.015
        and 0.0 <= wall_clear0 < 0.0065
    )
    upright_wall_ok = (
        seated_multi_near_wall
        and s0 >= 0.015
        and q5_045 >= 0.30
        and r0 >= 0.304
        and r45 >= 0.304
    )

    best_score = s0
    if seated_multi_near_wall:
        # Before applying a wall-hooking tool-Z tilt to a seated multi-cookie end
        # packet, check whether an upright inward standoff (bounded by gap slack)
        # already clears 7-DoF limits while giving finger pads real wall clearance.
        if placement_local_y < 0.0:
            shift0 = min(0.0025, max(0.0, (-inner_hy + 0.0059) - (placement_local_y - hy0)))
        else:
            shift0 = -min(0.0025, max(0.0, (placement_local_y + hy0) - (inner_hy - 0.0059)))
        if lo_is_nbr:
            shift0 = max(shift0, min(0.0, (g_lo + 0.0018 + hy0) - placement_local_y))
        if hi_is_nbr:
            shift0 = min(shift0, max(0.0, (g_hi - 0.0018 - hy0) - placement_local_y))
        if abs(shift0) > 1e-4:
            p0_shift = base_place.copy()
            p0_shift[0] -= shift0 * sy_box
            p0_shift[1] += shift0 * cy_box
            c0_min, c0_q5_045, c0_q5_all, c0_r0, c0_r45, c0_s82, c0_lower = _eval_7dof_descent(
                p0_shift, base_q, seat_dz=seat_dz
            )
            if (
                c0_r0 >= 0.304
                and c0_r45 >= 0.304
                and c0_r0 < _ARM_R_MAX - 0.001
                and c0_r45 < _ARM_R_MAX - 0.001
            ):
                if c0_min >= 0.020 and c0_q5_045 >= 0.30:
                    return (
                        p0_shift,
                        base_q,
                        c0_min,
                        c0_q5_045,
                        c0_q5_all,
                        c0_r0,
                        c0_r45,
                        c0_s82,
                        c0_lower,
                        0,
                    )
                if c0_min > best_score + 1e-4 and c0_q5_045 >= 0.30:
                    best = (
                        p0_shift,
                        base_q,
                        c0_min,
                        c0_q5_045,
                        c0_q5_all,
                        c0_r0,
                        c0_r45,
                        c0_s82,
                        c0_lower,
                        0,
                    )
                    best_score = c0_min

    best_tilt = None
    best_tilt_hook = False
    for deg in range(2, 13):
        if deg > pref_max_deg and best_tilt is not None and best_score >= 0.020:
            break
        done_early = False
        for s_dir in (pref_sign, -pref_sign):
            half_phi = 0.5 * math.radians(s_dir * float(deg))
            q_cand = _qnorm_np(
                _qmul_np(base_q, np.array([math.cos(half_phi), 0.0, 0.0, math.sin(half_phi)], dtype=np.float64))
            )
            R_cand = _quat_to_mat_np(q_cand)
            uy_ty = -sy_box * float(R_cand[0, 1]) + cy_box * float(R_cand[1, 1])
            wall_hook_cand = (
                seated_multi_near_wall
                and abs(uy_ty) > 0.020
                and (uy_ty * float(placement_local_y)) > 0.0
            )
            if wall_hook_cand and upright_wall_ok:
                continue
            p_cand = centre_cur - _qrot_np(q_cand, gl)
            fp_c = _qmul_np(q_cand, _qconj_np(pick_qn))
            R_fpc = _quat_to_mat_np(_qnorm_np(fp_c))
            vh_c = abs(R_fpc[2, 0]) * 0.022 + abs(R_fpc[2, 1]) * ly_half + abs(R_fpc[2, 2]) * 0.0125
            p_cand[2] += max(0.0, vh_c - vh0)
            hy_c = hy0
            if inner_hy > 0.015:
                ey_0 = -sy_box * R_fpc[0, 0] + cy_box * R_fpc[1, 0]
                ey_1 = -sy_box * R_fpc[0, 1] + cy_box * R_fpc[1, 1]
                ey_2 = -sy_box * R_fpc[0, 2] + cy_box * R_fpc[1, 2]
                hy_c = abs(ey_0) * 0.022 + abs(ey_1) * ly_half + abs(ey_2) * 0.0125
                if tight_gap and best_tilt is not None and best_score >= 0.020:
                    if (2.0 * hy_c) > (gap_span - 0.0014):
                        continue
                if wall_hook_cand:
                    over_pos = (
                        max(0.0, (placement_local_y + hy_c) - (inner_hy - 0.0052))
                        if placement_local_y > 0.0
                        else 0.0
                    )
                    over_neg = (
                        max(0.0, (-inner_hy + 0.0052) - (placement_local_y - hy_c))
                        if placement_local_y < 0.0
                        else 0.0
                    )
                else:
                    over_pos = max(0.0, (placement_local_y + hy_c) - max(inner_hy - 0.0018, placement_local_y + hy0))
                    over_neg = max(0.0, min(-inner_hy + 0.0018, placement_local_y - hy0) - (placement_local_y - hy_c))
                shift_ly = min(0.0025, over_neg) - min(0.0025, over_pos)
                if lo_is_nbr:
                    min_shift = min(0.0, (g_lo + 0.0012 + hy_c) - placement_local_y)
                    shift_ly = max(shift_ly, min_shift)
                if hi_is_nbr:
                    max_shift = max(0.0, (g_hi - 0.0012 - hy_c) - placement_local_y)
                    shift_ly = min(shift_ly, max_shift)
                if abs(shift_ly) > 1e-6:
                    p_cand[0] -= shift_ly * sy_box
                    p_cand[1] += shift_ly * cy_box
            c_min, c_q5_045, c_q5_all, c_r0, c_r45, c_s82, c_lower = _eval_7dof_descent(
                p_cand, q_cand, seat_dz=seat_dz
            )
            if c_r0 < 0.302 or c_r45 < 0.302 or c_r0 >= _ARM_R_MAX - 0.001 or c_r45 >= _ARM_R_MAX - 0.001:
                continue
            prefer_non_hook = (
                best_tilt is not None
                and best_tilt_hook
                and (not wall_hook_cand)
                and c_min >= stop_slack
                and c_q5_045 >= 0.30
            )
            if c_min > best_score + 1e-4 or prefer_non_hook:
                best_score = c_min
                best_tilt = (p_cand, q_cand, c_min, c_q5_045, c_q5_all, c_r0, c_r45, c_s82, c_lower, deg)
                best_tilt_hook = wall_hook_cand
                if c_min >= stop_slack and c_q5_045 >= 0.30 and (not wall_hook_cand):
                    done_early = True
                    break
        if done_early or (best_tilt is not None and best_score >= stop_slack and best_tilt[3] >= 0.30):
            break

    base_s = float(best[2])
    if best_tilt is not None and (best_score >= base_s + 0.012 or (base_s < 0.015 and best_score >= 0.022)):
        return best_tilt
    return best


def _condition_maxyaw_place(
    place: np.ndarray,
    place_q: np.ndarray,
    pick_q: np.ndarray,
    group_local: np.ndarray,
    count: float,
    target_yaw: float,
    placement_local_y: float,
    inner_hy: float,
    already_flipped: bool = False,
    gap_bounds: tuple[float, float] | None = None,
    seat_dz: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Condition a steep-yaw (|yaw| > 45 deg) placement pose for continuous 7-DoF reach.

    Jointly evaluates both symmetric row orientations (direct vs 180 deg Z-flipped)
    together with minimal compensated tool-Z tilt and +45 mm hover lowering. This
    recovers forearm-roll q5 stops (+/-pi at +85 deg even on pitched grasps), wrist
    flexion q6 saturation (+/-40 deg at far +X ends), and inner-elbow q4 stops
    (-1.919 rad at near -X ends) while returning immediately on already-clean poses.
    """
    cur_place = np.asarray(place, dtype=np.float64).copy()
    cur_q = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    pick_qn = _qnorm_np(np.asarray(pick_q, dtype=np.float64))
    gl = np.asarray(group_local, dtype=np.float64)

    d_eval = _eval_7dof_descent(cur_place, cur_q, seat_dz=seat_dz)
    d_min, _, d_q5_all, d_r0, d_r45, _, d_lower = d_eval
    if d_min >= 0.022 and d_q5_all >= 0.30 and d_r0 >= 0.304 and d_r45 >= 0.304:
        return cur_place, cur_q, d_lower

    dir_res = _optimize_7dof_branch(
        cur_place,
        cur_q,
        pick_qn,
        gl,
        count,
        target_yaw,
        placement_local_y,
        inner_hy,
        base_eval=d_eval,
        gap_bounds=gap_bounds,
        seat_dz=seat_dz,
    )
    if already_flipped:
        return dir_res[0], dir_res[1], dir_res[8]

    opp_q = _qmul_np(_FLIP_Z_Q, cur_q)
    centre_b = cur_place + _qrot_np(cur_q, gl)
    opp_place = centre_b - _qrot_np(opp_q, gl)
    opp_res = _optimize_7dof_branch(
        opp_place,
        opp_q,
        pick_qn,
        gl,
        count,
        target_yaw,
        placement_local_y,
        inner_hy,
        gap_bounds=gap_bounds,
        seat_dz=seat_dz,
    )

    _, _, dm, dq5_045, dq5_all, dr0, _, _, _, ddeg = dir_res
    _, _, om, oq5_045, oq5_all, or0, or45, _, olower, odeg = opp_res

    opp_rad_ok = (
        or0 >= 0.302
        and or45 >= 0.302
        and or0 < _ARM_R_MAX - 0.001
        and or45 < _ARM_R_MAX - 0.001
        and (
            or0 < 0.515
            or or0 <= dr0 + 0.003
            or ((dm < 0.0 or dq5_045 < 0.25) and om >= 0.020)
        )
    )
    if opp_rad_ok:
        q5_rescue = (
            dq5_all < 0.30
            and oq5_045 > 1.0
            and (olower or oq5_all > 0.60)
            and (om >= 0.020 or om >= dm - 0.015)
        )
        slack_rescue = dm < 0.020 and om > dm + 0.040 and oq5_045 > 0.60
        tilt_free_rescue = ddeg > 0 and odeg == 0 and om >= 0.025 and oq5_045 > 0.60 and or0 < 0.512
        if q5_rescue or slack_rescue or tilt_free_rescue:
            return opp_res[0], opp_res[1], opp_res[8]

    return dir_res[0], dir_res[1], dir_res[8]


def _quat_yaw_np(quat: np.ndarray) -> float:
    """Return world-Z yaw (rad) of tool axis X_t relative to canonical (0, -1, 0)."""
    qn = _qnorm_np(np.asarray(quat, dtype=np.float64))
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    xt0 = 1.0 - 2.0 * (y * y + z * z)
    xt1 = 2.0 * (x * y + w * z)
    return math.atan2(xt0, -xt1)


def _arc_crosses_angle(start_rad: float, end_rad: float, wall_rad: float) -> bool:
    """Return True iff the shortest signed yaw arc from start_rad to end_rad crosses wall_rad."""
    two_pi = 2.0 * math.pi
    d = (end_rad - start_rad + math.pi) % two_pi - math.pi
    if abs(d) < 1e-6:
        return False
    dw = (wall_rad - start_rad + math.pi) % two_pi - math.pi
    if d > 0.0:
        return 0.02 < dw < d - 0.02
    return d + 0.02 < dw < -0.02


def _select_q5_safe_yaw_guide(
    cur_eef: np.ndarray,
    cur_joints: np.ndarray,
    goal_pos: np.ndarray,
    goal_q: np.ndarray,
    *,
    fallback_q5: float | None = None,
    upright_waypoint: bool = False,
) -> np.ndarray | None:
    """Return an intermediate world-Z yaw waypoint quaternion that avoids the q5=+/-pi wall.

    On the negative-elbow branch (q4 <= 0.01), the forearm-roll seam q5 = +/-pi sits at
    yaw_wall = atan2(Wx, -Wy) where tool X_t aligns with +W_xy. Shortest-arc quaternion
    interpolation from yaw=0 to a 180-deg-flipped positive target (e.g. +138 deg) crosses
    this seam CCW into q5 = -3.14; returning to yaw=0 on the next approach crosses the
    same seam CW into q5 = +3.14, trapping the arm on a high-q5/high-q3 swivel branch that
    pinches off between q2=+1.57 and q7=-1.57 during subsequent inward transport.

    Returns None immediately on normal moderate-yaw moves (zero overhead / zero timing shift).
    """
    if cur_joints is None or len(cur_joints) < 7 or cur_eef is None or len(cur_eef) < 7:
        return None
    if float(cur_joints[3]) > 0.01:
        return None

    q_cur = _qnorm_np(np.asarray(cur_eef[3:7], dtype=np.float64))
    q_des = _qnorm_np(np.asarray(goal_q, dtype=np.float64))
    q5_obs = float(cur_joints[4])
    yaw_cur = _quat_yaw_np(q_cur)
    yaw_des = _quat_yaw_np(q_des)
    two_pi = 2.0 * math.pi
    d_yaw = (yaw_des - yaw_cur + math.pi) % two_pi - math.pi
    if abs(d_yaw) < 0.35:
        return None

    # Zero-overhead fast path: normal moderate-yaw moves stay well clear of the q5=+/-pi seam.
    if abs(q5_obs) <= 1.15 and (-2.65 <= yaw_des <= 1.45) and abs(d_yaw) <= 2.20:
        return None

    goal_arr = np.asarray(goal_pos, dtype=np.float64)
    all_slack, _, q5_arr, _ = _eval_7dof_swivel(goal_arr, q_des, 0.0)
    if all_slack is None or q5_arr is None:
        if fallback_q5 is None:
            return None
        q5_best = float(fallback_q5)
    else:
        q5_best = float(q5_arr[int(np.argmax(all_slack))])
    delta_q5 = q5_best - q5_obs

    cur_pos = np.asarray(cur_eef[:3], dtype=np.float64)
    yt_cur = _quat_to_mat_np(q_cur)[:, 1]
    yt_des = _quat_to_mat_np(q_des)[:, 1]
    w_cur = cur_pos - float(_FK_TOOL_OFFSET[1]) * yt_cur - _FK_SHOULDER
    w_des = goal_arr - float(_FK_TOOL_OFFSET[1]) * yt_des - _FK_SHOULDER
    w_mid = 0.5 * (w_cur + w_des)
    walls = (
        math.atan2(float(w_cur[0]), -float(w_cur[1])),
        math.atan2(float(w_mid[0]), -float(w_mid[1])),
        math.atan2(float(w_des[0]), -float(w_des[1])),
    )
    crosses_wall = any(_arc_crosses_angle(yaw_cur, yaw_des, w_ang) for w_ang in walls)

    wrong_way = (d_yaw * delta_q5 > 0.0) and (abs(delta_q5) > 1.50) and crosses_wall
    near_antipode = (abs(d_yaw) > 2.65) and (abs(delta_q5) > 1.00)
    if not (wrong_way or near_antipode):
        return None

    # On the negative-elbow branch dq5/dyaw < 0: increasing q5 requires CW yaw (-1),
    # decreasing q5 requires CCW yaw (+1).
    dir_sign = -1.0 if delta_q5 > 0.0 else 1.0
    step_rad = 1.25
    if near_antipode and not wrong_way:
        next_yaw = (yaw_cur + dir_sign * step_rad + math.pi) % two_pi - math.pi
        if any(_arc_crosses_angle(yaw_cur, next_yaw, w_ang) for w_ang in walls):
            return None

    if upright_waypoint:
        half_wp = 0.5 * (yaw_cur + dir_sign * step_rad)
        q_step = _qmul_np(
            np.array([math.cos(half_wp), 0.0, 0.0, math.sin(half_wp)], dtype=np.float64),
            _CANONICAL_Q,
        )
    else:
        dz_rot = (yaw_cur + dir_sign * step_rad) - yaw_des
        q_step = _qmul_np(
            np.array([math.cos(0.5 * dz_rot), 0.0, 0.0, math.sin(0.5 * dz_rot)], dtype=np.float64),
            q_des,
        )
    return _qnorm_np(q_step)


def _point_in_box_2d(
    pt_xy: np.ndarray, box: np.ndarray, pad: float = 0.0, wall_half: float = 0.006
) -> bool:
    """Return True if 2D point pt_xy lies inside oriented box [cx, cy, yaw, hx, hy, ...] + pad."""
    dx = float(pt_xy[0]) - float(box[0])
    dy = float(pt_xy[1]) - float(box[1])
    c, s = math.cos(float(box[2])), math.sin(float(box[2]))
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    return abs(lx) <= float(box[3]) + wall_half + pad and abs(ly) <= float(box[4]) + wall_half + pad


def _segment_crosses_box_2d(
    p0_xy: np.ndarray, p1_xy: np.ndarray, box: np.ndarray, pad: float = 0.0, wall_half: float = 0.006
) -> bool:
    """Return True if the 2D transport segment p0_xy -> p1_xy passes over an oriented box."""
    cx, cy, yaw = float(box[0]), float(box[1]), float(box[2])
    ex = float(box[3]) + wall_half + pad
    ey = float(box[4]) + wall_half + pad
    if ex < 0.0 or ey < 0.0:
        return False
    c, s = math.cos(yaw), math.sin(yaw)
    dx0, dy0 = float(p0_xy[0]) - cx, float(p0_xy[1]) - cy
    dx1, dy1 = float(p1_xy[0]) - cx, float(p1_xy[1]) - cy
    lx0, ly0 = c * dx0 + s * dy0, -s * dx0 + c * dy0
    lx1, ly1 = c * dx1 + s * dy1, -s * dx1 + c * dy1
    seg_len = math.hypot(lx1 - lx0, ly1 - ly0)
    if seg_len < 1e-9:
        return abs(lx0) <= ex and abs(ly0) <= ey
    t_lo = 0.0
    t_hi = max(0.0, 1.0 - 0.012 / seg_len)
    for p0, p1, lim in ((lx0, lx1, ex), (ly0, ly1, ey)):
        d = p1 - p0
        if abs(d) < 1e-12:
            if abs(p0) > lim:
                return False
            continue
        inv_d = 1.0 / d
        t1 = (-lim - p0) * inv_d
        t2 = (lim - p0) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > t_lo:
            t_lo = t1
        if t2 < t_hi:
            t_hi = t2
        if t_lo > t_hi:
            return False
    return True


def _packet_tilt_deg(place_q: np.ndarray, pick_q: np.ndarray) -> float:
    """Return vertical tilt angle (deg) of the held packet relative to its source grasp."""
    fp = _qnorm_np(_qmul_np(_qnorm_np(np.asarray(place_q, dtype=np.float64)), _qconj_np(_qnorm_np(np.asarray(pick_q, dtype=np.float64)))))
    z_w = _qrot_np(fp, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    return math.degrees(math.acos(max(-1.0, min(1.0, float(z_w[2])))))


def _blend_quat_np(q0: np.ndarray, q1: np.ndarray, w: float) -> np.ndarray:
    """Hemisphere-aligned normalized linear blend (1 - w) * q0 + w * q1."""
    a = _qnorm_np(np.asarray(q0, dtype=np.float64))
    b = _qnorm_np(np.asarray(q1, dtype=np.float64))
    if w >= 0.999:
        return b
    if w <= 0.001:
        return a
    if float(np.dot(a, b)) < 0.0:
        a = -a
    return _qnorm_np((1.0 - w) * a + w * b)


def _condition_twobox_transport_pose(
    place: np.ndarray,
    place_q: np.ndarray,
    pick_q: np.ndarray,
    group_local: np.ndarray,
    grasp_pinch: np.ndarray,
    count: float,
    target_yaw: float,
    placement_local_y: float,
    inner_hy: float,
    transport_lowered: float,
    jaw_open_obs: float,
    *,
    adjacent_occupied: bool = False,
    col_side: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Condition risky static two-box far-transport poses across all target yaws.

    Returns None immediately (zero intervention) when continuous 7-DoF descent is clean
    and held-packet tilt is not a drop hazard. When a steep far-source grasp was flattened
    on the direct branch (e.g. FX00076 spare, FX00095 target, F29 spare), when placing a
    multi-cookie packet adjacent to an already-occupied column with lateral tilt > 10 deg,
    or when continuous 7-DoF limits fail, jointly searches direct and 180-deg Z-flipped
    pitch blends (preserving exact packet centre and verifying q5 seam margin + +45 mm
    rim clearance) before falling back to minimal tool-Z tilt conditioning.
    """
    cur_place = np.asarray(place, dtype=np.float64)
    cur_q = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    pick_qn = _qnorm_np(np.asarray(pick_q, dtype=np.float64))
    gl = np.asarray(group_local, dtype=np.float64)
    pinch = np.asarray(grasp_pinch, dtype=np.float64)

    d_eval = _eval_7dof_descent(cur_place, cur_q)
    d_min, d_q5_045, _, d_r0, d_r45, _, d_need_lower = d_eval
    cur_tilt = _packet_tilt_deg(cur_q, pick_qn)

    deep_or_offset = (float(pinch[0]) < -0.010) or (float(pinch[2]) > 0.0115)
    tilt_risk = (float(count) >= 1.5) and (
        (cur_tilt > 28.0)
        or (cur_tilt > 20.0 and deep_or_offset)
        or (bool(adjacent_occupied) and cur_tilt > 10.0)
    )
    reach_ok = (d_min >= 0.020) and (d_q5_045 >= 0.30) and (d_r0 >= 0.302) and (d_r45 >= 0.302)
    hover_ok = (float(transport_lowered) > 0.5) or (not d_need_lower)

    if reach_ok and hover_ok and (not tilt_risk):
        return None

    # Only +82 mm hover saturates while 0..45 mm descent and tilt are clean: lower to +45 mm.
    if reach_ok and (not tilt_risk) and d_need_lower and (float(transport_lowered) < 0.5):
        if _transport_hover_clear(cur_place, cur_q, pick_qn, gl, count, jaw_open_obs):
            return cur_place.copy(), cur_q.copy(), True

    centre = cur_place + _qrot_np(cur_q, gl)
    half_y = 0.5 * float(target_yaw)
    qyaw = np.array([math.cos(half_y), 0.0, 0.0, math.sin(half_y)], dtype=np.float64)
    q_dir_pick = _qnorm_np(_qmul_np(qyaw, pick_qn))
    q_opp_pick = _qnorm_np(_qmul_np(_FLIP_Z_Q, q_dir_pick))
    q_dir_0 = _qnorm_np(_qmul_np(qyaw, _CANONICAL_Q))
    q_opp_0 = _qnorm_np(_qmul_np(_FLIP_Z_Q, q_dir_0))

    min_slack_req = 0.022 if tilt_risk else 0.020
    min_q5_req = 0.35
    min_tilt_reduce = min(8.0, 0.5 * cur_tilt) if bool(adjacent_occupied) else 8.0
    cy_box = math.cos(float(target_yaw))
    sy_box = math.sin(float(target_yaw))
    col_s = float(col_side)
    weights = (
        (1.0, 0.85, 0.70, 0.55, 0.45, 0.35, 0.25)
        if tilt_risk
        else (1.0, 0.85, 0.70, 0.55, 0.45, 0.35, 0.25, 0.10, 0.0)
    )
    if tilt_risk and adjacent_occupied:
        # A 15% wrist blend step skips a 6–9 degree band for far reaches.
        # Test the intervening angles first so we keep a near-upright seat.
        weights = (1.0, .95, .90, .85, .83, .81, .79, .77, .75, .70, .65, .60, .55, .45, .35, .25)
    for w in weights:
        best_hi = None
        best_lo = None
        for q_zero, q_pk, is_opp in ((q_dir_0, q_dir_pick, False), (q_opp_0, q_opp_pick, True)):
            q_c = _blend_quat_np(q_zero, q_pk, w)
            c_tilt = _packet_tilt_deg(q_c, pick_qn)
            if tilt_risk and reach_ok and c_tilt > cur_tilt - min_tilt_reduce:
                continue
            p_c = centre - _qrot_np(q_c, gl)
            c_min, c_q5_045, c_q5_all, c_r0, c_r45, _, c_lower = _eval_7dof_descent(p_c, q_c)
            if (
                c_min < min_slack_req
                or c_q5_045 < min_q5_req
                or c_r0 < 0.302
                or c_r45 < 0.302
                or c_r0 >= _ARM_R_MAX - 0.001
                or c_r45 >= _ARM_R_MAX - 0.001
            ):
                continue
            use_low = c_lower or (c_q5_all < 0.30)
            lean_pen = 0.0
            if bool(adjacent_occupied) and abs(col_s) > 0.5 and c_tilt > 4.0:
                fp_c = _qnorm_np(_qmul_np(q_c, _qconj_np(pick_qn)))
                z_top = _qrot_np(fp_c, np.array([0.0, 0.0, 1.0], dtype=np.float64))
                lean_x = float(z_top[0]) * cy_box + float(z_top[1]) * sy_box
                if lean_x * col_s < -0.05:
                    lean_pen = -0.20
            score = (0.0 if not is_opp else -0.005) + c_min + lean_pen
            if use_low:
                if not _transport_hover_clear(p_c, q_c, pick_qn, gl, count, jaw_open_obs):
                    continue
                if best_lo is None or score > best_lo[0]:
                    best_lo = (score, p_c, q_c, True)
            else:
                if best_hi is None or score > best_hi[0]:
                    best_hi = (score, p_c, q_c, False)
        if best_hi is not None:
            return best_hi[1], best_hi[2], best_hi[3]
        if best_lo is not None:
            return best_lo[1], best_lo[2], best_lo[3]

    if not reach_ok:
        cp, cq, c_low = _condition_maxyaw_place(
            cur_place, cur_q, pick_qn, gl, count, target_yaw, placement_local_y, inner_hy,
        )
        cm, cq5, _, _, _, _, _ = _eval_7dof_descent(cp, cq)
        if cm > d_min + 0.010 or (d_q5_045 < 0.30 and cq5 > d_q5_045 + 0.30):
            if (not c_low) or _transport_hover_clear(cp, cq, pick_qn, gl, count, jaw_open_obs):
                return cp, cq, c_low
    return None


def _condition_tilted_single_place(
    place: np.ndarray,
    place_q: np.ndarray,
    pick_q: np.ndarray,
    group_local: np.ndarray,
    target_yaw: float,
    jaw_open_obs: float,
    *,
    angled_src_yaw: float = 0.0,
    seat_dz: float = 0.0,
    cur_joints: np.ndarray | None = None,
    wall_check=None,
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Recover an upright (or minimum-tilt) 7-DoF placement for a large-angle single cookie.

    When a far-column pitched pick (e.g. Col 2/3 at -25..-57 deg) was decoupled to a shallow
    or 0-deg placement quaternion because unflipped steep pitch hit the inner elbow stop on a
    left-shifted target, the held single cookie enters Phase 9 tilted 20-45 deg in X-Z so its
    projected length exceeds the 54 mm column width and props up on the rim (~28 mm, ~25 deg).
    Exploiting 180-deg vertical symmetry around the exact held-cookie centre converts the
    inward -X wrist offset into an outward +X wrist offset deep inside the 7-DoF workspace,
    yielding 0-deg insertion across all target yaws (with q5 seam protection in Phase 8).

    Returns None immediately (zero intervention) for normal upright singles (tilt <= 14 deg)
    and for roll-pinched leaning-cookie grasps (|xt_pick[2]| >= 0.08).
    """
    if cur_joints is not None and len(cur_joints) >= 4 and float(cur_joints[3]) > 0.01:
        return None

    cur_place = np.asarray(place, dtype=np.float64)
    cur_q = _qnorm_np(np.asarray(place_q, dtype=np.float64))
    pick_qn = _qnorm_np(np.asarray(pick_q, dtype=np.float64))
    gl = np.asarray(group_local, dtype=np.float64)

    # Never alter roll-pinched leaning-cookie grasps whose pick->place rotation intentionally
    # straightens a leaning cookie upright in the target tray.
    R_pick = _quat_to_mat_np(pick_qn)
    if abs(float(R_pick[2, 0])) >= 0.08:
        return None

    cur_tilt = _packet_tilt_deg(cur_q, pick_qn)
    if cur_tilt <= 14.0:
        return None

    centre = cur_place + _qrot_np(cur_q, gl)
    eff_yaw = float(target_yaw) - float(angled_src_yaw)
    half_eff = 0.5 * eff_yaw
    qyaw_eff = np.array([math.cos(half_eff), 0.0, 0.0, math.sin(half_eff)], dtype=np.float64)
    q_dir_pick = _qnorm_np(_qmul_np(qyaw_eff, pick_qn))
    q_opp_pick = _qnorm_np(_qmul_np(_FLIP_Z_Q, q_dir_pick))

    half_ty = 0.5 * float(target_yaw)
    qyaw_t = np.array([math.cos(half_ty), 0.0, 0.0, math.sin(half_ty)], dtype=np.float64)
    q_dir_0 = _qnorm_np(_qmul_np(qyaw_t, _CANONICAL_Q))
    q_opp_0 = _qnorm_np(_qmul_np(_FLIP_Z_Q, q_dir_0))

    z_seat = max(0.0, float(seat_dz))
    weights = (1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.35)
    for min_slack, min_q5, min_r in ((0.020, 0.35, 0.304), (0.012, 0.22, 0.302)):
        for w in weights:
            best_hi = None
            best_lo = None
            for q_zero, q_pk, is_opp in ((q_dir_0, q_dir_pick, False), (q_opp_0, q_opp_pick, True)):
                q_c = _blend_quat_np(q_zero, q_pk, w)
                c_tilt = _packet_tilt_deg(q_c, pick_qn)
                if c_tilt > cur_tilt - 6.0:
                    continue
                p_c = centre - _qrot_np(q_c, gl)

                R_c = _quat_to_mat_np(q_c)
                uy_c = R_c[:, 1]
                cos_t = -float(uy_c[2])
                if cos_t <= 0.30:
                    continue
                sin_t = math.sqrt(max(0.0, 1.0 - float(uy_c[2]) ** 2))
                pad_z = float(p_c[2]) + float(_PAD_OFFSET[1]) * float(uy_c[2]) + z_seat
                z_base = pad_z + 0.040324 * cos_t - 0.043 * sin_t
                z_pad_bot = pad_z - 0.01675 * cos_t - 0.010 * sin_t
                if z_base < 0.778 or z_pad_bot < 0.757:
                    continue

                wall_pen = 0.0
                if wall_check is not None:
                    w_hit, w_ok = wall_check(p_c, q_c)
                    if not w_ok:
                        continue
                    if w_hit:
                        wall_pen = -0.05

                c_min, c_q5_045, c_q5_all, c_r0, c_r45, _, c_lower = _eval_7dof_descent(
                    p_c, q_c, seat_dz=z_seat
                )
                if (
                    c_min < min_slack
                    or c_q5_045 < min_q5
                    or c_r0 < min_r
                    or c_r45 < min_r
                    or c_r0 >= _ARM_R_MAX - 0.001
                    or c_r45 >= _ARM_R_MAX - 0.001
                ):
                    continue

                use_low = c_lower or (c_q5_all < 0.30) or (min(c_r0, c_r45) < 0.304)
                score = (0.0 if not is_opp else -0.005) + c_min + wall_pen
                if use_low:
                    if not _transport_hover_clear(p_c, q_c, pick_qn, gl, 1.0, jaw_open_obs):
                        continue
                    if best_lo is None or score > best_lo[0]:
                        best_lo = (score, p_c, q_c, True)
                else:
                    if best_hi is None or score > best_hi[0]:
                        best_hi = (score, p_c, q_c, False)
            if best_hi is not None:
                return best_hi[1], best_hi[2], best_hi[3]
            if best_lo is not None:
                return best_lo[1], best_lo[2], best_lo[3]
    return None


def _seat_between_walls(centre, pick_q, group_local, jaw, n, box, hx, hy, side):
    """Search a small wrist cone when pitch alone cannot clear the other stack.

    The 3D extents are projected onto both box axes. The long edge has little
    clearance against a neighbouring column and the short edge may face a wall.
    Discard orientations that exceed either margin, including during descent.
    """
    yaw = float(box[2])
    co, si = math.cos(yaw), math.sin(yaw)
    dx, dy = centre[0] - box[0], centre[1] - box[1]
    cx, cy = co * dx + si * dy, co * dy - si * dx
    if abs(cx) < .015 or cx * side <= 0 or abs(cy) + n * (.019 / 6.) >= hy:
        return None
    mid = side * (.5 * hx)
    c = centre.copy()
    c[:2] += (mid - cx) * np.array([co,si])
    yaw_q = np.array([math.cos(yaw*.5), 0., 0., math.sin(yaw*.5)])
    hh = np.array([.025, n * (.019 / 6.), .0125])
    best = None
    for yaw_deg in (0., 1., -1., 2., -2.):
        yaw_h = math.radians(yaw_deg)*.5
        zrot = np.array([math.cos(yaw_h),0.,0.,math.sin(yaw_h)])
        for pitch, roll in ((7.,3.), (8.,4.), (9.,3.5), (8.5,4.5), (7.,6.5), (8.,5.5)):
            for sign in (1., -1.):
                a = math.radians(pitch)*.5
                b = sign*math.radians(roll)*.5
                xrot = np.array([math.cos(b),math.sin(b),0.,0.])
                yrot = np.array([math.cos(a),0.,math.sin(a),0.])
                tilt = _qmul_np(zrot,_qmul_np(xrot,yrot))
                proj = _quat_to_mat_np(tilt)
                radius = np.abs(proj) @ hh
                if radius[0] + .00065 > abs(mid) or abs(cy) + radius[1] + .00065 > hy:
                    continue
                for flipped in (False, True):
                    rel = _qmul_np(_FLIP_Z_Q,tilt) if flipped else tilt
                    cand = _qnorm_np(_qmul_np(yaw_q,_qmul_np(rel,pick_q)))
                    pos = c - _qrot_np(cand,group_local)
                    slack,q5,q5_full,d0,d45,_,lower = _eval_7dof_descent(pos,cand)
                    if (slack < .022 or q5 < .35 or min(d0,d45) < .302
                            or max(d0,d45) >= _ARM_R_MAX-.001):
                        continue
                    low = lower or q5_full < .30
                    if low and not _transport_hover_clear(pos,cand,pick_q,group_local,n,jaw):
                        continue
                    # Prefer a small turn away from the filled column, with a
                    # genuine descent margin even when the hover must be lower.
                    inward = (1. if flipped else -1.)*side*proj[0,2]
                    cost = math.hypot(pitch,roll) + .25*abs(yaw_deg) + 4.*max(0.,inward) - min(slack,.08)*3.
                    if best is None or cost < best[0]:
                        best = (cost,pos,cand,low)
        if best is not None and abs(yaw_deg) < .5:
            break
    return None if best is None else best[1:]


def _level_packet(mc, jaw, offset=None):
    if _packet_tilt_deg(mc.place_q,mc.pick_q) < 15.:
        return None
    center = mc.place + _qrot_np(mc.place_q,mc.group_local)
    byaw = float(mc.target_yaw)
    if offset is not None:
        center[:2] += offset
    # Both ends look alike. Rotating the wrist through the other end of
    # the tray can restore shoulder room without tipping the load over.
    for deg in (0., 3., 5., 7., 8., 9., 10., 12., 14.):
        a=math.radians(deg)*.5
        q=_qmul_np(np.array([math.cos(a),0.,math.sin(a),0.]),mc.pick_q)
        for angle in (byaw,byaw+math.pi):
            qz=np.array([math.cos(angle*.5),0.,0.,math.sin(angle*.5)])
            rot=_qmul_np(qz,q)
            if np.dot(rot,mc.pick_q)<0.:rot=-rot
            tgt=center-_qrot_np(rot,mc.group_local)
            slack,wrist,top,r0,r45,_,lower=_eval_7dof_descent(tgt,rot)
            if slack<.012 or wrist<.19 or min(r0,r45)<.296:continue
            lower = lower or top<.19
            if lower and not _transport_hover_clear(tgt,rot,mc.pick_q,mc.group_local,mc.count,jaw):continue
            return tgt,rot,float(lower),deg
    return None

def _redirect_moved_packet(mc, jaw):
    # The original grasp was chosen for a different destination. A small
    # tip toward the base can bring the new seat back inside arm reach.
    tilt = _packet_tilt_deg(mc.place_q, mc.pick_q)
    if tilt < 15. and _eval_7dof_descent(mc.place,mc.place_q)[0] >= -.015:
        return None
    center = mc.place + _qrot_np(mc.place_q,mc.group_local)
    for deg in (6., 8., 10., 12., 14.):
        a = math.radians(deg)*.5
        c, s = math.cos(a), math.sin(a)
        for angle in (mc.target_yaw,mc.target_yaw+math.pi):
            z = np.array([math.cos(angle*.5),0.,0.,math.sin(angle*.5)])
            for x, y in ((0.,-1.),(1.,0.),(-1.,0.),(0.,1.)):
                q = _qmul_np(z,_qmul_np(np.array([c,x*s,y*s,0.]),mc.pick_q))
                if float(q @ mc.pick_q)<0.:q = -q
                pos = center - _qrot_np(q,mc.group_local)
                slack,wrist,top,r0,r45,_,low = _eval_7dof_descent(pos,q)
                if slack < .03 or wrist < .20 or min(r0,r45)<.296:continue
                if low and not _transport_hover_clear(pos,q,mc.pick_q,mc.group_local,mc.count,jaw):continue
                clearance = (.00316667*mc.count if x else .022)*2.*s*c
                return pos,q,float(low),clearance
    return None
