"""Update the free-drag controller from two public front-camera images.

The two exposures straddle an editor action at the same arm posture.  No world
coordinates or object labels cross the editor/controller boundary.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product
import math
import numpy as np
import torch
import torch.nn.functional as F
try:
    import cv2
except ImportError:
    cv2 = None

from native_nn.control import normalized, qconj, qerr_local, qmul, qrotate
from native_nn.v27_fast_actor import (
    _FK_AXES,
    _FK_BASE,
    _FK_ORIGINS,
    _FK_TOOL_OFFSET,
    _PAD_OFFSET,
    _qconj_np,
    _qmul_np,
    _qrot_np,
    fast_color_features_tensor,
)
from native_nn.vision import (
    CAMERA_POSITION,
    SIZE,
    SOURCE_HALF,
    TARGET_BODY_Z,
    TARGET_RIM_Z,
    WALL_HALF,
    _hull_indices,
)


def _front(policy, frame):
    t = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float()[None].to(policy.device)
    s = policy.state
    if float(s["calibration_active"][0, 0]) > .5:
        h = s["calibration_front_h"].reshape(1, 3, 3).to(t)
        pts = policy._fast_vision._renderer.front_plane_queries.to(t)
        uv = torch.einsum("bij,hwj->bhwi", h, pts)
        t = F.grid_sample(t, uv[..., :2] / torch.where(uv[..., 2:].abs() < 1e-8,
                          torch.ones_like(uv[..., 2:]), uv[..., 2:]), align_corners=True)
    return t if t.shape[-2:] == (SIZE, SIZE) else F.interpolate(t, (SIZE, SIZE), mode="bilinear", align_corners=False)


def _rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _wrap_yaw(angle):
    a = float(angle)
    while a > 0.5 * math.pi:
        a -= math.pi
    while a < -0.5 * math.pi:
        a += math.pi
    return a


def _tray_hull_mask(pose, pad_px=8):
    x, y, a, hx, hy = map(float, pose[:5])
    return _hull_mask_256(
        x, y, a, hx + WALL_HALF, hy + WALL_HALF, (TARGET_BODY_Z, TARGET_RIM_Z), dilate_px=pad_px,
    )


_CANONICAL_Q = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
_DEFAULT_GROUP_LOCAL = np.array([0.0, -0.004676, 0.0], dtype=np.float64)
_COOKIE_HALF_W = 0.022
_COOKIE_HALF_T = 0.019 / 6.0
_COOKIE_HALF_H = 0.0125


def _held_packet_pose(policy):
    """Return (held_count, group_local, pick_q) during lift/transport/place phases."""
    mc = getattr(policy, "_motion_cache", None)
    if mc is not None and mc.valid:
        if mc.phase_idx in (7, 8, 9):
            return float(mc.count), getattr(mc, "group_local", None), getattr(mc, "pick_q", None)
        return 0.0, None, None
    state = getattr(policy, "state", None)
    if state is not None and "phase" in state and "count" in state:
        ph = int(state["phase"][0].argmax().item())
        if ph in (7, 8, 9):
            cnt = float(state["count"][0, 0].item())
            if "pick_q" in state and "grasp_pinch" in state:
                pq = state["pick_q"][0].detach().cpu().numpy().astype(np.float64)
                if pq.shape == (4,) and float(np.dot(pq, pq)) > 1e-8:
                    pq = pq / math.sqrt(float(np.dot(pq, pq)))
                    gp = state["grasp_pinch"][0].detach().cpu().numpy().astype(np.float64)
                    return cnt, _PAD_OFFSET - _qrot_np(_qconj_np(pq), gp), pq
            return cnt, None, None
    return 0.0, None, None


def _held_packet_count(policy):
    """Return held cookie count during lift/transport/place phases, else 0."""
    return _held_packet_pose(policy)[0]


def _arm_mask(eef_pose, arm_joints=None, pad_m=0.012, *, held_count=0.0, group_local=None, pick_q=None):
    """Project the left arm, wrist camera, gripper and held packet into calibrated front RGB."""
    if cv2 is None or eef_pose is None:
        return None
    from .demo_policy import _CAM_FOCAL, _CAM_ROT_NP, _project_np_fast
    pos = np.asarray(eef_pose[:3], dtype=np.float64)
    q = np.asarray(eef_pose[3:7], dtype=np.float64)
    if pos.shape != (3,) or q.shape != (4,) or float(np.dot(q, q)) < 1e-8:
        return None
    q = q / math.sqrt(float(np.dot(q, q)))
    tip = pos + _qrot_np(q, np.array([0., 0.028, 0.], dtype=np.float64))
    palm = pos + _qrot_np(q, np.array([0., -0.085, 0.], dtype=np.float64))
    wrist = pos - _qrot_np(q, _FK_TOOL_OFFSET)
    cam = pos + _qrot_np(q, np.array([0., -0.10, 0.085], dtype=np.float64))
    segments = [
        (tip, palm, 0.036 + pad_m),
        (palm, wrist, 0.038 + pad_m),
        (palm, cam, 0.030 + pad_m),
    ]
    if arm_joints is not None and len(arm_joints) >= 7:
        jpos = _FK_BASE.copy()
        jquat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        pts = []
        for i in range(7):
            jpos = jpos + _qrot_np(jquat, _FK_ORIGINS[i])
            pts.append(jpos.copy())
            ha = 0.5 * float(arm_joints[i])
            ax = _FK_AXES[i]
            rot = np.array(
                [math.cos(ha), math.sin(ha) * ax[0], math.sin(ha) * ax[1], math.sin(ha) * ax[2]],
                dtype=np.float64,
            )
            jquat = _qmul_np(jquat, rot)
        for p0, p1 in zip(pts[1:-1], pts[2:]):
            segments.append((p0, p1, 0.042 + pad_m))
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    back = _CAM_ROT_NP[:, 2]
    for p0, p1, radius in segments:
        d0 = float(np.dot(CAMERA_POSITION - p0, back))
        d1 = float(np.dot(CAMERA_POSITION - p1, back))
        if min(d0, d1) <= 0.15:
            continue
        uv = _project_np_fast(np.stack((p0, p1), axis=0))
        if not np.all(np.isfinite(uv)) or float(np.max(np.abs(uv))) > 4096.0:
            continue
        depth = 0.5 * (d0 + d1)
        r_px = max(3, int(math.ceil(radius * _CAM_FOCAL / depth)))
        pt0 = (int(round(float(uv[0, 0]))), int(round(float(uv[0, 1]))))
        pt1 = (int(round(float(uv[1, 0]))), int(round(float(uv[1, 1]))))
        cv2.line(mask, pt0, pt1, 1, thickness=2 * r_px)
    if float(held_count) > 0.5:
        # Project the exact 3D held cookie stack OBB (44 mm width x N*6.33 mm stack x 25 mm height)
        # around the CAD packet center so wide/pitched packets match their true image footprint.
        hx = _COOKIE_HALF_W + float(pad_m)
        hy = float(held_count) * _COOKIE_HALF_T + float(pad_m)
        hz = _COOKIE_HALF_H + float(pad_m)
        if hx > 0.0 and hy > 0.0 and hz > 0.0:
            gl = _DEFAULT_GROUP_LOCAL
            if group_local is not None:
                gl_arr = np.asarray(group_local, dtype=np.float64)
                if gl_arr.shape == (3,) and np.all(np.isfinite(gl_arr)):
                    gl = gl_arr
            pq = _CANONICAL_Q
            if pick_q is not None:
                pq_arr = np.asarray(pick_q, dtype=np.float64)
                if pq_arr.shape == (4,) and float(np.dot(pq_arr, pq_arr)) > 1e-8:
                    pq = pq_arr / math.sqrt(float(np.dot(pq_arr, pq_arr)))
            center_w = pos + _qrot_np(q, gl)
            q_pkt = _qmul_np(q, _qconj_np(pq))
            corners = np.array(
                [
                    center_w + _qrot_np(q_pkt, np.array([sx * hx, sy * hy, sz * hz], dtype=np.float64))
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                    for sz in (-1.0, 1.0)
                ],
                dtype=np.float64,
            )
            depths = (CAMERA_POSITION[None, :] - corners) @ back
            if float(depths.min()) > 0.15:
                uv_pkt = _project_np_fast(corners)
                if np.all(np.isfinite(uv_pkt)) and float(np.max(np.abs(uv_pkt))) <= 4096.0:
                    poly = np.rint(uv_pkt[_hull_indices(uv_pkt)]).astype(np.int32)
                    if len(poly) >= 3:
                        cv2.fillConvexPoly(mask, poly, 1)
    return mask > 0


def _rim_occlusion(mask, pose):
    """Return (mean_occluded, max_wall_occluded) over the four tray rim strips."""
    if mask is None:
        return 0.0, 0.0
    from .demo_policy import _project_np_fast
    x, y, a, hx, hy = map(float, pose[:5])
    c, s = math.cos(a), math.sin(a)
    along = np.linspace(-0.83, 0.83, 15, dtype=np.float64)
    walls = (
        (np.full_like(along, hx), along * hy),
        (np.full_like(along, -hx), along * hy),
        (along * hx, np.full_like(along, hy)),
        (along * hx, np.full_like(along, -hy)),
    )
    rates = []
    for lx, ly in walls:
        wx = x + c * lx - s * ly
        wy = y + s * lx + c * ly
        uv = np.rint(_project_np_fast(np.column_stack((wx, wy, np.full_like(wx, TARGET_RIM_Z))))).astype(int)
        inside = np.all((uv >= 0) & (uv < SIZE), axis=1)
        if not inside.any():
            rates.append(0.0)
            continue
        pix = uv[inside]
        rates.append(float(mask[pix[:, 1], pix[:, 0]].mean()))
    return float(sum(rates) / 4.0), float(max(rates))


def _schedule_recheck(policy, index, pose, eef, arm_roi, arm_tight, unchanged, *, failed=False):
    pending = getattr(policy, "_recheck_moved_target", None)
    if pending is None:
        return
    idx = int(index)
    if eef is None:
        motion = getattr(policy, "_motion_cache", None)
        if motion is not None and motion.valid:
            eef = motion.last_eef
        elif "last_eef" in policy.state:
            eef = policy.state["last_eef"][0].detach().cpu().numpy()
    clipped = _box_left_u(
        float(pose[0]), float(pose[1]), float(pose[2]),
        float(pose[3]) + WALL_HALF, float(pose[4]) + WALL_HALF,
    ) < 12.0
    if failed:
        pending[idx] = {
            "index": idx,
            "edit_occ": 1.0,
            "edit_mean": 1.0,
            "edit_eef": (float(eef[0]), float(eef[1])) if eef is not None else None,
            "done_transport": False,
            "failed": True,
            "clipped": bool(clipped),
        }
        return
    arm_occ = (arm_roi & unchanged) if (arm_roi is not None and unchanged is not None) else None
    m1, x1 = _rim_occlusion(arm_occ, pose)
    m2, x2 = _rim_occlusion(arm_tight, pose)
    occ_mean = max(m1, m2)
    occ_max = max(x1, x2)
    arm_near = (
        eef is not None
        and (
            float(eef[1]) < 0.23
            or math.hypot(float(eef[0]) - float(pose[0]), float(eef[1]) - float(pose[1])) < 0.16
        )
    )
    if occ_max >= 0.20 or occ_mean >= 0.08 or arm_near:
        pending[idx] = {
            "index": idx,
            "edit_occ": float(occ_max),
            "edit_mean": float(occ_mean),
            "edit_eef": (float(eef[0]), float(eef[1])) if eef is not None else None,
            "done_transport": False,
            "failed": False,
            "clipped": bool(clipped),
        }
    else:
        pending.pop(idx, None)


def _changed(image, pose, hx, hy, project):
    # Count changed pixels on the old footprint, not on the hand.
    u, v = np.meshgrid(np.linspace(-hx, hx, 33), np.linspace(-hy, hy, 25))
    xy = np.stack((u.ravel(), v.ravel()), axis=1) @ _rotation(pose[2]).T + pose[:2]
    uv = np.rint(project(np.column_stack((xy, np.full(len(xy), .776))))).astype(int)
    inside = np.all((uv >= 0) & (uv < SIZE), axis=1)
    pix = uv[inside]
    return float(image[pix[:, 1], pix[:, 0]].sum()) / max(1, len(pix))


def _sample_bilinear(img, u, v):
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    du = u - u0
    dv = v - v0
    u0c = np.clip(u0, 0, SIZE - 1)
    v0c = np.clip(v0, 0, SIZE - 1)
    u1c = np.clip(u0 + 1, 0, SIZE - 1)
    v1c = np.clip(v0 + 1, 0, SIZE - 1)
    return (
        img[v0c, u0c] * (1.0 - du) * (1.0 - dv)
        + img[v0c, u1c] * du * (1.0 - dv)
        + img[v1c, u0c] * (1.0 - du) * dv
        + img[v1c, u1c] * du * dv
    )


def _hull_poly_256(cx, cy, yaw, hx_o, hy_o, z_vals=(TARGET_BODY_Z, TARGET_RIM_Z)):
    from .demo_policy import _project_np_fast

    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.array(
        [(cx + c * u - s * v, cy + s * u + c * v, z)
         for u in (-hx_o, hx_o) for v in (-hy_o, hy_o) for z in z_vals],
        dtype=np.float64,
    )
    uv = _project_np_fast(pts)
    return uv[_hull_indices(uv)]


def _hull_mask_256(cx, cy, yaw, hx_o, hy_o, z_vals=(TARGET_BODY_Z, TARGET_RIM_Z), dilate_px=0):
    poly = _hull_poly_256(cx, cy, yaw, hx_o, hy_o, z_vals)
    if cv2 is not None:
        mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(poly).astype(np.int32), 1)
        if dilate_px > 0:
            k = 2 * int(dilate_px) + 1
            mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
        return mask > 0
    out = np.zeros((SIZE, SIZE), dtype=bool)
    x0 = max(0, int(math.floor(float(poly[:, 0].min()) - dilate_px - 1)))
    x1 = min(SIZE - 1, int(math.ceil(float(poly[:, 0].max()) + dilate_px + 1)))
    y0 = max(0, int(math.floor(float(poly[:, 1].min()) - dilate_px - 1)))
    y1 = min(SIZE - 1, int(math.ceil(float(poly[:, 1].max()) + dilate_px + 1)))
    if x1 < x0 or y1 < y0:
        return out
    edge = np.roll(poly, -1, axis=0) - poly
    elen = np.maximum(np.linalg.norm(edge, axis=1), 1e-8)
    xx = np.arange(x0, x1 + 1, dtype=np.float64)[None, None, :]
    yy = np.arange(y0, y1 + 1, dtype=np.float64)[None, :, None]
    sd = (edge[:, 0:1, None] * (yy - poly[:, 1:2, None])
          - edge[:, 1:2, None] * (xx - poly[:, 0:1, None])) / elen[:, None, None]
    out[y0:y1 + 1, x0:x1 + 1] = np.all(sd >= -(0.5 + dilate_px), axis=0)
    return out


def _box_left_u(cx, cy, yaw, hx_o, hy_o):
    from .demo_policy import _project_np_fast

    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.array(
        [(cx + c * u - s * v, cy + s * u + c * v, TARGET_RIM_Z)
         for u in (-hx_o, hx_o) for v in (-hy_o, hy_o)],
        dtype=np.float64,
    )
    return float(_project_np_fast(pts)[:, 0].min())


def _shadow_corners_local(hx_o, hy_o, yaw, cx, cy, z_lo=TARGET_BODY_Z, z_hi=TARGET_RIM_Z):
    cc, ss = math.cos(yaw), math.sin(yaw)
    dcx, dcy = float(CAMERA_POSITION[0]) - cx, float(CAMERA_POSITION[1]) - cy
    sx = 1.0 if (cc * dcx + ss * dcy) >= 0.0 else -1.0
    sy = 1.0 if (-ss * dcx + cc * dcy) >= 0.0 else -1.0
    top4 = [(-hx_o, -hy_o, z_hi), (-hx_o, hy_o, z_hi), (hx_o, -hy_o, z_hi), (hx_o, hy_o, z_hi)]
    bx2 = [(sx * hx_o, -hy_o, z_lo), (sx * hx_o, hy_o, z_lo)]
    by2 = [(-hx_o, sy * hy_o, z_lo), (hx_o, sy * hy_o, z_lo)]
    return (
        np.array(top4 + bx2 + by2, dtype=np.float64),
        np.array(top4 + bx2, dtype=np.float64),
        np.array(top4 + by2, dtype=np.float64),
    ), sx, sy


def _outline_from_corners(corners_local, yaw, cx, cy, count=48):
    from .demo_policy import _project_np_fast

    cc, ss = math.cos(yaw), math.sin(yaw)
    rot = np.array([[cc, -ss, 0.0], [ss, cc, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    uv = _project_np_fast(corners_local @ rot.T + np.array([cx, cy, TARGET_BODY_Z], dtype=np.float64))
    ids = _hull_indices(uv)
    outline = uv[ids]
    outline_next = np.roll(outline, -1, axis=0)
    edge = outline_next - outline
    length = np.maximum(np.linalg.norm(edge, axis=1), 1e-8)
    ends = np.cumsum(length)
    d = (np.arange(count) + 0.5) * ends[-1] / count
    k = np.minimum(np.searchsorted(ends, d), len(ids) - 1)
    t = (d - (ends - length)[k]) / length[k]
    ids_arr = np.asarray(ids, dtype=np.intp)
    ids_next = np.roll(ids_arr, -1)
    c0 = corners_local[ids_arr[k]]
    c1 = corners_local[ids_next[k]]
    local = c0 * (1.0 - t[:, None]) + c1 * t[:, None]
    local_tangent = c1 - c0
    return local, local_tangent


def _clear_mask_np(xyy, hy_m, src, other):
    from .pair_rims import _gap

    x, y, a = xyy[:, 0], xyy[:, 1], xyy[:, 2]
    ok = (
        (x >= -0.052) & (x <= 0.162)
        & (y >= -0.002) & (y <= 0.192)
        & (np.abs(a) <= math.radians(87.5))
    )
    ok &= _gap(
        x * 1000.0, y * 1000.0, a,
        (float(src[0]) * 1000.0, float(src[1]) * 1000.0, 0.0),
        124.6, 107.08, hy_m * 1000.0 + 6.0,
    ) >= -3.0
    if other is not None:
        ok &= _gap(
            x * 1000.0, y * 1000.0, a,
            (float(other[0]) * 1000.0, float(other[1]) * 1000.0, float(other[2])),
            float(other[3]) * 1000.0 + 6.0, float(other[4]) * 1000.0 + 6.0,
            hy_m * 1000.0 + 6.0,
        ) >= -3.0
    return ok


def _box_clear_of(cx, cy, yaw, hy_m, src, other=None):
    arr = np.array([[float(cx), float(cy), float(yaw)]], dtype=np.float64)
    return bool(_clear_mask_np(arr, hy_m, src, other)[0])


@lru_cache(maxsize=4)
def _refine_deltas(device_str, dtype_str):
    device = torch.device(device_str)
    dtype = getattr(torch, dtype_str.split(".")[-1])
    mid = torch.tensor(
        list(product((-0.012, -0.006, 0.0, 0.006, 0.012),
                     (-0.012, -0.006, 0.0, 0.006, 0.012),
                     (-0.105, -0.052, 0.0, 0.052, 0.105))),
        device=device, dtype=dtype,
    )
    mid2 = torch.tensor(
        list(product((-0.003, 0.0, 0.003), (-0.003, 0.0, 0.003), (-0.035, 0.0, 0.035))),
        device=device, dtype=dtype,
    )
    fine = torch.tensor(
        list(product((-0.002, -0.001, 0.0, 0.001, 0.002),
                     (-0.002, -0.001, 0.0, 0.001, 0.002),
                     (-0.018, -0.009, 0.0, 0.009, 0.018))),
        device=device, dtype=dtype,
    )
    return mid, mid2, fine


def _eval_moved_3d_score(
    fg_bool,
    diff_bool,
    lum_np,
    min_rgb_np,
    valid_px,
    src_hull,
    other_hull,
    arm_outside,
    cx,
    cy,
    yaw,
    hx_m,
    hy_m,
    *,
    mask_static_out=False,
    appeared_mask=None,
    appeared_cnt=0,
):
    """3-state shadow-aware 3D silhouette + Lambertian vertical-wall + top-rim score."""
    from .demo_policy import _project_np_fast

    hx_o, hy_o = hx_m + WALL_HALF, hy_m + WALL_HALF
    cc, ss = math.cos(yaw), math.sin(yaw)
    rot = np.array([[cc, -ss, 0.0], [ss, cc, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    corners_3, sx, sy = _shadow_corners_local(hx_o, hy_o, yaw, cx, cy, TARGET_BODY_Z, TARGET_RIM_Z)

    ts = np.linspace(-0.80, 0.80, 8, dtype=np.float64)
    pts_l = np.empty((48, 3), dtype=np.float64)
    pts_l[0:8, 0], pts_l[0:8, 1], pts_l[0:8, 2] = -hx_m, ts * hy_m, TARGET_RIM_Z
    pts_l[8:16, 0], pts_l[8:16, 1], pts_l[8:16, 2] = hx_m, ts * hy_m, TARGET_RIM_Z
    pts_l[16:24, 0], pts_l[16:24, 1], pts_l[16:24, 2] = ts * hx_m, -hy_m, TARGET_RIM_Z
    pts_l[24:32, 0], pts_l[24:32, 1], pts_l[24:32, 2] = ts * hx_m, hy_m, TARGET_RIM_Z
    pts_l[32:40, 0], pts_l[32:40, 1], pts_l[32:40, 2] = sx * hx_o, ts * hy_m, 0.763
    pts_l[40:48, 0], pts_l[40:48, 1], pts_l[40:48, 2] = ts * hx_m, sy * hy_o, 0.763
    wx = cx + cc * pts_l[:, 0] - ss * pts_l[:, 1]
    wy = cy + ss * pts_l[:, 0] + cc * pts_l[:, 1]
    uv_l = _project_np_fast(np.stack((wx, wy, pts_l[:, 2]), axis=-1))
    u_l, v_l = uv_l[:, 0], uv_l[:, 1]
    in_l = (u_l >= 1.0) & (u_l <= SIZE - 2.0) & (v_l >= 1.0) & (v_l <= SIZE - 2.0)
    ui_l = np.clip(np.rint(u_l).astype(int), 0, SIZE - 1)
    vi_l = np.clip(np.rint(v_l).astype(int), 0, SIZE - 1)
    vis_l = in_l & valid_px[vi_l, ui_l] & (~src_hull[vi_l, ui_l]) & (~arm_outside[vi_l, ui_l])
    lv = _sample_bilinear(lum_np, u_l, v_l)
    mv = _sample_bilinear(min_rgb_np, u_l, v_l)

    rim_vis = vis_l[:32]
    rim_l = max(10.0, float(np.median(lv[:32][rim_vis]))) if rim_vis.sum() >= 4 else 120.0
    pen_x = 0.0
    if vis_l[32:40].sum() >= 3:
        xw_l = float(np.median(lv[32:40][vis_l[32:40]]))
        pen_x = 0.80 * min(0.25, max(0.0, xw_l / rim_l - 0.84))
    pen_y = 0.0
    if vis_l[40:48].sum() >= 3:
        yw_l = float(np.median(lv[40:48][vis_l[40:48]]))
        pen_y = 0.80 * min(0.25, max(0.0, yw_l / rim_l - 0.84))

    # Visible horizontal top-rim brightness & per-wall consistency:
    # A pose shifted down a 26 mm exterior vertical wall has a much darker
    # claimed top rim on that axis than on the orthogonal top rim.
    wall_meds = []
    for sl in (slice(0, 8), slice(8, 16), slice(16, 24), slice(24, 32)):
        if vis_l[sl].sum() >= 3:
            wall_meds.append(float(np.median(mv[sl][vis_l[sl]])))
    rim_term = 0.0
    if wall_meds:
        rim_mean = sum(wall_meds) / (255.0 * len(wall_meds))
        asym = 0.0
        if len(wall_meds) >= 2:
            hi_r, lo_r = max(wall_meds), min(wall_meds)
            asym = max(0.0, (hi_r - lo_r) / max(hi_r, 20.0) - 0.12)
        vis_wall_scale = min(1.0, len(wall_meds) / 2.0)
        rim_term = 0.25 * vis_wall_scale * (rim_mean - 0.55 * asym)

    fg_f = fg_bool.astype(np.float64)
    offs = np.array([0.75, 1.75, -0.75, -1.75], dtype=np.float64)[:, None, None]
    best_sc = -10.0
    for sname, corners_loc in zip(("both", "x_lit", "y_lit"), corners_3):
        uv = _project_np_fast(corners_loc @ rot.T + np.array([cx, cy, 0.0], dtype=np.float64))
        poly = uv[_hull_indices(uv)]
        poly_next = np.roll(poly, -1, axis=0)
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
        sd = (edge[:, 0:1, None] * (yy - poly[:, 1:2, None])
              - edge[:, 1:2, None] * (xx - poly[:, 0:1, None])) / elen[:, None, None]
        pred = np.all(sd >= -0.5, axis=0)
        halo = np.all(sd >= -10.0, axis=0)
        v_sub = valid_px[y0:y1 + 1, x0:x1 + 1]
        src_sub = src_hull[y0:y1 + 1, x0:x1 + 1]
        oth_sub = other_hull[y0:y1 + 1, x0:x1 + 1]
        arm_sub = arm_outside[y0:y1 + 1, x0:x1 + 1]
        fg_sub = fg_bool[y0:y1 + 1, x0:x1 + 1]
        valid_pix = halo & v_sub & (~src_sub) & (~arm_sub) & (~(oth_sub & (~pred)))
        if mask_static_out and diff_bool is not None:
            d_sub = diff_bool[y0:y1 + 1, x0:x1 + 1]
            valid_pix = valid_pix & (~((~pred) & (~d_sub) & fg_sub))
        pred_v = pred & valid_pix
        vis_cnt = int(np.count_nonzero(pred_v))
        if vis_cnt < 35:
            continue
        pred_in_cnt = int(np.count_nonzero(pred & v_sub & (~src_sub)))
        vis_frac = float(vis_cnt) / max(1.0, float(pred_in_cnt))
        if vis_frac < 0.08:
            continue
        obs_v = fg_sub & valid_pix
        iou = float(np.count_nonzero(pred_v & obs_v)) / max(1.0, float(np.count_nonzero(pred_v | obs_v)))

        ends = np.cumsum(elen)
        d_s = (np.arange(48) + 0.5) * ends[-1] / 48.0
        kk = np.minimum(np.searchsorted(ends, d_s), len(poly) - 1)
        tt = (d_s - (ends - elen)[kk]) / elen[kk]
        p_uv = poly[kk] * (1.0 - tt[:, None]) + poly_next[kk] * tt[:, None]
        tang = edge[kk] / elen[kk, None]
        norm = tang[:, [1, 0]] * np.array([-1.0, 1.0])
        uv_s = p_uv[None] + offs * norm[None]
        u_s, v_s = uv_s[..., 0], uv_s[..., 1]
        in_b = (u_s >= 1.0) & (u_s <= SIZE - 2.0) & (v_s >= 1.0) & (v_s <= SIZE - 2.0)
        ui_s = np.clip(np.rint(u_s).astype(int), 0, SIZE - 1)
        vi_s = np.clip(np.rint(v_s).astype(int), 0, SIZE - 1)
        ok_s = in_b & valid_px[vi_s, ui_s] & (~src_hull[vi_s, ui_s]) & (~arm_outside[vi_s, ui_s])
        in_ok = ok_s[:2]
        out_ok = ok_s[2:] & (~other_hull[vi_s[2:], ui_s[2:]])
        if mask_static_out and diff_bool is not None:
            out_ok = out_ok & (~((~diff_bool[vi_s[2:], ui_s[2:]]) & fg_bool[vi_s[2:], ui_s[2:]]))
        if in_ok.sum() < 12 or out_ok.sum() < 12:
            continue
        fg_s = _sample_bilinear(fg_f, u_s, v_s)
        in_mean = float((fg_s[:2] * in_ok).sum() / in_ok.sum())
        out_mean = float((fg_s[2:] * out_ok).sum() / out_ok.sum())
        ec = in_mean - out_mean
        lam_pen = (pen_x if sname in ("both", "x_lit") else 0.0) + (pen_y if sname in ("both", "y_lit") else 0.0)
        state_bias = 0.0 if sname == "both" else 0.02
        miss_pen = 0.0
        if appeared_mask is not None and appeared_cnt >= 40:
            pred_app = np.all(sd >= -2.0, axis=0)
            app_sub = appeared_mask[y0:y1 + 1, x0:x1 + 1]
            app_recall = float(np.count_nonzero(pred_app & app_sub)) / float(appeared_cnt)
            miss_pen = min(0.35, 0.45 * max(0.0, 1.0 - app_recall))
        vis_pen = 0.08 * max(0.0, 0.20 - vis_frac)
        sc = 0.55 * ec + 0.45 * iou - lam_pen + rim_term - state_bias - miss_pen - vis_pen
        if sc > best_sc:
            best_sc = sc
    return best_sc


def _score_contour_batch(vis, fg_t, in_excl_t, out_excl_t, base_xyy, deltas, hx_m, hy_m, src, other):
    cx0, cy0, yaw0 = float(base_xyy[0]), float(base_xyy[1]), float(base_xyy[2])
    hx_o, hy_o = hx_m + WALL_HALF, hy_m + WALL_HALF
    corners_3, _, _ = _shadow_corners_local(hx_o, hy_o, yaw0, cx0, cy0, 0.0, 0.026)
    locs, tans = [], []
    for corners_loc in corners_3:
        l_np, t_np = _outline_from_corners(corners_loc, yaw0, cx0, cy0, count=48)
        locs.append(l_np)
        tans.append(t_np)
    loc_3 = torch.from_numpy(np.concatenate(locs, axis=0).astype(np.float32)).to(fg_t)[None, None]
    tan_3 = torch.from_numpy(np.concatenate(tans, axis=0).astype(np.float32)).to(fg_t)[None, None]
    loc_pair = torch.cat((loc_3, loc_3 + 0.01 * tan_3), dim=2)

    base_t = torch.tensor([cx0, cy0, yaw0], device=fg_t.device, dtype=fg_t.dtype)
    cand = base_t[None] + deltas
    yaw_col = torch.remainder(cand[:, 2] + 0.5 * math.pi, math.pi) - 0.5 * math.pi
    cand = torch.stack((cand[:, 0], cand[:, 1], yaw_col), dim=-1)
    cand_np = cand.detach().cpu().numpy().astype(np.float64)
    keep = _clear_mask_np(cand_np, hy_m, src, other)
    if not np.any(keep):
        return np.array([cx0, cy0, yaw0], dtype=np.float64)
    eval_cand = cand[torch.from_numpy(keep).to(fg_t.device)]
    poses = eval_cand[None]
    k_cnt = int(poses.shape[1])

    pix_pair = vis.project(vis._rotate_local(loc_pair, poses))
    pix, pix2 = pix_pair[:, :, :144], pix_pair[:, :, 144:]
    direction = F.normalize(pix2 - pix, dim=-1, eps=1e-8)
    normal = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
    uv = pix[:, :, None] + vis.edge_pixel_offsets[None, None, :, None, None].to(fg_t) * normal[:, :, None]
    grid_4 = 2.0 * uv / (SIZE - 1) - 1.0
    in_bounds = ((grid_4[..., 0].abs() <= 0.992) & (grid_4[..., 1].abs() <= 0.992)).reshape(1, k_cnt, 4, 3, 48)
    sample = F.grid_sample(fg_t, grid_4.reshape(1, k_cnt, 4 * 144, 2), mode="bilinear", align_corners=True)[:, 0].reshape(
        1, k_cnt, 4, 3, 48
    )
    in_ex = F.grid_sample(
        in_excl_t, grid_4[:, :, :2].reshape(1, k_cnt, 2 * 144, 2), mode="nearest", align_corners=True
    )[:, 0].reshape(1, k_cnt, 2, 3, 48)
    out_ex = F.grid_sample(
        out_excl_t, grid_4[:, :, 2:].reshape(1, k_cnt, 2 * 144, 2), mode="nearest", align_corners=True
    )[:, 0].reshape(1, k_cnt, 2, 3, 48)
    in_w = (in_bounds[:, :, :2] & (in_ex < 0.5)).to(sample.dtype)
    out_w = (in_bounds[:, :, 2:] & (out_ex < 0.5)).to(sample.dtype)
    in_cnt = in_w.sum((-3, -1))
    out_cnt = out_w.sum((-3, -1))
    in_m = (sample[:, :, :2] * in_w).sum((-3, -1)) / in_cnt.clamp_min(1.0)
    out_m = (sample[:, :, 2:] * out_w).sum((-3, -1)) / out_cnt.clamp_min(1.0)
    sc_3 = torch.where((in_cnt >= 12.0) & (out_cnt >= 12.0), in_m - out_m, torch.full_like(in_m, -10.0))
    best_i = int(sc_3.amax(-1)[0].argmax().item())
    return eval_cand[best_i].detach().cpu().numpy().astype(np.float64)


def _polish_rim_local(min_rgb_np, valid_px, excl_mask, pose_xyy, hx_m, hy_m):
    """Tight +/-3 mm, +/-2 deg visible-only top-rim polish around a 3D-locked pose."""
    from .demo_policy import _project_np_fast

    cx, cy, angle = float(pose_xyy[0]), float(pose_xyy[1]), float(pose_xyy[2])
    along = np.linspace(-0.83, 0.83, 17, dtype=np.float64)
    offsets = np.array([-0.003, 0.0, 0.003, 0.009, -0.009], dtype=np.float64)[:, None]
    sides = np.array([-1.0, 1.0], dtype=np.float64)[:, None, None]
    angles = np.deg2rad(np.arange(-2.0, 2.01, 0.5, dtype=np.float64))
    shifts = np.arange(-3.0, 3.01, 0.5, dtype=np.float64) * 0.001

    def strip_score(yaw_arr, x_arr, y_arr):
        c, s = np.cos(yaw_arr), np.sin(yaw_arr)
        wx = cx + c * x_arr - s * y_arr
        wy = cy + s * x_arr + c * y_arr
        uv = _project_np_fast(np.stack((wx, wy, np.full_like(wx, TARGET_RIM_Z)), axis=-1))
        u, v = uv[..., 0], uv[..., 1]
        in_img = (u >= 1.0) & (u <= SIZE - 2.0) & (v >= 1.0) & (v <= SIZE - 2.0)
        ui = np.clip(np.rint(u).astype(int), 0, SIZE - 1)
        vi = np.clip(np.rint(v).astype(int), 0, SIZE - 1)
        ok = in_img & valid_px[vi, ui] & (~excl_mask[vi, ui])
        vals = _sample_bilinear(min_rgb_np, u, v)

        def vis_mean(arr, mask):
            cnt = mask.sum(axis=(-1, -2))
            return np.where(cnt > 0, np.where(mask, arr, 0.0).sum(axis=(-1, -2)) / np.maximum(cnt, 1), 0.0), cnt > 0

        strip, ok_s = vis_mean(vals[..., :3, :], ok[..., :3, :])
        flanks, ok_f = vis_mean(vals[..., 3:, :], ok[..., 3:, :])
        wall = np.where(ok_s, strip - 0.35 * np.where(ok_f, flanks, strip), 0.0)
        return wall.sum(axis=-1) / ok_s.sum(axis=-1).clip(min=1)

    yaw_b = (angle + angles)[:, None, None, None, None]
    ly = shifts[None, :, None, None, None] + sides[None, None, :, :, :] * (hy_m + offsets[None, None, None, :, :])
    lx_y = (along * hx_m)[None, None, None, None, :]
    y_sc = strip_score(yaw_b, lx_y, ly)
    best_y = y_sc.argmax(-1)
    dy = shifts[best_y][:, None, None, None, None]
    lx = shifts[None, :, None, None, None] + sides[None, None, :, :, :] * (hx_m + offsets[None, None, None, :, :])
    ly_x = dy + (along * hy_m)[None, None, None, None, :]
    x_sc = strip_score(yaw_b, lx, ly_x)
    best_a = int((y_sc.max(-1) + x_sc.max(-1)).argmax())
    dx_best = float(shifts[int(x_sc[best_a].argmax())])
    dy_best = float(shifts[int(best_y[best_a])])
    a_best = _wrap_yaw(angle + angles[best_a])
    c, s = math.cos(a_best), math.sin(a_best)
    return np.array([cx + c * dx_best - s * dy_best, cy + s * dx_best + c * dy_best, a_best], dtype=np.float64)


def _coarse_3d_peaks(fg_map, hy_m, src, other, top_k=4, center_xy=None, radius_m=None):
    from .demo_policy import _get_wide_banks

    _, (tgt_poses, tgt_grid) = _get_wide_banks()
    shape_mask = (tgt_poses[:, 4] - hy_m).abs() < 0.002
    p_np = tgt_poses[shape_mask, :3].cpu().numpy().astype(np.float64)
    g_s = tgt_grid[shape_mask]
    keep = _clear_mask_np(p_np, hy_m, src, other)
    if center_xy is not None and radius_m is not None:
        keep &= np.hypot(p_np[:, 0] - center_xy[0], p_np[:, 1] - center_xy[1]) <= radius_m
    if not np.any(keep):
        return []
    p_k = p_np[keep]
    g_k = g_s[torch.from_numpy(keep)].to(fg_map)
    g4 = g_k.reshape(-1, 4, 16, 2)
    ok = (g4[..., 0].abs() <= 0.992) & (g4[..., 1].abs() <= 0.992)
    sample = F.grid_sample(fg_map, g_k.unsqueeze(0), mode="bilinear", align_corners=True)[0, 0].reshape(-1, 4, 16)
    in_w = ok[:, :2].to(sample.dtype)
    out_w = ok[:, 2:].to(sample.dtype)
    in_cnt = in_w.sum((1, 2))
    out_cnt = out_w.sum((1, 2))
    in_m = (sample[:, :2] * in_w).sum((1, 2)) / in_cnt.clamp_min(1.0)
    out_m = (sample[:, 2:] * out_w).sum((1, 2)) / out_cnt.clamp_min(1.0)
    scores = torch.where((in_cnt >= 6.0) & (out_cnt >= 6.0), in_m - out_m, torch.full_like(in_m, -10.0)).detach().cpu().numpy()
    order = np.argsort(-scores)
    out = []
    for idx in order:
        if scores[idx] < 0.15:
            break
        cand = p_k[idx]
        if any(
            math.hypot(cand[0] - q[0], cand[1] - q[1]) < 0.024
            and min(abs(cand[2] - q[2]), math.pi - abs(cand[2] - q[2])) < 0.45
            for q in out
        ):
            continue
        out.append(cand.copy())
        if len(out) >= top_k:
            break
    return out


def _parallax_unslides(seed):
    """Generate camera-away 26 mm exterior vertical-wall back-shifts for one rim peak."""
    cx, cy, yaw = float(seed[0]), float(seed[1]), float(seed[2])
    scale = 0.026 / (float(CAMERA_POSITION[2]) - TARGET_RIM_Z)
    px = scale * (float(CAMERA_POSITION[0]) - cx)
    py = scale * (float(CAMERA_POSITION[1]) - cy)
    c, s = math.cos(yaw), math.sin(yaw)
    su = -(px * c + py * s)
    sv = -(-px * s + py * c)
    return (
        np.array([cx + su * c, cy + su * s, yaw], dtype=np.float64),
        np.array([cx - sv * s, cy + sv * c, yaw], dtype=np.float64),
        np.array([cx - px, cy - py, yaw], dtype=np.float64),
    )


def _dedup_seeds(raw_seeds, hy_m, src, other):
    unique = []
    for seed, wide in raw_seeds:
        p = np.array([float(seed[0]), float(seed[1]), _wrap_yaw(seed[2])], dtype=np.float64)
        if not _box_clear_of(p[0], p[1], p[2], hy_m, src, other):
            continue
        merged = False
        for i, (q, qw) in enumerate(unique):
            if (
                math.hypot(p[0] - q[0], p[1] - q[1]) < 0.010
                and min(abs(p[2] - q[2]), math.pi - abs(p[2] - q[2])) < 0.14
            ):
                if wide and not qw:
                    unique[i] = (q, True)
                merged = True
                break
        if not merged:
            unique.append((p, wide))
    return unique


def _refine_and_pick_3d(
    vis,
    seeds,
    fg_t,
    fg_bool,
    diff_bool,
    lum_np,
    min_rgb_np,
    valid_px,
    src_hull,
    other_hull,
    arm_outside,
    old_pose,
    hx_m,
    hy_m,
    src,
    other,
    *,
    use_diff=True,
    appeared_mask=None,
    appeared_cnt=0,
):
    in_excl_np = src_hull | arm_outside | (~valid_px)
    out_excl_np = in_excl_np | other_hull
    in_excl_t = torch.from_numpy(in_excl_np.astype(np.float32)).to(fg_t)[None, None]
    out_excl_t = torch.from_numpy(out_excl_np.astype(np.float32)).to(fg_t)[None, None]
    mid_d, mid2_d, fine_d = _refine_deltas(str(fg_t.device), str(fg_t.dtype))

    def score_pose(pose):
        disjoint = use_diff and (math.hypot(pose[0] - old_pose[0], pose[1] - old_pose[1]) > 0.030)
        return _eval_moved_3d_score(
            fg_bool, diff_bool, lum_np, min_rgb_np, valid_px,
            src_hull, other_hull, arm_outside,
            pose[0], pose[1], pose[2], hx_m, hy_m,
            mask_static_out=disjoint,
            appeared_mask=appeared_mask,
            appeared_cnt=appeared_cnt,
        )

    scored = sorted(((score_pose(p), p, w) for p, w in seeds), key=lambda item: item[0], reverse=True)
    if not scored:
        return None, -10.0
    chosen = scored[:4]
    # Keep old_pose in the refinement pool so small near-nudges always refine cleanly.
    if not any(math.hypot(p[0] - old_pose[0], p[1] - old_pose[1]) < 0.010 for _, p, _ in chosen):
        for item in scored[4:]:
            if math.hypot(item[1][0] - old_pose[0], item[1][1] - old_pose[1]) < 0.010:
                chosen.append(item)
                break

    best_pose, best_sc = None, -10.0
    for sc_init, p_init, wide in chosen:
        if sc_init > best_sc:
            best_pose, best_sc = p_init, sc_init
        cur = p_init
        if wide:
            cur = _score_contour_batch(vis, fg_t, in_excl_t, out_excl_t, cur, mid_d, hx_m, hy_m, src, other)
        cur = _score_contour_batch(vis, fg_t, in_excl_t, out_excl_t, cur, mid2_d, hx_m, hy_m, src, other)
        cur = _score_contour_batch(vis, fg_t, in_excl_t, out_excl_t, cur, fine_d, hx_m, hy_m, src, other)
        sc = score_pose(cur)
        if sc > best_sc:
            best_pose, best_sc = cur, sc

    if best_pose is None:
        return None, -10.0
    polished = _polish_rim_local(min_rgb_np, valid_px, in_excl_np, best_pose, hx_m, hy_m)
    if _box_clear_of(polished[0], polished[1], polished[2], hy_m, src, other):
        pol_sc = score_pose(polished)
        if pol_sc >= best_sc - 0.015:
            best_pose, best_sc = polished, max(best_sc, pol_sc)
    return best_pose, best_sc


def _front_cal_offset(policy, single_box, pose=None):
    """Combine static front-camera translation offsets measured by calibrated wrist views."""
    view = getattr(policy, "_tray_check", None)
    if not single_box:
        if (
            view is None
            or view.get("two_box_idx") is None
            or "offset" not in view
            or pose is None
        ):
            return np.zeros(2, dtype=np.float64)
        hx_o = (float(pose[3]) if len(pose) >= 4 else 0.063) + WALL_HALF
        hy_o = (float(pose[4]) if len(pose) >= 5 else 0.035) + WALL_HALF
        if _box_left_u(float(pose[0]), float(pose[1]), float(pose[2]), hx_o, hy_o) >= 12.0:
            return np.zeros(2, dtype=np.float64)
        total = np.asarray(view["offset"], dtype=np.float64).copy()
        if total.shape != (2,) or not np.all(np.isfinite(total)):
            return np.zeros(2, dtype=np.float64)
        norm = float(np.linalg.norm(total))
        if norm > 0.007:
            total = total * (0.007 / norm)
        return total
    base = (
        np.asarray(view["offset"], dtype=np.float64)
        if (view and "offset" in view)
        else np.zeros(2, dtype=np.float64)
    )
    row_off = getattr(policy, "_row_cal_offset", None)
    extra = (
        np.asarray(row_off, dtype=np.float64)
        if row_off is not None
        else np.zeros(2, dtype=np.float64)
    )
    total = base + extra
    norm = float(np.linalg.norm(total))
    if norm > 0.007:
        total = total * (0.007 / norm)
    return total


def _locate_moved_tray(
    policy, b, diff, neutral_b, material_b, old_pose, src, other, source_diff, single_box,
    *, arm_roi=None, unchanged=None,
):
    """Locate one moved tray from calibrated after-RGB and before/after pixel diff."""
    from .demo_policy import _project_np_fast
    from .pair_rims import moved_candidates

    vis = policy.actor.base.vision
    hx_m, hy_m = float(old_pose[3]), float(old_pose[4])
    hx_o, hy_o = hx_m + WALL_HALF, hy_m + WALL_HALF
    cal_off_old = _front_cal_offset(policy, single_box, pose=old_pose)
    old_raw = old_pose[:3].copy()
    old_raw[:2] -= cal_off_old
    b_np = b[0].detach().cpu().numpy()
    lum_np = (0.299 * b_np[0] + 0.587 * b_np[1] + 0.114 * b_np[2]).astype(np.float32)
    min_rgb_np = b_np.min(0).astype(np.float32)
    hi_b = b_np.max(0)
    valid_px = hi_b > 2.0

    fg_t = torch.maximum(neutral_b, material_b.to(neutral_b))
    fg_bool = (fg_t[0, 0] > 0.5).detach().cpu().numpy()
    src_hull = _hull_mask_256(
        float(src[0]), float(src[1]), 0.0,
        SOURCE_HALF[0] + WALL_HALF, SOURCE_HALF[1] + WALL_HALF, (0.750, 0.785), dilate_px=2,
    )
    other_hull = (
        _hull_mask_256(
            float(other[0]), float(other[1]), float(other[2]),
            float(other[3]) + WALL_HALF, float(other[4]) + WALL_HALF, (TARGET_BODY_Z, TARGET_RIM_Z), dilate_px=1,
        )
        if other is not None
        else np.zeros((SIZE, SIZE), dtype=bool)
    )
    old_hull = _hull_mask_256(
        float(old_raw[0]), float(old_raw[1]), float(old_raw[2]),
        hx_o, hy_o, (TARGET_BODY_Z, TARGET_RIM_Z), dilate_px=1,
    )
    # Mask stationary arm/held-cookie foreground (and dark robot links inside arm_roi)
    # without absorbing dark off-table borders, unchanged warm wood tabletop around the arm,
    # or unchanged tray rims protruding slightly past old_hull during small overlapping moves.
    old_arm_excl = (
        _hull_mask_256(
            float(old_raw[0]), float(old_raw[1]), float(old_raw[2]),
            hx_o, hy_o, (TARGET_BODY_Z, TARGET_RIM_Z), dilate_px=5,
        )
        if (arm_roi is not None and unchanged is not None)
        else old_hull
    )
    is_table_b = (~fg_bool) & (b_np[0] > b_np[1] * 1.12) & (b_np[1] > b_np[2] * 1.12) & (hi_b > 35.0)
    arm_outside = (~diff) & (~old_arm_excl) & (~src_hull) & (~other_hull) & fg_bool & valid_px
    if arm_roi is not None and unchanged is not None:
        arm_outside = arm_outside | (arm_roi & unchanged & (~is_table_b) & (~src_hull) & (~other_hull) & valid_px)

    raw_seeds = [(old_raw, True)]
    rim_occ = (arm_outside | (~valid_px)) if not valid_px.all() else arm_outside
    rim_peaks = moved_candidates(b_np, src, hy_m, other, occluded=rim_occ, top_k=4, use_skirt=True)
    for peak in rim_peaks:
        raw_seeds.append((peak, False))
        for shifted in _parallax_unslides(peak):
            raw_seeds.append((shifted, True))

    fg_nosrc = fg_t * torch.from_numpy((~(src_hull | other_hull | arm_outside)).astype(np.float32)).to(fg_t)[None, None]
    for peak in _coarse_3d_peaks(fg_nosrc, hy_m, src, other, top_k=4):
        raw_seeds.append((peak, True))

    appeared = diff & fg_bool & (~src_hull) & (~other_hull) & (~arm_outside) & valid_px
    app_cnt = int(np.count_nonzero(appeared))
    if app_cnt >= 40:
        app_t = torch.from_numpy(appeared.astype(np.float32)).to(fg_t)[None, None]
        for peak in _coarse_3d_peaks(app_t, hy_m, src, other, top_k=2):
            raw_seeds.append((peak, True))

    use_app_score = (source_diff < 0.005) and (app_cnt >= 40)
    seeds = _dedup_seeds(raw_seeds, hy_m, src, other)
    best_pose, best_sc = _refine_and_pick_3d(
        vis, seeds, fg_t, fg_bool, diff, lum_np, min_rgb_np, valid_px,
        src_hull, other_hull, arm_outside, old_raw, hx_m, hy_m, src, other,
        use_diff=True,
        appeared_mask=(appeared if use_app_score else None),
        appeared_cnt=(app_cnt if use_app_score else 0),
    )
    if best_pose is None or best_sc < 0.30:
        return None, False

    if (
        source_diff >= 0.005
        and math.hypot(best_pose[0] - old_raw[0], best_pose[1] - old_raw[1]) < 0.002
        and abs(best_pose[2] - old_raw[2]) < 0.02
        and _changed(diff, old_raw, hx_m + 0.004, hy_m + 0.004, _project_np_fast) < 0.12
    ):
        return None, True

    changed_at_best = _changed(diff, best_pose, hx_m + 0.004, hy_m + 0.004, _project_np_fast)
    if changed_at_best < 0.022:
        old_sc = _eval_moved_3d_score(
            fg_bool, diff, lum_np, min_rgb_np, valid_px,
            src_hull, other_hull, arm_outside,
            float(old_raw[0]), float(old_raw[1]), float(old_raw[2]), hx_m, hy_m,
            mask_static_out=False,
            appeared_mask=(appeared if use_app_score else None),
            appeared_cnt=(app_cnt if use_app_score else 0),
        )
        if best_sc <= old_sc + 0.05:
            return None, False
    best_pose = best_pose.copy()
    best_pose[:2] += _front_cal_offset(policy, single_box, pose=np.array([*best_pose, hx_m, hy_m]))
    return best_pose, True


def _recheck_single_clear(
    policy, b, neutral_b, material_b, old_pose, src, other, single_box,
    *, arm_mask=None, failed=False, min_gain=0.025,
):
    """Front-camera 3D confirmation of a recently moved target pose."""
    from .pair_rims import moved_candidates

    vis = policy.actor.base.vision
    hx_m, hy_m = float(old_pose[3]), float(old_pose[4])
    b_np = b[0].detach().cpu().numpy()
    lum_np = (0.299 * b_np[0] + 0.587 * b_np[1] + 0.114 * b_np[2]).astype(np.float32)
    min_rgb_np = b_np.min(0).astype(np.float32)
    valid_px = b_np.max(0) > 2.0
    fg_t = torch.maximum(neutral_b, material_b.to(neutral_b))
    fg_bool = (fg_t[0, 0] > 0.5).detach().cpu().numpy()
    src_hull = _hull_mask_256(
        float(src[0]), float(src[1]), 0.0,
        SOURCE_HALF[0] + WALL_HALF, SOURCE_HALF[1] + WALL_HALF, (0.750, 0.785), dilate_px=2,
    )
    other_hull = (
        _hull_mask_256(
            float(other[0]), float(other[1]), float(other[2]),
            float(other[3]) + WALL_HALF, float(other[4]) + WALL_HALF, (TARGET_BODY_Z, TARGET_RIM_Z), dilate_px=1,
        )
        if other is not None
        else np.zeros((SIZE, SIZE), dtype=bool)
    )
    arm_occ = arm_mask if arm_mask is not None else np.zeros((SIZE, SIZE), dtype=bool)

    cal_off_old = _front_cal_offset(policy, single_box, pose=old_pose)
    old_raw = old_pose[:3].copy()
    old_raw[:2] -= cal_off_old
    old_sc = _eval_moved_3d_score(
        fg_bool, None, lum_np, min_rgb_np, valid_px,
        src_hull, other_hull, arm_occ,
        float(old_raw[0]), float(old_raw[1]), float(old_raw[2]), hx_m, hy_m,
        mask_static_out=False,
    )
    radius_m = None if failed else (0.045 if old_sc >= 0.45 else None)
    raw_seeds = [(old_raw, False)]
    if abs(hx_m - hy_m) < 0.015:
        raw_seeds.append(
            (np.array([old_raw[0], old_raw[1], _wrap_yaw(old_raw[2] + 0.5 * math.pi)], dtype=np.float64), True)
        )
    if not valid_px.all():
        rim_occ = (arm_mask | (~valid_px)) if arm_mask is not None else (~valid_px)
    else:
        rim_occ = arm_mask
    for peak in moved_candidates(b_np, src, hy_m, other, occluded=rim_occ, top_k=3, use_skirt=True):
        if radius_m is None or math.hypot(peak[0] - old_raw[0], peak[1] - old_raw[1]) <= radius_m:
            raw_seeds.append((peak, False))
        for shifted in _parallax_unslides(peak):
            if radius_m is None or math.hypot(shifted[0] - old_raw[0], shifted[1] - old_raw[1]) <= radius_m:
                raw_seeds.append((shifted, True))
    fg_nosrc = fg_t * torch.from_numpy((~(src_hull | other_hull | arm_occ)).astype(np.float32)).to(fg_t)[None, None]
    for peak in _coarse_3d_peaks(
        fg_nosrc, hy_m, src, other, top_k=3,
        center_xy=(old_raw[:2] if radius_m is not None else None), radius_m=radius_m,
    ):
        raw_seeds.append((peak, True))

    seeds = _dedup_seeds(raw_seeds, hy_m, src, other)
    best_pose, best_sc = _refine_and_pick_3d(
        vis, seeds, fg_t, fg_bool, None, lum_np, min_rgb_np, valid_px,
        src_hull, other_hull, arm_occ, old_raw, hx_m, hy_m, src, other,
        use_diff=False,
    )
    if best_pose is None:
        return None, False, False
    if failed:
        if best_sc < 0.35:
            return None, False, False
    elif best_sc < 0.50 or best_sc < old_sc + 0.025:
        return None, False, False
    updated = old_pose.copy()
    updated[:3] = best_pose
    updated[:2] += _front_cal_offset(policy, single_box, pose=np.array([*best_pose, hx_m, hy_m]))
    dxy_r = math.hypot(float(updated[0] - old_pose[0]), float(updated[1] - old_pose[1]))
    dyaw_r = abs(_wrap_yaw(float(updated[2] - old_pose[2])))
    moved = failed or (dxy_r > 0.0018 or dyaw_r > 0.015)
    severe_mismatch = bool(
        (old_sc < 0.40 and best_sc >= 0.60)
        or (best_sc >= 0.65 and best_sc >= old_sc + 0.12)
        or (
            dxy_r <= 0.028
            and dyaw_r >= math.radians(60.0)
            and best_sc >= 0.75
            and best_sc >= old_sc + 0.05
        )
    )
    if (not failed) and (not severe_mismatch) and best_sc < old_sc + float(min_gain):
        return None, False, False
    return updated, moved, severe_mismatch


def _ensure_place_reachable(policy):
    """Relax a steep-pitched place_q around the held packet if a drag made it unreachable."""
    state = policy.state
    ctrl = policy.actor.base.control
    rp = ctrl.reachable_pitch
    place_t = state["place"]
    place_q_t = state["place_q"]
    ty_t = state["target_yaw"]
    zero = torch.zeros_like(ty_t)
    qyaw = torch.cat((torch.cos(ty_t / 2.0), zero, zero, torch.sin(ty_t / 2.0)), -1)
    qpl0 = normalized(qmul(qyaw, ctrl.canonical[None].to(qyaw)))
    qpl0_h = -qpl0 if float((qpl0 * place_q_t).sum().item()) < 0.0 else qpl0
    dot_q = float((place_q_t * qpl0_h).sum(-1).abs().clamp(max=1.0).item())
    if dot_q > 0.999:
        return
    wrist_off = place_t.new_tensor([[0.0, -0.2265, 0.0]])
    tgt_wrist = place_t + qrotate(place_q_t, wrist_off)
    tgt_rel = tgt_wrist - rp.shoulder.to(place_t)
    th = rp.target_heights.to(place_t)
    t_delta = torch.stack((torch.zeros_like(th), torch.zeros_like(th), th), -1)
    t_rad = torch.linalg.vector_norm(tgt_rel[:, None, :] + t_delta[None, :, :], dim=-1)
    t45_min = rp._vertical_min_radius(tgt_rel, 0.045)
    upper, forearm = 0.270, 0.2505
    rmax = min(
        upper + forearm - 0.0025,
        math.sqrt(upper**2 + forearm**2 + 2.0 * upper * forearm * math.cos(math.radians(10.0))),
    )
    pitch_deg = -2.0 * math.degrees(math.acos(dot_q))
    t45_ok = (
        float(t_rad[0, :2].amax().item()) <= rmax
        and float(t45_min[0].item()) >= float(rp.radius_min.item())
    )
    wrist_x_ok = (pitch_deg >= -22.0) or (float(tgt_rel[0, 0].item()) >= 0.268)
    if t45_ok and wrist_x_ok:
        return
    local_g = ctrl.pad_offset[None].to(place_q_t) - qrotate(qconj(state["pick_q"]), state["grasp_pinch"])
    for weight in (0.75, 0.62, 0.50, 0.40, 0.30, 0.22, 0.10, 0.0):
        trial_q = normalized((1.0 - weight) * qpl0_h + weight * place_q_t)
        trial_place = place_t + qrotate(place_q_t, local_g) - qrotate(trial_q, local_g)
        trial_wrist = trial_place + qrotate(trial_q, wrist_off)
        trial_rel = trial_wrist - rp.shoulder.to(trial_place)
        tr_rad = torch.linalg.vector_norm(trial_rel[:, None, :] + t_delta[None, :, :], dim=-1)
        tr_min = rp._vertical_min_radius(trial_rel, 0.045)
        dot_t = float((trial_q * qpl0_h).sum(-1).abs().clamp(max=1.0).item())
        p_t = -2.0 * math.degrees(math.acos(dot_t))
        ok_t = (
            float(tr_rad[0, :2].amax().item()) <= rmax
            and float(tr_min[0].item()) >= float(rp.radius_min.item()) + (0.003 if weight else 0.0)
            and (p_t >= -22.0 or float(trial_rel[0, 0].item()) >= 0.268)
        )
        if ok_t or weight == 0.0:
            state["place_q"].copy_(trial_q)
            state["place"].copy_(trial_place)
            break


def _update_target(policy, previous, updated, index):
    """Keep object identity, packing history and the current grip through a change."""
    state, motion = policy.state, policy._motion_cache
    g = state["target_geometry"].reshape(2, 7)
    g[index, :3].copy_(g.new_tensor(updated[:3]))
    if hasattr(policy, "_target_moved_boxes"):
        policy._target_moved_boxes.add(int(index))
    if hasattr(policy, "_fast_vision"):
        policy._fast_vision.reset_caches()
    cal_ready = (
        float(state["calibration_active"].item()) > .5
        or float(state.get("calibration_locked", state["calibration_active"]).item()) > .5
    )
    policy._check_moved_row = bool(
        policy._track_prefill_rim and policy._scattered_cols
        and cal_ready
        and float(state["target_geometry_valid"].sum()) < 1.5)
    selected = state["selected_target"].reshape(2, -1).sum(1)
    if float(selected[index]) < .5:
        return
    yaw = float(updated[2] - previous[2])
    rotation = _rotation(yaw)
    q = np.array([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])

    def move(x):
        out = x.copy()
        out[:2] = rotation @ (x[:2] - previous[:2]) + updated[:2]
        return out

    for field in ("place", "target_anchor", "place_q"):
        t = state[field][0]
        x = t.detach().cpu().numpy().astype(float)
        t.copy_(t.new_tensor(_qmul_np(q, x) if field == "place_q" else move(x)))
    state["target_yaw"].add_(yaw)
    ph_idx = motion.phase_idx if motion.valid else int(state["phase"][0].argmax().item())
    if 1 <= ph_idx <= 9:
        state["transport_lowered"].zero_()
        policy._target_moved_in_cycle = True
    if motion.valid:
        # After release lift vertically at the old site. Updating the current
        # retract waypoint would sweep the pads sideways through the new tray.
        # Future packets are planned from the transformed state above.
        if motion.phase_idx in (10, 11, 13):
            return
        if motion.phase_idx == 9 and policy._over_gap_lifted:
            motion.place[2] -= policy._place_z_lift
            policy._place_z_lift = 0.
            policy._over_gap_lifted = False
        motion.place = state["place"][0].detach().cpu().numpy().astype(float)
        motion.target_anchor = state["target_anchor"][0].detach().cpu().numpy().astype(float)
        motion.place_q = state["place_q"][0].detach().cpu().numpy().astype(float)
        motion.target_yaw = float(state["target_yaw"][0, 0].item())
        motion.box_pose = np.array(updated[:3], dtype=float)
        if motion.phase_idx in (8, 9):
            # Recompute the transport correction from the nominal command.
            # A sequence of drag events must never accumulate small angles.
            policy._transport_tilted = False
            if hasattr(policy, "_near_tilt_lift"):
                policy._near_tilt_lift = 0.0
            if hasattr(policy, "_q5_lift_z"):
                policy._q5_lift_z = 0.0
            if hasattr(policy, "_place_z_unblocked"):
                policy._place_z_unblocked = False
            if hasattr(policy, "_place_hover_hist"):
                policy._place_hover_hist.clear()
            if hasattr(policy, "_place_seat_hist"):
                policy._place_seat_hist.clear()
            motion.phase_idx = 8
            # Start a fresh transport segment from the current arm position.
            motion.route_active = motion.route_alpha = motion.route_age = motion.route_used = 0.
            motion.transport_lowered = motion.age = motion.stable = 0.
            state["transport_lowered"].zero_()
            motion.release_limit = float(state["release_limit"][0, 0].item())
        elif 1 <= motion.phase_idx <= 7:
            motion.transport_lowered = 0.


def _pair_order(
    old, new, before, after, project,
    *, ledger=None, committed=None, arm_mask=None, arm_shadow=None,
):
    """Associate both moved trays from their visible contents, public ledger, and position.

    Moving a filled tray across a second one breaks a nearest-centre match.
    In each local column, sample the material mask at the top of a biscuit while
    excluding out-of-frame and stationary-arm pixels. When an old column is arm-occluded
    or border-clipped, fall back to the controller's own public occupancy ledger.
    Empty, occluded or identical trays keep the minimum-motion assignment.
    """
    u, v = np.meshgrid(np.array([-.028, .028])[:, None] + np.linspace(-.016, .016, 9),
                       np.linspace(-.021, .021, 11))
    xy = np.column_stack((u.ravel(), v.ravel()))

    def profile(mask, pose, excl=None, shadow=None):
        pos = xy @ _rotation(float(pose[2])).T + pose[:2]
        uv = np.rint(project(np.column_stack((pos, np.full(len(pos), .7805))))).astype(int)
        in_frame = np.all((uv >= 0) & (uv < SIZE), axis=1)
        uv_c = uv.clip(0, SIZE - 1)
        clear = (in_frame & (~excl[uv_c[:, 1], uv_c[:, 0]])) if excl is not None else in_frame
        mat = (mask[uv_c[:, 1], uv_c[:, 0]] > .5) & clear
        vis_cnt = clear.reshape(11, 2, 9).sum((0, 2))
        mat_cnt = mat.reshape(11, 2, 9).sum((0, 2))
        occ = np.where(vis_cnt >= 8, mat_cnt / np.maximum(1.0, vis_cnt), 0.0)
        vfrac = vis_cnt.astype(np.float64) / 99.0
        if shadow is not None:
            sh_grid = (shadow[uv_c[:, 1], uv_c[:, 0]] & in_frame).reshape(11, 2, 9).mean((0, 2))
        else:
            sh_grid = np.zeros(2, dtype=np.float64)
        return occ, vfrac, float(in_frame.mean()), sh_grid

    prev = fast_color_features_tensor(before)[1][0, 0].cpu().numpy()
    curr = after[0, 0].cpu().numpy()
    pa_list, va_list, qa_list, sha_list = zip(*(profile(prev, box, arm_mask, arm_shadow) for box in old))
    pb_list, vb_list, qb_list, _ = zip(*(profile(curr, box, arm_mask, None) for box in new))
    pa = np.stack(pa_list, axis=0)
    va = np.stack(va_list, axis=0)
    pb = np.stack(pb_list, axis=0)
    vb = np.stack(vb_list, axis=0)
    sha = np.stack(sha_list, axis=0)

    eff_pa = pa.copy()
    eff_va = va.copy()
    comm_arr = None
    if ledger is not None:
        led_arr = np.clip(np.asarray(ledger, dtype=np.float64).reshape(2, 2), 0.0, 1.0)
        if committed is not None:
            comm_arr = np.clip(np.asarray(committed, dtype=np.float64).reshape(2, 2), 0.0, 1.0)
        for i in range(2):
            for c in range(2):
                led = float(led_arr[i, c])
                occluded_old = (va[i, c] < 0.75) or (sha[i, c] > 0.20)
                if occluded_old:
                    if led > 0.10:
                        eff_pa[i, c] = max(float(pa[i, c]), 0.70 * led)
                        eff_va[i, c] = max(float(va[i, c]), 0.85)
                    else:
                        w_obs = min(1.0, float(va[i, c]) / 0.75)
                        eff_pa[i, c] = w_obs * float(pa[i, c])
                        eff_va[i, c] = max(float(va[i, c]), 0.75)

    def cost(order):
        total = 0.0
        for i, j in enumerate(order):
            w = np.minimum(eff_va[i], vb[j])
            total += float((w * np.abs(eff_pa[i] - pb[j])).sum())
        return total

    def travel(order):
        return sum(float(np.linalg.norm(old[i, :2] - new[j][:2])) for i, j in enumerate(order))

    direct, reverse = (0, 1), (1, 0)
    nearest = min((direct, reverse), key=travel)
    match = min((direct, reverse), key=cost)
    if match == nearest:
        return nearest
    c_near = cost(nearest)
    c_match = cost(match)
    if (
        min(*qa_list, *qb_list) >= .75
        and arm_mask is None
        and c_near - c_match > .38
        and c_match < .58
    ):
        return match
    max_col_vb = float(vb.max())
    min_eff_va = min(float(eff_va[0].max()), float(eff_va[1].max()))
    old_diff = float(np.abs(eff_pa[0] - eff_pa[1]).sum())
    after_diff = float(np.abs(pb[0] - pb[1]).sum())
    has_after_signal = (
        any(float(pb[j, c]) >= 0.30 and float(vb[j, c]) >= 0.35 for j in range(2) for c in range(2))
        and after_diff >= 0.25
    )
    has_committed_contra = False
    if comm_arr is not None:
        for i, j_near in enumerate(nearest):
            for c in range(2):
                if comm_arr[i, c] >= 0.35 and vb[j_near, c] >= 0.50 and pb[j_near, c] < 0.15:
                    has_committed_contra = True
    both_clear = min(float(vb[0].mean()), float(vb[1].mean())) >= 0.70
    min_margin = 0.38 if both_clear else 0.22
    if (
        max_col_vb >= 0.60
        and min_eff_va >= 0.55
        and old_diff >= 0.35
        and (has_after_signal or has_committed_contra)
        and c_near - c_match > min_margin
        and c_match < .58
    ):
        return match
    return nearest


@torch.inference_mode()
def observe_change(policy, before, after):
    from .demo_policy import _fit_prefill_rim, _project_np_fast
    s = policy.state
    vis = policy.actor.base.vision
    policy._init_front_cache = policy._init_frame_cache = None
    policy._fast_vision.reset_caches()
    if float(s["initial_target_known"][0, 0]) < .5:
        policy._tray_check = None
        policy._static_row_checked = False
        policy._row_cal_offset = np.zeros(2, dtype=np.float64)
        s["box_count_streak"].zero_()
        s["full_view_streak"].zero_()
        if float(s["calibration_active"][0, 0]) > .5:
            a, b = _front(policy, before), _front(policy, after)
            diff = ((a - b).abs().amax(dim=1)[0] > 12).cpu().numpy()
            old_cal = s["calibration_source_xy"][0].detach().cpu().numpy().astype(float)
            if diff.any() and _changed(diff, (*old_cal, 0.), .122, .104, _project_np_fast) >= .005:
                from .live_source import _source_match
                h = s["calibration_front_h"].detach().cpu().numpy()
                now, quality = _source_match(after, h)
                if quality >= 26:
                    was, prior_q = _source_match(before, h)
                    if prior_q >= 26 and abs(old_cal - was).max() < 0.004:
                        shift = now - was
                        xy = old_cal + shift if abs(shift).max() > 0.00055 else old_cal
                    else:
                        xy = now
                    s["calibration_source_xy"].copy_(
                        s["calibration_source_xy"].new_tensor(xy).reshape_as(s["calibration_source_xy"])
                    )
        return
    a, b = _front(policy, before), _front(policy, after)
    diff = ((a - b).abs().amax(dim=1)[0] > 12).cpu().numpy()
    if not diff.any():
        return
    neutral, material = fast_color_features_tensor(b)
    policy._last_front_256 = b
    policy._last_cookie_mask = material
    vis._last_front_cookie_ref = material
    src = s["source_xy"][0].detach().cpu().numpy().astype(float)
    old = s["target_geometry"][0].reshape(2, 7).detach().cpu().numpy().astype(float)
    indices = np.flatnonzero(s["target_geometry_valid"][0].cpu().numpy() > .5)
    changed = [j for j in indices if _changed(diff, old[j], old[j, 3] + .004, old[j, 4] + .004, _project_np_fast) >= .022]
    source_diff = _changed(diff, (*src, 0.), .122, .104, _project_np_fast)
    if source_diff >= .005:
        from .live_source import update_source
        update_source(policy, before, after)
        src = s["source_xy"][0].detach().cpu().numpy().astype(float)
        # Above the tray, a selected pickup may have moved or disappeared.
        # Return to the same planning transition used by a wrist contradiction.
        # Keep past placements, the hand, the clock and calibration intact.
        if int(s["phase"][0].argmax()) in (1, 2):
            s["phase"].zero_()
            s["phase"][0, 0] = 1
            s["age"].zero_()
            s["stable"].zero_()
            s["source_replans"].add_(1)
            policy._pending_placement = None
    if not changed:
        return
    eef = getattr(policy, "_last_eef_pose", None)
    joints = getattr(policy, "_last_arm_joints", None)
    held_cnt, held_grp, pick_q = _held_packet_pose(policy)
    unchanged = ((a - b).abs().amax(dim=1)[0] <= 10).cpu().numpy()
    arm_roi = _arm_mask(eef, joints, pad_m=0.015, held_count=held_cnt, group_local=held_grp, pick_q=pick_q)
    arm_tight = _arm_mask(eef, joints, pad_m=0.004, held_count=held_cnt, group_local=held_grp, pick_q=pick_q)
    if len(changed) == 1:
        j = changed[0]
        other = old[1 - j] if len(indices) == 2 else None
        result, handled = _locate_moved_tray(
            policy, b, diff, neutral, material, old[j], src, other, source_diff, len(indices) == 1,
            arm_roi=arm_roi, unchanged=unchanged,
        )
        if result is not None:
            updated = old[j].copy()
            updated[:3] = result
            _update_target(policy, old[j], updated, j)
            _schedule_recheck(policy, j, updated, eef, arm_roi, arm_tight, unchanged, failed=False)
            return
        if handled:
            return
    track = policy._track_prefill_rim
    detected, valid, scores = vis._target_pose(neutral)
    policy._track_prefill_rim = track
    pool = list(np.flatnonzero(valid[0].cpu().numpy() > .5))

    def distance(k, j):
        return float(np.linalg.norm(detected[0, k, :2].cpu().numpy() - old[j, :2]))

    # Match unchanged boxes first. A jump across the other box can invert y order.
    for j in indices:
        if j not in changed and pool:
            best = min(pool, key=lambda k: distance(k, j))
            if distance(best, j) < .020:
                pool.remove(best)
    candidates = [detected[0, k].clone() for k in pool]
    if len(changed) == 2 and len(candidates) == 1:
        from .pair_rims import moved_rim
        first_pose = candidates[0][:3].detach().cpu().numpy().astype(float)
        first_j = min(changed, key=lambda j: float(np.linalg.norm(first_pose[:2] - old[j, :2])))
        other_j = changed[1] if changed[0] == first_j else changed[0]
        arm_occ = (arm_roi & unchanged) if arm_roi is not None else None
        second = moved_rim(
            b[0].cpu().numpy(), src, old[other_j, 4], first_pose,
            occluded=arm_occ, use_skirt=True,
        )
        if second is not None and _changed(diff, second, old[other_j, 3] + .004, old[other_j, 4] + .004, _project_np_fast) >= .022:
            extra = candidates[0].clone()
            extra[:3] = extra.new_tensor(second)
            candidates.append(extra)
    if len(changed) == len(candidates) == 2:
        picks = np.stack([c[:3].detach().cpu().numpy().astype(float) for c in candidates], axis=0)
        rows_pair = np.maximum(1.0, old[changed, 5])
        comm_pair = s["target_committed"][0].detach().cpu().numpy().reshape(2, 2, 10)[changed].sum(-1) / rows_pair[:, None]
        res_pair = np.maximum(
            s["target_reserved"][0].detach().cpu().numpy().reshape(2, 2, 10)[changed],
            s["initial_target_mask"][0].detach().cpu().numpy().reshape(2, 2, 10)[changed],
        ).sum(-1) / rows_pair[:, None]
        ledger_pair = np.maximum(comm_pair, res_pair)
        arm_occ_pair = (arm_roi & unchanged) if (arm_roi is not None and unchanged is not None) else arm_tight
        order = _pair_order(
            old[changed], picks, a, material, _project_np_fast,
            ledger=ledger_pair, committed=comm_pair, arm_mask=arm_occ_pair, arm_shadow=arm_roi,
        )
        pairs = [(changed[i], candidates[order[i]]) for i in range(2)]
    elif len(changed) == 2 and len(candidates) == 1:
        c0 = candidates[0][:3].detach().cpu().numpy().astype(float)
        best_j = min(changed, key=lambda j: float(np.linalg.norm(c0[:2] - old[j, :2])))
        other_j = changed[1] if changed[0] == best_j else changed[0]
        # Guard against assigning a single clearly visible filled/empty candidate to the wrong
        # tray when the other tray is hidden behind the arm during a swap.
        led_all = np.maximum(
            np.maximum(
                s["target_committed"][0].detach().cpu().numpy().reshape(2, 2, 10),
                s["target_reserved"][0].detach().cpu().numpy().reshape(2, 2, 10),
            ),
            s["initial_target_mask"][0].detach().cpu().numpy().reshape(2, 2, 10),
        ).sum(-1)
        led_best = np.clip(led_all[best_j] / max(1.0, float(old[best_j, 5])), 0.0, 1.0)
        led_other = np.clip(led_all[other_j] / max(1.0, float(old[other_j, 5])), 0.0, 1.0)
        if float(np.abs(led_best - led_other).sum()) >= 0.60:
            u_s, v_s = np.meshgrid(np.array([-.028, .028])[:, None] + np.linspace(-.016, .016, 9),
                                   np.linspace(-.021, .021, 11))
            xy_s = np.column_stack((u_s.ravel(), v_s.ravel())) @ _rotation(float(c0[2])).T + c0[:2]
            uv_s = np.rint(_project_np_fast(np.column_stack((xy_s, np.full(len(xy_s), .7805))))).astype(int)
            in_f = np.all((uv_s >= 0) & (uv_s < SIZE), axis=1)
            uv_c = uv_s.clip(0, SIZE - 1)
            arm_occ_s = (arm_roi & unchanged) if (arm_roi is not None and unchanged is not None) else arm_tight
            clr = (in_f & (~arm_occ_s[uv_c[:, 1], uv_c[:, 0]])) if arm_occ_s is not None else in_f
            mat_np = material[0, 0].cpu().numpy()
            vc = clr.reshape(11, 2, 9).sum((0, 2))
            w_c = vc.astype(np.float64) / 99.0
            occ_c = np.where(vc >= 8, ((mat_np[uv_c[:, 1], uv_c[:, 0]] > .5) & clr).reshape(11, 2, 9).sum((0, 2)) / np.maximum(1.0, vc), 0.0)
            if float(w_c.max()) >= 0.60 and bool(np.any((w_c >= 0.50) & (occ_c >= 0.35))):
                d_best = float((w_c * np.abs(occ_c - 0.70 * led_best)).sum())
                d_other = float((w_c * np.abs(occ_c - 0.70 * led_other)).sum())
                if (d_best - d_other) > 0.30 and d_other < 0.30:
                    best_j = other_j
        pairs = [(best_j, candidates[0])]
    else:
        pairs = []
        rem = list(candidates)
        for j in changed:
            if not rem:
                break
            best_idx = min(range(len(rem)), key=lambda i: float(np.linalg.norm(rem[i][:2].detach().cpu().numpy() - old[j, :2])))
            pairs.append((j, rem.pop(best_idx)))
    updated_ids = set()
    for j, box in pairs:
        box = box.clone()
        box[3:] = box.new_tensor(old[j, 3:])
        fitted = _fit_prefill_rim(b, box, [tuple(old[j, 4:])])
        if abs(float(fitted[2])) > math.pi / 2 + .001:
            continue
        fitted_np = fitted.cpu().numpy().astype(float)
        fitted_np[:2] += _front_cal_offset(policy, len(indices) == 1, pose=fitted_np)
        _update_target(policy, old[j], fitted_np, j)
        updated_ids.add(j)
    if len(changed) == 1:
        j = changed[0]
        if j in updated_ids:
            if len(indices) == 1:
                policy._row_cal_offset = np.zeros(2, dtype=np.float64)
            pose_now = s["target_geometry"][0].reshape(2, 7)[j].detach().cpu().numpy().astype(float)
            _schedule_recheck(policy, j, pose_now, eef, arm_roi, arm_tight, unchanged, failed=False)
        else:
            _schedule_recheck(policy, j, old[j], eef, arm_roi, arm_tight, unchanged, failed=True)
            motion = policy._motion_cache
            if motion.valid and motion.phase_idx == 9:
                motion.phase_idx = 8
                motion.age = motion.stable = 0.
    elif len(changed) == 2:
        pending = getattr(policy, "_recheck_moved_target", None)
        arm_occ_2 = (arm_roi & unchanged) if (arm_roi is not None and unchanged is not None) else None
        for j in changed:
            if j in updated_ids:
                pose_now = s["target_geometry"][0].reshape(2, 7)[j].detach().cpu().numpy().astype(float)
                m1, x1 = _rim_occlusion(arm_occ_2, pose_now)
                m2, x2 = _rim_occlusion(arm_tight, pose_now)
                if eef is not None and (max(x1, x2) >= 0.20 or max(m1, m2) >= 0.08):
                    _schedule_recheck(policy, j, pose_now, eef, arm_roi, arm_tight, unchanged, failed=False)
                elif pending is not None:
                    pending.pop(j, None)
            else:
                _schedule_recheck(policy, j, old[j], eef, arm_roi, arm_tight, unchanged, failed=True)


def _ready_transport_entry(policy, observation=None):
    """Return the first occluded/failed recheck entry ready for a pre-descent or ph=0 front check."""
    pending = getattr(policy, "_recheck_moved_target", None)
    if not pending:
        return None
    state, mc = policy.state, policy._motion_cache
    if float(state["initial_target_known"][0, 0]) < .5:
        return None
    eef = (
        np.asarray(observation["observation.eef_pose"][:7], dtype=np.float64)
        if observation is not None and "observation.eef_pose" in observation
        else getattr(policy, "_last_eef_pose", None)
    )
    if eef is None:
        return None
    joints = (
        np.asarray(observation["observation.state"][:7], dtype=np.float64)
        if observation is not None and "observation.state" in observation
        else getattr(policy, "_last_arm_joints", None)
    )
    held_cnt, held_grp, pick_q = _held_packet_pose(policy)
    arm = _arm_mask(eef, joints, pad_m=0.004, held_count=held_cnt, group_local=held_grp, pick_q=pick_q)
    selected = state["selected_target"].reshape(2, -1).sum(1)
    boxes = state["target_geometry"][0].reshape(2, 7).detach().cpu().numpy().astype(float)
    for j in sorted(pending):
        rec = pending[j]
        if float(state["target_geometry_valid"][0, j]) < .5:
            continue
        if (not rec["failed"]) and rec["edit_occ"] < 0.20 and (not rec.get("clipped", False)):
            continue
        edit_eef = rec.get("edit_eef")
        if edit_eef is not None and math.hypot(float(eef[0]) - edit_eef[0], float(eef[1]) - edit_eef[1]) < .015:
            continue
        cur_mean, cur_max = _rim_occlusion(arm, boxes[j])
        if (not rec["done_transport"]) and mc.valid and mc.phase_idx == 8 and mc.route_active < .5:
            if float(selected[j]) > .5:
                hover_z = float(mc.place[2]) + (.082 - .037 * float(mc.transport_lowered))
                xy_err = math.hypot(float(eef[0]) - float(mc.place[0]), float(eef[1]) - float(mc.place[1]))
                z_err = abs(float(eef[2]) - hover_z)
                if (rec["failed"] or (xy_err < .025 and z_err < .020)) and (
                    cur_max < max(.20, rec["edit_occ"] - .10)
                    or cur_max < .25
                    or (cur_mean < .35 and cur_mean < rec.get("edit_mean", rec["edit_occ"]) - .15)
                ):
                    return j, rec, arm
        if (not mc.valid) and float(state["phase"][0, 0]) > .5 and cur_max < .15:
            return j, rec, arm
    return None


def recheck_ready(policy, observation=None):
    """Return True when a previously occluded/failed target move has a cleaner front view."""
    return _ready_transport_entry(policy, observation) is not None


@torch.inference_mode()
def recheck_moved_target(policy, observation):
    """Re-localize moved targets on pre-descent/ph=0 clearings or unobstructed ph=1 source views."""
    pending = getattr(policy, "_recheck_moved_target", None)
    if not pending:
        return False
    front_rgb = observation.get("observation.images.front")
    if front_rgb is None or np.asarray(front_rgb).size == 0 or float(np.asarray(front_rgb).max()) <= 1.0:
        return False
    state, mc = policy.state, policy._motion_cache
    updated_any = False

    ready_tr = _ready_transport_entry(policy, observation)
    if ready_tr is not None:
        j, rec, arm = ready_tr
        in_ph8 = bool(mc.valid and mc.phase_idx == 8)
        if in_ph8:
            rec["done_transport"] = True
        b = _front(policy, front_rgb)
        neutral_b, material_b = fast_color_features_tensor(b)
        src = state["source_xy"][0].detach().cpu().numpy().astype(float)
        old = state["target_geometry"][0].reshape(2, 7).detach().cpu().numpy().astype(float)
        indices = np.flatnonzero(state["target_geometry_valid"][0].cpu().numpy() > .5)
        other = old[1 - j] if len(indices) == 2 else None
        hover_min_gain = 0.060 if (in_ph8 and (not rec["failed"])) else 0.025
        updated, improved, severe_mismatch = _recheck_single_clear(
            policy, b, neutral_b, material_b, old[j], src, other, len(indices) == 1,
            arm_mask=arm, failed=bool(rec["failed"]), min_gain=hover_min_gain,
        )
        if updated is not None and improved:
            dxy = math.hypot(float(updated[0] - old[j, 0]), float(updated[1] - old[j, 1]))
            dyaw = abs(_wrap_yaw(float(updated[2] - old[j, 2])))
            allow_small = dxy <= .028 and dyaw <= math.radians(8.0)
            if in_ph8 and (not rec["failed"]) and (not severe_mismatch):
                # Never overwrite a diff-locked clipped or low-occlusion pose with a
                # non-severe diff-less hover wiggle while holding cookies above the tray.
                if rec.get("clipped", False) or float(rec.get("edit_occ", 0.0)) < 0.35:
                    allow_small = False
            if (
                rec["failed"]
                or allow_small
                or ((rec["edit_occ"] >= 0.50 or rec.get("clipped", False)) and severe_mismatch)
            ):
                _update_target(policy, old[j], updated, j)
                updated_any = True
                rec["failed"] = False
        box_now = state["target_geometry"][0].reshape(2, 7)[j].detach().cpu().numpy().astype(float)
        _, cur_max = _rim_occlusion(arm, box_now)
        if (not mc.valid) or ((not rec["failed"]) and (not rec["clipped"]) and cur_max < .15):
            pending.pop(j, None)
        return updated_any

    if float(state["phase"][0, 1]) < .5 or mc.valid:
        return False
    eef = np.asarray(observation["observation.eef_pose"][:3], dtype=np.float64)
    if float(eef[1]) < 0.22:
        return False
    old = state["target_geometry"][0].reshape(2, 7).detach().cpu().numpy().astype(float)
    valid_mask = state["target_geometry_valid"][0].detach().cpu().numpy() > .5
    ready_clear = [
        j for j in sorted(pending)
        if 0 <= j < 2 and valid_mask[j] and math.hypot(float(eef[0]) - old[j, 0], float(eef[1]) - old[j, 1]) > 0.14
    ]
    if not ready_clear:
        return False
    b = _front(policy, front_rgb)
    neutral_b, material_b = fast_color_features_tensor(b)
    src = state["source_xy"][0].detach().cpu().numpy().astype(float)
    indices = np.flatnonzero(valid_mask)
    for j in ready_clear:
        rec = pending.pop(j)
        other = old[1 - j] if len(indices) == 2 else None
        updated, improved, severe_mismatch = _recheck_single_clear(
            policy, b, neutral_b, material_b, old[j], src, other, len(indices) == 1,
            arm_mask=None, failed=bool(rec["failed"]),
        )
        if updated is not None and improved:
            moved_boxes = getattr(policy, "_target_moved_boxes", ())
            view = getattr(policy, "_tray_check", None)
            dxy_c = math.hypot(float(updated[0] - old[j, 0]), float(updated[1] - old[j, 1]))
            dyaw_c = abs(_wrap_yaw(float(updated[2] - old[j, 2])))
            static_clipped_wrist = (
                len(indices) == 1
                and j not in moved_boxes
                and not rec.get("failed")
                and view is not None
                and view.get("probs") is not None
                and _box_left_u(
                    float(old[j, 0]), float(old[j, 1]), float(old[j, 2]),
                    float(old[j, 3]) + WALL_HALF, float(old[j, 4]) + WALL_HALF,
                ) < 12.0
            )
            if static_clipped_wrist and (not severe_mismatch) and dxy_c <= 0.008 and dyaw_c <= math.radians(5.0):
                continue
            _update_target(policy, old[j], updated, j)
            updated_any = True
    return updated_any


@torch.inference_mode()
def recheck_clear_target(policy, obs):
    """Confirm a recently moved target pose once the empty hand clears the target zone."""
    return recheck_moved_target(policy, obs)


@torch.inference_mode()
def refine_after_move(policy, obs):
    """Check along the row when the open hand leaves a moved tray.

    The fixed camera can have a consistent translation error of several mm.
    Use the normal observation on the way out, without adding a view or any
    new motion. A wide rim pair constrains row position independently.
    """
    state = policy.state
    if float(state["phase"][0, 0]) < .5:
        return
    rgb = obs.get("observation.images.left_wrist")
    hand = obs["observation.eef_pose"]
    box = state["target_geometry"][0, :7]
    xy = box[:2].cpu().numpy()
    if (rgb is None or hand[2] < .825 or np.linalg.norm(hand[:2] - xy) > .120
            or float(obs["observation.state"][7]) < .65):
        return
    from .tray_reader import wrist_edges, cv2
    if cv2 is None:
        policy._check_moved_row = False
        return
    photo = torch.as_tensor(rgb, device=policy.device).permute(2, 0, 1)[None].float()
    eef = torch.as_tensor(hand[:7], device=policy.device)[None].float()
    adapter = policy._fast_vision._renderer.wrist
    cal = adapter(photo, eef, state["calibration_wrist_rotation"].reshape(1, 3, 3),
                  state["calibration_wrist_origin"], state["calibration_wrist_focal"])
    yaw = float(box[2])
    seed = np.asarray([[*xy, yaw, float(box[4]) * 1000]], np.float32)
    fit = wrist_edges(cal["rgb"][0].cpu().numpy(), cal["virtual_eef"][0].cpu().numpy(), seed)[0]
    if not (fit[4] > 4. and fit[6] > 2.):
        return
    policy._check_moved_row = False
    along = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
    across = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    diff_xy = np.asarray(fit[:2], dtype=np.float64) - np.asarray(xy, dtype=np.float64)
    offset = float(diff_xy @ along)
    cross = float(diff_xy @ across)
    yaw_err = abs(_wrap_yaw(float(fit[2]) - yaw))
    if yaw_err < .035:
        if .0020 < abs(offset) < .007:
            delta = along * (.60 * offset)
            box[:2].add_(box.new_tensor(delta))
            prev_off = getattr(policy, "_row_cal_offset", None)
            acc = (
                np.asarray(prev_off, dtype=np.float64) + delta
                if prev_off is not None
                else delta.copy()
            )
            acc_norm = float(np.linalg.norm(acc))
            if acc_norm > 0.007:
                acc = acc * (0.007 / acc_norm)
            policy._row_cal_offset = acc
            if hasattr(policy, "_fast_vision"):
                policy._fast_vision.reset_caches()
        if fit[5] > 2. and abs(offset) < .007 and abs(cross) < .007:
            pending = getattr(policy, "_recheck_moved_target", None)
            if pending and 0 in pending and not pending[0].get("failed"):
                pending.pop(0, None)


@torch.inference_mode()
def refine_static_row(policy, obs):
    """Refine static prefilled tray along-row position from an aligned overhead wrist view.

    At initial home and inspection viewpoints, residual wrist pitch/origin error projects
    along world X and propagates through the front homography onto steeply rotated trays.
    After a placement, the open hand hovers overhead in ``place_q`` where the symmetric
    inter-pad camera-X axis aligns directly with the tray row axis, isolating the true
    along-row offset without oblique depth lever-arm bias or extra arm motion.
    """
    if not hasattr(policy, "state") or not hasattr(policy, "_fast_vision"):
        return
    state = policy.state
    if (
        float(state["initial_target_known"][0, 0]) < .5
        or float(state["phase"][0, 0]) < .5
        or float(state["target_geometry_valid"].sum()) >= 1.5
        or float(state["source_committed"].sum()) < .5
    ):
        return
    cal_ready = (
        float(state["calibration_active"].item()) > .5
        or float(state.get("calibration_locked", state["calibration_active"]).item()) > .5
    )
    if not cal_ready:
        return
    rgb = obs.get("observation.images.left_wrist")
    hand = obs.get("observation.eef_pose")
    obs_state = obs.get("observation.state")
    if rgb is None or hand is None or obs_state is None:
        return
    rgb_arr = np.asarray(rgb)
    if rgb_arr.ndim != 3 or rgb_arr.size == 0 or float(rgb_arr.max()) <= 1.0:
        return
    box = state["target_geometry"][0, :7]
    xy = box[:2].cpu().numpy()
    if (
        float(hand[2]) < .825
        or float(np.linalg.norm(np.asarray(hand[:2], dtype=np.float64) - xy)) > .120
        or float(obs_state[7]) < .65
    ):
        return
    yaw = float(box[2])
    along = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
    across = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    qw, qx, qy, qz = (float(hand[3]), float(hand[4]), float(hand[5]), float(hand[6]))
    qnorm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qnorm < 1e-6:
        return
    qw, qx, qy, qz = qw / qnorm, qx / qnorm, qy / qnorm, qz / qnorm
    ux_x = 1.0 - 2.0 * (qy * qy + qz * qz)
    ux_y = 2.0 * (qx * qy + qw * qz)
    uy_z = 2.0 * (qy * qz + qw * qx)
    if abs(ux_x * along[0] + ux_y * along[1]) < 0.85 or abs(uy_z) < 0.85:
        return
    from .tray_reader import wrist_edges, cv2
    if cv2 is None:
        policy._static_row_checked = True
        return
    photo = torch.as_tensor(rgb, device=policy.device).permute(2, 0, 1)[None].float()
    eef = torch.as_tensor(hand[:7], device=policy.device)[None].float()
    adapter = policy._fast_vision._renderer.wrist
    cal = adapter(
        photo,
        eef,
        state["calibration_wrist_rotation"].reshape(1, 3, 3),
        state["calibration_wrist_origin"],
        state["calibration_wrist_focal"],
    )
    seed = np.asarray([[float(xy[0]), float(xy[1]), yaw, float(box[4]) * 1000.0]], np.float32)
    fit = wrist_edges(cal["rgb"][0].cpu().numpy(), cal["virtual_eef"][0].cpu().numpy(), seed)[0]
    if not (fit[4] > 4.0 and fit[6] > 2.0):
        return
    policy._static_row_checked = True
    diff_xy = np.asarray(fit[:2], dtype=np.float64) - np.asarray(xy, dtype=np.float64)
    offset = float(diff_xy @ along)
    cross = float(diff_xy @ across)
    yaw_err = abs(_wrap_yaw(float(fit[2]) - yaw))
    if yaw_err < .035 and abs(cross) < .010 and .0020 < abs(offset) < .007:
        gain = .80 if fit[5] > 2.0 else .60
        shift_y = gain * offset
        delta = along * shift_y
        box[:2].add_(box.new_tensor(delta))
        prev_off = getattr(policy, "_row_cal_offset", None)
        acc = (
            np.asarray(prev_off, dtype=np.float64) + delta
            if prev_off is not None
            else delta.copy()
        )
        acc_norm = float(np.linalg.norm(acc))
        if acc_norm > 0.007:
            acc = acc * (0.007 / acc_norm)
        policy._row_cal_offset = acc
        placed = getattr(policy, "_placed_intervals", None)
        inner_hy = float(box[4]) - WALL_HALF
        if placed and inner_hy > 0.01:
            for col_i in (0, 1):
                ivs = placed.get((0, col_i))
                if ivs:
                    placed[(0, col_i)] = [
                        (max(-inner_hy, lo_p - shift_y), min(inner_hy, hi_p - shift_y))
                        for lo_p, hi_p in ivs
                    ]
        pending_p = getattr(policy, "_pending_placement", None)
        if pending_p is not None and inner_hy > 0.01 and pending_p[0] == 0:
            pb, pc, plo, phi = pending_p
            policy._pending_placement = (
                pb,
                pc,
                max(-inner_hy, plo - shift_y),
                min(inner_hy, phi - shift_y),
            )
        policy._fast_vision.reset_caches()


@torch.inference_mode()
def decoupled_primary_source_y(
    source_reader,
    rgb: torch.Tensor,
    eef: torch.Tensor,
    coarse: torch.Tensor,
    cal_args: tuple,
    x_known: torch.Tensor,
    *,
    front_ok: bool = True,
    source_x_span_m: float = 0.0,
    same_frame_x: bool = False,
    allow_far_coarse: bool = False,
):
    """Estimate source Y from primary gray-to-wood outer -Y rim using a known source X.

    Decouples Y acquisition from same-frame -X wall visibility (allowing +X/+yaw wrist views
    when an adjacent target tray abuts the -X half of the source -Y rim) and ignores
    seam-only (light-to-dark) interior wall edges from nearby trays.
    """
    if (
        rgb.shape[0] != 1
        or len(cal_args) < 4
        or not bool(cal_args[3].reshape(-1)[0].item())
        or not hasattr(source_reader, "rectifier")
        or not hasattr(source_reader, "candidate")
    ):
        return None, False
    cam_rot, cam_orig, focal_px = cal_args[0], cal_args[1], cal_args[2]
    eef_f = eef
    x_val = x_known.to(eef_f).reshape(1, 1)
    plane_z = eef_f[:, :1] * 0.0 + 0.776
    rectified = source_reader.rectifier(rgb, eef_f, plane_z, cam_rot, cam_orig, focal_px)
    offsets = source_reader.offsets.to(eef_f)
    n_cand = int(offsets.numel())
    half = source_reader.source_half.to(eef_f)[None].expand(1, -1)
    many_rgb = rectified["rgb"][:, None].expand(-1, n_cand, -1, -1, -1).reshape(-1, 3, SIZE, SIZE)
    many_eef = eef_f[:, None].expand(-1, n_cand, -1).reshape(-1, 7)
    many_half = half[:, None].expand(-1, n_cand, -1).reshape(-1, 2)
    many_z = many_eef[:, :1] * 0.0 + 0.776
    many_yaw = many_eef[:, :1] * 0.0
    cam_world = eef_f[:, :3] + qrotate(normalized(eef_f[:, 3:7]), cam_orig.to(eef_f))
    cam_y = cam_world[:, 1:2]
    outer_hx = float(source_reader.source_half[0].item()) + float(WALL_HALF)
    outer_hy = float(source_reader.source_half[1].item()) + float(WALL_HALF)

    y_bases = []
    if front_ok:
        y_bases.append(coarse[:, 1:2].to(eef_f))
    if (not front_ok) or abs(float(coarse[0, 1].item()) - 0.315) > 0.015:
        y_bases.append(eef_f.new_full((1, 1), 0.315))
    # Half-step shifted sweep guarantees every legal source_y in [0.270, 0.360]
    # sits within <=3.75 mm of a 9 mm candidate center (eliminating band-edge misses).
    y_bases.append(eef_f.new_full((1, 1), 0.3225))

    near_x = (eef_f[:, :1] - x_val).abs() < (outer_hx + 0.030)
    for y_base in y_bases:
        centers = torch.stack((x_val.expand(1, n_cand), y_base + offsets[None]), dim=-1)
        fit = source_reader.candidate(many_rgb, many_eef, centers.reshape(-1, 2), many_half, many_z, many_yaw)
        support = fit["side_support"].reshape(1, n_cand, 4)[:, :, 2]
        spans = fit["side_span_m"].reshape(1, n_cand, 4)[:, :, 2]
        residuals = fit["side_residual_m"].reshape(1, n_cand, 4)[:, :, 2]
        angles = fit["side_angle_delta_rad"].reshape(1, n_cand, 4)[:, :, 2]
        seam_used = fit["seam_used"].reshape(1, n_cand, 4)[:, :, 2]
        side_valid = fit["side_valid"].reshape(1, n_cand, 4)[:, :, 2]
        raw_y = fit["raw_xy"].reshape(1, n_cand, 2)[:, :, 1]
        near_meas = near_x & ((eef_f[:, 1:2] - raw_y).abs() < (outer_hy + 0.055))

        primary_good = (
            side_valid
            & (~seam_used)
            & (support >= 8.0)
            & (spans > 0.050)
            & (residuals < 0.001)
            & (angles.abs() < 0.020)
            & near_meas
            & (raw_y >= 0.260)
            & (raw_y <= 0.370)
            & (cam_y > raw_y - outer_hy + 0.010)
        )
        score = (support * spans / (1.0 + (residuals / 0.0005).square())) * primary_good.to(eef_f)
        best = score.argmax(-1)
        sel_y = raw_y.gather(1, best[:, None])
        best_sc = score.gather(1, best[:, None])
        alt_mask = (raw_y - sel_y).abs() > 0.005
        alt_sc = torch.where(alt_mask, score, torch.zeros_like(score)).amax(-1, keepdim=True)
        y_ok = (best_sc > 0.35) & (alt_sc < 0.65 * best_sc)
        if front_ok:
            if not allow_far_coarse:
                y_ok = y_ok & ((sel_y - coarse[:, 1:2].to(eef_f)).abs() < 0.070)
            if same_frame_x and source_x_span_m > 0.160:
                y_ok = y_ok & ((source_x_span_m + (sel_y - coarse[:, 1:2].to(eef_f)).abs()) <= 0.216)
        if bool(y_ok[0, 0].item()):
            return sel_y, True
    return None, False


def source_y_seek_command(
    eef_pos: torch.Tensor,
    eef_quat: torch.Tensor,
    canonical_q: torch.Tensor,
    x_src: float,
    y_est: float,
) -> np.ndarray:
    """Compute an open-gripper +35 deg yaw +X vantage command to inspect the unobstructed source -Y rim."""
    wx = float(np.clip(float(x_src) - 0.030, 0.065, 0.155))
    wy_max = 0.275 if wx <= 0.145 else 0.265
    wy = float(np.clip(float(y_est) - 0.085, 0.225, wy_max))
    wz = 0.895
    wp = eef_pos.new_tensor([[wx, wy, wz]])
    half_yaw = 0.5 * math.radians(35.0)
    qyaw = eef_quat.new_tensor([[math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)]])
    desired = normalized(qmul(qyaw, canonical_q.to(eef_quat).reshape(1, 4)))
    err = wp - eef_pos
    dist = torch.linalg.vector_norm(err, dim=-1, keepdim=True).clamp_min(1e-8)
    dp = (0.55 * err) * torch.minimum(torch.ones_like(dist), 0.008 / dist) / 0.025
    drvec = qerr_local(eef_quat, desired)
    rdist = torch.linalg.vector_norm(drvec, dim=-1, keepdim=True).clamp_min(1e-8)
    dr = drvec * torch.minimum(torch.ones_like(rdist), 0.025 / rdist) / 0.10
    out = eef_pos.new_zeros(14)
    out[:3] = dp[0]
    out[3:6] = dr[0]
    out[6] = 1.0
    out[13] = 1.0
    return out.clamp(-1.0, 1.0).detach().cpu().numpy().astype(np.float64)
