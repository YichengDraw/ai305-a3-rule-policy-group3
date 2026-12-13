"""Identify two empty five-row trays or a single moving tray from calibrated front RGB.

The projected silhouettes of two adjoining trays can look like one large tray.
Look for all four rim strips per tray, including their inner shared boundary.
Lengths in this module are millimetres, angles are radians.
"""
from functools import lru_cache

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


@lru_cache(maxsize=1)
def _rim_grid():
    """Map the known horizontal rim plane to calibrated camera pixels once."""
    from .demo_policy import TARGET_RIM_Z, _project_np_fast

    xy = np.array([[-150, -100], [-150, 300], [270, -100], [270, 300]], np.float32)
    xyz = np.column_stack((xy * .001, np.full(4, TARGET_RIM_Z)))
    homography = cv2.getPerspectiveTransform(xy, _project_np_fast(xyz).astype(np.float32))

    # A 3.5 mm grid puts the two wall midlines exactly 18 and 10 samples
    # from the center. Its origin is the middle of the reachable workspace.
    y, x = np.mgrid[-74:75, -74:75].astype(np.float32) * 3.5
    angles = np.deg2rad(np.arange(-90, 90, 5, dtype=np.float32))
    c, s = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    wx = 55 + c*x - s*y
    wy = 95 + s*x + c*y
    # Orthogonal orientations use the same samples read in transposed order.
    points = np.stack((wx[:18], wy[:18]), -1).reshape(-1, 149, 2)
    uv = cv2.perspectiveTransform(points, homography)
    maps = cv2.convertMaps(uv, None, cv2.CV_16SC2)
    x, y = wx[:, 30:-30, 30:-30], wy[:, 30:-30, 30:-30]
    valid = (x >= -49) & (x <= 159) & (y >= 1) & (y <= 189)
    return maps, x, y, valid, angles, homography


def _gap(x, y, a, ref, hx=69., hy=41., height=41.):
    """Signed separation along the four rectangle axes. Negative means overlap."""
    dx, dy = x - ref[0], y - ref[1]
    u, v = np.cos(ref[2]), np.sin(ref[2])
    dx, dy = u*dx + v*dy, -v*dx + u*dy
    c, s = np.cos(a - ref[2]), np.sin(a - ref[2])
    ca, sa = abs(c), abs(s)
    return np.maximum.reduce((
        abs(dx) - hx - ca*69 - sa*height,
        abs(dy) - hy - ca*height - sa*69,
        abs(c*dx + s*dy) - 69 - ca*hx - sa*hy,
        abs(c*dy - s*dx) - height - ca*hy - sa*hx,
    ))


def _coarse_score_map(gray, hy=35., occluded=None, use_skirt=False, stationary=None, other_hx=69., other_hy=41.):
    maps, x, y, valid, angles, _ = _rim_grid()
    n = int(maps[0].shape[1])
    pad = (n - 89) // 2
    if occluded is not None:
        weight = (~occluded).astype(np.float32)
        gray_w = gray * weight
    else:
        weight = None
        gray_w = gray
    views = cv2.remap(gray_w, *maps, cv2.INTER_LINEAR).reshape(18, n, n)
    views = np.concatenate((views, np.rot90(views, axes=(1, 2)))).reshape(-1, n)
    # Average the central 83 percent of each wall. The outside flank
    # is usually darker, while the inside may include a bright floor.
    h = round(hy / 3.5)
    col_k = 2*int(.83*h)+1
    rows = cv2.boxFilter(views, -1, (31, 3)).reshape(36, n, n)
    cols = cv2.boxFilter(views, -1, (3, col_k)).reshape(36, n, n)
    if weight is not None:
        wviews = cv2.remap(weight, *maps, cv2.INTER_LINEAR).reshape(18, n, n)
        wviews = np.concatenate((wviews, np.rot90(wviews, axes=(1, 2)))).reshape(-1, n)
        rows = rows / np.maximum(cv2.boxFilter(wviews, -1, (31, 3)).reshape(36, n, n), .35)
        cols = cols / np.maximum(cv2.boxFilter(wviews, -1, (3, col_k)).reshape(36, n, n), .35)

    def at(img, i, j):
        return img[:, pad+j:pad+89+j, pad+i:pad+89+i]

    if use_skirt:
        # Camera-facing outer walls (26 mm tall) project outward onto the rim plane.
        # Shift their outer tabletop flank past the projected bottom edge so an
        # occluded opposite wall cannot pull the box onto the vertical side wall.
        ca, sa = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
        aa = np.arange(36, dtype=np.int32)[:, None, None]
        rr = np.arange(89, dtype=np.int32)[None, :, None]
        cc = np.arange(89, dtype=np.int32)[None, None, :]

        def skirt_steps(nx, ny, half_outer, max_step):
            ex = x + half_outer * nx
            ey = y + half_outer * ny
            sk = np.maximum(0., (26. / 500.25) * (nx * (500. - ex) + ny * (-180. - ey)))
            if stationary is not None:
                ox, oy, oa = stationary
                co, so = np.cos(oa), np.sin(oa)
                px = ex + (9. + sk) * nx - ox
                py = ey + (9. + sk) * ny - oy
                in_other = (abs(co * px + so * py) < other_hx + 3.) & (abs(-so * px + co * py) < other_hy + 3.)
                sk = np.where(in_other, 0., sk)
            return np.clip(np.rint(3. + sk / 3.5).astype(np.int32), 3, max_step)

        score = np.zeros(x.shape, dtype=np.float32)
        for sign in (1, -1):
            k_y = skirt_steps(-sign * sa, sign * ca, hy + 6., pad - h)
            outer_y = rows[aa, pad + rr + sign * (h + k_y), pad + cc]
            score = score + (at(rows, 0, sign * h) - .60 * outer_y - .15 * at(rows, 0, sign * (h - 3)))
            k_x = skirt_steps(sign * ca, sign * sa, 69., pad - 18)
            outer_x = cols[aa, pad + rr, pad + cc + sign * (18 + k_x)]
            score = score + (at(cols, sign * 18, 0) - .60 * outer_x - .15 * at(cols, sign * (18 - 3), 0))
    else:
        sides = ((rows, 0, h, 0, 3), (rows, 0, -h, 0, -3),
                 (cols, 18, 0, 3, 0), (cols, -18, 0, -3, 0))
        score = sum(at(g, u, v) - .60*at(g, u+du, v+dv) - .15*at(g, u-du, v-dv)
                    for g, u, v, du, dv in sides)
    return score, x, y, valid, angles


def _coarse(gray, source, stationary=None, hy=35., moving=False, occluded=None, use_skirt=False):
    score, x, y, valid, angles = _coarse_score_map(
        gray, hy=hy, occluded=occluded, use_skirt=use_skirt, stationary=stationary,
    )
    a, i, j = np.where(valid & (score > (.45 if moving else 1.1)))
    poses = np.stack([x[a, i, j], y[a, i, j], angles[a], score[a, i, j]], -1)
    poses = poses[_gap(*poses[:, :3].T, source, 124.6, 107.08, hy+6) >= -6.]
    if stationary is not None:
        poses = poses[_gap(*poses[:, :3].T, stationary) >= -5.]
    if not len(poses):
        return None
    first = poses[poses[:, 3].argmax()]
    if moving:
        # A clipped corner may match a tray rotated by a quarter turn.
        orthogonal = poses[(abs(np.cos(poses[:, 2] - first[2])) < .30)
                           & (poses[:, 3] > first[3] - .75)]
        if len(orthogonal):
            return np.stack((first, orthogonal[orthogonal[:, 3].argmax()]))
        return first[None]
    poses = poses[_gap(*poses[:, :3].T, first) >= -5.]
    if not len(poses):
        return None
    return np.stack([first, poses[poses[:, 3].argmax()]])


def _fine(gray, coarse, hy=35., occluded=None, use_skirt=False, stationary=None, shifts=None, angles=None,
          other_hx=69., other_hy=41.):
    """Search parallel to each side normal in 1 mm steps for each candidate yaw."""
    homography = _rim_grid()[-1]
    hy = np.float32(hy)
    cx, cy, yaw = np.asarray(coarse[:, :3], dtype=np.float32).T
    if shifts is None:
        shifts = np.arange(-7, 8, dtype=np.float32)
    if angles is None:
        angles = np.deg2rad(np.arange(-5, 6, dtype=np.float32))
    a = (yaw[:, None] + angles)[..., None, None, None, None]
    c, s = np.cos(a), np.sin(a)
    d = shifts[:, None, None, None]
    normals = np.array([-1., 1.], np.float32)[:, None, None]
    offsets = np.array([-3., 0., 3., 9., -9.], np.float32)[:, None]
    outer_mask = np.array([0., 0., 0., 1., 0.], np.float32)[:, None]
    along = np.linspace(-.83, .83, 15, dtype=np.float32)
    if occluded is not None:
        weight = (~occluded).astype(np.float32)
        gray_w = gray * weight
    else:
        weight = None
        gray_w = gray

    def side_offsets(nx, ny, half_outer):
        if not use_skirt:
            return offsets
        ex = cx[:, None, None, None, None, None] + half_outer * nx
        ey = cy[:, None, None, None, None, None] + half_outer * ny
        sk = np.maximum(0., (26. / 500.25) * (nx * (500. - ex) + ny * (-180. - ey)))
        if stationary is not None:
            ox, oy, oa = stationary
            co, so = np.cos(oa), np.sin(oa)
            px = ex + (9. + sk) * nx - ox
            py = ey + (9. + sk) * ny - oy
            in_other = (abs(co * px + so * py) < other_hx + 3.) & (abs(-so * px + co * py) < other_hy + 3.)
            sk = np.where(in_other, 0., sk)
        return offsets + outer_mask * sk.astype(np.float32)

    def probe(x, y):
        wx = cx[:, None, None, None, None, None] + c*x - s*y
        wy = cy[:, None, None, None, None, None] + s*x + c*y
        xy = np.stack([wx, wy], -1).astype(np.float32).reshape(-1, len(along)*5, 2)
        uv = cv2.perspectiveTransform(xy, homography)
        raw = cv2.remap(gray_w, uv, None, cv2.INTER_LINEAR).reshape(wx.shape)
        if weight is not None:
            w = cv2.remap(weight, uv, None, cv2.INTER_LINEAR).reshape(wx.shape)
            strips = raw.mean(-1) / np.maximum(w.mean(-1), .35)
        else:
            strips = raw.mean(-1)
        return (strips[..., :3].mean(-1) - .60*strips[..., 3] - .15*strips[..., 4]).sum(-1)

    off_x = side_offsets(normals * c, normals * s, 69.)
    off_y = side_offsets(-normals * s, normals * c, hy + 6.)
    sx = probe(d + normals*(63. + off_x), hy*along)
    sy = probe(63.*along, d + normals*(hy + off_y))
    score = sx.max(-1) + sy.max(-1)
    j = score.argmax(-1)
    i = np.arange(len(j))
    dx, dy = shifts[sx[i, j].argmax(-1)], shifts[sy[i, j].argmax(-1)]
    a = yaw + angles[j]
    c, s = np.cos(a), np.sin(a)
    return np.stack([cx + c*dx - s*dy, cy + s*dx + c*dy,
                     (a + np.pi/2) % np.pi - np.pi/2, score[i, j]], -1)


def _rim_contrast(front, center=125., scale=65.):
    gray = np.clip((front.min(0) - center) / scale, -1., 1.).astype(np.float32)
    gray[front.max(0) < 2] = 0  # missing samples outside the calibrated image
    return gray


def _shared_wall(gray, pair, valid_mask=None):
    """Look for a narrow dark gap bounded by two bright parallel rim strips."""
    pair = np.asarray(pair, dtype=np.float32)
    x, y, a = float(pair[0, 0]), float(pair[0, 1]), float(pair[0, 2])
    dx, dy = float(pair[1, 0]) - x, float(pair[1, 1]) - y
    da = float((float(pair[1, 2]) - a + np.pi / 2) % np.pi - np.pi / 2)
    am = a + 0.5 * da
    c, s = float(np.cos(am)), float(np.sin(am))
    long_off = abs(c * dx + s * dy)
    sep = abs(-s * dx + c * dy)
    if abs(da) > 0.14 or long_off > 28.0 or not (80.5 < sep < 102.0):
        return False
    half_ov = max(24.0, 56.0 - 0.5 * long_off)
    rim_off = max(7.0, 0.5 * sep - 35.0)
    along = np.linspace(-half_ov, half_ov, 33, dtype=np.float32)
    across = np.array([-rim_off, -1.5, 0.0, 1.5, rim_off], dtype=np.float32)[:, None]
    xy = np.stack((x + 0.5 * dx + c * along - s * across,
                   y + 0.5 * dy + s * along + c * across), -1)
    uv = cv2.perspectiveTransform(xy.astype(np.float32), _rim_grid()[-1])
    vals = cv2.remap(gray, uv, None, cv2.INTER_LINEAR)
    if valid_mask is not None:
        vis = (cv2.remap(valid_mask, uv, None, cv2.INTER_LINEAR) > 0.95).all(0)
    else:
        h, w = gray.shape[:2]
        vis = (
            (uv[..., 0] >= 1.0) & (uv[..., 0] <= w - 2.0)
            & (uv[..., 1] >= 1.0) & (uv[..., 1] <= h - 2.0)
        ).all(0) & (np.abs(vals).max(0) > 1e-5)
    if int(vis.sum()) < 9:
        return False
    left = vals[0, vis]
    gap = np.minimum.reduce((vals[1, vis], vals[2, vis], vals[3, vis]))
    right = vals[4, vis]
    rim = np.minimum(left, right)
    trough = rim - gap
    if float((gap > 0.55).mean()) > 0.15:
        return False
    unshadowed = rim > 0.25
    if int(unshadowed.sum()) < 7:
        return False
    if float((trough[unshadowed] > 0.20).mean()) < 0.70:
        return False
    if min(float(left.mean()), float(right.mean())) > max(0.60, float(gap.mean()) + 0.30):
        return True
    bright = (rim > 0.50) & (trough > 0.35)
    n_bright = int(bright.sum())
    if n_bright < 7 or n_bright < 0.25 * len(rim):
        return False
    if float(np.median(trough[unshadowed])) <= 0.30:
        return False
    return float(rim[bright].mean()) >= 0.60 and float(trough[bright].mean()) >= 0.45


def _find_seam_candidates(gray, valid_mask, cx, cy, yaw, rows):
    """Scan normal to a single detected tray for a bright-dark-bright shared seam."""
    homography = _rim_grid()[-1]
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    u_grid = np.linspace(-54.0, 54.0, 29, dtype=np.float32)
    if rows == 10:
        v_grid = np.arange(-25, 26, dtype=np.float32) * 2.0
        cand_ks = range(8, 43)
    else:
        v_grid = np.arange(-36, 37, dtype=np.float32) * 2.0
        cand_ks = tuple(range(8, 20)) + tuple(range(53, 65))
    vv = v_grid[:, None]
    uu = u_grid[None, :]
    xy = np.stack((cx + c * uu - s * vv, cy + s * uu + c * vv), axis=-1).astype(np.float32)
    uv = cv2.perspectiveTransform(xy, homography)
    patch = cv2.remap(gray, uv, None, cv2.INTER_LINEAR)
    if valid_mask is not None:
        vis = cv2.remap(valid_mask, uv, None, cv2.INTER_LINEAR) > 0.95
    else:
        h, w = gray.shape[:2]
        vis = (
            (uv[..., 0] >= 1.0) & (uv[..., 0] <= w - 2.0)
            & (uv[..., 1] >= 1.0) & (uv[..., 1] <= h - 2.0)
        )
    scored = []
    for k in cand_ks:
        g_row = np.minimum.reduce((patch[k - 1], patch[k], patch[k + 1]))
        g_vis = vis[k - 1] & vis[k] & vis[k + 1]
        best_r = None
        for r_step in (4, 5, 6, 7):
            ok = g_vis & vis[k - r_step] & vis[k + r_step]
            n_ok = int(ok.sum())
            if n_ok < 8:
                continue
            left = patch[k - r_step, ok]
            right = patch[k + r_step, ok]
            gap_v = g_row[ok]
            rim = np.minimum(left, right)
            trough = rim - gap_v
            bright = (rim > 0.50) & (trough > 0.30)
            n_bright = int(bright.sum())
            if n_bright < 6 or n_bright < 0.25 * n_ok:
                continue
            sc = (
                float(trough[bright].mean()) * (0.5 + 0.5 * (n_bright / float(n_ok)))
                + 0.2 * float(rim[bright].mean())
            )
            if best_r is None or sc > best_r[0]:
                best_r = (sc, float(v_grid[k]), float(r_step * 2.0))
        if best_r is not None:
            scored.append(best_r)
    if not scored:
        return []
    scored.sort(key=lambda item: item[0], reverse=True)
    peaks = []
    for item in scored:
        if all(abs(item[1] - p[1]) >= 10.0 for p in peaks):
            peaks.append(item)
            if len(peaks) >= 2:
                break
    return [(v_seam, rim_off) for _, v_seam, rim_off in peaks]


def _outer_rims_supported(gray, valid_mask, pair):
    """Verify each split tray has visible outer long-wall and short-end rim support."""
    homography = _rim_grid()[-1]
    h, w = gray.shape[:2]
    dx, dy = float(pair[1, 0] - pair[0, 0]), float(pair[1, 1] - pair[0, 1])
    along_long = np.linspace(-60.0, 60.0, 25, dtype=np.float32)
    along_end = np.linspace(-29.0, 29.0, 13, dtype=np.float32)
    for idx in range(2):
        bx, by, ba = float(pair[idx, 0]), float(pair[idx, 1]), float(pair[idx, 2])
        c, s = float(np.cos(ba)), float(np.sin(ba))
        to_other = (-s * dx + c * dy) * (1.0 if idx == 0 else -1.0)
        out_sgn = -1.0 if to_other >= 0.0 else 1.0

        lx = along_long[None, :]
        ly = np.array([out_sgn * 35.0], dtype=np.float32)[:, None]
        xy_l = np.stack((bx + c * lx - s * ly, by + s * lx + c * ly), axis=-1).astype(np.float32)
        uv_l = cv2.perspectiveTransform(xy_l, homography)
        rim_l = cv2.remap(gray, uv_l, None, cv2.INTER_LINEAR)[0]
        if valid_mask is not None:
            vis_l = cv2.remap(valid_mask, uv_l, None, cv2.INTER_LINEAR)[0] > 0.95
        else:
            vis_l = (
                (uv_l[0, :, 0] >= 1.0) & (uv_l[0, :, 0] <= w - 2.0)
                & (uv_l[0, :, 1] >= 1.0) & (uv_l[0, :, 1] <= h - 2.0)
            )
        if int(vis_l.sum()) < 3:
            return False
        vis_vals = rim_l[vis_l]
        if int((vis_vals > 0.35).sum()) < 3 or float(np.percentile(vis_vals, 75)) < 0.45:
            return False

        end_ok = False
        for end_sgn in (-1.0, 1.0):
            ex = np.array([end_sgn * 63.0], dtype=np.float32)[:, None]
            ey = along_end[None, :]
            xy_e = np.stack((bx + c * ex - s * ey, by + s * ex + c * ey), axis=-1).astype(np.float32)
            uv_e = cv2.perspectiveTransform(xy_e, homography)
            rim_e = cv2.remap(gray, uv_e, None, cv2.INTER_LINEAR)[0]
            if valid_mask is not None:
                vis_e = cv2.remap(valid_mask, uv_e, None, cv2.INTER_LINEAR)[0] > 0.95
            else:
                vis_e = (
                    (uv_e[0, :, 0] >= 1.0) & (uv_e[0, :, 0] <= w - 2.0)
                    & (uv_e[0, :, 1] >= 1.0) & (uv_e[0, :, 1] <= h - 2.0)
                )
            if int(vis_e.sum()) >= 8 and float(rim_e[vis_e].mean()) > 0.45:
                end_ok = True
                break
        if not end_ok:
            return False
    return True


def _split_from_single(gray, valid_mask, source, pose0):
    """Recover two parallel cropped 2x5 trays when a single box absorbed or hid one."""
    rows = int(round(float(pose0[5])))
    if rows not in (5, 10):
        return None
    cx = float(pose0[0]) * 1000.0
    cy = float(pose0[1]) * 1000.0
    yaw0 = float(pose0[2])
    yaws = (yaw0, yaw0 - 0.5 * np.pi if yaw0 > 0.0 else yaw0 + 0.5 * np.pi) if rows == 10 else (yaw0,)
    whole_orig = None
    best_pair = None
    best_mean = -1e9
    shifts_mid = np.arange(-12.0, 12.1, 2.0, dtype=np.float32)
    angles_mid = np.deg2rad(np.arange(-8.0, 8.1, 2.0, dtype=np.float32))
    shifts_fine = np.arange(-3.0, 3.1, 1.0, dtype=np.float32)
    angles_fine = np.deg2rad(np.arange(-3.0, 3.1, 1.0, dtype=np.float32))
    for yaw in yaws:
        seams = _find_seam_candidates(gray, valid_mask, cx, cy, yaw, rows)
        if not seams:
            continue
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        for v_seam, rim_off in seams:
            half_sep = 35.0 + rim_off
            v0 = v_seam - half_sep
            v1 = v_seam + half_sep
            inits = np.array([
                [cx - s * v0, cy + c * v0, yaw],
                [cx - s * v1, cy + c * v1, yaw],
            ], dtype=np.float32)
            mid = _fine(gray, inits, 35.0, shifts=shifts_mid, angles=angles_mid)
            pair = _fine(gray, mid[:, :3], 35.0, shifts=shifts_fine, angles=angles_fine)
            if not (
                (-52.0 <= pair[:, 0]).all() and (pair[:, 0] <= 162.0).all()
                and (-2.0 <= pair[:, 1]).all() and (pair[:, 1] <= 192.0).all()
            ):
                continue
            if pair[:, 3].min() < 1.5 or pair[:, 3].max() < 3.0:
                continue
            if _gap(*pair[0, :3], pair[1]) < -1.0:
                continue
            if _gap(*pair[:, :3].T, source, 124.6, 107.08).min() < -1.0:
                continue
            if not _shared_wall(gray, pair, valid_mask):
                continue
            if not _outer_rims_supported(gray, valid_mask, pair):
                continue
            pair_mean = float(pair[:, 3].mean())
            if rows == 10:
                if whole_orig is None:
                    orig = np.array([[cx, cy, yaw0]], dtype=np.float32)
                    whole_orig = float(_fine(gray, orig, float(pose0[4]) * 1000.0)[0, 3])
                if pair_mean <= whole_orig:
                    continue
            if rows == 5 or abs(float(pose0[4]) * 1000.0 - 70.0) > 1.0:
                da_m = float((pair[1, 2] - pair[0, 2] + np.pi / 2) % np.pi - np.pi / 2)
                mid_a = float((pair[0, 2] + 0.5 * da_m + np.pi / 2) % np.pi - np.pi / 2)
                mid_box = np.array([[
                    0.5 * (pair[0, 0] + pair[1, 0]),
                    0.5 * (pair[0, 1] + pair[1, 1]),
                    mid_a,
                ]], dtype=np.float32)
                whole_big = float(_fine(gray, mid_box, 70.0)[0, 3])
                if pair_mean <= whole_big:
                    continue
            if pair_mean > best_mean:
                best_mean = pair_mean
                best_pair = pair
        if best_pair is not None:
            break
    return best_pair


def _plane_rim_map(front):
    """Unclipped top-rim contrast map on the rim plane, penalizing chromatic tabletop/cookies."""
    lo = front.min(0).astype(np.float32)
    hi = front.max(0).astype(np.float32)
    chroma = np.maximum(np.float32(0.0), (hi - lo) - np.float32(28.0))
    g = np.clip((lo - np.float32(0.6) * chroma - np.float32(125.0)) / np.float32(80.0), -1.0, 1.0)
    valid_u8 = (hi >= 2.0).astype(np.uint8)
    valid_mask = cv2.erode(valid_u8, np.ones((3, 3), np.uint8)).astype(np.float32)
    g[valid_mask < 0.5] = 0.0
    return g, valid_mask


def _eval_plane_boxes(g, valid_mask, cands, source, other=None, hy=35.0, detailed=True, return_wall_vis=False):
    """Score candidate tray poses (N, 3) in mm/rad using all 4 top rims, skirt-aware flanks, and 4 corners."""
    cands = np.asarray(cands, dtype=np.float32)
    n = len(cands)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float32)
        empty_i = np.empty(0, dtype=np.int32)
        if return_wall_vis:
            return empty_f, empty_f, empty_f, empty_i, empty_i, np.empty((4, 0), dtype=bool)
        return empty_f, empty_f, empty_f, empty_i, empty_i

    homography = _rim_grid()[-1]
    h, w = g.shape[:2]
    cx = cands[:, 0:1]
    cy = cands[:, 1:2]
    yaw = cands[:, 2:3]
    c = np.cos(yaw)
    s = np.sin(yaw)
    hx = np.float32(63.0)
    hy = np.float32(hy)
    hx_o = np.float32(69.0)
    hy_o = np.float32(hy + 6.0)
    sx, sy = float(source[0]), float(source[1])
    if other is not None:
        ox, oy, oa = float(other[0]), float(other[1]), float(other[2])
        co, so = float(np.cos(oa)), float(np.sin(oa))
    else:
        ox = oy = co = so = 0.0

    def inside_obs(px, py, pad):
        hit = (np.abs(px - sx) < 124.6 + pad) & (np.abs(py - sy) < 107.08 + pad)
        if other is not None:
            dx = px - ox
            dy = py - oy
            hit = hit | (
                (np.abs(co * dx + so * dy) < 69.0 + pad)
                & (np.abs(-so * dx + co * dy) < 41.0 + pad)
            )
        return hit

    n_long = 13 if detailed else 7
    n_short = 9 if detailed else 5
    along_u = np.linspace(np.float32(-56.0), np.float32(56.0), n_long, dtype=np.float32)
    along_v = np.linspace(np.float32(-(hy - 7.0)), np.float32(hy - 7.0), n_short, dtype=np.float32)
    rim_offs = (-2.5, 0.0, 2.5) if detailed else (0.0,)
    n_rim = len(rim_offs)
    n_off = n_rim + 3

    wall_specs = (
        (np.full(n_short, -hx, np.float32), along_v, np.full(n_short, -hx_o, np.float32), along_v, -1.0, 0.0),
        (np.full(n_short, hx, np.float32), along_v, np.full(n_short, hx_o, np.float32), along_v, 1.0, 0.0),
        (along_u, np.full(n_long, -hy, np.float32), along_u, np.full(n_long, -hy_o, np.float32), 0.0, -1.0),
        (along_u, np.full(n_long, hy, np.float32), along_u, np.full(n_long, hy_o, np.float32), 0.0, 1.0),
    )

    xs_parts = []
    ys_parts = []
    wall_lens = []
    for lu_m, lv_m, lu_e, lv_e, nu_l, nv_l in wall_specs:
        m = len(lu_m)
        wall_lens.append(m)
        mx = cx + c * lu_m[None, :] - s * lv_m[None, :]
        my = cy + s * lu_m[None, :] + c * lv_m[None, :]
        ex = cx + c * lu_e[None, :] - s * lv_e[None, :]
        ey = cy + s * lu_e[None, :] + c * lv_e[None, :]
        nx = c * np.float32(nu_l) - s * np.float32(nv_l)
        ny = s * np.float32(nu_l) + c * np.float32(nv_l)
        sk = np.maximum(
            np.float32(0.0),
            np.float32(26.0 / 500.25) * (nx * (np.float32(500.0) - ex) + ny * (np.float32(-180.0) - ey)),
        )
        ox_n85 = mx + np.float32(8.5) * nx
        oy_n85 = my + np.float32(8.5) * ny
        near_tight = inside_obs(ox_n85, oy_n85, 1.0)
        near_step = np.where(near_tight, np.float32(7.2), np.float32(8.5))
        ox_near = mx + near_step * nx
        oy_near = my + near_step * ny
        ox_fraw = mx + (np.float32(8.5) + sk) * nx
        oy_fraw = my + (np.float32(8.5) + sk) * ny
        far_blocked = inside_obs(ox_fraw, oy_fraw, 3.0)
        ox_far = np.where(far_blocked, ox_near, ox_fraw)
        oy_far = np.where(far_blocked, oy_near, oy_fraw)
        for ro in rim_offs:
            xs_parts.append(mx + np.float32(ro) * nx)
            ys_parts.append(my + np.float32(ro) * ny)
        xs_parts.extend((ox_near, ox_far, mx - np.float32(9.0) * nx))
        ys_parts.extend((oy_near, oy_far, my - np.float32(9.0) * ny))

    # Four explicit rim corners and their three skirt-aware exterior flanks each.
    su = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float32)[None, :]
    sv = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float32)[None, :]
    kmx = cx + c * (su * hx) - s * (sv * hy)
    kmy = cy + s * (su * hx) + c * (sv * hy)
    kex = cx + c * (su * hx_o) - s * (sv * hy_o)
    key = cy + s * (su * hx_o) + c * (sv * hy_o)
    nux, nuy = c * su, s * su
    nvx, nvy = -s * sv, c * sv
    sku = np.maximum(
        np.float32(0.0),
        np.float32(26.0 / 500.25) * (nux * (np.float32(500.0) - kex) + nuy * (np.float32(-180.0) - key)),
    )
    skv = np.maximum(
        np.float32(0.0),
        np.float32(26.0 / 500.25) * (nvx * (np.float32(500.0) - kex) + nvy * (np.float32(-180.0) - key)),
    )
    kux_raw = kmx + (np.float32(8.5) + sku) * nux
    kuy_raw = kmy + (np.float32(8.5) + sku) * nuy
    ku_blk = inside_obs(kux_raw, kuy_raw, 2.0)
    kux = np.where(ku_blk, kmx + np.float32(7.2) * nux, kux_raw)
    kuy = np.where(ku_blk, kmy + np.float32(7.2) * nuy, kuy_raw)
    kvx_raw = kmx + (np.float32(8.5) + skv) * nvx
    kvy_raw = kmy + (np.float32(8.5) + skv) * nvy
    kv_blk = inside_obs(kvx_raw, kvy_raw, 2.0)
    kvx = np.where(kv_blk, kmx + np.float32(7.2) * nvx, kvx_raw)
    kvy = np.where(kv_blk, kmy + np.float32(7.2) * nvy, kvy_raw)
    kdx_raw = kmx + (np.float32(8.5) + sku) * nux + (np.float32(8.5) + skv) * nvx
    kdy_raw = kmy + (np.float32(8.5) + sku) * nuy + (np.float32(8.5) + skv) * nvy
    kd_blk = inside_obs(kdx_raw, kdy_raw, 2.0)
    kdx = np.where(kd_blk, kmx + np.float32(7.2) * nux + np.float32(7.2) * nvx, kdx_raw)
    kdy = np.where(kd_blk, kmy + np.float32(7.2) * nuy + np.float32(7.2) * nvy, kdy_raw)
    xs_parts.extend((kmx, kux, kvx, kdx))
    ys_parts.extend((kmy, kuy, kvy, kdy))

    all_x = np.concatenate(xs_parts, axis=1)
    all_y = np.concatenate(ys_parts, axis=1)
    pts = np.ascontiguousarray(np.stack((all_x, all_y), axis=-1), dtype=np.float32)
    uv = cv2.perspectiveTransform(pts, homography)
    vals = cv2.remap(g, uv, None, cv2.INTER_LINEAR)
    vis_raw = cv2.remap(valid_mask, uv, None, cv2.INTER_LINEAR)
    vis = (
        (vis_raw > 0.95)
        & (uv[..., 0] >= 1.5) & (uv[..., 0] <= w - 2.5)
        & (uv[..., 1] >= 1.5) & (uv[..., 1] <= h - 2.5)
    )

    wall_sc = np.zeros((4, n), dtype=np.float32)
    wall_vis = np.zeros((4, n), dtype=bool)
    min_pts = 3 if detailed else 2
    cursor = 0
    for wi, m in enumerate(wall_lens):
        span = n_off * m
        wv = vals[:, cursor : cursor + span].reshape(n, n_off, m)
        wk = vis[:, cursor : cursor + span].reshape(n, n_off, m)
        cursor += span
        rim_v = wv[:, :n_rim, :].mean(axis=1)
        rim_ok = wk[:, :n_rim, :].all(axis=1)
        near_v = wv[:, n_rim, :]
        near_ok = wk[:, n_rim, :]
        far_v = wv[:, n_rim + 1, :]
        far_ok = wk[:, n_rim + 1, :]
        in_v = wv[:, n_rim + 2, :]
        in_ok = wk[:, n_rim + 2, :]
        ok = rim_ok & near_ok
        far_eff = np.where(far_ok, far_v, near_v)
        in_eff = np.where(in_ok, in_v, np.float32(0.0))
        pt_sc = rim_v - np.float32(0.35) * near_v - np.float32(0.30) * far_eff - np.float32(0.15) * in_eff
        cnt = ok.sum(axis=1)
        w_ok = cnt >= min_pts
        wall_vis[wi] = w_ok
        wall_sc[wi] = np.where(
            w_ok,
            np.where(ok, pt_sc, np.float32(0.0)).sum(axis=1) / np.maximum(cnt, 1),
            np.float32(0.0),
        )

    axes_ok = (wall_vis[0] | wall_vis[1]) & (wall_vis[2] | wall_vis[3])
    n_vis_w = wall_vis.sum(axis=0).astype(np.int32)
    wall_mean = np.where(axes_ok, wall_sc.sum(axis=0) / np.maximum(n_vis_w, 1), np.float32(-10.0))
    wall_min = np.where(axes_ok, np.where(wall_vis, wall_sc, np.float32(10.0)).min(axis=0), np.float32(-10.0))

    cv_arr = vals[:, cursor : cursor + 16].reshape(n, 4, 4)
    ck_arr = vis[:, cursor : cursor + 16].reshape(n, 4, 4)
    c_rim = cv_arr[:, 0, :]
    c_rim_ok = ck_arr[:, 0, :]
    c_out_v = cv_arr[:, 1:, :]
    c_out_ok = ck_arr[:, 1:, :]
    c_out_cnt = c_out_ok.sum(axis=1)
    c_ok = c_rim_ok & (c_out_cnt >= 1)
    c_out_mean = np.where(
        c_ok,
        np.where(c_out_ok, c_out_v, np.float32(0.0)).sum(axis=1) / np.maximum(c_out_cnt, 1),
        np.float32(0.0),
    )
    c_sc = np.where(c_ok, c_rim - np.float32(0.65) * c_out_mean, np.float32(0.0))
    n_vis_c = c_ok.sum(axis=1).astype(np.int32)
    corner_mean = np.where(n_vis_c > 0, c_sc.sum(axis=1) / np.maximum(n_vis_c, 1), wall_mean)
    corner_min = np.where(n_vis_c > 0, np.where(c_ok, c_sc, np.float32(10.0)).min(axis=1), wall_min)

    score = np.where(
        axes_ok,
        np.float32(0.65) * wall_mean + np.float32(0.25) * corner_mean + np.float32(0.10) * wall_min,
        np.float32(-10.0),
    ).astype(np.float32)
    if return_wall_vis:
        return score, wall_min.astype(np.float32), corner_min.astype(np.float32), n_vis_w, n_vis_c, wall_vis
    return score, wall_min.astype(np.float32), corner_min.astype(np.float32), n_vis_w, n_vis_c


def _grid_around(center, du_vals, dv_vals, da_deg_vals):
    """Build a local (N, 3) grid in tray-local (du, dv) mm and yaw degrees around center."""
    cx0, cy0, a0 = float(center[0]), float(center[1]), float(center[2])
    du, dv, da = np.meshgrid(
        np.asarray(du_vals, dtype=np.float32),
        np.asarray(dv_vals, dtype=np.float32),
        np.deg2rad(np.asarray(da_deg_vals, dtype=np.float32)),
        indexing="ij",
    )
    du = du.reshape(-1)
    dv = dv.reshape(-1)
    a = (a0 + da.reshape(-1) + np.pi / 2) % np.pi - np.pi / 2
    c0, s0 = float(np.cos(a0)), float(np.sin(a0))
    wx = cx0 + c0 * du - s0 * dv
    wy = cy0 + s0 * du + c0 * dv
    return np.stack((wx, wy, a), axis=-1).astype(np.float32)


def _refine_plane_box(
    front, g, valid_mask, init_mm, source,
    other=None, soft_other=None, avoid_xy=None,
    wide=True, allow_global=True,
):
    """Jointly refine one 2x5 box on the rim plane and corners with strict non-overlap."""
    skirt_ref = other if other is not None else soft_other
    init_xy = np.asarray(init_mm[:2], dtype=np.float32)

    def legal(cands, gap_min=-1.0, use_voronoi=False):
        if not len(cands):
            return cands
        ok = (
            (cands[:, 0] >= -49.0) & (cands[:, 0] <= 159.0)
            & (cands[:, 1] >= 1.0) & (cands[:, 1] <= 189.0)
        )
        ok &= _gap(*cands[:, :3].T, source, 124.6, 107.08) >= gap_min
        if other is not None:
            ok &= _gap(*cands[:, :3].T, other) >= gap_min
        if use_voronoi and avoid_xy is not None:
            d_self = np.hypot(cands[:, 0] - init_xy[0], cands[:, 1] - init_xy[1])
            d_other = np.hypot(cands[:, 0] - float(avoid_xy[0]), cands[:, 1] - float(avoid_xy[1]))
            ok &= d_self <= d_other - 4.0
        return cands[ok]

    starts = []
    if wide:
        c1 = legal(
            _grid_around(
                init_mm,
                np.arange(-40.0, 40.1, 4.0, dtype=np.float32),
                np.arange(-40.0, 40.1, 4.0, dtype=np.float32),
                (-8.0, -4.0, 0.0, 4.0, 8.0),
            ),
            gap_min=-2.0,
            use_voronoi=(avoid_xy is not None),
        )
        best_s1 = -10.0
        if len(c1):
            s1, _, _, _, _ = _eval_plane_boxes(g, valid_mask, c1, source, skirt_ref, detailed=False)
            for idx in np.argsort(-s1):
                if float(s1[idx]) < 0.15:
                    break
                cand = c1[idx]
                if any(
                    float(np.hypot(cand[0] - p[0], cand[1] - p[1])) < 12.0
                    and abs(float(np.sin(cand[2] - p[2]))) < 0.25
                    for p in starts
                ):
                    continue
                starts.append(cand)
                if len(starts) == 1:
                    best_s1 = float(s1[idx])
                if len(starts) >= 3:
                    break
        if allow_global and best_s1 < 0.85:
            other_m = (
                None
                if other is None
                else np.array([other[0] * 0.001, other[1] * 0.001, other[2]], dtype=np.float32)
            )
            occ = None if float(valid_mask.min()) > 0.5 else (valid_mask < 0.5)
            extra = []
            for peak in moved_candidates(
                front, np.asarray(source[:2], dtype=np.float32) * 0.001, 0.035,
                other_m, occluded=occ, top_k=4, use_skirt=True,
            ):
                extra.append([peak[0] * 1000.0, peak[1] * 1000.0, peak[2]])
            perp_a = float((float(init_mm[2]) + np.pi) % np.pi - 0.5 * np.pi)
            extra.append([float(init_mm[0]), float(init_mm[1]), perp_a])
            extra_arr = legal(np.asarray(extra, dtype=np.float32), gap_min=-2.0, use_voronoi=False)
            if len(extra_arr):
                se, _, _, _, _ = _eval_plane_boxes(g, valid_mask, extra_arr, source, skirt_ref, detailed=True)
                for idx in np.argsort(-se):
                    if float(se[idx]) < 0.20:
                        break
                    cand = extra_arr[idx]
                    if all(
                        float(np.hypot(cand[0] - p[0], cand[1] - p[1])) >= 10.0
                        or abs(float(np.sin(cand[2] - p[2]))) >= 0.25
                        for p in starts
                    ):
                        starts.append(cand)
                        if len(starts) >= 5:
                            break
    else:
        starts.append(np.asarray(init_mm[:3], dtype=np.float32))

    if not starts:
        return None, -10.0, -10.0, -10.0

    best_pose = None
    best_sc = -10.0
    best_wm = -10.0
    best_cm = -10.0
    for st in starts:
        c2 = legal(
            _grid_around(
                st,
                np.arange(-4.0, 4.1, 2.0, dtype=np.float32),
                np.arange(-4.0, 4.1, 2.0, dtype=np.float32),
                (-4.0, -2.0, 0.0, 2.0, 4.0),
            ),
            gap_min=-1.0,
            use_voronoi=(avoid_xy is not None),
        )
        if not len(c2):
            continue
        s2, wm2, cm2, _, _ = _eval_plane_boxes(g, valid_mask, c2, source, skirt_ref, detailed=True)
        j = int(s2.argmax())
        if float(s2[j]) > best_sc:
            best_sc = float(s2[j])
            best_wm = float(wm2[j])
            best_cm = float(cm2[j])
            best_pose = c2[j].copy()

    if best_pose is None:
        return None, -10.0, -10.0, -10.0

    for step_d, rad_d, step_a, rad_a in ((1.0, 2.0, 0.75, 1.5), (0.5, 0.5, 0.5, 0.5)):
        c3 = legal(
            _grid_around(
                best_pose,
                np.arange(-rad_d, rad_d + 0.01, step_d, dtype=np.float32),
                np.arange(-rad_d, rad_d + 0.01, step_d, dtype=np.float32),
                np.arange(-rad_a, rad_a + 0.01, step_a, dtype=np.float32),
            ),
            gap_min=-1.0,
            use_voronoi=(avoid_xy is not None),
        )
        if not len(c3):
            continue
        s3, wm3, cm3, _, _ = _eval_plane_boxes(g, valid_mask, c3, source, skirt_ref, detailed=True)
        j = int(s3.argmax())
        if float(s3[j]) >= best_sc:
            best_sc = float(s3[j])
            best_wm = float(wm3[j])
            best_cm = float(cm3[j])
            best_pose = c3[j].copy()

    return best_pose, best_sc, best_wm, best_cm


def _verify_or_fix_pair(front, source, poses, values):
    """Verify two detected 5-row trays on the rim plane and corners; fix false edge/skirt peaks."""
    p = np.asarray(poses[:, :3], dtype=np.float32).copy()
    p[:, :2] *= 1000.0
    hy_ok = np.abs(np.asarray(poses[:, 4], dtype=np.float32) - 0.035) <= 0.001
    pair_gap = float(_gap(*p[0], p[1]))
    src_gaps = np.array(
        [float(_gap(*p[k], source, 124.6, 107.08)) for k in range(2)],
        dtype=np.float32,
    )

    g, valid_mask = _plane_rim_map(front)
    sc = np.empty(2, dtype=np.float32)
    wmin = np.empty(2, dtype=np.float32)
    cmin = np.empty(2, dtype=np.float32)
    nvis_w = np.empty(2, dtype=np.int32)
    nvis_c = np.empty(2, dtype=np.int32)
    pair_dist = float(np.linalg.norm(p[0, :2] - p[1, :2]))
    for k in range(2):
        oth = p[1 - k] if pair_dist > 40.0 else None
        s_k, wm_k, cm_k, nw_k, nc_k = _eval_plane_boxes(
            g, valid_mask, p[k : k + 1], source, oth, detailed=True,
        )
        sc[k], wmin[k], cmin[k], nvis_w[k], nvis_c[k] = s_k[0], wm_k[0], cm_k[0], nw_k[0], nc_k[0]

    solid = np.array([
        bool(
            hy_ok[k]
            and src_gaps[k] >= -1.0
            and nvis_w[k] == 4
            and nvis_c[k] == 4
            and sc[k] >= 0.85
            and wmin[k] >= 0.55
            and cmin[k] >= 0.55
        )
        for k in range(2)
    ], dtype=bool)

    # Fast path for easy accurate two-box scenes (<0.2 ms, zero extra search).
    if solid.all() and pair_gap >= -1.0:
        return None, True

    def moved_enough(a_mm, b_mm):
        dxy = float(np.linalg.norm(a_mm[:2] - b_mm[:2]))
        da = abs(float((a_mm[2] - b_mm[2] + np.pi / 2) % np.pi - np.pi / 2))
        return (dxy > 3.5) or (da > np.deg2rad(3.0))

    if solid.any():
        good = int(sc.argmax()) if solid.all() else (0 if solid[0] else 1)
        bad = 1 - good
        anchor = p[good]
        fit, fit_sc, fit_wm, _ = _refine_plane_box(
            front, g, valid_mask, p[bad], source,
            other=anchor, wide=True, allow_global=True,
        )
        must_fix = (not hy_ok[bad]) or (pair_gap < -1.0) or (src_gaps[bad] < -1.0)
        if fit is not None:
            if must_fix and fit_sc >= 0.70:
                out = p.copy()
                out[bad] = fit
                out[:, :2] *= 0.001
                return out, True
            if (
                (not must_fix)
                and moved_enough(fit, p[bad])
                and fit_sc >= max(0.75, float(sc[bad]) + 0.15)
                and fit_wm >= 0.30
            ):
                out = p.copy()
                out[bad] = fit
                out[:, :2] *= 0.001
                return out, True
        if (not must_fix) and float(values.min()) > 0.70:
            return None, True
        return None, False

    first = 0 if float(sc[0]) >= float(sc[1]) else 1
    second = 1 - first
    soft_oth = p[second] if pair_gap >= -1.0 else None
    avoid = (
        p[second, :2]
        if (pair_gap >= -1.0 and float(np.linalg.norm(p[first, :2] - p[second, :2])) > 40.0)
        else None
    )
    fit1, sc1, wm1, _ = _refine_plane_box(
        front, g, valid_mask, p[first], source,
        other=None, soft_other=soft_oth, avoid_xy=avoid,
        wide=True, allow_global=False,
    )
    if fit1 is None or sc1 < 0.65:
        if float(values.min()) > 0.70 and hy_ok.all() and pair_gap >= -1.0 and float(src_gaps.min()) >= -1.0:
            return None, True
        return None, False

    fit2, sc2, wm2, _ = _refine_plane_box(
        front, g, valid_mask, p[second], source,
        other=fit1, wide=True, allow_global=True,
    )
    if fit2 is None or sc2 < 0.65:
        if float(values.min()) > 0.70 and hy_ok.all() and pair_gap >= -1.0 and float(src_gaps.min()) >= -1.0:
            return None, True
        return None, False

    if float(_gap(*fit1, fit2)) < 30.0:
        pol1, psc1, pwm1, _ = _refine_plane_box(
            front, g, valid_mask, fit1, source,
            other=fit2, wide=False, allow_global=False,
        )
        if pol1 is not None and psc1 >= 0.65:
            fit1, sc1, wm1 = pol1, psc1, pwm1

    if float(_gap(*fit1, fit2)) < -1.0:
        return None, False

    fits = [None, None]
    fit_scs = [0.0, 0.0]
    fit_wms = [0.0, 0.0]
    fits[first], fit_scs[first], fit_wms[first] = fit1, sc1, wm1
    fits[second], fit_scs[second], fit_wms[second] = fit2, sc2, wm2

    out = p.copy()
    changed = False
    for k in range(2):
        must_k = (not hy_ok[k]) or (pair_gap < -1.0) or (src_gaps[k] < -1.0)
        if must_k:
            out[k] = fits[k]
            changed = True
        elif (
            moved_enough(fits[k], p[k])
            and fit_scs[k] >= max(0.75, float(sc[k]) + 0.15)
            and fit_wms[k] >= 0.30
        ):
            out[k] = fits[k]
            changed = True

    if float(_gap(*out[0], out[1])) < -1.0:
        out[0], out[1] = fits[0], fits[1]
        changed = True

    if changed or (not hy_ok.all()):
        out[:, :2] *= 0.001
        return out, True
    if float(values.min()) > 0.70:
        return None, True
    return None, False


def recover_pair(front, source_xy, poses, valid, values):
    """Return a corrected pair of XY/yaw poses in metres, or keep the original detector."""
    if cv2 is None:
        return None
    source = (*np.asarray(source_xy)*1000., 0.)
    if valid.min() > .5 and int(round(float(poses[0, 5]))) == 5 and int(round(float(poses[1, 5]))) == 5:
        fixed, handled = _verify_or_fix_pair(front, source, poses, values)
        if handled:
            return fixed
    gray = _rim_contrast(front)
    valid_mask = (front.max(0) >= 2).astype(np.float32)
    pair = None
    coarse = _coarse(gray, source)
    if coarse is not None:
        cand = _fine(gray, coarse)
        # Re-score the second rectangle around the refined first pose when
        # the coarse candidates shared a wall.
        if _gap(*cand[0, :3], cand[1]) < -1.:
            adjacent = _coarse(gray, source, cand[0], moving=True)
            if adjacent is not None:
                cand[1] = _fine(gray, adjacent[:1])[0]
            else:
                cand = None
        if (
            cand is not None
            and cand[:, 3].min() >= 1.5
            and cand[:, 3].max() >= 3.0
            and _gap(*cand[0, :3], cand[1]) >= -1.
            and _gap(*cand[:, :3].T, source, 124.6, 107.08).min() >= -1.
        ):
            # A single ten-row tray can score as two five-row trays against the floor.
            # Only split it if the average contrast per rim is stronger for the pair.
            if valid[0] > .5 and valid[1] < .5 and poses[0, 5] == 10:
                original = poses[:1, :3].copy()
                original[:, :2] *= 1000.
                whole = _fine(gray, original, poses[0, 4]*1000.)[0]
                if whole[3] < cand[:, 3].mean() or _shared_wall(gray, cand, valid_mask):
                    pair = cand
            else:
                pair = cand
    if pair is None and valid[0] > .5 and valid[1] < .5:
        pair = _split_from_single(gray, valid_mask, source, poses[0])
    if pair is None:
        return None
    # Keep poses already measured accurately by the silhouette detector.
    pair = pair[:, :3].copy()
    pair[:, :2] *= .001
    for old, ok in zip(poses, valid):
        if ok < .5 or abs(old[4] - .035) > .001:
            continue
        delta = np.linalg.norm(pair[:, :2] - old[:2], axis=1)
        i = delta.argmin()
        angle = (pair[i, 2] - old[2] + np.pi/2) % np.pi - np.pi/2
        if delta[i] < .0035 and abs(angle) < np.deg2rad(3):
            pair[i] = old[:3]
    if (
        valid.min() > .5
        and np.all(np.abs(poses[:, 4] - .035) <= .001)
        and np.array_equal(pair[np.argsort(pair[:, 1])], poses[np.argsort(poses[:, 1]), :3])
    ):
        return None
    return pair


def _refine_single_plane_shape(g, valid_mask, init_mm, source, hy_mm, seed_shifts, try_perp=False):
    """Search and sub-mm polish one candidate single-tray half-length on the rim plane."""
    hy_o = float(hy_mm) + 6.0

    def legal(cands):
        if not len(cands):
            return cands
        keep = (
            (cands[:, 0] >= -52.0) & (cands[:, 0] <= 162.0)
            & (cands[:, 1] >= -2.0) & (cands[:, 1] <= 192.0)
            & (_gap(*cands.T, source, 124.6, 107.08, hy_o) >= -1.0)
        )
        return cands[keep]

    c0, s0 = float(np.cos(init_mm[2])), float(np.sin(init_mm[2]))
    seed_list = [
        np.array(
            [
                init_mm[0] + c0 * du_s - s0 * dv_s,
                init_mm[1] + s0 * du_s + c0 * dv_s,
                init_mm[2],
            ],
            dtype=np.float32,
        )
        for du_s, dv_s in seed_shifts
    ]
    if try_perp:
        yaw_p = float(init_mm[2] - 0.5 * np.pi if init_mm[2] > 0.0 else init_mm[2] + 0.5 * np.pi)
        cp, sp = float(np.cos(yaw_p)), float(np.sin(yaw_p))
        d_perp = float(hy_mm) - 63.0
        perp_dvs = (0.0,) if abs(d_perp) < 3.0 else (0.0, d_perp, -d_perp)
        for dv_s in perp_dvs:
            seed_list.append(
                np.array(
                    [init_mm[0] - sp * dv_s, init_mm[1] + cp * dv_s, yaw_p],
                    dtype=np.float32,
                )
            )

    d1 = np.array([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=np.float32)
    a1 = np.array([-3.0, 0.0, 3.0], dtype=np.float32)
    c1 = legal(np.concatenate([_grid_around(sd, d1, d1, a1) for sd in seed_list], axis=0))
    if not len(c1):
        return None
    s1, _, _, _, _ = _eval_plane_boxes(g, valid_mask, c1, source, None, hy=hy_mm, detailed=False)
    order1 = np.argsort(-s1)
    peaks = []
    for idx in order1:
        if float(s1[idx]) < -5.0:
            break
        cand = c1[idx]
        if all(
            float(np.hypot(cand[0] - p[0], cand[1] - p[1])) > 6.0
            or abs(float((cand[2] - p[2] + np.pi / 2) % np.pi - np.pi / 2)) > np.deg2rad(10.0)
            for p in peaks
        ):
            peaks.append(cand)
            if len(peaks) >= 3:
                break
    if not peaks:
        return None

    best = None
    d2 = np.arange(-2.0, 2.01, 1.0, dtype=np.float32)
    a2 = np.arange(-1.5, 1.51, 0.75, dtype=np.float32)
    for pk in peaks:
        c2 = legal(_grid_around(pk, d2, d2, a2))
        if not len(c2):
            continue
        s2, wm2, cm2, nw2, nc2, wv2 = _eval_plane_boxes(
            g, valid_mask, c2, source, None, hy=hy_mm, detailed=True, return_wall_vis=True,
        )
        j2 = int(s2.argmax())
        if best is None or float(s2[j2]) > best[1]:
            best = (
                c2[j2].copy(),
                float(s2[j2]),
                float(wm2[j2]),
                float(cm2[j2]),
                int(nw2[j2]),
                int(nc2[j2]),
                wv2[:, j2].copy(),
            )
    if best is None:
        return None

    d3 = np.array([-0.5, 0.0, 0.5], dtype=np.float32)
    c3 = legal(_grid_around(best[0], d3, d3, d3))
    if len(c3):
        s3, wm3, cm3, nw3, nc3, wv3 = _eval_plane_boxes(
            g, valid_mask, c3, source, None, hy=hy_mm, detailed=True, return_wall_vis=True,
        )
        j3 = int(s3.argmax())
        if float(s3[j3]) >= best[1]:
            best = (
                c3[j3].copy(),
                float(s3[j3]),
                float(wm3[j3]),
                float(cm3[j3]),
                int(nw3[j3]),
                int(nc3[j3]),
                wv3[:, j3].copy(),
            )
    return best


def recover_single_empty(front, source_xy, pose):
    """Verify an empty single tray's size and pose on the rim plane and corners.

    Breaks 2D-silhouette skirt ambiguities (e.g. steep-yaw 2x5-sparse with a lit
    exterior vertical wall masquerading as a shifted 2x10 with an unlit wall)
    without altering accurate detections or cropped walls off-screen.
    """
    if cv2 is None:
        return None
    from native_nn.vision import TARGET_PITCH

    p0 = np.asarray(pose, dtype=np.float32).reshape(-1)
    if p0.size < 7:
        return None
    source = (*np.asarray(source_xy, dtype=np.float32) * 1000.0, 0.0)
    p0_mm = np.array([float(p0[0]) * 1000.0, float(p0[1]) * 1000.0, float(p0[2])], dtype=np.float32)
    hy0_mm = float(p0[4]) * 1000.0

    g, valid_mask = _plane_rim_map(front)
    s0_a, wm0_a, cm0_a, nw0_a, nc0_a, _ = _eval_plane_boxes(
        g, valid_mask, p0_mm[None], source, None, hy=hy0_mm, detailed=True, return_wall_vis=True,
    )
    sc0, wm0, cm0 = float(s0_a[0]), float(wm0_a[0]), float(cm0_a[0])
    nw0, nc0 = int(nw0_a[0]), int(nc0_a[0])
    src_gap0 = float(_gap(*p0_mm, source, 124.6, 107.08, hy0_mm + 6.0))

    # Fast path for clean, well-aligned empty single trays (<0.2 ms, zero search).
    if (
        src_gap0 >= -1.0
        and nw0 == 4 and nc0 == 4
        and sc0 >= 1.10 and wm0 >= 0.72 and cm0 >= 1.00
    ):
        return None

    shapes = (
        (35.0, 5.0, TARGET_PITCH),
        (40.0, 5.0, 0.012),
        (50.83333333333333, 10.0, TARGET_PITCH),
        (70.0, 10.0, 0.012),
    )

    bad_init = (src_gap0 < -1.0) or (sc0 < 0.85) or (wm0 < 0.40) or (cm0 < 0.40)
    results = []
    orig_ref = None
    for hy_c, rows_c, pitch_c in shapes:
        dhy = hy_c - hy0_mm
        same_shape = abs(dhy) < 1.0
        if same_shape:
            shifts = [(0.0, 0.0)]
            if bad_init:
                shifts.extend([(-12.0, 0.0), (12.0, 0.0), (0.0, -12.0), (0.0, 12.0)])
        else:
            shifts = [(0.0, 0.0), (0.0, dhy), (0.0, -dhy)]
        res = _refine_single_plane_shape(
            g, valid_mask, p0_mm, source, hy_c, shifts, try_perp=bad_init,
        )
        if res is None:
            continue
        if same_shape:
            orig_ref = res
        results.append((hy_c, rows_c, pitch_c, res))

    if not results:
        return None

    ref_sc, ref_cm = sc0, cm0
    if orig_ref is not None and orig_ref[1] > ref_sc:
        ref_sc, ref_cm = orig_ref[1], orig_ref[3]

    best_diff = None
    for hy_c, rows_c, pitch_c, res in results:
        if abs(hy_c - hy0_mm) < 1.0:
            continue
        _, c_sc, c_wm, c_cm, c_nw, c_nc, c_wv = res
        if not (bool(c_wv[2]) and bool(c_wv[3])):
            continue
        if c_nw < nw0 or c_nc < nc0:
            continue
        if c_sc < 0.72 or c_wm < 0.40 or c_cm < 0.50:
            continue
        if best_diff is None or c_sc > best_diff[3][1]:
            best_diff = (hy_c, rows_c, pitch_c, res)

    if best_diff is not None:
        hy_c, rows_c, pitch_c, (cand_mm, c_sc, c_wm, c_cm, _, _, _) = best_diff
        strong_margin = (c_sc >= ref_sc + 0.08) or (
            c_sc >= ref_sc + 0.04 and c_cm >= ref_cm + 0.35
        )
        if strong_margin and c_cm >= max(0.50, ref_cm - 0.05):
            return np.array(
                [cand_mm[0] * 0.001, cand_mm[1] * 0.001, cand_mm[2], 0.063, hy_c * 0.001, rows_c, pitch_c],
                dtype=np.float32,
            )

    if orig_ref is not None:
        cand_mm, c_sc, c_wm, c_cm, c_nw, c_nc, _ = orig_ref
        dxy = float(np.hypot(cand_mm[0] - p0_mm[0], cand_mm[1] - p0_mm[1]))
        da = abs(float((cand_mm[2] - p0_mm[2] + np.pi / 2) % np.pi - np.pi / 2))
        moved = (dxy > 3.5) or (da > np.deg2rad(3.0))
        if (
            moved
            and c_nw >= nw0 and c_nc >= nc0
            and c_sc >= max(0.75, sc0 + 0.15)
            and c_wm >= 0.35 and c_cm >= 0.45
        ):
            return np.array(
                [cand_mm[0] * 0.001, cand_mm[1] * 0.001, cand_mm[2], 0.063, p0[4], p0[5], p0[6]],
                dtype=np.float32,
            )

    return None


def _select_view(front, boxes, hy, occluded=None):
    """Resolve close scores by checking the whole visible tray silhouette."""
    if len(boxes) == 1 or abs(boxes[0, 3] - boxes[1, 3]) > .5:
        return boxes[0]
    from .demo_policy import TARGET_RIM_Z, _project_np_fast
    masks = []
    for x, y, a, _ in boxes:
        c, s = np.cos(a), np.sin(a)
        xyz = np.array([[(x+c*u-s*v)*.001, (y+s*u+c*v)*.001, TARGET_RIM_Z-z]
                        for u in (-69., 69.) for v in (-hy-6., hy+6.) for z in (0., .026)])
        outline = cv2.convexHull(_project_np_fast(xyz).astype(np.float32))
        mask = np.zeros(front.shape[1:], np.uint8)
        cv2.fillConvexPoly(mask, np.rint(outline).astype(np.int32), 1)
        masks.append(mask)
    # Compare only pixels on which the predictions disagree. Trays are
    # neutral grey, while visible tabletop has a strong brown gradient.
    change = masks[1].astype(np.float32) - masks[0]
    if occluded is not None:
        change[occluded] = 0.
    lo, hi = front.min(0), front.max(0)
    tray = (hi-lo < 40) & (lo > 55)
    table = (front[0] > front[1]*1.23) & (front[1] > front[2]*1.25) & (hi > 45)
    evidence = (change*tray - change*table).sum() / max(abs(change*(hi > 45)).sum(), 1.)
    return boxes[1] if .5*evidence > max(boxes[0, 3] - boxes[1, 3], .10) else boxes[0]


def moved_rim(front, source_xy, hy_m, other=None, previous=None, occluded=None, use_skirt=False):
    """Fit the edited tray only, using the stationary tray as a spatial constraint."""
    if cv2 is None:
        return None
    gray = _rim_contrast(front)
    source = (*np.asarray(source_xy)*1000., 0.)
    hy = hy_m * 1000.
    stationary = None if other is None else (*other[:2]*1000., other[2])
    coarse = _coarse(gray, source, stationary, hy, moving=True, occluded=occluded, use_skirt=use_skirt)
    # If the last visible corner is entirely in shadow, permit only a
    # small correction around the previous pose. Large jumps need a clear rim.
    shadow_only = coarse is None and stationary is None and previous is not None
    if shadow_only:
        gray = _rim_contrast(front, 90., 24.)
        coarse = _coarse(gray, source, None, hy, moving=True, occluded=occluded, use_skirt=use_skirt)
    if coarse is None:
        return None
    fine = _fine(gray, coarse, hy, occluded=occluded, use_skirt=use_skirt, stationary=stationary)
    box = _select_view(front, fine, hy, occluded=occluded)
    # If the hand shadows a rim and the opposite wall is clipped, check a
    # darker grey level. Keep the long-axis direction supported by both views.
    if stationary is None and not shadow_only and box[3] < 2.:
        dark = _rim_contrast(front, 90., 24.)
        candidate = _coarse(dark, source, None, hy, moving=True, occluded=occluded, use_skirt=use_skirt)
        if candidate is not None and candidate[0, 3] > coarse[0, 3]:
            other_box = _fine(dark, candidate, hy, occluded=occluded, use_skirt=use_skirt)[0]
            if abs(np.sin(other_box[2] - box[2])) < .2 and other_box[3] >= box[3]:
                box = other_box
    if shadow_only and (np.linalg.norm(box[:2] - previous[:2]*1000.) > 8.
                        or abs(np.sin(box[2] - previous[2])) > .20):
        return None
    if stationary is not None and _gap(*box[:3], stationary) < -3.:
        return None
    if box[3] < .50 or _gap(*box[:3], source, 124.6, 107.08, hy+6) < -3.:
        return None
    return np.array([box[0]*.001, box[1]*.001, box[2]])


def local_rim(front, initial, source_xy, hy_m, other=None, occluded=None):
    """Locally refine a moved tray once the arm clears the front-camera line of sight."""
    if cv2 is None:
        return None
    gray = _rim_contrast(front)
    hy = float(hy_m) * 1000.
    source = (*np.asarray(source_xy)*1000., 0.)
    stationary = None if other is None else (*other[:2]*1000., other[2])
    other_hx = float(other[3]) * 1000. + 6. if (other is not None and len(other) >= 5) else 69.
    other_hy = float(other[4]) * 1000. + 6. if (other is not None and len(other) >= 5) else hy + 6.
    init = np.array([[float(initial[0])*1000., float(initial[1])*1000., float(initial[2])]], dtype=np.float32)
    cur = _fine(
        gray, init, hy, occluded=occluded, use_skirt=True, stationary=stationary,
        shifts=np.zeros(1, dtype=np.float32), angles=np.zeros(1, dtype=np.float32),
        other_hx=other_hx, other_hy=other_hy,
    )[0]
    mid = _fine(
        gray, init, hy, occluded=occluded, use_skirt=True, stationary=stationary,
        shifts=np.arange(-18., 18.1, 2., dtype=np.float32),
        angles=np.deg2rad(np.arange(-6., 6.1, 2., dtype=np.float32)),
        other_hx=other_hx, other_hy=other_hy,
    )
    box = _fine(
        gray, mid[:, :3], hy, occluded=occluded, use_skirt=True, stationary=stationary,
        shifts=np.arange(-3., 3.1, .5, dtype=np.float32),
        angles=np.deg2rad(np.arange(-2., 2.1, .5, dtype=np.float32)),
        other_hx=other_hx, other_hy=other_hy,
    )[0]
    if not (-49. <= box[0] <= 159. and 1. <= box[1] <= 189.):
        return None
    if stationary is not None and _gap(*box[:3], stationary, other_hx, other_hy, hy + 6.) < -3.:
        return None
    if box[3] < 1.2 or box[3] < cur[3] + .08 or _gap(*box[:3], source, 124.6, 107.08, hy+6) < -3.:
        return None
    return np.array([box[0]*.001, box[1]*.001, box[2]], dtype=np.float64)


def moved_candidates(front, source_xy, hy_m, other=None, occluded=None, top_k=4, use_skirt=False):
    """Return top spatially diverse (x_m, y_m, yaw_rad) rim peaks with occlusion and skirt handling."""
    if cv2 is None:
        return []
    gray = _rim_contrast(front)
    source = (*np.asarray(source_xy) * 1000., 0.)
    hy = hy_m * 1000.
    stationary = None if other is None else (*other[:2] * 1000., other[2])
    other_hx = float(other[3]) * 1000. + 6. if (other is not None and len(other) >= 5) else 69.
    other_hy = float(other[4]) * 1000. + 6. if (other is not None and len(other) >= 5) else hy + 6.
    score, x, y, valid, angles = _coarse_score_map(
        gray, hy=hy, occluded=occluded, use_skirt=use_skirt,
        stationary=stationary, other_hx=other_hx, other_hy=other_hy,
    )
    a, i, j = np.where(valid & (score > .35))
    if not len(a):
        return []
    poses = np.stack([x[a, i, j], y[a, i, j], angles[a], score[a, i, j]], -1)
    poses = poses[_gap(*poses[:, :3].T, source, 124.6, 107.08, hy + 6) >= -6.]
    if stationary is not None:
        poses = poses[_gap(*poses[:, :3].T, stationary, other_hx, other_hy, hy + 6.) >= -5.]
    if not len(poses):
        return []
    order = np.argsort(-poses[:, 3])
    picked = []
    for idx in order:
        cand = poses[idx]
        if any(
            np.hypot(cand[0] - p[0], cand[1] - p[1]) < 20.0
            and abs(np.sin(cand[2] - p[2])) < 0.35
            for p in picked
        ):
            continue
        picked.append(cand)
        if len(picked) >= top_k:
            break
    refined = _fine(
        gray, np.stack(picked, axis=0).astype(np.float32), hy,
        occluded=occluded, use_skirt=use_skirt, stationary=stationary,
        other_hx=other_hx, other_hy=other_hy,
    )
    out = []
    for box in refined:
        if stationary is not None and _gap(*box[:3], stationary, other_hx, other_hy, hy + 6.) < -3.:
            continue
        if _gap(*box[:3], source, 124.6, 107.08, hy + 6) < -3.:
            continue
        out.append(np.array([box[0] * .001, box[1] * .001, box[2]], dtype=np.float64))
    return out
