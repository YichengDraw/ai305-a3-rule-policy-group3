"""Low-frequency wrist-camera stocktake for overcounted target trays.

Runs strictly on public RGB observations, measured EEF pose, and calibrated
wrist geometry (reusing ``demo.angled_source.inverse_plane``). Normal
trajectories incur zero extra vision or motion overhead: active inspection
triggers only when the controller stalls with all legal target slots believed
full. Confirmed empty gaps release only overcounted bookings while preserving
every physically present cookie through the existing multi-gap planner.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

try:
    import cv2
except ImportError:
    cv2 = None

from native_nn.v27_fast_actor import _qerr_local_np, _qmul_np
from native_nn.vision import COOKIE_CENTER_Z, COOKIE_TOP_Z, TARGET_RIM_Z, WALL_HALF
from .angled_source import inverse_plane

_CANONICAL = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
_COOKIE_THICK = 0.019 / 3.0
_TRIGGER_BLOCKED_AGE = 18
_COOLDOWN_BLOCKED_STEP = 180
_MAX_ROUNDS = 4
_MAX_MOVE_STEPS = 30
_Z_HI = float(COOKIE_TOP_Z)
_Z_LO = float(COOKIE_CENTER_Z) - 0.010
_Z_RIM = float(TARGET_RIM_Z)
_COL_X = (-0.028, 0.028)
_X_PROBES = np.array([-0.012, -0.006, 0.0, 0.006, 0.012], dtype=np.float64)
_WALL_PAD = 0.0012
_COOKIE_PAD = 0.0018
_MIN_FREE_GAP = 0.0055


def _get_state(policy: Any) -> dict[str, Any]:
    st = getattr(policy, "_stocktake", None)
    if st is None:
        st = {
            "active": False,
            "capture": False,
            "queue": [],
            "box": None,
            "goal": None,
            "quat": None,
            "steps": 0,
            "rounds": 0,
            "done_batches": -1,
            "next_blk": _TRIGGER_BLOCKED_AGE,
            "last_box": None,
            "cols": set(),
        }
        policy._stocktake = st
    return st


def needs_vision(policy: Any) -> bool | None:
    """Return True/False while stocktake owns the arm, or None when inactive."""
    st = getattr(policy, "_stocktake", None)
    if st is None or not st.get("active"):
        return None
    return bool(st.get("capture", False))


def audit_viewpoint(pose: np.ndarray | list[float] | tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Select a reachable overhead wrist pose viewing the tray cleanly between open fingers."""
    bx, by, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    yaw = (yaw + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    yaw_c = max(-1.05, min(1.05, yaw))
    best: tuple[float, float, float, float] | None = None
    for psi in (yaw_c, 0.0, 1.05, -1.05):
        gx = bx + 0.098 * math.cos(psi)
        gy = by + 0.098 * math.sin(psi)
        cx = max(0.025, min(0.200, gx))
        cy = max(0.030, min(0.205, gy))
        clip_err = math.hypot(cx - gx, cy - gy)
        oblique = abs(math.sin(yaw - psi))
        cost = 8.0 * clip_err + 0.45 * oblique + 0.05 * abs(psi)
        if best is None or cost < best[0]:
            best = (cost, cx, cy, psi)
    assert best is not None
    _, cx, cy, psi = best
    goal = np.array([cx, cy, 0.927], dtype=np.float64)
    qz = np.array([math.cos(0.5 * psi), 0.0, 0.0, math.sin(0.5 * psi)], dtype=np.float64)
    quat = _qmul_np(qz, _CANONICAL)
    return goal, quat


def _project_mm(H: np.ndarray, xy_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = xy_mm @ H[:2, :2].T + H[:2, 2]
    w = xy_mm @ H[2, :2] + H[2, 2]
    ok = w > 1e-4
    uv = p / np.where(ok, w, 1.0)[..., None]
    return uv.astype(np.float32), ok


def _sample_rgb(rgb: np.ndarray, uv: np.ndarray) -> np.ndarray:
    img = np.ascontiguousarray(rgb, dtype=np.float32)
    if cv2 is not None:
        return cv2.remap(
            img,
            np.ascontiguousarray(uv, dtype=np.float32),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0),
        )
    h, w = img.shape[:2]
    u = uv[..., 0]
    v = uv[..., 1]
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    du = (u - u0)[..., None]
    dv = (v - v0)[..., None]

    def _at(yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        ys = np.clip(yy, 0, h - 1)
        xs = np.clip(xx, 0, w - 1)
        return np.where(inside[..., None], img[ys, xs], 0.0)

    return (
        (1.0 - du) * (1.0 - dv) * _at(v0, u0)
        + du * (1.0 - dv) * _at(v0, u0 + 1)
        + (1.0 - du) * dv * _at(v0 + 1, u0)
        + du * dv * _at(v0 + 1, u0 + 1)
    ).astype(np.float32)


def _sample_plane_scores(
    rgb: np.ndarray,
    H: np.ndarray,
    xy_mm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row visibility fraction and color-agnostic chromatic cookie fraction."""
    uv, ok = _project_mm(H, xy_mm)
    samp = _sample_rgb(rgb, uv)
    in_f = ok & (uv[..., 0] >= 2.0) & (uv[..., 0] <= 253.0) & (uv[..., 1] >= 2.0) & (uv[..., 1] <= 253.0)
    vmax = samp.max(-1)
    vmin = samp.min(-1)
    unoccl = in_f & (vmax > 22.0)
    is_ck = unoccl & ((vmax - vmin) > np.maximum(10.0, 0.20 * vmax))
    vis_cnt = unoccl.sum(-1)
    vis_frac = vis_cnt / float(xy_mm.shape[1])
    ck_frac = is_ck.sum(-1) / np.maximum(1, vis_cnt)
    return vis_frac, ck_frac


def measure_tray_columns(
    rgb: np.ndarray | None,
    eef: np.ndarray,
    state: dict[str, Any],
    pose: np.ndarray,
) -> dict[str, Any] | None:
    """Measure occupied clusters, counts, and confirmed-empty gaps from one wrist RGB frame."""
    if rgb is None:
        return None
    img = np.asarray(rgb)
    if img.shape != (256, 256, 3):
        return None
    eef_arr = np.asarray(eef, dtype=np.float64).reshape(-1)
    pose_arr = np.asarray(pose, dtype=np.float64).reshape(-1)
    if eef_arr.size < 7 or pose_arr.size < 6:
        return None
    if not (np.all(np.isfinite(eef_arr[:7])) and np.all(np.isfinite(pose_arr[:6]))):
        return None

    bx, by, yaw, hx, hy = (
        float(pose_arr[0]),
        float(pose_arr[1]),
        float(pose_arr[2]),
        float(pose_arr[3]),
        float(pose_arr[4]),
    )
    rows = int(round(float(pose_arr[5])))
    inner_hy = hy - float(WALL_HALF)
    if rows not in (5, 10) or inner_hy <= 0.015:
        return None

    p_hi = inverse_plane(state, eef_arr, height=_Z_HI)
    p_lo = inverse_plane(state, eef_arr, height=_Z_LO)
    p_rim = inverse_plane(state, eef_arr, height=_Z_RIM)
    if p_hi is None or p_lo is None or p_rim is None:
        return None
    H_hi = np.linalg.inv(p_hi[0])
    H_lo = np.linalg.inv(p_lo[0])
    H_rim = np.linalg.inv(p_rim[0])

    cy, sy = math.cos(yaw), math.sin(yaw)

    # Rim alignment sanity check: verify neutral tray walls actually appear at pose.
    s_lin = np.linspace(-0.85, 0.85, 9, dtype=np.float64)
    rim_lx = np.concatenate((np.full(9, -hx), np.full(9, hx), hx * s_lin, hx * s_lin))
    rim_ly = np.concatenate((hy * s_lin, hy * s_lin, np.full(9, -hy), np.full(9, hy)))
    rim_xy_mm = np.stack(
        ((bx + cy * rim_lx - sy * rim_ly) * 1000.0, (by + sy * rim_lx + cy * rim_ly) * 1000.0),
        axis=-1,
    )[None, :, :]
    rim_uv, rim_ok = _project_mm(H_rim, rim_xy_mm)
    rim_s = _sample_rgb(img, rim_uv)[0]
    rim_in = (
        rim_ok[0]
        & (rim_uv[0, :, 0] >= 2.0)
        & (rim_uv[0, :, 0] <= 253.0)
        & (rim_uv[0, :, 1] >= 2.0)
        & (rim_uv[0, :, 1] <= 253.0)
    )
    rim_vmax = rim_s.max(-1)
    rim_vmin = rim_s.min(-1)
    rim_neutral = rim_in & (rim_vmax > 55.0) & ((rim_vmax - rim_vmin) <= np.maximum(26.0, 0.24 * rim_vmax))
    rim_frac = float(rim_neutral.mean())
    if rim_frac < 0.45:
        return None

    y_min = -inner_hy + 0.0005
    y_max = inner_hy - 0.0005
    n_y = max(16, int(round((y_max - y_min) / 0.0005)) + 1)
    y_grid = np.linspace(y_min, y_max, n_y, dtype=np.float64)
    half_dy = 0.5 * (y_grid[1] - y_grid[0])

    cols_out: list[dict[str, Any]] = []
    for c in (0, 1):
        lx = _COL_X[c] + _X_PROBES
        lx_g = np.broadcast_to(lx[None, :], (n_y, len(_X_PROBES)))
        ly_g = np.broadcast_to(y_grid[:, None], (n_y, len(_X_PROBES)))
        xy_mm = np.stack(
            ((bx + cy * lx_g - sy * ly_g) * 1000.0, (by + sy * lx_g + cy * ly_g) * 1000.0),
            axis=-1,
        )
        vis_hi, ck_hi = _sample_plane_scores(img, H_hi, xy_mm)
        vis_lo, ck_lo = _sample_plane_scores(img, H_lo, xy_mm)

        # Unknown/occluded pixels stay protected (never treated as empty).
        occl_y = (vis_hi < 0.4) | (vis_lo < 0.4)
        col_vis = float(1.0 - occl_y.mean())
        # Two-height space carving cancels side-wall projection aprons on both sides.
        ck_y = np.minimum(ck_hi, ck_lo)
        occ_y = occl_y | (ck_y >= 0.40)

        raw_runs: list[tuple[float, float, bool]] = []
        in_run = False
        s_idx = 0
        for i in range(n_y):
            if occ_y[i] and not in_run:
                in_run = True
                s_idx = i
            elif (not occ_y[i]) and in_run:
                in_run = False
                raw_runs.append((float(y_grid[s_idx] - half_dy), float(y_grid[i - 1] + half_dy), bool(occl_y[s_idx:i].any())))
        if in_run:
            raw_runs.append((float(y_grid[s_idx] - half_dy), float(y_grid[n_y - 1] + half_dy), bool(occl_y[s_idx:n_y].any())))

        merged: list[tuple[float, float, bool]] = []
        for lo, hi, has_occl in raw_runs:
            if merged and (lo - merged[-1][1]) <= 0.0012:
                merged[-1] = (merged[-1][0], hi, merged[-1][2] or has_occl)
            else:
                merged.append((lo, hi, has_occl))

        clusters: list[tuple[float, float]] = []
        est_count = 0
        for lo, hi, has_occl in merged:
            w = hi - lo
            if w < (0.0010 if has_occl else 0.0022):
                continue
            # A foreground side wall and sampling at the edges can extend an
            # isolated strip. A pair must span almost two physical thicknesses.
            k_i = 1 if w < 2*_COOKIE_THICK - .0007 else int(round((w - 0.0004) / _COOKIE_THICK))
            est_count += k_i
            tw = max(w, k_i * _COOKIE_THICK)
            mid = 0.5 * (lo + hi)
            clo = max(-inner_hy, mid - 0.5 * tw)
            chi = min(inner_hy, mid + 0.5 * tw)
            clusters.append((float(clo), float(chi)))

        est_count = min(rows, est_count)

        cur_lo = -inner_hy + _WALL_PAD
        max_hi = inner_hy - _WALL_PAD
        free_intervals: list[tuple[float, float]] = []
        for lo, hi in clusters:
            gap_hi = min(max_hi, lo - _COOKIE_PAD)
            if gap_hi - cur_lo >= _MIN_FREE_GAP:
                free_intervals.append((float(cur_lo), float(gap_hi)))
            cur_lo = max(cur_lo, hi + _COOKIE_PAD)
        if max_hi - cur_lo >= _MIN_FREE_GAP:
            free_intervals.append((float(cur_lo), float(max_hi)))

        fit_cap = sum(
            max(1, int(math.floor((ghi - glo + 0.0005) / _COOKIE_THICK)))
            for glo, ghi in free_intervals
        )
        reliable = col_vis >= 0.70
        cols_out.append(
            {
                "clusters": clusters,
                "est_count": est_count,
                "free_intervals": free_intervals,
                "fit_cap": fit_cap if reliable else 0,
                "vis": col_vis,
                "reliable": reliable,
            }
        )

    return {"rim_frac": rim_frac, "cols": cols_out, "inner_hy": inner_hy, "rows": rows}


def _quota_mask(policy: Any) -> np.ndarray:
    state = policy.state
    qm = state["target_quota_mask"][0].detach().cpu().numpy().reshape(2, 2, 10)
    if float(qm.sum()) >= 0.5:
        return qm.astype(np.float32, copy=True)
    valid = state["target_geometry_valid"][0].detach().cpu().numpy().reshape(2)
    tg = state["target_geometry"][0].detach().cpu().numpy().reshape(2, 7)
    two_boxes = float(valid.sum()) > 1.5
    ctrl = getattr(getattr(getattr(policy, "actor", None), "base", None), "control", None)
    dual = bool(getattr(ctrl, "_enable_dual_quota_two_boxes", False))
    out = np.zeros((2, 2, 10), dtype=np.float32)
    for b in (0, 1):
        if valid[b] > 0.5:
            rb = int(round(float(tg[b, 5])))
            for c in (0, 1):
                if not (two_boxes and (not dual) and c == 1):
                    out[b, c, :rb] = 1.0
    return out


def _reconcile_box(
    policy: Any,
    b: int,
    meas: dict[str, Any],
    qm: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    state = policy.state
    rows_b = int(meas["rows"])
    inner_hy = float(meas["inner_hy"])

    tc = state["target_committed"].clone()
    tr = state["target_reserved"].clone()
    im = state["initial_target_mask"].clone()
    tm = state["target_missing"].clone()
    tfe = state["target_fill_edge"].clone()

    comm = tc[0].view(2, 2, 10)
    resv = tr[0].view(2, 2, 10)
    init = im[0].view(2, 2, 10)
    miss = tm[0].view(2, 2, 10)
    edge = tfe[0].view(2, 2)

    st = _get_state(policy)
    changes: list[tuple[int, int, int, int]] = []
    for c in (0, 1):
        cap = int(round(float(qm[b, c, :rows_b].sum())))
        if cap <= 0:
            continue
        col_res = meas["cols"][c]
        if not col_res["reliable"]:
            continue
        ledger_c = torch.maximum(torch.maximum(comm[b, c], resv[b, c]), init[b, c])
        believed = int(round(float(ledger_c[:rows_b].clamp(0.0, 1.0).sum().item())))
        est_count = min(cap, int(col_res["est_count"]))
        fit_cap = int(col_res["fit_cap"])
        protected = int(round(float(init[b, c, :rows_b].sum())))
        missing = min(max(0, believed - max(protected, est_count)), fit_cap)
        if missing <= 0:
            continue
        new_count = max(0, believed - missing)
        if new_count >= believed:
            continue

        comm[b, c].zero_()
        resv[b, c].zero_()
        if new_count > 0:
            comm[b, c, :new_count] = 1.0
            resv[b, c, :new_count] = 1.0
        if protected:
            # Preserve pre-filled inventory even if the inspection angle
            # obscures one of its members. Physical footprints stay in clusters.
            init[b, c].zero_()
            init[b, c, :protected] = 1.0
        miss[b, c].zero_()

        clusters = list(col_res["clusters"])
        if clusters and new_count > 0:
            edge[b, c] = float(max(hi for _, hi in clusters))
            policy._initial_prefill_clusters[(b, c)] = clusters
            policy._scattered_cols.add((b, c))
            policy._multigap_cols.add((b, c))
            st["cols"].add((b, c))
        else:
            edge[b, c] = float(-inner_hy)
            policy._initial_prefill_clusters.pop((b, c), None)
            policy._scattered_cols.discard((b, c))
            policy._multigap_cols.discard((b, c))
            st["cols"].discard((b, c))

        policy._placed_intervals.pop((b, c), None)
        if hasattr(policy, "_last_committed_count"):
            policy._last_committed_count[b, c] = float(new_count)
        changes.append((b, c, believed, new_count))

    if changes:
        state["target_committed"] = tc
        state["target_reserved"] = tr
        state["initial_target_mask"] = im
        state["target_missing"] = tm
        state["target_fill_edge"] = tfe
        state["blocked_age"].zero_()
        state["full_view_streak"].zero_()
        state["age"].fill_(2.5)
        state["phase"].zero_()
        state["phase"][0, 0] = 1.0
        policy._pending_placement = None
        policy._pending_multigap = False
        if hasattr(policy, "_motion_cache"):
            policy._motion_cache.valid = False
    return changes


def _hold_action(policy: Any) -> np.ndarray:
    out = np.zeros(14, dtype=np.float64)
    out[6] = 1.0
    out[13] = 1.0
    policy.forward_count += 1
    return out


def _move_action(policy: Any, eef: np.ndarray, st: dict[str, Any]) -> np.ndarray:
    err = st["goal"] - eef[:3]
    ang = _qerr_local_np(eef[3:7], st["quat"])
    en = float(np.linalg.norm(err))
    an = float(np.linalg.norm(ang))
    if (en < 0.010 and an < 0.08) or st["steps"] >= _MAX_MOVE_STEPS:
        st["capture"] = True
        policy.state["phase"].zero_()
        policy.state["phase"][0, 0] = 1.0
        if hasattr(policy, "_motion_cache"):
            policy._motion_cache.valid = False
        policy._stocktake_note = f"capture_b{st['box']}"
        return _hold_action(policy)
    if eef[2] < 0.885 and (math.hypot(err[0], err[1]) > 0.025 or an > 0.15):
        err = np.array([0.0, 0.0, max(0.0, 0.91 - float(eef[2]))], dtype=np.float64)
        ang = np.zeros(3, dtype=np.float64)
    speed = max(1.0, float(getattr(policy, "_hw_speed", 1.0)))
    out = np.zeros(14, dtype=np.float64)
    out[6] = 1.0
    out[13] = 1.0
    en2 = float(np.linalg.norm(err))
    an2 = float(np.linalg.norm(ang))
    if en2 > 1e-6:
        out[:3] = err * min(0.58 / (0.025 * speed), 0.55 / en2)
    if an2 > 1e-6:
        out[3:6] = ang * min(0.70 / (0.10 * speed), 0.65 / an2)
    out[:6] = np.clip(out[:6], -1.0, 1.0)
    st["steps"] += 1
    policy.forward_count += 1
    return out


@torch.inference_mode()
def step(policy: Any, observation: dict[str, Any]) -> np.ndarray | None:
    """Run one stocktake step if active or triggered; return None to defer to normal policy."""
    state = getattr(policy, "state", None)
    if not isinstance(state, dict) or "blocked_age" not in state:
        return None
    st = _get_state(policy)

    if not st["active"]:
        blk = float(state["blocked_age"][0, 0].item())
        if blk < _TRIGGER_BLOCKED_AGE:
            return None
        cur_batches = int(round(float(state["batches"][0, 0].item())))
        if cur_batches != st["done_batches"]:
            st["next_blk"] = _TRIGGER_BLOCKED_AGE
        if blk < st["next_blk"] or st["rounds"] >= _MAX_ROUNDS:
            return None
        if (
            float(state["halt_request"][0, 0].item()) > 0.5
            or float(state["initial_target_known"][0, 0].item()) < 0.5
            or float(state["source_geometry_known"][0, 0].item()) < 0.5
            or float(state["calibration_locked"][0, 0].item()) < 0.5
        ):
            return None
        ph = int(state["phase"][0].argmax().item())
        if ph not in (0, 14):
            return None

        qm = _quota_mask(policy)
        ledger = (
            torch.maximum(
                torch.maximum(state["target_committed"], state["target_reserved"]),
                state["initial_target_mask"],
            )
            .clamp(0.0, 1.0)[0]
            .detach()
            .cpu()
            .numpy()
            .reshape(2, 2, 10)
        )
        if float((qm * (1.0 - ledger)).sum()) >= 0.5:
            return None

        valid = state["target_geometry_valid"][0].detach().cpu().numpy().reshape(2)
        tg = state["target_geometry"][0].detach().cpu().numpy().reshape(2, 7)
        eef = np.asarray(observation["observation.eef_pose"], dtype=np.float64)
        boxes = [b for b in (0, 1) if valid[b] > 0.5 and float(qm[b].sum()) > 0.5]
        if not boxes:
            return None
        boxes.sort(
            key=lambda b: (
                1 if (len(boxes) > 1 and st["last_box"] == b) else 0,
                math.hypot(float(tg[b, 0]) - float(eef[0]), float(tg[b, 1]) - float(eef[1])),
            )
        )
        b0 = boxes.pop(0)
        st["active"] = True
        st["capture"] = False
        st["queue"] = boxes
        st["box"] = b0
        st["steps"] = 0
        st["goal"], st["quat"] = audit_viewpoint(tg[b0])
        state["phase"].zero_()
        state["phase"][0, 0] = 1.0
        if hasattr(policy, "_motion_cache"):
            policy._motion_cache.valid = False
        policy._stocktake_note = f"move_b{b0}"
        return _move_action(policy, eef, st)

    eef = np.asarray(observation["observation.eef_pose"], dtype=np.float64)
    if not st["capture"]:
        return _move_action(policy, eef, st)

    # Fresh left_wrist image is guaranteed on this settled capture step.
    b = int(st["box"])
    st["last_box"] = b
    tg = state["target_geometry"][0].detach().cpu().numpy().reshape(2, 7)
    qm = _quota_mask(policy)
    rgb = observation.get("observation.images.left_wrist")
    meas = measure_tray_columns(rgb, eef, state, tg[b])
    changes = _reconcile_box(policy, b, meas, qm) if meas is not None else []
    if changes:
        st["active"] = False
        st["capture"] = False
        st["queue"] = []
        st["rounds"] += 1
        st["done_batches"] = -1
        st["next_blk"] = _TRIGGER_BLOCKED_AGE
        desc = ",".join(f"b{bi}c{ci}:{old}->{new}" for bi, ci, old, new in changes)
        policy._stocktake_note = f"reconciled_{desc}"
        return None

    if st["queue"]:
        b_next = st["queue"].pop(0)
        st["box"] = b_next
        st["capture"] = False
        st["steps"] = 0
        st["goal"], st["quat"] = audit_viewpoint(tg[b_next])
        policy._stocktake_note = f"move_b{b_next}"
        return _move_action(policy, eef, st)

    st["active"] = False
    st["capture"] = False
    st["rounds"] += 1
    st["done_batches"] = int(round(float(state["batches"][0, 0].item())))
    st["next_blk"] = int(round(float(state["blocked_age"][0, 0].item()))) + _COOLDOWN_BLOCKED_STEP
    policy._stocktake_note = "verified_full"
    return None
