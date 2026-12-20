"""Simulator side of a live editor gesture. The controller gets camera images only."""
from __future__ import annotations
import math
import time
import numpy as np
import mujoco

from . import source_spacing as _source_spacing
from .layout_constraints import half_size, project
from .live_tracking import observe_change


def _phase(session):
    pol = session.policy
    motion = getattr(pol, "_motion_cache", None)
    return int(motion.phase_idx if motion is not None and motion.valid else pol.state["phase"][0].argmax().item())


_POSE_FIELDS = (
    "source_x", "source_y",
    "target_x", "target_y", "target_yaw_deg",
    "spare_x", "spare_y", "spare_yaw_deg",
)
_IMMUTABLE_FIELDS = (
    "mode", "source_layout", "target_prefill", "profile",
    "cookie_color", "cookie_jitter", "seed",
)


def _pose_val(spec, key):
    return round(float(getattr(spec, key)), 1 if key.endswith("_deg") else 4)


def _pose_eq(a, b, keys):
    return all(_pose_val(a, k) == _pose_val(b, k) for k in keys)


def _cell_state(spec, ci, ri):
    on = 1 if spec.source_mask[ci][ri] else 0
    return on, (spec.tilted_slots.get(f"{ci},{ri}") if on else None)


def apply_changes(base, changes, *, allow_design=False):
    """Apply an explicit partial edit onto a deep copy of `base`."""
    merged = type(base).from_dict(base.to_dict())
    dual = merged.mode.startswith("two-boxes")
    pose_keys = _POSE_FIELDS if dual else _POSE_FIELDS[:5]
    for k in pose_keys:
        if k in changes:
            try:
                v = float(changes[k])
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                setattr(merged, k, v)
    stock = changes.get("stock")
    if isinstance(stock, dict):
        for cell_k, cell_v in stock.items():
            if not isinstance(cell_v, dict):
                continue
            parts = str(cell_k).split(",")
            if len(parts) != 2:
                continue
            try:
                ci, ri = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if not (0 <= ci < 4 and 0 <= ri < 20):
                continue
            key = f"{ci},{ri}"
            on = 1 if cell_v.get("on") else 0
            merged.source_mask[ci][ri] = on
            tilt = cell_v.get("tilt") if on else None
            if tilt in ("mild", "fallen"):
                merged.tilted_slots[key] = tilt
            else:
                merged.tilted_slots.pop(key, None)
    lean = changes.get("lean_cols")
    if isinstance(lean, dict):
        for col_k, val in lean.items():
            try:
                ci, iv = int(col_k), int(val)
            except (TypeError, ValueError):
                continue
            if 0 <= ci < 4:
                merged.lean_cols[ci] = max(-1, min(1, iv))
    if allow_design:
        for k in ("source_layout", "profile", "cookie_color"):
            if k in changes:
                setattr(merged, k, str(changes[k]))
        if "target_prefill" in changes and isinstance(changes["target_prefill"], list):
            merged.target_prefill = list(dict.fromkeys(int(i) for i in changes["target_prefill"]))
    return type(base).from_dict(merged.to_dict())


def _merge_desired(cur, pend, desired):
    """Merge a full-spec edit into `pend` when no explicit field patch was supplied."""
    if pend is None:
        return type(cur).from_dict(desired.to_dict())
    dual = cur.mode.startswith("two-boxes")
    pose_groups = [
        ("source", ("source_x", "source_y")),
        ("target", ("target_x", "target_y", "target_yaw_deg")),
    ]
    if dual:
        pose_groups.append(("spare", ("spare_x", "spare_y", "spare_yaw_deg")))

    cur_diff = set()
    kept = set()
    for name, keys in pose_groups:
        if not _pose_eq(desired, cur, keys):
            cur_diff.add(("pose", name))
        if not _pose_eq(pend, cur, keys) and _pose_eq(desired, pend, keys):
            kept.add(("pose", name))
    for ci in range(4):
        if desired.lean_cols[ci] != cur.lean_cols[ci]:
            cur_diff.add(("lean", ci))
        if pend.lean_cols[ci] != cur.lean_cols[ci] and desired.lean_cols[ci] == pend.lean_cols[ci]:
            kept.add(("lean", ci))
        for ri in range(20):
            c_val = _cell_state(cur, ci, ri)
            p_val = _cell_state(pend, ci, ri)
            d_val = _cell_state(desired, ci, ri)
            if d_val != c_val:
                cur_diff.add(("cell", ci, ri))
            if p_val != c_val and d_val == p_val:
                kept.add(("cell", ci, ri))

    # Full revert to `cur`, or partial revert built on top of `pend`.
    if not cur_diff or cur_diff == kept:
        return type(cur).from_dict(desired.to_dict())

    merged = type(cur).from_dict(pend.to_dict())
    for name, keys in pose_groups:
        if ("pose", name) in cur_diff:
            for k in keys:
                setattr(merged, k, getattr(desired, k))
    for ci in range(4):
        if ("lean", ci) in cur_diff:
            merged.lean_cols[ci] = int(desired.lean_cols[ci])
        for ri in range(20):
            if ("cell", ci, ri) in cur_diff:
                on, tilt = _cell_state(desired, ci, ri)
                key = f"{ci},{ri}"
                merged.source_mask[ci][ri] = on
                if tilt in ("mild", "fallen"):
                    merged.tilted_slots[key] = tilt
                else:
                    merged.tilted_slots.pop(key, None)
    return type(cur).from_dict(merged.to_dict())


def _moves(a, b):
    source = not _pose_eq(a, b, ("source_x", "source_y"))
    stock = any(getattr(a, k) != getattr(b, k) for k in ("source_mask", "lean_cols", "tilted_slots"))
    targets = []
    for key in (("target", "spare") if a.mode.startswith("two-boxes") else ("target",)):
        if not _pose_eq(a, b, (key + "_x", key + "_y", key + "_yaw_deg")):
            targets.append(key)
    return source, stock, targets


def _transform(env, joint, pivot, dest, angle, data):
    """SE(2) motion of one free body. Free-joint angular velocity is body local."""
    q = int(env.model.jnt_qposadr[joint])
    v = int(env.model.jnt_dofadr[joint])
    p = data.qpos[q:q+7]
    c, s = math.cos(angle), math.sin(angle)
    r = np.array([[c, -s], [s, c]])
    p[:2] = dest + r @ (p[:2] - pivot)
    if angle:
        dq = np.array([math.cos(angle/2), 0., 0., math.sin(angle/2)])
        mujoco.mju_mulQuat(p[3:7], dq, p[3:7].copy())
        data.qvel[v:v+2] = r @ data.qvel[v:v+2]
    data.qacc_warmstart[v:v+6] = 0.


def _in_any_target(env, idx: int) -> bool:
    if env._inside_bin_region(idx, env._target_bin_body):
        return True
    spare = getattr(env, "_spare_body", None)
    return spare is not None and env._inside_bin_region(idx, spare)


def held_cookies(env) -> set[int]:
    """Return active cookie indices currently grasped by either gripper.

    Includes both cookies directly contacting finger geoms and inner cookies
    squeezed in a multi-cookie packet between two finger-contacted cookies.
    """
    bodies = getattr(env, "_cookie_bodies", None)
    active = getattr(env, "_active", None)
    if bodies is None or active is None:
        return set()
    ncon = int(getattr(env.data, "ncon", 0))
    if ncon <= 0:
        return set()
    pairs = np.asarray(env.data.contact.geom, dtype=np.intp).reshape(-1, 2)[:ncon]
    if len(pairs) == 0:
        return set()
    left_f = set(int(g) for g in getattr(env, "_left_finger_geoms", ()))
    right_f = set(int(g) for g in getattr(env, "_right_finger_geoms", ()))
    if not left_f and not right_f:
        return set()
    body_to_cookie = {int(b): i for i, b in enumerate(bodies)}
    geom_body = env.model.geom_bodyid
    direct_left: set[int] = set()
    direct_right: set[int] = set()
    for g1, g2 in pairs:
        i1, i2 = int(g1), int(g2)
        for fg, cg in ((i1, i2), (i2, i1)):
            in_l = fg in left_f
            in_r = fg in right_f
            if not (in_l or in_r):
                continue
            c = body_to_cookie.get(int(geom_body[cg]))
            if c is not None and bool(active[c]):
                if in_l:
                    direct_left.add(c)
                if in_r:
                    direct_right.add(c)
    held = direct_left | direct_right
    if len(direct_left) < 2 and len(direct_right) < 2:
        return held
    pos = np.asarray(env.cookie_positions, dtype=np.float64)
    active_ids = [i for i in range(len(active)) if bool(active[i])]
    for direct in (direct_left, direct_right):
        if len(direct) < 2:
            continue
        items = sorted(direct)
        for a_i in range(len(items)):
            a = items[a_i]
            pa = pos[a]
            for b_i in range(a_i + 1, len(items)):
                b = items[b_i]
                ab = pos[b] - pa
                dist2 = float(np.dot(ab, ab))
                if dist2 < 1e-10 or dist2 > 0.055 * 0.055:
                    continue
                for c in active_ids:
                    if c in held:
                        continue
                    v = pos[c] - pa
                    proj = float(np.dot(v, ab))
                    if proj < 0.0 or proj > dist2:
                        continue
                    perp2 = float(np.dot(v, v)) - (proj * proj) / dist2
                    if perp2 <= 0.022 * 0.022:
                        held.add(c)
    return held


def inventory_snapshot(env, *, source_indices=None, metrics=None, held=None) -> dict:
    """Classify all 80 source-grid slots from authoritative MuJoCo physical state."""
    if source_indices is None:
        ids = np.asarray(env._source_columns(), dtype=np.intp).reshape(-1)
    else:
        ids = np.asarray(source_indices, dtype=np.intp).reshape(-1)
    if held is None:
        held = held_cookies(env)
    if metrics is None:
        metrics = env._scenario_metrics()
    active = env._active
    prefilled = env._prefilled
    tilts = None
    if hasattr(env, "_tilt_degrees"):
        try:
            tilts = np.asarray(env._tilt_degrees(), dtype=np.float64)
        except Exception:
            tilts = None

    prefill_ids: list[int] = []
    locked_slots: list[int] = []
    taken_slots: list[int] = []
    dropped_slots: list[int] = []
    held_slots: list[int] = []
    inactive_slots: list[int] = []
    physical_tilts: dict[str, str] = {}
    in_source_count = 0
    editable_in_source = 0
    held_in_source = 0
    held_in_transit = 0

    for slot, raw_idx in enumerate(ids):
        idx = int(raw_idx)
        if idx in prefilled:
            prefill_ids.append(slot)
            continue
        if not bool(active[idx]):
            inactive_slots.append(slot)
            continue
        inside_src = bool(env._cookie_inside_source(idx))
        is_held = idx in held
        if inside_src:
            in_source_count += 1
            if is_held:
                held_slots.append(slot)
                held_in_source += 1
            else:
                editable_in_source += 1
            if tilts is not None and idx < len(tilts):
                deg = float(tilts[idx])
                if deg >= 65.0:
                    physical_tilts[f"{slot // 20},{slot % 20}"] = "fallen"
                elif deg >= 20.0:
                    physical_tilts[f"{slot // 20},{slot % 20}"] = "mild"
        else:
            locked_slots.append(slot)
            in_target = _in_any_target(env, idx)
            if is_held:
                held_slots.append(slot)
                taken_slots.append(slot)
                if not in_target:
                    held_in_transit += 1
            elif in_target:
                taken_slots.append(slot)
            else:
                dropped_slots.append(slot)

    delivered = int(metrics.get("new_correct_cookies", 0))
    viable_stock = in_source_count + held_in_transit + delivered
    return {
        "prefill_ids": prefill_ids,
        "locked_slots": locked_slots,
        "taken_slots": taken_slots,
        "dropped_slots": dropped_slots,
        "held_slots": held_slots,
        "inactive_slots": inactive_slots,
        "physical_tilts": physical_tilts,
        "held_body_ids": held,
        "in_source": in_source_count,
        "editable_in_source": editable_in_source,
        "held_in_source": held_in_source,
        "held_in_transit": held_in_transit,
        "delivered": delivered,
        "viable_stock": viable_stock,
    }


def _user_tray(env, key, want, active, claimed, *, preview=None, exclude=()):
    """Move a tray and the items inside it. Never snap items to slots or move held items."""
    data = env.data if preview is None else preview
    source = key == "source"
    if source:
        body = env._source_bin_body
        old = env.data.xpos[body, :2].copy()
        to = np.array([want.source_x, want.source_y])
        angle = 0.
        items = [i for i in active if i not in claimed and i not in exclude and env._cookie_inside_source(i)]
        env.model.body_pos[body, :2] = to
    else:
        body = env._target_bin_body if key == "target" else env._spare_body
        old = env.data.xpos[body, :2].copy()
        to = np.array([getattr(want, key+"_x"), getattr(want, key+"_y")])
        angle = math.radians(getattr(want, key+"_yaw_deg")) - math.atan2(
            float(env.data.xmat[body, 3]), float(env.data.xmat[body, 0]))
        angle = math.remainder(angle, 2*math.pi)
        items = [i for i in active if i not in claimed and i not in exclude and env._inside_bin_region(i, body)]
        _transform(env, int(env.model.body_jntadr[body]), old, to, angle, data)
    for i in items:
        _transform(env, env._cookie_joints[i], old, to, angle, data)
    claimed.update(items)


def _stock_changes(env, current, desired, *, snap=None):
    """Return operations only on editable source slots, never on held, prefilled, delivered, or dropped bodies."""
    if snap is None:
        snap = inventory_snapshot(env)
    held = snap["held_body_ids"]
    viable = snap["viable_stock"]
    pending = []
    removed, added = 0, 0
    for i, col in enumerate(env._source_columns()):
        for j, idx in enumerate(col):
            key = f"{i},{j}"
            old_on, new_on = int(bool(current.source_mask[i][j])), int(bool(desired.source_mask[i][j]))
            old_lean, new_lean = current.lean_cols[i], desired.lean_cols[i]
            old_tilt, new_tilt = current.tilted_slots.get(key), desired.tilted_slots.get(key)
            old_deg = {"fallen": 90., "mild": 26.}.get(old_tilt, 10. * old_lean)
            new_deg = {"fallen": 90., "mild": 26.}.get(new_tilt, 10. * new_lean)
            if old_on == new_on and (not new_on or old_deg == new_deg):
                continue
            locked = (
                idx in env._prefilled
                or idx in held
                or (bool(env._active[idx]) and not env._cookie_inside_source(idx))
            )
            if locked:
                desired.source_mask[i][j] = old_on
                desired.tilted_slots.pop(key, None)
                if old_tilt:
                    desired.tilted_slots[key] = old_tilt
                continue
            if new_on:
                if old_on and not env._active[idx]:
                    # Already physically inactive out-of-band; do not respawn on lean/tilt change.
                    desired.source_mask[i][j] = 0
                    desired.tilted_slots.pop(key, None)
                    continue
                added += int(not env._active[idx])
                degree = new_deg
            else:
                if not env._active[idx]:
                    continue
                removed += 1
                degree = None
            pending.append((idx, degree))
    if removed > added and viable + added - removed < env.goal_count:
        raise ValueError("Keep enough cookies for the remaining slots")
    return pending


def tray_markers(env, indices):
    """Display-only coordinates for the top-down editor, relative to each tray."""
    result = {}
    for name, body in (("target", env._target_bin_body), ("spare", env._spare_body)):
        if body is None:
            continue
        inside = [int(i) for i in indices if env._inside_bin_region(int(i), body)]
        xy = (env.cookie_positions[inside] - env.data.xpos[body]) @ env.data.xmat[body].reshape(3, 3)
        result[name] = [[round(float(p[0]), 4), round(float(p[1]), 4), i in env._prefilled]
                        for p, i in zip(xy, inside)]
    return result


def _change_stock(env, operations, *, preserve_active_xy=False):
    center = np.asarray(env.config.cookie_transfer.source_bin_center_m[:2])
    src_center = np.asarray(env.model.body_pos[env._source_bin_body, :2], dtype=np.float64)
    inner_half = getattr(env, "SOURCE_INNER_HALF_SIZE", None)
    inner_hx = (
        float(inner_half[0])
        if inner_half is not None and len(inner_half) >= 1
        else _source_spacing.DEFAULT_SOURCE_INNER_HALF_X
    )
    inner_hy = (
        float(inner_half[1])
        if inner_half is not None and len(inner_half) >= 2
        else _source_spacing.DEFAULT_SOURCE_INNER_HALF_Y
    )
    for idx, degree in operations:
        if degree is None:
            env._remove_cookie(idx)
            continue
        was_active = bool(env._active[idx])
        if not was_active:
            geoms = env._cookie_all_geoms[idx]
            env.model.geom_contype[geoms] = env._original_contype[geoms]
            env.model.geom_conaffinity[geoms] = env._original_affinity[geoms]
            env.model.geom_rgba[geoms, 3] = env._original_rgba[geoms, 3]
            body = env._cookie_bodies[idx]
            env.model.body_gravcomp[body] = env._original_gravcomp[body]
            env._active[idx] = True
        xy = np.array(env.SOURCE_POSITIONS[idx][:2]) + src_center - center
        if preserve_active_xy and was_active:
            qadr = int(env.model.jnt_qposadr[env._cookie_joints[idx]])
            if qadr >= 0 and qadr + 2 <= len(env.data.qpos):
                cur_xy = np.asarray(env.data.qpos[qadr : qadr + 2], dtype=np.float64)
                if (
                    np.all(np.isfinite(cur_xy))
                    and float(np.linalg.norm(cur_xy)) > 1e-9
                    and abs(float(cur_xy[0]) - float(src_center[0])) <= inner_hx
                    and abs(float(cur_xy[1]) - float(src_center[1])) <= inner_hy
                ):
                    xy = cur_xy.copy()
        a = math.radians(degree)
        z = env.SOURCE_FLOOR_TOP_Z + abs(math.sin(a))*env.COOKIE_HALF_SIZE[1] + math.cos(a)*env.COOKIE_HALF_SIZE[2]
        env.set_cookie_pose(idx, (*xy, z + .0001), (math.cos(a/2), math.sin(a/2), 0., 0.))
        v = int(env.model.jnt_dofadr[env._cookie_joints[idx]])
        env.data.qvel[v:v+6] = 0.
        env.data.qacc_warmstart[v:v+6] = 0.


def _front(session):
    env = session.env
    env.render_cameras = True
    try:
        return env._render_camera("front")
    finally:
        env.render_cameras = False


_LANDING_MARGIN_M = 0.00025
_PRE_DESCENT_MARGIN_M = 0.002
_JAW_STROKE_M = 0.085
_JAW_OPEN_OVERSHOOT = 0.020
_GUARD_MARGIN_DESCENT_M = 0.0025
_GUARD_MARGIN_RELEASE_M = 0.0015


def _phase10_jaw_goal(session) -> float | None:
    """Commanded jaw opening target during Phase 10/11, or None if unavailable."""
    pol = getattr(session, "policy", None)
    motion = getattr(pol, "_motion_cache", None)
    if motion is not None and getattr(motion, "valid", False) and getattr(motion, "opening", None) is not None:
        return max(0.0, min(1.0, float(motion.opening)))
    opening = (getattr(pol, "state", None) or {}).get("opening")
    if opening is not None:
        return max(0.0, min(1.0, float(opening[0, 0].item())))
    return None


def _jaw_axis(quat):
    """World-frame jaw opening axis (local +X of the left EEF quaternion)."""
    w, x, y, z = (float(v) for v in quat)
    axis = np.array([
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + w * z),
        2.0 * (x * z - w * y),
    ], dtype=np.float64)
    n = float(np.linalg.norm(axis))
    return axis / n if n > 1e-9 else np.array([0.0, -1.0, 0.0], dtype=np.float64)


def _jaw_sweeps(session, ph):
    """Return (outward_sweep, inward_sweep, delta_to_goal) in m per left finger pad."""
    if ph not in (10, 11):
        return 0.0, 0.0, 0.0
    jaw_now = float(session.obs["observation.state"][7])
    jaw_goal = _phase10_jaw_goal(session)
    if jaw_goal is None:
        jaw_goal = max(0.0, min(1.0, jaw_now))
    delta_to_goal = 0.5 * _JAW_STROKE_M * (jaw_goal - jaw_now)
    if jaw_goal > jaw_now:
        overshoot = _JAW_OPEN_OVERSHOOT if (jaw_goal - jaw_now) > 0.005 else 0.0
        jaw_peak = min(1.0, jaw_goal + overshoot)
        outward = 0.5 * _JAW_STROKE_M * max(0.0, jaw_peak - jaw_now)
        return outward, 0.0, delta_to_goal
    inward = 0.5 * _JAW_STROKE_M * max(0.0, jaw_now - jaw_goal)
    return 0.0, inward, delta_to_goal


def _guard_outward_sweep(session, ph: int) -> float:
    """Worst-case per-pad outward jaw sweep (m) from current state through release."""
    if ph in (10, 11):
        outward, _, _ = _jaw_sweeps(session, ph)
        return outward
    if ph not in (8, 9):
        return 0.0
    jaw_now = float(session.obs["observation.state"][7])
    pol = getattr(session, "policy", None)
    motion = getattr(pol, "_motion_cache", None)
    jaw_goal = None
    if motion is not None and getattr(motion, "valid", False):
        cnt = getattr(motion, "count", None)
        rel_lim = getattr(motion, "release_limit", None)
        if cnt is not None:
            rel_base = max(0.16, min(0.95, 0.49 + (float(cnt) - 5.0) * (0.019 / 3.0) / _JAW_STROKE_M))
            jaw_goal = min(rel_base, float(rel_lim)) if rel_lim is not None else rel_base
    if jaw_goal is None:
        st = getattr(pol, "state", None) or {}
        cnt_t = st.get("count")
        rel_t = st.get("release_limit")
        if cnt_t is not None:
            cnt_v = float(cnt_t[0, 0].item())
            rel_base = max(0.16, min(0.95, 0.49 + (cnt_v - 5.0) * (0.019 / 3.0) / _JAW_STROKE_M))
            jaw_goal = min(rel_base, float(rel_t[0, 0].item())) if rel_t is not None else rel_base
        else:
            jaw_goal = max(jaw_now, 0.55)
    jaw_peak = min(1.0, max(jaw_now, max(0.0, min(1.0, jaw_goal))) + _JAW_OPEN_OVERSHOOT)
    return 0.5 * _JAW_STROKE_M * max(0.0, jaw_peak - jaw_now)


def _geom_xy_interval(model, data, geom_id: int, u2: np.ndarray, v2: np.ndarray) -> tuple[float, float, float, float]:
    """Exact 2D XY projection bounds (u_min, u_max, v_min, v_max) of one MuJoCo geom."""
    pos = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    cu = float(pos[0] * u2[0] + pos[1] * u2[1])
    cv = float(pos[0] * v2[0] + pos[1] * v2[1])
    xmat = getattr(data, "geom_xmat", None)
    gtypes = getattr(model, "geom_type", None)
    gsizes = getattr(model, "geom_size", None)
    if xmat is not None and gtypes is not None and gsizes is not None:
        mat = np.asarray(xmat[geom_id], dtype=np.float64).reshape(3, 3)
        gtype = int(gtypes[geom_id])
        size = np.asarray(gsizes[geom_id], dtype=np.float64)
        u3 = np.array([u2[0], u2[1], 0.0], dtype=np.float64)
        v3 = np.array([v2[0], v2[1], 0.0], dtype=np.float64)
        u_loc = u3 @ mat
        v_loc = v3 @ mat
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            hu = float(np.abs(u_loc) @ size)
            hv = float(np.abs(v_loc) @ size)
            return cu - hu, cu + hu, cv - hv, cv + hv
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            dataid = getattr(model, "geom_dataid", None)
            m_adr = getattr(model, "mesh_vertadr", None)
            m_num = getattr(model, "mesh_vertnum", None)
            m_vert = getattr(model, "mesh_vert", None)
            if dataid is not None and m_adr is not None and m_num is not None and m_vert is not None:
                mid = int(dataid[geom_id])
                if 0 <= mid < len(m_adr):
                    vadr = int(m_adr[mid])
                    vnum = int(m_num[mid])
                    if vnum > 0:
                        verts = np.asarray(m_vert[vadr : vadr + vnum], dtype=np.float64).reshape(-1, 3)
                        pu = cu + verts @ u_loc
                        pv = cv + verts @ v_loc
                        return float(pu.min()), float(pu.max()), float(pv.min()), float(pv.max())
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = float(size[0])
            return cu - r, cu + r, cv - r, cv + r
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r, hl = float(size[0]), float(size[1])
            hu = r + hl * abs(float(u_loc[2]))
            hv = r + hl * abs(float(v_loc[2]))
            return cu - hu, cu + hu, cv - hv, cv + hv
        if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r, hl = float(size[0]), float(size[1])
            uz, vz = abs(float(u_loc[2])), abs(float(v_loc[2]))
            hu = r * math.sqrt(max(0.0, 1.0 - uz * uz)) + hl * uz
            hv = r * math.sqrt(max(0.0, 1.0 - vz * vz)) + hl * vz
            return cu - hu, cu + hu, cv - hv, cv + hv
        if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            hu = float(np.linalg.norm(u_loc * size))
            hv = float(np.linalg.norm(v_loc * size))
            return cu - hu, cu + hu, cv - hv, cv + hv
    rbound = getattr(model, "geom_rbound", None)
    r = float(rbound[geom_id]) if rbound is not None else 0.015
    return cu - r, cu + r, cv - r, cv + r


def _geom_z_bounds(model, data, geom_id: int) -> tuple[float, float]:
    """Exact world-Z bounds (z_min, z_max) of one MuJoCo geom."""
    cz = float(data.geom_xpos[geom_id][2])
    xmat = getattr(data, "geom_xmat", None)
    gtypes = getattr(model, "geom_type", None)
    gsizes = getattr(model, "geom_size", None)
    if xmat is not None and gtypes is not None and gsizes is not None:
        mat = np.asarray(xmat[geom_id], dtype=np.float64).reshape(3, 3)
        z_loc = mat[2, :]
        gtype = int(gtypes[geom_id])
        size = np.asarray(gsizes[geom_id], dtype=np.float64)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            hz = float(np.abs(z_loc) @ size)
            return cz - hz, cz + hz
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            dataid = getattr(model, "geom_dataid", None)
            m_adr = getattr(model, "mesh_vertadr", None)
            m_num = getattr(model, "mesh_vertnum", None)
            m_vert = getattr(model, "mesh_vert", None)
            if dataid is not None and m_adr is not None and m_num is not None and m_vert is not None:
                mid = int(dataid[geom_id])
                if 0 <= mid < len(m_adr):
                    vadr = int(m_adr[mid])
                    vnum = int(m_num[mid])
                    if vnum > 0:
                        verts = np.asarray(m_vert[vadr : vadr + vnum], dtype=np.float64).reshape(-1, 3)
                        pz = cz + verts @ z_loc
                        return float(pz.min()), float(pz.max())
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = float(size[0])
            return cz - r, cz + r
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r, hl = float(size[0]), float(size[1])
            hz = r + hl * abs(float(z_loc[2]))
            return cz - hz, cz + hz
        if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r, hl = float(size[0]), float(size[1])
            zz = abs(float(z_loc[2]))
            hz = r * math.sqrt(max(0.0, 1.0 - zz * zz)) + hl * zz
            return cz - hz, cz + hz
        if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            hz = float(np.linalg.norm(z_loc * size))
            return cz - hz, cz + hz
    rbound = getattr(model, "geom_rbound", None)
    r = float(rbound[geom_id]) if rbound is not None else 0.015
    return cz - r, cz + r


def _robot_held_geoms(env, held) -> list[int]:
    """Collision geoms for gripper fingers, parent hand bodies, and held cookies."""
    geoms: set[int] = set()
    left_f = getattr(env, "_left_finger_geoms", ()) or ()
    right_f = getattr(env, "_right_finger_geoms", ()) or ()
    finger_ids = [int(g) for g in left_f] + [int(g) for g in right_f]
    geoms.update(finger_ids)

    model = getattr(env, "model", None)
    geom_bodyid = getattr(model, "geom_bodyid", None) if model is not None else None
    geom_contype = getattr(model, "geom_contype", None) if model is not None else None
    body_parentid = getattr(model, "body_parentid", None) if model is not None else None
    if geom_bodyid is not None and geom_contype is not None and finger_ids:
        hand_bodies: set[int] = set()
        for gid in finger_ids:
            if 0 <= gid < len(geom_bodyid):
                b = int(geom_bodyid[gid])
                hand_bodies.add(b)
                if body_parentid is not None and 0 <= b < len(body_parentid):
                    pb = int(body_parentid[b])
                    if pb > 0:
                        hand_bodies.add(pb)
        if hand_bodies:
            extra = np.flatnonzero(np.isin(geom_bodyid, list(hand_bodies)) & (geom_contype != 0))
            geoms.update(int(g) for g in extra)

    cookie_geoms = getattr(env, "_cookie_all_geoms", None)
    if cookie_geoms is not None:
        for idx in held:
            ci = int(idx)
            if 0 <= ci < len(cookie_geoms):
                for g in cookie_geoms[ci]:
                    gi = int(g)
                    if geom_contype is None or (0 <= gi < len(geom_contype) and int(geom_contype[gi]) != 0):
                        geoms.add(gi)
    return sorted(geoms)


def _target_tray_geoms(env, targets, held) -> list[int]:
    """Collision geoms for the specified target trays and non-held cookies inside them."""
    model = getattr(env, "model", None)
    geom_bodyid = getattr(model, "geom_bodyid", None) if model is not None else None
    geom_contype = getattr(model, "geom_contype", None) if model is not None else None
    active = getattr(env, "_active", None)
    if geom_bodyid is None or geom_contype is None or active is None:
        return []
    bodies: list[int] = []
    active_ids = [i for i in np.flatnonzero(active).tolist() if i not in held]
    claimed: set[int] = set()
    for key in targets:
        body = env._target_bin_body if key == "target" else getattr(env, "_spare_body", None)
        if body is None:
            continue
        bodies.append(int(body))
        for i in active_ids:
            if i not in claimed and env._inside_bin_region(i, body):
                claimed.add(i)
                bodies.append(int(env._cookie_bodies[i]))
    if not bodies:
        return []
    return [int(g) for g in np.flatnonzero(np.isin(geom_bodyid, bodies) & (geom_contype != 0))]


def _can_retransport_above_trays(session, targets, held) -> bool:
    """Fast vertical clearance check for UI feedback during Phase 8/9 before descent."""
    env = getattr(session, "env", None)
    if env is None or not held or not targets:
        return False
    if getattr(env.data, "geom_xpos", None) is None or getattr(env.model, "geom_bodyid", None) is None:
        return False
    obs_ids = _robot_held_geoms(env, held)
    mov_ids = _target_tray_geoms(env, targets, held)
    if not obs_ids or not mov_ids:
        return False
    ncon = int(getattr(env.data, "ncon", 0))
    if ncon > 0:
        obs_set = set(obs_ids)
        mov_set = set(mov_ids)
        pairs = np.asarray(env.data.contact.geom, dtype=np.intp).reshape(-1, 2)[:ncon]
        for g1, g2 in pairs:
            i1, i2 = int(g1), int(g2)
            if (i1 in obs_set and i2 in mov_set) or (i2 in obs_set and i1 in mov_set):
                return False
    tray_top = max(_geom_z_bounds(env.model, env.data, gid)[1] for gid in mov_ids)
    robot_bot = min(_geom_z_bounds(env.model, env.data, gid)[0] for gid in obs_ids)
    return (robot_bot - tray_top) >= _PRE_DESCENT_MARGIN_M


def _targets_overlap_guard(spec, targets, guard: dict | None) -> bool:
    """True when any destination target OBB overlaps the placement gripper keep-out OBB."""
    if guard is None:
        return False
    gx, gy = float(guard["x"]), float(guard["y"])
    hu, hv = float(guard["hu"]), float(guard["hv"])
    ux, uy = float(guard["ux"]), float(guard["uy"])
    g_axes = ((ux, uy), (-uy, ux))
    mode_dict = {"mode": spec.mode}
    for key in targets:
        bx = float(getattr(spec, key + "_x"))
        by = float(getattr(spec, key + "_y"))
        rad = math.radians(float(getattr(spec, key + "_yaw_deg")))
        c, s = math.cos(rad), math.sin(rad)
        hx, hy = half_size(mode_dict, key)
        b_axes = ((c, s), (-s, c))
        dx, dy = bx - gx, by - gy
        separated = False
        for ax, ay in (*b_axes, *g_axes):
            proj = abs(dx * ax + dy * ay)
            ext_b = hx * abs(c * ax + s * ay) + hy * abs(-s * ax + c * ay)
            ext_g = hu * abs(ux * ax + uy * ay) + hv * abs(-uy * ax + ux * ay)
            if proj >= ext_b + ext_g - 1e-9:
                separated = True
                break
        if not separated:
            return True
    return False


def _pre_descent_clear(session, desired, targets, held) -> bool:
    """Exact 3D MuJoCo clearance check before moving a tray during Phase 8/9 hover.

    Verifies zero contact and >= _PRE_DESCENT_MARGIN_M 3D separation between
    fingers/hand/held cookies and moved tray(s)/cookies at both current and
    destination poses.
    """
    env = getattr(session, "env", None)
    if env is None or desired is None or not targets or not held:
        return False
    if (
        getattr(env.data, "geom_xpos", None) is None
        or getattr(env.model, "geom_bodyid", None) is None
        or getattr(env.model, "geom_contype", None) is None
        or getattr(env.model, "geom_rbound", None) is None
    ):
        return False

    obs_ids = _robot_held_geoms(env, held)
    if not obs_ids:
        return False

    trial = getattr(session, "_landing_trial", None)
    if trial is None or getattr(session, "_landing_model", None) is not env.model:
        trial = mujoco.MjData(env.model)
        session._landing_trial = trial
        session._landing_model = env.model
    trial.qpos[:] = env.data.qpos
    items = [i for i in np.flatnonzero(env._active).tolist() if i not in held]
    moved: set[int] = set()
    bodies: list[int] = []
    for key in targets:
        _user_tray(env, key, desired, items, moved, preview=trial)
        body = env._target_bin_body if key == "target" else getattr(env, "_spare_body", None)
        if body is not None:
            bodies.append(int(body))
    bodies.extend(int(env._cookie_bodies[i]) for i in moved)
    if not bodies:
        return False
    mujoco.mj_fwdPosition(env.model, trial)
    moving_ids = np.flatnonzero(np.isin(env.model.geom_bodyid, bodies) & (env.model.geom_contype != 0))
    if len(moving_ids) == 0:
        return False

    ncon = int(getattr(env.data, "ncon", 0))
    if ncon > 0:
        obs_set = set(obs_ids)
        mov_set = set(int(g) for g in moving_ids)
        pairs = np.asarray(env.data.contact.geom, dtype=np.intp).reshape(-1, 2)[:ncon]
        for g1, g2 in pairs:
            i1, i2 = int(g1), int(g2)
            if (i1 in obs_set and i2 in mov_set) or (i2 in obs_set and i1 in mov_set):
                return False

    distmax = _PRE_DESCENT_MARGIN_M + 0.001
    fromto = np.empty(6, dtype=np.float64)
    rbound = env.model.geom_rbound
    for data_check in (env.data, trial):
        gxpos = data_check.geom_xpos
        for obs_g in obs_ids:
            distances = np.linalg.norm(gxpos[moving_ids] - gxpos[obs_g], axis=1)
            close = distances < rbound[moving_ids] + rbound[obs_g] + distmax
            if not np.any(close):
                continue
            for mov_g in moving_ids[close]:
                d = float(mujoco.mj_geomDistance(env.model, data_check, obs_g, int(mov_g), distmax, fromto))
                if d < _PRE_DESCENT_MARGIN_M:
                    return False
    return True


def _final_placement_active(session, ph: int, eef: np.ndarray, *, snap=None) -> bool:
    """True when the current placement can satisfy success before retracting."""
    if int(session.info.get("success_hold_count", 0)) > 0:
        return True
    env = session.env
    goal = int(getattr(env, "goal_count", 0) or 0)
    if goal <= 0:
        return False
    if snap is None:
        snap = inventory_snapshot(env)
    taken = len(snap["taken_slots"])
    if ph in (8, 9) and snap["dropped_slots"] and hasattr(env, "cookie_positions"):
        ids = np.asarray(env._source_columns(), dtype=np.intp).reshape(-1)
        pos = np.asarray(env.cookie_positions, dtype=np.float64)
        for slot in snap["dropped_slots"]:
            c_idx = int(ids[slot])
            if c_idx < len(pos) and pos[c_idx, 2] > 0.775 and float(np.linalg.norm(pos[c_idx, :2] - eef[:2])) < 0.045:
                taken += 1
    return taken >= goal


def gripper_guard(session, *, snap=None) -> dict | None:
    """UI-only 2D XY keep-out OBB of the left fingers during a final low placement.

    Never exposed to the policy. Lets the editor constrain near-edge target drags
    to a physically clear same-run landing without teleporting deep overlaps.
    """
    spec = getattr(session, "spec", None)
    if spec is None or getattr(spec, "kind", None) != "custom" or getattr(session, "policy_mode", None) != "freedrag":
        return None
    if getattr(session, "status", "design") not in ("running", "paused"):
        return None
    env = getattr(session, "env", None)
    obs = getattr(session, "obs", None)
    if env is None or obs is None:
        return None
    ph = _phase(session)
    if ph not in (8, 9, 10, 11, 13):
        return None
    eef = np.asarray(obs["observation.eef_pose"], dtype=np.float64)
    z_lim = 0.825 if ph in (8, 9) else 0.82
    if float(eef[2]) >= z_lim:
        return None
    if not _final_placement_active(session, ph, eef, snap=snap):
        return None
    left_geoms = [int(g) for g in getattr(env, "_left_finger_geoms", ())]
    if not left_geoms or getattr(env.data, "geom_xpos", None) is None:
        return None

    axis3 = _jaw_axis(eef[3:7])
    ax, ay = float(axis3[0]), float(axis3[1])
    an = math.hypot(ax, ay)
    ux, uy = (ax / an, ay / an) if an > 1e-6 else (0.0, -1.0)
    u2 = np.array([ux, uy], dtype=np.float64)
    v2 = np.array([-uy, ux], dtype=np.float64)

    u_min, u_max = float("inf"), float("-inf")
    v_min, v_max = float("inf"), float("-inf")
    for gid in left_geoms:
        lo_u, hi_u, lo_v, hi_v = _geom_xy_interval(env.model, env.data, gid, u2, v2)
        if lo_u < u_min:
            u_min = lo_u
        if hi_u > u_max:
            u_max = hi_u
        if lo_v < v_min:
            v_min = lo_v
        if hi_v > v_max:
            v_max = hi_v
    if not (math.isfinite(u_min) and math.isfinite(v_min)):
        return None

    outward_sweep = _guard_outward_sweep(session, ph)
    if outward_sweep > 0.0:
        u_min -= outward_sweep
        u_max += outward_sweep

    uc = 0.5 * (u_min + u_max)
    vc = 0.5 * (v_min + v_max)
    half_u = 0.5 * (u_max - u_min)
    half_v = 0.5 * (v_max - v_min)
    gx = uc * ux - vc * uy
    gy = uc * uy + vc * ux

    if ph in (8, 9):
        pol = getattr(session, "policy", None)
        motion = getattr(pol, "_motion_cache", None)
        mc_valid = bool(motion is not None and getattr(motion, "valid", False))
        place = getattr(motion, "place", None) if mc_valid else None
        place_q = getattr(motion, "place_q", None) if mc_valid else None
        if place is None:
            st = getattr(pol, "state", None) or {}
            pt = st.get("place")
            if pt is not None:
                p0 = pt[0]
                place = np.asarray(p0.detach().cpu() if hasattr(p0, "detach") else p0, dtype=np.float64)
            if place_q is None and st.get("place_q") is not None:
                pq0 = st["place_q"][0]
                place_q = np.asarray(pq0.detach().cpu() if hasattr(pq0, "detach") else pq0, dtype=np.float64)
        if place is not None:
            dxy = np.asarray(place[:2], dtype=np.float64) - eef[:2]
            dnorm = float(np.linalg.norm(dxy))
            if dnorm <= 0.025:
                du = float(dxy @ u2)
                dv = float(dxy @ v2)
                u_min = min(u_min, u_min + du)
                u_max = max(u_max, u_max + du)
                v_min = min(v_min, v_min + dv)
                v_max = max(v_max, v_max + dv)
                uc = 0.5 * (u_min + u_max)
                vc = 0.5 * (v_min + v_max)
                half_u = 0.5 * (u_max - u_min)
                half_v = 0.5 * (v_max - v_min)
                gx = uc * ux - vc * uy
                gy = uc * uy + vc * ux
            elif dnorm <= 0.30:
                eef_u = float(eef[:2] @ u2)
                eef_v = float(eef[:2] @ v2)
                off_u = uc - eef_u
                off_v = vc - eef_v
                if place_q is not None:
                    p_ax = _jaw_axis(place_q)
                    pn = math.hypot(float(p_ax[0]), float(p_ax[1]))
                    if pn > 1e-6:
                        ux, uy = float(p_ax[0]) / pn, float(p_ax[1]) / pn
                gx = float(place[0]) + off_u * ux - off_v * uy
                gy = float(place[1]) + off_u * uy + off_v * ux

    margin = _GUARD_MARGIN_DESCENT_M if ph in (8, 9) else _GUARD_MARGIN_RELEASE_M
    hu = math.ceil((half_u + margin) * 10000.0) / 10000.0
    hv = math.ceil((half_v + margin) * 10000.0) / 10000.0
    targets = ["target", "spare"] if spec.mode.startswith("two-boxes") else ["target"]
    can_retransport = False
    if ph in (8, 9):
        held = (
            snap["held_body_ids"]
            if isinstance(snap, dict) and "held_body_ids" in snap
            else held_cookies(env)
        )
        can_retransport = _can_retransport_above_trays(session, targets, held)
    return {
        "x": round(gx, 4),
        "y": round(gy, 4),
        "hu": hu,
        "hv": hv,
        "ux": round(ux, 6),
        "uy": round(uy, 6),
        "targets": targets,
        "can_retransport": can_retransport,
    }


def _assess_landing(session, desired, targets, pads, ph):
    """Test the destination tray pose at both current and in-flight jaw openings."""
    env = session.env
    trial = getattr(session, "_landing_trial", None)
    if trial is None or getattr(session, "_landing_model", None) is not env.model:
        trial = mujoco.MjData(env.model)
        session._landing_trial = trial
        session._landing_model = env.model
    trial.qpos[:] = env.data.qpos
    held = held_cookies(env)
    items = [i for i in np.flatnonzero(env._active).tolist() if i not in held]
    moved = set()
    tray_bodies = set()
    bodies = []
    for key in targets:
        _user_tray(env, key, desired, items, moved, preview=trial)
        body = env._target_bin_body if key == "target" else env._spare_body
        tray_bodies.add(int(body))
        bodies.append(body)
    bodies.extend(env._cookie_bodies[i] for i in moved)
    mujoco.mj_fwdPosition(env.model, trial)
    ids = np.flatnonzero(np.isin(env.model.geom_bodyid, bodies) & (env.model.geom_contype != 0))
    if len(ids) == 0:
        return True, None

    outward_sweep, inward_sweep, delta_to_goal = _jaw_sweeps(session, ph)
    sweep = max(outward_sweep, inward_sweep)
    distmax = 0.002 + sweep
    left_list = [int(g) for g in env._left_finger_geoms]
    left_set = set(left_list)
    axis = _jaw_axis(session.obs["observation.eef_pose"][3:7])
    if left_list:
        projs = trial.geom_xpos[left_list] @ axis
        mid_proj = 0.5 * (float(projs.min()) + float(projs.max()))
    else:
        mid_proj = 0.0

    fromto = np.empty(6, dtype=np.float64)
    blocked = False
    infeasible_at_goal = False
    worst_eff = float("inf")
    worst_blocker = None

    for pad in pads:
        pad_id = int(pad)
        is_left = pad_id in left_set
        pad_distmax = distmax if is_left else 0.002
        # Broad phase before the exact distance query.
        distances = np.linalg.norm(trial.geom_xpos[ids] - trial.geom_xpos[pad_id], axis=1)
        close = distances < env.model.geom_rbound[ids] + env.model.geom_rbound[pad_id] + pad_distmax
        if not np.any(close):
            continue
        if is_left and sweep > 0.0:
            sign = 1.0 if float(np.dot(trial.geom_xpos[pad_id], axis)) >= mid_proj else -1.0
            outward_dir = sign * axis
        else:
            outward_dir = None
        for geom in ids[close]:
            geom_id = int(geom)
            d = float(mujoco.mj_geomDistance(env.model, trial, pad_id, geom_id, pad_distmax, fromto))
            if d >= pad_distmax - 1e-9:
                continue
            eff = d
            goal_d = d
            if outward_dir is not None:
                if d > 1e-7:
                    vec = fromto[3:6] - fromto[0:3]
                    norm = float(np.linalg.norm(vec))
                    if norm > 1e-9:
                        proj_out = float(np.dot(outward_dir, vec / norm))
                        if outward_sweep > 0.0 and proj_out > 0.0:
                            eff = min(eff, d - proj_out * outward_sweep)
                        if inward_sweep > 0.0 and proj_out < 0.0:
                            eff = min(eff, d + proj_out * inward_sweep)
                        goal_d = d - delta_to_goal * proj_out
                    else:
                        eff = d - sweep
                        goal_d = d + abs(delta_to_goal)
                else:
                    # Upper bound when already touching/penetrating, independent of fromto sign.
                    goal_d = d + abs(delta_to_goal)
            if eff < _LANDING_MARGIN_M:
                blocked = True
                if goal_d < _LANDING_MARGIN_M:
                    infeasible_at_goal = True
                if eff < worst_eff:
                    worst_eff = eff
                    body_id = int(env.model.geom_bodyid[geom_id])
                    worst_blocker = "tray" if body_id in tray_bodies else "cookie"

    if not blocked:
        return True, None
    hold = int(session.info.get("success_hold_count", 0))
    hold_req = int(session.info.get("required_success_hold_steps", 5))
    will_defer = bool(ph == 10 and hold > 0 and infeasible_at_goal)
    reason = "gripper_overlap" if will_defer else ("gripper_opening" if sweep > 0.0 else "gripper_overlap")
    return False, dict(
        reason=reason,
        will_defer=will_defer,
        blocker=worst_blocker,
        clearance_mm=round(worst_eff * 1000.0, 2),
        hold=hold,
        hold_required=hold_req,
    )


def clear_for_edit(session, moves, *, allow_reaim=True):
    source, stock, targets = moves
    ph = _phase(session)
    x, y, z = session.obs["observation.eef_pose"][:3]
    hold = int(session.info.get("success_hold_count", 0))
    hold_req = int(session.info.get("required_success_hold_steps", 5))

    def block(reason, *, blocker="gripper", clearance_mm=None, will_defer=False):
        session.edit_block = dict(
            reason=reason,
            will_defer=bool(will_defer),
            blocker=blocker,
            clearance_mm=clearance_mm,
            hold=hold,
            hold_required=hold_req,
        )
        return False

    view = getattr(session.policy, "_tray_check", None)
    if ph == 0 and view and not view["done"]:
        # Keep the two exposures in one observation on the same layout.
        return block("inspecting", blocker="camera")
    env = session.env
    held = held_cookies(env) if env is not None else set()
    if source or stock:
        if ph in (3, 4, 5, 6, 7) or (ph == 13 and y > .18):
            return block("arm_over_source")
        if z < .825 and (y > .185 or ph in (1, 2)):
            return block("arm_over_source")
        if env is not None and any(env._cookie_inside_source(i) for i in held):
            return block("gripper_contact")
    if targets and env is not None:
        for key in targets:
            body = env._target_bin_body if key == "target" else env._spare_body
            if body is not None and any(env._inside_bin_region(i, body) for i in held):
                return block("gripper_contact")
    if targets and ph in (8, 9) and z < .825:
        # Decide at release of the pointer. Once a clear edge is queued, the
        # fingers' changing projection during descent must not retarget the grasp.
        if not allow_reaim:
            return block("arm_over_target")
        pending = getattr(session, "pending_edit", None)
        snap = (
            inventory_snapshot(env, held=held)
            if (env is not None and pending is not None and hasattr(env, "_source_columns"))
            else None
        )
        guard = gripper_guard(session, snap=snap) if pending is not None else None
        # During a lowered final hover/approach (e.g. transport_lowered=1), waiting
        # for descent would trap an overlapping destination behind the lowered fingers
        # until hold==5 defers it to next_run. Commit now only if 3D clearance is exact.
        if not (
            guard is not None
            and _targets_overlap_guard(pending, targets, guard)
            and _pre_descent_clear(session, pending, targets, held)
        ):
            return block("arm_over_target")
    if targets and ph in (10, 11, 13) and z < .82:
        # Wait for vertical clearance before moving a tray under the fingers.
        # A final placement can finish before retracting, so allow a clear
        # destination once the grip has opened and all contacts have ended.
        if not hold:
            return block("arm_over_target")
        finger_geoms = env._left_finger_geoms + env._right_finger_geoms
        if np.isin(env.data.contact.geom, finger_geoms).any():
            return block("gripper_contact")
        if ph == 10:
            jaw_now = float(session.obs["observation.state"][7])
            jaw_goal = _phase10_jaw_goal(session)
            min_open = min(0.12, max(0.0, jaw_goal - 0.010)) if jaw_goal is not None else 0.12
            if jaw_now < min_open:
                return block("gripper_opening")
        ok, detail = _assess_landing(session, session.pending_edit, targets, finger_geoms, ph)
        if not ok:
            session.edit_block = detail
            return False
    session.edit_block = None
    return True


def _apply_source_fields(target_spec, src_dict):
    """Update only editable source-box fields in place (works on CustomSceneSpec and mocks)."""
    target_spec.source_mask = [list(col) for col in src_dict["source_mask"]]
    target_spec.lean_cols = list(src_dict["lean_cols"])
    target_spec.tilted_slots = dict(src_dict["tilted_slots"])


def _clear_clamp_report(session):
    """Clear stale clamp metadata on session.source_spacing_report for a clean subsequent edit."""
    prev = getattr(session, "source_spacing_report", None)
    if isinstance(prev, dict) and (prev.get("clamped") or prev.get("clamp_notice")):
        rep = dict(prev)
        rep["clamped"] = False
        rep["clamped_columns"] = []
        rep["clamp_notice"] = None
        session.source_spacing_report = rep


def _attach_clamp_report(session, clamp_rep):
    """Store clamp metadata on session.source_spacing_report without altering legacy None state."""
    if not clamp_rep or not clamp_rep.get("clamped"):
        return
    prev = getattr(session, "source_spacing_report", None)
    rep = dict(prev) if isinstance(prev, dict) else {
        "version": _source_spacing.SOURCE_SPACING_VERSION,
        "feasible": True,
        "moved_total": 0,
        "written_total": 0,
        "max_displacement_mm": 0.0,
        "inner_half_y_mm": round(_source_spacing.env_inner_half_y(getattr(session, "env", None)) * 1000.0, 3),
        "columns": [],
        "infeasible_columns": [],
        "suggestions": [],
        "warning": None,
    }
    rep["clamped"] = True
    rep["clamped_columns"] = list(clamp_rep.get("columns") or [])
    rep["clamp_notice"] = clamp_rep.get("notice")
    session.source_spacing_report = rep


def submit(session, desired, *, changes=None):
    if session.spec.kind != "custom" or session.policy_mode != "freedrag":
        raise ValueError("Use Free-Drag in a custom scene for live changes")
    cur = session.spec
    # A position delta may come from a second tab which last saw an older color.
    if changes is not None and "cookie_color" not in changes:
        desired.cookie_color = cur.cookie_color
    if any(getattr(cur, k) != getattr(desired, k) for k in _IMMUTABLE_FIELDS):
        raise ValueError("Reset the scene to change the task, appearance or starting slots")
    ended = getattr(session, "status", "running") in ("success", "failed")
    queued = getattr(session, "next_scene", None) if ended else session.pending_edit
    base = queued if queued is not None else cur
    if changes is not None:
        merged = apply_changes(base, changes, allow_design=False)
    else:
        merged = _merge_desired(cur, queued, desired)
    want = type(cur).from_dict(project(base.to_dict(), merged.to_dict(), ik=session._ik_box_error))
    if _pose_eq(cur, want, ("source_x", "source_y")):
        want.source_x, want.source_y = cur.source_x, cur.source_y
    for key in (("target", "spare") if cur.mode.startswith("two-boxes") else ("target",)):
        keys = (key + "_x", key + "_y", key + "_yaw_deg")
        if _pose_eq(cur, want, keys):
            for k in keys:
                setattr(want, k, getattr(cur, k))
    use_spacing = bool(getattr(session, "source_spacing", False))
    snap = None
    clamp_rep = None
    if use_spacing and (_moves(cur, want)[1] or _moves(base, want)[1]):
        if ended:
            want_d, clamp_rep = _source_spacing.project_source_spec(
                base.to_dict(),
                want.to_dict(),
                inner_half_y=_source_spacing.env_inner_half_y(session.env),
                in_episode=False,
            )
            _apply_source_fields(want, want_d)
        elif session.env is not None:
            snap = inventory_snapshot(session.env)
            ctx = _source_spacing.build_live_spacing_context(
                session.env, snap=snap, spec=base, committed_spec=cur
            )
            want_d, clamp_rep = _source_spacing.project_source_spec(
                base.to_dict(),
                want.to_dict(),
                context=ctx,
            )
            _apply_source_fields(want, want_d)
    if not ended and session.env is not None and _moves(cur, want)[1]:
        _stock_changes(session.env, cur, want, snap=snap)
    session._last_spacing_clamp = clamp_rep if (clamp_rep and clamp_rep.get("clamped")) else None
    changed = any(_moves(cur, want))
    if ended:
        session.pending_edit = None
        session.edit_block = None
        session.next_scene = want if changed else None
        if clamp_rep and clamp_rep.get("clamped"):
            _attach_clamp_report(session, clamp_rep)
        elif use_spacing:
            _clear_clamp_report(session)
        session.edit_revision += 1
        return
    session.pending_edit = want if changed else None
    if session.pending_edit is None:
        session.edit_block = None
        if clamp_rep and clamp_rep.get("clamped"):
            _attach_clamp_report(session, clamp_rep)
        elif use_spacing:
            _clear_clamp_report(session)
    session.edit_revision += 1
    if session.pending_edit is not None:
        if not commit_if_clear(session, on_submit=True):
            if clamp_rep and clamp_rep.get("clamped"):
                _attach_clamp_report(session, clamp_rep)
            elif use_spacing:
                _clear_clamp_report(session)


def commit_if_clear(session, *, on_submit=False):
    want = session.pending_edit
    if want is None or getattr(session, "status", "running") in ("success", "failed"):
        return False
    moves = _moves(session.spec, want)
    if not clear_for_edit(session, moves, allow_reaim=on_submit):
        return False
    start = time.perf_counter()
    source, stock, targets = moves
    env = session.env
    use_spacing = bool(getattr(session, "source_spacing", False))
    commit_clamp = None
    if stock:
        snap = inventory_snapshot(env)
        held = snap["held_body_ids"]
        if use_spacing:
            ctx = _source_spacing.build_live_spacing_context(env, snap=snap, spec=session.spec)
            want_d, commit_clamp = _source_spacing.project_source_spec(
                session.spec.to_dict(),
                want.to_dict(),
                context=ctx,
            )
            _apply_source_fields(want, want_d)
        try:
            operations = _stock_changes(env, session.spec, want, snap=snap)
        except ValueError:
            # Physics changed (e.g. a drop) while waiting for clearance; preserve any
            # valid tray moves and drop only the infeasible stock delta without failing the run.
            want.source_mask = [list(col) for col in session.spec.source_mask]
            want.lean_cols = list(session.spec.lean_cols)
            want.tilted_slots = dict(session.spec.tilted_slots)
            operations = []
    else:
        held = held_cookies(env)
        operations = []
    active_clamp = (
        commit_clamp
        if (commit_clamp and commit_clamp.get("clamped"))
        else getattr(session, "_last_spacing_clamp", None)
    )
    session._last_spacing_clamp = None
    if not source and not targets and not operations:
        if active_clamp and active_clamp.get("clamped"):
            _attach_clamp_report(session, active_clamp)
        elif use_spacing:
            _clear_clamp_report(session)
        session.pending_edit = None
        session.edit_block = None
        session.edit_revision += 1
        return False
    active = np.flatnonzero(env._active).tolist()
    claimed = set()
    ready = (
        float(session.policy.state["initial_target_known"][0, 0]) > .5
        or float(session.policy.state["calibration_locked"][0, 0]) > .5
    )
    # A second gesture before the next physics step can use the previous after-image.
    before = None
    if ready:
        before = getattr(session, "last_front_rgb", None) if "front" in session._fresh_cams else None
        if before is None:
            before = _front(session)
    if source or operations:
        # Coordinate with any async renderer only right before mutating env.model in place.
        before_edit = getattr(session, "_before_model_edit_cb", None)
        if before_edit is not None:
            before_edit()
    if source:
        _user_tray(env, "source", want, active, claimed, exclude=held)
    for name in targets:
        _user_tray(env, name, want, active, claimed, exclude=held)
    if operations:
        _change_stock(env, operations, preserve_active_xy=use_spacing)
    mujoco.mj_forward(env.model, env.data)
    if use_spacing and operations:
        edited_ids = {int(idx) for idx, deg in operations if deg is not None}
        removed_ids = {int(idx) for idx, deg in operations if deg is None}
        prev_report = getattr(session, "source_spacing_report", None)
        prev_infeasible = (
            set(int(c) for c in (prev_report.get("infeasible_columns") or ()))
            if isinstance(prev_report, dict)
            else set()
        )
        focus_slots: list[tuple[int, int]] = []
        touched_cols: set[int] = set()
        for ci, col in enumerate(env._source_columns()):
            for ri, raw_idx in enumerate(col):
                idx = int(raw_idx)
                if idx in edited_ids:
                    touched_cols.add(ci)
                    focus_slots.append((ci, ri))
                elif idx in removed_ids and ci in prev_infeasible:
                    touched_cols.add(ci)
        if touched_cols:
            report = _source_spacing.resolve_env_source_spacing(
                env,
                columns_to_check=sorted(touched_cols),
                pinned_ids=held,
                focus_slots=focus_slots,
                spec=want,
                zero_velocities=True,
                allow_jitter_yaw_attenuation=True,
            )
            if active_clamp and active_clamp.get("clamped"):
                report["clamped"] = True
                report["clamped_columns"] = list(active_clamp.get("columns") or [])
                report["clamp_notice"] = active_clamp.get("notice")
            else:
                report["clamped"] = False
                report["clamped_columns"] = []
                report["clamp_notice"] = None
            session.source_spacing_report = report
            if report.get("moved_total", 0) > 0 or report.get("written_total", 0) > 0:
                mujoco.mj_forward(env.model, env.data)
        elif active_clamp and active_clamp.get("clamped"):
            _attach_clamp_report(session, active_clamp)
        else:
            _clear_clamp_report(session)
    elif use_spacing:
        if active_clamp and active_clamp.get("clamped"):
            _attach_clamp_report(session, active_clamp)
        else:
            _clear_clamp_report(session)
    session.spec = want
    session._spec_dict = want.to_dict()
    session.pending_edit = None
    session.edit_block = None
    session.next_scene = None
    session.edit_revision += 1
    session.obs = env._observation()
    session._fresh_cams.clear()
    session.overlap_warning = session.reachability_warning = None
    session.reachable_ok = True
    metrics = env._scenario_metrics()
    session.info.update(scenario_metrics=metrics, cookies_in_source=metrics["cookies_in_source"],
                        cookies_in_target=metrics["new_correct_cookies"])
    if before is not None:
        after = _front(session)
        session._set_front_rgb(after)
        session._fresh_cams.add("front")
        session.obs["observation.images.front"] = after
        if hasattr(session.policy, "observe_edit"):
            session.policy.observe_edit(before, after)
        else:
            observe_change(session.policy, before, after)
    elif hasattr(session.policy, "observe_edit"):
        session.policy.observe_edit(None, None)
    else:
        session.policy._init_frame_cache = session.policy._init_front_cache = None
        session.policy._tray_check = None
        session.policy._fast_vision.reset_caches()
        session.policy._cached_src_x = session.policy._cached_src_y = None
    if session.hd_renderer is not None:
        session.last_hd_rgb = session._render_hd()
    session.last_edit = dict(step=session.step_count, phase=_phase(session), revision=session.edit_revision,
        source=source, targets=targets, stock=len(operations), objects=len(claimed),
        elapsed_ms=round(1000*(time.perf_counter()-start),1))
    return True
