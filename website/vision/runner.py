"""Web adapter. The policy receives only RGB, joint observations, forces and time."""

import numpy as np
from scipy.optimize import least_squares
from js import bridge
from demo.demo_policy import make_demo_policy, policy_needs_vision_cameras

# All candidates use the same calibrated camera. Project the 13 × 13 translations
# together per pose, preserving the native order, double precision and final f32 cast.
from functools import lru_cache
from itertools import product
import math
from native_nn import vision as _vision


@lru_cache(maxsize=1)
def _projected_targets():
    pitch = _vision.TARGET_PITCH
    shapes = ((.035, 5., pitch), (.0508333333333333, 10., pitch),
              (.040, 5., .012), (.070, 10., .012))
    views = [(center, h, rows, spacing, a)
             for center in ((.095, .100), (.095, .140), (.070, .045))
             for h, rows, spacing in shapes for a in (-.08, -.04, 0., .04, .08)]
    views.extend(((.005, .100), .035, 5., pitch, math.radians(deg))
                 for deg in (*range(-85, -49, 5), *range(50, 86, 5)))
    offsets = np.array(list(product(np.arange(-.024, .02401, .004), repeat=2)))
    radii = np.array([.75, 1.75, -.75, -1.75])[None, :, None, None]
    n = len(offsets)
    arrays = None
    for i, (center, h, rows, spacing, yaw) in enumerate(views):
        local, tangent, _ = _vision._target_outline_local((.063, h), yaw, center)
        if arrays is None:
            arrays = tuple(np.empty((n * len(views), *dims), np.float32)
                           for dims in [(7,), local.shape, tangent.shape, (4 * len(local), 2)])
        pose, points, directions, grids = arrays
        ix = slice(i*n, (i+1)*n)
        pose[ix, :2] = xy = offsets + center
        pose[ix, 2:] = (yaw, .063, h, rows, spacing)
        points[ix], directions[ix] = local, tangent
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        xyz = np.column_stack((xy, np.full(n, _vision.TARGET_BODY_Z)))
        world = local @ rot.T + xyz[:, None, :]
        pix = _vision.project_np(world)
        delta = _vision.project_np(world + .01 * (tangent @ rot.T)) - pix
        delta /= np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-8)
        normal = delta[..., [1, 0]] * [-1., 1.]
        uv = pix[:, None] + radii * normal[:, None]
        grids[ix] = _vision._normalized_grid(uv.reshape(n, -1, 2))
    return arrays


_native_bank = _vision._target_bank
_vision._target_bank = _projected_targets


def start(speed, dual):
    global policy, frames, idle_origin, idle_count, rescanned
    idle_origin, idle_count, rescanned = None, 0, False
    policy = make_demo_policy("freedrag", hw_speed=speed, dual_quota_two_boxes=dual)
    policy.reset()
    frames = {
        f"observation.images.{name}": np.zeros((256, 256, 3), np.uint8)
        for name in ("front", "left_wrist", "right_wrist")
    }


def set_arm(speed):
    policy.set_hw_speed(speed)


def observe():
    values = np.asarray(bridge.observation().to_py(), dtype=np.float64)
    return {
        "observation.state": values[:16].astype(np.float32),
        "observation.velocity": values[16:32].astype(np.float32),
        "observation.eef_pose": values[32:46].astype(np.float32),
        "observation.force": values[46:64].astype(np.float32),
        "time": float(values[64]),
        "safety_stop": False,
    }


def wants_images():
    return policy_needs_vision_cameras(policy, observe())


def act(front, left):
    for name, source in (("front", front), ("left_wrist", left)):
        if source is not None:
            frames["observation.images." + name] = (
                np.frombuffer(source.to_py(), np.uint8).reshape(256, 256, 3).copy()
            )
    obs = observe()
    if not rescanned:
        _check_stalled_survey(obs, front is not None)
    action = policy.act({**obs, **frames})
    return np.ascontiguousarray(action, dtype=np.float64)


def _check_stalled_survey(obs, fresh):
    """One fresh wrist survey after a prolonged open-hand observation stall."""
    global idle_origin, idle_count, rescanned
    pose = obs["observation.eef_pose"][:3]
    survey = policy._survey
    if (not fresh or pose[2] < .82 or obs["observation.state"][7] < .85
            or survey.view or policy._rolling or policy._bracing or edit_phase() != 0):
        idle_count = 0
        return
    if not idle_count or np.max(np.abs(pose - idle_origin)) > .001:
        idle_origin, idle_count = pose.copy(), 1
        return
    idle_count += 1
    if idle_count != 80 or not survey._can_start_view(policy):
        return
    # Keep the target ledger, failed grasp locations and source/frame calibration.
    # Only restart the viewpoint search. Use no scene metadata or score.
    rescanned = True
    survey.checked = 0
    survey.visited.clear()
    survey.visited_ver.clear()
    survey._refresh_survey_flags()
    survey._force_survey = True
    survey.cooldown = 0
    print('New wrist survey after idle observation', round(float(obs["time"]), 2), flush=True)


def solve(q, ranges):
    initial = np.asarray(q.to_py(), dtype=float)
    limits = np.asarray(ranges.to_py(), dtype=float).reshape(7, 2)
    lo, hi = limits[:, 0] + 1e-4, limits[:, 1] - 1e-4

    def residual(x):
        return np.asarray(bridge.residual(*x.tolist()).to_py(), dtype=float)

    return least_squares(
        residual,
        np.clip(initial, lo, hi),
        bounds=(lo, hi),
        max_nfev=35,
        ftol=1e-4,
        xtol=1e-4,
        gtol=1e-4,
    ).x


def edit_phase():
    """Report action phase to the simulator, never the other way around."""
    motion = getattr(policy, "_motion_cache", None)
    phase = int(motion.phase_idx if motion is not None and motion.valid
                else policy.state["phase"][0].argmax().item())
    inspection = getattr(policy, "_tray_check", None)
    if phase == 0 and inspection and not inspection["done"]:
        return -1
    return phase


def observe_edit(before, after):
    from demo.live_tracking import observe_change
    state = policy.state
    if (float(state["initial_target_known"][0, 0]) > .5 or
            float(state["calibration_locked"][0, 0]) > .5):
        def image(source):
            return np.frombuffer(source.to_py(), np.uint8).reshape(256, 256, 3).copy()
        observe_change(policy, image(before), image(after))
    else:
        policy._init_frame_cache = policy._init_front_cache = policy._tray_check = None
        policy._fast_vision.reset_caches()
        policy._cached_src_x = policy._cached_src_y = None


def space_inventory(payload):
    """Run the native editor's 3-D spacing solver on a copy, outside the policy."""
    import json
    from types import SimpleNamespace
    from demo.source_spacing import resolve_env_source_spacing

    args = json.loads(payload)
    positions = np.asarray(args['poses'], dtype=np.float64)
    n = len(positions)
    writes = []

    def write(i, pos, quat):
        writes.append((int(i), (*pos, *quat)))

    model = SimpleNamespace(body_pos=np.array([[0., args['y'], 0.]]), jnt_qposadr=np.arange(n)*7)
    env = SimpleNamespace(
        model=model, data=SimpleNamespace(qpos=positions.ravel()),
        _cookie_joints=range(n), _source_columns=lambda: args['columns'],
        _source_bin_body=0, _active=args['source'], _cookie_inside_source=lambda i: True,
        set_cookie_pose=write, COOKIE_HALF_SIZE=args['half'], SOURCE_FLOOR_TOP_Z=.756,
    )
    report = resolve_env_source_spacing(
        env, spec=SimpleNamespace(**args['hints']), columns_to_check=args['check'],
        focus_slots=args['focus'], pinned_ids=args['held'],
    )
    return json.dumps([report['infeasible_columns'], writes])


def check_pose(home, ranges):
    """Designer only. Use the course absolute IK tolerances and deterministic restarts."""
    limits = np.array(ranges.to_py()).reshape(7, 2)
    lo, hi = limits[:, 0], limits[:, 1]
    initial = np.array(home.to_py())
    random = np.random.default_rng(0xA3C01)
    seeds = [initial, (lo + hi) / 2, *random.uniform(lo, hi, (4, 7))]
    best = np.inf
    ok = False
    for seed in seeds:
        start_q = np.clip(seed, lo + .001, hi - .001)

        def residual(x):
            r = np.asarray(bridge.residual(*x.tolist()).to_py())
            return np.concatenate((r[:6], .001 * (x - start_q)))

        result = least_squares(residual, start_q, bounds=(lo + .0001, hi - .0001),
                               max_nfev=150, ftol=1e-4, xtol=1e-4, gtol=1e-4)
        err = np.linalg.norm(result.fun[:3])
        angle = np.linalg.norm(result.fun[3:6]) / .12
        if err <= .0008 and angle <= .015:
            return True
        if err + .12 * angle < best:
            best = err + .12 * angle
            ok = err <= .0018 and angle <= np.deg2rad(2)
    return bool(ok)


def scene_settings(profile, seed):
    """Sample once per reset, in the course AppearanceRandomizer draw order."""
    import json
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7302]))
    radius, wrist, angle, hand, fov, light = {
        'basic': (0., 0., 0., 0., 0., 0.),
        'medium': (.004, .002, 0., 0., 1., .1),
        'advanced': (.009, .003, 2., 1., 2., .2),
    }[profile]
    cams = []
    for r, a in [(radius, angle), (wrist, hand), (wrist, hand)]:
        pos = rng.uniform(-r, r, 3)
        v = np.deg2rad(rng.uniform(-a, a, 3))
        t = np.linalg.norm(v)
        q = np.r_[np.cos(t/2), v/t*np.sin(t/2)] if t else None
        cams.append([pos.tolist(), q.tolist() if t else None, rng.uniform(-fov, fov)])
    power = np.array([.9, .45], np.float32) * rng.uniform(1-light, 1+light, 2)
    color = ['golden', 'cocoa', 'matcha', 'berry'][rng.integers(4)] if angle else None
    return json.dumps([cams, power.clip(0, 1).astype(np.float32).tolist(), color])


def source_offsets(payload):
    """Re-sample a changed seed without carrying over a previous tray's pose."""
    import json
    seed, noise, layout, nominal, half = json.loads(payload)
    if not noise:
        return json.dumps([[0., 0., 0.]] * len(nominal))
    rng = np.random.default_rng(seed)
    hx, hy = half[:2]
    clearance = .003 if layout == 'wide' else .0001
    taken, offsets = [], []
    for x, y in nominal:
        for _ in range(100):
            dx, dy = rng.uniform(-.0003, .0003, 2)
            a = float(rng.uniform(-.015, .015))
            c, s = math.cos(a), math.sin(a)
            rx, ry = hx*c + hy*abs(s), hy*c + hx*abs(s)
            # The minimum row pitch exceeds the widest perturbed Y span.
            if all((abs(x+dx-ox) >= rx+width+clearance if x != col else
                    abs(y+dy-oy) >= ry+height+.0001)
                   for col, ox, oy, width, height in taken):
                taken.append((x, x+dx, y+dy, rx, ry))
                offsets.append((dx, dy, a))
                break
        else:
            raise ValueError('Could not separate the source columns. Try a different seed.')
    return json.dumps(offsets)
