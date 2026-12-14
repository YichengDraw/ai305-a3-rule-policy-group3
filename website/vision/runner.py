"""Web adapter. The policy receives only RGB, joint observations, forces and time."""

import numpy as np
from scipy.optimize import least_squares
from js import bridge
from demo.demo_policy import make_demo_policy, policy_needs_vision_cameras


def start(speed, dual):
    global policy, frames
    policy = make_demo_policy("freedrag", hw_speed=speed, dual_quota_two_boxes=dual)
    policy.reset()
    frames = {
        f"observation.images.{name}": np.zeros((256, 256, 3), np.uint8)
        for name in ("front", "left_wrist", "right_wrist")
    }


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
    action = policy.act({**observe(), **frames})
    return np.ascontiguousarray(action, dtype=np.float64)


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
