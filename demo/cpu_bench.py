"""Opt-in native Studio check. Time act() alone on the live DUO inputs."""
import importlib.util
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from . import demo_policy
from .cpu_edges import _kernel


def capture_duo():
    assert _kernel() is not None, "Studio CPU projection library unavailable"
    rows, images = [], {}
    cls = demo_policy.DemoFreeDragV27Policy
    original = cls.act

    def record(policy, obs, task=""):
        snapshot = {}
        for key, value in obs.items():
            if key.startswith("observation.images."):
                if key not in images or not np.array_equal(value, images[key]):
                    images[key] = value.copy()
                snapshot[key] = images[key]
            elif isinstance(value, np.ndarray):
                snapshot[key] = value.copy()
            else:
                snapshot[key] = value
        action = original(policy, obs, task)
        rows.append((snapshot, task, np.asarray(action).copy()))
        return action

    cls.act = record

    def compare(steps):
        cls.act = original
        assert len(rows) == steps
        spec = importlib.util.spec_from_file_location(
            "demo._baseline", Path(os.environ["A3_CPU_BASELINE"]).resolve())
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
        benchmark(rows, baseline, demo_policy)

    return compare


def benchmark(rows, baseline, candidate):
    # Audit every projection in one extra pass. Exclude the audit, policy
    # construction, frame copies, simulator and UI from timed replays.
    def once(module):
        policy = module.make_demo_policy("freedrag", hw_speed=3, dual_quota_two_boxes=False)
        policy.reset()
        times = []
        for i, (obs, task, expected) in enumerate(rows):
            start = perf_counter_ns()
            action = policy.act(obs, task)
            times.append((perf_counter_ns() - start) * 1e-6)
            if not np.array_equal(action, expected):
                raise AssertionError(f"CPU action differs at step {i}")
        return np.mean(times), max(times), 1e3 * policy.forward_seconds / policy.forward_count

    os.environ["A3_AUDIT_EDGES"] = "1"
    try:
        once(candidate)
    finally:
        os.environ.pop("A3_AUDIT_EDGES")
    runs = {"old": [], "new": []}
    for order in (("old", "new"), ("new", "old"), ("old", "new")):
        for name in order:
            runs[name].append(once(baseline if name == "old" else candidate))
    for name, values in runs.items():
        mean, peak, studio = np.median(values, axis=0)
        print(f"CPU DUO {name} {len(rows)} exact actions, median {mean:.4f} ms/step, "
              f"Studio {studio:.4f} ms/step, slowest step {peak:.2f} ms, means {np.round(np.array(values)[:,0], 3)}", flush=True)
