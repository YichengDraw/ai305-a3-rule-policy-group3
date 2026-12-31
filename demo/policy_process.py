"""Studio-side adapter. No policy program, plugin or Python object is loaded from the worker."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np

from .public_contract import CAMERAS, IMAGES, PUBLIC, SENSORS, worker_env


def pack_observation(obs, keys=PUBLIC):
    """Serialize only public numeric values, never a dict subclass or Python object graph."""
    fields, buffers = [], []
    for key in keys:
        if key not in obs:
            continue
        value = np.asarray(obs[key])
        if value.dtype.kind not in "buif":
            raise ValueError(f"expected numeric observation {key}")
        # MuJoCo supplies blank images when lazy rendering skips these cameras.
        blank = key in IMAGES and not np.any(value)
        fields.append((key, value.dtype.str, value.shape, blank))
        if not blank:
            buffers.append(value.tobytes())
    return fields, buffers


def read_observation(stream, fields):
    obs = {}
    for key, dtype, shape, blank in fields:
        t = np.dtype(dtype)
        if key not in PUBLIC or t.kind not in "buif":
            raise ValueError("unsupported control input")
        if blank:
            value = np.zeros(shape, dtype=t)
        else:
            n = int(np.prod(shape, dtype=np.int64)) * t.itemsize
            value = np.frombuffer(stream.read(n), dtype=t).reshape(shape).copy()
        obs[key] = value if shape else value.item()
    return obs


class _Episode:
    """Keep model progress, explicit requirements and terminal publication APIs."""
    def __init__(self, controller):
        self._controller = controller
        self.progress = None
        self.budget = SimpleNamespace(begin=self._begin)
        self.code = self

    def _begin(self, start=None):
        self._controller._request("begin", start=None if start is None else float(start))

    def set_requirement(self, text):
        self._controller._request("requirement", text=str(text))

    def finish(self, success):
        self._controller._status["agent"] = self._controller._request("finish", success=bool(success))

    def report(self):
        return self._controller._status["agent"]

    def goal_status(self):
        return self.report().get("coding", {}).get("goal", {})


class PolicyProcess:
    """One persistent adaptive controller, in a fresh interpreter with no simulator."""
    requires_cameras = True
    action_mode = "cartesian_delta"

    def __init__(self, *, dual_quota_two_boxes=False, hw_speed=1., requirement=""):
        self.agent = _Episode(self)
        self._lock = threading.RLock()
        self._status = {}
        script = Path(__file__).resolve().with_name("policy_worker.py")
        self._proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", str(script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=worker_env(), cwd=script.parent.parent,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            self._request("init", dual=bool(dual_quota_two_boxes), speed=float(hw_speed),
                          requirement=str(requirement or ""))
        except BaseException:
            self.close()
            raise

    def _request(self, op, obs=None, keys=PUBLIC, **args):
        with self._lock:
            p = self._proc
            if p is None or p.poll() is not None:
                raise RuntimeError("controller process is not running")
            fields, parts = pack_observation(obs, keys) if obs is not None else ([], [])
            header = json.dumps(dict(op=op, fields=fields, **args), allow_nan=False).encode()
            p.stdin.write(header + b"\n")
            for part in parts:
                p.stdin.write(part)
            p.stdin.flush()
            while True:
                line = p.stdout.readline(4_000_000)
                if not line or not line.endswith(b"\n"):
                    raise RuntimeError("invalid response from controller process")
                response = json.loads(line)
                if "progress" not in response:
                    break
                if self.agent.progress:
                    self.agent.progress(response["progress"])
            if "error" in response:
                raise RuntimeError(response["error"])
            if "status" in response:
                self._update(response["status"])
            return response.get("value")

    def _update(self, status):
        # Outbound HUD diagnostics for Studio, never fed back as observations.
        self._status = status
        self.finished = bool(status["finished"])
        self._motion_cache = SimpleNamespace(**status["motion"])
        self._tray_check = status["tray"]
        self._bracing = status["brace"]
        self._grasp_reading = status["reading"]
        self._survey = SimpleNamespace(view=status["view"])
        self._state = None

    @property
    def state(self):
        if self._state is None:
            import torch
            self._state = {k: torch.as_tensor(v) for k, v in self._status["state"].items()}
        return self._state

    def task_telemetry(self):
        return dict(self._status["telemetry"])

    def task_cameras(self, observation=None):
        keys = PUBLIC if self._status.get("custom_cameras") else SENSORS
        requested = self._request("cameras", observation, keys)
        return set(requested).intersection(CAMERAS)

    def observe_edit(self, before, after):
        if before is None:
            self._request("clear_view")
        else:
            self._request("edit", {IMAGES[0]: np.stack((before, after))}, (IMAGES[0],))

    def set_hw_speed(self, speed):
        self._request("speed", speed=float(speed))

    def reset(self, context=None):
        # Never forward the simulator's reset context (task id, seed, profile, etc.).
        self._request("reset")

    def act(self, observation, task=""):
        action = np.asarray(self._request("act", observation, task=str(task)), dtype=np.float64)
        if action.shape != (14,) or not np.isfinite(action).all() or np.abs(action).max() > 1:
            raise ValueError("expected 14 finite actuator commands in [-1,1]")
        if bool(observation.get("safety_stop", False)):
            return np.zeros(14, dtype=np.float64)
        return action

    def close(self):
        with self._lock:
            p, self._proc = self._proc, None
            if p is None:
                return
            try:
                p.stdin.close()
                p.wait(timeout=6)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()
                p.wait(timeout=3)
            finally:
                p.stdout.close()
