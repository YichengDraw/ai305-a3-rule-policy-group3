"""Run generated Python outside Studio. Keep one warm interpreter per active rule."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

import numpy as np

from .coding_agent import CHECKER
from .plugin_spec import load_spec
from .public_contract import check_candidate, public_context, worker_env
from .rule_worker import PUBLIC, IMAGES, encode, decode


class RuleProcess:
    def __init__(self, directory, context):
        self.directory = directory
        # Diagnostics are for the editor. Avoid sending episode histories down
        # the process pipe on every control tick.
        self.context = {k: v for k, v in public_context(context).items()
                        if k not in ("observed", "history", "previous_review", "phase_changes", "monitor",
                                     "diagnosis", "stage_effects", "recent_motion", "release")}
        check_candidate(directory / "candidate")
        self.spec = load_spec(directory, context["kind"])
        self.stages = {p["stage"] for p in self.spec["plugins"]}
        self.program = self.spec.get("program", {})
        self.prepared_revision = None
        self.prepared_core = None
        self.applied = set()
        self.proc = None
        if not self.stages:
            return
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.proc = subprocess.Popen([sys.executable, "-I", "-B", "-u", str(CHECKER), "--serve", context["kind"]],
                                     cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env=dict(worker_env(), A3_CODING_AGENT="0"))
        self.ready = False
        self.has_control = False

    def _call(self, data):
        self.proc.stdin.write(json.dumps(data).encode() + b"\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline(4_000_000)
        if not line:
            raise RuntimeError("rule worker exited")
        return json.loads(line)

    def request(self, op, obs, action=None):
        keys = PUBLIC if op in ("vision", "motion") else obs
        data = {k: encode(obs[k]) for k in keys if k in obs and (op != "motion" or k not in IMAGES)}
        payload = dict(op=op, obs=data, ctx=self.context,
                       action=None if action is None else action.tolist())
        try:
            response = self.pool.submit(self._call, payload).result(timeout=.8 if self.ready else 8.)
            self.ready = True
            if "error" in response:
                raise RuntimeError(response["error"])
            self.has_control = response["has_control"]
            return response["out"]
        except Exception:
            self.close()
            raise

    def transform(self, obs):
        if "appearance" not in self.stages:
            return obs
        out = obs.copy()
        for key, encoded in self.request("vision", obs).items():
            image = decode(encoded)
            if key not in IMAGES or image.shape != obs[key].shape or image.dtype != np.uint8:
                raise ValueError("invalid camera result")
            if "appearance" not in self.applied and not np.array_equal(image, obs[key]):
                self.applied.add("appearance")
            out[key] = image
        return out

    def refine(self, stage, values):
        updates = {k: decode(v) for k, v in self.request(stage, values).items()}
        if any(not np.array_equal(v, values[k]) for k, v in updates.items()):
            self.applied.add(stage)
        return updates

    def control(self, obs, action):
        if obs.get("safety_stop", False):
            return action
        out = np.asarray(self.request("motion", obs, action), dtype=float)
        if out.shape != (14,) or not np.isfinite(out).all() or np.abs(out).max() > 1:
            raise ValueError("invalid control result")
        return out

    def close(self):
        if self.prepared_core is not None:
            self.prepared_core.close()
            self.prepared_core = None
        if self.prepared_revision is not None:
            self.prepared_revision.close()
            self.prepared_revision = None
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=2)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.proc.stdin.close()
        self.proc.stdout.close()
