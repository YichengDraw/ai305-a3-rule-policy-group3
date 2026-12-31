"""Native Studio policy with automatic, per-episode rule recovery."""
from __future__ import annotations

import os
from dataclasses import replace

import cv2
import numpy as np

from .demo_policy import DemoFreeDragV27Policy, make_demo_policy, policy_needs_vision_cameras
from .coding_agent import mode as coding_mode
from .plugin_hooks import bind, task_workload
from .recovery_agent import AdaptiveRules, Evidence
from .recovery_vision import FRONT
from .rule_process import RuleProcess
from .task_program import Revision, migrate


class RecoveryPolicy:
    """One public controller with a replaceable task implementation per episode."""

    _local = frozenset(("_core", "_constructor", "_revision", "_failure", "requirement", "agent"))

    def __init__(self, *args, requirement=None, **kwargs):
        self.requirement = os.getenv("A3_REQUIREMENT", "") if requirement is None else requirement
        self._constructor = (args, kwargs)
        self._revision = None
        self._core = DemoFreeDragV27Policy(*args, **kwargs)
        self._start_episode()
        self._bind(self._core)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_core"), name)

    def __setattr__(self, name, value):
        if name in self._local:
            object.__setattr__(self, name, value)
        else:
            setattr(self._core, name, value)

    def _start_episode(self):
        self._failure = None
        self.agent = AdaptiveRules()
        self.agent.code.set_requirement(self.requirement)
        self.agent.code.configure = self._configure
        self.agent.code.preload = self._preload
        self.agent.code.workload = self._workload

    def _preload(self, packages, directory, context):
        """Build unbound code off the control thread. No observation or live ledger is read."""
        trial = RuleProcess(directory, context)
        try:
            if trial.program:
                revision = Revision.prepare([*packages, (directory, trial.spec)])
                trial.prepared_revision = revision
                args, kwargs = self._constructor
                trial.prepared_core = revision.policy_type(*args, **dict(kwargs, hw_speed=context["speed"]))
            return trial
        except BaseException:
            trial.close()
            raise

    def _workload(self):
        custom = getattr(self._core, "task_workload", None)
        if custom is not None:
            return custom()
        fn = self._revision.hooks().task_workload if self._revision else task_workload
        return fn(self._core)

    def _bind(self, core, revision=None):
        core.agent = self.agent
        failure = core._record_source_failure
        def record(*args, **kwargs):
            kind = failure(*args, **kwargs)
            if kind:
                # The failure handler may replace this very controller. Finish its step first.
                self._failure = kind
            return kind
        core._record_source_failure = record
        (revision.hooks().bind if revision else bind)(core)

    def _configure(self, programs, *, initial=False):
        packages = [(p.directory, p.spec) for p in programs if p and p.program]
        if tuple(d for d, _ in packages) == (self._revision.key if self._revision else ()):
            return
        prepared = programs[-1] if programs else None
        revision = getattr(prepared, "prepared_revision", None)
        warm = None
        if revision is not None and revision.key == tuple(d for d, _ in packages):
            warm = prepared.prepared_core
            prepared.prepared_core = prepared.prepared_revision = None
        else:
            revision = Revision.prepare(packages)
        cls = revision.policy_type if revision else DemoFreeDragV27Policy
        old, prior = self._core, self._revision
        args, kwargs = self._constructor
        try:
            new = warm if warm is not None else cls(*args, **dict(kwargs, hw_speed=old._hw_speed))
            if warm is not None and new._hw_speed != old._hw_speed:
                new.set_hw_speed(old._hw_speed)
            self._bind(new, revision)
            if not initial:
                migrate(old, new)
        except Exception:
            if warm is not None:
                warm.close()
            if revision:
                revision.close()
            raise
        self._core, self._revision = new, revision
        old.close()
        if prior:
            prior.close()

    def reset(self, context=None):
        self.agent.code.close()
        if self._revision:
            self._configure((), initial=True)
        self._core.reset(context)
        self._start_episode()
        self._core.agent = self.agent

    def close(self):
        self.agent.code.close()
        self._core.close()
        if self._revision:
            self._revision.close()
            self._revision = None

    def observe_edit(self, before, after):
        """An editor gesture is visible through the two RGB frames only."""
        self.agent.code.wrist_history = None
        if before is None:
            self._init_frame_cache = self._init_front_cache = None
            self._tray_check = None
            self._fast_vision.reset_caches()
            self._cached_src_x = self._cached_src_y = None
            return
        from .live_tracking import observe_change
        code = self.agent.code
        if code.vision or code.motion:
            mc = self._motion_cache
            phase = mc.phase_idx if mc.valid else int(self.state["phase"][0].argmax())
            before = code.apply_view({FRONT: before}, phase)[FRONT]
            after = code.apply_view({FRONT: after}, phase)[FRONT]
        observe_change(self._core, before, after)

    def _requirements(self, evidence, *, proposed=False):
        code = self.agent.code
        constraints = code.requirement["constraints"]
        minimum = max(constraints["min_targets"],
                      2 if self._constructor[1].get("enable_dual_quota_two_boxes") else 0)
        trial = code.trial if proposed else None
        planner = trial and trial.program and callable(getattr(self._core, "task_progress", None))
        return replace(evidence, min_targets=minimum,
                       needs_plan=bool(constraints["new_plan"] and not planner))

    def _repair(self, obs, before, baseline):
        code = self.agent.code
        before = self._requirements(before)
        def adapt():
            return self.agent.recover(obs, before, baseline, self._replay)
        if coding_mode() in ("1", "reuse"):
            result = code.repair_vision(obs, before, self._replay, self._hw_speed, adapt=adapt)
        elif before.needs_plan:
            result = None
        else:
            return adapt()
        if result is None and before.needs_plan:
            self.agent.note("task mismatch", "no verified planner for the requested goal")
            self._core.finished = True
            return np.zeros(14, dtype=float)
        return baseline if result is None else result

    def _replay(self, obs):
        # Deliberately reset only the base controller, preserving the agent's trials.
        self._core.reset()
        self.agent.code.observed_stock = None
        self.agent.code.observed_inventory = None
        action = self._core.act(obs)
        command = getattr(self._core, "task_command", None)
        if command:
            action = np.asarray(command(action, obs, 0, self._core._hw_speed), dtype=float)
        custom = getattr(self._core, "task_observation", None)
        if self.agent.code.goal.required and not callable(getattr(self._core, "task_progress", None)):
            raise ValueError("A new task requires task_progress(self, observation) with observed constraints")
        evidence = Evidence(**custom()) if custom else Evidence.read(self._init_frame_cache)
        if self.agent.code.observed_stock is not None:
            evidence = replace(evidence, occupied=self.agent.code.observed_stock)
        return action, self._requirements(evidence, proposed=True)

    def act(self, observation, task=""):
        agent = self.agent
        agent.calls += 1
        if agent.calls == 1:
            agent.code.budget.begin()
        mc = self._core._motion_cache
        custom_phase = getattr(self._core, "task_phase", None) if self._revision else None
        phase = custom_phase() if custom_phase else (
            mc.phase_idx if mc.valid else int(self._core.state["phase"][0].argmax()))
        agent.code.phase = int(phase)
        stopped = bool(observation.get("safety_stop", False))
        if not stopped and (agent.code.future or agent.code.ready):
            agent.code.selection_barrier(phase, observation)
            agent.code.poll(phase)
        if agent.code.record and phase in (1, 2, 3, 4, 5):
            # The planner can try multiple candidates. Only report the selected one.
            count = getattr(mc, "count", None) if mc.valid else self._core.state.get("count")
            if count is not None and (count.numel() if hasattr(count, "numel") else np.size(count)) == 1:
                agent.code.selected_count = float(count.item() if hasattr(count, "item") else count)
        obs = camera_input = observation
        if self._revision and stopped:
            return np.zeros(14, dtype=np.float64)
        if (not stopped and (agent.code.vision or agent.code.motion)
                and (any(k.startswith("observation.images.") for k in obs) if self._revision
                     else policy_needs_vision_cameras(self._core, obs))):
            obs = agent.code.apply_view(obs, phase)
        if (not stopped and not self._revision and (agent.vision or not agent.code.vision)
                and phase in (0, 12, 14) and FRONT in obs
                and agent.calls >= agent.next_check and self.state["initial_target_known"].item() > .5
                and self.state["source_geometry_known"].item() > .5 and np.any(obs[FRONT])):
            valid = self.state["target_geometry_valid"][0] > .5
            boxes = self.state["target_geometry"].reshape(-1, 7)[valid].tolist()
            obs = agent.check_view(observation, obs, self.state["source_xy"][0].tolist(), boxes)
        try:
            if agent.code.goal.required and self._revision and not stopped:
                measure = getattr(self._core, "task_progress", None)
                agent.code.goal.update(measure(obs) if measure else None)
            action = self._core.act(obs, task)
            if self._revision is not None:
                action = np.asarray(action, dtype=float)
                custom_command = getattr(self._core, "task_command", None)
                if custom_command:
                    action = np.asarray(custom_command(action, obs, phase, self._hw_speed), dtype=float)
                if action.shape != (14,) or not np.isfinite(action).all() or np.abs(action).max() > 1:
                    raise ValueError("task plugin emitted an invalid action")
        except Exception as exc:
            if (not self._revision and not stopped and agent.calls == 1 and FRONT in obs
                    and isinstance(exc, (cv2.error, FloatingPointError))):
                agent.note("initial vision", "CV exception", error=type(exc).__name__)
                action = self._repair(obs, Evidence(), None)
                if action is None:
                    raise
                return action
            # Atomically withdraw the changed program. No second action is
            # computed on this frame. Retry from the next observation.
            if not self._revision or stopped:
                raise
            bad = agent.code.motion if agent.code.motion and agent.code.motion.program else agent.code.vision
            if bad is None:
                raise
            agent.code.discard(bad, exc)
            return np.zeros(14, dtype=np.float64)
        if self._failure:
            kind, self._failure = self._failure, None
            agent.missed(kind)
        if stopped or (self._core.finished and not (agent.calls == 1 and agent.code.goal.required)):
            return action

        if agent.calls == 1 and phase == 0 and FRONT in obs:
            evidence = self._requirements(Evidence.read(self._init_frame_cache))
            if evidence.faults():
                action = self._repair(obs, evidence, action)
        custom_batches = getattr(self._core, "task_batches", None) if self._revision else None
        if custom_batches:
            agent.placed(int(custom_batches()))
        elif phase == 12:
            agent.placed(int(self.state["batches"][0, 0]))
        speed = self._core._hw_speed
        base = (action if self._revision and hasattr(self._core, "task_command")
                else agent.command(action, obs, phase, speed))
        return agent.code.command(camera_input, base, phase, speed, agent.batches)


def make_agent_policy(mode="freedrag", *, dual_quota_two_boxes=False, hw_speed=1.0, requirement=None):
    if mode == "frozen" or os.environ.get("A3_RECOVERY_AGENT") == "0":
        return make_demo_policy(mode, dual_quota_two_boxes=dual_quota_two_boxes, hw_speed=hw_speed)
    if coding_mode() in ("1", "reuse"):
        from .policy_process import PolicyProcess
        return PolicyProcess(dual_quota_two_boxes=dual_quota_two_boxes, hw_speed=hw_speed,
                             requirement=os.getenv("A3_REQUIREMENT", "") if requirement is None else requirement)
    return RecoveryPolicy(enable_dual_quota_two_boxes=dual_quota_two_boxes, hw_speed=hw_speed,
                          requirement=requirement)
