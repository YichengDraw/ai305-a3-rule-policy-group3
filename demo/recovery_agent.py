"""Built-in adaptive rules. No coding intervention is implied by their use."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from time import perf_counter

import cv2
import numpy as np

from . import recovery_planner
from .coding_loop import CodingLoop
from .recovery_vision import FRONT, hypotheses, support


@dataclass(frozen=True)
class Evidence:
    source: tuple = ()
    targets: tuple = ()
    occupied: int = 0
    task_faults: tuple | None = None
    min_targets: int = 0
    needs_plan: bool = False

    @classmethod
    def read(cls, cache):
        if cache is None:
            return cls()
        p = cache[3]
        source = tuple(p["source_xy"][0].tolist()) if p["source_valid"].item() > .5 else ()
        targets = tuple(tuple(x[:2]) for x, v in zip(
            p["target_pose"][0].tolist(), p["target_valid"][0].tolist()) if v > .5)
        return cls(source, targets, int((p["source_occupancy"] > .5).sum().item()))

    def faults(self):
        if self.task_faults is not None:
            return list(self.task_faults)
        errors = ["task mismatch"] if self.needs_plan else []
        if not self.source or not np.isfinite(self.source).all():
            return errors + ["calibration"]
        if not self.targets or not np.isfinite(self.targets).all():
            errors.append("target")
        elif len(self.targets) < self.min_targets:
            errors.append("partial target")
        if self.occupied <= 0:
            errors.append("material")
        return errors

    def improves(self, before):
        if self.faults() or not before.faults():
            return False
        x, y = self.source
        if not (.06 < x < .28 and .20 < y < .44 and 1 <= self.occupied <= 80):
            return False
        if not all(-.16 < x < .26 and -.12 < y < .28 for x, y in self.targets):
            return False
        if before.source and np.linalg.norm(np.subtract(before.source, self.source)) > .012:
            return False
        # A new color rule must not invalidate already recognized boxes.
        return len(self.targets) >= len(before.targets) and all(
            min(np.linalg.norm(np.subtract(old, new)) for new in self.targets) < .012
            for old in before.targets)


class LocalAppearance:
    """Expose the existing offline colour estimator through the same plugin slot."""
    directory = None
    stages = frozenset(("appearance",))
    program = None
    spec = {"plugins": [{"id": "mac390.local_appearance", "stage": "appearance",
                         "module": "recovery_vision", "change": "parameter"}]}

    def __init__(self, rule):
        self.context = {}
        self.transform = rule.transform

    def close(self):
        pass


class AdaptiveRules:
    """Only the active episode owns its rules. No shared weights or simulator access."""

    def __init__(self, budget_s=12.0):
        self.budget_s = budget_s
        self.vision = None
        self.events = deque(maxlen=12)
        self.vision_ms = 0.
        self.calls = 0
        self.failures = 0
        self.motion = None
        self.motion_trials = 0
        self.batches = 0
        self.next_check = 0
        self.live_trials = 0
        self.gain = 1.
        self._samples = deque(maxlen=5)
        self._previous = None
        self._stall_attempted = False
        self.code = CodingLoop(self.note)
        self.last_failure = None
        self.lost_views = 0

    def note(self, reason, decision, **details):
        self.events.append(dict(step=self.calls, reason=reason, decision=decision, **details))

    def report(self):
        return dict(last=self.events[-1] if self.events else None, coding=self.code.report(),
                    role="rules",
                    vision=asdict(self.vision) if self.vision else None,
                    vision_ms=round(self.vision_ms, 2), motion=self.motion,
                    gain=round(self.gain, 3), history=list(self.events))

    def recover(self, obs, before, baseline_action, replay):
        """Try alternatives on the very same RGB + proprioception before emitting any action.

        replay resets the *uncommitted* initial policy. If all candidates fail,
        replay the original frame to restore its state, including calibration caches.
        """
        if not before.faults() or before.needs_plan or self.budget_s <= 0:
            return baseline_action
        started = perf_counter()
        deadline = started + self.budget_s
        faults = before.faults()
        reason = "+".join(faults)
        attempts = []

        def proposals():
            yield from hypotheses(obs[FRONT], faults)
            # A local model can inspect the failed experiments before the last trial.
            try:
                rule = recovery_planner.propose(obs, before, attempts, deadline - perf_counter())
                if rule:
                    yield rule
            except ValueError:
                self.note(reason, "planner unavailable or invalid")

        try:
            for rule in proposals():
                if len(attempts) >= 3 or perf_counter() >= deadline:
                    break
                adapted = rule.transform(obs)
                changed = np.any(adapted[FRONT] != obs[FRONT], axis=-1).mean()
                if not 0 < changed < .4:
                    continue
                attempts.append(dict(rule=asdict(rule)))
                try:
                    action, result = replay(adapted)
                except (ValueError, ArithmeticError, RuntimeError, cv2.error) as exc:
                    attempts[-1]["error"] = type(exc).__name__
                    continue
                attempts[-1]["result"] = asdict(result)
                if (result.improves(before) and action.shape == (14,)
                        and np.isfinite(action).all() and np.abs(action).max() <= 1):
                    self.vision = rule
                    self.code.vision = LocalAppearance(rule)
                    self.vision_ms += 1000 * (perf_counter() - started)
                    self.note(reason, "vision adapted", trials=len(attempts), occupied=result.occupied,
                              boxes=len(result.targets))
                    self.code.rule(reason, "built-in vision adapted")
                    return action
        except (ValueError, ArithmeticError, RuntimeError, cv2.error) as exc:
            self.note(reason, "trial failed", error=type(exc).__name__)
        if attempts:
            baseline_action = replay(obs)[0]
        self.vision_ms += 1000 * (perf_counter() - started)
        self.note(reason, "original vision", trials=len(attempts))
        self.code.rule(reason, "built-in vision exhausted")
        return baseline_action

    def check_view(self, raw, current, source, boxes):
        """At a fresh, stationary view only, re-learn colors without losing the ledger."""
        if self.calls < self.next_check or self.live_trials >= 3:
            return current
        self.next_check = self.calls + 8
        stock, rims = support(current[FRONT], source, boxes)
        faults = []
        if stock < .01:
            faults.append("material")
        if rims and min(rims) < .18:
            faults.append("target")
        if not faults:
            self.lost_views = 0
            return current
        self.live_trials += 1
        self.next_check = self.calls + 32
        started = perf_counter()
        try:
            for rule in hypotheses(raw[FRONT], faults):
                test = rule.transform(raw)
                new_stock, new_rims = support(test[FRONT], source, boxes)
                if (new_stock >= max(.02, stock - .1) and new_rims
                        and min(new_rims) >= .4 and all(
                            new >= old - .15 for old, new in zip(rims, new_rims))):
                    self.vision = rule
                    self.code.vision = LocalAppearance(rule)
                    self.lost_views = 0
                    self.code.rule("lost view", "built-in vision adapted")
                    self.note("lost " + "+".join(faults), "vision adapted")
                    return test
            self.note("lost " + "+".join(faults), "kept previous rule")
            self.lost_views += 1
            self.code.rule("lost view", "no supported view after refit")
            if self.lost_views >= 2:
                self.code.failed_execution("lost view")
            return current
        finally:
            self.vision_ms += 1000 * (perf_counter() - started)

    def missed(self, kind):
        """Try one bounded contact change per attempt, never change grip force."""
        self.last_failure = kind
        self.code.contact_failures += 1
        confirmed_plugin = bool(self.code.motion and self.code.applied_in_episode)
        self.code.missed(kind)
        self.failures += 1
        if confirmed_plugin and self.failures == 1 and self.code.retry == kind:
            # The rollback still applies. Let the restored rule take the next attempt.
            self.code.retry = None
        if self.motion:
            self.note(kind, "reverted " + self.motion)
            self.code.rule(kind, "reverted " + self.motion)
            if self.code.rule_trial:
                self.code.retry = kind
                self.failures = 0
            self.code.rule_trial = False
            self.motion = None
        elif self.failures >= 2 and self.motion_trials < 2:
            self.motion_trials += 1
            self.motion = "gentle carry" if kind == "slipped" else "slow approach"
            self.code.rule_trial = True
            # Observations from before the change cannot establish that this trial failed.
            self.code.returned = 0
            self.code.monitor.progressed()
            self.code.rule(kind, self.motion)
            self.note(kind, self.motion)
        elif self.failures >= 2:
            self.code.retry = kind

    def placed(self, batches):
        if batches <= self.batches:
            return
        self.batches = batches
        self.code.rule_trial = False
        self.lost_views = 0
        self.code.placed(batches)
        if self.motion and self.failures:
            self.note("placement", "kept " + self.motion)
        self.failures = 0

    def command(self, action, obs, phase, speed):
        """Estimate excess Cartesian response in free space. Never amplify a command."""
        xyz = np.asarray(obs["observation.eef_pose"][:3])
        if self._previous is not None:
            origin, requested = self._previous
            self._previous = None
            ratio = float((xyz - origin) @ requested / (requested @ requested))
            self._samples.append(ratio)
            if len(self._samples) == self._samples.maxlen:
                if min(self._samples) > 1.35 and self.gain == 1.:
                    self.gain = max(.5, 1 / float(np.median(self._samples)))
                    self.note("arm response", "damped travel", gain=round(self.gain, 3))
                    self._samples.clear()
                elif (not self._stall_attempted and self.gain == 1.
                      and max(abs(v) for v in self._samples) < .05):
                    # A smaller Cartesian increment may be reachable where a large
                    # IK step saturates. Revert on the next unsuccessful window.
                    self._stall_attempted = True
                    self.gain = .65
                    self.note("arm stalled", "shorter travel steps")
                    self.code.rule("arm stalled", "shorter travel steps")
                    self._samples.clear()
                elif self.gain < 1. and max(self._samples) < 1.1:
                    self.gain = 1.
                    self.note("arm response", "restored travel")
                    if self._stall_attempted and max(abs(v) for v in self._samples) < .05:
                        self.code.repair_motion("arm stalled", speed, self.batches)
                    self._samples.clear()

        travel = phase in (1, 2, 8, 11)
        scale = self.gain if travel else 1.
        if self.motion == "gentle carry" and phase in (6, 7, 8):
            scale *= .72
        if self.motion == "slow approach" and phase in (3, 4):
            scale *= .65
        if scale != 1.:
            action = action.copy()
            action[:3] *= scale

        if travel and xyz[2] > .835:
            requested = action[:3] * (.025 * speed)
            if float(requested @ requested) > .004 ** 2:
                self._previous = xyz.copy(), requested
        return action


# Compatibility with existing experiments and imports.
RecoveryAgent = AdaptiveRules
