"""Apply coding-agent edits to the running controller and learn from execution."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import asdict
from functools import partial
import time

import cv2
import numpy as np

from .agent_brief import profile_summary
from .attempt_feedback import AttemptFeedback
from .experience import remember_failure
from .task_goal import GoalProgress
from .background_edit import Edit
from .coding_agent import CodexEpisode, CodingJob, ModelConnectionError, has_motion_rules, mode, palette, saved, signature
from .episode_budget import EpisodeBudget
from .execution_feedback import compare_inventory, summarize
from .plugin_catalog import compose, describe
from .plugin_spec import lifetime, load_spec
from .rule_process import RuleProcess
from .rule_worker import IMAGES
from .rua_monitor import SceneMonitor, encode_sheet


def verify_vision(program, obs, before, replay, inventory=lambda: None):
    """Leave the original exposure loaded last so the real action matches this instant."""
    results, views = [], []
    for exposure in (.94, 1.0):
        frame = dict(obs)
        if exposure != 1.0:
            for key in IMAGES:
                frame[key] = (obs[key] * exposure).astype(np.uint8)
        adapted = program.transform(frame)
        action, result = replay(adapted)
        if not result.improves(before):
            raise ValueError(f"Controller rejected exposure {exposure}: {result}")
        if action.shape != (14,) or not np.isfinite(action).all() or np.abs(action).max() > 1:
            raise ValueError("invalid controller action")
        results.append(result)
        views.append(inventory())
    a, b = results
    if (len(a.targets) != len(b.targets) or np.linalg.norm(np.subtract(a.source, b.source)) > .012
            or any(min(np.linalg.norm(np.subtract(u, v)) for u in b.targets) > .012 for v in a.targets)):
        raise ValueError(f"Unstable poses under brightness change: {results}")
    observations = [asdict(r) for r in results]
    return action, dict(exposures=[.94, 1.], observations=observations,
                        inventory=compare_inventory(views, observations))


class CodingLoop:
    def __init__(self, note):
        self.note = note
        self.vision = self.motion = self.pending = None
        self.elapsed = 0.
        self.budget = EpisodeBudget()
        self.session = CodexEpisode()
        self.monitor = SceneMonitor(mode() == "1")
        if mode() not in ("1", "reuse"):
            self.monitor.mode = "off"
        self.rules = deque(maxlen=8)
        self.rule_trial = False
        self.in_phase = self.since_progress = self.returned = self.pace_warnings = 0
        self.contact_failures = 0
        self.phase_steps = 0
        self.phase_origin = None
        self.jaw_origin = None
        self.dispute_step = -1
        self.disputes = set()
        self.prior_disputes = set()
        self.stock_conflict = {}
        self.inventory_signal = False
        self.verify_mismatch = 0
        self.release_tick = -1
        self.release_evidence = {}
        self.verifier_started = None
        self.release_review_until = 0.
        self.last_issue = None
        self.configure = None
        self.preload = None
        self.workload = None
        self.pace_reviewed = False
        self.pool = None
        self.future = self.working = self.queued = self.ready = None
        self.background_seconds = 0.
        self.analysis_notes = ""
        self.ended = False
        self.ticks = 0
        self.applied_in_episode = set()
        self.stage_origins = {}
        self.previous_evidence = (set(), {}, {})
        self.status = "ready" if mode() == "1" else "offline"
        self.progress = None
        self.version = None
        self.vision_version = None
        self.vision_trial = None
        self.previous_motion = None
        self.previous_job = None
        self.last_attempt = None
        self.trial_attempt = None
        self.waiting_stage = None
        self.refresh_approach = False
        self.refreshed_step = -1
        self.failed_motion = None
        self.excluded = set()
        self.history = deque(maxlen=10)
        self.reviews = {}
        self.feedback = ""
        self.retry = None
        self.attempt = 0
        self.last_phase = None
        self.interrupted = 0
        self.replans = 0
        self.confirmed = 0
        self.frames = {}
        self.adapted_frames = {}
        self.sample = None
        self.trace = deque(maxlen=24)
        self.transitions = deque(maxlen=16)
        self.verify_steps = 0
        self.phase = 0
        self.record = mode() == "1"
        self.track_stock = self.record or (mode() == "reuse" and has_motion_rules())
        self.samples = {}
        self.observed_stock = None
        self.observed_inventory = None
        self.wrist_history = None
        self.trial = None
        self.attempts = AttemptFeedback()
        self.selected_count = None
        self.stage_effects = {}
        self.release_misses = 0
        self.pace_sample = None
        self.waited_for = None
        self.selection_wait_s = 0.
        self.set_requirement("")

    def set_requirement(self, text):
        if text.strip() == getattr(self, "description", None):
            return
        self.description = text.strip()
        self.wrist_history = None
        self.monitor.progressed()
        self.clear_disputes()
        self.requirement = describe(self.description)
        self.goal = GoalProgress(self.requirement["constraints"])

    def rule(self, reason, decision):
        self.rules.append(dict(step=max(1, self.ticks), reason=reason, decision=decision))

    def incident(self, context):
        context.update(control_step=max(1, self.ticks), rule_attempts=list(self.rules))
        context["goal_progress"] = self.goal.report()
        context["diagnosis"] = self.attempts.diagnose(context.get("reason"), context.get("workload", {}))
        context["stage_effects"] = deepcopy(self.stage_effects)
        if context.get("kind") == "motion":
            context["trigger"] = dict(
                phase_steps=self.phase_steps, stationary_steps=self.in_phase,
                steps_since_progress=self.since_progress, contact_failures=self.contact_failures,
                recoveries=self.returned, rejected_approaches=self.replans,
                interrupted_placements=self.interrupted, verify_steps=self.verify_steps,
                pace_warnings=self.pace_warnings, repeated_alerts=self.monitor.streak)
            if context["reason"] == "inventory conflict":
                context["trigger"]["inventory"] = self.stock_conflict.copy()
            if context["reason"] == "placement not confirmed":
                context["trigger"]["release"] = dict(self.release_evidence, repeated=self.verify_mismatch)
        elif context.get("kind") == "vision":
            context["trigger"] = {k: context[k] for k in ("targets", "expected_targets", "occupied")}
        rows = tuple(self.monitor.rows)
        if len(rows) >= 2:
            context["monitor"] = dict(review=self.monitor.latest,
                                      readings=[r for r, _ in rows])
            # Keep incident images and telemetry aligned, even during a slow inspection.
            return partial(encode_sheet, rows)

    def provider(self, stage):
        for plugin in (self.trial, self.vision, self.motion):
            if plugin and stage in plugin.stages:
                plugin.context["phase"] = self.phase
                return plugin
        return None

    def discard(self, plugin, exc):
        if self.vision is plugin:
            if plugin.program and self.configure:
                self.configure((), initial=self.ticks == 0)
            plugin.close()
            self.vision = None
            self.vision_trial = None
        elif self.motion is plugin:
            self.missed("plugin error")
        self.reject(exc)

    def _discard_edits(self):
        if self.future and self.working:
            edit = self.working
            self.future.add_done_callback(lambda _: edit.discard())
        if isinstance(self.ready, Edit):
            self.ready.discard()
        self.future = self.working = self.ready = self.queued = None

    def close(self):
        self.monitor.close()
        self.session.cancel.set()
        self._discard_edits()
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None
        for job in (self.pending, self.vision_trial[0] if self.vision_trial else None):
            if job:
                self.log(job, "episode ended without success")
        for program in (self.vision, self.motion, self.previous_motion):
            if program:
                program.close()
        self.vision = self.motion = self.pending = None
        self.previous_motion = self.vision_trial = None

    def log(self, job, status, **data):
        self.history.append(dict(status=status, job=job.directory.name if job else None, **data))
        if job:
            try:
                job.outcome(status, **data)
            except OSError as exc:
                self.note("logging", type(exc).__name__)

    def goal_status(self):
        return self.goal.report()

    def report(self):
        specs = [p.spec for p in (self.vision, self.motion) if p]
        return dict(status=self.status, seconds=round(self.elapsed, 2), version=self.version,
                    rua=self.session.rua.report(), monitor=self.monitor.report(),
                    rules=list(self.rules), issue=self.last_issue,
                    remaining_s=round(self.budget.remaining(), 2), review=self.reviews,
                    background_s=round(self.background_seconds, 2), selection_wait_s=round(self.selection_wait_s, 2),
                    background=("analysis" if self.working.preview else "coding") if self.working else None,
                    confirmed_batches=self.confirmed, goal=self.goal.report(), attempt=self.attempts.current,
                    mode=mode(), request=self.description, requirement=self.requirement, pipeline=compose(*specs))

    def announce(self, message):
        if self.progress:
            self.progress({"type": "coding", "stage": message})

    def _initial_options(self, obs, context, *, local=False):
        """The first frame cannot drive the arm until the controller has a usable plan."""
        self.requirement = describe(self.description, context["reason"], previous=self.requirement)
        context["requirement"] = self.requirement
        if mode() not in ("1", "reuse"):
            return
        key = signature(obs, context)
        colors = palette(obs)
        parent = None
        stored = saved(key, colors=colors, reason=context["reason"],
                       requirement=self.requirement, kind=context["kind"])
        for entry in stored:
            if entry in self.excluded:
                continue
            parent = parent or entry
            self.announce("Loading saved plugin")
            yield entry, None
            self.excluded.add(entry)
        if local:
            # The built-in adaptive rules get the original RGB before any coding turn.
            yield None, None
        if mode() != "1":
            return
        job = None
        for turn in range(2):
            window = self.budget.allocation(first_view=turn == 0)
            if not window["allowance_s"]:
                self.note(context["reason"], "time reserved for execution", **window)
                break
            if job is None:
                self.rule(context["reason"], "no remaining matching plugin")
                context.update(history=list(self.history), observed=summarize(self.samples))
                job = CodingJob(obs, context, budget=window["allowance_s"], parent=parent,
                                samples=self.samples, session=self.session, timeline=self.incident(context))
                self.note(context["reason"], "coding", job=job.directory.name, **window)
                window = self.budget.allocation(first_view=True)
                if not window["allowance_s"]:
                    return
            job.set_window(window)
            self.status = "coding"
            try:
                self.announce(f"Writing initial plugin · turn {job.turn + 1}")
                job.generate(self.feedback)
                self.reviews.update(job.spec.get("review", {}))
                yield job.directory, job
            except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                self.reject(exc, job)
                if isinstance(exc, OSError) and not isinstance(exc, TimeoutError):
                    break

    def reject(self, exc, job=None):
        self.status = "rejected"
        if isinstance(exc, ModelConnectionError):
            self.feedback = "Connection interrupted before work began. Resume from the current files."
        elif isinstance(exc, TimeoutError):
            self.feedback = f"Time limit: {exc}. Check existing work, return the revised code immediately."
        else:
            self.feedback = f"Execution failed: {str(exc)[-1000:]}. Return a corrected module."
        self.log(job, "rejected", error=self.feedback)
        self.note("coding", "rejected", error=type(exc).__name__)
        print("[Coding Agent]", self.feedback, flush=True)

    def repair_vision(self, obs, before, replay, speed, *, adapt=None):
        if not before.faults():
            return None
        started = time.monotonic()
        context = dict(kind="vision", reason="+".join(before.faults()), phase=0, speed=speed,
                       occupied=before.occupied, targets=len(before.targets), expected_targets=before.min_targets)
        self.last_issue = context["reason"]
        tried = False

        def restore():
            # CV may already have thrown on this same exposure.
            try:
                replay(obs)
            except (ValueError, ArithmeticError, RuntimeError, cv2.error):
                self.rule(context["reason"], "original view still invalid")

        try:
            for directory, job in self._initial_options(obs, context, local=adapt is not None):
                if directory is None:
                    if tried:
                        restore()
                        tried = False
                    try:
                        restored = adapt()
                    except (ValueError, ArithmeticError, RuntimeError, cv2.error) as exc:
                        self.rule(context["reason"], "built-in vision failed: " + type(exc).__name__)
                        continue
                    if self.vision is not None:
                        self.status = "adaptive rule"
                        self.feedback = ""
                        return restored
                    continue
                trial = None
                try:
                    trial = RuleProcess(directory, context)
                    tried = True
                    self.trial = trial
                    if trial.program and self.configure:
                        self.configure((trial,), initial=True)
                    if mode() == "reuse" and not trial.program:
                        # Preserve the existing offline behaviour for archived packages.
                        action, proof = verify_vision(trial, obs, before, replay,
                                                      lambda: self.observed_inventory)
                    else:
                        # One actual initial command. No exposure sweeps or test process.
                        action, observed = replay(trial.transform(obs))
                        if np.shape(action) != (14,) or not np.isfinite(action).all() or np.abs(action).max() > 1:
                            raise ValueError("invalid initial command")
                        if observed.faults():
                            raise ValueError(f"Live observation still missing {observed.faults()}: {observed}")
                        proof = dict(observations=[asdict(observed)])
                    if trial.program:
                        trial.applied.add("program")
                except Exception as exc:
                    if job is None:
                        self.rule(context["reason"], "saved plugin rejected: " + directory.name)
                    if trial:
                        trial.close()
                        if trial.program and self.configure:
                            self.configure((), initial=True)
                    self.reject(exc, job)
                    continue
                finally:
                    self.trial = None
                self.vision = trial
                self.feedback = ""
                self.reviews.update(trial.spec.get("review", {}))
                self.status = "vision trial" if job else "reused"
                if job is None:
                    self.rule(context["reason"], "saved plugin: " + directory.name)
                self.vision_trial = (job, proof) if job else None
                self.version = self.vision_version = None if job else directory.name
                self.log(job, self.status, observations=proof["observations"], version=self.version)
                self.note(context["reason"], "Python rule " + self.status, version=self.version)
                return action
        except (OSError, ValueError, RuntimeError) as exc:
            self.reject(exc)
        finally:
            self.elapsed += time.monotonic() - started
        if tried:
            restore()
        return None

    def apply_view(self, obs, phase):
        for program in (self.vision, self.motion):
            if not program or "appearance" not in program.stages:
                continue
            try:
                program.context["phase"] = phase
                obs = program.transform(obs)
                if program is self.vision and self.record:
                    for key in IMAGES:
                        if key in obs and np.any(obs[key]):
                            self.adapted_frames[key] = obs[key].copy()
            except Exception as exc:
                self.discard(program, exc)
        return obs

    def _schedule(self, edit):
        window = self.budget.allocation(
            background=True, preview=edit.preview, retry=bool(edit.retries),
            focused=edit.context["reason"] in ("inventory conflict", "placement not confirmed"))
        if not window["allowance_s"] or self.ended or self.session.cancel.is_set():
            self.note(edit.context["reason"], "time reserved for execution", **window)
            return
        if not edit.retries:
            self.release_review_until = 0.
            if (edit.context["reason"] == "placement not confirmed" and not edit.preview
                    and edit.context.get("failure_phase") == 12 and self.verify_mismatch >= 6):
                self.release_review_until = self.budget.clock() + min(32., window["allowance_s"])
        if self.analysis_notes:
            edit.context["analysis_notes"] = self.analysis_notes
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-codex")
        if self.preload:
            packages = [(self.vision.directory, deepcopy(self.vision.spec))] if (
                self.vision and self.vision.program) else []
            edit.preload = partial(self.preload, packages)
        self.working = edit
        self.future = self.pool.submit(edit.run, CodingJob, self.session, window, self.feedback)
        action = "background analysis" if edit.preview else "background coding"
        self.note(edit.context["reason"], action, **window)
        self.announce(action)

    def _install(self, directory, context, job, prepared=None):
        trial = prepared if prepared is not None else RuleProcess(directory, context)
        trial.context.update(phase=self.phase, batches=self.confirmed)
        try:
            if self.configure and (trial.program or self.motion and self.motion.program):
                self.configure((self.vision, trial))
        except Exception:
            trial.close()
            raise
        self.feedback = ""
        self.reviews.update(trial.spec.get("review", {}))
        if self.previous_motion:
            self.previous_motion.close()
        self.previous_motion = self.motion
        self.previous_job = self.pending
        self.previous_evidence = (self.applied_in_episode, self.stage_origins, self.stage_effects)
        retained = set()
        if self.motion and job and context.get("retain_stages"):
            retained = job.retained(self.motion)
        self.applied_in_episode = retained & (self.applied_in_episode | getattr(self.motion, "applied", set()))
        self.stage_origins = {stage: self.stage_origins.get(stage, context["reason"])
                              if stage in retained else context["reason"] for stage in trial.stages}
        self.motion, self.pending = trial, job
        self.stage_effects = {}
        self.waiting_stage = None
        self.verifier_started = None
        if not trial.program and trial.stages <= {"inventory", "verification"}:
            self.waiting_stage = "verification" if "verification" in trial.stages else "inventory"
        # Only a proven shortfall can invalidate a selection in flight. A new
        # stock algorithm alone is not evidence that the old selection is bad.
        stock = context.get("trigger", {}).get("inventory", {})
        self.refresh_approach = bool(
            self.phase in (1, 2) and context.get("batches") == self.confirmed
            and "inventory" in trial.stages and
            ((context["reason"] == "inventory conflict"
              and stock.get("remaining_units", 0) > (stock.get("occupied") or 0))
             or context["reason"] == "pace shortfall"))
        self.retry = None
        self.clear_disputes()
        self.in_phase = self.since_progress = self.returned = self.phase_steps = 0
        self.monitor.progressed()
        self.trial_attempt = self.attempt
        self.status = "motion trial"
        self.log(job, self.status, reason=context["reason"], control_step=self.ticks,
                 stages=sorted(trial.stages), program=bool(trial.program), batches=self.confirmed)
        self.note(context["reason"], self.status)

    def _applicable(self, edit):
        # One package may contain both a revised core and its coupled data transforms.
        # A completed batch invalidates batch-specific work, never a live algorithm.
        if edit.context["batches"] == self.confirmed:
            return True
        return lifetime(getattr(edit.job, "spec", {})) == "episode"

    def _can_install(self, spec, phase):
        if phase in (0, 13):
            return True
        # These hooks have no access to trajectory commands. Register them now
        # so their next eligible invocation does not have to wait for a batch.
        local = {"inventory", "verification"}
        if self.motion and (self.motion.program or not self.motion.stages <= local):
            return False
        stages = {p["stage"] for p in spec["plugins"]}
        return phase in range(1, 13) and not spec.get("program") and bool(stages) and stages <= local

    def poll(self, phase):
        """Consume completed work between control steps. Never wait on a running model."""
        if self.ended:
            return
        if self.future and self.future.done():
            edit, future = self.working, self.future
            self.working = self.future = None
            self.background_seconds += edit.seconds
            job = edit.job
            try:
                future.result()
                if job:
                    self.log(job, "background finished", control_step=self.ticks,
                             overlap_steps=self.ticks - edit.started_step)
                    if edit.preview and not hasattr(job, "spec"):
                        self.analysis_notes = job.notes
                        self.note("planning", "analysis ready")
                    elif edit.preview and self.queued:
                        edit.discard()
                        self.log(job, "superseded by observed failure")
                    elif self._applicable(edit):
                        self.ready = edit
                    else:
                        edit.discard()
                        self.log(job, "superseded by new placement")
            except Exception as exc:
                edit.discard()
                self.reject(exc, job)
                if (not edit.preview and not self.queued and edit.retries == 0 and
                        edit.context["batches"] == self.confirmed and not isinstance(exc, FileNotFoundError)):
                    edit.retries += 1
                    self.queued = edit
            if self.queued:
                next_edit, self.queued = self.queued, None
                if not self.ready and next_edit.context["batches"] == self.confirmed:
                    self._schedule(next_edit)
        if self.ready:
            edit = self.ready
            if not self._can_install(edit.job.spec, phase):
                if (phase in (1, 2) and edit.context.get("reason") in ("inventory conflict", "pace shortfall")
                        and edit.context["batches"] == self.confirmed and self._applicable(edit)
                        and edit.context["requirement"]["id"] == self.requirement["id"]):
                    self.refresh_approach = True
                return
            self.ready = None
            if (not self._applicable(edit) or
                    edit.context["requirement"]["id"] != self.requirement["id"] or
                    self.budget.remaining() <= 0):
                if isinstance(edit, Edit):
                    edit.discard()
                self.log(edit.job, "superseded before activation")
                return
            try:
                context = edit.context
                if context["batches"] != self.confirmed:
                    self.log(edit.job, "continuing with current ledger",
                             original_batches=context["batches"], batches=self.confirmed)
                    context = dict(context, batches=self.confirmed, phase=int(phase))
                trial = getattr(edit, "prepared", None)
                edit.prepared = None
                self._install(edit.job.directory, context, edit.job, prepared=trial)
            except Exception as exc:
                self.reject(exc, edit.job)
                self.attempt += 1
                self.retry = edit.context["reason"]

    def selection_barrier(self, phase, obs):
        """Let a repair catch up once, before a provably stale pick. Never block a loaded arm."""
        edit = self.working
        if (not edit or not self.future or self.future.done() or self.waited_for is edit
                or edit.preview or phase not in (0, 2) or self.ended):
            return
        ctx = edit.context
        if ctx["batches"] != self.confirmed or ctx["requirement"]["id"] != self.requirement["id"]:
            return
        stock = ctx.get("trigger", {}).get("inventory", {})
        invalid = phase == 2 and (
            (ctx["reason"] == "inventory conflict" and stock.get("remaining_units", 0) > (stock.get("occupied") or 0))
            or (ctx["reason"] == "pace shortfall" and ctx["workload"].get("deadline_risk")))
        retry = (phase == 0 and self.last_phase in (12, 13)
                 and ctx["reason"] in ("placement not confirmed", "pace shortfall"))
        if not (invalid or retry) or np.max(np.abs(obs["observation.force"][12:14])) >= .12:
            return
        # A bounded wait at the last planning boundary costs less than a known
        # bad pick. Model time and this wait overlap and are not added twice.
        bound = self.budget.selection_wait(invalid)
        if bound <= 0:
            return
        self.waited_for = edit
        start = self.budget.clock()
        wait([self.future], timeout=bound)
        elapsed = self.budget.clock() - start
        self.selection_wait_s += elapsed
        self.rule(ctx["reason"], f"selection boundary wait {elapsed:.2f}s")

    def _forecast(self):
        if self.workload is None:
            return {}
        try:
            estimate = self.workload()
            if not estimate:
                return {}
            left, batch = estimate
            # Until the controller initializes its ledger, zero is unknown.
            request = self.requirement.get("score_request")
            if not left and not self.confirmed and request and request["scope"] == "whole_task":
                left = request["requested"]
            if not batch:
                count = self.samples.get("grasp", {}).get("count")
                if count is not None and count.size == 1:
                    batch = count.item()
            return self.budget.forecast(int(left), int(batch))
        except (ArithmeticError, TypeError, ValueError, KeyError, RuntimeError, AttributeError):
            # Optional planner telemetry must never interrupt robot commands.
            return {}

    def _extend_inventory(self, reason):
        if self.motion and not self.motion.program and not self.waiting_stage:
            if reason == "pace shortfall" and self.confirmed and self.applied_in_episode:
                return True
        # A failed release cannot disprove a correction to source detection.
        # Keep the independently applied stage while investigating a later fault.
        return bool(self.motion and not self.motion.program and self.motion.stages == {"inventory"}
                    and not self.waiting_stage and not self.inventory_signal
                    and "inventory" in (self.motion.applied | self.applied_in_episode)
                    and reason in ("placement not confirmed", "placement interrupted", "slipped",
                                   "group_fail", "fallen_blocked", "grip loss", "arm stalled"))

    def repair_motion(self, reason, speed, batches, *, preview=False):
        if self.rule_trial and reason in ("slipped", "empty", "fallen_blocked", "group_fail", "grip loss"):
            return
        frames = dict(zip(IMAGES, self.monitor.rows[-1][1])) if self.monitor.rows else {}
        frames.update(self.frames)
        if self.sample is None or any(k not in frames for k in IMAGES):
            return
        if self.session.cancel.is_set() or self.ended or mode() not in ("1", "reuse"):
            return
        extend = self._extend_inventory(reason)
        if (self.pending and not extend) or self.ready or (self.working and not self.working.preview):
            return
        if not preview:
            if self.last_attempt == self.attempt and self.last_issue == reason:
                return
            self.last_attempt = self.attempt
            self.retry = None
            self.requirement = describe(self.description, reason, previous=self.requirement)
        obs, action, phase = self.sample
        obs = {**obs, **frames}
        context = dict(kind="motion", reason=reason, phase=int(phase), speed=speed, batches=batches,
                       failure_phase=int(self.phase), verify_steps=self.verify_steps, requirement=self.requirement,
                       phase_changes=list(self.transitions), recent_motion=list(self.trace))
        key = signature(obs, context)
        self.last_issue = reason
        if not preview:
            if reason == "inventory conflict":
                context["trigger"] = dict(inventory=self.stock_conflict.copy())
            for entry in saved(key, requirement=self.requirement, reason=reason, kind="motion"):
                if entry in self.excluded or self.motion and entry == self.motion.directory:
                    continue
                try:
                    if self.phase not in (0, 13):
                        spec = load_spec(entry, "motion")
                        if not self._can_install(spec, self.phase):
                            self.retry, self.last_attempt = reason, None
                            return
                    self._install(entry, context, None)
                    self.rule(reason, "saved plugin: " + entry.name)
                    return
                except Exception as exc:
                    self.excluded.add(entry)
                    self.rule(reason, "saved plugin rejected: " + entry.name)
                    self.reject(exc)
        self.rule(reason, "no remaining matching plugin")
        if mode() != "1":
            return
        forecast = self._forecast()
        if forecast.get("deadline_risk"):
            self.pace_reviewed = True
        context.update(history=list(self.history), previous_review=self.reviews.copy(), workload=forecast,
                       observed=summarize(self.samples),
                       release=profile_summary(self.samples.get("verification", {})))
        if reason in ("inventory conflict", "pace shortfall", "placement not confirmed"):
            context["inventory_fields"] = {
                key: [list(value.shape), str(value.dtype)]
                for key, value in self.samples.get("inventory", {}).items()}
        if extend:
            context["retain_stages"] = sorted(self.motion.stages)
        if self.failed_motion:
            context["failed_candidate"] = self.failed_motion.name
        # Camera references and stage samples are private copies, replaced on the next frame.
        # No live controller, simulator, policy object or worker crosses this boundary.
        active = [dict(self.vision.spec, version=self.vision_version)] if self.vision else []
        if self.vision:
            obs = {**obs, **self.adapted_frames}
        options = dict(action=action.copy(), samples=dict(self.samples), active=deepcopy(active),
                       parent=self.motion.directory if extend else self.failed_motion,
                       active_directory=self.vision.directory if self.vision else None,
                       retrieval_key=key, timeline=self.incident(context))
        edit = Edit(deepcopy(context), dict(obs), options, self.ticks, preview)
        if self.working:
            self.queued = edit
        else:
            self._schedule(edit)

    def observe_inventory(self, evidence):
        # Calibration may replay one frame several times. Only the final reading
        # of each distinct control step is eligible to corroborate another one.
        if self.phase != 0 or not evidence:
            return
        current = {(k, slot) for k in ("wrist_empty_conflicts", "wrist_full_conflicts")
                   for slot in evidence.get(k, [])}
        if self.dispute_step != self.ticks:
            self.prior_disputes = self.disputes if self.ticks - self.dispute_step <= 4 else set()
            self.dispute_step = self.ticks
        self.disputes = current
        repeated = self.prior_disputes & current
        self.inventory_signal = bool(repeated)
        self.stock_conflict = {}
        if not repeated:
            return
        stock = evidence.get("occupied")
        wrist = evidence.get("source_wrist_occupied", 0)
        missing = sum(k == "wrist_full_conflicts" for k, _ in repeated)
        self.stock_conflict = dict(occupied=stock, wrist_occupied=wrist, missing=missing,
                                   unexpected_empty=len(repeated)-missing, repeated=len(repeated))

    def _short_stock(self):
        """Strong cross-view contradiction plus a workload the current plan cannot cover."""
        data = self.stock_conflict
        stock, wrist = data.get("occupied"), data.get("wrist_occupied", 0)
        missing = data.get("missing", 0)
        if stock is None or missing < 3 or missing*2 <= wrist or wrist <= stock:
            return False
        try:
            demand = self.workload() if self.workload else None
            left = int(demand[0]) if demand else 0
        except (ArithmeticError, TypeError, ValueError, LookupError, RuntimeError, AttributeError):
            left = 0
        request = self.requirement.get("score_request")
        if not left and not self.confirmed and request and request["scope"] == "whole_task":
            left = request["requested"]
        data["remaining_units"] = left
        return 0 <= stock < left <= stock + missing

    def clear_disputes(self):
        self.disputes.clear()
        self.prior_disputes.clear()
        self.stock_conflict = {}
        self.inventory_signal = False
        self.dispute_step = -1

    def observe_release(self, result):
        """An observable change rejected by the verifier is diagnostic, never a confirmed delivery."""
        keys = ("confirmed", "visibility", "before_visibility", "length")
        try:
            measurements = {k: float(result[k].item()) for k in keys}
        except (KeyError, ValueError, TypeError, RuntimeError, AttributeError):
            return
        if not all(np.isfinite(v) for v in measurements.values()):
            return
        # The verifier can reject correct total span when one endpoint is off.
        # Keep the measured endpoints, including on a subsequent recovery step.
        if "bounds" in result and measurements["length"] > 0:
            bounds = result["bounds"].reshape(-1)
            if len(bounds) == 2:
                edges = [float(v.item()) for v in bounds]
                if all(np.isfinite(v) for v in edges):
                    measurements["bounds_mm"] = [round(v * 1000, 3) for v in edges]
        self.release_evidence = measurements
        self.attempts.release(measurements)
        if self.release_tick == self.ticks:
            return
        if self.release_tick != self.ticks - 1:
            self.verify_mismatch = 0
            self.release_misses = 0
        self.release_tick = self.ticks
        visible = min(measurements["visibility"], measurements["before_visibility"]) > .9
        mismatch = visible and measurements["length"] > 0 and measurements["confirmed"] < .5
        self.verify_mismatch = self.verify_mismatch + 1 if mismatch else 0
        self.release_misses = self.release_misses + 1 if visible and measurements["confirmed"] < .5 else 0

    def start_verification_trial(self):
        # Give a new verifier its own observation window. The previous
        # implementation's rejection streak is not evidence against it.
        self.verifier_started = self.ticks + 1
        self.verify_mismatch = 0
        self.release_misses = 0
        self.release_tick = -1

    def reviewing_release(self):
        """Keep observing this release while its repair is near, never extend native timeouts."""
        if self.waiting_stage == "verification":
            return True
        if not self.working or self.phase != 12 or self.budget.clock() >= self.release_review_until:
            return False
        edit = self.working
        return (edit.context["reason"] == "placement not confirmed"
                and edit.context["batches"] == self.confirmed
                and self.ticks - edit.started_step < self.verify_steps
                and self.budget.remaining() > 1.15 * (self.budget.cycle or 38.))

    def _watch(self, obs, phase, changed):
        """Progress must be measured from public feedback, never from the score."""
        self.monitor.poll(self)
        xyz = np.asarray(obs["observation.eef_pose"][:3])
        jaw = float(obs["observation.state"][7])
        if (changed or self.phase_origin is None or abs(jaw-self.jaw_origin) > .04
                or np.linalg.norm(xyz - self.phase_origin) > .008):
            self.in_phase = 0
            self.phase_origin = xyz.copy()
            self.jaw_origin = jaw
        self.in_phase += 1
        self.phase_steps = 1 if changed else self.phase_steps+1
        self.since_progress += 1
        if changed and phase == 0 and self.last_phase == 13:
            self.returned += 1
        if phase == 14:
            return
        # A single bad frame, a model opinion, or a non-empty request is insufficient.
        if (self.inventory_signal and phase in (0, 12, 13) and
                (self.returned or (phase == 0 and self.dispute_step == self.ticks-1 and self._short_stock()))):
            self.inventory_signal = False
            return "inventory conflict"
        if (not self.working and not self.ready and self.monitor.alert
                and (self.in_phase >= 40 or self.returned >= 2 or
                     (self.since_progress >= 240 and self.interrupted))):
            issue, self.monitor.alert = self.monitor.alert, None
            return issue
        if not self.working and not self.ready and (self.in_phase == 100 or self.phase_steps == 240 or self.returned >= 3 or
                (self.since_progress == 480 and (self.returned or self.interrupted or self.replans))):
            return "no progress"

    def command(self, obs, action, phase, speed, batches):
        if mode() not in ("1", "reuse") or obs.get("safety_stop", False):
            return action
        self.ticks += 1
        self.phase = int(phase)
        for k in IMAGES:
            if k in obs and np.any(obs[k]):
                self.frames[k] = obs[k].copy()
        changed = phase != self.last_phase
        if self.record:
            self.attempts.observe(phase, float(obs["observation.state"][7]),
                                  obs["observation.force"][12:14], self.ticks, self.selected_count)
            self.selected_count = None
        issue = self._watch(obs, phase, changed)
        if issue and not self.retry:
            self.failed_execution(issue)
        moving = phase in range(1, 10) and np.linalg.norm(action[:6]) > 1e-5
        if moving or changed:
            point = dict(phase=int(phase), xyz=np.asarray(obs["observation.eef_pose"][:3]).tolist(),
                         jaw=float(obs["observation.state"][7]),
                         contact=np.asarray(obs["observation.force"][12:14]).tolist(),
                         action=action[:7].tolist())
            if moving or self.sample is None:
                sample = {k: np.asarray(v).copy() for k, v in obs.items()
                          if k.startswith("observation.") and not k.startswith("observation.images.")}
                self.sample = ({**sample, **self.frames}, action.copy(), phase)
                self.trace.append(point)
            if changed:
                self.transitions.append(point)
                self.budget.phase_change(phase, self.elapsed + self.selection_wait_s)
                if phase == 1:
                    self.attempt += 1
                if phase == 0 and self.last_phase in (1, 2):
                    # A planned return to observation is not a rejected approach.
                    self.replans = 0 if self.refreshed_step == self.ticks - 1 else self.replans + 1
                    if self.replans >= 2:
                        self.failed_execution("approach rejected")
                elif phase == 3:
                    self.replans = 0
                if phase == 13 and self.last_phase in (9, 10, 11, 12):
                    self.interrupted += 1
                    reason = "placement not confirmed" if self.last_phase == 12 else "placement interrupted"
                    if (self.vision_trial or self.motion or self.interrupted >= 2 or
                            (self.last_phase == 12 and self.verify_steps >= 6 and self.vision)):
                        self.failed_execution(reason)
                self.last_phase = phase

        # Compare the selected batch with measured throughput before descent. Waiting
        # for two full trips can consume the entire remaining wall-clock budget.
        if (self.record and phase in (1, 2) and self.confirmed and not self.pace_reviewed
                and not self.working and not self.ready and not self.retry):
            estimate = self._forecast()
            pair = (estimate.get("remaining_units"), estimate.get("planned_units"))
            if estimate.get("deadline_risk") and estimate["cycles_at_current_batch"] > 1:
                self.pace_warnings = self.pace_warnings + 1 if pair == self.pace_sample else 1
                self.pace_sample = pair
                if self.pace_warnings == 3:
                    self.repair_motion("pace shortfall", speed, batches)
            else:
                self.pace_warnings = 0
        self.verify_steps = self.verify_steps + 1 if phase == 12 else 0
        trial_steps = self.verify_steps
        if self.verifier_started is not None:
            trial_steps = min(trial_steps, self.ticks - self.verifier_started + 1)
        visible_rejection = (phase == 12 and self.release_tick == self.ticks - 1 and
                             self.verify_mismatch == 6 and
                             np.max(np.abs(obs["observation.force"][12:14])) < .12)
        # No visible addition can mean an earlier loss. Only a sustained clear
        # view AND an unloaded gripper can shorten the diagnostic wait.
        no_delivery = (phase == 12 and self.release_tick == self.ticks - 1
                       and self.release_misses == 8 and self.verify_mismatch == 0
                       and np.max(np.abs(obs["observation.force"][12:14])) < .12)
        if (trial_steps == 24 or visible_rejection or no_delivery) and batches == self.confirmed:
            self.failed_execution("placement not confirmed")
            self.repair_motion("placement not confirmed", speed, batches)
        elif self.retry and (phase in (0, 13) or issue):
            self.repair_motion(self.retry, speed, batches)
        if issue == "no progress":
            self.returned = 0
        if (self.vision or self.motion) and phase in range(1, 10):
            for program in (self.vision, self.motion):
                if program and "motion" in program.stages:
                    action = self._command_plugin(program, obs, action, phase, point if moving or changed else None)
        if self.motion and self.motion.program and phase not in (0, 13):
            self.motion.applied.add("program")
        return action

    def _command_plugin(self, program, obs, action, phase, point):
        program.context["phase"] = phase
        try:
            candidate = program.control(obs, action)
            candidate[6:] = action[6:]
            if not np.allclose(candidate, action):
                program.applied.add("motion")
                if point is not None:
                    point.setdefault("nominal_action", point["action"])
                    point["action"] = candidate[:7].tolist()
            return candidate
        except Exception as exc:
            self.discard(program, exc)
            return action

    def failed_execution(self, reason):
        # A change proposed during verification may not have been invoked yet.
        # Give it a fresh selection, but never let an inert trial block later repairs.
        if self.motion and not self._extend_inventory(reason):
            if self.waiting_stage:
                return
            # A verifier can return {} on every frame. That is a live failed
            # trial, but must never count as an applied stage for publication.
            checked = reason == "placement not confirmed" and self.verifier_started is not None
            if checked or self.motion.applied or self.trial_attempt != self.attempt:
                self.missed(reason)
        elif self.last_attempt != self.attempt:
            self.log(self.vision_trial[0] if self.vision_trial else None, "unconfirmed attempt",
                     reason=reason, batches=self.confirmed, verify_steps=self.verify_steps)
            self.retry = reason

    def missed(self, reason="pickup"):
        self.attempt += 1
        if self.motion and not self._extend_inventory(reason):
            if self.waiting_stage and reason != "plugin error":
                self.log(self.pending, "previous action failed before plugin use",
                         reason=reason, waiting_stage=self.waiting_stage, control_step=self.ticks)
                return
            self.waiting_stage = None
            self.verifier_started = None
            self.excluded.add(self.motion.directory)
            self.failed_motion = self.motion.directory
            self.retry = reason
            applied = sorted(self.motion.applied)
            self.log(self.pending, "motion reverted", reason=reason, applied=applied,
                     effects=deepcopy(self.stage_effects), control_step=self.ticks,
                     batches=self.confirmed, verify_steps=self.verify_steps)
            if self.pending and hasattr(self.pending, "library"):
                try:
                    remember_failure(self.pending, reason, self.stage_effects)
                except OSError as exc:
                    self.note("experience", type(exc).__name__)
            self.feedback = (f"Live execution failed: {reason}. Applied {applied}. "
                             "Check phase_changes and observed in incident.json. Revise the failed candidate.")
            self.motion.close()
            if self.configure and (self.motion.program or self.previous_motion and self.previous_motion.program):
                self.configure((self.vision, self.previous_motion))
            self.motion, self.pending = self.previous_motion, self.previous_job
            self.previous_motion = self.previous_job = None
            self.applied_in_episode, self.stage_origins, self.stage_effects = self.previous_evidence
            self.previous_evidence = (set(), {}, {})
            self.waiting_stage = None
            self.refresh_approach = False
            self.status = "motion reverted"
            self.note(reason, self.status)
        elif self.record:
            self.log(None, "missed", reason=reason, batches=self.confirmed)

    def placed(self, batches):
        if batches <= self.confirmed:
            return
        self.confirmed = batches
        self.attempts.confirmed()
        self.monitor.progressed()
        self.returned = self.in_phase = self.since_progress = self.replans = self.phase_steps = 0
        self.contact_failures = 0
        self.clear_disputes()
        self.verify_mismatch = 0
        self.release_tick = -1
        self.release_evidence = {}
        self.verifier_started = None
        self.release_misses = self.pace_warnings = 0
        self.pace_sample = None
        self.pace_reviewed = False
        self.rule_trial = False
        self.interrupted = self.verify_steps = 0
        self.retry = self.failed_motion = None
        self.queued = None
        if self.ready and not self._applicable(self.ready):
            if isinstance(self.ready, Edit):
                self.ready.discard()
            self.ready = None
        if self.motion:
            self.applied_in_episode.update(self.motion.applied)
            self.motion.applied.clear()
        self.note("placement", "controller confirmed batch", batches=batches)

    def finish(self, success):
        """Publication is triggered only by the terminal result, never by individual batches."""
        if self.ended:
            return
        self.ended = True
        self.monitor.poll(self)
        self.monitor.close()
        self.session.cancel.set()
        self._discard_edits()
        if not success or not self.goal.satisfied:
            if success and self.goal.required:
                self.note("task mismatch", "unverified custom goal; no publication")
            return
        batches = self.confirmed
        if self.vision_trial and self.vision and self.vision.stages <= self.vision.applied:
            job, proof = self.vision_trial
            self.vision_trial = None
            try:
                evidence = dict(proof, episode_success=True, confirmed_batches=batches,
                                applied=sorted(self.vision.applied))
                self.version = self.vision_version = job.promote(evidence).name
                self.status = "saved"
                self.log(job, "vision saved", version=self.version, batches=batches)
                self.note("placement", "Python vision saved", version=self.version)
            except (OSError, ValueError) as exc:
                self.reject(exc, job)
        if self.motion:
            self.applied_in_episode.update(self.motion.applied)
            if self.pending and self.motion.stages <= self.applied_in_episode and (
                    not self.motion.program or "program" in self.applied_in_episode):
                job, self.pending = self.pending, None
                if job.active:
                    job.active[0]["version"] = self.vision_version
                try:
                    proof = dict(episode_success=True, confirmed_batches=batches, applied=sorted(self.applied_in_episode),
                                 triggers=sorted(set(self.stage_origins.values())))
                    self.version = job.promote(proof).name
                    self.status = "saved"
                    self.log(job, "motion saved", version=self.version, **proof)
                    self.note("placement", "Python motion saved", version=self.version)
                except (OSError, ValueError) as exc:
                    self.reject(exc, job)
            if self.previous_motion and not self.pending:
                self.previous_motion.close()
                self.previous_motion = None
            self.motion.applied.clear()
