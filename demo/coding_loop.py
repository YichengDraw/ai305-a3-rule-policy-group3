"""Apply coding-agent edits to the running controller and learn from execution."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import time

import numpy as np

from .agent_brief import profile_summary
from .background_edit import Edit
from .coding_agent import CodexEpisode, CodingJob, ModelConnectionError, mode, palette, saved, signature
from .episode_budget import EpisodeBudget
from .execution_feedback import compare_inventory, summarize
from .plugin_catalog import compose, describe
from .plugin_spec import lifetime
from .rule_process import RuleProcess
from .rule_worker import IMAGES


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
        self.configure = None
        self.workload = None
        self.pace_reviewed = False
        self.pool = None
        self.future = self.working = self.queued = self.ready = None
        self.background_seconds = 0.
        self.analysis_notes = ""
        self.preview_started = self.ended = False
        self.ticks = 0
        self.applied_in_episode = set()
        self.status = "ready" if mode() == "1" else "offline"
        self.progress = None
        self.version = None
        self.vision_version = None
        self.vision_trial = None
        self.previous_motion = None
        self.last_attempt = None
        self.trial_attempt = None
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
        self.samples = {}
        self.observed_stock = None
        self.observed_inventory = None
        self.trial = None
        self.set_requirement("")

    def set_requirement(self, text):
        if text.strip() == getattr(self, "description", None):
            return
        self.description = text.strip()
        self.requirement = describe(self.description)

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

    def close(self):
        self.session.cancel.set()
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None
        self.future = self.working = self.queued = self.ready = None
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

    def report(self):
        specs = [p.spec for p in (self.vision, self.motion) if p]
        return dict(status=self.status, seconds=round(self.elapsed, 2), version=self.version,
                    remaining_s=round(self.budget.remaining(), 2), review=self.reviews,
                    background_s=round(self.background_seconds, 2),
                    background=("analysis" if self.working.preview else "coding") if self.working else None,
                    confirmed_batches=self.confirmed,
                    mode=mode(), request=self.description, requirement=self.requirement, pipeline=compose(*specs))

    def announce(self, message):
        if self.progress:
            self.progress({"type": "coding", "stage": message})

    def _initial_options(self, obs, context):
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
            if entry in self.excluded or parent:
                continue
            parent = entry
            self.announce("Loading saved plugin")
            yield entry, None
            self.excluded.add(entry)
            break
        if mode() != "1":
            return
        job = None
        for turn in range(2):
            window = self.budget.allocation(first_view=turn == 0)
            if not window["allowance_s"]:
                self.note(context["reason"], "time reserved for execution", **window)
                break
            if job is None:
                context.update(history=list(self.history), observed=summarize(self.samples))
                job = CodingJob(obs, context, budget=window["allowance_s"], parent=parent,
                                samples=self.samples, session=self.session)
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

    def repair_vision(self, obs, before, replay, speed):
        started = time.monotonic()
        context = dict(kind="vision", reason="+".join(before.faults()), phase=0, speed=speed,
                       occupied=before.occupied, targets=len(before.targets))
        tried = False
        try:
            for directory, job in self._initial_options(obs, context):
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
            replay(obs)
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
        window = self.budget.allocation(background=True, preview=edit.preview)
        if not window["allowance_s"] or self.ended or self.session.cancel.is_set():
            self.note(edit.context["reason"], "time reserved for execution", **window)
            return
        if self.analysis_notes:
            edit.context["analysis_notes"] = self.analysis_notes
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-codex")
        self.working = edit
        self.future = self.pool.submit(edit.run, CodingJob, self.session, window, self.feedback)
        action = "background analysis" if edit.preview else "background coding"
        self.note(edit.context["reason"], action, **window)
        self.announce(action)

    def _install(self, directory, context, job):
        trial = RuleProcess(directory, context)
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
        self.motion, self.pending = trial, job
        self.applied_in_episode.clear()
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
                        self.log(job, "superseded by observed failure")
                    elif self._applicable(edit):
                        self.ready = edit
                    else:
                        self.log(job, "superseded by new placement")
            except Exception as exc:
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
            stages = {p["stage"] for p in edit.job.spec["plugins"]}
            # Never change a grasp or trajectory halfway through carrying a batch.
            if phase not in (0, 13) and not (phase == 12 and stages == {"verification"}
                                              and not edit.job.spec.get("program")):
                return
            self.ready = None
            if (not self._applicable(edit) or
                    edit.context["requirement"]["id"] != self.requirement["id"] or
                    self.budget.remaining() <= 0):
                self.log(edit.job, "superseded before activation")
                return
            try:
                context = edit.context
                if context["batches"] != self.confirmed:
                    self.log(edit.job, "continuing with current ledger",
                             original_batches=context["batches"], batches=self.confirmed)
                    context = dict(context, batches=self.confirmed, phase=int(phase))
                self._install(edit.job.directory, context, edit.job)
            except Exception as exc:
                self.reject(exc, edit.job)
                self.attempt += 1
                self.retry = edit.context["reason"]

    def _forecast(self):
        if self.workload is None:
            return {}
        try:
            estimate = self.workload()
            if not estimate:
                return {}
            left, batch = estimate
            if not batch:
                count = self.samples.get("grasp", {}).get("count")
                if count is not None and count.size == 1:
                    batch = count.item()
            return self.budget.forecast(int(left), int(batch))
        except (ArithmeticError, TypeError, ValueError, KeyError, RuntimeError, AttributeError):
            # Optional planner telemetry must never interrupt robot commands.
            return {}

    def repair_motion(self, reason, speed, batches, *, preview=False):
        if self.sample is None or any(k not in self.frames for k in IMAGES):
            return
        if self.session.cancel.is_set() or self.ended or mode() not in ("1", "reuse"):
            return
        if self.pending or self.ready or (self.working and not self.working.preview):
            return
        if not preview:
            if self.last_attempt == self.attempt:
                return
            self.last_attempt = self.attempt
            self.retry = None
            self.requirement = describe(self.description, reason, previous=self.requirement)
        obs, action, phase = self.sample
        obs = {**obs, **self.frames}
        context = dict(kind="motion", reason=reason, phase=int(phase), speed=speed, batches=batches,
                       failure_phase=int(self.phase), verify_steps=self.verify_steps, requirement=self.requirement,
                       phase_changes=list(self.transitions), recent_motion=list(self.trace))
        key = signature(obs, context)
        if not preview and not self.failed_motion:
            for entry in saved(key, requirement=self.requirement, reason=reason, kind="motion"):
                if entry in self.excluded:
                    continue
                try:
                    self._install(entry, context, None)
                    return
                except Exception as exc:
                    self.excluded.add(entry)
                    self.reject(exc)
        if mode() != "1":
            return
        forecast = self._forecast()
        if forecast.get("deadline_risk"):
            self.pace_reviewed = True
        context.update(history=list(self.history), previous_review=self.reviews.copy(), workload=forecast,
                       observed=summarize(self.samples),
                       release=profile_summary(self.samples.get("verification", {})))
        # Camera references and stage samples are private copies, replaced on the next frame.
        # No live controller, simulator, policy object or worker crosses this boundary.
        active = [dict(self.vision.spec, version=self.vision_version)] if self.vision else []
        if self.vision:
            obs = {**obs, **self.adapted_frames}
        options = dict(action=action.copy(), samples=dict(self.samples), active=deepcopy(active),
                       parent=self.failed_motion, active_directory=self.vision.directory if self.vision else None,
                       retrieval_key=key)
        edit = Edit(deepcopy(context), dict(obs), options, self.ticks, preview)
        if self.working:
            self.queued = edit
        else:
            self._schedule(edit)

    def command(self, obs, action, phase, speed, batches):
        if mode() not in ("1", "reuse") or obs.get("safety_stop", False):
            return action
        self.ticks += 1
        self.phase = int(phase)
        for k in IMAGES:
            if k in obs and np.any(obs[k]):
                self.frames[k] = obs[k].copy()
        changed = phase != self.last_phase
        moving = phase in range(1, 10) and np.linalg.norm(action[:6]) > 1e-5
        if moving or changed:
            point = dict(phase=int(phase), xyz=np.asarray(obs["observation.eef_pose"][:3]).tolist(),
                         jaw=float(obs["observation.state"][7]),
                         contact=np.asarray(obs["observation.force"][12:14]).tolist(),
                         action=action[:7].tolist())
            if moving:
                sample = {k: np.asarray(v).copy() for k, v in obs.items()
                          if k.startswith("observation.") and not k.startswith("observation.images.")}
                self.sample = ({**sample, **self.frames}, action.copy(), phase)
                self.trace.append(point)
            if changed:
                self.transitions.append(point)
                self.budget.phase_change(phase, self.elapsed)
                if phase == 1:
                    self.attempt += 1
                if phase == 0 and self.last_phase in (1, 2):
                    self.replans += 1
                    if self.replans >= 2 and (self.vision or self.motion):
                        self.failed_execution("approach rejected")
                elif phase == 3:
                    self.replans = 0
                if phase == 13 and self.last_phase in (9, 10, 11, 12):
                    self.interrupted += 1
                    reason = "placement not confirmed" if self.last_phase == 12 else "placement interrupted"
                    if self.vision or self.motion or self.interrupted >= 2:
                        self.failed_execution(reason)
                self.last_phase = phase

        if (self.record and not self.preview_started and moving and
                ((self.description and not self.vision) or (self.vision_trial and self.session.thread_id)) and
                not self.working and not self.pending and phase in range(1, 9)):
            self.preview_started = True
            self.repair_motion("in flight", speed, batches, preview=True)
        if (changed and phase == 1 and self.record and self.confirmed and not self.pace_reviewed
                and (self.description or self.vision_trial) and not self.pending and not self.working
                and not self.ready and not self.retry and self._forecast().get("deadline_risk")):
            self.repair_motion("pace shortfall", speed, batches)
        self.verify_steps = self.verify_steps + 1 if phase == 12 else 0
        if self.verify_steps == 24 and batches == self.confirmed:
            self.failed_execution("placement not confirmed")
            self.repair_motion("placement not confirmed", speed, batches)
        elif self.retry and phase in (0, 13):
            self.repair_motion(self.retry, speed, batches)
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
        if self.motion:
            if self.motion.applied or self.trial_attempt != self.attempt:
                self.missed(reason)
        elif self.last_attempt != self.attempt:
            self.log(self.vision_trial[0] if self.vision_trial else None, "unconfirmed attempt",
                     reason=reason, batches=self.confirmed, verify_steps=self.verify_steps)
            self.retry = reason

    def missed(self, reason="pickup"):
        self.attempt += 1
        if self.motion:
            self.excluded.add(self.motion.directory)
            self.failed_motion = self.motion.directory
            self.retry = reason
            applied = sorted(self.motion.applied)
            self.log(self.pending, "motion reverted", reason=reason, applied=applied,
                     batches=self.confirmed, verify_steps=self.verify_steps)
            self.feedback = (f"Live execution failed: {reason}. Applied {applied}. "
                             "Check phase_changes and observed in incident.json. Revise the failed candidate.")
            self.motion.close()
            if self.configure and (self.motion.program or self.previous_motion and self.previous_motion.program):
                self.configure((self.vision, self.previous_motion))
            self.motion, self.pending, self.previous_motion = self.previous_motion, None, None
            self.status = "motion reverted"
            self.note(reason, self.status)
        elif self.record:
            self.log(None, "missed", reason=reason, batches=self.confirmed)

    def placed(self, batches):
        if batches <= self.confirmed:
            return
        self.confirmed = batches
        self.interrupted = self.verify_steps = 0
        self.retry = self.failed_motion = None
        self.queued = None
        if self.ready and not self._applicable(self.ready):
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
        self.session.cancel.set()
        if not success:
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
                    proof = dict(episode_success=True, confirmed_batches=batches, applied=sorted(self.applied_in_episode))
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
