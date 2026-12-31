"""Integration tests. Model output is simulated here; subprocess checks are real."""
from __future__ import annotations

from functools import partial
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from demo import coding_agent
from demo.coding_loop import CodingLoop
from demo.recovery_agent import Evidence
from demo.rule_worker import IMAGES

VISION = """
from .colors import recolor
def adapt(obs, context):
    return {k: recolor(v) if k.startswith("observation.images.") else v
            for k, v in obs.items()}
"""
HELPER = """
def recolor(pixels):
    result = pixels.copy()
    result[pixels[:, :, 2] > 180] = (226, 155, 30)
    return result
"""
MOTION = """
def control(action, obs, context):
    action[:3] *= .65
    return action
"""
GOOD = Evidence((.15, .33), ((.05, .08),), 20)


class CodingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.library = self.root / "rules"
        self.jobs = self.root / "jobs"
        for p in (patch.dict(os.environ, {"A3_CODING_AGENT": "1"}),
                  patch("demo.coding_loop.CodingJob", partial(coding_agent.CodingJob,
                        jobs=self.jobs, library=self.library)),
                  patch("demo.coding_loop.saved", partial(coding_agent.saved, library=self.library))):
            p.start()
            self.addCleanup(p.stop)
        self.loop = CodingLoop(lambda *a, **kw: None)
        self.addCleanup(self.loop.close)
        image = np.zeros((64, 64, 3), np.uint8)
        image[10:30, 10:30, 2] = 255
        self.obs = {key: image.copy() for key in IMAGES}
        self.obs.update({"observation.eef_pose": np.zeros(14), "observation.state": np.zeros(16),
                         "observation.force": np.zeros(18), "private": object()})
        self.attempts = 0

    def write(self, job, feedback):
        self.attempts += 1
        job.turn += 1
        pkg = job.directory / "candidate"
        (pkg / "rule.py").write_text(MOTION if job.context["kind"] == "motion" else VISION)
        (pkg / "colors.py").write_text(HELPER)
        with np.load(job.directory / "frame.npz") as f:
            self.assertNotIn("private", f.files)
        job.check()

    def replay(self, obs):
        visible = obs[IMAGES[0]][15, 15, 0] == 226
        return np.zeros(14), GOOD if visible else Evidence()

    def receive(self, phase=0):
        self.assertIsNotNone(self.loop.future)
        self.loop.future.result(timeout=20)
        self.loop.poll(phase)

    def test_incomplete_progress_message_preserves_cli_timeout(self):
        job = coding_agent.CodingJob(self.obs, dict(kind="motion", reason="placement not confirmed"),
                                     jobs=self.jobs, library=self.library, budget=30)
        with (patch("demo.coding_agent.shutil.which", return_value="codex"),
              patch.object(job.session, "read_reply", return_value="Inspecting source."),
              patch("demo.coding_agent._run", side_effect=TimeoutError("turn timeout")),
              self.assertRaisesRegex(TimeoutError, "turn timeout")):
            job.generate()

    def test_real_worker_persistence_and_offline_reuse(self):
        with patch.object(coding_agent.CodingJob, "generate", lambda j, f: self.write(j, f)):
            a = self.loop.repair_vision(self.obs, Evidence(), self.replay, 1)
        self.assertIsNotNone(a)
        self.assertFalse(self.library.exists())
        self.loop.finish(True)
        self.assertEqual(self.loop.status, "saved")
        path = self.library / self.loop.version
        self.assertTrue((path / "change.diff").exists())
        self.assertFalse((path / "frame.npz").exists())
        self.loop.close()
        offline = CodingLoop(lambda *a, **kw: None)
        self.addCleanup(offline.close)
        with patch.dict(os.environ, {"A3_CODING_AGENT": "reuse"}):
            offline.repair_vision(self.obs, Evidence(), self.replay, 1)
        self.assertEqual(offline.status, "reused")
        self.assertEqual(self.attempts, 1)
        moved = {k: np.roll(self.obs[k], 14, axis=1) for k in IMAGES}
        nearest = list(coding_agent.saved("different-layout", self.library,
                       colors=coding_agent.palette(moved), reason="calibration"))
        self.assertEqual(nearest, [path])
        (path / "candidate/colors.py").write_text("# modified")
        self.assertEqual(list(coding_agent.saved(path.name.split("-")[0], self.library)), [])

    def test_controller_feedback_drives_revision(self):
        def generate(job, feedback):
            if job.turn:
                self.assertIn("Live observation still missing", feedback)
            self.write(job, feedback)

        def replay(obs):
            return self.replay(obs) if self.attempts == 2 else (np.zeros(14), Evidence())

        with patch.object(coding_agent.CodingJob, "generate", generate):
            self.loop.repair_vision(self.obs, Evidence(), replay, 1)
        self.assertEqual(self.attempts, 2)
        self.assertEqual(self.loop.status, "vision trial")
        self.loop.finish(False)
        self.assertFalse(self.library.exists())

    def test_failure_restores_original(self):
        seen = []

        def fail(obs):
            seen.append(obs)
            return np.zeros(14), Evidence()

        with patch.object(coding_agent.CodingJob, "generate", lambda j, f: self.write(j, f)):
            self.assertIsNone(self.loop.repair_vision(self.obs, Evidence(), fail, 1))
        self.assertIs(seen[-1], self.obs)
        self.assertFalse(self.library.exists())

    def test_motion_requires_observed_placement(self):
        action = np.full(14, .1)
        self.loop.command(self.obs, action, 8, 1., 0)
        with patch.object(coding_agent.CodingJob, "generate", lambda j, f: self.write(j, f)):
            self.loop.repair_motion("slipped", 1, 0)
            self.receive()
        self.assertFalse(self.library.exists())
        adjusted = self.loop.command(self.obs, action, 8, 1., 0)
        self.assertLess(adjusted[0], action[0])
        self.assertEqual(adjusted[6], action[6])
        stopped = dict(self.obs, safety_stop=True)
        self.assertIs(self.loop.command(stopped, action, 8, 1., 0), action)
        self.loop.placed(1)
        self.assertFalse(self.library.exists())
        self.loop.finish(True)
        proof = json.loads((self.library / self.loop.version / "accepted.json").read_text())
        self.assertEqual(proof["evidence"]["confirmed_batches"], 1)

    def test_cross_stage_replay_remains_provisional_until_live_feedback(self):
        self.loop.set_requirement("new object shape")
        with patch.object(coding_agent.CodingJob, "generate", lambda j, f: self.write(j, f)):
            self.loop.repair_vision(self.obs, Evidence(), self.replay, 1.)
        self.assertEqual(self.loop.status, "vision trial")
        self.assertFalse(self.library.exists())
        self.loop.placed(0)
        self.assertFalse(self.library.exists())
        self.loop.placed(1)
        self.assertFalse(self.library.exists())
        self.loop.finish(True)
        path = self.library / self.loop.version
        meta = json.loads((path / "accepted.json").read_text())
        self.assertEqual(meta["evidence"]["confirmed_batches"], 1)
        self.assertTrue(meta["evidence"]["episode_success"])
        self.assertEqual(len(meta["evidence"]["observations"]), 1)

    def test_later_miss_revises_failed_package_and_retests_real_action(self):
        action = np.full(14, .1)
        self.loop.command(self.obs, action, 8, 1., 0)
        seen = []

        def generate(job, feedback):
            if seen:
                self.assertEqual(job.parent, seen[-1])
                self.assertIn("slipped", feedback)
                self.assertIn("motion reverted", [x["status"] for x in job.context["history"]])
                self.assertTrue(job.context["phase_changes"])
                self.assertIn(".65", (job.directory / "candidate/rule.py").read_text())
                job.turn += 1
                (job.directory / "candidate/rule.py").write_text(MOTION.replace(".65", ".75"))
                job.check()
            else:
                self.write(job, feedback)
            seen.append(job.directory)

        with patch.object(coding_agent.CodingJob, "generate", generate):
            self.loop.repair_motion("group_fail", 1., 0)
            self.receive()
            self.assertAlmostEqual(self.loop.command(self.obs, action, 8, 1., 0)[0], .065)
            self.loop.missed("slipped")
            self.assertFalse(self.library.exists())
            self.loop.command(self.obs, action, 13, 1., 0)
            self.receive(13)
            for _ in range(4):
                self.loop.command(self.obs, action, 13, 1., 0)
            self.assertEqual(len(seen), 2)
            self.assertAlmostEqual(self.loop.command(self.obs, action, 8, 1., 0)[0], .075)
            self.loop.placed(1)
            self.loop.finish(True)
        self.assertEqual(len(list(self.library.glob("*/accepted.json"))), 1)
        self.assertEqual(self.loop.status, "saved")

    def test_no_model_when_only_execution_time_remains(self):
        self.loop.budget.seconds = 19
        with patch.object(coding_agent.CodingJob, "generate") as generate:
            self.loop.repair_vision(self.obs, Evidence(), self.replay, 1.)
        generate.assert_not_called()
        self.assertFalse(self.jobs.exists())

    def test_direct_edit_does_not_wait_for_a_second_check(self):
        job = coding_agent.CodingJob(self.obs, {"kind": "vision", "reason": "target", "history": []},
                                     jobs=self.jobs, library=self.library)

        def model(*args, **kwargs):
            pkg = job.directory / "candidate"
            spec = json.loads((pkg / "plugin.json").read_text())
            spec.update(analysis="visual change", review={"appearance": "inspect both views"})
            (pkg / "plugin.json").write_text(json.dumps(spec))
            (pkg / "rule.py").write_text(VISION)

        with patch("demo.coding_agent.shutil.which", return_value="mock-cli"), \
             patch("demo.coding_agent._run", side_effect=model), \
             patch.object(job, "check", side_effect=AssertionError("unexpected offline replay")):
            job.generate()
        self.assertEqual(job.spec["analysis"], "visual change")

    def test_time_budget_stops_subprocess(self):
        with self.assertRaises(TimeoutError):
            coding_agent._run([sys.executable, "-c", "import time; time.sleep(25)"],
                              self.root, self.root / "child.log", .1)

    def test_connection_timeout_does_not_interrupt_a_working_model(self):
        path = self.root / "connection.jsonl"
        retry = json.dumps({"type": "error", "message": "Reconnecting..."}) + "\n"
        path.write_text(retry)
        self.assertFalse(coding_agent._reconnecting(path))
        path.write_text(retry * 2)
        self.assertTrue(coding_agent._reconnecting(path))
        path.write_text(retry * 2 + json.dumps({"type": "item.started"}))
        self.assertFalse(coding_agent._reconnecting(path))

    def test_tampering_after_testing_prevents_promotion(self):
        job = coding_agent.CodingJob(self.obs, {"kind": "vision", "reason": "test"},
                                     jobs=self.jobs, library=self.library)
        self.write(job, "")
        (job.directory / "candidate/rule.py").write_text("raise RuntimeError()")
        with self.assertRaises(ValueError):
            job.promote({})
        self.assertEqual(list(self.library.iterdir()), [])

    def test_placement_stall_wakes_coder_once(self):
        action = np.full(14, .1)
        self.loop.command(self.obs, action, 9, 1., 0)
        with patch.object(coding_agent.CodingJob, "generate", lambda j, f: self.write(j, f)):
            for _ in range(27):
                self.loop.command(self.obs, action, 12, 1., 0)
            self.receive(13)
        self.assertEqual(self.attempts, 1)
        self.assertEqual(self.loop.status, "motion trial")
        self.loop.missed()
        self.assertIsNone(self.loop.motion)
        self.assertFalse(self.library.exists())

    def test_persistent_measured_deadline_failure_reopens_planning(self):
        self.loop.set_requirement("adjust schedule")
        self.loop.placed(1)
        self.loop.workload = lambda: (17, 2)
        self.loop.budget.cycle = 41.
        self.loop.budget.seconds = 150.
        action = np.full(14, .1)
        with patch.object(self.loop, "_schedule") as schedule:
            self.loop.command(self.obs, action, 1, 1., 1)
            schedule.assert_not_called()
            for phase in (2, 3, 0, 1):
                self.loop.command(self.obs, action, phase, 1., 1)
            schedule.assert_called_once()
            edit = schedule.call_args.args[0]
            self.assertEqual(edit.context["reason"], "pace shortfall")
            self.assertTrue(edit.context["workload"]["deadline_risk"])
            self.assertNotIn("score", edit.context)
            self.assertIn("motion", edit.context["requirement"]["review"])

    def test_no_measurement_does_not_force_a_schedule_change(self):
        self.loop.set_requirement("uncertain duration")
        self.loop.placed(1)
        self.loop.workload = lambda: (103, 1)
        with patch.object(self.loop, "_schedule") as schedule:
            self.loop.command(self.obs, np.full(14, .1), 1, 1., 1)
            schedule.assert_not_called()

    def test_episode_program_survives_placement_but_installs_at_boundary(self):
        spec = dict(plugins=[{"stage": "inventory"}, {"stage": "placement"}],
                    program={"entry": "flow"}, lifetime="episode")
        job = SimpleNamespace(spec=spec, directory=self.root, outcome=lambda *a, **kw: None)
        ctx = dict(batches=0, requirement=self.loop.requirement, reason="callback")
        self.loop.ready = SimpleNamespace(job=job, context=ctx)
        self.loop.placed(1)
        with patch.object(self.loop, "_install") as install:
            self.loop.poll(8)
            install.assert_not_called()
            self.loop.poll(0)
            install.assert_called_once()
            self.assertEqual(install.call_args.args[1]["batches"], 1)
        self.assertIsNone(self.loop.ready)

    def test_batch_specific_program_expires_on_new_placement(self):
        spec = dict(plugins=[], program={"entry": "flow"}, lifetime="batch")
        job = SimpleNamespace(spec=spec, directory=self.root)
        ctx = dict(batches=0, requirement=self.loop.requirement, reason="pace shortfall")
        self.loop.ready = SimpleNamespace(job=job, context=ctx)
        self.loop.placed(1)
        self.assertIsNone(self.loop.ready)

    def test_short_failed_verification_immediately_reopens_cross_stage_review(self):
        self.loop.set_requirement("different object shape")
        action = np.full(14, .1)
        with patch.object(coding_agent.CodingJob, "generate", lambda j, f: self.write(j, f)):
            self.loop.repair_vision(self.obs, Evidence(), self.replay, 1.)
            for phase in [1, 8, 9, 10, 11] + [12] * 8 + [13] * 3:
                self.loop.command(self.obs, action, phase, 1., 0)
            self.receive(13)
        self.assertEqual(self.attempts, 2)
        self.assertFalse(self.library.exists())
        incident = self.loop.pending.context
        self.assertEqual(incident["reason"], "placement not confirmed")
        self.assertEqual(incident["history"][-1]["verify_steps"], 8)
        self.assertIn("release", incident["requirement"]["inferred"])
        self.assertTrue((self.loop.pending.directory / "active/rule.py").exists())

    def test_codex_command_has_images_and_prompt_separator(self):
        job = coding_agent.CodingJob(self.obs, {"kind": "vision", "reason": "test"}, jobs=self.jobs)
        with patch("demo.coding_agent.shutil.which", return_value="codex"), \
             patch("demo.coding_agent._run", side_effect=RuntimeError) as run:
            with self.assertRaises(RuntimeError):
                job.generate()
        args = run.call_args.args[0]
        self.assertEqual(args[-2], "--")
        self.assertEqual(args.count("--image"), 2)
        self.assertNotIn("--ephemeral", args)
        self.assertNotIn("python check.py", args[-1])

    def test_background_repair_keeps_control_running_and_resumes_exact_session(self):
        thread = "e0706c18-ea09-4765-b2e4-e71fee1b5017"
        started, release = threading.Event(), threading.Event()
        calls = []

        def cli(args, cwd, log, seconds, **kwargs):
            calls.append((args, cwd))
            if len(calls) == 1:
                text = '{"stages":["appearance"]}\n```python\n' + HELPER + VISION.replace(
                    "from .colors import recolor", "") + "\n```"
            else:
                started.set()
                release.wait(5)
                text = '{"stages":["motion"]}\n```python\n' + MOTION + "\n```"
            events = [dict(type="thread.started", thread_id=thread),
                      dict(type="item.completed", item=dict(type="agent_message", text=text))]
            log.write_text("\n".join(map(json.dumps, events)))

        action = np.full(14, .1)
        with patch("demo.coding_agent.shutil.which", return_value="mock-cli"), \
             patch("demo.coding_agent._run", side_effect=cli):
            self.loop.repair_vision(self.obs, Evidence(), self.replay, 1.)
            try:
                self.loop.command(self.obs, action, 1, 1., 0)
                self.assertEqual(len(calls), 1)
                self.assertIsNone(self.loop.future)
                for _ in range(24):
                    self.loop.command(self.obs, action, 12, 1., 0)
                self.assertTrue(started.wait(3))
                for _ in range(10):
                    self.loop.poll(2)
                    self.assertIs(self.loop.command(self.obs, action, 2, 1., 0), action)
                self.assertFalse(self.loop.future.done())
            finally:
                release.set()
            self.receive(2)
        self.assertIn("resume", calls[1][0])
        self.assertIn(thread, calls[1][0])
        self.assertIn("--no-subagents", calls[0][0])
        self.assertNotIn("--no-subagents", calls[1][0])
        self.assertNotIn("--last", calls[1][0])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertEqual(self.loop.ready.context["reason"], "placement not confirmed")
        self.assertEqual(self.loop.session.rua.report()["calls"], 2)
        self.assertEqual(self.loop.session.rua.report()["last"]["lane"], "background")
        self.assertTrue((self.loop.session.root / "rua.json").is_file())
        self.assertFalse(self.library.exists())


if __name__ == "__main__":
    unittest.main()
