"""Deterministic failure gating, isolation and wall-clock attribution."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from demo.coding_agent import saved, _digest
from demo.plugin_catalog import describe
from demo.plugin_hooks import refresh_selection
from demo.recovery_agent import AdaptiveRules, Evidence, LocalAppearance
from demo.recovery_policy import RecoveryPolicy
from demo.rua_audit import InterventionLog
from demo.rua_monitor import SceneMonitor, inspect_image
from demo.rule_worker import IMAGES


class RuaTests(unittest.TestCase):
    def setUp(self):
        config = patch.dict(
            os.environ,
            {
                "A3_CODING_AGENT": "1",
                "A3_RUA_MONITOR": "local",
                "A3_RUA_SAMPLE_S": "3",
                "A3_RUA_REVIEW_S": "12",
            },
        )
        config.start()
        self.addCleanup(config.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clock = 0.0
        self.agent = AdaptiveRules()
        self.code = self.agent.code
        self.addCleanup(self.code.close)
        self.code.monitor = SceneMonitor(True, root=self.root, clock=lambda: self.clock)
        self.obs = {k: np.full((48, 48, 3), 42, np.uint8) for k in IMAGES}
        self.obs.update(
            {
                "observation.eef_pose": np.zeros(14),
                "observation.state": np.zeros(16),
                "observation.force": np.zeros(18),
                "seed": 33,
                "qpos": [42],
            }
        )
        self.action = np.full(14, 0.07)
        self.good = Evidence((0.1, 0.3), ((0.05, 0.1),), 12)

    def step(self, phase):
        return self.code.command(self.obs, self.action, phase, 1.0, self.code.confirmed)

    def test_explicit_task_constraints_and_partial_detection(self):
        stub = SimpleNamespace(agent=self.agent, _constructor=((), {}))
        for phrase, failures in (
            ("普通换色", []),
            ("two different colors", []),
            ("2 target boxes", ["partial target"]),
            ("两个盒子排成 T 字", ["partial target"]),
            ("按大小分类", ["task mismatch"]),
            ("two target boxes", ["partial target"]),
            ("无需按颜色分类", []),
            ("改变物品形状", []),
        ):
            self.code.set_requirement(phrase)
            e = RecoveryPolicy._requirements(stub, self.good)
            self.assertEqual(e.faults(), failures, phrase)
        self.assertEqual(Evidence((np.nan, 0.3), ((0.05, 0.1),), 10).faults(), ["calibration"])
        self.assertEqual(describe("12/12")["constraints"]["min_targets"], 0)

    def test_description_and_normal_placement_do_not_wake_coder(self):
        self.code.set_requirement("a new material")
        with patch.object(self.code, "_schedule") as schedule:
            for phase in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
                self.step(phase)
            self.agent.placed(1)
            self.step(0)
            schedule.assert_not_called()
        self.assertEqual(self.code.report()["rua"]["calls"], 0)

    def test_online_uses_builtin_adaptation_before_coding(self):
        def adapt():
            self.code.vision = LocalAppearance(SimpleNamespace(transform=lambda obs: obs))
            return self.action

        with patch("demo.coding_loop.saved", return_value=[]), patch("demo.coding_loop.CodingJob") as task:
            result = self.code.repair_vision(self.obs, Evidence(), None, 1.0, adapt=adapt)
            task.assert_not_called()
        self.assertIs(result, self.action)
        self.assertEqual(self.code.status, "adaptive rule")
        self.assertEqual(self.code.report()["rua"]["calls"], 0)

    def test_all_matching_saved_rules_are_available_in_order(self):
        entries = []
        for n in (1, 2):
            p = self.root / f"match-{n}"
            (p / "candidate").mkdir(parents=True)
            (p / "candidate" / "rule.py").write_text("X=1")
            (p / "accepted.json").write_text(json.dumps(dict(kind="vision", sha256=_digest(p / "candidate"))))
            entries.append(p)
        self.assertEqual(list(saved("match", self.root, kind="vision")), entries[::-1])

    def test_inadequate_saved_rule_then_builtin_then_coder(self):
        calls = []
        trial = SimpleNamespace(program=None, transform=lambda obs: obs, close=lambda: None)

        def adapt():
            calls.append("builtin")

        def replay(obs):
            calls.append("replay")
            return self.action, Evidence()

        def job(*a, **kw):
            calls.append("code")
            raise OSError("fake unavailability")

        with (
            patch("demo.coding_loop.saved", return_value=[self.root]),
            patch("demo.coding_loop.RuleProcess", return_value=trial),
            patch("demo.coding_loop.CodingJob", side_effect=job),
        ):
            self.code.repair_vision(self.obs, Evidence(), replay, 1.0, adapt=adapt)
        self.assertEqual(calls, ["replay", "replay", "builtin", "code"])

    def test_contact_adaptation_gets_a_real_attempt_and_then_escalates(self):
        self.step(1)
        with (
            patch("demo.coding_loop.saved", return_value=[]),
            patch.object(self.code, "_schedule") as schedule,
        ):
            for _ in range(2):
                self.agent.missed("slipped")
                self.step(13)
            self.assertEqual(self.agent.motion, "gentle carry")
            self.step(1)
            schedule.assert_not_called()
            self.agent.missed("slipped")
            self.step(13)
            schedule.assert_called_once()
            self.assertEqual(schedule.call_args.args[0].context["reason"], "slipped")
            self.assertEqual(schedule.call_args.args[0].context["trigger"]["contact_failures"], 3)

    def test_isolated_miss_after_successful_adaptation_is_not_a_failed_trial(self):
        self.step(1)
        self.agent.missed("slipped")
        self.agent.missed("slipped")
        self.agent.placed(1)
        with patch.object(self.code, "_schedule") as schedule:
            self.agent.missed("slipped")
            self.step(13)
            self.step(0)
            schedule.assert_not_called()
        self.assertEqual(self.code.contact_failures, 1)
        self.assertIsNone(self.code.retry)
        self.assertIsNone(self.agent.motion)

    def test_persistent_stall_without_any_previous_motion(self):
        with (
            patch("demo.coding_loop.saved", return_value=[]),
            patch.object(self.code, "_schedule") as schedule,
        ):
            for _ in range(99):
                self.step(0)
            schedule.assert_not_called()
            self.step(0)
            self.step(0)
            schedule.assert_called_once()
            self.assertEqual(schedule.call_args.args[0].context["reason"], "no progress")
            self.assertEqual(schedule.call_args.args[0].context["trigger"]["stationary_steps"], 100)

    def test_monitor_single_warning_does_not_override_progress(self):
        self.code.monitor.alert = "missed object"
        with patch.object(self.code, "_schedule") as schedule:
            for phase in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
                self.step(phase)
            self.agent.placed(1)
            self.assertIsNone(self.code.monitor.alert)
            schedule.assert_not_called()

    def test_inventory_disagreement_requires_repeated_observations(self):
        hint = {"wrist_empty_conflicts": [2]}
        self.code.observe_inventory(hint)
        self.assertFalse(self.code.inventory_signal)
        self.step(0)
        self.code.observe_inventory(hint)
        self.assertTrue(self.code.inventory_signal)
        self.agent.placed(1)
        self.assertFalse(self.code.inventory_signal)

    def test_repeat_shortage_wakes_on_second_control_step_only(self):
        self.code.workload = lambda: (8, 2)
        hint = dict(occupied=4, source_wrist_occupied=12, wrist_full_conflicts=list(range(8)))
        with patch("demo.coding_loop.saved", return_value=[]), patch.object(self.code, "_schedule") as send:
            self.code.observe_inventory(hint)
            self.code.observe_inventory(hint)
            self.step(0)
            send.assert_not_called()
            self.code.observe_inventory(hint)
            self.step(0)
            self.code.observe_inventory(hint)
            self.step(0)
            send.assert_called_once()
            ctx = send.call_args.args[0].context
            self.assertEqual((ctx["control_step"], ctx["reason"]), (2, "inventory conflict"))
            self.assertEqual(ctx["trigger"]["inventory"]["missing"], 8)
            self.assertEqual(ctx["trigger"]["inventory"]["remaining_units"], 8)

    def test_minor_or_non_overlapping_disputes_do_not_trigger(self):
        self.code.workload = lambda: (8, 2)
        with patch.object(self.code, "_schedule") as send:
            for occupied, slots in [(4, [3]), (4, [3]), (2, range(7, 16)), (2, range(7)), (12, range(7))]:
                self.code.observe_inventory(
                    dict(occupied=occupied, source_wrist_occupied=12, wrist_full_conflicts=list(slots))
                )
                self.step(0)
            send.assert_not_called()

    def test_inventory_can_arm_during_carry_without_replacing_a_live_motion(self):
        spec = dict(plugins=[dict(stage="inventory")], lifetime="episode")
        self.assertTrue(self.code._can_install(spec, 8))
        self.assertFalse(self.code._can_install(dict(spec, program={"entry": "flow"}), 8))
        self.assertFalse(self.code._can_install(dict(plugins=[dict(stage="grasp")]), 8))
        self.assertFalse(self.code._can_install(dict(plugins=[dict(stage="motion")]), 8))
        trial = SimpleNamespace(program={}, stages={"inventory"}, context={}, spec=spec, close=lambda: None)
        self.code._install(self.root, dict(reason="inventory conflict"), None, prepared=trial)
        self.agent.missed("slipped")
        self.assertIs(self.code.motion, trial)
        self.assertEqual(self.code.waiting_stage, "inventory")

    def test_replan_only_on_clear_approach_with_outdated_inventory(self):
        spec = dict(plugins=[dict(stage="inventory")], lifetime="episode")
        trial = SimpleNamespace(program={}, stages={"inventory"}, context={}, spec=spec, close=lambda: None)
        ctx = dict(reason="inventory conflict", batches=0, trigger={"inventory": dict(occupied=3, remaining_units=7)})
        self.step(1)
        self.code._install(self.root, ctx, None, prepared=trial)
        public = torch.zeros((1, 64))
        state = dict(age=torch.tensor([[4.]]), halt_request=torch.zeros((1, 1)))
        ns = dict(phase=torch.eye(15)[2:3], pick=torch.zeros((1, 3)))
        self.assertFalse(refresh_selection(self.code, public, state, ns))
        public[0, 34] = .04
        public[0, 58] = .5
        self.assertFalse(refresh_selection(self.code, public, state, ns))
        public[0, 58] = 0.
        self.code.phase = 4
        self.assertFalse(refresh_selection(self.code, public, state, ns))
        self.code.phase = 2
        self.assertFalse(refresh_selection(self.code, public, state, dict(ns, phase=torch.eye(15)[13:14])))
        self.assertTrue(refresh_selection(self.code, public, state, ns))
        self.assertFalse(refresh_selection(self.code, public, state, ns))
        self.code.replans = 1
        self.step(2)
        self.step(0)
        self.assertEqual(self.code.replans, 0)
        self.assertIsNone(self.code.retry)

    def test_observable_release_mismatch_triggers_without_confirming_a_batch(self):
        packet = dict(
            visibility=np.array(1.0),
            before_visibility=np.array(1.0),
            length=np.array(0.015),
            bounds=np.array([[-.006, .009]]),
            confirmed=np.array(0.0),
        )
        with patch("demo.coding_loop.saved", return_value=[]), patch.object(self.code, "_schedule") as send:
            self.step(11)
            for _ in range(7):
                self.code.observe_release(dict(packet, visibility=np.array(0.25)))
                self.step(12)
            send.assert_not_called()
            for _ in range(6):
                self.code.observe_release(packet)
                self.step(12)
            send.assert_called_once()
            ctx = send.call_args.args[0].context
            self.assertEqual(ctx["reason"], "placement not confirmed")
            self.assertEqual(ctx["trigger"]["release"]["repeated"], 6)
            self.assertEqual(ctx["trigger"]["release"]["bounds_mm"], [-6., 9.])
            self.assertEqual(self.code.confirmed, 0)

    def test_live_release_review_is_bounded_and_only_for_the_current_batch(self):
        self.code.budget.clock = lambda: self.clock
        self.code.budget.seconds = 100
        self.code.budget.cycle = 40
        self.code.phase = 12
        self.code.ticks = 80
        self.code.verify_steps = self.code.verify_mismatch = 6
        edit = SimpleNamespace(context=dict(reason="placement not confirmed", failure_phase=12, batches=0),
                               started_step=80, retries=0, preview=False, run=lambda: None)
        with patch("demo.coding_loop.ThreadPoolExecutor"):
            self.code._schedule(edit)
        self.code.future = None
        self.clock = 20
        self.assertTrue(self.code.reviewing_release())
        self.code.budget.cycle = 80
        self.assertFalse(self.code.reviewing_release())
        self.code.budget.cycle = 40
        self.code.confirmed = 1
        self.assertFalse(self.code.reviewing_release())
        self.code.confirmed = 0
        self.code.ticks = 100
        self.assertFalse(self.code.reviewing_release())
        self.code.verify_steps = 26
        self.assertTrue(self.code.reviewing_release())
        self.clock = 33
        self.assertFalse(self.code.reviewing_release())
        self.code.working = None

    def test_unchanged_verifier_can_fail_after_its_own_window(self):
        spec = dict(plugins=[dict(stage="verification")], lifetime="episode")
        trial = SimpleNamespace(program={}, stages={"verification"}, context={}, spec=spec, close=lambda: None,
                                applied=set(), directory=self.root)
        with patch("demo.coding_loop.saved", return_value=[]), patch.object(self.code, "_schedule") as send:
            self.step(9)
            for _ in range(23):
                self.step(12)
            self.code._install(self.root, dict(reason="placement not confirmed"), None, prepared=trial)
            self.code.failed_execution("placement not confirmed")
            self.assertIs(self.code.motion, trial)
            self.code.start_verification_trial()
            self.code.waiting_stage = None
            for _ in range(23):
                self.step(12)
            send.assert_not_called()
            self.step(12)
            send.assert_called_once()
            self.assertIsNone(self.code.motion)
            self.assertFalse(trial.applied)
            self.assertEqual(self.code.confirmed, 0)

    def test_budget_reserves_execution_and_a_followup(self):
        self.code.budget.seconds = 300
        brief = self.code.budget.allocation(background=True, focused=True)
        self.assertLess(brief["allowance_s"], 60)
        self.assertGreater(
            self.code.budget.allocation(background=True, retry=True)["allowance_s"], brief["allowance_s"]
        )
        self.code.budget.seconds = 20
        self.assertEqual(self.code.budget.allocation(background=True)["allowance_s"], 0)

    def test_persistent_alert_requires_execution_evidence(self):
        watch = self.code.monitor
        watch.mode = "codex"
        finding = dict(issue="missed object", evidence="No pickup")
        with (
            patch("demo.rua_monitor.inspect_image", return_value=finding),
            patch("demo.coding_loop.saved", return_value=[]),
            patch.object(self.code, "_schedule") as schedule,
        ):
            for t in (0.0, 12.0, 24.0):
                self.clock = t
                watch.sample(self.obs, self.code)
                if watch.future:
                    watch.future.result(timeout=3)
                self.step(0)
            self.assertEqual(watch.streak, 2)
            self.assertEqual(watch.model_checks, 2)
            schedule.assert_not_called()
            for _ in range(37):
                self.step(0)
            schedule.assert_called_once()
            edit = schedule.call_args.args[0]
            self.assertEqual(edit.context["reason"], "missed object")
            self.assertEqual(edit.context["monitor"]["review"]["issue"], "missed object")
            self.assertTrue(edit.options["timeline"]().startswith(b"\x89PNG"))

    def test_offline_baseline_keeps_lazy_cameras(self):
        with patch.dict(os.environ):
            os.environ.pop("A3_RUA_MONITOR", None)
            self.assertFalse(SceneMonitor(False).due())
            self.assertEqual(SceneMonitor(True).mode, "local")
            os.environ["A3_RUA_MONITOR"] = "codex"
            self.assertEqual(SceneMonitor(False).mode, "local")
            self.assertEqual(SceneMonitor(True).mode, "codex")

    def test_periodic_contact_sheet_and_public_packet(self):
        watch = self.code.monitor
        for t in (0.0, 1.0, 2.0, 3.0, 6.0, 9.0, 12.0):
            self.clock = t
            self.step(1)
            watch.sample(self.obs, self.code)
        watch.future.result(timeout=5)
        watch.poll(self.code)
        self.assertEqual((watch.count, watch.checks), (5, 1))
        image = cv2.imread(str(watch.folder / "views.png"))
        self.assertEqual(image.shape[:2], (654, 768))
        packet = json.loads((watch.folder / "reviews.jsonl").read_text(encoding="utf8"))
        self.assertEqual([r["t_s"] for r in packet["samples"]], [0, 3, 6, 9, 12])
        self.assertIn("contact", packet["samples"][0])
        self.assertNotIn("qpos", str(packet))
        self.assertNotIn("seed", str(packet))
        self.assertEqual(self.code.report()["rua"]["calls"], 0)
        context = {}
        self.assertEqual(self.code.incident(context)()[:4], b"\x89PNG")
        self.assertEqual(len(context["monitor"]["readings"]), 5)

    def test_readonly_review_uses_no_coding_session(self):
        def run(args, cwd, log, *a, **kw):
            self.assertIn("--ephemeral", args)
            self.assertIn("read-only", args)
            self.assertNotIn("resume", args)
            self.assertEqual([f.name for f in cwd.iterdir()], ["views.png"])
            item = dict(type="agent_message", text=json.dumps(dict(issue="ok", evidence="Moving")))
            log.write_text(json.dumps(dict(type="item.completed", item=item)))

        with (
            patch("demo.rua_monitor.shutil.which", return_value="codex"),
            patch("demo.rua_monitor._run", side_effect=run),
        ):
            self.assertEqual(inspect_image(b"png", {}, threading.Event(), 5)["issue"], "ok")
        self.assertEqual(self.code.report()["rua"]["calls"], 0)

    def test_stale_result_ignored_and_one_pending_inspection(self):
        watch = self.code.monitor
        watch.mode = "codex"
        release = threading.Event()
        self.addCleanup(release.set)

        def review(*args):
            release.wait(3)
            return dict(issue="grip loss", evidence="test")

        with patch("demo.rua_monitor.inspect_image", side_effect=review) as inspect:
            for t in (0.0, 12.0, 24.0):
                self.clock = t
                watch.sample(self.obs, self.code)
            self.agent.placed(1)
            release.set()
            watch.future.result(timeout=5)
            watch.poll(self.code)
            inspect.assert_called_once()
        self.assertIsNone(watch.latest)
        self.assertEqual(watch.streak, 0)

    def test_inspection_timeout_keeps_local_checks_and_backs_off(self):
        watch = self.code.monitor
        watch.mode = "codex"
        with patch("demo.rua_monitor.inspect_image", side_effect=TimeoutError()) as inspect:
            for seconds in (0, 12, 24, 36):
                self.clock = seconds
                self.step(1)
                watch.sample(self.obs, self.code)
                if watch.future:
                    watch.future.result(timeout=4)
                    watch.poll(self.code)
                if seconds == 12:
                    self.assertEqual(watch.error, "TimeoutError")
                if seconds == 24:
                    inspect.assert_called_once()
                    self.assertEqual(watch.latest["origin"], "local")
            self.assertEqual(inspect.call_count, 2)
        self.assertEqual((watch.checks, watch.model_checks), (3, 0))
        self.assertEqual(self.code.report()["rua"]["calls"], 0)

    def test_coding_time_excludes_idle_reuse_and_inspection(self):
        log = InterventionLog(clock=lambda: self.clock)
        job = SimpleNamespace(
            context=dict(kind="vision", reason="target", control_step=1),
            directory=self.root,
            turn=1,
            session=SimpleNamespace(root=self.root),
        )
        with log.turn(job):
            self.clock = 2.0
            self.assertTrue(log.report()["active"])
        self.clock = 40.0
        job.context.update(
            kind="motion",
            reason="slipped",
            trigger={"contact_failures": 3},
            rule_attempts=[{"decision": "gentle carry"}],
        )
        with self.assertRaises(TimeoutError), log.turn(job):
            self.clock = 43.25
            raise TimeoutError()
        result = log.report()
        self.assertEqual(
            (result["foreground_s"], result["background_s"], result["total_s"]), (2.0, 3.25, 5.25)
        )
        self.assertEqual(result["last"]["status"], "TimeoutError")
        records = json.loads((self.root / "rua.json").read_text())
        self.assertEqual(len(records), 2)
        self.assertEqual(records[-1]["trigger"]["contact_failures"], 3)
        self.assertEqual(records[-1]["rule_attempts"], [{"decision": "gentle carry"}])
