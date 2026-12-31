"""No model, simulator state or outside network access required."""
from __future__ import annotations

from concurrent.futures import Future
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from demo.attempt_feedback import AttemptFeedback
from demo.coding_agent import CodingJob, _digest, has_motion_rules, saved
from demo.coding_loop import CodingLoop
from demo.experience import lessons, remember_failure
from demo.plugin_catalog import describe
from demo.plugin_hooks import bind
from demo.rule_process import RuleProcess
from demo.rule_worker import IMAGES
from demo.task_goal import GoalProgress, LayoutJudge, layout_progress


class AgentLearningTests(unittest.TestCase):
    def setUp(self):
        config = patch.dict(os.environ, {"A3_CODING_AGENT": "1", "A3_RUA_MONITOR": "off"})
        config.start()
        self.addCleanup(config.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.library = self.root / "rules"
        self.code = CodingLoop(lambda *a, **kw: None)
        self.addCleanup(self.code.close)
        self.obs = {k: np.full((16, 16, 3), 25, np.uint8) for k in IMAGES}
        self.obs.update({"observation.eef_pose": np.zeros(14), "observation.state": np.zeros(16),
                         "observation.force": np.zeros(18)})

    def test_trace_distinguishes_lost_contact_and_late_visibility(self):
        evidence = AttemptFeedback()
        evidence.observe(1, 1., [0, 0], 1, 4)
        evidence.observe(6, .33, [.4, .5], 4)
        evidence.confirmed()
        evidence.observe(1, 1., [0, 0], 5, 4)
        evidence.observe(6, .13, [.5, .4], 6)
        for tick in range(7, 10):
            evidence.observe(8, .13, [0., 0.], tick)
        evidence.release(dict(confirmed=0., visibility=.1, before_visibility=1., length=0.))
        facts = evidence.diagnose("placement not confirmed", {})
        for key in ("different_grip_for_same_plan", "contact_lost_before_release", "poor_release_visibility"):
            self.assertIn(key, facts["hypotheses"])
        self.assertFalse(facts["current"]["confirmed"])

    def test_stock_history_is_measured_and_invalidated(self):
        loop = self.code
        base = SimpleNamespace(vision=Mock(), control=Mock())
        policy = SimpleNamespace(agent=SimpleNamespace(code=loop), actor=SimpleNamespace(base=base))
        bind(policy)
        batch = torch.zeros((1, 3), dtype=torch.bool)
        def observe(full, empty, x=0.):
            loop.ticks += 1
            policy._refine_inventory(dict(source_xy=torch.tensor([[x, 0.]]),
                source_occupancy=batch, source_wrist_occupied=torch.tensor([full], dtype=torch.bool),
                source_wrist_empty=torch.tensor([empty], dtype=torch.bool)))
            return loop.samples["inventory"]["source_seen_age"].tolist()[0]
        self.assertEqual(observe([1, 1, 0], [0, 0, 0]), [0, 0, -1])
        self.assertEqual(observe([0, 0, 0], [0, 1, 0]), [1, -1, -1])
        self.assertEqual(observe([0, 0, 0], [0, 0, 0], .04), [-1, -1, -1])
        self.assertFalse(batch.any())

    def test_boundary_preserves_execution_time(self):
        budget = self.code.budget
        budget.cycle = 40.
        with patch.object(budget, "remaining", return_value=52.):
            self.assertLessEqual(budget.selection_wait(True), 6.)
        with patch.object(budget, "remaining", return_value=25.):
            self.assertEqual(budget.selection_wait(True), 0)

    def test_release_view_keeps_inventory_interface_without_changing_native_data(self):
        loop = self.code
        policy = SimpleNamespace(agent=SimpleNamespace(code=loop), actor=Mock())
        bind(policy)
        loop.phase = 12
        inputs = dict(source_occupancy=torch.zeros(1, 2), source_evidence=torch.tensor([[0., .3]]))
        self.assertIs(policy._refine_inventory(inputs), inputs)
        sample = loop.samples["inventory"]
        self.assertEqual(sample["source_detail_available"].item(), 0)
        np.testing.assert_array_equal(sample["source_raw_evidence"], inputs["source_evidence"].numpy())
        self.assertFalse(sample["source_stable"].any())
        self.assertTrue(sample["source_grasp_risk"].all())
        self.assertNotIn("source_score", inputs)

    def test_english_task_counts_do_not_count_containers(self):
        intent = describe("Arrange 12 colored parts in a row")["constraints"]
        self.assertEqual((intent["operations"], intent["units"]), (["arrange"], 12))
        self.assertIsNone(describe("Use 2 trays and sort by material")["constraints"]["units"])

    def test_normal_transfer_never_waits_on_a_model(self):
        code = self.code
        code.working = SimpleNamespace(preview=False, context=dict(batches=0, requirement=code.requirement,
                                      reason="inventory conflict", trigger={"inventory": dict(occupied=3, remaining_units=8)}))
        code.future = Future()
        with patch("demo.coding_loop.wait") as waiting:
            code.selection_barrier(8, self.obs)
            self.obs["observation.force"][12] = .3
            code.selection_barrier(2, self.obs)
            waiting.assert_not_called()
            self.obs["observation.force"][12] = 0.
            code.selection_barrier(2, self.obs)
            code.selection_barrier(2, self.obs)
            waiting.assert_called_once()
            self.assertLessEqual(waiting.call_args.kwargs["timeout"], min(55., self.code.budget.remaining() / 4))
        code.working = code.future = None

    def test_slow_small_batch_uses_observed_cycle(self):
        code = self.code
        code.confirmed = 1
        code.budget.cycle = 40
        code.budget.seconds = 65
        code.workload = lambda: (6, 2)
        with patch.object(code, "repair_motion") as repair:
            for _ in range(2):
                code.command(self.obs, np.ones(14), 1, 1., 1)
            repair.assert_not_called()
            code.command(self.obs, np.ones(14), 2, 1., 1)
            repair.assert_called_once_with("pace shortfall", 1., 1)
        self.assertEqual(code.confirmed, 1)

    def test_distinguishes_goal_from_container_layout(self):
        for text in ("把12块物品摆成圆圈", "arrange 12 pieces to spell OPEN",
                     "stack objects", "清空托盘", "按材质分组"):
            plan = describe(text)
            self.assertTrue(plan["constraints"]["new_plan"], text)
            self.assertIn("motion", plan["review"])
        for text in ("两个盒子摆成 T 字形", "无需改变颜色", "物体变成其他形状", "two boxes arranged in a row"):
            self.assertFalse(describe(text)["constraints"]["new_plan"], text)
        self.assertNotEqual(describe("spell Oak")["id"], describe("spell OAK")["id"])

    def test_geometry_matching_handles_shared_slots_and_extras(self):
        targets = [(0., 0.), (1., 0.)]
        detections = [(.5, 0.), (-.5, 0.)]
        self.assertEqual(layout_progress(targets, detections, .6)["matched"], 2)
        self.assertEqual(layout_progress(targets, detections[:1], .6)["matched"], 1)
        judge = LayoutJudge(targets, lambda frame: frame, .6)
        self.assertFalse(judge(None))
        self.assertFalse(judge(detections + [(3., 2.)]))
        self.assertTrue(judge(detections))
        with self.assertRaises(ValueError):
            judge([(np.nan, 1.)])

    def test_task_progress_needs_visible_consecutive_matches(self):
        goal = GoalProgress(describe("把2件物品摆成直线")["constraints"])
        hit = dict(visible=True, required=2, matched=2, violations=0, extra=0)
        for _ in range(2):
            goal.update(hit)
        self.assertFalse(goal.satisfied)
        goal.update(None)
        goal.update(dict(hit, required=1, matched=1))
        self.assertEqual(goal.stable, 0)
        for _ in range(3):
            goal.update(hit)
        self.assertTrue(goal.satisfied)
        goal.update(dict(hit, violations=1))
        self.assertFalse(goal.satisfied)

    def test_wrong_goal_does_not_publish_even_with_environment_success(self):
        self.code.set_requirement("sort by color")
        job = Mock()
        self.code.vision = SimpleNamespace(stages={"appearance"}, applied={"appearance"}, close=lambda: None)
        self.code.vision_trial = (job, {})
        self.code.finish(True)
        job.promote.assert_not_called()

    def job(self, text):
        return CodingJob(self.obs, dict(kind="motion", reason="layout", requirement=describe(text)),
                         library=self.library, jobs=self.root / "jobs")

    def archive(self, text, stage, field):
        job = self.job(text)
        module = ("def refine(data, context):\n    return {" + repr(field) +
                  ": data[" + repr(field) + "] * .5}\n")
        reply = json.dumps(dict(stages=[stage], analysis="tested", lifetime="episode")) + "\n```python\n" + module + "```"
        job._write_reply(reply, _digest(job.directory / "candidate"))
        job.spec = json.loads((job.directory / "candidate/plugin.json").read_text())
        job.checked_hash = _digest(job.directory / "candidate")
        return job.promote(dict(episode_success=True, applied=[stage]))

    def test_compose_two_verified_rules_under_new_requirement(self):
        a = self.archive("object shape", "grasp", "source_center")
        b = self.archive("different object shape", "placement", "target_center")
        job = self.job("new object shape and thickness")
        self.assertEqual(set(job.references), {"grasp", "placement"})
        self.assertFalse(list(saved(job.key, self.library, requirement=job.requirement)))
        job._write_reply('{"reuse_stages":["grasp","placement"],"lifetime":"episode"}',
                         _digest(job.directory / "candidate"))
        run = RuleProcess(job.directory, job.context)
        self.addCleanup(run.close)
        for stage, field in (("grasp", "source_center"), ("placement", "target_center")):
            value = run.refine(stage, {field: np.ones((1, 3))})[field]
            np.testing.assert_allclose(value, .5)
        self.assertEqual(run.spec["reused"], {"grasp": a.name, "placement": b.name})
        (b / "candidate/rule.py").write_text("# changed")
        self.assertNotIn("placement", self.job("object shape changed").references)

    def test_failure_notes_are_not_eligible_rules(self):
        job = self.job("object shape")
        job.spec = {"plugins": [dict(stage="grasp")]}
        remember_failure(job, "slipped", {"grasp": dict(calls=4, changes=0)})
        self.assertFalse(self.library.exists())
        self.assertFalse(lessons(self.library, describe("new color"), "slipped"))
        related = lessons(self.library, describe("object shape and thickness"), "slipped")
        self.assertEqual(related[0]["effects"]["grasp"]["changes"], 0)

    def test_trial_report_distinguishes_replay_from_publication(self):
        from evaluation.cake_challenge import published_versions
        prior = self.archive("new object shape", "grasp", "source_center")
        versions = published_versions(self.library)
        self.assertEqual(versions, {prior.name})
        pending = self.library / ".pending-new"
        pending.mkdir()
        (pending / "accepted.json").write_text("{}")
        self.assertFalse(published_versions(self.library) - versions)
        new = self.archive("new object shape", "placement", "target_center")
        self.assertEqual(published_versions(self.library) - versions, {new.name})

    def test_revised_stage_can_be_found_by_its_original_fault(self):
        text = "different object shape"
        entry = self.archive(text, "inventory", "source_occupancy")
        recipe = entry / "composition.json"
        data = json.loads(recipe.read_text())
        data["requirement"]["signals"] = ["inventory conflict", "arm stalled", "pace shortfall"]
        recipe.write_text(json.dumps(data))
        def entries(reason):
            return list(saved("new-view", self.library, reason=reason, kind="motion", requirement=describe(text)))
        self.assertEqual(entries("inventory conflict"), [entry])
        self.assertFalse(entries("placement not confirmed"))
        data["requirement"]["id"] = "unrelated"
        recipe.write_text(json.dumps(data))
        self.assertFalse(entries("inventory conflict"))

    def test_later_repair_preserves_only_unchanged_applied_stages(self):
        code = self.code
        text = "different object shape"
        code.set_requirement(text)
        def install(reason, stage, field, parent=None):
            ctx = dict(kind="motion", reason=reason, requirement=code.requirement, batches=0,
                       retain_stages=["inventory"] if parent else [])
            job = CodingJob(self.obs, ctx, library=self.library, jobs=self.root / "jobs", parent=parent)
            src = "def refine(data, context):\n    return {'%s': data['%s'] * .5}\n" % (field, field)
            job._write_reply(json.dumps(dict(stages=[stage], analysis="live", lifetime="episode"))
                             + "\n```python\n" + src + "```", _digest(job.directory / "candidate"))
            job.spec = json.loads((job.directory / "candidate/plugin.json").read_text())
            job.checked_hash = _digest(job.directory / "candidate")
            code._install(job.directory, ctx, job)
            code.motion.refine(stage, {field: np.ones((1, 2))})
            code.waiting_stage = None
            return job
        first = install("inventory conflict", "inventory", "source_occupancy")
        code.placed(1)
        second = install("placement not confirmed", "verification", "profile", first.directory)
        self.assertEqual(code.applied_in_episode, {"inventory"})
        self.assertFalse(has_motion_rules(self.library))
        code.finish(True)
        self.assertTrue(has_motion_rules(self.library))
        matches = list(saved("different-view", self.library, reason="inventory conflict",
                             requirement=code.requirement, kind="motion"))
        self.assertEqual(len(matches), 1)
        self.assertEqual(code.version, matches[0].name)
        self.assertFalse(list(saved("different-view", self.library, reason="inventory conflict",
                                    requirement=describe("other object shape"), kind="motion")))
        (second.directory / "candidate/rule.py").write_text("# changed dependency")
        self.assertFalse(second.retained(SimpleNamespace(directory=first.directory, spec=first.spec)))
