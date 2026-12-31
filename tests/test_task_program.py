"""Run real program loading and controller swaps with task-independent fixtures."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from demo import coding_agent
from demo.demo_policy import policy_needs_vision_cameras
from demo.plugin_catalog import compose, describe, focused_plan
from demo.plugin_hooks import task_workload
from demo.plugin_spec import load_spec
from demo.recovery_policy import RecoveryPolicy
from demo.rule_process import RuleProcess
from demo.rule_worker import IMAGES
from demo.task_program import DEFAULT_ORDER, Revision
import native_nn.vision as stock


FLOW = """
import numpy as np
from native_nn.vision import SOURCE_HALF
def compose(Base):
    class Inspect(Base):
        def task_cameras(self, obs):
            return {"front"} if obs["capture"] else set()
        def task_observation(self):
            return dict(task_faults=() if self.inspected else ("not inspected",))
        def act(self, observation, task=""):
            self.inspected = observation["capture"]
            self.recorded_extent = SOURCE_HALF
            return np.zeros(14)
    return Inspect
"""


class ProgramTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"A3_CODING_AGENT": "reuse", "A3_REQUIREMENT": ""})
        env.start()
        self.addCleanup(env.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.ctx = dict(kind="motion", reason="probe", batches=0)

    def package(self, name, recipe, flow=None):
        directory = self.path / name
        pkg = directory / "candidate"
        (pkg / "core").mkdir(parents=True)
        if flow:
            (pkg / "core/flow.py").write_text(flow, encoding="utf8")
        spec = dict(schema=1, scope="pipeline", analysis="probe", plugins=[], program=recipe)
        (pkg / "plugin.json").write_text(json.dumps(spec), encoding="utf8")
        return directory

    def test_preload_does_not_touch_live_state_until_activation(self):
        path = self.package("warm", {"entry": "flow"}, FLOW)
        policy = RecoveryPolicy(hw_speed=2.0)
        self.addCleanup(policy.close)
        code = policy.agent.code
        prepared = code.preload([], path, dict(self.ctx, speed=2.0))
        self.addCleanup(prepared.close)
        self.assertIsNone(policy._revision)
        self.assertFalse(hasattr(policy, "task_cameras"))
        policy.state["batches"].fill_(4)
        with patch.object(Revision, "prepare", side_effect=AssertionError("duplicate compilation")):
            code._install(path, self.ctx, None, prepared=prepared)
        self.assertEqual(policy.state["batches"].item(), 4)
        self.assertTrue(hasattr(policy, "task_cameras"))
        self.assertIsNone(prepared.prepared_core)

    def test_changed_goal_requires_measured_progress_and_a_task_program(self):
        policy = RecoveryPolicy(hw_speed=1.)
        self.addCleanup(policy.close)
        code = policy.agent.code
        code.set_requirement("sort 2 objects by color")
        obs = {"capture": True}
        for i, impl in enumerate((FLOW, FLOW.replace("        def act(",
                "        def task_progress(self, observation):\n"
                "            return dict(visible=True, required=2, matched=2, extra=0, violations=0)\n"
                "        def act("))):
            path = self.package("proposed" + str(i), {"entry": "flow"}, impl)
            code.trial = RuleProcess(path, self.ctx)
            self.addCleanup(code.trial.close)
            policy._configure((code.trial,), initial=True)
            if not i:
                with self.assertRaisesRegex(ValueError, "task_progress"):
                    policy._replay(obs)
            else:
                _, view = policy._replay(obs)
                self.assertFalse(view.faults())
                self.assertFalse(code.goal.satisfied)
                for _ in range(3):
                    code.goal.update(policy._core.task_progress(obs))
                self.assertTrue(code.goal.satisfied)
        code.trial = None

    def test_combined_program_is_local_and_migrates_state(self):
        spec = dict(entry="flow", order=list(DEFAULT_ORDER),
                    bindings={"native_nn.vision": {"SOURCE_HALF": [.115, .12]}})
        path = self.package("inspect", spec, FLOW)
        policy = RecoveryPolicy(hw_speed=2.5)
        self.addCleanup(policy.close)
        policy.state["batches"].fill_(3)
        loop = policy.agent.code
        old = stock.SOURCE_HALF
        loop._install(path, self.ctx, None)
        prefix = policy._revision.namespace.prefix
        self.assertEqual(policy.state["batches"].item(), 3)
        self.assertEqual(policy._hw_speed, 2.5)
        self.assertIsNone(loop.motion.proc)
        self.assertTrue(policy_needs_vision_cameras(policy, {"capture": True}))
        self.assertFalse(policy_needs_vision_cameras(policy, {"capture": False}))
        obs = {"capture": True, "observation.eef_pose": np.zeros(14),
               "observation.force": np.zeros(18), "observation.state": np.zeros(16)}
        self.assertTrue(np.array_equal(policy.act(dict(obs, safety_stop=True)), np.zeros(14)))
        self.assertFalse(hasattr(policy, "inspected"))
        self.assertTrue(np.array_equal(policy.act(obs), np.zeros(14)))
        self.assertEqual(policy.recorded_extent, (.115, .12))
        self.assertEqual(stock.SOURCE_HALF, old)
        loop.missed("probe")
        self.assertIsNone(loop.motion)
        self.assertEqual(policy.state["batches"].item(), 3)
        self.assertFalse(hasattr(policy, "inspected"))
        self.assertFalse(any(name.startswith(prefix) for name in sys.modules))
        policy.reset()
        self.assertEqual(policy.state["batches"].item(), 0)

    def test_multiple_layers_replace_modules_before_dependent_imports(self):
        a = self.package("a", {"order": ["calibration"]})
        file = a / "candidate/core/demo/plugin_util.py"
        file.parent.mkdir()
        file.write_text("def measure(): return 40\n")
        b = self.package("b", {"edits": [dict(module="demo.plugin_util",
                      old="return 40", new="return 41")], "entry": "flow"},
                      "from .plugin_util import measure\ndef compose(Base):\n"
                      "    class New(Base):\n        measured = measure()\n    return New\n")
        layers = [(d, load_spec(d, "motion")) for d in (a, b)]
        rev = Revision.prepare(layers)
        self.addCleanup(rev.close)
        self.assertEqual(rev.policy_type.measured, 41)
        doc = importlib.import_module(rev.namespace.prefix + ".demo.demo_policy")
        self.assertEqual([key for key, _ in doc.NATIVE], ["calibration"])
        stages = compose(*(s for _, s in layers))
        self.assertEqual(stages["program"], ["calibration", "demo.plugin_util", "flow"])
        self.assertNotIn("mac390.wide_rgb", stages["appearance"])

    def test_bad_change_leaves_controller_untouched(self):
        policy = RecoveryPolicy()
        self.addCleanup(policy.close)
        core = policy._core
        before = list(sys.meta_path)
        for n, program in enumerate((
                {"order": ["absent"]},
                {"bindings": {"native_nn.vision": {"UNDEFINED": 4}}},
                {"edits": [dict(module="native_nn.vision", old="now absent", new="replacement")]},
                {"entry": "flow"})):
            path = self.package(str(n), program)
            with self.assertRaises(ValueError):
                policy.agent.code._install(path, self.ctx, None)
            self.assertIs(core, policy._core)
            self.assertIsNone(policy.agent.code.motion)
            self.assertEqual(before, sys.meta_path)

    def test_model_reply_and_publication_include_core_sources(self):
        obs = {k: np.zeros((32, 32, 3), np.uint8) for k in IMAGES}
        job = coding_agent.CodingJob(obs, self.ctx, jobs=self.path / "jobs", library=self.path / "rules")
        pkg = job.directory / "candidate"
        header = dict(stages=[], program={"entry": "flow"}, analysis="change control sequence")
        job._write_reply(json.dumps(header) + "\n```python\n" + FLOW + "\n```", coding_agent._digest(pkg))
        job.spec = load_spec(job.directory, "motion")
        job.checked_hash = coding_agent._digest(pkg)
        version = job.promote({"episode_success": True})
        self.assertEqual(list(coding_agent.saved(job.key, job.library)), [version])
        self.assertEqual(RuleProcess(version, self.ctx).program, {"entry": "flow"})
        (version / "candidate/core/flow.py").write_text("# changed")
        self.assertEqual(list(coding_agent.saved(job.key, job.library)), [])
        self.assertFalse((job.directory / "source/demo/scene_session.py").exists())
        self.assertTrue((job.directory / "source/demo/bundle.py").exists())

    def test_planning_depends_on_requirement_not_failure_kind(self):
        req = describe("object shape", "material")
        a, b = (focused_plan(req, kind) for kind in ("vision", "motion"))
        self.assertEqual(a["program"], b["program"])
        self.assertTrue({"layout", "contact", "planning", "release"} <= set(a["program"]["review"]))
        self.assertIn("grasp", a["edit_candidates"])

    def test_progress_ignores_prefill_and_works_without_a_fixed_grid(self):
        import torch
        state = dict(target_quota_mask=torch.tensor([1., 1., 1., 1., 0., 1., 1.]),
                     target_committed=torch.tensor([1., 0., 1., 0., 1., 0., 0.]),
                     initial_target_mask=torch.tensor([0., 1., 1., 0., 0., 0., 0.]),
                     count=torch.tensor([2.]))
        self.assertEqual(task_workload(SimpleNamespace(state=state)), (3, 2))
        self.assertIsNone(task_workload(SimpleNamespace(state={})))
