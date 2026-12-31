"""Requirement routing, resident memory and actual multi-plugin execution (offline)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from demo import coding_agent, plugin_hooks
from demo.coding_loop import CodingLoop
from demo.plugin_catalog import catalog, compose, describe, memory
from demo.plugin_spec import STAGES, load_spec
from demo.rule_process import RuleProcess
from demo.rule_worker import IMAGES


def component(stage, module):
    return dict(id=stage + "." + module, stage=stage, module=module, change="algorithm")


def write_plugins(job, sources):
    package = job.directory / "candidate"
    spec = dict(schema=1, analysis="Use observed shape and preserve unrelated stages.", plugins=[])
    for stage, module, code in sources:
        spec["plugins"].append(component(stage, module))
        (package / (module + ".py")).write_text(code, encoding="utf-8")
    (package / "plugin.json").write_text(json.dumps(spec), encoding="utf-8")


FIRST = """def adapt(obs, context):
    for k, v in obs.items():
        if k.startswith("observation.images."):
            img = v.copy()
            img[img[...,2] > 150] = (12,70,100)
            obs[k] = img
    return obs
"""
SECOND = FIRST.replace("img[...,2] > 150", "img[...,0] == 12").replace("12,70,100", "226,155,30")


class PluginTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = self.root / "store"
        pixels = np.zeros((32, 32, 3), dtype="B")
        pixels[6:16, 6:16, 2] = 245
        self.obs = {k: pixels.copy() for k in IMAGES}
        self.req = describe("青色八边形目标盒，紫色三角形蛋糕", "target+material")
        self.ctx = dict(kind="vision", reason="target+material", requirement=self.req)

    def job(self, **kw):
        return coding_agent.CodingJob(self.obs, self.ctx, jobs=self.root, library=self.store, **kw)

    def test_text_and_faults_are_distinct(self):
        self.assertEqual(describe("只有颜色变化")["explicit"], ["appearance"])
        self.assertIn("motion", describe("只有颜色变化")["reuse"])
        self.assertIn("geometry", describe("圆形盒")["review"])
        self.assertIn("grasp", describe("三角形蛋糕")["review"])
        self.assertEqual(describe("", "material")["explicit"], [])
        self.assertIn("object_geometry", describe("", "material")["inferred"])
        self.assertEqual(describe("  Cake  ", "material")["id"], describe("cake")["id"])
        self.assertEqual(tuple(compose()), STAGES)
        self.assertEqual(set(catalog()["stages"]), set(STAGES))

    def test_agent_receives_memory_and_emits_a_composition(self):
        job = self.job()
        original_run = coding_agent._run
        prompts = []

        def run(args, cwd, log, seconds, **kwargs):
            if args[0] == "mock-cli":
                prompts.append(args[-1])
                write_plugins(job, [("appearance", "first", FIRST), ("appearance", "second", SECOND)])
            else:
                original_run(args, cwd, log, seconds)

        with patch("demo.coding_agent.shutil.which", return_value="mock-cli"), \
             patch("demo.coding_agent._run", side_effect=run):
            job.generate()
        self.assertTrue(prompts[0].startswith(memory()))
        self.assertEqual((job.directory / "AGENTS.md").read_text(encoding="utf-8"), memory())
        plan = json.loads((job.directory / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["requirement"]["id"], self.req["id"])
        self.assertIn("inventory", plan["edit_candidates"])
        self.assertNotIn("motion", plan["edit_candidates"])
        version = job.promote({"offline_test": True})
        mapping = json.loads((version / "composition.json").read_text(encoding="utf-8"))
        self.assertEqual(mapping["pipeline"]["appearance"][:2], ["appearance.first", "appearance.second"])
        worker = RuleProcess(version, self.ctx)
        self.addCleanup(worker.close)
        after = worker.transform(self.obs)
        self.assertEqual(after[IMAGES[0]][8, 8].tolist(), [226, 155, 30])
        self.assertEqual(self.obs[IMAGES[0]][8, 8].tolist(), [0, 0, 245])
        child = self.job(parent=version)
        self.assertEqual(child.parent.name, version.name)
        self.assertEqual((child.directory / "candidate/second.py").read_text(), SECOND)
        self.ctx["requirement"] = describe("绿色八边形目标盒，只改颜色", "target")
        related = self.job()
        self.assertEqual(related.parent, version)
        self.assertEqual(related.plan["parent_requirement"]["id"], self.req["id"])
        self.assertEqual(load_spec(related.directory, "vision")["analysis"], "")
        self.assertEqual(list(coding_agent.saved("new-layout", self.store,
                              requirement=self.req, reason=self.ctx["reason"], kind="vision")), [version])
        self.assertFalse(list(coding_agent.saved(job.key, self.store, requirement=describe("机械臂改变"))))
        (version / "candidate/plugin.json").write_text("{}")
        self.assertFalse(list(coding_agent.saved(job.key, self.store)))

    def test_stage_order_and_duplicate_ids(self):
        job = self.job()
        write_plugins(job, [("inventory", "a", ""), ("geometry", "b", "")])
        with self.assertRaises(ValueError):
            load_spec(job.directory, "vision")
        write_plugins(job, [("appearance", "a", ""), ("appearance", "a", "")])
        with self.assertRaises(ValueError):
            load_spec(job.directory, "vision")
        write_plugins(job, [("verification", "a", "")])
        with self.assertRaises(ValueError):
            load_spec(job.directory, "vision")

    @patch.dict(os.environ, {"A3_CODING_AGENT": "1"})
    def test_all_structural_stages_on_one_controller(self):
        loop = CodingLoop(lambda *a, **kw: None)
        self.addCleanup(loop.close)
        boxes = torch.tensor([[[.1,.1,0.,.063,.035,5.,.006]]])
        vision = SimpleNamespace(_target_pose=lambda n: (boxes, torch.ones(1, 1), torch.ones(1, 1)))
        plan = dict(valid=torch.ones(1, 1), source_center=torch.ones(1, 3), target_center=torch.ones(1, 3))
        ctrl = SimpleNamespace(planner=SimpleNamespace(forward=lambda p: plan),
            release_verifier=SimpleNamespace(forward=lambda profile, *args: profile))
        policy = SimpleNamespace(agent=SimpleNamespace(code=loop),
            actor=SimpleNamespace(base=SimpleNamespace(vision=vision, control=ctrl)))
        plugin_hooks.bind(policy)
        v = self.job()
        write_plugins(v, [
            ("geometry", "rim", "def refine(d,c):\n b=d['boxes']; b[...,3] -= .002; return {'boxes':b}"),
            ("inventory", "count", "def refine(d,c):\n return {'source_occupancy': d['source_occupancy']*.75}"),
        ])
        loop.vision = RuleProcess(v.directory, self.ctx)
        out = vision._target_pose(torch.ones(1, 1, 3, 3))
        self.assertAlmostEqual(float(out[0][0, 0, 3]), .061, places=5)
        self.assertAlmostEqual(float(boxes[0, 0, 3]), .063, places=5)
        updated = policy._refine_inventory({"source_occupancy":torch.ones(1,4,20)})
        self.assertEqual(float(updated["source_occupancy"].mean()), .75)
        self.assertEqual(loop.observed_stock, 80)
        loop.phase = 12
        inputs = (torch.ones(1, 4),)*7
        ctrl.planner.forward({})
        ctrl.release_verifier.forward(*inputs)
        self.ctx = dict(kind="motion", reason="placement not confirmed")
        job = self.job(samples=loop.samples, active=[loop.vision.spec], action=np.zeros(14))
        self.assertIn("class PacketReleaseVerifier", coding_agent.instructions(job, ""))
        write_plugins(job, [
            ("grasp", "grip", "def refine(d,c):\n return {'source_center':d['source_center']+.001}"),
            ("placement", "place", "def refine(d,c):\n return {'target_center':d['source_center']+.002}"),
            ("verification", "profile", "def refine(d,c):\n return {'profile':d['profile']*.92}"),
        ])
        job.check()
        loop.pending = job
        loop.motion = RuleProcess(job.directory, self.ctx)
        loop.waiting_stage = "verification"
        self.assertTrue(policy._pending_verifier())
        result = ctrl.planner.forward({})
        self.assertAlmostEqual(float(result["target_center"][0,0]), 1.003, places=5)
        self.assertAlmostEqual(float(ctrl.release_verifier.forward(*inputs).mean()), .92, places=5)
        self.assertFalse(policy._pending_verifier())
        self.assertFalse(self.store.exists())
        loop.placed(1)
        self.assertFalse(self.store.exists())
        loop.finish(True)
        self.assertEqual(loop.status, "saved")
        combined = json.loads((self.store / loop.version / "composition.json").read_text())
        self.assertIn("geometry.rim", combined["pipeline"]["geometry"])
        self.assertIn("placement.place", combined["pipeline"]["placement"])
        self.assertEqual(loop.report()["pipeline"], combined["pipeline"])

    def test_independent_followup_keeps_applied_inventory(self):
        self.ctx = dict(kind="motion", reason="inventory conflict")
        first = self.job()
        program = "def refine(data, context):\n    return {}"
        first._write_reply('{"stages":["inventory"],"lifetime":"episode"}\n```python\n'
                           + program + '\n```', coding_agent._digest(first.directory / "candidate"))
        self.ctx = dict(kind="motion", reason="placement not confirmed", retain_stages=["inventory"])
        next_job = self.job(parent=first.directory)
        package = next_job.directory / "candidate"
        old_source = (package / "rule.py").read_bytes()
        next_job._write_reply('{"stages":["verification"],"lifetime":"episode"}\n```python\n'
                              + program + '\n```', coding_agent._digest(package))
        entries = load_spec(next_job.directory, "motion")["plugins"]
        self.assertEqual([p["stage"] for p in entries], ["inventory", "verification"])
        self.assertNotEqual(entries[0]["module"], entries[1]["module"])
        self.assertEqual((package / "rule.py").read_bytes(), old_source)
        self.assertTrue((package / (entries[1]["module"] + ".py")).is_file())

    def test_reject_invalid_profile(self):
        self.ctx = dict(kind="motion", reason="placement not confirmed")
        job = self.job(samples={"verification":{"profile":np.ones(3)}})
        write_plugins(job, [("verification", "bad", "def refine(d,c):\n return {'confirmed':1}")])
        with self.assertRaisesRegex(RuntimeError, "cannot replace confirmed"):
            job.check()

    def test_reject_positive_release_on_static_inputs(self):
        self.ctx = dict(kind="motion", reason="placement not confirmed")
        job = self.job(samples={"verification": {"profile": np.ones(4), "before_profile": np.zeros(4)}})
        write_plugins(job, [
            ("verification", "flat", "def refine(d,c):\n return {'profile':d['profile']*0+1}")])
        with self.assertRaisesRegex(RuntimeError, "unchanged profile"):
            job.check()

    @patch.dict(os.environ, {"A3_CODING_AGENT": "1"})
    def test_feedback_can_correct_appearance_and_motion_in_one_trial(self):
        loop = CodingLoop(lambda *a, **kw: None)
        self.addCleanup(loop.close)
        first = self.job()
        write_plugins(first, [("appearance", "mask", FIRST)])
        loop.vision = RuleProcess(first.directory, self.ctx)
        adapted = loop.apply_view(self.obs, 0)
        self.assertEqual(adapted[IMAGES[0]][8, 8].tolist(), [12, 70, 100])
        self.ctx = dict(kind="motion", reason="slipped")
        action = np.full(14, .15)
        job = coding_agent.CodingJob(adapted, self.ctx, action=action, jobs=self.root, library=self.store,
                                    active_directory=first.directory, active=[loop.vision.spec])
        hue = SECOND.replace("img[...,0] == 12", "img[...,0] > 9")
        write_plugins(job, [("appearance", "edge", hue),
                            ("motion", "grip", "def control(a,o,c):\n a[:3]*=.6; return a")])
        spec = job.directory / "candidate/plugin.json"
        spec.write_text(json.dumps(dict(json.loads(spec.read_text()), scope="pipeline")))
        job.check()
        loop.motion = RuleProcess(job.directory, self.ctx)
        loop.pending = job
        after = loop.apply_view(self.obs, 1)
        self.assertEqual(after[IMAGES[0]][8, 8].tolist(), [226, 155, 30])
        self.assertEqual(loop.motion.applied, {"appearance"})
        loop.placed(1)
        self.assertFalse(self.store.exists())
        loop.missed("slipped")
        self.assertEqual(loop.apply_view(self.obs, 1)[IMAGES[0]][8, 8].tolist(), [12, 70, 100])

    @patch.dict(os.environ, {"A3_CODING_AGENT": "1"})
    def test_feedback_package_can_extend_active_inventory_and_placement(self):
        loop = CodingLoop(lambda *a, **kw: None)
        self.addCleanup(loop.close)
        vision = SimpleNamespace(_target_pose=lambda n: None)
        ctrl = SimpleNamespace(planner=SimpleNamespace(forward=lambda p: dict(
            valid=torch.ones(1), target_center=torch.ones(1, 3))),
            release_verifier=SimpleNamespace(forward=lambda *args: None))
        policy = SimpleNamespace(agent=SimpleNamespace(code=loop),
            actor=SimpleNamespace(base=SimpleNamespace(vision=vision, control=ctrl)))
        plugin_hooks.bind(policy)
        v = self.job()
        write_plugins(v, [("inventory", "first",
            "def refine(d,c):\n return {'source_occupancy':d['source_occupancy']*.8}")])
        loop.vision = RuleProcess(v.directory, self.ctx)
        raw = {"source_occupancy": torch.ones(1, 4, 20)}
        policy._refine_inventory(raw)
        ctrl.planner.forward({})
        self.ctx = dict(kind="motion", reason="slipped")
        follow = self.job(samples=loop.samples, active_directory=v.directory)
        self.assertTrue((follow.directory / "active/first.py").exists())
        write_plugins(follow, [
            ("inventory", "second", "def refine(d,c):\n return {'source_occupancy':d['source_occupancy']*.75}"),
            ("placement", "offset", "def refine(d,c):\n return {'target_center':d['target_center']+.001}")])
        spec = follow.directory / "candidate/plugin.json"
        spec.write_text(json.dumps(dict(json.loads(spec.read_text()), scope="pipeline")))
        follow.check()
        loop.pending = follow
        loop.motion = RuleProcess(follow.directory, self.ctx)
        out = policy._refine_inventory(raw)
        self.assertAlmostEqual(float(out["source_occupancy"].mean()), .6, places=5)
        self.assertAlmostEqual(float(loop.samples["inventory"]["source_occupancy"].mean()), .8, places=5)
        self.assertAlmostEqual(float(ctrl.planner.forward({})["target_center"][0,0]), 1.001, places=5)
        self.assertEqual(loop.motion.applied, {"inventory", "placement"})
        loop.missed("slipped")
        self.assertAlmostEqual(float(policy._refine_inventory(raw)["source_occupancy"].mean()), .8, places=5)
        self.assertFalse(self.store.exists())


if __name__ == "__main__":
    unittest.main()
