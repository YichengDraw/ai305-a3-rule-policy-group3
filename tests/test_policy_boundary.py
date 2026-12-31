"""Public inputs, simulated truth separation and free-form policy programs."""
from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from demo.coding_agent import CodingJob
from demo.policy_process import pack_observation, read_observation
from demo.public_contract import IMAGES, PUBLIC, check_candidate, check_source, private_command, worker_env
from demo.rule_process import RuleProcess
from demo.task_program import Revision, sources


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.obs = {name: np.full((8, 8, 3), 75, np.uint8) for name in IMAGES}
        self.obs.update({"observation.eef_pose": np.arange(14, dtype=np.float32),
                         "observation.state": np.zeros(16), "observation.velocity": np.ones(16),
                         "observation.force": np.zeros(18), "time": 1., "safety_stop": False,
                         "scenario_metrics": object(), "observation.truth": object(),
                         "cookie_positions": object(), "env": object(), "seed": object()})

    def test_wire_keeps_exact_sensor_data_and_drops_private_objects(self):
        self.obs[IMAGES[-1]].fill(0)
        fields, parts = pack_observation(self.obs)
        result = read_observation(BytesIO(b"".join(parts)), json.loads(json.dumps(fields)))
        self.assertEqual(set(result), set(PUBLIC))
        for k, v in result.items():
            np.testing.assert_array_equal(v, self.obs[k])
            if isinstance(v, np.ndarray):
                self.assertEqual(v.dtype, self.obs[k].dtype)
                self.assertFalse(np.shares_memory(v, self.obs[k]))

    def test_no_private_sources_or_launch_metadata(self):
        published = {p.stem for p in sources()}
        self.assertTrue({"vision", "demo_policy", "source_reader", "release_verifier"} <= published)
        self.assertFalse({"scene_session", "fast_local", "source_spacing", "server", "live_scene",
                          "evaluate", "policy_worker", "policy_process", "public_contract"} & published)
        with patch.dict(os.environ, {"A3_TRUE_POSES":"secret", "A3_SCENARIO":"secret",
                                     "A3_CODING_AGENT":"1", "SEED":"42"}):
            env = worker_env()
            self.assertEqual(env["A3_CODING_AGENT"], "1")
            self.assertFalse({"A3_TRUE_POSES", "A3_SCENARIO", "SEED", "PYTHONPATH"} & env.keys())

    def test_results_are_outside_the_editor_workspace(self):
        self.assertTrue(private_command(r"Get-Content outputs\rua-evaluations\abc\result.json"))
        self.assertTrue(private_command("cat observed_steps.jsonl"))
        self.assertFalse(private_command("cat incident.json"))

    def test_editor_can_replace_the_algorithm_without_access_to_scene_files(self):
        job = CodingJob(self.obs, dict(kind="motion", reason="probe", seed=9, env=object(),
                                       history=[dict(scenario_metrics=object(), phase=3)]),
                        jobs=self.folder / "jobs", library=self.folder / "library")
        def cli(args, cwd, log, seconds, **kwargs):
            self.assertNotEqual(cwd, job.directory)
            self.assertTrue((cwd / "source/demo/demo_policy.py").is_file())
            self.assertFalse((cwd / "source/demo/fast_local.py").exists())
            self.assertFalse((cwd / "source/demo/source_spacing.py").exists())
            self.assertFalse((cwd / "evaluation").exists())
            self.assertFalse((cwd / "learned_rules").exists())
            incident = json.loads((cwd / "incident.json").read_text())
            self.assertEqual(incident["history"], [{"phase": 3}])
            self.assertNotIn("seed", incident)
            with np.load(cwd / "frame.npz", allow_pickle=False) as f:
                self.assertFalse({"cookie_positions", "env", "observation.truth"} & set(f.files))
            (cwd / "source/demo/demo_policy.py").write_text("not a submitted plugin")
            (cwd / "candidate/core").mkdir()
            (cwd / "candidate/core/flow.py").write_text(
                "def compose(Base):\n    class Custom(Base):\n"
                "        def act(self, obs, task=''):\n"
                "            return self.decide(obs['observation.eef_pose'])\n    return Custom\n")
            (cwd / "candidate/plugin.json").write_text(json.dumps(
                dict(schema=1, analysis="custom control", plugins=[], program={"entry": "flow"})))
        with patch("demo.coding_agent.shutil.which", return_value="mock"), \
                patch("demo.coding_agent._run", side_effect=cli):
            job.generate()
        self.assertEqual(job.spec["program"], {"entry":"flow"})
        self.assertIn("def compose", (job.directory / "candidate/core/flow.py").read_text())
        self.assertNotIn("not a submitted plugin",
                         (job.directory / "source/demo/demo_policy.py").read_text(encoding="utf8"))

    def test_editor_command_reading_evaluation_invalidates_the_reply(self):
        job = CodingJob(self.obs, dict(kind="vision", reason="probe"),
                        jobs=self.folder / "jobs", library=self.folder / "library")
        def cli(args, cwd, log, seconds, **kwargs):
            (cwd / "candidate/rule.py").write_text("def adapt(obs, context): return obs")
            item = dict(type="command_execution", command="Get-Content evaluation/hidden/run.json")
            log.write_text(json.dumps(dict(type="item.completed", item=item)))
        with patch("demo.coding_agent.shutil.which", return_value="mock"), \
                patch("demo.coding_agent._run", side_effect=cli), \
                self.assertRaisesRegex(ValueError, "discarding"):
            job.generate()
        self.assertTrue(job.session.cancel.is_set())
        self.assertFalse(hasattr(job, "checked_hash"))

    def test_private_dependencies_fail_even_in_nested_helpers_and_flow(self):
        pkg = self.folder / "candidate"
        (pkg / "core").mkdir(parents=True)
        for code in ("from demo import live_scene", "import mujoco as physics",
                     "import a3_dual_arm_sim", "from . import source_spacing",
                     "def leak(x): return x.data.xpos", "def leak(x): return x['scenario_metrics']",
                     "getattr(x, 'cookie_positions')", "__import__('demo.scene_session')"):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "simulator state"):
                (pkg / "core/flow.py").write_text(code)
                check_candidate(pkg)
        check_source("def estimate(rgb, pose): return pose['target_pose'] + rgb.mean()", "estimate")

    def test_source_edit_cannot_import_simulation_before_class_construction(self):
        program = dict(edits=[dict(module="demo.demo_policy", old="from .plugin_spec import NATIVE",
                                   new="from demo.scene_session import InteractiveCookieSession")])
        original = tuple(sys.meta_path)
        with self.assertRaisesRegex(ValueError, "simulator state"):
            Revision.prepare([(self.folder, {"program": program})])
        self.assertEqual(tuple(sys.meta_path), original)

    def test_dynamic_import_and_run_file_blocked_inside_real_plugin_process(self):
        pkg = self.folder / "candidate"
        pkg.mkdir()
        (pkg / "__init__.py").touch()
        (self.folder / "run.json").write_text('{"private": 123}')
        for code, reason in (("import importlib\nimportlib.import_module('a3_dual_' + 'arm_sim')",
                              "simulation module unavailable"),
                             ("open('run.' + 'json').read()", "evaluation records")):
            (pkg / "rule.py").write_text(code + "\ndef adapt(obs, context): return obs\n")
            with self.subTest(code=code):
                worker = RuleProcess(self.folder, {"kind": "vision"})
                try:
                    with self.assertRaisesRegex(RuntimeError, reason):
                        worker.transform(self.obs)
                finally:
                    worker.close()

    def test_runtime_guard_without_simulator(self):
        code = """
import sys, importlib
from pathlib import Path
from demo.public_contract import install_boundary
install_boundary(Path.cwd())
assert 'mujoco' not in sys.modules
for name in ['demo.scene_session','demo.fast_local','a3_dual_arm_sim','mujoco']:
    try: importlib.import_module(name)
    except ImportError as exc: assert 'unavailable' in str(exc), str(exc)
    else: raise AssertionError(name)
try: open('evaluation/mac390/duo390/run.json')
except PermissionError: pass
else: raise AssertionError('scene was readable')
"""
        p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                           cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
