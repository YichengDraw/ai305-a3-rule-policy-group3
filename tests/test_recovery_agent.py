"""Offline tests for Agent rule generation, validation and rollback."""
from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from demo import recovery_planner
from demo.recovery_agent import Evidence, RecoveryAgent
from demo.recovery_policy import make_agent_policy
from demo.recovery_vision import FRONT, WRIST, VisionRule, hypotheses, support
from native_nn.vision import project_np

SOURCE = (.15, .33)
BOX = (.07, .10, 0, .063, .035)
GOOD = Evidence(SOURCE, (BOX[:2],), 32)


def frame():
    img = np.full((256, 256, 3), [133, 80, 40], np.uint8)

    def paint(center, half, rgb):
        xy = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * half + center
        uv = project_np(np.column_stack((xy, np.full(4, .776))))
        cv2.fillConvexPoly(img, np.rint(uv).astype(np.int32), rgb)

    paint(SOURCE, (.125, .107), (24, 65, 250))
    paint(SOURCE, (.105, .085), (12, 200, 157))
    paint(BOX[:2], (.069, .041), (190, 20, 165))
    return img


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.agent = RecoveryAgent()
        self.obs = {FRONT: frame(), WRIST: frame(), "private": object()}

    def test_scene_rules_and_midrun_refresh(self):
        image = self.obs[FRONT].copy()
        rule = next(hypotheses(image, ["calibration"]))
        self.assertEqual(len(rule.trays), 2)
        self.assertTrue(rule.material)
        result = self.agent.check_view(self.obs, self.obs, SOURCE, [BOX])
        self.assertIsNotNone(self.agent.vision)
        stock, rims = support(result[FRONT], SOURCE, [BOX])
        self.assertGreater(stock, .9)
        self.assertGreater(min(rims), .8)
        np.testing.assert_array_equal(self.obs[FRONT], image)
        self.assertFalse(np.shares_memory(result[WRIST], self.obs[WRIST]))

    def test_no_box_no_invented_material(self):
        blank = np.zeros((256, 256, 3), np.uint8)
        self.assertEqual(list(hypotheses(blank, ["material"])), [])

    def test_rejects_regression_or_impossible_pose(self):
        previous = Evidence(SOURCE, (BOX[:2],), 0)
        self.assertTrue(GOOD.improves(previous))
        self.assertFalse(GOOD.improves(GOOD))
        for candidate in (Evidence(), Evidence(SOURCE, (), 12),
                          Evidence((.21, .33), (BOX[:2],), 10),
                          Evidence(SOURCE, ((float("nan"), .09),), 20)):
            self.assertFalse(candidate.improves(previous))

    @patch.dict(os.environ, {"A3_AGENT_MODEL": ""})
    def test_rejected_trials_replay_original(self):
        seen = []

        def replay(obs):
            seen.append(obs)
            if obs is self.obs:
                return np.zeros(14), Evidence()
            return np.full(14, np.nan), GOOD

        action = self.agent.recover(self.obs, Evidence(), None, replay)
        self.assertEqual(len(seen), 3)
        self.assertIs(seen[-1], self.obs)
        self.assertIsNone(self.agent.vision)
        self.assertTrue(np.isfinite(action).all())

    def test_budget(self):
        def fail(_):
            self.fail("no trial permitted")
        action = np.zeros(14)
        self.assertIs(RecoveryAgent(0).recover(self.obs, Evidence(), action, fail), action)

    @patch.dict(os.environ, {"A3_AGENT_MODEL": ""})
    def test_bad_cv_candidate_can_retry(self):
        attempts = []

        def replay(obs):
            attempts.append(obs)
            if len(attempts) == 1:
                raise cv2.error("bad trial")
            return np.zeros(14), GOOD

        self.agent.recover(self.obs, Evidence(), None, replay)
        self.assertEqual(len(attempts), 2)
        self.assertIsNotNone(self.agent.vision)
        self.assertGreater(self.agent.vision_ms, 0)

    def test_stall_trial_is_bounded(self):
        obs = {"observation.eef_pose": [.1, .2, .90]}
        for _ in range(18):
            self.agent.command(np.full(14, .4), obs, 1, 1.)
        self.assertEqual(self.agent.gain, 1.)
        self.assertEqual([e["decision"] for e in self.agent.events],
                         ["shorter travel steps", "restored travel"])

    @patch.dict(os.environ, {"A3_AGENT_MODEL": "test-model", "A3_AGENT_PORT": "1234"})
    @patch("demo.recovery_planner.HTTPConnection")
    def test_local_planner_receives_only_views_and_rule_evidence(self, connection):
        conn = connection.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({"choices": [{"message": {
            "content": '{"material":[12,200,157],"seal":3}'}}]}).encode()
        rule = recovery_planner.propose(self.obs, Evidence(), [], 2)
        self.assertIsInstance(rule, VisionRule)
        self.assertEqual(rule.seal, 3)
        connection.assert_called_once_with("127.0.0.1", 1234, timeout=2)
        self.assertNotIn("private", conn.request.call_args.args[2])
        conn.close.assert_called_once()

    def test_rejects_unbounded_or_executable_rules(self):
        for rule in ({"trays": [[0, 0, 0]]}, {"seal": 11}, {"tolerance": float("nan")},
                     {"material": [1, 1, 500]}, {"command": "restart"},
                     {"material": [100, 0, 20], "trays": [[100, 0, 20]]}):
            with self.assertRaises(ValueError):
                recovery_planner.parse_rule(rule)

    def test_gain_feedback_and_gripper_invariance(self):
        pose = np.array([.1, .1, .90])
        base = np.zeros(14)
        base[[0, 6, 13]] = [.4, -.75, 1.]
        obs = {"observation.eef_pose": pose}
        for _ in range(6):
            action = self.agent.command(base, obs, 1, 1.)
            pose[0] += .02
        self.assertAlmostEqual(action[0], .2)
        np.testing.assert_array_equal(action[3:], base[3:])
        self.assertEqual(base[0], .4)
        for _ in range(6):
            pose[0] += action[0] * .025
            action = self.agent.command(base, obs, 1, 1.)
        self.assertEqual(self.agent.gain, 1.)

    def test_pickup_feedback(self):
        agent = self.agent
        agent.missed("slipped")
        agent.missed("slipped")
        base = np.full(14, .5)
        obs = {"observation.eef_pose": [0., 0., .76]}
        self.assertLess(agent.command(base, obs, 7, 1.)[2], base[2])
        self.assertIs(agent.command(base, obs, 5, 1.), base)
        agent.missed("slipped")
        self.assertIsNone(agent.motion)
        agent.missed("group_fail")
        agent.missed("group_fail")
        self.assertLess(agent.command(base, obs, 4, 1.)[2], base[2])
        agent.placed(1)
        self.assertEqual(agent.failures, 0)

    @patch("demo.recovery_policy.make_demo_policy")
    def test_frozen_and_disabled_bypass(self, original):
        self.assertIs(make_agent_policy("frozen"), original.return_value)
        with patch.dict(os.environ, {"A3_RECOVERY_AGENT": "0"}):
            self.assertIs(make_agent_policy(), original.return_value)


if __name__ == "__main__":
    unittest.main()
