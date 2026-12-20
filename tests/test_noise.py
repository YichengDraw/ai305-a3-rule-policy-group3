"""Run with python -m unittest discover -s tests -p test_noise.py."""

import unittest
from dataclasses import asdict

import numpy as np

from evaluation.noise import Channel, FAMILIES, FORCE, IMAGES, LEVELS, Noise, POSE, STATE, preset
from evaluation.noise_guards import PacedControl, bilateral, left_fk
from evaluation.noise_summary import summarize


def sample():
    return {
        STATE: np.linspace(0, 1, 16, dtype=np.float32),
        "observation.velocity": np.zeros(16, dtype=np.float32),
        FORCE: np.arange(18, dtype=np.float32),
        POSE: np.tile(np.array([0.1, 0.2, 0.9, 1, 0, 0, 0], np.float32), 2),
        **{key: np.full((48, 48, 3), 128, np.uint8) for key in IMAGES},
        "time": 0.1,
        "safety_stop": False,
    }


class NoiseTests(unittest.TestCase):
    def test_clean_and_no_mutation(self):
        obs = sample()
        action = np.linspace(-1, 1, 14)
        for spec in (Noise(), preset("mixed", "high")):
            c = Channel(spec, 89)
            frame = c.observe(obs, 0)
            actual = c.transmit(action, obs[STATE])
            self.assertEqual(set(frame), set(obs))
            if not spec.rgb_dn:
                np.testing.assert_array_equal(actual, action)
            for k, v in obs.items():
                if not spec.rgb_dn or k in ("time", "safety_stop", STATE, "observation.velocity"):
                    np.testing.assert_array_equal(frame[k], v)
            np.testing.assert_array_equal(action, np.linspace(-1, 1, 14))
            for k, v in sample().items():
                np.testing.assert_array_equal(obs[k], v)

    def test_sensor_ranges_and_repeatability(self):
        obs = sample()
        for family in FAMILIES:
            for level in LEVELS:
                a, b = (Channel(preset(family, level), 123) for _ in range(2))
                for step in range(2):
                    one, two = a.observe(obs, step), b.observe(obs, step)
                    for key in obs:
                        np.testing.assert_array_equal(one[key], two[key])
                    self.assertEqual(one[IMAGES[0]].dtype, np.uint8)
                    self.assertEqual(one[POSE].dtype, np.float32)
                    self.assertTrue(np.all(one[FORCE][12:16] >= 0))
                    np.testing.assert_array_equal(one[FORCE][16:], obs[FORCE][16:])
                    q = one[POSE].reshape(2, 7)[:, 3:]
                    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)

    def test_episode_bias_is_constant(self):
        c = Channel(preset("bias", "mid"), 45)
        a, b = (c.observe(sample(), t)[POSE] for t in (0, 1))
        np.testing.assert_array_equal(a, b)
        d = (a - sample()[POSE]).reshape(2, 7)
        np.testing.assert_allclose(np.linalg.norm(d[:, :3], axis=1), 0.002, atol=1e-7)
        np.testing.assert_array_equal(d[:, 3:], 0)

    def test_rgb_is_lazy_and_independent_of_access_order(self):
        obs = sample()
        reads = []

        def render(name):
            reads.append(name)
            return obs["observation.images." + name]

        a, b = (Channel(Noise(rgb_dn=8), 42) for _ in range(2))
        x, y = a.observe(obs, 0, render), b.observe(obs, 0)
        self.assertEqual(reads, [])
        self.assertIs(x.get(IMAGES[1]), x[IMAGES[1]])
        self.assertEqual(reads, ["left_wrist"])
        _ = y[IMAGES[0]]
        np.testing.assert_array_equal(x[IMAGES[1]], y[IMAGES[1]])
        self.assertAlmostEqual(float(x[IMAGES[1]].std()), 8.0, delta=0.3)
        self.assertFalse(np.array_equal(x[IMAGES[1]], a.observe(obs, 1)[IMAGES[1]]))

    def test_delay_fifo_and_initial_hold(self):
        c = Channel(Noise(delay_steps=2), 13)
        state = sample()[STATE]
        commands = [np.full(14, f) for f in (0.2, 0.4, 0.6, 0.8)]
        received = [c.transmit(x, state) for x in commands]
        for action in received[:2]:
            np.testing.assert_array_equal(action.reshape(2, 7)[:, :6], 0)
            np.testing.assert_allclose(action[[6, 13]], state[[7, 15]] * 2 - 1)
        np.testing.assert_array_equal(received[2:], commands[:2])

    def test_filter_receives_corrupted_pixels(self):
        obs = sample()
        noisy = Channel(Noise(rgb_dn=8), 40).observe(obs, 1)
        smooth = Channel(Noise(rgb_dn=8), 40).observe(obs, 1, image_filter=bilateral)
        np.testing.assert_array_equal(smooth[IMAGES[0]], bilateral(noisy[IMAGES[0]]))
        self.assertLess(smooth[IMAGES[0]].std(), noisy[IMAGES[0]].std())

    def test_reject_unpaired_or_mixed_results(self):
        base = dict(
            task="2x5",
            profile="basic",
            policy="mac390",
            max_steps=600,
            control_hz=20,
            eager=False,
            family="clean",
            level="none",
            seed=1,
            noise_seed=101,
            spec=asdict(Noise()),
            steps=4,
            phase_steps={"observe": 4},
            success=False,
            failure="policy_error",
            goal=10,
            count=0,
        )
        noisy = dict(base, family="pose", level="mid", spec=asdict(preset("pose", "mid")))
        self.assertEqual(len(list(summarize([base, noisy]))), 4)
        for bad in (
            base,
            dict(noisy, seed=2),
            dict(noisy, fk=True),
            dict(noisy, reader_sha256="different"),
            dict(noisy, steps=6),
        ):
            with self.assertRaises(ValueError):
                list(summarize([base, bad]))

    def test_action_scale_saturation_and_idle(self):
        action = np.zeros(14)
        action[[0, 6, 13]] = [0.25, 1, 0.5]
        c = Channel(Noise(action_mm=0.5), 6)
        results = np.stack([c.transmit(action, sample()[STATE]) for _ in range(800)])
        np.testing.assert_array_equal(results[:, 3:], np.broadcast_to(action[3:], (800, 11)))
        self.assertAlmostEqual(float(results[:, 0].std()), 0.5 / 25, delta=0.002)
        extreme = Channel(Noise(action_mm=500), 6).transmit(action, sample()[STATE])
        self.assertEqual(np.max(np.abs(extreme[:3])), 1)

    def test_common_random_numbers(self):
        obs = sample()
        a = Channel(preset("pose", "low"), 1).observe(obs, 0)
        b = Channel(preset("pose", "high"), 1).observe(obs, 0)
        np.testing.assert_allclose(
            b[POSE][:3] - obs[POSE][:3], (a[POSE][:3] - obs[POSE][:3]) * 10, atol=4e-7
        )
        mixed = Channel(preset("mixed", "low"), 1).observe(obs, 0)
        force = Channel(preset("force", "low"), 1).observe(obs, 0)
        np.testing.assert_array_equal(mixed[FORCE], force[FORCE])
        self.assertEqual(preset("mixed", "high").delay_steps, 0)

    def test_pacing_holds_gripper_only(self):
        class Expert:
            calls = 0

            def act(self, frame, task):
                self.calls += 1
                return np.linspace(-1, 1, 14)

        expert, control = Expert(), PacedControl(2)
        a, hold1, hold2, b = [control.act(expert, {}, "") for _ in range(4)]
        self.assertEqual(expert.calls, 2)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(hold1, hold2)
        np.testing.assert_array_equal(hold1.reshape(2, 7)[:, :6], 0)
        np.testing.assert_array_equal(hold1[[6, 13]], a[[6, 13]])

    def test_gain_reduces_motion_without_changing_grip(self):
        base = np.linspace(-1, 1, 14)

        class Expert:
            def act(self, frame, task):
                return base

        cmd = PacedControl(0, 0.5).act(Expert(), {}, "").reshape(2, 7)
        np.testing.assert_allclose(cmd[:, :6], base.reshape(2, 7)[:, :6] * 0.5)
        np.testing.assert_array_equal(cmd[:, 6], base[[6, 13]])
        np.testing.assert_array_equal(base, np.linspace(-1, 1, 14))

    def test_fk_only_replaces_left_pose(self):
        obs = sample()
        obs[STATE][:7] = [1.294467, 0.986556, -1.192891, -1.005229, -0.336042, 0.367167, -1.506819]
        frame = Channel(Noise(bias_mm=6), 1).observe(obs, 0)
        fixed = left_fk(frame)
        np.testing.assert_allclose(fixed[POSE][:3], [0.1, 0.25, 0.92], atol=1e-6)
        np.testing.assert_allclose(fixed[POSE][3:7], [0.5, -0.5, 0.5, -0.5], atol=5e-6)
        np.testing.assert_array_equal(fixed[POSE][7:], frame[POSE][7:])
        self.assertIs(fixed[IMAGES[0]], frame[IMAGES[0]])

    def test_invalid_tray_pose_is_not_a_slot_vector(self):
        from types import SimpleNamespace

        import torch
        from demo.source_reader import read_source_inventory
        from demo.stock_survey import Survey

        state = {"phase": torch.ones(1, 1), "source_initial_inventory": torch.zeros(1, 80)}
        p = {
            "source_score": torch.tensor([0.25]),
            "source_valid": torch.zeros(1, 1),
            "source_occupancy": torch.arange(80).reshape(1, 80).float(),
            "source_layout_choice": torch.tensor([[1.0, 0.0]]),
        }
        out = read_source_inventory(torch.zeros(1, 3, 256, 256), p, state)
        self.assertNotIn("source_score", out)
        self.assertIs(out["source_pose_score"], p["source_score"])
        survey = Survey()
        survey.update_front(SimpleNamespace(state=state), out, torch.zeros(1, 80), None, {}, False)
        np.testing.assert_array_equal(survey._front_cache["score"], np.arange(80).reshape(4, 20))
        p["source_score"] = torch.ones(1, 80)
        self.assertIs(read_source_inventory(None, p, state), p)


if __name__ == "__main__":
    unittest.main()
