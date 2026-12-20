"""Seeded perturbations at the public sensor and Cartesian command boundaries."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

POSE = "observation.eef_pose"
STATE = "observation.state"
FORCE = "observation.force"
IMAGES = tuple("observation.images." + c for c in ("front", "left_wrist", "right_wrist"))


@dataclass(frozen=True)
class Noise:
    rgb_dn: float = 0
    pose_mm: float = 0
    pose_deg: float = 0
    bias_mm: float = 0
    force_n: float = 0
    action_mm: float = 0
    delay_steps: int = 0
    friction_loss: float = 0


# Stress levels, not measured specifications. Mixed excludes the pure time delay
# so a delay-induced feedback instability cannot mask other interactions.
LEVELS = ("low", "mid", "high")
GROUPS = {
    "rgb": {"rgb_dn": (2, 8, 20)},
    "pose": {"pose_mm": (0.2, 0.8, 2), "pose_deg": (0.05, 0.2, 0.5)},
    "bias": {"bias_mm": (0.5, 2, 6)},
    "force": {"force_n": (0.03, 0.15, 0.5)},
    "action": {"action_mm": (0.1, 0.5, 1.5)},
    "delay": {"delay_steps": (1, 2, 4)},
    "friction": {"friction_loss": (0.1, 0.3, 0.6)},
}
FAMILIES = (*GROUPS, "mixed")


def preset(family, level):
    if family == "clean" and level == "none":
        return Noise()
    if family not in FAMILIES:
        raise ValueError(family)
    return Noise(
        **{
            key: values[LEVELS.index(level)]
            for group, params in GROUPS.items()
            if group == family or (family == "mixed" and group != "delay")
            for key, values in params.items()
        }
    )


class Frame(Mapping):
    """Resolve current-step images only on access. Repeated reads are identical."""

    def __init__(self, data, read):
        self._data = data
        self._read = read
        self._seen = set()

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __getitem__(self, key):
        if key in IMAGES and key not in self._seen:
            self._data[key] = self._read(key, self._data[key])
            self._seen.add(key)
        return self._data[key]


class Channel:
    """One instance per episode. Common random numbers across severity levels."""

    def __init__(self, spec, seed, translation_scale_m=0.025):
        self.spec = spec
        self.seed = seed
        self.scale_mm = translation_scale_m * 1000
        self.queue = deque()
        bias, self.pose, self.force, self.action = (
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
        )
        direction = bias.normal(size=(2, 3))
        self.bias = direction / np.linalg.norm(direction, axis=1, keepdims=True) * spec.bias_mm / 1000

    def observe(self, obs, step, render=None, image_filter=None):
        out = dict(obs)
        spec = self.spec
        if spec.pose_mm or spec.pose_deg or spec.bias_mm:
            ee = out[POSE] = obs[POSE].copy()
            arms = ee.reshape(2, 7)
            arms[:, :3] += self.bias + self.pose.normal(size=(2, 3)) * spec.pose_mm / 1000
            if spec.pose_deg:
                delta = Rotation.from_rotvec(
                    self.pose.normal(size=(2, 3)) * spec.pose_deg, degrees=True
                )
                q = Rotation.from_quat(arms[:, 3:], scalar_first=True)
                arms[:, 3:] = (q * delta).as_quat(scalar_first=True)
        if spec.force_n:
            # Wrist forces in N, torques in Nm (5 cm lever), touch in N.
            # Last two channels are actuator signals and use different units.
            f = out[FORCE] = obs[FORCE].copy()
            jitter = self.force.normal(size=16) * spec.force_n
            jitter[3:6] *= 0.05
            jitter[9:12] *= 0.05
            f[:16] += jitter
            f[12:16] = f[12:16].clip(min=0)

        def read(key, image):
            if render:
                image = render(key.rsplit(".", 1)[1])
            if spec.rgb_dn:
                # Key by step and camera so skipping unused images cannot shift RNG.
                rng = np.random.default_rng([self.seed, step, IMAGES.index(key), 41])
                noisy = image + rng.standard_normal(image.shape, dtype=np.float32) * spec.rgb_dn
                image = np.rint(noisy).clip(0, 255).astype(np.uint8)
            return image_filter(image) if image_filter is not None else image

        return Frame(out, read)

    def transmit(self, command, initial_state):
        a = np.asarray(command, dtype=np.float64).reshape(2, 7).copy()
        if self.spec.delay_steps:
            if not self.queue:
                hold = np.zeros_like(a)
                hold[:, 6] = np.clip(2 * initial_state[[7, 15]] - 1, -1, 1)
                self.queue.extend([hold] * self.spec.delay_steps)
            self.queue.append(a)
            a = self.queue.popleft()
        if self.spec.action_mm:
            # Leave idle arms stationary and preserve gripper commands.
            active = np.any(a[:, :6] != 0, axis=1)
            delta = self.action.normal(size=(2, 3)) * (self.spec.action_mm / self.scale_mm)
            a[active, :3] = np.clip(a[active, :3] + delta[active], -1, 1)
        return a.ravel()
