"""Optional public-observation baselines for the noise experiments."""

from collections import ChainMap

import numpy as np

from .noise import POSE, STATE


def bilateral(image):
    """Suppress color jitter while retaining strong tray edges."""
    import cv2

    return cv2.bilateralFilter(image, d=5, sigmaColor=55, sigmaSpace=1.3)


def left_fk(frame):
    """Use the published rigid left kinematics when encoders are trusted."""
    from native_nn.v27_fast_actor import _arm_fk_np

    ee = frame[POSE].copy()
    xyz, quat = _arm_fk_np(frame[STATE][:7])
    # Choose the quaternion representation nearest to the sensor.
    if np.dot(quat, ee[3:7]) < 0:
        quat = -quat
    ee[:3], ee[3:7] = xyz, quat
    return ChainMap({POSE: ee}, frame)


class PacedControl:
    """Issue one delta, then hold a fixed number of ticks before replanning.

    The gap is a controller setting, independent of the simulated channel.
    Gripper commands are absolute, whereas a Cartesian hold is zero delta.
    """

    def __init__(self, gap, gain=1.0):
        self.gap = gap
        self.gain = gain
        self.remaining = 0

    def act(self, expert, frame, task):
        if self.remaining:
            self.remaining -= 1
            return self.hold.copy()
        action = expert.act(frame, task)
        if self.gain != 1:
            action = np.array(action, dtype=float, copy=True)
            action.reshape(2, 7)[:, :6] *= self.gain
        if self.gap:
            self.hold = np.zeros(14)
            self.hold[[6, 13]] = np.asarray(action)[[6, 13]]
            self.remaining = self.gap
        return action
