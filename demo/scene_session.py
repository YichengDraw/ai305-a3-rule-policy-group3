"""Interactive MuJoCo scene builder, runner, and 3D renderer for the A3 Live Demo.

Strictly non-invasive: never modifies ``a3_dual_arm_sim`` or ``native_nn``.
Policy inference receives ONLY public observations (front + left_wrist + proprioception).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field, replace
from datetime import datetime
import math
from pathlib import Path
import time
from typing import Any

try:
    import cv2
    cv2.setNumThreads(1)
except ImportError:
    cv2 = None  # type: ignore[assignment]
import mujoco
import numpy as np
import torch

from a3_dual_arm_sim.config import load_config
from a3_dual_arm_sim.paths import resource_root
from a3_dual_arm_sim.tasks.cookie_2x10 import Cookie2x10TaskConfig
from a3_dual_arm_sim.tasks.cookie_scenarios import A3CookieScenarioEnv
from a3_dual_arm_sim.tasks.cookie_transfer import A3CookieTransferEnv, CookieTransferTaskConfig
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from a3_dual_arm_sim.workflows.course_protocol import (
    COURSE_BONUS_TASKS,
    COURSE_EXPANDED_TASKS,
    COURSE_PROMPT,
    COURSE_STANDARD_TASKS,
    course_max_steps,
)

from .demo_policy import (
    make_demo_policy,
    policy_needs_vision_cameras,
    read_policy_telemetry,
)

DEMO_DIR = Path(__file__).resolve().parent
RECORDINGS_DIR = DEMO_DIR / "recordings"

COOKIE_PALETTE: dict[str, list[float]] = {
    "golden": [0.90, 0.62, 0.12, 1.0],
    "cocoa": [0.38, 0.18, 0.08, 1.0],
    "matcha": [0.40, 0.60, 0.20, 1.0],
    "berry": [0.78, 0.30, 0.38, 1.0],
}

CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "overview": {
        "lookat": [0.135, 0.195, 0.785],
        "distance": 0.78,
        "azimuth": 135.0,
        "elevation": -34.0,
    },
    "top": {
        "lookat": [0.135, 0.200, 0.770],
        "distance": 0.68,
        "azimuth": 90.0,
        "elevation": -88.0,
    },
    "front": {
        "lookat": [0.150, 0.230, 0.770],
        "distance": 0.72,
        "azimuth": 130.0,
        "elevation": -40.0,
    },
    "side": {
        "lookat": [0.130, 0.195, 0.790],
        "distance": 0.68,
        "azimuth": 0.0,
        "elevation": -18.0,
    },
    "closeup": {
        "lookat": [0.095, 0.100, 0.775],
        "distance": 0.42,
        "azimuth": 140.0,
        "elevation": -32.0,
    },
}

OFFICIAL_PRESETS: list[dict[str, Any]] = [
    *[{"task": t, "group": "Standard", "profiles": ["basic", "medium", "advanced"]} for t in COURSE_STANDARD_TASKS],
    *[{"task": t, "group": "Expanded", "profiles": ["basic"]} for t in COURSE_EXPANDED_TASKS],
    *[{"task": t, "group": "Bonus", "profiles": ["basic"]} for t in COURSE_BONUS_TASKS],
]


def _default_source_mask() -> list[list[int]]:
    return [[1] * 20 for _ in range(4)]


@dataclass
class CustomSceneSpec:
    """User-editable tabletop scene specification."""

    kind: str = "custom"  # "custom" | "preset"
    preset_task: str = "2x5"
    mode: str = "2x5"  # "2x5" | "2x5-sparse" | "2x10" | "2x10-sparse" | "two-boxes"
    source_layout: str = "wide"  # "wide" (4.4mm gap) | "narrow" (0.4mm gap)
    source_x: float = 0.155
    source_y: float = 0.315
    target_x: float = 0.095
    target_y: float = 0.100
    target_yaw_deg: float = 0.0
    spare_x: float = 0.070
    spare_y: float = 0.045
    spare_yaw_deg: float = 0.0
    source_mask: list[list[int]] = field(default_factory=_default_source_mask)
    lean_cols: list[int] = field(default_factory=lambda: [0, 0, 0, 0])  # -1, 0, +1 per col
    # map "col,row" -> "mild" | "fallen"
    tilted_slots: dict[str, str] = field(default_factory=dict)
    # list of target slot indices 0..9 (2x5) or 0..19 (2x10)
    target_prefill: list[int] = field(default_factory=list)
    profile: str = "basic"  # "basic" | "medium" | "advanced"
    cookie_color: str = "auto"  # "auto" | "golden" | "cocoa" | "matcha" | "berry"
    cookie_jitter: bool = True
    seed: int = 100001

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "preset_task": self.preset_task,
            "mode": self.mode,
            "source_layout": self.source_layout,
            "source_x": round(float(self.source_x), 4),
            "source_y": round(float(self.source_y), 4),
            "target_x": round(float(self.target_x), 4),
            "target_y": round(float(self.target_y), 4),
            "target_yaw_deg": round(float(self.target_yaw_deg), 1),
            "spare_x": round(float(self.spare_x), 4),
            "spare_y": round(float(self.spare_y), 4),
            "spare_yaw_deg": round(float(self.spare_yaw_deg), 1),
            "source_mask": [[int(bool(v)) for v in col] for col in self.source_mask],
            "lean_cols": [int(v) for v in self.lean_cols],
            "tilted_slots": dict(self.tilted_slots),
            "target_prefill": [int(i) for i in self.target_prefill],
            "profile": self.profile,
            "cookie_color": self.cookie_color,
            "cookie_jitter": bool(self.cookie_jitter),
            "seed": int(self.seed),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CustomSceneSpec":
        d = dict(data)
        mask = d.get("source_mask")
        if not mask or len(mask) != 4 or any(len(c) != 20 for c in mask):
            mask = _default_source_mask()
        lean = d.get("lean_cols")
        if not lean or len(lean) != 4:
            lean = [0, 0, 0, 0]
        return cls(
            kind=str(d.get("kind", "custom")),
            preset_task=str(d.get("preset_task", "2x5")),
            mode=str(d.get("mode", "2x5")),
            source_layout=str(d.get("source_layout", "wide")),
            source_x=float(np.clip(float(d.get("source_x", 0.155)), 0.105, 0.220)),
            source_y=float(np.clip(float(d.get("source_y", 0.315)), 0.270, 0.360)),
            target_x=float(np.clip(float(d.get("target_x", 0.095)), -0.045, 0.155)),
            target_y=float(np.clip(float(d.get("target_y", 0.100)), 0.005, 0.185)),
            target_yaw_deg=float(np.clip(float(d.get("target_yaw_deg", 0.0)), -85.0, 85.0)),
            spare_x=float(np.clip(float(d.get("spare_x", 0.070)), -0.045, 0.155)),
            spare_y=float(np.clip(float(d.get("spare_y", 0.045)), 0.005, 0.185)),
            spare_yaw_deg=float(np.clip(float(d.get("spare_yaw_deg", 0.0)), -85.0, 85.0)),
            source_mask=[[1 if v else 0 for v in col] for col in mask],
            lean_cols=[int(np.clip(int(v), -1, 1)) for v in lean],
            tilted_slots={str(k): str(v) for k, v in dict(d.get("tilted_slots") or {}).items()},
            target_prefill=sorted({int(i) for i in (d.get("target_prefill") or [])}),
            profile=str(d.get("profile", "basic")),
            cookie_color=str(d.get("cookie_color", "auto")),
            cookie_jitter=bool(d.get("cookie_jitter", True)),
            seed=int(d.get("seed", 100001)),
        )


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 82) -> str:
    if cv2 is None:
        return ""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def create_hd_renderer(model: mujoco.MjModel, *, width: int, height: int) -> mujoco.Renderer | None:
    """Create the HD 3D viewport renderer with offsamples=0 while leaving model.vis untouched."""
    if width <= 0 or height <= 0:
        return None
    orig_offsamples = int(model.vis.quality.offsamples)
    model.vis.quality.offsamples = 0
    try:
        return mujoco.Renderer(model, height=int(height), width=int(width))
    finally:
        model.vis.quality.offsamples = orig_offsamples


def render_hd_frame(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    scene_opt: mujoco.MjvOption,
    *,
    fast_view: bool,
    recording: bool = False,
) -> np.ndarray:
    """Render HD 3D viewport; when fast_view and not recording, disable costly shading passes."""
    renderer.update_scene(data, camera=camera, scene_option=scene_opt)
    if not fast_view or recording:
        return np.ascontiguousarray(renderer.render(), dtype=np.uint8)
    flags = renderer.scene.flags
    saved = flags.copy()
    try:
        flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False
        flags[mujoco.mjtRndFlag.mjRND_FOG] = False
        return np.ascontiguousarray(renderer.render(), dtype=np.uint8)
    finally:
        flags[:] = saved


class InteractiveCookieSession:
    """Owns MuJoCo env, offscreen 3D orbit renderer, and V27Policy inside one thread."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        *,
        fast_view: bool = True,
        own_hd_renderer: bool = True,
    ) -> None:
        torch.set_num_threads(1)
        self.width = int(width)
        self.height = int(height)
        self.fast_view: bool = bool(fast_view)
        self._own_hd_renderer: bool = bool(own_hd_renderer)
        self._before_env_close_cb: Any = None

        self.env: Any = None
        self.env_key: tuple[str, ...] | None = None
        self.hd_renderer: mujoco.Renderer | None = None

        self.camera = mujoco.MjvCamera()
        self.scene_opt = mujoco.MjvOption()
        self.set_camera_preset("overview")

        self.policy_mode: str = "freedrag"  # "freedrag" | "frozen"
        self._policy_dual_quota: bool = False
        self.hw_speed: float = 1.0  # 1.0 (Official 1 rad/s) | 2.0 (Turbo) | 3.0 (Industrial)
        self._base_env_cfg: Any = None
        self.policy = make_demo_policy(self.policy_mode, dual_quota_two_boxes=False, hw_speed=1.0)
        self.strict_3cam: bool = False  # False = Smart Lazy 2-cam (exact same policy decisions, 3x faster!)
        self.last_eef_speed_m_s: float = 0.0
        self._prev_eef_pos: np.ndarray | None = None

        self.spec = CustomSceneSpec()
        self.spec_version: int = 0
        self._spec_dict: dict[str, Any] = self.spec.to_dict()
        self.obs: dict[str, Any] | None = None
        self.info: dict[str, Any] = {}
        self.step_count: int = 0
        self.max_steps: int = 6000
        self.overlap_warning: str | None = None
        self.reachability_warning: str | None = None
        self.reachable_ok: bool = True
        self.reachable_x_bounds: tuple[float, float] = (-0.040, 0.120)
        self.status: str = "design"  # "design" | "running" | "paused" | "success" | "failed"
        self.success: bool = False

        # Last cached RGB frames, freshness set, & dirty-flag PiP JPEG caches
        self.last_front_rgb: np.ndarray | None = None
        self.last_left_rgb: np.ndarray | None = None
        self.last_hd_rgb: np.ndarray | None = None
        self._fresh_cams: set[str] = set()
        self._front_dirty: bool = False
        self._left_dirty: bool = False
        self._cached_front_jpg: str = ""
        self._cached_left_jpg: str = ""
        self._cached_hd_jpg: str = ""
        self.last_step_ms: float = 0.0
        self.last_render_ms: float = 0.0
        self.pip_refresh_counter: int = 0

        # Video recording state
        self._video_writer: cv2.VideoWriter | None = None
        self._video_path: Path | None = None
        self.recording: bool = False
        self.recorded_frames: int = 0

        # Initialize default scene right away
        self.apply_scene(self.spec, quick_preview=False)

    def _ensure_hd_renderer(self) -> None:
        if (
            self._own_hd_renderer
            and self.hd_renderer is None
            and self.env is not None
            and self.width > 0
            and self.height > 0
        ):
            self.hd_renderer = create_hd_renderer(self.env.model, width=self.width, height=self.height)

    def _set_front_rgb(self, rgb: np.ndarray) -> None:
        self.last_front_rgb = rgb
        self._front_dirty = True

    def _set_left_rgb(self, rgb: np.ndarray) -> None:
        self.last_left_rgb = rgb
        self._left_dirty = True

    def _bump_spec_version(self) -> None:
        self.spec_version += 1
        self._spec_dict = self.spec.to_dict()

    def snapshot_camera(self) -> dict[str, Any]:
        """Thread-safe value copy of the current orbit camera parameters."""
        return {
            "type": int(self.camera.type),
            "fixedcamid": int(self.camera.fixedcamid),
            "lookat": self.camera.lookat.copy(),
            "distance": float(self.camera.distance),
            "azimuth": float(self.camera.azimuth),
            "elevation": float(self.camera.elevation),
        }

    # ------------------------------------------------------------------
    # Camera control
    # ------------------------------------------------------------------
    def set_camera_preset(self, name: str) -> None:
        p = CAMERA_PRESETS.get(name, CAMERA_PRESETS["overview"])
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.fixedcamid = -1
        self.camera.lookat[:] = p["lookat"]
        self.camera.distance = float(p["distance"])
        self.camera.azimuth = float(p["azimuth"])
        self.camera.elevation = float(p["elevation"])

    def update_camera(
        self,
        *,
        d_az: float = 0.0,
        d_el: float = 0.0,
        d_dist: float = 0.0,
        pan_dx: float = 0.0,
        pan_dy: float = 0.0,
    ) -> None:
        self.camera.azimuth = (self.camera.azimuth + d_az) % 360.0
        self.camera.elevation = float(np.clip(self.camera.elevation + d_el, -89.0, -5.0))
        self.camera.distance = float(np.clip(self.camera.distance * (1.0 + d_dist), 0.25, 2.20))
        if pan_dx != 0.0 or pan_dy != 0.0:
            az = math.radians(self.camera.azimuth)
            el = math.radians(self.camera.elevation)
            # Screen-right and screen-up unit vectors in world frame
            right = np.array([-math.sin(az), math.cos(az), 0.0])
            forward = np.array(
                [math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]
            )
            up = np.cross(right, forward)
            scale = self.camera.distance * 0.0018
            self.camera.lookat[:] = np.clip(
                self.camera.lookat + (-pan_dx * right + pan_dy * up) * scale,
                [-0.4, -0.3, 0.55],
                [0.6, 0.7, 1.20],
            )

    # ------------------------------------------------------------------
    # Policy mode
    # ------------------------------------------------------------------
    def set_policy_mode(self, mode: str) -> None:
        mode = "frozen" if mode == "frozen" else "freedrag"
        if mode == "frozen" and self.hw_speed != 1.0:
            self.set_hw_speed(1.0)
        want_dual = (self.spec.mode == "two-boxes-20") and (mode == "freedrag")
        if mode != self.policy_mode or want_dual != self._policy_dual_quota:
            self.policy_mode = mode
            self._policy_dual_quota = want_dual
            self.policy = make_demo_policy(mode, dual_quota_two_boxes=want_dual, hw_speed=self.hw_speed)
        self.policy.reset()

    def set_hw_speed(self, hw_speed: float) -> None:
        """Set Hardware Speed Tier (1.0=Official, 2.0=Turbo, 3.0=Industrial).

        ONLY adjusts robot actuator velocity rate caps (max_joint_step_rad, max_gripper_step,
        cartesian_delta scales). Cookie mass, friction, bevel geometry, contact solref/solimp,
        and 1000 Hz MuJoCo physics remain 100% official unmodified.
        """
        s = float(hw_speed)
        if s not in (1.0, 2.0, 3.0):
            s = float(np.clip(s, 1.0, 3.0))
        if self.policy_mode == "frozen":
            s = 1.0
        self.hw_speed = s
        if hasattr(self.policy, "set_hw_speed"):
            self.policy.set_hw_speed(s)
        self._apply_hw_speed_to_env()

    def _apply_hw_speed_to_env(self) -> None:
        if self.env is None or self._base_env_cfg is None:
            return
        base = self._base_env_cfg
        s = self.hw_speed
        new_cfg = replace(
            base,
            max_joint_step_rad=base.max_joint_step_rad * s,
            max_gripper_step=min(0.18, base.max_gripper_step * (1.0 + 0.35 * (s - 1.0))),
            cartesian_translation_scale_m=base.cartesian_translation_scale_m * s,
            cartesian_rotation_scale_rad=base.cartesian_rotation_scale_rad * s,
        )
        self.env.config = new_cfg
        if hasattr(self.env, "_ik") and self.env._ik is not None:
            self.env._ik.config = new_cfg

    # ------------------------------------------------------------------
    # Environment construction & caching
    # ------------------------------------------------------------------
    def _close_env(self) -> None:
        if self._before_env_close_cb is not None:
            try:
                self._before_env_close_cb()
            except Exception:
                pass
        self._fresh_cams.clear()
        self._front_dirty = False
        self._left_dirty = False
        self._cached_front_jpg = ""
        self._cached_left_jpg = ""
        self._cached_hd_jpg = ""
        if self.hd_renderer is not None:
            try:
                self.hd_renderer.close()
            except Exception:
                pass
            self.hd_renderer = None
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None
        self.env_key = None

    def _ensure_env_for_preset(self, task: str, profile: str) -> None:
        prof = profile if task in COURSE_STANDARD_TASKS else "basic"
        key = ("preset", task, prof)
        if self.env is not None and self.env_key == key:
            return
        self._close_env()
        bench = make_cookie_benchmark(task, protocol="course-v1", profile=prof)
        self.max_steps = course_max_steps(task)
        env = bench.create_env(render_cameras=False)
        env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), self.width)
        env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), self.height)
        self.env = env
        self._base_env_cfg = env.config
        self._apply_hw_speed_to_env()
        self.env_key = key
        self.hd_renderer = (
            create_hd_renderer(env.model, width=self.width, height=self.height)
            if self._own_hd_renderer
            else None
        )

    def _ensure_env_for_custom(self, mode: str, source_layout: str) -> None:
        key = ("custom", mode, source_layout)
        if self.env is not None and self.env_key == key:
            return
        self._close_env()

        scenario_map = {
            "2x5": "missing-columns",
            "2x5-sparse": "sparse-exact-ten",
            "2x10": "2x10-missing-columns",
            "2x10-sparse": "2x10-sparse-exact-twenty",
            "two-boxes": "two-boxes",
            "two-boxes-20": "two-boxes",
        }
        scen = scenario_map.get(mode, "missing-columns")
        bench = make_cookie_benchmark(
            scen,
            protocol="course-v1" if mode != "two-boxes-20" else "legacy",
            profile="basic",
            box_quota=10 if mode == "two-boxes-20" else (5 if mode == "two-boxes" else None),
        )
        cfg = bench.config
        scene = cfg.cookie_transfer

        # Apply wide vs narrow source cookie column lattice cleanly
        if source_layout == "narrow":
            narrow_src = load_config(resource_root() / "configs" / "cookie_batch.yaml").cookie_transfer
            scene = replace(
                scene,
                source_bin_center_m=narrow_src.source_bin_center_m,
                cookie_source_positions_m=narrow_src.cookie_source_positions_m,
            )
        else:
            wide_src = load_config(resource_root() / "configs" / "cookie_2x10.yaml").cookie_transfer
            shift_x = -0.016
            scene = replace(
                scene,
                source_bin_center_m=(wide_src.source_bin_center_m[0] + shift_x, wide_src.source_bin_center_m[1]),
                cookie_source_positions_m=tuple(
                    (x + shift_x, y) for x, y in wide_src.cookie_source_positions_m
                ),
            )
        cfg = replace(cfg, cookie_transfer=scene)

        is_2x10 = mode in ("2x10", "2x10-sparse")
        task_cls = Cookie2x10TaskConfig if is_2x10 else CookieTransferTaskConfig
        self.max_steps = 12000 if is_2x10 else 6000
        env = A3CookieScenarioEnv(
            cfg,
            scenario=scen,
            box_quota=10 if mode == "two-boxes-20" else (5 if mode == "two-boxes" else None),
            task_config=task_cls(
                cookie_count=len(cfg.cookie_transfer.cookie_source_positions_m),
                position_noise_m=0.0003,
                yaw_noise_rad=0.015,
                terminate_on_success=False,
                require_released=True,
                target_only=True,
                success_hold_steps=5,
                wall_contact_tolerance_m=0.030,
            ),
            render_mode=None,
            render_cameras=False,
        )
        env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), self.width)
        env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), self.height)
        if source_layout == "narrow":
            # Narrow layout has 0.4mm physical inter-column gap (vs 4.4mm wide); match official narrow tolerance
            env.MIN_SOURCE_COLUMN_CLEARANCE_M = 0.0001
        self.env = env
        self._base_env_cfg = env.config
        self._apply_hw_speed_to_env()
        self.env_key = key
        self.hd_renderer = (
            create_hd_renderer(env.model, width=self.width, height=self.height)
            if self._own_hd_renderer
            else None
        )

    # ------------------------------------------------------------------
    # Scene Application (Official Preset OR Custom Designer)
    # ------------------------------------------------------------------
    def load_official_preset(self, task: str, profile: str = "basic", seed: int = 100001) -> dict[str, Any]:
        """Reset an exact unmodified official course-v1 episode and sync its geometry into spec."""
        self.stop_recording()
        self._fresh_cams.clear()
        # Official presets ALWAYS use single-quota rules (never dual-quota 2-Box 10+10!)
        if self._policy_dual_quota:
            self._policy_dual_quota = False
            self.policy = make_demo_policy(self.policy_mode, dual_quota_two_boxes=False, hw_speed=self.hw_speed)
        prof = profile if task in COURSE_STANDARD_TASKS else "basic"
        self._ensure_env_for_preset(task, prof)
        env = self.env
        env.render_cameras = False
        obs, info = env.reset(seed=int(seed))
        self.obs = obs
        self.info = info
        self.step_count = 0
        self.success = False
        self.status = "design"
        self.overlap_warning = None
        self._prev_eef_pos = None
        self.last_eef_speed_m_s = 0.0
        self._apply_hw_speed_to_env()

        # Mirror official geometry back into self.spec so 2D designer reflects it accurately!
        src_pos = env.data.xpos[env._source_bin_body]
        tgt_pos = env.data.xpos[env._target_bin_body]
        tgt_mat = env.data.xmat[env._target_bin_body].reshape(3, 3)
        tgt_yaw = math.degrees(math.atan2(float(tgt_mat[1, 0]), float(tgt_mat[0, 0])))

        spare_body = getattr(env, "_spare_body", None)
        spare_x, spare_y, spare_yaw = 0.070, 0.045, 0.0
        if spare_body is not None:
            sp_pos = env.data.xpos[spare_body]
            sp_mat = env.data.xmat[spare_body].reshape(3, 3)
            spare_x, spare_y = float(sp_pos[0]), float(sp_pos[1])
            spare_yaw = math.degrees(math.atan2(float(sp_mat[1, 0]), float(sp_mat[0, 0])))

        # Determine mode & source layout
        if task == "two-boxes":
            mode = "two-boxes"
        elif task == "sparse-exact-ten":
            mode = "2x5-sparse"
        elif task == "2x10-sparse-exact-twenty":
            mode = "2x10-sparse"
        elif task == "2x10" or task.startswith("2x10-"):
            mode = "2x10"
        else:
            mode = "2x5"

        xs = np.unique(np.asarray(env.SOURCE_POSITIONS)[:, 0])
        pitch_x = float(np.median(np.diff(xs))) if len(xs) >= 2 else 0.0544
        layout = "narrow" if pitch_x < 0.0525 else "wide"

        # Extract 4x20 source cookie mask, lean cols, tilted slots, prefilled slots
        positions = np.asarray(env.SOURCE_POSITIONS)
        columns = [
            sorted(np.flatnonzero(np.isclose(positions[:, 0], x)).tolist(), key=lambda i: positions[i, 1])
            for x in np.unique(positions[:, 0])
        ]
        active = getattr(env, "_active", np.ones(env.task_config.cookie_count, dtype=bool))
        prefilled = getattr(env, "_prefilled", set())
        source_mask = [[0] * 20 for _ in range(4)]
        tilted_slots: dict[str, str] = {}
        lean_cols = [0, 0, 0, 0]

        meta = getattr(env, "scenario_metadata", {}) or {}
        if "lean_column" in meta and "lean_sign" in meta:
            lc = int(meta["lean_column"]) - 1
            if 0 <= lc < 4:
                lean_cols[lc] = int(meta["lean_sign"])

        tilted_ids = set(meta.get("tilted_cookie_ids") or [])
        tilt_level = str(meta.get("tilt_level") or "mild")

        for ci, col in enumerate(columns[:4]):
            for ri, idx in enumerate(col[:20]):
                is_src = bool(active[idx]) and (idx not in prefilled)
                source_mask[ci][ri] = 1 if is_src else 0
                if idx in tilted_ids:
                    tilted_slots[f"{ci},{ri}"] = tilt_level

        prefill_slots = list(meta.get("prefilled_slot_ids") or [])
        rand_meta = getattr(env, "randomization_metadata", {}) or {}
        cookie_color = str(rand_meta.get("cookie_color") or "auto")

        self.spec = CustomSceneSpec(
            kind="preset",
            preset_task=task,
            mode=mode,
            source_layout=layout,
            source_x=float(src_pos[0]),
            source_y=float(src_pos[1]),
            target_x=float(tgt_pos[0]),
            target_y=float(tgt_pos[1]),
            target_yaw_deg=float(tgt_yaw),
            spare_x=float(spare_x),
            spare_y=float(spare_y),
            spare_yaw_deg=float(spare_yaw),
            source_mask=source_mask,
            lean_cols=lean_cols,
            tilted_slots=tilted_slots,
            target_prefill=prefill_slots,
            profile=prof,
            cookie_color=cookie_color,
            cookie_jitter=True,
            seed=int(seed),
        )

        self._bump_spec_version()
        self.policy.reset()
        self._evaluate_reachability()
        self._refresh_all_views()
        return self.build_state_payload(include_images=True)

    def apply_scene(self, spec: CustomSceneSpec, *, quick_preview: bool = False) -> dict[str, Any]:
        """Build & settle a custom user-designed scene (or reload preset if spec.kind=='preset')."""
        self.stop_recording()
        self._fresh_cams.clear()
        if spec.kind == "preset":
            return self.load_official_preset(spec.preset_task, spec.profile, spec.seed)

        self.spec = spec
        self._bump_spec_version()
        # Keep policy dual-quota setting synced when switching between 2-Box (5+5) and 2-Box (10+10)
        want_dual = (spec.mode == "two-boxes-20") and (self.policy_mode == "freedrag")
        if want_dual != self._policy_dual_quota:
            self._policy_dual_quota = want_dual
            self.policy = make_demo_policy(self.policy_mode, dual_quota_two_boxes=want_dual, hw_speed=self.hw_speed)
        self._ensure_env_for_custom(spec.mode, spec.source_layout)
        self._apply_hw_speed_to_env()
        self._prev_eef_pos = None
        self.last_eef_speed_m_s = 0.0
        env: A3CookieScenarioEnv = self.env

        # 1. Clean reset of robot arms, appearance randomization, and model geometry
        env._restore_model()
        env._active[:] = True
        env._prefilled = set()
        env._eligible = None
        env._begin_source_clearance_sampling()

        prof = spec.profile if spec.profile in ("basic", "medium", "advanced") else "basic"
        _, info = A3CookieTransferEnv.reset(
            env,
            seed=int(spec.seed),
            options={
                "randomize_cookies": bool(spec.cookie_jitter),
                "randomize_boxes": False,
                "randomization_profile": prof,
                "appearance_seed": int(spec.seed),
            },
        )

        # Optional manual cookie flavor color override
        if spec.cookie_color in COOKIE_PALETTE:
            env.model.geom_rgba[env._appearance_randomizer.cookie_geoms] = COOKIE_PALETTE[spec.cookie_color]

        # 2. Reposition Source Bin & shift source cookies together
        nom_src_x, nom_src_y = env.config.cookie_transfer.source_bin_center_m[:2]
        sdx = float(spec.source_x) - float(nom_src_x)
        sdy = float(spec.source_y) - float(nom_src_y)
        env.model.body_pos[env._source_bin_body, 0] = float(spec.source_x)
        env.model.body_pos[env._source_bin_body, 1] = float(spec.source_y)

        # Move all 80 source cookies relative to the new source bin center
        for idx, (bx, by) in enumerate(env.SOURCE_POSITIONS):
            cur_p = env.cookie_positions[idx]
            cur_q = env.data.xquat[env._cookie_bodies[idx]].copy()
            # Keep sampled cookie jitter relative to nominal
            jx = float(cur_p[0]) - float(bx)
            jy = float(cur_p[1]) - float(by)
            env.set_cookie_pose(idx, (float(bx) + sdx + jx, float(by) + sdy + jy, env.COOKIE_RESET_Z), tuple(cur_q))

        # 3. Reposition & Rotate Target Box 1
        t_jid = env._id(mujoco.mjtObj.mjOBJ_JOINT, "target_bin_free")
        t_qadr = int(env.model.jnt_qposadr[t_jid])
        t_dadr = int(env.model.jnt_dofadr[t_jid])
        t_z = float(env.config.cookie_transfer.target_bin_world_position_m[2])
        t_yaw = math.radians(float(spec.target_yaw_deg))
        env.data.qpos[t_qadr : t_qadr + 3] = [float(spec.target_x), float(spec.target_y), t_z]
        env.data.qpos[t_qadr + 3 : t_qadr + 7] = [math.cos(t_yaw / 2.0), 0.0, 0.0, math.sin(t_yaw / 2.0)]
        env.data.qvel[t_dadr : t_dadr + 6] = 0.0

        # 4. Reposition & Rotate Target Box 2 (two-boxes)
        if env._spare_body is not None:
            s_jid = env._id(mujoco.mjtObj.mjOBJ_JOINT, "spare_target_bin_free")
            s_qadr = int(env.model.jnt_qposadr[s_jid])
            s_dadr = int(env.model.jnt_dofadr[s_jid])
            s_yaw = math.radians(float(spec.spare_yaw_deg))
            env.data.qpos[s_qadr : s_qadr + 3] = [float(spec.spare_x), float(spec.spare_y), t_z]
            env.data.qpos[s_qadr + 3 : s_qadr + 7] = [math.cos(s_yaw / 2.0), 0.0, 0.0, math.sin(s_yaw / 2.0)]
            env.data.qvel[s_dadr : s_dadr + 6] = 0.0

        mujoco.mj_forward(env.model, env.data)

        # 5. Apply source mask, target prefill, whole-column lean, and individual tilts
        columns = env._source_columns()
        inactive_indices: list[int] = []
        active_indices: list[int] = []
        for ci in range(4):
            for ri in range(20):
                idx = columns[ci][ri]
                if spec.source_mask[ci][ri]:
                    active_indices.append(idx)
                else:
                    inactive_indices.append(idx)

        # Target prefill uses inactive cookie bodies first, then falls back to tail active cookies
        max_slots = len(env.TARGET_SLOTS_LOCAL)
        valid_prefill = [s for s in spec.target_prefill if 0 <= s < max_slots]
        if env._spare_body is not None:
            valid_prefill = []  # keep two-boxes clean
        elif len(valid_prefill) >= max_slots:
            # Always keep at least 1 empty target slot so task remains physically solvable
            valid_prefill = valid_prefill[: max_slots - 1]

        prefill_pool = list(inactive_indices)
        while len(prefill_pool) < len(valid_prefill) and active_indices:
            prefill_pool.append(active_indices.pop())

        slot_rows = np.unique(np.asarray(env.TARGET_SLOTS_LOCAL)[:, 1])
        nominal_pitch = float(np.median(np.diff(slot_rows))) if len(slot_rows) >= 2 else 0.0063333
        prefilled_pitch = min(0.0085, nominal_pitch + 0.45 * float(env.TARGET_SLOT_TOLERANCE[1]))
        half_rows = (len(slot_rows) - 1) / 2.0

        used_for_prefill: set[int] = set()
        for slot, idx in zip(valid_prefill, prefill_pool, strict=False):
            env._prefilled.add(idx)
            used_for_prefill.add(idx)
            desired_y = (slot // 2 - half_rows) * prefilled_pitch
            offset = desired_y - float(env.TARGET_SLOTS_LOCAL[slot][1])
            env._put_in_primary_slot(idx, slot, offset_y=offset)

        for idx in inactive_indices:
            if idx not in used_for_prefill:
                env._remove_cookie(idx)

        # Apply whole-column lean (+/- 10 deg)
        for ci in range(4):
            sign = int(spec.lean_cols[ci])
            if sign != 0:
                angle = math.radians(10.0 * sign)
                qz = (math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0)
                for ri in range(20):
                    idx = columns[ci][ri]
                    if env._active[idx] and idx not in env._prefilled:
                        pos = env.cookie_positions[idx].copy()
                        pos[2] = (
                            env.SOURCE_FLOOR_TOP_Z
                            + abs(math.sin(angle)) * env.COOKIE_HALF_SIZE[1]
                            + math.cos(angle) * env.COOKIE_HALF_SIZE[2]
                        )
                        env.set_cookie_pose(idx, tuple(pos), qz)

        # Apply individual tilted / fallen cookies
        for key_str, level in spec.tilted_slots.items():
            parts = key_str.split(",")
            if len(parts) != 2:
                continue
            try:
                ci, ri = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if not (0 <= ci < 4 and 0 <= ri < 20):
                continue
            idx = columns[ci][ri]
            if not env._active[idx] or idx in env._prefilled:
                continue
            deg = 90.0 if level == "fallen" else 26.0
            pos = env.cookie_positions[idx].copy()
            pos[2] += 0.0006
            rot = env.data.xmat[env._cookie_bodies[idx]].reshape(3, 3)
            yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
            cur_q = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float64)
            ang = math.radians(deg) / 2.0
            tilt_q = np.array([math.cos(ang), math.sin(ang), 0.0, 0.0], dtype=np.float64)
            quat = np.empty(4, dtype=np.float64)
            mujoco.mju_mulQuat(quat, tilt_q, cur_q)
            if level == "fallen":
                mat = np.empty(9, dtype=np.float64)
                mujoco.mju_quat2Mat(mat, quat)
                half_ext = np.abs(mat.reshape(3, 3)) @ env.COOKIE_HALF_SIZE
                pos[2] = env.SOURCE_FLOOR_TOP_Z + float(half_ext[2]) + 0.0002
            env.set_cookie_pose(idx, tuple(pos), tuple(quat))

        # 6. Settle physics
        mujoco.mj_forward(env.model, env.data)
        settle_substeps = 30 if quick_preview else 160
        for _ in range(settle_substeps):
            mujoco.mj_step(env.model, env.data)
        mujoco.mj_forward(env.model, env.data)

        # 7. Check container overlaps softly (warning instead of crash)
        self.overlap_warning = None
        try:
            env._check_container_contacts()
        except RuntimeError as exc:
            self.overlap_warning = str(exc)

        env.data.time = 0.0
        env._step_count = 0
        env._success_hold_count = 0
        env._scenario_hold_count = 0
        env.goal_count = (
            2 * env.box_quota
            if env._spare_body is not None
            else max(1, env.target_capacity - len(env._prefilled))
        )
        env._initial_positions = env.cookie_positions.copy()
        env._initial_tilts = env._tilt_degrees()
        source_mask_settled = tuple(
            bool(env._active[i] and env._cookie_inside_source(i))
            for i in range(env.task_config.cookie_count)
        )
        env.initial_source_count = sum(source_mask_settled)
        metrics = env._scenario_metrics()

        self.obs = env._observation()
        info.update(
            success=False,
            cookies_in_target=metrics["new_correct_cookies"],
            cookies_in_source=metrics["cookies_in_source"],
            required_cookies=env.goal_count,
            scenario_metrics=metrics,
        )
        self.info = info
        self.step_count = 0
        self.success = False
        self.status = "design"

        self.policy.reset()
        self._evaluate_reachability()
        self._refresh_all_views()
        return self.build_state_payload(include_images=True)

    # ------------------------------------------------------------------
    # Exact 7-DoF URDF IK Reachability Check (Designer Guidance Only)
    # ------------------------------------------------------------------
    @staticmethod
    def _place_quat(pitch_deg: float, yaw_deg: float) -> np.ndarray:
        a = math.radians(pitch_deg)
        c, s = math.cos(a / 2.0), math.sin(a / 2.0)
        qp = np.array([(c - s) / 2.0, -(c + s) / 2.0, (c + s) / 2.0, -(c - s) / 2.0], dtype=np.float64)
        y = math.radians(yaw_deg)
        cy, sy = math.cos(y / 2.0), math.sin(y / 2.0)
        w, x, yq, z = qp
        return np.array([cy * w - sy * z, cy * x - sy * yq, cy * yq + sy * x, cy * z + sy * w], dtype=np.float64)

    def _ik_box_error(self, cx: float, cy: float, yaw_deg: float) -> tuple[float, float]:
        """Return worst (pos_err_mm, rot_err_deg) across both target columns & hover/place heights."""
        env = self.env
        if env is None:
            return 0.0, 0.0
        saved_qpos = env.data.qpos.copy()
        saved_qvel = env.data.qvel.copy()
        q_home = env.DEPLOYMENT_HOME[:7]
        yaw = math.radians(yaw_deg)
        q_tgt = self._place_quat(0.0, yaw_deg)
        worst_pos = 0.0
        worst_rot = 0.0
        try:
            for tcol in (-0.028, +0.028):
                px = cx + tcol * math.cos(yaw)
                py = cy + tcol * math.sin(yaw)
                for z in (0.848, 0.766):
                    q_sol = env.solve_ik(np.array([px, py, z], dtype=np.float64), q_tgt, initial_q=q_home, arm="L")
                    for j_i, jname in enumerate(env._qpos_ids):
                        if j_i < 7:
                            env.data.qpos[env._qpos_ids[jname]] = q_sol[j_i]
                    mujoco.mj_forward(env.model, env.data)
                    sp = env.data.site_xpos[env._eef_sites[0]]
                    sq = np.empty(4, dtype=np.float64)
                    mujoco.mju_mat2Quat(sq, env.data.site_xmat[env._eef_sites[0]])
                    pe = float(np.linalg.norm(sp - np.array([px, py, z]))) * 1000.0
                    re = math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(sq, q_tgt))))))
                    worst_pos = max(worst_pos, pe)
                    worst_rot = max(worst_rot, re)
        finally:
            env.data.qpos[:] = saved_qpos
            env.data.qvel[:] = saved_qvel
            mujoco.mj_forward(env.model, env.data)
        return worst_pos, worst_rot

    def _evaluate_reachability(self) -> None:
        """Compute exact URDF IK reachability for current target box(es) + live X safe bounds."""
        self.reachability_warning = None
        self.reachable_ok = True
        if self.env is None:
            return

        ty = float(self.spec.target_y)
        yaw = float(self.spec.target_yaw_deg)
        ok_xs: list[float] = []
        for x_mm in range(-45, 146, 15):
            pe, re = self._ik_box_error(x_mm / 1000.0, ty, yaw)
            if pe <= 2.2 and re <= 2.5:
                ok_xs.append(x_mm / 1000.0)
        if ok_xs:
            self.reachable_x_bounds = (min(ok_xs), max(ok_xs))
        else:
            self.reachable_x_bounds = (-0.040, 0.030)

        pe1, re1 = self._ik_box_error(float(self.spec.target_x), ty, yaw)
        warnings: list[str] = []
        if pe1 > 2.5 or re1 > 3.0:
            self.reachable_ok = False
            warnings.append(
                f"TGT1 ({self.spec.target_x*1000:.0f},{ty*1000:.0f})mm {yaw:+.0f}° 超出左臂机械关节极限 "
                f"(IK误差 {pe1:.1f}mm / {re1:.1f}°；当前角度安全 X 范围 [{self.reachable_x_bounds[0]*1000:.0f}, {self.reachable_x_bounds[1]*1000:.0f}]mm)"
            )
        if self.spec.mode in ("two-boxes", "two-boxes-20"):
            pe2, re2 = self._ik_box_error(
                float(self.spec.spare_x), float(self.spec.spare_y), float(self.spec.spare_yaw_deg)
            )
            if pe2 > 2.5 or re2 > 3.0:
                self.reachable_ok = False
                warnings.append(
                    f"TGT2 ({self.spec.spare_x*1000:.0f},{self.spec.spare_y*1000:.0f})mm {self.spec.spare_yaw_deg:+.0f}° 超出机械臂可达范围 (IK误差 {pe2:.1f}mm / {re2:.1f}°)"
                )
            # Oriented separating-axis check so two target boxes never physically overlap at spawn
            y1, y2 = math.radians(yaw), math.radians(float(self.spec.spare_yaw_deg))
            u1, v1 = (math.cos(y1), math.sin(y1)), (-math.sin(y1), math.cos(y1))
            u2, v2 = (math.cos(y2), math.sin(y2)), (-math.sin(y2), math.cos(y2))
            # Both two-boxes (5+5) and two-boxes-20 (10+10) use two 2x5 trays (outer half-size 69 x 41 mm)
            hx_b = 0.069
            hy_b = 0.041
            dx_b = float(self.spec.spare_x) - float(self.spec.target_x)
            dy_b = float(self.spec.spare_y) - ty
            separated = False
            for ax, ay in (u1, v1, u2, v2):
                proj_d = abs(ax * dx_b + ay * dy_b)
                e1 = abs(ax * u1[0] + ay * u1[1]) * hx_b + abs(ax * v1[0] + ay * v1[1]) * hy_b
                e2 = abs(ax * u2[0] + ay * u2[1]) * hx_b + abs(ax * v2[0] + ay * v2[1]) * hy_b
                if proj_d >= (e1 + e2 + 0.002):
                    separated = True
                    break
            if not separated:
                self.reachable_ok = False
                warnings.append("TGT1 与 TGT2 盒体发生物理重叠（请拖动分开或点击 Auto-Fit）")
        in_src_n = int(self.info.get("cookies_in_source", 80))
        req_n = int(self.info.get("required_cookies", 10))
        if in_src_n < req_n:
            self.reachable_ok = False
            warnings.append(f"源盒饼干不足 ({in_src_n} < 需要 {req_n} 块)")
        if warnings:
            self.reachability_warning = " | ".join(warnings)

    def autofit_reachable(self) -> dict[str, Any]:
        """Slide target box(es) to the nearest 7-DoF IK-reachable & non-overlapping pose(s)."""
        spec = CustomSceneSpec.from_dict(self.spec.to_dict())
        spec.kind = "custom"

        def _fit_one(cur_x: float, cur_y: float, yaw: float, other_box: tuple[float, float, float, float, float] | None = None):
            c, s = abs(math.cos(math.radians(yaw))), abs(math.sin(math.radians(yaw)))
            hx, hy = 0.069, (0.057 if "2x10" in spec.mode else 0.041)
            wx = c * hx + s * hy
            wy = s * hx + c * hy
            yr = math.radians(yaw)
            u1, v1 = (math.cos(yr), math.sin(yr)), (-math.sin(yr), math.cos(yr))
            best_xy = None
            best_dist = 1e9
            for x_mm in range(-40, 125, 8):
                for y_mm in range(36, 172, 8):
                    tx, ty = x_mm / 1000.0, y_mm / 1000.0
                    if abs(tx - spec.source_x) < (wx + 0.130) and abs(ty - spec.source_y) < (wy + 0.115):
                        continue
                    if other_box is not None:
                        ox, oy, oyaw, ohx, ohy = other_box
                        yr2 = math.radians(oyaw)
                        u2, v2 = (math.cos(yr2), math.sin(yr2)), (-math.sin(yr2), math.cos(yr2))
                        dx, dy = tx - ox, ty - oy
                        sep = False
                        for ax, ay in (u1, v1, u2, v2):
                            d_p = abs(ax * dx + ay * dy)
                            e1 = abs(ax * u1[0] + ay * u1[1]) * hx + abs(ax * v1[0] + ay * v1[1]) * hy
                            e2 = abs(ax * u2[0] + ay * u2[1]) * ohx + abs(ax * v2[0] + ay * v2[1]) * ohy
                            if d_p >= (e1 + e2 + 0.008):
                                sep = True
                                break
                        if not sep:
                            continue
                    pe, re = self._ik_box_error(tx, ty, yaw)
                    if pe <= 1.8 and re <= 2.0:
                        d = math.hypot(tx - cur_x, ty - cur_y)
                        if d < best_dist:
                            best_dist = d
                            best_xy = (tx, ty)
            return best_xy, (hx, hy)

        xy1, (hx1, hy1) = _fit_one(spec.target_x, spec.target_y, float(spec.target_yaw_deg))
        if xy1 is not None:
            spec.target_x, spec.target_y = xy1
        if spec.mode in ("two-boxes", "two-boxes-20"):
            xy2, _ = _fit_one(
                spec.spare_x,
                spec.spare_y,
                float(spec.spare_yaw_deg),
                other_box=(spec.target_x, spec.target_y, float(spec.target_yaw_deg), hx1, hy1),
            )
            if xy2 is not None:
                spec.spare_x, spec.spare_y = xy2
        return self.apply_scene(spec, quick_preview=False)

    # ------------------------------------------------------------------
    # Mid-episode live perturbation (for fun interactive testing!)
    # ------------------------------------------------------------------
    def perturb_live(self, kind: str, *, seed: int | None = None) -> dict[str, Any]:
        """Inject a live physical perturbation without resetting the episode."""
        env = self.env
        if env is None:
            return self.build_state_payload(include_images=False)
        self._fresh_cams.clear()
        rng = np.random.default_rng(seed)
        if kind == "nudge_target":
            t_jid = env._id(mujoco.mjtObj.mjOBJ_JOINT, "target_bin_free")
            adr = int(env.model.jnt_qposadr[t_jid])
            dx, dy = rng.uniform(-0.006, 0.006, size=2)
            env.data.qpos[adr] += float(dx)
            env.data.qpos[adr + 1] += float(dy)
            mujoco.mj_forward(env.model, env.data)
        elif kind == "remove_cookie":
            active = getattr(env, "_active", None)
            if active is not None:
                in_src = [
                    i for i in np.flatnonzero(active).tolist()
                    if env._cookie_inside_source(i)
                ]
                if in_src:
                    pick = int(rng.choice(in_src))
                    env._remove_cookie(pick)
                    mujoco.mj_forward(env.model, env.data)
        self._refresh_all_views()
        return self.build_state_payload(include_images=True)

    # ------------------------------------------------------------------
    # Single Simulation + Inference Step (100% Public Observations Only!)
    # ------------------------------------------------------------------
    def step_once(self, *, render_ui: bool = True, render_hd: bool = True) -> dict[str, Any]:
        """Run one control step: public RGB (lazy/phase-split/strict) -> V27Policy.act() -> env.step() -> 3D render."""
        env = self.env
        if env is None or self.obs is None:
            return self.build_state_payload(include_images=False)

        t0 = time.perf_counter()

        # Render policy cameras ONLY if needed (or always in strict_3cam mode).
        # - V27Policy NEVER reads right_wrist, and NEVER reads any image in Tier-1 motion phases.
        # - Step-0 (and immediately after scene edits) reuses already-rendered _fresh_cams unless strict_3cam.
        # - Once locked (source_geometry_known, initial_target_known, calibration_locked), V27FastVision
        #   skips front on ph in (1, 2) and skips left_wrist on ph in (12, 14): exact action equivalence.
        needs_vis = self.strict_3cam or policy_needs_vision_cameras(self.policy)
        if needs_vis:
            want_front = True
            want_left = True
            if not self.strict_3cam:
                state = self.policy.state
                if (
                    float(state["source_geometry_known"][0, 0].item()) > 0.5
                    and float(state["initial_target_known"][0, 0].item()) > 0.5
                    and float(state["calibration_locked"][0, 0].item()) > 0.5
                ):
                    ph = int(state["phase"][0].argmax().item())
                    if ph in (1, 2):
                        want_front = False
                    elif ph in (12, 14):
                        want_left = False

            need_front = want_front and (
                self.strict_3cam
                or self.last_front_rgb is None
                or "front" not in self._fresh_cams
            )
            need_left = want_left and (
                self.strict_3cam
                or self.last_left_rgb is None
                or "left_wrist" not in self._fresh_cams
            )
            need_right = self.strict_3cam

            if need_front or need_left or need_right:
                env.render_cameras = True
                if need_front:
                    self._set_front_rgb(env._render_camera("front"))
                if need_left:
                    self._set_left_rgb(env._render_camera("left_wrist"))
                if need_right:
                    self.obs["observation.images.right_wrist"] = env._render_camera("right_wrist")
                env.render_cameras = False

            if want_front and self.last_front_rgb is not None:
                self.obs["observation.images.front"] = self.last_front_rgb
            if want_left and self.last_left_rgb is not None:
                self.obs["observation.images.left_wrist"] = self.last_left_rgb

        # Public-observation-only inference!
        action = self.policy.act(self.obs, COURSE_PROMPT)

        # Physics step (env.render_cameras is False so zero wasted right_wrist render)
        self.obs, _, terminated, truncated, self.info = env.step(action)
        self._fresh_cams.clear()
        self.step_count += 1
        cur_eef = np.asarray(self.obs["observation.eef_pose"][:3], dtype=np.float64)
        if self._prev_eef_pos is not None:
            self.last_eef_speed_m_s = float(np.linalg.norm(cur_eef - self._prev_eef_pos) * 20.0)
        self._prev_eef_pos = cur_eef.copy()

        # Refresh robot-eye PiP thumbnails periodically during Tier-1 motion only when fast_view=False
        self.pip_refresh_counter += 1
        if render_ui:
            if (not self.fast_view) and (not needs_vis) and (self.pip_refresh_counter % 6 == 0):
                env.render_cameras = True
                self._set_front_rgb(env._render_camera("front"))
                self._set_left_rgb(env._render_camera("left_wrist"))
                env.render_cameras = False

            # Render main 640x480 interactive 3D viewport (unless offloaded to async RenderWorker)
            if render_hd and self.hd_renderer is not None:
                tr0 = time.perf_counter()
                self.last_hd_rgb = self._render_hd()
                self.last_render_ms = (time.perf_counter() - tr0) * 1000.0
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0

        # Record frame to MP4 if recording is active and rendered synchronously
        if render_ui and render_hd and self.recording and self.last_hd_rgb is not None:
            self.write_video_frame(self.last_hd_rgb)

        if bool(self.info.get("success", False)):
            self.success = True
            self.status = "success"
        elif terminated or truncated or self.step_count >= self.max_steps:
            self.status = "failed"
        elif getattr(self.policy, "finished", False):
            # Policy requested halt after exhausting retries
            self.status = "failed"

        return self.build_state_payload(include_images=render_ui, include_hd=render_hd)

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------
    def _render_hd(self) -> np.ndarray:
        assert self.hd_renderer is not None and self.env is not None
        return render_hd_frame(
            self.hd_renderer,
            self.env.data,
            self.camera,
            self.scene_opt,
            fast_view=self.fast_view,
            recording=self.recording,
        )

    def _refresh_all_views(self) -> None:
        if self.env is None:
            return
        self.env.render_cameras = True
        front = self.env._render_camera("front")
        left = self.env._render_camera("left_wrist")
        self.env.render_cameras = False
        self._set_front_rgb(front)
        self._set_left_rgb(left)
        self._fresh_cams = {"front", "left_wrist"}
        if self.obs is not None:
            self.obs["observation.images.front"] = front
            self.obs["observation.images.left_wrist"] = left
        if self.hd_renderer is not None:
            self.last_hd_rgb = self._render_hd()

    def render_orbit_only(self) -> dict[str, Any]:
        """Fast single-frame 3D re-render when the user orbits/zooms while paused."""
        if self.env is None:
            return {}
        t0 = time.perf_counter()
        if self.hd_renderer is not None:
            self.last_hd_rgb = self._render_hd()
        self.last_render_ms = (time.perf_counter() - t0) * 1000.0
        hd_jpg = _encode_jpeg_b64(self.last_hd_rgb, quality=82) if self.last_hd_rgb is not None else ""
        if hd_jpg:
            self._cached_hd_jpg = hd_jpg
        return {
            "type": "frame_only",
            "hd_jpg": hd_jpg,
            "render_ms": round(self.last_render_ms, 1),
        }

    # ------------------------------------------------------------------
    # Video recording
    # ------------------------------------------------------------------
    def write_video_frame(self, rgb: np.ndarray) -> None:
        if self.recording and self._video_writer is not None and cv2 is not None:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            self._video_writer.write(bgr)
            self.recorded_frames += 1

    def start_recording(self) -> str:
        self.stop_recording()
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = RECORDINGS_DIR / f"a3_demo_{stamp}.mp4"
        for fourcc_name in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*fourcc_name),
                20.0,
                (self.width, self.height),
            )
            if writer.isOpened():
                self._video_writer = writer
                self._video_path = path
                self.recording = True
                self.recorded_frames = 0
                return path.name
            writer.release()
        raise RuntimeError("Could not initialize MP4 VideoWriter")

    def stop_recording(self) -> str | None:
        filename = self._video_path.name if self._video_path is not None else None
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        self.recording = False
        return filename

    # ------------------------------------------------------------------
    # Telemetry payload
    # ------------------------------------------------------------------
    def build_state_payload(
        self,
        *,
        include_images: bool = True,
        include_hd: bool = True,
        force_all_images: bool = False,
    ) -> dict[str, Any]:
        pol_tel = read_policy_telemetry(self.policy)
        env = self.env
        eef_left = [0.0, 0.0, 0.0]
        eef_right = [0.0, 0.0, 0.0]
        force_l_in, force_l_out, force_r_in, force_r_out = 0.0, 0.0, 0.0, 0.0
        grip_l, grip_r = 1.0, 1.0

        if self.obs is not None:
            eef = np.asarray(self.obs["observation.eef_pose"], dtype=np.float64)
            eef_left = [round(float(v), 4) for v in eef[:3]]
            eef_right = [round(float(v), 4) for v in eef[7:10]]
            frc = np.asarray(self.obs["observation.force"], dtype=np.float64)
            # indices 12,13 = L finger inner/outer touch; 14,15 = R finger inner/outer touch
            force_l_in, force_l_out = float(frc[12]), float(frc[13])
            force_r_in, force_r_out = float(frc[14]), float(frc[15])
            st = np.asarray(self.obs["observation.state"], dtype=np.float64)
            grip_l, grip_r = float(st[7]), float(st[15])

        metrics = self.info.get("scenario_metrics") or {}
        score = int(self.info.get("cookies_in_target", 0))
        required = int(self.info.get("required_cookies", 10))
        in_source = int(self.info.get("cookies_in_source", metrics.get("cookies_in_source", 0)))
        outside = int(metrics.get("cookies_outside_containers", 0))
        target_counts = list(metrics.get("target_counts") or [score])
        target_columns = metrics.get("target_column_counts", self.info.get("target_column_counts"))
        if target_columns is None and self.step_count == 0:
            target_columns = [0, 0]
        target_capacity = (
            (20 if self.spec.mode.startswith("2x10") else 10)
            if len(target_counts) == 1
            else required
        )
        stable_steps = int(self.info.get("success_hold_count", 0))
        stable_required = int(self.info.get("required_success_hold_steps", 5))

        payload: dict[str, Any] = {
            "type": "state",
            "status": self.status,
            "success": bool(self.success),
            "step": int(self.step_count),
            "max_steps": int(self.max_steps),
            "sim_time": round(float(env.data.time) if env is not None else 0.0, 2),
            "score": score,
            "required": required,
            "target_counts": target_counts,
            "target_columns": list(map(int, target_columns)) if target_columns is not None else None,
            "target_capacity": int(target_capacity),
            "stable_steps": stable_steps,
            "stable_required": stable_required,
            "in_source": in_source,
            "outside": outside,
            "overlap_warning": self.overlap_warning,
            "reachability_warning": self.reachability_warning,
            "reachable_ok": bool(self.reachable_ok),
            "reachable_x_bounds": [round(self.reachable_x_bounds[0], 4), round(self.reachable_x_bounds[1], 4)],
            "policy_mode": self.policy_mode,
            "hw_speed": float(self.hw_speed),
            "eef_speed_m_s": round(float(self.last_eef_speed_m_s), 2),
            "strict_3cam": bool(self.strict_3cam),
            "fast_view": bool(self.fast_view),
            "policy": pol_tel,
            "step_ms": round(float(self.last_step_ms), 1),
            "render_ms": round(float(self.last_render_ms), 1),
            "eef_left": eef_left,
            "eef_right": eef_right,
            "forces": {
                "l_inner": round(force_l_in, 2),
                "l_outer": round(force_l_out, 2),
                "r_inner": round(force_r_in, 2),
                "r_outer": round(force_r_out, 2),
            },
            "grippers": {"left": round(grip_l, 2), "right": round(grip_r, 2)},
            "recording": bool(self.recording),
            "recorded_frames": int(self.recorded_frames),
            "last_video": self._video_path.name if (not self.recording and self._video_path) else None,
            "spec_version": int(self.spec_version),
            "spec": self._spec_dict,
        }
        if include_images:
            if include_hd:
                if self.last_hd_rgb is not None:
                    self._cached_hd_jpg = _encode_jpeg_b64(self.last_hd_rgb, quality=82)
                    payload["hd_jpg"] = self._cached_hd_jpg
                elif force_all_images and self._cached_hd_jpg:
                    payload["hd_jpg"] = self._cached_hd_jpg
            if self._front_dirty and self.last_front_rgb is not None:
                self._cached_front_jpg = _encode_jpeg_b64(self.last_front_rgb, quality=74)
                self._front_dirty = False
                payload["front_jpg"] = self._cached_front_jpg
            elif force_all_images and self._cached_front_jpg:
                payload["front_jpg"] = self._cached_front_jpg
            if self._left_dirty and self.last_left_rgb is not None:
                self._cached_left_jpg = _encode_jpeg_b64(self.last_left_rgb, quality=74)
                self._left_dirty = False
                payload["left_jpg"] = self._cached_left_jpg
            elif force_all_images and self._cached_left_jpg:
                payload["left_jpg"] = self._cached_left_jpg
        return payload

    def close(self) -> None:
        self.stop_recording()
        self._close_env()
