"""Thermal-aware aiohttp + WebSocket server for the A3 Dual-Arm Live Simulation Studio.

Architecture:
- Asyncio main thread handles HTTP + WebSocket I/O cleanly with zero blocking.
- A dedicated simulation worker thread owns MuJoCo env, policy cameras, and V27Policy,
  sleeping on a threading.Condition whenever idle/paused/finished (0.0% CPU!).
- A dedicated async RenderWorker thread overlaps HD 3D viewport rendering (with its own
  mujoco.MjData + mujoco.Renderer created/closed strictly on the RenderWorker thread)
  and JPEG encoding behind env.step(), falling back cleanly to synchronous fast-view
  rendering if the platform OpenGL backend rejects cross-thread contexts.
- Auto-pauses automatically if all browser tabs disconnect so a fanless laptop never stays hot.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Callable

from aiohttp import WSMsgType, web
import mujoco
import numpy as np

# Ensure policy_v23 root is importable
POLICY_ROOT = Path(__file__).resolve().parents[1]
if str(POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(POLICY_ROOT))

from demo import live_scene
from demo.scene_session import (
    CAMERA_PRESETS,
    DEMO_DIR,
    OFFICIAL_PRESETS,
    RECORDINGS_DIR,
    CustomSceneSpec,
    HD_JPEG_QUALITY,
    PIP_JPEG_QUALITY,
    InteractiveCookieSession,
    _encode_jpeg_b64,
    create_hd_renderer,
    render_hd_frame,
)

STATIC_DIR = DEMO_DIR / "static"

# The scene editor owns these inputs. The controller receives only observations.
EXAMPLES: dict[str, str] = {
    "CORNER": "Four prefilled · corner tray · 3×",
    "DUO": "Two boxes · 5 + 5 · 3×",
    "BERRY": "Berry · fallen cookies · 3×",
    "R1": "62° · reach warning · 1×",
    "U10": "Separated, tilted stacks · 3×",
    "COV08": "Far leaning stack · 1×",
    "COV23": "Three gaps · 2×",
    "COV26": "Dense tilted column · 3×",
    "MG01": "Four gaps · 3×",
    "COV34": "Two separate stacks · 1×",
    "COV25": "Half column · 3×",
    "COV24": "Blocked first grip · 2×",
    "COV17": "Near the wall · 1×",
    "Z06": "Fast narrow tray · 3×",
    "E04": "Fallen cookies · 3×",
    "Y03": "Narrow tray · 2×",
    "M23": "Packed source · 2×",
    "E06": "Leaning columns · 2×",
    "A05": "Half-filled box · 3×",
    "M29": "One leaning stack · 2×",
    "I03": "Ten scattered cookies · 2×",
    "N10": "Two fallen cookies · 2×",
    "N12": "Two rotated boxes · 1×",
}
CASE_FILE = DEMO_DIR.parent / "cases.json"

SPEED_PERIOD_S: dict[str, float] = {
    "eco": 0.200,       # 5 Hz cap (ultra-cool for fanless MacBook Air)
    "smooth": 0.100,    # 10 Hz cap
    "realtime": 0.050,  # 20 Hz cap (exact 1.0x simulator control_hz)
    "max": 0.0,         # Uncapped, render every control step
    "sprint": 0.0,      # Uncapped, sample preview frames when the display is busy
}


class ProcessCpuMonitor:
    """Lightweight stdlib CPU% estimator (zero external dependencies)."""

    def __init__(self) -> None:
        self._ncpu = max(1, os.cpu_count() or 1)
        self._last_wall = time.perf_counter()
        self._last_cpu = self._proc_cpu()
        self.total_pct = 0.0
        self.core_pct = 0.0

    @staticmethod
    def _proc_cpu() -> float:
        return time.process_time()

    def sample(self) -> tuple[float, float]:
        now_wall = time.perf_counter()
        dt = now_wall - self._last_wall
        if dt >= 0.45:
            now_cpu = self._proc_cpu()
            dcpu = max(0.0, now_cpu - self._last_cpu)
            self.core_pct = min(100.0 * self._ncpu, (dcpu / dt) * 100.0)
            self.total_pct = min(100.0, self.core_pct / self._ncpu)
            self._last_wall = now_wall
            self._last_cpu = now_cpu
        return round(self.total_pct, 1), round(self.core_pct, 1)


def _position_view(model: mujoco.MjModel, data: mujoco.MjData, job: dict[str, Any]) -> None:
    """Derive all three display poses from the same simulation snapshot."""
    data.qpos[:] = job["qpos"]
    if model.nmocap > 0 and job["mocap_pos"] is not None:
        data.mocap_pos[:] = job["mocap_pos"]
        data.mocap_quat[:] = job["mocap_quat"]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)


class _CameraPair:
    """Display-only front and wrist views. One render thread owns this GL context."""

    def __init__(self, model: mujoco.MjModel) -> None:
        size = 512
        self.renderer = create_hd_renderer(model, width=size, height=size)
        self.data = mujoco.MjData(model)
        self.options = mujoco.MjvOption()

    def render(self, job: dict[str, Any]) -> tuple[str, str]:
        _position_view(self.renderer.model, self.data, job)

        def image(camera: str) -> str:
            rgb = render_hd_frame(self.renderer, self.data, camera, self.options, fast_view=True)
            return _encode_jpeg_b64(rgb, quality=PIP_JPEG_QUALITY)

        return image("front"), image("left_wrist")


class RenderWorker:
    """Dedicated HD 3D viewport render + JPEG thread overlapping behind env.step().

    Creates and closes its mujoco.Renderer strictly on this thread (macOS CGL &
    Linux OSMesa/EGL thread-safe) and uses a private mujoco.MjData(model).
    Blocks on a condition variable when idle -> 0.0% idle CPU.
    """

    def __init__(
        self,
        emit_cb: Callable[[dict[str, Any]], None],
        *,
        width: int = 640,
        height: int = 480,
        on_done: Callable[[], None] | None = None,
    ) -> None:
        self._emit_cb = emit_cb
        self._on_done = on_done
        self.width = int(width)
        self.height = int(height)
        self._cond = threading.Condition()
        self._pending: deque[tuple[Any, ...]] = deque()
        self._active = False
        self._active_frame = False
        self._active_started_at = 0.0
        self._last_step_done_at = 0.0
        self._last_submit_bubble_s = 0.0
        self._recent_render_s: deque[float] = deque(maxlen=8)
        self._timing_key: tuple[bool, bool] | None = None
        self._model: mujoco.MjModel | None = None
        self._render_data: mujoco.MjData | None = None
        self._renderer: mujoco.Renderer | None = None
        self._camera = mujoco.MjvCamera()
        self._scene_opt = mujoco.MjvOption()
        self._pip_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="A3Cameras")
        self._pip: _CameraPair | None = None
        self._encode_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="A3Encode")
        self._pending_post = 0
        self._pending_frame_encodes = 0
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="A3RenderWorker", daemon=True)
        self._thread.start()

    def _wait_post_idle(self) -> None:
        with self._cond:
            while self._pending_post > 0:
                self._cond.wait()

    def _finish_emit(self, payload: dict[str, Any]) -> None:
        try:
            self._emit_cb(payload)
        finally:
            with self._cond:
                self._pending_post = max(0, self._pending_post - 1)
                self._cond.notify_all()

    def _emit_in_order(self, payload: dict[str, Any]) -> None:
        with self._cond:
            defer = self._pending_post > 0
            if defer:
                self._pending_post += 1
        if defer:
            self._encode_thread.submit(self._finish_emit, payload)
        else:
            self._emit_cb(payload)

    def _close_renderer_on_thread(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if self._pip is not None:
            try:
                self._pip_thread.submit(self._pip.renderer.close).result()
            except Exception:
                pass
            self._pip = None
        self._render_data = None
        self._model = None

    def pacing_snapshot(self) -> tuple[int, float, float]:
        """Return (in_flight_frames, active_started_at, recent_min_render_seconds)."""
        with self._cond:
            pending_frames = sum(1 for item in self._pending if item[0] == "frame")
            in_flight = int(self._active_frame) + self._pending_frame_encodes + pending_frames
            # Anchor slack to active render start; if a queued frame is about to start, anchor at now;
            # if render thread is idle (only post-encode in flight), return 0.0 so SimWorker steps immediately.
            if self._active_frame:
                started = self._active_started_at
            elif pending_frames:
                started = time.perf_counter()
            else:
                started = 0.0
            min_render_s = min(self._recent_render_s) if len(self._recent_render_s) >= 2 else 0.0
            return in_flight, started, min_render_s

    def last_submit_bubble_s(self) -> float:
        """Return render-idle gap measured on the most recent step-frame submission."""
        with self._cond:
            return self._last_submit_bubble_s

    def cancel_pending_frames(self) -> int:
        """Drop unstarted async step frames before a scene replacement (reset/load)."""
        dropped = 0
        with self._cond:
            kept: deque[tuple[Any, ...]] = deque()
            for item in self._pending:
                if item[0] == "frame" and item[1].get("done") is None:
                    payload = item[1].get("payload")
                    if payload and (
                        payload.get("edit_id") is not None
                        or payload.get("option_id") is not None
                        or payload.get("run_ack") is not None
                    ):
                        # Skip obsolete HD render but preserve client ack token in FIFO order.
                        kept.append(("emit", payload))
                    else:
                        dropped += 1
                else:
                    kept.append(item)
            self._pending = kept
            if dropped:
                self._cond.notify_all()
        return dropped

    def submit_emit(self, payload: dict[str, Any]) -> None:
        """Emit a lightweight state payload in strict FIFO order behind queued frames."""
        with self._cond:
            if self._stopped or (not self._active and not self._pending and self._pending_post == 0):
                direct = True
            else:
                self._pending.append(("emit", payload))
                self._cond.notify_all()
                direct = False
        if direct:
            self._emit_cb(payload)

    def update_pending_camera(self, cam: dict[str, Any]) -> int:
        """Apply latest orbit camera to any unstarted queued frame."""
        updated = 0
        with self._cond:
            for item in self._pending:
                if item[0] == "frame":
                    item[1]["cam"] = cam
                    updated += 1
        return updated

    def bind_model(self, model: mujoco.MjModel) -> None:
        """Bind/recreate HD renderer on the RenderWorker thread (no-op if already bound)."""
        if self._stopped or (self._model is model and self._renderer is not None):
            return
        self.drain()
        done = threading.Event()
        err: list[Exception] = []
        with self._cond:
            if self._stopped:
                return
            self._pending.append(("bind", model, done, err))
            self._cond.notify_all()
        done.wait()
        if err:
            raise err[0]

    def unbind_model(self) -> None:
        """Drain and close HD renderer strictly on the RenderWorker thread before env.close()."""
        if self._stopped:
            return
        self.drain()
        done = threading.Event()
        with self._cond:
            if self._stopped:
                return
            self._pending.append(("unbind", done))
            self._cond.notify_all()
        done.wait()

    def drain(self) -> None:
        """Wait until all queued renders, encodes, & emissions have completed."""
        with self._cond:
            while (self._active or self._pending or self._pending_post > 0) and not self._stopped:
                self._cond.wait()

    def submit_frame(
        self,
        *,
        qpos: np.ndarray,
        mocap_pos: np.ndarray | None,
        mocap_quat: np.ndarray | None,
        cam: dict[str, Any],
        fast_view: bool,
        recording: bool,
        payload: dict[str, Any] | None,
        video_cb: Callable[[np.ndarray], int] | None = None,
        emit: bool = True,
        wait: bool = False,
    ) -> dict[str, Any] | None:
        """Queue an HD render + JPEG job; optionally wait for completion."""
        done = threading.Event() if wait else None
        out_box: list[dict[str, Any] | None] = [payload]
        job = {
            "qpos": qpos,
            "mocap_pos": mocap_pos,
            "mocap_quat": mocap_quat,
            "cam": cam,
            "fast_view": bool(fast_view),
            "recording": bool(recording),
            "payload": payload,
            "video_cb": video_cb,
            "emit": bool(emit),
            "done": done,
            "out_box": out_box,
        }
        with self._cond:
            if self._stopped:
                return payload
            if payload is not None and payload.get("_is_step"):
                has_frame = self._active_frame or any(item[0] == "frame" for item in self._pending)
                if not has_frame and self._last_step_done_at > 0.0:
                    self._last_submit_bubble_s = max(0.0, time.perf_counter() - self._last_step_done_at)
                else:
                    self._last_submit_bubble_s = 0.0
            self._pending.append(("frame", job))
            self._cond.notify_all()
        if done is not None:
            done.wait()
        return out_box[0]

    def stop(self) -> None:
        with self._cond:
            if self._stopped:
                return
            self._stopped = True
            self._pending = deque(
                item for item in self._pending
                if item[0] != "frame" or item[1].get("done") is not None
            )
            self._pending.append(("stop",))
            self._cond.notify_all()
        self._thread.join(timeout=10.0)

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._pending:
                        self._cond.wait()
                    item = self._pending.popleft()
                    self._active = True
                    self._active_frame = item[0] == "frame"
                    t_job0 = time.perf_counter()
                    if self._active_frame:
                        self._active_started_at = t_job0
                kind = item[0]
                rendered_full = False
                is_step_frame = False
                timing_key: tuple[bool, bool] | None = None
                try:
                    if kind == "stop":
                        self._wait_post_idle()
                        self._close_renderer_on_thread()
                        break
                    if kind == "emit":
                        self._emit_in_order(item[1])
                    elif kind == "unbind":
                        done = item[1]
                        try:
                            self._wait_post_idle()
                            self._close_renderer_on_thread()
                        finally:
                            done.set()
                    elif kind == "bind":
                        _, model, done, err = item
                        try:
                            if self._model is not model or self._renderer is None:
                                self._wait_post_idle()
                                self._close_renderer_on_thread()
                                r = create_hd_renderer(model, width=self.width, height=self.height)
                                rdata = mujoco.MjData(model)
                                self._model = model
                                self._renderer = r
                                self._render_data = rdata
                                self._pip = self._pip_thread.submit(_CameraPair, model).result()
                        except Exception as exc:
                            self._close_renderer_on_thread()
                            err.append(exc)
                        finally:
                            done.set()
                    elif kind == "frame":
                        job = item[1]
                        done = job["done"]
                        payload = job.get("payload")
                        # Capture before _process_frame -> _finish_frame -> _emit_cb pops "_is_step".
                        is_step_frame = bool(payload is not None and payload.get("_is_step"))
                        if is_step_frame:
                            timing_key = (bool(job.get("fast_view")), bool(job.get("recording")))
                        handed_off = False
                        try:
                            rendered_full, handed_off = self._process_frame(job)
                        except Exception as exc:
                            if job.get("emit") and payload is not None:
                                self._emit_in_order(payload)
                            else:
                                self._emit_in_order({"type": "error", "message": f"Render error: {exc}"})
                        finally:
                            if not handed_off and done is not None:
                                done.set()
                finally:
                    now_done = time.perf_counter()
                    dt = now_done - t_job0
                    with self._cond:
                        if kind == "bind":
                            self._recent_render_s.clear()
                            self._timing_key = None
                            self._last_step_done_at = 0.0
                        elif kind == "unbind":
                            self._last_step_done_at = 0.0
                        elif rendered_full and is_step_frame:
                            if timing_key != self._timing_key:
                                self._recent_render_s.clear()
                                self._timing_key = timing_key
                            self._recent_render_s.append(dt)
                            self._last_step_done_at = now_done
                        elif kind == "frame":
                            self._last_step_done_at = 0.0
                        self._active = False
                        self._active_frame = False
                        self._cond.notify_all()
                    if kind != "emit" and self._on_done is not None:
                        self._on_done()
        finally:
            with self._cond:
                self._stopped = True
                self._active = False
                self._active_frame = False
                while self._pending:
                    rem = self._pending.popleft()
                    if rem[0] == "unbind":
                        rem[1].set()
                    elif rem[0] == "bind":
                        rem[2].set()
                    elif rem[0] == "frame" and rem[1].get("done") is not None:
                        rem[1]["done"].set()
                self._cond.notify_all()
            self._encode_thread.shutdown(wait=True)
            self._close_renderer_on_thread()
            self._pip_thread.shutdown(wait=True)

    def _finish_frame(
        self,
        job: dict[str, Any],
        rgb: np.ndarray,
        render_ms: float,
        pair: Any,
    ) -> None:
        done = job["done"]
        payload = job["payload"]
        try:
            rec_frames: int | None = None
            if job["recording"] and job["video_cb"] is not None:
                rec_frames = job["video_cb"](rgb)

            hd_jpg = _encode_jpeg_b64(rgb, quality=HD_JPEG_QUALITY)
            if payload is not None:
                if pair is not None:
                    payload["front_jpg"], payload["left_jpg"] = pair.result()
                payload["hd_jpg"] = hd_jpg
                payload["render_ms"] = round(render_ms, 1)
                if rec_frames is not None:
                    payload["recorded_frames"] = int(rec_frames)
                out_payload = payload
            else:
                out_payload = {
                    "type": "frame_only",
                    "hd_jpg": hd_jpg,
                    "render_ms": round(render_ms, 1),
                }
            job["out_box"][0] = out_payload
            if job["emit"]:
                self._emit_cb(out_payload)
        except Exception as exc:
            if job.get("emit") and payload is not None:
                self._emit_cb(payload)
            else:
                self._emit_cb({"type": "error", "message": f"Render error: {exc}"})
        finally:
            with self._cond:
                self._pending_frame_encodes = max(0, self._pending_frame_encodes - 1)
                self._pending_post = max(0, self._pending_post - 1)
                self._cond.notify_all()
            if done is not None:
                done.set()
            if self._on_done is not None:
                self._on_done()

    def _process_frame(self, job: dict[str, Any]) -> tuple[bool, bool]:
        payload = job["payload"]
        if self._renderer is None or self._render_data is None or self._model is None:
            if job["emit"] and payload is not None:
                self._emit_in_order(payload)
            return False, False

        t0 = time.perf_counter()
        rdata = self._render_data
        # Orbit-only commands move the free camera, leaving both robot views unchanged.
        pair = None
        if payload is not None and self._pip is not None:
            pair = self._pip_thread.submit(self._pip.render, job)
        _position_view(self._model, rdata, job)

        cam_s = job["cam"]
        self._camera.type = cam_s["type"]
        self._camera.fixedcamid = cam_s["fixedcamid"]
        self._camera.lookat[:] = cam_s["lookat"]
        self._camera.distance = cam_s["distance"]
        self._camera.azimuth = cam_s["azimuth"]
        self._camera.elevation = cam_s["elevation"]

        rgb = render_hd_frame(
            self._renderer,
            rdata,
            self._camera,
            self._scene_opt,
            fast_view=job["fast_view"],
            recording=job["recording"],
        )
        render_ms = (time.perf_counter() - t0) * 1000.0

        with self._cond:
            self._pending_frame_encodes += 1
            self._pending_post += 1
        try:
            self._encode_thread.submit(self._finish_frame, job, rgb, render_ms, pair)
        except Exception:
            with self._cond:
                self._pending_frame_encodes = max(0, self._pending_frame_encodes - 1)
                self._pending_post = max(0, self._pending_post - 1)
                self._cond.notify_all()
            raise
        return payload is not None, True


def _merge_wire_changes(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Merge consecutive partial edits from the same client, latest field winning."""
    merged = dict(first)
    for k, v in second.items():
        if k in ("stock", "lean_cols") and isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    return merged


def _try_merge_edit_cmds(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any] | None:
    """Merge two consecutive edits from the same client/epoch/run, or return None if incompatible."""
    mtype = second.get("type")
    client = second.get("_client")
    if (
        mtype not in ("apply_scene", "edit_live")
        or client is None
        or first.get("type") != mtype
        or first.get("_client") != client
        or first.get("run_id") != second.get("run_id")
        or first.get("scene_epoch") != second.get("scene_epoch")
        or (second.get("edit_id") is None and first.get("edit_id") is not None)
    ):
        return None
    if isinstance(first.get("changes"), dict) and isinstance(second.get("changes"), dict):
        return {**second, "changes": _merge_wire_changes(first["changes"], second["changes"])}
    if mtype == "apply_scene" and "changes" not in first and "changes" not in second:
        return second
    return None


def _check_design_stock(session: InteractiveCookieSession) -> str | None:
    """Reject starting/stepping a custom design scene when settled source stock is short."""
    if session.status != "design" or session.spec.kind != "custom":
        return None
    info = getattr(session, "info", None)
    if not isinstance(info, dict) or "cookies_in_source" not in info or "required_cookies" not in info:
        return None
    in_src = int(info["cookies_in_source"])
    req = int(info["required_cookies"])
    if in_src < req:
        return f"Add {req - in_src} more cookies to start ({in_src}/{req} in source)"
    return None


_TRANSIENT_STATE_KEYS = ("edit_id", "option_id", "run_ack", "notice", "edit_rejected")
_STOPPING_COMMANDS = frozenset({"pause", "step", "reset", "load_example", "load_preset"})


class _ClientChannel:
    """Per-client strictly ordered WebSocket outbound queue."""

    def __init__(self, ws: web.WebSocketResponse, min_seq: int | None) -> None:
        self.ws = ws
        self.min_seq = min_seq
        self.queue: asyncio.Queue[tuple[str, asyncio.Future[None] | None] | None] = asyncio.Queue()
        self.closed = False
        self.task: asyncio.Task[None] | None = None


class SimWorker:
    """Dedicated simulation thread with async RenderWorker overlap and 0% idle CPU."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        broadcast_cb,
        *,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.loop = loop
        self.broadcast_cb = broadcast_cb
        self.width = width
        self.height = height

        self._cond = threading.Condition()
        self._emit_lock = threading.Lock()
        self._stop = False
        self._running = False
        self._speed_mode = "realtime"
        from demo.scene_journal import SceneJournal
        self.journal = SceneJournal()
        self._commands: deque[dict[str, Any]] = deque()
        self._camera_dirty = False
        self._starting = False
        self._server_id = os.urandom(12).hex()
        self._message_seq = 0
        self._needs_full_settle = False

        self._cpu_mon = ProcessCpuMonitor()
        self._fps_times: deque[float] = deque(maxlen=20)
        self._latest_state: dict[str, Any] | None = None
        self._cached_hd_jpg: str = ""
        self._cached_front_jpg: str = ""
        self._cached_left_jpg: str = ""
        self._ready = threading.Event()
        self._init_error: Exception | None = None

        self._use_async_render = os.environ.get("A3_ASYNC_RENDER", "1") != "0"
        self._render_worker: RenderWorker | None = None
        self._recent_fast_step_s: deque[float] = deque(maxlen=8)
        self._bubble_guard_s = 0.0
        self._next_step_at = 0.0

        self._thread = threading.Thread(target=self._run, name="A3SimWorker", daemon=True)

    def start_thread(self) -> None:
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error

    def stop_thread(self) -> None:
        with self._cond:
            self._stop = True
            self._running = False
            self._cond.notify_all()
        self._thread.join(timeout=15.0)

    def get_latest_state(self) -> dict[str, Any] | None:
        """Return latest complete state snapshot with cached HD + PiP JPEGs for reconnects."""
        with self._emit_lock:
            if self._latest_state is None:
                return None
            snap = dict(self._latest_state)
            for key in _TRANSIENT_STATE_KEYS:
                snap.pop(key, None)
            snap["message_seq"] = self._message_seq
            snap.setdefault("speed_mode", self._speed_mode)
            if self._cached_hd_jpg:
                snap["hd_jpg"] = self._cached_hd_jpg
            if self._cached_front_jpg and not snap.get("front_jpg"):
                snap["front_jpg"] = self._cached_front_jpg
            if self._cached_left_jpg and not snap.get("left_jpg"):
                snap["left_jpg"] = self._cached_left_jpg
            return snap

    def _will_be_running_locked(self) -> bool:
        """Whether simulation will remain running after queued commands drain."""
        running = self._running or self._starting
        for cmd in self._commands:
            mtype = cmd.get("type")
            if mtype == "start":
                running = True
            elif mtype in _STOPPING_COMMANDS:
                running = False
        return running

    def enqueue(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        with self._cond:
            if mtype == "camera":
                # Coalesce consecutive relative camera deltas in FIFO command order so a
                # pre-preset drag can never execute after a subsequent camera_preset.
                delta = {
                    "d_az": float(msg.get("d_az", 0.0)),
                    "d_el": float(msg.get("d_el", 0.0)),
                    "d_dist": float(msg.get("d_dist", 0.0)),
                    "pan_dx": float(msg.get("pan_dx", 0.0)),
                    "pan_dy": float(msg.get("pan_dy", 0.0)),
                }
                if self._commands and self._commands[-1].get("type") == "camera":
                    prev = self._commands[-1]
                    for k, v in delta.items():
                        prev[k] += v
                else:
                    self._commands.append({"type": "camera", **delta})
            elif mtype == "camera_preset":
                # Absolute preset supersedes any trailing camera deltas or earlier presets ahead of it.
                while self._commands and self._commands[-1].get("type") in ("camera", "camera_preset"):
                    self._commands.pop()
                self._commands.append(msg)
            elif mtype in ("apply_scene", "edit_live"):
                # Coalesce consecutive edits only within the same known connection,
                # episode, and scene epoch, never dropping a pending edit_id without
                # a newer one and never overwriting raw edit_live without a patch.
                merged = _try_merge_edit_cmds(self._commands[-1], msg) if self._commands else None
                if merged is not None:
                    self._commands[-1] = merged
                else:
                    self._commands.append(msg)
            else:
                self._commands.append(msg)
            self._cond.notify_all()

    def _coalesce_pending_edit_locked(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """Merge any trailing compatible edits from the same client that arrived during a drain."""
        while self._commands:
            merged = _try_merge_edit_cmds(cmd, self._commands[0])
            if merged is None:
                break
            self._commands.popleft()
            cmd = merged
        return cmd

    def pause_if_running(self) -> None:
        with self._cond:
            if self._will_be_running_locked():
                self._commands.append({"type": "pause"})
                self._cond.notify_all()

    def _clear_fps(self) -> None:
        with self._emit_lock:
            self._fps_times.clear()

    def _emit(self, payload: dict[str, Any]) -> None:
        if not payload:
            return
        with self._emit_lock:
            self._message_seq += 1
            payload["message_seq"] = self._message_seq
            is_step = bool(payload.pop("_is_step", False))
            if is_step:
                self._fps_times.append(time.perf_counter())
            total_cpu, core_cpu = self._cpu_mon.sample()
            payload["cpu_total_pct"] = total_cpu
            payload["cpu_core_pct"] = core_cpu
            payload.setdefault("speed_mode", self._speed_mode)
            if len(self._fps_times) >= 2:
                span = self._fps_times[-1] - self._fps_times[0]
                payload["fps"] = round((len(self._fps_times) - 1) / span, 1) if span > 1e-4 else 0.0
            else:
                payload["fps"] = 0.0
            if payload.get("hd_jpg"):
                self._cached_hd_jpg = payload["hd_jpg"]
            if payload.get("front_jpg"):
                self._cached_front_jpg = payload["front_jpg"]
            if payload.get("left_jpg"):
                self._cached_left_jpg = payload["left_jpg"]
            if payload.get("type") == "state":
                payload["run_id"] = f'{self._server_id}-{payload["spec_version"]}'
                snap = dict(payload)
                for key in _TRANSIENT_STATE_KEYS:
                    snap.pop(key, None)
                self._latest_state = snap
            # Sim and render threads publish on the same FIFO. Submit while
            # holding the sequence lock so completed frames cannot overtake a pause.
            out = dict(payload)
            if self.loop.is_closed():
                return
            try:
                if inspect.iscoroutinefunction(self.broadcast_cb):
                    asyncio.run_coroutine_threadsafe(self.broadcast_cb(out), self.loop)
                else:
                    self.loop.call_soon_threadsafe(self.broadcast_cb, out)
            except RuntimeError:
                if not self._stop:
                    raise

    def _notify_render_done(self) -> None:
        with self._cond:
            self._cond.notify_all()

    @staticmethod
    def _step_is_heavy(session: InteractiveCookieSession) -> bool:
        if session.pending_edit is not None:
            return True
        fn = getattr(session, "next_step_needs_vision", None)
        return bool(fn()) if callable(fn) else False

    def _reset_pacing_stats(self) -> None:
        self._recent_fast_step_s.clear()
        self._bubble_guard_s = 0.0

    _MAX_SLACK_WAIT_S = 0.030

    def _emit_ordered(self, payload: dict[str, Any]) -> None:
        """Emit a non-rendered state payload in FIFO order behind any active render."""
        if payload.get("type") == "state":
            payload.setdefault("speed_mode", self._speed_mode)
        if self._render_worker is not None:
            self._render_worker.submit_emit(payload)
        else:
            self._emit(payload)

    def _step_pacing(self, session: InteractiveCookieSession) -> tuple[float | None, bool]:
        """Return (seconds_to_wait_or_None, delayed_by_render_slack).

        Caps render lookahead to 1 active + 1 ready frame (no blocking put() queue).
        Heavy steps (vision or pending live edit) overlap immediately; fast steps use a
        small bounded slack wait (<= 30 ms, guarded by _bubble_guard_s) so prompt pause
        clicks avoid launching a 2nd frame while shared-CPU render jitter never creates
        pipeline bubbles.
        """
        now = time.perf_counter()
        rate_wait_s = max(0.0, self._next_step_at - now)
        rw = self._render_worker
        if rw is None or (self._speed_mode == "sprint" and not session.recording):
            return rate_wait_s, False
        in_flight, started_at, min_render_s = rw.pacing_snapshot()
        if in_flight >= 2:
            return None, False
        if (
            in_flight == 1
            and started_at > 0.0
            and min_render_s > 0.0
            and not self._step_is_heavy(session)
            and len(self._recent_fast_step_s) >= 2
        ):
            ordered = sorted(self._recent_fast_step_s)
            # Second-largest fast step tolerates an isolated GC/contact spike without collapsing slack.
            step_hi = ordered[-2]
            margin_s = 1.5 * step_hi + 0.020 + self._bubble_guard_s
            slack_s = min(self._MAX_SLACK_WAIT_S, min_render_s - margin_s)
            if slack_s > 0.0:
                slack_wait_s = (started_at + slack_s) - now
                if slack_wait_s > rate_wait_s:
                    return slack_wait_s, True
        return rate_wait_s, False

    def _step_wait_seconds(self, session: InteractiveCookieSession) -> float | None:
        return self._step_pacing(session)[0]

    def _drain_render(self) -> None:
        if self._render_worker is not None:
            self._render_worker.drain()

    def _on_before_env_close(self) -> None:
        if self._render_worker is not None:
            self._render_worker.unbind_model()

    def _fallback_to_sync_renderer(self, session: InteractiveCookieSession, exc: Exception) -> None:
        print(f"  [RenderWorker] Falling back to synchronous fast-view renderer: {exc}", flush=True)
        rw = self._render_worker
        self._render_worker = None
        session._before_env_close_cb = None
        session._before_model_edit_cb = None
        if rw is not None:
            try:
                rw.stop()
            except Exception:
                pass
        session._own_hd_renderer = True
        session._ensure_hd_renderer()

    def _bind_render_model(self, session: InteractiveCookieSession) -> None:
        if self._render_worker is None or session.env is None:
            return
        try:
            self._render_worker.bind_model(session.env.model)
        except Exception as exc:
            self._fallback_to_sync_renderer(session, exc)

    def _submit_hd(
        self,
        session: InteractiveCookieSession,
        payload: dict[str, Any] | None,
        *,
        emit: bool = True,
        wait: bool = False,
    ) -> dict[str, Any] | None:
        """Render HD viewport either asynchronously via RenderWorker or synchronously on fallback."""
        self._camera_dirty = False
        if payload is not None and payload.get("type") == "state":
            payload.setdefault("speed_mode", self._speed_mode)
        rw = self._render_worker
        env = session.env
        if rw is not None and env is not None:
            self._bind_render_model(session)
            rw = self._render_worker
        if rw is not None and env is not None:
            qpos = env.data.qpos.copy()
            mocap_pos = env.data.mocap_pos.copy() if env.model.nmocap > 0 else None
            mocap_quat = env.data.mocap_quat.copy() if env.model.nmocap > 0 else None
            video_cb = None
            if session.recording and payload is not None:
                def _write(rgb: np.ndarray) -> int:
                    session.write_video_frame(rgb)
                    return session.recorded_frames
                video_cb = _write
            return rw.submit_frame(
                qpos=qpos,
                mocap_pos=mocap_pos,
                mocap_quat=mocap_quat,
                cam=session.snapshot_camera(),
                fast_view=session.fast_view,
                recording=session.recording,
                payload=payload,
                video_cb=video_cb,
                emit=emit,
                wait=wait,
            )

        # Synchronous fallback path
        if payload is None:
            out = session.render_orbit_only()
            if emit and out:
                self._emit(out)
            return out
        if env is not None:
            session._ensure_hd_renderer()
            if session.hd_renderer is not None and not payload.get("hd_jpg"):
                t0 = time.perf_counter()
                session.last_hd_rgb = session._render_hd()
                session.last_render_ms = (time.perf_counter() - t0) * 1000.0
                if session.recording and session.last_hd_rgb is not None:
                    session.write_video_frame(session.last_hd_rgb)
                    payload["recorded_frames"] = int(session.recorded_frames)
                hd_jpg = _encode_jpeg_b64(session.last_hd_rgb, quality=HD_JPEG_QUALITY)
                session._cached_hd_jpg = hd_jpg
                payload["hd_jpg"] = hd_jpg
                payload["render_ms"] = round(session.last_render_ms, 1)
        if emit:
            self._emit(payload)
        return payload

    def _run(self) -> None:
        session: InteractiveCookieSession | None = None
        try:
            if self._use_async_render and self.width > 0 and self.height > 0:
                self._render_worker = RenderWorker(
                    self._emit,
                    width=self.width,
                    height=self.height,
                    on_done=self._notify_render_done,
                )
            session = InteractiveCookieSession(
                width=self.width,
                height=self.height,
                fast_view=True,
                own_hd_renderer=(self._render_worker is None),
                defer_design_cameras=True,
            )
            session.coding_progress = self._emit
            if self._render_worker is not None:
                session._before_env_close_cb = self._on_before_env_close
                session._before_model_edit_cb = self._drain_render
            session.journal = self.journal
            self.journal.begin(session)
            first = os.environ.get("A3_START_EXAMPLE")
            if first in EXAMPLES and CASE_FILE.is_file():
                entry = json.loads(CASE_FILE.read_text())[first]
                session.set_hw_speed(entry["hw_speed"])
                session.apply_scene(CustomSceneSpec(**entry["spec"]), quick_preview=False)
            st = session.build_state_payload(
                include_images=True,
                include_hd=(self._render_worker is None),
                force_all_images=True,
            )
            st = self._submit_hd(session, st, emit=False, wait=True) or st
            st["cpu_total_pct"] = 0.0
            st["cpu_core_pct"] = 0.0
            st["speed_mode"] = self._speed_mode
            st["fps"] = 0.0
            with self._emit_lock:
                st["run_id"] = f'{self._server_id}-{st["spec_version"]}'
                st["message_seq"] = self._message_seq
                snap = dict(st)
                for key in _TRANSIENT_STATE_KEYS:
                    snap.pop(key, None)
                self._latest_state = snap
                self._cached_hd_jpg = st.get("hd_jpg", "")
                self._cached_front_jpg = st.get("front_jpg", "")
                self._cached_left_jpg = st.get("left_jpg", "")
            self._ready.set()
        except Exception as exc:
            self._init_error = exc
            if self._render_worker is not None:
                self._render_worker.stop()
                self._render_worker = None
            self._ready.set()
            return

        try:
            while True:
                cmd: dict[str, Any] | None = None
                should_step = False
                waited_for_slack = False
                speed_mode = "realtime"

                with self._cond:
                    while True:
                        if self._stop:
                            break
                        if self._commands:
                            cmd = self._commands.popleft()
                            mtype_pop = cmd.get("type")
                            self._starting = mtype_pop == "start"
                            if mtype_pop in _STOPPING_COMMANDS:
                                self._running = False
                            waited_for_slack = False
                            break
                        if not self._running:
                            # Sleep cleanly -> 0.0% CPU when idle/paused/finished!
                            self._clear_fps()
                            waited_for_slack = False
                            self._cond.wait()
                            continue

                        wait_s, from_slack = self._step_pacing(session)
                        if wait_s is None:
                            # Render pipeline has 1 active + 1 ready frame; wait for progress or a command.
                            waited_for_slack = False
                            self._cond.wait()
                            continue
                        if wait_s > 0.002:
                            if from_slack:
                                waited_for_slack = True
                            self._cond.wait(timeout=wait_s)
                            continue
                        should_step = True
                        speed_mode = self._speed_mode
                        break

                    if self._stop:
                        break

                # 1. Ordered user commands (including coalesced camera & scene edits)
                if cmd is not None:
                    mtype = cmd.get("type")
                    if mtype in ("camera", "camera_preset"):
                        if mtype == "camera":
                            session.update_camera(
                                d_az=cmd["d_az"],
                                d_el=cmd["d_el"],
                                d_dist=cmd["d_dist"],
                                pan_dx=cmd["pan_dx"],
                                pan_dy=cmd["pan_dy"],
                            )
                        else:
                            session.set_camera_preset(str(cmd.get("preset", "overview")))
                        with self._cond:
                            will_run = self._will_be_running_locked()
                            more_cam = bool(self._commands) and self._commands[0].get("type") in ("camera", "camera_preset")
                        if not will_run:
                            if not more_cam:
                                self._camera_dirty = False
                                self._drain_render()
                                with self._cond:
                                    will_run = self._will_be_running_locked()
                                    more_cam = bool(self._commands) and self._commands[0].get("type") in ("camera", "camera_preset")
                                if will_run:
                                    self._camera_dirty = True
                                elif not more_cam:
                                    self._submit_hd(session, None, emit=True, wait=False)
                        else:
                            updated = (
                                self._render_worker.update_pending_camera(session.snapshot_camera())
                                if self._render_worker is not None
                                else 0
                            )
                            self._camera_dirty = updated == 0
                        continue
                    current_id = f"{self._server_id}-{session.spec_version}"
                    ongoing = session.status in ("running", "paused")
                    ended = session.status in ("success", "failed")
                    if self._render_worker is not None and (
                        mtype in ("reset", "load_preset")
                        or (mtype == "load_example" and str(cmd.get("key", "")) in EXAMPLES and CASE_FILE.is_file())
                    ):
                        self._render_worker.cancel_pending_frames()
                    needs_drain = not (
                        mtype in ("edit_live", "set_options", "set_speed")
                        or (mtype == "apply_scene" and ongoing)
                        or (mtype == "start" and not ended and not self._needs_full_settle)
                        or (
                            mtype == "perturb"
                            and ongoing
                            and session.spec.kind == "custom"
                            and getattr(session, "policy_mode", None) == "freedrag"
                        )
                    )
                    if needs_drain:
                        self._drain_render()
                        if mtype in ("apply_scene", "edit_live"):
                            with self._cond:
                                cmd = self._coalesce_pending_edit_locked(cmd)
                    try:
                        if mtype in ("apply_scene", "edit_live"):
                            data = dict(cmd.get("spec") or {})
                            spec = CustomSceneSpec.from_dict(data)
                            spec.kind = "custom"
                            changes = cmd.get("changes") if isinstance(cmd.get("changes"), dict) else None
                            same_run = cmd.get("run_id", current_id) == current_id
                            changed_scene = True
                            if mtype == "edit_live":
                                if not same_run:
                                    payload = session.build_state_payload(include_images=False)
                                    payload["edit_rejected"] = True
                                    payload["notice"] = "Ignored edit from a previous run."
                                    changed_scene = False
                                elif ongoing:
                                    payload = session.edit_live(spec, changes=changes) if changes is not None else session.edit_live(spec)
                                    changed_scene = not payload.get("edit_pending", False)
                                elif ended and session.spec.kind == "custom" and getattr(session, "policy_mode", None) == "freedrag":
                                    # A drag started during the run may be released just after the final step.
                                    # Keep the finished episode intact and save the edit for the next run.
                                    payload = session.edit_live(spec, changes=changes) if changes is not None else session.edit_live(spec)
                                    if payload.get("edit_next_run"):
                                        payload["notice"] = "Run ended · edit saved for next run"
                                    changed_scene = False
                                else:
                                    payload = session.build_state_payload(include_images=False)
                                    payload["edit_rejected"] = True
                                    payload["notice"] = "The run has ended. Reset to edit the next scene."
                                    changed_scene = False
                            elif changes is not None and "scene_epoch" in cmd and cmd["scene_epoch"] != getattr(session, "scene_epoch", None):
                                payload = session.build_state_payload(include_images=False)
                                payload["edit_rejected"] = True
                                payload["notice"] = "The scene changed. Please try again."
                                changed_scene = False
                            elif ongoing:
                                payload = session.edit_live(spec, changes=changes) if changes is not None else session.edit_live(spec)
                                changed_scene = not payload.get("edit_pending", False)
                            else:
                                quick = bool(cmd.get("quick_preview", False))
                                base = session.next_scene or session.spec
                                keep_epoch = False
                                if (changes is not None and base.mode == spec.mode
                                        and base.seed == spec.seed):
                                    spec = live_scene.apply_changes(base, changes, allow_design=True)
                                    spec.kind = "custom"
                                    keep_epoch = True
                                elif changes is not None:
                                    payload = session.build_state_payload(include_images=False)
                                    payload["edit_rejected"] = True
                                    payload["notice"] = "The scene changed. Please try again."
                                    changed_scene = False
                                if changed_scene:
                                    spec = session.constrain_design(spec)
                                    payload = (
                                        session.apply_scene(spec, quick_preview=quick, keep_epoch=True)
                                        if keep_epoch
                                        else session.apply_scene(spec, quick_preview=quick)
                                    )
                                    self._needs_full_settle = quick
                                    self._reset_pacing_stats()
                            payload["edit_id"] = cmd.get("edit_id")
                            ss_rep = payload.get("source_spacing_report")
                            if (
                                not payload.get("notice")
                                and isinstance(ss_rep, dict)
                                and ss_rep.get("clamp_notice")
                            ):
                                payload["notice"] = ss_rep["clamp_notice"]
                            if changed_scene and not payload.get("edit_rejected"):
                                self._submit_hd(session, payload, emit=True, wait=False)
                            else:
                                self._emit_ordered(payload)
                        elif mtype == "load_example":
                            key = str(cmd.get("key", ""))
                            if key not in EXAMPLES:
                                raise ValueError("Unknown example")
                            if not CASE_FILE.is_file():
                                raise FileNotFoundError("cases.json not found")
                            item = json.loads(CASE_FILE.read_text())[key]
                            with self._cond:
                                self._running = False
                            self._needs_full_settle = False
                            self._reset_pacing_stats()
                            session.set_policy_mode("freedrag")
                            session.set_hw_speed(item["hw_speed"])
                            # Preserve the frozen prefill order, including non-sorted slot lists.
                            payload = session.apply_scene(CustomSceneSpec(**item["spec"]), quick_preview=False)
                            payload["notice"] = f"{key} · {EXAMPLES[key]} · Free-Drag RGB"
                            payload["edit_id"] = cmd.get("edit_id")
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "load_preset":
                            with self._cond:
                                self._running = False
                            self._needs_full_settle = False
                            self._reset_pacing_stats()
                            payload = session.load_official_preset(
                                str(cmd.get("task", "2x5")),
                                str(cmd.get("profile", "basic")),
                                int(cmd.get("seed", 100001)),
                            )
                            payload["edit_id"] = cmd.get("edit_id")
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "start":
                            payload = None
                            if session.status in ("success", "failed") or self._needs_full_settle:
                                # Re-apply with full physics settle before starting
                                payload = session.apply_scene(session.next_scene or session.spec, quick_preview=False)
                                self._needs_full_settle = False
                                self._reset_pacing_stats()
                            shortage_err = _check_design_stock(session)
                            if shortage_err is not None:
                                if payload is not None:
                                    self._submit_hd(session, payload, emit=True, wait=True)
                                raise ValueError(shortage_err)
                            if session.step_count == 0 and "requirement" in cmd and hasattr(session.policy, "agent"):
                                session.policy.agent.code.set_requirement(str(cmd["requirement"]))
                            session.status = "running"
                            self._clear_fps()
                            self._next_step_at = 0.0
                            if payload is not None:
                                payload["status"] = "running"
                                payload["run_ack"] = cmd.get("run_request")
                                with self._cond:
                                    self._running = True
                                    self._starting = False
                                self._submit_hd(session, payload, emit=True, wait=False)
                            else:
                                with self._cond:
                                    self._running = True
                                    self._starting = False
                                self._emit_ordered(
                                    dict(session.build_state_payload(include_images=False), run_ack=cmd.get("run_request"))
                                )
                        elif mtype == "pause":
                            if session.status == "running":
                                session.status = "paused"
                            self._clear_fps()
                            if self._camera_dirty:
                                self._camera_dirty = False
                                self._submit_hd(session, None, emit=True, wait=True)
                            self._emit(dict(session.build_state_payload(include_images=False), run_ack=cmd.get("run_request")))
                        elif mtype == "step":
                            with self._cond:
                                self._running = False
                            settle_pl = None
                            if self._needs_full_settle:
                                settle_pl = session.apply_scene(session.next_scene or session.spec, quick_preview=False)
                                self._needs_full_settle = False
                                self._reset_pacing_stats()
                            shortage_err = _check_design_stock(session)
                            if shortage_err is not None:
                                if settle_pl is not None:
                                    self._submit_hd(session, settle_pl, emit=True, wait=True)
                                raise ValueError(shortage_err)
                            if session.status in ("design", "paused", "running"):
                                if session.step_count == 0 and "requirement" in cmd and hasattr(session.policy, "agent"):
                                    session.policy.agent.code.set_requirement(str(cmd["requirement"]))
                                session.status = "paused"
                                payload = session.step_once(
                                    render_ui=True,
                                    render_hd=(self._render_worker is None),
                                )
                                if payload["status"] == "running":
                                    payload["status"] = "paused"
                                    session.status = "paused"
                                self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "reset":
                            with self._cond:
                                self._running = False
                            self._needs_full_settle = False
                            self._reset_pacing_stats()
                            payload = session.apply_scene(session.next_scene or session.spec, quick_preview=False)
                            payload["edit_id"] = cmd.get("edit_id")
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "set_policy_mode":
                            if ongoing:
                                raise ValueError("Reset to change the controller")
                            mode = str(cmd.get("mode", "freedrag"))
                            session.set_policy_mode(mode)
                            if session.step_count > 0:
                                with self._cond:
                                    self._running = False
                                self._reset_pacing_stats()
                                payload = session.apply_scene(session.next_scene or session.spec, quick_preview=False)
                                payload["option_id"] = cmd.get("option_id")
                                self._submit_hd(session, payload, emit=True, wait=True)
                            else:
                                self._emit(dict(session.build_state_payload(include_images=False), option_id=cmd.get("option_id")))
                        elif mtype == "set_options":
                            if "strict_3cam" in cmd:
                                session.strict_3cam = bool(cmd["strict_3cam"])
                            if "hw_speed" in cmd:
                                session.set_hw_speed(float(cmd["hw_speed"]))
                            if "fast_view" in cmd:
                                session.fast_view = bool(cmd["fast_view"])
                            reapplied_spacing = False
                            if "source_spacing" in cmd and hasattr(session, "set_source_spacing"):
                                prev_spacing = bool(getattr(session, "source_spacing", False))
                                want_spacing = bool(cmd["source_spacing"])
                                session.set_source_spacing(want_spacing)
                                if (
                                    want_spacing
                                    and not prev_spacing
                                    and session.status == "design"
                                    and session.spec.kind == "custom"
                                ):
                                    self._drain_render()
                                    spec_s = session.constrain_design(session.spec)
                                    payload = session.apply_scene(spec_s, quick_preview=False, keep_epoch=True)
                                    self._needs_full_settle = False
                                    self._reset_pacing_stats()
                                    payload["option_id"] = cmd.get("option_id")
                                    ss_rep = payload.get("source_spacing_report")
                                    if isinstance(ss_rep, dict) and ss_rep.get("clamp_notice"):
                                        payload["notice"] = ss_rep["clamp_notice"]
                                    self._submit_hd(session, payload, emit=True, wait=not self._running)
                                    reapplied_spacing = True
                            if reapplied_spacing:
                                pass
                            elif "fast_view" in cmd:
                                payload = session.build_state_payload(
                                    include_images=True,
                                    include_hd=False,
                                )
                                payload["option_id"] = cmd.get("option_id")
                                self._submit_hd(session, payload, emit=True, wait=not self._running)
                            else:
                                self._emit_ordered(
                                    dict(session.build_state_payload(include_images=False), option_id=cmd.get("option_id"))
                                )
                        elif mtype == "set_speed":
                            mode = str(cmd.get("speed", "realtime"))
                            if mode in SPEED_PERIOD_S:
                                with self._emit_lock:
                                    self._speed_mode = mode
                            self._next_step_at = 0.0
                            payload = dict(session.build_state_payload(include_images=False), option_id=cmd.get("option_id"))
                            payload["speed_mode"] = self._speed_mode
                            self._emit_ordered(payload)
                        elif mtype == "set_cookie_color":
                            # needs_drain above serializes material changes with the display renderer.
                            if cmd.get("scene_epoch", session.scene_epoch) != session.scene_epoch:
                                raise ValueError("Scene changed. Choose a color for the current scene.")
                            payload = session.set_cookie_color(str(cmd.get("color")))
                            payload["edit_id"] = cmd.get("edit_id")
                            self._submit_hd(session, payload, emit=True, wait=not self._running)
                        elif mtype == "perturb":
                            if cmd.get("run_id", current_id) != current_id:
                                raise ValueError("The gesture belongs to a previous run.")
                            payload = session.perturb_from_ui(str(cmd.get("kind", "nudge_target")), seed=cmd.get("seed"))
                            payload["edit_id"] = cmd.get("edit_id")
                            if payload.get("edit_pending") or payload.get("notice"):
                                self._emit_ordered(payload)
                            else:
                                if session.status == "design":
                                    self._needs_full_settle = False
                                    self._reset_pacing_stats()
                                self._submit_hd(session, payload, emit=True, wait=not self._running)
                        elif mtype == "autofit_reachable":
                            if ongoing:
                                raise ValueError("Drag a box to adjust its position during a run")
                            with self._cond:
                                self._running = False
                            self._needs_full_settle = False
                            self._reset_pacing_stats()
                            payload = session.autofit_reachable()
                            payload["notice"] = "Auto-fitted Target Box into 7-DoF IK reachable envelope"
                            payload["edit_id"] = cmd.get("edit_id")
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "record_start":
                            fname = session.start_recording()
                            payload = session.build_state_payload(include_images=False)
                            payload["notice"] = f"Recording started: {fname}"
                            self._emit(payload)
                        elif mtype == "record_stop":
                            fname = session.stop_recording()
                            payload = session.build_state_payload(include_images=False)
                            if fname:
                                payload["notice"] = f"Saved MP4: {fname}"
                            self._emit(payload)
                    except Exception as exc:
                        if (
                            (mtype in ("apply_scene", "edit_live", "set_policy_mode", "perturb", "autofit_reachable") and ongoing)
                            or mtype == "set_cookie_color"
                            or (mtype == "edit_live" and ended)
                        ):
                            # Reject an incompatible request without aborting an ongoing run.
                            payload = session.build_state_payload(include_images=False)
                            payload.update(edit_id=cmd.get("edit_id"), option_id=cmd.get("option_id"),
                                           notice=str(exc), edit_rejected=True)
                            self._emit_ordered(payload)
                        else:
                            self._drain_render()
                            with self._cond:
                                self._running = False
                                self._starting = False
                            if self._camera_dirty:
                                self._camera_dirty = False
                                try:
                                    self._submit_hd(session, None, emit=True, wait=True)
                                except Exception:
                                    pass
                            self._emit({"type": "error", "message": f"Command '{mtype}' failed: {exc}",
                                        "edit_id": cmd.get("edit_id"), "option_id": cmd.get("option_id"),
                                        "run_ack": cmd.get("run_request")})
                    continue

                # 2. Active simulation step with overlapped async HD rendering & thermal pacing
                if should_step:
                    was_heavy = self._step_is_heavy(session)
                    t_frame0 = time.perf_counter()

                    try:
                        payload = session.step_once(
                            render_ui=True,
                            render_hd=(self._render_worker is None),
                        )
                    except Exception as exc:
                        self._drain_render()
                        with self._cond:
                            self._running = False
                        if self._camera_dirty:
                            self._camera_dirty = False
                            try:
                                self._submit_hd(session, None, emit=True, wait=True)
                            except Exception:
                                pass
                        session.status = "failed"
                        self._emit({"type": "error", "message": f"Step failed: {exc}"})
                        continue

                    step_dt = time.perf_counter() - t_frame0
                    if not was_heavy:
                        self._recent_fast_step_s.append(step_dt)

                    payload["_is_step"] = True
                    finished = payload["status"] in ("success", "failed")
                    if finished:
                        with self._cond:
                            self._running = False

                    # Overlap HD render + JPEG behind the next env.step() while running;
                    # wait synchronously on terminal frame so final video frame & status flush cleanly.
                    # Never drop physics, observations, journal entries, recording or the terminal frame.
                    # Under load only sample the live viewport when the previous picture is ready.
                    rw = self._render_worker
                    if (speed_mode != "sprint" or session.recording or finished or rw is None
                            or self._camera_dirty or not rw.pacing_snapshot()[0]):
                        self._submit_hd(session, payload, emit=True, wait=finished)

                    if not was_heavy and not finished and self._render_worker is not None:
                        bubble_s = self._render_worker.last_submit_bubble_s()
                        if waited_for_slack and bubble_s > 0.002:
                            self._bubble_guard_s = min(0.120, self._bubble_guard_s + max(0.015, bubble_s))
                        elif self._bubble_guard_s > 0.0 and bubble_s <= 0.002:
                            self._bubble_guard_s = max(0.0, self._bubble_guard_s * 0.85 - 0.002)

                    if finished and session.recording:
                        fname = session.stop_recording()
                        done_pl = session.build_state_payload(include_images=False)
                        done_pl["recording"] = False
                        done_pl["last_video"] = fname
                        self._emit(done_pl)

                    target_period = SPEED_PERIOD_S.get(speed_mode, 0.050)
                    if target_period > 0.0 and self._running:
                        # Keep time across short vision bursts. After an interruption
                        # limit catch-up to a few frames so the arm stays controllable.
                        tick = t_frame0
                        if speed_mode == "realtime" and self._next_step_at:
                            tick = max(self._next_step_at, t_frame0 - 0.90)
                        self._next_step_at = tick + target_period
                    else:
                        self._next_step_at = 0.0
        finally:
            if self._render_worker is not None:
                self._render_worker.stop()
                self._render_worker = None
            if session is not None:
                session._before_env_close_cb = None
                session._before_model_edit_cb = None
                session.close()


class DemoServer:
    """aiohttp web & WebSocket server coordinating browser clients and SimWorker."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.clients: set[web.WebSocketResponse] = set()
        self._channels: dict[web.WebSocketResponse, _ClientChannel] = {}
        self._next_client_id = 0
        self.worker: SimWorker | None = None

    def _register_client(
        self,
        ws: web.WebSocketResponse,
        latest: dict[str, Any] | None,
    ) -> _ClientChannel:
        """Atomically register a client with its initial snapshot and seq watermark."""
        seq = latest.get("message_seq") if isinstance(latest, dict) else None
        min_seq = seq if isinstance(seq, int) else None
        ch = _ClientChannel(ws, min_seq=min_seq)
        if latest is not None:
            ch.queue.put_nowait((json.dumps(latest, separators=(",", ":")), None))
        self.clients.add(ws)
        self._channels[ws] = ch
        ch.task = asyncio.get_running_loop().create_task(self._client_writer(ch))
        return ch

    def _drop_client(self, ws: web.WebSocketResponse, *, close: bool = False) -> None:
        removed = ws in self.clients or ws in self._channels
        self.clients.discard(ws)
        ch = self._channels.pop(ws, None)
        if ch is not None and not ch.closed:
            ch.closed = True
            ch.queue.put_nowait(None)
        if close and not getattr(ws, "closed", True) and hasattr(ws, "close"):
            try:
                asyncio.get_running_loop().create_task(ws.close())
            except Exception:
                pass
        if removed and not self.clients and self.worker is not None:
            # Auto-pause when no browser tabs are connected -> 0% idle CPU!
            self.worker.pause_if_running()

    async def _client_writer(self, ch: _ClientChannel) -> None:
        in_flight: asyncio.Future[None] | None = None
        try:
            while True:
                item = await ch.queue.get()
                if item is None:
                    break
                text, done = item
                if ch.closed:
                    if done is not None and not done.done():
                        done.set_result(None)
                    break
                in_flight = done
                try:
                    await ch.ws.send_str(text)
                except Exception:
                    self._drop_client(ch.ws, close=True)
                    if done is not None and not done.done():
                        done.set_result(None)
                    in_flight = None
                    break
                else:
                    if done is not None and not done.done():
                        done.set_result(None)
                    in_flight = None
        finally:
            ch.closed = True
            if in_flight is not None and not in_flight.done():
                in_flight.set_result(None)
            while not ch.queue.empty():
                item = ch.queue.get_nowait()
                if item is not None:
                    _, done = item
                    if done is not None and not done.done():
                        done.set_result(None)

    def enqueue_broadcast(
        self,
        payload: dict[str, Any],
        *,
        track: bool = False,
    ) -> list[asyncio.Future[None]]:
        """Synchronously enqueue one serialized message onto every client's FIFO queue."""
        for ws in list(self._channels):
            if ws not in self.clients:
                ch = self._channels.pop(ws)
                if not ch.closed:
                    ch.closed = True
                    ch.queue.put_nowait(None)
        if not self.clients:
            return []
        seq = payload.get("message_seq")
        text = json.dumps(payload, separators=(",", ":"))
        loop = asyncio.get_running_loop()
        waiters: list[asyncio.Future[None]] = []
        for ws in list(self.clients):
            ch = self._channels.get(ws)
            if ch is None:
                ch = _ClientChannel(ws, min_seq=None)
                self._channels[ws] = ch
                ch.task = loop.create_task(self._client_writer(ch))
            if ch.closed:
                continue
            if isinstance(seq, int) and ch.min_seq is not None and seq <= ch.min_seq:
                continue
            done: asyncio.Future[None] | None = loop.create_future() if track else None
            if done is not None:
                waiters.append(done)
            ch.queue.put_nowait((text, done))
        return waiters

    async def broadcast(self, payload: dict[str, Any]) -> None:
        waiters = self.enqueue_broadcast(payload, track=True)
        if waiters:
            await asyncio.gather(*waiters, return_exceptions=True)

    async def handle_index(self, _request: web.Request) -> web.StreamResponse:
        html_path = STATIC_DIR / "index.html"
        return web.FileResponse(
            html_path,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def handle_constraints(self, _request: web.Request) -> web.StreamResponse:
        return web.FileResponse(STATIC_DIR / "layout_constraints.js", headers={"Cache-Control": "no-cache"})

    async def handle_source_spacing(self, _request: web.Request) -> web.StreamResponse:
        return web.FileResponse(STATIC_DIR / "source_spacing.js", headers={"Cache-Control": "no-cache"})

    async def handle_presets(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "studio_revision": "mac390",
                "mac_host": sys.platform == "darwin",
                "official_presets": OFFICIAL_PRESETS,
                "examples": EXAMPLES if CASE_FILE.is_file() else {},
                "camera_presets": list(CAMERA_PRESETS.keys()),
            }
        )

    async def handle_run(self, request: web.Request) -> web.Response:
        snap = self.worker.journal.snapshot() if self.worker else None
        if not snap:
            raise web.HTTPNotFound(text="Open a custom scene to export a run.")
        snap["studio_revision"] = "mac390"
        seed = int(snap["initial"]["spec"]["seed"])
        return web.json_response(snap, headers={"Cache-Control":"no-store",
            "Content-Disposition":f'attachment; filename="studio-run-{seed}.json"'})

    async def handle_recording(self, request: web.Request) -> web.StreamResponse:
        fname = Path(request.match_info["filename"]).name
        fpath = (RECORDINGS_DIR / fname).resolve()
        if not fpath.is_file() or fpath.parent != RECORDINGS_DIR.resolve():
            raise web.HTTPNotFound(text="Recording not found")
        return web.FileResponse(
            fpath,
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024, compress=False)
        await ws.prepare(request)
        assert self.worker is not None
        self._next_client_id += 1
        client_id = self._next_client_id
        latest = self.worker.get_latest_state()
        ch = self._register_client(ws, latest)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(data, dict):
                        if data.get("type") in ("apply_scene", "edit_live"):
                            data["_client"] = client_id
                        self.worker.enqueue(data)
                elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            self._drop_client(ws)
            if ch.task is not None:
                if not ch.task.done():
                    ch.task.cancel()
                try:
                    await ch.task
                except (asyncio.CancelledError, Exception):
                    pass
        return ws

    async def on_startup(self, app: web.Application) -> None:
        loop = asyncio.get_running_loop()
        # Display-only viewport resolution (default 1280x960 for crisp Retina output).
        try:
            vw, vh = (int(v) for v in os.environ.get("A3_VIEW_RES", "1280x960").lower().split("x"))
        except ValueError:
            vw, vh = 1280, 960
        self.worker = SimWorker(loop, self.enqueue_broadcast, width=vw, height=vh)
        await loop.run_in_executor(None, self.worker.start_thread)

    async def on_shutdown(self, app: web.Application) -> None:
        tasks = [ch.task for ch in self._channels.values() if ch.task is not None]
        for ws in list(self.clients):
            self._drop_client(ws)
            try:
                await ws.close()
            except Exception:
                pass
        self.clients.clear()
        self._channels.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self.worker is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.worker.stop_thread)
            self.worker = None

    def create_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self.handle_index)
        app.router.add_get("/layout_constraints.js", self.handle_constraints)
        app.router.add_get("/source_spacing.js", self.handle_source_spacing)
        app.router.add_get("/api/presets", self.handle_presets)
        app.router.add_get("/api/run.json", self.handle_run)
        app.router.add_get("/recordings/{filename}", self.handle_recording)
        app.router.add_get("/ws", self.handle_ws)
        app.on_startup.append(self.on_startup)
        app.on_shutdown.append(self.on_shutdown)
        return app


def main() -> None:
    parser = argparse.ArgumentParser(description="A3 Dual-Arm Live Interactive Simulation Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8785, help="Bind port (default: 8785)")
    parser.add_argument(
        "--source-spacing",
        action="store_true",
        help="Enable versioned non-overlapping source-column geometric layout (A3_SOURCE_SPACING=1)",
    )
    args = parser.parse_args()
    if args.source_spacing:
        os.environ["A3_SOURCE_SPACING"] = "1"

    srv = DemoServer(host=args.host, port=args.port)
    app = srv.create_app()
    print(f"\n  A3 Dual-Arm Live Robotics Studio (V27Policy)")
    print(f"  Open in browser: http://{args.host}:{args.port}")
    print(f"  Press Ctrl+C to stop cleanly.\n", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
