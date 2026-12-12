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
import json
import os
from pathlib import Path
import queue
import resource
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

from demo.scene_session import (
    CAMERA_PRESETS,
    DEMO_DIR,
    OFFICIAL_PRESETS,
    RECORDINGS_DIR,
    CustomSceneSpec,
    InteractiveCookieSession,
    _encode_jpeg_b64,
    create_hd_renderer,
    render_hd_frame,
)

STATIC_DIR = DEMO_DIR / "static"

# The scene editor owns these inputs. The controller receives only observations.
EXAMPLES: dict[str, str] = {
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
    "max": 0.0,         # Uncapped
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
        r = resource.getrusage(resource.RUSAGE_SELF)
        return float(r.ru_utime + r.ru_stime)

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


class RenderWorker:
    """Dedicated HD 3D viewport render + JPEG thread overlapping behind env.step().

    Creates and closes its mujoco.Renderer strictly on this thread (macOS CGL &
    Linux OSMesa/EGL thread-safe) and uses a private mujoco.MjData(model).
    Blocks on queue.get() when idle -> 0.0% idle CPU.
    """

    def __init__(
        self,
        emit_cb: Callable[[dict[str, Any]], None],
        *,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self._emit_cb = emit_cb
        self.width = int(width)
        self.height = int(height)
        self._queue: queue.Queue[tuple[Any, ...]] = queue.Queue(maxsize=2)
        self._model: mujoco.MjModel | None = None
        self._render_data: mujoco.MjData | None = None
        self._renderer: mujoco.Renderer | None = None
        self._camera = mujoco.MjvCamera()
        self._scene_opt = mujoco.MjvOption()
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="A3RenderWorker", daemon=True)
        self._thread.start()

    def _close_renderer_on_thread(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        self._render_data = None
        self._model = None

    def bind_model(self, model: mujoco.MjModel) -> None:
        """Bind/recreate HD renderer on the RenderWorker thread (no-op if already bound)."""
        if self._stopped or self._model is model and self._renderer is not None:
            return
        self.drain()
        done = threading.Event()
        err: list[Exception] = []
        self._queue.put(("bind", model, done, err))
        done.wait()
        if err:
            raise err[0]

    def unbind_model(self) -> None:
        """Drain and close HD renderer strictly on the RenderWorker thread before env.close()."""
        if self._stopped:
            return
        self.drain()
        done = threading.Event()
        self._queue.put(("unbind", done))
        done.wait()

    def drain(self) -> None:
        """Wait until all queued renders & emissions have completed."""
        if not self._stopped:
            self._queue.join()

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
        if self._stopped:
            return payload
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
        self._queue.put(("frame", job))
        if done is not None:
            done.wait()
        return out_box[0]

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self._queue.join()
        except Exception:
            pass
        self._queue.put(("stop",))
        self._thread.join(timeout=10.0)

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                kind = item[0]
                try:
                    if kind == "stop":
                        self._close_renderer_on_thread()
                        break
                    if kind == "unbind":
                        done = item[1]
                        try:
                            self._close_renderer_on_thread()
                        finally:
                            done.set()
                        continue
                    if kind == "bind":
                        _, model, done, err = item
                        try:
                            if self._model is not model or self._renderer is None:
                                self._close_renderer_on_thread()
                                r = create_hd_renderer(model, width=self.width, height=self.height)
                                rdata = mujoco.MjData(model)
                                self._model = model
                                self._renderer = r
                                self._render_data = rdata
                        except Exception as exc:
                            self._close_renderer_on_thread()
                            err.append(exc)
                        finally:
                            done.set()
                        continue
                    if kind == "frame":
                        job = item[1]
                        done = job["done"]
                        try:
                            self._process_frame(job)
                        except Exception as exc:
                            payload = job.get("payload")
                            if job.get("emit") and payload is not None:
                                self._emit_cb(payload)
                            else:
                                self._emit_cb({"type": "error", "message": f"Render error: {exc}"})
                        finally:
                            if done is not None:
                                done.set()
                finally:
                    self._queue.task_done()
        finally:
            self._close_renderer_on_thread()

    def _process_frame(self, job: dict[str, Any]) -> None:
        payload = job["payload"]
        if self._renderer is None or self._render_data is None or self._model is None:
            if job["emit"] and payload is not None:
                self._emit_cb(payload)
            return

        t0 = time.perf_counter()
        rdata = self._render_data
        model = self._model
        rdata.qpos[:] = job["qpos"]
        if model.nmocap > 0 and job["mocap_pos"] is not None:
            rdata.mocap_pos[:] = job["mocap_pos"]
            rdata.mocap_quat[:] = job["mocap_quat"]
        mujoco.mj_kinematics(model, rdata)
        mujoco.mj_camlight(model, rdata)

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

        rec_frames: int | None = None
        if job["recording"] and job["video_cb"] is not None:
            rec_frames = job["video_cb"](rgb)

        hd_jpg = _encode_jpeg_b64(rgb, quality=82)
        if payload is not None:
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
        self._commands: deque[dict[str, Any]] = deque()
        self._pending_camera: dict[str, float] | None = None
        self._starting = False
        self._server_id = os.urandom(12).hex()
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
            if self._cached_hd_jpg:
                snap["hd_jpg"] = self._cached_hd_jpg
            if self._cached_front_jpg and not snap.get("front_jpg"):
                snap["front_jpg"] = self._cached_front_jpg
            if self._cached_left_jpg and not snap.get("left_jpg"):
                snap["left_jpg"] = self._cached_left_jpg
            return snap

    def enqueue(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        with self._cond:
            if mtype == "camera":
                # Coalesce rapid mouse drags into one smooth camera update
                if self._pending_camera is None:
                    self._pending_camera = {
                        "d_az": 0.0,
                        "d_el": 0.0,
                        "d_dist": 0.0,
                        "pan_dx": 0.0,
                        "pan_dy": 0.0,
                    }
                for k in self._pending_camera:
                    self._pending_camera[k] += float(msg.get(k, 0.0))
            elif mtype == "apply_scene":
                # Only adjacent drag updates may be coalesced; preserve commands between them.
                if (self._commands and self._commands[-1].get("type") == "apply_scene"
                        and self._commands[-1].get("_client") == msg.get("_client")):
                    self._commands[-1] = msg
                else:
                    self._commands.append(msg)
                self._running = False
            elif mtype == "pause":
                self._running = False
                self._commands.append(msg)
            elif mtype == "set_speed":
                mode = str(msg.get("speed", "realtime"))
                if mode in SPEED_PERIOD_S:
                    self._speed_mode = mode
                self._commands.append(msg)
            else:
                self._commands.append(msg)
            self._cond.notify_all()

    def pause_if_running(self) -> None:
        with self._cond:
            if self._running or self._starting or any(c.get("type") == "start" for c in self._commands):
                self._running = False
                self._commands.append({"type": "pause"})
                self._cond.notify_all()

    def _clear_fps(self) -> None:
        with self._emit_lock:
            self._fps_times.clear()

    def _emit(self, payload: dict[str, Any]) -> None:
        if not payload:
            return
        with self._emit_lock:
            is_step = bool(payload.pop("_is_step", False))
            if is_step:
                self._fps_times.append(time.perf_counter())
            total_cpu, core_cpu = self._cpu_mon.sample()
            payload["cpu_total_pct"] = total_cpu
            payload["cpu_core_pct"] = core_cpu
            payload["speed_mode"] = self._speed_mode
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
                self._latest_state = payload
            out = dict(payload)
        asyncio.run_coroutine_threadsafe(self.broadcast_cb(out), self.loop)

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
                hd_jpg = _encode_jpeg_b64(session.last_hd_rgb, quality=82)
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
                self._render_worker = RenderWorker(self._emit, width=self.width, height=self.height)
            session = InteractiveCookieSession(
                width=self.width,
                height=self.height,
                fast_view=True,
                own_hd_renderer=(self._render_worker is None),
            )
            if self._render_worker is not None:
                session._before_env_close_cb = self._on_before_env_close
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
                self._latest_state = st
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
                cam_delta: dict[str, float] | None = None
                should_step = False
                speed_mode = "realtime"

                with self._cond:
                    while (
                        not self._stop
                        and not self._commands
                        and self._pending_camera is None
                        and not self._running
                    ):
                        # Sleep cleanly -> 0.0% CPU when idle/paused/finished!
                        self._clear_fps()
                        self._cond.wait()

                    if self._stop:
                        break

                    if self._commands:
                        cmd = self._commands.popleft()
                        self._starting = cmd.get("type") == "start"
                        if cmd.get("type") in ("pause", "apply_scene"):
                            self._running = False
                    elif self._pending_camera is not None:
                        cam_delta = self._pending_camera
                        self._pending_camera = None
                    elif self._running:
                        should_step = True
                        speed_mode = self._speed_mode

                # 1. Camera orbit/zoom/pan
                if cam_delta is not None:
                    session.update_camera(**cam_delta)
                    if not self._running:
                        self._drain_render()
                        self._submit_hd(session, None, emit=True, wait=False)
                    continue

                # 2. Discrete user commands (including ordered scene edits)
                if cmd is not None:
                    mtype = cmd.get("type")
                    self._drain_render()
                    try:
                        if mtype == "apply_scene":
                            data = dict(cmd.get("spec") or {})
                            spec = CustomSceneSpec.from_dict(data)
                            # Slot order fixes the assignment of physical bodies. Editing
                            # just the angle must preserve the order of a loaded example.
                            if spec.target_prefill:
                                spec.target_prefill = list(dict.fromkeys(map(int, data["target_prefill"])))
                            spec.kind = "custom"
                            quick = bool(cmd.get("quick_preview", False))
                            payload = session.apply_scene(spec, quick_preview=quick)
                            payload["edit_id"] = cmd.get("edit_id")
                            self._needs_full_settle = quick
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "load_example":
                            key = str(cmd.get("key", ""))
                            if key not in EXAMPLES:
                                raise ValueError("Unknown example")
                            if not CASE_FILE.is_file():
                                raise FileNotFoundError("cases.json not found")
                            item = json.loads(CASE_FILE.read_text())[key]
                            self._running = False
                            self._needs_full_settle = False
                            session.set_policy_mode("freedrag")
                            session.set_hw_speed(item["hw_speed"])
                            # Preserve the frozen prefill order, including non-sorted slot lists.
                            payload = session.apply_scene(CustomSceneSpec(**item["spec"]), quick_preview=False)
                            payload["notice"] = f"{key} · {EXAMPLES[key]} · Free-Drag RGB"
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "load_preset":
                            self._running = False
                            self._needs_full_settle = False
                            payload = session.load_official_preset(
                                str(cmd.get("task", "2x5")),
                                str(cmd.get("profile", "basic")),
                                int(cmd.get("seed", 100001)),
                            )
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "start":
                            if session.status in ("success", "failed") or self._needs_full_settle:
                                # Re-apply with full physics settle before starting
                                payload = session.apply_scene(session.spec, quick_preview=False)
                                self._needs_full_settle = False
                                self._submit_hd(session, payload, emit=True, wait=True)
                            session.status = "running"
                            self._clear_fps()
                            with self._cond:
                                self._running = True
                                self._starting = False
                            self._emit(session.build_state_payload(include_images=False))
                        elif mtype == "pause":
                            if session.status == "running":
                                session.status = "paused"
                            self._clear_fps()
                            self._emit(session.build_state_payload(include_images=False))
                        elif mtype == "step":
                            self._running = False
                            if self._needs_full_settle:
                                session.apply_scene(session.spec, quick_preview=False)
                                self._needs_full_settle = False
                            if session.status in ("design", "paused", "running"):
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
                            self._running = False
                            self._needs_full_settle = False
                            payload = session.apply_scene(session.spec, quick_preview=False)
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "camera_preset":
                            session.set_camera_preset(str(cmd.get("preset", "overview")))
                            self._submit_hd(session, None, emit=True, wait=False)
                        elif mtype == "set_policy_mode":
                            mode = str(cmd.get("mode", "freedrag"))
                            session.set_policy_mode(mode)
                            if session.step_count > 0:
                                self._running = False
                                payload = session.apply_scene(session.spec, quick_preview=False)
                                self._submit_hd(session, payload, emit=True, wait=True)
                            else:
                                self._emit(session.build_state_payload(include_images=False))
                        elif mtype == "set_options":
                            if "strict_3cam" in cmd:
                                session.strict_3cam = bool(cmd["strict_3cam"])
                            if "hw_speed" in cmd:
                                session.set_hw_speed(float(cmd["hw_speed"]))
                            if "fast_view" in cmd:
                                session.fast_view = bool(cmd["fast_view"])
                                payload = session.build_state_payload(
                                    include_images=True,
                                    include_hd=False,
                                )
                                self._submit_hd(session, payload, emit=True, wait=True)
                            else:
                                self._emit(session.build_state_payload(include_images=False))
                        elif mtype == "set_speed":
                            self._emit(session.build_state_payload(include_images=False))
                        elif mtype == "perturb":
                            payload = session.perturb_live(str(cmd.get("kind", "nudge_target")), seed=cmd.get("seed"))
                            self._submit_hd(session, payload, emit=True, wait=True)
                        elif mtype == "autofit_reachable":
                            self._running = False
                            self._needs_full_settle = False
                            payload = session.autofit_reachable()
                            payload["notice"] = "Auto-fitted Target Box into 7-DoF IK reachable envelope"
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
                        with self._cond:
                            self._running = False
                            self._starting = False
                        self._emit({"type": "error", "message": f"Command '{mtype}' failed: {exc}",
                                    "edit_id": cmd.get("edit_id")})
                    continue

                # 3. Active simulation step with overlapped async HD rendering & thermal pacing
                if should_step:
                    t_frame0 = time.perf_counter()
                    # Apply any camera delta before stepping so orbit stays responsive while running!
                    with self._cond:
                        if self._pending_camera is not None:
                            cam_now = self._pending_camera
                            self._pending_camera = None
                        else:
                            cam_now = None
                    if cam_now is not None:
                        session.update_camera(**cam_now)

                    try:
                        payload = session.step_once(
                            render_ui=True,
                            render_hd=(self._render_worker is None),
                        )
                    except Exception as exc:
                        self._drain_render()
                        with self._cond:
                            self._running = False
                        session.status = "failed"
                        self._emit({"type": "error", "message": f"Step failed: {exc}"})
                        continue

                    payload["_is_step"] = True
                    finished = payload["status"] in ("success", "failed")
                    if finished:
                        with self._cond:
                            self._running = False

                    # Overlap HD render + JPEG behind the next env.step() while running;
                    # wait synchronously on terminal frame so final video frame & status flush cleanly.
                    self._submit_hd(session, payload, emit=True, wait=finished)

                    if finished and session.recording:
                        fname = session.stop_recording()
                        done_pl = session.build_state_payload(include_images=False)
                        done_pl["recording"] = False
                        done_pl["last_video"] = fname
                        self._emit(done_pl)

                    # Sleep remaining frame budget to keep fanless MacBook Air cool!
                    target_period = SPEED_PERIOD_S.get(speed_mode, 0.050)
                    if target_period > 0.0 and self._running:
                        rem = target_period - (time.perf_counter() - t_frame0)
                        if rem > 0.002:
                            with self._cond:
                                if not self._stop and not self._commands:
                                    self._cond.wait(timeout=rem)
        finally:
            if self._render_worker is not None:
                self._render_worker.stop()
                self._render_worker = None
            if session is not None:
                session._before_env_close_cb = None
                session.close()


class DemoServer:
    """aiohttp web & WebSocket server coordinating browser clients and SimWorker."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.clients: set[web.WebSocketResponse] = set()
        self.worker: SimWorker | None = None

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self.clients:
            return
        text = json.dumps(payload, separators=(",", ":"))
        dead: list[web.WebSocketResponse] = []
        for ws in list(self.clients):
            try:
                await ws.send_str(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def handle_index(self, _request: web.Request) -> web.StreamResponse:
        html_path = STATIC_DIR / "index.html"
        return web.FileResponse(
            html_path,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def handle_presets(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "official_presets": OFFICIAL_PRESETS,
                "examples": EXAMPLES if CASE_FILE.is_file() else {},
                "camera_presets": list(CAMERA_PRESETS.keys()),
            }
        )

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
        ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)
        self.clients.add(ws)
        try:
            assert self.worker is not None
            latest = self.worker.get_latest_state()
            if latest is not None:
                await ws.send_str(json.dumps(latest, separators=(",", ":")))
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(data, dict):
                        if data.get("type") == "apply_scene":
                            data["_client"] = id(ws)
                        self.worker.enqueue(data)
                elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            self.clients.discard(ws)
            if not self.clients and self.worker is not None:
                # Auto-pause when no browser tabs are connected -> 0% idle CPU!
                self.worker.pause_if_running()
        return ws

    async def on_startup(self, app: web.Application) -> None:
        loop = asyncio.get_running_loop()
        self.worker = SimWorker(loop, self.broadcast, width=640, height=480)
        await loop.run_in_executor(None, self.worker.start_thread)

    async def on_shutdown(self, app: web.Application) -> None:
        for ws in list(self.clients):
            await ws.close()
        self.clients.clear()
        if self.worker is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.worker.stop_thread)
            self.worker = None

    def create_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self.handle_index)
        app.router.add_get("/api/presets", self.handle_presets)
        app.router.add_get("/recordings/{filename}", self.handle_recording)
        app.router.add_get("/ws", self.handle_ws)
        app.on_startup.append(self.on_startup)
        app.on_shutdown.append(self.on_shutdown)
        return app


def main() -> None:
    parser = argparse.ArgumentParser(description="A3 Dual-Arm Live Interactive Simulation Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8785, help="Bind port (default: 8785)")
    args = parser.parse_args()

    srv = DemoServer(host=args.host, port=args.port)
    app = srv.create_app()
    print(f"\n  A3 Dual-Arm Live Robotics Studio (V27Policy)")
    print(f"  Open in browser: http://{args.host}:{args.port}")
    print(f"  Press Ctrl+C to stop cleanly.\n", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
