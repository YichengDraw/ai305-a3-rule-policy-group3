"""Isolated interpreter entry point. Studio owns physics, this process owns one policy."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback


def snapshot(p):
    from demo.demo_policy import read_policy_telemetry
    mc = p._motion_cache
    motion = {"valid": bool(mc.valid)}
    if mc.valid:
        for k in ("phase_idx", "opening", "count", "release_limit", "place", "place_q"):
            motion[k] = getattr(mc, k, None)
    tray = getattr(p, "_tray_check", None)
    brace = getattr(p, "_bracing", None)
    view = getattr(getattr(p, "_survey", None), "view", None)
    state = {k: p.state[k].detach().cpu().tolist() for k in (
        "phase", "opening", "count", "release_limit", "place", "place_q", "initial_target_known",
        "calibration_locked", "initial_target_mask", "selected_target", "selected_source", "batches",
        "source_geometry_known", "source_xy", "target_geometry", "target_geometry_valid",
        "target_quota_mask", "target_committed")
        if k in p.state}
    return dict(telemetry=read_policy_telemetry(p), finished=p.finished, motion=motion,
                state=state, agent=p.agent.report(), custom_cameras=hasattr(p, "task_cameras"),
                tray={"done": tray["done"]} if tray else None,
                view={"c": view["c"]} if view is not None else None,
                brace=dict(n=brace["n"], rail=bool(brace.get("rail")),
                           tasks=[[t[0]] for t in brace["tasks"]]) if brace else None,
                reading=getattr(p, "_grasp_reading", None))


def serve(stream, output):
    from demo.camera_plan import requested_cameras
    from demo.policy_process import read_observation
    from demo.recovery_policy import RecoveryPolicy
    from demo.public_contract import IMAGES

    def emit(**data):
        output.write(json.dumps(data, default=lambda x: x.tolist(), separators=(",", ":")).encode()+b"\n")
        output.flush()

    p = None
    extra = set()
    try:
        while line := stream.readline():
            try:
                req = json.loads(line)
                obs = read_observation(stream, req["fields"])
                op, value = req["op"], None
                if op == "init" and p is None:
                    p = RecoveryPolicy(enable_dual_quota_two_boxes=req["dual"],
                                       hw_speed=req["speed"], requirement=req["requirement"])
                elif op == "cameras":
                    requested = requested_cameras(p, obs or None)
                    extra = ({"front", "left_wrist"} - requested
                             if p.agent.code.monitor.due() else set())
                    emit(value=sorted(requested | extra))
                    continue
                elif op == "act":
                    if p.agent.code.ended:
                        raise RuntimeError("reset before requesting actions for a new episode")
                    p.agent.code.progress = lambda event: emit(progress=event)
                    # Monitor-only frames must not change the controller's lazy camera inputs.
                    code = p.agent.code
                    monitor = code.monitor
                    if monitor.due():
                        try:
                            mc = p._motion_cache
                            phase = mc.phase_idx if mc.valid else int(p.state["phase"][0].argmax())
                            monitor.sample(obs, code, phase)
                        except Exception as exc:
                            monitor.error = type(exc).__name__
                    for name in extra:
                        image = obs.get("observation.images." + name)
                        if image is not None:
                            image.fill(0)
                    extra = set()
                    value = p.act(obs, req["task"])
                    monitor.last_action = value
                elif op == "begin":
                    p.agent.code.budget.begin(req["start"])
                elif op == "reset":
                    extra = set()
                    p.reset()
                elif op == "speed":
                    p.set_hw_speed(req["speed"])
                elif op == "requirement":
                    p.agent.code.set_requirement(req["text"])
                elif op == "finish":
                    # No counts, poses, per-step rewards or scenario metadata.
                    p.agent.code.finish(req["success"])
                    emit(value=p.agent.report())
                    continue
                elif op == "edit":
                    p.observe_edit(*obs[IMAGES[0]])
                elif op == "clear_view":
                    p.observe_edit(None, None)
                else:
                    raise ValueError("unknown controller operation")
                emit(value=value, status=snapshot(p))
            except Exception:
                emit(error=traceback.format_exc()[-2500:])
    finally:
        if p is not None:
            p.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    channel = sys.stdout.buffer
    sys.stdout = sys.stderr
    from demo.public_contract import install_boundary
    install_boundary(root, local_model=True)
    import cv2
    cv2.setNumThreads(1)
    serve(sys.stdin.buffer, channel)
