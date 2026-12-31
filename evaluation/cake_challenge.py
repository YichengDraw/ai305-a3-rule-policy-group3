"""Non-official geometry stress test. The policy only sees public camera and arm data."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
from uuid import UUID, uuid4
from unittest.mock import patch
from xml.etree import ElementTree as ET


def _vertices(points):
    return " ".join(str(x) for point in points for x in point)


def cake_scene(root, world, config):
    from a3_dual_arm_sim.sim.object_builder import _add_cookie_scene
    scene = replace(config.cookie_transfer, cookie_collision_mode="mesh")
    _add_cookie_scene(root, world, replace(config, cookie_transfer=scene))
    assets = root.find("asset")
    hx, hy, hz = scene.cookie_half_size_m
    # Each standing slice is a triangular prism. Let MuJoCo compute the hull
    # and inertia from the same six vertices for camera and collision meshes.
    for name in ("cookie_collision_mesh", "cookie_visual_mesh"):
        mesh = assets.find(f"mesh[@name='{name}']")
        mesh.attrib.pop("face", None)
        mesh.set("vertex", _vertices((x, y, z) for y in (-hy, hy)
                                     for x, z in ((-hx, -hz), (hx, -hz), (0., hz))))
    # Cut all four corners off both target trays, including their collision walls.
    hx, hy = scene.target_bin_half_size_m
    t = scene.bin_wall_thickness_m
    cut = .012
    pts = [(sx * x, sy * y, z) for sx in (-1, 1) for sy in (-1, 1)
           for x, y in ((hx - cut, hy), (hx, hy - cut)) for z in (-t/2, t/2)]
    ET.SubElement(assets, "mesh", name="octagon_floor", vertex=_vertices(pts))
    for name in ("target_bin", "spare_target_bin"):
        body = world.find(f"body[@name='{name}']")
        if body is None:
            continue
        for suffix in ("", "_visual"):
            floor = body.find(f"geom[@name='{name}_floor{suffix}']")
            floor.attrib.pop("size")
            floor.attrib.update(type="mesh", mesh="octagon_floor")
            for edge in ("front", "back", "left", "right"):
                wall = body.find(f"geom[@name='{name}_{edge}_wall{suffix}']")
                size = list(map(float, wall.get("size").split()))
                size[1 if edge in ("front", "back") else 0] = (hy if edge in ("front", "back") else hx) - cut + .002
                wall.set("size", " ".join(map(str, size)))
            for sx in (-1, 1):
                for sy in (-1, 1):
                    angle = -sx * sy * math.pi / 4
                    corner = ET.SubElement(body, "geom", dict(wall.attrib))
                    corner.attrib.update(
                        name=f"{name}_corner_{sx}_{sy}{suffix}",
                        pos=f"{sx*(hx-cut/2)} {sy*(hy-cut/2)} {wall.get('pos').split()[2]}",
                        size=f"{cut/math.sqrt(2)+.002} {t} {size[2]}",
                        quat=f"{math.cos(angle/2)} 0 0 {math.sin(angle/2)}")


def published_versions(library):
    return {path.parent.name for path in library.glob("*-*/accepted.json")
            if not path.parent.name.startswith(".")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=320)
    mode_args = parser.add_mutually_exclusive_group()
    mode_args.add_argument("--baseline", action="store_true")
    parser.add_argument("--capture", type=Path)
    mode_args.add_argument("--code", action="store_true", help="Enable the logged-in Codex CLI")
    mode_args.add_argument("--reuse", action="store_true", help="Load verified rules with no CLI calls")
    mode_args.add_argument("--reuse-trial", type=UUID, help="Replay a successful private trial library offline")
    parser.add_argument("--empty", action="store_true", help="Use a new empty trial library, leaving learned_rules alone")
    parser.add_argument("--seconds", type=float, help="Wall clock limit including setup")
    parser.add_argument("--request", default="", help="Task description sent to the adaptive controller")
    args = parser.parse_args()
    start = time.monotonic()
    log_dir = None
    os.environ.pop("A3_TRIAL_ID", None)
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.empty and args.reuse_trial:
        parser.error("--empty cannot load an existing trial")
    if args.seconds is not None:
        if not math.isfinite(args.seconds) or args.seconds <= 0:
            parser.error("--seconds must be positive and finite")
        os.environ["A3_AGENT_BUDGET_S"] = str(args.seconds)
    if args.empty or args.reuse_trial:
        outputs = Path(__file__).resolve().parents[1] / "outputs"
        uid = uuid4().hex
        library_id = args.reuse_trial.hex if args.reuse_trial else uid
        os.environ["A3_TRIAL_ID"] = library_id
        trial = outputs / "coding-agent" / "trials" / library_id
        library = trial / "learned_rules"
        prior_versions = published_versions(library)
        if args.reuse_trial and not prior_versions:
            parser.error("no published plugins in this trial")
        if args.empty:
            trial.mkdir(parents=True, exist_ok=False)
        # Keep scores outside the area that is accessible to the policy worker.
        log_dir = outputs / "rua-evaluations" / uid
        log_dir.mkdir(parents=True, exist_ok=False)
        print("Trial library", trial, "Evaluation", log_dir, flush=True)
    if args.request:
        os.environ["A3_REQUIREMENT"] = args.request
    for key in ("OMP_NUM_THREADS", "A3_NN_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["A3_RECOVERY_AGENT"] = "0" if args.baseline else "1"
    mode = "reuse" if args.reuse or args.reuse_trial else "1" if args.code else "0"
    os.environ["A3_CODING_AGENT"] = "0" if args.baseline else mode
    import numpy as np
    from a3_dual_arm_sim.sim import model
    from demo.scene_session import InteractiveCookieSession, CustomSceneSpec
    initial = json.loads((Path(__file__).parent / "mac390/duo390/run.json").read_text())["initial"]
    with patch.object(model, "_add_cookie_scene", cake_scene):
        s = InteractiveCookieSession(0, 0, own_hd_renderer=False, defer_design_cameras=True, defer_publication=True,
                                     source_spacing=initial["spacing"], initial_spec=CustomSceneSpec(**initial["spec"]))
        s.set_hw_speed(initial["arm_speed"])
    try:
        m = s.env.model
        assert m.mesh("cookie_collision_mesh").vertnum[0] == 6
        assert m.mesh("octagon_floor").vertnum[0] == 16
        m.geom_rgba[s.env._appearance_randomizer.cookie_geoms, :3] = [.55, .21, .94]
        for i in range(m.ngeom):
            if m.geom(i).name.startswith(("target_bin_", "spare_target_bin_")) and m.geom(i).name.endswith("_visual"):
                m.geom_rgba[i, :3] = [.04, .67, .82]
        if args.capture:
            s.env.render_cameras = True
            obs = dict(s.obs)
            for cam in ("front", "left_wrist"):
                obs["observation.images." + cam] = s.env._render_camera(cam).copy()
            s.env.render_cameras = False
            args.capture.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(args.capture, **obs)
        s.status = "running"
        if args.seconds and hasattr(s.policy, "agent"):
            s.policy.agent.code.budget.begin(start)
        setup = time.monotonic() - start
        result = dict(status="time_limit", t_s=setup, setup_s=setup, empty_start=args.empty,
                      mode=mode, library_id=os.getenv("A3_TRIAL_ID"),
                      request=args.request, limit_s=args.seconds)
        for _ in range(args.steps):
            if args.seconds and time.monotonic() - start >= args.seconds:
                break
            st = s.step_once(render_ui=False)
            elapsed = time.monotonic() - start
            pol = st["policy"]
            code = pol.get("agent", {}).get("coding", {})
            row = dict(status=st["status"], step=s.step_count, t_s=round(elapsed, 3), phase=pol["phase_name"],
                       score=st["score"], boxes=st["target_counts"], stable=st["stable_steps"],
                       coding=code.get("status"), reason=code.get("issue"), rua=code.get("rua"),
                       monitor=code.get("monitor"), rules=code.get("rules"), diagnosis=code.get("attempt"),
                       selection_wait_s=code.get("selection_wait_s"))
            if log_dir:
                with (log_dir / "observed_steps.jsonl").open("a", encoding="utf8") as out:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if args.seconds and elapsed > args.seconds:
                result["excluded_overrun_s"] = round(elapsed, 3)
                break
            result.update(row)
            if s.step_count in (1, 4, args.steps) or s.step_count % 25 == 0 or st["status"] != "running":
                print(s.step_count, pol["phase_name"], st["status"], st["score"],
                      pol.get("agent", {}).get("last"), round(elapsed, 2), flush=True)
            if st["status"] in ("success", "failed"):
                break
        if result["status"] == "running":
            result["status"] = ("time_limit" if args.seconds and time.monotonic()-start >= args.seconds
                                else "step_limit")
        if hasattr(s.policy, "agent"):
            # Only a complete step inside the deadline is eligible to publish.
            s.policy.agent.code.finish(result["status"] == "success")
        if log_dir:
            result["available_at_start"] = sorted(prior_versions)
            result["published"] = sorted(published_versions(library) - prior_versions)
            (log_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
            print("Final", result["status"], result.get("boxes"), "published", result["published"], flush=True)
    finally:
        s.close()


if __name__ == "__main__":
    main()
