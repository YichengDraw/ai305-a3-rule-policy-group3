"""Non-official geometry stress test. The policy only sees public camera and arm data."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--code", action="store_true", help="Enable the logged-in Codex CLI")
    parser.add_argument("--reuse", action="store_true", help="Load verified rules with no CLI calls")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "A3_NN_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["A3_RECOVERY_AGENT"] = "0" if args.baseline else "1"
    mode = "reuse" if args.reuse else "1" if args.code else "0"
    os.environ["A3_CODING_AGENT"] = "0" if args.baseline else mode
    import numpy as np
    from a3_dual_arm_sim.sim import model
    from demo.scene_session import InteractiveCookieSession, CustomSceneSpec
    initial = json.loads((Path(__file__).parent / "mac390/duo390/run.json").read_text())["initial"]
    with patch.object(model, "_add_cookie_scene", cake_scene):
        s = InteractiveCookieSession(0, 0, own_hd_renderer=False, defer_design_cameras=True,
                                     source_spacing=initial["spacing"])
        s.set_hw_speed(initial["arm_speed"])
        s.apply_scene(CustomSceneSpec(**initial["spec"]))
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
        start = time.perf_counter()
        for _ in range(args.steps):
            st = s.step_once(render_ui=False)
            pol = st["policy"]
            if s.step_count in (1, 4, args.steps) or s.step_count % 25 == 0 or st["status"] != "running":
                print(s.step_count, pol["phase_name"], st["status"], st["score"],
                      pol.get("agent", {}).get("last"), round(time.perf_counter()-start, 2), flush=True)
            if st["status"] in ("success", "failed"):
                break
    finally:
        s.close()


if __name__ == "__main__":
    main()
