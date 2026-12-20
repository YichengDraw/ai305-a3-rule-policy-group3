"""Run the Studio DUO physics scene with controlled appearance changes.

Only this test harness changes materials. The policy receives the normal public
observation. Visual edits do not change masses, contacts, or scoring.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

CASES = ("clean", "objects", "tray", "both", "mixed", "outline")


def change_appearance(env, case):
    model = env.model
    if case in ("tray", "both", "mixed", "outline"):
        for i in range(model.ngeom):
            name = model.geom(i).name
            if not name.startswith(("source_bin_", "target_bin_", "spare_target_bin_")):
                continue
            if not name.endswith("_visual"):
                continue
            if case == "mixed" and not name.startswith("source"):
                model.geom_rgba[i, :3] = [.78, .07, .68]
            else:
                model.geom_rgba[i, :3] = [.10, .25, .96]
            if case == "outline" and "wall" in name and not name.startswith("source"):
                # Shorten the visible long edges, leaving small gaps at the corners.
                axis = model.geom_size[i, :2].argmax()
                model.geom_size[i, axis] *= .94
    if case in ("objects", "both", "mixed", "outline"):
        model.geom_rgba[env._appearance_randomizer.cookie_geoms, :3] = [.05, .87, .70]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "A3_NN_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["A3_RECOVERY_AGENT"] = "0" if args.baseline else "1"
    from demo.scene_session import InteractiveCookieSession, CustomSceneSpec
    record = Path(__file__).parent / "mac390/duo390/run.json"
    initial = json.loads(record.read_text(encoding="utf-8"))["initial"]
    session = InteractiveCookieSession(0, 0, own_hd_renderer=False, defer_design_cameras=True,
                                       source_spacing=initial["spacing"])
    try:
        session.set_hw_speed(initial["arm_speed"])
        state = session.apply_scene(CustomSceneSpec(**initial["spec"]))
        change_appearance(session.env, args.case)
        session.status = "running"
        start = time.perf_counter()
        locked_at = None
        for _ in range(args.steps):
            state = session.step_once(render_ui=False)
            policy = state["policy"]
            if locked_at is None and policy["source_detected"] and policy["targets_detected"]:
                locked_at = round(time.perf_counter() - start, 3)
            if session.step_count in (1, 4) or session.step_count % 50 == 0:
                print(session.step_count, policy["phase_name"], policy.get("agent", {}).get("last"),
                      session.info.get("cookies_in_target"), flush=True)
            if state["status"] in ("success", "failed"):
                break
        print(json.dumps(dict(case=args.case, baseline=args.baseline, status=state["status"],
                              steps=session.step_count, locked_s=locked_at,
                              total_s=round(time.perf_counter() - start, 3),
                              score=int(session.info.get("cookies_in_target", 0)),
                              agent=state["policy"].get("agent")), indent=2))
    finally:
        session.close()


if __name__ == "__main__":
    main()
