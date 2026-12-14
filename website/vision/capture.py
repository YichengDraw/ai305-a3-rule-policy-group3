"""Create a public-observation-only test sequence from a native mac390 episode."""

import argparse
import json
from pathlib import Path
import numpy as np
from demo.scene_session import CustomSceneSpec, InteractiveCookieSession


def capture(case, out, steps):
    out.mkdir(parents=True, exist_ok=False)
    session = InteractiveCookieSession(
        0, 0, own_hd_renderer=False, defer_design_cameras=True, source_spacing=True
    )
    session.set_hw_speed(case["hw_speed"])
    session.apply_scene(CustomSceneSpec(**case["spec"]))
    session.status = "running"
    original = session.policy.act
    seen = {}
    frames = []

    def observe(obs, *args, **kwargs):
        inputs = {}
        for key, value in obs.items():
            if key.startswith("observation.images."):
                if key not in seen or not np.array_equal(seen[key], value):
                    seen[key] = value.copy()
                    inputs[key] = seen[key]
            elif key in (
                "observation.state",
                "observation.velocity",
                "observation.eef_pose",
                "observation.force",
                "time",
                "safety_stop",
            ):
                inputs[key] = np.asarray(value).copy()
        action = original(obs, *args, **kwargs)
        filename = f"{len(frames):04}.npz"
        np.savez_compressed(out / filename, **inputs)
        frames.append({"file": filename, "action": np.asarray(action).tolist()})
        return action

    session.policy.act = observe
    try:
        for n in range(steps):
            result = session.step_once(render_ui=False)
            if result["status"] != "running":
                break
        print(out, len(frames), result["status"], result["target_counts"], flush=True)
        (out / "sequence.json").write_text(
            json.dumps(
                {
                    "speed": case["hw_speed"],
                    "dual": case["spec"]["mode"] == "two-boxes-20",
                    "frames": frames,
                }
            ),
            encoding="utf-8",
        )
    finally:
        session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    opts = parser.parse_args()
    for key, case in json.loads(opts.cases.read_text()).items():
        if key not in ("DUO", "CORNER", "BERRY"):
            continue
        if key == "BERRY":
            case["spec"].update(target_x=0.0315, target_yaw_deg=-49.5, seed=100319)
            key = "SHIFT"
        capture(case, opts.output / key, opts.steps)
