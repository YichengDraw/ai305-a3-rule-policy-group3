"""Run the unmodified mac390 policy against a stream of public observations."""

from pathlib import Path
import json
import numpy as np
from demo.demo_policy import make_demo_policy


def compare(root, limit=None):
    root = Path(root)
    data = json.loads((root / "sequence.json").read_text())
    policy = make_demo_policy("freedrag", hw_speed=data["speed"], dual_quota_two_boxes=data["dual"])
    policy.reset()
    obs = {}
    errors = []
    for step, frame in enumerate(data["frames"][:limit]):
        with np.load(root / frame["file"], allow_pickle=False) as update:
            obs.update({k: update[k] for k in update.files})
        action = policy.act(obs)
        err = np.abs(np.asarray(action) - np.asarray(frame["action"])).max()
        if not np.isfinite(err):
            raise ArithmeticError(step)
        errors.append(float(err))
    return {
        "steps": len(errors),
        "max_abs": max(errors),
        "first_diff": next((k for k, x in enumerate(errors) if x > 1e-5), None),
        "over_tol": sum(x > 1e-5 for x in errors),
    }


if __name__ == "__main__":
    import sys

    print(compare(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None))
