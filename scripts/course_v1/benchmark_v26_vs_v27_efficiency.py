"""Apples-to-apples efficiency & accuracy benchmark: V26Policy vs V27Policy.

Runs paired episodes on identical host, CPU threads, and MuJoCo rendering backend,
recording per-step policy latency (overall, motion phases, vision phases), total
policy CPU time per episode, control step count, and end-to-end wall time.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

from native_nn.v26_policy import make_v26_policy
from native_nn.v27_policy import make_v27_policy

MOTION_PHASES = frozenset((3, 4, 5, 6, 7, 8, 9, 10, 11, 13))

DEFAULT_CASES = [
    ("2x5", "basic", 100000),
    ("2x5", "advanced", 100000),
    ("2x10", "basic", 100000),
    ("2x10", "advanced", 100000),
    ("rotated-target", "basic", 100000),
    ("sparse-exact-ten", "basic", 100000),
]


def _policy_phase(pol) -> int:
    mc = getattr(pol, "_motion_cache", None)
    if mc is not None and mc.valid:
        return int(mc.phase_idx)
    st = getattr(pol, "state", None)
    if st is not None and "phase" in st:
        return int(st["phase"][0].argmax().item())
    return -1


def run_one(policy_name: str, factory, task: str, profile: str, seed: int) -> dict:
    bm = make_cookie_benchmark(task, protocol="course-v1", profile=profile)
    env = bm.create_env(render_cameras=True)
    ro = {
        "randomize_cookies": bm.randomize_cookies,
        "randomize_boxes": bm.randomize_boxes,
        "randomize_source_bin": bm.randomize_boxes,
        "randomize_target_bin": bm.randomize_boxes,
        "source_bin_noise_m": bm.source_bin_noise_m,
        "target_bin_noise_m": bm.target_bin_noise_m,
        "target_bin_yaw_noise_rad": bm.target_bin_yaw_noise_rad,
        "randomization_profile": profile,
        "appearance_seed": seed,
        "randomization_settings": bm.randomization_settings,
    }
    obs, _ = env.reset(seed=seed, options=ro)
    pol = factory()
    pol.reset()

    motion_ms: list[float] = []
    vision_ms: list[float] = []
    all_ms: list[float] = []

    t_wall0 = time.perf_counter()
    max_steps = int(getattr(bm, "max_steps", 3200))
    info: dict = {}
    steps = 0
    for s in range(max_steps):
        ph_before = _policy_phase(pol)
        t0 = time.perf_counter()
        act = pol.act(obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        all_ms.append(dt_ms)
        if ph_before in MOTION_PHASES:
            motion_ms.append(dt_ms)
        else:
            vision_ms.append(dt_ms)
        obs, _, term, trunc, info = env.step(act)
        steps = s + 1
        if term or trunc:
            break
    wall_s = time.perf_counter() - t_wall0
    pol.close()
    env.close()

    total_pol_s = sum(all_ms) / 1000.0
    return {
        "policy": policy_name,
        "task": f"{task}@{profile}",
        "seed": seed,
        "success": bool(info.get("success", False)),
        "steps": steps,
        "wall_s": round(wall_s, 3),
        "sim_s": round(wall_s - total_pol_s, 3),
        "policy_total_s": round(total_pol_s, 4),
        "policy_mean_ms": round(sum(all_ms) / max(1, len(all_ms)), 4),
        "policy_median_ms": round(statistics.median(all_ms), 4) if all_ms else 0.0,
        "motion_steps": len(motion_ms),
        "motion_mean_ms": round(sum(motion_ms) / max(1, len(motion_ms)), 4),
        "motion_median_ms": round(statistics.median(motion_ms), 4) if motion_ms else 0.0,
        "vision_steps": len(vision_ms),
        "vision_mean_ms": round(sum(vision_ms) / max(1, len(vision_ms)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    # Warm up PyTorch/NumPy caches once before timing
    p26 = make_v26_policy()
    p26.close()
    p27 = make_v27_policy()
    p27.close()

    rows = []
    for task, profile, seed in DEFAULT_CASES:
        r26 = run_one("V26Policy", make_v26_policy, task, profile, seed)
        r27 = run_one("V27Policy", make_v27_policy, task, profile, seed)
        speedup_pol_total = r26["policy_total_s"] / max(1e-6, r27["policy_total_s"])
        speedup_motion = r26["motion_mean_ms"] / max(1e-6, r27["motion_mean_ms"])
        speedup_per_step = r26["policy_mean_ms"] / max(1e-6, r27["policy_mean_ms"])
        speedup_wall = r26["wall_s"] / max(1e-6, r27["wall_s"])
        step_ratio = r26["steps"] / max(1, r27["steps"])
        pair = {
            "case": f"{task}@{profile}",
            "seed": seed,
            "v26": r26,
            "v27": r27,
            "speedup": {
                "motion_step_x": round(speedup_motion, 1),
                "overall_step_x": round(speedup_per_step, 1),
                "policy_total_cpu_x": round(speedup_pol_total, 1),
                "step_reduction_x": round(step_ratio, 2),
                "e2e_wall_x": round(speedup_wall, 2),
            },
        }
        rows.append(pair)
        print(
            f"{pair['case']:22s} | V26: ok={int(r26['success'])} steps={r26['steps']:4d} pol={r26['policy_total_s']:6.2f}s (mot={r26['motion_mean_ms']:5.2f}ms) wall={r26['wall_s']:6.1f}s "
            f"| V27: ok={int(r27['success'])} steps={r27['steps']:4d} pol={r27['policy_total_s']:5.3f}s (mot={r27['motion_mean_ms']:5.3f}ms) wall={r27['wall_s']:5.1f}s "
            f"| mot={speedup_motion:6.0f}x polCPU={speedup_pol_total:5.1f}x steps={step_ratio:4.2f}x wall={speedup_wall:4.2f}x",
            flush=True,
        )

    tot26_pol = sum(r["v26"]["policy_total_s"] for r in rows)
    tot27_pol = sum(r["v27"]["policy_total_s"] for r in rows)
    tot26_wall = sum(r["v26"]["wall_s"] for r in rows)
    tot27_wall = sum(r["v27"]["wall_s"] for r in rows)
    tot26_steps = sum(r["v26"]["steps"] for r in rows)
    tot27_steps = sum(r["v27"]["steps"] for r in rows)
    mot26_w = sum(r["v26"]["motion_mean_ms"] * r["v26"]["motion_steps"] for r in rows) / max(
        1, sum(r["v26"]["motion_steps"] for r in rows)
    )
    mot27_w = sum(r["v27"]["motion_mean_ms"] * r["v27"]["motion_steps"] for r in rows) / max(
        1, sum(r["v27"]["motion_steps"] for r in rows)
    )
    summary = {
        "host": platform.node(),
        "mujoco_gl": os.environ.get("MUJOCO_GL", "unset"),
        "a3_nn_device": os.environ.get("A3_NN_DEVICE", "unset"),
        "a3_nn_threads": os.environ.get("A3_NN_THREADS", "unset"),
        "cases": len(rows),
        "v26_total_steps": tot26_steps,
        "v27_total_steps": tot27_steps,
        "v26_total_policy_s": round(tot26_pol, 3),
        "v27_total_policy_s": round(tot27_pol, 4),
        "v26_total_wall_s": round(tot26_wall, 2),
        "v27_total_wall_s": round(tot27_wall, 2),
        "v26_motion_mean_ms": round(mot26_w, 4),
        "v27_motion_mean_ms": round(mot27_w, 4),
        "aggregate_speedup": {
            "motion_step_x": round(mot26_w / max(1e-6, mot27_w), 1),
            "overall_step_x": round((tot26_pol / tot26_steps) / max(1e-9, tot27_pol / tot27_steps), 1),
            "policy_total_cpu_x": round(tot26_pol / max(1e-6, tot27_pol), 1),
            "step_reduction_x": round(tot26_steps / max(1, tot27_steps), 2),
            "e2e_wall_x": round(tot26_wall / max(1e-6, tot27_wall), 2),
        },
        "pairs": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nAGGREGATE:", json.dumps(summary["aggregate_speedup"], indent=2), flush=True)


if __name__ == "__main__":
    main()
