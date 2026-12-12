"""30-case unseen randomized combinatorial fuzz suite for A3 Live Robotics Studio.

Generates 30 brand-new valid, IK-reachable, non-overlapping tabletop scenes drawn randomly
across EVERY UI knob & cross-product:
- All 6 modes: 2x5, 2x5-sparse, 2x10, 2x10-sparse, two-boxes (5+5), two-boxes-20 (10+10)
- Random continuous target poses & continuous yaws in [-85, +85] deg (checked for IK reachability
  and non-overlap against source_bin and between TGT1 & TGT2)
- Random source poses in [115..195]mm x [285..345]mm
- Random wide vs narrow layout
- Random missing column subsets, random scattered target prefills, random column leans, random tilts
- Random flavors (golden, cocoa, matcha, berry, auto) x DR profiles (basic, medium, advanced)
- Random speed tiers (1x Official, 2x Turbo, 3x Industrial)
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.scene_session import CustomSceneSpec, InteractiveCookieSession


def _boxes_clear(x1: float, y1: float, yaw1_deg: float, hx1: float, hy1: float,
                 x2: float, y2: float, yaw2_deg: float, hx2: float, hy2: float, pad: float = 0.008) -> bool:
    y1r, y2r = math.radians(yaw1_deg), math.radians(yaw2_deg)
    u1, v1 = (math.cos(y1r), math.sin(y1r)), (-math.sin(y1r), math.cos(y1r))
    u2, v2 = (math.cos(y2r), math.sin(y2r)), (-math.sin(y2r), math.cos(y2r))
    dx, dy = x2 - x1, y2 - y1
    for ax, ay in (u1, v1, u2, v2):
        d = abs(ax * dx + ay * dy)
        e1 = abs(ax * u1[0] + ay * u1[1]) * hx1 + abs(ax * v1[0] + ay * v1[1]) * hy1
        e2 = abs(ax * u2[0] + ay * u2[1]) * hx2 + abs(ax * v2[0] + ay * v2[1]) * hy2
        if d >= (e1 + e2 + pad):
            return True
    return False


def build_unseen_fuzz_cases(master_seed: int = 20261212, count: int = 30) -> list[tuple[str, CustomSceneSpec, float, int]]:
    rng = random.Random(master_seed)
    sess = InteractiveCookieSession(width=0, height=0)
    # Initialize env once for fast exact IK reachability queries
    sess.apply_scene(CustomSceneSpec(mode="2x5", seed=99999), quick_preview=False)

    modes = [
        "2x5", "2x5-sparse", "2x10", "2x10-sparse", "two-boxes", "two-boxes-20",
    ]
    flavors = ["golden", "cocoa", "matcha", "berry", "auto"]
    profiles = ["basic", "basic", "medium", "advanced"]
    speeds = [1.0, 2.0, 2.0, 3.0, 3.0]

    cases: list[tuple[str, CustomSceneSpec, float, int]] = []
    for i in range(count):
        mode = modes[i % len(modes)]
        is_2box = mode in ("two-boxes", "two-boxes-20")
        is_2x10 = "2x10" in mode or mode == "two-boxes-20"
        # Both two-boxes and two-boxes-20 use two 2x5 trays (hy_outer=0.041m)!
        hy_outer = (
            0.076 if mode == "2x10-sparse"
            else (0.057 if mode == "2x10" else (0.046 if "sparse" in mode else 0.041))
        )
        hx_outer = 0.069

        layout = "narrow" if (not is_2box and rng.random() < 0.22) else "wide"
        profile = rng.choice(profiles)
        color = rng.choice(flavors)
        hw_speed = rng.choice(speeds)

        # Sample source pose (keep source Y >= 305mm for 2-box so two rotated target trays fit comfortably)
        src_x = round(rng.uniform(0.125, 0.195), 3)
        src_y = round(rng.uniform(0.308, 0.345) if is_2box else rng.uniform(0.290, 0.340), 3)

        # Sample valid IK-reachable non-overlapping target pose(s)
        tgt_x = tgt_y = tgt_yaw = 0.0
        sp_x = sp_y = sp_yaw = 0.0
        found_pose = False
        for _ in range(500):
            if is_2box:
                cand_yaw = round(rng.uniform(-35.0, 35.0), 1)
                cand_x = round(rng.uniform(-0.015, 0.095), 3)
                cand_y = round(rng.uniform(0.128, 0.162), 3)
            else:
                cand_yaw = round(rng.uniform(-82.0, 82.0), 1)
                cand_x = round(rng.uniform(-0.030, 0.100), 3)
                cand_y = round(rng.uniform(0.060, 0.135), 3)
            if not _boxes_clear(cand_x, cand_y, cand_yaw, hx_outer, hy_outer, src_x, src_y, 0.0, 0.125, 0.107, pad=0.010):
                continue
            pe1, re1 = sess._ik_box_error(cand_x, cand_y, cand_yaw)
            if pe1 > 1.8 or re1 > 2.0:
                continue
            if is_2box:
                ok2 = False
                for _ in range(120):
                    cy2 = round(rng.uniform(-35.0, 35.0), 1)
                    cx2 = round(rng.uniform(-0.010, 0.095), 3)
                    cy_pos2 = round(rng.uniform(0.028, 0.062), 3)
                    if not _boxes_clear(cx2, cy_pos2, cy2, hx_outer, hy_outer, src_x, src_y, 0.0, 0.125, 0.107, pad=0.010):
                        continue
                    if not _boxes_clear(cand_x, cand_y, cand_yaw, hx_outer, hy_outer, cx2, cy_pos2, cy2, hx_outer, hy_outer, pad=0.008):
                        continue
                    pe2, re2 = sess._ik_box_error(cx2, cy_pos2, cy2)
                    if pe2 <= 1.8 and re2 <= 2.0:
                        sp_x, sp_y, sp_yaw = cx2, cy_pos2, cy2
                        ok2 = True
                        break
                if not ok2:
                    continue
            tgt_x, tgt_y, tgt_yaw = cand_x, cand_y, cand_yaw
            found_pose = True
            break
        if not found_pose:
            raise RuntimeError(f"Failed to sample valid non-overlapping pose for fuzz case {i+1} ({mode})")

        # Optional column subset / gaps / lean / scattered prefill
        src_mask = [[1] * 20 for _ in range(4)]
        has_custom_mask = False
        if rng.random() < 0.40:
            has_custom_mask = True
            min_cols = 2 if is_2x10 else 1
            ncols = rng.randint(min_cols, 3)
            cols = sorted(rng.sample([0, 1, 2, 3], ncols))
            skip = tuple(rng.sample(range(20), rng.randint(0, 3))) if ncols >= 2 else ()
            src_mask = [[1 if (ci in cols and ri not in skip) else 0 for ri in range(20)] for ci in range(4)]

        lean_cols = [0, 0, 0, 0]
        if rng.random() < 0.25 and layout == "wide":
            lci = rng.choice([0, 1, 2, 3])
            lean_cols[lci] = rng.choice([-1, 1])

        tilted_slots = {}
        if rng.random() < 0.25 and (not has_custom_mask):
            for _ in range(rng.randint(1, 3)):
                tc = rng.choice([0, 1, 2])
                tr = rng.randint(1, 16)
                tilted_slots[f"{tc},{tr}"] = rng.choice(["mild", "fallen"])

        prefill: list[int] = []
        if (not is_2box) and (abs(tgt_yaw) <= 55.0) and rng.random() < 0.45:
            total_slots = 20 if is_2x10 else 10
            k_pre = rng.randint(1, 4 if is_2x10 else 3)
            # Pick non-adjacent or scattered prefill indices
            cands = list(range(total_slots))
            rng.shuffle(cands)
            prefill = sorted(cands[:k_pre])

        max_s = 2600 if (layout == "narrow" and is_2x10) else (1800 if (is_2x10 or layout == "narrow") else 1100)
        tag = f"F{i+1:02d}_{mode}_{layout[:1]}_{profile[:3]}_{int(hw_speed)}x_y{int(round(tgt_yaw)):+d}"
        spec = CustomSceneSpec(
            mode=mode,
            source_layout=layout,
            source_x=src_x,
            source_y=src_y,
            target_x=tgt_x,
            target_y=tgt_y,
            target_yaw_deg=tgt_yaw,
            spare_x=sp_x if is_2box else 0.070,
            spare_y=sp_y if is_2box else 0.045,
            spare_yaw_deg=sp_yaw if is_2box else 0.0,
            source_mask=src_mask,
            lean_cols=lean_cols,
            tilted_slots=tilted_slots,
            target_prefill=prefill,
            cookie_color=color,
            profile=profile,
            seed=90001 + i,
        )
        cases.append((tag, spec, hw_speed, max_s))
    sess.close()
    return cases


def _run_one(item):
    from demo.exhaustive_combo_audit import _run_one as _exec_one
    return _exec_one(item)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cases = build_unseen_fuzz_cases(master_seed=args.seed, count=args.count)
    print(f"Generated {len(cases)} unseen IK-reachable fuzz scenes in {time.perf_counter()-t0:.1f}s", flush=True)

    passed = 0
    fails: list[str] = []
    t_run = time.perf_counter()
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for name, ok, line, fdet in pool.imap_unordered(_run_one, cases):
                print(line, flush=True)
                if ok:
                    passed += 1
                else:
                    fails.append(fdet)
    else:
        for c in cases:
            name, ok, line, fdet = _run_one(c)
            print(line, flush=True)
            if ok:
                passed += 1
            else:
                fails.append(fdet)

    print(f"\n=== UNSEEN FUZZ SUMMARY: {passed}/{len(cases)} PASSED in {time.perf_counter()-t_run:.1f}s ===", flush=True)
    for f in sorted(fails):
        print("  FAIL:", f, flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
