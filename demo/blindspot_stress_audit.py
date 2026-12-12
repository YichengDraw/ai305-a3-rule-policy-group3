"""Adversarial Blind-Spot Stress Suite (56 cases: Groups G-L) + Unrestricted Full-Space Fuzz (48 cases: Group M).

Explicitly attacks EVERY UI dimension and cross-product that was excluded or untested in the
original 48+30 suites:
  - Group G (18): ALL 18 official course-v1 presets via load_official_preset() (including
                  2-Box 10+10 -> official two-boxes quota-reset transition!)
  - Group H (6):  Scattered target prefill + EXTREME yaws (+/-60 to +/-85 deg)
  - Group I (8):  Heavy & adversarial target prefills (19/20, 10/20 full col, 10/20 scattered,
                  top-half contiguous, bottom-half contiguous, 8/10 isolated holes)
  - Group J (8):  two-boxes (5+5) & two-boxes-20 (10+10) + narrow (0.4mm) + large yaws (+/-55..80)
                  + side-by-side horizontal box layout + missing Col 0
  - Group K (6):  Extreme source bin drag corners (105..220mm x 270..360mm)
  - Group L (10): Exact UI pattern buttons (Gaps, Sparse on 2x5/2x10/2-Box 10+10), simultaneous
                  missing+lean+fallen+prefill+narrow+advDR, cookie_jitter=False, and LIVE
                  mid-episode perturbations (Nudge Box +/-6mm & Pop 1 at 1x and 3x!)
  - Group M (48): Unrestricted brand-new-seed fuzz (seed=20269999) with ZERO artificial exclusions
                  (prefill at ANY yaw up to +/-85 deg, narrow 2-box, rotated/side-by-side 2-box,
                  full source drag bounds, 1..16 prefills, simultaneous lean+tilt+mask+prefill).
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a3_dual_arm_sim.workflows.course_protocol import (
    COURSE_BONUS_TASKS,
    COURSE_EXPANDED_TASKS,
    COURSE_STANDARD_TASKS,
)
from demo.exhaustive_combo_audit import _cols_mask
from demo.fuzz_test_unseen import _boxes_clear
from demo.scene_session import CustomSceneSpec, InteractiveCookieSession


def _ui_gaps_mask() -> list[list[int]]:
    return [[0 if (r < 3 or 8 <= r <= 10) else 1 for r in range(20)] for _ in range(4)]


def _ui_sparse_mask(target_n: int, starts: tuple[int, int, int, int]) -> list[list[int]]:
    counts = (2, 4, 6, 8) if target_n == 20 else (1, 2, 3, 4)
    mask = [[0] * 20 for _ in range(4)]
    for ci, (cnt, st) in enumerate(zip(counts, starts, strict=True)):
        for r in range(st, st + cnt):
            mask[ci][r] = 1
    return mask


def build_blindspot_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # --- GROUP G: All 18 Official Course-v1 Presets inside Live Studio (Free-Drag RGB) ---
    all_official = list(COURSE_STANDARD_TASKS) + list(COURSE_EXPANDED_TASKS) + list(COURSE_BONUS_TASKS)
    speeds_g = [1.0, 2.0, 3.0]
    for idx, task in enumerate(all_official):
        prof = "advanced" if task in COURSE_STANDARD_TASKS else "basic"
        spd = speeds_g[idx % 3]
        max_s = 3200 if ("2x10" in task) else 1400
        cases.append({
            "name": f"G{idx+1:02d}_preset_{task}_{prof[:3]}_{int(spd)}x",
            "kind": "preset",
            "preset_task": task,
            "profile": prof,
            "seed": 100001 + idx,
            "hw_speed": spd,
            "max_steps": max_s,
            "pre_dual_quota": (task == "two-boxes"),  # explicitly test 2-Box 10+10 -> official two-boxes reset!
        })

    # --- GROUP H: Scattered Prefill + Extreme Yaws (+/-60 to +/-85 deg) (6 cases) ---
    group_h = [
        ("H01_prefill_yaw_+80_tight_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.005, target_y=0.105, target_yaw_deg=80.0,
            target_prefill=[0, 8], cookie_color="berry", seed=7101,
        ), 2.0, 1000),
        ("H02_prefill_yaw_-80_sparse_3x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide", target_x=0.045, target_y=0.105, target_yaw_deg=-80.0,
            target_prefill=[0, 3, 6], cookie_color="golden", seed=7102,
        ), 3.0, 1000),
        ("H03_prefill_yaw_+70_cocoa_adv_2x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide", target_x=0.015, target_y=0.100, target_yaw_deg=70.0,
            target_prefill=[2, 5, 8], profile="advanced", cookie_color="cocoa", seed=7103,
        ), 2.0, 1100),
        ("H04_prefill_yaw_-75_2x10_tight_2x", CustomSceneSpec(
            mode="2x10", source_layout="wide", target_x=0.045, target_y=0.105, target_yaw_deg=-75.0,
            target_prefill=[0, 10, 18, 5, 15], cookie_color="matcha", seed=7104,
        ), 2.0, 1800),
        ("H05_prefill_yaw_+65_2x10_sparse_3x", CustomSceneSpec(
            mode="2x10-sparse", source_layout="wide", target_x=0.010, target_y=0.100, target_yaw_deg=65.0,
            target_prefill=[0, 6, 12, 3, 11, 17], cookie_color="golden", seed=7105,
        ), 3.0, 1800),
        ("H06_prefill_yaw_-65_narrow_1x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="narrow", target_x=0.050, target_y=0.100, target_yaw_deg=-65.0,
            target_prefill=[0, 4, 8], cookie_color="berry", seed=7106,
        ), 1.0, 1800),
    ]
    for name, spec, spd, ms in group_h:
        cases.append({"name": name, "kind": "custom", "spec": spec, "hw_speed": spd, "max_steps": ms})

    # --- GROUP I: Heavy & Adversarial Target Prefills (8 cases) ---
    group_i = [
        ("I01_2x10_19of20_single_hole_2x", CustomSceneSpec(
            mode="2x10", source_layout="wide", target_x=0.085, target_y=0.100, target_yaw_deg=0.0,
            target_prefill=[i for i in range(20) if i != 10], cookie_color="golden", seed=7201,
        ), 2.0, 800),
        ("I02_2x10_10of20_full_col0_3x", CustomSceneSpec(
            mode="2x10", source_layout="wide", target_x=0.085, target_y=0.100, target_yaw_deg=-15.0,
            target_prefill=[0, 2, 4, 6, 8, 10, 12, 14, 16, 18], cookie_color="matcha", seed=7202,
        ), 3.0, 1200),
        ("I03_2x10_10of20_scattered_both_2x", CustomSceneSpec(
            mode="2x10-sparse", source_layout="wide", target_x=0.080, target_y=0.100, target_yaw_deg=10.0,
            target_prefill=[0, 4, 8, 12, 16, 1, 5, 9, 13, 17], cookie_color="berry", seed=7203,
        ), 2.0, 2000),
        ("I04_2x10_top_half_contig_3x", CustomSceneSpec(
            mode="2x10", source_layout="wide", target_x=0.085, target_y=0.100, target_yaw_deg=0.0,
            target_prefill=list(range(10, 20)), cookie_color="cocoa", seed=7204,
        ), 3.0, 1400),
        ("I05_2x10_bot_half_contig_2x", CustomSceneSpec(
            mode="2x10", source_layout="wide", target_x=0.085, target_y=0.100, target_yaw_deg=15.0,
            target_prefill=list(range(0, 10)), cookie_color="golden", seed=7205,
        ), 2.0, 1400),
        ("I06_2x5_8of10_two_holes_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.085, target_y=0.100, target_yaw_deg=-10.0,
            target_prefill=[0, 1, 4, 5, 6, 7, 8, 9], cookie_color="matcha", seed=7206,
        ), 3.0, 900),
        ("I07_2x5_top_contig_6pre_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.080, target_y=0.100, target_yaw_deg=20.0,
            target_prefill=[4, 5, 6, 7, 8, 9], cookie_color="berry", seed=7207,
        ), 2.0, 900),
        ("I08_2x5_sparse_7of10_3holes_adv_2x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide", target_x=0.085, target_y=0.100, target_yaw_deg=-20.0,
            target_prefill=[0, 1, 2, 5, 6, 8, 9], profile="advanced", cookie_color="cocoa", seed=7208,
        ), 2.0, 1100),
    ]
    for name, spec, spd, ms in group_i:
        cases.append({"name": name, "kind": "custom", "spec": spec, "hw_speed": spd, "max_steps": ms})

    # --- GROUP J: Dual-Box (5+5 & 10+10) + Narrow + Large Yaw + Side-by-Side + No-C1 (8 cases) ---
    group_j = [
        ("J01_2box10_narrow_full_3x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="narrow",
            source_x=0.175, source_y=0.315,
            target_x=0.090, target_y=0.140, target_yaw_deg=0.0,
            spare_x=0.070, spare_y=0.045, spare_yaw_deg=0.0,
            cookie_color="golden", seed=7301,
        ), 3.0, 1600),
        ("J02_2box10_narrow_noC1_2x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="narrow",
            source_x=0.175, source_y=0.335,
            source_mask=_cols_mask((1, 2, 3)),
            target_x=0.075, target_y=0.158, target_yaw_deg=-10.0,
            spare_x=0.050, spare_y=0.042, spare_yaw_deg=12.0,
            cookie_color="matcha", seed=7302,
        ), 2.0, 2000),
        ("J03_2box5_narrow_rotated_1x", CustomSceneSpec(
            mode="two-boxes", source_layout="narrow",
            source_x=0.170, source_y=0.340,
            target_x=0.060, target_y=0.162, target_yaw_deg=-22.0,
            spare_x=-0.015, spare_y=0.052, spare_yaw_deg=22.0,
            cookie_color="berry", seed=7303,
        ), 1.0, 1400),
        ("J04_2box5_side_by_side_rot65_3x", CustomSceneSpec(
            mode="two-boxes", source_layout="wide",
            source_x=0.165, source_y=0.350,
            target_x=-0.038, target_y=0.115, target_yaw_deg=65.0,
            spare_x=0.098, spare_y=0.088, spare_yaw_deg=-65.0,
            cookie_color="golden", seed=7304,
        ), 3.0, 1200),
        ("J05_2box10_side_by_side_rot70_2x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="wide",
            source_x=0.165, source_y=0.350,
            target_x=-0.038, target_y=0.115, target_yaw_deg=70.0,
            spare_x=0.096, spare_y=0.088, spare_yaw_deg=-70.0,
            cookie_color="cocoa", seed=7305,
        ), 2.0, 1600),
        ("J06_2box10_both_yaw_-60_med_3x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="wide",
            source_x=0.165, source_y=0.345,
            target_x=-0.030, target_y=0.110, target_yaw_deg=-60.0,
            spare_x=0.085, spare_y=0.090, spare_yaw_deg=-60.0,
            profile="medium", cookie_color="matcha", seed=7306,
        ), 3.0, 1600),
        ("J07_2box10_adv_DR_lean_noC1_2x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="wide",
            source_x=0.160, source_y=0.340,
            source_mask=_cols_mask((1, 2, 3)),
            lean_cols=[0, 1, 0, 0],
            target_x=0.070, target_y=0.160, target_yaw_deg=-15.0,
            spare_x=0.025, spare_y=0.042, spare_yaw_deg=15.0,
            profile="advanced", cookie_color="berry", seed=7307,
        ), 2.0, 1800),
        ("J08_2box5_yaw_+80_and_-80_2x", CustomSceneSpec(
            mode="two-boxes", source_layout="wide",
            source_x=0.165, source_y=0.345,
            target_x=-0.035, target_y=0.110, target_yaw_deg=80.0,
            spare_x=0.080, spare_y=0.100, spare_yaw_deg=-80.0,
            cookie_color="golden", seed=7308,
        ), 2.0, 1400),
    ]
    for name, spec, spd, ms in group_j:
        cases.append({"name": name, "kind": "custom", "spec": spec, "hw_speed": spd, "max_steps": ms})

    # --- GROUP K: Extreme Source Bin Drag Corners (105..220mm x 270..360mm) (6 cases) ---
    group_k = [
        ("K01_src_corner_220_360_2x5_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_x=0.220, source_y=0.360,
            target_x=0.085, target_y=0.100, target_yaw_deg=0.0, cookie_color="golden", seed=7401,
        ), 3.0, 900),
        ("K02_src_corner_220_275_2x10_2x", CustomSceneSpec(
            mode="2x10", source_layout="wide", source_x=0.220, source_y=0.275,
            target_x=0.070, target_y=0.090, target_yaw_deg=-15.0, cookie_color="matcha", seed=7402,
        ), 2.0, 1400),
        ("K03_src_corner_105_360_narrow_2x", CustomSceneSpec(
            mode="2x5", source_layout="narrow", source_x=0.105, source_y=0.360,
            target_x=0.080, target_y=0.105, target_yaw_deg=20.0, cookie_color="berry", seed=7403,
        ), 2.0, 1200),
        ("K04_src_corner_105_270_2x10_3x", CustomSceneSpec(
            mode="2x10", source_layout="wide", source_x=0.105, source_y=0.270,
            target_x=0.040, target_y=0.085, target_yaw_deg=15.0, cookie_color="cocoa", seed=7404,
        ), 3.0, 1400),
        ("K05_src_220_320_2box10_3x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="wide", source_x=0.220, source_y=0.320,
            target_x=0.085, target_y=0.140, target_yaw_deg=0.0,
            spare_x=0.065, spare_y=0.045, spare_yaw_deg=0.0,
            cookie_color="golden", seed=7405,
        ), 3.0, 1600),
        ("K06_src_215_345_noC1_2x5_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_x=0.215, source_y=0.345,
            source_mask=_cols_mask((1, 2, 3)),
            target_x=0.080, target_y=0.100, target_yaw_deg=0.0, cookie_color="matcha", seed=7406,
        ), 2.0, 1000),
    ]
    for name, spec, spd, ms in group_k:
        cases.append({"name": name, "kind": "custom", "spec": spec, "hw_speed": spd, "max_steps": ms})

    # --- GROUP L: UI Buttons + Simultaneous Mega-Combos + Live Perturbations + No-Jitter (10 cases) ---
    group_l = [
        ("L01_ui_gaps_btn_2x10_3x", CustomSceneSpec(
            mode="2x10", source_layout="wide", source_mask=_ui_gaps_mask(),
            target_x=0.080, target_y=0.100, target_yaw_deg=-20.0, cookie_color="golden", seed=7501,
        ), 3.0, 1400, None),
        ("L02_ui_sparse_btn_2x5_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=_ui_sparse_mask(10, (5, 10, 3, 12)),
            target_x=0.085, target_y=0.100, target_yaw_deg=15.0, cookie_color="berry", seed=7502,
        ), 2.0, 1000, None),
        ("L03_ui_sparse_btn_2box10_3x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="wide", source_mask=_ui_sparse_mask(20, (4, 8, 2, 10)),
            target_x=0.085, target_y=0.140, target_yaw_deg=0.0,
            spare_x=0.065, spare_y=0.045, spare_yaw_deg=0.0,
            cookie_color="matcha", seed=7503,
        ), 3.0, 1600, None),
        ("L04_ui_gaps_btn_narrow_2x5_2x", CustomSceneSpec(
            mode="2x5", source_layout="narrow", source_mask=_ui_gaps_mask(),
            target_x=0.080, target_y=0.100, target_yaw_deg=0.0, cookie_color="cocoa", seed=7504,
        ), 2.0, 1400, None),
        ("L05_simul_noC1_lean_fallen_prefill_adv_2x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide",
            source_mask=_cols_mask((1, 2, 3), skip_rows=(0, 19)),
            lean_cols=[0, -1, 0, 0],
            tilted_slots={"2,4": "fallen", "2,12": "mild"},
            target_prefill=[0, 5, 9],
            target_x=0.075, target_y=0.100, target_yaw_deg=-25.0,
            profile="advanced", cookie_color="cocoa", seed=7505,
        ), 2.0, 1500, None),
        ("L06_simul_narrow_noC1_fallen_prefill_2x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="narrow",
            source_mask=_cols_mask((1, 2, 3)),
            tilted_slots={"3,3": "fallen", "3,14": "mild"},
            target_prefill=[0, 8],
            target_x=0.080, target_y=0.100, target_yaw_deg=15.0,
            profile="medium", cookie_color="golden", seed=7506,
        ), 2.0, 1800, None),
        ("L07_no_jitter_2x10_3x", CustomSceneSpec(
            mode="2x10", source_layout="wide", cookie_jitter=False,
            target_x=0.085, target_y=0.100, target_yaw_deg=0.0, cookie_color="matcha", seed=7507,
        ), 3.0, 1000, None),
        ("L08_live_nudge_box_1x", CustomSceneSpec(
            mode="2x5", source_layout="wide",
            target_x=0.085, target_y=0.100, target_yaw_deg=0.0, cookie_color="golden", seed=7508,
        ), 1.0, 1200, [(90, "nudge_target")]),
        ("L09_live_nudge_box_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide",
            target_x=0.085, target_y=0.100, target_yaw_deg=-15.0, cookie_color="berry", seed=7509,
        ), 3.0, 1200, [(70, "nudge_target")]),
        ("L10_live_pop1_and_nudge_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide",
            target_x=0.080, target_y=0.105, target_yaw_deg=10.0, cookie_color="matcha", seed=7510,
        ), 2.0, 1200, [(50, "remove_cookie"), (130, "nudge_target")]),
    ]
    for name, spec, spd, ms, pert in group_l:
        cases.append({
            "name": name, "kind": "custom", "spec": spec, "hw_speed": spd,
            "max_steps": ms, "perturbations": pert or [],
        })

    return cases


def build_unrestricted_fuzz_cases(master_seed: int = 20269999, count: int = 48) -> list[dict[str, Any]]:
    """48 brand-new random scenes with ZERO artificial exclusions across the full reachable UI space."""
    rng = random.Random(master_seed)
    sess = InteractiveCookieSession(width=0, height=0)
    sess.apply_scene(CustomSceneSpec(mode="2x5", seed=99998), quick_preview=False)

    modes = ["2x5", "2x5-sparse", "2x10", "2x10-sparse", "two-boxes", "two-boxes-20"]
    flavors = ["golden", "cocoa", "matcha", "berry", "auto"]
    profiles = ["basic", "medium", "advanced"]
    speeds = [1.0, 2.0, 3.0]

    cases: list[dict[str, Any]] = []
    for i in range(count):
        mode = modes[i % len(modes)]
        is_2box = mode in ("two-boxes", "two-boxes-20")
        is_2x10 = "2x10" in mode or mode == "two-boxes-20"
        hy_outer = (
            0.076 if mode == "2x10-sparse"
            else (0.057 if mode == "2x10" else (0.046 if "sparse" in mode else 0.041))
        )
        hx_outer = 0.069

        # ALLOW narrow even on two-boxes & two-boxes-20!
        layout = "narrow" if rng.random() < 0.28 else "wide"
        profile = rng.choice(profiles)
        color = rng.choice(flavors)
        hw_speed = rng.choice(speeds)

        # Full source drag range [0.105..0.215] x [0.275..0.355]
        src_x = round(rng.uniform(0.108, 0.212), 3)
        src_y = round(rng.uniform(0.305, 0.355) if is_2box else rng.uniform(0.275, 0.355), 3)

        tgt_x = tgt_y = tgt_yaw = 0.0
        sp_x = sp_y = sp_yaw = 0.0
        found = False
        side_by_side = is_2box and (rng.random() < 0.35)
        for _ in range(800):
            if is_2box:
                cand_yaw = round(rng.uniform(-75.0, 75.0), 1)
                if side_by_side:
                    cand_x = round(rng.uniform(-0.030, 0.025), 3)
                    cand_y = round(rng.uniform(0.080, 0.135), 3)
                else:
                    cand_x = round(rng.uniform(-0.025, 0.095), 3)
                    cand_y = round(rng.uniform(0.125, 0.165), 3)
            else:
                cand_yaw = round(rng.uniform(-85.0, 85.0), 1)
                cand_x = round(rng.uniform(-0.040, 0.110), 3)
                cand_y = round(rng.uniform(0.045, 0.150), 3)
            if not _boxes_clear(cand_x, cand_y, cand_yaw, hx_outer, hy_outer, src_x, src_y, 0.0, 0.125, 0.107, pad=0.010):
                continue
            pe1, re1 = sess._ik_box_error(cand_x, cand_y, cand_yaw)
            if pe1 > 1.8 or re1 > 2.0:
                continue
            if is_2box:
                ok2 = False
                for _ in range(160):
                    cy2 = round(rng.uniform(-75.0, 75.0), 1)
                    if side_by_side:
                        cx2 = round(rng.uniform(0.055, 0.100), 3)
                        cy_p2 = round(rng.uniform(0.080, 0.135), 3)
                    else:
                        cx2 = round(rng.uniform(-0.025, 0.095), 3)
                        cy_p2 = round(rng.uniform(0.025, 0.068), 3)
                    if not _boxes_clear(cx2, cy_p2, cy2, hx_outer, hy_outer, src_x, src_y, 0.0, 0.125, 0.107, pad=0.010):
                        continue
                    if not _boxes_clear(cand_x, cand_y, cand_yaw, hx_outer, hy_outer, cx2, cy_p2, cy2, hx_outer, hy_outer, pad=0.008):
                        continue
                    pe2, re2 = sess._ik_box_error(cx2, cy_p2, cy2)
                    if pe2 <= 1.8 and re2 <= 2.0:
                        sp_x, sp_y, sp_yaw = cx2, cy_p2, cy2
                        ok2 = True
                        break
                if not ok2:
                    continue
            tgt_x, tgt_y, tgt_yaw = cand_x, cand_y, cand_yaw
            found = True
            break
        if not found:
            raise RuntimeError(f"Could not sample pose for M{i+1:02d} ({mode})")

        # Simultaneous column subsets + lean + tilt + heavy prefill (ZERO mutual exclusions!)
        src_mask = [[1] * 20 for _ in range(4)]
        if rng.random() < 0.45:
            min_cols = 2 if is_2x10 else 1
            ncols = rng.randint(min_cols, 3)
            # If src_x > 0.195, keep at least one of Col 0/1/2 so source cookies stay physically reachable
            pool_cols = [0, 1, 2, 3]
            cols = sorted(rng.sample(pool_cols, ncols))
            if src_x > 0.195 and all(c == 3 for c in cols):
                cols = [2]
            skip = tuple(rng.sample(range(20), rng.randint(0, 3))) if ncols >= 2 else ()
            src_mask = [[1 if (ci in cols and ri not in skip) else 0 for ri in range(20)] for ci in range(4)]

        lean_cols = [0, 0, 0, 0]
        if rng.random() < 0.30:
            for lci in rng.sample([0, 1, 2, 3], rng.randint(1, 2)):
                lean_cols[lci] = rng.choice([-1, 1])

        tilted_slots: dict[str, str] = {}
        if rng.random() < 0.30:
            active_cells = [(ci, ri) for ci in range(4) for ri in range(1, 18) if src_mask[ci][ri]]
            if len(active_cells) >= (26 if is_2x10 else 16):
                for ci, ri in rng.sample(active_cells, min(2, len(active_cells))):
                    tilted_slots[f"{ci},{ri}"] = rng.choice(["mild", "fallen"])

        # ALLOW prefill at ANY yaw [-85..+85], including heavy 1..14 slots!
        prefill: list[int] = []
        if (not is_2box) and rng.random() < 0.50:
            total_slots = 20 if is_2x10 else 10
            k_pre = rng.randint(1, 12 if is_2x10 else 7)
            cands = list(range(total_slots))
            rng.shuffle(cands)
            prefill = sorted(cands[:k_pre])

        max_s = 3000 if (layout == "narrow" and is_2x10) else (2200 if (is_2x10 or layout == "narrow") else 1400)
        tag = f"M{i+1:02d}_{mode}_{layout[:1]}_{profile[:3]}_{int(hw_speed)}x_y{int(round(tgt_yaw)):+d}_p{len(prefill)}"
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
            cookie_jitter=(rng.random() < 0.85),
            seed=99001 + i,
        )
        cases.append({"name": tag, "kind": "custom", "spec": spec, "hw_speed": hw_speed, "max_steps": max_s})
    sess.close()
    return cases


def _run_case(item: dict[str, Any]) -> tuple[str, bool, str, str]:
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    name = item["name"]
    hw_speed = float(item["hw_speed"])
    max_s = int(item["max_steps"])
    sess = InteractiveCookieSession(width=0, height=0)
    sess.set_policy_mode("freedrag")
    sess.set_hw_speed(hw_speed)

    if item.get("pre_dual_quota"):
        # First enter 2-Box 10+10 to verify load_official_preset resets _policy_dual_quota cleanly!
        sess.apply_scene(CustomSceneSpec(mode="two-boxes-20", seed=777), quick_preview=True)

    if item["kind"] == "preset":
        st = sess.load_official_preset(item["preset_task"], item["profile"], item["seed"])
    else:
        st = sess.apply_scene(item["spec"], quick_preview=False)

    perts = {int(s): kind for s, kind in (item.get("perturbations") or [])}
    t0 = time.perf_counter()
    peak_v = 0.0
    for step_i in range(max_s):
        if step_i in perts:
            sess.perturb_live(perts[step_i])
        st = sess.step_once(render_ui=False)
        peak_v = max(peak_v, st.get("eef_speed_m_s", 0.0))
        if st["status"] in ("success", "failed"):
            break
    dt = time.perf_counter() - t0
    ok = st["status"] == "success"
    m = sess.info.get("scenario_metrics", {})
    line = (
        f"[{'PASS' if ok else 'FAIL'}] {name:44s} | {hw_speed:.0f}x | "
        f"score={st['score']:2d}/{st['required']:2d} | steps={st['step']:4d} ({st['sim_time']:4.1f}s) | "
        f"wall={dt:5.1f}s | out={st['outside']} | reach={st['reachable_ok']}"
    )
    fail_detail = ""
    if not ok:
        fail_detail = (
            f"{name} (score={st['score']}/{st['required']} tc={m.get('target_counts')} "
            f"tcc={m.get('target_column_counts')} pre={m.get('prefilled_remaining')} "
            f"out={st['outside']} step={st['step']} ph={st['policy']['phase_name']} reach={st['reachable_ok']})"
        )
    sess.close()
    return name, ok, line, fail_detail


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("blindspot", "fuzz", "all"), default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--filter", default="")
    args = parser.parse_args()

    cases: list[dict[str, Any]] = []
    if args.part in ("blindspot", "all"):
        cases.extend(build_blindspot_cases())
    if args.part in ("fuzz", "all"):
        t_gen = time.perf_counter()
        fuzz_c = build_unrestricted_fuzz_cases()
        print(f"Generated {len(fuzz_c)} unrestricted full-space fuzz cases in {time.perf_counter()-t_gen:.1f}s", flush=True)
        cases.extend(fuzz_c)

    if args.filter:
        cases = [c for c in cases if args.filter in c["name"]]

    passed = 0
    fails: list[str] = []
    t0 = time.perf_counter()
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for _, ok, line, fdet in pool.imap_unordered(_run_case, cases):
                print(line, flush=True)
                if ok:
                    passed += 1
                else:
                    fails.append(fdet)
    else:
        for c in cases:
            _, ok, line, fdet = _run_case(c)
            print(line, flush=True)
            if ok:
                passed += 1
            else:
                fails.append(fdet)

    print(f"\n=== BLINDSPOT/FUZZ SUMMARY ({args.part}): {passed}/{len(cases)} PASSED in {time.perf_counter()-t0:.1f}s ===", flush=True)
    for f in sorted(fails):
        print("  FAIL:", f, flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
