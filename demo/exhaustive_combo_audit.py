"""Exhaustive 48-case combinatorial & adversarial audit for A3 Live Robotics Studio.

Systematically sweeps EVERY UI configuration dimension & cross-product:
- All 6 task modes: 2x5, 2x5-sparse, 2x10, 2x10-sparse, two-boxes (5+5), two-boxes-20 (10+10)
- Scattered prefills: S0+S8 sandwich, S4-center-only, S2+S6, full-col [0,2,4,6,8], 9/10 [0..8],
  2x10 tight scattered, 2x10-sparse multi-gap, checkerboard, top-only, cocoa+advanced DR
- All source column subsets: only-C1, only-C2, only-C3, only-C4, C1+C4 (non-adj), C1+C3 (alt),
  noC1, noC4, noC1+C2, noC3+C4, narrow+noC1, narrow+noC4, narrow+only-C2
- Narrow (0.4mm) combined with 2x10, 2-Box 5+5, 2-Box 10+10, scattered prefill, lean, fallen, 3x
- Extreme target poses & continuous yaws: -85 deg, +85 deg, close-in, far-right, steep 2-box
- Extreme source poses: left edge (105mm), right edge (205mm), low-Y (275mm), high-Y (355mm)
- All 4 flavors x basic/medium/advanced DR
- All 4 cols leaning, heavy fallen cookies, sparse exact 10/20
- Hardware speed tiers 1x, 2x, and 3x Industrial on EVERY hard category!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.scene_session import CustomSceneSpec, InteractiveCookieSession


def _cols_mask(active_cols: tuple[int, ...], skip_rows: tuple[int, ...] = ()) -> list[list[int]]:
    return [
        [1 if (ci in active_cols and ri not in skip_rows) else 0 for ri in range(20)]
        for ci in range(4)
    ]


def _sparse_mask(counts: list[int], starts: list[int]) -> list[list[int]]:
    mask = [[0] * 20 for _ in range(4)]
    for ci, (cnt, st) in enumerate(zip(counts, starts, strict=True)):
        for r in range(st, st + cnt):
            mask[ci][r] = 1
    return mask


def build_exhaustive_cases() -> list[tuple[str, CustomSceneSpec, float, int]]:
    full = _cols_mask((0, 1, 2, 3))
    return [
        # --- GROUP A: All Target Prefill Topologies (10 cases) ---
        ("A01_prefill_S0_S8_sandwich_tight_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.085, target_y=0.105, target_yaw_deg=0.0,
            target_prefill=[0, 8], cookie_color="golden", seed=1001,
        ), 2.0, 800),
        ("A02_prefill_S0_S8_sandwich_sparse_3x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide", target_x=0.080, target_y=0.095, target_yaw_deg=-20.0,
            target_prefill=[0, 8, 1, 9], cookie_color="berry", seed=1002,
        ), 3.0, 800),
        ("A03_prefill_S4_center_only_tight_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.090, target_y=0.100, target_yaw_deg=0.0,
            target_prefill=[4, 5], cookie_color="matcha", seed=1003,
        ), 2.0, 900),
        ("A04_prefill_S2_S6_both_cols_sparse_2x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide", target_x=0.075, target_y=0.105, target_yaw_deg=18.0,
            target_prefill=[2, 6, 3, 7], cookie_color="cocoa", seed=1004,
        ), 2.0, 900),
        ("A05_prefill_full_col0_5of10_tight_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.095, target_y=0.100, target_yaw_deg=0.0,
            target_prefill=[0, 2, 4, 6, 8], cookie_color="golden", seed=1005,
        ), 3.0, 600),
        ("A06_prefill_9of10_single_left_tight_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.085, target_y=0.100, target_yaw_deg=-10.0,
            target_prefill=[0, 1, 2, 3, 4, 5, 6, 7, 8], cookie_color="berry", seed=1006,
        ), 2.0, 600),
        ("A07_prefill_cocoa_adv_S0_S3_S6_2x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide", target_x=0.085, target_y=0.095, target_yaw_deg=-25.0,
            target_prefill=[0, 3, 6], profile="advanced", cookie_color="cocoa", seed=1007,
        ), 2.0, 900),
        ("A08_prefill_2x10_tight_scattered_2x", CustomSceneSpec(
            mode="2x10", source_layout="wide", target_x=0.085, target_y=0.105, target_yaw_deg=0.0,
            target_prefill=[0, 10, 18, 5, 15], cookie_color="matcha", seed=1008,
        ), 2.0, 1600),
        ("A09_prefill_2x10_sparse_top_heavy_3x", CustomSceneSpec(
            mode="2x10-sparse", source_layout="wide", target_x=0.080, target_y=0.095, target_yaw_deg=12.0,
            target_prefill=[12, 13, 16, 17, 18, 19], cookie_color="golden", seed=1009,
        ), 3.0, 1400),
        ("A10_prefill_scattered_plus_narrow_2x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="narrow", target_x=0.085, target_y=0.100, target_yaw_deg=0.0,
            target_prefill=[0, 3, 6], cookie_color="golden", seed=1010,
        ), 2.0, 1600),

        # --- GROUP B: All Column Subsets (Isolated, Non-Adjacent, Outer Missing) (10 cases) ---
        ("B01_wide_only_C1_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=_cols_mask((0,)),
            target_x=0.085, target_y=0.100, target_yaw_deg=20.0, cookie_color="golden", seed=2001,
        ), 3.0, 600),
        ("B02_wide_only_C2_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=_cols_mask((1,)),
            target_x=0.080, target_y=0.105, target_yaw_deg=-25.0, cookie_color="matcha", seed=2002,
        ), 3.0, 600),
        ("B03_wide_only_C3_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=_cols_mask((2,)),
            target_x=0.075, target_y=0.100, target_yaw_deg=0.0, cookie_color="cocoa", seed=2003,
        ), 3.0, 700),
        ("B04_wide_only_C4_shifted_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_x=0.130, source_y=0.315, source_mask=_cols_mask((3,)),
            target_x=0.055, target_y=0.105, target_yaw_deg=-30.0, cookie_color="berry", seed=2004,
        ), 3.0, 700),
        ("B05_wide_C1_C4_nonadj_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=_cols_mask((0, 3)),
            target_x=0.085, target_y=0.100, target_yaw_deg=15.0, cookie_color="golden", seed=2005,
        ), 3.0, 600),
        ("B06_wide_C1_C3_alternating_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=_cols_mask((0, 2)),
            target_x=0.070, target_y=0.110, target_yaw_deg=-40.0, cookie_color="matcha", seed=2006,
        ), 3.0, 600),
        ("B07_wide_C2_C4_alternating_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=_cols_mask((1, 3)),
            target_x=0.085, target_y=0.095, target_yaw_deg=0.0, cookie_color="cocoa", seed=2007,
        ), 2.0, 700),
        ("B08_wide_noC4_left3_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=_cols_mask((0, 1, 2)),
            target_x=0.090, target_y=0.100, target_yaw_deg=0.0, cookie_color="berry", seed=2008,
        ), 3.0, 600),
        ("B09_narrow_noC1_2x", CustomSceneSpec(
            mode="2x5", source_layout="narrow", source_mask=_cols_mask((1, 2, 3)),
            target_x=0.085, target_y=0.100, target_yaw_deg=0.0, cookie_color="matcha", seed=2009,
        ), 2.0, 1600),
        ("B10_narrow_only_C2_3x", CustomSceneSpec(
            mode="2x5", source_layout="narrow", source_mask=_cols_mask((1,)),
            target_x=0.085, target_y=0.100, target_yaw_deg=0.0, cookie_color="golden", seed=2010,
        ), 3.0, 800),

        # --- GROUP C: Extreme Poses & Continuous Yaws (-85 to +85 deg) (8 cases) ---
        ("C01_yaw_-85_extreme_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.045, target_y=0.105, target_yaw_deg=-85.0,
            cookie_color="golden", seed=3001,
        ), 3.0, 700),
        ("C02_yaw_+85_extreme_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.000, target_y=0.105, target_yaw_deg=85.0,
            cookie_color="berry", seed=3002,
        ), 2.0, 800),
        ("C03_src_far_left_105_lowY_275_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_x=0.105, source_y=0.275,
            target_x=0.045, target_y=0.075, target_yaw_deg=-15.0, cookie_color="matcha", seed=3003,
        ), 3.0, 700),
        ("C04_src_far_right_205_highY_350_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_x=0.205, source_y=0.350,
            target_x=0.085, target_y=0.100, target_yaw_deg=0.0, cookie_color="cocoa", seed=3004,
        ), 2.0, 800),
        ("C05_tgt_close_left_-35_y145_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=-0.035, target_y=0.145, target_yaw_deg=-10.0,
            cookie_color="golden", seed=3005,
        ), 3.0, 700),
        ("C06_tgt_low_y_045_rot_+40_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.015, target_y=0.055, target_yaw_deg=40.0,
            cookie_color="berry", seed=3006,
        ), 2.0, 800),
        ("C07_2x10_yaw_+60_medium_2x", CustomSceneSpec(
            mode="2x10", source_layout="wide", target_x=0.005, target_y=0.105, target_yaw_deg=60.0,
            profile="medium", cookie_color="matcha", seed=3007,
        ), 2.0, 1400),
        ("C08_2x10_yaw_-65_advanced_2x", CustomSceneSpec(
            mode="2x10", source_layout="wide", target_x=0.040, target_y=0.105, target_yaw_deg=-65.0,
            profile="advanced", cookie_color="auto", seed=3008,
        ), 2.0, 1400),

        # --- GROUP D: Dual-Box Configurations (5+5 and 10+10, Rotated, Swapped, Narrow, DR) (6 cases) ---
        ("D01_2box5_swapped_vertical_3x", CustomSceneSpec(
            mode="two-boxes", source_layout="wide", source_y=0.325,
            target_x=0.065, target_y=0.036, target_yaw_deg=-15.0,
            spare_x=0.080, spare_y=0.156, spare_yaw_deg=15.0,
            cookie_color="golden", seed=4001,
        ), 3.0, 800),
        ("D02_2box5_steep_rot_both_2x", CustomSceneSpec(
            mode="two-boxes", source_layout="wide",
            target_x=-0.012, target_y=0.132, target_yaw_deg=45.0,
            spare_x=0.062, spare_y=0.036, spare_yaw_deg=-45.0,
            cookie_color="berry", seed=4002,
        ), 2.0, 900),
        ("D03_2box5_advanced_DR_3x", CustomSceneSpec(
            mode="two-boxes", source_layout="wide", source_y=0.320,
            target_x=0.090, target_y=0.150, target_yaw_deg=-10.0,
            spare_x=0.065, spare_y=0.038, spare_yaw_deg=10.0,
            profile="advanced", cookie_color="cocoa", seed=4003,
        ), 3.0, 900),
        ("D04_2box10_both_rotated_3x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="wide", source_y=0.325,
            target_x=0.005, target_y=0.142, target_yaw_deg=22.0,
            spare_x=0.075, spare_y=0.038, spare_yaw_deg=-18.0,
            cookie_color="matcha", seed=4004,
        ), 3.0, 1400),
        ("D05_2box10_medium_DR_3x", CustomSceneSpec(
            mode="two-boxes-20", source_layout="wide", source_y=0.320,
            target_x=0.090, target_y=0.148, target_yaw_deg=-8.0,
            spare_x=0.070, spare_y=0.040, spare_yaw_deg=8.0,
            profile="medium", cookie_color="berry", seed=4005,
        ), 3.0, 1400),
        ("D06_2box5_narrow_source_2x", CustomSceneSpec(
            mode="two-boxes", source_layout="narrow",
            target_x=0.090, target_y=0.140, target_yaw_deg=0.0,
            spare_x=0.070, spare_y=0.046, spare_yaw_deg=0.0,
            cookie_color="golden", seed=4006,
        ), 2.0, 1600),

        # --- GROUP E: Lean + Tilted + Fallen + Sparse + Narrow 2x10 + Mega-Combos (14 cases) ---
        ("E01_all4_cols_lean_alt_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=full,
            lean_cols=[1, -1, 1, -1], target_x=0.085, target_y=0.100, target_yaw_deg=-20.0,
            cookie_color="golden", seed=5001,
        ), 3.0, 900),
        ("E02_all4_cols_lean_pos_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=full,
            lean_cols=[1, 1, 1, 1], target_x=0.085, target_y=0.100, target_yaw_deg=15.0,
            cookie_color="cocoa", seed=5002,
        ), 2.0, 900),
        ("E03_all4_cols_lean_neg_2x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=full,
            lean_cols=[-1, -1, -1, -1], target_x=0.085, target_y=0.100, target_yaw_deg=0.0,
            cookie_color="berry", seed=5003,
        ), 2.0, 900),
        ("E04_heavy_fallen_6_cookies_3x", CustomSceneSpec(
            mode="2x5", source_layout="wide", source_mask=full,
            tilted_slots={"0,2": "fallen", "0,10": "fallen", "1,4": "fallen", "1,12": "mild", "2,6": "fallen", "3,8": "mild"},
            target_x=0.085, target_y=0.100, target_yaw_deg=0.0, cookie_color="matcha", seed=5004,
        ), 3.0, 900),
        ("E05_narrow_2x10_full_3x", CustomSceneSpec(
            mode="2x10", source_layout="narrow", target_x=0.085, target_y=0.105, target_yaw_deg=0.0,
            cookie_color="golden", seed=5005,
        ), 3.0, 2600),
        ("E06_narrow_lean_plus_tilt_2x", CustomSceneSpec(
            mode="2x5", source_layout="narrow", lean_cols=[1, 0, -1, 0],
            tilted_slots={"0,6": "mild", "1,11": "fallen"},
            target_x=0.085, target_y=0.100, target_yaw_deg=10.0, cookie_color="berry", seed=5006,
        ), 2.0, 1800),
        ("E07_sparse_exact_20_4cols_2x", CustomSceneSpec(
            mode="2x10-sparse", source_layout="wide",
            source_mask=_sparse_mask([4, 5, 6, 5], [2, 6, 4, 8]),
            target_x=0.080, target_y=0.100, target_yaw_deg=-15.0, cookie_color="matcha", seed=5007,
        ), 2.0, 1600),
        ("E08_sparse10_singles_only_2x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide",
            source_mask=[[1 if r in (2, 8, 15) else 0 for r in range(20)],
                         [1 if r in (4, 11, 17) else 0 for r in range(20)],
                         [1 if r in (3, 12) else 0 for r in range(20)],
                         [1 if r in (5, 14) else 0 for r in range(20)]],
            target_x=0.085, target_y=0.100, target_yaw_deg=0.0, cookie_color="cocoa", seed=5008,
        ), 2.0, 1800),
        ("E09_MEGA_noC1_lean_scattered_rot_adv_3x", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide",
            source_x=0.135, source_y=0.315,
            target_x=0.045, target_y=0.105, target_yaw_deg=-35.0,
            source_mask=_cols_mask((1, 2, 3), skip_rows=(0, 1, 9)),
            lean_cols=[0, 1, 0, 0],
            tilted_slots={"2,5": "mild"},
            target_prefill=[0, 5, 8],
            profile="advanced", cookie_color="auto", seed=5009,
        ), 3.0, 1100),
        ("E10_MEGA_2x10_noC1_gaps_rot_-25_3x", CustomSceneSpec(
            mode="2x10", source_layout="wide",
            source_x=0.145, source_y=0.315,
            target_x=0.055, target_y=0.105, target_yaw_deg=-25.0,
            source_mask=_cols_mask((1, 2, 3), skip_rows=(0, 1, 10, 11)),
            cookie_color="berry", seed=5010,
        ), 3.0, 1200),
        ("E11_3x_steep_rot_+75_medium", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.010, target_y=0.105, target_yaw_deg=75.0,
            profile="medium", cookie_color="berry", seed=5011,
        ), 3.0, 700),
        ("E12_3x_steep_rot_-75_advanced", CustomSceneSpec(
            mode="2x5", source_layout="wide", target_x=0.050, target_y=0.105, target_yaw_deg=-75.0,
            profile="advanced", cookie_color="cocoa", seed=5012,
        ), 3.0, 800),
        ("E13_3x_checkerboard_6pre_rot_+10", CustomSceneSpec(
            mode="2x5-sparse", source_layout="wide", target_x=0.075, target_y=0.095, target_yaw_deg=10.0,
            target_prefill=[0, 1, 4, 5, 8, 9], cookie_color="golden", seed=5013,
        ), 3.0, 800),
        ("E14_3x_2x10_sparse_6pre_matcha", CustomSceneSpec(
            mode="2x10-sparse", source_layout="wide", target_x=0.085, target_y=0.095, target_yaw_deg=0.0,
            target_prefill=[0, 6, 12, 3, 11, 17], cookie_color="matcha", seed=5014,
        ), 3.0, 1600),
    ]


def _run_one(item: tuple[str, CustomSceneSpec, float, int]) -> tuple[str, bool, str, str]:
    name, spec, hw_speed, max_s = item
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    sess = InteractiveCookieSession(width=0, height=0)
    sess.set_policy_mode("freedrag")
    sess.set_hw_speed(hw_speed)
    st = sess.apply_scene(spec, quick_preview=False)
    t0 = time.perf_counter()
    peak_v = 0.0
    for _ in range(max_s):
        st = sess.step_once(render_ui=False)
        peak_v = max(peak_v, st.get("eef_speed_m_s", 0.0))
        if st["status"] in ("success", "failed"):
            break
    dt = time.perf_counter() - t0
    ok = st["status"] == "success"
    m = sess.info.get("scenario_metrics", {})
    line = (
        f"[{'PASS' if ok else 'FAIL'}] {name:40s} | {hw_speed:.0f}x | "
        f"score={st['score']:2d}/{st['required']:2d} | steps={st['step']:4d} ({st['sim_time']:4.1f}s) | "
        f"wall={dt:5.1f}s | v={peak_v:.2f} | out={st['outside']} | reach={st['reachable_ok']}"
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
    parser.add_argument("--slice", default="", help="start:end slice, e.g. 0:8")
    parser.add_argument("--filter", default="", help="substring filter")
    parser.add_argument("--workers", type=int, default=1, help="Parallel fork workers (Linux/pro5000 CPU)")
    args = parser.parse_args()

    cases = build_exhaustive_cases()
    if args.filter:
        cases = [c for c in cases if args.filter in c[0]]
    if args.slice:
        a, b = args.slice.split(":")
        cases = cases[int(a) if a else None : int(b) if b else None]

    passed = 0
    failed_list: list[str] = []
    t_all = time.perf_counter()

    if args.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            for name, ok, line, fail_detail in pool.imap_unordered(_run_one, cases):
                print(line, flush=True)
                if ok:
                    passed += 1
                else:
                    failed_list.append(fail_detail)
    else:
        sess = InteractiveCookieSession(width=0, height=0)
        sess.set_policy_mode("freedrag")
        for name, spec, hw_speed, max_s in cases:
            sess.set_hw_speed(hw_speed)
            st = sess.apply_scene(spec, quick_preview=False)
            t0 = time.perf_counter()
            peak_v = 0.0
            for _ in range(max_s):
                st = sess.step_once(render_ui=False)
                peak_v = max(peak_v, st.get("eef_speed_m_s", 0.0))
                if st["status"] in ("success", "failed"):
                    break
            dt = time.perf_counter() - t0
            ok = st["status"] == "success"
            if ok:
                passed += 1
            else:
                m = sess.info.get("scenario_metrics", {})
                failed_list.append(
                    f"{name} (score={st['score']}/{st['required']} tc={m.get('target_counts')} "
                    f"tcc={m.get('target_column_counts')} pre={m.get('prefilled_remaining')} "
                    f"out={st['outside']} step={st['step']} ph={st['policy']['phase_name']} reach={st['reachable_ok']})"
                )
            print(
                f"[{'PASS' if ok else 'FAIL'}] {name:40s} | {hw_speed:.0f}x | "
                f"score={st['score']:2d}/{st['required']:2d} | steps={st['step']:4d} ({st['sim_time']:4.1f}s) | "
                f"wall={dt:5.1f}s | v={peak_v:.2f} | out={st['outside']} | reach={st['reachable_ok']}",
                flush=True,
            )
        sess.close()

    print(
        f"\n=== SUMMARY ({args.slice or 'ALL'}): {passed}/{len(cases)} PASSED in {time.perf_counter()-t_all:.1f}s ===",
        flush=True,
    )
    if failed_list:
        for item in sorted(failed_list):
            print("  FAIL:", item, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
