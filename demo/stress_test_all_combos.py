"""Comprehensive combinatorial stress-test suite for A3 Live Robotics Studio.

Tests arbitrary combinations of:
- Non-contiguous scattered target prefills (gaps below, between, and above prefilled cookies)
- Dragged source & target boxes + continuous yaw [-75, +75] deg
- Wide & narrow source layouts + missing outer/inner columns + gaps + lean + tilted/fallen
- All 4 cookie flavors + basic/medium/advanced domain randomization
- All 6 task modes: 2x5, 2x5-sparse, 2x10, 2x10-sparse, two-boxes (5+5), two-boxes-20 (10+10)
- All 3 hardware speed tiers: 1x Official, 2x Turbo, 3x Industrial (cookie physics 100% official)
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


def _make_sparse_mask(counts: list[int], starts: list[int]) -> list[list[int]]:
    mask = [[0] * 20 for _ in range(4)]
    for ci, (cnt, st) in enumerate(zip(counts, starts, strict=True)):
        for r in range(st, st + cnt):
            mask[ci][r] = 1
    return mask


def build_cases() -> list[tuple[str, CustomSceneSpec, float, int]]:
    full = [[1] * 20 for _ in range(4)]
    no_c1 = [[0] * 20, [1] * 20, [1] * 20, [1] * 20]
    no_c12 = [[0] * 20, [0] * 20, [1] * 20, [1] * 20]
    only_c4 = [[0] * 20, [0] * 20, [0] * 20, [1] * 20]
    gaps = [[0 if (r < 3 or 8 <= r <= 10) else 1 for r in range(20)] for _ in range(4)]
    sparse10 = _make_sparse_mask([1, 2, 3, 4], [4, 7, 10, 3])

    return [
        # 1. Scattered non-contiguous prefills (below, middle, top)
        (
            "scattered_user_S0_S3_S6_1x",
            CustomSceneSpec(
                mode="2x5-sparse", source_layout="wide",
                source_x=0.165, source_y=0.315,
                target_x=0.090, target_y=0.045, target_yaw_deg=0.0,
                target_prefill=[0, 3, 6], cookie_color="cocoa", seed=100001,
            ),
            1.0, 900,
        ),
        (
            "scattered_user_S0_S3_S6_3x",
            CustomSceneSpec(
                mode="2x5-sparse", source_layout="wide",
                source_x=0.165, source_y=0.315,
                target_x=0.090, target_y=0.045, target_yaw_deg=0.0,
                target_prefill=[0, 3, 6], cookie_color="cocoa", seed=100001,
            ),
            3.0, 600,
        ),
        (
            "scattered_top_prefill_rot_-30_2x",
            CustomSceneSpec(
                mode="2x5-sparse", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.045, target_y=0.095, target_yaw_deg=-30.0,
                target_prefill=[4, 5, 8, 9], cookie_color="golden", seed=202,
            ),
            2.0, 800,
        ),
        (
            "scattered_tight_2x5_S0_S4_S7_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.080, target_y=0.110, target_yaw_deg=15.0,
                target_prefill=[0, 4, 7], cookie_color="berry", seed=303,
            ),
            2.0, 900,
        ),
        (
            "scattered_2x10_sparse_6pre_2x",
            CustomSceneSpec(
                mode="2x10-sparse", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.085, target_y=0.095, target_yaw_deg=0.0,
                target_prefill=[0, 6, 12, 3, 11, 17], cookie_color="matcha", seed=404,
            ),
            2.0, 1800,
        ),
        # 2. Missing outer columns + shifted source + close-in rotated target
        (
            "case1_hard_noC1_close_-21_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.109, source_y=0.316,
                target_x=-0.016, target_y=0.135, target_yaw_deg=-21.0,
                source_mask=no_c1, cookie_color="matcha", seed=100001,
            ),
            2.0, 700,
        ),
        (
            "noC1_noC2_steep_cols_only_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.135, source_y=0.315,
                target_x=0.075, target_y=0.100, target_yaw_deg=0.0,
                source_mask=no_c12, cookie_color="golden", seed=505,
            ),
            2.0, 700,
        ),
        (
            "narrow_layout_gaps_dragged_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="narrow",
                source_x=0.155, source_y=0.305,
                target_x=0.085, target_y=0.105, target_yaw_deg=-12.0,
                source_mask=gaps, cookie_color="cocoa", seed=606,
            ),
            2.0, 1600,
        ),
        # 3. Lean columns & tilted/fallen cookies & sparse exact 10
        (
            "lean_C1_C2_rotated_+25_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.055, target_y=0.100, target_yaw_deg=25.0,
                source_mask=full, lean_cols=[1, -1, 0, 0], cookie_color="golden", seed=707,
            ),
            2.0, 800,
        ),
        (
            "tilted_and_fallen_custom_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.095, target_y=0.100, target_yaw_deg=0.0,
                source_mask=full,
                tilted_slots={"0,3": "mild", "1,8": "fallen", "2,5": "mild"},
                cookie_color="matcha", seed=808,
            ),
            2.0, 800,
        ),
        (
            "sparse10_4cols_rot_-45_2x",
            CustomSceneSpec(
                mode="2x5-sparse", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.035, target_y=0.110, target_yaw_deg=-45.0,
                source_mask=sparse10, cookie_color="berry", seed=909,
            ),
            2.0, 1200,
        ),
        # 4. Steep +/-75 deg rotations + medium/advanced DR
        (
            "steep_rot_+75_medium_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.010, target_y=0.105, target_yaw_deg=75.0,
                profile="medium", cookie_color="berry", seed=1010,
            ),
            2.0, 700,
        ),
        (
            "steep_rot_-75_advanced_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.050, target_y=0.105, target_yaw_deg=-75.0,
                profile="advanced", cookie_color="auto", seed=1111,
            ),
            2.0, 800,
        ),
        # 5. 2x10 tight & 2-Box (5+5 & 10+10) & 3x Industrial Turbo speed checks
        (
            "2x10_tight_drag_rot_-15_3x",
            CustomSceneSpec(
                mode="2x10", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.080, target_y=0.105, target_yaw_deg=-15.0,
                cookie_color="matcha", seed=1212,
            ),
            3.0, 1200,
        ),
        (
            "two_boxes_5+5_both_rotated_3x",
            CustomSceneSpec(
                mode="two-boxes", source_layout="wide",
                source_x=0.165, source_y=0.315,
                target_x=0.015, target_y=0.140, target_yaw_deg=26.0,
                spare_x=0.070, spare_y=0.048, spare_yaw_deg=-12.0,
                cookie_color="matcha", seed=1313,
            ),
            3.0, 800,
        ),
        (
            "two_boxes_10+10_full20_3x",
            CustomSceneSpec(
                mode="two-boxes-20", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.095, target_y=0.140, target_yaw_deg=0.0,
                spare_x=0.070, spare_y=0.045, spare_yaw_deg=0.0,
                cookie_color="golden", seed=1414,
            ),
            3.0, 1400,
        ),
        # 6. Extreme adversarial edge cases (checkerboard, top-only tight, isolated C4)
        (
            "checkerboard_S0_1_4_5_8_9_2x",
            CustomSceneSpec(
                mode="2x5-sparse", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.075, target_y=0.095, target_yaw_deg=10.0,
                target_prefill=[0, 1, 4, 5, 8, 9], cookie_color="golden", seed=777,
            ),
            2.0, 900,
        ),
        (
            "top_row_only_S8_S9_tight_3x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.155, source_y=0.315,
                target_x=0.085, target_y=0.105, target_yaw_deg=-15.0,
                target_prefill=[8, 9], cookie_color="cocoa", seed=888,
            ),
            3.0, 700,
        ),
        (
            "only_C4_col_isolated_rot_-35_2x",
            CustomSceneSpec(
                mode="2x5", source_layout="wide",
                source_x=0.130, source_y=0.315,
                target_x=0.045, target_y=0.100, target_yaw_deg=-35.0,
                source_mask=only_c4, cookie_color="berry", seed=999,
            ),
            2.0, 700,
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", default="", help="Substring filter for case names")
    args = parser.parse_args()

    cases = build_cases()
    if args.filter:
        cases = [c for c in cases if args.filter in c[0]]

    sess = InteractiveCookieSession(width=320, height=240)
    sess.set_policy_mode("freedrag")

    passed = 0
    failed_list: list[str] = []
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
            failed_list.append(f"{name} ({st['score']}/{st['required']} @ step {st['step']}, ph={st['policy']['phase_name']})")
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name:34s} | {hw_speed:.0f}x | "
            f"score={st['score']:2d}/{st['required']:2d} | steps={st['step']:4d} (sim={st['sim_time']:4.1f}s) | "
            f"wall={dt:5.1f}s | peak_v={peak_v:.2f}m/s | out={st['outside']} | "
            f"reach={st['reachable_ok']}",
            flush=True,
        )

    sess.close()
    print(f"\n=== SUMMARY: {passed}/{len(cases)} PASSED ===", flush=True)
    if failed_list:
        print("FAILED:", failed_list, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
