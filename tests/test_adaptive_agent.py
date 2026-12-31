"""Fault history, observation checks and a deterministic episode clock."""
import unittest

import numpy as np

from demo.episode_budget import EpisodeBudget
from demo.execution_feedback import compare_inventory, inventory_snapshot
from demo.plugin_catalog import describe, focused_plan
from demo.plugin_spec import STAGES


class AdaptiveTests(unittest.TestCase):
    def test_score_scope_is_distinct_from_container_capacity(self):
        self.assertEqual(describe("目标 12/12")["score_request"],
                         dict(requested=12, maximum=12, scope="whole_task"))
        self.assertEqual(describe("per box goal 3/4")["score_request"]["scope"], "per_container")
        self.assertIsNone(describe("3/4 inch")["score_request"])
        self.assertEqual(describe("每盒若干，整局目标 12/12")["score_request"]["scope"], "whole_task")

    def test_unindexed_requirement_and_cumulative_faults(self):
        unknown = describe("replace all fixtures", "target")
        self.assertEqual(set(unknown["review"]), set(STAGES))
        original = describe("source tray", "material")
        later = describe("source tray", "placement not confirmed", previous=original)
        self.assertEqual(original["id"], later["id"])
        self.assertIn("object_geometry", later["inferred"])
        self.assertIn("release", later["inferred"])
        plan = focused_plan(later, "motion", ["inventory", "verification"])
        self.assertIn("inventory", plan["edit_candidates"])
        self.assertIn("geometry", plan["impact"])
        self.assertFalse(plan["impact"]["geometry"]["recorded"])
        self.assertTrue(plan["impact"]["verification"]["recorded"])
        self.assertTrue(all(v["check"] for v in plan["impact"].values()))

    def test_budget_uses_actual_time_and_measured_control(self):
        now = [37.]
        budget = EpisodeBudget(300, lambda: now[0])
        budget.begin(0.)
        first = budget.allocation(first_view=True)
        self.assertEqual(first["remaining_s"], 263.)
        self.assertLess(first["allowance_s"], 150.)
        now[0] += 110
        budget.phase_change(1, 110)
        now[0] += 55
        budget.phase_change(12, 125)
        second = budget.allocation()
        self.assertEqual(second["cycle_s"], 40.)
        self.assertGreater(second["allowance_s"], 40.)
        self.assertLessEqual(budget.allocation(background=True, preview=True)["allowance_s"], 60.)
        self.assertLessEqual(second["execution_reserve_s"] + second["allowance_s"], 98.)
        now[0] = 270
        budget.begin()  # Resetting the controller must not renew the budget.
        self.assertEqual(budget.allocation()["allowance_s"], 0)
        now[0] += 31
        self.assertEqual(budget.remaining(), 0.)

    def test_same_total_different_slots(self):
        counts = [{"occupied": 2}, {"occupied": 2}]
        views = [inventory_snapshot({"source_occupancy": np.array(mask)})
                 for mask in ([1, 1, 0, 0], [0, 0, 1, 1])]
        with self.assertRaisesRegex(ValueError, "slots disagree"):
            compare_inventory(views, counts)
        with self.assertRaisesRegex(ValueError, "counts"):
            compare_inventory([None, None], [{"occupied": 4}, {"occupied": 9}])

    def test_deadline_is_measured_against_pending_work_not_a_score(self):
        now = [0.]
        clock = EpisodeBudget(115, lambda: now[0])
        clock.begin()
        self.assertNotIn("deadline_risk", clock.forecast(13, 4))
        clock.phase_change(1, 0)
        now[0] += 25
        clock.phase_change(12, 0)
        report = clock.forecast(13, 4)
        self.assertEqual(report["cycles_at_current_batch"], 4)
        self.assertEqual(report["projected_travel_s"], 100)
        self.assertTrue(report["deadline_risk"])
        self.assertFalse(clock.forecast(12, 4)["deadline_risk"])
        self.assertEqual(clock.forecast(13, 0), {})

    def test_stable_stock_can_still_contradict_wrist(self):
        fields = {"source_occupancy": np.ones(4), "source_wrist_empty": np.array([1, 0, 0, 0])}
        views = [inventory_snapshot(fields)] * 2
        with self.assertRaisesRegex(ValueError, "empty wrist"):
            compare_inventory(views, [{"occupied": 4}] * 2)
        self.assertEqual(inventory_snapshot(fields, np.array([0, 1, 1, 1]))["wrist_empty_conflicts"], [])
