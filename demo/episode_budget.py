"""Allocate coding time from a shared episode clock without slowing the control loop."""
from __future__ import annotations

import os
import math
import time


class EpisodeBudget:
    # Initial calibration may block. Later work overlaps motion, except at a
    # safe selection boundary when the existing plan is already invalid.
    minimum = 30.

    def __init__(self, seconds=None, clock=time.monotonic):
        self.clock = clock
        self.seconds = max(0., float(os.getenv("A3_AGENT_BUDGET_S", "300")
                                    if seconds is None else seconds))
        self.start = None
        self.travel = None
        self.cycle = None

    def begin(self, start=None):
        # A launcher can include its own startup via a monotonic timestamp.
        if self.start is None:
            self.start = self.clock() if start is None else start

    def remaining(self):
        return self.seconds if self.start is None else max(0., self.start + self.seconds - self.clock())

    def forecast(self, remaining_units, planned_units):
        """Estimate future work from controller observations, never from the evaluator."""
        if remaining_units < 0 or planned_units <= 0:
            return {}
        left = self.remaining()
        cycles = math.ceil(remaining_units / planned_units)
        report = dict(remaining_units=remaining_units, planned_units=planned_units,
                      cycles_at_current_batch=cycles, episode_remaining_s=round(left, 1))
        if self.cycle:
            # Travel through the start of verification, excluding any additional retries.
            report.update(measured_cycle_s=round(self.cycle, 2),
                          projected_travel_s=round(cycles * self.cycle, 2),
                          deadline_risk=cycles * self.cycle > left)
        return report

    def selection_wait(self, invalid):
        """At most one wasted trip, while reserving time to execute a replacement."""
        left = self.remaining()
        cycle = self.cycle or 48.
        reserve = max(15., cycle * 1.15)
        limit = min(55., cycle) if invalid else min(12., cycle * .3)
        return max(0., min(limit, left * .25, left - reserve))

    def phase_change(self, phase, coding_s):
        # Measure the actual time to carry a batch, excluding suspended control.
        if phase == 1:
            self.travel = self.clock() - coding_s
        elif phase == 12 and self.travel is not None:
            duration = self.clock() - coding_s - self.travel
            self.travel = None
            if duration > 0:
                self.cycle = duration if self.cycle is None else .5 * (self.cycle + duration)
        elif phase == 13:
            self.travel = None

    def allocation(self, *, first_view=False, background=False, preview=False,
                   focused=False, retry=False):
        self.begin()
        left = self.remaining()
        # Keep a measured execution window, even late in the episode. On the
        # initial view also leave a share for a second, evidence-driven repair.
        reserve = min(max(18., (self.cycle or 38.) * 1.2), max(18., left * .34))
        if background:
            # Keep a measured activation and execution window, while still
            # allowing a short revision late in the episode.
            reserve = min(max(12., (self.cycle or 35.) * .9), max(12., left * .30))
        available = max(0., left - reserve)
        if background and not preview:
            # The first compact edit must leave room for execution feedback and
            # a second turn. Longer, source-level repairs have a larger budget.
            cap = 90. if retry else (55. if focused else 105.)
            available = min(available, cap, max(25., available * (.65 if retry else .5)))
        if preview:
            available = min(60., available * .35)
        if first_view and available >= 2 * self.minimum:
            available *= .58
        return dict(remaining_s=round(left, 2), execution_reserve_s=round(reserve, 2),
                    cycle_s=round(self.cycle, 2) if self.cycle else None,
                    allowance_s=round(available, 2) if available >= (15. if background else self.minimum) else 0.)
