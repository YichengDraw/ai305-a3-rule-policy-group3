"""Compare the current transport with earlier attempts, using public signals only."""
from collections import deque
import math


class AttemptFeedback:
    def __init__(self):
        self.past = deque(maxlen=3)
        self.current = None
        self.last_phase = None

    def observe(self, phase, jaw, contacts, step, planned=None):
        if phase == 1 and self.last_phase != 1:
            if self.current:
                self.past.append(self.current)
            self.current = dict(start=step, planned=None, samples=0, bilateral=0, longest_loss=0,
                                loss=0, confirmed=False)
        self.last_phase = phase
        item = self.current
        if not item:
            return
        if planned is not None and phase <= 5 and math.isfinite(planned) and planned > 0:
            item["planned"] = float(planned)
        if 6 <= phase <= 9 and len(contacts) == 2 and math.isfinite(jaw):
            item["samples"] += 1
            if min(contacts) > .12:
                item["bilateral"] += 1
                item["loss"] = 0
                item.setdefault("lift_jaw", round(jaw, 4))
                item["last_loaded_jaw"] = round(jaw, 4)
            elif item["bilateral"]:
                item["loss"] += 1
                item["longest_loss"] = max(item["longest_loss"], item["loss"])
        elif phase >= 10 and len(contacts) == 2 and max(contacts) < .12:
            item.setdefault("contact_cleared", step)

    def release(self, evidence):
        if self.current:
            self.current["release"] = dict(evidence)

    def confirmed(self):
        if self.current:
            self.current["confirmed"] = True

    def diagnose(self, reason, workload):
        item = self.current or {}
        release = item.get("release", {})
        suspects = []
        prior = next((v for v in reversed(self.past) if v["confirmed"]), None)
        if reason == "inventory conflict":
            suspects.append("cross_view_stock")
        if prior and item.get("planned") and prior.get("planned"):
            if item["planned"] < prior["planned"] and workload.get("deadline_risk"):
                suspects.append("reduced_batch_under_deadline")
            if (item["planned"] == prior["planned"] and item.get("lift_jaw") is not None
                    and prior.get("lift_jaw") is not None and
                    abs(item["lift_jaw"] - prior["lift_jaw"]) > .025):
                suspects.append("different_grip_for_same_plan")
        if item.get("samples", 0) >= 3:
            if not item.get("bilateral"):
                suspects.append("no_sustained_grip")
            elif item["longest_loss"] >= 3:
                suspects.append("contact_lost_before_release")
        if release and release["confirmed"] < .5:
            if min(release["visibility"], release["before_visibility"]) <= .9:
                suspects.append("poor_release_visibility")
            elif release["length"] > 0:
                suspects.append("partial_delivery_or_rejected_contour")
            else:
                suspects.append("no_visible_addition")
        if workload.get("deadline_risk"):
            suspects.append("throughput")
        # A measured discrepancy prompts inspection, never a change to the task score.
        return dict(current=dict(item), previous=list(self.past), hypotheses=suspects)
