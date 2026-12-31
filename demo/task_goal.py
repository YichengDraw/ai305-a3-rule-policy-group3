"""Task intent and observable progress. The independent evaluator owns the verdict."""
from __future__ import annotations

import re
import math


def layout_progress(targets, observed, tolerance):
    """Count one-to-one geometric matches. A single detection cannot fill nearby slots twice."""
    targets = [tuple(map(float, p)) for p in targets]
    observed = [tuple(map(float, p)) for p in observed]
    if not targets or not targets[0] or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("a layout needs target points and a positive finite tolerance")
    if any(len(p) != len(targets[0]) or not all(map(math.isfinite, p)) for p in targets + observed):
        raise ValueError("inconsistent layout coordinates")
    edges = [[i for i, q in enumerate(observed) if math.dist(p, q) <= tolerance] for p in targets]
    owners = {}

    def assign(slot, seen):
        for i in edges[slot]:
            if i in seen:
                continue
            seen.add(i)
            if i not in owners or assign(owners[i], seen):
                owners[i] = slot
                return True
        return False

    for slot in range(len(targets)):
        assign(slot, set())
    return dict(required=len(targets), matched=len(owners), extra=len(observed) - len(owners),
                violations=0, visible=True)


def intent(text):
    operations = []
    for part in re.split(r"[,，。;；]", text):
        if re.search(r"无需|不需要|不要|\b(?:do not|without)\b", part, re.I):
            continue
        if re.search(r"(盒子?|容器|托盘)(已经|已)?(摆出|摆成|排成|堆叠)|"
                     r"\b(?:boxes|bins|trays)\s+(?:are\s+)?arranged\b", part, re.I):
            continue
        for name, pattern in (
            ("arrange", r"摆出|摆成|拼出|拼成|排成|\b(?:spell(?: out)?|arrange\b[^,;]*?\b(?:into|in|as))\b"),
            ("sort", r"分类|排序|分拣|分组|\b(?:sort|classify|group by)\b"),
            ("stack", r"码垛|堆叠|堆成|\bstack\b"),
            ("clear", r"清空|清理桌面|\bclear (?:the )?(?:table|tray|surface)\b"),
        ):
            if re.search(pattern, part, re.I) and name not in operations:
                operations.append(name)
    count = re.search(r"(?<![\d./])([1-9]\d*)\s*(?:块|件|枚|颗|片|个物体|objects?\b|pieces?\b)", text, re.I)
    if not count and operations:
        count = re.search(r"\b(?:arrange|sort|stack|group|use|using)\s+([1-9]\d*)\s+"
                          r"(?!(?:[a-z-]+\s+){0,3}(?:boxes|bins|trays|containers)\b)"
                          r"(?:[a-z-]+\s+){0,3}[a-z]+s\b", text, re.I)
    return dict(operations=operations, units=int(count[1]) if count and operations and
                not re.search(r"每(?:个)?(?:盒|箱|容器)|(?:per|each) (?:box|bin|tray)", text, re.I) else None)


class GoalProgress:
    """Check measured task constraints over consecutive frames, not planner intent."""
    def __init__(self, constraints):
        self.required = bool(constraints.get("new_plan"))
        self.units = constraints.get("units")
        self.stable = 0
        self.reading = None

    @property
    def satisfied(self):
        return not self.required or self.stable >= 3

    def update(self, data):
        self.reading = None
        previous, self.stable = self.stable, 0
        if not isinstance(data, dict) or data.get("visible") is not True:
            return
        if "targets" in data:
            data = layout_progress(data["targets"], data["observed"], data["tolerance"])
        names = ("required", "matched", "extra", "violations")
        if any(type(data.get(k)) is not int or data[k] < 0 for k in names):
            raise ValueError("task_progress needs four non-negative integer measurements")
        if data["matched"] > data["required"] or data["required"] == 0:
            raise ValueError("task_progress requires a positive number of verifiable constraints")
        self.reading = {k: data[k] for k in names}
        exact = (self.units is None or data["required"] == self.units)
        ok = exact and data["matched"] == data["required"] and not (data["extra"] or data["violations"])
        self.stable = previous + 1 if ok else 0

    def report(self):
        return dict(required=self.required, observed=self.reading, stable=self.stable,
                    satisfied=self.satisfied)


class LayoutJudge:
    """Trusted test-side reference geometry and detector, separate from the generated policy."""
    def __init__(self, targets, detect, tolerance):
        self.targets = tuple(tuple(p) for p in targets)
        self.detect = detect
        self.tolerance = tolerance
        layout_progress(self.targets, (), tolerance)

    def __call__(self, front_rgb):
        detections = self.detect(front_rgb)
        if detections is None:
            return False
        record = layout_progress(self.targets, detections, self.tolerance)
        return record["matched"] == record["required"] and not record["extra"]
