"""Resolve a public requirement into one mac390 pipeline and a focused edit plan."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from .plugin_spec import NATIVE, STAGES, VISION
from .task_program import manifest
from .task_goal import intent

HERE = Path(__file__).resolve().parent
BUILTINS = [key for key, _ in NATIVE] + ["release_verifier"]
BASE = "mac390"


@lru_cache(maxsize=1)
def catalog():
    data = json.loads((HERE / "requirement_map.json").read_text(encoding="utf-8"))
    assert tuple(data["stages"]) == STAGES
    for stage, info in data["stages"].items():
        assert info["native"] in BUILTINS
        assert (info["kind"] == "vision") == (stage in VISION)
    for item in data["requirements"].values():
        assert set(item["review"]) <= set(STAGES)
    for names in data["signals"].values():
        assert set(names) <= data["requirements"].keys()
    return data


@lru_cache(maxsize=1)
def memory():
    return (HERE / "AGENT_MEMORY.md").read_text(encoding="utf-8")


def score_request(text):
    """Keep an explicitly stated score separate from any inferred container count."""
    match = re.search(r"(?:目标|总计|总分|goal|score|target)\s*[:：=]?\s*(\d+)\s*/\s*(\d+)(?![\d./])",
                      text, re.IGNORECASE)
    if not match:
        return None
    # A separate per-box instruction does not multiply a stated overall goal.
    clause = re.split(r"[,，。;；]", text[:match.end()])[-1]
    overall = re.search(r"整局|总计|总分|全局|overall|total", clause, re.I)
    per_container = not overall and re.search(
        r"每(?:个)?(?:盒|箱|容器)|per (?:box|bin|container)|each (?:box|bin|container)", clause, re.I)
    return dict(requested=int(match[1]), maximum=int(match[2]),
                scope="per_container" if per_container else "whole_task")


def task_constraints(text):
    """Only explicit instructions, never the number of objects in the simulator."""
    count = re.search(r"(?:^|[^\d])([1-9]\d?|一|两|二|三|四|五|六|七|八|九|\b(?:one|two|three|four|five))\s*(?:个|只)?\s*"
                      r"(?:目标盒|盒子|目标容器|收纳盒|(?:target\s+)?(?:bins?|boxes|box|trays?|containers?)\b)",
                      text, re.I)
    numbers = {n: i for i, n in enumerate("零一二三四五六七八九")}
    numbers.update(两=2, one=1, two=2, three=3, four=4, five=5)
    targets = int(numbers.get(count[1].casefold(), count[1])) if count else 0
    # These operations need a different assignment/placement policy. A change of
    # appearance, unknown noun or arbitrary description alone is never a fault.
    task = intent(text)
    return dict(min_targets=targets, new_plan=bool(task["operations"]), **task)


def describe(text="", reason="", *, previous=None):
    """Text describes intent. Faults are evidence, not proof of a shape or material."""
    cfg = catalog()
    query = " ".join(text.split())
    clues = query.casefold()
    explicit = [key for key, item in cfg["requirements"].items()
                if key in clues.split() or any(t in clues for t in item["terms"])]
    constraints = task_constraints(query)
    if constraints["new_plan"] and "goal" not in explicit:
        explicit.append("goal")
    signals = list(dict.fromkeys([*(previous or {}).get("signals", []),
                                  *filter(None, reason.split("+"))]))
    suspected = list(dict.fromkeys(key for signal in signals
                                   for key in cfg["signals"].get(signal, [])))
    review = list(dict.fromkeys(stage for key in explicit + suspected
                                for stage in cfg["requirements"][key]["review"]))
    # Text outside the index must still get a full review when a fault occurs.
    if query and not explicit:
        review = list(STAGES)
    if constraints["new_plan"]:
        review = list(STAGES)
    # Text used as a pattern can be case-sensitive even when the verb is not.
    identity = query if constraints["new_plan"] else clues or ("signal:" + reason if reason else BASE)
    key = BASE if identity == BASE else hashlib.sha256(identity.encode()).hexdigest()[:16]
    return dict(id=key, description=query or cfg["goal"], explicit=explicit, score_request=score_request(query),
                constraints=constraints,
                inferred=[k for k in suspected if k not in explicit], signal=reason, signals=signals, review=review,
                reuse=[s for s in STAGES if s not in review])


def focused_plan(requirement, kind, samples=()):
    cfg = catalog()
    axes = requirement["explicit"] + requirement["inferred"]
    impact = {}
    for stage in STAGES:
        if stage not in requirement["review"]:
            continue
        causes = [key for key in axes if stage in cfg["requirements"][key]["review"]]
        impact[stage] = dict(axes=causes, check=cfg["stages"][stage]["test"],
                             recorded=stage in samples)
    # Recorded evidence guides edits, never restricts the set of editable modules.
    selected = list(impact)
    if not selected:
        selected = ["appearance" if kind == "vision" else "motion"]
    program = manifest()
    areas = {"appearance": ("perception",), "geometry": ("perception", "layout"),
             "inventory": ("layout", "planning"), "grasp": ("contact", "planning"),
             "placement": ("planning", "contact", "release"), "motion": ("execution", "contact"),
             "verification": ("release", "execution")}
    program["review"] = list(dict.fromkeys(area for s in selected for area in areas[s]))
    return dict(requirement=requirement, edit_candidates=selected, impact=impact, program=program,
                checks={k: cfg["requirements"][k]["check"] for k in axes},
                stages=cfg["stages"], native=BUILTINS)


def compose(*specs):
    """Display execution order, including pre-processors before their native stage."""
    stages = {stage: [] for stage in STAGES}
    order = [k for k, _ in NATIVE]
    replacements = []
    has_program = False
    for spec in specs:
        for plugin in spec["plugins"]:
            stages[plugin["stage"]].append(plugin["id"])
        program = spec.get("program", {})
        if program:
            has_program = True
            order = program.get("order", order)
            replacements.extend(program.get("modules", ()))
            replacements.extend(program.get("bindings", {}).keys())
            replacements.extend(item["module"] for item in program.get("edits", []))
            if program.get("entry"):
                replacements.append(program["entry"])
    for stage, cfg in catalog()["stages"].items():
        if cfg["native"] != "release_verifier" and cfg["native"] not in order:
            continue
        idx = len(stages[stage]) if stage in ("appearance", "verification") else 0
        stages[stage].insert(idx, "mac390." + cfg["native"])
    if has_program:
        stages["program"] = list(order) + list(dict.fromkeys(replacements))
    return stages


def main():
    from .coding_agent import LIBRARY, _digest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", nargs="?", default="")
    parser.add_argument("--reason", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    plan = describe(args.description, args.reason)
    published = []
    for path in sorted(LIBRARY.glob("*/composition.json")):
        if path.parent.name.startswith("."):
            continue
        try:
            meta = json.loads((path.parent / "accepted.json").read_text(encoding="utf-8"))
            if meta["sha256"] != _digest(path.parent / "candidate"):
                continue
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError):
            continue
        published.append(dict(version=path.parent.name, **item))
    published.sort(key=lambda item: item["version"].rsplit("-", 1)[-1])
    selected = [item for item in published if item["requirement"]["id"] == plan["id"]]
    pipeline = selected[-1]["pipeline"] if selected else compose()
    if args.json:
        print(json.dumps(dict(requirement=plan, native=BUILTINS, pipeline=pipeline,
                              published=published), ensure_ascii=False, indent=2))
        return
    print(plan["description"])
    for name, providers in pipeline.items():
        flag = "检查" if name in plan["review"] else "复用"
        purpose = catalog()["stages"].get(name, {}).get("purpose", "底层程序")
        print(f"  {flag}  {name:14}  {' → '.join(providers)}  {purpose}")
    for key in plan["explicit"] + plan["inferred"]:
        print(" ·", key, catalog()["requirements"][key]["check"])
    for item in published:
        ids = [p["id"] for p in item["plugins"]]
        print("已保存", item["version"], item["requirement"]["description"], "→", " + ".join(ids))


if __name__ == "__main__":
    main()
