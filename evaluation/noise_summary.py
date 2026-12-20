"""Validate a paired JSONL sweep and print per-seed outcomes as Markdown."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .noise import FAMILIES, LEVELS, preset


def summarize(rows):
    """Require the same scenarios and controller settings in each comparison."""
    groups = defaultdict(dict)
    settings = set()
    for row in rows:
        settings.add(
            (
                row["task"],
                row["profile"],
                row["policy"],
                row["max_steps"],
                row["control_hz"],
                row["eager"],
                row.get("fk", False),
                row.get("gap", 0),
                row.get("gain", 1.0),
                row.get("bilateral", False),
                row.get("reader_sha256"),
            )
        )
        condition = row["family"], row["level"]
        key = row["seed"], row["noise_seed"]
        if row["spec"] != asdict(preset(*condition)):
            raise ValueError(f"preset mismatch for {condition}")
        if key in groups[condition]:
            raise ValueError(f"duplicate trial: {key} {condition}")
        if (
            not 0 <= row["steps"] <= row["max_steps"]
            or (row["steps"] == 0 and row["failure"] != "policy_error")
            or sum(row["phase_steps"].values()) != row["steps"]
            or (row["success"] and (row["count"] != row["goal"] or row["failure"]))
        ):
            raise ValueError(f"inconsistent record: {key} {condition}")
        groups[condition][key] = row
    if len(settings) != 1:
        raise ValueError("provide a nonempty sweep with matching policy, task, guards and budget")
    keys = sorted(next(iter(groups.values())))
    if any(sorted(group) != keys for group in groups.values()):
        raise ValueError("unpaired scenarios: check missing trials")
    header = ["family", "level", "success", "cookies", "budget stops", "policy errors"]
    header += [f"{s}/{n} (count @ steps)" for s, n in keys]
    yield "| " + " | ".join(header) + " |"
    yield "|" + "---|" * len(header)
    for family in ("clean", *FAMILIES):
        for level in ("none", *LEVELS):
            if (family, level) not in groups:
                continue
            group = groups[family, level]
            wins = sum(r["success"] for r in group.values())
            counts = sum(r["count"] for r in group.values())
            total = sum(r["goal"] for r in group.values())
            stops = sum(r["failure"] == "max_steps_exceeded" for r in group.values())
            faults = sum(r["failure"] == "policy_error" for r in group.values())
            out = [family, level, f"{wins}/{len(group)}", f"{counts}/{total}", str(stops), str(faults)]
            out += [f"{group[k]['count']} @ {group[k]['steps']}" for k in keys]
            yield "| " + " | ".join(out) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf8") as f:
        print("\n".join(summarize(json.loads(line) for line in f)))
