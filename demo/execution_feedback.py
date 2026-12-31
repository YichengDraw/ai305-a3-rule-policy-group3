"""Small observation summaries for the coding loop, independent of the simulator."""
from __future__ import annotations

import numpy as np


def inventory_snapshot(fields, updated=None):
    """Compare estimates against public wrist evidence. Missing visibility is unknown."""
    if "source_occupancy" not in fields:
        return None
    stock = (fields["source_occupancy"] if updated is None else updated).reshape(-1) > .5
    out = dict(occupied=int(stock.sum()), slots=np.flatnonzero(stock).tolist())
    if "source_seen_age" in fields:
        ages = fields["source_seen_age"].reshape(-1)
        out["wrist_history"] = np.flatnonzero(ages >= 0).tolist()
    for key in ("source_raw_evidence", "source_evidence", "source_stable", "source_grasp_risk"):
        if key in fields and fields[key].size == stock.size:
            out[key + "_above_half"] = np.flatnonzero(fields[key].reshape(-1) > .5).tolist()
    for key in ("source_initial_inventory", "source_used", "source_committed", "selected_source"):
        if key in fields:
            out[key] = np.flatnonzero(fields[key].reshape(-1) > .5).tolist()
    for key, label, expected in (("source_wrist_empty", "wrist_empty_conflicts", False),
                                 ("source_wrist_occupied", "wrist_full_conflicts", True)):
        if key in fields and fields[key].size == stock.size:
            seen = fields[key].reshape(-1) > .5
            out[label] = np.flatnonzero(seen & (stock != expected)).tolist()
            out[key] = int(seen.sum())
    return out


def compare_inventory(views, observations):
    """Detect instability even when both exposures have identical totals."""
    first, second = observations
    tolerance = max(1, int(.05 * max(first["occupied"], second["occupied"])))
    if abs(first["occupied"] - second["occupied"]) > tolerance:
        raise ValueError(f"Unstable inventory counts across exposures: {observations}")
    report = {"scope": "observed estimates only", "views": views}
    if all(views):
        a, b = views
        different = sorted(set(a["slots"]) ^ set(b["slots"]))
        report["unstable_slots"] = different
        if len(different) > tolerance:
            raise ValueError(f"Inventory slots disagree between exposures: {different}")
        disputed = set(a.get("wrist_empty_conflicts", [])) & set(b.get("wrist_empty_conflicts", []))
        if disputed:
            raise ValueError(f"Selected slots contradicted by empty wrist observations: {sorted(disputed)}")
    return report


def summarize(samples):
    """Give the model measured values up front. Raw tensors remain in stages.npz."""
    result = {}
    for stage, fields in samples.items():
        values = {}
        for key, array in fields.items():
            if array.size <= 16:
                values[key] = array.astype(float).round(5).tolist()
            elif key in ("source_mask", "target_mask", "target_occupancy"):
                values[key] = np.flatnonzero(array > .5).tolist()
            elif stage == "verification" and key != "profile_y":
                values[key] = dict(peak=round(float(array.max()), 5), mean=round(float(array.mean()), 5))
        if stage == "inventory":
            values["evidence"] = inventory_snapshot(fields)
        result[stage] = values
    return result
