"""Bind structural plugins to one mac390 instance, leaving motion-only steps untouched."""
from __future__ import annotations

import numpy as np
import torch

from .execution_feedback import inventory_snapshot


def task_workload(policy):
    """The default planner's own outstanding quota. No assumption about tensor dimensions."""
    state = policy.state
    keys = ("target_quota_mask", "target_committed", "initial_target_mask", "count")
    if not all(k in state for k in keys):
        return None
    quota, committed, initial, count = (state[k] for k in keys)
    if quota.shape != committed.shape or quota.shape != initial.shape or count.numel() != 1:
        return None
    remaining = (quota > .5) & (committed <= .5) & (initial <= .5)
    return int(remaining.sum().item()), int(count.item())


def _tensors(stage, values, policy):
    loop = policy.agent.code
    plugin = loop.provider(stage)
    if plugin is None and not loop.record:
        return {}
    arrays = {key: v.detach().cpu().numpy() for key, v in values.items() if isinstance(v, torch.Tensor)}
    updates = {}
    # The live repair extends the vision package. Replay the very same inputs
    # the extension sees rather than applying the active rule twice.
    providers = [plugin] if loop.trial else [loop.vision, loop.motion]
    sample = arrays
    for program in providers:
        if program is None or stage not in program.stages:
            continue
        program.context["phase"] = loop.phase
        try:
            changes = program.refine(stage, {**arrays, **updates})
            if stage == "geometry":
                boxes = changes.get("boxes", updates.get("boxes", arrays["boxes"]))
                valid = changes.get("valid", updates.get("valid", arrays["valid"])) > .5
                if np.any(boxes[valid, 3:5] <= 0) or np.any(boxes[valid, 5] > 10):
                    raise ValueError("unsupported box dimensions or row count")
            if stage == "inventory" and "source_occupancy" in changes and "source_wrist_empty" in arrays:
                if np.any((changes["source_occupancy"].reshape(-1) > .5)
                          & (arrays["source_wrist_empty"].reshape(-1) > .5)):
                    raise ValueError("inventory contradicts visible empty wrist slots")
            updates.update(changes)
            if program is not loop.motion:
                sample = {**arrays, **updates}
        except Exception as exc:
            if loop.trial is program:
                raise
            loop.discard(program, exc)
    if loop.record:
        loop.samples[stage] = {k: v.copy() for k, v in sample.items()}
    if stage == "inventory" and loop.trial:
        loop.observed_inventory = inventory_snapshot(arrays, updates.get("source_occupancy"))
    return {k: torch.as_tensor(a, device=values[k].device, dtype=values[k].dtype)
            for k, a in updates.items()}


def bind(policy):
    """Install once after the native plugins. Always resolve the current episode at call time."""
    vision = policy.actor.base.vision
    ctrl = policy.actor.base.control
    detect = vision._target_pose
    plan = ctrl.planner.forward
    verify = ctrl.release_verifier.forward

    def geometry(neutral):
        boxes, valid, scores = detect(neutral)
        loop = policy.agent.code
        if not loop.record and not loop.provider("geometry"):
            return boxes, valid, scores
        data = dict(boxes=boxes, valid=valid, scores=scores, neutral=neutral)
        changes = _tensors("geometry", data, policy)
        return changes.get("boxes", boxes), changes.get("valid", valid), scores

    def inventory(p):
        loop = policy.agent.code
        if loop.phase not in (0, 12, 14) or not loop.record and not loop.provider("inventory"):
            return p
        data = {key: p[key] for key in ("source_xy", "source_occupancy", "source_evidence",
                "source_wrist_empty", "source_wrist_occupied", "source_score", "source_stable",
                "source_grasp_risk", "source_tilt", "source_raw_evidence",
                "target_pose", "target_half_size", "target_occupancy", "target_evidence") if key in p}
        changes = _tensors("inventory", data, policy)
        if "source_occupancy" in changes:
            policy.agent.code.observed_stock = int((changes["source_occupancy"] > .5).sum().item())
        return {**p, **changes} if changes else p

    def planner(p, *args, **kwargs):
        result = plan(p, *args, **kwargs)
        loop = policy.agent.code
        if not loop.record and not (loop.motion or loop.vision or loop.trial):
            return result
        if result["valid"].item() <= .5:
            return result
        for stage in ("grasp", "placement"):
            data = {key: result[key] for key in ("source_center", "target_center", "target_yaw",
                    "placement_local_y", "release_limit", "source_mask", "target_mask", "count")
                    if key in result}
            data.update({k: p[k] for k in ("target_pose", "target_half_size", "target_pitch",
                         "target_occupancy", "source_xy", "source_occupancy") if k in p})
            changes = _tensors(stage, data, policy)
            if changes:
                result = {**result, **changes}
        return result

    def verification(profile, profile_valid, profile_y, before_profile, before_valid, center_y, count):
        loop = policy.agent.code
        if loop.phase == 12 and (loop.record or loop.motion or loop.vision):
            data = dict(profile=profile, profile_valid=profile_valid, profile_y=profile_y,
                        before_profile=before_profile, before_valid=before_valid, center_y=center_y, count=count)
            quota = getattr(policy, "state", {}).get("target_quota_mask")
            if quota is not None and quota.numel() == 40:
                data["estimated_quota"] = quota.reshape(-1, 2, 20).sum(dim=-1)
            changes = _tensors("verification", data, policy)
            profile = changes.get("profile", profile)
            before_profile = changes.get("before_profile", before_profile)
        # The existing verifier still checks visibility, endpoints and contact conditions.
        return verify(profile, profile_valid, profile_y, before_profile, before_valid, center_y, count)

    vision._target_pose = geometry
    policy._refine_inventory = inventory
    ctrl.planner.forward = planner
    ctrl.release_verifier.forward = verification
