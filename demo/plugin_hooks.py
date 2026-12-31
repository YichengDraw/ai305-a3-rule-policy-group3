"""Bind structural plugins to one mac390 instance, leaving motion-only steps untouched."""
from __future__ import annotations

import numpy as np
import torch

from .execution_feedback import inventory_snapshot


def refresh_selection(loop, public, state, next_state):
    """Return to observation once, before descent, using the native replan clearance."""
    if not (loop.refresh_approach and loop.phase in (1, 2)):
        return False
    if not (float(state["halt_request"][0, 0]) < .5 and float(state["age"][0, 0]) > 2
            and float(next_state["phase"][0, 1:4].sum()) > .5
            and float(public[0, 34] - next_state["pick"][0, 2]) > .015
            and float(public[0, 58:60].abs().max()) < .12):
        return False
    loop.refresh_approach = False
    loop.refreshed_step = loop.ticks + 1
    loop.log(loop.pending, "refresh selection before descent", control_step=loop.refreshed_step)
    return True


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
    if plugin is None and not loop.record and not (stage == "inventory" and loop.track_stock):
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
        if program is loop.motion and loop.waiting_stage == stage:
            if stage == "inventory" and loop.phase != 0:
                continue
            if stage == "verification":
                loop.start_verification_trial()
            loop.waiting_stage = None
            loop.refresh_approach = False
            loop.log(loop.pending, "first live hook", stage=stage, control_step=loop.ticks + 1)
        program.context["phase"] = loop.phase
        try:
            changes = program.refine(stage, {**arrays, **updates})
            if loop.record and program is loop.motion:
                effect = loop.stage_effects.setdefault(stage, dict(calls=0, changes=0))
                effect["calls"] += 1
                if any(not np.array_equal(v, updates.get(k, arrays[k])) for k, v in changes.items()):
                    effect["changes"] += 1
                effect["last_step"] = loop.ticks + 1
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
    if stage == "inventory":
        evidence = inventory_snapshot(arrays, updates.get("source_occupancy"))
        if loop.trial:
            loop.observed_inventory = evidence
        else:
            loop.observe_inventory(evidence)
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
        if loop.phase not in (0, 12, 14) or not loop.track_stock and not loop.provider("inventory"):
            return p
        data = {key: p[key] for key in ("source_xy", "source_occupancy", "source_evidence",
                "source_wrist_empty", "source_wrist_occupied", "source_score", "source_stable",
                "source_grasp_risk", "source_tilt", "source_raw_evidence",
                "target_pose", "target_half_size", "target_occupancy", "target_evidence") if key in p}
        # Public controller history, never scene truth. Keep it separate from
        # current observations so a stale measurement cannot create inventory.
        stock = data.get("source_occupancy")
        if stock is not None:
            # The release-only camera path skips the detailed source reader.
            # Keep a stable tensor contract for the plugin, without changing
            # native inputs or treating unavailable detail as fresh evidence.
            detail = ("source_score", "source_stable", "source_grasp_risk", "source_tilt")
            data["source_detail_available"] = stock.new_tensor([all(k in data for k in detail)])
            if "source_raw_evidence" not in data and "source_evidence" in data:
                data["source_raw_evidence"] = data["source_evidence"]
            for key in detail:
                if key not in data:
                    data[key] = torch.full_like(stock, 1. if key == "source_grasp_risk" else 0.)
            for key in ("source_initial_inventory", "source_used", "source_committed", "selected_source"):
                prior = getattr(policy, "state", {}).get(key)
                if prior is not None and prior.numel() == stock.numel():
                    data[key] = prior.reshape_as(stock)
            full, empty = data.get("source_wrist_occupied"), data.get("source_wrist_empty")
            if full is not None and empty is not None and full.shape == empty.shape == stock.shape:
                # Store sightings with an age. A negative view invalidates an older positive one.
                pos = data.get("source_xy")
                previous = loop.wrist_history
                if (previous is None or previous[0].shape != full.shape or pos is None
                        or previous[1] is None or previous[1].shape != pos.shape
                        or float(torch.max(torch.abs(previous[1] - pos))) > .004):
                    previous = (torch.full_like(full, -1., dtype=torch.float32),
                                pos.detach().clone() if pos is not None else None)
                tick = loop.ticks + 1
                seen = torch.where(empty > .5, -1., torch.where(full > .5, float(tick), previous[0]))
                loop.wrist_history = (seen, previous[1])
                data["source_seen_age"] = torch.where(seen >= 0, tick - seen, -1.)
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
        result = verify(profile, profile_valid, profile_y, before_profile, before_valid, center_y, count)
        if loop.phase == 12 and loop.track_stock and isinstance(result, dict):
            loop.observe_release(result)
        return result

    vision._target_pose = geometry
    policy._refine_inventory = inventory
    policy._refresh_selection = lambda public, state, ns: refresh_selection(policy.agent.code, public, state, ns)
    policy._pending_verifier = lambda: policy.agent.code.reviewing_release()
    ctrl.planner.forward = planner
    ctrl.release_verifier.forward = verification
