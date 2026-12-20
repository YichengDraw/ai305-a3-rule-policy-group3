"""Choose cameras from the controller's own history and current robot measurements."""
from .demo_policy import policy_needs_vision_cameras
from .packet_alignment import needs_wrist


def requested_cameras(policy, obs):
    custom = getattr(policy, "task_cameras", None)
    if custom is not None:
        return set(custom(obs))
    if not policy_needs_vision_cameras(policy, obs):
        return set()
    state = policy.state
    mc = getattr(policy, "_motion_cache", None)
    view = getattr(policy, "_tray_check", None)
    front, left = not (view and not view["done"]), True
    if mc is not None and mc.valid:
        left = needs_wrist(mc) or bool((getattr(policy, "_bracing", None) or {}).get("capture"))
        front = not left or bool(getattr(policy, "_recheck_moved_target", None))
    elif all(state[k][0, 0].item() > .5 for k in (
            "source_geometry_known", "initial_target_known", "calibration_locked")):
        phase = int(state["phase"][0].argmax().item())
        if phase in (1, 2):
            clear = (phase == 1 and getattr(policy, "_recheck_moved_target", None)
                     and obs is not None and float(obs["observation.eef_pose"][1]) >= .22)
            if not clear:
                front = False
        elif phase in (12, 14):
            left = False
        scan = getattr(policy, "_survey", None)
        audit = getattr(policy, "_stocktake", None)
        if ((scan is not None and scan.view is not None and scan.view["capture"])
                or (audit and audit.get("active") and audit.get("capture"))):
            left, front = True, False
    return ({"front"} if front else set()) | ({"left_wrist"} if left else set())
