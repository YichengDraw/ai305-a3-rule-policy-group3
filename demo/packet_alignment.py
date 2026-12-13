"""Estimate lengthwise slip of a carried group from the public wrist camera."""
import math
import numpy as np

from .source_reader import _quat_to_rot_np, _to_rgb_hwc_f64

def _array(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64)

def projection(q, group_local, state):
    """Image locations of the two silhouette boundaries and the upper ridge."""
    rot = _array(state["calibration_wrist_rotation"]).reshape(3, 3)
    origin = _array(state["calibration_wrist_origin"]).reshape(3)
    f = float(_array(state["calibration_wrist_focal"]).item())
    if not (100 < f < 300 and abs(np.linalg.det(rot)-1) < .08):
        return None
    # In the frame in which the cookies were picked, the long edge is X.
    # As the grip loads up, the bars settle slightly deeper between the pads.
    # Marginalise over that height uncertainty using both ends in the photo.
    xs = np.arange(-9., 9.01, .25)
    corners = np.array([[-25,0,-12.5],[-25,0,12.5],[25,0,12.5],[25,0,-12.5]])
    xyz = np.broadcast_to(corners,(len(xs),4,3)).copy()
    xyz[:,:,0] += xs[:,None]
    xyz[:,:,2] -= 2.
    rel = xyz * .001 @ _quat_to_rot_np(q) + (group_local - origin)
    pts = rel @ rot.T
    if np.min(pts[...,2]) < .04:
        return None
    proj = pts[...,:2] * (f/pts[...,2,None]) + 127.5
    if np.max(np.abs(proj[:,:,0] - proj[0,0,0])) > 5.:
        return None
    vs = np.stack((proj[...,1].min(1), proj[...,1].max(1),proj[:,2,1]))
    if vs.min()<10 or vs.max()>245 or abs(vs[0,-1]-vs[0,0])<10:
        return None
    return xs,vs,float(proj[...,0].mean())

def slip(rgb, q, group_local, state, n, debug=False):
    img = _to_rgb_hwc_f64(rgb)
    if img is None or img.shape[:2] != (256,256):
        return None
    result = projection(q, group_local, state)
    if result is None:
        return None
    xs,vs,cx = result
    r = int(max(2,min(15,n*3.4-1.5)))
    x0 = int(round(cx))
    if x0-r<1 or x0+r>=255:
        return None
    strip = img[:,x0-r:x0+r+1,:]
    # Contrast is measured within each scanline, independently of cookie colour.
    delta = np.linalg.norm(strip[1:]-strip[:-1], axis=2)
    if np.max(delta)<2.0:
        delta *= 255.
    edge = np.minimum(1.,delta/45.).mean(1)
    edge = np.convolve(edge, [.14,.72,.14], 'same')
    score = np.interp(vs-.5,np.arange(255),edge)
    # Both silhouette ends have to agree. A bright tray edge behind the hand
    # can dominate the contrast at one end of an otherwise weak signal.
    top,bot,ridge=score
    agree = np.sqrt(top*bot)
    val = agree + .18*ridge - .005*abs(xs)
    j = int(np.argmax(val))
    runner_up = val[abs(xs-xs[j])>2.25].max()
    if debug:
        return float(xs[j]), float(top[j]), float(bot[j]), float(val[j]-runner_up)
    if min(top[j],bot[j])<.135 or val[j]-runner_up < .060 or abs(xs[j])>7.75:
        return None
    return float(xs[j])*.001

def needs_wrist(mc):
    return bool(mc is not None and mc.valid and mc.phase_idx == 9 and mc.age < .5
                and mc.known_boxes > 1.5 and 0.5 < mc.count <= 5.5)

def align_carried_group(policy, observation):
    """Fit the group to one half of a two-column tray before starting descent.

    The wrist passes over the rim at a fixed hover height. Adjust the hand goal
    along the tray's long axis only. The schedule, quota and row are unchanged.
    """
    mc = policy._motion_cache
    if (not needs_wrist(mc) or policy._over_gap or policy._tight_end_gap
            or "calibration_wrist_rotation" not in policy.state):
        return None
    box_i, col = divmod(int(mc.sel_col_idx), 2)
    half = float(policy.state["target_geometry"][0].reshape(2,7)[box_i,3]) - .006
    if not .054 <= half <= .060:
        return None
    rot0 = _quat_to_rot_np(mc.pick_q)
    rot1 = _quat_to_rot_np(mc.place_q)
    carry = rot1 @ rot0.T
    if carry[2,2] < .982:
        return None
    yaw = float(mc.box_pose[2])
    ux = np.array([math.cos(yaw),math.sin(yaw)])
    sg = 1 if col else -1
    axis = ux * sg
    lateral = float(axis @ carry[:2,0])
    if abs(lateral)<.976:
        return None
    c = mc.place + rot1 @ mc.group_local
    planned = float((c[:2]-mc.box_pose[:2]) @ axis)
    if not .018 <= planned <= .036:
        return None
    occupied = policy.state["target_reserved"][0].reshape(4,10).sum(-1)
    other = bool(occupied[box_i * 2 + 1 - col] > .5)
    dx = slip(observation.get("observation.images.left_wrist"),mc.pick_q,mc.group_local,policy.state,mc.count)
    # A single bar or the background of a filled tray can give a weaker edge.
    # In that case keep the existing grip estimate and centre by geometry only.
    slip_x = 0.
    if dx is not None and abs(dx)>=.00125:
        slip_x = float(np.clip(.82*dx, -.0045,.0045))
    centred = half*.5 + (.0004 if other else 0.)
    estimate = planned + lateral*slip_x
    if abs(estimate-centred) < (.00085 if other else .0016):
        return None
    shift = float(np.clip(centred-estimate,-.003,.004))
    from .transport_geometry import _eval_7dof_descent
    new = mc.place.copy()
    new[:2] += axis*shift
    if float(new[1])<.05 or abs(shift)>.002:
        slack,q5,_,d0,d45,_,_ = _eval_7dof_descent(new,mc.place_q)
        if slack<.012 or q5<.21 or min(d0,d45)<.300:
            return None
    mc.place[:] = new
    return (planned,dx,shift,other)
