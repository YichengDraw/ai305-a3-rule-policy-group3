"""Look at a partly hidden tray before selecting the first packet.

Only the public front and wrist images plus measured end-effector pose are used.
Take a second view with the gripper open. The initial front view of the source
and subsequent wrist view of the destination belong to the same static layout.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from .tray_reader import fuse_views, cv2, wrist_h
from .wrist_slots import occupancy
from .slot_reader import initial_slots
from native_nn.vision import project_np, TARGET_PITCH

def viewpoint(pose):
    # Keep the tray between the two fingers in the wrist image. For a distant
    # tray a short move near home is sufficient and avoids cropping the rear.
    return np.array([np.clip(pose[0] + .098, .074, .200), np.clip(pose[1], .030, .180), .927])


def moving(observation, slot):
    return np.linalg.norm(slot["goal"]-observation["observation.eef_pose"][:3]) >= .010


def _left_edge(pose,hx,hy):
    x,y,a=pose
    c,s=np.cos(a),np.sin(a)
    q=np.float32([[-hx,-hy],[-hx,hy],[hx,-hy],[hx,hy]])
    xy=q@np.float32([[c,s],[-s,c]])+np.float32([x,y])
    return float(project_np(np.column_stack((xy,np.full(4,.776))))[:,0].min())


def begin(policy):
    frame=policy._init_frame_cache
    if (cv2 is None or frame is None or policy._init_front_cache is None
            or policy._last_front_256 is None):
        return None
    p=frame[3]
    valid=p["target_valid"][0]
    if float(valid[1])>.5:
        # A pair of scoring trays always has five rows per tray. Two
        # long outlines can instead be two parts of a single tray.
        front = policy._last_front_256
        poses = p["target_pose"][0].detach().cpu().numpy()
        if float(p["target_rows"][0,0]) < 10:
            extents = p["target_half_size"][0, :, 1].detach().cpu().numpy()
            cutoffs = [_left_edge(poses[i], .069, float(extents[i]) + .006) for i in range(2)]
            bi = 0 if cutoffs[0] <= cutoffs[1] else 1
            if cutoffs[bi] >= 10.0:
                return None
            pose = poses[bi].copy()
            return dict(p=p, cal=frame[4], pose=pose, front=front, source=policy._source_rgb,
                        steps=0, done=False, probs=None, goal=viewpoint(pose),
                        two_box_idx=bi, two_box_hy=float(extents[bi]))
        from .tray_reader import search_edges
        rgb = front[0].detach().cpu().numpy()
        estimates = [search_edges(rgb, q)[0] for q in poses]
        pose = max(estimates, key=lambda z: z[4])[:3].copy()
        return dict(p=p,cal=frame[4],pose=pose,front=front,source=policy._source_rgb,
                    steps=0,done=False,probs=None,goal=viewpoint(pose))
    pose=p["target_pose"][0,0].detach().cpu().numpy().copy()
    rows=int(round(float(p['target_rows'][0,0])))
    if rows not in (5,10):
        return None
    extent=float(p["target_half_size"][0,0,1])
    cutoff=_left_edge(pose,.069,extent+.006)
    front=policy._last_front_256
    unseen = float(valid[0]) < .5
    if not unseen and cutoff>26 and not policy._track_prefill_rim:
        return None
    prob=initial_slots(front, pose, rows)
    confidence=float(np.abs(prob-.5).min())
    # In a long tray the face of a biscuit can project onto the
    # corresponding slot of the other column. Confirm such asymmetric
    # pairs on the wrist before reserving both positions.
    aligned = (rows == 10 and policy._track_prefill_rim
               and ((prob > .5) & (prob < .95) & (prob[::-1] > .99)).any())
    # On a short tray, a single extra slot changes much of the
    # remaining capacity. On a steeply turned 10-row tray with a nearly full
    # column, grazing perspective can hide an interior empty slot behind the
    # adjacent cookie face; confirm both on the steeper wrist view.
    occupied = prob > .5
    crowded = policy._track_prefill_rim and (
        (rows == 5 and occupied.sum() >= 4 and confidence <= .36)
        or (rows == 10 and abs(float(pose[2])) > 1.0 and int(occupied.sum(1).max()) >= 9)
    )
    if not unseen and confidence>.26 and not aligned and not crowded:
        if cutoff>26 or pose[1]>.130:
            return None
        if cutoff>10 and rows==10 and (pose[1]>.075 or not policy._track_prefill_rim):
            return None
        corner=_left_edge(pose,.028,.00425*(rows-1))
        if (rows == 10 and extent < .060 and cutoff > 6 and corner >= 18
                and confidence > .495 and occupied.any() and not occupied.all()):
            # Check that the dense tray is fully in frame, and its outline
            # agrees with the individual faces, before skipping the wrist.
            from .tray_reader import search_edges
            edges = search_edges(front[0].detach().cpu().numpy(), pose)
            sizes = np.abs(edges[:, 3] - 1000.*extent) < 1.
            if (sizes.any() and (~sizes).any()
                    and edges[sizes, 4].max() > edges[~sizes, 4].max() + .70):
                return None
        if (rows == 10 and extent > .060 and cutoff > 0 and corner >= 16
                and confidence > .4995 and prob.max() > .99):
            # An uncropped long tray with individually clear top faces.
            # No need to move the hand through the two camera views.
            return None
        if rows==5 and corner>=3 and confidence>.4995:
            # On a short rack, crisp material on both ends as well as in
            # the centre gives direct evidence for its length and pitch.
            if prob[:,[0,-1]].max(0).min()>.98 and prob[:,2].max()>.98:
                # A clipped full column can also be the visible half of
                # a longer tray. Check for evidence of the longer rim.
                if cutoff > 10 or not (prob > .5).all(1).any():
                    return None
                from .tray_reader import search_edges
                edges = search_edges(front[0].detach().cpu().numpy(), pose)
                if edges[edges[:, 3] > 45, 4].max() < edges[edges[:, 3] < 45, 4].max() - .70:
                    return None
    return dict(p=p,cal=frame[4],pose=pose,front=front,source=policy._source_rgb,
                steps=0,done=False,probs=None,goal=viewpoint(pose))


def _as_f64(x):
    if x is None:
        return np.empty(0, dtype=np.float64)
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _cal_flag(state, key, fallback=None):
    if not isinstance(state, dict):
        return False
    val = state.get(key)
    if val is None and fallback is not None:
        val = state.get(fallback)
    if val is None:
        return False
    if torch.is_tensor(val):
        return val.numel() > 0 and float(val.reshape(-1)[0].item()) >= .5
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    return arr.size > 0 and float(arr[0]) >= .5


def calibrated_pose(policy, rgb, eef, wrist, box):
    # Keep the wrist patch as captured. Transform its centre and long-axis
    # orientation through the mount estimated from the open fingertips.
    w = _as_f64(wrist)
    if w.size < 2 or not np.all(np.isfinite(w[:2])):
        return np.zeros(2), 0.0
    wx, wy = float(w[0]), float(w[1])
    wa = float(w[2]) if w.size >= 3 and math.isfinite(float(w[2])) else 0.0
    wa = (wa + .5 * math.pi) % math.pi - .5 * math.pi
    state = getattr(policy, "state", None)
    cal_active = _cal_flag(state, "calibration_active")
    cal_locked = _cal_flag(state, "calibration_locked", "calibration_active")
    if not cal_active and not cal_locked:
        return np.zeros(2), wa
    adapter = getattr(getattr(getattr(policy, "_fast_vision", None), "_renderer", None), "wrist", None)
    b = _as_f64(box)
    e = _as_f64(eef)
    if (adapter is None or rgb is None or b.size < 2 or e.size < 7
            or not np.all(np.isfinite(b[:2])) or not np.all(np.isfinite(e[:7]))):
        return np.zeros(2), wa
    rot = state.get("calibration_wrist_rotation")
    orig = state.get("calibration_wrist_origin")
    focal = state.get("calibration_wrist_focal")
    if rot is None or orig is None or focal is None:
        return np.zeros(2), wa
    device = getattr(policy, "device", "cpu")
    rot_t = torch.as_tensor(rot, device=device)
    orig_t = torch.as_tensor(orig, device=device)
    focal_t = torch.as_tensor(focal, device=device)
    if rot_t.numel() != 9 or orig_t.numel() != 3 or focal_t.numel() != 1:
        return np.zeros(2), wa
    img = torch.as_tensor(rgb, device=device)
    if img.ndim != 3 or min(img.shape) == 0:
        return np.zeros(2), wa
    image = (img[None] if img.shape[0] == 3 and img.shape[2] != 3 else img.permute(2, 0, 1)[None]).float()
    hand = torch.as_tensor(e[:7], device=device)[None].float()
    mount = adapter(image, hand, rot_t.reshape(1, 3, 3), orig_t.reshape(1, 3), focal_t.reshape(1, 1))
    f_arr = _as_f64(mount["focal_ratio"])
    veef = _as_f64(mount["virtual_eef"])
    if (f_arr.size < 1 or veef.size < 7
            or not math.isfinite(float(f_arr[0])) or abs(float(f_arr[0])) < 1e-6
            or not np.all(np.isfinite(veef[:7]))):
        return np.zeros(2), wa
    f_ratio = float(f_arr[0])
    h_raw = wrist_h(e[:7])
    h_cal = wrist_h(veef[:7])
    c, s = math.cos(wa), math.sin(wa)
    pts_mm = np.array([
        [1000. * wx, 1000. * wy, 1.],
        [1000. * wx - 63. * c, 1000. * wy - 63. * s, 1.],
        [1000. * wx + 63. * c, 1000. * wy + 63. * s, 1.],
    ], dtype=np.float64)
    uv = pts_mm @ h_raw.T
    if not np.all(np.isfinite(uv)) or np.any(np.abs(uv[:, 2]) < 1e-9):
        return np.zeros(2), wa
    pix = (uv[:, :2] / uv[:, 2:3] - 127.5) / f_ratio + 127.5
    try:
        cal_h = np.linalg.solve(h_cal, np.column_stack((pix, np.ones(3))).T).T
    except np.linalg.LinAlgError:
        return np.zeros(2), wa
    if not np.all(np.isfinite(cal_h)) or np.any(np.abs(cal_h[:, 2]) < 1e-9):
        return np.zeros(2), wa
    cal_xy = cal_h[:, :2] / cal_h[:, 2:3]
    diff = cal_xy[0] * .001 - b[:2]
    norm_d = float(np.linalg.norm(diff))
    if not math.isfinite(norm_d) or norm_d >= .007 or ((not cal_active) and norm_d < .0025):
        offset = np.zeros(2)
    else:
        offset = .55 * diff
    dvec = cal_xy[2] - cal_xy[1]
    if math.hypot(float(dvec[0]), float(dvec[1])) > 1e-6:
        cal_yaw = (math.atan2(float(dvec[1]), float(dvec[0])) + .5 * math.pi) % math.pi - .5 * math.pi
    else:
        cal_yaw = wa
    return offset, cal_yaw


def calibrated_center(policy, rgb, eef, wrist, box):
    return calibrated_pose(policy, rgb, eef, wrist, box)[0]


def inspect(policy,observation):
    if policy._tray_check is None:
        policy._tray_check=begin(policy)
        if policy._tray_check is None:return None
    slot=policy._tray_check
    if slot['done']:return None
    eef=np.asarray(observation["observation.eef_pose"])
    delta=slot["goal"]-eef[:3]
    if np.linalg.norm(delta)>=.010 and slot['steps']<26:
        cmd=np.zeros(14)
        cmd[6]=cmd[13]=1.
        cmd[:3]=delta*min(.58/(.025*policy._hw_speed),.55/max(1e-5,np.linalg.norm(delta)))
        slot['steps']+=1
        policy.forward_count+=1
        return cmd
    slot['done']=True
    policy._init_frame_cache=None
    rgb=observation.get('observation.images.left_wrist')
    if rgb is None or np.linalg.norm(delta)>.024:
        return None
    if slot.get("two_box_idx") is not None:
        from .tray_reader import wrist_edges, outline_agreement
        from .demo_policy import _fit_prefill_rim
        bi = int(slot["two_box_idx"])
        hy_m = float(slot.get("two_box_hy", .035))
        box_front = np.asarray(slot["pose"][:3], dtype=np.float64)
        if _left_edge(box_front, .069, hy_m + .006) >= 0.0:
            raw_pose = slot["p"]["target_raw_pose"][0, bi].clone()
            fitted = _fit_prefill_rim(slot["front"], raw_pose, [(hy_m, 5.0, TARGET_PITCH)])
            cand = fitted[:3].detach().cpu().numpy().astype(np.float64)
            if (abs(float(cand[2])) <= .5 * math.pi + .001
                    and float(np.linalg.norm(cand[:2] - box_front[:2])) <= .004):
                box_front = cand
        image = rgb.astype(np.float32).transpose(2, 0, 1)
        seed = np.array([[box_front[0], box_front[1], box_front[2], hy_m * 1000.0]], dtype=np.float32)
        wrist = wrist_edges(image, eef, seed)[0]
        outline = outline_agreement(image, eef, wrist[None])[0]
        if float(outline[0]) < .40 or float(wrist[4]) < 3.0 or min(float(wrist[5]), float(wrist[6])) < 1.2:
            return None
        offset, cal_yaw = calibrated_pose(policy, rgb, eef, wrist, box_front)
        x, y, yaw = float(box_front[0] + offset[0]), float(box_front[1] + offset[1]), float(box_front[2])
        front_cut = _left_edge((x, y, yaw), .069, hy_m + .006)
        yaw_err = abs((cal_yaw - yaw + .5 * math.pi) % math.pi - .5 * math.pi)
        if front_cut < -5. and yaw_err < math.radians(12.):
            yaw = cal_yaw
        slot["offset"] = offset
        slot["two_box_pose"] = (x, y, yaw, .063, hy_m, 5.0, TARGET_PITCH)
        return None
    front=slot['front'][0].detach().cpu().numpy()
    score,box,wrist=fuse_views(front,rgb,eef,slot['pose'])
    if score<.36:
        return None
    x,y,yaw,hy=map(float,box[:4])
    offset,cal_yaw=calibrated_pose(policy,rgb,eef,wrist,box)
    slot["offset"]=offset
    x,y=x+offset[0],y+offset[1]
    # When the tray is cropped past the front border, a missing front rim pair
    # can bias yaw even after re-seeding; prefer the calibrated uncropped wrist
    # orientation when the wrist sees both rim pairs more cleanly.
    front_cut=_left_edge((x,y,yaw),.069,hy*.001+.006)
    yaw_err=abs((cal_yaw-yaw+.5*math.pi)%math.pi-.5*math.pi)
    if (front_cut < -5.
            and len(wrist) >= 7 and len(box) >= 7
            and float(wrist[4]) > 3.
            and min(float(wrist[5]),float(wrist[6])) > 1.2
            and min(float(box[5]),float(box[6])) < min(float(wrist[5]),float(wrist[6]))
            and yaw_err < math.radians(15.)):
        yaw=cal_yaw
    n=5 if hy<45 else 10
    pitch=.012 if abs(hy-40)<1 or hy>60 else TARGET_PITCH
    probs=occupancy(rgb,eef,wrist,n)
    # A lateral wrist registration error can move an entire row of
    # slots. Trust a clear front view only when the two outline fits
    # agree on the size, centre and orientation of the tray.
    prev = slot["pose"]
    if (n == 10 and policy._track_prefill_rim
            and abs(float(slot['p']['target_half_size'][0,0,1]) - hy*.001) < .001
            and abs(float(prev[2]) - yaw) < .04
            and np.linalg.norm(prev[:2] - box[:2]) < .003
            and _left_edge(prev,.028,.00425*(n-1)) > 8):
        home = initial_slots(slot["front"], prev, n)
        if (float(np.abs(home-.5).min()) > .44
                and np.count_nonzero((probs>.5) != (home>.5)) >= 4):
            probs = home
            x,y = float(box[0]), float(box[1])
            slot["offset"] = np.zeros(2)
    slot.update(probs=probs,box=(x,y,yaw,.063,hy*.001,n,pitch))
    return None


def control_from_views(policy,public):
    history=policy._tray_check
    p=dict(history['p'])
    vision=policy.actor.base.vision
    policy._last_front_256=history['front']
    policy._source_rgb=history['source']
    neutral,cookie=policy._init_front_cache[4:6]
    if history.get("two_box_idx") is not None:
        if history.get("two_box_pose") is None:
            act,state,debug=policy.actor.base.control(p,public,policy.state)
            state.update(history["cal"])
            return act,state,debug,p,history["cal"]
        bi=int(history["two_box_idx"])
        targets=p['target_raw_pose'].clone()
        targets[0,bi]=targets.new_tensor(history['two_box_pose'])
        valid=p['target_valid'].clone()
        front_targets=targets.clone()
        offset=history.get("offset")
        if offset is not None:
            off_xy=_as_f64(offset)
            if off_xy.size >= 2 and np.all(np.isfinite(off_xy[:2])):
                front_targets[0,bi,:2]=front_targets[0,bi,:2]-front_targets.new_tensor(off_xy[:2])
        xyz=vision._target_slots(cookie,targets,valid)[0]
        _,occ,evidence,legal=vision._target_slots(cookie,front_targets,valid)
        p.update(vision._target_columns(cookie,neutral,front_targets,valid))
        p.update(target_pose=targets[...,:3],target_half_size=targets[...,3:5],
                 target_rows=targets[...,5],target_pitch=targets[...,6],
                 target_raw_pose=targets,target_slot_xyz=xyz,target_occupancy=occ,
                 target_evidence=evidence,target_slot_valid=legal)
        act,state,debug=policy.actor.base.control(p,public,policy.state)
        state.update(history['cal'])
        return act,state,debug,p,history['cal']
    if history["probs"] is None:
        # The wrist missed the tray. Retain the clear, calibrated home view
        # instead of reading through the arm at the inspection waypoint.
        act,state,debug=policy.actor.base.control(p,public,policy.state)
        state.update(history["cal"])
        return act,state,debug,p,history["cal"]
    targets=p['target_raw_pose'].clone()
    targets[0,0]=targets.new_tensor(history['box'])
    valid=p['target_valid'].clone()
    # A clipped tray that failed the front detector can be validated
    # independently by a second camera on the open wrist.
    valid[0,0]=1.
    if history["box"][5] == 10:
        valid[0,1]=0.
    p['target_valid']=valid
    # history['box'] already includes the wrist-mount world offset, whereas
    # history['front'] (cookie/neutral) remains in the front-camera frame.
    front_targets=targets.clone()
    offset=history.get("offset")
    if offset is not None:
        off_xy=_as_f64(offset)
        if off_xy.size >= 2 and np.all(np.isfinite(off_xy[:2])):
            front_targets[0,0,:2]=front_targets[0,0,:2]-front_targets.new_tensor(off_xy[:2])
    xyz=vision._target_slots(cookie,targets,valid)[0]
    _,occ,evidence,legal=vision._target_slots(cookie,front_targets,valid)
    p.update(vision._target_columns(cookie,neutral,front_targets,valid))
    p.update(target_pose=targets[...,:3],target_half_size=targets[...,3:5],
             target_rows=targets[...,5],target_pitch=targets[...,6],
             target_raw_pose=targets,target_slot_xyz=xyz,target_occupancy=occ,
             target_evidence=evidence,target_slot_valid=legal)
    policy._track_prefill_rim=bool(np.any(history['probs']>.5))
    act,state,debug=policy.actor.base.control(p,public,policy.state)
    state.update(history['cal'])
    return act,state,debug,p,history['cal']
