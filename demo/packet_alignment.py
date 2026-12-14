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
    return bool(mc is not None and mc.valid and (
        (mc.phase_idx == 9 and mc.age < .5 and 0.5 < mc.count <= 5.5)
        or (mc.phase_idx == 8 and 0.5 < mc.count <= 3.5 and mc.age == 7.)))

def align_carried_group(policy, observation):
    """Fit the group to one half of a two-column tray before starting descent.

    The wrist passes over the rim at a fixed hover height. Adjust the hand goal
    along the tray's long axis only. The schedule, quota and row are unchanged.
    """
    mc = policy._motion_cache
    if (not needs_wrist(mc)
            or ((policy._over_gap or policy._tight_end_gap) and not policy._scattered_cols)
            or "calibration_wrist_rotation" not in policy.state):
        return None
    box_i, col = divmod(int(mc.sel_col_idx), 2)
    half = float(policy.state["target_geometry"][0].reshape(2,7)[box_i,3]) - .006
    if not .054 <= half <= .060:
        return None
    rot0 = _quat_to_rot_np(mc.pick_q)
    rot1 = _quat_to_rot_np(mc.place_q)
    carry = rot1 @ rot0.T
    if carry[2,2] < (.962 if policy._carry_views else .982):
        return None
    yaw = float(mc.box_pose[2])
    ux = np.array([math.cos(yaw),math.sin(yaw)])
    sg = 1 if col else -1
    axis = ux * sg
    lateral = float(axis @ carry[:2,0])
    if abs(lateral)<(.957 if policy._carry_views else .976):
        return None
    c = mc.place + rot1 @ mc.group_local
    planned = float((c[:2]-mc.box_pose[:2]) @ axis)
    if not .018 <= planned <= .036:
        return None
    occupied = policy.state["target_reserved"][0].reshape(4,10).sum(-1)
    other = bool(occupied[box_i * 2 + 1 - col] > .5)
    rgb = observation.get("observation.images.left_wrist")
    if rgb is None or rgb.shape != (256, 256, 3):
        return None
    if (other and mc.known_boxes < 1.5 and (4.5<mc.count<5.5
            or (3.5<mc.count<4.5 and policy._scattered_cols)) and lateral<-.98
            and .025<planned<.028 and abs(float(mc.group_local[1]))>.004
            and policy._grip_estimate is not None and policy._grip_estimate>1.3):
        relief = min(.0038, .03055-planned)
        mc.place[:2] += relief * axis
        return (planned, None, relief, other)
    extra = _adjust_offcentre(policy, rgb, observation['observation.eef_pose'],
                              axis, planned, lateral, sg, other, box_i)
    if extra is not None:
        return extra
    if (mc.known_boxes < 1.5 or policy._over_gap or policy._tight_end_gap
            or carry[2,2] < .982 or abs(lateral) < .976):
        return None
    dx = slip(observation.get("observation.images.left_wrist"),mc.pick_q,mc.group_local,policy.state,mc.count)
    # A single bar or the background of a filled tray can give a weaker edge.
    # In that case keep the existing grip estimate and centre by geometry only.
    slip_x = 0.
    if dx is not None and abs(dx)>=.00125:
        slip_x = float(np.clip(.82*dx, -.0045,.0045))
    centred = half*.5 + (.0004 if other else 0.)
    if other and dx is None and mc.place[1] < .035 and mc.count >= 4.5:
        centred = min(centred, .0268)
    # At the near wall an eccentric, unpitched group can tilt while
    # clamping. Leave room at its high end when the edge fit is ambiguous.
    if (other and dx is None and .0275<planned<.0285 and lateral>.98 and 4.5<mc.count<5.5 and
            abs(rot0[2,2]) < .05 and abs(float(mc.group_local[1]))>.004
            and mc.place[1] < .060):
        centred = min(centred, .028)
    # With a steep inward approach the wrist swings outward just before
    # contact. Hold the original clearance if the other half is full.
    if other and mc.count >= 4.5 and abs(rot0[2,2])>.53 and not slip_x and lateral>0.:
        centred = min(centred,.028)
    # When the last packet is suspended at a large pitch, its lower
    # edge swings toward the outside wall during the final descent.
    if (other and lateral>.96 and 4.5<mc.count<5.5 and .026<planned<.028 and
            abs(float(mc.group_local[1]))>.004 and (abs(rot0[2,2])>.53
            or (mc.place[1]<.046 and abs(rot0[2,2])>.18))):
        centred=min(centred,.027)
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


def held_offset(rgb, q, gl, state,n):
    """Subpixel bilateral edge fit on the centre of the wrist image."""
    cam=_array(state['calibration_wrist_rotation']).reshape(3,3)
    origin=_array(state['calibration_wrist_origin']).reshape(3)
    f=float(_array(state['calibration_wrist_focal']).item())
    q0=_quat_to_rot_np(q)
    if not (100<f<300 and abs(np.linalg.det(cam)-1.)<.08 and abs(q0[2,0])<.12):return None
    x=np.arange(-16.,16.1,.25)
    heights=np.arange(-7.,3.05,.5)
    corners=np.array([[-25.,-12.5],[-25.,12.5],[25.,12.5],[25.,-12.5]])
    dx=x[:,None,None]+corners[None,None,:,0];dz=heights[None,:,None]+corners[None,None,:,1]
    view=cam@q0.T
    off=(cam@(gl-origin))*1000.
    def axis(j):
        return off[j]+view[j,0]*dx+view[j,2]*dz
    w=axis(2)
    if w.min()<32:return None
    u=axis(0)*(f/w)+127.5
    v=axis(1)*(f/w)+127.5
    if np.ptp(u)>8:return None
    t,b=v.min(-1),v.max(-1)
    cx=int(np.round(np.mean(u)))
    radius=int(max(2.,min(15.,n*3.5-1.5)))
    if cx<radius+1 or cx+radius>=255:return None
    strip=rgb[:,cx-radius:cx+radius+1].astype(float)
    delta=np.linalg.norm(strip[1:]-strip[:-1],axis=2)
    if delta.max()<2:delta*=255
    edge=np.mean(np.minimum(1.,delta/55.),axis=1)
    edge=np.convolve(edge,[.21,.58,.21],'same')
    def val(v):return np.interp(v-.5,np.arange(len(edge)),edge,left=0,right=0)
    a=val(t);b0=val(b)
    fit=np.sqrt(a*b0) - np.abs(x[:,None])*.003 -np.abs(heights[None,:]+2.)*.012
    i,j=np.unravel_index(fit.argmax(),fit.shape)
    next_=fit[np.abs(x-x[i])>2.5].max()
    if min(a[i,j],b0[i,j])<.125 or fit[i,j]-next_<.03 or abs(x[i])>15.5:
        return None
    return float(x[i]),float(fit[i,j]-next_)


def rim_evidence(rgb,eef,state,pred):
    """Measure lateral shift of visible sections of both rims, ignoring the gripper."""
    from .angled_source import inverse_plane, cv2
    if cv2 is None:return None
    pair=inverse_plane(state,eef,.77575)
    if pair is None:return None
    H=np.linalg.inv(pair[0])
    along=np.linspace(-1,1,61)*float(pred[4])*1000*.89
    xy=pred[:2]*1000.
    u=np.array([math.cos(pred[2]),math.sin(pred[2])]);w=u[::-1]*np.array([-1,1])
    search=np.arange(-5.,5.01,.25)
    dist=np.array([-8.,-6.9,-4.5,-3.,-.5,2.,4.5,6.9,8.])
    # Rasterize the wall thickness, looking for a narrow band of neutral pixels with both edges visible.
    across=np.array([-1,1])[:,None,None]*(63.+dist)+search[None,:,None]
    pts=xy+across[:,:,:,None,None]*u+along[:,None]*w
    uv=cv2.perspectiveTransform(pts.reshape(-1,61,2).astype(np.float32),H)
    img=cv2.remap(rgb.astype(np.float32),uv,None,cv2.INTER_LINEAR).reshape(pts.shape[:-1]+(3,))
    lo=img.min(-1);hi=img.max(-1)
    light=lo*np.clip(1.5-2.0*(hi-lo)/np.maximum(hi,1),0.,1.)
    inside=light[:,:,2:7].mean(2)
    floor=light[:,:,:2].mean(2)
    outside=light[:,:,7:].mean(2)
    dx1=(inside-floor)/100.
    dx2=(inside-outside)/100.
    contrast=np.minimum(dx1,dx2).clip(0.,1.)
    fit=(.45*contrast+.55*(.5*dx1.clip(-.6,1.)+.5*dx2.clip(-.6,1.)))*np.clip((inside-55.)/54.,0.,1.)
    valid=uv.reshape(*pts.shape[:4],2)
    mask=((valid>=1.)&(valid<=254.)).all(-1).all(axis=(1,2)) & (hi[:,20,4]>34.)
    vals=fit*mask[:,None,:]
    a=vals.mean(-1);b=a.sum(0)
    off=search[b.argmax()]
    if abs(off)>=4.75 or b.max()<.38 or b.max()-b[np.abs(search-off)>1.55].max()<.075:
        return None
    return float(off)


def _adjust_offcentre(policy,rgb,eef,axis,planned,lateral,side,other,box_i):
    """Check large grip errors at hover before entering a 57 mm half-tray."""
    mc=policy._motion_cache
    measure=None
    prior=policy._grip_estimate
    if policy._carry_views:
        measure=_carried_edges(policy._carry_views[-2:]+[rgb],mc.pick_q,mc.group_local,policy.state,mc.count,prior)
    moving=measure is not None
    if measure is None:
        if abs(lateral)<.976:return None
        measure=held_offset(rgb,mc.pick_q,mc.group_local,policy.state,mc.count)
    if measure is None:return None
    dx,margin=measure
    if prior is not None and abs(dx-prior)>4.2 and abs(dx)>3.5:
        if abs(prior)<3. or mc.count>3.5:return None
        dx=prior
    elif prior is not None and moving and abs(dx)>=3.5:
        dx=.78*dx+.22*prior
    # A sparse prefilled tray can have both a displaced calibration
    # and very little clearance. Check its two rims in the same frame.
    edge=0.
    if policy._scattered_cols:
        pred=_array(policy.state["target_geometry"])[0].reshape(2,7)[box_i]
        fit=rim_evidence(rgb,eef,policy.state,pred)
        old = policy._rim_measurements.get(box_i)
        if fit is not None:
            policy._rim_measurements[box_i]=(pred.copy(),fit)
        elif old is not None and np.max(np.abs(old[0][:3]-pred[:3])) < .0005:
            fit=old[1]
        if fit is not None and abs(fit)>=1.5:
            edge=side*fit
    if abs(dx)<3. and edge==0.:return None
    if margin<.075 and abs(dx)<5.:return None
    projected=planned*1000.+lateral*dx-edge
    if 25.5<=projected<=29.6:return None
    if projected<25.5 and not other and projected>23.:return None
    centre=28.1 if other else 27.5
    amount=float(np.clip(centre-projected,-12.,12.))*.001
    trial=mc.place.copy()
    trial[:2]+=axis*amount
    from .transport_geometry import _eval_7dof_descent
    slack,margin,_,lo,hi,_,_=_eval_7dof_descent(trial,mc.place_q)
    if margin<.16 or min(lo,hi)<.295:
        return None
    if slack<.008:
        if not moving or slack<-.095 or abs(dx)<4.5:return None
        # When the existing corridor already uses the arm near its limits,
        # allow a horizontal correction that retains the existing reach.
        base=_eval_7dof_descent(mc.place,mc.place_q)[0]
        if slack<base-.012:return None
    mc.place[:]=trial
    return (planned,dx*.001,amount,other,edge*.001)


def _carried_edges(photos,q,gl,state,n,prior):
    """Fit the two long-axis ends of a held packet over the moving background."""
    cam=_array(state["calibration_wrist_rotation"]).reshape(3,3)
    origin=_array(state["calibration_wrist_origin"]).reshape(3)
    f=float(_array(state["calibration_wrist_focal"]).item())
    q0=_quat_to_rot_np(q)
    if not (100<f<300 and abs(np.linalg.det(cam)-1.)<.08 and abs(q0[2,0])<.12):return None
    x=np.arange(-18.,18.05,.25)
    h=np.arange(-9.,4.05,.5)
    corners=np.array([[-25.,-12.5],[-25.,12.5],[25.,-12.5],[25.,12.5]])
    dx=x[:,None,None]+corners[None,None,:,0];dz=h[None,:,None]+corners[None,None,:,1]
    view=cam@q0.T
    off=(cam@(gl-origin))*1000.
    def axis(j):
        return off[j]+view[j,0]*dx+view[j,2]*dz
    w=axis(2)
    if w.min()<32:return None
    u=axis(0)*(f/w)+127.5
    v=axis(1)*(f/w)+127.5
    if np.ptp(u)>8:return None
    t,b=v.min(-1),v.max(-1)
    cx=int(np.round(np.mean(u)))
    radius=int(max(2.,min(15.,n*3.5-1.5)))
    if cx<radius+1 or cx+radius>=255:return None
    es=[]
    for img in photos:
        strip=img[:,cx-radius:cx+radius+1].astype(float)
        delta=np.linalg.norm(strip[1:]-strip[:-1],axis=2)
        if delta.max()<2:delta*=255
        edge=np.mean(np.minimum(1.,delta/52.),axis=1)
        es.append(np.convolve(edge,[.16,.68,.16],'same'))
    es=np.asarray(es)
    def val(v):
        # The two packet edges remain fixed in the wrist frame. Relax by
        # one pixel for pad compliance throughout acceleration and braking.
        return np.stack([np.interp(v-.5,np.arange(len(edge)),edge,left=0,right=0) for edge in es])
    a=val(t);b0=val(b)
    def merge(y):
        return (.68*np.mean(y,axis=0)+.22*y.min(0)+.1*y.max(0))
    edge=np.sqrt(merge(a)*merge(b0))
    fit=edge - np.abs(x[:,None])*.001 -np.abs(h[None,:]+1.)*.013
    if prior is not None:
        fit-=np.minimum(.30,np.abs(x[:,None]-prior)*.034)
    i,j=np.unravel_index(fit.argmax(),fit.shape)
    next_=fit[np.abs(x-x[i])>2.5].max()
    score=fit[i,j]-next_
    if min(merge(a)[i,j],merge(b0)[i,j])<.115 or score<.023 or abs(x[i])>17.5:
        return None
    return float(x[i]),float(score)


def _end_walls(grey,shade,u,w,scale,h,half):
    # The end of the rim switches from neutral material to a dark or coloured
    # background past the end. Check the two corners independently of the grip.
    trial=np.arange(-11.,11.1,.5)
    support=[]
    for side in (-1.,1.):
        along=side*np.array([-16.,-9.,-7.,-4.,-1.5,1.5,3.])
        xs=np.rint((trial[:,None]+side*h+along)*scale+u).astype(int)
        across=np.arange(half-11.,half-5.5,.5)
        curve=[]
        for end in (-1.,1.):
            rows=np.rint(end*across*scale+w).astype(int)
            val=grey[rows[:,None,None],xs]
            valid=shade[rows[:,None,None],xs].all(-1)
            rim=np.minimum(val[:,:,3],val[:,:,4])
            out=np.maximum(val[:,:,5],val[:,:,6])
            diff=np.clip((rim-out-14.)/70.,0.,1.)
            strong=np.clip((rim-42.)/50.,0.,1.)
            inward=np.clip((np.median(val[:,:,:3],axis=2)-34.)/45.,0.,1.)
            good=np.minimum(strong,diff)*valid*(.65+.35*inward)
            curve.append(good.sum(0))
        joint=curve[0]+curve[1]
        i=int(joint.argmax())
        far=joint[abs(trial-trial[i])>=3.]
        # Prefer the centre of a connected peak over either of its shoulders.
        weight=np.maximum(0.,joint-.55*joint[i])*(abs(trial-trial[i])<=2.)
        v=float(trial@weight)/(weight.sum()+1e-6)
        support.append((float(v),float(joint[i]),float(far.max())))
    a,b=sorted(support,key=lambda x:-x[1])
    if a[1]<7. or a[2]>.22*a[1] or not 4.9<abs(a[0])<9.6:return 0.
    if b[1]>3. and abs(a[0]-b[0])>2.5:return 0.
    return a[0]


def _long_edges(rgb,eef,state,pose,half):
    """Fit both rim edges in the calibrated wrist view, in millimetres."""
    from .angled_source import inverse_plane,cv2
    if cv2 is None:return
    plane=inverse_plane(state,eef,.77575)
    if plane is None:return
    rot=pose[2]
    a,b=math.cos(rot),math.sin(rot)
    xy=pose[:2]*1000.
    scale=2
    w=int((half+29)*scale)
    u=88*scale
    M=np.array([[a,b],[-b,a]])*scale
    H=np.eye(3)
    H[:2,:2]=M;H[:2,2]=np.array([u,w])-M@xy
    Hp=H@plane[0]
    img=cv2.warpPerspective(rgb,Hp,(2*u,2*w))
    hi=img.max(-1).astype(np.float32)
    lo=img.min(-1).astype(np.float32)
    # The top is achromatic with large contrast against the tabletop.
    white=(lo*np.clip(1.75-2.8*(hi-lo)/np.maximum(hi,1.),0.,1.))
    shade=cv2.warpPerspective(np.ones(rgb.shape[:2],np.uint8),Hp,(2*u,2*w))
    # Sample both long walls in predicted coordinates. Estimate yaw before
    # solving along the normal, as axial field of view can be quite short.
    xs=np.arange(-57.,57.1,1.5)
    rows=np.arange(-20.,20.01,.5)
    hls=(np.array([-1.,1.])[:,None]*half+rows).reshape(-1,1,1)
    uv=(hls+np.array([-3.,-1.6,1.6,3.])[None,None,:])*scale+w
    x=np.rint(xs*scale+u).astype(int)
    y=np.rint(uv).astype(int)
    value=white[y,x[:,None]]
    visible=shade[y,x[:,None]].min(-1)>0.
    s=np.stack([np.minimum(d[:,:,0],d[:,:,1])-np.maximum(d[:,:,2],d[:,:,3]) for d in (value[:len(rows),:,::-1],value[len(rows):])])
    s=np.clip((s-25.)/64.,0.,1.)*visible.reshape(s.shape)
    # Give more weight to the steep part of the intensity gradient.
    ids=np.rint(hls[:,:,0]*scale+w).astype(int)
    g=white[ids-2,x]-white[ids+2,x]
    weight=np.clip(g.reshape(s.shape)*np.array([-1.,1.])[:,None,None]/135.,0.,1.)
    s*=.35+.65*weight
    angles=np.deg2rad(np.arange(-14.,14.01,.5))
    shifts=np.arange(-13.,13.01,.5)
    rel=np.tan(angles)[:,None]*xs
    delta=(1/np.cos(angles)-1.)*half
    xx=np.arange(len(xs))
    fit=[]
    for side,sc in zip((-1.,1.),s):
        rr=shifts[None,:,None]+rel[:,None,:]+side*delta[:,None,None]
        j=np.rint((rr-rows[0])*2.).astype(int).clip(0,len(rows)-1)
        fit.append(sc[j,xx].sum(-1))
    joint=fit[0]+fit[1]+.5*np.minimum(fit[0],fit[1])
    i,j=np.unravel_index(np.argmax(joint),joint.shape)
    cs=np.array([q[i,j] for q in fit])
    turn=np.degrees(angles[i])
    offset=shifts[j]*math.cos(angles[i])
    axial=0.
    # Only trust one visible end if both long sides agree with the
    # observed yaw and transverse position. The other end can be off screen.
    if min(cs)>49. and abs(turn)<2.5 and abs(offset)<2. and 60.<=pose[3]*1000.<=65.:
        axial=_end_walls(white,shade,u,w,scale,pose[3]*1000.+6.,half)
    return turn,offset,axial,*cs

def correct_moved_sides(policy,observation):
    rgb=observation.get('observation.images.left_wrist')
    if rgb is None or rgb.shape!=(256,256,3):return
    mc=policy._motion_cache
    idx=int(mc.sel_col_idx)//2
    before=_array(policy.state["target_geometry"]).reshape(2,7)[idx].copy()
    half=before[4]*1000.+6.
    if (half<38. or half>65. or np.max(np.abs(before[:3]-mc.box_pose[:3]))>.001):return
    estimate=_long_edges(rgb,observation['observation.eef_pose'],policy.state,before,half)
    if estimate is None:return
    turn,offset,axial,left,right=estimate
    # A large shift and rotation can cut both long edges short.
    # Require evidence on each visible edge and a matching relative
    # displacement before reacquiring at hover.
    partial=(mc.known_boxes>1.5 and abs(turn)>6. and abs(offset)>5.
             and min(left,right)>19. and left+right>48.)
    if ((min(left,right)<42. and not partial) or (not axial and max(abs(turn),abs(offset))<5.) or
            abs(turn)>13.5 or abs(offset)>12.5):return
    # Both walls must independently support the same correction. Re-enter
    # transport at height so that the rotation ends before the descent.
    pose=before.copy()
    if axial:
        turn=offset=0.
        pose[:2]+=axial*.001*np.array([math.cos(pose[2]),math.sin(pose[2])])
    pose[2]+=math.radians(turn)
    pose[:2]+=offset*.001*np.array([-math.sin(pose[2]),math.cos(pose[2])])
    from .live_tracking import _update_target
    _update_target(policy,before,pose,idx)
