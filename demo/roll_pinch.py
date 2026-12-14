"""Align the pads to an exposed end of a leaning cookie before the pinch."""
from __future__ import annotations
import numpy as np
import math
from native_nn.v27_fast_actor import _qrot_np, _qmul_np, _qerr_local_np, _PAD_OFFSET

def _approach(mc,xyz,local,rot,qz,at):
    """Look for an insertion that can be followed by a vertical lift.

    Move along the long edge first. If a slanted wrist still hits its
    limit, use a shallower roll while keeping the placement anchor fixed.
    """
    from .transport_geometry import _arm_pose_reachable_7dof as ok
    from native_nn.v27_fast_actor import _qconj_np
    for step in (0.,5.,10.,15.):
        a=rot-math.copysign(math.radians(step),rot)
        if step and abs(rot)-math.radians(step)<math.radians(17.):break
        part=np.array([math.cos(a*.5),math.sin(a*.5),0.,0.])
        turn=_qmul_np(qz,part)
        q=_qmul_np(turn,mc.pick_q)
        axis=_qrot_np(turn,np.array([0.,0.,1.]))
        across=_qrot_np(_qconj_np(q),np.array([1.,0.,0.]))
        for dx in (0.,-.008,.007,-.013):
            gl=local-dx*across
            point=xyz-_qrot_np(q,gl)
            mid=point+.017*axis
            top=point+.029*axis
            top[2]=max(.803,top[2])
            if not all(ok(p,q,radial_slack=-.002) for p in (point,mid,top,point+[0.,0.,.045])):continue
            if dx!=0 and not ok(at-_qrot_np(mc.place_q,gl),mc.place_q,radial_slack=-.002):continue
            return part,q,gl,step
    return None

def _pitched_approach(mc,xyz,pad,rot,at):
    """Find a steeper matched world-Y pitch for far-column negative-roll picks when fixed pitch stalls."""
    from .stand import attitude, pitch_of
    from .transport_geometry import _arm_pose_reachable_7dof as ok
    from native_nn.v27_fast_actor import _qconj_np
    zt=_qrot_np(mc.place_q,np.array([0.,0.,1.]))
    if abs(float(zt[2]))>.85:return None
    yaw=math.atan2(float(zt[1]),float(zt[0]))
    qz_pl=np.array([math.cos(yaw*.5),0.,0.,math.sin(yaw*.5)])
    bp=max(-42.,min(0.,round(float(pitch_of(mc.pick_q)))))
    steeper=[p for p in (-22.,-26.,-30.,-34.,-38.,-42.) if p<bp-1.5]
    milder=[p for p in (-20.,-25.,-30.,-35.) if p>bp+1.5]
    pitches=[bp]+steeper+milder
    z_hovs=(.045,) if mc.transport_lowered>.5 else (.082,.045)
    # A slight roll changes the wrist joint angle at the tray while
    # preserving the long-axis heading. Always try exact upright first.
    for roll_off, z_hov in ((phi, h) for phi in (0., -2., 2., -4., 4.) for h in z_hovs):
        for step in (0.,5.,10.,14.):
            a=rot-math.copysign(math.radians(step),rot)
            if step and abs(a)<math.radians(17.):break
            part=np.array([math.cos(a*.5),math.sin(a*.5),0.,0.])
            axis=_qrot_np(part,np.array([0.,0.,1.]))
            for p_deg in pitches:
                q_base=attitude(0.,p_deg)
                q=_qmul_np(part,q_base)
                if float(np.dot(mc.pick_q,q))<0.:q=-q
                q_place=_qmul_np(qz_pl,attitude(roll_off,p_deg))
                if float(np.dot(mc.place_q,q_place))<0.:q_place=-q_place
                across=_qrot_np(_qconj_np(q),np.array([1.,0.,0.]))
                xyz_adj=xyz.copy()
                if -p_deg>18.:
                    dz_r=max(0.,10.*math.sin(math.radians(-p_deg))*math.cos(abs(a))-2.2)*.001
                    xyz_adj[2]+=dz_r
                    xyz_adj[1]-=math.copysign(dz_r*math.tan(min(math.radians(53.),abs(a)*1.45)),a)
                for dx in (0.,-.006,-.010,-.014):
                    gl=np.array([0.,.002074+pad*.001,0.],dtype=float)-dx*across
                    point=xyz_adj-_qrot_np(q,gl)
                    mid=point+.017*axis
                    top=point+.029*axis
                    top[2]=max(.803,float(top[2]))
                    lift=point+np.array([0.,0.,.045])
                    if not all(ok(p,q,radial_slack=-.003,cut_slack=-.005) for p in (point,mid,top,lift)):continue
                    place_eef=at-_qrot_np(q_place,gl)
                    place_probes=(place_eef,place_eef+np.array([0.,0.,.045])) if z_hov<=.05 else (
                        place_eef,place_eef+np.array([0.,0.,.045]),place_eef+np.array([0.,0.,z_hov])
                    )
                    if not all(ok(p,q_place,radial_slack=-.002,cut_slack=-.005) for p in place_probes):continue
                    return part,q,q_place,gl,xyz_adj,step,(z_hov<=.05 and mc.transport_lowered<=.5)
    return None

def can_setup(policy, xyz, roll, pad=0.):
    """Verify 7-DoF reachability for a single-piece roll_pinch without mutating state."""
    mc=policy._motion_cache
    if not mc.valid or mc.phase_idx!=3 or not .5<mc.count<4.5:return False
    xyz=np.asarray(xyz,dtype=float)
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    if mc.count>1.5:
        yaw_b=float(mc.box_pose[2])
        delta=-(round(mc.count)-1)*(19./6000.)
        at=at+delta*np.array([-math.sin(yaw_b),math.cos(yaw_b),0.])
    gl=mc.group_local.copy()
    gl[1]=.002074+pad*.001
    qz=np.array([1.,0.,0.,0.])
    if _approach(mc,xyz,gl,float(roll),qz,at) is not None:return True
    return _pitched_approach(mc,xyz,pad,float(roll),at) is not None

def can_setup_group(policy, xyz, roll, count, pad=0.):
    """Verify 7-DoF reachability for a multi-piece group roll_pinch without mutating state."""
    mc=policy._motion_cache
    if not mc.valid or mc.phase_idx!=3 or not .5<mc.count<4.5:return False
    xyz=np.asarray(xyz,dtype=float)
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    if round(count)!=round(mc.count):
        yaw_b=float(mc.box_pose[2])
        delta=(round(count)-round(mc.count))*(19./6000.)
        at=at+delta*np.array([-math.sin(yaw_b),math.cos(yaw_b),0.])
    gl=mc.group_local.copy()
    gl[1]=.002074+pad*.001
    qz=np.array([1.,0.,0.,0.])
    return _approach(mc,xyz,gl,float(roll),qz,at) is not None

def can_setup_peel(policy, xyz, roll, pad=0., max_less=0.):
    """Verify 7-DoF reachability for a single-piece top-peel at the planned roll."""
    mc=policy._motion_cache
    if not mc.valid or mc.phase_idx!=3 or not .5<mc.count<4.5:return False
    xyz=np.asarray(xyz,dtype=float)
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    if mc.count>1.5:
        yaw_b=float(mc.box_pose[2])
        delta=-(round(mc.count)-1)*(19./6000.)
        at=at+delta*np.array([-math.sin(yaw_b),math.cos(yaw_b),0.])
    gl=mc.group_local.copy()
    gl[1]=.002074+pad*.001
    qz=np.array([1.,0.,0.,0.])
    plan=_approach(mc,xyz,gl,float(roll),qz,at)
    return plan is not None and float(plan[3])<=max_less

def check_pair(policy,obs):
    """Long, stable 2-piece contact on a planned single. Expand the target
    only if both pieces fit and there is no neighbouring prefill in the way."""
    mc=policy._motion_cache
    if mc.count>1.5 or mc.age<7. or mc.age>48. or not policy._source_memory.has_failures:return
    gap=5.3616+85.*float(obs['observation.state'][7])
    f0,f1=obs['observation.force'][12:14]
    if not (12.43<gap<12.97 and .23<min(f0,f1) and max(f0,f1)<7.5):
        policy._survey.pair_hits=0
        return
    s=policy._survey
    s.pair_hits+=1
    if s.pair_hits==5:
        from .bundle import expand
        y=float((mc.pick+_qrot_np(mc.pick_q,mc.group_local))[1])
        if expand(policy,2,y):
            mc.opening=min(mc.opening,(gap-5.3616-.28)/85.)
            mc.phase_idx,mc.age,mc.stable=6,0.,0.
            policy._test_grip=None

def setup(policy, xyz, roll, angle=0., finger=0., pad=1.5, opening=11., correction=1.):
    mc=policy._motion_cache
    if not mc.valid or mc.phase_idx!=3 or not .5<mc.count<4.5:return
    policy._group_unroll=None
    base_pick_q=mc.pick_q.copy()
    # Grip axis follows the thin side of the visible piece. Maintain the
    # commanded placement centre across changes of the tool-to-object offset.
    roll=float(roll)*correction
    qx=np.array([math.cos(roll/2),math.sin(roll/2),0.,0.])
    qz=np.array([math.cos(angle/2),0.,0.,math.sin(angle/2)])
    q=_qmul_np(_qmul_np(qz,qx),mc.pick_q)
    if float(np.dot(mc.pick_q,q))<0:q=-q
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    gl=mc.group_local.copy()
    gl[1]=.002074+pad*.001
    gl[0]+=finger*.001
    # Propping already has a paired placement / reach planner of its own.
    xyz=np.asarray(xyz,dtype=float).copy()
    if abs(roll)>.24 and (policy._grasp_reading or [''])[0] not in ('prop','stack','regrip'):
        plan=_approach(mc,xyz,gl,roll,qz,at)
        if plan is not None:
            qx,q,gl,less=plan
            opening+=min(2.,.10*less)
            if float(np.dot(mc.pick_q,q))<0:q=-q
        elif abs(angle)<1.e-6 and mc.count<1.5:
            pplan=_pitched_approach(mc,xyz,pad,roll,at)
            if pplan is not None:
                qx,q,q_place,gl,xyz,less,need_lower=pplan
                opening+=min(2.,.10*less)
                if float(np.dot(mc.pick_q,q))<0:q=-q
                mc.place_q[:]=q_place
                t_pq=policy.state['place_q']
                policy.state['place_q']=t_pq.new_tensor(q_place.reshape(1,-1))
                policy._decouple_place_q=False
                if need_lower:
                    mc.transport_lowered=1.0
                    t_tl=policy.state['transport_lowered']
                    policy.state['transport_lowered']=t_tl.new_full(t_tl.shape,1.0)
    mc.group_local[:]=gl
    mc.pick_q[:]=q
    mc.pick[:]=xyz-_qrot_np(q,gl)
    mc.place[:]=at-_qrot_np(mc.place_q,gl)
    mc.grasp_pinch[:]=_qrot_np(q,_PAD_OFFSET-gl)
    mc.source_shift[:]=0.
    for key,value in (('pick',mc.pick),('place',mc.place),('pick_q',q),('grasp_pinch',mc.grasp_pinch),('source_shift',mc.source_shift)):
        t=policy.state[key]
        policy.state[key]=t.new_tensor(value.reshape(1,-1))
    axis=_qrot_np(_qmul_np(qz,qx),np.array([0.,0.,1.]))
    policy._rolling=dict(t=0,stage=0,axis=axis,opening=(opening-5.3616)/85.)
    policy._align_single=None
    policy._test_grip=0
    if (policy._grasp_reading or [''])[0]=='group' and mc.count>=1.5 and abs(roll)>.08:
        policy._group_unroll=base_pick_q
    policy._stall_grip=0
    policy._wrist_span_active=False
    policy._wrist_preclose_shift=False
    policy._tilt_clearance=False

def guide(policy,x,y,phi):
    from .stand import goal,pitch_of
    mc=policy._motion_cache
    pitch=round(pitch_of(mc.pick_q))
    side=1. if phi>0. else -1.
    # At high speed the leaning edge can ride over a short sweep.
    # The steeper wrist approaches already bring that edge further in.
    reach = 65. if phi < 0. and pitch >= -12 and x > .135 and policy._hw_speed > 2.5 else 67.
    back=6.5 if abs(phi)<reach else 8.5
    bias,h=(-1.35,.85) if back<8 else (-1.9,1.75)
    pos_y=y*1e3
    cmds=[]
    for offset,height,v,cap in [(15.8,785.,7.,22),(15.8,757.5,3.8,17),
                               (12.5-back,757.5,1.5,14),(14.6,760.5,2.5,9),
                               (14.6,792.,5.,13)]:
        task=goal(1000.*x,pos_y+side*(offset+4.),height,0.,6.,pitch)
        cmds.append((task,v,cap))
    xyz=np.array([x,y+side*(bias-back)*.001,(765.5+h)*.001])
    setup(policy,xyz,math.radians(34.*side),pad=0.,opening=14.)
    if policy._rolling is None:return False
    policy._rolling.update(guide=cmds,left=0)
    policy._grasp_reading=('guide',round(phi,1),round(pos_y,2),side*back)
    return True

def advance(policy,obs):
    task=policy._rolling
    mc=policy._motion_cache
    if not mc.valid or mc.phase_idx!=3:
        policy._rolling=None
        return
    eef=obs['observation.eef_pose']
    hand=obs['observation.state'][7]
    force=max(obs['observation.force'][12:14])
    while task.get("guide"):
        from .stand import reach
        item,v,cap=task["guide"][0]
        cmd,r,w=reach(obs,item,speed=max(1.,policy._hw_speed),v=v)
        if (r<.00045 and w<.03 and abs(hand-.008)<.015) or task["left"]>=cap:
            task["guide"].pop(0)
            task["left"]=0
            continue
        if force>22. or (r>.012 and task["left"]>=cap-1):
            policy._rolling=None
            mc.phase_idx=4
            mc.age=225.
            mc.stable=0.
            return
        task["left"]+=1
        policy.forward_count+=1
        return cmd
    task['t']+=1
    a=task['axis']
    target=mc.pick.copy()
    stage=task['stage']
    grip=task['opening']
    speed=max(1.,policy._hw_speed)
    w=_qerr_local_np(eef[3:7],mc.pick_q)
    dtheta=np.linalg.norm(w)
    if stage==0:
        target+=.029*a
        target[2]=max(.803,target[2])
        if dtheta>.16:grip=max(grip,.165)
    elif stage==1:
        target+=.017*a
    diff=target-eef[:3]
    dist=np.linalg.norm(diff)
    # A slanted tool can reach the grasp even if the high approach point
    # lies just outside its wrist cone. Close the remaining angle on the
    # way down while both fingers are clear of the stock.
    if (stage==0 and task['t']>=18 and dist<.010 and dtheta<.235
            and eef[2]>.795 and abs(hand-grip)<.018):
        task['stage']=1
    elif (stage==1 and task['t']>=28 and dist<.0045 and dtheta<.125
            and eef[2]>.778 and abs(hand-grip)<.017):
        task['stage']=2
    elif stage<2 and dist<.0015 and dtheta<.038 and abs(hand-grip)<.016:
        task['stage']+=1
    elif (stage==2 and (dist<.00055 or (dist<.004 and force>1.4) or force>22.)) or task['t']>=64:
        policy._rolling=None
        if stage<2 or dist>.004 or dtheta>.115 or force>22.:
            # At a wall a steep regrip can run out of swivel or stop on
            # the rim. Back off and use a shallow approach once.
            if 'shallower' in task and (stage<2 or dist>.006):
                goal,angle,qp,qt,gl=task['shallower']
                at=mc.place+_qrot_np(mc.place_q,mc.group_local)
                mc.pick_q[:]=qp
                mc.place_q[:]=qt
                mc.group_local[:]=gl
                mc.place[:]=at-_qrot_np(qt,gl)
                t=policy.state['place_q']
                policy.state['place_q']=t.new_tensor(qt.reshape(1,-1))
                setup(policy,goal,angle,pad=0.,opening=11.)
                return advance(policy,obs)
            mc.phase_idx=5
            mc.age=225.
        else:
            mc.phase_idx=5
            mc.age=0.
            mc.opening=grip
        mc.stable=0.
        return
    action=np.zeros(14)
    action[13]=1.
    action[:3]=diff*min(.54,(.006 if stage<2 else .00265)/max(.00001,dist))/(.025*speed)
    action[3:6]=w*min(.7,.051/max(.00001,dtheta))/(.1*speed)
    action[6]=2.*grip-1.
    policy.forward_count+=1
    return action

def unlock(policy,obs):
    """Test a small lift if two fingers contact the tilted piece before fully closing."""
    mc=policy._motion_cache
    unroll=getattr(policy,'_group_unroll',None)
    if unroll is not None:
        is_group=(policy._grasp_reading or [''])[0]=='group'
        if (not mc.valid or not is_group or mc.count<1.5
                or mc.phase_idx not in (3,5,6,7,8)):
            policy._group_unroll=None
            unroll=None
        elif mc.phase_idx==8:
            # A rolled group pinch aligns the leaning pieces flush to the parallel
            # pads, so in the tool frame they match the unrolled pick orientation.
            # Restore pick_q before Phase 8 transport conditioners evaluate tilt.
            q_ref=np.asarray(unroll,dtype=float)
            if float(np.dot(mc.pick_q,q_ref))<0.:
                q_ref=-q_ref
            mc.pick_q[:]=q_ref
            mc.grasp_pinch[:]=_qrot_np(q_ref,_PAD_OFFSET-mc.group_local)
            for key,value in (('pick_q',mc.pick_q),('grasp_pinch',mc.grasp_pinch)):
                t=policy.state[key]
                policy.state[key]=t.new_tensor(value.reshape(1,-1))
            policy._group_unroll=None
            policy._test_grip=None
            policy._stall_grip=0
            return
        elif mc.phase_idx in (6,7):
            policy._test_grip=-1
            return
    if not mc.valid or mc.phase_idx!=5 or not .5<mc.count<4.5:
        policy._test_grip=None
        return
    if policy._test_grip<0:
        policy._test_grip=0
    f0,f1=obs["observation.force"][12:14]
    gap=5.3616+85.*float(obs["observation.state"][7])
    # For a bundle the projected width is greater by one thickness
    # per extra piece. Brief bilateral contact is required in all cases.
    extra=max(0,round(mc.count)-1)
    residual=gap-(19./3.)*extra
    if mc.age>6 and 7.06<=residual<=9.35+.35*extra and min(f0,f1)>.23 and max(f0,f1)<5.+extra:
        policy._test_grip+=1
    else:
        policy._test_grip=0
    # With the fingers still oblique, a stable broad contact may need
    # unloading before the thin side can settle between the pads.
    broad=(extra==0 and mc.age>13 and 7.25<gap<11.85 and min(f0,f1)>.48
           and max(f0,f1)<9.5 and abs(f0-f1)<6.5)
    # Break the phase-5 bilateral-contact deadlock when wanted_force is met
    # while max_force>=2.2 stops further closure before packet_compact.
    # After levering off an edge the pad must finish closing on
    # the narrow face. A premature lift rolls the piece along the pad.
    wait = 47 if (policy._grasp_reading or ('',))[0] == 'regrip' else 24
    if extra==0 and mc.age>wait and 7.25<gap<13.4 and min(f0,f1)>.17 and 2.15<=max(f0,f1)<12.0:
        policy._stall_grip=getattr(policy,'_stall_grip',0)+1
    else:
        policy._stall_grip=0
    if policy._test_grip>=3 or broad or policy._stall_grip>=6:
        mc.phase_idx=6
        mc.age=0.
        mc.stable=0.
        mc.opening=min(mc.opening,(gap-5.3616-.36)/85.)
        policy._test_grip=-1 if unroll is not None else None
        policy._stall_grip=0
