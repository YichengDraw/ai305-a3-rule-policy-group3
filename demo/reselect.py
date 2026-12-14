"""Revise an approaching pick when a close view resolves several different objects."""
from __future__ import annotations
import math
import numpy as np
from native_nn.v27_fast_actor import _qrot_np
T=19./3.
_WALL_HALF_Y=95.08

def _flat(p):
    return p[4][4]>.62 or abs(p[1])>78.

def _straight(p):
    return abs(p[1])<=13 and p[4][0]>=.51 and p[2]>765

def _lean_reach(phi_deg):
    a=math.radians(abs(phi_deg))
    return 12.5*math.sin(a)+3.17*math.cos(a)

def _lean_intrudes_upright(direction,p,d):
    if abs(p[1])<=18. or direction*p[1]<=0.:
        return False
    return d<3.17+_lean_reach(p[1])+2.2

def _wall_blocked(mid_col,y_local,phi_deg):
    if mid_col is None:
        return False
    wall_dist=_WALL_HALF_Y+math.copysign(1.,phi_deg)*(mid_col+y_local)
    return wall_dist<_lean_reach(phi_deg)+2.2

def _guide_clear(values,dy,phi,mid_col=None):
    side=1. if phi>0. else -1.
    if 46.-side*dy<23.:
        return False
    if mid_col is not None and _WALL_HALF_Y-side*(mid_col+dy)<23.:
        return False
    for p in values:
        if p[3]<=.36:continue
        d=side*(p[0]-dy)
        if d<=3.5:continue
        if p[4][4]>.55 or abs(p[1])>68.:
            if d-12.5<22.:return False
        elif d-(_lean_reach(p[1])+.33)<20.5:
            return False
    return True

def clean_upright_at_aim(v,n):
    """Return True iff the planned regular upright pinch at aim is centered and unobstructed."""
    if n>5 or not v:return False
    zone=[p for p in v if abs(p[0])<(n-1)*4.42+6. and p[3]>.39]
    if n!=len(zone) or not all(_straight(p) for p in zone):
        return False
    close=abs(sum(p[0] for p in zone)/n)
    max_tilt=max(abs(p[1]) for p in zone)
    z_lo,z_hi=zone[0][0],zone[-1][0]
    if close>=1.1 or max_tilt>=4.5:
        return False
    if n>1 and (z_hi-z_lo)<(n-1)*7.6:
        return False
    zone_ids={id(p) for p in zone}
    for p in v:
        if id(p) in zone_ids or p[3]<=.295:continue
        if p[0]<z_lo:
            direction,d=-1,z_lo-p[0]
        else:
            direction,d=1,p[0]-z_hi
        if _flat(p) or abs(p[1])>55.:
            if d<20.:return False
        elif _lean_intrudes_upright(direction,p,d) or d<8.35:
            return False
    return True

def _candidates(v,n,failed=0,survey=None,*,toppled=False,mid_col=None,mode='any',max_phi=None,max_mid_override=None,expand_cap=0):
    # Low scores also count as obstructions but can never be pickup candidates.
    if n>5 or not v:return []
    # Keep the ordinary pinch on well-aligned stacks, including dense stacks.
    zone=[p for p in v if abs(p[0])<(n-1)*4.42+6. and p[3]>.39]
    if not toppled:
        if n==len(zone) and all(_straight(p) for p in zone):
            close=abs(sum(p[0] for p in zone)/n)
            if close<2.75 or (close<4. and not failed):return []
        mixed=any(p[3]>.50 and (_flat(p) or abs(p[1])>17) and abs(p[0])<30 for p in v)
        if not mixed and failed<1:return []
    elif clean_upright_at_aim(v,n):
        return []
    out=[]
    max_k=max(n,min(3,expand_cap)) if (toppled and expand_cap>n and mode!='lean') else n
    for start in range(len(v)):
        for k in range(1,min(max_k,len(v)-start)+1):
            group=v[start:start+k]
            low,high=group[0][0],group[-1][0]
            mid=.5*(low+high)
            upright=all(_straight(p) for p in group)
            if k>n and not upright:continue
            if mode=='upright' and not upright:continue
            if mode=='lean' and upright:continue
            if toppled and upright and mid_col is not None:
                if abs(mid_col+low)>91.5 or abs(mid_col+high)>91.5:continue
            if toppled:
                if upright:
                    mid_lim=36.
                elif max_mid_override is not None:
                    mid_lim=float(max_mid_override)
                else:
                    mid_lim=min(30.,14.+(n-k)*5.+4.*min(failed,4))
            else:
                mid_lim=min(28.,9.+(n-k)*5.+4.5*min(failed,4))
            if abs(mid)>mid_lim:continue
            quality=min(p[3] for p in group)
            if quality<(.50 if n==k else .59):continue
            steep_guide_ok=(
                k==1 and not _flat(group[0]) and 72.<abs(group[0][1])<=76.5
                and group[0][2]>761.8 and group[0][4][4]<=.42
                and (survey is None or survey.visits(mid,group[0][1],1)==0)
                and _guide_clear(v,mid,group[0][1],mid_col)
            )
            if not steep_guide_ok and any(_flat(p) or p[4][4]>.24 or abs(p[1])>72. for p in group):continue
            phi,z,dx=np.mean([[p[1],p[2],p[5]] for p in group],axis=0)
            gap=np.diff([p[0] for p in group])
            if upright:
                if k>1 and (min(gap)<5.75 or max(gap)>10.3):continue
            else:
                if abs(phi)<14 or any(abs(phi-p[1])>11 or (not steep_guide_ok and sum(p[4][1:4])<.61) for p in group):continue
                if toppled:
                    phi_lim=float(max_phi) if max_phi is not None else 66.
                    if abs(phi)>phi_lim:
                        if not (k==1 and abs(phi)<=76.5 and _guide_clear(v,mid,phi,mid_col)):
                            continue
                    if _wall_blocked(mid_col,low if phi>0 else high,phi):continue
                if k>1 and (abs(phi)>51. or np.ptp([p[2] for p in group])>2.3 or
                            min(gap)*math.cos(math.radians(phi))<5.1 or max(gap)*math.cos(math.radians(phi))>9.7):continue
            left=v[start-1] if start else None
            right=v[start+k] if start+k<len(v) else None
            # Allow shallow pieces beneath an upright pinch. On a steep
            # stack choose the exposed end, never a pinched middle row.
            clear=True
            under_flat=False
            min_nbr_d=99.
            for direction,p,edge in ((-1,left,low),(1,right,high)):
                if p is None or p[3]<.295:continue
                d=abs(edge-p[0])
                if _flat(p):
                    if upright:
                        if toppled:
                            if p[2]<764.5:
                                if d<9.:clear=False
                            elif d<15.:clear=False
                            if d<20.:under_flat=True
                        elif d<11.:clear=False
                    else:
                        if d<7.:clear=False
                        if direction*phi<0 and d<20.:under_flat=True
                else:
                    if upright:
                        if toppled:
                            if _lean_intrudes_upright(direction,p,d):clear=False
                            elif abs(p[1])<=15.:
                                if d<8.35:clear=False
                                min_nbr_d=min(min_nbr_d,d)
                            else:
                                if d<9.3:clear=False
                                if abs(p[1])>55. and p[2]<766.5 and d<20.:under_flat=True
                                else:min_nbr_d=min(min_nbr_d,d)
                        elif d<9.3:clear=False
                    else:
                        if toppled and direction*phi<0 and p[1]*phi>0 and abs(p[1])>=abs(phi)+8.:
                            if d<10.5:clear=False
                            if abs(p[1])>=62. and d<20.:under_flat=True
                        elif d<(11.5 if direction*phi<0 else 15.):
                            clear=False
            if not clear:continue
            if not upright and abs(dx)>4.:continue
            if upright and n==k:
                if not toppled and abs(mid)<2.6:continue
                if toppled and abs(mid)<1.1 and max(abs(p[1]) for p in group)<4.5 and not under_flat and not (k>1 and (high-low)<(k-1)*7.6):
                    continue
            visits=survey.visits(mid,phi,k) if survey is not None else 0
            if visits>=2:continue
            if toppled:
                if upright:
                    penalty=visits*12.+abs(mid)*.22+max(0,n-k)*2.2-max(0,k-1)*1.4-2.*quality
                else:
                    penalty=visits*12.+12.+abs(mid)*.42+max(0,n-k)*3.6+max(0,abs(phi)-15.)*.10+max(0,abs(phi)-46.)*.25-2.*quality
            else:
                penalty=visits*12.+abs(mid)*.48+(n-k)*3.6+max(0,abs(phi)-15.)*.095+(0. if upright else 2.4)-2.*quality
            out.append((penalty,k,float(mid),float(phi),float(z),float(dx),quality,upright,high-low,under_flat,min_nbr_d))
    out.sort(key=lambda item:item[0])
    return out

def packet(v,n,failed=0,survey=None,*,toppled=False,mid_col=None,mode='any',max_phi=None,max_mid_override=None,expand_cap=0):
    cands=_candidates(
        v,n,failed,survey,
        toppled=toppled,mid_col=mid_col,mode=mode,
        max_phi=max_phi,max_mid_override=max_mid_override,expand_cap=expand_cap,
    )
    return cands[0][:9] if cands else None

def update(policy,k,y):
    """Use just k of the reserved slots. Keep the first placement edge fixed."""
    state=policy.state;mc=policy._motion_cache
    old=round(mc.count)
    if k==old:return True
    selected=np.flatnonzero(state['selected_source'][0].detach().cpu().numpy()>.5)
    target=np.flatnonzero(state['selected_target'][0].detach().cpu().numpy()>.5)
    if len(selected)!=old or len(target)!=old or old<=k or k<1:return False
    if target[0]//10!=target[-1]//10 or selected[0]//20!=selected[-1]//20:return False
    if policy._pending_placement is None or policy._over_gap:return False
    b,c,lo,hi=policy._pending_placement
    if b*2+c!=target[0]//10:return False
    # The same end of the gap remains clear for additional picks.
    delta=-(old-k)*T*.0005
    yaw=float(mc.box_pose[2])
    offset=delta*np.array([-math.sin(yaw),math.cos(yaw),0.])
    dy=(y-float(state['source_xy'][0,1]))*1.e3
    rows=(selected%20-9.5)*(T+2.5)
    i=min(range(old+1-k),key=lambda j:abs(np.mean(rows[j:j+k])-dy))
    for key,inds in (('selected_source',selected[i:i+k]),('selected_target',target[:k])):
        sel=state[key].clone()
        sel.zero_()
        sel[0,inds.tolist()]=1.
        state[key]=sel
    mc.place+=offset
    mc.target_anchor+=offset
    mc.placement_local_y+=delta
    mc.release_limit=min(mc.release_limit,(k*T+2.6-5.3616)/85.)
    mc.count=float(k)
    policy._pending_placement=(b,c,lo,hi+delta*2.)
    for key in ('place','target_anchor','placement_local_y','count','release_limit'):
        tensor=state[key]
        state[key]=tensor.new_tensor(getattr(mc,key)).reshape_as(tensor)
    return True

def _elevate_upright_over_flat(policy,count,gap_delta):
    from .demo_policy import (
        _DEBRIS_CLEAR_PAD_Z,
        _DEBRIS_MAX_PINCH_Z,
        _elevate_grasp_z_np,
        _grasp_z_reach_ok,
        _pad_bottom_z,
    )
    mc=policy._motion_cache
    state=policy.state
    nom_w=count*(T*.001)+max(0,count-1)*.0025+.0015+gap_delta
    ins_open=float(np.clip((nom_w-.0053616)/.085,0.,1.))
    pad_bot=_pad_bottom_z(np.concatenate((mc.pick,mc.pick_q)),ins_open)
    need_dz=_DEBRIS_CLEAR_PAD_Z-pad_bot
    max_dz=min(.0070,_DEBRIS_MAX_PINCH_Z-float(mc.grasp_pinch[2]))
    dz=min(need_dz,max_dz)
    if dz<=.0005:return
    p_new,pl_new,gp_new,gl_new=_elevate_grasp_z_np(
        mc.pick,mc.pick_q,mc.place,mc.place_q,mc.grasp_pinch,dz
    )
    if not _grasp_z_reach_ok(mc.pick,mc.pick_q,mc.place,mc.place_q,p_new,pl_new,mc.transport_lowered):
        return
    mc.pick[:]=p_new
    mc.place[:]=pl_new
    mc.grasp_pinch[:]=gp_new
    mc.group_local[:]=gl_new
    for key,val in (('pick',p_new),('place',pl_new),('grasp_pinch',gp_new)):
        tensor=state[key]
        state[key]=tensor.new_tensor(val.reshape(1,-1))
    policy._debris_pinch_dz=float(getattr(policy,'_debris_pinch_dz',0.))+dz
    policy._debris_lift_used=float(getattr(policy,'_debris_lift_used',0.))+dz

def place_fingers(policy,center,k,values,*,toppled=False,mid_col=None,mode='any',max_phi=None,max_mid_override=None):
    mc=policy._motion_cache
    expand_cap=0
    if toppled and mode!='lean' and k<3:
        from .bundle import room
        expand_cap=room(policy)
    cands=_candidates(
        values,k,policy._source_memory.total_failures,policy._survey,
        toppled=toppled,mid_col=mid_col,mode=mode,
        max_phi=max_phi,max_mid_override=max_mid_override,expand_cap=expand_cap,
    )
    if not cands:return False
    for opt in cands:
        _,count,dy,phi,z,dx,conf,up,width,under_flat,min_nbr_d=opt
        y=center[1]+dy*.001
        if up and toppled and abs(dy)>12.:
            from .transport_geometry import _arm_pose_reachable_7dof as reach_ok
            cand_pick=mc.pick.copy()
            cand_pick[1]=y-_qrot_np(mc.pick_q,mc.group_local)[1]
            if not (reach_ok(cand_pick,mc.pick_q,radial_slack=-.002)
                    and reach_ok(cand_pick+np.array([0.,0.,.024]),mc.pick_q,radial_slack=-.002)):
                continue
        if count>k:
            from .bundle import expand
            if not expand(policy,count,y):continue
        elif not update(policy,count,y):
            continue
        policy._survey.aim(policy,dy,phi,count)
        policy._grasp_reading=('center' if up else 'slope',k,count,round(dy,1),round(phi,1),round(conf,2))
        if not up and count==1 and 58.<abs(phi)<=76.5 and not policy._survey.visits(dy,phi,count):
            # Slide the exposed foot a few mm towards the ledge. This lets the
            # wrist grasp the thin edge even when a matched wrist angle is unreachable.
            can_guide=_guide_clear(values,dy,phi,mid_col) if toppled else (
                min([d for d in (np.sign(phi)*(p[0]-dy) for p in values if p[3]>.36) if d>3.5]+[46.-np.sign(phi)*dy])>=23.
            )
            if can_guide:
                from .roll_pinch import guide
                x=center[0]+np.clip(dx,-2.,2.)*.0005
                if guide(policy,x,center[1]+dy*.001,phi):return True
        if up:
            mc.pick[1]=y-_qrot_np(mc.pick_q,mc.group_local)[1]
            state=policy.state
            state['pick']=state['pick'].new_tensor(mc.pick[None])
            policy._wrist_pick_y_target=float(mc.pick[1])
            policy._wrist_preclose_shift=abs(dy)>.5
            policy._wrist_span_active=True
            if toppled:
                a=math.radians(abs(phi))
                extra_tilt=max(0.,T*(math.cos(a)-1.)+18.*math.sin(a)) if abs(phi)>4. else 0.
                raw_delta=width-(count-1)*(T+2.5)+1.5+extra_tilt
                if min_nbr_d<18.:
                    nom_mm=count*T+(count-1)*2.5+1.5
                    max_gap_mm=width+2.*(min_nbr_d-4.52)
                    raw_delta=min(raw_delta,max_gap_mm-nom_mm)
                lo_clip=-4.5 if count>=2 else -2.0
                hi_clip=4.8 if count==1 else 3.2
                gap_delta=.001*float(np.clip(raw_delta,lo_clip,hi_clip))
                policy._wrist_gap_delta=gap_delta
                if under_flat:
                    _elevate_upright_over_flat(policy,count,gap_delta)
            else:
                policy._wrist_gap_delta=.001*float(np.clip(width-(count-1)*(T+2.5)+1.5,-3.,2.))
            return True
        tilted(policy,center,dy,phi,z,dx,count,toppled=toppled,under_flat=under_flat)
        return True
    return False

def tilted(policy,center,y,phi,z,dx,k,*,toppled=False,under_flat=False):
    from .roll_pinch import setup
    a=math.radians(abs(phi))
    h=756.+12.5*math.cos(a)+T*.5*math.sin(a)
    z=np.clip(.72*z+.28*h,762.,770.)
    steep_single=bool(toppled and k==1 and abs(phi)>48.)
    max_grip=42. if steep_single else 34.
    grip=math.copysign(min(max_grip,.85*abs(phi)),phi)
    shift=np.clip((abs(phi)-33.)/14.,0.,1.) if k==1 else 0.
    y_shift=1.3+(0.08*(abs(phi)-48.) if steep_single else 0.)
    y-=shift*math.copysign(y_shift,phi)
    z+=shift*(.85*np.clip(h-z,-2.0,2.0)+.8)
    opening=13.+shift+(k-1)*7.7
    if not steep_single and k==1 and abs(phi)>53.:
        wide=min(16.0,14.0+.35*(abs(phi)-53.))
        if wide>opening:
            z+=.5*(wide-opening)*math.sin(math.radians(abs(grip)))
            opening=wide
    if steep_single:
        delta_rad=math.radians(max(0.,abs(phi)-abs(grip)))
        proj=T*math.cos(delta_rad)+18.*math.sin(delta_rad)
        margin=4.4 if abs(phi)>=56. else 3.2
        opening=max(opening,min(19.,proj+margin))
        min_low_tip=763.0 if under_flat else 759.2
        z_need=min_low_tip+.5*opening*math.sin(math.radians(abs(grip)))
        z_cap=756.+25.*math.cos(a)+2.0
        if z_need>z:
            z=min(z_need,max(z,z_cap))
    xyz=np.array([center[0]+np.clip(dx,-2.,2.)*.0005,center[1]+y*.001,z*.001])
    # When the same edge slipped once, open before approaching and
    # use a slightly shallower diagonal so the lower pad clears the tray.
    retry=bool(policy._survey.focus and policy._survey.visits(policy._survey.focus[1]-policy._survey.observed[1],phi,k))
    if retry:
        grip*=.79
        xyz[1]-=.00085*math.copysign(1.,phi)
        xyz[2]+=.00115
    setup(policy,xyz,math.radians(grip),pad=0.,opening=opening+retry*2.)
