"""Revise an approaching pick when a close view resolves several different objects."""
from __future__ import annotations
import math
import numpy as np
from native_nn.v27_fast_actor import _qrot_np
T=19./3.

def packet(v,n,failed=0,survey=None):
    # Low scores also count as obstructions but can never be pickup candidates.
    if n>5 or not v:return None
    def flat(p):
        return p[4][4]>.62 or abs(p[1])>78.
    def straight(p):
        return abs(p[1])<=13 and p[4][0]>=.51 and p[2]>765
    # Keep the ordinary pinch on well-aligned stacks, including dense stacks.
    zone=[p for p in v if abs(p[0])<(n-1)*4.42+6. and p[3]>.39]
    if n==len(zone) and all(straight(p)for p in zone):
        close=abs(sum(p[0] for p in zone)/n)
        if close<2.75 or (close<4. and not failed):return None
    mixed=any(p[3]>.50 and (flat(p) or abs(p[1])>17)and abs(p[0])<30 for p in v)
    if not mixed and failed<1:return None
    best=None
    for start in range(len(v)):
        for k in range(1,min(n,len(v)-start)+1):
            group=v[start:start+k]
            low,high=group[0][0],group[-1][0]
            mid=.5*(low+high)
            if abs(mid)>min(28.,9.+(n-k)*5.+4.5*min(failed,4)):continue
            quality=min(p[3] for p in group)
            if quality<(.50 if n==k else .59):continue
            if any(flat(p) or p[4][4]>.24 or abs(p[1])>72. for p in group):continue
            phi,z,dx=np.mean([[p[1],p[2],p[5]]for p in group],axis=0)
            gap=np.diff([p[0]for p in group])
            upright=all(straight(p) for p in group)
            if upright:
                if k>1 and (min(gap)<5.75 or max(gap)>10.3):continue
            else:
                if abs(phi)<14 or any(abs(phi-p[1])>11 or sum(p[4][1:4])<.61 for p in group):continue
                if k>1 and (abs(phi)>51. or np.ptp([p[2]for p in group])>2.3 or
                            min(gap)*math.cos(math.radians(phi))<5.1 or max(gap)*math.cos(math.radians(phi))>9.7):continue
            left=v[start-1] if start else None
            right=v[start+k] if start+k<len(v) else None
            # Allow shallow pieces beneath an upright pinch. On a steep
            # stack choose the exposed end, never a pinched middle row.
            clear=True
            for direction,p,edge in ((-1,left,low),(1,right,high)):
                if p is None or p[3]<.295:continue
                d=abs(edge-p[0])
                if flat(p):
                    if d<(11. if upright else 7.):clear=False
                elif d<(9.3 if upright else (11.5 if direction*phi<0 else 15.)):clear=False
            if not clear:continue
            if not upright and abs(dx)>4.:continue
            if upright and n==k and abs(mid)<2.6:continue
            visits=survey.visits(mid,phi,k) if survey is not None else 0
            if visits>=2:continue
            penalty=visits*12.+abs(mid)*.48+(n-k)*3.6+max(0,abs(phi)-15.)*.095+(0. if upright else 2.4)-2.*quality
            if best is None or penalty<best[0]:
                best=(penalty,k,float(mid),float(phi),float(z),float(dx),quality,upright,high-low)
    return best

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

def place_fingers(policy,center,k,values):
    mc=policy._motion_cache
    opt=packet(values,k,policy._source_memory.total_failures,policy._survey)
    if not opt:return False
    _,count,dy,phi,z,dx,conf,up,width=opt
    y=center[1]+dy*.001
    if not update(policy,count,y):return False
    policy._survey.aim(policy,dy,phi,count)
    policy._grasp_reading=('center'if up else 'slope',k,count,round(dy,1),round(phi,1),round(conf,2))
    if not up and count==1 and 58.<abs(phi)<73. and not policy._survey.visits(dy,phi,count):
        # Slide the exposed foot a few mm towards the ledge. This lets the
        # wrist grasp the thin edge even when a matched wrist angle is unreachable.
        near=[np.sign(phi)*(p[0]-dy) for p in values if p[3]>.36]
        space=min([d for d in near if d>3.5]+[46.-np.sign(phi)*dy])
        if space>=23.:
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
        policy._wrist_gap_delta=.001*float(np.clip(width-(count-1)*(T+2.5)+1.5,-3.,2.))
        return True
    tilted(policy,center,dy,phi,z,dx,count)
    return True

def tilted(policy,center,y,phi,z,dx,k):
    from .roll_pinch import setup
    a=math.radians(abs(phi))
    h=756.+12.5*math.cos(a)+T*.5*math.sin(a)
    z=np.clip(.72*z+.28*h,762.,770.)
    grip=math.copysign(min(34.,.85*abs(phi)),phi)
    shift=np.clip((abs(phi)-33.)/14.,0.,1.) if k==1 else 0.
    y-=shift*math.copysign(1.3,phi)
    z+=shift*(.85*np.clip(h-z,-2.0,2.0)+.8)
    xyz=np.array([center[0]+np.clip(dx,-2.,2.)*.0005,center[1]+y*.001,z*.001])
    # When the same edge slipped once, open before approaching and
    # use a slightly shallower diagonal so the lower pad clears the tray.
    retry=bool(policy._survey.focus and policy._survey.visits(policy._survey.focus[1]-policy._survey.observed[1],phi,k))
    if retry:
        grip*=.79
        xyz[1]-=.00085*math.copysign(1.,phi)
        xyz[2]+=.00115
    setup(policy,xyz,math.radians(grip),pad=0.,opening=13.+shift+(k-1)*7.7+retry*2.)
