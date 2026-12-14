"""Use the last two wrist images on approach to estimate the grip axis."""
from __future__ import annotations
import numpy as np
import math
from .scan_features import camera_grid, sample, predict
from .roll_pinch import setup
from native_nn.v27_fast_actor import _qrot_np

def record(policy,obs):
    rgb=obs.get('observation.images.left_wrist')
    policy._upper_view=None
    if rgb is None or rgb.shape!=(256,256,3):return
    if int(policy.state['count'][0,0])>5:return
    t=policy.state
    policy._upper_view=(rgb.copy(),np.asarray(obs['observation.eef_pose'][:7]).copy(),
                        int(t['selected_source'][0].argmax()),t['source_xy'][0].detach().cpu().numpy().copy())

def _floor_check(values):
    """Disambiguate flush neighbours whose seam looks like a raised edge."""
    corrected = []
    for peak in values:
        dy, angle, height, confidence, category, dx = peak
        a = math.radians(abs(angle))
        floor = 756. + 12.5*math.cos(a) + (19./6.)*math.sin(a)
        # If a bar at this angle would penetrate the tray, its broad top
        # is probably flat. Require context before rejecting an upright.
        if (abs(angle)<68. and height < floor-2.5 and height < 765.9 and
                ((abs(dy)>18. and abs(angle)>14.) or any(abs(v[1])>75. and v[3]>.50 for v in values))):
            flat = np.zeros_like(category)
            flat[-1] = 1.
            peak = (dy, math.copysign(90.,angle), 759.17, confidence, flat, dx)
        corrected.append(peak)
    return corrected

def describe(policy,obs):
    upper=policy._upper_view
    policy._upper_view=None
    policy._flat_reference=None
    low=obs.get('observation.images.left_wrist')
    if upper is None or low is None or low.shape!=(256,256,3):return
    t=policy.state
    if upper[2]!=int(t['selected_source'][0].argmax()):return
    if np.max(abs(upper[3]-t['source_xy'][0].detach().cpu().numpy()))>.0015:return
    col=upper[2]//20
    mc=policy._motion_cache
    aim=mc.pick+_qrot_np(mc.pick_q,mc.group_local)
    cx=upper[3][0]+(.0504 if float(t['source_layout'][0,0])>.5 else .0544)*(col-1.5)
    center=np.array([cx,aim[1]],float)
    if abs(cx-aim[0])>.021:return
    lo=camera_grid(obs,t,center)
    hi=camera_grid({'observation.eef_pose':upper[1]},t,center)
    if lo is None or hi is None or hi[1][2]-lo[1][2]<18.:return
    if abs(lo[1][1])>21. or not 92<lo[1][2]<160:return
    values=predict([sample(low,lo),sample(upper[0],hi)],[lo[1],hi[1]])
    policy._flat_reference=upper[:2]
    return center,_floor_check(values)

def choose(values,count):
    best=None
    for j in range(len(values)+1-count):
        run=values[j:j+count]
        if min(x[3] for x in run)<.46:continue
        y,phi,h,conf,dx=np.mean([[x[0],x[1],x[2],x[3],x[5]] for x in run],axis=0)
        if abs(y)>8.5 or abs(phi)<16 or abs(phi)>68.5:continue
        if any(sum(x[4][[1,2,3]])<.74 or x[4][4]>.20 or abs(phi-x[1])>13. for x in run):continue
        if count>1:
            if abs(phi)>55. or np.ptp([x[2] for x in run])>2.5:continue
            pitches=np.diff([x[0] for x in run])*math.cos(math.radians(phi))
            if min(pitches)<4.8 or max(pitches)>9.4:continue
        # Only pivot where both ends of the row have a free edge above
        # the flat layer. In a tight stack, the original gather is preferable.
        near=[(j-1,run[0]),(j+count,run[-1])]
        if any(0<=k<len(values) and abs(values[k][0]-u[0])<13.
               and values[k][3]>.48 and values[k][4][-1]<.62 for k,u in near):continue
        merit=abs(y)-2.*conf
        if best is None or best[0]>merit:best=(merit,y,phi,h,conf,dx)
    return best

def begin(policy,obs):
    policy._toppled_pick=False
    if getattr(policy,'_align_single',None) is not None:return
    mc=policy._motion_cache
    if mc.count>4.5:return
    desc=describe(policy,obs)
    if not desc:return
    center,v=desc
    k=int(round(mc.count))
    c=int(policy.state['selected_source'][0].argmax())//20
    mid=(center[1]-float(policy.state['source_xy'][0,1]))*1000.
    policy._survey.inspect(c,mid,v)
    policy._profile_note=[(round(a[0],1),round(a[1],1),round(a[3],2)) for a in v]
    from .lean_assist import refine_leaning_on_flat
    v=refine_leaning_on_flat(v,mid)
    spots=getattr(policy,'_fallen_spots',None)
    if spots is None:
        spots=set()
        policy._fallen_spots=spots
    fallen_now=0
    for a in v:
        if a[3]>.45 and (a[4][4]>.55 or abs(a[1])>25.):
            fallen_now+=1
            if a[3]>.50 and (a[4][4]>.58 or abs(a[1])>28.):
                spots.add((c,int(round((mid+a[0])/18.))))
    stalled=(
        policy._source_memory.total_failures>=2
        or policy._survey.no_gain>=2
        or float(policy.state['blocked_age'][0,0])>=4.
    )
    # A single leaning bar braced by one neighbour has its own proven
    # approach. Give it one attempt before widening the search.
    simple_pair = len(v)<=2 and len(spots)<=2 and not stalled and policy._survey.no_gain==0
    toppled=(fallen_now>=2 or len(spots)>=2 or stalled) and not simple_pair
    policy._toppled_pick=bool(toppled)
    if not toppled:
        if k<=4:
            from .prop import begin as attempt_prop
            from .reselect import update
            if attempt_prop(policy,obs,center,v,update):return
        from .bundle import shared
        if shared(policy,center,k,v):return
        from .reselect import place_fingers
        if place_fingers(policy,center,k,v):return
        choice=choose(v,k)
        if not choice:return policy._survey.skip(policy,v,k)
        _,y,phi,h,conf,dx=choice
        if policy._survey.visits(y,phi,k)>=2:
            return policy._survey.skip(policy,v,k)
        policy._survey.aim(policy,y,phi,k)
        if k==1:
            from .reselect import tilted
            policy._grasp_reading=('tilt',round(float(phi),1),round(float(y),2),round(float(conf),3))
            return tilted(policy,center,y,phi,h,dx,k)
        zgeom=756.+12.5*math.cos(math.radians(phi))+19./6.*math.sin(math.radians(abs(phi)))
        z=np.clip(.75*h+.25*zgeom,762.,770.)
        grip=math.copysign(min(34.,.80*abs(phi)),phi)
        xyz=np.array([center[0]+np.clip(dx,-1.,1.)*.0005,center[1]+y*.001,z*.001])
        gap=13.+(k-1)*7.7
        policy._grasp_reading=('tilt',round(float(phi),1),round(float(grip),1),round(float(y),2),round(float(conf),3))
        setup(policy,xyz,math.radians(grip),pad=0.,opening=gap)
        return
    from .reselect import clean_upright_at_aim, place_fingers, tilted, update
    if clean_upright_at_aim(v,k):
        return policy._survey.skip(policy,v,k)
    # Tier 1: Best clean upright strip(s) first (highest lift rate, opens clearance).
    if place_fingers(policy,center,k,v,toppled=True,mid_col=mid,mode='upright'):return
    # Tier 2: Touching moderate leaning bundle (19..53.5 deg).
    from .bundle import shared
    if shared(policy,center,k,v,toppled=True):return
    # Tier 3: Close-in exposed moderate leaning strip (14..54 deg).
    if place_fingers(policy,center,k,v,toppled=True,mid_col=mid,mode='lean',max_phi=54.,max_mid_override=22.):return
    # Tier 4: Proven flat-pair / stack / rail propping routines.
    if k<=4:
        from .prop import begin as attempt_prop
        if attempt_prop(policy,obs,center,v,update):return
    # Tier 5: Steeper (<=66 deg) or farther (<=30 mm) leaning strip with roll/Z guard.
    if place_fingers(policy,center,k,v,toppled=True,mid_col=mid,mode='lean',max_phi=66.,max_mid_override=30.):return
    # Tier 6: Fallback isolated tilt choice with wall-lean and steepness guard.
    choice=choose(v,k)
    if choice:
        _,y,phi,h,conf,dx=choice
        rad=math.radians(abs(phi))
        wall_dist=95.08+math.copysign(1.,phi)*(mid+y)
        top_reach=12.5*math.sin(rad)+3.17*math.cos(rad)
        if abs(phi)<=66. and wall_dist>=top_reach+2.2 and policy._survey.visits(y,phi,k)<2:
            policy._survey.aim(policy,y,phi,k)
            if k==1:
                under_flat=any(
                    a[3]>.35 and (a[4][4]>.55 or abs(a[1])>65.)
                    and (a[0]-y)*phi<0. and abs(a[0]-y)<20.
                    for a in v
                )
                policy._grasp_reading=('tilt',round(float(phi),1),round(float(y),2),round(float(conf),3))
                return tilted(policy,center,y,phi,h,dx,k,toppled=True,under_flat=under_flat)
            zgeom=756.+12.5*math.cos(rad)+19./6.*math.sin(rad)
            z=np.clip(.75*h+.25*zgeom,762.,770.)
            grip=math.copysign(min(34.,.80*abs(phi)),phi)
            xyz=np.array([center[0]+np.clip(dx,-1.,1.)*.0005,center[1]+y*.001,z*.001])
            gap=13.+(k-1)*7.7
            policy._grasp_reading=('tilt',round(float(phi),1),round(float(grip),1),round(float(y),2),round(float(conf),3))
            return setup(policy,xyz,math.radians(grip),pad=0.,opening=gap)
    # Tier 7: Abort blind narrow vertical descent into flat / stacked-flat / dense leaning stock.
    span_r=7.0+4.42*(k-1)
    has_upright_under=any(
        abs(a[0])<span_r and a[3]>.32 and abs(a[1])<22. and a[4][4]<.45
        for a in v
    )
    obst=[
        a for a in v
        if a[3]>.45 and abs(a[0])<span_r+9. and (a[4][4]>.55 or abs(a[1])>26.)
    ]
    if (not has_upright_under) and obst:
        ref=min(obst,key=lambda a:abs(a[0]))
        from .prop import abort
        policy._grasp_reading=('skip',round(float(ref[0]),2),round(float(ref[1]),1))
        policy._survey.deflect(policy)
        abort(policy)
        return
    return policy._survey.skip(policy,v,k)
