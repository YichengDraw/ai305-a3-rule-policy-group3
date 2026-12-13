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

def describe(policy,obs):
    upper=policy._upper_view
    policy._upper_view=None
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
    return center,values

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
