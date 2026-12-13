"""Plan a single pinch around an exposed row of mutually supporting tilted pieces."""
import math
import numpy as np
from .target_stocktake import _quota_mask
from native_nn.v27_fast_actor import _qrot_np
STEP=19./3.
def room(policy):
    pending=policy._pending_placement
    if pending is None or policy._over_gap or policy._pending_multigap:return 0
    b,c,lo,hi=pending
    t=policy.state
    mask=_quota_mask(policy)[b,c]
    busy=np.maximum.reduce([t[key][0].detach().cpu().numpy().reshape(2,2,-1)[b,c]for key in
                           ('target_committed','target_reserved','initial_target_mask')])
    free=int(round((mask*(1.-busy)).sum()))
    end=float(t['target_geometry'][0].reshape(2,7)[b,4])-.006-.0023
    for hist in (policy._placed_intervals,policy._initial_prefill_clusters):
        for l,h in hist.get((b,c),[]):
            if l>=hi-.0005:end=min(end,l-.002)
    return min(free,4,int((end-lo)*1000./STEP+.02))
def expand(policy,count,y):
    """Extend only at the open end of an existing, contiguous transfer."""
    t=policy.state
    mc=policy._motion_cache
    n=round(mc.count)
    if count<=n or count>room(policy):return False
    b,c,lo,hi=policy._pending_placement
    mask=_quota_mask(policy)[b,c]
    current=np.flatnonzero(t["selected_target"][0].detach().cpu().numpy()>.5)
    source=np.flatnonzero(t["selected_source"][0].detach().cpu().numpy()>.5)
    if len(source)!=n or len(current)!=n or source[0]//20!=source[-1]//20:return False
    if current[0]//10!=b*2+c or current[-1]//10!=b*2+c:return False
    start=current[0]%10
    if start+count>len(mask) or not np.all(mask[start:start+count]>.5):return False
    new=np.arange(current[0],current[0]+count)
    for key in ('target_committed','initial_target_mask','target_reserved'):
        if float(t[key][0,new.tolist()].max())>.5:return False
    col=source[0]//20
    dy=y-float(t["source_xy"][0,1])
    x=round(9.5+dy*1000/(STEP+2.5)-.5*(count-1))
    col_used=t["source_used"][0,col*20:col*20+20].detach().cpu().numpy()
    choices=[j for j in range(21-count) if abs(j-x)<3 and col_used[j:j+count].max()<.5]
    if not choices:return False
    i=min(choices,key=lambda r:abs(r-x))
    for key,inds in [('selected_source',np.arange(col*20+i,col*20+i+count)),('selected_target',new)]:
        sel=t[key].clone()
        sel.zero_()
        sel[0,inds.tolist()]=1.
        t[key]=sel
    delta=(count-n)*STEP*.0005
    yaw=float(mc.box_pose[2])
    offset=delta*np.array([-math.sin(yaw),math.cos(yaw),0.])
    mc.place+=offset
    mc.target_anchor+=offset
    mc.placement_local_y+=delta
    mc.release_limit=(count*STEP+2.65-5.3616)/85.
    mc.count=float(count)
    policy._pending_placement=(b,c,lo,hi+delta*2.)
    for key in ('place','target_anchor','placement_local_y','count','release_limit'):
        z=t[key]
        t[key]=z.new_tensor(getattr(mc,key)).reshape_as(z)
    return True

def shared(policy,center,n,values):
    if len(values)<2:return False
    first=min(values,key=lambda p:abs(p[0]))
    if abs(first[1])<17 and first[3]>.53 and abs(first[0])<6:return False
    best=None
    for j in range(len(values)):
        for k in range(2,min(4,len(values)-j)+1):
            g=values[j:j+k]
            l,r=g[0][0],g[-1][0]
            y=.5*(l+r)
            if abs(y)>min(22.,11.+(k-1)*4.):continue
            if min(v[3]for v in g)<.57 or any(v[4][4]>.17 or abs(v[5])>3.8 for v in g):continue
            a=np.median([v[1]for v in g])
            if not 19.<abs(a)<58. or any(abs(a-v[1])>7.6 for v in g):continue
            if np.ptp([v[2]for v in g])>2.5:continue
            pitch=np.diff([v[0]for v in g])*math.cos(math.radians(a))
            if min(pitch)<5.55 or max(pitch)>8.8:continue
            if any(d<14. and v[3]>.4 and v[4][4]<.6 for v,d in
                   [(values[j-1],l-values[j-1][0])] * int(j>0) +
                   ([(values[j+k],values[j+k][0]-r)] if j+k<len(values) else [])):continue
            if k>n and k>room(policy):continue
            if policy._survey.visits(y,a,k)>=1:continue
            quality=4.2*k-.34*abs(y)-.11*abs(a)+min(v[3]for v in g)
            if not best or quality>best[0]:best=(quality,k,y,a,g)
    if best is None:return False
    _,k,y,a,g=best
    ym=center[1]+.001*y
    if k>n:
        if not expand(policy,k,ym):return False
    elif k<n:
        from .reselect import update
        if not update(policy,k,ym):return False
    from .roll_pinch import setup
    policy._survey.aim(policy,y,a,k)
    angle=abs(a)
    if k==2:
        roll,extra,back,lift=(34.,13.,-1.3,0.)if angle<49. else (39.,13.,-1.2,1.)
    elif k==3:
        roll,extra,back,lift=(29.,13.,-1.2,1.)if angle<49. else (29.,15.,-.6,3.)
    else:
        roll,extra,back,lift=(29.,13.,-1.2,1.)if angle<42. else (23.,15.,-.6,3.)
    roll=min(roll,angle)
    w=(k-1)*STEP*math.cos(math.radians(roll))/math.cos(math.radians(angle))+extra
    lift+=max(0.,w*.5*math.sin(math.radians(roll))-7.)
    dy=back-lift*math.tan(math.radians(roll))
    z=756.+12.5*math.cos(math.radians(angle))+.5*STEP*math.sin(math.radians(angle))
    z+=lift+np.clip(np.median([v[2] for v in g])-z,-.65,1.65)
    xyz=np.array([center[0],ym+math.copysign(-dy*.001,-a),z*.001])
    policy._grasp_reading=('group',n,k,round(float(y),2),round(float(a),1))
    setup(policy,xyz,math.radians(math.copysign(roll,a)),pad=0.,opening=w)
    return True
