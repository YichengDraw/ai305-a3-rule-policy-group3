"""Plan a single pinch around an exposed row of mutually supporting tilted pieces."""
import math
import numpy as np
from .target_stocktake import _quota_mask
from native_nn.v27_fast_actor import _qrot_np, _qmul_np
STEP=19./3.
COOKIE_H=25.
FLOOR_Z=756.
MAX_STAIRCASE=11.5
MIN_TOP_CATCH=2.0
MIN_FLOOR_TIP=758.5

def bundle_geometry(k,a,l,r,z_med,*,toppled=False,under_flat=False):
    """Compute pad-tip target, opening and rigid-body catch margins for a k-piece leaning group."""
    angle=abs(float(a))
    rad_a=math.radians(angle)
    if k==2:
        roll,extra,back,lift=(34.,13.,-1.3,0.)if angle<49. else (39.,13.,-1.2,1.)
    elif k==3:
        roll,extra,back,lift=(29.,13.,-1.2,.5)
    else:
        roll,extra,back,lift=(29.,13.,-1.2,0.)
    roll=min(roll,angle)
    rad_r=math.radians(roll)
    if toppled:
        span=max((k-1)*STEP/math.cos(rad_a),float(r-l))
        w=span*math.cos(rad_r)+extra
    else:
        w=(k-1)*STEP*math.cos(rad_r)/math.cos(rad_a)+extra
    z_base=FLOOR_Z+12.5*math.cos(rad_a)+.5*STEP*math.sin(rad_a)
    if k==2:
        lift+=max(0.,w*.5*math.sin(rad_r)-7.)
    else:
        lift+=max(0.,(MIN_FLOOR_TIP+.5)-(z_base+lift-.5*w*math.sin(rad_r)))
    dy=back-lift*math.tan(rad_r)
    z=z_base+lift+float(np.clip(float(z_med)-z_base,-.65,1.65))
    if toppled and under_flat:
        z_need=762.8+.5*w*math.sin(rad_r)
        if z_need>z:
            z=min(z_need,z+2.5)
    staircase=(k-1)*STEP*math.tan(rad_a)
    z_outer_top=FLOOR_Z+COOKIE_H*math.cos(rad_a)
    z_upper_closed=z+.5*(k*STEP)*math.sin(rad_r)
    top_catch=z_outer_top-z_upper_closed
    z_lower_open=z-.5*w*math.sin(rad_r)
    rad_d=math.radians(max(0.,angle-roll))
    half_span=.5*(k-1)*STEP*math.cos(rad_r)/math.cos(rad_a)
    min_jaw=-half_span-.5*STEP*math.cos(rad_d)-12.5*math.sin(rad_d)
    max_jaw=half_span+.5*STEP*math.cos(rad_d)
    pad_c=back*math.cos(rad_r)
    margin_lo=min_jaw-(pad_c-.5*w)
    margin_hi=(pad_c+.5*w)-max_jaw
    feasible=True if k==2 else (
        staircase<=MAX_STAIRCASE
        and top_catch>=MIN_TOP_CATCH
        and z_lower_open>=MIN_FLOOR_TIP
        and min(margin_lo,margin_hi)>=1.2
    )
    return dict(
        roll=roll,
        roll_rad=math.radians(math.copysign(roll,a)),
        w=w,
        dy=dy,
        z=z,
        staircase=staircase,
        top_catch=top_catch,
        z_lower_open=z_lower_open,
        margin_lo=margin_lo,
        margin_hi=margin_hi,
        feasible=feasible,
    )

def peel_geometry(a,d_nbr,y0,z0,pick_q,*,roll_cap=40.,w=12.5,clr_nbr=1.5):
    """Compute overhanging-end single-piece peel geometry above the adjacent leaning neighbor."""
    angle=abs(float(a))
    rad_a=math.radians(angle)
    step_v=float(d_nbr)*math.sin(rad_a)
    if step_v<5.2:
        return None
    roll=min(float(roll_cap),angle)
    rad_r=math.radians(roll)
    delta=max(0.,angle-roll)
    rad_d=math.radians(delta)
    v_nbr_top=COOKIE_H-step_v
    v_tip=v_nbr_top+float(clr_nbr)+.5*float(w)*math.sin(rad_d)
    pad=v_tip-12.5
    grip_depth=(COOKIE_H-v_tip)-.5*STEP*math.sin(rad_d)
    if grip_depth<3.8 or not (3.5<=pad<=8.5):
        return None
    z_geom=FLOOR_Z+12.5*math.cos(rad_a)+.5*STEP*math.sin(rad_a)
    z_c=z_geom+float(np.clip(float(z0)-z_geom,-.65,1.65))
    du=-.5*(COOKIE_H-v_tip)*math.sin(rad_d)
    dv=pad
    sign=math.copysign(1.,a)
    dy_tip=sign*(du*math.cos(rad_a)-dv*math.sin(rad_a))
    dz_tip=du*math.sin(rad_a)+dv*math.cos(rad_a)
    z_tip=z_c+dz_tip
    z_lower_open=z_tip-.5*float(w)*math.sin(rad_r)
    if z_lower_open<762.8:
        return None
    roll_rad=math.radians(math.copysign(roll,a))
    qx=np.array([math.cos(.5*roll_rad),math.sin(.5*roll_rad),0.,0.])
    q_eff=_qmul_np(qx,np.asarray(pick_q,dtype=float))
    yt=_qrot_np(q_eff,np.array([0.,1.,0.]))
    xyz_y=float(y0)+dy_tip+pad*float(yt[1])
    xyz_z=z_tip+pad*float(yt[2])
    return dict(
        roll=roll,
        roll_rad=roll_rad,
        w=float(w),
        pad=pad,
        xyz_y=xyz_y,
        xyz_z=xyz_z,
        y_tip=float(y0)+dy_tip,
        z_tip=z_tip,
        step_v=step_v,
        grip_depth=grip_depth,
        z_lower_open=z_lower_open,
    )

def _valid_run(g,toppled,mid_col):
    if min(v[3]for v in g)<.57 or any(v[4][4]>.17 or abs(v[5])>3.8 for v in g):
        return None
    a=float(np.median([v[1]for v in g]))
    max_ang=53.5 if toppled else 58.
    if not 19.<abs(a)<max_ang or any(abs(a-v[1])>7.6 for v in g):
        return None
    if np.ptp([v[2]for v in g])>2.5:
        return None
    rad=math.radians(abs(a))
    dy_step=np.diff([v[0]for v in g])
    horiz=dy_step*math.cos(rad)
    if toppled:
        dz_step=np.diff([v[2]for v in g])
        perp=horiz+math.copysign(1.,a)*dz_step*math.sin(rad)
        if min(perp)<5.2 or max(perp)>7.55 or min(horiz)<4.4 or max(horiz)>7.7:
            return None
        end_y=g[0][0] if a>0 else g[-1][0]
        wall_dist=95.08+math.copysign(1.,a)*(mid_col+end_y)
        if wall_dist<12.5*math.sin(rad)+3.17*math.cos(rad)+2.2:
            return None
    else:
        if min(horiz)<5.55 or max(horiz)>8.8:
            return None
    return a

def _neighbor_clear(nbrs,a,toppled):
    under_flat=False
    for direction,nv,d in nbrs:
        if nv[3]<=.4:continue
        if nv[4][4]>=.6 or (toppled and abs(nv[1])>78.):
            if direction*a<0 and d<20.:under_flat=True
            continue
        if toppled and direction*a<0:
            need_d=10.8 if (nv[1]*a>0 and abs(nv[1])>=abs(a)+8.) else 12.2
            if d<need_d:return False,under_flat
            if abs(nv[1])>=62. and d<20.:under_flat=True
        elif d<14.:
            return False,under_flat
    return True,under_flat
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

def shared(policy,center,n,values,*,toppled=False):
    if len(values)<2:return False
    first=min(values,key=lambda p:abs(p[0]))
    if abs(first[1])<17 and first[3]>.53 and abs(first[0])<6:return False
    mid_col=(center[1]-float(policy.state['source_xy'][0,1]))*1000.
    max_room=room(policy)
    cands=[]
    for j in range(len(values)):
        for k in range(2,min(4,len(values)-j)+1):
            g=values[j:j+k]
            l,r=g[0][0],g[-1][0]
            y=.5*(l+r)
            if abs(y)>min(22.,11.+(k-1)*4.):continue
            a=_valid_run(g,toppled,mid_col)
            if a is None:continue
            nbrs=[]
            if j>0:nbrs.append((-1,values[j-1],l-values[j-1][0]))
            if j+k<len(values):nbrs.append((1,values[j+k],values[j+k][0]-r))
            clear,under_flat=_neighbor_clear(nbrs,a,toppled)
            if not clear:continue
            if k>n and k>max_room:continue
            if policy._survey.visits(y,a,k)>=1:continue
            geom=bundle_geometry(k,a,l,r,float(np.median([v[2] for v in g])),toppled=toppled,under_flat=under_flat)
            if not geom['feasible']:continue
            quality=4.2*k-.34*abs(y)-.11*abs(a)+min(v[3]for v in g)
            cands.append((quality,k,y,a,geom))
    from .roll_pinch import can_setup_group,can_setup_peel,setup
    if cands:
        cands.sort(key=lambda item:item[0],reverse=True)
        for _,k,y,a,geom in cands:
            ym=center[1]+.001*y
            xyz=np.array([center[0],ym+math.copysign(-geom['dy']*.001,-a),geom['z']*.001])
            if not can_setup_group(policy,xyz,geom['roll_rad'],k,pad=0.):
                continue
            if k>n:
                if not expand(policy,k,ym):
                    continue
            elif k<n:
                from .reselect import update
                if not update(policy,k,ym):
                    continue
            policy._survey.aim(policy,y,a,k)
            policy._grasp_reading=('group',n,k,round(float(y),2),round(float(a),1))
            setup(policy,xyz,geom['roll_rad'],pad=0.,opening=geom['w'])
            return True
    # Steep multi-cookie stacks (e.g. k>=3 at >42 deg) cannot be gripped intact
    # without the upper pad missing the outermost cookie or introducing an unsafe
    # vertical staircase. Cleanly peel the overhanging (-sign(a)) end piece above
    # its neighbor so the remainder collapses into an intact 2-piece bundle.
    peel_cands=[]
    seen_peel=set()
    for j in range(len(values)-1):
        for m in range(len(values)-j,1,-1):
            if m<3 and not (m==2 and n==1 and max_room<2):continue
            g=values[j:j+m]
            a=_valid_run(g,toppled,mid_col)
            if a is None:continue
            if a>0:
                end_idx=j
                end_v,nbr_v=g[0],g[1]
                d_nbr=nbr_v[0]-end_v[0]
                open_nbrs=[(-1,values[j-1],end_v[0]-values[j-1][0])] if j>0 else []
            else:
                end_idx=j+m-1
                end_v,nbr_v=g[-1],g[-2]
                d_nbr=end_v[0]-nbr_v[0]
                open_nbrs=[(1,values[j+m],values[j+m][0]-end_v[0])] if j+m<len(values) else []
            if end_idx in seen_peel:continue
            y0,z0=float(end_v[0]),float(end_v[2])
            if abs(y0)>22. or policy._survey.visits(y0,a,1)>=1:continue
            clear,_=_neighbor_clear(open_nbrs,a,toppled)
            if not clear:continue
            rad=math.radians(abs(a))
            wall_dist=95.08+math.copysign(1.,a)*(mid_col+y0)
            if wall_dist<12.5*math.sin(rad)+3.17*math.cos(rad)+2.2:continue
            seen_peel.add(end_idx)
            score=.4*min(m,4)-.34*abs(y0)-.05*abs(a)+float(end_v[3])
            peel_cands.append((score,y0,z0,a,float(d_nbr)))
            break
    if peel_cands:
        peel_cands.sort(key=lambda item:item[0],reverse=True)
        for _,y0,z0,a,d_nbr in peel_cands:
            for roll_cap in (40.,35.):
                peel=peel_geometry(a,d_nbr,y0,z0,policy._motion_cache.pick_q,roll_cap=roll_cap)
                if peel is None:continue
                xyz=np.array([center[0],center[1]+.001*peel['xyz_y'],.001*peel['xyz_z']])
                if not can_setup_peel(policy,xyz,peel['roll_rad'],pad=peel['pad'],max_less=0.):
                    continue
                if n>1:
                    from .reselect import update
                    if not update(policy,1,center[1]+.001*y0):
                        break
                policy._survey.aim(policy,y0,a,1)
                policy._grasp_reading=('group',n,1,round(float(y0),2),round(float(a),1))
                setup(policy,xyz,peel['roll_rad'],pad=peel['pad'],opening=peel['w'])
                return True
    return False
