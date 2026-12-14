"""Use a second flat piece as a low ledge, then re-grasp the exposed end."""
import math
import numpy as np
import cv2
from native_nn.v27_fast_actor import _qmul_np, _qrot_np
from .angled_source import inverse_plane
from .roll_pinch import setup
from .stand import (
    _rail_base_clear,
    _rail_candidates,
    _rail_x_wall_clear,
    attitude,
    contact_shift_mm,
    goal as stand_goal,
    pitch_of,
    plan_prop,
    plan_rail,
    plan_rail_regrip,
    plan_rail_regrip_any,
    plan_regrip,
    plan_stage_rail,
    rail_drag_reachable,
    reach,
    steps,
)
from .transport_geometry import _arm_pose_reachable_7dof

_COOKIE_PALETTE=np.array([[.90,.62,.12],[1.,.78,.20],[.88,.50,.04],[.38,.18,.08],[.40,.60,.20],[.78,.30,.38]],dtype=np.float32)
_COOKIE_PALETTE/=_COOKIE_PALETTE.sum(-1,keepdims=True)

def _extract_fits(mask_img,ref,origin,check_bridged=True):
    fits=[]
    bridged=False
    for c in cv2.findContours(mask_img,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        area=cv2.contourArea(c)
        if area<3900:continue
        (u,v),(w,h),a=cv2.minAreaRect(c)
        if w<h:w,h=h,w;a+=90.
        a=(a+90.)%180.-90.
        if check_bridged and 93.<=w<=124. and 93.<=h<=124. and (abs(a)<5.5 or abs(a)>84.5):
            bridged=True
        if not(93.<=w<=114.5 and 45.5<=h<=58.0 and abs(a)<4.5):continue
        if area/(w*h)<.87 or abs(u-88)>14:continue
        if np.min(c[:,:,1])<=1 or np.max(c[:,:,1])>=302:continue
        x,y=ref+np.array([u-88.,v-152.])*.5
        dx_cam=float(origin[0]*1000.-x)
        x-=.5*math.copysign(max(0.,abs(dx_cam)-25.),dx_cam)*.006333/(origin[2]-.756)
        dy_cam=float(origin[1]*1000.-y)
        y-=.5*math.copysign(max(0.,abs(dy_cam)-12.5),dy_cam)*.006333/(origin[2]-.756)
        fits.append([float(x),float(y),a])
    return fits,bridged


def _extract_column_fits(mask_img,ref,origin):
    """Recover a 50x25 mm flat piece in the target column even when side-wall parallax bridges an adjacent column."""
    fits=[]
    runs=mask_img[:,56:120].mean(1)>.75
    s=.006333/max(.03,float(origin[2])-.756)
    ox=float(origin[0])*1000.
    oy=float(origin[1])*1000.
    for v_lo,v_hi in np.flatnonzero(np.diff(np.r_[0,runs.astype(np.uint8),0])).reshape(-1,2):
        if not(2<v_lo and v_hi<301 and 45<=v_hi-v_lo<=58):continue
        v_mid=.5*(v_lo+v_hi-1)
        y=float(ref[1]+(v_mid-152.)*.5)
        if abs(y-ref[1])>23.:continue
        k=int(round(v_mid))
        if k-41<0 or k+41>=304:continue
        if any(mask_img[k+d*np.arange(29,41),56:120].mean()>.10 for d in (-1,1)):continue
        if mask_img[v_lo:v_hi,56:120].mean()<.88:continue
        r0,r1=max(0,v_lo-2),min(304,v_hi+3)
        vs=np.arange(r0,r1,dtype=float)
        ml=mask_img[r0:r1,56:88].sum(1)
        mr=mask_img[r0:r1,88:120].sum(1)
        if ml.sum()<100 or mr.sum()<100:continue
        if abs(float((vs*mr).sum()/mr.sum())-float((vs*ml).sum()/ml.sum()))>2.2:continue
        band=mask_img[v_lo+4:v_hi-4,:].mean(0)>.70
        parts=[(int(lo),int(hi)) for lo,hi in np.flatnonzero(np.diff(np.r_[0,band.astype(np.uint8),0])).reshape(-1,2) if lo<88<hi]
        if not parts:continue
        u_lo,u_hi=parts[0]
        if u_hi-u_lo<92:continue
        if u_lo>=18 and u_hi<=158 and u_hi-u_lo<=116:
            x=float(ref[0]+(.5*(u_lo+u_hi-1)-88.)*.5)
            dx_cam=ox-x
            x-=.5*math.copysign(max(0.,abs(dx_cam)-25.),dx_cam)*s
        elif u_hi<=158:
            x_r=float(ref[0]+(u_hi-1.-88.)*.5)
            x=((x_r-s*ox)/max(.5,1.-s)-25.) if x_r<ox else (x_r-25.)
        elif u_lo>=18:
            x_l=float(ref[0]+(u_lo-88.)*.5)
            x=((x_l-s*ox)/max(.5,1.-s)+25.) if x_l>ox else (x_l+25.)
        else:
            x=float(ref[0])
        if abs(x-ref[0])>10.:continue
        dy_cam=oy-y
        y-=.5*math.copysign(max(0.,abs(dy_cam)-12.5),dy_cam)*s
        fits.append([float(x),float(y),0.])
    return fits


def adjacent(mask,light,ref,peaks,origin):
    # A pair often merges into one silhouette. Project the outside edges
    # onto the tray plane. Only split a face with two independent low hits.
    runs=mask[:,57:119].mean(1)>.63
    found=[]
    # Merge only hairline seams. A wider gap leaves both individual
    # outlines available to the original rectangular fit.
    runs=cv2.morphologyEx(runs.astype(np.uint8)[:,None],cv2.MORPH_CLOSE,np.ones((9,1),np.uint8)).ravel()>.5
    for aa,bb in np.flatnonzero(np.diff(np.r_[0,runs,0])).reshape(-1,2):
        if bb-aa<93:continue
        start=(aa-152)*.5
        end=(bb-153)*.5
        for sign in (-1,1):
            outside,inside=(start,end) if sign<0 else (end,start)
            mid=outside-sign*12.5
            if bb-aa>110:
                if bb-aa<114 or (sign<0 and aa<4) or (sign>0 and bb>300):continue
                # For a longer run, the next 25 mm face provides the ledge.
                # The other end may be outside the wrist crop.
                other=mid-sign*25.
            else:
                if aa<=3 or bb>=301:continue
                other=inside+sign*12.5
            if abs(mid)>34. or abs(mid-other)<21.:continue
            p=min(peaks,key=lambda p:abs(p[0]-mid),default=None)
            q=min(peaks,key=lambda p:abs(p[0]-other),default=None)
            if p is None or q is None:continue
            if abs(p[0]-mid)>4.6 or abs(q[0]-other)>5.5:continue
            if any(r[3]<.42 or r[2]>764.7 or abs(r[1])<71 for r in (p,q)):continue
            if any(r[3]>.55 and abs(r[0]-mid)<14. and abs(r[1])<60 for r in peaks):continue
            k=int(round(152.+2*outside))
            free=mask[k+sign*np.arange(3,26),57:119] if 26<k<277 else None
            if free is None or free.mean()>.10:continue
            bands=mask[int(round(152+2*mid))-10:int(round(152+2*mid))+11].mean(0)>.75
            parts=[(lo,hi) for lo,hi in np.flatnonzero(np.diff(np.r_[0,bands,0])).reshape(-1,2) if lo<88<hi]
            if not parts:continue
            l,r=parts[0]
            dx=(l+r-177)*.25 if 90<r-l<114 else p[5]
            if abs(dx)>9:continue
            yy=ref[1]+mid
            # In perspective the far outside edge marks the top, the near
            # one can also include the vertical side of the piece.
            dy_cam=origin[1]*1000.-yy
            yy-=sign*max(0.,dy_cam*sign-12.5)*.006333/(origin[2]-.756)
            sep=max(.01,abs(mid-other)-25.+.65)
            if bb-aa>110:sep=.16
            yy+=sign*(.10 if sep<1.2 else .32)
            if sep<.56:
                yy=.27*(ref[1]+(mid+other)*.5+sign*12.6)+.73*yy
            edge=yy-sign*(12.5+sep)
            found.append((abs(mid)+max(0.,p[2]-761)*5,ref[0]+dx,yy,edge,sign,sep))
    return found

def pairs(rgb,eef,state,center,peaks):
    # The two complete, parallel outlines must match the large faces of flat
    # pieces. Keep this recovery away from upright rows and occluded areas.
    if rgb is None:return []
    pr=inverse_plane(state,eef,.7623333)
    if pr is None:return []
    inv,origin=pr
    ref=center*1000.
    mm=np.array([[2.,0.,88-2*ref[0]],[0.,2.,152-2*ref[1]],[0.,0.,1.]])
    patch=cv2.warpPerspective(rgb,mm@inv,(176,304))
    light=patch.max(2)
    mask=((light>32)&(light-patch.min(2)>np.maximum(18.,light*.20))).astype(np.uint8)
    # Restrict the fit to full width items with both short sides visible.
    fits,bridged=_extract_fits(mask,ref,origin,check_bridged=True)
    if bridged:
        split_mask=mask.copy()
        split_mask[mask[:,44:132].mean(1)<.35,:]=0
        extra,_=_extract_fits(split_mask,ref,origin,check_bridged=False)
        for cand in extra:
            if not any(abs(cand[0]-f[0])<8. and abs(cand[1]-f[1])<12. for f in fits):
                fits.append(cand)
    res=[]
    for x,y,a in fits:
        if abs(y-ref[1])>10 or abs(a)>3.2:continue
        if any(abs(r[0]-(y-ref[1]))<10. and r[3]>.62 and abs(r[1])<62 for r in peaks):continue
        for xs,ys,b in fits:
            dist_y=abs(y-ys)
            if abs(x-xs)>6. or not 27.4<=dist_y<46.:continue
            sign=1 if y>ys else -1
            sep=dist_y-25.
            k=int(round(152+2*(y-ref[1])))
            free_lo,free_hi=(k+28,k+36) if sign>0 else (k-35,k-27)
            if free_lo<0 or free_hi>mask.shape[0] or mask[free_lo:free_hi,56:120].mean()>.12:continue
            edge=ys+sign*12.5
            if abs(edge-ref[1])>36.:continue
            if sep>=5.6:
                near_lo,near_hi=(k-35,k-27) if sign>0 else (k+28,k+36)
                if near_lo<0 or near_hi>mask.shape[0] or mask[near_lo:near_hi,56:120].mean()>.12:continue
            else:
                k_tgt=k-sign*25
                k_nbr=int(round(152+2*(edge-ref[1])))
                g_lo=max(0,min(k_tgt,k_nbr))
                g_hi=min(mask.shape[0],max(k_tgt,k_nbr)+1)
                if g_hi-g_lo<3 or mask[g_lo:g_hi,56:120].mean(1).min()>.15:continue
            res.append((abs(y-ref[1]),x,y,edge,sign,sep))
    if not res:
        # Look for an overhanging second layer. At the free end the visible
        # edge belongs to the upper piece. At the other end it belongs to
        # the lower one. Use the support plane for that end only.
        run=mask[:,58:118].mean(1)>.57
        for first,stop in np.flatnonzero(np.diff(np.r_[0,run,0])).reshape(-1,2):
            if not 59<=stop-first<=95 or first<=3 or stop>=300:continue
            lo=(first-152)*.5
            hi=(stop-153)*.5
            for dy,phi,z,conf,cat,dx in peaks:
                if not ((cat[4]>.66 or (cat[4]>.50 and z>764. and conf>.80)) and z>762.2 and conf>.65 and abs(dy)<15. and abs(dx)<4.):continue
                if abs(dy-lo-12.5)<2.2:sign=-1
                elif abs(hi-12.5-dy)<2.2:sign=1
                else:continue
                edge=ref[1]+(hi-25. if sign<0 else lo+25.)
                y=ref[1]+dy
                if not -8.0<sign*(y-edge)<10.:continue
                if not any(abs(t[0]-dy)>4. and abs(t[0]-dy)<23. and
                           (t[0]-dy)*sign<0 and t[2]<762.7 and t[3]>.47 for t in peaks):continue
                res.append((abs(dy),float(ref[0]+np.clip(dx,-1.8,1.8)),float(y),float(edge),sign,-1.))
    if not res:res=adjacent(mask,light,ref,peaks,origin)
    if not res and len(peaks)==2:
        # Two flat biscuits can overlap with only a 6–13 mm ledge visible.
        # When height is ambiguous, require both peaks, a full rectangular
        # face and a matching step on the far side before lifting the top.
        top,base=sorted(peaks,key=lambda p:abs(p[0]))
        off,ang,z,score,cat,dx=top
        delta=off-base[0]
        if (abs(off)<6.5 and 6.<abs(delta)<13. and abs(dx)<4.
                and score>.7 and cat[4]>.72 and abs(ang)>72.
                and base[3]>.40 and abs(base[1])>66. and base[2]<764.):
            side=1 if delta>0 else -1
            run=mask[:,58:118].mean(1)>.57
            for a,b in np.flatnonzero(np.diff(np.r_[0,run,0])).reshape(-1,2):
                if not (61<=b-a<=77 and a>10 and b<294):continue
                lo,hi=(a-152)*.5,(b-153)*.5
                exposed=(hi if side>0 else lo)-side*12.5
                ledge=(lo if side>0 else hi)+side*12.5
                if abs(exposed-off)>1.9 or abs(ledge-base[0])>2.25:continue
                if mask[a+2:b-2,52:124].mean()<.88:continue
                if max(mask[a-9:a-2,57:119].mean(),mask[b+2:b+9,57:119].mean())>.10:continue
                y=float(ref[1]+off)
                x=float(ref[0]+np.clip(dx,-1.8,1.8))
                res.append((abs(off),x,y,float(ref[1]+ledge+side*12.5),side,-1.))

    res.sort(key=lambda r:(r[0],-min(r[5],9.)))
    return res

def rail(policy,obs,center,peaks):
    """Pivot an isolated, face-up piece onto its narrow edge against a bare end wall."""
    mc=policy._motion_cache
    if mc.count>1.5:return False
    base_pitch=pitch_of(mc.pick_q)
    pitch=min(0.,round(base_pitch))
    if pitch<-18. or center[0]>.144:return False
    rgb=obs.get('observation.images.left_wrist')
    if rgb is None:return False
    pr=inverse_plane(policy.state,obs['observation.eef_pose'],.7623333)
    if pr is None:return False
    inv,eye=pr
    ref=center*1000.
    matrix=np.array([[2.,0.,88-2*ref[0]],[0.,2.,152-2*ref[1]],[0.,0.,1.]])
    img=cv2.warpPerspective(rgb,matrix@inv,(176,304))
    lum=img.max(2)
    mask=((lum>32.)&(lum-img.min(2)>np.maximum(18.,lum*.20))).astype(np.uint8)
    fits,_=_extract_fits(mask,ref,eye,False)
    from native_nn.vision import SOURCE_HALF, WALL_HALF
    SOURCE_INNER_HALF_Y = float(SOURCE_HALF[1]) - float(WALL_HALF)
    sx=float(policy.state['source_xy'][0,0])*1000.
    sy=float(policy.state['source_xy'][0,1])*1000.
    cur_col=int(policy.state['selected_source'][0].argmax())//20
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    lowered=bool(mc.transport_lowered>.5)
    for x,y,angle in sorted(fits,key=lambda z:abs(z[1]-ref[1])):
        if abs(angle)>3.3 or abs(y-ref[1])>23.:continue
        if any(abs(xx-x)<8. and abs(yy-y)<8. for xx,yy in policy._braced_at):continue
        if any(t[3]>.48 and abs(t[0]+ref[1]-y)<15. and t[2]>765 for t in peaks):continue
        # Keep both pads outside the long edges before entering a bare wall corridor.
        k=int(round(152.+2*(y-ref[1])))
        if any(k+d*41>=304 or k+d*41<0 for d in (-1,1)):continue
        if any(mask[k+d*np.arange(29,41),53:123].mean()>.10 for d in (-1,1)):continue
        near_side=1 if y<sy else -1
        for side in (near_side,-near_side):
            wall=sy-side*1000.*SOURCE_INNER_HALF_Y
            dist=(y-wall)*side
            if side==near_side:
                if not 17.9<dist<96.:continue
                # At the far end of the tray the inclined tool heel tends
                # to catch the rim. Keep the high, staged approach there.
                if dist<32. and y>410. and x>95.:continue
                ray=k-side*np.arange(30,int(2*dist-3))
                ray=ray[(ray>0)&(ray<303)]
                if len(ray)<2*dist-69 or mask[ray,45:131].mean()>.045:continue
                if (lum[ray,62:114]>50).mean()<.80:continue
            else:
                if not 32.<dist<155.:continue
                if not _wall_clear(policy,obs,mask,lum,ref,cur_col,x,side,cur_col,wall,sx,sy,x,y):
                    continue
            z_carry=778.8 if side==near_side else 795.
            rp=plan_rail(x,y,wall,side,base_pitch=base_pitch,z_carry=z_carry,sx_mm=sx)
            if rp is None:continue
            rg=plan_rail_regrip_any(mc.pick_q,mc.place_q,at,x,wall,side,mc.group_local,
                                    allow_reorient=True,lowered=lowered)
            if rg is None or (side==near_side and side>0 and dist>32.
                              and pitch>=-18. and x<100. and wall<239. and policy._hw_speed<1.01):
                # The new reorientation solver requires clearance at both
                # cruise heights. A short, shallow pivot at the near wall
                # can keep the original grasp and placement transform.
                if side!=near_side or dist<32. or x>144. or pitch<-18.:continue
                tasks=list(steps(x,y,y-side*21.,turn=38.,sign=side,pitch=pitch,sep=8.))[:5]
                tasks.extend(_short_rail_exit(x,wall,side,pitch))
                policy._braced_at.append((x,y))
                policy._survey.aim(policy,y-ref[1],side*90.,1)
                policy._bracing=dict(rail=True,n=0,j=0,tasks=tasks,sign=side,edge=wall,x=x,held=False,
                    pitch=pitch,dx=0.,sep=8.,
                    regrip=dict(goal=np.array([x,wall+side*8.,768.]),roll=17.,opening=11.,reset_gl=False))
                policy._grasp_reading=('rail',round(float(y),1),round(wall,1))
                policy._wrist_span_active=False
                return True
            p_deg,dx_mm,turn_deg=rp
            if (side==near_side and center[0]<=.144 and base_pitch>=-18.5
                    and ((side>0 and x-sx < -56.) or (side<0 and abs(x-sx) < 53.)
                         or (side<0 and x-sx < -56. and x<76.))):
                p_deg,dx_mm,turn_deg=min(0.,round(base_pitch)),0.,55.
            goal_mm,regrip_roll,dx_regrip,opening_regrip,gl_target,q_near,q_place=rg
            if side==near_side:
                tasks=list(steps(x+dx_mm,y,y-side*21.,turn=38.,sign=side,pitch=p_deg,sep=8.))[:5]
            else:
                tasks=list(steps(x+dx_mm,y,y-side*21.,turn=38.,sign=side,pitch=p_deg,sep=8.))[:4]
                tasks.append((4,stand_goal(x+dx_mm,y,795.,0.,24.5,p_deg),18,4.,.0015,.046))
                if dist>45.:
                    tasks.append((4,stand_goal(x+dx_mm,wall+side*36.,795.,0.,24.5,p_deg),48,5.,.002,.048))
            leave = _short_rail_exit if turn_deg <= 55. else _rail_wall_tasks
            tasks.extend(leave(x+dx_mm,wall,side,p_deg,turn=turn_deg))
            regrip_cfg=dict(goal=goal_mm,roll=regrip_roll,dx=dx_regrip,opening=opening_regrip,
                            gl=gl_target,reset_gl=True,certified=True)
            if q_near is not None and q_place is not None:
                regrip_cfg['pick_q']=q_near
                regrip_cfg['place_q']=q_place
            policy._braced_at.append((x,y))
            policy._survey.aim(policy,y-ref[1],side*90.,1)
            policy._bracing=dict(
                rail=True,n=0,j=0,tasks=tasks,sign=side,edge=wall,x=x,held=False,
                pitch=p_deg,dx=dx_mm,sep=8.,sx=sx,turn=turn_deg,retries=0,drags=0,
                regrip=regrip_cfg,
            )
            policy._grasp_reading=('rail',round(float(y),1),round(wall,1))
            policy._wrist_span_active=False
            return True
    return False


def _short_rail_exit(x_grip,wall,side,pitch,turn=55.):
    a=math.radians(turn);c=math.cos(a);sa=math.sin(a)
    yu=wall+side*(12.5*c+.8*sa-1.)
    ht=756.4+13.5*sa
    def tip(shift,dz,g=24.5):
        return stand_goal(x_grip,yu+side*shift,ht+dz,-side*turn,g,pitch)
    out=[]
    if side>0:
        out.append((5,tip(30.,18.),67,2.75,.0012,.045))
    out.extend([
        (5,tip(18.,9.),55,3.6,.0014,.048),
        (6,tip(6.,5.),16,2.5,.0008),
        (7,tip(0.,0.),17,1.2,.00047),
        (8,tip(.1,0.,28.),5,.7,.0005),
        (9,tip(8.*sa,8.*c,29.5),11,1.35,.001,.045),
        (10,tip(33.*sa,33.*c,33.),17,4.,.0018,.058),
        (11,stand_goal(x_grip,wall+side*49.,822.,0.,45.,pitch),76,5.,.0022,.059),
    ])
    return out


def _rail_wall_tasks(x_grip,wall,side,pitch,turn=58.):
    a=math.radians(turn);c=math.cos(a);sa=math.sin(a)
    yu=wall+side*(12.5*c+.8*sa-1.)
    ht=756.4+13.5*sa
    def tip(shift,dz,g=24.5):
        return stand_goal(x_grip,yu+side*shift,ht+dz,-side*turn,g,pitch)
    out=[]
    if side>0:
        out.append((5,tip(30.,18.),67,2.75,.0012,.045))
    out.extend([
        (5,tip(18.,9.),55,3.6,.0014,.048),
        (6,tip(6.,5.),16,2.5,.0008),
        (7,tip(0.,0.),17,1.2,.00047),
        # Release without dipping the lower pad into the 756 mm floor, then open
        # wide along a dual-clear exit so the upper pad rises cleanly above the
        # cookie top while the lower pad clears the bottom-away corner.
        (8,tip(.2,.5,29.0),7,.6,.0005),
        (9,tip(7.*sa,9.*c,36.5),11,1.5,.001,.045),
        (10,tip(30.*sa,33.*c,38.0),17,4.,.0018,.058),
        (11,stand_goal(x_grip,wall+side*49.,822.,0.,45.,pitch),76,5.,.0022,.059),
    ])
    return out


def _inspect_rail_lip(policy,obs,st):
    """Classify the cookie at the wall lip from the retracted wrist view (z~822, roll~0)."""
    rgb=obs.get('observation.images.left_wrist')
    if rgb is None or getattr(rgb,'ndim',0)!=3 or rgb.shape[:2]!=(256,256):
        return 'unknown',None,None,None
    pr=inverse_plane(policy.state,obs['observation.eef_pose'],.7623333)
    if pr is None:
        return 'unknown',None,None,None
    inv,eye=pr
    x0=float(st['x'])
    wall=float(st['edge'])
    side=float(st['sign'])
    # Patch (W=140, H=160) at 2 px/mm on z=762.333 mm: pu=70 -> x0, pv=20 -> wall,
    # increasing pv moves into the tray interior (+side).
    mm=np.array([[2.,0.,70.-2.*x0],[0.,2.*side,20.-2.*side*wall],[0.,0.,1.]],dtype=np.float64)
    H=mm@inv
    img=cv2.warpPerspective(rgb,H,(140,160))
    valid=cv2.warpPerspective(np.full((256,256),255,dtype=np.uint8),H,(140,160),flags=cv2.INTER_NEAREST)>128
    if float(valid[20:130,42:98].mean())<.80:
        return 'unknown',None,None,None
    lum=img.max(2)
    mask=((lum>32.)&(lum-img.min(2)>np.maximum(18.,lum*.20))&valid).astype(np.uint8)
    rows=mask[:,42:98].mean(1)>.55
    rows=cv2.morphologyEx(rows.astype(np.uint8)[:,None],cv2.MORPH_CLOSE,np.ones((3,1),np.uint8)).ravel()>.5
    runs=[(int(a),int(b)) for a,b in np.flatnonzero(np.diff(np.r_[0,rows.astype(np.uint8),0])).reshape(-1,2)
          if (b-a)>=8 and b>20 and a<140]
    if not runs:
        return 'empty',None,None,None
    pv_lo,pv_hi=runs[0]
    y_lo=(pv_lo-20.)*.5
    y_hi=(pv_hi-21.)*.5
    if y_lo>=45.:
        return 'empty',None,None,None
    # A properly leaning cookie (theta <= 36 deg) projects C_ba <= 19.2 mm from the wall
    # and its tall top overhangs y_local <= 0; a flat cookie extends to >= 25.0 mm.
    if y_hi<22.2 and y_lo<8.0:
        return 'standing',None,None,None
    y_lo_in=max(0.,y_lo)
    span=y_hi-y_lo_in
    if y_hi>=22.8 and 20.5<=span<=31.0:
        y_mid=.5*(y_lo_in+y_hi)
        y_flat=wall+side*y_mid
        dy_cam=float(eye[1]*1000.-y_flat)
        y_flat-=.5*math.copysign(max(0.,abs(dy_cam)-12.5),dy_cam)*.006333/max(.03,float(eye[2])-.756)
        r0=max(20,pv_lo)+4
        r1=min(160,pv_hi)-4
        x_flat=x0
        if r1>r0+4:
            band=mask[r0:r1,:].mean(0)>.65
            xruns=[(int(lo),int(hi)) for lo,hi in np.flatnonzero(np.diff(np.r_[0,band.astype(np.uint8),0])).reshape(-1,2)
                   if lo<70<hi]
            if xruns:
                u_lo,u_hi=xruns[0]
                if 90<=u_hi-u_lo<=116 and u_lo>=2 and u_hi<=138:
                    xc=x0+(.5*(u_lo+u_hi-1)-70.)*.5
                    dx_cam=float(eye[0]*1000.-xc)
                    xc-=.5*math.copysign(max(0.,abs(dx_cam)-25.),dx_cam)*.006333/max(.03,float(eye[2])-.756)
                    if abs(xc-x0)<=8.0:
                        x_flat=float(xc)
        return 'flat',float(x_flat),float(y_flat),float(y_lo_in)
    return 'unknown',None,None,None


def _recover_rail_lip(policy,obs,st,x_flat,y_flat,y_lo):
    """Recover a cookie that fell flat at the wall lip instead of running a narrow regrip."""
    wall=float(st['edge'])
    side=float(st['sign'])
    sx=st.get('sx')
    if y_lo<5.5:
        if st.get('drags',0)>=1 or st.get('retries',0)>=1:
            return False
        p_drag=float(st['pitch'])
        x_drag=x_flat+float(st.get('dx',0.))
        y_off=max(13.0,y_lo+11.5)
        y_touch=wall+side*y_off
        y_pull=wall+side*(y_off+26.0)
        if not rail_drag_reachable(x_drag,y_touch,y_pull,wall,side,p_drag):
            x_drag=x_flat
            if not rail_drag_reachable(x_drag,y_touch,y_pull,wall,side,p_drag):
                return False
        st['drags']=st.get('drags',0)+1
        st['x']=x_flat
        st['tasks'].extend([
            (12,stand_goal(x_drag,y_touch,778.,0.,10.,p_drag),22,5.0,.0018,.055),
            (12,stand_goal(x_drag,y_touch,762.0,0.,10.,p_drag),14,1.5,.0012,.046),
            (12,stand_goal(x_drag,y_pull,762.0,0.,10.,p_drag),22,2.0,.0018,.046),
            (12,stand_goal(x_drag,wall+side*49.,822.,0.,45.,p_drag),30,5.5,.0022,.058),
        ])
        policy._grasp_reading=('rail_drag',round(y_flat,1),round(wall,1))
        return True
    if st.get('retries',0)>=1:
        return False
    rp=plan_rail(x_flat,y_flat,wall,side,base_pitch=float(st['pitch']),z_carry=778.8,sx_mm=sx,turns=(60.,58.))
    if rp is None:
        return False
    p_deg,dx_mm,turn_deg=rp
    mc=policy._motion_cache
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    rg_prev=st['regrip']
    pick_q0=rg_prev.get('pick_q') if rg_prev.get('pick_q') is not None else mc.pick_q
    place_q0=rg_prev.get('place_q') if rg_prev.get('place_q') is not None else mc.place_q
    gl0=rg_prev.get('gl') if rg_prev.get('gl') is not None else mc.group_local
    rg2=plan_rail_regrip_any(pick_q0,place_q0,at,x_flat,wall,side,gl0,
                             allow_reorient=(mc.count<=1.5),lowered=bool(mc.transport_lowered>.5))
    if rg2 is not None:
        goal_mm,regrip_roll,dx_regrip,opening_regrip,gl_target,q_near,q_place=rg2
        new_rg=dict(goal=goal_mm,roll=regrip_roll,dx=dx_regrip,opening=opening_regrip,
                    gl=gl_target,reset_gl=True,certified=True)
        if q_near is not None and q_place is not None:
            new_rg['pick_q']=q_near
            new_rg['place_q']=q_place
        elif rg_prev.get('pick_q') is not None and rg_prev.get('place_q') is not None:
            new_rg['pick_q']=rg_prev['pick_q']
            new_rg['place_q']=rg_prev['place_q']
        st['regrip']=new_rg
    elif abs(x_flat-float(st['x']))>3.5:
        return False
    sep_use=max(4.5,min(9.0,float(y_lo)))
    rec=list(steps(x_flat+dx_mm,y_flat,y_flat-side*(12.5+sep_use),turn=38.,sign=side,pitch=p_deg,sep=sep_use))[:5]
    rec.extend(_rail_wall_tasks(x_flat+dx_mm,wall,side,p_deg,turn=turn_deg))
    st['retries']=st.get('retries',0)+1
    st['x']=x_flat
    st['dx']=dx_mm
    st['pitch']=p_deg
    st['turn']=turn_deg
    st['tasks'].extend(rec)
    policy._grasp_reading=('rail_retry',round(y_flat,1),round(wall,1))
    return True


def _front_patch_clear(policy,obs,x_mm,y_lo,y_hi,sx_mm,x_skip=None,y_skip=None):
    st=policy.state
    if float(st['calibration_active'][0,0])>.5:
        return True
    front=obs.get('observation.images.front') if isinstance(obs,dict) else None
    has_live=front is not None and getattr(front,'ndim',0)==3 and front.shape[2]==3 and front.size>0 and float(front.max())>1.
    ck=getattr(policy,'_last_cookie_mask',None)
    if not has_live and (ck is None or ck.ndim!=4 or ck.shape[-2:]!=(256,256)):
        return True
    from native_nn.vision import project_np
    x_a=max(sx_mm-108.,x_mm-24.)
    x_b=min(sx_mm+98.,x_mm+24.)
    if x_b<=x_a+1.:
        return True
    xs=np.linspace(x_a,x_b,7)*.001
    ys=np.linspace(min(y_lo,y_hi),max(y_lo,y_hi),9)*.001
    gx,gy=np.meshgrid(xs,ys)
    gx=gx.ravel();gy=gy.ravel()
    if x_skip is not None and y_skip is not None:
        keep=~((np.abs(gx*1000.-x_skip)<26.5)&(np.abs(gy*1000.-y_skip)<14.5))
        gx,gy=gx[keep],gy[keep]
        if gx.size==0:
            return True
    pts=np.stack([gx,gy,np.full(gx.size,.761)],axis=-1)
    uv=project_np(pts)
    if has_live:
        h_img,w_img=front.shape[:2]
        u=np.rint(uv[:,0]*((w_img-1)/255.)).astype(int)
        v=np.rint(uv[:,1]*((h_img-1)/255.)).astype(int)
        ok=(u>=0)&(u<w_img)&(v>=0)&(v<h_img)
        if not np.any(ok):
            return True
        rgb=front[v[ok],u[ok]].astype(np.float32)
        hi=rgb.max(1);lo=rgb.min(1)
        s=rgb.sum(1,keepdims=True)
        res=rgb[:,None,:]-_COOKIE_PALETTE[None,:,:]*s[:,None,:]
        d2=(res*res).sum(2)
        r2=(.075*s)**2
        hits=((d2<r2).any(1)&(194.5*hi-255.*lo>0.)&(hi>35.))
        return int(hits.sum())<=1
    u=np.rint(uv[:,0]).astype(int)
    v=np.rint(uv[:,1]).astype(int)
    ok=(u>=0)&(u<256)&(v>=0)&(v<256)
    if not np.any(ok):
        return True
    vals=ck[0,0].detach().cpu().numpy()[v[ok],u[ok]]
    return float(vals.mean())<.08 and float(vals.max())<.35


def _wall_clear(policy,obs,mask,lum,ref,col,x_mm,side,cur_col,wall_mm,sx_mm,sy_mm,x_self,y_self):
    st=policy.state
    rem=(st['source_initial_inventory'][0]*(1.-st['source_used'][0])).detach().cpu().numpy().reshape(4,20)
    pitch_y=19./3.+2.5
    y_start=wall_mm+side*(16. if side>0 else 14.)
    if col!=cur_col:
        rows=slice(0,9) if side>0 else slice(11,20)
        if float(rem[col,rows].max())>=.25:
            return False
        return _front_patch_clear(policy,obs,x_mm,y_start,wall_mm+side*62.,sx_mm,x_skip=x_self,y_skip=y_self)
    for r in range(20):
        yr=sy_mm+(r-9.5)*pitch_y
        if 0.<(yr-wall_mm)*side<36. and abs(yr-y_self)>16. and float(rem[col,r])>=.25:
            return False
    # Check any visible portion of the wall landing zone in the wrist image.
    k_lo=int(round(152.+2*(wall_mm+side*2.-ref[1])))
    k_hi=int(round(152.+2*(wall_mm+side*32.-ref[1])))
    r_lo,r_hi=max(1,min(k_lo,k_hi)),min(302,max(k_lo,k_hi))
    if r_hi>r_lo+4:
        idx=np.arange(r_lo,r_hi)
        y_idx=ref[1]+(idx-152.)*.5
        idx=idx[np.abs(y_idx-y_self)>15.]
        if len(idx)>=12:
            vis=lum[idx,62:114].mean(1)>50.
            if int(vis.sum())>=10 and float(mask[idx[vis],56:120].mean())>.045:
                return False
    return _front_patch_clear(policy,obs,x_mm,y_start,wall_mm+side*38.,sx_mm,x_skip=x_self,y_skip=y_self)


def distant_rail(policy,obs,center,peaks,resize=None):
    """Recover an isolated flat cookie at distant x (155-220 mm) or away from walls.

    Gated strictly behind pairs() and near-arm rail(). Prefers a 2-stage flat
    transfer to a confirmed-empty near-arm column (where pitch~0 rail + regrip
    have full geometric margin), falling back to a 7-DoF-certified pitched wall
    rail with rim-clear pitch-compensated regrip in the cookie's own column.
    """
    mc=policy._motion_cache
    if mc.count>4.5:return False
    rgb=obs.get('observation.images.left_wrist')
    if rgb is None:return False
    pr=inverse_plane(policy.state,obs['observation.eef_pose'],.7623333)
    if pr is None:return False
    inv,eye=pr
    ref=center*1000.
    matrix=np.array([[2.,0.,88-2*ref[0]],[0.,2.,152-2*ref[1]],[0.,0.,1.]])
    img=cv2.warpPerspective(rgb,matrix@inv,(176,304))
    lum=img.max(2)
    mask=((lum>32.)&(lum-img.min(2)>np.maximum(18.,lum*.20))).astype(np.uint8)
    fits,_=_extract_fits(mask,ref,eye,False)
    for cand in _extract_column_fits(mask,ref,eye):
        if not any(abs(cand[0]-f[0])<8. and abs(cand[1]-f[1])<8. for f in fits):
            fits.append(cand)
    if not fits:return False

    from native_nn.vision import SOURCE_HALF, WALL_HALF
    inner_hy=float(SOURCE_HALF[1])-float(WALL_HALF)
    st=policy.state
    sx=float(st['source_xy'][0,0])*1000.
    sy=float(st['source_xy'][0,1])*1000.
    narrow=float(st['source_layout'][0,0])>.5
    col_xs=sx+(np.array([-75.6,-25.2,25.2,75.6]) if narrow else np.array([-81.6,-27.2,27.2,81.6]))
    cur_col=int(st['selected_source'][0].argmax())//20
    rem=(st['source_initial_inventory'][0]*(1.-st['source_used'][0])).detach().cpu().numpy().reshape(4,20)
    base_pitch=pitch_of(mc.pick_q)
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    if mc.count>1.5:
        yaw_b=float(mc.box_pose[2])
        delta=-(round(mc.count)-1)*(19./6000.)
        at_eff=at+delta*np.array([-math.sin(yaw_b),math.cos(yaw_b),0.])
    else:
        at_eff=at

    for x,y,angle in sorted(fits,key=lambda z:abs(z[1]-ref[1])):
        if abs(angle)>3.3 or abs(y-ref[1])>23.:continue
        if any(abs(xx-x)<8. and abs(yy-y)<8. for xx,yy in policy._braced_at):continue
        if any(t[3]>.48 and abs(t[0]+ref[1]-y)<15. and t[2]>765 and t[4][4]<.60 for t in peaks):continue
        k=int(round(152.+2*(y-ref[1])))
        if any(k+d*41>=304 or k+d*41<0 for d in (-1,1)):continue
        if any(mask[k+d*np.arange(29,41),56:120].mean()>.10 for d in (-1,1)):continue

        # Strategy 1: Near-arm staging transfer -> proven low-pitch rail & regrip.
        near_cands=[]
        for c_idx in range(4):
            if c_idx==cur_col:continue
            xc=float(col_xs[c_idx])
            x_nom=sx-81.6 if c_idx==0 else xc
            if x_nom>142.:continue
            for side in (-1,1):
                wall=sy-side*1000.*inner_hy
                rows=slice(0,9) if side>0 else slice(11,20)
                x_use=x_nom
                pitch_y=19./3.+2.5
                col1_clear=all(
                    float(rem[1,r])<.25 or (cur_col==1 and abs(sy+(r-9.5)*pitch_y-y)<=16.)
                    for r in range(rows.start,rows.stop)
                )
                if c_idx==0 and col1_clear and abs(wall+side*42.-y)>28.:
                    # A second fallen bar can share the same row in the
                    # adjacent lane. Leave the full column pitch for it.
                    # When both bays are empty, leave room between the
                    # wrist housing and the left rim while turning upright.
                    x_shift=max(x_nom, min(128.,sx-58.))
                    if _wall_clear(policy,obs,mask,lum,ref,c_idx,x_shift,side,cur_col,wall,sx,sy,x,y):
                        x_use=x_shift
                if narrow and c_idx>0:
                    nbr_hi=(c_idx<3 and float(rem[c_idx+1,rows].max())>=.25)
                    nbr_lo=(float(rem[c_idx-1,rows].max())>=.25)
                    if nbr_hi or nbr_lo:
                        continue
                if not _wall_clear(policy,obs,mask,lum,ref,c_idx,x_use,side,cur_col,wall,sx,sy,x,y):
                    continue
                y_stage=wall+side*42.
                near_cands.append((0 if side<0 else 1,abs(x_use-x)+abs(y_stage-y),c_idx,x_use,side,wall,y_stage))
        near_cands.sort(key=lambda r:(r[0],r[1]))
        for _,_,c_idx,x_near,side,wall,y_stage in near_cands:
            sp=plan_stage_rail(x,y,x_near,y_stage,wall,side,base_pitch,mc.place_q,at_eff,
                               lowered=bool(mc.transport_lowered>.5),sx_mm=sx)
            if sp is None:continue
            p_pick,dx_pick,p_near,dx_wall,q_near,q_place=sp
            rg=plan_rail_regrip(q_near,q_place,at_eff,x_near,wall,side,np.array([0.,.002074,0.]))
            if rg is None:continue
            goal_mm,regrip_roll,dx_regrip,opening_regrip,gl_target=rg
            if mc.count>1.5 and (resize is None or not resize(policy,1,y*.001)):
                return False
            if abs(dx_regrip) > 10. and dx_regrip * dx_wall < 0.:
                dx_wall=0.
            x_rail=x_near+dx_wall
            tasks=list(steps(x+dx_pick,y,y-side*21.,turn=38.,sign=side,pitch=p_pick,sep=8.))[:4]
            tasks.extend([
                (4,stand_goal(x+dx_pick,y,796.,0.,24.5,p_pick),18,4.,.0015,.046),
                (4,stand_goal(x_near+dx_pick,y_stage,796.,0.,24.5,p_pick),48,5.5,.002,.048),
                (4,stand_goal(x_near+dx_pick,y_stage,766.,0.,24.5,p_pick),18,4.,.0014,.046),
                (4,stand_goal(x_near+dx_pick,y_stage,757.,0.,24.5,p_pick),14,1.4,.0006,.046),
                (8,stand_goal(x_near+dx_pick,y_stage,757.,0.,31.,p_pick),5,.7,.0005,.046),
                (10,stand_goal(x_near+dx_pick,y_stage,787.,0.,32.,p_pick),16,4.5,.0016,.050),
                (11,stand_goal(x_rail,y_stage,787.,0.,31.,p_near),56,5.,.002,.050),
            ])
            tasks.extend(list(steps(x_rail,y_stage,y_stage-side*21.,turn=38.,sign=side,pitch=p_near,sep=8.))[:5])
            tasks.extend(_rail_wall_tasks(x_rail,wall,side,p_near,turn=58.))
            policy._braced_at.append((x,y))
            policy._survey.aim(policy,y-ref[1],side*90.,1)
            policy._bracing=dict(
                rail=True,n=0,j=0,tasks=tasks,sign=side,edge=wall,x=x_near,held=False,
                pitch=p_near,dx=dx_wall,sep=8.,sx=sx,turn=58.,retries=0,drags=0,
                regrip=dict(goal=goal_mm,roll=regrip_roll,dx=dx_regrip,opening=opening_regrip,
                            gl=gl_target,reset_gl=True,pick_q=q_near,place_q=q_place,certified=True),
            )
            policy._grasp_reading=('stage_rail',round(float(y),1),round(x_near,1),round(wall,1))
            policy._wrist_span_active=False
            return True

        # Strategy 2: Same-column 7-DoF-certified pitched rail + rim-clear regrip.
        for side in (-1,1):
            wall=sy-side*1000.*inner_hy
            dist=(y-wall)*side
            if not 17.9<dist<170.:continue
            if not _wall_clear(policy,obs,mask,lum,ref,cur_col,x,side,cur_col,wall,sx,sy,x,y):
                continue
            z_carry=795. if dist>45. else 778.8
            rp=plan_rail(x,y,wall,side,base_pitch=base_pitch,z_carry=z_carry,sx_mm=sx)
            if rp is None:continue
            rg=plan_rail_regrip(mc.pick_q,mc.place_q,at_eff,x,wall,side,mc.group_local)
            if rg is None:continue
            p_deg,dx_mm,turn_deg=rp
            goal_mm,regrip_roll,dx_regrip,opening_regrip,gl_target=rg
            if mc.count>1.5 and (resize is None or not resize(policy,1,y*.001)):
                return False
            tasks=list(steps(x+dx_mm,y,y-side*21.,turn=38.,sign=side,pitch=p_deg,sep=8.))[:4]
            tasks.append((4,stand_goal(x+dx_mm,y,z_carry,0.,24.5,p_deg),18,4.,.0015,.046))
            if dist>45.:
                tasks.append((4,stand_goal(x+dx_mm,wall+side*36.,z_carry,0.,24.5,p_deg),48,5.,.002,.048))
            tasks.extend(_rail_wall_tasks(x+dx_mm,wall,side,p_deg,turn=turn_deg))
            policy._braced_at.append((x,y))
            policy._survey.aim(policy,y-ref[1],side*90.,1)
            policy._bracing=dict(
                rail=True,n=0,j=0,tasks=tasks,sign=side,edge=wall,x=x,held=False,
                pitch=p_deg,dx=dx_mm,sep=8.,sx=sx,turn=turn_deg,retries=0,drags=0,
                regrip=dict(goal=goal_mm,roll=regrip_roll,dx=dx_regrip,opening=opening_regrip,
                            gl=gl_target,reset_gl=True,certified=True),
            )
            policy._grasp_reading=('far_rail',round(float(y),1),round(wall,1))
            policy._wrist_span_active=False
            return True
    return False

def _attitude_yaw(phi,pitch=0.,yaw=0.):
    """World-Y pitch, world-X roll, then world-Z yaw so flat pads stay horizontal at any yaw."""
    q=attitude(phi,pitch)
    if abs(yaw)>1.e-6:
        az=math.radians(yaw)*.5
        q=_qmul_np(np.array([math.cos(az),0.,0.,math.sin(az)]),q)
    return q


def _goal_yaw(x,y,tip,phi,gap,pitch=0.,yaw=0.,tip_ref=756.8):
    if abs(yaw)<=1.e-6:
        return stand_goal(x,y,tip,phi,gap,pitch,tip_ref)
    q=_attitude_yaw(phi,pitch,yaw)
    if abs(pitch)<1.e-6:
        p=np.array([x,y,tip],dtype=float)*.001-_qrot_np(q,np.array([0.,.002074,0.]))
    else:
        shift=contact_shift_mm(pitch,tip_ref)
        yr=math.radians(yaw)
        p=np.array([x-shift*math.cos(yr),y-shift*math.sin(yr),tip],dtype=float)*.001-_qrot_np(q,np.array([0.,.002074,-.010]))
    return p,q,(gap-5.3616)/85.


def _extract_diag_fits(mask_img,valid_img,ref,origin,sx,sy,inner_hy_mm):
    """Extract visually confirmed isolated diagonal or off-grid flat 50x25 mm pieces."""
    fits=[]
    h_img,w_img=mask_img.shape
    s_par=.006333/max(.03,float(origin[2])-.756)
    ox=float(origin[0])*1000.
    oy=float(origin[1])*1000.
    for c in cv2.findContours(mask_img,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        area=cv2.contourArea(c)
        if area<3900.:
            continue
        (u,v),(w,h),a=cv2.minAreaRect(c)
        if w<h:
            w,h=h,w
            a+=90.
        a=(a+90.)%180.-90.
        if abs(a)>34.0:
            continue
        if not (93.<=w<=116. and 45.5<=h<=59.0):
            continue
        if area/(w*h)<.865:
            continue
        us=c[:,0,0]
        vs=c[:,0,1]
        if int(us.min())<=2 or int(us.max())>=w_img-3 or int(vs.min())<=2 or int(vs.max())>=h_img-3:
            continue
        if any(not bool(valid_img[np.clip(vs+dv,0,h_img-1),np.clip(us+du,0,w_img-1)].all())
               for du,dv in ((0,0),(-2,0),(2,0),(0,-2),(0,2))):
            continue
        x=float(ref[0]+(u-112.)*.5)
        y=float(ref[1]+(v-152.)*.5)
        yr=math.radians(a)
        ca,sa=math.cos(yr),math.sin(yr)
        dx_cam=ox-x
        dy_cam=oy-y
        d_long=dx_cam*ca+dy_cam*sa
        d_short=-dx_cam*sa+dy_cam*ca
        par_long=max(0.,abs(d_long)-25.)*s_par
        par_short=max(0.,abs(d_short)-12.5)*s_par
        c_long=.5*math.copysign(par_long,d_long)
        c_short=.5*math.copysign(par_short,d_short)
        x-=c_long*ca-c_short*sa
        y-=c_long*sa+c_short*ca
        w_true=w*.5-par_long
        h_true=h*.5-par_short
        if not (46.0<=w_true<=54.0 and 22.2<=h_true<=28.0):
            continue
        if abs(x-ref[0])>13.5 or abs(y-ref[1])>23.0:
            continue
        # Leave straight on-grid pieces solely to rail() / distant_rail().
        if abs(a)<=3.3 and abs(x-ref[0])<=7.0:
            continue
        # Confirm the whole 50x25 footprint lies inside the source tray interior.
        hx_c=25.*abs(ca)+12.5*abs(sa)
        hy_c=25.*abs(sa)+12.5*abs(ca)
        if not (sx-114.6<=x-hx_c and x+hx_c<=sx+114.6
                and sy-inner_hy_mm-2.0<=y-hy_c and y+hy_c<=sy+inner_hy_mm+2.0):
            continue
        fits.append((float(x),float(y),float(a)))
    return fits


def _diag_pads_clear(mask,valid,ref,x,y,yaw_deg,dl_mm=0.):
    """Verify both rotated pad-landing corridors outside the 50 mm long edges are visible and empty."""
    yr=math.radians(yaw_deg)
    ca,sa=math.cos(yr),math.sin(yr)
    ss=np.linspace(dl_mm-14.5,dl_mm+14.5,11)
    ts_pos=np.linspace(14.5,21.5,5)
    h_m,w_m=mask.shape
    for side_t in (-1.,1.):
        gs,gt=np.meshgrid(ss,side_t*ts_pos)
        wx=x+gs*ca-gt*sa
        wy=y+gs*sa+gt*ca
        u=np.rint(112.+2.*(wx-ref[0])).astype(int)
        v=np.rint(152.+2.*(wy-ref[1])).astype(int)
        if int(u.min())<0 or int(u.max())>=w_m or int(v.min())<0 or int(v.max())>=h_m:
            return False
        if float(valid[v,u].mean())<.90 or float(mask[v,u].mean())>.08:
            return False
    return True


def _diag_pick_wall_clear(x_g,y_g,yaw_deg,pitch_deg,open_w,sx,sy,inner_hy_mm,margin=1.5):
    """Verify the open yawed fingers and pitched base clear all four source tray inner walls."""
    yr=math.radians(yaw_deg)
    ca,sa=math.cos(yr),math.sin(yr)
    alpha=math.radians(max(0.,-float(pitch_deg)))
    shift=contact_shift_mm(pitch_deg,756.8)
    s_lo=-shift-19.2*math.sin(alpha)-1.5
    s_hi=20.*math.cos(alpha)-shift+1.5
    t_out=.5*float(open_w)+4.8
    x_lo=sx-112.6+margin
    x_hi=sx+112.6-margin
    y_lo=sy-inner_hy_mm+margin
    y_hi=sy+inner_hy_mm-margin
    for s in (s_lo,s_hi):
        for t in (-t_out,t_out):
            px=x_g+s*ca-t*sa
            py=y_g+s*sa+t*ca
            if not (x_lo<=px<=x_hi and y_lo<=py<=y_hi):
                return False
    if alpha>1.e-4:
        z_base=756.8+57.07*math.cos(alpha)
        if z_base-43.0*math.sin(alpha)<776.5:
            bx=x_g-57.07*math.sin(alpha)*ca
            by=y_g-57.07*math.sin(alpha)*sa
            dz=max(0.,z_base-776.0)
            ratio=dz/(43.0*max(1.e-6,math.sin(alpha)))
            r_cut=0. if ratio>=1.0 else 43.0*math.sqrt(max(0.,1.0-ratio*ratio))
            if not (x_lo+r_cut<=bx<=x_hi-r_cut and y_lo+r_cut<=by<=y_hi-r_cut):
                return False
    return True


def _front_patch_clear_rot(policy,obs,x_mm,y_lo,y_hi,sx_mm,x_skip,y_skip,yaw_deg):
    """Front-camera landing-zone check masking out the target piece's own rotated 50x25 footprint."""
    st=policy.state
    if float(st['calibration_active'][0,0])>.5:
        return True
    front=obs.get('observation.images.front') if isinstance(obs,dict) else None
    has_live=front is not None and getattr(front,'ndim',0)==3 and front.shape[2]==3 and front.size>0 and float(front.max())>1.
    ck=getattr(policy,'_last_cookie_mask',None)
    if not has_live and (ck is None or ck.ndim!=4 or ck.shape[-2:]!=(256,256)):
        return True
    from native_nn.vision import project_np
    x_a=max(sx_mm-108.,x_mm-24.)
    x_b=min(sx_mm+98.,x_mm+24.)
    if x_b<=x_a+1.:
        return True
    xs=np.linspace(x_a,x_b,7)*.001
    ys=np.linspace(min(y_lo,y_hi),max(y_lo,y_hi),9)*.001
    gx,gy=np.meshgrid(xs,ys)
    gx=gx.ravel();gy=gy.ravel()
    yr=math.radians(yaw_deg)
    ca,sa=math.cos(yr),math.sin(yr)
    dx_s=gx*1000.-x_skip
    dy_s=gy*1000.-y_skip
    keep=~((np.abs(dx_s*ca+dy_s*sa)<26.5)&(np.abs(-dx_s*sa+dy_s*ca)<14.5))
    gx,gy=gx[keep],gy[keep]
    if gx.size==0:
        return True
    pts=np.stack([gx,gy,np.full(gx.size,.761)],axis=-1)
    uv=project_np(pts)
    if has_live:
        h_img,w_img=front.shape[:2]
        u=np.rint(uv[:,0]*((w_img-1)/255.)).astype(int)
        v=np.rint(uv[:,1]*((h_img-1)/255.)).astype(int)
        ok=(u>=0)&(u<w_img)&(v>=0)&(v<h_img)
        if not np.any(ok):
            return True
        rgb=front[v[ok],u[ok]].astype(np.float32)
        hi=rgb.max(1);lo=rgb.min(1)
        s=rgb.sum(1,keepdims=True)
        res=rgb[:,None,:]-_COOKIE_PALETTE[None,:,:]*s[:,None,:]
        d2=(res*res).sum(2)
        r2=(.075*s)**2
        hits=((d2<r2).any(1)&(194.5*hi-255.*lo>0.)&(hi>35.))
        return int(hits.sum())<=1
    u=np.rint(uv[:,0]).astype(int)
    v=np.rint(uv[:,1]).astype(int)
    ok=(u>=0)&(u<256)&(v>=0)&(v<256)
    if not np.any(ok):
        return True
    vals=ck[0,0].detach().cpu().numpy()[v[ok],u[ok]]
    return float(vals.mean())<.08 and float(vals.max())<.35


def _diag_wall_clear(policy,obs,mask,valid,lum,ref,col,x_mm,side,cur_col,wall_mm,sx_mm,sy_mm,x_self,y_self,yaw_deg):
    """Verify the target wall corridor is free of other stock while excluding the rotated target piece."""
    st=policy.state
    rem=(st['source_initial_inventory'][0]*(1.-st['source_used'][0])).detach().cpu().numpy().reshape(4,20)
    pitch_y=19./3.+2.5
    y_start=wall_mm+side*(16. if side>0 else 14.)
    if col!=cur_col:
        rows=slice(0,9) if side>0 else slice(11,20)
        if float(rem[col,rows].max())>=.25:
            return False
        return _front_patch_clear_rot(policy,obs,x_mm,y_start,wall_mm+side*62.,sx_mm,x_self,y_self,yaw_deg)
    yr=math.radians(yaw_deg)
    ca,sa=math.cos(yr),math.sin(yr)
    hy_self=25.*abs(sa)+12.5*abs(ca)
    for r in range(20):
        yr_row=sy_mm+(r-9.5)*pitch_y
        if 0.<(yr_row-wall_mm)*side<36. and abs(yr_row-y_self)>hy_self+3.5 and float(rem[col,r])>=.25:
            return False
    u_lo=max(1,int(round(112.+2.*(x_mm-24.-ref[0]))))
    u_hi=min(223,int(round(112.+2.*(x_mm+24.-ref[0]))))
    v_a=int(round(152.+2.*(wall_mm+side*2.-ref[1])))
    v_b=int(round(152.+2.*(wall_mm+side*34.-ref[1])))
    v_lo,v_hi=max(1,min(v_a,v_b)),min(303,max(v_a,v_b))
    if v_hi>v_lo+4 and u_hi>u_lo+8:
        vv,uu=np.mgrid[v_lo:v_hi,u_lo:u_hi]
        wx=ref[0]+(uu-112.)*.5
        wy=ref[1]+(vv-152.)*.5
        dx_s=wx-x_self
        dy_s=wy-y_self
        not_self=~((np.abs(dx_s*ca+dy_s*sa)<26.5)&(np.abs(-dx_s*sa+dy_s*ca)<14.5))
        vis=valid[v_lo:v_hi,u_lo:u_hi]&(lum[v_lo:v_hi,u_lo:u_hi]>45.)&not_self
        if int(vis.sum())>=160 and float(mask[v_lo:v_hi,u_lo:u_hi][vis].mean())>.045:
            return False
    return _front_patch_clear_rot(policy,obs,x_mm,y_start,wall_mm+side*38.,sx_mm,x_self,y_self,yaw_deg)


def _diag_candidates(x_ref,sx_mm,base_pitch):
    base=[(p,dl) for p,dl in _rail_candidates(x_ref,sx_mm,base_pitch) if abs(dl)<=13.0]
    pitches=[]
    for p,_ in base:
        if p not in pitches:
            pitches.append(p)
    out=list(base)
    seen=set(out)
    for dl in (0.,-6.,6.,-10.,10.,-13.,13.):
        for p in pitches:
            if (p,dl) not in seen:
                seen.add((p,dl))
                out.append((p,dl))
    return out


def _plan_diag_direct_rail(x,y,yaw_deg,x_rail,wall,side,base_pitch,sx_mm,sy_mm,inner_hy_mm,mask,valid,ref,open_w=31.0,turns=(58.,56.)):
    """Certify 7-DoF reachability and clearances for yawed pick -> mid-air un-yaw -> same-column rail."""
    yr=math.radians(yaw_deg)
    ca,sa=math.cos(yr),math.sin(yr)
    cands=_diag_candidates(x_rail,sx_mm,base_pitch)
    pads_cache={}
    for x_margin in (3.5,1.0,None):
        for turn in turns:
            a_t=math.radians(turn);ct=math.cos(a_t);st_t=math.sin(a_t)
            yu=wall+side*(12.5*ct+.8*st_t-1.)
            ht=756.4+13.5*st_t
            for r_slack,c_slack in ((-.008,-.022),(-.003,-.008)):
                for p_deg,dl_mm in cands:
                    if not _rail_base_clear(p_deg,turn,ht):
                        continue
                    x_r=x_rail+dl_mm
                    if x_margin is not None and not _rail_x_wall_clear(x_r,sx_mm,p_deg,turn,margin=x_margin):
                        continue
                    if dl_mm not in pads_cache:
                        pads_cache[dl_mm]=_diag_pads_clear(mask,valid,ref,x,y,yaw_deg,dl_mm)
                    if not pads_cache[dl_mm]:
                        continue
                    x_g=x+dl_mm*ca
                    y_g=y+dl_mm*sa
                    if not _diag_pick_wall_clear(x_g,y_g,yaw_deg,p_deg,open_w,sx_mm,sy_mm,inner_hy_mm):
                        continue
                    probes=(
                        _goal_yaw(x_g,y_g,790.,0.,open_w,p_deg,yaw_deg),
                        _goal_yaw(x_g,y_g,756.8,0.,24.5,p_deg,yaw_deg),
                        _goal_yaw(x_g,y_g,795.,0.,24.5,p_deg,yaw_deg),
                        _goal_yaw(x+dl_mm*math.cos(.5*yr),y+dl_mm*math.sin(.5*yr),795.,0.,24.5,p_deg,.5*yaw_deg),
                        stand_goal(x+dl_mm,y,795.,0.,24.5,p_deg),
                        stand_goal(.5*(x+x_rail)+dl_mm,.5*(y+wall+side*36.),795.,0.,24.5,p_deg),
                        stand_goal(x_r,wall+side*36.,795.,0.,24.5,p_deg),
                        stand_goal(x_r,yu+side*30.,ht+18.,-side*turn,24.5,p_deg) if side>0 else stand_goal(x_r,yu+side*18.,max(795.,ht+9.),-side*turn,24.5,p_deg),
                        stand_goal(x_r,yu+side*18.,ht+9.,-side*turn,24.5,p_deg),
                        stand_goal(x_r,yu,ht,-side*turn,24.5,p_deg),
                        stand_goal(x_r,yu+side*7.*st_t,ht+9.*ct,-side*turn,36.5,p_deg),
                        stand_goal(x_r,yu+side*30.*st_t,ht+33.*ct,-side*turn,38.,p_deg),
                        stand_goal(x_r,wall+side*49.,822.,0.,45.,p_deg),
                    )
                    if all(_arm_pose_reachable_7dof(pos,quat,radial_slack=r_slack,cut_slack=c_slack) for pos,quat,_ in probes):
                        return p_deg,dl_mm,turn
    return None


def _plan_diag_stage_pick(x,y,yaw_deg,x_near,y_stage,base_pitch,sx_mm,sy_mm,inner_hy_mm,mask,valid,ref,open_w=31.0):
    """Certify Stage 1 of a 2-stage transfer: yawed pick -> mid-air un-yaw -> flat straight set-down."""
    yr=math.radians(yaw_deg)
    ca,sa=math.cos(yr),math.sin(yr)
    cands=_diag_candidates(x,sx_mm,base_pitch)
    pads_cache={}
    for r_slack,c_slack in ((-.008,-.020),(-.003,-.008)):
        for p_deg,dl_mm in cands:
            if dl_mm not in pads_cache:
                pads_cache[dl_mm]=_diag_pads_clear(mask,valid,ref,x,y,yaw_deg,dl_mm)
            if not pads_cache[dl_mm]:
                continue
            x_g=x+dl_mm*ca
            y_g=y+dl_mm*sa
            if not _diag_pick_wall_clear(x_g,y_g,yaw_deg,p_deg,open_w,sx_mm,sy_mm,inner_hy_mm):
                continue
            if not _diag_pick_wall_clear(x_near+dl_mm,y_stage,0.,p_deg,31.0,sx_mm,sy_mm,inner_hy_mm):
                continue
            probes=(
                _goal_yaw(x_g,y_g,790.,0.,open_w,p_deg,yaw_deg),
                _goal_yaw(x_g,y_g,756.8,0.,24.5,p_deg,yaw_deg),
                _goal_yaw(x_g,y_g,796.,0.,24.5,p_deg,yaw_deg),
                _goal_yaw(x+dl_mm*math.cos(.5*yr),y+dl_mm*math.sin(.5*yr),796.,0.,24.5,p_deg,.5*yaw_deg),
                stand_goal(x+dl_mm,y,796.,0.,24.5,p_deg),
                stand_goal(.5*(x+x_near)+dl_mm,.5*(y+y_stage),796.,0.,24.5,p_deg),
                stand_goal(x_near+dl_mm,y_stage,796.,0.,24.5,p_deg),
                stand_goal(x_near+dl_mm,y_stage,757.0,0.,24.5,p_deg),
                stand_goal(x_near+dl_mm,y_stage,787.,0.,32.,p_deg),
            )
            if all(_arm_pose_reachable_7dof(pos,quat,radial_slack=r_slack,cut_slack=c_slack) for pos,quat,_ in probes):
                return p_deg,dl_mm
    return None


def diagonal_rail(policy,obs,center,peaks,resize=None):
    """Additive fallback: lift an isolated diagonal/off-grid flat cookie, un-yaw in air, and stand via wall rail.

    Gated strictly behind pairs(), rail(), and distant_rail(), and yields whenever
    an ordinary upright or closer leaning pick is available at the planned aim.
    """
    mc=policy._motion_cache
    if mc.count>4.5:
        return False
    k_plan=max(1,int(round(mc.count)))
    # A diagonal flat can project onto the same thin image strip used
    # by the upright detector. Resolve this conflict using a second view.
    span_r=7.0+4.42*(k_plan-1)
    toppled=bool(getattr(policy,'_toppled_pick',False))
    conflict = any(abs(t[0])<span_r and t[3]>.32 and abs(t[1])<22. and t[4][4]<.45 for t in peaks)
    conflict |= (not toppled and any(abs(t[0])<15. and t[3]>.46 and abs(t[1])<=68.5 and t[4][4]<=.24 and t[2]>765.0 for t in peaks))
    upper=getattr(policy,'_flat_reference',None)
    if conflict and (upper is None or k_plan>1 or any(
            abs(t[0])<span_r and t[3]>.77 and abs(t[1])<20. for t in peaks)):
        return False
    rgb=obs.get('observation.images.left_wrist')
    if rgb is None or getattr(rgb,'ndim',0)!=3 or rgb.shape[2]!=3:
        return False
    pr=inverse_plane(policy.state,obs['observation.eef_pose'],.7623333)
    if pr is None:
        return False
    inv,eye=pr
    ref=center*1000.
    matrix=np.array([[2.,0.,112.-2.*ref[0]],[0.,2.,152.-2.*ref[1]],[0.,0.,1.]],dtype=np.float64)
    h_mat=matrix@inv
    img=cv2.warpPerspective(rgb,h_mat,(224,304))
    valid=cv2.warpPerspective(np.full(rgb.shape[:2],255,dtype=np.uint8),h_mat,(224,304),flags=cv2.INTER_NEAREST)>128
    lum=img.max(2)
    mask=((lum>32.)&(lum-img.min(2)>np.maximum(18.,lum*.20))&valid).astype(np.uint8)

    from native_nn.vision import SOURCE_HALF, WALL_HALF
    inner_hy_mm=1000.*(float(SOURCE_HALF[1])-float(WALL_HALF))
    st=policy.state
    sx=float(st['source_xy'][0,0])*1000.
    sy=float(st['source_xy'][0,1])*1000.
    fits=_extract_diag_fits(mask,valid,ref,eye,sx,sy,inner_hy_mm)
    if not fits:
        return False
    if conflict:
        pr_high=inverse_plane(policy.state,upper[1],.7623333)
        if pr_high is None:return False
        inv_high,eye_high=pr_high
        if eye_high[2]-eye[2]<.018:return False
        hh=matrix@inv_high
        frame=cv2.warpPerspective(upper[0],hh,(224,304))
        ok=cv2.warpPerspective(np.full(upper[0].shape[:2],255,dtype=np.uint8),hh,(224,304),flags=cv2.INTER_NEAREST)>128
        val=frame.max(2)
        colors=((val>32.)&(val-frame.min(2)>np.maximum(18.,val*.20))&ok).astype(np.uint8)
        high=_extract_diag_fits(colors,ok,ref,eye_high,sx,sy,inner_hy_mm)
        fits=[(x,y,a) for x,y,a in fits if abs(a)>5. and any(
            abs(x-x2)<2.5 and abs(y-y2)<2. and abs(a-a2)<3.5 for x2,y2,a2 in high)]
        if not fits:return False

    narrow=float(st['source_layout'][0,0])>.5
    col_xs=sx+(np.array([-75.6,-25.2,25.2,75.6]) if narrow else np.array([-81.6,-27.2,27.2,81.6]))
    cur_col=int(st['selected_source'][0].argmax())//20
    rem=(st['source_initial_inventory'][0]*(1.-st['source_used'][0])).detach().cpu().numpy().reshape(4,20)
    base_pitch=pitch_of(mc.pick_q)
    lowered=bool(mc.transport_lowered>.5)
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    if mc.count>1.5:
        yaw_b=float(mc.box_pose[2])
        delta=-(round(mc.count)-1)*(19./6000.)
        at_eff=at+delta*np.array([-math.sin(yaw_b),math.cos(yaw_b),0.])
    else:
        at_eff=at
    open_w=31.0
    pitch_y=19./3.+2.5

    def _try_direct(x,y,angle):
        near_side=1 if y<sy else -1
        x_col=float(np.clip(col_xs[cur_col],sx-85.0,sx+85.0))
        yr=math.radians(angle)
        ca,sa=math.cos(yr),math.sin(yr)
        for side in (near_side,-near_side):
            wall=sy-side*inner_hy_mm
            dist=(y-wall)*side
            if not 16.<dist<175.:
                continue
            x_cands=[x_col]
            if cur_col==0:
                rows=slice(0,9) if side>0 else slice(11,20)
                if float(rem[1,rows].max())<.25:
                    x_shift=max(x_col,min(128.,sx-58.))
                    if abs(x_shift-x_col)>2.0:
                        x_cands.insert(0,x_shift)
            for x_rail in x_cands:
                if not _diag_wall_clear(policy,obs,mask,valid,lum,ref,cur_col,x_rail,side,cur_col,wall,sx,sy,x,y,angle):
                    continue
                rp=_plan_diag_direct_rail(x,y,angle,x_rail,wall,side,base_pitch,sx,sy,inner_hy_mm,mask,valid,ref,open_w=open_w)
                if rp is None:
                    continue
                rg=plan_rail_regrip_any(mc.pick_q,mc.place_q,at_eff,x_rail,wall,side,mc.group_local,
                                        allow_reorient=True,lowered=lowered)
                if rg is None:
                    continue
                p_deg,dl_mm,turn_deg=rp
                goal_mm,regrip_roll,dx_regrip,opening_regrip,gl_target,q_near,q_place=rg
                if mc.count>1.5 and (resize is None or not resize(policy,1,y*.001)):
                    return False
                x_g=x+dl_mm*ca
                y_g=y+dl_mm*sa
                tasks=[
                    (0,_goal_yaw(x_g,y_g,790.,0.,open_w,p_deg,angle),44,6.5,.0014,.062),
                    (1,_goal_yaw(x_g,y_g,765.,0.,open_w,p_deg,angle),16,4.5,.0012,.052),
                    (2,_goal_yaw(x_g,y_g,756.8,0.,open_w,p_deg,angle),14,1.6,.00045,.046),
                    (3,_goal_yaw(x_g,y_g,756.8,0.,24.5,p_deg,angle),14,1.0,.0005,.046),
                    (4,_goal_yaw(x_g,y_g,795.,0.,24.5,p_deg,angle),24,4.0,.0015,.046),
                ]
                if abs(angle)>1.5:
                    tasks.append((4,stand_goal(x+dl_mm,y,795.,0.,24.5,p_deg),32,3.5,.002,.046))
                tasks.append((4,stand_goal(x_rail+dl_mm,wall+side*36.,795.,0.,24.5,p_deg),52,5.0,.002,.048))
                tasks.extend(_rail_wall_tasks(x_rail+dl_mm,wall,side,p_deg,turn=turn_deg))
                regrip_cfg=dict(goal=goal_mm,roll=regrip_roll,dx=dx_regrip,opening=opening_regrip,
                                gl=gl_target,reset_gl=True,certified=True)
                if q_near is not None and q_place is not None:
                    regrip_cfg['pick_q']=q_near
                    regrip_cfg['place_q']=q_place
                policy._braced_at.append((x,y))
                policy._survey.aim(policy,y-ref[1],side*90.,1)
                policy._bracing=dict(
                    rail=True,n=0,j=0,tasks=tasks,sign=side,edge=wall,x=x_rail,held=False,
                    pitch=p_deg,dx=dl_mm,sep=8.,sx=sx,turn=turn_deg,retries=0,drags=0,
                    regrip=regrip_cfg,
                )
                policy._grasp_reading=('diag_rail',round(float(y),1),round(float(angle),1),round(wall,1))
                policy._wrist_span_active=False
                return True
        return False

    def _try_stage(x,y,angle):
        yr=math.radians(angle)
        ca,sa=math.cos(yr),math.sin(yr)
        near_cands=[]
        for c_idx in range(4):
            if c_idx==cur_col:
                continue
            xc=float(col_xs[c_idx])
            x_nom=sx-81.6 if c_idx==0 else xc
            if x_nom>142.:
                continue
            for side in (-1,1):
                wall=sy-side*inner_hy_mm
                rows=slice(0,9) if side>0 else slice(11,20)
                x_use=x_nom
                col1_clear=all(
                    float(rem[1,r])<.25 or (cur_col==1 and abs(sy+(r-9.5)*pitch_y-y)<=26.)
                    for r in range(rows.start,rows.stop)
                )
                if c_idx==0 and col1_clear and abs(wall+side*42.-y)>28.:
                    x_shift=max(x_nom,min(128.,sx-58.))
                    if _diag_wall_clear(policy,obs,mask,valid,lum,ref,c_idx,x_shift,side,cur_col,wall,sx,sy,x,y,angle):
                        x_use=x_shift
                if narrow and c_idx>0:
                    nbr_hi=(c_idx<3 and float(rem[c_idx+1,rows].max())>=.25)
                    nbr_lo=(float(rem[c_idx-1,rows].max())>=.25)
                    if nbr_hi or nbr_lo:
                        continue
                if not _diag_wall_clear(policy,obs,mask,valid,lum,ref,c_idx,x_use,side,cur_col,wall,sx,sy,x,y,angle):
                    continue
                y_stage=wall+side*42.
                near_cands.append((0 if side<0 else 1,abs(x_use-x)+abs(y_stage-y),c_idx,x_use,side,wall,y_stage))
        near_cands.sort(key=lambda r:(r[0],r[1]))
        for _,_,c_idx,x_near,side,wall,y_stage in near_cands:
            sp2=plan_stage_rail(x_near,y_stage,x_near,y_stage,wall,side,0.,mc.place_q,at_eff,
                                lowered=lowered,sx_mm=sx)
            if sp2 is None:
                continue
            _,_,p_near,dx_wall,q_near,q_place=sp2
            rg=plan_rail_regrip(q_near,q_place,at_eff,x_near,wall,side,np.array([0.,.002074,0.]))
            if rg is None:
                continue
            sp1=_plan_diag_stage_pick(x,y,angle,x_near,y_stage,base_pitch,sx,sy,inner_hy_mm,mask,valid,ref,open_w=open_w)
            if sp1 is None:
                continue
            p_pick,dl_pick=sp1
            goal_mm,regrip_roll,dx_regrip,opening_regrip,gl_target=rg
            if mc.count>1.5 and (resize is None or not resize(policy,1,y*.001)):
                return False
            if abs(dx_regrip)>10. and dx_regrip*dx_wall<0.:
                dx_wall=0.
            x_rail=x_near+dx_wall
            x_g=x+dl_pick*ca
            y_g=y+dl_pick*sa
            tasks=[
                (0,_goal_yaw(x_g,y_g,790.,0.,open_w,p_pick,angle),44,6.5,.0014,.062),
                (1,_goal_yaw(x_g,y_g,765.,0.,open_w,p_pick,angle),16,4.5,.0012,.052),
                (2,_goal_yaw(x_g,y_g,756.8,0.,open_w,p_pick,angle),14,1.6,.00045,.046),
                (3,_goal_yaw(x_g,y_g,756.8,0.,24.5,p_pick,angle),14,1.0,.0005,.046),
                (4,_goal_yaw(x_g,y_g,796.,0.,24.5,p_pick,angle),24,4.0,.0015,.046),
            ]
            if abs(angle)>1.5:
                tasks.append((4,stand_goal(x+dl_pick,y,796.,0.,24.5,p_pick),32,3.5,.002,.046))
            tasks.extend([
                (4,stand_goal(x_near+dl_pick,y_stage,796.,0.,24.5,p_pick),52,5.5,.002,.048),
                (4,stand_goal(x_near+dl_pick,y_stage,766.,0.,24.5,p_pick),18,4.,.0014,.046),
                (4,stand_goal(x_near+dl_pick,y_stage,757.,0.,24.5,p_pick),14,1.4,.0006,.046),
                (8,stand_goal(x_near+dl_pick,y_stage,757.,0.,31.,p_pick),5,.7,.0005,.046),
                (10,stand_goal(x_near+dl_pick,y_stage,787.,0.,32.,p_pick),16,4.5,.0016,.050),
                (11,stand_goal(x_rail,y_stage,787.,0.,31.,p_near),56,5.,.002,.050),
            ])
            tasks.extend(list(steps(x_rail,y_stage,y_stage-side*21.,turn=38.,sign=side,pitch=p_near,sep=8.))[:5])
            tasks.extend(_rail_wall_tasks(x_rail,wall,side,p_near,turn=58.))
            policy._braced_at.append((x,y))
            policy._survey.aim(policy,y-ref[1],side*90.,1)
            policy._bracing=dict(
                rail=True,n=0,j=0,tasks=tasks,sign=side,edge=wall,x=x_near,held=False,
                pitch=p_near,dx=dx_wall,sep=8.,sx=sx,turn=58.,retries=0,drags=0,
                regrip=dict(goal=goal_mm,roll=regrip_roll,dx=dx_regrip,opening=opening_regrip,
                            gl=gl_target,reset_gl=True,pick_q=q_near,place_q=q_place,certified=True),
            )
            policy._grasp_reading=('diag_stage',round(float(y),1),round(float(angle),1),round(x_near,1),round(wall,1))
            policy._wrist_span_active=False
            return True
        return False

    for x,y,angle in sorted(fits,key=lambda z:abs(z[1]-ref[1])):
        if any(abs(xx-x)<8. and abs(yy-y)<8. for xx,yy in policy._braced_at):
            continue
        if any(t[3]>.48 and abs(t[0]+ref[1]-y)<15. and t[2]>765.5 and t[4][4]<.55 for t in peaks):
            continue
        if (not toppled) and any(
            abs(t[0]+ref[1]-y)>14. and abs(t[0])<abs(y-ref[1])
            and t[3]>.46 and abs(t[1])<=68.5 and t[4][4]<=.24 and t[2]>764.5
            for t in peaks
        ):
            continue
        if x<=144.:
            if _try_direct(x,y,angle) or _try_stage(x,y,angle):
                return True
        else:
            if _try_stage(x,y,angle) or _try_direct(x,y,angle):
                return True
    return False

def begin(policy,obs,center,peaks,resize=None):
    mc=policy._motion_cache
    options=pairs(obs.get('observation.images.left_wrist'),obs['observation.eef_pose'],policy.state,center,peaks)
    if not options:
        return (
            rail(policy,obs,center,peaks)
            or distant_rail(policy,obs,center,peaks,resize)
            or diagonal_rail(policy,obs,center,peaks,resize)
        )
    base_pitch=pitch_of(mc.pick_q)
    at=mc.place+_qrot_np(mc.place_q,mc.group_local)
    # Either flat piece can serve as a ledge. When the first wrist
    # orientation is out of reach use the opposite end of the pair.
    mirror=[]
    for delta,x,y,edge,sign,sep in options:
        if sep<3.15:continue
        y2=edge-sign*12.5
        if abs(y2-center[1]*1000.)>49.:continue
        near=next((z for z in peaks if abs(z[0]-(y2-center[1]*1000.))<8. and z[3]>.5),None)
        if near is not None and near[4][4]<.5:continue
        mirror.append((delta,x,y2,y-sign*12.5,-sign,sep))
    # Try both sides with the original wrist attitude first. Only then
    # alter the pitch for a second grasp with no reachable fixed-pitch plan.
    for idx,(_,x,y,edge,sign,sep) in enumerate(options+mirror+options):
        repitch = idx >= len(options)+len(mirror)
        # Try a different wrist pitch on an overhanging face only
        # after the ordinary grip and the opposite side fail.
        if repitch and sep>=3.15:continue
        # An unsuccessful attempt must not be repeated on the same two faces.
        if any(abs(prev[0]-x)<8. and abs(prev[1]-y)<6. for prev in policy._braced_at):continue
        raised=sep<0
        tight=0.<=sep<3.15
        raw_y=y
        if tight:
            # As the inner pad enters it displaces the support by about
            # one pad thickness. Use the displaced lip for the handoff.
            edge=y-sign*(12.5+max(1.65,sep+.15))
        if raised:sep=9.
        # A shallow turn lets the pads lift the overhanging layer with
        # a vertical wrist. A steeply pitched pad can pin both layers.
        turn=(33. if sign<0 and abs(base_pitch)<6. else 40.) if raised else 38.
        # In a reverse approach the outer pad can pull the lip free.
        # Overlap the ledge slightly more so the next pinch clears it.
        move=-1.9 if idx>=len(options) and 6.<abs(base_pitch)<14. else -.42
        if raised:move=-.42
        if tight:
            move=-0.42
            turn=38.0
        if policy._hw_speed<=1.001 and not tight:
            turn=44. if sign>0 else 38.
            move=-.42
        prop_plan=plan_prop(x,y,edge,sign,base_pitch=base_pitch,turn=turn,park=.7,move=move,sep=sep)
        if prop_plan is None:continue
        q2=q3=None
        if repitch:
            regrip=plan_rail_regrip_any(mc.pick_q,mc.place_q,at,x,edge,sign,
                                       mc.group_local,allow_reorient=True,ledge=True)
            if regrip is None:continue
            *regrip,q2,q3=regrip
        else:
            regrip=plan_regrip(mc.pick_q,mc.place_q,at,x,edge,sign,mc.group_local)
            if regrip is None:continue
        pitch_deg,dx_mm=prop_plan
        goal_mm,regrip_roll,dx_regrip,opening_regrip,gl_target,handoff,reset_gl=regrip
        if mc.count>1.5 and (resize is None or not resize(policy,1,raw_y*.001)):
            return False
        policy._braced_at.append((x,raw_y))
        policy._survey.aim(policy,raw_y-1000.*center[1],sign*90.,1)
        tasks=list(steps(
            x+dx_mm,y,edge,
            turn=turn,park=.7,move=move,
            sign=sign,pitch=pitch_deg,sep=sep,handoff=handoff,
        ))
        if tight:
            # Straddle the full 25 mm surface before descending.
            from .stand import goal
            yy=y+sign*(1.4+(.06 if sep<1.3 else -.55))
            # On the opposite face the sensor sees a foreshortened
            # seam. Keep the standard depth when no gap is visible.
            far_flush = sep < .1 and abs(y-center[1]*1000.)>18.
            shallow = sep<1.35 and not far_flush
            for j,z in enumerate((787.,765.,757.65 if shallow else 756.8)):
                op=list(tasks[j])
                op[1]=goal(x+dx_mm,yy,z,0.,27.8,pitch_deg)
                if j==0:op[2]=46
                if j==2:op[2]=15;op[3]=1.1
                tasks[j]=tuple(op)
        if raised:
            for n,(point,q,g),*_ in tasks:
                if 1<=n<=3:point[2]+=19./3000.
        policy._bracing=dict(
            n=0,j=0,tasks=tasks,sign=sign,edge=edge,x=x,held=False,
            pitch=pitch_deg,dx=dx_mm,sep=sep,
            regrip=dict(goal=goal_mm,roll=regrip_roll,dx=dx_regrip,opening=opening_regrip,gl=gl_target,reset_gl=reset_gl,
                        pick_q=q2,place_q=q3),
        )
        policy._grasp_reading=(('stack'if raised else 'seam' if tight else 'prop'),round(y,1),round(edge,1))
        policy._wrist_span_active=False
        return True
    return False

def abort(policy):
    policy._bracing=None
    mc=policy._motion_cache
    mc.phase_idx=4
    mc.age=225.
    mc.stable=0.

def advance(policy,obs):
    st=policy._bracing
    mc=policy._motion_cache
    if not mc.valid or mc.phase_idx!=3:
        policy._bracing=None
        return
    sign=st['sign']
    while st['n']<len(st['tasks']):
        item=st['tasks'][st['n']]
        if len(item)==6:
            n,(point,quat,opening),cap,velocity,tol,omega=item
        else:
            n,(point,quat,opening),cap,velocity,tol=item
            omega=.046
        if policy._hw_speed<=1.001 and not st.get('rail') and n in (4,5,6,7,9,10,11):
            # At nominal speed the arm can hit the joint rate limit and
            # lag in roll. Allow completion before lowering the outer pad.
            cap+=27 if n in (5,11) else 8
            if n==5:
                omega=min(omega,.030)
                velocity=min(velocity,2.5)
        elif policy._hw_speed<=1.001 and st.get('rail') and st['regrip'].get('certified') and n in (5,6,7,9,10,11,12):
            cap+=30 if n==5 else (16 if n==11 else 8)
            if n==5:
                omega=min(omega,.028)
                velocity=min(velocity,2.4)
        cmd,err,ang=reach(obs,(point,quat,opening),max(1.,policy._hw_speed),velocity,omega=omega)
        f=obs['observation.force'][12:14];hand=obs['observation.state'][7]
        j=st['j']
        ang_tol=.035 if n in (11,12) else .02
        gap_tol=1.2 if n in (11,12) else 1.0
        ok=err<tol and ang<ang_tol and abs((hand-opening)*85.)<gap_tol
        if n==3:ok=j>=4 and min(f)>.2
        if n==8:
            if st.get('rail'):
                ok=j>=4 and max(f)<.08 and (hand*85.+5.3616)>=28.0
            else:
                ok=False
        if (ok and j>=1) or j>=cap:
            if (n in (0,1,2) and (err>.002 or ang>.07)) or (n==3 and not (min(f)>.05 and abs(hand*85+5.3616-25.)<1.3)):
                abort(policy);return
            if n==3:st['held']=True
            st['j']=0
            st['n']+=1
            continue
        st['j']+=1
        policy.forward_count+=1
        return cmd
    # For rail flips, confirm from the retracted wrist view that the cookie is
    # actually leaning against the wall before starting the narrow regrip.
    if st.get('rail'):
        # The normal pinch phase runs without RGB. Hold the retracted hand
        # for one tick while the renderer supplies a fresh wrist image.
        if not st.pop('capture',False):
            st['capture']=True
            policy.forward_count+=1
            return reach(obs,st['tasks'][-1][1],max(1.,policy._hw_speed),3.)[0]
        lip_kind,x_flat,y_flat,y_lo=_inspect_rail_lip(policy,obs,st)
        if lip_kind=='flat':
            if _recover_rail_lip(policy,obs,st,x_flat,y_flat,y_lo):
                return advance(policy,obs)
            policy._grasp_reading=('rail_flat',round(y_flat,1),round(st['edge'],1))
            abort(policy)
            return
        if lip_kind=='empty':
            policy._grasp_reading=('rail_empty',round(st['x'],1),round(st['edge'],1))
            abort(policy)
            return
    # Regrasp the narrow dimension once the lower end has settled. The thin
    # pads pull back along the original approach axis, leaving the lip clear.
    policy._bracing=None
    rg=st['regrip']
    alternate=None
    if st.get('rail') and rg.get('certified') and not st.get('drags') and st['x'] < 144.:
        alternate=(np.array([st['x'],st['edge']+sign*8.,768.])*.001,
                   math.radians(sign*17.),mc.pick_q.copy(),mc.place_q.copy(),mc.group_local.copy())
    goal=rg['goal']*.001
    if rg.get('pick_q') is not None and rg.get('place_q') is not None:
        at=mc.place+_qrot_np(mc.place_q,mc.group_local)
        mc.pick_q[:]=rg['pick_q']
        mc.place_q[:]=rg['place_q']
        mc.group_local[:]=rg['gl']
        mc.place[:]=at-_qrot_np(mc.place_q,mc.group_local)
        for key,value in (('pick_q',mc.pick_q),('place_q',mc.place_q),('place',mc.place)):
            t=policy.state[key]
            policy.state[key]=t.new_tensor(value.reshape(1,-1))
        policy._decouple_place_q=False
        pad_mm=(float(rg['gl'][1])-.002074)*1000.
    elif rg['reset_gl']:
        at=mc.place+_qrot_np(mc.place_q,mc.group_local)
        mc.group_local[:]=rg['gl']
        mc.place[:]=at-_qrot_np(mc.place_q,mc.group_local)
        pad_mm=(float(rg['gl'][1])-.002074)*1000.
    else:
        pad_mm=0.
    if rg.get('certified'):
        policy._grasp_reading=('regrip',round(st['edge'],1),sign)
    setup(policy,goal,math.radians(sign*rg['roll']),pad=pad_mm,opening=rg['opening'])
    policy._grasp_reading=('regrip',round(st['edge'],1),sign)
    if alternate is not None and policy._rolling is not None:
        policy._rolling['shallower']=alternate
    from .roll_pinch import advance as roll_step
    return roll_step(policy,obs)
