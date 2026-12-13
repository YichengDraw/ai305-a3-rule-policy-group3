"""Use a second flat piece as a low ledge, then re-grasp the exposed end."""
import math
import numpy as np
import cv2
from native_nn.v27_fast_actor import _qrot_np
from .angled_source import inverse_plane
from .roll_pinch import setup
from .stand import pitch_of, plan_prop, plan_regrip, reach, steps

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
        if not(93.<=w<=114.5 and 45.5<=h<=55.5 and abs(a)<4.5):continue
        if area/(w*h)<.87 or abs(u-88)>14:continue
        if np.min(c[:,:,1])<=1 or np.max(c[:,:,1])>=302:continue
        x,y=ref+np.array([u-88.,v-152.])*.5
        dx_cam=float(origin[0]*1000.-x)
        x-=.5*math.copysign(max(0.,abs(dx_cam)-25.),dx_cam)*.006333/(origin[2]-.756)
        dy_cam=float(origin[1]*1000.-y)
        y-=.5*math.copysign(max(0.,abs(dy_cam)-12.5),dy_cam)*.006333/(origin[2]-.756)
        fits.append([float(x),float(y),a])
    return fits,bridged


def adjacent(mask,light,ref,peaks,origin):
    # A pair often merges into one silhouette. Project the outside edges
    # onto the tray plane. Only split a face with two independent low hits.
    runs=mask[:,57:119].mean(1)>.63
    found=[]
    # Merge only hairline seams. A wider gap leaves both individual
    # outlines available to the original rectangular fit.
    runs=cv2.morphologyEx(runs.astype(np.uint8)[:,None],cv2.MORPH_CLOSE,np.ones((9,1),np.uint8)).ravel()>.5
    for aa,bb in np.flatnonzero(np.diff(np.r_[0,runs,0])).reshape(-1,2):
        if not (3<aa and bb<301 and 93<=bb-aa<=110):continue
        start=(aa-152)*.5
        end=(bb-153)*.5
        for sign in (-1,1):
            outside,inside=(start,end) if sign<0 else (end,start)
            mid=outside-sign*12.5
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
            yy+=sign*.32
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
    res.sort(key=lambda r:(r[0],-min(r[5],9.)))
    return res

def rail(policy,obs,center,peaks):
    """Pivot an isolated, face-up piece onto its narrow edge against a bare end wall."""
    mc=policy._motion_cache
    if mc.count>1.5:return False
    pitch=min(0.,round(pitch_of(mc.pick_q)))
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
    from .stand import goal
    sy=float(policy.state['source_xy'][0,1])*1000.
    for x,y,angle in sorted(fits,key=lambda z:abs(z[1]-ref[1])):
        if abs(angle)>3.3 or abs(y-ref[1])>23.:continue
        if any(abs(xx-x)<8. and abs(yy-y)<8. for xx,yy in policy._braced_at):continue
        if any(t[3]>.48 and abs(t[0]+ref[1]-y)<15. and t[2]>765 for t in peaks):continue
        side=1 if y<sy else -1
        wall=sy-side*1000.*SOURCE_INNER_HALF_Y
        dist=(y-wall)*side
        if not 32.<dist<96.:continue
        # Keep both pads outside the long edges, then use the empty corridor.
        k=int(round(152.+2*(y-ref[1])))
        if any(mask[k+d*np.arange(29,41),53:123].mean()>.10 for d in (-1,1)):continue
        ray=k-side*np.arange(30,int(2*dist-3))
        ray=ray[(ray>0)&(ray<303)]
        if len(ray)<2*dist-69 or mask[ray,45:131].mean()>.045:continue
        if (lum[ray,62:114]>50).mean()<.80:continue
        turn=55.
        a=math.radians(turn);c=math.cos(a);sa=math.sin(a)
        yu=wall+side*(12.5*c+.8*sa-1.)
        ht=756.4+13.5*sa
        def tip(shift,dz,g=24.5):
            return goal(x,yu+side*shift,ht+dz,-side*turn,g,pitch)
        tasks=list(steps(x,y,y-side*21.,turn=38.,sign=side,pitch=pitch,sep=8.))[:5]
        # The arm has less room to turn toward the near rim. Resolve
        # that rotation above the floor before entering the final gap.
        if side>0:tasks.append((5,tip(30.,18.),67,2.75,.0012,.045))
        tasks.extend([(5,tip(18.,9.),49,3.6,.0014,.048),
            (6,tip(6.,5.),16,2.5,.0008),
            (7,tip(0.,0.),17,1.2,.00047),
            (8,tip(.1,0.,28.),5,.7,.0005),
            (9,tip(8.*sa,8.*c,29.5),11,1.35,.001,.045),
            (10,tip(33.*sa,33.*c,33.),17,4.,.0018,.058),
            (11,goal(x,wall+side*49.,822.,0.,45.,pitch),76,5.,.0022,.059)])
        tg=np.array([x,wall+side*8.,768.])
        policy._braced_at.append((x,y))
        policy._survey.aim(policy,y-ref[1],side*90.,1)
        policy._bracing=dict(rail=True,n=0,j=0,tasks=tasks,sign=side,edge=wall,x=x,held=False,
            pitch=pitch,dx=0.,sep=8.,regrip=dict(goal=tg,roll=17.,opening=11.,reset_gl=False))
        policy._grasp_reading=('rail',round(float(y),1),round(wall,1))
        policy._wrist_span_active=False
        return True
    return False

def begin(policy,obs,center,peaks,resize=None):
    mc=policy._motion_cache
    options=pairs(obs.get('observation.images.left_wrist'),obs['observation.eef_pose'],policy.state,center,peaks)
    if not options:return rail(policy,obs,center,peaks)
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
    for idx,(_,x,y,edge,sign,sep) in enumerate(options+mirror):
        # An unsuccessful attempt must not be repeated on the same two faces.
        if any(abs(prev[0]-x)<8. and abs(prev[1]-y)<6. for prev in policy._braced_at):continue
        raised=sep<0
        tight=0.<=sep<3.15
        raw_y=y
        if tight:
            # As the inner pad enters it displaces the support by about
            # one pad thickness. Use the displaced lip for the handoff.
            edge=y-sign*(12.5+max(2.25,sep+.15))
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
            yy=y+sign*(1.4-0.55)
            for j,z in enumerate((787.,765.,756.8)):
                op=list(tasks[j])
                op[1]=goal(x+dx_mm,yy,z,0.,27.8,pitch_deg)
                if j==2:op[2]=15;op[3]=1.1
                tasks[j]=tuple(op)
        if raised:
            for n,(point,q,g),*_ in tasks:
                if 1<=n<=3:point[2]+=19./3000.
        policy._bracing=dict(
            n=0,j=0,tasks=tasks,sign=sign,edge=edge,x=x,held=False,
            pitch=pitch_deg,dx=dx_mm,sep=sep,
            regrip=dict(goal=goal_mm,roll=regrip_roll,dx=dx_regrip,opening=opening_regrip,gl=gl_target,reset_gl=reset_gl),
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
        cmd,err,ang=reach(obs,(point,quat,opening),max(1.,policy._hw_speed),velocity,omega=omega)
        f=obs['observation.force'][12:14];hand=obs['observation.state'][7]
        j=st['j']
        ang_tol=.035 if n==11 else .02
        gap_tol=1.2 if n==11 else 1.0
        ok=err<tol and ang<ang_tol and abs((hand-opening)*85.)<gap_tol
        if n==3:ok=j>=4 and min(f)>.2
        if n==8:ok=False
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
    # Regrasp the narrow dimension once the lower end has settled. The thin
    # pads pull back along the original approach axis, leaving the lip clear.
    policy._bracing=None
    rg=st['regrip']
    goal=rg['goal']*.001
    if rg['reset_gl']:
        at=mc.place+_qrot_np(mc.place_q,mc.group_local)
        mc.group_local[:]=rg['gl']
        mc.place[:]=at-_qrot_np(mc.place_q,mc.group_local)
        pad_mm=(float(rg['gl'][1])-.002074)*1000.
    else:
        pad_mm=0.
    setup(policy,goal,math.radians(sign*rg['roll']),pad=pad_mm,opening=rg['opening'])
    policy._grasp_reading=('regrip',round(st['edge'],1),sign)
    from .roll_pinch import advance as roll_step
    return roll_step(policy,obs)
