"""Contact-geometry planning and execution for propping flat pieces on a neighbor edge."""
import math
import numpy as np
from native_nn.v27_fast_actor import _qconj_np, _qerr_local_np, _qmul_np, _qrot_np
from .transport_geometry import _arm_pose_reachable_7dof

Q0=np.array([.5,-.5,.5,-.5])

def pitch_of(quat):
    """Extract shoulder-leaning world-Y pitch in degrees (<= 0 for far columns)."""
    shaft=_qrot_np(np.asarray(quat,dtype=float),np.array([0.,1.,0.]))
    return -math.degrees(math.atan2(float(shaft[0]),max(1.e-6,-float(shaft[2]))))

def attitude(phi,pitch=0.):
    """Intrinsic world-Y pitch followed by world-X roll so the piece pivots purely about world X."""
    ax=math.radians(phi)*.5
    ay=math.radians(pitch)*.5
    qx=np.array([math.cos(ax),math.sin(ax),0.,0.])
    qy=np.array([math.cos(ay),0.,math.sin(ay),0.])
    return _qmul_np(qx,_qmul_np(qy,Q0))

def contact_shift_mm(pitch,tip=756.8):
    """Horizontal offset from the lower fingertip corner to the contact-patch midpoint on a flat piece."""
    alpha=math.radians(max(0.,-float(pitch)))
    if alpha<1.e-6:
        return 10.
    hc=max(.5,756.+19./3.-tip)
    sa,ca=math.sin(alpha),math.cos(alpha)
    s_max=min(20.,hc/sa)
    left=hc*(sa/max(1.e-6,ca))
    right=s_max*ca
    return .5*(right-left)

def goal(x,y,tip,phi,gap,pitch=0.,tip_ref=756.8):
    q=attitude(phi,pitch)
    if abs(pitch)<1.e-6:
        p=np.array([x,y,tip])*.001-_qrot_np(q,np.array([0.,.002074,0.]))
    else:
        x_low=x-contact_shift_mm(pitch,tip_ref)
        p=np.array([x_low,y,tip])*.001-_qrot_np(q,np.array([0.,.002074,-.010]))
    return p,q,(gap-5.3616)/85.

def reach(obs,task,speed=3.,v=3.,omega=.046,k=.54):
    p,q,g=task
    tip=obs['observation.eef_pose'][:7]
    d=p-tip[:3]
    w=_qerr_local_np(tip[3:7],q)
    r=np.linalg.norm(d)
    a=np.linalg.norm(w)
    cmd=np.zeros(14)
    cmd[13]=1.
    cmd[:3]=d*min(k,.001*v/max(1.e-10,r))/(.025*speed)
    cmd[3:6]=w*min(.72,omega/max(1.e-10,a))/(.1*speed)
    cmd[6]=2.*g-1.
    return cmd,r,a

def narrow_opening(sep,default_open=31.):
    """Center the 1-mm neighbor-side pad inside narrow gaps while keeping free-side clearance."""
    if sep is None or sep>=7.:
        return float(default_open),0.
    c_near=max(.5,min(3.,.5*(sep-1.)))
    c_free=min(3.,c_near+1.5)
    return 25.+c_near+c_free,.5*(c_free-c_near)

def _prop_geometry(edge,turn,tip,park,move,sign):
    a=math.radians(turn)
    yoff=12.5*math.cos(a)-19./6.*math.sin(a)-19./3./math.tan(a)
    dest=edge-sign*(yoff-move)
    ht=756.+park+13.5*math.sin(a)
    yu=dest-sign*(759.16667-tip)*math.sin(a)
    return a,dest,ht,yu

def plan_prop(x,y,edge,sign,base_pitch=0.,turn=38.,park=.7,move=-.42,tip=756.8,lift=22.,sep=None):
    """Select the smallest-change (pitch_deg, dx_mm) certifying 7-DoF reach across the full prop trajectory."""
    bp=max(-45.,min(0.,round(float(base_pitch))))
    pitches=[bp]
    for p in (0.,-15.,-25.,-35.,-40.,-42.,-45.,-48.):
        if all(abs(p-q)>1.5 for q in pitches):
            pitches.append(p)
    rest=sorted(pitches[1:],key=lambda p:(0 if p>=-40.5 else 1,abs(p-bp),-p))
    ordered=[bp]+rest
    cands=[(bp,0.)]
    for p in ordered[1:]:
        if p>=-40.5:
            cands.append((p,0.))
    for dx in (-6.,-10.):
        cands.append((bp,dx))
    for p in ordered[1:]:
        for dx in (0.,-6.,-10.,-14.):
            if (p,dx) not in cands:
                cands.append((p,dx))
    if (bp,-14.) not in cands:
        cands.append((bp,-14.))

    a,_,ht,yu=_prop_geometry(edge,turn,tip,park,move,sign)
    ow,ysh=narrow_opening(sep,31.)
    yd=y+sign*ysh
    phi_tilt=-sign*turn

    def ok_pair(p_deg,dx_mm,r_slack,c_slack):
        xg=x+dx_mm
        probes=(
            goal(xg,yd,787.,0.,ow,p_deg,tip),
            goal(xg,yd,tip,0.,ow,p_deg,tip),
            goal(xg,y,tip+lift,0.,24.5,p_deg,tip),
            goal(xg,.5*(y+yu),tip+lift,.5*phi_tilt,24.5,p_deg,tip),
            goal(xg,yu,ht+5.,phi_tilt,24.5,p_deg,tip),
            goal(xg,yu,ht,phi_tilt,24.5,p_deg,tip),
            goal(xg,yu+sign*28.*math.sin(a),ht+28.*math.cos(a),phi_tilt,34.,p_deg,tip),
        )
        return all(_arm_pose_reachable_7dof(pos,quat,radial_slack=r_slack,cut_slack=c_slack) for pos,quat,_ in probes)

    for r_slack,c_slack in ((-.010,-.03),(-.004,-.01)):
        for p_deg,dx_mm in cands:
            if ok_pair(p_deg,dx_mm,r_slack,c_slack):
                return p_deg,dx_mm
    return None

def plan_regrip(pick_q,place_q,at,x,edge,sign,group_local):
    """Select reachable roll_pinch handoff parameters keeping pick_q pitch aligned to place_q."""
    pick_q=np.asarray(pick_q,dtype=float)
    place_q=np.asarray(place_q,dtype=float)
    at=np.asarray(at,dtype=float)
    gl0=np.asarray(group_local,dtype=float)
    alpha_deg=max(0.,-pitch_of(pick_q))
    alpha=math.radians(alpha_deg)
    u_x=_qrot_np(_qconj_np(pick_q),np.array([1.,0.,0.]))
    orig_place_ok=_arm_pose_reachable_7dof(at-_qrot_np(place_q,gl0),place_q,radial_slack=-.002,cut_slack=-.005)
    cands=(
        (34.,0.),
        (34.,-8.),
        (34.,-12.),
        (34.,-15.),
        (30.,-10.),
        (28.,-12.),
        (26.,-14.),
        (24.,-15.),
    )

    def build(roll_deg,dx_mm):
        roll_rad=math.radians(sign*roll_deg)
        qx=np.array([math.cos(roll_rad*.5),math.sin(roll_rad*.5),0.,0.])
        q=_qmul_np(qx,pick_q)
        if float(np.dot(pick_q,q))<0.:
            q=-q
        if alpha_deg>18.:
            # Raise along the ~53-deg propped midplane so the pitched -z fingertip
            # corner touches the neighbor top within roll_pinch's 4-mm compliant window.
            dz_r=max(0.,10.*math.sin(alpha)*math.cos(abs(roll_rad))-1.4)
            dy_r=dz_r*1.32
        else:
            dz_r=0.
            dy_r=0.
        if 6.<alpha_deg<=13.:
            dy_r+=.65
            dz_r+=.66
        goal_mm=np.array([x,edge-sign*(.62+dy_r),765.65+dz_r],dtype=float)
        opening_mm=13.+max(0.,34.-roll_deg)*.25
        reset_gl=(alpha_deg>18.) or (abs(dx_mm)>1.e-6)
        if reset_gl:
            gl=np.array([0.,.002074,0.],dtype=float)+(-dx_mm*.001)*u_x
        else:
            gl=gl0.copy()
            gl[1]=.002074
        pick_eef=goal_mm*.001-_qrot_np(q,gl)
        place_eef=at-_qrot_np(place_q,gl)
        axis=_qrot_np(qx,np.array([0.,0.,1.]))
        stage0=pick_eef+.029*axis
        stage0[2]=max(.803,float(stage0[2]))
        stage1=pick_eef+.017*axis
        lift=pick_eef+np.array([0.,0.,.045])
        handoff=(stage0,q,(opening_mm-5.3616)/85.)
        return goal_mm,roll_deg,dx_mm,opening_mm,gl,handoff,reset_gl,q,(stage0,stage1,pick_eef,lift),place_eef

    for r_slack,c_slack,trial in ((-.004,-.005,cands[:1]),(-.012,-.025,cands[1:]),(-.004,-.005,cands[1:])):
        for roll_deg,dx_mm in trial:
            res=build(roll_deg,dx_mm)
            q,probes,place_eef=res[7],res[8],res[9]
            if not all(_arm_pose_reachable_7dof(p,q,radial_slack=r_slack,cut_slack=c_slack) for p in probes):
                continue
            if abs(dx_mm)>1.e-6 and orig_place_ok:
                if not _arm_pose_reachable_7dof(place_eef,place_q,radial_slack=-.002,cut_slack=-.005):
                    continue
            return res[:7]
    return None

def steps(x,y,edge,turn=35.,grip=24.5,tip=756.8,park=.9,openwide=31.,lift=22.,move=.0,split=.0,sign=1,pitch=0.,sep=None,handoff=None):
    # x and y are in mm; the edge is the near side of a flat neighbor.
    # Pivot around the thick, shorter dimension. The destination is the lip of that neighbor.
    a,dest,ht,yu=_prop_geometry(edge,turn,tip,park,move,sign)
    ow,ysh=narrow_opening(sep,openwide)
    yd=y+sign*ysh
    phi_tilt=-sign*turn
    tol1=.00065 if (sep is not None and sep<5.5) else .0014
    yield (0,goal(x,yd,787.,0.,ow,pitch,tip),26,7.,.0014,.062)
    yield (1,goal(x,yd,765.,0.,ow,pitch,tip),12,4.5,tol1,.052)
    yield (2,goal(x,yd,tip,0.,ow,pitch,tip),12,1.6,.00038,.046)
    yield (3,goal(x,y,tip,0.,grip,pitch,tip),12,1.,.0005,.046)
    yield (4,goal(x,y,tip+lift,0.,grip,pitch,tip),12,4.0,.0015,.046)
    yield (5,goal(x,yu,ht+5.,phi_tilt,grip,pitch,tip),26,3.6,.00075,.052)
    yield (7,goal(x,yu,ht,phi_tilt,grip,pitch,tip),11,.9,.00042,.046)
    yield (8,goal(x,yu,ht+split,phi_tilt,29.0,pitch,tip),5,.55,.0005,.046)
    yield (9,goal(x,yu+sign*7.*math.sin(a),ht+7.*math.cos(a),phi_tilt,30.,pitch,tip),9,2.0,.0010,.046)
    yield (10,goal(x,yu+sign*28.*math.sin(a),ht+28.*math.cos(a),phi_tilt,34.,pitch,tip),12,5.0,.0018,.058)
    if handoff is not None:
        yield (11,handoff,28,7.0,.0025,.068)
    else:
        yield (11,goal(x,dest,806.,0.,43.,pitch,tip),24,5.5,.0025,.062)

def mirror(point,quat):
    """Mirror across world Y=0: negates y and world-X roll while preserving world-Y pitch."""
    p=point.copy()
    p[1]=-p[1]
    q=-quat[[3,2,1,0]]
    return p,q


def _pitch_dx_candidates(base_pitch):
    bp=max(-45.,min(0.,round(float(base_pitch))))
    pitches=[bp]
    for p in (0.,-15.,-25.,-30.,-35.,-40.,-42.,-45.):
        if all(abs(p-q)>1.5 for q in pitches):
            pitches.append(p)
    rest=sorted(pitches[1:],key=lambda p:(0 if p>=-40.5 else 1,abs(p-bp),-p))
    ordered=[bp]+rest
    cands=[(bp,0.)]
    for p in ordered[1:]:
        if p>=-40.5:
            cands.append((p,0.))
    for dx in (-6.,-10.):
        cands.append((bp,dx))
    for p in ordered[1:]:
        for dx in (0.,-6.,-10.,-14.):
            if (p,dx) not in cands:
                cands.append((p,dx))
    if (bp,-14.) not in cands:
        cands.append((bp,-14.))
    return cands


def _rail_base_clear(pitch_deg,turn_deg,ht):
    """Verify Robotiq 2F-85 base cylinder (r=43 mm, 57.07 mm behind pad tip) clears the 756 mm floor."""
    ca=math.cos(math.radians(-float(pitch_deg)))*math.cos(math.radians(float(turn_deg)))
    sa=math.sqrt(max(0.,1.-ca*ca))
    return (ht+57.07*ca-43.*sa)>=756.8


def _rail_x_wall_clear(x_grip,sx_mm,pitch_deg,turn_deg,margin=3.5):
    """Verify Robotiq 2F-85 base cylinder clears source +/-X inner walls (sx +/- 112.6 mm) at z=776 mm."""
    if sx_mm is None:
        return True
    alpha=math.radians(max(0.,-float(pitch_deg)))
    a=math.radians(float(turn_deg))
    ht=756.4+13.5*math.sin(a)
    z_base=ht+57.07*math.cos(a)*math.cos(alpha)
    dz=max(0.,z_base-776.0)
    ratio=dz/(43.0*max(1.e-6,math.sin(a)))
    half_x=0. if ratio>=1.0 else 43.0*math.sqrt(max(0.,1.0-ratio*ratio))
    x_base=float(x_grip)-57.07*math.sin(alpha)
    left_wall=float(sx_mm)-112.6
    right_wall=float(sx_mm)+112.6
    return (x_base-half_x>=left_wall+margin) and (x_base+half_x<=right_wall-margin)


def _rail_candidates(x,sx_mm,base_pitch):
    cands=_pitch_dx_candidates(base_pitch)
    if sx_mm is None or (float(x)-(float(sx_mm)-112.6))>=54.:
        return cands
    bp=max(-45.,min(0.,round(float(base_pitch))))
    pitches=[bp]
    for p in (0.,-5.,-9.,-14.,-20.,-25.,-35.):
        if all(abs(p-q)>1.5 for q in pitches):
            pitches.append(p)
    pitches=sorted(pitches,key=lambda p:(0 if p>=-14.5 else 1,abs(p-bp),-p))
    out=[]
    for dx in (0.,8.,11.,13.):
        for p in pitches:
            if p>=-14.5 and (p,dx) not in out:
                out.append((p,dx))
    for item in cands:
        if item not in out:
            out.append(item)
    return out


def plan_rail(x,y,wall,side,base_pitch=0.,z_carry=795.,sx_mm=None,turns=(58.,56.)):
    """Select reachable (pitch_deg, dx_mm, turn_deg) certifying a wall-rail stand."""
    cands=_rail_candidates(x,sx_mm,base_pitch)
    margins=(3.5,1.0,None) if sx_mm is not None else (None,)
    for x_margin in margins:
        for turn in turns:
            a=math.radians(turn);c=math.cos(a);sa=math.sin(a)
            yu=wall+side*(12.5*c+.8*sa-1.)
            ht=756.4+13.5*sa
            for r_slack,c_slack in ((-.008,-.022),(-.003,-.008)):
                for p_deg,dx_mm in cands:
                    if not _rail_base_clear(p_deg,turn,ht):
                        continue
                    xg=x+dx_mm
                    if x_margin is not None and not _rail_x_wall_clear(xg,sx_mm,p_deg,turn,margin=x_margin):
                        continue
                    probes=(
                        goal(xg,y,787.,0.,31.,p_deg),
                        goal(xg,y,756.8,0.,24.5,p_deg),
                        goal(xg,y,z_carry,0.,24.5,p_deg),
                        goal(xg,.5*(y+yu+side*18.),z_carry,0.,24.5,p_deg),
                        goal(xg,yu+side*30.,ht+18.,-side*turn,24.5,p_deg) if side>0 else goal(xg,yu+side*18.,max(z_carry,ht+9.),-side*turn,24.5,p_deg),
                        goal(xg,yu+side*18.,ht+9.,-side*turn,24.5,p_deg),
                        goal(xg,yu,ht,-side*turn,24.5,p_deg),
                        goal(xg,yu+side*7.*sa,ht+9.*c,-side*turn,36.5,p_deg),
                        goal(xg,yu+side*30.*sa,ht+33.*c,-side*turn,38.,p_deg),
                        goal(xg,wall+side*49.,822.,0.,45.,p_deg),
                    )
                    if all(_arm_pose_reachable_7dof(pos,quat,radial_slack=r_slack,cut_slack=c_slack) for pos,quat,_ in probes):
                        return p_deg,dx_mm,turn
    return None


def plan_rail_regrip(pick_q,place_q,at,x,wall,side,group_local):
    """Select reachable, rim-clear wall regrip parameters keeping pick_q pitch aligned to place_q."""
    pick_q=np.asarray(pick_q,dtype=float)
    place_q=np.asarray(place_q,dtype=float)
    at=np.asarray(at,dtype=float)
    gl0=np.asarray(group_local,dtype=float)
    alpha_deg=max(0.,-pitch_of(pick_q))
    alpha=math.radians(alpha_deg)
    u_x=_qrot_np(_qconj_np(pick_q),np.array([1.,0.,0.]))
    orig_place_ok=_arm_pose_reachable_7dof(at-_qrot_np(place_q,gl0),place_q,radial_slack=-.002,cut_slack=-.005)
    if alpha_deg<=18.:
        cands=((17.,0.),(17.,-8.),(17.,-12.),(15.,-10.),(15.,-12.),(15.,-14.))
    else:
        cands=((15.,0.),(14.,-8.),(14.,-12.),(12.,-12.),(12.,-15.),(16.,-10.))

    def build(roll_deg,dx_mm):
        roll_rad=math.radians(side*roll_deg)
        rr=math.radians(roll_deg)
        qx=np.array([math.cos(roll_rad*.5),math.sin(roll_rad*.5),0.,0.])
        q=_qmul_np(qx,pick_q)
        if float(np.dot(pick_q,q))<0.:
            q=-q
        if alpha_deg<=10.:
            opening_mm=11.
            goal_mm=np.array([x,wall+side*8.,768.],dtype=float)
        elif alpha_deg<=18.:
            # Mild pitch shifts the upper +z_t pad corner slightly toward the 776 mm rim.
            opening_mm=11.5
            goal_mm=np.array([x,wall+side*8.5,768.],dtype=float)
        else:
            # Pitched pads span 20*sin(alpha) vertically and shift the upper +z_t
            # corner toward the wall. Widen the gap for the tilted cross-section
            # and place the +z_t outer edge clear of the 776 mm rim while keeping
            # the -z_t lower corner above the 756 mm floor.
            opening_mm=11.+min(4.,max(0.,alpha_deg-15.)*.175)
            pad_dz=10.*math.sin(alpha)*math.cos(rr)
            pad_dy=10.*math.sin(alpha)*math.sin(rr)
            z_mid=max(762.5,757.8+pad_dz)
            z_b=z_mid+pad_dz
            if z_b>771.2:
                return None
            y_b=(776.-z_b)*math.tan(rr)+.35
            y_off=y_b+(opening_mm*.5+1.)*math.cos(rr)+pad_dy
            z_tg=z_mid+(opening_mm*.5+1.)*math.sin(rr)
            goal_mm=np.array([x,wall+side*y_off,z_tg],dtype=float)
        gl=np.array([0.,.002074,0.],dtype=float)+(-dx_mm*.001)*u_x
        pick_eef=goal_mm*.001-_qrot_np(q,gl)
        place_eef=at-_qrot_np(place_q,gl)
        axis=_qrot_np(qx,np.array([0.,0.,1.]))
        stage0=pick_eef+.029*axis
        stage0[2]=max(.803,float(stage0[2]))
        stage1=pick_eef+.017*axis
        lift45=pick_eef+np.array([0.,0.,.045])
        lift82=pick_eef+np.array([0.,0.,.082])
        return goal_mm,roll_deg,dx_mm,opening_mm,gl,q,(stage0,stage1,pick_eef,lift45,lift82),place_eef

    for r_slack,c_slack in ((-.006,-.012),(-.002,-.005)):
        for roll_deg,dx_mm in cands:
            res=build(roll_deg,dx_mm)
            if res is None:
                continue
            q,probes,place_eef=res[5],res[6],res[7]
            if not all(_arm_pose_reachable_7dof(p,q,radial_slack=r_slack,cut_slack=c_slack) for p in probes):
                continue
            if orig_place_ok and not (
                _arm_pose_reachable_7dof(place_eef,place_q,radial_slack=-.002,cut_slack=-.005)
                and (abs(dx_mm)<=1.e-6 or _arm_pose_reachable_7dof(place_eef+np.array([0.,0.,.045]),place_q,radial_slack=-.002,cut_slack=-.005))
            ):
                continue
            return res[:5]
    return None


def plan_rail_regrip_any(pick_q,place_q,at,x,wall,side,group_local,allow_reorient=False,lowered=False,ledge=False):
    """Certify a rail regrip, optionally re-pitching matched (pick_q, place_q) if fixed pitch is out of reach."""
    # A ledge is the top edge of a neighbouring flat piece, 6 mm
    # above the floor. A tray rail requires a higher pinch point.
    solve=plan_regrip if ledge else plan_rail_regrip
    rg=None if ledge else solve(pick_q,place_q,at,x,wall,side,group_local)
    if rg is not None:
        return (*rg,None,None)
    if not allow_reorient:
        return None
    place_q=np.asarray(place_q,dtype=float)
    at=np.asarray(at,dtype=float)
    zt=_qrot_np(place_q,np.array([0.,0.,1.]))
    if abs(float(zt[2]))>.85:
        return None
    yaw=math.atan2(float(zt[1]),float(zt[0]))
    qz=np.array([math.cos(yaw*.5),0.,0.,math.sin(yaw*.5)])
    gl_near=np.array([0.,.002074,0.],dtype=float)
    z_tops=(.045,) if lowered else (.082,.045)
    for z_top in z_tops:
        for p_near in ((0.,-8.,-15.,-23.,-32.,-39.,-45.) if ledge else (0.,-8.,-14.,-20.,-26.)):
            q_near=attitude(0.,p_near)
            q_place=_qmul_np(qz,q_near)
            if float(np.dot(place_q,q_place))<0.:
                q_place=-q_place
            place_eef=at-_qrot_np(q_place,gl_near)
            place_probes=(place_eef,place_eef+np.array([0.,0.,.045]),place_eef+np.array([0.,0.,z_top]))
            if not all(_arm_pose_reachable_7dof(p,q_place,radial_slack=-.003,cut_slack=-.008) for p in place_probes):
                continue
            rg2=solve(q_near,q_place,at,x,wall,side,gl_near)
            if rg2 is not None:
                return (*rg2,q_near,q_place)
    return None


def rail_drag_reachable(x_drag,y_touch,y_pull,wall,side,pitch_deg):
    """Verify 7-DoF reachability for a top-press friction pull-away recovery of a flush flat piece."""
    probes=(
        goal(x_drag,y_touch,778.,0.,10.,pitch_deg),
        goal(x_drag,y_touch,762.0,0.,10.,pitch_deg),
        goal(x_drag,y_pull,762.0,0.,10.,pitch_deg),
        goal(x_drag,wall+side*49.,822.,0.,45.,pitch_deg),
    )
    return all(_arm_pose_reachable_7dof(pos,quat,radial_slack=-.003,cut_slack=-.008) for pos,quat,_ in probes)


def plan_stage_rail(x,y,x_near,y_stage,wall,side,base_pitch,place_q,at,lowered=False,sx_mm=None):
    """Certify a 2-stage flat transfer to a near-arm bare wall followed by low-pitch rail & regrip."""
    place_q=np.asarray(place_q,dtype=float)
    at=np.asarray(at,dtype=float)
    zt=_qrot_np(place_q,np.array([0.,0.,1.]))
    yaw=math.atan2(float(zt[1]),float(zt[0]))
    qz=np.array([math.cos(yaw*.5),0.,0.,math.sin(yaw*.5)])
    gl_near=np.array([0.,.002074,0.],dtype=float)

    pick_plan=None
    for r_slack,c_slack in ((-.008,-.020),(-.003,-.008)):
        for p_deg,dx_mm in _pitch_dx_candidates(base_pitch):
            probes=(
                goal(x+dx_mm,y,787.,0.,31.,p_deg),
                goal(x+dx_mm,y,756.8,0.,24.5,p_deg),
                goal(x+dx_mm,y,796.,0.,24.5,p_deg),
                goal(.5*(x+x_near)+dx_mm,.5*(y+y_stage),796.,0.,24.5,p_deg),
                goal(x_near+dx_mm,y_stage,796.,0.,24.5,p_deg),
                goal(x_near+dx_mm,y_stage,757.0,0.,24.5,p_deg),
                goal(x_near+dx_mm,y_stage,787.,0.,32.,p_deg),
            )
            if all(_arm_pose_reachable_7dof(pos,quat,radial_slack=r_slack,cut_slack=c_slack) for pos,quat,_ in probes):
                pick_plan=(p_deg,dx_mm)
                break
        if pick_plan is not None:
            break
    if pick_plan is None:
        return None

    turn=58.
    a=math.radians(turn);c=math.cos(a);sa=math.sin(a)
    yu=wall+side*(12.5*c+.8*sa-1.)
    ht=756.4+13.5*sa
    z_tops=(.045,) if lowered else (.082,.045)
    near_left=(sx_mm is not None) and ((float(x_near)-(float(sx_mm)-112.6))<54.)
    dx_walls=(0.,8.,11.,13.) if near_left else (0.,)
    x_margins=(3.0,0.5,None) if sx_mm is not None else (None,)

    for x_margin in x_margins:
        for z_top in z_tops:
            for p_near in ((0.,-8.,-14.) if near_left else (0.,-5.,-9.,-14.)):
                if not _rail_base_clear(p_near,turn,ht):
                    continue
                q_near=attitude(0.,p_near)
                q_place=_qmul_np(qz,q_near)
                if float(np.dot(place_q,q_place))<0.:
                    q_place=-q_place
                place_eef=at-_qrot_np(q_place,gl_near)
                place_probes=(place_eef,place_eef+np.array([0.,0.,.045]),place_eef+np.array([0.,0.,z_top]))
                if not all(_arm_pose_reachable_7dof(p,q_place,radial_slack=-.003,cut_slack=-.008) for p in place_probes):
                    continue
                if plan_rail_regrip(q_near,q_place,at,x_near,wall,side,gl_near) is None:
                    continue
                for dx_wall in dx_walls:
                    x_rail=x_near+dx_wall
                    if x_margin is not None and not _rail_x_wall_clear(x_rail,sx_mm,p_near,turn,margin=x_margin):
                        continue
                    rail_probes=(
                        goal(x_rail,y_stage,787.,0.,31.,p_near),
                        goal(x_rail,y_stage,756.8,0.,24.5,p_near),
                        goal(x_rail,y_stage,778.8,0.,24.5,p_near),
                        goal(x_rail,yu+side*30.,ht+18.,-side*turn,24.5,p_near) if side>0 else goal(x_rail,yu+side*18.,ht+9.,-side*turn,24.5,p_near),
                        goal(x_rail,yu+side*18.,ht+9.,-side*turn,24.5,p_near),
                        goal(x_rail,yu,ht,-side*turn,24.5,p_near),
                        goal(x_rail,yu+side*7.*sa,ht+9.*c,-side*turn,36.5,p_near),
                        goal(x_rail,yu+side*30.*sa,ht+33.*c,-side*turn,38.,p_near),
                        goal(x_rail,wall+side*49.,822.,0.,45.,p_near),
                    )
                    if not all(_arm_pose_reachable_7dof(pos,quat,radial_slack=-.004,cut_slack=-.010) for pos,quat,_ in rail_probes):
                        continue
                    return pick_plan[0],pick_plan[1],p_near,dx_wall,q_near,q_place
    return None
