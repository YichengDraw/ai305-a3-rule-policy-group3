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
