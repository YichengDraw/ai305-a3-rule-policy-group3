"""Free-drag single-piece alignment using the calibrated wrist and measured arm pose."""
from __future__ import annotations
import math
import numpy as np
try:
    import cv2
except ImportError:
    cv2=None

from native_nn.v27_fast_actor import _qrot_np,_qmul_np,_qerr_local_np
from .source_reader import _quat_to_rot_np

def array(x):
    if hasattr(x,"detach"):x=x.detach().cpu().numpy()
    return np.asarray(x,dtype=float).reshape(-1)

def inverse_plane(state,eef,height=.781):
    rot=array(state['calibration_wrist_rotation']).reshape(3,3)
    f=float(array(state['calibration_wrist_focal'])[0])
    if not 100<f<300 or abs(np.linalg.det(rot)-1)>.1:return None
    base=_quat_to_rot_np(eef[3:7])
    origin=eef[:3]+base@array(state['calibration_wrist_origin'])
    if origin[2]-height<.03:return None
    plane=np.array([[.001,0,-origin[0]],[0,.001,-origin[1]],[0,0,height-origin[2]]])
    intrinsic=np.array([[f,0,127.5],[0,f,127.5],[0,0,1.]])
    return np.linalg.inv(intrinsic@rot@base.T@plane), origin

def single_at(rgb,eef,state,aim):
    """Fit the longest edge of an isolated upright strip in the source top plane."""
    if cv2 is None or rgb is None or rgb.shape!=(256,256,3):return None
    pr=inverse_plane(state,eef)
    if pr is None:return None
    inv,origin=pr
    v=rgb.astype(np.float32)
    vmax=v.max(-1)
    mask=((vmax>32.)&((vmax-v.min(-1))>np.maximum(18.,.21*vmax))).astype(np.uint8)
    result=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c)<35 or np.min(c)<2 or np.max(c)>253:continue
        pts=cv2.perspectiveTransform(c.astype(np.float32),inv)[:,0]
        (x,y),(w,h),angle=cv2.minAreaRect(pts)
        if h>w:w,h=h,w;angle+=90.
        angle=(angle+90)%180-90
        if not (42.<=w<=64. and 4.1<=h<=13.8 and abs(angle)<=60.):continue
        size=cv2.contourArea(pts)/(w*h)
        if size<.58:continue
        yaw=math.radians(angle)
        ax=np.array([math.cos(yaw),math.sin(yaw)])
        cross=np.array([-ax[1],ax[0]])
        # A visible side wall extends the rectangle toward the camera.
        # Use the height and azimuth to undo its contribution to the centroid.
        center=np.array([x,y],float)
        toward=origin[:2]*1000.-center
        for a,length,span in [(ax,50.,w),(cross,6.333,h)]:
            off=(float(toward@a)-math.copysign(.5*length,float(toward@a)))
            parallax=off*.025/(origin[2]-.781+.025)
            center-=.5*a*float(np.clip(parallax,-max(0.,span-length+.6),max(0.,span-length+.6)))
        distance=np.linalg.norm(center-aim[:2]*1000.)
        if distance>18. or abs(center[0]-1000.*aim[0])>13.:continue
        # A gap on both sides is required before opening outside nominal width.
        xy=center+ax*np.linspace(-11.,11.,13)[:,None,None]+cross*np.array([-10.,-8.,8.,10.])[None,:,None]
        uv=cv2.perspectiveTransform(xy.astype(np.float32),np.linalg.inv(inv))
        nearby=cv2.remap(mask,uv,None,cv2.INTER_NEAREST,borderValue=1)
        if nearby.mean()>.22:continue
        result.append((distance,center*.001,yaw,w,h))
    if not result:return None
    result.sort(key=lambda t:t[0])
    if len(result)>1 and result[1][0]-result[0][0]<3.:return None
    return result[0]

def begin(policy,obs):
    mc=policy._motion_cache
    policy._align_single=None
    policy._grasp_reading=None
    if mc.count>1.5:return
    eef=array(obs["observation.eef_pose"])
    rel=_qrot_np(mc.pick_q,mc.group_local)
    center=mc.pick+rel
    fit=single_at(obs.get("observation.images.left_wrist"),eef,policy.state,center)
    if fit is None:return
    dist,xy,a,w,h=fit
    if abs(a)<math.radians(6.0) and dist<3.2:return
    if abs(a)<math.radians(4.):a=0.
    if abs(a)>math.radians(50.):return
    q=_qmul_np(np.array([math.cos(a/2),0.,0.,math.sin(a/2)]),mc.pick_q)
    offset=_qrot_np(q,mc.group_local)
    pick=mc.pick.copy()
    pick[:2]=xy-offset[:2]
    delta=np.linalg.norm(pick[:2]-mc.pick[:2])
    if delta>.023:return
    policy._grasp_reading=(round(math.degrees(a),1),round(xy[0]*1000,1),round(xy[1]*1000,1),round(h,1))
    # Keep the packet-to-pad transform. Place_q remains in the tray frame.
    mc.pick[:]=pick;mc.pick_q[:]=q
    for key,value in (('pick',pick),('pick_q',q)):
        t=policy.state[key]
        policy.state[key]=t.new_tensor(value.reshape(1,-1))
    policy._wrist_span_active=True
    policy._wrist_gap_delta=.005
    policy._wrist_preclose_shift=True
    policy._align_single=0

def advance(policy,obs):
    mc=policy._motion_cache
    num=policy._align_single
    if not mc.valid or mc.phase_idx!=3:
        policy._align_single=None
        return
    eef=array(obs['observation.eef_pose'])
    err=mc.pick-eef[:3];err[2]+=.024
    ang=_qerr_local_np(eef[3:7],mc.pick_q)
    speed=max(1.,policy._hw_speed)
    if (np.linalg.norm(err)<.0012 and np.linalg.norm(ang)<.035) or num>=32:
        policy._align_single=None
        return
    policy._align_single=num+1
    if np.linalg.norm(ang)>.075 or np.linalg.norm(err[:2])>.004:
        err[2]=max(err[2]+.016,0.)
    out=np.zeros(14)
    out[13]=1.
    out[:3]=err*min(.50,.006/max(1e-5,np.linalg.norm(err)))/(.025*speed)
    out[3:6]=ang*min(.7,.052/max(1e-5,np.linalg.norm(ang)))/(.1*speed)
    out[6]=2.*.24-1.
    policy.forward_count+=1
    return out
