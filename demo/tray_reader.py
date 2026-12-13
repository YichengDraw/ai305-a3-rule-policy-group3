"""Refine known tray families using the four edges in the calibrated front image."""
from functools import lru_cache
import math
import numpy as np
try:
    import cv2
except ImportError:
    cv2=None

from .pair_rims import _rim_grid, _rim_contrast

# Outer half lengths to the edge midline, in millimetres.
LENGTHS = np.array([35.,40.,50.8333333,70.], np.float32)


def wrist_h(eef, height=.77575):
    # Public wrist geometry. The camera is rigidly mounted on the end effector.
    w,x,y,z=eef[3:7]
    r=np.array([[1-2*y*y-2*z*z,2*(x*y-w*z),2*(x*z+w*y)],
                [2*(x*y+w*z),1-2*x*x-2*z*z,2*(y*z-w*x)],
                [2*(x*z-w*y),2*(y*z+w*x),1-2*x*x-2*y*y]])
    origin=eef[:3]+r@np.array([0.,-.1,.085])
    a=math.atan2(.105,.085)
    basis=r@np.array([[1.,0.,0.],[0.,math.cos(a),-math.sin(a)],[0.,math.sin(a),math.cos(a)]])
    xyz=np.array([[.001,0.,-origin[0]],[0.,.001,-origin[1]],[0.,0.,height-origin[2]]])
    f=128./math.tan(math.radians(35))
    return np.array([[f,0.,-127.5],[0.,-f,-127.5],[0.,0.,-1.]])@basis.T@xyz


def _align(gray,h,hx,hy,wrist=False):
    along=np.linspace(-.86,.86,17,dtype=np.float32)
    offsets=np.array([-2.75,0.,2.75,10.,-10.],np.float32)[:,None]
    signs=np.array([-1.,1.],np.float32)[:,None,None]

    def step(centers,shifts,angles):
        cx,cy,a=centers.T
        a=a[:,None]+np.deg2rad(angles)[None,:]
        cos,sin=np.cos(a),np.sin(a)
        c,s=cos[...,None,None,None,None],sin[...,None,None,None,None]
        px,py=cx[:,None,None,None,None,None],cy[:,None,None,None,None,None]
        di=shifts[:,None,None,None]
        def probe(x,y):
            xy=np.stack((px+c*x-s*y,py+s*x+c*y),axis=-1).reshape(-1,85,2)
            # OpenCV uses 16-bit coordinates internally on its remap kernel.
            uv=cv2.perspectiveTransform(xy,h)
            data=cv2.remap(gray,uv,None,cv2.INTER_LINEAR).reshape(len(a),a.shape[1],len(shifts),2,5,len(along))
            avg=data.mean(-1)
            vals=avg[...,:3].mean(-1)-.58*avg[...,3]-.19*avg[...,4]
            return vals.sum(-1)
        shr=hy[:,None,None,None,None,None]
        score_y=probe(hx[:,None,None,None,None,None]*along,di+signs*(shr+offsets))
        score_x=probe(di+signs*(63.+offsets),shr*along)
        def peak(t):
            return shifts[t.argmax(-1)],t.max(-1)
        u,sc_x=peak(score_x)
        v,sc_y=peak(score_y)
        x=cx[:,None]+cos*u-sin*v
        y=cy[:,None]+sin*u+cos*v
        scores=sc_x+sc_y-.0025*(abs(u)+abs(v))-.002*abs(angles)
        if not wrist:
            scores-=np.minimum(2.,.15*(np.maximum(0.,abs(x-55.)-102.)+np.maximum(0.,abs(y-95.)-92.)))
        order=scores.argmax(-1);ii=np.arange(len(order))
        xy=np.stack((x[ii,order],y[ii,order],(a[ii,order]+np.pi/2)%np.pi-np.pi/2),axis=-1)
        return xy,scores[ii,order],sc_x[ii,order],sc_y[ii,order]
    return step


def search_edges(front, initial):
    if cv2 is None:
        return None
    gray = _rim_contrast(front)
    h = _rim_grid()[-1]
    z = np.asarray(initial[:3],dtype=np.float32).copy()
    z[:2] *= 1000.
    # Two edge directions can be reversed when a short, nearly square
    # silhouette touches the border of the frame.
    centers=np.tile(z,(8,1))
    centers[4:,2]+=np.pi/2
    hy=np.tile(LENGTHS,2)
    hx=np.full_like(hy,63.)
    step=_align(gray,h,hx,hy)
    centers,*_=step(centers,np.arange(-42.,42.1,2.5,dtype=np.float32),np.arange(-9,10,3,dtype=np.float32))
    mid,*_=step(centers,np.arange(-7.,7.1,1.,dtype=np.float32),np.arange(-5,6,1,dtype=np.float32))
    final,score,sx,sy=step(mid,np.arange(-2.,2.1,.5,dtype=np.float32),np.arange(-1.,1.2,.5,dtype=np.float32))
    bias=.004*np.linalg.norm(final[:,:2]-z[:2],axis=-1)
    bias[4:]+=.13
    score-=bias
    final[:,:2]*=.001
    return np.column_stack((final,hy,score,sx,sy))[np.argsort(-score)]


def wrist_edges(rgb, eef, options):
    gray=_rim_contrast(rgb)
    h=wrist_h(eef)
    hy=options[:,3]
    step=_align(gray,h,np.full_like(hy,63.),hy,True)
    centers=options[:,:3].copy()
    centers[:,:2]*=1000.
    coarse,*_=step(centers,np.arange(-12.,12.1,2,dtype=np.float32),np.arange(-4,5,2,dtype=np.float32))
    revised,score,sx,sy=step(coarse,np.arange(-3.,3.1,.75,dtype=np.float32),np.arange(-2.,2.1,1.,dtype=np.float32))
    revised[:,:2]*=.001
    return np.column_stack((revised,hy,score,sx,sy))


def outline_agreement(rgb, eef, candidates):
    # Interior top, floor, wall and cookies fit in the projected 3D hull.
    # Ignore the gripper and support shadowed rims using color ratios.
    top, floor = wrist_h(eef), wrist_h(eef,.750)
    img=np.moveaxis(rgb,0,-1)
    r,g,b=img.astype(np.float32).transpose(2,0,1)
    table=np.clip((r-b)/(r+1e-4)*4.-.9,0.,1.)*np.clip(1.5-4*np.abs((g/(r+1e-4))-.65),0.,1.)
    neutral=np.clip((b/(r+1.e-3)-.64)*4.,0.,1.)
    valid=r+g+b>42
    foreground=((1.-table)*.45+.55*neutral-.55)*valid
    scores=[]
    for x,y,a,hy,*rest in candidates:
        c,s=np.cos(a),np.sin(a)
        z=np.float32([[-69,-hy-6],[69,-hy-6],[69,hy+6],[-69,hy+6]])
        q=(z@np.float32([[c,s],[-s,c]])+np.float32([x,y])*1000).reshape(1,-1,2)
        contour=cv2.convexHull(np.concatenate([cv2.perspectiveTransform(q,h)[0] for h in (top,floor)]))[:,0]
        # Uniform inner/outer contour samples in pixel space.
        ends=np.roll(contour,-1,axis=0)
        tangent=ends-contour
        span=np.linalg.norm(tangent,axis=1).clip(.01)
        ramp=np.linspace(.07,.93,18,dtype=np.float32)
        points=contour[:,None,:]+tangent[:,None,:]*ramp[None,:,None]
        inward=tangent[:,::-1]*np.float32([-1.,1.])/span[:,None]
        marks=points[:,None]+inward[:,None,None,:]*np.float32([-6,-4,-2,2,4,6])[None,:,None,None]
        sig=cv2.remap(foreground,marks.reshape(-1,18,2),None,cv2.INTER_LINEAR).reshape(len(span),6,-1).mean(-1)
        rise=sig[:,3:].mean(-1)-sig[:,:3].mean(-1)
        scores.append([np.average(rise,weights=span),np.average(sig[:,:3].mean(-1),weights=span),rise.min()])
    return np.array(scores)


def wrist_seed(rgb, eef, reference):
    """Recover a starting point when even the tray's angle is hidden in front."""
    red, green, blue = rgb.astype(np.float32).transpose(2, 0, 1)
    mask = (blue > 30) & (blue > .83*red) & (green > .85*red) & (red > .60*blue)
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    inverse = np.linalg.inv(wrist_h(eef, .774))
    choices = []
    for contour in contours:
        if cv2.contourArea(contour) < 700:
            continue
        (x, y), (w, h), yaw = cv2.minAreaRect(cv2.perspectiveTransform(contour.astype(np.float32), inverse))
        distance = math.hypot(x - reference[0]*1000, y - reference[1]*1000)
        for width, height, a in ((w, h, yaw), (h, w, yaw-90.)):
            if 70 < width < 210 and 50 < height < 205:
                residual = abs(width - 138.) + .34*distance + max(0., height-156.)
                choices.append((residual, x*.001, y*.001, math.radians(a)))
    return np.asarray(min(choices)[1:], dtype=np.float32) if choices else None


def _ang_diff(a, b):
    return abs((float(a) - float(b) + .5 * math.pi) % math.pi - .5 * math.pi)


def fuse_views(front, rgb, eef, pose):
    """Score both calibrated views. Use the wrist for occupancy and front for world XY."""
    image = rgb.astype(np.float32).transpose(2, 0, 1)

    silhouette = wrist_seed(rgb, eef, pose)

    def solve(init):
        options = search_edges(front, init)
        aligned = wrist_edges(image, eef, options)
        outline = outline_agreement(image, eef, aligned)
        delta = 1000*np.linalg.norm(options[:, :2] - aligned[:, :2], axis=-1)
        scores = 20*outline[:, 0] + options[:, 4] + aligned[:, 4] - .01*delta
        # A small tray can fit the unoccupied half of a larger one. The
        # independent outer contour must agree with its centre as well.
        if silhouette is not None:
            offset = 1000*np.linalg.norm(aligned[:, :2] - silhouette[:2], axis=1)
            scores -= np.clip(.25*(offset-10.), 0., 8.)
        idx = scores.argmax()
        return outline[idx, 0], options[idx], aligned[idx]

    result = solve(pose)
    alt = silhouette
    # search_edges only explores +/-15 deg around init. A heavily cropped front
    # tray whose initial yaw is >15 deg off can saturate that rail while wrist
    # refinement still passes outline >= 0.47; re-seed from the uncropped wrist
    # silhouette (or wrist-refined pose) whenever saturation or yaw drift occurs.
    near_rail = _ang_diff(result[1][2], pose[2]) > math.radians(11.)
    yaw_gap = _ang_diff(result[1][2], result[2][2])
    need_alt = (
        result[0] < .47
        or near_rail
        or yaw_gap > math.radians(3.)
        or (alt is not None and _ang_diff(result[1][2], alt[2]) > math.radians(8.))
    )
    if need_alt:
        if alt is None and (near_rail or yaw_gap > math.radians(3.)):
            alt = result[2][:3]
        if alt is not None:
            second = solve(alt)
            second_gap = _ang_diff(second[1][2], second[2][2])
            if (
                (result[0] < .47 and second[0] > result[0])
                or second[0] > result[0] + .01
                or (
                    second[0] >= result[0] - .02
                    and (
                        second_gap + math.radians(1.5) < yaw_gap
                        or (
                            near_rail
                            and min(
                                _ang_diff(second[1][2], alt[2]),
                                _ang_diff(second[1][2], alt[2] + .5 * math.pi),
                            ) < math.radians(10.)
                            and second[0] >= result[0]
                        )
                    )
                )
            ):
                result = second
    return result
