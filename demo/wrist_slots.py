"""Per-slot estimates using a calibrated wrist photograph of a partly hidden tray."""
from functools import lru_cache
from pathlib import Path
import math

import numpy as np
import torch
import torch.nn.functional as F
try:
    import cv2
except ImportError:
    cv2 = None

from .tray_reader import wrist_h


def wrist_patches(rgb, eef, pose, rows):
    x,y,a=pose[:3]
    c,s=math.cos(a),math.sin(a)
    lx=np.array([-28.,28.])[:,None,None,None]+np.linspace(-18.,18.,15)
    ly=((np.arange(rows)-(rows-1)/2)*8.5)[None,:,None,None]+np.linspace(-12.,12.,25)[:,None]
    wx,wy=x*1000+c*lx-s*ly,y*1000+s*lx+c*ly
    xy=np.stack((wx,wy),axis=-1).astype(np.float32).reshape(-1,15,2)
    uv=cv2.perspectiveTransform(xy,wrist_h(eef,.7805))
    return cv2.remap(rgb,uv,None,cv2.INTER_LINEAR).reshape(2*rows,25,15,3)


def projected_features(rgb, eef, pose, rows):
    x,y,a=pose[:3]
    c,s=math.cos(a),math.sin(a)
    sampled=wrist_patches(rgb,eef,pose,rows).astype(np.float32)*(1./255)
    level=sampled.mean(2)
    intensity=sampled.mean(-1)
    lum=level.mean(-1)
    chroma=level.max(-1)-level.min(-1)
    std=intensity.std(-1)
    across=intensity[:,:,:5].mean(-1)-intensity[:,:,-5:].mean(-1)
    # Viewpoint-dependent foreshortening and occlusion by the adjacent row.
    H=wrist_h(eef,.7805)
    pt=np.array([1000*x,1000*y,1.])
    other=np.linalg.solve(wrist_h(eef,.7675),H@pt)
    dx,dy=(other[:2]/other[2]-pt[:2])*.1
    view=np.broadcast_to([c*dx+s*dy,-s*dx+c*dy],(rows*2,2))
    return np.concatenate((level.reshape(rows*2,-1),chroma,lum/(lum.max(-1,keepdims=True)+.04),std,across,view),axis=-1).astype(np.float32)


@lru_cache(maxsize=1)
def _weights():
    with np.load(Path(__file__).with_name("wrist_slots.npz")) as d:
        return tuple(torch.from_numpy(d[k]) for k in d.files)


def occupancy(rgb, eef, pose, rows):
    mu,scale,w1,b1,w2,b2,w3,b3=_weights()
    f=torch.from_numpy(projected_features(rgb,eef,pose,rows))
    h=F.silu(F.linear((f-mu)/scale,w1,b1))
    h=F.silu(F.linear(h,w2,b2))
    return F.linear(h,w3,b3).sigmoid().reshape(2,rows).numpy()
