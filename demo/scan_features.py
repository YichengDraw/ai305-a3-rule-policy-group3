"""Rectified wrist cross-section for a row of cookies. All units here are millimetres."""
from __future__ import annotations
import numpy as np
import cv2
from .angled_source import inverse_plane

N=128
X=72
def camera_grid(obs,state,xy):
    v=inverse_plane(state,np.asarray(obs['observation.eef_pose'][:7],dtype=float),.778)
    if v is None:return
    inv,origin=v
    center=np.asarray(xy,dtype=float)*1e3
    mask=np.array([[1.,0,X/2-center[0]],[0,1.,N/2-center[1]],[0,0,1.]])
    trans=mask@inv
    rel=origin*1e3-np.array([center[0],center[1],778.])
    return trans,rel

def sample(rgb,grid):
    image=cv2.warpPerspective(rgb,grid[0],(X,N),flags=cv2.INTER_LINEAR)
    a=image.max(2)
    b=a-image.min(2)
    return np.stack([a,b],-1)

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from functools import lru_cache

def encode(images,extrinsic):
    # Normalize colors relative to the brightest cookie face, then encode
    # saturation separately, preserving the narrow seam between neighbors.
    a=images[:,:,:,:,0].float()
    b=images[:,:,:,:,1].float()
    c=((b-0.18*a)/18.).clamp_(0.,1.)
    u=(a*c).amax((2,3),keepdim=True).clamp_min(70)
    v=(a/u).clamp_max(1.25)*c
    features=torch.stack([c,v],dim=-1)
    # 3 mm pooling parallel to the long axis retains fine detail at both ends.
    features=features.reshape(-1,2,N,24,3,2).mean(4)
    features=features.permute(0,1,4,3,2).reshape(-1,96,N)
    cam=extrinsic.float()
    heights=(cam[:,:,2]-140.)*.02
    offsets=(cam[:,0,0]-60.)*.03
    axis=torch.arange(N,dtype=a.dtype,device=a.device)-N/2
    dy=(axis[None,:]-cam[:,0,1:2])*.02
    cond=torch.cat((heights,offsets.unsqueeze(1)),1).unsqueeze(-1).expand(-1,-1,N)
    return torch.cat([features,cond,dy.unsqueeze(1)],1).contiguous()

class ProfileNet(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        conv=[]
        prev=100
        for k,d in ((3,1),(5,1),(3,2),(5,3),(3,2),(3,1)):
            conv.extend([nn.Conv1d(prev,width,k,padding=(k//2)*d,dilation=d,bias=False),
                         nn.BatchNorm1d(width),nn.SiLU()])
            prev=width
        self.conv=nn.Sequential(*conv,nn.Conv1d(width,9,1))
    def forward(self,x):
        return self.conv(x)

@lru_cache(maxsize=1)
def reader():
    f=Path(__file__).with_name('scan_profile.npz')
    if not f.exists():return None
    with np.load(f,allow_pickle=False) as z:
        net=ProfileNet(int(z['conv.0.weight'].shape[0]))
        net.load_state_dict({k:torch.from_numpy(z[k].copy())for k in z.files})
    return net.eval()

@torch.inference_mode()
def predict(frames,poses,net=None,limit=45.):
    if net is None:net=reader()
    if net is None:return []
    x=encode(torch.as_tensor(np.asarray(frames)[None]),torch.as_tensor(np.asarray(poses)[None]))
    raw=net(x)[0]
    likelihood=raw[0].sigmoid()
    peaks=(likelihood>=.245)&(F.max_pool1d(likelihood[None],7,stride=1,padding=3)[0]==likelihood)
    found=[]
    for j in torch.nonzero(peaks).flatten().tolist():
        if abs(j-N//2)>limit:continue
        p=float(likelihood[j])
        cat=raw[1:6,j].softmax(dim=0).numpy()
        roll=float(raw[6,j])*90.
        z=766.+float(raw[7,j])*6.
        band=likelihood[j-2:j+3]
        y=j-N/2.+float((band[3]-band[1]+2.*(band[4]-band[0]))/band.sum())
        found.append((round(y,3),round(roll,3),round(z,3),round(p,4),cat,round(float(raw[8,j])*2.,3)))
    return found
