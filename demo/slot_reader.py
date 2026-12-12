"""Read scattered initial cookie slots from the rectified public front image."""
from pathlib import Path
from functools import lru_cache
import math
import numpy as np
import torch
import torch.nn.functional as F

from native_nn.vision import project_np, _normalized_grid

def projected_features(rgb, pose, rows):
    x,y,a=pose
    c,s=math.cos(a),math.sin(a)
    lx=np.array([-.028,.028])[:,None,None,None]+np.linspace(-.018,.018,15)
    ly=((np.arange(rows)-(rows-1)/2)*.0085)[None,:,None,None]+np.linspace(-.012,.012,25)[:,None]
    wx=x+c*lx-s*ly
    wy=y+s*lx+c*ly
    pts=np.stack((wx,wy,np.full_like(wx,.7805)),axis=-1)
    grid=torch.from_numpy(_normalized_grid(project_np(pts)).reshape(1,-1,15,2))
    sampled=F.grid_sample(rgb,grid,align_corners=True).view(3,2*rows,25,15)
    level=sampled.mean(-1).permute(1,0,2)/255
    brightness=level.mean(1,keepdim=True)
    chroma=level.amax(1,keepdim=True)-level.amin(1,keepdim=True)
    lum=brightness/(brightness.amax(2,keepdim=True)+.04)
    std=sampled.mean(0).std(-1,correction=0).unsqueeze(1)/255
    across=(sampled.mean(0)[:,:,:5].mean(-1)-sampled.mean(0)[:,:,-5:].mean(-1)).unsqueeze(1)/255
    d=torch.tensor([(-s*(.50-x)+c*(-.18-y))/.5,(c*(.50-x)+s*(-.18-y))/.5],dtype=torch.float32).expand(2*rows,2)
    return torch.cat((torch.cat((level,chroma,lum,std,across),dim=1).flatten(1),d),dim=-1)

@lru_cache(maxsize=1)
def _weights():
    with np.load(Path(__file__).with_name("slots.npz")) as d:
        return [torch.from_numpy(d[k]) for k in d.files]

def initial_slots(rgb, pose, rows):
    f=projected_features(rgb.cpu(),pose,rows)
    mu,scale,w1,b1,w2,b2,w3,b3=_weights()
    h=F.silu(F.linear((f-mu)/scale,w1,b1))
    h=F.silu(F.linear(h,w2,b2))
    return F.linear(h,w3,b3).sigmoid().reshape(2,rows).numpy()
