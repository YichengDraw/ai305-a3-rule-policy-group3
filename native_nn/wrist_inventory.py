"""Fixed public-wrist reader for source-slot occupied / empty / unknown.

A front view cannot resolve some first-row holes: the near wall hides the low
part of the hypothetical cookie and the next cookie's face colors every
remaining ray. The wrist looks almost along world X, separating the Y rows.
This module supplies an independent observation at the current public EEF pose.
It does not certify unseen cells, infer counts from a task name, or consume env
state. Source centers are the caller's RGB-derived, layout-locked candidates.

All online operations are Torch tensors, including camera projection, wall
occlusion, color features and three-way decisions. The calibration is nominal;
private camera perturbations are not silently compensated or certified.
"""
from __future__ import annotations
import math
from itertools import product
import torch
from torch import nn
from torch.nn import functional as F
from .vision import FixedColorFeatures
from .wrist_refine import _camera_basis, _rotation


class WristSourceInventory(nn.Module):
    """80 source-cell observations without selecting a grasp or target.

    rgb: [B,3,256,256], public RGB intensity 0..255.
    eef: [B,7], public left XYZ,WXYZ pose.
    source_xy: [B,2], source frame estimated from public RGB.
    source_xyz: [B,4,20,3], candidate cookie centers in the locked lattice.

    ``empty`` is a strong contradiction of a nominal upright cookie at the
    candidate, suitable for refusing a proposed full group. It does not assert
    that no tilted object occupies any neighboring space. Occlusion, clipping
    and insufficiently recognizable RGB yield ``unknown``. The three masks
    are mutually exclusive and sum to one, including out-of-view cells.
    """
    def __init__(self):
        super().__init__()
        self.features = FixedColorFeatures()
        self.register_buffer('camera_eef',torch.tensor([0.,-.100,.085],dtype=torch.float32))
        self.register_buffer('camera_basis',_camera_basis(dtype=torch.float32))
        self.register_buffer('source_half',torch.tensor([.1186,.101083333333],dtype=torch.float32))
        self.register_buffer('surface_offsets',torch.tensor(list(product((-.016,-.008,0.,.008,.016),(-.0008,0.,.0008))),dtype=torch.float32))
        self.register_buffer('row_jitter',torch.tensor([-.001,0.,.001],dtype=torch.float32))
        # Stay below the 2.5mm upper bevel and above the lower bevel. A strongly
        # tilted piece normally yields unknown, not a false proof of emptiness.
        self.register_buffer('height_offsets',torch.tensor([-.009,-.004,0.,.004,.009],dtype=torch.float32))
        self.focal=128./math.tan(math.radians(35.))

    def _projection(self,points,origin,basis):
        local=torch.einsum('b...i,bij->b...j',points-origin[:,None,None,None,None,None],basis)
        depth=-local[...,2]
        pixel=torch.stack((local[...,0],-local[...,1]),dim=-1)*(self.focal/depth.clamp_min(.01))[...,None]+127.5
        return pixel,depth

    @staticmethod
    def _sample(image,pixel):
        grid=(2*pixel/255.-1).reshape(image.shape[0],-1,1,2)
        values=F.grid_sample(image,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
        return values[:,0,:,0].reshape(pixel.shape[:-1])

    def forward(self,rgb,eef,source_xy,source_xyz):
        rgb=F.interpolate(rgb.to(self.camera_eef.dtype),(256,256),mode='bilinear',align_corners=False)
        eef=eef.to(self.camera_eef.dtype)
        source_xy=source_xy.to(eef)
        source_xyz=source_xyz.to(eef)
        neutral,cookie=self.features(rgb)
        rotation=_rotation(eef[:,3:7])
        origin=eef[:,:3]+torch.einsum('bij,j->bi',rotation,self.camera_eef)
        basis=torch.matmul(rotation,self.camera_basis)
        # Batch, column, row, row-jitter, height, surface point.
        xx=source_xyz[...,0,None,None,None]+self.surface_offsets[None,None,None,None,None,:,0]
        yy=(source_xyz[...,1,None,None,None]+self.row_jitter[None,None,None,:,None,None]
            +self.surface_offsets[None,None,None,None,None,:,1])
        zz=source_xyz[...,2,None,None,None]+self.height_offsets[None,None,None,None,:,None]
        xx,yy,zz=torch.broadcast_tensors(xx,yy,zz)
        points=torch.stack((xx,yy,zz),dim=-1)
        pixel,depth=self._projection(points,origin,basis)
        in_frame=(pixel[...,0]>2.)&(pixel[...,0]<253.)&(pixel[...,1]>2.)&(pixel[...,1]<253.)&(depth>.025)
        visible=in_frame
        center=source_xy[:,None,None,None,None,None]
        camera=origin[:,None,None,None,None,None]
        for axis,side in ((0,-1.),(0,1.),(1,-1.),(1,1.)):
            denominator=camera[...,axis]-points[...,axis]
            denominator=torch.where(denominator.abs()<1e-6,torch.full_like(denominator,1e-6),denominator)
            wall=center[...,axis]+side*(self.source_half[axis]-.006)
            ray_t=(wall-points[...,axis])/denominator
            hit=points+ray_t[...,None]*(camera-points)
            blocked=((ray_t>0.)&(ray_t<1.)&(hit[...,2]<.7765)
                     &((hit[...,1-axis]-center[...,1-axis]).abs()<self.source_half[1-axis]+.006))
            visible=visible&(~blocked)
        weight=visible.to(rgb.dtype)
        pixels_count=weight.sum(-1).clamp_min(1.)
        color=(self._sample(cookie,pixel)*weight).sum(-1)/pixels_count
        recognizable=(self._sample(torch.maximum(neutral,cookie),pixel)*weight).sum(-1)/pixels_count
        enough_points=weight.mean(-1)>.70
        # A positive assertion needs a substantial vertical extent, not one
        # thin line at a frame boundary or a tray-wall occlusion boundary.
        enough_heights=enough_points.sum(-1)>=3
        volume_min=torch.where(enough_points,color,torch.ones_like(color)).amin(-1)
        volume_max=torch.where(enough_points,color,torch.zeros_like(color)).amax(-1)
        recognizable_min=torch.where(enough_points,recognizable,torch.ones_like(recognizable)).amin(-1)
        jitter_ok=enough_heights&(recognizable_min>.70)
        view_fraction=weight.mean((-1,-2,-3))
        camera_height=origin[:,2:3]-.756
        supported_view=(camera_height>.05)&(camera_height<.40)
        # Occupied: at least one row-offset hypothesis has a full color volume.
        occupied=((volume_min>.60)&jitter_ok).any(-1)&supported_view[:,None]
        # Empty: every jitter hypothesis is visible and all tested heights lack
        # cookie material. Weak partial color remains unknown for later views.
        empty=(jitter_ok.all(-1)&(volume_max.amax(-1)<.15)&supported_view[:,None])
        occupied=occupied&(~empty)
        known=occupied|empty
        unknown=~known
        center_local=torch.einsum('bcri,bij->bcrj',source_xyz-origin[:,None,None],basis)
        center_depth=-center_local[...,2]
        center_pixel=torch.stack((center_local[...,0],-center_local[...,1]),dim=-1)*(self.focal/center_depth.clamp_min(.01))[...,None]+127.5
        return dict(occupied=occupied.to(rgb.dtype),empty=empty.to(rgb.dtype),unknown=unknown.to(rgb.dtype),
                    valid=known.to(rgb.dtype),evidence_min=volume_min.amax(-1),
                    evidence_max=volume_max.amax(-1),recognizable=recognizable_min.amin(-1),
                    visible_fraction=view_fraction,height_support=enough_heights.to(rgb.dtype).mean(-1),
                    center_pixel=center_pixel,center_depth=center_depth,camera_origin=origin,
                    metric_certified=torch.zeros_like(known,dtype=rgb.dtype))
