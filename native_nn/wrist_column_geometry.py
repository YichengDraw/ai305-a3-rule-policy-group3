"""Public wrist RGB observations of source-column X and lattice spacing.

The published cookie is an X extrusion: its negative-X top endpoint is exactly
25 mm from its center. A brown-to-neutral transition there is an independent
metric cue even when both outside source columns are missing. This reader
uses RGB, measured EEF pose and a coarse RGB source frame only. It does not use
the task name, seed, target shape, hidden state or simulator object positions.

Nominal calibration is assumed. Valid means sufficiently consistent visible
edge evidence, not certification against private camera perturbations. The
caller must obey each column's valid mask and use layout only when layout_valid
is true. An occluded edge remains unknown; no geometry is guessed from a
missing edge or from the occupancy pattern of the other columns.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .vision import FixedColorFeatures
from .wrist_refine import _camera_basis, _rotation


class WristColumnGeometry(nn.Module):
    """Return four independently observed column centers and an optional layout.

    Inputs: rgb[B,3,H,W] in 0..255, eef[B,7] XYZ/WXYZ, source_xy[B,2].
    Main outputs: column_x[B,4], column_valid[B,4], layout[B,2] (narrow/wide
    one-hot or all zero), layout_valid[B,1], source_x[B,1], source_x_valid[B,1].
    Invalid column_x entries retain the midpoint of the two public CAD priors;
    they are placeholders, not an observation. The source-X update is supported
    only when at least two column centers establish a consistent layout.
    """

    def __init__(self):
        super().__init__()
        self.features = FixedColorFeatures()
        self.register_buffer('camera_eef',torch.tensor([0.,-.100,.085]))
        self.register_buffer('camera_basis',_camera_basis(dtype=torch.float32))
        self.register_buffer('layout_offsets',torch.tensor([
            [-.0756,-.0252,.0252,.0756],[-.0816,-.0272,.0272,.0816]]))
        self.register_buffer('middle_offsets',torch.tensor([-.0786,-.0262,.0262,.0786]))
        self.register_buffer('row_offsets',torch.arange(20)*(.0088333333333333)-.0839166666666667)
        self.register_buffer('edge_shifts',torch.linspace(-.010,.010,81))
        self.register_buffer('row_jitter',torch.linspace(-.0025,.0025,11))
        self.register_buffer('probe_offsets',torch.tensor([-.00125,.00125]))
        self.register_buffer('pair_left',torch.tensor([0,0,0,1,1,2],dtype=torch.long))
        self.register_buffer('pair_right',torch.tensor([1,2,3,2,3,3],dtype=torch.long))
        self.register_buffer('pair_distance',torch.tensor([1.,2.,3.,1.,2.,1.]))
        self.register_buffer('pitches',torch.tensor([.0504,.0544]))
        self.focal=128./math.tan(math.radians(35.))

    @staticmethod
    def _masked_median(values,valid,fallback):
        count=valid.sum(-1,keepdim=True)
        ordered=torch.where(valid,values,torch.full_like(values,float('inf'))).sort(-1).values
        low=((count-1).clamp_min(0)//2).to(torch.long)
        high=(count//2).to(torch.long)
        median=(ordered.gather(-1,low)+ordered.gather(-1,high))/2
        return torch.where(count>0,median,fallback)

    @staticmethod
    def _sample(image,pixel):
        grid=(2*pixel/255.-1).reshape(image.shape[0],-1,1,2)
        values=F.grid_sample(image,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
        return values[:,0,:,0].reshape(pixel.shape[:-1])

    def forward(self,rgb,eef,source_xy):
        rgb=F.interpolate(rgb.to(self.camera_eef.dtype),(256,256),mode='bilinear',align_corners=False)
        eef=eef.to(rgb);source_xy=source_xy.to(rgb)
        neutral,cookie=self.features(rgb)
        rotation=_rotation(eef[:,3:7])
        origin=eef[:,:3]+torch.einsum('bij,j->bi',rotation,self.camera_eef)
        basis=rotation@self.camera_basis
        prior_x=source_xy[:,:1]+self.middle_offsets[None]
        # Axes: batch, column, row, candidate X shift, row jitter, outside/inside.
        xx=(prior_x[:,:,None,None,None,None]-.025
            +self.edge_shifts[None,None,None,:,None,None]
            +self.probe_offsets[None,None,None,None,None,:])
        yy=(source_xy[:,1:2,None,None,None,None]
            +self.row_offsets[None,None,:,None,None,None]
            +self.row_jitter[None,None,None,None,:,None])
        xx,yy=torch.broadcast_tensors(xx,yy)
        points=torch.stack((xx,yy,torch.full_like(xx,.781)),dim=-1)
        local=torch.einsum('b...i,bij->b...j',points-origin[:,None,None,None,None,None],basis)
        depth=-local[...,2]
        pixel=torch.stack((local[...,0],-local[...,1]),-1)*(self.focal/depth.clamp_min(.01))[...,None]+127.5
        in_frame=((pixel[...,0]>2)&(pixel[...,0]<253)&(pixel[...,1]>2)&(pixel[...,1]<253)&(depth>.025))
        color=self._sample(cookie,pixel)
        gray=self._sample(neutral,pixel)
        contrast=color[...,1]*gray[...,0]*(1-color[...,0])*in_frame.all(-1).to(rgb.dtype)
        # At the top of the beveled Y-Z cross-section only a narrow row strip
        # is visible. The bounded Y hypotheses locate that strip, not a new row.
        candidate_strength=contrast.amax(-1)
        strength,index=candidate_strength.max(-1)
        row_x=prior_x[:,:,None]+self.edge_shifts[index]
        row_valid=(strength>.45)&(self.edge_shifts[index].abs()<.0095)
        median=self._masked_median(row_x,row_valid,prior_x[:,:,None])
        inlier=row_valid&((row_x-median).abs()<.0015)
        center=self._masked_median(row_x,inlier,prior_x[:,:,None]).squeeze(-1)
        count=inlier.sum(-1)
        residual=torch.sqrt(((row_x-center[:,:,None]).square()*inlier.to(rgb.dtype)).sum(-1)/count.clamp_min(1))
        ys=source_xy[:,1:2,None]+self.row_offsets[None,None]
        lower=torch.where(inlier,ys,torch.full_like(ys,2.)).amin(-1)
        upper=torch.where(inlier,ys,torch.full_like(ys,-2.)).amax(-1)
        span=(upper-lower).clamp_min(0)
        camera_height=origin[:,2:3]-.781
        view=(camera_height>.04)&(camera_height<.40)
        # The negative X endpoint must be on the far side as seen by the
        # camera; near-side vertical faces otherwise bias a top-plane cue.
        far_edge=(origin[:,:1]-(center-.025)>.015)
        column_valid=(count>=6)&(span>.035)&(residual<.001)&view&far_edge
        column_x=torch.where(column_valid,center,prior_x)

        pair_valid=column_valid[:,self.pair_left]&column_valid[:,self.pair_right]
        observed_pitch=(column_x[:,self.pair_right]-column_x[:,self.pair_left])/self.pair_distance
        pitch=self._masked_median(observed_pitch,pair_valid,torch.zeros_like(source_xy[:,:1]))
        errors=(pitch-self.pitches[None]).abs()
        best=errors.argmin(-1)
        best_error=errors.gather(1,best[:,None])
        margin=(errors[:,0:1]-errors[:,1:2]).abs()
        spread=torch.where(pair_valid,(observed_pitch-pitch).abs(),torch.zeros_like(observed_pitch)).amax(-1,keepdim=True)
        layout_valid=(pair_valid.sum(-1,keepdim=True)>0)&(best_error<.0015)&(margin>.002)&(spread<.00125)
        choice=F.one_hot(best,num_classes=2).to(rgb.dtype)
        inferred_offsets=choice@self.layout_offsets
        source_estimates=column_x-inferred_offsets
        source_x=self._masked_median(source_estimates,column_valid,source_xy[:,:1])
        layout_valid=layout_valid&((source_x-source_xy[:,:1]).abs()<.008)
        source_x=torch.where(layout_valid,source_x,source_xy[:,:1])
        return dict(column_x=column_x,column_valid=column_valid.to(rgb.dtype),
                    column_support=count.to(rgb.dtype),column_span=span,column_rms=residual,
                    row_x=row_x,row_strength=strength,row_valid=inlier.to(rgb.dtype),
                    layout=choice*layout_valid.to(rgb.dtype),layout_valid=layout_valid.to(rgb.dtype),
                    observed_pitch=pitch,layout_errors=errors,layout_margin=margin,
                    source_x=source_x,source_x_valid=layout_valid.to(rgb.dtype),
                    camera_origin=origin,metric_certified=torch.zeros_like(source_xy[:,:1]))
