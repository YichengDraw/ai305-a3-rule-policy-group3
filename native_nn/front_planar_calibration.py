"""Isolated public-source-reference planar calibration for the front RGB.

The already observed wrist source center anchors a known axis-aligned source
rectangle in world coordinates. Four independently supported top inner-rim
lines establish an image-to-world plane homography. A missing side gives
unknown; no simulator calibration, task/profile/seed or hidden object state is
used. Forward is a fixed Torch geometry graph, not strict affine/ReLU lowering.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor,nn
from torch.nn import functional as F


def _safe(x:Tensor)->Tensor:
    return torch.where(x.abs()>1e-8,x,torch.where(x<0,-torch.ones_like(x)*1e-8,torch.ones_like(x)*1e-8))


class FrontSourcePlaneRectifier(nn.Module):
    """Warp front RGB to the nominal camera on z=.776 using visible source rim.

    ``coarse_source_xy`` associates image edges using the uncorrected nominal
    front estimate. ``world_source_xy`` is the separate wrist observation in
    world metres. They must not be interchanged. Output ``valid`` requires all
    four sides and a valid independent source anchor. ``rgb`` falls back to the
    original image if unknown; downstream must respect ``valid`` for advanced
    metric claims. Cookie surfaces away from the reference plane retain their
    physical height parallax, which is reported separately in offline audits.
    """
    def __init__(self):
        super().__init__()
        dtype=torch.float64
        origin=torch.tensor([.50,-.18,1.25],dtype=dtype)
        lookat=torch.tensor([.15,.23,.77],dtype=dtype)
        back=origin-lookat;back=back/back.norm()
        right=torch.linalg.cross(torch.tensor([0.,0.,1.],dtype=dtype),back);right=right/right.norm()
        up=torch.linalg.cross(back,right)
        basis=torch.stack((right,up,back),-1)
        focal=128/math.tan(math.radians(24.))
        half=torch.tensor([.1186-.006,.101083333333-.006],dtype=dtype)
        along=torch.linspace(-.85,.85,32,dtype=dtype)
        points=[]
        for axis,side in ((0,-1.),(0,1.),(1,-1.),(1,1.)):
            p=torch.zeros(32,3,dtype=dtype);p[:,axis]=side*half[axis]
            p[:,1-axis]=along*half[1-axis];p[:,2]=.776;points.append(p)
        self.register_buffer('edge_points_local',torch.stack(points))
        self.register_buffer('half_size',half)
        self.register_buffer('camera_origin',origin)
        self.register_buffer('camera_basis',basis)
        self.register_buffer('focal',torch.tensor(focal,dtype=dtype))
        self.register_buffer('scan',torch.arange(-9.,9.001,.25,dtype=dtype))
        canonical=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],dtype=dtype)
        self.register_buffer('canonical_corners',canonical)
        self.register_buffer('corner_first',torch.tensor([0,0,1,1]))
        self.register_buffer('corner_second',torch.tensor([2,3,2,3]))
        self.register_buffer('perimeter_order',torch.tensor([0,1,3,2]))
        vv,uu=torch.meshgrid(torch.arange(256,dtype=dtype),torch.arange(256,dtype=dtype),indexing='ij')
        rays=torch.stack(((uu-127.5)/focal,(127.5-vv)/focal,-torch.ones_like(uu)),-1)@basis.T
        scale=(.776-origin[2])/rays[...,2]
        self.register_buffer('nominal_world_xy',(origin+rays*scale[...,None])[...,:2])
        self.register_buffer('identity_grid',torch.stack((uu/127.5-1.,vv/127.5-1.),-1))

    def _project(self,xyz:Tensor)->Tensor:
        local=(xyz-self.camera_origin.to(xyz))@self.camera_basis.to(xyz)
        return 127.5+self.focal.to(xyz)*local[...,:2]*torch.tensor([1.,-1.],device=xyz.device,dtype=xyz.dtype)/_safe(-local[...,2:])

    def forward(self,rgb:Tensor,coarse_source_xy:Tensor,world_source_xy:Tensor,source_valid:Tensor)->dict[str,Tensor]:
        rgb=rgb.float() if not rgb.is_floating_point() else rgb
        coarse_source_xy=coarse_source_xy.to(rgb);world_source_xy=world_source_xy.to(rgb)
        offset=torch.cat((coarse_source_xy,torch.zeros_like(coarse_source_xy[:,:1])),-1)
        uv=self._project(self.edge_points_local.to(rgb)[None]+offset[:,None,None])
        tangent=uv[:,:,-1]-uv[:,:,0]
        expected_span=tangent.norm(dim=-1,keepdim=True)
        tangent=tangent/expected_span.clamp_min(1e-6)
        normal=torch.stack((-tangent[...,1],tangent[...,0]),-1)
        center_uv=self._project(torch.cat((coarse_source_xy,torch.ones_like(coarse_source_xy[:,:1])*.776),-1))
        center=uv.mean(-2)
        sign=torch.where((normal*(center_uv[:,None]-center)).sum(-1,keepdim=True)>0,torch.ones_like(expected_span),-torch.ones_like(expected_span))
        normal=normal*sign
        sample_uv=uv[...,None,:]+self.scan.to(rgb)[None,None,None,:,None]*normal[:,:,None,None]
        high,low=rgb.amax(1),rgb.amin(1)
        neutral=((high-low<38.)&(high>65.)&(high<250.)&(rgb[:,2]+11.>rgb[:,0])).to(rgb)
        batch=rgb.shape[0]
        profile=F.grid_sample(neutral[:,None],(sample_uv/127.5-1.).reshape(batch,128,-1,2),align_corners=True,padding_mode='zeros').reshape(batch,4,32,-1)
        before,after=profile[...,:-1],profile[...,1:]
        crossing=(before>=.5)&(after<.5)
        location=self.scan.to(rgb)[:-1]+.25*(before-.5)/(before-after).clamp_min(1e-6)
        chosen=torch.where(crossing,location.abs(),torch.full_like(location,1e6)).argmin(-1)
        displacement=location.gather(-1,chosen[...,None]).squeeze(-1)
        exists=crossing.any(-1)
        point=uv+displacement[...,None]*normal[:,:,None]
        t=((point-center[:,:,None])*tangent[:,:,None]).sum(-1)
        n=((point-center[:,:,None])*normal[:,:,None]).sum(-1)
        weight=exists.to(rgb)
        a=torch.zeros_like(t[...,:1]);b=a
        for _ in range(3):
            count=weight.sum(-1,keepdim=True).clamp_min(1.)
            mt=(weight*t).sum(-1,keepdim=True)/count;mn=(weight*n).sum(-1,keepdim=True)/count
            a=(weight*(t-mt)*(n-mn)).sum(-1,keepdim=True)/(weight*(t-mt).square()).sum(-1,keepdim=True).clamp_min(1e-6)
            b=mn-a*mt
            residual=n-a*t-b;weight=weight*(residual.abs()<1.25).to(rgb)
        count=weight.sum(-1)
        rms=torch.sqrt((weight*residual.square()).sum(-1)/count.clamp_min(1.))
        span=(torch.where(weight>0,t,torch.full_like(t,-512.)).amax(-1)-torch.where(weight>0,t,torch.full_like(t,512.)).amin(-1)).clamp_min(0.)
        line_normal=normal-a*tangent
        line=torch.cat((line_normal,-(line_normal*center).sum(-1,keepdim=True)-b),-1)
        intersection=torch.linalg.cross(line.index_select(1,self.corner_first),line.index_select(1,self.corner_second),dim=-1)
        corners=intersection[...,:2]/_safe(intersection[...,2:])
        edge_valid=(count>=24.)&(span>.70*expected_span.squeeze(-1))&(rms<.45)&(a.squeeze(-1).abs()<.12)&(b.squeeze(-1).abs()<8.5)
        perimeter=corners.index_select(1,self.perimeter_order)
        edges=perimeter.roll(-1,1)-perimeter
        turns=edges[...,0]*edges.roll(-1,1)[...,1]-edges[...,1]*edges.roll(-1,1)[...,0]
        convex=(turns>100.).all(-1,keepdim=True)|(turns<(-100.)).all(-1,keepdim=True)
        source_valid=source_valid.reshape(-1,1).to(torch.bool)
        all_valid=edge_valid.all(-1,keepdim=True)&source_valid&convex&(intersection[...,2].abs().amin(-1,keepdim=True)>.25)&torch.isfinite(corners).all(-1).all(-1,keepdim=True)
        world_corners=self.canonical_corners.to(rgb)[None]*self.half_size.to(rgb)[None,None]+world_source_xy[:,None]
        world_corners=torch.cat((world_corners,torch.ones_like(world_corners[...,:1])*.776),-1)
        nominal_corners=self._project(world_corners)
        nominal_rms=torch.sqrt((corners-nominal_corners).square().sum(-1).mean(-1,keepdim=True))
        using_nominal=all_valid&(nominal_rms<.55)
        apply=all_valid&(~using_nominal)
        safe_corners=torch.where(apply[...,None],corners,nominal_corners)
        observed=safe_corners/127.5-1.
        xy=self.canonical_corners.to(rgb)[None].expand(batch,-1,-1)
        x,y=xy.unbind(-1);u,v=observed.unbind(-1);one=torch.ones_like(x);zero=torch.zeros_like(x)
        rowu=torch.stack((x,y,one,zero,zero,zero,-u*x,-u*y),-1)
        rowv=torch.stack((zero,zero,zero,x,y,one,-v*x,-v*y),-1)
        design=torch.stack((rowu,rowv),-2).reshape(batch,8,8)
        rhs=observed.reshape(batch,8,1)
        coefficients=torch.linalg.solve(design,rhs).squeeze(-1)
        H=torch.cat((coefficients,torch.ones_like(coefficients[:,:1])),-1).reshape(batch,3,3)
        query=(self.nominal_world_xy.to(rgb)[None]-world_source_xy[:,None,None])/self.half_size.to(rgb)[None,None,None]
        query=torch.cat((query,torch.ones_like(query[...,:1])),-1)
        transformed=torch.einsum('bij,bhwj->bhwi',H,query)
        grid=transformed[...,:2]/_safe(transformed[...,2:])
        grid=torch.where(apply[:,None,None],grid,self.identity_grid.to(rgb)[None])
        warped=F.grid_sample(rgb,grid,align_corners=True,padding_mode='zeros')
        warped=torch.where(apply[...,None,None],warped,rgb)
        pixel_valid=(grid.abs().amax(-1)<=1.)&(transformed[...,2].abs()>1e-5)
        return dict(rgb=warped,valid=all_valid,using_nominal=using_nominal,homography_canonical_to_image=H,
                    source_world_xy=world_source_xy,observed_corners_uv=corners,nominal_corners_uv=nominal_corners,
                    corner_nominal_rms_px=nominal_rms,edge_support=count,edge_span_px=span,edge_residual_px=rms,
                    edge_angle_tangent=a.squeeze(-1),edge_displacement_px=b.squeeze(-1),edge_valid=edge_valid,
                    pixel_valid=pixel_valid,source_grid=grid,metric_certified=torch.zeros_like(all_valid))
