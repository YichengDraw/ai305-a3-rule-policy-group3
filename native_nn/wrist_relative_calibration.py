"""Isolated fixed-geometry wrist self-calibration research module.

Only RGB, measured normalized opening and public EEF pose are accepted.  Four
visible pad-face edge segments identify a camera from two orthogonal vanishing
points and the measured metric aperture.  All parameters are constructed from
the published pad/camera CAD.  There is no simulator access, profile selection,
training, private state, task/seed input, or data-dependent Python control flow.

This is a standard Torch tensor-geometry prototype.  It is NOT the restricted
affine/ReLU/GT graph requested by the separate stricter proposal.  ``valid``
means a consistent visible CAD fit, not a guarantee of submillimetre accuracy.
Use an early open, unloaded view and cache the resulting mounting calibration.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .wrist_refine import WristRefiner, _camera_basis, _rotation


def _safe_nonzero(x: Tensor, eps: float = 1e-8) -> Tensor:
    return torch.where(x.abs() > eps, x, torch.where(x < 0, -torch.ones_like(x)*eps, torch.ones_like(x)*eps))


class WristPadCameraReader(nn.Module):
    """Estimate the wrist camera in the EEF frame from the two black pads.

    Inputs RGB [B,3,256,256] in 0..255 and opening [B,1].  Returned camera
    rotation ``camera_from_eef`` uses right/down/forward coordinates.  Camera
    origin is in the EEF frame, focal is in pixels, principal point is 127.5.
    Opening below .60, missing edge segments, inconsistent lines, or estimates
    outside the public camera mounting envelope (plus raster-fit uncertainty)
    yield unknown.  The caller must additionally gate contact/unloaded state.
    """
    def __init__(self):
        super().__init__()
        dtype=torch.float64
        self.register_buffer('rows',torch.arange(102,188))
        self.register_buffer('columns',torch.arange(2,254))
        self.register_buffer('neighborhood',torch.arange(-2,3))
        self.register_buffer('sign',torch.tensor([-1.,1.],dtype=dtype))
        self.register_buffer('nominal_origin',torch.tensor([0.,-.100,.085],dtype=dtype))
        rotation=_camera_basis(dtype).T*torch.tensor([[1.],[-1.],[-1.]],dtype=dtype)
        self.register_buffer('nominal_rotation',rotation)
        self.register_buffer('nominal_focal',torch.tensor(128/math.tan(math.radians(35.)),dtype=dtype))
        self.register_buffer('principal',torch.tensor([127.5,127.5],dtype=dtype))
        self.register_buffer('pad_vertices_yz',torch.tensor([[.002074,.010],[.002074,-.010],[-.031426,-.010]],dtype=dtype))

    def _fit(self, observed: Tensor, admissible: Tensor) -> tuple[Tensor,Tensor,Tensor,Tensor,Tensor]:
        v=self.rows.to(observed)[None,None,:]
        w=admissible.to(observed)
        a=torch.zeros_like(observed[...,:1]);b=a
        for _ in range(3):
            count=w.sum(-1,keepdim=True).clamp_min(1.)
            meanv=(w*v).sum(-1,keepdim=True)/count
            meanu=(w*observed).sum(-1,keepdim=True)/count
            a=(w*(v-meanv)*(observed-meanu)).sum(-1,keepdim=True)/(w*(v-meanv).square()).sum(-1,keepdim=True).clamp_min(1e-6)
            b=meanu-a*meanv
            residual=observed-a*v-b
            w=w*(residual.abs()<.8).to(w)
        count=w.sum(-1,keepdim=True)
        rms=torch.sqrt((w*residual.square()).sum(-1,keepdim=True)/count.clamp_min(1.))
        span=(torch.where(w>0,v,torch.full_like(observed,-512.)).amax(-1,keepdim=True)
              -torch.where(w>0,v,torch.full_like(observed,512.)).amin(-1,keepdim=True)).clamp_min(0.)
        return a,b,count,rms,span

    def forward(self,rgb:Tensor,opening:Tensor)->dict[str,Tensor]:
        # All RGB arithmetic uses float32 unless caller explicitly requests FP64.
        rgb=rgb.float() if not rgb.is_floating_point() else rgb
        opening=opening.reshape(-1,1).to(rgb)
        batch=rgb.shape[0]
        gap=.0053616+.085*opening
        crop=rgb.index_select(-2,self.rows)
        high,low=crop.amax(1),crop.amin(1)
        dark=(high<40.)&((high-low)<10.)
        p2=dark.index_select(-1,self.columns-2);p1=dark.index_select(-1,self.columns-1)
        c0=dark.index_select(-1,self.columns);c1=dark.index_select(-1,self.columns+1)
        transitions=torch.stack((p2&p1&(~c0)&(~c1),(~p2)&(~p1)&c0&c1),1)

        x=.5*gap[:,None]*self.sign.to(rgb)[None,:,None]
        vertices=torch.cat((x[...,None].expand(-1,-1,3,1),self.pad_vertices_yz.to(rgb)[None,None].expand(batch,2,-1,-1)),dim=-1)
        camera=(vertices-self.nominal_origin.to(rgb))@self.nominal_rotation.to(rgb).T
        uv=self.principal.to(rgb)+self.nominal_focal.to(rgb)*camera[...,:2]/camera[...,2:3]
        slope=(uv[:,:,1:,0]-uv[:,:,:-1,0])/(uv[:,:,1:,1]-uv[:,:,:-1,1])
        intercept=uv[:,:,:-1,0]-slope*uv[:,:,:-1,1]
        v=self.rows.to(rgb)[None,None]
        prediction=torch.where(v<uv[:,:,1:2,1],slope[:,:,:1]*v+intercept[:,:,:1],slope[:,:,1:]*v+intercept[:,:,1:])
        edge=self.columns.to(rgb)-.5
        candidates=transitions&((edge[None,None,None]-prediction[...,None]).abs()<20.)
        signed=self.sign.to(rgb)[None,:,None,None]*edge[None,None,None]
        index=torch.where(candidates,signed,torch.full_like(signed,1e6)).argmin(-1)
        base=self.columns[index]
        exists=candidates.any(-1)

        # Integrate the antialiased colour transition over a five-pixel band.
        # A least-squares foreground/background mixture removes quarter-pixel
        # raster coverage bias without assuming wood/background colour.
        sample_columns=(base[...,None]+self.neighborhood[None,None,None]).clamp(0,255)
        pixels=crop[:,None].expand(-1,2,-1,-1,-1).gather(-1,sample_columns[:,:,None].expand(-1,-1,3,-1,-1))
        background=torch.stack((pixels[:,0,:,:,-1],pixels[:,1,:,:,0]),1)
        foreground=torch.stack((pixels[:,0,:,:,0],pixels[:,1,:,:,-1]),1)
        contrast=background-foreground
        norm=contrast.square().sum(2).clamp_min(1.)
        fraction=((pixels-foreground[...,None])*contrast[...,None]).sum(2)/norm[...,None]
        fraction=fraction.clamp(0.,1.)
        mass=torch.stack((1.-fraction[:,0],fraction[:,1]),1).sum(-1)
        observed=base.to(rgb)-2.5+mass
        exists=exists&(norm>400.)

        knee_band=exists&(v>uv[:,:,1:2,1]-14.)&(v<uv[:,:,1:2,1]+14.)
        outward=observed*self.sign.to(rgb)[None,:,None]
        minimum=torch.where(knee_band,outward,torch.full_like(outward,1e6)).amin(-1,keepdim=True)
        knee_support=knee_band&(outward<minimum+.05)
        knee=(knee_support.to(rgb)*v).sum(-1,keepdim=True)/knee_support.sum(-1,keepdim=True).clamp_min(1)
        bands=((v>=knee-20.)&(v<=knee-3.),(v>=knee+3.)&(v<=knee+31.))
        fits=[self._fit(observed,exists&band) for band in bands]
        a,b,count,rms,span=[torch.cat([fit[i] for fit in fits],-1) for i in range(5)]
        lines=torch.stack((torch.ones_like(a),-a,-b),-1)
        homogeneous_vps=torch.linalg.cross(lines[:,0],lines[:,1],dim=-1)
        vanishing=homogeneous_vps[...,:2]/_safe_nonzero(homogeneous_vps[...,2:])
        displaced=vanishing-self.principal.to(rgb)
        focal_squared=-(displaced[:,0]*displaced[:,1]).sum(-1,keepdim=True)
        focal=torch.sqrt(focal_squared.clamp_min(1.))
        directions=torch.cat((displaced/focal[:,None],torch.ones_like(displaced[...,:1])),dim=-1)
        directions=directions/torch.linalg.vector_norm(directions,dim=-1,keepdim=True).clamp_min(1e-6)
        rz=-directions[:,0];ry=directions[:,1]
        rx=torch.linalg.cross(ry,rz,dim=-1)
        rotation=torch.stack((rx,ry,rz),-1)
        homogeneous_knees=torch.linalg.cross(lines[:,:,0],lines[:,:,1],dim=-1)
        knees=homogeneous_knees[...,:2]/_safe_nonzero(homogeneous_knees[...,2:])
        bearings=torch.cat(((knees-self.principal.to(rgb))/focal[:,None],torch.ones_like(knees[...,:1])),dim=-1)
        design=torch.stack((-bearings[:,0],bearings[:,1]),-1)
        difference=rotation[:,:,0]*gap
        normal=design.transpose(1,2)@design
        rhs=(design.transpose(1,2)@difference[...,None]).squeeze(-1)
        determinant=normal[:,0,0]*normal[:,1,1]-normal[:,0,1]*normal[:,1,0]
        depths=torch.stack((normal[:,1,1]*rhs[:,0]-normal[:,0,1]*rhs[:,1],normal[:,0,0]*rhs[:,1]-normal[:,1,0]*rhs[:,0]),-1)/_safe_nonzero(determinant[:,None])
        known_knees=torch.stack((self.sign.to(rgb)[None]*gap*.5,torch.ones_like(knees[:,:,0])*.002074,torch.ones_like(knees[:,:,0])*(-.010)),-1)
        translations=depths[...,None]*bearings-known_knees@rotation.transpose(1,2)
        translation=translations.mean(1)
        origin=-(rotation.transpose(1,2)@translation[...,None]).squeeze(-1)
        closure=(translations[:,0]-translations[:,1]).norm(dim=-1,keepdim=True)
        fovy=2.*torch.atan(128./focal)*180./math.pi
        rotation_delta=rotation@self.nominal_rotation.to(rgb).T
        angle=torch.acos(((rotation_delta.diagonal(dim1=-2,dim2=-1).sum(-1,keepdim=True)-1.)*.5).clamp(-1.,1.))
        delta_origin=origin-self.nominal_origin.to(rgb)
        line_valid=((count>=torch.tensor([12.,20.],device=rgb.device,dtype=rgb.dtype))
                    &(span>=torch.tensor([13.,22.],device=rgb.device,dtype=rgb.dtype))&(rms<.35))
        valid=(line_valid.all(-1).all(-1,keepdim=True)&(opening>.60)&(opening<1.02)
               &(fovy>67.5)&(fovy<72.5)&(angle<.055)&(delta_origin.abs().amax(-1,keepdim=True)<.006)
               &(depths.amin(-1,keepdim=True)>.05)&(closure<.0008)&(focal_squared>0)
               &torch.isfinite(origin).all(-1,keepdim=True)&torch.isfinite(rotation).all(-1).all(-1,keepdim=True))
        fitted_rows=exists&(bands[0]|bands[1])
        nominal_residual=torch.where(fitted_rows,observed-prediction,torch.zeros_like(observed))
        nominal_rms=torch.sqrt(nominal_residual.square().sum((-1,-2),keepdim=False)/fitted_rows.sum((-1,-2)).clamp_min(1))[:,None]
        # Subpixel raster coverage alone must not perturb an already consistent
        # nominal camera. This gate is image evidence, never a profile lookup.
        using_nominal=valid&(nominal_rms<.25)
        apply_estimate=valid&(~using_nominal)
        safe_rotation=torch.where(apply_estimate[...,None],rotation,self.nominal_rotation.to(rgb)[None])
        safe_origin=torch.where(apply_estimate,origin,self.nominal_origin.to(rgb)[None])
        safe_focal=torch.where(apply_estimate,focal,self.nominal_focal.to(rgb).expand_as(focal))
        return dict(valid=valid,camera_from_eef=safe_rotation,camera_origin_eef=safe_origin,focal_px=safe_focal,
                    raw_camera_from_eef=rotation,raw_camera_origin_eef=origin,raw_focal_px=focal,fovy_deg=fovy,
                    mounting_translation_m=delta_origin,mounting_angle_rad=angle,closure_error_m=closure,
                    edge_support=count,edge_span_px=span,edge_residual_px=rms,line_valid=line_valid,
                    vanishing_points_uv=vanishing,knee_points_uv=knees,edge_rows_uv=observed,
                    edge_rows_valid=exists,nominal_reprojection_rms_px=nominal_rms,using_nominal=using_nominal,
                    metric_certified=torch.zeros_like(valid))


class WristPlaneRectifier(nn.Module):
    """Resample an actual wrist image into the nominal camera on a world plane.

    The camera estimate must come from the same mounting, preferably cached
    from an early open view.  The output is correct on ``plane_z`` only; other
    heights retain parallax.  ``valid_pixels`` must guard outside-image regions.
    """
    def __init__(self):
        super().__init__()
        dtype=torch.float64
        rows,columns=torch.meshgrid(torch.arange(256,dtype=dtype),torch.arange(256,dtype=dtype),indexing='ij')
        focal=128./math.tan(math.radians(35.))
        rays=torch.stack(((columns-127.5)/focal,(127.5-rows)/focal,-torch.ones_like(rows)),-1)@_camera_basis(dtype).T
        self.register_buffer('nominal_rays_eef',rays)
        self.register_buffer('nominal_origin_eef',torch.tensor([0.,-.100,.085],dtype=dtype))

    def forward(self,rgb:Tensor,eef:Tensor,plane_z:Tensor,camera_from_eef:Tensor,camera_origin_eef:Tensor,focal_px:Tensor)->dict[str,Tensor]:
        rgb=rgb.to(eef)
        rotation=_rotation(eef[:,3:])
        world_origin=eef[:,:3]+torch.einsum('bij,j->bi',rotation,self.nominal_origin_eef.to(eef))
        world_direction=torch.einsum('bij,hwj->bhwi',rotation,self.nominal_rays_eef.to(eef))
        ray_scale=(plane_z.reshape(-1,1,1)-world_origin[:,2:3,None])/_safe_nonzero(world_direction[...,2])
        local_point=self.nominal_origin_eef.to(eef)[None,None,None]+self.nominal_rays_eef.to(eef)[None]*ray_scale[...,None]
        camera_point=torch.einsum('bij,bhwj->bhwi',camera_from_eef.to(eef),local_point-camera_origin_eef[:,None,None].to(eef))
        pixel=127.5+focal_px[:,None,None].to(eef)*camera_point[...,:2]/_safe_nonzero(camera_point[...,2:])
        valid=(ray_scale>0)&(camera_point[...,2]>.01)&(pixel.amin(-1)>=0)&(pixel.amax(-1)<=255)
        grid=pixel/127.5-1.
        output=F.grid_sample(rgb,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
        return dict(rgb=output,valid_pixels=valid,source_uv=pixel)


class WristRelativeSourceReader(nn.Module):
    """Localize both source axes after cached pad-camera rectification.

    A strong negative-X rim supplies X. Nine fixed Y hypotheses cover the
    public coarse-estimate neighbourhood; each uses a narrow 9-mm association
    band, avoiding the unrelated edges mixed by one large association window.
    Comparable hypotheses at different physical Y positions cause unknown.
    No candidate index, profile, seed, private source pose or occupancy enters
    the decision.  All outputs remain a research prototype until loop-tested.
    """
    def __init__(self):
        super().__init__()
        self.rectifier=WristPlaneRectifier()
        self.anchor=WristRefiner('source',association_m=.065,min_support=8)
        self.candidate=WristRefiner('source',association_m=.009,min_support=8)
        self.register_buffer('offsets',torch.linspace(-.060,.060,9))
        self.register_buffer('source_half',torch.tensor([.1186,.101083333333]))

    def forward(self,rgb:Tensor,eef:Tensor,coarse_xy:Tensor,camera_from_eef:Tensor,
                camera_origin_eef:Tensor,focal_px:Tensor,calibration_valid:Tensor)->dict[str,Tensor]:
        rectified=self.rectifier(rgb,eef,eef[:,:1]*0+.776,camera_from_eef,camera_origin_eef,focal_px)
        batch=eef.shape[0];half=self.source_half.to(eef)[None].expand(batch,-1)
        anchor=self.anchor(rectified['rgb'],eef,coarse_xy,half,eef[:,:1]*0+.776,eef[:,:1]*0)
        x=anchor['raw_xy'][:,:1]
        xgood=(anchor['side_valid'][:,:1]&(anchor['side_support'][:,:1]>=8.)
               &(anchor['side_span_m'][:,:1]>.060)&(anchor['side_residual_m'][:,:1]<.001)
               &(anchor['side_angle_delta_rad'][:,:1].abs()<.020)&((x-coarse_xy[:,:1]).abs()<.070)
               &anchor['near_source_view']&calibration_valid)
        centers=torch.stack((x.expand(-1,9),coarse_xy[:,1:2]+self.offsets.to(eef)[None]),-1)
        many_rgb=rectified['rgb'][:,None].expand(-1,9,-1,-1,-1).reshape(-1,3,256,256)
        many_eef=eef[:,None].expand(-1,9,-1).reshape(-1,7)
        many_half=half[:,None].expand(-1,9,-1).reshape(-1,2)
        fit=self.candidate(many_rgb,many_eef,centers.reshape(-1,2),many_half,many_eef[:,:1]*0+.776,many_eef[:,:1]*0)
        support=fit['side_support'].reshape(batch,9,4)
        spans=fit['side_span_m'].reshape(batch,9,4)
        residuals=fit['side_residual_m'].reshape(batch,9,4)
        angles=fit['side_angle_delta_rad'].reshape(batch,9,4)
        side_good=(fit['side_valid'].reshape(batch,9,4)&(support>=8.)&(spans>.050)
                   &(residuals<.001)&(angles.abs()<.020))
        # The near negative-Y outer rim has the known top-plane silhouette.
        # Far-wall-only votes do not certify source Y because lower visible
        # silhouettes may produce a biased ray-plane intersection.
        ygood=side_good[:,:,2]&fit['near_source_view'].reshape(batch,9)
        score=(support[:,:,2]*spans[:,:,2]/(1.+(residuals[:,:,2]/.0005).square()))*ygood.to(eef)
        raw_xy=fit['raw_xy'].reshape(batch,9,2)
        best=score.argmax(-1)
        selected=raw_xy.gather(1,best[:,None,None].expand(-1,1,2)).squeeze(1)
        best_score=score.gather(1,best[:,None])
        alternative=(raw_xy[:,:,1]-selected[:,1:2]).abs()>.005
        alternative_score=torch.where(alternative,score,torch.zeros_like(score)).amax(-1,keepdim=True)
        yvalid=(best_score>.35)&(alternative_score<.65*best_score)&xgood
        yvalid=yvalid&((selected[:,1:2]-coarse_xy[:,1:2]).abs()<.070)
        axis_valid=torch.cat((xgood,yvalid),-1)
        estimate=torch.cat((x,selected[:,1:2]),-1)
        safe_xy=torch.where(axis_valid,estimate,coarse_xy)
        return dict(xy=safe_xy,raw_xy=estimate,axis_valid=axis_valid,valid=axis_valid.any(-1,keepdim=True),
                    full_valid=axis_valid.all(-1,keepdim=True),candidate_xy=raw_xy,candidate_score=score,
                    candidate_support=support,candidate_span_m=spans,candidate_residual_m=residuals,
                    candidate_side_valid=side_good,candidate_angle_rad=angles,
                    selected_index=best,selected_score=best_score,alternative_score=alternative_score,
                    source_x_support=anchor['side_support'][:,:1],source_x_span_m=anchor['side_span_m'][:,:1],
                    metric_certified=torch.zeros_like(yvalid))


class WristCameraAdapter(nn.Module):
    """Adapt a calibrated wrist view to existing nominal-camera 3-D readers.

    The image changes only in focal scale. A computed ``virtual_eef`` carries
    the actual camera extrinsics through the old nominal camera mounting.
    Therefore all 3-D query heights are valid simultaneously: this avoids the
    plane-warp parallax in source volumes, column endpoints and lean templates.
    ``virtual_eef`` is a derived camera coordinate carrier, never a measured
    robot pose and never a control target. The caller must keep the real EEF
    for control, safety and public observation reporting.
    """
    def __init__(self):
        super().__init__()
        dtype=torch.float64
        basis=_camera_basis(dtype)
        self.register_buffer('nominal_basis',basis)
        self.register_buffer('nominal_camera_from_eef',basis.T*torch.tensor([[1.],[-1.],[-1.]],dtype=dtype))
        self.register_buffer('nominal_origin',torch.tensor([0.,-.100,.085],dtype=dtype))
        self.register_buffer('nominal_focal',torch.tensor(128./math.tan(math.radians(35.)),dtype=dtype))
        self.register_buffer('camera_axis_sign',torch.tensor([1.,-1.,-1.],dtype=dtype))
        v,u=torch.meshgrid(torch.arange(256,dtype=dtype),torch.arange(256,dtype=dtype),indexing='ij')
        self.register_buffer('unit_grid',torch.stack((u/127.5-1.,v/127.5-1.),-1))

    def forward(self,rgb:Tensor,eef:Tensor,camera_from_eef:Tensor,camera_origin_eef:Tensor,focal_px:Tensor)->dict[str,Tensor]:
        rgb=rgb.to(eef)
        camera_from_eef=camera_from_eef.to(eef);camera_origin_eef=camera_origin_eef.to(eef);focal_px=focal_px.to(eef)
        actual_basis=camera_from_eef.transpose(1,2)*self.camera_axis_sign.to(eef)[None,None]
        delta_rotation=actual_basis@self.nominal_basis.to(eef).T
        real_rotation=_rotation(eef[:,3:])
        virtual_rotation=real_rotation@delta_rotation
        camera_origin=eef[:,:3]+torch.einsum('bij,bj->bi',real_rotation,camera_origin_eef)
        virtual_position=camera_origin-torch.einsum('bij,j->bi',virtual_rotation,self.nominal_origin.to(eef))
        # The mounting adjustment is close to identity, so this quaternion
        # branch is uniformly nonsingular over the public camera envelope.
        dw=.5*(1.+delta_rotation.diagonal(dim1=-2,dim2=-1).sum(-1,keepdim=True)).clamp_min(1e-6).sqrt()
        dv=torch.stack((delta_rotation[:,2,1]-delta_rotation[:,1,2],
                        delta_rotation[:,0,2]-delta_rotation[:,2,0],
                        delta_rotation[:,1,0]-delta_rotation[:,0,1]),-1)/(4.*dw)
        realq=eef[:,3:]/eef[:,3:].norm(dim=-1,keepdim=True).clamp_min(1e-9)
        w=realq[:,:1]*dw-(realq[:,1:]*dv).sum(-1,keepdim=True)
        xyz=realq[:,:1]*dv+dw*realq[:,1:]+torch.linalg.cross(realq[:,1:],dv,dim=-1)
        virtual=torch.cat((virtual_position,w,xyz),-1)
        scale=focal_px/self.nominal_focal.to(eef)
        grid=self.unit_grid.to(eef)[None]*scale[:,None,None]
        nominal=((camera_origin_eef-self.nominal_origin.to(eef)).abs().amax(-1,keepdim=True)<1e-7)
        nominal=nominal&((camera_from_eef-self.nominal_camera_from_eef.to(eef)).abs().amax((-1,-2),keepdim=False)[:,None]<1e-7)&((scale-1.).abs()<1e-7)
        image=F.grid_sample(rgb,grid,align_corners=True,padding_mode='zeros')
        image=torch.where(nominal[...,None,None],rgb,image)
        virtual=torch.where(nominal,eef,virtual)
        return dict(rgb=image,virtual_eef=virtual,camera_world_origin=camera_origin,
                    focal_ratio=scale,pixel_valid=(grid.abs().amax(-1)<=1.),using_nominal=nominal)
