"""Public-CAD front camera calibration from the source outer silhouette.

Four outer source edges have known, different heights: the two far sides are
top edges at .776 m; the two near sides are bottom edges at .750 m. Seven camera
parameters are fitted by six fixed Gauss-Newton tensor layers, with a mounting
prior derived from the public randomization envelope. This is image-conditioned
geometric inference with fixed weights, not training or private-state access.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor
from torch.nn import functional as F
from .front_planar_calibration import FrontSourcePlaneRectifier, _safe


def _skew(v:Tensor)->Tensor:
    x,y,z=v.unbind(-1);zero=torch.zeros_like(x)
    return torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(-1,3,3)


def _exp_rotation(v:Tensor)->Tensor:
    theta2=v.square().sum(-1,keepdim=True);theta=theta2.clamp_min(1e-20).sqrt()
    a=torch.where(theta2>1e-8,theta.sin()/theta,1.-theta2/6.)
    b=torch.where(theta2>1e-8,(1.-theta.cos())/theta2.clamp_min(1e-20),.5-theta2/24.)
    skew=_skew(v);eye=torch.eye(3,device=v.device,dtype=v.dtype)[None]
    return eye+a[...,None]*skew+b[...,None]*(skew@skew)


def _log_rotation(r:Tensor)->Tensor:
    cosine=((r.diagonal(dim1=-2,dim2=-1).sum(-1,keepdim=True)-1.)*.5).clamp(-1.,1.)
    theta=cosine.acos();sine=theta.sin()
    scale=torch.where(theta.abs()>.0001,theta/sine.clamp_min(1e-8),1.+theta.square()/6.)
    vector=.5*torch.stack((r[:,2,1]-r[:,1,2],r[:,0,2]-r[:,2,0],r[:,1,0]-r[:,0,1]),-1)
    return vector*scale


class FrontSourceCameraRectifier(FrontSourcePlaneRectifier):
    """Front RGB + its coarse source XY + independent wrist source XY.

    No profile/seed/GT input is accepted. ``valid`` requires four long distinct
    outer edges, a small final reprojection error, and a plausible camera.
    A nominal fit below .55 px is kept unchanged, so raster noise alone does
    not perturb a camera already consistent with the published calibration.
    This remains a standard Torch geometry prototype, not strict lowering.
    """
    def __init__(self):
        super().__init__()
        dtype=torch.float64
        half=torch.tensor([.1186+.006,.101083333333+.006],dtype=dtype)
        points=[];endpoints=[]
        along=torch.linspace(-.85,.85,32,dtype=dtype)
        for axis,side in ((0,-1.),(0,1.),(1,-1.),(1,1.)):
            p=torch.zeros(32,3,dtype=dtype)
            p[:,axis]=side*half[axis];p[:,1-axis]=along*half[1-axis]
            p[:,2]=.750 if (axis==0 and side>0) or (axis==1 and side<0) else .776
            points.append(p);endpoints.append(p[[0,-1]])
        self.edge_points_local=torch.stack(points)
        self.scan=torch.arange(-14.,14.001,.25,dtype=dtype)
        self.register_buffer('endpoints_local',torch.stack(endpoints))
        self.register_buffer('color_scan',torch.linspace(-1.5,1.5,13,dtype=dtype))
        quadrature=torch.ones(13,dtype=dtype);quadrature[[0,-1]]=.5
        self.register_buffer('quadrature_weights',quadrature)
        self.register_buffer('camera_nominal_rotation',self.camera_basis.T*torch.tensor([[1.],[-1.],[-1.]],dtype=dtype))
        self.register_buffer('parameter_scales',torch.tensor([.009,.009,.009,.035,.035,.035,.05],dtype=dtype))
        self.register_buffer('normal_prior',torch.eye(7,dtype=dtype)*.2)

    def _outer_lines(self,rgb:Tensor,coarse_xy:Tensor)->dict[str,Tensor]:
        offset=torch.cat((coarse_xy,torch.zeros_like(coarse_xy[:,:1])),-1)
        uv=self._project(self.edge_points_local.to(rgb)[None]+offset[:,None,None])
        tangent=uv[:,:,-1]-uv[:,:,0];expected_span=tangent.norm(dim=-1,keepdim=True)
        tangent=tangent/expected_span.clamp_min(1e-6)
        normal=torch.stack((-tangent[...,1],tangent[...,0]),-1)
        center=uv.mean(-2)
        midpoint=self._project(torch.cat((coarse_xy,torch.ones_like(coarse_xy[:,:1])*.763),-1))
        normal=normal*torch.where((normal*(midpoint[:,None]-center)).sum(-1,keepdim=True)>0,torch.ones_like(expected_span),-torch.ones_like(expected_span))
        sample_uv=uv[...,None,:]+self.scan.to(rgb)[None,None,None,:,None]*normal[:,:,None,None]
        high,low=rgb.amax(1),rgb.amin(1)
        # Dark outer side faces are still grey; the old >65 brightness gate
        # erased the entire near X wall and incorrectly selected its top edge.
        neutral=((high-low<38.)&(high>25.)&(high<250.)&(rgb[:,2]+11.>rgb[:,0])).to(rgb)
        batch=rgb.shape[0]
        profile=F.grid_sample(neutral[:,None],(sample_uv/127.5-1.).reshape(batch,128,-1,2),align_corners=True,padding_mode='zeros').reshape(batch,4,32,-1)
        before,after=profile[...,:-1],profile[...,1:]
        crossing=(before<.5)&(after>=.5)
        location=self.scan.to(rgb)[:-1]+.25*(.5-before)/(after-before).clamp_min(1e-6)
        chosen=torch.where(crossing,location.abs(),torch.full_like(location,1e6)).argmin(-1)
        displacement=location.gather(-1,chosen[...,None]).squeeze(-1)
        exists=crossing.any(-1)
        # Antialias-aware colour mixture removes the neutral-mask threshold's
        # systematic inward shift, especially on dark faces against wood.
        color_uv=uv[...,None,:]+(displacement[...,None]+self.color_scan.to(rgb)[None,None,None])[...,None]*normal[:,:,None,None]
        color=F.grid_sample(rgb,(color_uv/127.5-1.).reshape(batch,128,13,2),align_corners=True,padding_mode='zeros').reshape(batch,3,4,32,13)
        background=color[...,:1];foreground=color[...,-1:];contrast=foreground-background
        norm=contrast.square().sum(1).clamp_min(1.)
        alpha=((color-background)*contrast).sum(1)/norm
        alpha=alpha.clamp(0.,1.)
        shift=-1.5+.25*((1.-alpha)*self.quadrature_weights.to(rgb)).sum(-1)
        displacement=displacement+shift
        exists=exists&(norm.squeeze(-1)>100.)
        points=uv+displacement[...,None]*normal[:,:,None]
        t=((points-center[:,:,None])*tangent[:,:,None]).sum(-1)
        n=((points-center[:,:,None])*normal[:,:,None]).sum(-1)
        weight=exists.to(rgb);a=torch.zeros_like(t[...,:1]);b=a
        for _ in range(3):
            count=weight.sum(-1,keepdim=True).clamp_min(1.)
            mt=(weight*t).sum(-1,keepdim=True)/count;mn=(weight*n).sum(-1,keepdim=True)/count
            a=(weight*(t-mt)*(n-mn)).sum(-1,keepdim=True)/(weight*(t-mt).square()).sum(-1,keepdim=True).clamp_min(1e-6)
            b=mn-a*mt;residual=n-a*t-b
            weight=weight*(residual.abs()<1.25).to(rgb)
        count=weight.sum(-1)
        rms=torch.sqrt((weight*residual.square()).sum(-1)/count.clamp_min(1.))
        span=(torch.where(weight>0,t,torch.full_like(t,-512.)).amax(-1)-torch.where(weight>0,t,torch.full_like(t,512.)).amin(-1)).clamp_min(0.)
        line_normal=normal-a*tangent
        line=torch.cat((line_normal,-(line_normal*center).sum(-1,keepdim=True)-b),-1)
        line=line/line[...,:2].norm(dim=-1,keepdim=True).clamp_min(1e-6)
        valid=(count>=24.)&(span>.70*expected_span.squeeze(-1))&(rms<.35)&(a.squeeze(-1).abs()<.12)&(b.squeeze(-1).abs()<13.5)
        return dict(lines=line,edge_valid=valid,edge_support=count,edge_span_px=span,edge_residual_px=rms,edge_angle_tangent=a.squeeze(-1),edge_displacement_px=b.squeeze(-1))

    def _fit_camera(self,lines:Tensor,world_source_xy:Tensor)->dict[str,Tensor]:
        # FP64 only for the small 8x7 inverse-projection layers. RGB/grid
        # arithmetic remains FP32. This avoids numerical rank noise.
        lines=lines.double();world_source_xy=world_source_xy.double()
        batch=lines.shape[0]
        nominal_rotation=self.camera_nominal_rotation.to(lines)
        nominal_origin=self.camera_origin.to(lines)
        rotation=nominal_rotation[None].expand(batch,-1,-1)
        origin=nominal_origin[None].expand(batch,-1)
        focal=self.focal.to(lines).expand(batch,1)
        offset=torch.cat((world_source_xy,torch.zeros_like(world_source_xy[:,:1])),-1)
        points=(self.endpoints_local.to(lines)[None]+offset[:,None,None]).reshape(batch,8,3)
        repeated=lines[:,:,None].expand(-1,-1,2,-1).reshape(batch,8,3)
        scale=self.parameter_scales.to(lines)
        nominal_residual=torch.zeros(batch,8,device=lines.device,dtype=lines.dtype)
        for iteration in range(6):
            camera=torch.einsum('bij,bpj->bpi',rotation,points-origin[:,None])
            depth=camera[...,2:3].clamp_min(.1)
            pixel=127.5+focal[:,None]*camera[...,:2]/depth
            residual=(pixel*repeated[...,:2]).sum(-1)+repeated[...,2]
            if iteration==0:nominal_residual=residual
            gradxy=repeated[...,:2]*focal[:,None]/depth
            gradz=-focal[:,None]*(repeated[...,:2]*camera[...,:2]).sum(-1,keepdim=True)/depth.square()
            gradient=torch.cat((gradxy,gradz),-1)
            jac_origin=-gradient@rotation
            jac_rotation=torch.linalg.cross(camera,gradient,dim=-1)
            jac_focal=((pixel-127.5)*repeated[...,:2]).sum(-1,keepdim=True)
            jacobian=torch.cat((jac_origin,jac_rotation,jac_focal),-1)*scale
            prior=torch.cat((origin-nominal_origin,_log_rotation(rotation@nominal_rotation.T),torch.log(focal/self.focal.to(lines))),-1)/scale
            prior_matrix=self.normal_prior.to(lines)[None]
            normal=jacobian.transpose(1,2)@jacobian+prior_matrix
            rhs=-(jacobian.transpose(1,2)@residual[...,None])-(prior_matrix@prior[...,None])
            delta=torch.linalg.solve(normal,rhs).squeeze(-1).clamp(-1.,1.)*scale
            origin=origin+delta[:,:3]
            rotation=_exp_rotation(delta[:,3:6])@rotation
            focal=focal*delta[:,6:].exp()
        camera=torch.einsum('bij,bpj->bpi',rotation,points-origin[:,None])
        pixel=127.5+focal[:,None]*camera[...,:2]/camera[...,2:3].clamp_min(.1)
        residual=(pixel*repeated[...,:2]).sum(-1)+repeated[...,2]
        rotation_vector=_log_rotation(rotation@nominal_rotation.T)
        fovy=2.*torch.atan(128./focal)*180./math.pi
        valid=(residual.square().mean(-1,keepdim=True).sqrt()<.45)&(residual.abs().amax(-1,keepdim=True)<.9)
        valid=valid&((origin-nominal_origin).abs().amax(-1,keepdim=True)<.015)&(rotation_vector.abs().amax(-1,keepdim=True)<.055)&(fovy>45.)&(fovy<51.)
        valid=valid&torch.isfinite(origin).all(-1,keepdim=True)&torch.isfinite(rotation).all(-1).all(-1,keepdim=True)
        return dict(camera_origin_world=origin,camera_from_world=rotation,focal_px=focal,fovy_deg=fovy,
                    mounting_translation_m=origin-nominal_origin,mounting_rotation_vector=rotation_vector,
                    reprojection_residual_px=residual,nominal_reprojection_rms_px=nominal_residual.square().mean(-1,keepdim=True).sqrt(),camera_fit_valid=valid)

    def forward(self,rgb:Tensor,coarse_source_xy:Tensor,world_source_xy:Tensor,source_valid:Tensor)->dict[str,Tensor]:
        rgb=rgb.float() if not rgb.is_floating_point() else rgb
        edges=self._outer_lines(rgb,coarse_source_xy.to(rgb))
        estimate=self._fit_camera(edges['lines'],world_source_xy)
        valid=edges['edge_valid'].all(-1,keepdim=True)&estimate['camera_fit_valid']&source_valid.reshape(-1,1).bool()
        using_nominal=valid&(estimate['nominal_reprojection_rms_px']<.55)
        apply=valid&(~using_nominal)
        rotation=torch.where(apply[...,None],estimate['camera_from_world'],self.camera_nominal_rotation[None]).to(rgb)
        origin=torch.where(apply,estimate['camera_origin_world'],self.camera_origin[None]).to(rgb)
        focal=torch.where(apply,estimate['focal_px'],self.focal.expand_as(estimate['focal_px'])).to(rgb)
        world=torch.cat((self.nominal_world_xy.to(rgb),torch.ones_like(self.nominal_world_xy.to(rgb)[...,:1])*.776),-1)
        camera=torch.einsum('bij,bhwj->bhwi',rotation,world[None]-origin[:,None,None])
        grid=focal[:,None,None]*camera[...,:2]/camera[...,2:3].clamp_min(.1)/127.5
        grid=torch.where(apply[:,None,None],grid,self.identity_grid.to(rgb)[None])
        warped=F.grid_sample(rgb,grid,align_corners=True,padding_mode='zeros')
        warped=torch.where(apply[...,None,None],warped,rgb)
        pixel_valid=(grid.abs().amax(-1)<=1.)&(camera[...,2]>.1)
        translation=rotation[:,:,2]*.776-(rotation@origin[...,None]).squeeze(-1)
        H=torch.stack((rotation[:,:,0],rotation[:,:,1],translation),-1)
        multiplier=torch.cat((focal/127.5,focal/127.5,torch.ones_like(focal)),-1)
        H=H*multiplier[...,None]
        result=dict(rgb=warped,valid=valid,using_nominal=using_nominal,source_world_xy=world_source_xy,
                    pixel_valid=pixel_valid,source_grid=grid,homography_worldplane_to_image=H,metric_certified=torch.zeros_like(valid))
        result.update(edges);result.update(estimate)
        return result
