"""Isolated RGB candidate: newly raised material beside a planned packet.

Public fixed-camera RGB, public EEF poses and the selected public geometry only.
The caller caches one front frame at the start of closing. Both images must be
in the same fixed/rectified camera coordinates. Positive evidence is a guard;
absence of evidence is not a count or a certificate that the grasp is clean.
"""
from __future__ import annotations
import itertools
import math
import torch
from torch import Tensor,nn
from torch.nn import functional as F


def _rotation(q:Tensor)->Tensor:
    q=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(-1,3,3)


class HeldPacketSideGuard(nn.Module):
    """Two-view temporal color evidence outside a public 50-mm packet hull.

Inputs: RGB [B,3,256,256] intensities 0..255; source_group_center [B,3],
count [B,1], measured eef_before/after [B,7] xyz,wxyz, geometry_valid [B,1].
The geometry flag must be supplied by the public camera/scene calibration.
No task, seed, object identity, contact ground truth or learned parameter exists.
"""
    def __init__(self):
        super().__init__()
        origin=torch.tensor([.50,-.18,1.25])
        back=origin-torch.tensor([.15,.23,.77]);back=back/back.norm()
        right=torch.linalg.cross(torch.tensor([0.,0.,1.]),back);right=right/right.norm()
        basis=torch.stack((right,torch.linalg.cross(back,right),back),-1)
        self.register_buffer('camera_origin',origin)
        self.register_buffer('camera_basis',basis)
        self.register_buffer('focal',torch.tensor(128/math.tan(math.radians(24.))))
        # Dimensions: side, outward x, normalized y, height in raised packet.
        grid=torch.tensor(list(itertools.product((-1.,1.),torch.linspace(.031,.080,15).tolist(),
                            torch.linspace(-1.,1.,17).tolist(),(-.003,.002,.006,.010))))
        self.register_buffer('query_local',grid)
        corners=torch.tensor(list(itertools.product((-1.,1.),repeat=3)))
        self.register_buffer('box_corners',corners)
        palette=torch.tensor([[.90,.62,.12],[1.,.78,.20],[.88,.50,.04],
                               [.38,.18,.08],[.40,.60,.20],[.78,.30,.38]])
        palette=palette/palette.sum(-1,keepdim=True)
        self.register_buffer('palette_kernel',torch.cat([torch.eye(3)-p[:,None] for p in palette]).reshape(18,3,1,1))

    def _project(self,xyz:Tensor)->Tensor:
        local=(xyz-self.camera_origin.to(xyz))@self.camera_basis.to(xyz)
        return 127.5+self.focal.to(xyz)*local[...,:2]*local.new_tensor([1.,-1.])/(-local[...,2:]).clamp_min(.05)

    def _features(self,rgb:Tensor)->Tensor:
        high,low=rgb.amax(1,keepdim=True),rgb.amin(1,keepdim=True)
        residual=F.conv2d(rgb,self.palette_kernel.to(rgb)).reshape(rgb.shape[0],6,3,rgb.shape[2],rgb.shape[3])
        cookie=(residual.square().sum(2)<(.075*rgb.sum(1,keepdim=True)).square()).any(1,keepdim=True)
        cookie=cookie&(194.5*high-255.*low>0)&(high>35.)
        bright=(high>60.)
        neutral=((high-low<38.)&(high>65.)&(high<250.)&(rgb[:,2:3]+11.>rgb[:,:1]))
        return torch.cat((cookie.to(rgb),bright.to(rgb),neutral.to(rgb),rgb/255.),1)

    def forward(self,front_before:Tensor,front_after:Tensor,source_group_center:Tensor,
                count:Tensor,eef_before:Tensor,eef_after:Tensor,geometry_valid:Tensor)->dict[str,Tensor]:
        before=front_before.float();after=front_after.float();batch=before.shape[0]
        center=source_group_center+(eef_after[:,:3]-eef_before[:,:3])
        half_y=count*(.019/6)+.006
        query=self.query_local.to(before)
        offset=torch.stack((query[:,0]*query[:,1],query[:,2],query[:,3]),-1)[None].expand(batch,-1,-1)
        scale=torch.cat((torch.ones_like(count),half_y,torch.ones_like(count)),-1)
        xyz=center[:,None]+offset*scale[:,None]
        uv=self._project(xyz)
        grid=(uv/127.5-1.)[:,None]
        before_features=self._features(before);after_features=self._features(after)
        previous=F.grid_sample(before_features,grid,align_corners=True).squeeze(2).transpose(1,2)
        current=F.grid_sample(after_features,grid,align_corners=True).squeeze(2).transpose(1,2)
        # Exclude the entire projected expected-packet bounding rectangle,
        # including a two-pixel margin. This is deliberately conservative.
        packet_half=torch.cat((torch.ones_like(count)*.028,count*(.019/6)+.004,
                               torch.ones_like(count)*.0145),-1)
        corners=center[:,None]+self.box_corners.to(before)[None]*packet_half[:,None]
        packet_uv=self._project(corners)
        lower=packet_uv.amin(1)[:,None]-2.;upper=packet_uv.amax(1)[:,None]+2.
        expected_image=((uv>=lower)&(uv<=upper)).all(-1)
        onscreen=((uv>1.)&(uv<254.)).all(-1)
        # A dark gripper uncovering stationary material is unknown, not new
        # cookie evidence. Existing-cookie pixels similarly cannot support it.
        baseline_visible=(previous[...,0]<.15)&(previous[...,1]>.85)
        present=(current[...,0]>.65)&(current[...,1]>.85)
        change=(current[...,3:]-previous[...,3:]).abs().amax(-1)>.075
        eligible=baseline_visible&onscreen&~expected_image
        appearance=eligible&present&change
        # A lifted side cookie can have the same-colored source row or the
        # hand behind it in the reference frame. Seek a paired vacancy at its
        # old world location: previously cookie, now visible neutral floor.
        # Dark/hand-occluded lower pixels cannot establish this evidence.
        shift=eef_after[:,:3]-eef_before[:,:3]
        lower_xyz=xyz-shift[:,None]
        lower_uv=self._project(lower_xyz);lower_grid=(lower_uv/127.5-1.)[:,None]
        prior_low=F.grid_sample(before_features,lower_grid,align_corners=True).squeeze(2).transpose(1,2)
        now_low=F.grid_sample(after_features,lower_grid,align_corners=True).squeeze(2).transpose(1,2)
        original_half=torch.cat((torch.ones_like(count)*.028,
                count*(.019/6)+(count-1).clamp_min(0)*.00125+.004,
                torch.ones_like(count)*.0145),-1)
        original_uv=self._project(source_group_center[:,None]+self.box_corners.to(before)[None]*original_half[:,None])
        original_lower=original_uv.amin(1)[:,None]-2.;original_upper=original_uv.amax(1)[:,None]+2.
        original_packet=((lower_uv>=original_lower)&(lower_uv<=original_upper)).all(-1)
        lower_onscreen=((lower_uv>1.)&(lower_uv<254.)).all(-1)
        vacancy=(prior_low[...,0]>.65)&(now_low[...,0]<.15)&(now_low[...,2]>.65)
        paired=vacancy&present&onscreen&lower_onscreen&~expected_image&~original_packet
        evidence=appearance|paired
        eligible=eligible|(vacancy&onscreen&lower_onscreen&~expected_image&~original_packet)
        shape=(batch,2,15,17,4)
        visible=eligible.to(before).reshape(shape)
        new=evidence.to(before).reshape(shape)
        support=new.sum((2,3,4));visible_support=visible.sum((2,3,4))
        # Support is accompanied by nontrivial horizontal and longitudinal
        # span, preventing an isolated antialiased or compression pixel vote.
        x_hits=(new.sum((3,4))>1).to(before)
        y_hits=(new.sum((2,4))>1).to(before)
        x_count=x_hits.sum(-1);y_count=y_hits.sum(-1)
        side_strong=(support>=12)&(x_count>=3)&(y_count>=3)&(visible_support>=24)
        q0=eef_before[:,3:]/eef_before[:,3:].norm(dim=-1,keepdim=True).clamp_min(1e-8)
        q1=eef_after[:,3:]/eef_after[:,3:].norm(dim=-1,keepdim=True).clamp_min(1e-8)
        angle=2*torch.acos((q0*q1).sum(-1,keepdim=True).abs().clamp(0,1))
        inspect=(geometry_valid>.5)&(shift[:,2:3]>=.010)&(shift[:,2:3]<=.10)
        inspect=inspect&(shift[:,:2].norm(dim=-1,keepdim=True)<.004)&(angle<.06)&(count>.5)
        side_extra=side_strong&inspect
        return {'extra_evidence':side_extra.any(-1,keepdim=True).to(before),
                'inspectable':inspect.to(before),'side_extra':side_extra.to(before),
                'side_new_support':support,'side_visible_support':visible_support,
                'side_appearance_support':appearance.to(before).reshape(shape).sum((2,3,4)),
                'side_paired_vacancy_support':paired.to(before).reshape(shape).sum((2,3,4)),
                'side_x_support':x_count,'side_y_support':y_count,
                'side_unknown':((visible_support<24)|~inspect).to(before),
                'lift_m':shift[:,2:3],'horizontal_motion_m':shift[:,:2].norm(dim=-1,keepdim=True),
                'rotation_change_rad':angle,'query_uv':uv,
                'new_material_samples':new.reshape(batch,2,-1),
                'eligible_samples':visible.reshape(batch,2,-1)}


class HeldPacketMotionGuard(HeldPacketSideGuard):
    """Full-lift research candidate using rigid motion of public color patches.

    Frame0/1/2 must span two measured upward translations of at least 12 mm;
    source_group_center0 is the selected packet center at frame0. The caller
    derives it from its cached public selection plus measured EEF translation.
    A material point must match both earlier images at the EEF motion while
    matching less well at a fixed image coordinate. No extra flag is a clean
    grasp certificate. This candidate has no controller integration.
    """
    def __init__(self):
        super().__init__()
        # A cookie may be observed through any vertical part of its 25 mm body.
        grid=torch.tensor(list(itertools.product((-1.,1.),torch.linspace(.031,.080,15).tolist(),
                            torch.linspace(-1.,1.,17).tolist(),(-.010,-.003,.004,.010))))
        self.register_buffer('motion_query_local',grid)
        patch=torch.tensor(list(itertools.product((-1.,0.,1.),repeat=2)))
        self.register_buffer('patch_pixel_offsets',patch)

    def _patch(self,features:Tensor,uv:Tensor,origin:Tensor)->Tensor:
        points=uv[:,:,None]-origin[:,None,None]+self.patch_pixel_offsets.to(features)[None,None]
        dims=features.new_tensor([features.shape[-1]-1.,features.shape[-2]-1.])
        grid=points/dims*2.-1.
        return F.grid_sample(features,grid,align_corners=True).permute(0,2,3,1)

    def forward(self,front0:Tensor,front1:Tensor,front2:Tensor,source_group_center0:Tensor,
                count:Tensor,eef0:Tensor,eef1:Tensor,eef2:Tensor,geometry_valid:Tensor)->dict[str,Tensor]:
        origin=torch.zeros_like(eef0[:,:2])
        return self._forward_impl(front0,front1,front2,source_group_center0,count,eef0,eef1,eef2,geometry_valid,origin,origin)

    def _forward_impl(self,front0:Tensor,front1:Tensor,front2:Tensor,source_group_center0:Tensor,
                count:Tensor,eef0:Tensor,eef1:Tensor,eef2:Tensor,geometry_valid:Tensor,
                origin0:Tensor,origin1:Tensor)->dict[str,Tensor]:
        rgb0=front0.float();rgb1=front1.float();rgb2=front2.float();batch=rgb0.shape[0]
        shift02=eef2[:,:3]-eef0[:,:3];shift12=eef2[:,:3]-eef1[:,:3]
        center=source_group_center0+shift02
        query=self.motion_query_local.to(rgb0);half_y=count*(.019/6)+.006
        offset=torch.stack((query[:,0]*query[:,1],query[:,2],query[:,3]),-1)[None].expand(batch,-1,-1)
        scale=torch.cat((torch.ones_like(count),half_y,torch.ones_like(count)),-1)
        xyz=center[:,None]+offset*scale[:,None]
        uv2=self._project(xyz);uv0=self._project(xyz-shift02[:,None]);uv1=self._project(xyz-shift12[:,None])
        f0=self._features(rgb0);f1=self._features(rgb1);f2=self._features(rgb2)
        origin2=torch.zeros_like(origin0)
        p2=self._patch(f2,uv2,origin2);p0m=self._patch(f0,uv0,origin0);p1m=self._patch(f1,uv1,origin1)
        p0s=self._patch(f0,uv2,origin0);p1s=self._patch(f1,uv2,origin1)
        err0m=(p2[...,3:]-p0m[...,3:]).abs().mean((2,3));err1m=(p2[...,3:]-p1m[...,3:]).abs().mean((2,3))
        err0s=(p2[...,3:]-p0s[...,3:]).abs().mean((2,3));err1s=(p2[...,3:]-p1s[...,3:]).abs().mean((2,3))
        texture=p2[...,3:].std(2,unbiased=False).mean(-1)
        cookie=(p2[:,:,4,0]>.65)&(p0m[:,:,4,0]>.65)&(p1m[:,:,4,0]>.65)
        onscreen=((uv2>2.)&(uv2<253.)&(uv0>2.)&(uv0<253.)&(uv1>2.)&(uv1<253.)).all(-1)
        size0=rgb0.new_tensor([rgb0.shape[-1]-3.,rgb0.shape[-2]-3.])
        size1=rgb1.new_tensor([rgb1.shape[-1]-3.,rgb1.shape[-2]-3.])
        incrop0=((uv0-origin0[:,None]>2.)&(uv0-origin0[:,None]<size0)&(uv2-origin0[:,None]>2.)&(uv2-origin0[:,None]<size0)).all(-1)
        incrop1=((uv1-origin1[:,None]>2.)&(uv1-origin1[:,None]<size1)&(uv2-origin1[:,None]>2.)&(uv2-origin1[:,None]<size1)).all(-1)
        onscreen=onscreen&incrop0&incrop1
        packet_half=torch.cat((torch.ones_like(count)*.028,count*(.019/6)+.004,torch.ones_like(count)*.0145),-1)
        cu=self._project(center[:,None]+self.box_corners.to(rgb0)[None]*packet_half[:,None])
        lo=cu.amin(1)[:,None]-2.;hi=cu.amax(1)[:,None]+2.
        expected=((uv2>=lo)&(uv2<=hi)).all(-1)
        valid=onscreen&~expected
        match=(err0m<.055)&(err1m<.055)&(err0s-err0m>.025)&(err1s-err1m>.025)&(texture>.015)
        evidence=cookie&valid&match
        shape=(batch,2,15,17,4);new=evidence.to(rgb0).reshape(shape)
        support=new.sum((2,3,4));xcount=(new.sum((3,4))>1).to(rgb0).sum(-1);ycount=(new.sum((2,4))>1).to(rgb0).sum(-1)
        # Count image pixels as well as geometric samples; repeated subpixel
        # queries cannot by themselves form a large component.
        pixel=uv2.round().clamp(0,255).long();linear=(pixel[...,1]*256+pixel[...,0]).reshape(batch,2,-1)
        pixcounts=torch.zeros((batch,2,65536),dtype=rgb0.dtype,device=rgb0.device).scatter_add(2,linear,new.reshape(batch,2,-1))
        unique=(pixcounts>0).to(rgb0).sum(-1)
        q0=eef0[:,3:]/eef0[:,3:].norm(dim=-1,keepdim=True).clamp_min(1e-8)
        q1=eef1[:,3:]/eef1[:,3:].norm(dim=-1,keepdim=True).clamp_min(1e-8)
        q2=eef2[:,3:]/eef2[:,3:].norm(dim=-1,keepdim=True).clamp_min(1e-8)
        angle02=2*torch.acos((q0*q2).sum(-1,keepdim=True).abs().clamp(0,1))
        angle12=2*torch.acos((q1*q2).sum(-1,keepdim=True).abs().clamp(0,1))
        inspect=(geometry_valid>.5)&(shift02[:,2:3]>=.026)&(shift02[:,2:3]<=.07)&(shift12[:,2:3]>=.012)
        inspect=inspect&((eef1[:,2:3]-eef0[:,2:3])>=.012)&(shift02[:,:2].norm(dim=-1,keepdim=True)<.004)&(angle02<.06)&(angle12<.06)
        strong=(support>=12)&(unique>=6)&(xcount>=3)&(ycount>=3)&inspect
        return {'extra_evidence':strong.any(-1,keepdim=True).to(rgb0),'side_extra':strong.to(rgb0),
                'inspectable':inspect.to(rgb0),'side_motion_support':support,'side_unique_pixels':unique,
                'side_x_support':xcount,'side_y_support':ycount,
                'side_cookie_support':(cookie&valid).to(rgb0).reshape(shape).sum((2,3,4)),
                'side_valid_support':valid.to(rgb0).reshape(shape).sum((2,3,4)),
                'query_uv':uv2,'moving_error0':err0m,'moving_error1':err1m,
                'static_error0':err0s,'static_error1':err1s,'texture':texture,
                'motion_samples':new.reshape(batch,2,-1),'query_valid':valid.to(rgb0),
                'query_cookie':cookie.to(rgb0),'shift02':shift02,'shift12':shift12}


class HeldPacketROICapture(HeldPacketSideGuard):
    """Store one 80x80 RGB crop and its integer full-image origin.

    At +40/+60 mm lift, provide the public estimated packet center at this
    measured EEF pose. Lookahead covers the final +80 mm view. This yields
    19,202 float32 elements per cache (76,808 bytes), before seven EEF values.
    """
    def __init__(self):
        super().__init__()
        y,x=torch.meshgrid(torch.arange(80.),torch.arange(80.),indexing='ij')
        self.register_buffer('roi_pixels',torch.stack((x,y),-1))
        self.register_buffer('lookahead',torch.tensor([0.,0.,.020]))

    def forward(self,front:Tensor,packet_center:Tensor)->tuple[Tensor,Tensor]:
        origin=torch.floor(self._project(packet_center+self.lookahead.to(packet_center))-39.5)
        grid=(origin[:,None,None]+self.roi_pixels.to(front))/127.5-1.
        roi=F.grid_sample(front.float(),grid,align_corners=True)
        return roi,origin


class HeldPacketROIMotionGuard(HeldPacketMotionGuard):
    """Same fixed detector with two cached 80x80 RGB crops, current full RGB."""
    def forward(self,roi0:Tensor,roi1:Tensor,front2:Tensor,source_group_center0:Tensor,
                count:Tensor,eef0:Tensor,eef1:Tensor,eef2:Tensor,geometry_valid:Tensor,
                origin0:Tensor,origin1:Tensor)->dict[str,Tensor]:
        return self._forward_impl(roi0,roi1,front2,source_group_center0,count,eef0,eef1,eef2,geometry_valid,origin0,origin1)
