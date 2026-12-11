"""Cached public-RGB calibration adapter for a future actor revision.

This module does not select actions or alter robot observations. It provides
corrected images and a derived camera coordinate carrier to geometric vision
readers. The real EEF must remain the sole robot pose used by the controller.
No profile/seed/task/ground-truth inputs or external calibration files are used.
"""
from __future__ import annotations
import torch
from torch import Tensor,nn
from torch.nn import functional as F
from .wrist_relative_calibration import WristPadCameraReader,WristRelativeSourceReader,WristCameraAdapter
from .front_camera_calibration import FrontSourceCameraRectifier


class VisionCalibrationAdapter(nn.Module):
    """Calibrate in an allowed early observation phase, then retain the mount.

    Inputs: front/left RGB [B,3,256,256], real left EEF [B,7], measured left
    opening [B,1], raw-front coarse source XY [B,2], graph-state-derived
    allow_update [B,1], and the fixed-shaped state returned by initial_state.

    Acceptance requires a valid wrist camera, complete source reference and
    valid front calibration. The accepted wrist mount is used independently
    of whether the front view needs correction; the wrist adapter preserves
    a nominal mount exactly. The optional source frame override remains
    gated by a non-nominal front correction.
    ``allow_update`` should be true only during the initial open/unloaded
    observation, before any source piece has been manipulated. Every decision
    is tensor-valued; this flag must not be based on a private episode label.
    """
    def __init__(self):
        super().__init__()
        self.pad=WristPadCameraReader()
        self.source=WristRelativeSourceReader()
        self.front=FrontSourceCameraRectifier()
        self.wrist=WristCameraAdapter()
        r=self.front.camera_nominal_rotation
        trans=r[:,2]*.776-r@self.front.camera_origin
        h=torch.stack((r[:,0],r[:,1],trans),-1)
        h=h*torch.stack((self.front.focal/127.5,self.front.focal/127.5,torch.ones_like(self.front.focal)))[:,None]
        self.register_buffer('nominal_front_h',h)
        world=self.front.nominal_world_xy
        self.register_buffer('front_plane_queries',torch.cat((world,torch.ones_like(world[...,:1])),-1))

    def initial_state(self,batch_size:int=1,device=None,dtype=torch.float32)->dict[str,Tensor]:
        """Fixed reset template; 26 scalar state entries per batch item."""
        device=self.nominal_front_h.device if device is None else device
        def repeated(t):return t.to(device=device,dtype=dtype).reshape(1,-1).expand(batch_size,-1).clone()
        zero=torch.zeros(batch_size,1,device=device,dtype=dtype)
        return dict(calibration_locked=zero.clone(),calibration_active=zero.clone(),
            calibration_source_xy=torch.zeros(batch_size,2,device=device,dtype=dtype),
            calibration_wrist_rotation=repeated(self.pad.nominal_rotation),
            calibration_wrist_origin=repeated(self.pad.nominal_origin),
            calibration_wrist_focal=repeated(self.pad.nominal_focal),
            calibration_front_h=repeated(self.nominal_front_h))

    def forward(self,front_rgb:Tensor,left_rgb:Tensor,real_left_eef:Tensor,opening:Tensor,
                coarse_source_xy:Tensor,allow_update:Tensor,state:dict[str,Tensor])->tuple[dict[str,Tensor],dict[str,Tensor]]:
        front_rgb=front_rgb.to(real_left_eef);left_rgb=left_rgb.to(real_left_eef)
        c=self.pad(left_rgb,opening)
        s=self.source(left_rgb,real_left_eef,coarse_source_xy,c['camera_from_eef'],c['camera_origin_eef'],c['focal_px'],c['valid'])
        f=self.front(front_rgb,coarse_source_xy,s['xy'],s['full_valid'])
        ready=c['valid']&s['full_valid']&f['valid']
        take=allow_update.reshape(-1,1).bool()&(state['calibration_locked']<.5)&ready
        active_candidate=ready&(~f['using_nominal'])
        batch=front_rgb.shape[0]
        candidates=dict(calibration_source_xy=s['xy'],calibration_wrist_rotation=c['camera_from_eef'].reshape(batch,9),
            calibration_wrist_origin=c['camera_origin_eef'],calibration_wrist_focal=c['focal_px'],
            calibration_front_h=f['homography_worldplane_to_image'].reshape(batch,9))
        new_state={key:torch.where(take,value.to(state[key]),state[key]) for key,value in candidates.items()}
        new_state['calibration_locked']=torch.maximum(state['calibration_locked'],take.to(state['calibration_locked']))
        new_state['calibration_active']=torch.where(take,active_candidate.to(state['calibration_active']),state['calibration_active'])
        active=new_state['calibration_active']>.5
        known=new_state['calibration_locked']>.5
        h=new_state['calibration_front_h'].reshape(batch,3,3).to(front_rgb)
        projected=torch.einsum('bij,hwj->bhwi',h,self.front_plane_queries.to(front_rgb))
        denominator=projected[...,2:]
        denominator=torch.where(denominator.abs()>1e-8,denominator,torch.ones_like(denominator)*1e-8)
        grid=projected[...,:2]/denominator
        warped=F.grid_sample(front_rgb,grid,align_corners=True,padding_mode='zeros')
        safe_front=torch.where(active[...,None,None],warped,front_rgb)
        w=self.wrist(left_rgb,real_left_eef,new_state['calibration_wrist_rotation'].reshape(batch,3,3),
                     new_state['calibration_wrist_origin'],new_state['calibration_wrist_focal'])
        safe_left=torch.where(known[...,None,None],w['rgb'],left_rgb)
        camera_eef=torch.where(known,w['virtual_eef'],real_left_eef)
        source_xy=torch.where(active,new_state['calibration_source_xy'],coarse_source_xy)
        outputs=dict(front_rgb=safe_front,left_rgb=safe_left,left_camera_eef=camera_eef,
            source_xy_override=source_xy,source_override_valid=active,
            active=active,known=known,unknown=~known,accepted_this_step=take,
            wrist_active=known&(~w['using_nominal']),
            candidate_ready=ready,candidate_active=active_candidate,
            candidate_wrist_valid=c['valid'],candidate_source_valid=s['full_valid'],candidate_front_valid=f['valid'],
            candidate_front_nominal=f['using_nominal'],candidate_front_residual_px=f['reprojection_residual_px'],
            candidate_source_xy=s['xy'],front_pixel_valid=(grid.abs().amax(-1)<=1.),
            metric_certified=torch.zeros_like(active))
        return outputs,new_state
