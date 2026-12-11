"""Fixed public-CAD pitch bank and negative-elbow radial feasibility gate.

This is an endpoint / vertical-segment geometry test, not a full IK, collision,
force, camera-calibration, or trajectory certificate. In particular, feasible
endpoint radii do not prove that an unconstrained IK stays on its negative
elbow branch. Inputs are public RGB-derived packet centers and target yaw.
There is no task, seed, environment state, learned parameter, or online solver.
"""
from __future__ import annotations

import math
import torch
from torch import nn


class ReachablePitch(nn.Module):
    """Select the smallest pitch change meeting analytical radial bounds.

    Inputs (batch B): source_center[B,3], source_col[B,1], target_center[B,3],
    target_yaw[B,1] in radians. Centers are the controller's planned packet
    centers, before its pinch and pad-offset correction.

    Nominal pitches are 0 / -15 / -35 / -35 degrees. The six fixed candidates
    subtract 0 / 5 / 10 / 15 / 20 / 25 degrees. Source pick, align(+24 mm),
    lift(+82 mm), and the whole intervening vertical segment must leave at
    least 20 degrees of negative elbow bend. Target seat through +45 mm must
    fit the published negative-elbow range while retaining the same 20-degree
    extension reserve. This rejects near-straight target poses that can hit
    a coupled shoulder limit despite fitting the bare two-link radius.

    qpick/qplace use world WXYZ. source_radius[B,3] orders pick/align/lift;
    target_radius[B,3] orders seat/+45/+82. needs_lower_transport[B,1] marks
    a selected candidate for which +82 mm fails the same target radius gate.
    valid[B,1] asserts only these radial tests. If no candidate passes, the
    original nominal pitch is returned with valid=0, never as a valid fallback.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer('pitch_delta_deg',torch.tensor([0.,5.,10.,15.,20.,25.]))
        self.register_buffer('shoulder',torch.tensor([-.35,.191,1.10]))
        self.register_buffer('source_heights',torch.tensor([0.,.024,.082]))
        self.register_buffer('target_heights',torch.tensor([0.,.045,.082]))
        # Two published collinear links, measured between spherical centers.
        upper,forearm=.1216+.1484,.084+.1665
        extension=upper+forearm
        negative_limit=1.919
        minimum=math.sqrt(upper**2+forearm**2+2*upper*forearm*math.cos(negative_limit))
        source_max=math.sqrt(upper**2+forearm**2+2*upper*forearm*math.cos(math.radians(20.)))
        self.register_buffer('radius_min',torch.tensor(minimum+.003))
        self.register_buffer('source_radius_max',torch.tensor(source_max))
        self.register_buffer('target_radius_max',torch.tensor(min(extension-.003,source_max)))
        # Wrist-to-EEF length .2265 m plus the public pad offset -.014676 m.
        self.register_buffer('packet_to_wrist',torch.tensor(.2265-.014676))

    @staticmethod
    def _vertical_min_radius(relative:torch.Tensor,height:float)->torch.Tensor:
        dz=relative[...,2]
        z_nearest=dz+(-dz).clamp(0.,height)
        return torch.sqrt(relative[...,0].square()+relative[...,1].square()+z_nearest.square())

    @staticmethod
    def _gather(bank:torch.Tensor,index:torch.Tensor)->torch.Tensor:
        return bank.gather(1,index[:,:,None].expand(-1,1,bank.shape[-1])).squeeze(1)

    def forward(self,source_center,source_col,target_center,target_yaw):
        source_col=source_col.to(source_center);target_center=target_center.to(source_center)
        target_yaw=target_yaw.to(source_center)
        nominal=-15.*source_col.clamp(0.,1.)-20.*(source_col-1.).clamp(0.,1.)
        pitch_deg=nominal-self.pitch_delta_deg[None,:]
        angle=pitch_deg*(math.pi/180.)
        sin_a,cos_a=angle.sin(),angle.cos()
        zero=torch.zeros_like(sin_a)
        source_wrist=source_center[:,None,:]+torch.stack((self.packet_to_wrist*sin_a,
                                   zero,.010+self.packet_to_wrist*cos_a),-1)
        target_wrist=target_center[:,None,:]+torch.stack((self.packet_to_wrist*sin_a*target_yaw.cos(),
                              self.packet_to_wrist*sin_a*target_yaw.sin(),.012+self.packet_to_wrist*cos_a),-1)
        source_relative=source_wrist-self.shoulder
        target_relative=target_wrist-self.shoulder
        source_delta=torch.stack((torch.zeros_like(self.source_heights),
                                  torch.zeros_like(self.source_heights),self.source_heights),-1)
        target_delta=torch.stack((torch.zeros_like(self.target_heights),
                                  torch.zeros_like(self.target_heights),self.target_heights),-1)
        source_radius=torch.linalg.vector_norm(source_relative[:,:,None,:]+source_delta[None,None,:,:],dim=-1)
        target_radius=torch.linalg.vector_norm(target_relative[:,:,None,:]+target_delta[None,None,:,:],dim=-1)
        source_min=self._vertical_min_radius(source_relative,.082)
        target45_min=self._vertical_min_radius(target_relative,.045)
        target82_min=self._vertical_min_radius(target_relative,.082)
        source_ok=(source_radius.amax(-1)<=self.source_radius_max)&(source_min>=self.radius_min)
        target45_ok=(target_radius[:,:,:2].amax(-1)<=self.target_radius_max)&(target45_min>=self.radius_min)
        target82_ok=(target_radius.amax(-1)<=self.target_radius_max)&(target82_min>=self.radius_min)
        candidate_valid=source_ok&target45_ok
        valid=candidate_valid.any(-1,keepdim=True)
        # argmax returns the first valid candidate, and index zero if none is
        # valid. That zero is only a nominal output accompanied by valid=0.
        index=candidate_valid.to(source_center.dtype).argmax(-1,keepdim=True)
        c,s=(angle/2).cos(),(angle/2).sin()
        qpick=torch.stack(((c-s)/2,-(c+s)/2,(c+s)/2,-(c-s)/2),-1)
        cy,sy=(target_yaw/2).cos(),(target_yaw/2).sin()
        w,x,y,z=qpick.unbind(-1)
        qplace=torch.stack((cy*w-sy*z,cy*x-sy*y,cy*y+sy*x,cy*z+sy*w),-1)
        lower=valid&(~target82_ok.gather(1,index))
        return dict(qpick=self._gather(qpick,index),qplace=self._gather(qplace,index),
                    valid=valid.to(source_center.dtype),pitch_deg=pitch_deg.gather(1,index),
                    nominal_pitch_deg=nominal,candidate_index=index,
                    source_radius=self._gather(source_radius,index),
                    target_radius=self._gather(target_radius,index),
                    needs_lower_transport=lower.to(source_center.dtype),
                    transport_offset=torch.where(lower,torch.full_like(nominal,.045),torch.full_like(nominal,.082)),
                    candidate_pitch_deg=pitch_deg,candidate_valid=candidate_valid.to(source_center.dtype),
                    candidate_source_valid=source_ok.to(source_center.dtype),
                    candidate_target45_valid=target45_ok.to(source_center.dtype),
                    candidate_target82_valid=target82_ok.to(source_center.dtype),
                    candidate_source_radius=source_radius,candidate_target_radius=target_radius,
                    candidate_source_min_radius=source_min,candidate_target45_min_radius=target45_min,
                    candidate_target82_min_radius=target82_min)
