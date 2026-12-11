"""Local RGB evidence for a known packet after a particular release event.

This supplements the material integral with the binary span of the newly
visible packet. It never reads a scorer or equates a reservation with success.
The 2-mm endpoint band is smaller than half a cookie thickness, so one missing
end cookie cannot be accepted solely by stretching the interval tolerance.
"""
from __future__ import annotations
import torch
from torch import nn


class PacketReleaseVerifier(nn.Module):
    def forward(self, profile, profile_valid, profile_y, before_profile, before_valid, center_y, count):
        thickness = .019/3
        expected_lower = center_y-count*thickness/2
        expected_upper = center_y+count*thickness/2
        region = ((profile_y>expected_lower-.002)&(profile_y<expected_upper+.002)).to(profile.dtype)
        # A newly visible material interval inside the planned packet region;
        # previously occupied prefills cannot supply the missing evidence.
        new_material = ((profile>.34)&(before_profile<.25)&(before_valid>.90)&(profile_valid>.90)).to(profile.dtype)*region
        length = new_material.sum(-1,keepdim=True)*.0005
        lower = torch.where(new_material>.5,profile_y,torch.ones_like(profile_y)).amin(-1,keepdim=True)-.00025
        upper = torch.where(new_material>.5,profile_y,-torch.ones_like(profile_y)).amax(-1,keepdim=True)+.00025
        visibility = (profile_valid*region).sum(-1,keepdim=True)/region.sum(-1,keepdim=True).clamp_min(1)
        before_visibility = (before_valid*region).sum(-1,keepdim=True)/region.sum(-1,keepdim=True).clamp_min(1)
        endpoints = ((lower-expected_lower).abs()<.002)&((upper-expected_upper).abs()<.002)
        enough = length>(count-.5)*thickness
        valid = endpoints&enough&(visibility>.90)&(before_visibility>.90)&(count>.5)
        return {"confirmed":valid.to(profile.dtype),"length":length,
                "bounds":torch.cat((lower,upper),-1),"visibility":visibility,
                "before_visibility":before_visibility}
