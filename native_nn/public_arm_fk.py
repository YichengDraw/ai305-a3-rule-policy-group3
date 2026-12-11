"""Fixed public A3 left-arm forward kinematics, with no environment access.

The seven origins, hinge axes and limits are public A3_mujoco.urdf constants.
Transform order follows public sim/model.py and robot_builder.py. The return
pose uses the observation convention xyz + quaternion wxyz. A controller may
use these poses as ordinary Cartesian waypoints; this module emits no action.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
from torch import Tensor, nn


def _multiply_quaternions(a: Tensor, b: Tensor) -> Tensor:
    w = a[:, :1] * b[:, :1] - (a[:, 1:] * b[:, 1:]).sum(-1, keepdim=True)
    v = a[:, :1] * b[:, 1:] + b[:, :1] * a[:, 1:] + torch.cross(a[:, 1:], b[:, 1:], dim=-1)
    return torch.cat((w, v), -1)


def _rotate_vector(q: Tensor, v: Tensor) -> Tensor:
    cross = 2.0 * torch.cross(q[:, 1:], v, dim=-1)
    return v + q[:, :1] * cross + torch.cross(q[:, 1:], cross, dim=-1)


class PublicArmFK(nn.Module):
    """Input measured/reference left joints [B,7]; output public pose tensors.

    ``forward`` returns position [B,3], quaternion [B,4], concatenated eef
    [B,7], and the wrist center [B,3]. ``workspace`` exposes necessary two-link
    radial checks; those flags alone do not certify full IK or collisions.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer('base', torch.tensor([-.35, 0., 1.10]))
        self.register_buffer('origins', torch.tensor([
            [0., .09225, 0.], [0., .09875, 0.], [0., .1216, 0.],
            [0., .1484, 0.], [0., .084, 0.], [0., .1665, 0.], [0., 0., 0.],
        ]))
        self.register_buffer('axes', torch.tensor([
            [0., 1., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
            [0., 1., 0.], [0., 0., 1.], [1., 0., 0.],
        ]))
        self.register_buffer('tool_offset', torch.tensor([0., .2265, 0.]))
        self.register_buffer('identity_quaternion', torch.tensor([1., 0., 0., 0.]))
        self.register_buffer('home', torch.tensor([
            1.294467, .986556, -1.192891, -1.005229, -.336042, .367167, -1.506819,
        ]))
        self.register_buffer('joint_limits', torch.tensor([
            [-3.14, 3.14], [-1.57, 1.57], [-3.14, 3.14], [-1.919, 1.047],
            [-3.14, 3.14], [-.698, .698], [-1.57, 1.3],
        ]))
        self.register_buffer('shoulder_center', torch.tensor([-.35, .191, 1.10]))
        self.register_buffer('link_lengths', torch.tensor([.2700, .2505]))
        positive_min = math.sqrt(.2700**2 + .2505**2 + 2*.2700*.2505*math.cos(1.047))
        total_min = math.sqrt(.2700**2 + .2505**2 + 2*.2700*.2505*math.cos(1.919))
        self.register_buffer('positive_branch_min_radius', torch.tensor(positive_min))
        self.register_buffer('total_min_radius', torch.tensor(total_min))
        self.register_buffer('total_max_radius', torch.tensor(.5205))

    def forward(self, public_joints: Tensor) -> Dict[str, Tensor]:
        batch = public_joints.shape[0]
        position = self.base.to(public_joints).unsqueeze(0).expand(batch, -1)
        quaternion = self.identity_quaternion.to(public_joints).unsqueeze(0).expand(batch, -1)
        for index in range(7):
            origin = self.origins[index].to(public_joints).unsqueeze(0).expand(batch, -1)
            axis = self.axes[index].to(public_joints).unsqueeze(0).expand(batch, -1)
            position = position + _rotate_vector(quaternion, origin)
            half_angle = public_joints[:, index:index+1] * .5
            rotation = torch.cat((torch.cos(half_angle), torch.sin(half_angle) * axis), -1)
            quaternion = _multiply_quaternions(quaternion, rotation)
        wrist_center = position
        offset = self.tool_offset.to(public_joints).unsqueeze(0).expand(batch, -1)
        position = position + _rotate_vector(quaternion, offset)
        quaternion = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1e-12)
        return {'position': position, 'quaternion': quaternion,
                'eef': torch.cat((position, quaternion), -1), 'wrist_center': wrist_center}

    @torch.jit.export
    def workspace(self, position: Tensor, quaternion: Tensor) -> Dict[str, Tensor]:
        """Necessary radial checks using only the proposed public Cartesian pose.

        ``requires_negative_elbow`` means the positive elbow range cannot reach
        this radius. Require ``within_radial_range`` separately. Neither flag
        checks the shoulder/wrist joint limits, object clearance or dynamics.
        """
        batch = position.shape[0]
        q = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1e-12)
        offset = self.tool_offset.to(position).unsqueeze(0).expand(batch, -1)
        wrist_center = position - _rotate_vector(q, offset)
        radius = torch.linalg.vector_norm(wrist_center - self.shoulder_center.to(position), dim=-1, keepdim=True)
        return {'wrist_center': wrist_center, 'radius': radius,
                'requires_negative_elbow': radius < self.positive_branch_min_radius.to(position),
                'within_radial_range': (radius >= self.total_min_radius.to(position)) & (radius <= self.total_max_radius.to(position))}
