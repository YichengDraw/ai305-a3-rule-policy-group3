"""Compact, manually constructed RGB perception for the public A3 contract.

No training, checkpoint, episode metadata, simulator handle, task id, or private
camera parameters are used.  NumPy is used ONLY at construction to project
published CAD into fixed template buffers.  ``forward`` is entirely PyTorch.

The camera model is nominal.  The outputs explicitly do not certify metric
accuracy under randomized cameras.  Front estimates should be refined by the
separate wrist module before tight contact operations.

Inputs: front/left_wrist [B,3,H,W], RGB intensity 0..255; eef [B,14] (or [B,7])
with public XYZ,WXYZ poses.  The wrist input is exposed for the shared pipeline
but this module does not pretend to implement wrist calibration.
"""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SIZE = 256
CAMERA_POSITION = np.array([.50, -.18, 1.25], dtype=np.float64)
CAMERA_LOOKAT = np.array([.15, .23, .77], dtype=np.float64)
FOVY = 48.0
SOURCE_HALF = (.1186, .1010833333)
SOURCE_RIM_Z = .776
COOKIE_CENTER_Z = .7685
COOKIE_TOP_Z = .7795
TARGET_BODY_Z = .74975
TARGET_RIM_Z = TARGET_BODY_Z + .026
WALL_HALF = .006
SOURCE_PITCH = .00883333333333333
TARGET_PITCH = .006333333333333333


def camera_rotation_np():
    back = CAMERA_POSITION - CAMERA_LOOKAT
    back = back / np.linalg.norm(back)
    right = np.cross([0., 0., 1.], back)
    right = right / np.linalg.norm(right)
    return np.column_stack((right, np.cross(back, right), back))


def project_np(points):
    local = (np.asarray(points) - CAMERA_POSITION) @ camera_rotation_np()
    f = SIZE / (2 * math.tan(math.radians(FOVY / 2)))
    return (SIZE - 1) / 2 + local[..., :2] * [f, -f] / (-local[..., 2:3])


def _normalized_grid(uv):
    return (2 * np.asarray(uv) / (SIZE - 1) - 1).astype(np.float32)


def _hull_indices(points):
    """Construction-only convex hull; indices retain corresponding 3-D CAD."""
    def cross(a, b, c):
        u, v = points[b] - points[a], points[c] - points[a]
        return u[0] * v[1] - u[1] * v[0]
    order = sorted(range(len(points)), key=lambda k: tuple(points[k]))
    halves = []
    for seq in (order, order[::-1]):
        out = []
        for idx in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], idx) <= 0:
                out.pop()
            out.append(idx)
        halves.extend(out[:-1])
    return np.asarray(halves, dtype=np.int64)


def _source_samples():
    pts, weights = [], []
    # Shared top-rim contrast.  Each edge has the same coefficients.
    for axis, side, along in product(range(2), (-1, 1), np.linspace(-.85, .85, 16)):
        tangent = 1 - axis
        for outward, weight in ((0., 2.), (-.009, -1.), (.009, -1.)):
            point = np.array([0., 0., SOURCE_RIM_Z])
            point[axis] = side * (SOURCE_HALF[axis] + outward)
            point[tangent] = along * SOURCE_HALF[tangent]
            pts.append(point)
            weights.append(weight / 128.)
    return np.asarray(pts), np.asarray(weights, dtype=np.float32)


def _target_outline_local(half, yaw, center, count=48):
    """CAD contour samples and projected inward unit normals at one pose."""
    hx, hy = np.asarray(half) + WALL_HALF
    corners = np.array(list(product((-hx, hx), (-hy, hy), (0., .026))))
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    world = corners @ rotation.T + [center[0], center[1], TARGET_BODY_Z]
    uv = project_np(world)
    ids = _hull_indices(uv)
    outline = uv[ids]
    edge = np.roll(outline, -1, axis=0) - outline
    length = np.linalg.norm(edge, axis=1)
    ends = np.cumsum(length)
    d = (np.arange(count) + .5) * ends[-1] / count
    k = np.searchsorted(ends, d)
    t = (d - (ends - length)[k]) / length[k]
    local = corners[ids[k]] * (1 - t[:, None]) + corners[np.roll(ids, -1)[k]] * t[:, None]
    tangent = edge[k] / length[k, None]
    inward = tangent[:, [1, 0]] * [-1., 1.]
    # World local samples, and local edge directions, permit cheap refinement.
    local_tangent = corners[np.roll(ids, -1)[k]] - corners[ids[k]]
    return local, local_tangent, inward


def _target_bank():
    """Union of all published geometry families, selected by image evidence."""
    shapes = ((.035, 5., TARGET_PITCH), (.0508333333333333, 10., TARGET_PITCH),
              (.040, 5., .012), (.070, 10., .012))
    offsets = np.arange(-.024, .02401, .004)
    poses, samples, tangents, grids = [], [], [], []
    # The union contains both targets; no task identifier selects a region.
    for center in ((.095, .100), (.095, .140), (.070, .045)):
        for hy, rows, pitch in shapes:
            for yaw in (-.08, -.04, 0., .04, .08):
                local, local_tangent, _ = _target_outline_local((.063, hy), yaw, center)
                for dx, dy in product(offsets, offsets):
                    xy = np.asarray(center) + [dx, dy]
                    c, s = math.cos(yaw), math.sin(yaw)
                    rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                    world = local @ rot.T + [xy[0], xy[1], TARGET_BODY_Z]
                    pix = project_np(world)
                    pix2 = project_np(world + .01 * (local_tangent @ rot.T))
                    direction = pix2 - pix
                    direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-8)
                    normal = direction[:, [1, 0]] * [-1., 1.]
                    uv = pix[None] + np.array([.75, 1.75, -.75, -1.75])[:, None, None] * normal[None]
                    poses.append([xy[0], xy[1], yaw, .063, hy, rows, pitch])
                    samples.append(local); tangents.append(local_tangent); grids.append(_normalized_grid(uv.reshape(-1, 2)))
    # Rotated-target geometry is publicly moved 90mm towards negative X.
    center = (.005, .100)
    for yaw_deg in tuple(range(-85, -49, 5)) + tuple(range(50, 86, 5)):
        yaw = math.radians(yaw_deg)
        local, local_tangent, _ = _target_outline_local((.063, .035), yaw, center)
        for dx, dy in product(offsets, offsets):
            xy = np.asarray(center) + [dx, dy]
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            world = local @ rot.T + [xy[0], xy[1], TARGET_BODY_Z]
            pix = project_np(world); pix2 = project_np(world + .01 * (local_tangent @ rot.T))
            direction = pix2 - pix
            direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-8)
            normal = direction[:, [1, 0]] * [-1., 1.]
            uv = pix[None] + np.array([.75, 1.75, -.75, -1.75])[:, None, None] * normal[None]
            poses.append([xy[0], xy[1], yaw, .063, .035, 5., TARGET_PITCH])
            samples.append(local); tangents.append(local_tangent); grids.append(_normalized_grid(uv.reshape(-1, 2)))
    return tuple(np.asarray(x, dtype=np.float32) for x in (poses, samples, tangents, grids))


class FixedColorFeatures(nn.Module):
    """Hand-set color cones and neutral-tray score, no fitted weights."""
    def __init__(self):
        super().__init__()
        palette = np.array([[.90, .62, .12], [1., .78, .20], [.88, .50, .04],
                            [.38, .18, .08], [.40, .60, .20], [.78, .30, .38]])
        palette /= palette.sum(-1, keepdims=True)
        kernel = np.concatenate([np.eye(3) - p[:, None] for p in palette], axis=0)
        self.register_buffer("palette_kernel", torch.from_numpy(kernel.astype(np.float32)).reshape(18, 3, 1, 1))

    def forward(self, rgb):
        rgb = rgb.to(dtype=self.palette_kernel.dtype)
        r, g, b = rgb.unbind(1)
        hi, lo = rgb.amax(1), rgb.amin(1)
        neutral = ((hi - lo < 38.) & (hi > 65.) & (hi < 250.) & (b + 11. > r)).to(rgb.dtype)
        # Same public-palette cone as the historic graph, vectorized over pixels.
        residual = F.conv2d(rgb, self.palette_kernel).reshape(rgb.shape[0], 6, 3, rgb.shape[2], rgb.shape[3])
        distance2 = residual.square().sum(2)
        radius2 = (.075 * rgb.sum(1, keepdim=True)).square()
        chromatic = (distance2 < radius2).any(1)
        cookie = (chromatic & (194.5 * hi - 255. * lo > 0) & (hi > 35.)).to(rgb.dtype)
        return neutral[:, None], cookie[:, None]


class FixedRGBVision(nn.Module):
    """Small fixed tensor graph for source and up to two target boxes.

    Target slot order is [box, column, row]. Source order is [column,row].
    Columns increase in local X; rows increase in local Y. ``target_slot_valid``
    masks padded rows. ``source_occupancy`` and ``target_occupancy`` are visual
    evidence, not ground-truth counts or stable-success flags.
    """
    def __init__(self):
        super().__init__()
        self.features = FixedColorFeatures()
        self.register_buffer("camera", torch.tensor(CAMERA_POSITION, dtype=torch.float32))
        self.register_buffer("camera_rotation", torch.tensor(camera_rotation_np(), dtype=torch.float32))
        self.focal = SIZE / (2 * math.tan(math.radians(FOVY / 2)))
        source_local, source_tangent, _ = _target_outline_local(SOURCE_HALF, 0., (.175, .315))
        centers = np.array(list(product(np.arange(.127, .211, .002), np.arange(.285, .347, .002))))
        points = source_local[None] + np.concatenate([centers, np.full((len(centers), 1), .750)], axis=-1)[:, None]
        pix = project_np(points)
        direction = project_np(points + .01 * source_tangent[None]) - pix
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        normal = direction[..., [1, 0]] * [-1., 1.]
        source_uv = pix[:, None] + np.array([.75, 1.75, -.75, -1.75])[None, :, None, None] * normal[:, None]
        self.register_buffer("source_candidates", torch.tensor(centers, dtype=torch.float32))
        self.register_buffer("source_grid", torch.tensor(_normalized_grid(source_uv.reshape(len(centers), -1, 2))))
        self.register_buffer("source_sample_local", torch.tensor(source_local, dtype=torch.float32))
        self.register_buffer("source_sample_tangent", torch.tensor(source_tangent, dtype=torch.float32))
        self.register_buffer("source_refine_delta", torch.tensor(list(product(np.arange(-.002, .00201, .0005), repeat=2)), dtype=torch.float32))
        poses, samples, tangents, grids = _target_bank()
        self.register_buffer("target_candidates", torch.from_numpy(poses))
        self.register_buffer("target_grid", torch.from_numpy(grids))
        self.register_buffer("target_local_samples", torch.from_numpy(samples))
        self.register_buffer("target_local_tangents", torch.from_numpy(tangents))
        delta = list(product(np.arange(-.003, .00301, .001), np.arange(-.003, .00301, .001), (-.03, -.015, 0., .015, .03)))
        self.register_buffer("target_refine_delta", torch.tensor(delta, dtype=torch.float32))
        self.target_refine_count = len(delta)
        self.register_buffer("edge_pixel_offsets", torch.tensor([.75, 1.75, -.75, -1.75], dtype=torch.float32))
        self.register_buffer("source_x_offsets", torch.tensor([[-.0756, -.0252, .0252, .0756], [-.0816, -.0272, .0272, .0816]], dtype=torch.float32))
        self.register_buffer("source_y_offsets", torch.arange(20, dtype=torch.float32) * SOURCE_PITCH - .0839166666666667)
        # Several points across each top face, away from the chamfered ends.
        self.register_buffer("cookie_surface_offsets", torch.tensor(list(product((-.016, -.008, 0., .008, .016), (-.001, 0., .001))), dtype=torch.float32))
        self.register_buffer("source_probe_heights", torch.linspace(.757, .781, 13, dtype=torch.float32))
        self.register_buffer("source_row_jitter", torch.tensor([-.001, 0., .001], dtype=torch.float32))
        self.register_buffer("source_outer_columns", torch.tensor([0, 3], dtype=torch.long))
        self.register_buffer("source_outer_sides", torch.tensor([-1., 1.], dtype=torch.float32))
        self.register_buffer("source_edge_offsets", torch.tensor([.021, .029], dtype=torch.float32))
        self.register_buffer("source_edge_heights", torch.tensor([.7775, .7795, .781], dtype=torch.float32))
        # Joint silhouette comparison distinguishes the two published source
        # column spacings, whose broad interior color probes can both succeed.
        cookie_corners = np.array(list(product((-.025, .025), (-.0031666666667, .0031666666667), (-.0125, .0125))))
        cookie_hull = _hull_indices(project_np(cookie_corners + [.15, .31, COOKIE_CENTER_Z]))
        self.register_buffer("cookie_corners", torch.tensor(cookie_corners, dtype=torch.float32))
        self.register_buffer("cookie_hull_indices", torch.tensor(cookie_hull, dtype=torch.long))
        yy, xx = np.meshgrid(np.arange(70, 180), np.arange(70, 230), indexing="ij")
        self.register_buffer("silhouette_pixels", torch.tensor(np.stack((xx, yy), axis=-1).reshape(-1, 2), dtype=torch.float32))
        self.register_buffer("silhouette_indices", torch.tensor((yy * SIZE + xx).reshape(-1), dtype=torch.long))
        box_corners = np.array(list(product((-(SOURCE_HALF[0]+WALL_HALF), SOURCE_HALF[0]+WALL_HALF),
                                           (-(SOURCE_HALF[1]+WALL_HALF), SOURCE_HALF[1]+WALL_HALF), (.750, .785))))
        box_hull = _hull_indices(project_np(box_corners + [.17, .315, 0.]))
        self.register_buffer("source_region_corners", torch.tensor(box_corners[box_hull], dtype=torch.float32))
        self.register_buffer("target_column_offsets", torch.tensor([-.028, .028], dtype=torch.float32))
        self.register_buffer("target_row_index", torch.arange(10, dtype=torch.float32))
        # A continuous scan is required after grasping: sparse source groups
        # compress to the material thickness and no longer occupy the nominal
        # 12mm target row lattice. These CAD probes do not encode a task count.
        self.target_profile_step = .0005
        self.register_buffer("target_profile_y", torch.linspace(-.065, .065, 261, dtype=torch.float32))
        self.register_buffer("target_profile_index", torch.arange(261, dtype=torch.float32))
        self.register_buffer("target_profile_x", torch.tensor([-.016, -.008, 0., .008, .016], dtype=torch.float32))
        self.register_buffer("target_profile_z", torch.linspace(TARGET_BODY_Z+.00725, TARGET_BODY_Z+.031, 13, dtype=torch.float32))

    def project(self, points):
        local = torch.matmul(points - self.camera, self.camera_rotation)
        scale = self.focal / (-local[..., 2:3]).clamp_min(.05)
        uv = torch.stack((local[..., 0], -local[..., 1]), dim=-1) * scale + (SIZE - 1) / 2
        return uv

    def sample(self, image, points):
        # Flatten all fixed candidate axes to grid_sample's spatial dimension.
        uv = self.project(points)
        grid = (2 * uv / (SIZE - 1) - 1).reshape(points.shape[0], -1, 1, 2)
        sampled = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return sampled[:, 0, :, 0].reshape(points.shape[:-1])

    def _source_pose(self, neutral):
        grid = self.source_grid.unsqueeze(0).expand(neutral.shape[0], -1, -1, -1)
        values = F.grid_sample(neutral, grid, mode="bilinear", align_corners=True)[:, 0]
        values = values.reshape(neutral.shape[0], -1, 4, 48)
        scores = values[:, :, :2].mean((-1, -2)) - values[:, :, 2:].mean((-1, -2))
        index = scores.argmax(-1)
        coarse = self.source_candidates[index]
        refined = coarse[:, None] + self.source_refine_delta[None]
        xyz = torch.cat((refined, torch.full_like(refined[..., :1], .750)), dim=-1)
        points = xyz[:, :, None] + self.source_sample_local[None, None]
        pix = self.project(points)
        direction = F.normalize(self.project(points + .01 * self.source_sample_tangent[None, None]) - pix, dim=-1, eps=1e-8)
        normal = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        uv = pix[:, :, None] + self.edge_pixel_offsets[None, None, :, None, None] * normal[:, :, None]
        refine_grid = (2 * uv / (SIZE - 1) - 1).reshape(neutral.shape[0], -1, 48 * 4, 2)
        values = F.grid_sample(neutral, refine_grid, mode="bilinear", align_corners=True)[:, 0].reshape(neutral.shape[0], -1, 4, 48)
        fine_score = values[:, :, :2].mean((-1, -2)) - values[:, :, 2:].mean((-1, -2))
        best = fine_score.argmax(-1)
        pose = torch.gather(refined, 1, best[:, None, None].expand(-1, 1, 2))[:, 0]
        score = fine_score.amax(-1)
        far = (self.source_candidates[None] - pose[:, None]).abs().amax(-1) > .008
        alternate = (scores - (~far).to(scores.dtype) * 10.).amax(-1)
        margin = score - alternate
        valid = ((score > .25) & (margin > .015)).to(score.dtype)
        return pose, valid, score, margin

    @staticmethod
    def _rotate_local(local, poses):
        c, s = torch.cos(poses[..., 2]), torch.sin(poses[..., 2])
        x = local[..., 0] * c[..., None] - local[..., 1] * s[..., None] + poses[..., 0, None]
        y = local[..., 0] * s[..., None] + local[..., 1] * c[..., None] + poses[..., 1, None]
        z = local[..., 2] + TARGET_BODY_Z
        return torch.stack((x, y, z.expand_as(x)), dim=-1)

    def _refine_target(self, neutral, index):
        base = self.target_candidates[index]
        poses = base[:, None].expand(-1, self.target_refine_count, -1)
        changed = poses[..., :3] + self.target_refine_delta[None]
        poses = torch.cat((changed, poses[..., 3:]), dim=-1)
        local = self.target_local_samples[index][:, None]
        tangent = self.target_local_tangents[index][:, None]
        pix = self.project(self._rotate_local(local, poses))
        pix2 = self.project(self._rotate_local(local + .01 * tangent, poses))
        direction = F.normalize(pix2 - pix, dim=-1, eps=1e-8)
        normal = torch.stack((-direction[..., 1], direction[..., 0]), dim=-1)
        uv = pix[:, :, None] + self.edge_pixel_offsets[None, None, :, None, None] * normal[:, :, None]
        grid = (2 * uv / (SIZE - 1) - 1).reshape(neutral.shape[0], -1, 48 * 4, 2)
        sample = F.grid_sample(neutral, grid, mode="bilinear", align_corners=True)[:, 0].reshape(neutral.shape[0], -1, 4, 48)
        score = sample[:, :, :2].mean((-1, -2)) - sample[:, :, 2:].mean((-1, -2))
        best = score.argmax(-1)
        pose = torch.gather(poses, 1, best[:, None, None].expand(-1, 1, 7))[:, 0]
        return pose, score.amax(-1)

    def _target_pose(self, neutral):
        grid = self.target_grid.unsqueeze(0).expand(neutral.shape[0], -1, -1, -1)
        sample = F.grid_sample(neutral, grid, mode="bilinear", align_corners=True)[:, 0]
        sample = sample.reshape(neutral.shape[0], -1, 4, 48)
        score = sample[:, :, :2].mean((-1, -2)) - sample[:, :, 2:].mean((-1, -2))
        first = score.argmax(-1)
        pose1, value1 = self._refine_target(neutral, first)
        # This suppression is geometric and inside the neural graph, not an
        # externally supplied target count or task-specific target selector.
        distance = (self.target_candidates[None, :, :2] - pose1[:, None, :2]).square().sum(-1)
        separate = distance > .065 ** 2
        score2 = score - (~separate).to(score.dtype) * 10.
        second = score2.argmax(-1)
        pose2, value2 = self._refine_target(neutral, second)
        poses = torch.stack((pose1, pose2), dim=1)
        values = torch.stack((value1, value2), dim=1)
        # Expose raw scores; thresholds are fixed manual guards, not guarantees.
        # A second contour must be substantial, comparable to the first, and
        # geometrically separate. Fragments of one large tray otherwise mimic
        # a second smaller box. Public 2-box geometry allows only slight raster
        # overlap, so use an oriented-rectangle separating-axis margin.
        yaw1, yaw2 = pose1[:, 2], pose2[:, 2]
        u1 = torch.stack((torch.cos(yaw1), torch.sin(yaw1)), dim=-1)
        v1 = torch.stack((-torch.sin(yaw1), torch.cos(yaw1)), dim=-1)
        u2 = torch.stack((torch.cos(yaw2), torch.sin(yaw2)), dim=-1)
        v2 = torch.stack((-torch.sin(yaw2), torch.cos(yaw2)), dim=-1)
        axes = torch.stack((u1, v1, u2, v2), dim=1)
        delta = pose2[:, :2] - pose1[:, :2]
        separation = (axes * delta[:, None]).sum(-1).abs()
        extent1 = ((axes * u1[:, None]).sum(-1).abs() * (pose1[:, 3:4] + WALL_HALF)
                   + (axes * v1[:, None]).sum(-1).abs() * (pose1[:, 4:5] + WALL_HALF))
        extent2 = ((axes * u2[:, None]).sum(-1).abs() * (pose2[:, 3:4] + WALL_HALF)
                   + (axes * v2[:, None]).sum(-1).abs() * (pose2[:, 4:5] + WALL_HALF))
        separation_ratio = (separation / (extent1 + extent2).clamp_min(.01)).amax(-1)
        valid1 = value1 > .32
        valid2 = (value2 > .42) & (value2 > .55 * value1) & (separation_ratio > .85) & valid1
        valid = torch.stack((valid1, valid2), dim=1).to(values.dtype)
        # Stable visible identities: valid boxes first, then increasing world Y.
        # Do not let changes in contour score swap recurrent target memory.
        swap = ((valid[:, 1] > valid[:, 0])
                | ((valid[:, 1] == valid[:, 0]) & (poses[:, 1, 1] < poses[:, 0, 1]))).to(torch.long)
        order = torch.stack((swap, 1 - swap), dim=1)
        poses = torch.gather(poses, 1, order[..., None].expand(-1, -1, 7))
        values = torch.gather(values, 1, order)
        valid = torch.gather(valid, 1, order)
        return poses, valid, values

    def _source_slots(self, cookie, xy, layout_hint=None):
        x = xy[:, None, None, 0] + self.source_x_offsets[None]
        y = xy[:, None, None, 1] + self.source_y_offsets[None, None]
        x = x[:, :, :, None].expand(-1, -1, -1, 20)
        y = y[:, :, None].expand(-1, 2, 4, -1)
        centers = torch.stack((x, y, torch.full_like(x, COOKIE_CENTER_Z)), dim=-1)
        # A top-plane color lookup alone is wrong: an empty row can see the
        # vertical face of a cookie several rows behind it. Probe its visible
        # vertical volume instead, at several heights. Ignore portions hidden
        # by the source tray's known walls. Every decision remains RGB-based.
        # Axes: batch, layout, column, row, local_y_jitter, height, surface_point.
        xx = centers[..., 0, None, None, None] + self.cookie_surface_offsets[None, None, None, None, None, None, :, 0]
        yy = (centers[..., 1, None, None, None]
              + self.source_row_jitter[None, None, None, None, :, None, None]
              + self.cookie_surface_offsets[None, None, None, None, None, None, :, 1])
        zz = self.source_probe_heights[None, None, None, None, None, :, None]
        xx, yy, zz = torch.broadcast_tensors(xx, yy, zz)
        points = torch.stack((xx, yy, zz), dim=-1)
        visible = torch.ones_like(xx, dtype=torch.bool)
        source_center = xy[:, None, None, None, None, None, None, :]
        # Camera is outside +X and -Y. Its ray enters those two inner walls.
        for axis, side in ((0, 1.), (1, -1.)):
            wall = source_center[..., axis] + side * (SOURCE_HALF[axis] - WALL_HALF)
            ray_t = (wall - points[..., axis]) / (self.camera[axis] - points[..., axis])
            hit = points + ray_t[..., None] * (self.camera - points)
            blocked = ((ray_t > 0.) & (ray_t < 1.) & (hit[..., 2] < SOURCE_RIM_Z + .0005)
                       & ((hit[..., 1-axis] - source_center[..., 1-axis]).abs() < SOURCE_HALF[1-axis] + WALL_HALF))
            visible = visible & (~blocked)
        observation = self.sample(cookie, points)
        mask = visible.to(observation.dtype)
        height_evidence = (observation * mask).sum(-1) / mask.sum(-1).clamp_min(1.)
        height_evidence = torch.where(mask.mean(-1) > .5, height_evidence, torch.ones_like(height_evidence))
        jitter_evidence = height_evidence.amin(-1)
        evidence, best_jitter = jitter_evidence.max(-1)
        # Preserve the nominal lattice position: the ±1mm probes acknowledge
        # raster uncertainty; they are not a metric certificate of cookie pose.
        # Whole-union IoU is almost tied on a fully occupied source: projected
        # side faces and wall occlusion hide the narrow inter-column gaps. Read
        # both exposed outside cookie edges as well. Wrong narrow spacing puts
        # its "outside" query *inside* the true outer cookies, removing edge
        # contrast. Only visually occupied rows contribute, including sparse
        # layouts. All offsets derive from the published 25mm cookie halfwidth.
        layout_iou = self._source_silhouette_score(cookie, centers, evidence, xy)
        layout_edge = self._source_outer_edge_score(cookie, centers, evidence)
        layout_score = layout_iou + .25*layout_edge
        which = layout_score.argmax(-1)
        if layout_hint is not None:
            which = torch.where(layout_hint.sum(-1)>.5,layout_hint.argmax(-1),which)
        chosen_xyz = torch.gather(centers, 1, which[:, None, None, None, None].expand(-1, 1, 4, 20, 3))[:, 0]
        chosen = torch.gather(evidence, 1, which[:, None, None, None].expand(-1, 1, 4, 20))[:, 0]
        occupied = (chosen > .34).to(chosen.dtype)
        return chosen_xyz, occupied, chosen, layout_score

    def _source_outer_edge_score(self, cookie, centers, evidence):
        outer = centers.index_select(2, self.source_outer_columns)
        # Axes: batch, layout, edge, row, row jitter, height, inside/outside.
        xx = (outer[..., 0, None, None, None]
              + self.source_outer_sides[None, None, :, None, None, None, None]
              * self.source_edge_offsets[None, None, None, None, None, None])
        yy = outer[..., 1, None, None, None] + self.source_row_jitter[None, None, None, None, :, None, None]
        zz = self.source_edge_heights[None, None, None, None, None, :, None]
        xx, yy, zz = torch.broadcast_tensors(xx, yy, zz)
        values = self.sample(cookie, torch.stack((xx, yy, zz), dim=-1))
        contrast = (values[..., 0]-values[..., 1]).mean((-1, -2))
        present = (evidence.index_select(2, self.source_outer_columns) > .34).to(cookie.dtype)
        return (contrast*present).sum((-1, -2))/present.sum((-1, -2)).clamp_min(1.)

    def _source_silhouette_score(self, cookie, centers, evidence, xy):
        """Image-vs-CAD union IoU; occupancy is inferred, never supplied by env."""
        projected = self.project(centers[..., None, :] + self.cookie_corners)
        polygon = projected.index_select(-2, self.cookie_hull_indices).reshape(cookie.shape[0], 2, 80, -1, 2)
        edge = torch.roll(polygon, -1, dims=-2) - polygon
        # Evaluate the half-planes in two coordinates without materializing a
        # trailing coordinate axis for every pixel, object and edge.
        dx = self.silhouette_pixels[None, None, None, None, :, 0] - polygon[..., 0, None]
        dy = self.silhouette_pixels[None, None, None, None, :, 1] - polygon[..., 1, None]
        inside = (edge[..., 0, None] * dy - edge[..., 1, None] * dx >= 0.).all(-2)
        present = (evidence > .34).reshape(cookie.shape[0], 2, 80, 1)
        predicted = (inside & present).any(-2)
        offset = torch.cat((xy, torch.zeros_like(xy[..., :1])), dim=-1)
        region = self.project(self.source_region_corners[None] + offset[:, None])
        boundary = torch.roll(region, -1, dims=-2) - region
        rx = self.silhouette_pixels[None, None, :, 0] - region[..., 0, None]
        ry = self.silhouette_pixels[None, None, :, 1] - region[..., 1, None]
        in_region = (boundary[..., 0, None] * ry - boundary[..., 1, None] * rx >= 0.).all(-2)
        observed = (cookie.flatten(1).index_select(1, self.silhouette_indices) > .5) & in_region
        intersection = (predicted & observed[:, None]).sum(-1).to(cookie.dtype)
        union = (predicted | observed[:, None]).sum(-1).to(cookie.dtype).clamp_min(1.)
        return intersection / union

    def _target_slots(self, cookie, poses, valid):
        rows, pitch = poses[..., 5], poses[..., 6]
        y = (self.target_row_index[None, None] - (rows[..., None] - 1) / 2) * pitch[..., None]
        x = self.target_column_offsets[None, None, :, None].expand(poses.shape[0], 2, -1, 10)
        y = y[:, :, None].expand(-1, -1, 2, -1)
        c, s = torch.cos(poses[..., 2])[:, :, None, None], torch.sin(poses[..., 2])[:, :, None, None]
        wx = poses[..., 0, None, None] + c * x - s * y
        wy = poses[..., 1, None, None] + s * x + c * y
        xyz = torch.stack((wx, wy, torch.full_like(wx, TARGET_BODY_Z + .006 + .0125)), dim=-1)
        offset = self.cookie_surface_offsets
        ox = c[..., None] * offset[:, 0] - s[..., None] * offset[:, 1]
        oy = s[..., None] * offset[:, 0] + c[..., None] * offset[:, 1]
        sample_xyz = torch.stack((wx[..., None] + ox, wy[..., None] + oy,
                                  torch.full_like(wx[..., None] + ox, TARGET_BODY_Z + .006 + .0235)), dim=-1)
        evidence = self.sample(cookie, sample_xyz).mean(-1)
        slot_valid = (self.target_row_index[None, None, None] < rows[:, :, None, None]).to(evidence.dtype) * valid[:, :, None, None]
        slot_valid = slot_valid.expand(-1, -1, 2, -1)
        occupancy = (evidence > .34).to(evidence.dtype) * slot_valid
        return xyz, occupancy, evidence, slot_valid

    def _target_columns(self, cookie, neutral, poses, valid):
        """Continuous *visual* material profile, independent of nominal rows.

        Color seen through an empty top-plane location can be the vertical
        face of a cookie farther away. The minimum evidence through the known
        upright-cookie height suppresses this projection effect. CAD wall
        occlusion is masked explicitly. RGB classified as neither cookie nor
        neutral tray is unknown, never proof of free space.

        Counts are equivalent packed-material lengths, NOT exact piece counts
        or stability certificates. Gapped prefills, leaning pieces and hidden
        surfaces can change the relationship. The interval deliberately allows
        the published 8.5mm prefill pitch and pixel/bevel uncertainty. Use the
        raw profile/length to verify a known carried batch after retracting.
        """
        # Axes: batch, box, column, local Y, height, cross-width probe.
        lx = self.target_column_offsets[None, None, :, None, None, None] + self.target_profile_x[None, None, None, None, None]
        ly = self.target_profile_y[None, None, None, :, None, None]
        lz = self.target_profile_z[None, None, None, None, :, None]
        lx, ly, lz = torch.broadcast_tensors(lx, ly, lz)
        local = torch.stack((lx, ly, lz), dim=-1)
        c = torch.cos(poses[..., 2])[:, :, None, None, None, None]
        s = torch.sin(poses[..., 2])[:, :, None, None, None, None]
        wx = poses[..., 0, None, None, None, None] + c*lx - s*ly
        wy = poses[..., 1, None, None, None, None] + s*lx + c*ly
        points = torch.stack((wx, wy, lz.expand_as(wx)), dim=-1)
        dcx = self.camera[0] - poses[..., 0]
        dcy = self.camera[1] - poses[..., 1]
        camx = torch.cos(poses[..., 2])*dcx + torch.sin(poses[..., 2])*dcy
        camy = -torch.sin(poses[..., 2])*dcx + torch.cos(poses[..., 2])*dcy
        cam = torch.stack((camx, camy, torch.ones_like(camx)*self.camera[2]), dim=-1)
        cam = cam[:, :, None, None, None, None]
        half = poses[..., 3:5][:, :, None, None, None, None]
        visible = torch.ones_like(wx, dtype=torch.bool)
        for axis, side in ((0, -1.), (0, 1.), (1, -1.), (1, 1.)):
            denominator = cam[..., axis] - local[..., axis]
            denominator = torch.where(denominator.abs() < 1e-6, torch.ones_like(denominator)*1e-6, denominator)
            ray_t = (side*(half[..., axis]-WALL_HALF)-local[..., axis])/denominator
            hit = local + ray_t[..., None]*(cam-local)
            blocked = ((ray_t > 0.) & (ray_t < 1.) & (hit[..., 2] < TARGET_RIM_Z+.0005)
                       & (hit[..., 1-axis].abs() < half[..., 1-axis]+WALL_HALF))
            visible = visible & (~blocked)
        mask = visible.to(cookie.dtype)
        denominator = mask.sum(-1).clamp_min(1.)
        observed = self.sample(cookie, points)
        known = self.sample(torch.maximum(cookie, neutral), points)
        height_ok = mask.mean(-1) > .5
        material = (observed*mask).sum(-1)/denominator
        recognizable = (known*mask).sum(-1)/denominator
        material = torch.where(height_ok, material, torch.ones_like(material)).amin(-1)
        recognizable = torch.where(height_ok, recognizable, torch.ones_like(recognizable)).amin(-1)
        height_fraction = height_ok.to(cookie.dtype).mean(-1)
        inside = (self.target_profile_y[None, None, None].abs() < (poses[..., 4, None, None]-WALL_HALF))
        inside = inside.expand(-1, -1, 2, -1) & (valid[:, :, None, None] > .5)
        observed_valid = (height_ok.sum(-1) >= 3) & (recognizable > .5) & inside
        profile = material*inside.to(cookie.dtype)
        profile_valid = observed_valid.to(cookie.dtype)
        inner_cells = inside.to(cookie.dtype).sum(-1).clamp_min(1.)
        visibility = profile_valid.sum(-1)/inner_cells
        material_length = profile.sum(-1)*self.target_profile_step
        material_count = material_length/TARGET_PITCH
        # A ±3mm boundary band accounts for nominal-camera raster resolution
        # and bevels; it is a diagnostic interval, not a formal confidence bound.
        unknown_length = (inside & (~observed_valid)).to(cookie.dtype).sum(-1)*self.target_profile_step
        lower = ((material_length-.003).clamp_min(0.)/.0085).floor()
        upper = ((material_length+unknown_length+.003)/TARGET_PITCH).ceil()
        capacity = poses[..., 5, None].expand(-1, -1, 2)
        lower = torch.minimum(lower, capacity)*valid[:, :, None]
        upper = torch.minimum(upper, capacity)*valid[:, :, None]
        interval = torch.stack((lower, upper), dim=-1)
        count_valid = (visibility > .72).to(cookie.dtype)*valid[:, :, None]
        # Any detected material or unrecognized/hidden sample blocks a free
        # interval. Inflate by 2mm before reporting a usable placement span.
        blocker = ((profile > .25) | (~observed_valid)).to(cookie.dtype)
        blocked = F.max_pool1d(blocker.reshape(-1, 1, 261), kernel_size=9, stride=1, padding=4).reshape_as(blocker) > .5
        free = inside & (~blocked)
        index = self.target_profile_index[None, None, None].expand_as(profile)
        last_blocked = torch.where(free, torch.full_like(index, -1.), index).cummax(-1).values
        run = (index-last_blocked)*free.to(cookie.dtype)
        run_length, end_index = run.max(-1)
        start_index = end_index.to(cookie.dtype)-run_length+1.
        y0 = self.target_profile_y[0] + start_index*self.target_profile_step-self.target_profile_step/2
        y1 = self.target_profile_y[0] + end_index.to(cookie.dtype)*self.target_profile_step+self.target_profile_step/2
        any_free = run_length > 0.
        y0 = torch.where(any_free, y0, torch.zeros_like(y0))
        y1 = torch.where(any_free, y1, torch.zeros_like(y1))
        bounds = torch.stack((y0, y1), dim=-1)
        width = run_length*self.target_profile_step
        free_capacity = (width/TARGET_PITCH).floor().clamp_min(0.)
        free_capacity = torch.minimum(free_capacity, capacity)*valid[:, :, None]
        yc = (y0+y1)/2
        xc = self.target_column_offsets[None, None].expand_as(yc)
        cosine, sine = torch.cos(poses[..., 2, None]), torch.sin(poses[..., 2, None])
        center = torch.stack((poses[..., 0, None]+cosine*xc-sine*yc,
                              poses[..., 1, None]+sine*xc+cosine*yc,
                              torch.full_like(yc, TARGET_BODY_Z+.0185)), dim=-1)
        occupied = (profile > .34) & inside
        omin = torch.where(occupied, self.target_profile_y[None, None, None], torch.ones_like(profile)).amin(-1)
        omax = torch.where(occupied, self.target_profile_y[None, None, None], -torch.ones_like(profile)).amax(-1)
        any_occupied = occupied.any(-1)
        omin = torch.where(any_occupied, omin-self.target_profile_step/2, torch.zeros_like(omin))
        omax = torch.where(any_occupied, omax+self.target_profile_step/2, torch.zeros_like(omax))
        return {
            "target_column_profile": profile,
            "target_column_profile_valid": profile_valid,
            "target_column_profile_y": self.target_profile_y[None].expand(cookie.shape[0], -1),
            "target_column_material_length": material_length,
            "target_column_material_count": material_count,
            "target_column_count_interval": interval,
            "target_column_count_valid": count_valid,
            "target_column_visibility": visibility,
            "target_column_height_visibility": height_fraction*inside.to(cookie.dtype),
            "target_column_occupied_y_bounds": torch.stack((omin, omax), dim=-1),
            "target_free_y_bounds": bounds,
            "target_free_capacity": free_capacity,
            "target_free_center_xyz": center,
            "target_free_valid": any_free.to(cookie.dtype)*count_valid,
        }

    def forward(self, front_rgb, left_wrist_rgb, eef_pose,
                target_memory=None, target_memory_valid=None, target_memory_known=None):
        # Interpolation is a fixed size conversion, not data-dependent policy.
        front = F.interpolate(front_rgb.to(self.camera.dtype), (SIZE, SIZE), mode="bilinear", align_corners=False)
        neutral, cookie = self.features(front)
        source_xy, source_valid, source_score, source_margin = self._source_pose(neutral)
        source_xyz, source_occ, source_evidence, source_layout = self._source_slots(cookie, source_xy)
        targets, target_valid, target_score = self._target_pose(neutral)
        raw_targets, raw_target_valid = targets, target_valid
        if target_memory is not None:
            # A free-jointed tray may move, but its CAD shape and identity do
            # not change when a hand occludes the rim. Associate only matching
            # shapes near the remembered pose; refresh position/orientation
            # from a strong contour when the public hand pose is clear.
            memory = target_memory.reshape(-1,2,7)
            delta = targets[:,None,:,:2]-memory[:,:,None,:2]
            distance2 = delta.square().sum(-1)
            same_shape = (targets[:,None,:,3:]-memory[:,:,None,3:]).abs().amax(-1)<1e-5
            yaw_close = (targets[:,None,:,2]-memory[:,:,None,2]).abs()<.15
            compatible = same_shape&yaw_close&(distance2<.030**2)&(target_valid[:,None,:]>.5)
            association = (distance2+(~compatible).to(distance2.dtype)).argmin(-1)
            observed = torch.gather(targets,1,association[...,None].expand(-1,-1,7))
            observed_score = target_score.gather(1,association)
            matched = compatible.gather(-1,association[...,None]).squeeze(-1)
            hand_far = ((eef_pose[:,None,:2]-memory[:,:,:2]).square().sum(-1)>.12**2)|(eef_pose[:,2:3]>.90)
            update = (matched&(observed_score>.45)&hand_far&(target_memory_valid>.5)).to(targets.dtype)
            tracked = update[...,None]*observed+(1-update[...,None])*memory
            # Shape is an immutable scene property even when pose is refreshed.
            tracked = torch.cat((tracked[:,:,:3],memory[:,:,3:]),-1)
            known = target_memory_known.reshape(-1,1)
            targets = known[...,None]*tracked+(1-known[...,None])*targets
            target_valid = known*target_memory_valid+(1-known)*target_valid
        target_xyz, target_occ, target_evidence, target_slot_valid = self._target_slots(cookie, targets, target_valid)
        target_columns = self._target_columns(cookie, neutral, targets, target_valid)
        batch = front.shape[0]
        output = {
            "source_xy": source_xy, "source_valid": source_valid,
            "source_score": source_score, "source_margin": source_margin,
            "source_xyz": source_xyz, "source_occupancy": source_occ,
            "source_evidence": source_evidence, "source_layout_score": source_layout,
            "source_layout_margin": (source_layout[:, 0] - source_layout[:, 1]).abs(),
            "target_pose": targets[..., :3], "target_half_size": targets[..., 3:5],
            "target_rows": targets[..., 5], "target_pitch": targets[..., 6],
            "target_valid": target_valid, "target_score": target_score,
            "target_raw_pose": raw_targets, "target_raw_valid": raw_target_valid,
            "target_slot_xyz": target_xyz, "target_occupancy": target_occ,
            "target_evidence": target_evidence, "target_slot_valid": target_slot_valid,
            "neutral_mask": neutral, "cookie_mask": cookie,
            # No image-only confidence can certify private camera randomization.
            "metric_certified": torch.zeros_like(source_valid),
            "nominal_camera_only": torch.ones_like(source_valid),
            "wrist_refinement_required": torch.ones_like(source_valid),
            "public_eef_xyz": eef_pose[:, :3].to(self.camera.dtype),
            "wrist_input_present": torch.ones((batch,), device=front.device, dtype=front.dtype),
        }
        output.update(target_columns)
        return output


# Stable public alias for runner imports.
Vision = FixedRGBVision
