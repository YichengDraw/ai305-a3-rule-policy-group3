"""Compact, hand-constructed wrist-image geometry layers.

Inputs are public RGB and measured EEF pose.  All buffers come from published
camera/gripper geometry; no scene metadata, learned tensors or simulator calls
are used.  ``valid`` means supported nominal geometry, not a certificate that
the episode's randomized camera equals its nominal calibration.  The separate
``precision_valid`` and calibration diagnostics must be respected by callers.

The source and target readers share image-space edge extraction and ray-plane
projection.  This is a compact tensor implementation of the useful geometry in
the older A1 wrist readers, not a bit-equivalent replacement of their saved graph.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _rotation(wxyz: Tensor) -> Tensor:
    q = wxyz / torch.linalg.vector_norm(wxyz, dim=-1, keepdim=True).clamp_min(1e-9)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1 - 2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1 - 2*(x*x+y*y),
    ), dim=-1).reshape(-1, 3, 3)


def _camera_basis(dtype=torch.float64) -> Tensor:
    back = torch.tensor([0., -.105, .085], dtype=dtype)
    back = back / torch.linalg.vector_norm(back)
    right = torch.tensor([1., 0., 0.], dtype=dtype)
    up = torch.linalg.cross(back, right)
    return torch.stack((right, up, back), dim=-1)


def _ray_grid(u: Tensor, v: Tensor, basis: Tensor) -> Tensor:
    u, v = torch.broadcast_tensors(u, v)
    focal = 128. / math.tan(math.radians(35.))
    ray_camera = torch.stack(((u-127.5)/focal, (127.5-v)/focal, -torch.ones_like(u)), -1)
    return ray_camera @ basis.T


class WristRefiner(nn.Module):
    """Estimate a box's horizontal pose from its visible outside rim.

    Constructor ``kind`` is a fixed architectural choice, ``source`` or
    ``target``. Source boxes have fixed world yaw; the reader therefore retains
    their supplied yaw and prioritizes the two negative outside walls as in the
    successful legacy near-source view. Target boxes may rotate, so their line
    orientations also refine yaw.

    forward:
        rgb: [B,3,256,256], RGB intensities 0..255 (uint8 is accepted).
        eef: [B,7], world XYZ and WXYZ of the published L_eef site.
        coarse_xy: [B,2], an observed/retained coarse box center.
        box_half_xy: [B,2], official wall-center half dimensions, before adding
            the 0.006 m outer half-wall extension.
        plane_z: [B,1], rim height: source .776; resting target .77575.
        yaw_prior: [B,1], coarse world yaw, zero for unrotated source boxes.

    The module returns the coarse pose unchanged when its image support is
    invalid. A target may return a partial update: ``axis_valid`` refers to the
    refined *box-local* axes, and ``full_valid`` distinguishes complete pose
    support. An unobserved local coordinate is preserved from the coarse pose.
    No timestep, task ID, seed or private randomization is an input.
    """

    def __init__(self, kind: str = "target", association_m: float = .030,
                 min_support: int = 4, residual_limit_m: float = .0025):
        super().__init__()
        if kind not in ("source", "target"):
            raise ValueError("kind must be source or target")
        self.kind = kind
        self.association_m = float(association_m)
        self.min_support = int(min_support)
        self.residual_limit_m = float(residual_limit_m)
        rows = torch.arange(8, 248, 4)
        scan = torch.arange(2, 254)
        basis = _camera_basis()
        h = _ray_grid(scan.double()[None]-.5, rows.double()[:, None], basis)
        v = _ray_grid(rows.double()[:, None], scan.double()[None]-.5, basis)
        focal = 128. / math.tan(math.radians(35.))
        horizontal_derivative = (basis[:, 0]/focal).expand(len(rows), len(scan), 3)
        vertical_derivative = (-basis[:, 1]/focal).expand(len(rows), len(scan), 3)
        self.register_buffer("rows", rows)
        self.register_buffer("scan", scan)
        self.register_buffer("rays", torch.cat((h, v), dim=0))
        self.register_buffer("ray_pixel_derivative", torch.cat((horizontal_derivative, vertical_derivative), dim=0))
        # The camera is .045 m along flange Y, whereas public EEF is .145 m.
        self.register_buffer("camera_eef", torch.tensor([0., -.100, .085], dtype=torch.float64))

    def _edges(self, rgb: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        red, green, blue = rgb.unbind(dim=1)
        hi = rgb.amax(dim=1)
        lo = rgb.amin(dim=1)
        gray = (hi-lo < 38.) & (hi > 65.) & (hi < 250.) & (blue+11. > red)
        wood = (red-green > 12.) & (green-blue > 8.) & (red > 50.)
        light = gray & (hi > 127.5)
        dark = gray & (hi <= 127.5)

        def scans(mask):
            return torch.cat((mask.index_select(1, self.rows),
                              mask.transpose(1, 2).index_select(1, self.rows)), dim=1)

        def transition(a, b):
            return (a.index_select(-1, self.scan-2) & a.index_select(-1, self.scan-1)
                    & b.index_select(-1, self.scan) & b.index_select(-1, self.scan+1))

        g, w, l, d = scans(gray), scans(wood), scans(light), scans(dark)
        return transition(g, w), transition(w, g), transition(l, d), transition(d, l)

    def _project(self, eef: Tensor, plane_z: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        rotation = _rotation(eef[:, 3:])
        origin = eef[:, :3] + torch.einsum("bij,j->bi", rotation, self.camera_eef.to(eef))
        rays = self.rays.to(eef)
        derivative = self.ray_pixel_derivative.to(eef)
        direction = torch.einsum("bij,lkj->blki", rotation, rays)
        slope = torch.einsum("bij,lkj->blki", rotation, derivative)
        down = -direction[..., 2]
        height = origin[:, 2:3]-plane_z
        safe_down = down.clamp_min(.10)
        distance = height[:, None] / safe_down
        xy = origin[:, None, None, :2] + direction[..., :2]*distance[..., None]
        # Derivative of d_xy/(-d_z) wrt the scanned image coordinate.
        dxy = height[:, None, :, None] * (slope[..., :2]*safe_down[..., None]
                + direction[..., :2]*slope[..., 2:3]) / safe_down[..., None].square()
        route = (down > .25) & (down < 1.6) & (distance > .015) & (distance < .45)
        return xy, dxy, route, height

    def _fit(self, normal: Tensor, tangent: Tensor, hits: Tensor) -> tuple[Tensor, ...]:
        # A scanline with more than one plausible edge is ambiguous and casts
        # no vote. This avoids averaging a rim with a separate finger boundary.
        unique = hits.sum(dim=-1) == 1
        n = (normal*hits.to(normal.dtype)).sum(dim=-1)
        t = (tangent*hits.to(normal.dtype)).sum(dim=-1)
        weights = unique.to(normal.dtype)
        slope = torch.zeros_like(weights[:, :1])
        intercept = slope
        for _ in range(3):
            count = weights.sum(dim=-1, keepdim=True).clamp_min(1.)
            mean_n = (weights*n).sum(dim=-1, keepdim=True)/count
            mean_t = (weights*t).sum(dim=-1, keepdim=True)/count
            var = (weights*(t-mean_t).square()).sum(dim=-1, keepdim=True)
            covariance = (weights*(t-mean_t)*(n-mean_n)).sum(dim=-1, keepdim=True)
            slope = covariance/var.clamp_min(1e-8)
            intercept = mean_n-slope*mean_t
            residual = n-intercept-slope*t
            weights = weights*(residual.abs() < .006).to(weights.dtype)
        count = weights.sum(dim=-1, keepdim=True)
        residual = n-intercept-slope*t
        rms = torch.sqrt((weights*residual.square()).sum(dim=-1, keepdim=True)/count.clamp_min(1.))
        lo = torch.where(weights > 0, t, torch.full_like(t, 2.)).amin(dim=-1, keepdim=True)
        hi = torch.where(weights > 0, t, torch.full_like(t, -2.)).amax(dim=-1, keepdim=True)
        span = (hi-lo).clamp_min(0.)
        valid = ((count >= self.min_support) & (span > .020)
                 & (rms < self.residual_limit_m) & (slope.abs() < .36))
        return intercept, slope, count, span, rms, valid

    def _target_pose(self, eef: Tensor, coarse_xy: Tensor, outer_half: Tensor,
                     plane_z: Tensor, yaw_prior: Tensor, height: Tensor,
                     intercept: Tensor, slopes: Tensor, counts: Tensor,
                     spans: Tensor, residuals: Tensor, raw_sides: Tensor,
                     seam_used: Tensor) -> dict[str, Tensor]:
        """Fuse supported coordinates without inventing an occluded coordinate.

        Opposing, size-consistent rails determine orientation before isolated
        edges are considered.  A single erroneous end seam therefore cannot
        rotate the two well-observed long rails.  Partial updates are allowed
        only on an axis with especially strong *opposing* edge evidence.
        """
        angles = torch.cat((-slopes[:, :2].atan(), slopes[:, 2:].atan()), dim=-1)
        quality = 1./(1.+(residuals/self.residual_limit_m).square())
        raw_weight = raw_sides.to(eef.dtype)*counts*spans.clamp(max=.12)*quality
        pair_weight = raw_weight.reshape(-1, 2, 2)
        pair_angles = angles.reshape(-1, 2, 2)
        pair_angle = (pair_weight*pair_angles).sum(-1)/pair_weight.sum(-1).clamp_min(1e-6)
        pair_disagreement = (pair_angles[..., 0]-pair_angles[..., 1]).abs()
        raw_pair = raw_sides.reshape(-1, 2, 2).all(-1)
        raw_width = torch.stack((intercept[:, 1]-intercept[:, 0],
                                 intercept[:, 3]-intercept[:, 2]), dim=-1)*pair_angle.cos()
        raw_width_error = (raw_width-2*outer_half).abs()
        trustworthy_pair = (raw_pair & (pair_disagreement < .035)
                            & (raw_width_error < .008)
                            & (spans.reshape(-1, 2, 2).amin(-1) > .025))
        pair_strength = pair_weight.sum(-1)*trustworthy_pair.to(eef.dtype)
        # Two contradictory opposing pairs are not resolved by picking the
        # larger one: neither can establish a trustworthy shared box frame.
        pair_conflict = (trustworthy_pair.all(-1, keepdim=True)
                         & ((pair_angle[:, :1]-pair_angle[:, 1:2]).abs() >= .040))
        has_pair = trustworthy_pair.any(-1, keepdim=True) & (~pair_conflict)
        pair_delta = (pair_strength*pair_angle).sum(-1, keepdim=True)/pair_strength.sum(-1, keepdim=True).clamp_min(1e-6)

        # If only adjacent sides are visible, require two mutually consistent
        # directions. This is still a full-pose observation, never a license to
        # infer an unobserved axis from one isolated line.
        angle_agreement = ((angles[:, :, None]-angles[:, None, :]).abs() < .045)
        angle_agreement = angle_agreement & raw_sides[:, :, None] & raw_sides[:, None, :]
        consensus_score = (angle_agreement.to(eef.dtype)*raw_weight[:, None]).sum(-1)
        best = consensus_score.argmax(dim=-1)
        selected = angle_agreement.gather(1, best[:, None, None].expand(-1, 1, 4)).squeeze(1)
        consensus_weight = selected.to(eef.dtype)*raw_weight
        consensus_delta = (consensus_weight*angles).sum(-1, keepdim=True)/consensus_weight.sum(-1, keepdim=True).clamp_min(1e-6)
        adjacent_valid = selected[:, :2].any(-1, keepdim=True) & selected[:, 2:].any(-1, keepdim=True)
        yaw_valid = (has_pair | adjacent_valid) & (~pair_conflict)
        delta = torch.where(has_pair, pair_delta, consensus_delta)
        delta = torch.where(yaw_valid, delta, torch.zeros_like(delta))
        angle_difference = (angles-delta).abs()
        sides = raw_sides & (angle_difference < .045) & yaw_valid
        weight = raw_weight*sides.to(eef.dtype)
        cosine = delta.cos()

        # Each line intercept directly measures a center coordinate in the
        # refined box frame after multiplication by cos(delta). Thus a Y-only
        # update preserves the prior center's X coordinate in that same frame.
        signs = torch.stack((-outer_half[:, 0], outer_half[:, 0],
                             -outer_half[:, 1], outer_half[:, 1]), dim=-1)
        center_observations = intercept*cosine-signs
        axis_weights = weight.reshape(-1, 2, 2)
        axis_strength = axis_weights.sum(-1)
        center_components = (axis_weights*center_observations.reshape(-1, 2, 2)).sum(-1)/axis_strength.clamp_min(1e-6)
        opposite = sides.reshape(-1, 2, 2).all(-1)
        widths = torch.stack((intercept[:, 1]-intercept[:, 0],
                              intercept[:, 3]-intercept[:, 2]), dim=-1)*cosine
        width_error = (widths-2*outer_half).abs()
        width_ok = (~opposite) | (width_error < .008)
        angle_error = torch.where(sides, angle_difference, torch.zeros_like(angles)).amax(-1, keepdim=True)
        finite = (torch.isfinite(eef).all(-1, keepdim=True)
                  & torch.isfinite(center_components).all(-1, keepdim=True)
                  & (torch.linalg.vector_norm(eef[:, 3:], dim=-1, keepdim=True) > .9))
        view_valid = finite & (height > .035) & (height < .40) & yaw_valid
        supported_axis = ((axis_strength > 0) & (center_components.abs() < .035)
                          & width_ok & view_valid)
        full_valid = supported_axis.all(-1, keepdim=True)
        pair_precision = (opposite & (width_error < .0035) & (pair_disagreement < .025)
                          & (counts.reshape(-1, 2, 2).amin(-1) >= 6)
                          & (spans.reshape(-1, 2, 2).amin(-1) > .030)
                          & (residuals.reshape(-1, 2, 2).amax(-1) < .0018))
        # A partial update must carry its own stronger size/orientation check;
        # full poses may also use a mutually consistent adjacent corner.
        axis_valid = supported_axis & (full_valid | pair_precision)
        valid = axis_valid.any(-1, keepdim=True)
        full_valid = axis_valid.all(-1, keepdim=True)
        axis_precision_valid = axis_valid & pair_precision
        precision_valid = full_valid & axis_precision_valid.all(-1, keepdim=True)
        safe_components = torch.where(axis_valid, center_components, torch.zeros_like(center_components))
        refined_yaw = yaw_prior+delta
        c, s = refined_yaw.cos(), refined_yaw.sin()
        axis_x, axis_y = torch.cat((c, s), -1), torch.cat((-s, c), -1)
        basis = torch.stack((axis_x, axis_y), dim=-1)
        update = safe_components[:, :1]*axis_x+safe_components[:, 1:2]*axis_y
        safe_xy = coarse_xy+update
        safe_yaw = torch.where(valid, refined_yaw, yaw_prior)
        axis_confidence = (axis_strength/1.5).clamp(0., 1.)*axis_valid.to(eef.dtype)
        confidence = axis_confidence.sum(-1, keepdim=True)/axis_valid.sum(-1, keepdim=True).clamp_min(1)
        raw_update = center_components[:, :1]*axis_x+center_components[:, 1:2]*axis_y
        return {
            "xy": safe_xy, "yaw": safe_yaw, "valid": valid,
            "full_valid": full_valid, "partial_valid": valid & (~full_valid),
            "axis_valid": axis_valid, "axis_precision_valid": axis_precision_valid,
            "precision_valid": precision_valid, "yaw_valid": yaw_valid & valid,
            "confidence": confidence, "axis_confidence": axis_confidence,
            "basis_world": basis, "delta_local": safe_components,
            "delta_world_xy": update,
            "rim_center_xyz": torch.cat((safe_xy, plane_z), dim=-1),
            "raw_xy": coarse_xy+raw_update, "raw_yaw": refined_yaw,
            "side_valid": sides, "raw_side_valid": raw_sides,
            "side_support": counts, "side_span_m": spans, "side_residual_m": residuals,
            "side_angle_delta_rad": angles, "side_intercept_m": intercept,
            "seam_used": seam_used, "side_rejected_by_angle": raw_sides & (~sides),
            "opposite_width_error_m": width_error, "opposite_width_supported": opposite,
            "pair_angle_disagreement_rad": pair_disagreement,
            "trustworthy_opposite_pair": trustworthy_pair,
            "angle_disagreement_rad": angle_error,
            "raw_angle_disagreement_rad": torch.where(raw_sides, angle_difference, torch.zeros_like(angles)).amax(-1, keepdim=True),
            "calibration_consistent": valid & (~pair_conflict),
            "pair_conflict": pair_conflict,
            "nominal_camera_error_bound_m": .003*math.sqrt(3.) + height.abs()*
                (math.tan(math.radians(math.sqrt(3.))) + .08),
        }

    def forward(self, rgb: Tensor, eef: Tensor, coarse_xy: Tensor, box_half_xy: Tensor,
                plane_z: Tensor, yaw_prior: Tensor) -> dict[str, Tensor]:
        if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, 256, 256):
            raise ValueError("wrist RGB must have shape [B,3,256,256]")
        rgb = rgb.to(dtype=eef.dtype)
        plane_z = plane_z.reshape(-1, 1).to(eef)
        yaw_prior = yaw_prior.reshape(-1, 1).to(eef)
        coarse_xy = coarse_xy.to(eef)
        outer_half = box_half_xy.to(eef)+.006
        gray_wood, wood_gray, light_dark, dark_light = self._edges(rgb)
        xy, derivatives, route, height = self._project(eef, plane_z)
        relative = xy-coarse_xy[:, None, None]
        cosine, sine = yaw_prior.cos(), yaw_prior.sin()
        ax = torch.cat((cosine, sine), dim=-1)
        ay = torch.cat((-sine, cosine), dim=-1)
        axes = (ax, ay)
        fits = []
        seams = []
        # Fixed four-side architecture: x-, x+, y-, y+.
        for axis, side in ((0, -1.), (0, 1.), (1, -1.), (1, 1.)):
            normal = (relative*axes[axis][:, None, None]).sum(dim=-1)
            tangent = (relative*axes[1-axis][:, None, None]).sum(dim=-1)
            step = side*(derivatives*axes[axis][:, None, None]).sum(dim=-1)
            outward_positive = step > 0
            primary = torch.where(outward_positive, gray_wood, wood_gray)
            seam = torch.where(outward_positive, light_dark, dark_light)
            near = (normal-side*outer_half[:, axis:axis+1, None]).abs() < self.association_m
            along = tangent.abs() < (outer_half[:, 1-axis:2-axis, None]-.005)
            admissible = route & near & along & (step.abs() > 1e-6)
            main = self._fit(normal, tangent, primary & admissible)
            alternate = self._fit(normal, tangent, seam & admissible)
            use_seam = (~main[-1]) & alternate[-1]
            fits.append(tuple(torch.where(use_seam, a, b) for a, b in zip(alternate, main)))
            seams.append(use_seam)
        intercept = torch.cat([f[0] for f in fits], dim=-1)
        slopes = torch.cat([f[1] for f in fits], dim=-1)
        counts = torch.cat([f[2] for f in fits], dim=-1)
        spans = torch.cat([f[3] for f in fits], dim=-1)
        residuals = torch.cat([f[4] for f in fits], dim=-1)
        sides = torch.cat([f[5] for f in fits], dim=-1)
        if self.kind == "target":
            return self._target_pose(eef, coarse_xy, outer_half, plane_z, yaw_prior, height,
                                     intercept, slopes, counts, spans, residuals, sides,
                                     torch.cat(seams, dim=-1))
        # The source yaw is fixed by the public scene construction.  Evaluate
        # each observed wall against that direction independently: an occluded
        # or slanted far-wall seam must not discard a strong near X wall.
        angles = torch.cat((-slopes[:, :2].atan(), slopes[:, 2:].atan()), dim=-1)
        raw_sides = sides
        sides = (raw_sides & (angles.abs() < .035) & (counts >= 6)
                 & (spans > .030) & (residuals < .0012))
        quality = 1./(1.+(residuals/.0012).square())
        weight = sides.to(eef.dtype)*counts*spans.clamp(max=.12)*quality
        # A published EEF point outside the coarse source footprint is not a
        # near-source view.  In transport a target wall can otherwise land in
        # the 30-mm association band of the source's front wall.
        eef_relative = eef[:, :2]-coarse_xy
        eef_local = torch.stack(((eef_relative*ax).sum(-1),
                                 (eef_relative*ay).sum(-1)), -1)
        near_source = (eef_local.abs() < outer_half+.025).all(-1, keepdim=True)
        expected = torch.stack((-outer_half[:, 0], outer_half[:, 0],
                                -outer_half[:, 1], outer_half[:, 1]), dim=-1)
        observations = intercept-expected
        # Negative outer walls are preferred when present; a far face can have
        # a lower visible silhouette than the rim plane used for projection.
        prefer = torch.stack((torch.ones_like(weight[:, 0]), (~sides[:, 0]).to(eef.dtype),
                              torch.ones_like(weight[:, 2]), (~sides[:, 2]).to(eef.dtype)), -1)
        chosen_weights = (weight*prefer).reshape(-1, 2, 2)
        strength = chosen_weights.sum(-1)
        components = (chosen_weights*observations.reshape(-1, 2, 2)).sum(-1)/strength.clamp_min(1e-6)
        pair = sides.reshape(-1, 2, 2).all(-1)
        widths = torch.stack((intercept[:, 1]-intercept[:, 0],
                              intercept[:, 3]-intercept[:, 2]), -1)
        width_error = (widths-2*outer_half).abs()
        width_ok = (~pair) | (width_error < .008)
        finite = (torch.isfinite(eef).all(-1, keepdim=True)
                  & torch.isfinite(components).all(-1, keepdim=True)
                  & (torch.linalg.vector_norm(eef[:, 3:], dim=-1, keepdim=True) > .9))
        view_valid = finite & near_source & (height > .035) & (height < .40)
        axis_valid = (strength > 0) & (components.abs() < .018) & width_ok & view_valid
        valid = axis_valid.any(-1, keepdim=True)
        full_valid = axis_valid.all(-1, keepdim=True)
        axis_precision = axis_valid & pair & (width_error < .0035)
        precision_valid = full_valid & axis_precision.all(-1, keepdim=True)
        safe_components = torch.where(axis_valid, components, torch.zeros_like(components))
        update = safe_components[:, :1]*ax+safe_components[:, 1:2]*ay
        raw_update = components[:, :1]*ax+components[:, 1:2]*ay
        safe_xy = coarse_xy+update
        axis_confidence = (strength/1.5).clamp(0., 1.)*axis_valid.to(eef.dtype)
        confidence = axis_confidence.sum(-1, keepdim=True)/axis_valid.sum(-1, keepdim=True).clamp_min(1)
        angle_error = torch.where(sides, angles.abs(), torch.zeros_like(angles)).amax(-1, keepdim=True)
        return {
            "xy": safe_xy, "yaw": yaw_prior, "valid": valid,
            "full_valid": full_valid, "partial_valid": valid & (~full_valid),
            "axis_valid": axis_valid, "axis_precision_valid": axis_precision,
            "precision_valid": precision_valid, "yaw_valid": valid,
            "confidence": confidence, "axis_confidence": axis_confidence,
            "near_source_view": near_source, "eef_in_source_frame": eef_local,
            "basis_world": torch.stack((ax, ay), -1),
            "delta_local": safe_components, "delta_world_xy": update,
            "rim_center_xyz": torch.cat((safe_xy, plane_z), dim=-1),
            "raw_xy": coarse_xy+raw_update, "raw_yaw": yaw_prior,
            "side_valid": sides, "raw_side_valid": raw_sides,
            "side_support": counts, "side_span_m": spans,
            "side_residual_m": residuals, "seam_used": torch.cat(seams, dim=-1),
            "side_angle_delta_rad": angles, "side_intercept_m": intercept,
            "side_rejected_by_angle": raw_sides & (angles.abs() >= .035),
            "opposite_width_error_m": width_error, "opposite_width_supported": pair,
            "angle_disagreement_rad": angle_error,
            "calibration_consistent": valid,
            # A single straight rail does not identify camera translation.
            # The caller may use it as nominal basic-profile localization,
            # but must not interpret it as randomized-camera certification.
            "nominal_camera_error_bound_m": .003*math.sqrt(3.) + height.abs()*
                (math.tan(math.radians(math.sqrt(3.))) + .08),
        }


class WristPadReference(nn.Module):
    """Same-image inner-pad reference for near-source lateral correction.

    This measures the displacement of visible black pad edges against their
    nominal CAD projection. It does not estimate a full camera calibration.
    Call with the cookie top plane (about .781 m for upright source pieces),
    public EEF, and public normalized opening. Invalid output correction is zero.
    """

    def __init__(self):
        super().__init__()
        dtype = torch.float64
        rows = torch.tensor([152, 156, 160, 164, 168])
        columns = torch.arange(2, 255)
        basis = _camera_basis(dtype)
        camera = torch.tensor([0., -.100, .085], dtype=dtype)
        outline = torch.tensor([(1., -.014676-.01675, -.010),
                                (1., -.014676+.01675, -.010),
                                (1., -.014676+.01675, .010),
                                (1., -.014676-.01675, .010)], dtype=dtype)
        x, y, z = ((outline-camera)@basis).unbind(-1)
        focal = 128./math.tan(math.radians(35.))
        scales, heights = focal*x/(-z), 127.5-focal*y/(-z)
        previous_v, previous_scale = heights.roll(1), scales.roll(1)
        crossing = (rows[:, None]-heights)*(rows[:, None]-previous_v) < 0
        dv = heights-previous_v
        safe_dv = torch.where(dv.abs() > 1e-9, dv, torch.ones_like(dv))
        fraction = (rows[:, None]-previous_v)/safe_dv
        scale = previous_scale+fraction*(scales-previous_scale)
        px_per_m = torch.where(crossing, scale, torch.full_like(scale, 1e6)).amin(-1)
        self.register_buffer("rows", rows)
        self.register_buffer("columns", columns)
        self.register_buffer("edge_u", columns.double()-.5)
        self.register_buffer("px_per_m", px_per_m)
        self.register_buffer("basis", basis)
        self.register_buffer("camera_eef", camera)
        self.register_buffer("side_sign", torch.tensor([-1., 1.], dtype=dtype))

    def _points(self, u: Tensor, v: Tensor, rotation: Tensor, origin: Tensor, plane_z: Tensor):
        ray = _ray_grid(u, v, self.basis.to(u))
        direction = torch.einsum("bij,blkj->blki", rotation, ray)
        down = -direction[..., 2]
        distance = (origin[:, None, None, 2]-plane_z[:, None])/down.clamp_min(.1)
        point = origin[:, None, None]+direction*distance[..., None]
        good = (down > .25) & (down < 1.6) & (distance > 0) & (distance < .5)
        return point, good

    def forward(self, rgb: Tensor, eef: Tensor, opening: Tensor, plane_z: Tensor) -> dict[str, Tensor]:
        crop = rgb.to(eef).index_select(-2, self.rows)
        hi, lo = crop.amax(dim=1), crop.amin(dim=1)
        dark = (hi < 40.) & (hi-lo < 10.)
        prev2, prev1 = dark.index_select(-1, self.columns-2), dark.index_select(-1, self.columns-1)
        current, next1 = dark.index_select(-1, self.columns), dark.index_select(-1, self.columns+1)
        left = prev2 & prev1 & (~current) & (~next1)
        right = (~prev2) & (~prev1) & current & next1
        gap = .0053616+.085*opening.reshape(-1, 1, 1).to(eef)
        nominal_u = 127.5+.5*gap*self.px_per_m.to(eef)[None, :, None]*self.side_sign.to(eef)
        near = (self.edge_u.to(eef)-nominal_u[..., None]).abs() < 16.
        candidates = torch.stack((left, right), dim=-2) & near
        left_u = torch.where(candidates[..., 0, :], self.edge_u.to(eef), -torch.ones_like(nominal_u[..., :1])*256).amax(-1)
        right_u = torch.where(candidates[..., 1, :], self.edge_u.to(eef), torch.ones_like(nominal_u[..., :1])*512).amin(-1)
        actual_u = torch.stack((left_u, right_u), -1)
        nominal_gap = nominal_u[..., 1]-nominal_u[..., 0]
        gap_error = actual_u[..., 1]-actual_u[..., 0]-nominal_gap
        row_valid = candidates.any(-1).all(-1) & (gap_error.abs() < .12*nominal_gap+2.)
        shifts = actual_u-nominal_u
        low = torch.where(row_valid[..., None], shifts, torch.full_like(shifts, 512.)).amin(1)
        high = torch.where(row_valid[..., None], shifts, torch.full_like(shifts, -512.)).amax(1)
        coherent = (high-low).amax(-1, keepdim=True) < 2.5
        rotation = _rotation(eef[:, 3:])
        origin = eef[:, :3]+torch.einsum("bij,j->bi", rotation, self.camera_eef.to(eef))
        actual_u = torch.where(row_valid[..., None], actual_u, nominal_u)
        v = self.rows.to(eef)[None, :, None].expand_as(nominal_u)
        plane_z = plane_z.reshape(-1, 1).to(eef)
        actual_points, actual_good = self._points(actual_u, v, rotation, origin, plane_z)
        nominal_points, nominal_good = self._points(nominal_u, v, rotation, origin, plane_z)
        good = row_valid & actual_good.all(-1) & nominal_good.all(-1)
        count = good.sum(-1, keepdim=True)
        weights = good.to(eef.dtype)/count.clamp_min(1)
        correction = ((nominal_points-actual_points)*weights[..., None, None]).sum(1).mean(1)
        valid = (count >= 3) & coherent & (correction.abs().amax(-1, keepdim=True) < .015)
        correction = torch.where(valid, correction, torch.zeros_like(correction))
        return {"valid": valid, "correction_world_xyz": correction,
                "correction_world_xy": correction[:, :2], "support": count,
                "pixel_shift": torch.where(row_valid[..., None], shifts, torch.zeros_like(shifts)),
                "observed_pad_uv": torch.stack((actual_u, v), -1),
                "nominal_pad_uv": torch.stack((nominal_u, v), -1)}
