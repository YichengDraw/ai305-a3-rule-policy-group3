"""Isolated affine/ReLU/strict-GT building blocks; not wired into the actor.

All parameter generation is analytic. Runtime multiplication is by fixed
coefficients, except sparse.mm with a fixed sparse weight buffer. These helpers
do not make the current vision/control graph satisfy the restricted contract.
Bounds describe real-arithmetic approximation; deployment rounding is measured
separately. Finite input values and declared static shapes are prerequisites.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import Tensor, nn


def gt0(x: Tensor) -> Tensor:
    return (x > 0).to(x.dtype)


def absolute(x: Tensor) -> Tensor:
    return torch.relu(x)+torch.relu(-x)


def clip(x: Tensor, low: float, high: float) -> Tensor:
    return low+torch.relu(x-low)-torch.relu(x-high)


def maximum(a: Tensor, b: Tensor) -> Tensor:
    return b+torch.relu(a-b)


def minimum(a: Tensor, b: Tensor) -> Tensor:
    return a-torch.relu(a-b)


def bounded_gate(bit: Tensor, value: Tensor, bound: float) -> Tensor:
    """Exact real-arithmetic bit*value on bit in {0,1}, |value| <= bound.

    Positive/negative splitting preserves small retained values more reliably
    than adding a large constant to the value before cancellation.
    """
    positive, negative = torch.relu(value), torch.relu(-value)
    return (positive-torch.relu(positive-bound*bit)
            -negative+torch.relu(negative-bound*bit))


def select(bit: Tensor, a: Tensor, b: Tensor, bound: float) -> Tensor:
    return bounded_gate(bit, a, bound)+bounded_gate(1-bit, b, bound)


class SquareFold(nn.Module):
    """Deep, narrow ReLU approximation of x^2 on [0,1].

    The k-fold tent construction is the linear interpolant on a 2^-k grid.
    0 <= output-x^2 <= 4^(-k-1) in real arithmetic. Domain violations are
    clipped for finite output and returned as a zero validity bit.
    """
    def __init__(self, folds: int = 12):
        super().__init__()
        if folds < 1 or folds > 24:
            raise ValueError("folds must lie in [1,24]")
        self.folds = int(folds)
        self.absolute_error_bound = 4.**(-folds-1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        valid = 1-gt0(gt0(-x)+gt0(x-1))
        z = clip(x, 0., 1.)
        wave, square = z, z
        for k in range(1, self.folds+1):
            wave = 2*torch.relu(wave)-4*torch.relu(wave-.5)+2*torch.relu(wave-1.)
            square = square-(4.**(-k))*wave
        return square, valid


class BoundedProduct(nn.Module):
    """Approximate ab for |a|<=A, |b|<=B, without dynamic multiplication.

    Uses AB * [square(|a/A+b/B|/2)-square(|a/A-b/B|/2)].
    Because both interpolation errors are nonnegative and <= e, the difference
    error is <= AB*e. This is a real-arithmetic bound, not a rounding bound.
    """
    def __init__(self, bound_a: float, bound_b: float, folds: int = 12):
        super().__init__()
        if min(bound_a, bound_b) <= 0:
            raise ValueError("bounds must be positive")
        self.bound_a, self.bound_b = float(bound_a), float(bound_b)
        self.square = SquareFold(folds)
        self.absolute_error_bound = bound_a*bound_b*self.square.absolute_error_bound

    def forward(self, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        valid = 1-gt0(gt0(absolute(a)-self.bound_a)+gt0(absolute(b)-self.bound_b))
        x, y = clip(a, -self.bound_a, self.bound_a)/self.bound_a, clip(b, -self.bound_b, self.bound_b)/self.bound_b
        plus, _ = self.square(absolute(.5*x+.5*y))
        minus, _ = self.square(absolute(.5*x-.5*y))
        return self.bound_a*self.bound_b*(plus-minus), valid


class AnalyticSpline(nn.Module):
    """Fixed affine-hinge-affine interpolation of one declared analytic function.

    Only construction uses numpy sin/cos/arctan/reciprocal. The forward graph
    has fixed coefficients, ReLU, strict GT, reshape and fixed-axis reduction.
    A wide domain near a reciprocal singularity is intentionally unsupported:
    choose a positive lower bound with a meaningful physical invalid guard.
    """
    def __init__(self, kind: str, lower: float, upper: float, segments: int = 256):
        super().__init__()
        if not lower < upper or segments < 1:
            raise ValueError("invalid interpolation domain")
        knots = np.linspace(lower, upper, segments+1)
        if kind == "reciprocal":
            if lower <= 0:
                raise ValueError("reciprocal requires a strictly positive domain")
            values, curvature = 1/knots, 2/lower**3
        elif kind == "sin":
            values, curvature = np.sin(knots), 1.
        elif kind == "cos":
            values, curvature = np.cos(knots), 1.
        elif kind == "atan":
            values, curvature = np.arctan(knots), 9/(8*math.sqrt(3))
        else:
            raise ValueError("unsupported analytic function")
        slopes = np.diff(values)/np.diff(knots)
        self.kind, self.lower, self.upper = kind, float(lower), float(upper)
        self.absolute_error_bound = float(curvature*((upper-lower)/segments)**2/8)
        self.register_buffer("knots", torch.tensor(knots[1:-1]))
        self.register_buffer("slope_changes", torch.tensor(np.diff(slopes)))
        self.register_buffer("slope0", torch.tensor(slopes[0]))
        self.register_buffer("intercept", torch.tensor(values[0]-slopes[0]*lower))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        valid = 1-gt0(gt0(self.lower-x)+gt0(x-self.upper))
        z = clip(x, self.lower, self.upper)
        hinges = torch.relu(z[..., None]-self.knots)
        value = self.intercept+self.slope0*z+(hinges*self.slope_changes).sum(-1)
        return value, valid


class PolygonNorm2(nn.Module):
    """Fixed affine folds approximate sqrt(a^2+b^2), from the legacy norm.

    Relative underestimation <= 1-cos(pi/2^(folds+1)), in real arithmetic.
    """
    def __init__(self, folds: int = 10):
        super().__init__()
        if folds < 1:
            raise ValueError("folds must be positive")
        self.folds = int(folds)
        self.relative_error_bound = 1-math.cos(math.pi/(2**(folds+1)))
        self.coefficients = tuple((math.cos(math.pi/(2**(i+1))),
                                   math.sin(math.pi/(2**(i+1)))) for i in range(1, folds+1))

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        x, y = absolute(a), absolute(b)
        for cosine, sine in self.coefficients:
            x, y = cosine*x+sine*y, absolute(cosine*y-sine*x)
        return x


class FirstMaximum(nn.Module):
    """Static tournament maximum and one-hot selection, with no dynamic gather.

    Ties choose the first fixed input position. Callers requiring geometric
    lexicographic ties must put candidates in that fixed order, and must
    independently invalidate ambiguous duplicate detections.
    """
    def __init__(self, count: int, score_bound: float):
        super().__init__()
        if not 0 < count < 2**24 or score_bound <= 0:
            raise ValueError("invalid tournament size or bound")
        self.count, self.score_bound = int(count), float(score_bound)
        self.padded = 2**math.ceil(math.log2(count))
        self.register_buffer("indices", torch.arange(count, dtype=torch.float64))

    def forward(self, scores: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        indices = self.indices.expand_as(scores)
        value = scores
        if self.padded > self.count:
            pad = torch.zeros_like(scores[..., :1]).expand(*scores.shape[:-1], self.padded-self.count)
            value = torch.cat((value, pad-(self.score_bound+1)), -1)
            indices = torch.cat((indices, pad), -1)
        for _ in range(int(math.log2(self.padded))):
            left, right = value[..., ::2], value[..., 1::2]
            choose_right = gt0(right-left)
            indices = select(choose_right, indices[..., 1::2], indices[..., ::2], float(self.count))
            value = maximum(left, right)
        one_hot = 1-gt0(absolute(indices-self.indices))
        return value, indices, one_hot


class FixedGridLinearReadout(nn.Module):
    """Compile a CONSTANT bilinear grid + weighted sum into sparse affine.

    pixel_uv is [outputs,samples,2] in pixel coordinates, and coefficients is
    [outputs,samples]. Zero padding matches grid_sample(align_corners=True).
    All pixel indices and bilinear weights are fixed at construction. Dynamic
    grids cannot use this class without a redesign; this is not a disguised
    runtime gather or a solution to the actor's adaptive crop bottleneck.
    """
    def __init__(self, pixel_uv, coefficients, height: int = 256, width: int = 256):
        super().__init__()
        uv, coefficients = np.asarray(pixel_uv, dtype=np.float64), np.asarray(coefficients, dtype=np.float64)
        if uv.ndim != 3 or uv.shape[-1] != 2 or coefficients.shape != uv.shape[:-1]:
            raise ValueError("grid/coefficients shape mismatch")
        rows = np.broadcast_to(np.arange(uv.shape[0])[:, None], uv.shape[:2])
        low = np.floor(uv).astype(np.int64)
        frac = uv-low
        indices, weights = [], []
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x, y = low[..., 0]+dx, low[..., 1]+dy
            wx = frac[..., 0] if dx else 1-frac[..., 0]
            wy = frac[..., 1] if dy else 1-frac[..., 1]
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            indices.append(np.stack((rows[inside], (y*width+x)[inside])))
            weights.append((wx*wy*coefficients)[inside])
        ij = torch.from_numpy(np.concatenate(indices, axis=1))
        values = torch.from_numpy(np.concatenate(weights))
        matrix = torch.sparse_coo_tensor(ij, values, (uv.shape[0], height*width)).coalesce()
        self.register_buffer("matrix", matrix)
        self.height, self.width = int(height), int(width)
        self.outputs = int(uv.shape[0])
        self.nonzero_weights = int(matrix._nnz())

    def forward(self, image: Tensor) -> Tensor:
        # Inputs [batch,1,H,W]. The sparse operand is a fixed weight buffer.
        return torch.sparse.mm(self.matrix, image.flatten(1).T).T
