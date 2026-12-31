"""Optional float32 edge projection for native Studio."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys

import numpy as np
import torch


@lru_cache(maxsize=1)
def _kernel():
    if os.getenv("A3_CPU_EDGES") == "0":
        return None
    root = Path(__file__).parent
    library = root / ("studio-win64.dll" if sys.platform == "win32" else "mac/studio.dylib")
    try:
        lib = ctypes.CDLL(str(library))
        if not lib.a3_edges_supported():
            return None
        func = lib.a3_project_edges
        center = lib.a3_camera_points
        score = lib.a3_silhouette
    except (OSError, AttributeError):
        return None
    ptr = ctypes.c_void_p
    func.argtypes = [ctypes.c_int, ptr, ctypes.c_float, ptr, ptr, ctypes.c_int]
    func.restype = None
    center.argtypes = [ctypes.c_int, ptr, ptr, ptr, ptr, ptr, ctypes.c_float, ptr]
    center.restype = None
    score.argtypes = [ctypes.c_int] + [ptr] * 6 + [ctypes.c_int] * 4
    score.restype = ctypes.c_double
    return func, center, score


def make_projector(vision):
    kernels = _kernel()
    if kernels is None:
        return None
    func, center, _ = kernels
    mode = None
    audit = os.getenv("A3_AUDIT_EDGES") == "1"

    def project(local, poses, body_z, reference):
        nonlocal func, mode

        def fallback():
            return reference(vision._rotate_local(local, poses))

        offsets = vision.edge_pixel_offsets
        n = poses.shape[1]
        camera = vision.camera
        if (func is None or local.shape != (1, 1, 288, 3) or poses.shape != (1, n, 7)
                or camera.shape != (3,) or offsets.shape != (4,)
                or not all(t.device.type == "cpu" and t.dtype == torch.float32 and t.is_contiguous()
                           for t in (local, poses, offsets, camera))):
            return fallback()
        cs, sn = torch.cos(poses[..., 2]), torch.sin(poses[..., 2])
        centered = local.new_empty((1, n, 288, 3))
        center(n, local.data_ptr(), poses.data_ptr(), cs.data_ptr(), sn.data_ptr(),
               camera.data_ptr(), body_z, centered.data_ptr())
        xyz = torch.matmul(centered, vision.camera_rotation)
        if xyz.dtype != torch.float32 or xyz.shape != centered.shape or not xyz.is_contiguous():
            return fallback()
        grid = xyz.new_empty((1, xyz.shape[1], 4, 144, 2))
        args = (n, xyz.data_ptr(), vision.focal, offsets.data_ptr(), grid.data_ptr())
        if mode is None:
            expected = fallback()
            for variant in (0, 1, 2, 4, 5, 6):
                func(*args, variant)
                if torch.equal(grid, expected):
                    mode = variant
                    if audit:
                        print("CPU edge mode", mode, flush=True)
                    return grid
            func = None
            if audit:
                raise AssertionError(f"No exact CPU projection, max delta {(grid-expected).abs().max()}")
            return expected
        func(*args, mode)
        if audit and not torch.equal(grid, fallback()):
            raise AssertionError(f"CPU edge projection differs from torch in mode {mode}")
        return grid

    return project

def make_silhouette():
    kernels = _kernel()
    if not kernels:
        return None
    score = kernels[2]
    audit = os.getenv("A3_AUDIT_EDGES") == "1"

    def silhouette(poly, edges, lengths, src, other, fg, bounds, reference):
        if (poly.shape != (len(poly), 2) or edges.shape != poly.shape or lengths.shape != (len(poly),)
                or not all(a.dtype == np.float64 and a.flags.c_contiguous for a in (poly, edges, lengths))
                or not all(a.dtype == np.bool_ and a.shape == (256, 256) and a.flags.c_contiguous
                           for a in (src, other, fg))):
            return reference()
        value = score(len(poly), poly.ctypes.data, edges.ctypes.data, lengths.ctypes.data,
                      src.ctypes.data, other.ctypes.data, fg.ctypes.data, *bounds)
        if audit and value != reference():
            raise AssertionError("CPU silhouette differs from NumPy")
        return value

    return silhouette
