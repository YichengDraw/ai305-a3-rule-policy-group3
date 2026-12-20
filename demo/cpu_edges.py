"""Optional float32 edge projection for native Studio."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys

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
    except (OSError, AttributeError):
        return None
    ptr = ctypes.c_void_p
    func.argtypes = [ctypes.c_int, ptr, ctypes.c_float, ptr, ptr]
    func.restype = None
    return func


def make_projector(vision):
    func = _kernel()
    if func is None:
        return None
    verified = False
    audit = os.getenv("A3_AUDIT_EDGES") == "1"

    def project(points, reference):
        nonlocal func, verified
        offsets = vision.edge_pixel_offsets
        if (func is None or points.device.type != "cpu" or offsets.device.type != "cpu"
                or offsets.dtype != torch.float32 or offsets.shape != (4,) or not offsets.is_contiguous()):
            return reference(points)
        xyz = torch.matmul(points - vision.camera, vision.camera_rotation)
        if (xyz.dtype != torch.float32 or xyz.shape != (1, points.shape[1], 288, 3)
                or not xyz.is_contiguous()):
            return reference(points)
        grid = xyz.new_empty((1, xyz.shape[1], 4, 144, 2))
        func(xyz.shape[1], xyz.data_ptr(), vision.focal, offsets.data_ptr(), grid.data_ptr())
        if not verified or audit:
            expected = reference(points)
            if not torch.equal(grid, expected):
                func = None
                if audit:
                    raise AssertionError("CPU edge projection differs from torch")
                return expected
            verified = True
        return grid

    return project
