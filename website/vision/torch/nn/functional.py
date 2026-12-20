import numpy as np
from .. import _t, _norm


def normalize(x, p=2, dim=1, eps=1e-12):
    return x / _norm(x, p, dim, True).clamp_min(eps)


def one_hot(x, num_classes):
    return _t(np.eye(num_classes, dtype=np.int64)[np.asarray(x)])


def linear(x, weight, bias=None):
    y = np.asarray(x) @ np.asarray(weight).T
    return _t(y if bias is None else y + np.asarray(bias))


def silu(x):
    return x * x.sigmoid()


def max_pool1d(x, kernel_size, stride=None, padding=0):
    a = np.pad(np.asarray(x), [(0, 0)] * (x.ndim - 1) + [(padding, padding)], constant_values=-np.inf)
    return _t(
        np.lib.stride_tricks.sliding_window_view(a, kernel_size, axis=-1)[
            ..., :: stride or kernel_size, :
        ].max(-1)
    )


def conv2d(x, weight):
    assert weight.shape[2:] == (1, 1)
    return _t(np.einsum("ncij,kc->nkij", np.asarray(x), np.asarray(weight)[:, :, 0, 0]))


def grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    a, g = np.asarray(x), np.asarray(grid)
    n, c, h, w = a.shape
    assert g.shape[0] == n and g.shape[-1] == 2 and padding_mode in ("zeros", "border")
    out = np.empty((n, c, *g.shape[1:3]), dtype=a.dtype)
    if (n == 1 and align_corners and mode == "bilinear" and padding_mode == "zeros"
            and g.dtype == a.dtype == np.float32 and a.flags.c_contiguous and g.size >= 512):
        from js import bridge
        if hasattr(bridge, 'sampleGrid') and bridge.sampleGrid(a, np.ascontiguousarray(g), out, c, h, w, g.size // 2):
            return _t(out)
    for i in range(n):
        u, v = g[i].reshape(-1, 2).T
        u = (u + 1) * (w - 1) * 0.5 if align_corners else ((u + 1) * w - 1) * 0.5
        v = (v + 1) * (h - 1) * 0.5 if align_corners else ((v + 1) * h - 1) * 0.5

        def read(col, row):
            sample = a[i][:, row.clip(0, h - 1), col.clip(0, w - 1)]
            if padding_mode == "zeros":
                sample[:, (row < 0) | (row >= h) | (col < 0) | (col >= w)] = 0
            return sample

        if mode == "nearest":
            y = read(np.rint(u).astype(int), np.rint(v).astype(int))
        else:
            assert mode == "bilinear"
            col = np.floor(u).astype(int)
            row = np.floor(v).astype(int)
            du = u - col.astype(a.dtype)
            dv = v - row.astype(a.dtype)
            y = read(col, row) * ((1 - du) * (1 - dv)) + read(col + 1, row) * (du * (1 - dv))
            y += read(col, row + 1) * ((1 - du) * dv) + read(col + 1, row + 1) * (du * dv)
        out[i] = y.reshape(c, *g.shape[1:3])
    return _t(out)


def interpolate(x, size, mode="nearest", align_corners=False):
    if tuple(x.shape[2:]) == tuple(size):
        return x
    assert mode == "bilinear"

    def coords(n):
        return (
            np.linspace(-1, 1, n, dtype=x.dtype)
            if align_corners
            else (np.arange(n, dtype=x.dtype) + 0.5) * 2 / n - 1
        )

    grid = np.stack(np.meshgrid(coords(size[1]), coords(size[0])), -1)
    return grid_sample(x, np.broadcast_to(grid, (len(x), *grid.shape)), mode, "border", align_corners)
