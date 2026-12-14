from . import functional


class Module:
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def register_buffer(self, name, value, **kw):
        setattr(self, name, value)

    def eval(self):
        self.training = False
        return self

    def to(self, *args, **kw):
        return self

    def cpu(self):
        return self

    def modules(self):
        yield self
        for child in vars(self).values():
            if isinstance(child, Module):
                yield from child.modules()

    def load_state_dict(self, state):
        for name, value in state.items():
            target = self
            *parts, key = name.split(".")
            for part in parts:
                target = getattr(target, part)
            setattr(target, key, value)


import numpy as np
from .. import _t


class Sequential(Module):
    def __init__(self, *layers):
        for i, m in enumerate(layers):
            setattr(self, str(i), m)
        self.n = len(layers)

    def forward(self, x):
        for i in range(self.n):
            x = getattr(self, str(i))(x)
        return x


class Conv1d(Module):
    def __init__(self, cin, cout, k, padding=0, dilation=1, bias=True):
        self.k, self.pad, self.d = k, padding, dilation
        self.bias = None

    def forward(self, x):
        p = self.pad
        a = np.pad(np.asarray(x), [(0, 0), (0, 0), (p, p)])
        windows = np.lib.stride_tricks.sliding_window_view(a, (self.k - 1) * self.d + 1, axis=-1)[
            ..., :: self.d
        ]
        y = np.einsum("bnlk,onk->bol", windows, np.asarray(self.weight), optimize=True)
        if self.bias is not None:
            y += self.bias.numpy()[None, :, None]
        return _t(y)


class BatchNorm1d(Module):
    def __init__(self, width):
        self.eps = 1.0e-5

    def forward(self, x):
        scale = self.weight / (self.running_var + self.eps).sqrt()
        return (x - self.running_mean[None, :, None]) * scale[None, :, None] + self.bias[None, :, None]


class SiLU(Module):
    def forward(self, x):
        return functional.silu(x)
