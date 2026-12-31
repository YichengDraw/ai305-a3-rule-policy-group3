"""CPU-only NumPy compatibility layer for the inference operators used by mac390."""

import builtins as b
import contextlib
from collections import namedtuple
from types import SimpleNamespace
import numpy as np

float32 = float = np.float32
float64 = double = np.float64
int32 = np.int32
int64 = long = np.int64
bool = np.bool_
uint8 = np.uint8
Result = namedtuple("Result", "values indices")


class device(str):
    @property
    def type(self):
        return str(self)


def _shape(s):
    return tuple(s[0]) if len(s) == 1 and isinstance(s[0], (tuple, list)) else tuple(s)


def _t(x):
    return np.asarray(x).view(Tensor)


def _dtype(value):
    if isinstance(value, (str, device)) or value is None:
        return None
    return value.dtype if isinstance(value, np.ndarray) else value


def tensor(x, dtype=None, device=None, **kw):
    a = np.array(x, dtype=dtype)
    if dtype is None and a.dtype == np.float64 and not isinstance(x, (np.generic, np.ndarray)):
        a = a.astype(float32)
    return _t(a)


def as_tensor(x, dtype=None, device=None, **kw):
    return (
        _t(np.asarray(x, dtype=dtype)) if isinstance(x, (np.generic, np.ndarray)) else tensor(x, dtype)
    )


from_numpy = _t


class Tensor(np.ndarray):
    __array_priority__ = 100

    @property
    def device(self):
        return device("cpu")

    def __getitem__(self, k):
        return _t(super().__getitem__(k))

    def numpy(self):
        return np.asarray(self)

    def to(self, *args, dtype=None, device=None, **kw):
        for a in args:
            dtype = _dtype(a) or dtype
        return self if dtype is None else self.astype(dtype, copy=False)

    def detach(self):
        return self

    cpu = detach

    def contiguous(self):
        return _t(np.ascontiguousarray(self))

    def clone(self):
        return self.copy()

    def float(self):
        return self.to(float32)

    def double(self):
        return self.to(float64)

    def long(self):
        return self.to(int64)

    def int(self):
        return self.to(int32)

    def bool(self):
        return self.to(bool)

    def type_as(self, x):
        return self.to(x)

    def dim(self):
        return self.ndim

    def numel(self):
        return np.asarray(self).size

    def new_tensor(self, x, **kw):
        return tensor(x, dtype=kw.get("dtype", self.dtype))

    def new_full(self, size, fill_value, *, dtype=None, device=None):
        return _t(np.full(size, fill_value, dtype=self.dtype if dtype is None else dtype))

    def new_zeros(self, *shape):
        return zeros(*shape, dtype=self.dtype)

    def new_ones(self, *shape):
        return ones(*shape, dtype=self.dtype)

    def view(self, *args, **kw):
        if kw or (args and isinstance(args[0], (type, np.dtype))):
            return super().view(*args, **kw)
        return self.reshape(*args)

    def reshape_as(self, x):
        return self.reshape(x.shape)

    view_as = reshape_as

    def expand(self, *shape):
        s = _shape(shape)
        return _t(
            np.broadcast_to(
                self, tuple(a if a != -1 else self.shape[i - len(s)] for i, a in enumerate(s))
            )
        )

    def expand_as(self, x):
        return self.expand(*x.shape)

    def unsqueeze(self, dim):
        return _t(np.expand_dims(self.numpy(), dim))

    def squeeze(self, dim=None, axis=None):
        if dim is not None and self.shape[dim] != 1:
            return self
        return _t(np.squeeze(self.numpy(), axis=axis if axis is not None else dim))

    def transpose(self, dim0, dim1=None):
        if dim1 is None:
            return _t(self.numpy().transpose(dim0))
        return _t(self.numpy().swapaxes(dim0, dim1))

    def permute(self, *dims):
        return _t(self.numpy().transpose(*dims))

    def flatten(self, start_dim=0, end_dim=-1):
        if self.ndim == 0:
            return self.reshape(1)
        return self.reshape(self.shape[:start_dim] + (-1,) + self.shape[end_dim % self.ndim + 1 :])

    def unbind(self, dim=0):
        return tuple(
            self.numpy().swapaxes(0, 0).take(i, dim).view(Tensor) if self.ndim > 1 else _t(self[i])
            for i in range(self.shape[dim])
        )

    def gather(self, dim, index):
        return _t(np.take_along_axis(self.numpy(), np.asarray(index), axis=dim))

    def index_select(self, dim, index):
        return _t(np.take(self.numpy(), index, axis=dim))

    def nonzero(self, as_tuple=False):
        return nonzero(self, as_tuple)

    def unfold(self, dim, size, step):
        a = np.lib.stride_tricks.sliding_window_view(self.numpy(), size, axis=dim)
        key = [slice(None)] * a.ndim
        key[dim % self.ndim] = slice(None, None, step)
        return _t(a[tuple(key)])

    def abs(self):
        return _t(np.abs(self.numpy()))

    def sqrt(self):
        return _t(np.sqrt(self.numpy()))

    def square(self):
        return _t(np.square(self.numpy()))

    def sin(self):
        return _t(np.sin(self.numpy()))

    def cos(self):
        return _t(np.cos(self.numpy()))

    def sigmoid(self):
        return _t(1 / (1 + np.exp(np.minimum(-self.numpy(), 88.0))))

    def clamp_min(self, x):
        return _t(np.maximum(self.numpy(), x))

    def clamp_max(self, x):
        return _t(np.minimum(self.numpy(), x))

    def clamp(self, min=None, max=None):
        return _t(np.clip(self.numpy(), min, max))

    def masked_fill(self, mask, value):
        return _t(np.where(mask, np.asarray(value, dtype=self.dtype), self))

    def fill_(self, x):
        self.fill(x)
        return self

    def zero_(self):
        return self.fill_(0)

    def copy_(self, x):
        self[...] = x
        return self

    def norm(self, p=2, dim=None, keepdim=False):
        return _norm(self, p, dim, keepdim)

    def is_floating_point(self):
        return self.dtype.kind == "f"

    def _extreme(self, op, dim=None, keepdim=False, **kw):
        if dim is None:
            return _t(getattr(np, op)(self.numpy(), **kw))
        return Result(getattr(self, "a" + op)(dim, keepdim), getattr(self, "arg" + op)(dim, keepdim))

    def max(self, *a, **kw):
        return self._extreme("max", *a, **kw)

    def min(self, *a, **kw):
        return self._extreme("min", *a, **kw)


def _reduce(name):
    def operation(self, dim=None, keepdim=False, **kw):
        axis = kw.pop("axis", dim)
        return _t(
            getattr(np, name)(np.asarray(self), axis=axis, keepdims=kw.pop("keepdims", keepdim), **kw)
        )

    return operation


for _name in ("sum", "prod", "amin", "amax", "argmax", "argmin", "mean", "any", "all"):
    setattr(Tensor, _name, _reduce(_name))
    globals()[_name] = getattr(Tensor, _name)


def _create(name):
    def create(*shape, dtype=float32, device=None, **kw):
        return _t(getattr(np, name)(_shape(shape), dtype=dtype))

    return create


def _like(name):
    def create(x, dtype=None, device=None, **kw):
        return _t(getattr(np, name)(x.shape, dtype=dtype or x.dtype))

    return create


for _name in ("zeros", "ones", "empty"):
    globals()[_name] = _create(_name)
    globals()[_name + "_like"] = _like(_name)


def full(size, fill_value, dtype=None, device=None):
    return _t(
        np.full(
            size, fill_value, dtype=dtype or (np.int64 if isinstance(fill_value, b.int) else float32)
        )
    )


def full_like(x, fill_value, dtype=None, device=None):
    return _t(np.full(x.shape, fill_value, dtype=dtype or x.dtype))


def arange(*args, dtype=None, device=None):
    a = np.arange(*args, dtype=dtype)
    return _t(a.astype(float32) if dtype is None and a.dtype == float64 else a)


def linspace(start, end, steps, dtype=float32, device=None):
    return _t(np.linspace(start, end, steps, dtype=dtype))


def eye(n, m=None, dtype=float32, device=None):
    return _t(np.eye(n, m, dtype=dtype))


def stack(xs, dim=0):
    return _t(np.stack([np.asarray(x) for x in xs], axis=dim))


def cat(xs, dim=0):
    return _t(np.concatenate([np.asarray(x) for x in xs], axis=dim))


def where(mask, a, c):
    return _t(np.where(mask, a, c))


def meshgrid(*args, indexing="ij"):
    return tuple(map(_t, np.meshgrid(*args, indexing=indexing, copy=False)))


def broadcast_tensors(*args):
    return tuple(map(_t, np.broadcast_arrays(*args)))


def nonzero(x, as_tuple=False):
    return tuple(map(_t, np.nonzero(np.asarray(x)))) if as_tuple else _t(np.argwhere(np.asarray(x)))


def _norm(x, ord=2, dim=None, keepdim=False):
    a = np.asarray(x)
    return _t(
        np.sqrt(np.sum(a * a, axis=dim, keepdims=keepdim))
        if ord == 2
        else np.linalg.norm(a, ord, axis=dim, keepdims=keepdim)
    )


def cross(x, y, dim=-1):
    return _t(np.cross(np.asarray(x), np.asarray(y), axis=dim))


def _numpy(fn):
    def op(*args, **kw):
        return _t(fn(*(np.asarray(x) if isinstance(x, Tensor) else x for x in args), **kw))

    return op


for _name in (
    "abs",
    "sqrt",
    "cos",
    "sin",
    "acos",
    "hypot",
    "isfinite",
    "remainder",
    "log",
    "floor",
    "atan",
    "atan2",
    "einsum",
    "matmul",
    "maximum",
    "minimum",
    "tan",
    "exp",
    "round",
    "broadcast_to",
):
    globals()[_name] = _numpy(getattr(np, _name))


def roll(x, shifts, dims=None):
    return _t(np.roll(np.asarray(x), shifts, axis=dims))


def relu(x):
    return x.clamp_min(0)


def clamp(x, min=None, max=None):
    return x.clamp(min, max)


def is_tensor(x):
    return isinstance(x, Tensor)


def gather(x, dim, index):
    return x.gather(dim, index)


equal = np.array_equal
linalg = SimpleNamespace(vector_norm=_norm, cross=cross, solve=_numpy(np.linalg.solve))


class sparse_coo_tensor:
    def __init__(self, ij, values, shape):
        self.ij = np.asarray(ij)
        self.values = np.asarray(values)
        self.shape = shape

    def coalesce(self):
        return self

    def _nnz(self):
        return len(self.values)

    def mm(self, x):
        a = np.zeros((self.shape[0], x.shape[1]), dtype=x.dtype)
        np.add.at(a, self.ij[0], self.values[:, None] * np.asarray(x)[self.ij[1]])
        return _t(a)


sparse = SimpleNamespace(mm=sparse_coo_tensor.mm)


class _NoGrad(contextlib.ContextDecorator):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def inference_mode(*args, **kw):
    return _NoGrad()


no_grad = inference_mode


def set_num_threads(n):
    pass


def is_grad_enabled():
    return False


jit = SimpleNamespace(export=lambda fn: fn, optimized_execution=inference_mode)
from . import nn


def diagonal(x, offset=0, dim1=0, dim2=1):
    return _t(np.diagonal(x.numpy(), offset, dim1, dim2))


Tensor.diagonal = diagonal
Tensor.relu = relu
Tensor.repeat = lambda x, *reps: _t(np.tile(x.numpy(), _shape(reps)))
Tensor.div = lambda x, y, rounding_mode=None: x // y if rounding_mode == "floor" else x / y
Tensor.flip = lambda x, dims: _t(np.flip(x.numpy(), tuple(dims)))
Tensor.isfinite = isfinite
Tensor.sign = _numpy(np.sign)
Tensor.t = lambda x: x.T
Tensor.rsqrt = lambda x: 1 / x.sqrt()
for _name in (
    "atan",
    "tan",
    "acos",
    "floor",
    "ceil",
    "exp",
    "log",
    "round",
    "atan2",
    "cos",
    "sin",
    "abs",
    "sqrt",
):
    setattr(Tensor, _name, _numpy(getattr(np, _name)))
Tensor.atan2 = _numpy(np.arctan2)


def stride(x, dim=None):
    values = tuple(i // x.itemsize for i in x.strides)
    return values if dim is None else values[dim]


Tensor.stride = stride
Tensor.is_contiguous = lambda x: x.flags.c_contiguous
Tensor.element_size = lambda x: x.itemsize


def _cum(x, dim, fn):
    a = fn.accumulate(np.asarray(x), axis=dim)
    s = [1] * x.ndim
    s[dim] = x.shape[dim]
    idx = np.maximum.accumulate(np.where(a == x, np.arange(s[dim]).reshape(s), 0), axis=dim)
    return Result(_t(a), _t(idx))


Tensor.cummax = lambda x, dim: _cum(x, dim, np.maximum)
Tensor.cummin = lambda x, dim: _cum(x, dim, np.minimum)
Tensor.cumsum = lambda x, dim: _t(np.cumsum(x.numpy(), axis=dim))
Tensor.cumprod = lambda x, dim: _t(np.cumprod(x.numpy(), axis=dim))
Tensor.count_nonzero = lambda x, dim=None: _t(np.count_nonzero(x.numpy(), axis=dim))


def sort(x, dim=-1, descending=False, stable=False):
    a = x.numpy()
    idx = np.argsort(-a if descending else a, axis=dim, kind="stable" if stable else "quicksort")
    return Result(_t(np.take_along_axis(a, idx, axis=dim)), _t(idx))


Tensor.sort = sort
Tensor.argsort = lambda x, *args, **kw: sort(x, *args, **kw).indices


def median(x, dim=None, keepdim=False):
    if dim is None:
        a = x.numpy().reshape(-1)
        return _t(np.sort(a)[(len(a) - 1) // 2])
    k = (x.shape[dim] - 1) // 2
    return Result(*[_t(np.take(v.numpy(), [k] if keepdim else k, axis=dim)) for v in sort(x, dim)])


Tensor.median = median
Tensor.std = lambda x, dim=None, unbiased=True, keepdim=False, correction=None: _t(
    np.std(
        x.numpy(),
        axis=dim,
        keepdims=keepdim,
        ddof=b.int(unbiased) if correction is None else correction,
    )
)
Tensor.var = lambda x, *args, **kw: x.std(*args, **kw).square()
Tensor.clamp_ = lambda x, *a, **kw: x.copy_(x.clamp(*a, **kw))


def softmax(x, dim):
    e = np.exp(x.numpy() - x.numpy().max(axis=dim, keepdims=True))
    return _t(e / e.sum(axis=dim, keepdims=True))


Tensor.softmax = softmax
Tensor.add_ = lambda x, y, alpha=1: x.copy_(x + y * alpha)
Tensor.sub_ = lambda x, y, alpha=1: x.copy_(x - y * alpha)
Tensor.mul_ = lambda x, y: x.copy_(x * y)
Tensor.div_ = lambda x, y: x.copy_(x / y)


def index_add_(x, dim, index, source, alpha=1):
    np.add.at(
        np.moveaxis(x.numpy(), dim, 0),
        np.asarray(index),
        np.moveaxis(np.asarray(source), dim, 0) * alpha,
    )
    return x


Tensor.index_add_ = index_add_


def topk(x, k, dim=-1, largest=True, sorted=True):
    order = sort(x, dim, descending=largest)
    return Result(*[_t(np.take(v.numpy(), np.arange(k), axis=dim)) for v in order])


Tensor.topk = topk
