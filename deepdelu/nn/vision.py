"""Image layers. All images use (batch, channels, height, width) order."""

import numpy as np

from deepdelu.engine.tensor import _result
from .layers import _tensor
from .module import Module, Parameter


def _integer(value, minimum=1):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, bool)
            or value < minimum):
        raise ValueError(f"Expected an integer >= {minimum}.")
    return int(value)


def _pair(value, minimum=1):
    if not isinstance(value, (tuple, list)):
        value = (value, value)
    if len(value) != 2:
        raise ValueError("Expected an integer or a (height, width) pair.")
    return tuple(_integer(v, minimum) for v in value)


def _image(x, channels=None):
    x = _tensor(x)
    if x.ndim != 4 or not x.size or (channels is not None and x.shape[1] != channels):
        raise ValueError("Expected nonempty NCHW images with matching channel count.")
    return x


def _windows(x, kernel, stride, padding=(0, 0)):
    """Extract N,C,OH,OW,KH,KW windows, adding overlaps during backward."""
    _, _, h, w = x.shape
    ph, pw = padding
    sh, sw = stride
    padded = np.pad(x.data, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel, axis=(2, 3))
    shape = padded.shape

    def fold(g):
        dx = np.zeros(shape)
        oh, ow = g.shape[2:4]
        for i, j in np.ndindex(kernel):
            dx[:, :, i:i+sh*oh:sh, j:j+sw*ow:sw] += g[..., i, j]
        return dx[:, :, ph:ph+h, pw:pw+w]

    return _result(windows[:, :, ::sh, ::sw], (x, fold))


class Conv2d(Module):
    """NCHW cross-correlation with symmetric zero padding and OIHW weights."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 bias=True, *, rng=None):
        super().__init__()
        self.in_channels = _integer(in_channels)
        self.out_channels = _integer(out_channels)
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding, 0)
        shape = (self.out_channels, self.in_channels, *self.kernel_size)
        scale = np.sqrt(2 / np.prod(shape[1:]))
        self.weight = Parameter(np.random.default_rng(rng).normal(0., scale, shape))
        self.bias = Parameter(np.zeros(self.out_channels)) if bias else None

    def forward(self, x):
        x = _image(x, self.in_channels)
        patches = _windows(x, self.kernel_size, self.stride, self.padding)
        n, _, h, w = patches.shape[:4]
        rows = patches.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, -1)
        filters = self.weight.reshape(self.out_channels, -1)
        y = rows @ filters.T
        if self.bias is not None:
            y = y + self.bias
        return _tensor(y.reshape(n, h, w, self.out_channels).transpose(0, 3, 1, 2))


class AvgPool2d(Module):
    """Average complete windows only. The default stride equals kernel_size."""

    def __init__(self, kernel_size, stride=None):
        super().__init__()
        self.kernel_size = _pair(kernel_size)
        self.stride = self.kernel_size if stride is None else _pair(stride)

    def forward(self, x):
        patches = _windows(_image(x), self.kernel_size, self.stride)
        return _tensor(patches.mean(axis=(-2, -1)))


class Upsample(Module):
    """Nearest-neighbor expansion by integer height and width factors."""

    def __init__(self, scale_factor=2):
        super().__init__()
        self.scale_factor = _pair(scale_factor)

    def forward(self, x):
        x = _image(x)
        n, c, h, w = x.shape
        sh, sw = self.scale_factor
        data = x.data.repeat(sh, axis=2).repeat(sw, axis=3)
        return _result(data, (x, lambda g: g.reshape(n, c, h, sh, w, sw).sum((3, 5))))


class GroupNorm(Module):
    """Normalize over each channel group and both spatial axes per image."""

    def __init__(self, num_groups, num_channels, eps=1e-5):
        super().__init__()
        self.groups = _integer(num_groups)
        channels = _integer(num_channels)
        if channels % self.groups or not np.isfinite(eps) or eps <= 0:
            raise ValueError("Groups must divide the channels and epsilon must be positive.")
        self.eps = eps
        self.weight = Parameter(np.ones(channels))
        self.bias = Parameter(np.zeros(channels))

    def forward(self, x):
        x = _image(x, self.weight.size)
        grouped = x.reshape(x.shape[0], self.groups, -1)
        centered = grouped - grouped.mean(axis=-1, keepdims=True)
        variance = (centered**2).mean(axis=-1, keepdims=True)
        y = (centered / (variance + self.eps)**0.5).reshape(x.shape)
        return _tensor(y * self.weight.reshape(1, -1, 1, 1) + self.bias.reshape(1, -1, 1, 1))


class SiLU(Module):
    def forward(self, x):
        x = _tensor(x)
        return x * x.sigmoid()


def concat(tensors, axis=0):
    """Join tensors, routing each gradient slice back to its source."""
    tensors = tuple(_tensor(x) for x in tensors)
    data = np.concatenate([x.data for x in tensors], axis=axis)
    edges = []
    start = 0
    for x in tensors:
        stop = start + x.shape[axis]
        index = [slice(None)] * x.ndim
        index[axis] = slice(start, stop)
        edges.append((x, lambda g, idx=tuple(index): g[idx]))
        start = stop
    return _result(data, *edges)
