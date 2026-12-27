from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

import numpy as np

from deepdelu.engine import _autograd
from deepdelu.utils.activation_functions import sigmoid


_recording = ContextVar("deepdelu_recording", default=True)


@contextmanager
def no_grad():
    """Temporarily disable graph recording without changing training mode."""
    token = _recording.set(False)
    try:
        yield
    finally:
        _recording.reset(token)


def _tracked(value):
    return isinstance(value, Tensor) and value.requires_grad


def _value(value):
    return value._data if isinstance(value, Tensor) else value


def _real_array(value):
    array = np.array(_value(value))
    if array.dtype.kind not in "biuf":
        raise TypeError("Gradients require real numeric values.")
    return array.astype(float, copy=False)


def _operands(a, b):
    """Save mutable constants at forward time only if backward will need them."""
    if not _recording.get() or not (_tracked(a) or _tracked(b)):
        return _value(a), _value(b)
    return tuple(x._data if _tracked(x) else _real_array(x) for x in (a, b))


def _result(data, *edges):
    if not _recording.get():
        return Tensor(data)
    parents = tuple((node, fn, node._version) for node, fn in edges if _tracked(node))
    result = Tensor(data, requires_grad=bool(parents))
    result._edges = parents
    return result


class Tensor:
    """NumPy tensor with optional first-order reverse-mode differentiation."""

    __array_priority__ = 1000
    _version = 0

    def __init__(self, data, requires_grad=False):
        if _tracked(data):
            raise TypeError("Use detach() before copying a tracked tensor.")
        self._requires_grad = bool(requires_grad)
        if self.requires_grad:
            self._data = _real_array(data)
            self._data.flags.writeable = False
        else:
            self._data = np.array(_value(data))
        self._edges = ()
        self.grad = None

    @property
    def requires_grad(self):
        return self._requires_grad

    @property
    def shape(self):
        return self._data.shape

    @property
    def ndim(self):
        return self._data.ndim

    @property
    def size(self):
        return self._data.size

    @property
    def data(self):
        return self._data.view() if self.requires_grad else self._data

    @data.setter
    def data(self, value):
        if self.requires_grad:
            raise TypeError("Tracked data is read-only. Create a new leaf to update it.")
        self._data = np.asarray(value)

    def detach(self):
        """Return an independent, writable tensor without history."""
        return Tensor(self._data)

    def zero_grad(self):
        """Clear this tensor's accumulated gradient without changing the graph."""
        if self.grad is not None:
            self.grad.fill(0.)

    def backward(self, gradient=None):
        """Accumulate gradients for this output and all reachable tracked inputs."""
        if not self.requires_grad:
            raise RuntimeError("backward requires a tensor with requires_grad=True.")
        if gradient is None:
            if self.ndim != 0:
                raise ValueError("Non-scalar outputs require an explicit gradient.")
            gradient = 1.
        seed = _real_array(gradient)
        if seed.shape != self.shape:
            raise ValueError("Gradient shape must match the output shape.")
        _autograd.backward(self, seed)

    def __getstate__(self):
        if self._edges:
            raise TypeError("Detach graph results before pickling.")
        return dict(data=self._data, requires_grad=self.requires_grad, grad=self.grad)

    def __setstate__(self, state):
        self.__init__(state["data"], state.get("requires_grad", False))
        self.grad = state.get("grad")

    def __array__(self, dtype=None, copy=None):
        if self.requires_grad:
            raise TypeError("Use detach() before converting a tracked tensor to NumPy.")
        result = np.asarray(self._data, dtype=dtype)
        if copy is False and result is not self._data:
            raise ValueError("A copy is required for the requested dtype.")
        return result.copy() if copy else result

    def __getattr__(self, name):
        # NumPy checks these protocols before __array__.
        if name.startswith("__"):
            raise AttributeError(name)
        if self.requires_grad and name not in ("dtype", "item"):
            raise AttributeError(f"Unsupported tracked operation {name!r}. Use detach() first.")
        return getattr(self._data, name)

    def __eq__(self, value):
        return isinstance(value, Tensor) and np.array_equal(self._data, value._data)

    def __str__(self):
        return f"Tensor({self._data})"

    __repr__ = __str__

    def __sizeof__(self):
        return object.__sizeof__(self) + self._data.nbytes

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        if not self.requires_grad:
            return iter(self._data)
        return (self[i] for i in range(len(self)))

    def __getitem__(self, item):
        if not self.requires_grad:
            return self._data[item]
        index = deepcopy(item)
        shape = self.shape

        def scatter(grad):
            result = np.zeros(shape)
            np.add.at(result, index, grad)
            return result

        return _result(self._data[index], (self, scatter))

    def append(self, value):
        if self.requires_grad or _tracked(value):
            raise TypeError("append does not support tracked tensors.")
        self.data = np.append(self._data, _value(value))

    def __neg__(self):
        return _result(-self._data, (self, lambda g: -g))

    def __add__(self, other):
        return _result(self._data + _value(other), (self, lambda g: g), (other, lambda g: g))

    def __sub__(self, other):
        return _result(self._data - _value(other), (self, lambda g: g), (other, lambda g: -g))

    def __mul__(self, other):
        a, b = _operands(self, other)
        return _result(a * b, (self, lambda g: g * b), (other, lambda g: g * a))

    def __truediv__(self, other):
        a, b = _operands(self, other)
        return _result(a / b, (self, lambda g: g / b), (other, lambda g: -g * a / b**2))

    def __pow__(self, other):
        a, b = _operands(self, other)
        if _tracked(other) and np.any(a <= 0):
            raise ValueError("Differentiating an exponent requires a positive base.")
        out = a ** b

        def base_grad(g):
            # x**0 is constant, including at x=0.
            return g * b * a ** np.where(b == 0, 0, b - 1)

        return _result(out, (self, base_grad), (other, lambda g: g * out * np.log(a)))

    def __matmul__(self, other):
        a, b = _operands(self, other)
        return _result(a @ b,
                       (self, lambda g: _autograd.matmul_grad(g, a, b, left=True)),
                       (other, lambda g: _autograd.matmul_grad(g, a, b, left=False)))

    def __mod__(self, other):
        if self.requires_grad or _tracked(other):
            raise TypeError("Modulo is unsupported for tracked tensors.")
        return Tensor(self._data % _value(other))

    def __floordiv__(self, other):
        if self.requires_grad or _tracked(other):
            raise TypeError("Floor division is unsupported for tracked tensors.")
        return Tensor(self._data // _value(other))

    __radd__ = __add__
    __rmul__ = __mul__
    __div__ = __truediv__

    def __rsub__(self, other):
        return Tensor(other) - self

    def __rtruediv__(self, other):
        return Tensor(other) / self

    __rdiv__ = __rtruediv__

    def __rpow__(self, other):
        return Tensor(other) ** self

    def __rmatmul__(self, other):
        return Tensor(other) @ self

    def __rmod__(self, other):
        return Tensor(other) % self

    def __rfloordiv__(self, other):
        return Tensor(other) // self

    def _reduce(self, mean, axis, dtype, out, keepdims, kwargs):
        reduce = self._data.mean if mean else self._data.sum
        if not self.requires_grad:
            return reduce(axis=axis, dtype=dtype, out=out, keepdims=keepdims, **kwargs)
        if dtype is not None or out is not None or kwargs:
            raise TypeError("Tracked reductions only support axis and keepdims.")
        shape = self.shape
        value = reduce(axis=axis, keepdims=keepdims)
        scale = value.size / self.size if mean and self.size else 1.

        def expand(g):
            if axis is not None and not keepdims and shape:
                g = np.expand_dims(g, axis)
            return np.broadcast_to(g * scale, shape)

        return _result(value, (self, expand))

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        return self._reduce(False, axis, dtype, out, keepdims, kwargs)

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
        return self._reduce(True, axis, dtype, out, keepdims, kwargs)

    def reshape(self, *shape, **kwargs):
        if not self.requires_grad:
            return self._data.reshape(*shape, **kwargs)
        if kwargs:
            raise TypeError("Tracked reshape only supports positional shapes in C order.")
        original = self.shape
        return _result(self._data.reshape(*shape), (self, lambda g: g.reshape(original)))

    def transpose(self, *axes):
        value = self._data.transpose(*axes)
        if not self.requires_grad:
            return value
        if len(axes) == 1 and not isinstance(axes[0], (int, np.integer)):
            axes = axes[0]
        if axes is None or len(axes) == 0:
            inverse = None
        else:
            inverse = tuple(np.argsort([axis % self.ndim for axis in axes]))
        return _result(value, (self, lambda g: g.transpose(inverse)))

    @property
    def T(self):
        return self.transpose()

    def exp(self):
        value = np.exp(self._data)
        return _result(value, (self, lambda g: g * value))

    def log(self):
        x = self._data
        return _result(np.log(x), (self, lambda g: g / x))

    def tanh(self):
        value = np.tanh(self._data)
        return _result(value, (self, lambda g: g * (1 - value**2)))

    def relu(self):
        x = self._data
        return _result(np.maximum(x, 0), (self, lambda g: g * (x > 0)))

    def sigmoid(self):
        value = sigmoid(self._data)
        return _result(value, (self, lambda g: g * value * (1 - value)))

    def softmax(self, axis=-1):
        x = self._data.astype(float, copy=False)
        ex = np.exp(x - x.max(axis=axis, keepdims=True))
        p = ex / ex.sum(axis=axis, keepdims=True)
        return _result(p, (self, lambda g: p * (g - (g * p).sum(axis=axis, keepdims=True))))

    def gelu(self):
        """Tanh approximation of the Gaussian error linear unit."""
        return 0.5 * self * (1 + (np.sqrt(2 / np.pi) * (self + 0.044715 * self**3)).tanh())

    def log_softmax(self, axis=-1):
        x = self._data.astype(float, copy=False)
        shifted = x - x.max(axis=axis, keepdims=True)
        y = shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
        return _result(y, (self, lambda g: g - np.exp(y) * g.sum(axis=axis, keepdims=True)))
