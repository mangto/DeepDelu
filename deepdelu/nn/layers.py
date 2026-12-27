"""Neural layers operate on the final feature axis."""

import numpy as np

from deepdelu.engine.tensor import Tensor
from .module import Module, Parameter


def _tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def _ids(indices, size):
    ids = np.asarray(indices)
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= size):
        raise ValueError(f"Expected integer token IDs in [0, {size}).")
    return ids


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True, *, rng=None):
        super().__init__()
        if min(in_features, out_features) < 1:
            raise ValueError("Feature sizes must be positive.")
        bound = np.sqrt(6 / (in_features + out_features))
        rng = np.random.default_rng(rng)
        self.weight = Parameter(rng.uniform(-bound, bound, (out_features, in_features)))
        self.bias = Parameter(np.zeros(out_features)) if bias else None

    def forward(self, x):
        y = _tensor(x) @ self.weight.T
        return y if self.bias is None else y + self.bias


class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, *, rng=None):
        super().__init__()
        if min(num_embeddings, embedding_dim) < 1:
            raise ValueError("Embedding dimensions must be positive.")
        rng = np.random.default_rng(rng)
        self.weight = Parameter(rng.normal(0., 0.02, (num_embeddings, embedding_dim)))

    def forward(self, indices):
        return self.weight[_ids(indices, self.weight.shape[0])]


class LayerNorm(Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        if dim < 1 or not np.isfinite(eps) or eps <= 0:
            raise ValueError("LayerNorm requires positive dim and epsilon.")
        self.weight = Parameter(np.ones(dim))
        self.bias = Parameter(np.zeros(dim))
        self.eps = eps

    def forward(self, x):
        x = _tensor(x)
        if not x.ndim or x.shape[-1] != self.weight.size:
            raise ValueError("Unexpected LayerNorm feature dimension.")
        centered = x - x.mean(axis=-1, keepdims=True)
        variance = (centered**2).mean(axis=-1, keepdims=True)
        return centered / (variance + self.eps)**0.5 * self.weight + self.bias


class Dropout(Module):
    def __init__(self, p=0.5, *, rng=None):
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError("Dropout probability must be in [0, 1).")
        self.p = p
        self.rng = np.random.default_rng(rng)

    def forward(self, x):
        x = _tensor(x)
        if not self.training or not self.p:
            return x
        return x * (self.rng.random(x.shape) >= self.p) / (1 - self.p)


class GELU(Module):
    def forward(self, x):
        return _tensor(x).gelu()


def cross_entropy(logits, targets, ignore_index=None):
    """Mean negative log likelihood of integer class IDs on the last axis."""
    logits = _tensor(logits)
    labels = np.asarray(targets)
    if not logits.ndim or labels.shape != logits.shape[:-1] or labels.dtype.kind not in "iu":
        raise ValueError("Integer targets must match the leading axes of logits.")
    labels = labels.ravel()
    rows = np.arange(labels.size)
    if ignore_index is not None:
        rows = rows[labels != ignore_index]
    if not rows.size:
        raise ValueError("At least one target must be present.")
    classes = logits.shape[-1]
    ids = _ids(labels[rows], classes)
    log_probs = logits.log_softmax().reshape(-1, classes)
    return _tensor(-log_probs[rows, ids].mean())


class CrossEntropyLoss(Module):
    def __init__(self, ignore_index=None):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        return cross_entropy(logits, targets, self.ignore_index)
