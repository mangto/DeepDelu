"""Batch-first self-attention and a pre-normalized decoder block."""

import numpy as np

from deepdelu.engine.tensor import _result
from .module import Module, Sequential
from .layers import Dropout, GELU, LayerNorm, Linear, _tensor


def _valid_tokens(padding_mask, shape):
    if padding_mask is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(padding_mask)
    if mask.dtype.kind != "b" or mask.shape != shape:
        raise ValueError("padding_mask must be boolean with shape (batch, time).")
    return ~mask


def _masked_softmax(scores, allowed):
    # Never subtract -inf from itself or divide by zero for fully masked rows.
    masked = np.where(allowed, scores.data, -np.inf)
    maximum = np.where(allowed.any(-1, keepdims=True), masked.max(-1, keepdims=True), 0.)
    exp = np.exp(masked - maximum)
    weights = exp / np.maximum(exp.sum(-1, keepdims=True), 1.)

    def backward(g):
        return weights * (g - (g * weights).sum(-1, keepdims=True))

    return _result(weights, (scores, backward))


class MultiHeadAttention(Module):
    """Self-attention on (batch, time, dim). True masks both keys and queries."""

    def __init__(self, dim, num_heads, causal=False, dropout=0., *, rng=None):
        super().__init__()
        if dim < 1 or num_heads < 1 or dim % num_heads:
            raise ValueError("dim must be a positive multiple of num_heads.")
        self.dim, self.num_heads = dim, num_heads
        self.head_dim = dim // num_heads
        self.causal = causal
        rng = np.random.default_rng(rng)
        self.query = Linear(dim, dim, rng=rng)
        self.key = Linear(dim, dim, rng=rng)
        self.value = Linear(dim, dim, rng=rng)
        self.proj = Linear(dim, dim, rng=rng)
        self.dropout = Dropout(dropout, rng=rng)

    def forward(self, x, padding_mask=None, return_weights=False):
        x = _tensor(x)
        if x.ndim != 3 or x.shape[2] != self.dim or not x.shape[1]:
            raise ValueError("Expected (batch, time, dim) with nonempty time.")
        batch, time, dim = x.shape
        valid = _valid_tokens(padding_mask, (batch, time))
        allowed = valid[:, None, :, None] & valid[:, None, None, :]
        if self.causal:
            allowed &= np.tri(time, dtype=bool)

        def heads(layer):
            return layer(x).reshape(batch, time, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k, v = heads(self.query), heads(self.key), heads(self.value)
        scores = _tensor(q @ k.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        weights = _masked_softmax(scores, allowed)
        mixed = self.dropout(weights) @ v
        joined = mixed.transpose(0, 2, 1, 3).reshape(batch, time, dim)
        output = self.proj(joined) * valid[..., None]
        return (output, weights) if return_weights else output


class TransformerBlock(Module):
    """Pre-norm causal attention and a 4x GELU feed-forward network."""

    def __init__(self, dim, num_heads, dropout=0., *, rng=None):
        super().__init__()
        rng = np.random.default_rng(rng)
        self.norm1 = LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, causal=True, dropout=dropout, rng=rng)
        self.dropout = Dropout(dropout, rng=rng)
        self.norm2 = LayerNorm(dim)
        self.mlp = Sequential(Linear(dim, 4 * dim, rng=rng), GELU(),
                              Linear(4 * dim, dim, rng=rng), Dropout(dropout, rng=rng))

    def forward(self, x, padding_mask=None):
        x = _tensor(x)
        x = x + self.dropout(self.attn(self.norm1(x), padding_mask))
        return x + self.mlp(self.norm2(x))
