"""Reverse-mode helpers. Edges point to parents and carry a gradient pullback."""

import numpy as np


def _unbroadcast(grad, shape):
    """Sum contributions over leading and singleton broadcast dimensions."""
    grad = np.asarray(grad)
    if grad.shape == shape:
        return grad
    extra = grad.ndim - len(shape)
    axes = tuple(range(extra)) + tuple(i + extra for i, size in enumerate(shape)
                                       if size == 1)
    return grad.sum(axis=axes, keepdims=True).reshape(shape) if axes else grad


def _topological_order(root):
    # Tensor equality is value-based, so identify graph nodes by identity.
    seen = set()
    order = []
    stack = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            for parent, _, version in node._edges:
                if parent._version != version:
                    raise RuntimeError("Parameter changed after forward. Run forward again.")
                stack.append((parent, False))
    return reversed(order)


def backward(root, seed):
    # Each invocation propagates only its own contributions. Persisted .grad
    # values may include previous backward calls, even on shared subgraphs.
    pending = {id(root): seed}
    for node in _topological_order(root):
        grad = pending.pop(id(node))
        if node.grad is None:
            node.grad = np.array(grad, copy=True)
        else:
            node.grad += grad
        for parent, pullback, _ in node._edges:
            contribution = _unbroadcast(pullback(grad), parent.shape)
            key = id(parent)
            if key in pending:
                contribution = pending[key] + contribution
            pending[key] = contribution


def matmul_grad(grad, a, b, *, left):
    """Restore the matrix axes NumPy drops for vector operands."""
    left_vector, right_vector = a.ndim == 1, b.ndim == 1
    if right_vector:
        grad = np.expand_dims(grad, -1)
        b = b[:, None]
    if left_vector:
        grad = np.expand_dims(grad, -2)
        a = a[None, :]
    if left:
        result = grad @ b.swapaxes(-1, -2)
        return result.squeeze(-2) if left_vector else result
    result = a.swapaxes(-1, -2) @ grad
    return result.squeeze(-1) if right_vector else result
