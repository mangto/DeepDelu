import numpy as np


def _pair(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")
    if not y_true.size:
        raise ValueError("Loss requires at least one value.")
    return y_true, y_pred


def MSE(y_true: np.ndarray, y_pred: np.ndarray, derivative: bool = False):
    """Mean squared error over all elements, or its gradient."""
    y_true, y_pred = _pair(y_true, y_pred)
    diff = y_pred - y_true
    return 2 * diff / diff.size if derivative else np.mean(diff ** 2)


def CategoricalCrossEntropy(y_true: np.ndarray, y_pred: np.ndarray,
                            derivative: bool = False):
    """Mean cross-entropy per example; classes occupy the last axis.

    A single probability vector is one example (not a batch of classes).
    The gradient matches the same epsilon-stabilized forward expression.
    """
    y_true, y_pred = _pair(y_true, y_pred)
    if y_pred.ndim == 0:
        raise ValueError("Categorical cross-entropy needs a class axis.")
    if not np.all(np.isfinite(y_pred)) or np.any((y_pred < 0) | (y_pred > 1)):
        raise ValueError("Predictions must be finite probabilities in [0, 1].")
    n = y_pred.size // y_pred.shape[-1]
    safe = y_pred + 1e-15
    if derivative:
        return -y_true / safe / n
    return -np.sum(y_true * np.log(safe)) / n
