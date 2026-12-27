import numpy as np

from deepdelu.utils.activation_functions import activation_backward, sigmoid


class dense:
    """Fully connected layer with features on the last axis."""

    initializer = "legacy"  # Default for models saved before initializer support.

    def __init__(self, size: int, acfunc=sigmoid, InputShape: int = None,
                 initializer: str = "legacy") -> None:
        if initializer not in ("legacy", "xavier", "he"):
            raise ValueError("initializer must be 'legacy', 'xavier' or 'he'.")
        self.size = size
        self.acfunc = acfunc
        self.InputShape = InputShape
        self.initializer = initializer

    def compile(self, **kwargs):
        previous = kwargs.get("previous_layer")
        fan_in = previous.size if previous is not None else self.InputShape
        if not fan_in or fan_in < 0 or self.size <= 0:
            raise ValueError("Dense requires positive input and output sizes.")

        bound = 1 / fan_in
        if self.initializer == "xavier":
            bound = np.sqrt(6 / (fan_in + self.size))
        elif self.initializer == "he":
            bound = np.sqrt(6 / fan_in)
        self.weights = np.random.uniform(-bound, bound, (self.size, fan_in))
        self.biases = np.zeros(self.size)
        return True

    def forward(self, x: np.ndarray):
        x = np.asarray(x)
        if x.ndim not in (1, 2) or x.shape[-1] != self.weights.shape[1]:
            raise ValueError("Expected (features,) or (batch, features) input.")
        self.previous = x
        self.raw = x @ self.weights.T + self.biases
        self.activation = self.acfunc(self.raw)
        return self.activation

    def backward(self, **kwargs) -> np.ndarray:
        loss = np.asarray(kwargs["loss"])
        if loss.shape != self.raw.shape:
            raise ValueError("Gradient shape must match dense output.")
        grad = activation_backward(self.acfunc, self.raw, loss)
        # The loss derivative already includes the batch reduction.
        rows = np.atleast_2d(grad)
        self.dweights = rows.T @ np.atleast_2d(self.previous)
        self.dbiases = rows.sum(axis=0)
        return grad @ self.weights

    def update(self, lrate: float) -> None:
        self.weights -= lrate * self.dweights
        self.biases -= lrate * self.dbiases
