import numpy as np


class flatten:
    """Flatten a single sample or a batch with a declared sample shape."""

    sample_shape = None  # Older saved layers only contain the flattened size.

    def __init__(self, size: tuple[int, ...] = None) -> None:
        self.size = None if size is None else int(np.prod(size))
        self.sample_shape = None if size is None else tuple(np.atleast_1d(size))

    def compile(self, **kwargs):
        return True

    def forward(self, x: np.ndarray):
        x = np.asarray(x)
        self.input_shape = x.shape
        if self.sample_shape is None or x.shape == self.sample_shape:
            return x.flatten()
        if x.shape[1:] == self.sample_shape:
            return x.reshape(len(x), self.size)
        raise ValueError("Expected a sample or batch matching the flatten shape.")

    def backward(self, **kwargs) -> np.ndarray:
        return np.asarray(kwargs["loss"]).reshape(self.input_shape)

    def update(self, lrate: float) -> None:
        return
