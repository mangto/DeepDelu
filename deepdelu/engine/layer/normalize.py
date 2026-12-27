import numpy as np


class normalize:
    """Min-max normalization over all features of each sample."""

    def __init__(self, size: int, Range: tuple[float, float] = (0., 1.)) -> None:
        self.size = size
        self.Range = Range
        self.inclination = 1.

    def compile(self, **kwargs):
        return True

    def forward(self, x: np.ndarray):
        self.previous = np.asarray(x, dtype=float).copy()
        # A single image may have more than one dimension.
        if self.previous.size == self.size:
            self.axes = None
        elif self.previous.ndim >= 2 and np.prod(self.previous.shape[1:]) == self.size:
            self.axes = tuple(range(1, self.previous.ndim))
        else:
            raise ValueError("Normalization size must match the sample size.")
        self.low = self.previous.min(axis=self.axes, keepdims=True)
        self.high = self.previous.max(axis=self.axes, keepdims=True)
        self.den = self.high - self.low + 1e-15
        self.inclination = (max(self.Range) - min(self.Range)) / self.den
        return self.inclination * (self.previous - self.low) + min(self.Range)

    def backward(self, **kwargs) -> np.ndarray:
        g = np.asarray(kwargs["loss"], dtype=float)
        if g.shape != self.previous.shape:
            raise ValueError("Gradient shape must match normalization input.")

        def total(a):
            return a.sum(axis=self.axes, keepdims=True)

        lo = self.previous == self.low
        hi = self.previous == self.high
        lo = lo / total(lo)
        hi = hi / total(hi)
        weighted = total(g * (self.previous - self.low)) / self.den
        dx = self.inclination * (g - total(g) * lo - weighted * (hi - lo))
        return np.where(self.high == self.low, 0., dx)

    def update(self, lrate: float) -> None:
        return
