import numpy as np


class normalize:
    def __init__(self, size: int, Range: tuple[float, float] = (0., 1.)) -> None:
        self.size = size
        self.Range = Range
        self.inclination = 1.

    def compile(self, **kwargs):
        return True

    def forward(self, x: np.ndarray):
        self.previous = np.asarray(x, dtype=float).copy()
        self.low = np.min(self.previous)
        self.high = np.max(self.previous)
        self.den = self.high - self.low + 1e-15
        self.inclination = (max(self.Range) - min(self.Range)) / self.den
        return self.inclination * (self.previous - self.low) + min(self.Range)

    def backward(self, **kwargs) -> np.ndarray:
        g = np.asarray(kwargs["loss"], dtype=float)
        if g.shape != self.previous.shape:
            raise ValueError("Gradient shape must match normalization input.")
        # Constant inputs are degenerate; choose a zero subgradient.
        if self.high == self.low:
            return np.zeros_like(g)
        lo = (self.previous == self.low).astype(float)
        hi = (self.previous == self.high).astype(float)
        lo /= lo.sum()
        hi /= hi.sum()
        weighted = np.sum(g * (self.previous - self.low)) / self.den
        return self.inclination * (g - np.sum(g) * lo - weighted * (hi - lo))

    def update(self, lrate: float) -> None:
        return
