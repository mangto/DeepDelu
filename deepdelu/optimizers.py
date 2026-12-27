"""Optimizers for network.compile. Use one instance per network."""

import numpy as np

from deepdelu.engine.layer import dense


class Optimizer:
    def __init__(self, lr):
        if not np.isfinite(lr) or lr < 0:
            raise ValueError("Learning rate must be finite and nonnegative.")
        self.lr = lr

    def reset(self):
        """Clear state when the network reinitializes its parameters."""

    def step(self, layers):
        raise NotImplementedError


class SGD(Optimizer):
    """Plain stochastic gradient descent."""

    def __init__(self, lr=0.01):
        super().__init__(lr)

    def step(self, layers):
        for layer in layers:
            layer.update(self.lr)


class Adam(Optimizer):
    """Adam with independent moments per dense weight and bias tensor."""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(lr)
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("Adam betas must be in [0, 1).")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Adam epsilon must be positive and finite.")
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.reset()

    def reset(self):
        self.t = 0
        self.moments = {}

    def step(self, layers):
        self.t += 1
        for index, layer in enumerate(layers):
            if not isinstance(layer, dense):
                continue
            for name in ("weights", "biases"):
                param = getattr(layer, name)
                grad = getattr(layer, "d" + name)
                key = (index, name)
                if key not in self.moments:
                    self.moments[key] = (np.zeros_like(param), np.zeros_like(param))
                m, v = self.moments[key]
                m *= self.beta1
                m += (1 - self.beta1) * grad
                v *= self.beta2
                v += (1 - self.beta2) * grad ** 2
                m_hat = m / (1 - self.beta1 ** self.t)
                v_hat = v / (1 - self.beta2 ** self.t)
                param -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
