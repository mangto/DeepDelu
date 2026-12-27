"""Run from the repository root with python -m examples.autograd_xor."""

import numpy as np
import deepdelu as dd


def train(steps=500, lr=0.5):
    x, labels = dd.datasets.unzip(dd.datasets.XOR)
    x = np.asarray(x, dtype=float)
    targets = np.eye(2)[np.ravel(labels)]
    rng = np.random.default_rng(7)
    parameters = [
        dd.Tensor(value, requires_grad=True)
        for value in (rng.normal(size=(2, 8)) * 0.5, np.zeros(8),
                      rng.normal(size=(8, 2)) * 0.5, np.zeros(2))
    ]

    def forward(w1, b1, w2, b2):
        return (((x @ w1 + b1).tanh() @ w2) + b2).softmax()

    losses = []
    for _ in range(steps):
        probabilities = forward(*parameters)
        loss = -(targets * (probabilities + 1e-12).log()).sum(axis=1).mean()
        losses.append(loss.item())
        loss.backward()
        # New leaves keep each training step independent of earlier graphs.
        parameters = [dd.Tensor(p.data - lr * p.grad, requires_grad=True)
                      for p in parameters]

    return losses, forward(*parameters).detach().data


if __name__ == "__main__":
    history, predictions = train()
    print(f"Cross-entropy {history[0]:.6f} -> {history[-1]:.6f}")
    for (features, target), probabilities in zip(dd.datasets.XOR, predictions):
        print(f"{features} -> {probabilities.argmax()} (expected {target[0]})")
