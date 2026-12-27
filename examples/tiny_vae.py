"""Run python -m examples.tiny_vae [--output samples.pgm] from the repo root."""

import argparse

import numpy as np

from deepdelu import AdamW, VAE, vae_loss
from ._images import save_strip, shapes


def train(steps=160):
    x = shapes()
    model = VAE(seed=7)
    opt = AdamW(model.parameters(), lr=0.005)

    def reconstruction_error():
        with model.inference():
            reconstruction, _, _ = model(x)
            return np.mean((reconstruction.data - x)**2)

    initial = reconstruction_error()
    for _ in range(steps):
        opt.zero_grad()
        loss = vae_loss(x, *model(x), beta=0.02)
        loss.backward()
        opt.step()
    return model, initial, reconstruction_error()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    args = parser.parse_args()
    model, before, after = train()
    samples = model.sample(4, seed=11)
    print(f"Reconstruction MSE {before:.5f} -> {after:.5f}")
    print(f"Prior samples {samples.shape} range [{samples.min():.3f}, {samples.max():.3f}]")
    if args.output:
        save_strip(args.output, samples)
