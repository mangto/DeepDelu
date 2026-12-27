"""Run python -m examples.tiny_ddpm [--output samples.pgm] from the repo root."""

import argparse

import numpy as np

from deepdelu import AdamW, DDPM, UNet
from ._images import save_strip, shapes


def train(updates=300):
    x = shapes()
    model = UNet(base_channels=8, seed=7)
    diffusion = DDPM(model, steps=16, seed=11)
    opt = AdamW(model.parameters(), lr=0.004)
    probe = np.random.default_rng(23).standard_normal(x.shape)

    def noise_error():
        with model.inference():
            return diffusion.loss(x, [2, 6, 10, 14], probe).item()

    initial = noise_error()
    for _ in range(updates):
        opt.zero_grad()
        diffusion.loss(x).backward()
        opt.step()
    return diffusion, initial, noise_error()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    parser.add_argument("--updates", type=int, default=300)
    args = parser.parse_args()
    diffusion, before, after = train(args.updates)
    samples = diffusion.sample((4, 1, 16, 16), seed=17)
    print(f"Fixed-probe noise MSE {before:.5f} -> {after:.5f}")
    print(f"DDPM samples {samples.shape} range [{samples.min():.3f}, {samples.max():.3f}]")
    if args.output:
        save_strip(args.output, samples)
