"""Small convolutional variational autoencoder for normalized NCHW images."""

import numpy as np

from deepdelu import nn
from deepdelu.nn.layers import _tensor
from deepdelu.nn.vision import _image, _integer


def vae_loss(target, reconstruction, mean, logvar, beta=1e-3):
    """Pixel mean squared error plus beta times the per-image Gaussian KL."""
    target, reconstruction = _image(target), _image(reconstruction)
    mean, logvar = _tensor(mean), _tensor(logvar)
    if (target.shape != reconstruction.shape or mean.shape != logvar.shape
            or mean.ndim != 2 or mean.shape[0] != target.shape[0] or not mean.size):
        raise ValueError("Expected matching images and (batch, latent_dim) statistics.")
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative.")
    mse = ((reconstruction - target)**2).mean()
    kl = 0.5 * (mean**2 + logvar.exp() - logvar - 1).sum(axis=1).mean()
    return _tensor(mse + beta * kl)


class VAE(nn.Module):
    def __init__(self, image_shape=(1, 16, 16), latent_dim=4, hidden_channels=8, *, seed=None):
        super().__init__()
        self.image_shape = tuple(_integer(v) for v in image_shape)
        channels, height, width = self.image_shape
        self.latent_dim = _integer(latent_dim)
        hidden = _integer(hidden_channels)
        self.feature_shape = (hidden, (height + 1)//2, (width + 1)//2)
        size = int(np.prod(self.feature_shape))
        self.rng = np.random.default_rng(seed)
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, stride=2, padding=1, rng=self.rng), nn.SiLU())
        self.mean = nn.Linear(size, latent_dim, rng=self.rng)
        self.logvar = nn.Linear(size, latent_dim, rng=self.rng)
        self.project = nn.Linear(latent_dim, size, rng=self.rng)
        self.decoder = nn.Sequential(
            nn.Upsample(2), nn.Conv2d(hidden, hidden, 3, padding=1, rng=self.rng),
            nn.SiLU(), nn.Conv2d(hidden, channels, 3, padding=1, rng=self.rng))

    def encode(self, x):
        x = _image(x)
        if x.shape[1:] != self.image_shape:
            raise ValueError("Input must match the configured VAE image_shape.")
        h = self.encoder(x).reshape(x.shape[0], -1)
        return self.mean(h), self.logvar(h)

    def reparameterize(self, mean, logvar, noise=None):
        mean, logvar = _tensor(mean), _tensor(logvar)
        if noise is None:
            noise = self.rng.standard_normal(mean.shape)
        noise = _tensor(noise)
        if mean.shape != logvar.shape or noise.shape != mean.shape:
            raise ValueError("Noise and latent statistics must have the same shape.")
        return mean + (0.5 * logvar).exp() * noise

    def decode(self, z):
        z = _tensor(z)
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError("Expected (batch, latent_dim) codes.")
        h = self.project(z).reshape(z.shape[0], *self.feature_shape)
        _, height, width = self.image_shape
        return _tensor(self.decoder(h).tanh()[:, :, :height, :width])

    def forward(self, x, noise=None):
        mean, logvar = self.encode(x)
        z = self.reparameterize(mean, logvar, noise) if self.training or noise is not None else mean
        return self.decode(z), mean, logvar

    def sample(self, count, *, seed=None):
        rng = np.random.default_rng(seed)
        with self.inference():
            return self.decode(rng.standard_normal((_integer(count), self.latent_dim))).data
