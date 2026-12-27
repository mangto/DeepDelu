"""A two-resolution time-conditioned U-Net and an epsilon-prediction DDPM."""

import numpy as np

from deepdelu import nn
from deepdelu.nn.layers import _tensor
from deepdelu.nn.vision import _image, _integer


def _times(t, batch, steps=None):
    t = np.asarray(t)
    if t.ndim == 0:
        t = np.broadcast_to(t, (batch,))
    if (t.shape != (batch,) or t.dtype.kind not in "iu" or np.any(t < 0)
            or (steps is not None and np.any(t >= steps))):
        raise ValueError("Expected a valid integer step or one step per image.")
    return t


class _Residual(nn.Module):
    def __init__(self, inputs, outputs, time_dim, groups, rng):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(groups, inputs), nn.SiLU(),
                                   nn.Conv2d(inputs, outputs, 3, padding=1, rng=rng))
        self.norm = nn.GroupNorm(groups, outputs)
        self.time = nn.Linear(time_dim, outputs, rng=rng)
        self.second = nn.Sequential(nn.SiLU(), nn.Conv2d(outputs, outputs, 3, padding=1, rng=rng))
        self.skip = nn.Conv2d(inputs, outputs, 1, rng=rng) if inputs != outputs else None

    def forward(self, x, embedding):
        h = self.norm(self.first(x))
        h = h + self.time(embedding).reshape(x.shape[0], -1, 1, 1)
        shortcut = self.skip(x) if self.skip is not None else x
        return shortcut + self.second(h)


class UNet(nn.Module):
    """Predict one noise value per pixel, including on odd-sized inputs."""

    def __init__(self, in_channels=1, base_channels=8, groups=2, attention=False, *, seed=None):
        super().__init__()
        self.in_channels = _integer(in_channels)
        c = _integer(base_channels)
        rng = np.random.default_rng(seed)
        self.frequencies = np.exp(-np.log(10000.) * np.arange(2*c) / (2*c))
        self.time = nn.Sequential(nn.Linear(4*c, 4*c, rng=rng), nn.SiLU())
        self.input = nn.Conv2d(in_channels, c, 3, padding=1, rng=rng)
        self.encoder = _Residual(c, c, 4*c, groups, rng)
        self.down = nn.Conv2d(c, 2*c, 3, stride=2, padding=1, rng=rng)
        self.middle = _Residual(2*c, 2*c, 4*c, groups, rng)
        self.attention = None
        if attention:
            self.attention = nn.Sequential(nn.LayerNorm(2*c),
                                           nn.MultiHeadAttention(2*c, 2, rng=rng))
        self.up = nn.Upsample(2)
        self.decoder = _Residual(3*c, c, 4*c, groups, rng)
        self.output = nn.Sequential(nn.GroupNorm(groups, c), nn.SiLU(),
                                    nn.Conv2d(c, in_channels, 3, padding=1, rng=rng))

    def forward(self, x, t):
        x = _image(x, self.in_channels)
        batch, _, height, width = x.shape
        angles = _times(t, batch)[:, None] * self.frequencies
        time = self.time(np.concatenate((np.sin(angles), np.cos(angles)), axis=1))
        skip = self.encoder(self.input(x), time)
        h = self.middle(self.down(skip), time)
        if self.attention is not None:
            n, c, rows, cols = h.shape
            tokens = h.reshape(n, c, rows*cols).transpose(0, 2, 1)
            tokens = tokens + self.attention(tokens)
            h = tokens.transpose(0, 2, 1).reshape(n, c, rows, cols)
        up = self.up(h)[:, :, :height, :width]
        return self.output(self.decoder(nn.concat((up, skip), axis=1), time))


class DDPM:
    """Cosine schedule with timesteps 0..steps-1 and a clipped clean estimate."""

    def __init__(self, model, steps=32, *, seed=None):
        self.model = model
        self.steps = _integer(steps, 2)
        self.rng = np.random.default_rng(seed)
        u = np.linspace(0., 1., self.steps + 1)
        curve = np.cos((u + .008) / 1.008 * np.pi / 2)**2
        self.betas = np.clip(1 - curve[1:] / curve[:-1], 1e-8, .999)
        self.alphas = 1 - self.betas
        self.alpha_bar = np.cumprod(self.alphas)
        previous = np.r_[1., self.alpha_bar[:-1]]
        self.posterior_variance = self.betas * (1 - previous) / (1 - self.alpha_bar)
        self._clean_coeff = np.sqrt(previous) * self.betas / (1 - self.alpha_bar)
        self._noisy_coeff = np.sqrt(self.alphas) * (1 - previous) / (1 - self.alpha_bar)

    def _noise(self, x, noise):
        if noise is None:
            return self.rng.standard_normal(x.shape)
        noise = np.asarray(noise, dtype=float)
        if noise.shape != x.shape:
            raise ValueError("Noise shape must match the image batch.")
        return noise

    def q_sample(self, clean, t, noise=None):
        """Draw x_t directly from the clean image and a standard normal sample."""
        clean = _image(clean)
        t = _times(t, clean.shape[0], self.steps)
        alpha = self.alpha_bar[t, None, None, None]
        return clean * np.sqrt(alpha) + self._noise(clean, noise) * np.sqrt(1 - alpha)

    def loss(self, clean, t=None, noise=None):
        """Mean squared error between the actual and predicted noise."""
        clean = _image(clean)
        if t is None:
            t = self.rng.integers(self.steps, size=clean.shape[0])
        t = _times(t, clean.shape[0], self.steps)
        noise = self._noise(clean, noise)
        prediction = self.model(self.q_sample(clean, t, noise), t)
        if prediction.shape != clean.shape:
            raise ValueError("Denoiser output must match the input shape.")
        return _tensor(((prediction - noise)**2).mean())

    def _reverse(self, noisy, step, rng):
        prediction = self.model(noisy, np.full(len(noisy), step)).data
        if prediction.shape != noisy.shape:
            raise ValueError("Denoiser output must match the input shape.")
        alpha = self.alpha_bar[step]
        estimate = (noisy - np.sqrt(1 - alpha) * prediction) / np.sqrt(alpha)
        clean = np.clip(estimate, -1., 1.)
        if step == 0:
            return clean
        mean = self._clean_coeff[step] * clean + self._noisy_coeff[step] * noisy
        return mean + np.sqrt(self.posterior_variance[step]) * rng.standard_normal(noisy.shape)

    def sample(self, shape, *, seed=None):
        """Return an NCHW NumPy batch from a seeded reverse chain."""
        shape = tuple(_integer(v) for v in shape)
        if len(shape) != 4:
            raise ValueError("Expected an NCHW shape.")
        rng = np.random.default_rng(seed)
        noisy = rng.standard_normal(shape)
        with self.model.inference():
            for step in reversed(range(self.steps)):
                noisy = self._reverse(noisy, step, rng)
        return noisy
