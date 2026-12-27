"""U-Net, Gaussian diffusion schedule and seeded sampler tests."""

import io
import unittest

import numpy as np

import deepdelu as dd
from examples.tiny_ddpm import train


class DiffusionTests(unittest.TestCase):
    def test_noise_schedule_and_gradients(self):
        diffusion = dd.DDPM(dd.UNet(seed=4), steps=12)
        self.assertTrue(((diffusion.betas > 0) & (diffusion.betas < 1)).all())
        self.assertTrue((np.diff(diffusion.alpha_bar) < 0).all())
        self.assertEqual(diffusion.posterior_variance[0], 0.)
        self.assertTrue((diffusion.posterior_variance[1:] > 0).all())
        bar = np.cumprod(1 - diffusion.betas)
        np.testing.assert_allclose(diffusion.alpha_bar, bar)
        x = dd.Tensor(np.ones((3, 1, 4, 4)), True)
        noise = np.random.default_rng(3).standard_normal(x.shape)
        t = [0, 6, 11]
        alpha = bar[t, None, None, None]
        noisy = diffusion.q_sample(x, t, noise)
        np.testing.assert_allclose(noisy.data, np.sqrt(alpha) + np.sqrt(1 - alpha) * noise)
        noisy.sum().backward()
        np.testing.assert_allclose(x.grad, np.broadcast_to(np.sqrt(alpha), x.shape))

    def test_conditioning_attention_and_odd_skip_shapes(self):
        model = dd.UNet(in_channels=2, base_channels=4, attention=True, seed=12)
        x = dd.Tensor(np.ones((2, 2, 5, 7)), True)
        y = model(x, [0, 3])
        self.assertEqual(y.shape, x.shape)
        self.assertFalse(np.allclose(y.data[0], y.data[1]))
        y.mean().backward()
        self.assertTrue(np.isfinite(x.grad).all())
        for p in model.parameters():
            self.assertEqual(p.grad.shape, p.shape)
            self.assertTrue(np.isfinite(p.grad).all())
        with model.inference():
            np.testing.assert_allclose(model(x, [0, 3]).data, y.data, atol=1e-10)

    def test_noise_objective_and_directional_gradient(self):
        model = dd.UNet(base_channels=2, groups=1, seed=3)
        d = dd.DDPM(model, steps=5)
        rng = np.random.default_rng(4)
        x = dd.Tensor(rng.normal(size=(2, 1, 4, 5)), True)
        t = [1, 3]
        noise = rng.standard_normal(x.shape)
        loss = d.loss(x, t, noise)
        loss.backward()
        v = rng.normal(size=x.shape)
        with model.inference():
            y = model(d.q_sample(x.data, t, noise), t)
            self.assertAlmostEqual(loss.item(), np.mean((y.data - noise)**2))
            plus = d.loss(x.data + 1e-6*v, t, noise).item()
            minus = d.loss(x.data - 1e-6*v, t, noise).item()
        self.assertAlmostEqual((x.grad*v).sum(), (plus-minus)/2e-6, places=6)

    def test_reverse_chain_matches_posterior(self):
        class ZeroNoise(dd.nn.Module):
            def forward(self, x, t):
                if self.training:
                    raise AssertionError("Sampler must enter eval mode.")
                return dd.Tensor(np.zeros_like(x))

        d = dd.DDPM(ZeroNoise(), steps=4)
        shape = (2, 1, 3, 4)
        rng = np.random.default_rng(73)
        x = rng.standard_normal(shape)
        for i in range(3, -1, -1):
            current = d.alpha_bar[i]
            previous = d.alpha_bar[i-1] if i else 1.
            clean = np.clip(x / np.sqrt(current), -1., 1.)
            # Combine the Gaussian prior and likelihood in precision form.
            if i:
                variance = 1 / (1/(1-previous) + d.alphas[i]/d.betas[i])
                mean = variance * (np.sqrt(previous)*clean/(1-previous)
                                   + np.sqrt(d.alphas[i])*x/d.betas[i])
                x = mean + np.sqrt(variance)*rng.standard_normal(shape)
            else:
                x = clean
        np.testing.assert_allclose(d.sample(shape, seed=73), x, atol=1e-12)
        self.assertTrue(d.model.training)

    def test_checkpoint_and_seed(self):
        model = dd.UNet(base_channels=4, seed=17)
        d = dd.DDPM(model, steps=6)
        buf = io.BytesIO()
        model.save(buf)
        buf.seek(0)
        restored = dd.UNet(base_channels=4, seed=20).load(buf)
        other = dd.DDPM(restored, steps=6)
        shape = (2, 1, 5, 7)
        x = np.ones(shape)
        np.testing.assert_array_equal(model(x, 2).data, restored(x, 2).data)
        a = d.sample(shape, seed=1)
        self.assertEqual(a.shape, shape)
        self.assertTrue((np.abs(a) <= 1.).all())
        np.testing.assert_array_equal(a, other.sample(shape, seed=1))
        self.assertFalse(np.array_equal(a, d.sample(shape, seed=2)))

    def test_validation(self):
        d = dd.DDPM(dd.UNet(seed=2), steps=8)
        x = np.ones((2, 1, 8, 8))
        for t in (-1, 8, [1], [1., 2.], [[0, 1]]):
            with self.assertRaises(ValueError):
                d.q_sample(x, t)
        with self.assertRaises(ValueError):
            d.loss(x, 4, np.ones((1, 8, 8)))
        with self.assertRaises(ValueError):
            d.sample((1, 8, 8))
        with self.assertRaises(ValueError):
            dd.DDPM(d.model, steps=1)

    def test_fresh_noise_training(self):
        diffusion, start, end = train(updates=30)
        self.assertLess(end, start * .6)
        self.assertTrue(np.isfinite(diffusion.sample((1, 1, 16, 16), seed=15)).all())
