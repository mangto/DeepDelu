"""Reparameterization, loss, checkpoint and tiny training regressions."""

import io
import unittest

import numpy as np

import deepdelu as dd
from examples.tiny_vae import train
from test_gradients import finite_difference


class VAETests(unittest.TestCase):
    def test_loss_and_reparameterization_gradients(self):
        rng = np.random.default_rng(14)
        vae = dd.VAE((1, 2, 2), latent_dim=2, seed=3)
        target = rng.normal(size=(2, 1, 2, 2))
        noise = rng.normal(size=(2, 2))
        mu, lv = [dd.Tensor(rng.normal(size=(2, 2)), True) for _ in range(2)]
        z = vae.reparameterize(mu, lv, noise)
        y = (z**2).reshape(2, 1, 1, 2)
        reconstruction = dd.nn.concat((y, -y), axis=2)
        loss = dd.vae_loss(target, reconstruction, mu, lv, beta=.2)
        loss.backward()

        def objective(m, l):
            code = (m + np.exp(l / 2) * noise)**2
            pred = np.stack([code, -code], axis=1)[:, None]
            kl = (np.exp(l) - 1 - l + m*m).sum(1).mean() / 2
            return np.mean((pred - target)**2) + .2 * kl

        self.assertAlmostEqual(loss.item(), objective(mu.data, lv.data))
        dm = finite_difference(lambda m: objective(m, lv.data), mu.data)
        dl = finite_difference(lambda l: objective(mu.data, l), lv.data)
        np.testing.assert_allclose(mu.grad, dm, atol=1e-7)
        np.testing.assert_allclose(lv.grad, dl, atol=1e-7)
        np.testing.assert_allclose(reconstruction.grad, 2*(reconstruction.data-target)/target.size)

    def test_odd_shape_and_end_to_end_gradients(self):
        vae = dd.VAE((2, 3, 5), latent_dim=2, hidden_channels=2, seed=4)
        x = dd.Tensor(np.random.default_rng(1).uniform(-1, 1, (1, 2, 3, 5)), True)
        noise = np.array([[.2, -.3]])
        output = vae(x, noise)
        self.assertEqual(output[0].shape, x.shape)
        self.assertEqual(output[1].shape, (1, 2))
        dd.vae_loss(x.data, *output).backward()
        for p in vae.parameters():
            self.assertTrue(np.isfinite(p.grad).all())
        with vae.inference():
            expected = finite_difference(lambda v: dd.vae_loss(x.data, *vae(v, noise)).item(), x.data)
        np.testing.assert_allclose(x.grad, expected, atol=1e-7)
        with self.assertRaises(ValueError):
            vae(np.ones((1, 1, 3, 5)))
        with self.assertRaises(ValueError):
            vae(x, np.zeros(2))

    def test_inference_restores_modes_and_checkpoint(self):
        model = dd.VAE(seed=5)
        model.encoder.eval()
        x = np.ones((2, 1, 16, 16))
        with model.inference():
            y, mu, _ = model(x)
            self.assertFalse(y.requires_grad)
            np.testing.assert_allclose(y.data, model.decode(mu).data)
        self.assertTrue(model.training)
        self.assertFalse(model.encoder.training)
        buf = io.BytesIO()
        model.save(buf)
        buf.seek(0)
        other = dd.VAE(seed=6).load(buf)
        samples = model.sample(3, seed=7)
        np.testing.assert_array_equal(samples, other.sample(3, seed=7))
        self.assertEqual(samples.shape, (3, 1, 16, 16))
        self.assertTrue(np.all(np.abs(samples) <= 1.))

    def test_training(self):
        model, start, end = train(steps=40)
        self.assertLess(end, start * .4)
        self.assertTrue(np.isfinite(model.sample(2, seed=4)).all())
