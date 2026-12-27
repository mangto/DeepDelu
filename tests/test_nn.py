"""Public API tests for autograd modules and parameters."""
import io
import unittest

import numpy as np

import deepdelu as dd
from deepdelu import nn
from test_gradients import finite_difference


class Modules(unittest.TestCase):
    def test_recursive_registration_deduplicates_and_tracks_changes(self):
        m = nn.Module()
        linear = nn.Linear(2, 3, rng=5)
        m.stack = [{"first": linear}, (linear, nn.Dropout())]
        m.shared = linear.weight
        m.extra = nn.Parameter(1.)
        self.assertEqual(list(m.state_dict()), ["stack.0.first.weight", "stack.0.first.bias",
                                               "extra"])
        self.assertEqual(len(list(m.parameters())), 3)
        self.assertTrue(all(not layer.training for layer in m.eval().modules()))
        self.assertTrue(all(layer.training for layer in m.train().modules()))
        del m.extra
        self.assertEqual(len(list(m.parameters())), 2)

    def test_checkpoint_is_strict_and_atomic(self):
        m = nn.Linear(2, 3, rng=4)
        saved = m.state_dict()
        first = m.weight
        saved["weight"].fill(9.)
        self.assertFalse(np.all(first.data == 9.))
        before = m.weight.data.copy()
        for invalid in ({"weight": saved["weight"]}, dict(saved, other=1.),
                        dict(saved, bias=np.ones(4)), dict(saved, bias=np.full(3, np.nan))):
            with self.assertRaises(ValueError):
                m.load_state_dict(invalid)
            np.testing.assert_array_equal(first.data, before)
        buf = io.BytesIO()
        m.save(buf)
        m.load_state_dict(saved)
        self.assertIs(m.weight, first)
        np.testing.assert_array_equal(first.data, saved["weight"])
        buf.seek(0)
        m.load(buf)
        np.testing.assert_array_equal(m.weight.data, before)
        buf = io.BytesIO()
        np.savez(buf, **{"param.weight": np.array([object()])})
        buf.seek(0)
        with self.assertRaises(ValueError):
            m.load(buf)

    def test_dropout_and_no_grad_are_independent(self):
        m = nn.Dropout(0.5, rng=7)
        x = dd.Tensor(np.ones(64), True)
        with dd.no_grad():
            with dd.no_grad():
                masked = m(x)
            self.assertFalse((x * x).requires_grad)
        self.assertEqual(set(masked.data), {0., 2.})
        y = m(x)
        y.sum().backward()
        np.testing.assert_array_equal(y.data, x.grad)
        self.assertIs(m.eval()(x), x)
        self.assertTrue(m(x).requires_grad)

    def test_embedding_counts_repeated_tokens(self):
        m = nn.Embedding(4, 3, rng=7)
        m([[1, 1], [3, 1]]).sum().backward()
        np.testing.assert_array_equal(m.weight.grad, np.repeat([[0], [3], [0], [1]], 3, 1))
        for bad in ([-1], [4], [1.5]):
            with self.assertRaises(ValueError):
                m(bad)

    def test_layer_norm_linear_and_gelu_gradients(self):
        rng = np.random.default_rng(9)
        m = nn.Sequential(nn.Linear(3, 4, rng=rng), nn.LayerNorm(4), nn.GELU())
        x = dd.Tensor(rng.normal(size=(2, 2, 3)), True)
        g = rng.normal(size=(2, 2, 4))
        m(x).backward(g)
        state = m.state_dict()

        def objective(v):
            y = v @ state["layers.0.weight"].T + state["layers.0.bias"]
            z = (y - y.mean(-1, keepdims=True)) / np.sqrt(y.var(-1, keepdims=True) + 1e-5)
            z = z * state["layers.1.weight"] + state["layers.1.bias"]
            return (g * .5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + .044715*z**3)))).sum()

        np.testing.assert_allclose(x.grad, finite_difference(objective, x.data), atol=1e-7)
        for name, p in m.named_parameters():
            def loss(v):
                state[name] = v
                return objective(x.data)
            expected = finite_difference(loss, p.data)
            state[name] = p.data
            np.testing.assert_allclose(p.grad, expected, atol=1e-7)

    def test_integer_logits_do_not_overflow(self):
        scores = np.array([[127, -128]], dtype=np.int8)
        self.assertAlmostEqual(nn.cross_entropy(scores, [1]).item(), 255.)
        np.testing.assert_allclose(dd.Tensor(scores).softmax().data, [[1., 0.]], atol=1e-12)

    def test_stable_logits_and_ignored_targets(self):
        x = dd.Tensor([[[1000., -1000.], [-800., 800.]]], True)
        with np.errstate(over="raise", invalid="raise"):
            loss = nn.CrossEntropyLoss(ignore_index=-1)(x, [[1, -1]])
            self.assertEqual(loss.item(), 2000.)
            loss.backward()
        np.testing.assert_array_equal(x.grad, [[[1., -1.], [0., 0.]]])
        y = dd.Tensor([[.3, .1, -.4], [.2, -.1, .7]], True)
        nn.cross_entropy(y, [2, 0]).backward()
        expected = finite_difference(lambda v: -np.log(dd.softmax(v)[[0, 1], [2, 0]]).mean(), y.data)
        np.testing.assert_allclose(y.grad, expected, atol=1e-8)
        for ids in ([1], [0, -1], [2, 3], [1., 0.]):
            with self.assertRaises(ValueError):
                nn.cross_entropy(y, ids)

    def test_adamw_and_stale_graph(self):
        p, unused = nn.Parameter(2.), nn.Parameter(4.)
        opt = dd.AdamW([p, unused], lr=.1, betas=(.5, .75), eps=.01, weight_decay=.2)
        old = p * 3
        old.backward()
        opt.step()
        first = .98 * 2 - .1 * 3 / 3.01
        self.assertAlmostEqual(p.item(), first)
        self.assertEqual(unused.item(), 4.)
        opt.zero_grad()
        with self.assertRaises(RuntimeError):
            old.backward()
        self.assertIsNone(p.grad)
        (p * -1).backward()
        opt.step()
        m, v = (1.5 - 1) / 1.5, (.75 * 9 + 1) / 1.75
        self.assertAlmostEqual(p.item(), .98 * first - .1 * m / (np.sqrt(v) + .01))
        self.assertFalse(p.data.flags.writeable)
