"""Numerical attention checks and end-to-end tests for the public GPT API."""

import io
import unittest

import numpy as np

import deepdelu as dd
from examples.tiny_gpt import train
from test_gradients import finite_difference


class AttentionTests(unittest.TestCase):
    def test_masks_and_empty_rows(self):
        attn = dd.nn.MultiHeadAttention(4, 2, causal=True, rng=8)
        state = attn.state_dict()
        state["proj.bias"].fill(1.)
        attn.load_state_dict(state)
        x = dd.Tensor(np.ones((2, 3, 4)), True)
        mask = np.array([[False, True, False], [True, True, True]])
        with np.errstate(all="raise"):
            out, weights = attn(x, mask, return_weights=True)
            out.sum().backward()
        self.assertEqual(weights.shape, (2, 2, 3, 3))
        expected = [[1., 0., 0.], [0., 0., 0.], [.5, 0., .5]]
        np.testing.assert_allclose(weights.data[0], [expected, expected])
        np.testing.assert_array_equal(weights.data[1], 0.)
        np.testing.assert_array_equal(out.data[mask], 0.)
        np.testing.assert_array_equal(x.grad[mask], 0.)
        for p in attn.parameters():
            self.assertTrue(np.isfinite(p.grad).all())

    def test_attention_gradients(self):
        rng = np.random.default_rng(9)
        attn = dd.nn.MultiHeadAttention(4, 2, causal=True, rng=rng)
        x = dd.Tensor(rng.normal(size=(1, 4, 4)), True)
        mask = np.array([[False, True, False, False]])
        g = rng.normal(size=x.shape)
        attn(x, mask).backward(g)
        grads = {k: p.grad.copy() for k, p in attn.named_parameters()}
        state = attn.state_dict()
        with dd.no_grad():
            expected = finite_difference(lambda v: (attn(v, mask).data * g).sum(), x.data)
            np.testing.assert_allclose(x.grad, expected, atol=1e-7)
            for name in ("query.weight", "key.weight", "value.weight", "proj.bias"):
                def objective(v):
                    attn.load_state_dict({**state, name: v})
                    return (attn(x.data, mask).data * g).sum()

                np.testing.assert_allclose(grads[name], finite_difference(objective, state[name]),
                                           atol=1e-7)

    def test_noncausal_and_bad_shapes(self):
        with self.assertRaises(ValueError):
            dd.nn.MultiHeadAttention(5, 2)
        m = dd.nn.MultiHeadAttention(4, 2, rng=4)
        x = np.ones((1, 3, 4))
        _, weights = m(x, return_weights=True)
        np.testing.assert_allclose(weights.data, 1 / 3)
        for mask in (np.ones((1, 3)), np.ones(3, dtype=bool)):
            with self.assertRaises(ValueError):
                m(x, mask)


class GPTTests(unittest.TestCase):
    def model(self, seed=4):
        return dd.GPT(8, context_size=5, dim=8, num_heads=2, num_layers=2,
                      dropout=.25, seed=seed)

    def test_causality_and_padding(self):
        model = self.model().eval()
        ids = [[1, 2, 3, 4]]
        logits = model(ids)
        self.assertEqual(logits.shape, (1, 4, 8))
        np.testing.assert_allclose(logits.data[:, :2], model([[1, 2, 5, 6]]).data[:, :2])
        logits[:, :2, 0].sum().backward()
        np.testing.assert_array_equal(model.token.weight.grad[[3, 4]], 0.)
        valid = model([[1, 2, 3]]).data
        masked = model([[7, 1, 2, 3, 6]], [[True, False, False, False, True]])
        np.testing.assert_allclose(valid, masked.data[:, 1:4], atol=1e-12)
        np.testing.assert_array_equal(masked.data[:, [0, 4]], 0.)

    def test_reload_and_no_grad(self):
        model = self.model().eval()
        ids = [[1, 2, 4], [3, 5, 1]]
        expected = model(ids).data
        buffer = io.BytesIO()
        model.save(buffer)
        buffer.seek(0)
        restored = self.model(8).load(buffer).eval()
        with dd.no_grad():
            actual = restored(ids)
            self.assertFalse(actual.requires_grad)
            np.testing.assert_allclose(actual.data, expected, atol=1e-12)
        dd.nn.cross_entropy(restored(ids), ids).backward()
        for p in restored.parameters():
            self.assertEqual(p.shape, p.grad.shape)
            self.assertTrue(np.isfinite(p.grad).all())

    def test_sampling_truncation_and_restoring_modes(self):
        model = self.model()
        model.blocks[0].eval()
        before = [m.training for m in model.modules()]
        ids = np.array([[1, 2, 3, 4, 5, 6], [7, 6, 5, 4, 3, 2]])
        a = model.generate(ids, 6, temperature=.8, top_k=3, seed=5)
        b = model.generate(ids, 6, temperature=.8, top_k=3, seed=5)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:, :6], ids)
        self.assertEqual(before, [m.training for m in model.modules()])
        greedy = model.generate(ids, 3, temperature=0)
        np.testing.assert_array_equal(greedy, model.generate(ids, 3, top_k=1))
        model.eval()
        for i in range(6, 12):
            logits = model(a[:, i-5:i]).data[:, -1]
            top = np.argsort(logits, axis=-1)[:, -3:]
            self.assertTrue(np.all((top == a[:, i, None]).any(axis=-1)))
        prediction = model(ids[:, -5:]).data[:, -1].argmax(axis=-1)
        np.testing.assert_array_equal(greedy[:, 6], prediction)

    def test_invalid_generation_and_ids(self):
        model = self.model()
        for ids in ([[1, 2, 3, 4, 5, 6]], [[1., 2.]], [[8]], [1, 2], [[]]):
            with self.assertRaises(ValueError):
                model(ids)
        for kwargs in (dict(top_k=0), dict(top_k=9), dict(temperature=-1),
                       dict(temperature=np.nan)):
            with self.assertRaises(ValueError):
                model.generate([1], 2, **kwargs)

    def test_character_tokenizer(self):
        text = "가나다 가나다!"
        tokenizer = dd.CharTokenizer(text)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.chars, dd.CharTokenizer(text[::-1]).chars)
        with self.assertRaises(ValueError):
            tokenizer.encode("Z")
        with self.assertRaises(ValueError):
            tokenizer.decode([-1])

    def test_learn_and_generate(self):
        model, tokenizer, losses = train()
        self.assertLess(losses[-1], losses[0] / 10)
        ids = model.generate(tokenizer.encode("milo sees"), 9, temperature=0)
        self.assertEqual(tokenizer.decode(ids), "milo sees a star.\n")
