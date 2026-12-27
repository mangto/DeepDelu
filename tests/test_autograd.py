"""Autograd checks through the public Tensor API."""
import pickle
import unittest
import weakref

import numpy as np

import deepdelu as dd
from examples.autograd_xor import train
from test_gradients import finite_difference


class GraphTests(unittest.TestCase):
    def test_reused_nodes_and_repeated_backward(self):
        x = dd.Tensor(2., requires_grad=True)
        a = x * x
        y = a * a + a + x
        y.backward()
        self.assertEqual(x.grad, 37.)
        self.assertEqual(a.grad, 9.)
        y.backward()
        self.assertEqual(x.grad, 74.)
        self.assertEqual(a.grad, 18.)
        x.zero_grad()
        self.assertEqual(x.grad, 0.)
        (3 * a).backward()
        self.assertEqual(x.grad, 12.)
        self.assertEqual(a.grad, 21.)

    def test_equal_values_are_distinct_nodes(self):
        x, y = (dd.Tensor([1., 2.], True) for _ in range(2))
        (x + 2 * y).sum().backward()
        np.testing.assert_array_equal(x.grad, [1., 1.])
        np.testing.assert_array_equal(y.grad, [2., 2.])

    def test_explicit_seed_and_errors(self):
        x = dd.Tensor([2.], True)
        y = x ** 2
        for seed in (None, 1., [1., 2.], [[1.]]):
            with self.assertRaises(ValueError):
                y.backward(seed)
        self.assertIsNone(x.grad)
        y.backward(dd.Tensor([3.]))
        np.testing.assert_array_equal(x.grad, [12.])
        with self.assertRaises(RuntimeError):
            y.detach().backward([1.])

    def test_constant_snapshots_and_detach(self):
        x = dd.Tensor([1., 2.], True)
        a = np.array([3., 4.])
        b = dd.Tensor([2., 5.])
        y = x * a + b * x
        a.fill(0.)
        b.data.fill(0.)
        detached = y.detach()
        detached.data.fill(-1.)
        np.testing.assert_array_equal(y.data, [5., 18.])
        (y + detached).sum().backward()
        np.testing.assert_array_equal(x.grad, [5., 9.])
        self.assertFalse(detached.requires_grad)
        self.assertIsNone(b.grad)

    def test_conversion_and_mutation_policy(self):
        x = dd.Tensor([1, 2], requires_grad=True)
        for fn in (np.asarray, np.exp, dd.Tensor, lambda t: 2 % t, lambda t: t // 2,
                   lambda t: t.append(4), lambda t: dd.linalg.cosine_similiarity(t, t)):
            with self.assertRaises(TypeError):
                fn(x)
        with self.assertRaises(ValueError):
            x.data[0] = 0.
        with self.assertRaises(TypeError):
            x.data = [2., 3.]
        with self.assertRaises(AttributeError):
            x.shape = (1, 2)
        with self.assertRaises(AttributeError):
            x.fill(0.)
        np.testing.assert_array_equal(np.asarray(x.detach()), [1, 2])
        self.assertAlmostEqual(dd.linalg.cosine_similiarity(x.detach(), x.detach()), 1.)

    def test_plain_tensors_and_pickle(self):
        t = dd.Tensor([1, 2])
        t.append(3)
        np.testing.assert_array_equal(np.asarray(t), [1, 2, 3])
        self.assertIsInstance(t[:2], np.ndarray)
        self.assertEqual(t.sum(), 6)
        self.assertFalse((t + t).requires_grad)
        old = dd.Tensor.__new__(dd.Tensor)
        old.__setstate__({"data": np.array([1, 2, 3])})
        self.assertEqual(t, old)
        x = dd.Tensor([1., 2.], True)
        (x**2).sum().backward()
        loaded = pickle.loads(pickle.dumps(x))
        self.assertFalse(loaded.data.flags.writeable)
        loaded.sum().backward()
        np.testing.assert_array_equal(loaded.grad, [3., 5.])
        with self.assertRaises(TypeError):
            pickle.dumps(x * x)

    def test_long_graph_and_release(self):
        x = dd.Tensor(1., True)
        y = x
        for _ in range(2000):
            y = y + 1
        previous = weakref.ref(y)
        y.backward()
        self.assertEqual(x.grad, 1.)
        del y
        self.assertIsNone(previous())


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(147)

    def check(self, fn, reference, *values):
        inputs = [dd.Tensor(value, requires_grad=True) for value in values]
        out = fn(*inputs)
        self.assertTrue(out.requires_grad)
        np.testing.assert_allclose(out.data, reference(*values), atol=1e-12)
        seed = self.rng.normal(size=out.shape)
        out.backward(seed)
        for i, tensor in enumerate(inputs):
            def objective(v):
                args = list(values)
                args[i] = v
                return np.sum(reference(*args) * seed)

            expected = finite_difference(objective, values[i])
            self.assertEqual(tensor.grad.shape, tensor.shape)
            np.testing.assert_allclose(tensor.grad, expected, rtol=1e-5, atol=1e-7)

    def test_broadcast_arithmetic(self):
        def expr(a, b, c):
            return -(a * b + c) + (a - b) / (b + c) + a**b

        self.check(expr, expr, self.rng.uniform(.5, 2., (2, 1, 3)),
                   self.rng.uniform(.2, 1., (4, 1)), np.array(1.5))

    def test_reverse_operators(self):
        a = np.array([[1., 2.], [3., 4.]])

        def expr(x):
            return (a / x) + (a - x) + a**x + (a @ x) + 2**x + 5 / x - (2 - x)

        self.check(expr, expr, np.array([1.2, 1.6]))

    def test_low_precision_constants_and_real_gradients(self):
        base = np.array([3, 4], dtype=np.int8)
        self.check(lambda x: base**x, lambda x: base**x, np.array([1.1, 1.5]))
        x = dd.Tensor(2., True)
        with self.assertRaises(TypeError):
            x.backward(1j)
        with self.assertRaises(TypeError):
            dd.Tensor(1j, requires_grad=True)

    def test_powers_at_zero_and_negative_bases(self):
        x = dd.Tensor([-3., 0., 2.], True)
        with np.errstate(all="raise"):
            (x**2 + x**0).sum().backward()
        np.testing.assert_array_equal(x.grad, [-6., 0., 4.])
        with self.assertRaises(ValueError):
            (-1.) ** x

    def test_vector_matrix_and_batched_matmul(self):
        def product(a, b):
            return a @ b

        for left, right in (((3,), (3,)), ((3,), (3, 2)), ((2, 3), (3,)),
                            ((3,), (2, 3, 4)), ((2, 4, 3), (3,)),
                            ((2, 3), (4, 3, 2)), ((2, 1, 2, 3), (3, 3, 2))):
            with self.subTest(left=left, right=right):
                self.check(product, product, self.rng.normal(size=left),
                           self.rng.normal(size=right))

    def test_reduction_axes(self):
        x = self.rng.normal(size=(2, 3, 4))
        for axis in (None, 1, -1, (-1, 0), (0, 1, 2), ()):
            for keep in (False, True):
                with self.subTest(axis=axis, keep=keep):
                    def expr(t):
                        return t.mean(axis=axis, keepdims=keep) + t.sum(axis=axis, keepdims=keep)

                    self.check(expr, expr, x)

    def test_views_and_repeated_indices(self):
        x = self.rng.normal(size=(2, 3, 4))

        def expr(t):
            return t.transpose(1, -1, 0).reshape(6, -1).T[1:, [2, 0, 2]]

        self.check(expr, expr, x)
        self.check(lambda t: t[1, :, None, ::-1], lambda t: t[1, :, None, ::-1], x)
        index = np.array([1, 1, 0])
        t = dd.Tensor([0., 1.], True)
        y = t[index]
        index.fill(0)
        y.sum().backward()
        np.testing.assert_array_equal(t.grad, [1., 2.])

    def test_nonlinearities(self):
        x = np.array([[-1.1, 2., -3.], [.3, -.6, 1.2]])
        self.check(lambda t: t.tanh() * t.sigmoid() + t.relu() + (t.exp() + 1).log(),
                   lambda t: np.tanh(t) * dd.sigmoid(t) + dd.relu(t) + np.log1p(np.exp(t)), x)
        self.check(lambda t: t.softmax(), dd.softmax, x)
        self.check(lambda t: t.softmax(axis=0), lambda t: dd.softmax(t.T).T, x)
        with np.errstate(over="raise", invalid="raise"):
            t = dd.Tensor([[-1000., 1000.], [1000., 1001.]], True)
            np.testing.assert_allclose(t.softmax().data.sum(axis=1), 1.)
            (t.softmax() * t.sigmoid()).sum().backward()
            self.assertTrue(np.isfinite(t.grad).all())

    def test_two_layer_xor(self):
        losses, predictions = train()
        self.assertLess(losses[-1], losses[0] / 100)
        np.testing.assert_array_equal(predictions.argmax(axis=1), [0, 1, 1, 0])


if __name__ == "__main__":
    unittest.main()
