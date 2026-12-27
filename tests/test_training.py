"""Numerical and public API checks for mini-batch training."""
import pickle
import unittest

import numpy as np

import deepdelu as dd
from test_gradients import finite_difference


class BatchGradients(unittest.TestCase):
    def test_batch_matches_vectors_and_finite_differences(self):
        x = np.array([[0.1, -0.2], [1., 0.3], [-1., 0.4], [0.5, 0.2]])
        y = np.eye(3)[[2, 1, 0, 2]]
        for loss, activation in ((dd.losses.MSE, dd.tanh),
                                 (dd.losses.CategoricalCrossEntropy, dd.softmax)):
            with self.subTest(loss=loss.__name__):
                np.random.seed(1)
                model = dd.network()
                layer = dd.layer.dense(3, activation, InputShape=2)
                model.add_layer(layer)
                self.assertTrue(model.compile(loss))
                vectors = np.stack([model(row) for row in x])
                pred = model(x)
                np.testing.assert_allclose(pred, vectors)
                dx = layer.backward(loss=loss(y, pred, True))

                def objective(w, b, inputs):
                    return loss(y, activation(inputs @ w.T + b))

                w, b = layer.weights, layer.biases
                self.assertEqual(layer.dweights.shape, w.shape)
                self.assertEqual(layer.dbiases.shape, b.shape)
                for actual, expected in (
                    (dx, finite_difference(lambda a: objective(w, b, a), x)),
                    (layer.dweights, finite_difference(lambda a: objective(a, b, x), w)),
                    (layer.dbiases, finite_difference(lambda a: objective(w, a, x), b)),
                ):
                    np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_image_preprocessing_and_input_gradient(self):
        x = np.array([[[1., 2.], [3., 6.]], [[-8., -3.], [0., 2.]]])
        g = np.array([[0.5, -0.8, 2., 1.], [1., 3., 2., 0.1]])
        norm = dd.layer.normalize(4, (-1., 2.))
        flat = dd.layer.flatten((2, 2))

        def forward(v):
            return flat.forward(norm.forward(v))

        expected = np.stack([forward(image) for image in x])
        np.testing.assert_allclose(forward(x), expected)
        dx = norm.backward(loss=flat.backward(loss=g))
        self.assertEqual(dx.shape, x.shape)
        numerical = finite_difference(lambda v: (forward(v) * g).sum(), x)
        np.testing.assert_allclose(dx, numerical, atol=1e-8)
        self.assertEqual(forward(x[:1]).shape, (1, 4))

    def test_constant_and_tied_extrema_are_local(self):
        norm = dd.layer.normalize(4)
        x = np.array([[3., 3., 3., 3.], [2., 2., 4., 6.]])
        upstream = np.array([[1., 2., 3., 4.], [0., 0., 1., 0.]])
        np.testing.assert_allclose(norm.forward(x), [[0., 0., 0., 0.], [0., 0., .5, 1.]])
        np.testing.assert_allclose(norm.backward(loss=upstream),
                                   [[0., 0., 0., 0.], [-.0625, -.0625, .25, -.125]])

    def test_initializer_bounds_and_fan_in(self):
        for name, bound in (("legacy", 1/4), ("xavier", np.sqrt(6/7)), ("he", np.sqrt(6/4))):
            with self.subTest(name=name):
                np.random.seed(4)
                expected = np.random.uniform(-bound, bound, (3, 4))
                np.random.seed(4)
                layer = dd.layer.dense(3, initializer=name)
                layer.compile(previous_layer=dd.layer.flatten((2, 2)))
                np.testing.assert_allclose(layer.weights, expected)
                np.testing.assert_array_equal(layer.biases, np.zeros(3))
        with self.assertRaises(ValueError):
            dd.layer.dense(1, initializer="invalid")


class Optimizers(unittest.TestCase):
    def test_sgd_and_legacy_scheduler(self):
        x = np.array([[1.], [2.], [3.]])
        y = np.zeros_like(x)
        calls = []

        def schedule():
            calls.append(True)
            return 0.1

        for optimizer in (None, dd.SGD(lr=0.1), schedule):
            model = dd.network(lrate=0.1 if optimizer is None else 0.7)
            layer = dd.layer.dense(1, dd.linear, InputShape=1)
            model.add_layer(layer)
            self.assertTrue(model.compile(optimizer=optimizer))
            layer.weights.fill(1.)
            model.train(x, y, 1, False, False, batch_size=2)
            # Gradients (5, 3) on the first batch, then (7.2, 2.4).
            np.testing.assert_allclose(layer.weights, [[-0.22]])
            np.testing.assert_allclose(layer.biases, [-0.54])
        self.assertEqual(len(calls), 2)

    def test_default_training_still_uses_vectors(self):
        shapes = []

        def loss(y, pred, derivative):
            if derivative:
                shapes.append(pred.shape)
            return dd.losses.MSE(y, pred, derivative)

        model = dd.network(lrate=0.1)
        layer = dd.layer.dense(1, dd.linear, InputShape=1)
        model.add_layer(layer)
        self.assertTrue(model.compile(loss))
        layer.weights.fill(1.)
        model.train([[1.], [2.]], [[0.], [0.]], 1, False, False)
        self.assertEqual(shapes, [(1,), (1,)])
        np.testing.assert_allclose(layer.weights, [[0.24]])
        np.testing.assert_allclose(layer.biases, [-0.48])

    def test_adam_two_steps_per_parameter(self):
        opt = dd.Adam(lr=0.2, beta1=0.5, beta2=0.75, epsilon=0.01)
        model = dd.network()
        model.add_layer(dd.layer.flatten((1, 1)), dd.layer.dense(1), dd.layer.dense(1))
        self.assertTrue(model.compile(optimizer=opt))
        first = np.array([1., -2., 3., -4.])
        second = np.array([-3., 4., 1., 2.])
        params = [p for layer in model.layers[1:] for p in (layer.weights, layer.biases)]
        for p in params:
            p.fill(0.)
        for gradients in (first, second):
            for i, layer in enumerate(model.layers[1:]):
                layer.dweights = np.array([[gradients[2*i]]])
                layer.dbiases = np.array([gradients[2*i+1]])
            model.update()
        m_hat = (0.5 * first + second) / 1.5
        v_hat = (0.75 * first**2 + second**2) / 1.75
        expected = -0.2 * (first / (abs(first) + 0.01) + m_hat / (np.sqrt(v_hat) + 0.01))
        np.testing.assert_allclose([p.item() for p in params], expected)
        self.assertEqual(opt.t, 2)
        self.assertTrue(model.compile(optimizer=opt))
        self.assertEqual(opt.t, 0)
        self.assertFalse(opt.moments)

    def test_adam_resume(self):
        x, y = dd.datasets.unzip(dd.datasets.XOR)
        np.random.seed(19)
        model = dd.network()
        model.add_layer(dd.layer.dense(1, InputShape=2))
        self.assertTrue(model.compile(optimizer=dd.Adam()))
        model.train(x, y, 2, False, False, batch_size=3)
        self.assertEqual(model.optimizer.t, 4)
        restored = pickle.loads(pickle.dumps(model))
        for m in (model, restored):
            m.train(x, y, 1, False, False, batch_size=3)
            self.assertEqual(m.optimizer.t, 6)
        np.testing.assert_array_equal(model(x), restored(x))

    def test_invalid_optimizer_settings(self):
        for kwargs in (dict(beta1=1), dict(beta2=-0.1), dict(epsilon=0), dict(lr=np.nan)):
            with self.assertRaises(ValueError):
                dd.Adam(**kwargs)
        with self.assertRaises(ValueError):
            dd.SGD(lr=-0.1)


class Training(unittest.TestCase):
    def test_learn_xor(self):
        np.random.seed(7)
        x, y = dd.datasets.unzip(dd.datasets.XOR)
        model = dd.network()
        model.add_layer(dd.layer.dense(8, dd.tanh, InputShape=2, initializer="xavier"),
                        dd.layer.dense(1, dd.sigmoid, initializer="xavier"))
        self.assertTrue(model.compile(optimizer=dd.Adam(lr=0.05)))
        initial, _ = model.evaluate(x, y, False)
        model.train(x, y, 300, False, False, batch_size=4)
        loss, accuracy = model.evaluate(x, y, False, batch_size=4)
        self.assertLess(loss, initial / 100)
        self.assertEqual(accuracy, 1.)
        np.testing.assert_array_equal(model(x) >= 0.5, y)

    def test_multiclass_training_and_summed_loss(self):
        x = np.array([[-2, -1], [-1, -2], [0, 2], [0, 3], [2, -1], [1, -2], [1.7, -.8]])
        y = np.eye(3)[[0, 0, 1, 1, 2, 2, 2]]
        for optimizer in (dd.SGD(lr=.2), dd.Adam(lr=.05)):
            with self.subTest(optimizer=type(optimizer).__name__):
                np.random.seed(11)
                model = dd.network()
                model.add_layer(dd.layer.dense(3, dd.softmax, InputShape=2, initializer="xavier"))
                self.assertTrue(model.compile(dd.losses.CategoricalCrossEntropy, optimizer))
                initial, _ = model.evaluate(x, y, False)
                model.train(x, y, 40, False, False, batch_size=3)
                loss, accuracy = model.evaluate(x, y, False, batch_size=3)
                self.assertLess(loss, initial / 10)
                self.assertEqual(accuracy, 1.)
                self.assertAlmostEqual(loss, model.evaluate(x, y, False)[0])
                self.assertAlmostEqual(loss, -np.log(model(x)[y == 1]).sum())

    def test_binary_threshold_and_uneven_batches(self):
        x = [[.1], [.5], [.9], [.4], [.8]]
        y = [[0], [1], [0], [1], [1]]
        model = dd.network()
        model.add_layer(dd.layer.dense(1, dd.linear, InputShape=1))
        self.assertTrue(model.compile())
        model.layers[0].weights.fill(1.)
        for size in (1, 2, 10):
            loss, accuracy = model.evaluate(x, y, False, batch_size=size)
            self.assertAlmostEqual(loss, np.sum((np.array(x) - y)**2))
            self.assertAlmostEqual(accuracy, 3/5)
            labels = np.ravel(y)
            self.assertEqual(model.evaluate(x, labels, False, size), (loss, accuracy))

    def test_image_batches_with_scalar_labels(self):
        x = np.array([[[0., 1.], [2., 3.]], [[3., 2.], [1., 0.]], [[5., 6.], [7., 8.]]])
        y = np.array([0, 1, 0])
        model = dd.network()
        model.add_layer(dd.layer.flatten((2, 2)), dd.layer.normalize(4),
                        dd.layer.dense(1, dd.sigmoid))
        self.assertTrue(model.compile(optimizer=dd.Adam(lr=.1)))
        model.layers[-1].weights.fill(0.)
        model.train(x, y, 20, False, False, batch_size=2)
        self.assertEqual(model.evaluate(x, y, False, 2)[1], 1.)
        np.testing.assert_allclose(model(x), np.stack([model(image) for image in x]))

    def test_invalid_data_and_batch_sizes(self):
        model = dd.network()
        model.add_layer(dd.layer.dense(1, InputShape=2))
        self.assertTrue(model.compile())
        for x, y, size in (([], [], 1), ([[1, 2]], [], 1), ([[1, 2]], [[0]], 0),
                           ([[1, 2]], [[0]], 1.5), ([[1, 2]], [[0]], True),
                           ([[1, 2]], [[0, 1]], 2)):
            with self.assertRaises(ValueError):
                model.train(x, y, 1, False, False, batch_size=size)
            with self.assertRaises(ValueError):
                model.evaluate(x, y, False, batch_size=size)


if __name__ == "__main__":
    unittest.main()
