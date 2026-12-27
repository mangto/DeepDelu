"""Image primitives checked against small, independent NumPy references."""
import unittest

import numpy as np

import deepdelu as dd
from deepdelu import nn
from test_gradients import finite_difference


def reference_conv(x, weight, bias, stride, padding):
    ph, pw = padding
    sh, sw = stride
    n, _, h, w = x.shape
    outputs, _, kh, kw = weight.shape
    padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    y = np.empty((n, outputs, (h + 2*ph - kh)//sh + 1, (w + 2*pw - kw)//sw + 1))
    for b, c, i, j in np.ndindex(y.shape):
        patch = padded[b, :, i*sh:i*sh+kh, j*sw:j*sw+kw]
        y[b, c, i, j] = (patch * weight[c]).sum() + bias[c]
    return y


class ImageLayers(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)

    def check_layer(self, layer, shape, reference):
        x = dd.Tensor(self.rng.normal(size=shape), True)
        y = layer(x)
        g = self.rng.normal(size=y.shape)
        y.backward(g)
        values = [x, *layer.parameters()]
        arrays = [v.data for v in values]
        np.testing.assert_allclose(y.data, reference(*arrays), atol=1e-12)
        with dd.no_grad():
            np.testing.assert_allclose(layer(x.data).data, y.data, atol=1e-12)
        for i, tensor in enumerate(values):
            def objective(a):
                inputs = arrays.copy()
                inputs[i] = a
                return (reference(*inputs) * g).sum()

            self.assertEqual(tensor.shape, tensor.grad.shape)
            np.testing.assert_allclose(tensor.grad, finite_difference(objective, tensor.data),
                                       atol=2e-7, rtol=1e-5)

    def test_convolution(self):
        for kernel, stride, padding in ((3, 1, 1), ((2, 3), (2, 1), (1, 0)), (1, 2, 0)):
            with self.subTest(kernel=kernel):
                conv = nn.Conv2d(2, 2, kernel, stride, padding, rng=self.rng)
                conv.load_state_dict({**conv.state_dict(), "bias": np.array([.2, -.5])})
                self.check_layer(conv, (2, 2, 3, 4),
                                 lambda x, w, b: reference_conv(x, w, b, conv.stride, conv.padding))

    def test_overlapping_windows(self):
        conv = nn.Conv2d(1, 1, 2, bias=False)
        conv.load_state_dict({"weight": np.ones((1, 1, 2, 2))})
        x = dd.Tensor(np.ones((1, 1, 3, 3)), True)
        conv(x).sum().backward()
        np.testing.assert_array_equal(x.grad[0, 0], [[1, 2, 1], [2, 4, 2], [1, 2, 1]])

    def test_pooling_and_nearest_upsampling(self):
        def pool(x):
            return (x[:, :, 0:-1:2, :-1] + x[:, :, 0:-1:2, 1:] +
                    x[:, :, 1::2, :-1] + x[:, :, 1::2, 1:]) / 4

        self.check_layer(nn.AvgPool2d(2, (2, 1)), (1, 2, 5, 4), pool)
        self.check_layer(nn.Upsample((2, 3)), (2, 1, 2, 3),
                         lambda x: np.kron(x, np.ones((2, 3))))

    def test_groupnorm_and_silu(self):
        def reference(x, weight, bias):
            groups = x.reshape(2, 2, -1)
            mean = groups.mean(-1, keepdims=True)
            std = np.sqrt(groups.var(-1, keepdims=True) + 1e-5)
            return ((groups - mean) / std).reshape(x.shape) * weight[:, None, None] + bias[:, None, None]

        norm = nn.GroupNorm(2, 4)
        self.check_layer(norm, (2, 4, 2, 3), reference)
        x = dd.Tensor(np.ones((2, 4, 2, 2)), True)
        y = norm(x)
        y.sum().backward()
        np.testing.assert_array_equal(y.data, 0.)
        np.testing.assert_allclose(x.grad, 0., atol=1e-10)
        self.check_layer(nn.SiLU(), (1, 2, 2, 3), lambda v: v / (1 + np.exp(-v)))

    def test_repeated_skip_input_and_negative_axis(self):
        x = dd.Tensor([[[[1.]], [[2.]]]], True)
        y = nn.concat([x, np.ones((1, 1, 1, 1)), x], axis=-3)
        self.assertEqual(y.shape, (1, 5, 1, 1))
        y.backward(np.arange(5).reshape(y.shape))
        np.testing.assert_array_equal(x.grad.ravel(), [3., 5.])

    def test_invalid_shapes(self):
        for fn in (lambda: nn.GroupNorm(3, 4), lambda: nn.Conv2d(1, 1, 3, stride=0),
                   lambda: nn.Conv2d(1, 1, 2, padding=-1), lambda: nn.Upsample(1.5),
                   lambda: nn.AvgPool2d(3)(np.ones((1, 1, 2, 2))),
                   lambda: nn.Conv2d(2, 3, 1)(np.ones((1, 1, 2, 2)))):
            with self.assertRaises(ValueError):
                fn()
