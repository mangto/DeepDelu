"""Finite differences and public API regressions for DeepDelu."""
import unittest
import pickle

import numpy as np
import deepdelu as dd
from deepdelu.engine.layer import dense, flatten, normalize
from deepdelu.utils.activation_functions import activation_backward
from deepdelu.utils.losses import MSE, CategoricalCrossEntropy


def finite_difference(fn, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        plus, minus = x.copy(), x.copy()
        plus[index] += eps
        minus[index] -= eps
        grad[index] = (fn(plus) - fn(minus)) / (2 * eps)
    return grad


class Gradients(unittest.TestCase):
    def check(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-5)

    def test_elementwise_activations(self):
        x = np.array([-2., -.4, .3, 1.])
        g = np.array([.3, .7, -1., 2.])
        for fn in (dd.sigmoid, dd.relu, dd.leaky_relu, dd.linear, dd.tanh):
            with self.subTest(fn=fn.__name__):
                expected = finite_difference(lambda v: np.sum(fn(v) * g), x)
                self.check(activation_backward(fn, x, g), expected)
        self.check(dd.leaky_relu(np.array([-1, 2]), True), [.01, 1])
        with np.errstate(over='raise'):
            self.check(dd.sigmoid([-1000., 1000.]), [0., 1.])

    def test_softmax_jacobian_and_vjp(self):
        x = np.array([1., 2., -1.])
        g = np.array([1., 2., -2.])
        j = dd.softmax(x, True)
        numerical = np.stack([finite_difference(lambda v: dd.softmax(v)[i], x)
                              for i in range(x.size)])
        self.check(j, numerical)
        self.check(activation_backward(dd.softmax, x, g), numerical.T @ g)
        with np.errstate(over='raise', invalid='raise'):
            probs = dd.softmax([[1000.,1001.],[-1000.,-1001.]])
        self.check(probs.sum(axis=-1), [1., 1.])
        v = np.array([[.1,.8],[.8,-.4]])
        u = np.array([[2.,1.],[3.,-2.]])
        self.check(activation_backward(dd.softmax, v, u),
                   finite_difference(lambda a: np.sum(dd.softmax(a) * u), v))

    def test_losses(self):
        y = np.array([[1., 0.], [0., 1.]])
        p = np.array([[.8, .2], [.3, .7]])
        for fn in (MSE, CategoricalCrossEntropy):
            for truth, pred in ((y,p), (y[0],p[0])):
                self.check(fn(truth, pred, True),
                           finite_difference(lambda v: fn(truth, v), pred))
        self.check(MSE(1.,2.,True),2.)
        self.check(CategoricalCrossEntropy(y[0],p[0]),-np.log(.8))

    def test_dense_weights_bias_and_input(self):
        layer = dense(3, dd.softmax, InputShape=2)
        layer.compile()
        w = np.array([[.1,.2],[.5,-.3],[1.,.4]])
        b = np.array([-.2,.8,.1])
        x = np.array([.2,-.6])
        g = np.array([.2,.9,-.3])
        layer.weights,layer.biases = w.copy(),b.copy()
        layer.forward(x)
        dx = layer.backward(loss=g)
        dw, db = layer.dweights.copy(), layer.dbiases.copy()
        objective = lambda w,b,x: np.dot(dd.softmax(w@x+b),g)
        self.check(dx,finite_difference(lambda v: objective(w,b,v),x))
        self.check(dw,finite_difference(lambda v: objective(v,b,x),w))
        self.check(db,finite_difference(lambda v: objective(w,v,x),b))

    def test_minmax_and_flatten(self):
        n=normalize(3,(-1.,2.))
        x=np.array([1.,1.5,4.]); g=np.array([.5,-.8,2.])
        n.forward(x)
        actual=n.backward(loss=g)
        self.check(actual,finite_difference(lambda v:np.dot(n.forward(v),g),x))
        n.forward(np.ones(3))
        self.check(n.backward(loss=g),np.zeros(3))
        f=flatten((2,3))
        self.assertEqual(f.forward(np.ones((2,3))).shape,(6,))
        self.assertEqual(f.backward(loss=np.arange(6)).shape,(2,3))

    def test_research_multi_output(self):
        for cls, shape in ((dd.research.MoreComplexNN,[2,3,4,2]),
                           (dd.research.TwoDepthNN,[2,3,2])):
            for ac in (dd.tanh, dd.softmax):
                with self.subTest(cls=cls, ac=ac):
                    np.random.seed(4)
                    model=cls(shape,ac)
                    x=np.array([.2,.7]); y=np.array([.5,.1])
                    weights=[w.copy() for w in model.weights]
                    biases=[b.copy() for b in model.biases]
                    def objective():
                        return np.sum((model.forward(x)-y)**2)/2
                    expected_w=[]; expected_b=[]
                    for i,w in enumerate(weights):
                        def loss_w(v):
                            model.weights[i]=v
                            return objective()
                        expected_w.append(finite_difference(loss_w,w))
                        model.weights[i]=w.copy()
                    for i,b in enumerate(biases):
                        def loss_b(v):
                            model.biases[i]=v
                            return objective()
                        expected_b.append(finite_difference(loss_b,b))
                        model.biases[i]=b.copy()
                    model.forward(x)
                    model.backpropagation(y,lrate=.01)
                    for before,after,expected in zip(weights,model.weights,expected_w):
                        self.check((before-after)/.01,expected)
                    for before,after,expected in zip(biases,model.biases,expected_b):
                        self.check((before-after)/.01,expected)

    def test_end_to_end_cross_entropy_training(self):
        net=dd.network(lrate=.5)
        net.add_layer(dense(2,dd.softmax,InputShape=2))
        self.assertTrue(net.compile(loss=CategoricalCrossEntropy))
        net.layers[0].weights[:] = 0
        net.layers[0].biases[:] = 0
        x=np.eye(2); y=np.eye(2)
        initial=sum(net.compute_loss(t,net.forward(v)) for v,t in zip(x,y))
        for _ in range(50):
            for v,t in zip(x,y):
                p=net.forward(v); net.backward(t,p); net.update()
        final=sum(net.compute_loss(t,net.forward(v)) for v,t in zip(x,y))
        self.assertLess(final,initial/10)
        self.assertEqual([net.forward(v).argmax() for v in x],[0,1])


class TensorTests(unittest.TestCase):
    def test_forward_and_reverse(self):
        t=dd.Tensor([2,3])
        cases=[
            (10-t,[8,7]),(t-1,[1,2]),(t**2,[4,9]),(2**t,[4,8]),
            (t%5,[2,3]),(5%t,[1,2]),(t//2,[1,1]),(10//t,[5,3]),
            (dd.Tensor([3,4])+t,[5,7]),(10/t,[5.,10/3]),
            (np.array([10,10])-t,[8,7]),(t@dd.Tensor([4,5]),23),
        ]
        for result,expected in cases:
            self.assertIsInstance(result,dd.Tensor)
            np.testing.assert_allclose(result.data,expected)

    def test_comparison_iteration_pickle(self):
        t=dd.Tensor([2,3])
        self.assertTrue(t==dd.Tensor([2,3]))
        self.assertFalse(t==dd.Tensor([2]))
        self.assertFalse(t==5)
        self.assertEqual(list((a,b) for a in t for b in t),[(2,2),(2,3),(3,2),(3,3)])
        self.assertEqual(pickle.loads(pickle.dumps(t)),t)


if __name__ == '__main__':
    unittest.main()
