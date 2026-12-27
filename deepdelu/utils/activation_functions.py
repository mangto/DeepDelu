import numpy


def sigmoid(value, derivative=False):
    value = numpy.asarray(value, dtype=float)
    # exp(-abs(x)) is bounded for finite inputs.
    exp = numpy.exp(-numpy.abs(value))
    result = numpy.where(value >= 0, 1 / (1 + exp), exp / (1 + exp))
    return result * (1 - result) if derivative else result


def relu(value, derivative=False):
    value = numpy.asarray(value, dtype=float)
    return (value > 0).astype(float) if derivative else numpy.maximum(0, value)


def leaky_relu(value, derivative=False):
    value = numpy.asarray(value, dtype=float)
    return numpy.where(value > 0, 1., 0.01) if derivative else numpy.maximum(0.01 * value, value)


def linear(value, derivative=False):
    value = numpy.asarray(value)
    return numpy.ones_like(value, dtype=float) if derivative else value


def tanh(value, derivative=False):
    result = numpy.tanh(value)
    return 1 - result ** 2 if derivative else result


def softmax(value, derivative=False):
    """Normalize along the last axis; derivative returns the full Jacobian."""
    value = numpy.asarray(value, dtype=float)
    ex = numpy.exp(value - numpy.max(value, axis=-1, keepdims=True))
    s = ex / numpy.sum(ex, axis=-1, keepdims=True)
    if not derivative:
        return s
    return s[..., :, None] * numpy.eye(s.shape[-1]) - s[..., :, None] * s[..., None, :]


def activation_backward(acfunc, value, upstream):
    """Vector-Jacobian product, without allocating a softmax Jacobian."""
    upstream = numpy.asarray(upstream)
    if acfunc is softmax:
        s = softmax(value)
        return s * (upstream - numpy.sum(upstream * s, axis=-1, keepdims=True))
    return upstream * acfunc(value, True)
