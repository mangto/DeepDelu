"""Autograd parameters, module trees and weights-only checkpoints."""

from contextlib import contextmanager

import numpy as np

from deepdelu.engine.tensor import Tensor, no_grad


class Parameter(Tensor):
    """A trainable leaf. Replace storage without breaking optimizer references."""

    def __init__(self, data, requires_grad=True):
        if not requires_grad:
            raise ValueError("Use Tensor for non-trainable values.")
        super().__init__(data, requires_grad=True)

    def _replace(self, array):
        array = np.asarray(array)
        array.flags.writeable = False
        self._data = array
        self._version += 1


class Module:
    """Discover parameters dynamically, including shared or nested modules."""

    def __init__(self):
        self.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def _walk(self):
        seen = set()

        def visit(name, obj):
            if id(obj) in seen:
                return
            if isinstance(obj, Parameter):
                seen.add(id(obj))
                yield name, obj
                return
            if isinstance(obj, Module):
                yield name, obj
                children = vars(obj).items()
            elif isinstance(obj, (tuple, list)):
                children = enumerate(obj)
            elif isinstance(obj, dict):
                children = obj.items()
            else:
                return
            seen.add(id(obj))
            for key, child in children:
                if not isinstance(child, (Module, Parameter, tuple, list, dict)):
                    continue
                if isinstance(obj, dict) and not isinstance(key, str):
                    raise ValueError("Use string keys for module dictionaries.")
                if not str(key) or "." in str(key):
                    raise ValueError("Use nonempty parameter names without dots.")
                yield from visit(f"{name}.{key}" if name else str(key), child)

        yield from visit("", self)

    def modules(self):
        return (obj for _, obj in self._walk() if isinstance(obj, Module))

    def named_parameters(self):
        return ((name, obj) for name, obj in self._walk() if isinstance(obj, Parameter))

    def parameters(self):
        return (p for _, p in self.named_parameters())

    def train(self, mode=True):
        for module in self.modules():
            module.training = bool(mode)
        return self

    def eval(self):
        return self.train(False)

    @contextmanager
    def inference(self):
        """Disable recording and temporarily set every nested module to eval."""
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            with no_grad():
                yield self
        finally:
            for module, training in modes:
                module.training = training

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def state_dict(self):
        return {name: p.data.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state):
        params = dict(self.named_parameters())
        if params.keys() != state.keys():
            raise ValueError(f"Unexpected or missing keys: {params.keys() ^ state.keys()}")
        # Validate all arrays before replacing even the first parameter.
        prepared = []
        for name, p in params.items():
            value = np.asarray(state[name])
            if value.shape != p.shape or value.dtype.kind not in "iuf":
                raise ValueError(f"Expected a real array of shape {p.shape} for {name}.")
            array = value.astype(float, copy=True)
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite weights for {name}.")
            prepared.append((p, array))
        for p, array in prepared:
            p._replace(array)
            p.grad = None
        return self

    def save(self, path):
        arrays = {"param." + key: value for key, value in self.state_dict().items()}
        np.savez(path, **arrays)

    def load(self, path):
        with np.load(path, allow_pickle=False) as archive:
            if (len(set(archive.files)) != len(archive.files)
                    or any(not key.startswith("param.") for key in archive.files)):
                raise ValueError("Invalid parameter archive.")
            return self.load_state_dict({key[6:]: archive[key] for key in archive.files})


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
