import numpy as np


class Tensor:
    """Lightweight NumPy-backed educational tensor (no autograd yet)."""

    __array_priority__ = 1000

    def __init__(self, data) -> None:
        self.data = np.array(self._unwrap(data))

    @staticmethod
    def _unwrap(value):
        return value.data if isinstance(value, Tensor) else value

    def __array__(self, dtype=None, copy=None):
        result = np.asarray(self.data, dtype=dtype)
        if copy is False and result is not self.data:
            raise ValueError("A copy is required for the requested dtype.")
        return result.copy() if copy else result

    def __eq__(self, value: object) -> bool:
        return isinstance(value, Tensor) and np.array_equal(self.data, value.data)

    def __str__(self) -> str:
        return f"Tensor({self.data})"

    __repr__ = __str__

    def __sizeof__(self) -> int:
        return object.__sizeof__(self) + self.data.nbytes

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "data"), name)

    def __getitem__(self, item):
        return self.data[item]

    def __iter__(self):
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def __add__(self, value):
        return Tensor(self.data + self._unwrap(value))

    def __sub__(self, value):
        return Tensor(self.data - self._unwrap(value))

    def __mul__(self, value):
        return Tensor(self.data * self._unwrap(value))

    def __truediv__(self, value):
        return Tensor(self.data / self._unwrap(value))

    __div__ = __truediv__

    def __mod__(self, value):
        return Tensor(self.data % self._unwrap(value))

    def __floordiv__(self, value):
        return Tensor(self.data // self._unwrap(value))

    def __pow__(self, value):
        return Tensor(self.data ** self._unwrap(value))

    def __matmul__(self, value):
        return Tensor(self.data @ self._unwrap(value))

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, value):
        return Tensor(self._unwrap(value) - self.data)

    def __rtruediv__(self, value):
        return Tensor(self._unwrap(value) / self.data)

    __rdiv__ = __rtruediv__

    def __rmod__(self, value):
        return Tensor(self._unwrap(value) % self.data)

    def __rfloordiv__(self, value):
        return Tensor(self._unwrap(value) // self.data)

    def __rpow__(self, value):
        return Tensor(self._unwrap(value) ** self.data)

    def __rmatmul__(self, value):
        return Tensor(self._unwrap(value) @ self.data)

    def append(self, value) -> None:
        self.data = np.append(self.data, self._unwrap(value))
