import numpy as np

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    tqdm = None

from deepdelu.optimizers import Optimizer
from deepdelu.utils.functions import save_model
from deepdelu.utils.losses import MSE


def _batches(x, y, batch_size, show_progress):
    if (not isinstance(batch_size, (int, np.integer))
            or isinstance(batch_size, bool) or batch_size < 1):
        raise ValueError("batch_size must be a positive integer.")
    if len(x) != len(y) or not len(x):
        raise ValueError("Expected the same nonzero number of inputs and targets.")

    starts = range(0, len(x), batch_size)
    if show_progress and tqdm is not None:
        starts = tqdm(starts)
    for start in starts:
        # Keep vector inputs for legacy layers, losses and schedulers.
        stop = min(start + batch_size, len(x))
        index = start if batch_size == 1 else slice(start, stop)
        target = np.asarray(y[index])
        # Allow scalar binary labels without broadcasting across the batch.
        if target.ndim == (0 if batch_size == 1 else 1):
            target = target[..., None]
        yield np.asarray(x[index]), target, stop - start


class network:
    def __init__(self, lrate: float = 0.1) -> None:
        self.lrate = lrate
        self.layers = []
        self.compiled = False
        self.loss = MSE
        self.optimizer = None
        self.activation = []

    def add_layer(self, *layer) -> None:
        """Append layers individually or as a list or tuple, then call compile."""
        for lay in layer:
            if isinstance(lay, (list, tuple)):
                self.layers.extend(lay)
            else:
                self.layers.append(lay)

    def compile(self, loss=MSE, optimizer=None) -> bool:
        """Initialize parameters and reset optimizer state.

        optimizer can also be a zero-argument learning-rate scheduler.
        """
        self.compiled = False
        try:
            self.loss = loss
            self.optimizer = optimizer
            previous = None
            for layer in self.layers:
                layer.compile(previous_layer=previous)
                previous = layer
            if isinstance(optimizer, Optimizer):
                optimizer.reset()
            self.compiled = True
            return True
        except Exception as e:
            print(e)
            return False

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run one sample or a batch, caching activations for backward."""
        assert self.compiled, "Network must be compiled before using"
        self.activation = [np.array(x)]
        for layer in self.layers:
            self.activation.append(layer.forward(self.activation[-1]))
        return self.activation[-1]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Compute gradients without modifying the parameters."""
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError("Shapes of y_true and y_pred must match.")
        grad = self.compute_loss(y_true, y_pred, True)
        for layer in reversed(self.layers):
            grad = layer.backward(loss=grad)

    def update(self) -> None:
        """Apply one optimizer step for the entire batch."""
        assert self.compiled, "Network must be compiled before using"
        if isinstance(self.optimizer, Optimizer):
            self.optimizer.step(self.layers)
            return
        if self.optimizer is not None:
            self.lrate = self.optimizer()
        for layer in self.layers:
            layer.update(self.lrate)

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray,
                     derivative: bool = False):
        """Return the configured loss or its derivative."""
        assert self.compiled, "Network must be compiled before using"
        return self.loss(y_true, y_pred, derivative)

    def train(self, x_train: np.ndarray, y_train: np.ndarray, epoch: int,
              ShowLoss: bool = True, SaveModel: bool = True,
              ModelPath: str = ".\\model.pkl", batch_size: int = 1) -> None:
        """Train in input order, including any shorter final batch."""
        assert self.compiled, "Network must be compiled before using"
        assert type(epoch) == int, "Invalid epoch size"
        for epc in range(epoch):
            loss = 0.
            for x, y, count in _batches(x_train, y_train, batch_size, ShowLoss):
                pred = self.forward(x)
                self.backward(y, pred)
                self.update()
                loss += count * self.compute_loss(y, pred)

            if ShowLoss:
                print(f"epoch: {epc}    loss: {loss}")
            if SaveModel:
                save_model(self, ModelPath)

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray,
                 ShowResult: bool = True, batch_size: int = 1) -> tuple[float, float]:
        """Return summed sample losses and binary or multiclass accuracy."""
        assert self.compiled, "Network must be compiled before using"
        loss = 0.
        correct = 0
        for x, y, count in _batches(x_test, y_test, batch_size, ShowResult):
            pred = self.forward(x)
            loss += count * self.compute_loss(y, pred)
            if pred.shape[-1] == 1:
                correct += np.count_nonzero((pred >= 0.5) == (y >= 0.5))
            else:
                correct += np.count_nonzero(pred.argmax(axis=-1) == y.argmax(axis=-1))

        count = len(y_test)
        accuracy = correct / count
        if ShowResult:
            print(f"loss: {loss}    accuracy: {accuracy:.3%} ({correct}/{count})")
        return loss, accuracy
