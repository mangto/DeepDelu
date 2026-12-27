"""Train an XOR classifier and try it interactively."""

import numpy as np
import deepdelu as dd


def train_xor():
    np.random.seed(7)
    x, y = dd.datasets.unzip(dd.datasets.XOR)
    model = dd.network()
    model.add_layer(
        dd.layer.dense(8, dd.tanh, InputShape=2, initializer="xavier"),
        dd.layer.dense(1, dd.sigmoid, initializer="xavier"),
    )
    if not model.compile(optimizer=dd.Adam(lr=0.05)):
        raise RuntimeError("Failed to compile the XOR model.")
    model.train(x, y, epoch=300, batch_size=4, ShowLoss=False, SaveModel=False)
    model.evaluate(x, y, batch_size=4)
    return model


if __name__ == "__main__":
    network = train_xor()
    while True:
        try:
            bits = input("type two binary > ").split()
        except EOFError:
            break
        if len(bits) == 2 and all(bit in ("0", "1") for bit in bits):
            print(network([int(bit) for bit in bits]))
