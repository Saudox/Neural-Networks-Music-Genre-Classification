import numpy as np

from data import load_data
from model import Network, cross_entropy


def train(model, train_data, val_data, lr=0.01, batch_size=32, epochs=100, patience=None):
    if patience is not None:
        raise NotImplementedError("Early stopping")

    X, y = train_data
    X_val, y_val = val_data
    rng = np.random.default_rng(42)
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            model.train_batch(X[batch], y[batch], lr)

        train_losses.append(cross_entropy(model.forward(X), y))
        val_losses.append(cross_entropy(model.forward(X_val), y_val))
        # TODO: Track the best validation weights and restore them on exit.

    return train_losses, val_losses


if __name__ == "__main__":
    train_data, val_data, test_data = load_data()
    X, y = train_data
    model = Network(X.shape[1])
    print("Train, validation, test:", len(y), len(val_data[1]), len(test_data[1]))
    print("Initial training loss:", cross_entropy(model.forward(X), y))
