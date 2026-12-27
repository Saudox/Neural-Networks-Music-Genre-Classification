from pathlib import Path

import numpy as np

from data import load_data
from model import Network, cross_entropy


def check_gradients(l2=0.0):
    # Compare backpropagation with finite-difference estimates on a tiny network.
    X = np.random.default_rng(42).normal(size=(5, 4))
    y = np.array([0, 1, 2, 1, 0])
    model = Network(4, hidden=5, classes=3, l2=l2)
    params = [model.W1, model.b1, model.W2, model.b2]
    eps = 1e-5
    gradients = []

    def loss():
        penalty = np.sum(model.W1 ** 2) + np.sum(model.W2 ** 2)
        return cross_entropy(model.forward(X), y) + l2 * penalty / 2

    for param in params:
        grad = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            value = param[i]
            param[i] = value + eps
            plus = loss()
            param[i] = value - eps
            minus = loss()
            param[i] = value
            grad[i] = (plus - minus) / (2 * eps)
        gradients.append(grad)

    before = [p.copy() for p in params]
    model.train_batch(X, y, lr=1.0)
    for old, new, grad in zip(before, params, gradients):
        np.testing.assert_allclose(old - new, grad, atol=1e-8)


def check_small_batch():
    (X, y), _, _ = load_data()
    # Take three clips per genre so the small batch covers all ten classes.
    indices = np.concatenate([np.flatnonzero(y == label)[:3] for label in np.unique(y)])
    X, y = X[indices], y[indices]
    model = Network(X.shape[1])
    for _ in range(300):
        model.train_batch(X, y, lr=0.1)
    probs = model.forward(X)
    np.testing.assert_array_equal(probs.argmax(axis=1), y)
    print(f"Small batch loss: {cross_entropy(probs, y):.4f}")


if __name__ == "__main__":
    check_gradients()
    check_gradients(l2=0.003)
    print("Gradient check passed")
    if Path("features_30_sec.csv").is_file():
        check_small_batch()
    else:
        print("Skipping the small batch check. Add features_30_sec.csv to run it.")
