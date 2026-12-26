import numpy as np

from data import load_data
from model import Network, cross_entropy


def check_gradients():
    # Compare backpropagation with finite-difference estimates on a tiny network.
    X = np.random.default_rng(42).normal(size=(5, 4))
    y = np.array([0, 1, 2, 1, 0])
    model = Network(4, hidden=5, classes=3)
    params = [model.W1, model.b1, model.W2, model.b2]
    eps = 1e-5
    gradients = []

    for param in params:
        grad = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            value = param[i]
            param[i] = value + eps
            plus = cross_entropy(model.forward(X), y)
            param[i] = value - eps
            minus = cross_entropy(model.forward(X), y)
            param[i] = value
            grad[i] = (plus - minus) / (2 * eps)
        gradients.append(grad)

    before = [p.copy() for p in params]
    model.train_batch(X, y, lr=1.0)
    for old, new, grad in zip(before, params, gradients):
        np.testing.assert_allclose(old - new, grad, atol=1e-8)


def check_small_batch():
    # Confirm the network can memorize three training examples from every genre.
    (X, y), _, _ = load_data()
    # Select examples by their encoded labels; the split is randomly ordered.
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
    print("Gradient check passed")
    check_small_batch()
