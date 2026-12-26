import numpy as np


class Network:
    def __init__(self, inputs, hidden=64, classes=10, l2=0.0):
        self.l2 = l2
        rng = np.random.default_rng(42)
        self.W1 = rng.standard_normal((inputs, hidden)) * np.sqrt(2 / inputs)
        self.b1 = np.zeros(hidden)
        self.W2 = rng.standard_normal((hidden, classes)) * np.sqrt(1 / hidden)
        self.b2 = np.zeros(classes)

    def forward(self, X):
        self.hidden = np.maximum(0, X @ self.W1 + self.b1)
        logits = self.hidden @ self.W2 + self.b2
        # Subtract the row maximum to avoid overflow in exp.
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def train_batch(self, X, y, lr):
        # Start with the mean cross-entropy gradient at the softmax output.
        d_logits = self.forward(X)
        d_logits[np.arange(len(y)), y] -= 1
        d_logits /= len(y)

        # ReLU blocks the gradient wherever its output was zero.
        d_hidden = d_logits @ self.W2.T
        d_hidden[self.hidden <= 0] = 0

        # Only the weights get the L2 penalty.
        self.W1 -= lr * (X.T @ d_hidden + self.l2 * self.W1)
        self.b1 -= lr * d_hidden.sum(axis=0)
        self.W2 -= lr * (self.hidden.T @ d_logits + self.l2 * self.W2)
        self.b2 -= lr * d_logits.sum(axis=0)


def cross_entropy(probs, y):
    correct = probs[np.arange(len(y)), y]
    return -np.log(np.maximum(correct, 1e-15)).mean()
