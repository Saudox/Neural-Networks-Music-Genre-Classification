import os

import matplotlib.pyplot as plt
import numpy as np

from data import load_data
from model import Network, cross_entropy


def train(model, train_data, val_data, lr=0.01, batch_size=32, epochs=100, patience=None, seed=42):
    X, y = train_data
    X_val, y_val = val_data
    rng = np.random.default_rng(seed)
    train_losses, val_losses = [], []
    best_loss = float("inf")
    best_params = None
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            model.train_batch(X[batch], y[batch], lr)

        train_losses.append(cross_entropy(model.forward(X), y))
        val_loss = cross_entropy(model.forward(X_val), y_val)
        val_losses.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch + 1
            best_params = [p.copy() for p in (model.W1, model.b1, model.W2, model.b2)]
            stale_epochs = 0
        else:
            stale_epochs += 1

        if patience is not None and stale_epochs >= patience:
            break

    if patience is not None:
        model.W1, model.b1, model.W2, model.b2 = best_params
    model.best_epoch = best_epoch
    model.stopped_epoch = len(val_losses)
    return train_losses, val_losses


def accuracy(model, data):
    X, y = data
    return np.mean(model.forward(X).argmax(axis=1) == y)


def save_loss_plot(full_train, full_val, early_train, early_val, path):
    epochs = np.arange(1, len(full_val) + 1)
    best_epoch = int(np.argmin(early_val)) + 1
    stopped_epoch = len(early_val)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, full_train, label="Training, no early stopping")
    plt.plot(epochs, full_val, label="Validation, no early stopping")
    early_epochs = np.arange(1, stopped_epoch + 1)
    plt.plot(early_epochs, early_train, "--", label="Training, early stopping")
    plt.plot(early_epochs, early_val, "--", label="Validation, early stopping")
    plt.axvline(best_epoch, color="green", linestyle=":", label=f"Best epoch: {best_epoch}")
    plt.axvline(stopped_epoch, color="red", linestyle=":", label=f"Stop epoch: {stopped_epoch}")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    train_data, val_data, test_data = load_data()
    configurations = [
        (0.01, 32, 64, 12),
        (0.03, 32, 64, 12),
        (0.01, 16, 64, 12),
        (0.01, 32, 32, 12),
        (0.01, 32, 128, 12),
        (0.01, 32, 128, 6),
        (0.01, 32, 128, 24),
    ]
    results = []
    for lr, batch_size, hidden, patience in configurations:
        model = Network(train_data[0].shape[1], hidden=hidden)
        train(model, train_data, val_data, lr, batch_size, epochs=300, patience=patience)
        results.append((model.best_epoch, accuracy(model, val_data), lr, batch_size, hidden, patience))

    best = max(results, key=lambda row: (row[1], -row[0]))
    _, val_accuracy, lr, batch_size, hidden, patience = best
    print("Validation tuning (best epoch, accuracy, learning rate, batch size, hidden units, patience):")
    for row in results:
        print(*row)
    print("Selected:", best)

    model = Network(train_data[0].shape[1], hidden=hidden)
    full_train, full_val = train(model, train_data, val_data, lr, batch_size, epochs=300, patience=None)
    early_model = Network(train_data[0].shape[1], hidden=hidden)
    early_train, early_val = train(early_model, train_data, val_data, lr, batch_size, epochs=300, patience=patience)
    os.makedirs("plots", exist_ok=True)
    save_loss_plot(full_train, full_val, early_train, early_val, "plots/loss_comparison.png")
    print(f"Early stopping best epoch: {early_model.best_epoch}; stopped at: {early_model.stopped_epoch}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Test accuracy: {accuracy(early_model, test_data):.4f}")


if __name__ == "__main__":
    main()
