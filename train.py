import os
from itertools import chain, product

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
            # Copy the weights before the next batch updates them in place.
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
    model.best_loss = best_loss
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
    original = product((0.01, 0.03), (16, 32), (32, 64, 128), (12, 24), (0.0,))
    # Keep the best batch size and patience from the first search.
    extra = product((0.02, 0.03, 0.04, 0.05), (16,), (128, 256), (12,), (0.0, 0.001, 0.003))
    results = []
    for lr, batch_size, hidden, patience, l2 in chain(original, extra):
        model = Network(train_data[0].shape[1], hidden=hidden, l2=l2)
        train(model, train_data, val_data, lr, batch_size, epochs=1000, patience=patience)
        results.append((accuracy(model, val_data), model.best_loss, model.best_epoch,
                        model.stopped_epoch, lr, batch_size, hidden, patience, l2))

    # Choose by validation accuracy, then lower validation loss.
    best = max(results, key=lambda row: (row[0], -row[1]))
    val_accuracy, val_loss, best_epoch, stopped_epoch, lr, batch_size, hidden, patience, l2 = best
    print("Validation tuning (accuracy, loss, best epoch, stopped epoch, lr, batch, hidden, patience, l2):")
    for row in results:
        print(*row)
        if row[3] == 1000:
            print("Reached the 1000 epoch limit:", row[4:])
    print("Selected:", best)

    # Compare both curves from identical parameters and shuffled batch order.
    full_model = Network(train_data[0].shape[1], hidden=hidden, l2=l2)
    full_train, full_val = train(full_model, train_data, val_data, lr, batch_size, epochs=1000, patience=None)
    early_model = Network(train_data[0].shape[1], hidden=hidden, l2=l2)
    early_train, early_val = train(early_model, train_data, val_data, lr, batch_size, epochs=1000, patience=patience)
    os.makedirs("plots", exist_ok=True)
    save_loss_plot(full_train, full_val, early_train, early_val, "plots/loss_comparison.png")
    print(f"Early stopping best epoch: {early_model.best_epoch}; stopped at: {early_model.stopped_epoch}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Test accuracy: {accuracy(early_model, test_data):.4f}")


if __name__ == "__main__":
    main()
