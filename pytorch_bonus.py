from copy import deepcopy

import numpy as np
import torch
from torch import nn

from data import load_data
from model import Network


def main():
    torch.set_num_threads(1)
    train, val, test = load_data()
    X, y = map(torch.from_numpy, train)
    X_val, y_val = map(torch.from_numpy, val)
    X_test, y_test = map(torch.from_numpy, test)

    hidden = nn.Linear(X.shape[1], 256)
    output = nn.Linear(256, 10)
    model = nn.Sequential(hidden, nn.ReLU(), output).double()

    # Reuse the NumPy initialization. PyTorch stores one neuron per row.
    initial = Network(X.shape[1], hidden=256)
    with torch.no_grad():
        hidden.weight.copy_(torch.from_numpy(initial.W1.T))
        hidden.bias.copy_(torch.from_numpy(initial.b1))
        output.weight.copy_(torch.from_numpy(initial.W2.T))
        output.bias.copy_(torch.from_numpy(initial.b2))

    optimizer = torch.optim.SGD([
        {"params": [hidden.weight, output.weight], "weight_decay": 0.003},
        {"params": [hidden.bias, output.bias]},
    ], lr=0.05)
    # CrossEntropyLoss takes logits and applies log-softmax internally.
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(42)
    best_loss = float("inf")
    batch_size = 16
    patience = 12

    for epoch in range(1, 1001):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X[batch]), y[batch])
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    print(f"Best epoch: {best_epoch}, stopped at: {epoch}")
    with torch.no_grad():
        for name, inputs, labels in [("Validation", X_val, y_val), ("Test", X_test, y_test)]:
            correct = (model(inputs).argmax(dim=1) == labels).sum().item()
            print(f"{name} accuracy: {correct}/{len(labels)} ({correct / len(labels):.2%})")


if __name__ == "__main__":
    main()
