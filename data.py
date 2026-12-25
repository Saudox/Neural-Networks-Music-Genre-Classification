import csv

import numpy as np


def load_data(path="features_30_sec.csv"):
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        features = [name for name in reader.fieldnames if name not in ("filename", "length", "label")]
        rows = list(reader)

    X = np.array([[row[name] for name in features] for row in rows], dtype=float)
    genres, y = np.unique([row["label"] for row in rows], return_inverse=True)

    # GTZAN has 100 clips per genre. Shuffle each genre before splitting it.
    rng = np.random.default_rng(42)
    train, val, test = [], [], []
    for label in range(len(genres)):
        indices = rng.permutation(np.flatnonzero(y == label))
        a, b = int(0.70 * len(indices)), int(0.85 * len(indices))
        train.extend(indices[:a])
        val.extend(indices[a:b])
        test.extend(indices[b:])

    mean = X[train].mean(axis=0)
    std = X[train].std(axis=0)
    std[std == 0] = 1
    X = (X - mean) / std
    return (X[train], y[train]), (X[val], y[val]), (X[test], y[test])
