import csv

import numpy as np
from sklearn.model_selection import train_test_split


def load_data(path="features_30_sec.csv"):
    # Read the CSV and keep only numeric inputs and genre labels.
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        features = [name for name in reader.fieldnames if name not in ("filename", "length", "label")]
        rows = list(reader)

    X = np.array([[row[name] for name in features] for row in rows], dtype=float)
    _, y = np.unique([row["label"] for row in rows], return_inverse=True)

    # Match Part A: reserve 30%, then split that remainder evenly.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42
    )

    # Fit scaling on training clips only to avoid validation/test leakage.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1
    return ((X_train - mean) / std, y_train), ((X_val - mean) / std, y_val), ((X_test - mean) / std, y_test)
