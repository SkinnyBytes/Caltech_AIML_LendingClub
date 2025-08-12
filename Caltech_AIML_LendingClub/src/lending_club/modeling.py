from __future__ import annotations

from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
from keras import Sequential
from keras.layers import Dense, Input
from keras.metrics import AUC
from keras.optimizers import Adam


def build_dnn_classifier(
    input_dim: int,
    hidden_units: Iterable[int] = (64, 32),
    learning_rate: float = 1e-3,
) -> Sequential:
    model = Sequential()
    model.add(Input(shape=(input_dim,)))
    for units in hidden_units:
        model.add(Dense(units, activation="relu"))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", AUC(name="auc")],
    )
    return model


def plot_training_history(history) -> None:
    metrics = [m for m in history.history.keys() if not m.startswith("val_")]
    val_metrics = [m for m in history.history.keys() if m.startswith("val_")]

    # Group by base metric name
    base_metrics = sorted(set(m.replace("val_", "") for m in metrics + val_metrics))

    n = len(base_metrics)
    n = max(n, 1)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, base in zip(axes, base_metrics):
        train_key = base
        val_key = f"val_{base}"
        if train_key in history.history:
            ax.plot(history.history[train_key], label=train_key)
        if val_key in history.history:
            ax.plot(history.history[val_key], label=val_key)
        ax.set_title(base)
        ax.set_xlabel("Epoch")
        ax.legend()

    plt.tight_layout()
    plt.show()


def evaluate_classifier(model, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float]:
    loss, accuracy, auc = model.evaluate(X_test, y_test, verbose=0)
    return accuracy, auc


