from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_predictions(y_true: np.ndarray, y_pred_proba: np.ndarray, threshold: float = 0.5) -> Dict[str, object]:
    y_pred = (y_pred_proba >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, zero_division=0)
    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "classification_report": report,
    }


