"""Model metrics."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)


def best_threshold(y_true, prob) -> float:
    """Probability cut-off with the highest F1 (use on TRAINING predictions only)."""
    grid = np.arange(0.10, 0.91, 0.01)
    scores = [f1_score(y_true, prob >= t) for t in grid]
    return round(float(grid[int(np.argmax(scores))]), 2)


def evaluate(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, prob)
    precision, recall, _ = precision_recall_curve(y_true, prob)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "average_precision": average_precision_score(y_true, prob),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": precision.tolist(), "recall": recall.tolist()},
    }
