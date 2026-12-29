"""All scores are computed here so every model is judged the same way.

Owner: Abdallah
"""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from .config import LABELS


# Macro-F1: the F1 of each class, then the plain average.
def _macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro",
                          zero_division=0))


def harm_rates(y_true, y_pred) -> dict:
    """The two mistakes that matter for moderation.

    false_positive_rate: clean messages wrongly flagged (unfair to the player).
    missed_harm_rate:    offensive/hate messages let through (child not protected).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    clean, harmful = y_true == 0, y_true != 0
    return {
        "false_positive_rate": float((y_pred[clean] != 0).mean()) if clean.any() else None,
        "missed_harm_rate": float((y_pred[harmful] == 0).mean()) if harmful.any() else None,
    }


def bootstrap_ci(y_true, y_pred, rounds: int = 1000, seed: int = 0):
    """95% interval for macro-F1: how much the score depends on the test sample."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    # Draw a new test set of the same size, with repeats, and score it; do this 1,000 times.
    scores = [_macro_f1(y_true[i], y_pred[i])
              for i in rng.integers(0, len(y_true), (rounds, len(y_true)))]
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def evaluate_predictions(frame, predictions) -> dict:
    """`frame` needs columns label and dialect."""
    y_true = frame["label"].to_numpy()
    y_pred = np.asarray(predictions)
    # Precision, recall, F1 and number of messages for each class.
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    result = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": _macro_f1(y_true, y_pred),
        "macro_f1_ci95": bootstrap_ci(y_true, y_pred),
        "harmful_vs_clean_f1": float(f1_score(y_true != 0, y_pred != 0, zero_division=0)),
        **harm_rates(y_true, y_pred),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(LABELS)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "per_dialect": {},
    }
    # The same scores for each dialect, to see who is treated worse.
    for dialect, group in frame.reset_index(drop=True).groupby("dialect"):
        index = group.index.to_numpy()
        result["per_dialect"][dialect] = {
            "n": int(len(index)),
            "macro_f1": _macro_f1(y_true[index], y_pred[index]),
            **harm_rates(y_true[index], y_pred[index]),
        }
    return result
