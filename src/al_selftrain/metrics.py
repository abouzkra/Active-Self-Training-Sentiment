"""Mesures de qualité des modèles."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> float:
    """ECE : écart moyen entre confiance et exactitude, en points."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    group = np.minimum((confidence * bins).astype(int), bins - 1)
    total = 0.0
    for b in np.unique(group):
        inside = group == b
        gap = abs(correct[inside].mean() - confidence[inside].mean())
        total += inside.mean() * gap
    return 100 * float(total)


def evaluate(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> dict[str, float]:
    """Macro-F1, exactitude et ECE, en pourcentage."""
    predictions = probabilities.argmax(axis=1)
    macro_f1 = f1_score(
        labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0
    )
    return {
        "macro_f1": 100 * float(macro_f1),
        "accuracy": 100 * float(accuracy_score(labels, predictions)),
        "ece": calibration_error(labels, probabilities, bins),
    }
