"""Self-training : le modèle apprend sur ses propres prédictions."""

import numpy as np

from al_selftrain.model.base import BaseModel
from al_selftrain.schema.data import Split

VARIANTS = ("naive", "threshold", "global_topk", "balanced_topk")


def choose(
    probabilities: np.ndarray, variant: str, per_class: int, threshold: float = 0.8
) -> np.ndarray:
    """Positions, dans le pool, des tweets à pseudo-étiqueter."""
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    order = np.argsort(-confidence, kind="stable")  # du plus sûr au moins sûr
    if variant == "naive":
        return order
    if variant == "threshold":
        return order[confidence[order] >= threshold]
    if variant == "global_topk":
        return order[: 3 * per_class]
    if variant == "balanced_topk":
        return np.concatenate(
            [order[predicted[order] == label][:per_class] for label in range(3)]
        )
    raise ValueError(f"Variante inconnue : {variant}")


def self_train(
    model: BaseModel,
    labeled: Split,
    pool_texts: list[str],
    variant: str,
    rounds: int = 3,
    weight: float = 0.3,
    threshold: float = 0.8,
) -> list[dict[str, np.ndarray]]:
    """Entraîne le modèle ; renvoie les pseudo-étiquettes de chaque tour."""
    model.fit(labeled.texts, labeled.labels)
    history = []
    for t in range(1, rounds + 1):
        probabilities = model.predict_proba(pool_texts)
        predicted = probabilities.argmax(axis=1)
        chosen = choose(probabilities, variant, round(t * len(labeled) / 9), threshold)
        history.append(
            {"chosen": chosen, "labels": predicted[chosen], "all": predicted}
        )
        texts = labeled.texts + [pool_texts[i] for i in chosen]
        labels = np.concatenate([labeled.labels, predicted[chosen]])
        weights = np.repeat([1.0, weight], [len(labeled), len(chosen)])
        model.fit(texts, labels, weights)  # repart de zéro à chaque tour
    return history
