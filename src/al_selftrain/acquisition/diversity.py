"""Stratégie de diversité : k-center glouton."""

import numpy as np

from al_selftrain.data.pool import Pool
from al_selftrain.model.base import BaseModel
from al_selftrain.schema.data import Split

SUBSAMPLE = 5000


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Met chaque vecteur à la longueur 1 (distance cosinus)."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(lengths, 1e-12)).astype(np.float32)


def greedy_k_center(
    candidates: np.ndarray,
    labeled: np.ndarray,
    count: int,
    uncertainty: np.ndarray | None = None,
    alpha: float = 0.0,
) -> np.ndarray:
    """Prend, un par un, le candidat le plus loin des tweets déjà pris."""
    if uncertainty is None:
        uncertainty = np.zeros(len(candidates))
    # Distance cosinus au plus proche tweet étiqueté.
    distance = 1 - (candidates @ labeled.T).max(axis=1)
    chosen = []
    for _ in range(count):
        score = alpha * uncertainty + (1 - alpha) * distance
        score[chosen] = -np.inf
        best = int(score.argmax())
        chosen.append(best)
        distance = np.minimum(distance, 1 - candidates @ candidates[best])
    return np.array(chosen)


def select_k_center(
    model: BaseModel, train: Split, pool: Pool, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Couvre le pool avec des tweets différents les uns des autres."""
    size = min(max(SUBSAMPLE, 2 * count), len(pool.unlabeled))
    positions = rng.choice(pool.unlabeled, size, replace=False)
    candidates = normalize(model.embed(train.subset(positions).texts))
    labeled = normalize(model.embed(train.subset(pool.labeled).texts))
    return positions[greedy_k_center(candidates, labeled, count)]
