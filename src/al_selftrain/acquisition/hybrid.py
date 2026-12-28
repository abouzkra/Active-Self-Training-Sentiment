"""Stratégie hybride : incertitude et diversité."""

import numpy as np

from al_selftrain.acquisition.diversity import (
    SUBSAMPLE,
    greedy_k_center,
    normalize,
)
from al_selftrain.acquisition.uncertainty import closeness
from al_selftrain.data.pool import Pool
from al_selftrain.model.base import BaseModel
from al_selftrain.schema.data import Split

ALPHA = 0.5  # alpha_uncertainty dans configs/acquisition.json


def select_hybrid(
    model: BaseModel, train: Split, pool: Pool, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Score = alpha x incertitude + (1 - alpha) x distance."""
    size = min(max(SUBSAMPLE, 2 * count), len(pool.unlabeled))
    positions = rng.choice(pool.unlabeled, size, replace=False)
    texts = train.subset(positions).texts
    candidates = normalize(model.embed(texts))
    labeled = normalize(model.embed(train.subset(pool.labeled).texts))
    uncertainty = closeness(model.predict_proba(texts))
    return positions[greedy_k_center(candidates, labeled, count, uncertainty, ALPHA)]
