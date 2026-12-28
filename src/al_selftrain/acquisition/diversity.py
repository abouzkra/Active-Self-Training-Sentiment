"""Stratégie de diversité : k-center glouton."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import safe_sparse_dot

from al_selftrain.data.pool import Pool
from al_selftrain.model.base import BaseModel
from al_selftrain.schema.config import AcquisitionConfig
from al_selftrain.schema.data import Split


def greedy_k_center(
    candidates: np.ndarray | csr_matrix,
    labeled: np.ndarray | csr_matrix,
    count: int,
    uncertainty: np.ndarray | None = None,
    alpha: float = 0.0,
) -> np.ndarray:
    """Prend, un par un, le candidat le plus loin des tweets déjà pris.

    Les vecteurs doivent être de longueur 1 (distance cosinus).
    """
    if uncertainty is None:
        uncertainty = np.zeros(candidates.shape[0])
    # Distance cosinus au plus proche tweet étiqueté.
    similarity = safe_sparse_dot(candidates, labeled.T, dense_output=True)
    distance = 1 - similarity.max(axis=1)
    chosen = []
    for _ in range(count):
        score = alpha * uncertainty + (1 - alpha) * distance
        score[chosen] = -np.inf
        best = int(score.argmax())
        chosen.append(best)
        similarity = safe_sparse_dot(
            candidates, candidates[[best]].T, dense_output=True
        )
        distance = np.minimum(distance, 1 - similarity.ravel())
    return np.array(chosen)


def select_k_center(
    model: BaseModel,
    train: Split,
    pool: Pool,
    count: int,
    rng: np.random.Generator,
    config: AcquisitionConfig,
) -> np.ndarray:
    """Couvre le pool avec des tweets différents les uns des autres."""
    size = min(max(config.pool_subsample_size, 2 * count), len(pool.unlabeled))
    positions = rng.choice(pool.unlabeled, size, replace=False)
    candidates = normalize(model.embed(train.subset(positions).texts))
    labeled = normalize(model.embed(train.subset(pool.labeled).texts))
    return positions[greedy_k_center(candidates, labeled, count)]
