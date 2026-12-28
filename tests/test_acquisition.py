"""Vérifie les stratégies d'acquisition sur de petits exemples."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from al_selftrain.acquisition.diversity import greedy_k_center
from al_selftrain.acquisition.uncertainty import closeness, entropy
from al_selftrain.data.pool import Pool
from al_selftrain.loop import STRATEGIES
from al_selftrain.schema.config import AcquisitionConfig
from al_selftrain.schema.data import Split

CONFIG = AcquisitionConfig(alpha_uncertainty=0.5, pool_subsample_size=5000)
SURE, TWO_CLASSES, LOST = [0.98, 0.01, 0.01], [0.5, 0.5, 0.0], [0.34, 0.33, 0.33]


class FakeModel:
    """Le texte est un nombre ; plus il est grand, plus le modèle hésite."""

    def predict_proba(self, texts):
        doubt = np.array([float(t) for t in texts]) / 100
        return np.column_stack([1 - doubt, doubt * 0.6, doubt * 0.4])

    def embed(self, texts):
        angle = np.array([float(t) for t in texts])
        return np.column_stack([np.cos(angle), np.sin(angle)])


def test_scores():
    probabilities = np.array([SURE, TWO_CLASSES, LOST])
    assert entropy(probabilities).argmax() == 2
    assert closeness(probabilities).argmax() == 1
    assert entropy(np.full((1, 3), 1 / 3))[0] == pytest.approx(np.log(3))


def test_k_center_takes_far_points():
    points = normalize(np.array([[1, 0], [1, 0.1], [0, 1], [-1, 0]]))
    labeled = normalize(np.array([[1, 0]]))
    assert greedy_k_center(points, labeled, 2).tolist() == [3, 2]
    # Même choix avec les matrices creuses de TF-IDF.
    sparse = greedy_k_center(csr_matrix(points), csr_matrix(labeled), 2)
    assert sparse.tolist() == [3, 2]


@pytest.mark.parametrize("name", STRATEGIES)
def test_strategy_returns_valid_positions(name):
    train = Split([str(i) for i in range(60)], np.arange(60) % 3)
    pool = Pool(60, np.arange(10), np.arange(10, 60))
    chosen = STRATEGIES[name](
        FakeModel(), train, pool, 8, np.random.default_rng(0), CONFIG
    )
    pool.acquire(chosen)  # refuse les doublons
    assert len(pool.labeled) == 18
    if name in ("entropy", "margin"):
        assert set(chosen) == set(range(52, 60))


def test_subsample_size_is_used():
    train = Split([str(i) for i in range(60)], np.arange(60) % 3)
    pool = Pool(60, np.arange(10), np.arange(10, 60))
    chosen = [
        STRATEGIES["k_center"](
            FakeModel(),
            train,
            pool,
            3,
            np.random.default_rng(0),
            CONFIG.model_copy(update={"pool_subsample_size": size}),
        ).tolist()
        for size in (6, 50)
    ]
    assert chosen[0] != chosen[1]
