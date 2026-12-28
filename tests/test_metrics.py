"""Vérifie les métriques sur un cas calculé à la main."""

import numpy as np
import pytest

from al_selftrain.metrics import evaluate


def test_evaluate():
    scores = evaluate(np.array([0, 1, 2, 2]), np.eye(3)[[0, 1, 2, 1]])
    assert scores["accuracy"] == pytest.approx(75)
    assert scores["macro_f1"] == pytest.approx(100 * (1 + 2 / 3 + 2 / 3) / 3)
