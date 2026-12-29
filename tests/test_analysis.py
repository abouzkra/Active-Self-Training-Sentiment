"""Vérifie les mesures d'analyse sur des cas calculés à la main."""

import numpy as np
import pandas as pd
import pytest

from al_selftrain.analysis import (
    area_under_curve,
    confidence_interval,
    error_persistence,
    gaps_per_seed,
    optimal_budget,
)
from al_selftrain.metrics import calibration_error


def test_area_and_gaps():
    budgets = np.array([100, 200, 400])
    assert area_under_curve(budgets, np.array([10, 20, 20])) == pytest.approx(55 / 3)
    rows = [
        {"strategy": s, "seed": seed, "budget": b, "test_macro_f1": 40 + gain}
        for s, gain in (("random", 0), ("margin", 2))
        for seed in (0, 1)
        for b in budgets
    ]
    assert gaps_per_seed(pd.DataFrame(rows))["margin"].tolist() == [2, 2]


def test_optimal_budget():
    budgets = np.array([500, 1000, 2000, 3000])
    assert optimal_budget(budgets, np.array([40, 43, 46, 47])) == 2000
    assert optimal_budget(budgets, np.array([40, 45, 50, 55])) == 3000


def test_error_persistence():
    truth = np.array([0, 1, 2, 0])
    history = [
        {"chosen": np.array([0, 1, 2]), "labels": np.array([0, 2, 1])},
        {"all": np.array([0, 2, 2, 0])},  # l'erreur sur le tweet 2 est corrigée
    ]
    assert error_persistence(history, truth) == 50


def test_calibration_error():
    probabilities = np.tile([0.8, 0.1, 0.1], (10, 1))
    labels = np.array([0] * 8 + [1] * 2)
    assert calibration_error(labels, probabilities) == pytest.approx(0)
    assert calibration_error(np.zeros(10, int), probabilities) == pytest.approx(20)


def test_confidence_interval():
    gaps = pd.DataFrame({"claire": [1.0, 2.0, 3.0, 2.0], "bruit": [-1.0, 1.0, -2, 2]})
    table = confidence_interval(gaps)
    # t(0,975 ; 3 degrés) = 3,182 et écart-type / racine(4) = 0,408
    assert table.loc["claire", "bas"] == pytest.approx(2 - 3.182 * 0.4082, abs=1e-3)
    assert table["clair"].tolist() == ["oui", "non"]
