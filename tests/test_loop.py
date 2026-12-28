"""Vérifie la boucle et la reprise après une coupure."""

import numpy as np
import pandas as pd
import pytest

from al_selftrain.loop import run_trajectory
from al_selftrain.schema.config import AcquisitionConfig
from al_selftrain.schema.data import SentimentData, Split

CONFIG = AcquisitionConfig(alpha_uncertainty=0.5, pool_subsample_size=5000)
BUDGETS = [10, 20, 40]


class FakeModel:
    """Prédit la classe la plus fréquente ; peut tomber en panne."""

    def __init__(self, fits_before_crash: int = 99) -> None:
        self.fits_left = fits_before_crash

    def fit(self, texts, labels, sample_weight=None):
        if self.fits_left == 0:
            raise RuntimeError("coupure")
        self.fits_left -= 1
        self.shares = np.bincount(labels, minlength=3) / len(labels)
        return self

    def predict_proba(self, texts):
        return np.tile(self.shares, (len(texts), 1))


def small_data() -> SentimentData:
    split = Split([f"tweet {i}" for i in range(90)], np.arange(90) % 3)
    return SentimentData(split, split, split)


def run(model, folder):
    run_trajectory("fake", model, "random", small_data(), BUDGETS, 0, folder, CONFIG)
    return pd.read_csv(folder / "runs.csv").drop(columns="seconds")


def test_one_row_per_budget(tmp_path):
    rows = run(FakeModel(), tmp_path)
    assert rows["budget"].tolist() == BUDGETS
    order = np.load(tmp_path / "order_fake_random_0.npy")
    assert len(np.unique(order)) == BUDGETS[-1]


def test_resume_gives_same_result(tmp_path):
    expected = run(FakeModel(), tmp_path / "complet")
    with pytest.raises(RuntimeError):
        run(FakeModel(fits_before_crash=2), tmp_path / "coupe")
    resumed = run(FakeModel(fits_before_crash=1), tmp_path / "coupe")
    pd.testing.assert_frame_equal(resumed, expected)
    orders = [
        np.load(tmp_path / name / "order_fake_random_0.npy")
        for name in ("complet", "coupe")
    ]
    assert np.array_equal(*orders)


def test_finished_run_does_nothing(tmp_path):
    first = run(FakeModel(), tmp_path)
    second = run(FakeModel(fits_before_crash=0), tmp_path)
    pd.testing.assert_frame_equal(first, second)
