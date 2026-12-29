"""Mesures calculées après les expériences."""

import numpy as np
import pandas as pd
from scipy.stats import t


def area_under_curve(budgets: np.ndarray, scores: np.ndarray) -> float:
    """Score moyen sur toute la courbe, dans la même unité que scores."""
    return float(np.trapezoid(scores, budgets) / (budgets[-1] - budgets[0]))


def gaps_per_seed(runs: pd.DataFrame, column: str = "test_macro_f1") -> pd.DataFrame:
    """Aire de chaque stratégie moins celle de random, graine par graine."""
    areas = (
        runs.sort_values("budget")
        .groupby(["strategy", "seed"])[["budget", column]]
        .apply(lambda g: area_under_curve(g["budget"].values, g[column].values))
        .unstack("strategy")
    )
    return areas.drop(columns="random").sub(areas["random"], axis=0)


def confidence_interval(gaps: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """Intervalle de Student de l'écart moyen, avec une valeur par graine.

    L'écart est clair si l'intervalle ne contient pas 0. Avec 3 à 5 graines,
    l'intervalle est large : ne pas conclure n'est pas prouver l'égalité.
    """
    n = gaps.count()
    margin = t.ppf((1 + level) / 2, n - 1) * gaps.std() / np.sqrt(n)
    low, high = gaps.mean() - margin, gaps.mean() + margin
    return pd.DataFrame(
        {
            "moyenne": gaps.mean(),
            "bas": low,
            "haut": high,
            "graines gagnées": gaps.gt(0).sum(),
            "clair": np.where((low > 0) | (high < 0), "oui", "non"),
        }
    )


def optimal_budget(budgets: np.ndarray, scores: np.ndarray) -> int:
    """Premier budget où 500 étiquettes de plus rapportent moins de 1 point."""
    gains = np.diff(scores) / np.diff(budgets) * 500
    small = np.flatnonzero(gains < 1)
    return int(budgets[small[0]] if len(small) else budgets[-1])


def error_persistence(history: list[dict], truth: np.ndarray) -> float:
    """Part des erreurs du tour 1 encore prédites pareil au dernier tour."""
    first, last = history[0], history[-1]
    wrong = first["labels"] != truth[first["chosen"]]
    positions, labels = first["chosen"][wrong], first["labels"][wrong]
    if not len(positions):
        return float("nan")
    return 100 * float((last["all"][positions] == labels).mean())
