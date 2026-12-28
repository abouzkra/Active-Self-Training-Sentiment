"""Vérifie le gradient et le minimum trouvé."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from al_selftrain.training.optim import (
    SoftmaxProblem,
    gradient_descent,
    lbfgs,
    nesterov,
)

rng = np.random.default_rng(0)
X = rng.normal(size=(120, 5))
LABELS = np.repeat([0, 1, 2], [60, 40, 20])
PROBLEM = SoftmaxProblem(X, LABELS)


def test_gradient_with_finite_differences():
    W, direction = rng.normal(size=(2, 6, 3))
    step = 1e-6
    plus, _ = PROBLEM.value_and_gradient(W + step * direction)
    minus, _ = PROBLEM.value_and_gradient(W - step * direction)
    _, gradient = PROBLEM.value_and_gradient(W)
    slope = (gradient * direction).sum()
    assert (plus - minus) / (2 * step) == pytest.approx(slope, rel=1e-5)


def test_same_minimum_as_sklearn():
    model = LogisticRegression(alpha=1.0, class_weight="balanced", tol=1e-10)
    model.fit(X, LABELS)
    W = np.vstack([model.coef_.T, model.intercept_])
    best = PROBLEM.value_and_gradient(W)[0]
    assert lbfgs(PROBLEM, 500)[0][-1] == pytest.approx(best, abs=1e-8)
    assert nesterov(PROBLEM, 2000)[-1] == pytest.approx(best, abs=1e-6)
    values = gradient_descent(PROBLEM, 2000)
    assert values[-1] == pytest.approx(best, abs=1e-6)
    assert (np.diff(values) <= 1e-12).all()  # la perte ne remonte jamais
