"""Régression softmax : perte, gradient et trois optimiseurs."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax


class SoftmaxProblem:
    """f(W) = perte moyenne + alpha / (2 n) x ||W||², comme scikit-learn."""

    def __init__(self, X: np.ndarray, labels: np.ndarray, alpha: float = 1.0) -> None:
        self.X = np.hstack([X, np.ones((len(X), 1))])  # colonne du biais
        self.Y = np.eye(3)[labels]
        # class_weight="balanced" : n / (3 x effectif de la classe).
        self.weights = len(labels) / (3 * np.bincount(labels, minlength=3)[labels])
        self.penalty = np.full((self.X.shape[1], 1), alpha / len(X))
        self.penalty[-1] = 0  # le biais n'est pas pénalisé

    def value_and_gradient(self, W: np.ndarray) -> tuple[float, np.ndarray]:
        n = len(self.X)
        log_p = log_softmax(self.X @ W, axis=1)
        loss = -(self.weights * (self.Y * log_p).sum(axis=1)).sum() / n
        errors = self.weights[:, None] * (np.exp(log_p) - self.Y)
        value = loss + 0.5 * (self.penalty * W**2).sum()
        return value, self.X.T @ errors / n + self.penalty * W

    def lipschitz(self) -> float:
        """Borne L du gradient : le pas 1 / L garantit la descente."""
        scaled = self.X * np.sqrt(self.weights)[:, None]
        largest = np.linalg.eigvalsh(scaled.T @ scaled / len(self.X))[-1]
        return 0.5 * largest + self.penalty.max()


def gradient_descent(problem: SoftmaxProblem, steps: int) -> list[float]:
    W, step = np.zeros((problem.X.shape[1], 3)), 1 / problem.lipschitz()
    values = []
    for _ in range(steps):
        value, gradient = problem.value_and_gradient(W)
        values.append(value)
        W = W - step * gradient
    return values


def nesterov(problem: SoftmaxProblem, steps: int) -> list[float]:
    W = Z = np.zeros((problem.X.shape[1], 3))
    step, t = 1 / problem.lipschitz(), 1.0
    values = []
    for _ in range(steps):
        values.append(problem.value_and_gradient(W)[0])
        W_next = Z - step * problem.value_and_gradient(Z)[1]
        t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2
        Z = W_next + (t - 1) / t_next * (W_next - W)
        W, t = W_next, t_next
    return values


def lbfgs(problem: SoftmaxProblem, steps: int) -> tuple[list[float], np.ndarray]:
    shape = (problem.X.shape[1], 3)

    def flat(w: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = problem.value_and_gradient(w.reshape(shape))
        return value, gradient.ravel()

    values = [flat(np.zeros(shape).ravel())[0]]
    result = minimize(
        flat,
        np.zeros(shape).ravel(),
        jac=True,
        method="L-BFGS-B",
        callback=lambda w: values.append(flat(w)[0]),
        options={"maxiter": steps, "ftol": 1e-15, "gtol": 1e-9},
    )
    return values, result.x.reshape(shape)
