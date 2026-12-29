"""Vérifie le choix des pseudo-étiquettes et les trois tours."""

import numpy as np

from al_selftrain.schema.data import Split
from al_selftrain.training.self_training import choose, self_train

PROBABILITIES = np.array(
    [[0.9, 0.1, 0], [0.85, 0.1, 0.05], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0, 0.5, 0.5]]
)


class FakeModel:
    """Garde les appels de fit et prédit toujours la même chose."""

    def __init__(self):
        self.calls = []

    def fit(self, texts, labels, sample_weight=None):
        self.calls.append((len(texts), sample_weight))
        return self

    def predict_proba(self, texts):
        return np.tile([0.2, 0.5, 0.3], (len(texts), 1))


def test_choose():
    assert choose(PROBABILITIES, "naive", 1).tolist() == [0, 1, 3, 2, 4]
    assert choose(PROBABILITIES, "threshold", 1).tolist() == [0, 1]
    assert choose(PROBABILITIES, "global_topk", 1).tolist() == [0, 1, 3]
    # Une étiquette par classe ; aucune prédiction « positif » ici.
    assert choose(PROBABILITIES, "balanced_topk", 1).tolist() == [0, 3]


def test_rounds_and_weights():
    model, labeled = FakeModel(), Split(["a"] * 9, np.arange(9) % 3)
    history = self_train(model, labeled, ["b"] * 50, "global_topk")
    assert [len(step["chosen"]) for step in history] == [3, 6, 9]
    assert [size for size, _ in model.calls] == [9, 12, 15, 18]
    weights = model.calls[-1][1]
    assert weights[:9].tolist() == [1] * 9 and weights[9:].tolist() == [0.3] * 9


def test_threshold_is_used():
    labeled = Split(["a"] * 9, np.arange(9) % 3)
    for threshold, kept in ((0.4, 50), (0.6, 0)):
        history = self_train(
            FakeModel(), labeled, ["b"] * 50, "threshold", threshold=threshold
        )
        assert len(history[-1]["chosen"]) == kept
