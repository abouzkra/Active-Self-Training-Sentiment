"""Vérifie DistilBERT sur 16 tweets et quelques pas."""

import numpy as np
import pytest

from al_selftrain.model.distilbert import DistilBert
from al_selftrain.schema.config import DistilBertConfig, load_config

TEXTS = ["I love this", "I hate this"] * 8
LABELS = np.array([2, 0] * 8)


def small_model(steps: int) -> DistilBert:
    config = load_config("configs/distilbert_al_st.json", DistilBertConfig)
    config.epochs, config.min_steps = 1, steps
    return DistilBert(config)


def test_shapes_and_same_seed():
    first = small_model(2).fit(TEXTS, LABELS)
    second = small_model(2).fit(TEXTS, LABELS)
    probabilities = first.predict_proba(TEXTS)
    assert probabilities.shape == (16, 3)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    assert np.allclose(probabilities, second.predict_proba(TEXTS), atol=1e-4)
    assert first.embed(TEXTS).shape == (16, 768)


def test_learns_and_uses_weights():
    # Les étiquettes fausses ont un poids nul : elles ne doivent pas compter.
    texts, labels = TEXTS * 2, np.concatenate([LABELS, 2 - LABELS])
    weights = np.repeat([1.0, 0.0], 16)
    model = small_model(30).fit(texts, labels, weights)
    assert (model.predict_proba(TEXTS).argmax(axis=1) == LABELS).all()


def test_predict_needs_fit():
    with pytest.raises(RuntimeError):
        small_model(1).predict_proba(TEXTS)
