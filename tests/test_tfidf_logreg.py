import numpy as np

from al_selftrain.model.tfidf_logreg import BaselineModel
from al_selftrain.schema import (
    BaselineModelConfig,
    load_config,
)

TEXTS = [
    "This is a good day",
    "This is a bad day",
    "This is just a day"
]

LABELS = [2, 0, 1]

config = load_config("configs/baseline_tfidf_reg.json", BaselineModelConfig)
model = BaselineModel(config, TEXTS)

def test_tfidf_logreg():
    model.fit(TEXTS, LABELS)
    assert model.classifier.coef_ is not None
    assert model.classifier.intercept_ is not None
    preds = model.predict(TEXTS)
    assert preds.shape == (len(TEXTS),)
    assert all(p in {0, 1, 2} for p in preds)
    preds_proba = model.predict_proba(TEXTS)
    assert preds_proba.shape == (len(TEXTS), 3)


def test_model_learns_and_embeds():
    texts = ["bad sad day", "just a day", "good happy day"] * 10
    small = config.model_copy(deep=True)
    small.tfidf.lsa_components = 3
    trained = BaselineModel(small, texts).fit(texts, [0, 1, 2] * 10)
    probabilities = trained.predict_proba(texts[:3])
    assert probabilities.argmax(axis=1).tolist() == [0, 1, 2]
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert trained.embed(texts[:2]).shape == (2, 3)


def test_missing_class_gets_zero():
    trained = BaselineModel(config, TEXTS).fit(TEXTS[:2], [2, 0])
    assert (trained.predict_proba(TEXTS)[:, 1] == 0).all()
