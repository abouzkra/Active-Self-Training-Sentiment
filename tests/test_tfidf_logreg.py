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
