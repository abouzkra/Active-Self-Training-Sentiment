"""Tire 50 erreurs de validation à lire à la main (J11)."""

import numpy as np
import pandas as pd

from al_selftrain.data.loader import load_data
from al_selftrain.model.tfidf_logreg import BaselineModel
from al_selftrain.schema.config import BaselineModelConfig, load_config

data = load_data()
config = load_config("configs/baseline_tfidf_reg.json", BaselineModelConfig)
model = BaselineModel(config, data.train.texts)
train = data.train.subset(np.load("results/order_tfidf_random_0.npy")[:2000])
probabilities = model.fit(train.texts, train.labels).predict_proba(
    data.validation.texts
)

table = pd.DataFrame(
    {
        "text": data.validation.texts,
        "vrai": data.validation.labels,
        "predit": probabilities.argmax(axis=1),
        "confiance": probabilities.max(axis=1).round(2),
        "cause": "",  # à remplir à la main
    }
)
errors = table[table["vrai"] != table["predit"]]
errors.sample(50, random_state=0).to_csv("results/erreurs_50.csv", index=False)
print(f"{len(errors)} erreurs sur {len(table)} tweets de validation")
