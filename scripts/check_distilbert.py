"""Entraîne DistilBert sur 500 tweets et mesure le score de validation."""

import time

from al_selftrain.data.loader import load_data
from al_selftrain.data.pool import Pool
from al_selftrain.metrics import evaluate
from al_selftrain.model.distilbert import DistilBert
from al_selftrain.schema.config import DistilBertConfig, load_config


def main() -> None:
    data = load_data()
    train = data.train.subset(
        Pool.from_split(data.train, 500, 0, stratified=False).labeled
    )
    config = load_config("configs/distilbert_al_st.json", DistilBertConfig)
    model = DistilBert(config, seed=0)
    print(f"Appareil : {model.device}")

    start = time.perf_counter()
    model.fit(train.texts, train.labels)
    print(f"Entraînement : {time.perf_counter() - start:.0f} s")
    print(evaluate(data.validation.labels, model.predict_proba(data.validation.texts)))


if __name__ == "__main__":
    main()
