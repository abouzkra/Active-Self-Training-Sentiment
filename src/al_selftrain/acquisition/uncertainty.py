"""Stratégies d'incertitude : entropie et marge."""

import numpy as np

from al_selftrain.data.pool import Pool
from al_selftrain.model.base import BaseModel
from al_selftrain.schema.config import AcquisitionConfig
from al_selftrain.schema.data import Split


def entropy(probabilities: np.ndarray) -> np.ndarray:
    """Grande quand les 3 classes ont des probabilités proches."""
    return -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1)


def closeness(probabilities: np.ndarray) -> np.ndarray:
    """1 - marge : proche de 1 quand les 2 premières classes se valent."""
    ordered = np.sort(probabilities, axis=1)
    return 1 - (ordered[:, -1] - ordered[:, -2])


def select_most_uncertain(score):
    """Fabrique une stratégie : les tweets au score le plus grand."""

    def select(
        model: BaseModel,
        train: Split,
        pool: Pool,
        count: int,
        rng: np.random.Generator,
        config: AcquisitionConfig,
    ) -> np.ndarray:
        probabilities = model.predict_proba(train.subset(pool.unlabeled).texts)
        order = np.argsort(-score(probabilities), kind="stable")
        return pool.unlabeled[order[:count]]

    return select


select_entropy = select_most_uncertain(entropy)
select_margin = select_most_uncertain(closeness)
