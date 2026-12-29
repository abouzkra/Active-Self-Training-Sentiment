"""Implémentation du modèle TF-IDF + régression logistique."""

from collections.abc import Sequence
from typing import Self

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from al_selftrain.model.base import BaseModel
from al_selftrain.schema.config import BaselineModelConfig


class BaselineModel(BaseModel):
    """Modèle de classification TF-IDF + régression logistique.

    Attributes:
        config: configuration du modèle.
        tfidf: TF-IDF du classifieur, appris sur les tweets étiquetés.
        classifier: classifieur de régression logistique.
        pipeline: tfidf puis classifier.
        space: TF-IDF appris sur tout le corpus, pour comparer deux tweets.
    """

    def __init__(self, config: BaselineModelConfig, corpus: list[str]) -> None:
        """Initialise le modèle.

        Arguments:
            config: configuration du modèle.
            corpus: textes du train, sans étiquettes. Ils servent seulement à
                embed, donc à la stratégie de diversité.
        """
        self.config = config
        self.tfidf = TfidfVectorizer(**config.tfidf.model_dump())
        self.classifier = LogisticRegression(**config.classifier.model_dump())
        self.pipeline = Pipeline(
            [("tfidf", self.tfidf), ("classifier", self.classifier)]
        )
        self.space = TfidfVectorizer(**config.tfidf.model_dump()).fit(corpus)

    def embed(self, texts: list[str]) -> csr_matrix:
        """Convertit les textes en vecteurs TF-IDF (matrice creuse)."""
        return self.space.transform(texts)

    def fit(
        self,
        texts: list[str],
        labels: Sequence[int] | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """Entraine le modèle depuis zéro sur les données fournies."""
        self.pipeline.fit(texts, labels, classifier__sample_weight=sample_weight)
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        """Prédit les classes pour les textes donnés."""
        check_is_fitted(self.pipeline)
        return self.pipeline.predict(texts)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Prédit les probabilités des classes 0, 1 et 2, dans cet ordre."""
        check_is_fitted(self.pipeline)
        # Une classe absente des étiquetés garde une probabilité de 0.
        probabilities = np.zeros((len(texts), 3))
        probabilities[:, self.classifier.classes_] = self.pipeline.predict_proba(texts)
        return probabilities

    def score(self, texts: list[str], labels: Sequence[int] | np.ndarray) -> float:
        """Calcule l'exactitude du modèle sur les données fournies."""
        check_is_fitted(self.pipeline)
        return self.pipeline.score(texts, labels)
