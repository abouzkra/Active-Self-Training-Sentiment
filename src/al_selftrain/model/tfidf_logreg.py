"""Implémentation du modèle TF-IDF + LSA + régression logistique."""

from collections.abc import Sequence
from typing import Self

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from al_selftrain.model.base import BaseModel
from al_selftrain.schema.config import BaselineModelConfig


class BaselineModel(BaseModel):
    """Vecteurs appris sur tout le train, classifieur sur les étiquetés.

    Attributes:
        config: configuration du modèle.
        tfidf: modèle TF-IDF.
        lsa: réduction des poids TF-IDF en quelques dimensions.
        classifier: classifieur de régression logistique.
        cache: vecteur déjà calculé de chaque texte.
    """

    def __init__(self, config: BaselineModelConfig, corpus: list[str]) -> None:
        """Apprend TF-IDF et LSA sur le corpus, sans étiquettes.

        Arguments:
            config: configuration du modèle.
            corpus: tous les textes du train, étiquetés ou non.
        """
        self.config = config
        self.tfidf = TfidfVectorizer(
            **config.tfidf.model_dump(exclude={"lsa_components"})
        )
        weights = self.tfidf.fit_transform(corpus)
        # Un petit corpus (tests) a moins de mots que de dimensions demandées.
        components = min(config.tfidf.lsa_components, weights.shape[1])
        self.lsa = TruncatedSVD(components, random_state=0).fit(weights)
        self.classifier = LogisticRegression(**config.classifier.model_dump())
        self.cache: dict[str, np.ndarray] = {}

    def embed(self, texts: list[str]) -> np.ndarray:
        """Convertit les textes en vecteurs LSA."""
        # Un tweet garde toujours le même vecteur : on ne le calcule qu'une fois.
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            vectors = self.lsa.transform(self.tfidf.transform(new))
            self.cache.update(zip(new, vectors, strict=True))
        return np.stack([self.cache[t] for t in texts])

    def fit(
        self,
        texts: list[str],
        labels: Sequence[int] | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """Entraine la régression logistique sur les données fournies."""
        self.classifier.fit(self.embed(texts), labels, sample_weight)
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        """Prédit les classes pour les textes donnés."""
        check_is_fitted(self.classifier)
        return self.classifier.predict(self.embed(texts))

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Prédit les probabilités des classes 0, 1 et 2, dans cet ordre."""
        check_is_fitted(self.classifier)
        # Une classe absente des étiquetés garde une probabilité de 0.
        probabilities = np.zeros((len(texts), 3))
        probabilities[:, self.classifier.classes_] = self.classifier.predict_proba(
            self.embed(texts)
        )
        return probabilities

    def score(self, texts: list[str], labels: Sequence[int] | np.ndarray) -> float:
        """Calcule l'exactitude du modèle sur les données fournies."""
        check_is_fitted(self.classifier)
        return self.classifier.score(self.embed(texts), labels)
