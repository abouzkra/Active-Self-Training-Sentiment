"""Implémentation du modèle TF-IDF + Logistic Regression."""
from typing import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from al_selftrain.model.base import BaseModel
from al_selftrain.schema.config import BaselineModelConfig


class BaselineModel(BaseModel):
    """Modele de classification TF-IDF + Logistic Regression.

    Attributes:
        config: configuration du modèle.
        tfidf: modèle TF-IDF.
        classifier: classifieur de régression logistique.
        pipeline: pipeline du modèle.
    """

    def __init__(self, config: BaselineModelConfig) -> None:
        """Initialise le modèle avec la configuration donnée."""
        self.config = config
        self.tfidf = TfidfVectorizer(**config.tfidf.model_dump())
        self.classifier = LogisticRegression(
            **config.classifier.model_dump()
        )
        # self.lsa = TruncatedSVD(
        #     n_components=10, random_state=42
        # )
        self.pipeline = Pipeline([
            ('tfidf', self.tfidf),
            # ('lsa', self.lsa),
            ('classifier', self.classifier),
        ])
      
    def embed(self, texts: list[str]) -> np.ndarray:
        """Convertit les textes en vecteurs d'embeddings TF-IDF."""
        check_is_fitted(self.pipeline)
        return self.tfidf.transform(texts).toarray()

    def fit(
        self,
        texts: list[str],
        labels: Sequence[int] | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        """Entraine le modèle sur les données fournies."""
        if sample_weight is not None:
            self.pipeline.fit(
                texts,
                labels,
                classifier__sample_weight=sample_weight,
            )
        else:
            self.pipeline.fit(texts, labels)
      
    def predict(self, texts: list[str]) -> np.ndarray:
        """Prédit les classes pour les textes donnés."""
        check_is_fitted(self.pipeline)
        return self.pipeline.predict(texts)
    
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Prédit les probabilités de chaque classe pour les textes donnés."""
        check_is_fitted(self.pipeline)
        return self.pipeline.predict_proba(texts)

    def score(self, texts: list[str], labels: Sequence[int] | np.ndarray) -> float:
        """Évalue le modèle sur les données fournies."""
        check_is_fitted(self.pipeline)
        return self.pipeline.score(texts, labels)
