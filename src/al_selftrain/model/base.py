"""Interface pour les modèles de classification."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Self

import numpy as np
from scipy.sparse import csr_matrix


class BaseModel(ABC):
    """Modèle de base pour les modèles de classification."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray | csr_matrix:
        """Convertit les textes en vecteurs d'embeddings.

        Arguments:
            texts: Liste des textes à convertir.

        Returns:
            Un vecteur par texte : tableau, ou matrice creuse pour TF-IDF.
        """

    @abstractmethod
    def fit(
        self,
        texts: list[str],
        labels: Sequence[int] | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        """Entraine le modèle depuis zéro sur les données fournies.

        Arguments:
            texts: Liste des textes à entrainer.
            labels: Liste des labels correspondants.
            sample_weight: Liste des poids des échantillons (optionnel).
        """

    @abstractmethod
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Prédit les probabilités de chaque classe pour les textes fournis.

        Arguments:
            texts: Liste des textes à prédire.

        Returns:
            np.ndarray: Probabilités, forme (n, 3), colonnes dans l'ordre 0, 1, 2.
        """
