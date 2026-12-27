"""Interface pour les modèles de classification."""
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class BaseModel(ABC):
    """Modèle de base pour les modèles de classification."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Convertit les textes en vecteurs d'embeddings.

        Arguments:
            texts: Liste des textes à convertir.

        Returns:
            np.ndarray: Tableau des vecteurs d'embeddings.
        """
    
    @abstractmethod
    def fit(
        self,
        texts: list[str],
        labels: Sequence[int] | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        """Entraine le modèle sur les données fournies.

        Arguments:
            texts: Liste des textes à entrainer.
            labels: Liste des labels correspondants.
            sample_weight: Liste des poids des échantillons (optionnel).
        """

    def predict_probs(self, texts: list[str]) -> np.ndarray:
        """Prédit les probabilités de chaque classe pour les textes fournis.

        Arguments:
            texts: Liste des textes à prédire.

        Returns:
            np.ndarray: Tableau des probabilités pour chaque classe.
        """
