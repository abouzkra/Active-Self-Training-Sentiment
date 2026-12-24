"""Structures pour les données de sentiment."""

from dataclasses import dataclass, field

import numpy as np

# La position donne l'étiquette : 0 = négatif, 1 = neutre, 2 = positif.
LABEL_NAMES = ("négatif", "neutre", "positif")


@dataclass(frozen=True)
class Split:
    """Un jeu de tweets avec leurs étiquettes."""

    texts: list[str]
    labels: np.ndarray
    # Cache la longueur pour éviter de recalculer à chaque fois.
    _len: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Initialise la longueur du Split."""
        if len(self.texts) != len(self.labels):
            raise ValueError("Il faut une étiquette par texte.")
        object.__setattr__(self, "_len", len(self.texts))

    def __len__(self) -> int:
        """Retourne la longueur du Split."""
        return self._len

    def subset(self, indices: np.ndarray) -> Split:
        """Garde seulement les tweets aux positions données.

        Args:
            indices: Les indices des tweets à garder.

        Returns:
            Split: Le Split avec les tweets sélectionnés.
        """
        return Split(
            [self.texts[i] for i in indices], self.labels[indices]
        )


@dataclass(frozen=True)
class SentimentData:
    """Les trois jeux du projet."""

    train: Split
    validation: Split
    test: Split
