"""Gestion des ensembles L (labellisé), U (non labellisé) et pseudo-labels."""

from dataclasses import dataclass, field

import numpy as np

from al_selftrain.schema import Split


@dataclass
class Pool:
    """Classe gestionnaire des ensembles d'indices L, U et pseudo-labels.

    Elle permet de gérer les ensembles de données labellisés, non labellisés
    et pseudo-labels en utilisant hard labeling sur in split.

    Attributes:
        total_size: Nombre total d'indices.
        labeled: Indices labellisés.
        unlabeled: Indices non labellisés.
        pseudo_indices: Indices de pseudo-labels.
        pseudo_labels: Labels de pseudo-labels.
    """

    total_size: int
    labeled: np.ndarray
    unlabeled: np.ndarray
    pseudo_indices: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    pseudo_labels: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )

    @classmethod
    def from_split(
        cls,
        split: Split,
        initial_size: int,
        seed: int,
        stratified: bool = True
    ) -> Pool:
        """Crée un pool à partir d'un split donné.

        Args:
            split: Le split à partir duquel créer le pool.
            initial_size: Taille initiale du pool.
            seed: Graine pour le générateur aléatoire.
            stratified: Si True, le pool est stratifié par classe.

        Returns:
            Pool: Le pool créé à partir du split.
        """
        n = len(split)
        if not (0 < initial_size < n):
            raise ValueError(f"initial_size ({initial_size}) doit être dans (0, {n}).")

        rng = np.random.default_rng(seed)
        if stratified:
            selected: list[np.ndarray] = []
            labels = split.labels
            classes = np.unique(labels)
            base_per_class = initial_size // len(classes)
            remainder = initial_size % len(classes)

            for i, c in enumerate(classes):
                c_idx = np.flatnonzero(labels == c)
                rng.shuffle(c_idx)
                k = base_per_class + (1 if i < remainder else 0)
                selected.append(c_idx[: min(k, len(c_idx))])

            labeled = np.concatenate(selected)
            rng.shuffle(labeled)
        else:
            perm = rng.permutation(n)
            labeled = perm[:initial_size]

        labeled = np.sort(labeled.astype(np.int64))
        mask = np.ones(n, dtype=bool)
        mask[labeled] = False
        unlabeled = np.flatnonzero(mask).astype(np.int64)
        return cls(
            total_size=n,
            labeled=labeled,
            unlabeled=unlabeled,
        )

    def acquire(self, newely_labeled: np.ndarray) -> None:
        """Déplace les indices nouvellement labellisés et met à jour unlabeled.

        Args:
            newely_labeled: Indices des données nouvellement labellisées.
        """
        newely_labeled = np.asarray(newely_labeled, dtype=np.int64)
        if newely_labeled.size == 0:
            return
        if not np.isin(newely_labeled, self.unlabeled).all():
            raise ValueError(
                "Certains indices acquis ne sont pas dans unlabeled_indices."
            )
        if np.unique(newely_labeled).size != newely_labeled.size:
            raise ValueError("Doublons détectés dans queried_indices.")

        self.labeled = np.sort(
            np.concatenate([self.labeled, newely_labeled])
        )
        keep_u = ~np.isin(self.unlabeled, newely_labeled)
        self.unlabeled = self.unlabeled[keep_u]
        self.clear_pseudo_labels()

    def set_hard_pseudo_labels(
        self,
        candidate_indices: np.ndarray,
        probs: np.ndarray,
        confidence_threshold: float,
        max_per_round: int,
    ) -> None:
        """Définit les pseudo-labels basés sur les probabilités et le seuil de confiance.

        Args:
            candidate_indices: Indices des candidats pseudo-labels.
            probs: Probabilités associées aux candidats.
            confidence_threshold: Seuil de confiance pour sélectionner les pseudo-labels.
            max_per_round: Nombre maximum de pseudo-labels à définir.
        """
        idx = np.asarray(candidate_indices, dtype=np.int64)
        if idx.size == 0 or max_per_round <= 0:
            self.clear_pseudo_labels()
            return
        if not np.isin(idx, self.unlabeled).all():
            raise ValueError(
                "Tous les candidats pseudo-labels doivent appartenir a U."
            )

        max_conf = probs.max(axis=1)
        pred_labels = probs.argmax(axis=1).astype(np.int64)

        mask = max_conf >= confidence_threshold
        idx = idx[mask]
        max_conf = max_conf[mask]
        pred_labels = pred_labels[mask]

        if idx.size == 0:
            self.clear_pseudo_labels()
            return

        order = np.argsort(-max_conf)[:max_per_round]
        self.pseudo_indices = idx[order]
        self.pseudo_labels = pred_labels[order]

    def clear_pseudo_labels(self) -> None:
        """Efface les pseudo-labels actuels."""
        self.pseudo_indices = np.empty(0, dtype=np.int64)
        self.pseudo_labels = np.empty(0, dtype=np.int64)

    def labeled_split(self, split: Split) -> Split:
        """Retourne un Split contenant les données labellisées."""
        return split.subset(self.labeled)

    def unlabeled_split(self, split: Split) -> Split:
        """Retourne un Split contenant les données non labellisées."""
        return split.subset(self.unlabeled)

    def training_arrays(
        self,
        split: Split,
        include_pseudo: bool = False,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Retourne les données d'entraînement.

        Args:
            split: le split à utiliser
            include_pseudo: si True, inclut les pseudo-labels

        Returns:
            tuple[list[str], np.ndarray, np.ndarray]: (
                list[str]: textes
                np.ndarray: étiquettes
                np.ndarray: si l'étiquette est pseudo-label
            )
        """
        base_split = split.subset(self.labeled)
        texts = list(base_split.texts)
        labels = base_split.labels.astype(np.int64)
        is_pseudo = np.zeros(len(base_split), dtype=bool)

        if include_pseudo:
            pseudo_split = split.subset(self.pseudo_indices)
            texts.extend(pseudo_split.texts)
            labels = np.concatenate(
                [labels, self.pseudo_labels.astype(np.int64)]
            )
            is_pseudo = np.concatenate(
                [is_pseudo, np.ones(len(self.pseudo_indices), dtype=bool)]
            )

        return texts, labels, is_pseudo
