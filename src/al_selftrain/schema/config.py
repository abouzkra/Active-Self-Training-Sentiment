"""Module pour l'implémentation des modèles de validation des configurations."""
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


class TFIDFConfig(BaseModel):
    """Configuration du modèle TF-IDF.

    Attributes:
        ngram_range: plage de n-grammes à utiliser pour le TF-IDF.
        max_features: nombre maximum sur le vocabulaire TF-IDF.
        min_df: fréquence minimale d'un mot pour qu'il soit inclus dans le
            vocabulaire.
        sublinear_tf: si True, utilise la transformation sublinéaire TF.
    """
    ngram_range: tuple[PositiveInt, PositiveInt]
    max_features: PositiveInt
    min_df: PositiveInt
    sublinear_tf: bool

    @model_validator
    def validate_ngram_range(
        cls, v: tuple[PositiveInt, PositiveInt]
    ) -> tuple[PositiveInt, PositiveInt]:
        if v[0] > v[1]:
            raise ValueError("ngram_range[0] doit être inférieur ou égal à ngram_range[1]")
        return v


SOLVER_PENALTY_MAP: dict[str, set[str | None]] = {
    "lbfgs": {"l2", None},
    "liblinear": {"l1", "l2"},
    "newton-cg": {"l2", None},
    "newton-cholesky": {"l2", None},
    "sag": {"l2", None},
    "saga": {"l1", "l2", "elasticnet", None},
}


class LogRegClassifierConfig(BaseModel):
    """Configuration du classifieur de régression logistique.

    Attributes:
        C: paramètre de régularisation.
        penalty: type de pénalité à utiliser pour l'optimisation
            (l2 par défaut).
        solver: solveur à utiliser pour l'optimisation.
        max_iter: nombre maximum d'itérations pour l'optimisation.
        class_weight: poids des classes pour l'optimisation.
    """
    C: PositiveFloat
    penalty: Literal["l1", "l2", "elasticnet", "none"]
    solver: Literal["lbfgs", "liblinear", "newton-cg", "newton-cholesky"]
    max_iter: PositiveInt
    class_weight: Literal["balanced", "none"]

    @model_validator(mode="after")
    def validate_solver_penalty(self) -> "LogRegClassifierConfig":
        supported = SOLVER_PENALTY_MAP[self.solver]
        if self.penalty not in supported:
            raise ValueError(
                f"Le solveur '{self.solver}' ne supporte pas penalty='{self.penalty}'. "
                f"Pénalités autorisées pour ce solveur : {supported}."
            )
        return self


class BaselineModelConfig(BaseModel):
    """Configuration du modèle de base TF-IDF + Régression logistique.

    
    Attributes:
        architecture: nom de l'architecture du modèle
            (TF-IDF + Régression logistique).
        tfidf: configuration du modèle TF-IDF.
        classifier: configuration du classifieur de régression logistique.
    """

    architecture: str
    tfidf: TFIDFConfig
    classifier: LogRegClassifierConfig


class DistilBertConfig(BaseModel):
    """Configuration du modèle DistilBERT.

    Attributes:
        architecture: nom de l'architecture.
        model_name: nom du modèle pré-entraîné à utiliser.
        max_length: longueur maximale des séquences d'entrée.
        batch_size: taille des lots d'entraînement.
        epochs: nombre d'époques d'entraînement.
        learning_rate: taux d'apprentissage.
        weight_decay: poids de la régularisation.
        warmup_ratio: ratio d'époques pour le warmup.
        dropout: taux de dropout.
    """

    architecture: str
    model_name: str
    max_length: PositiveInt
    batch_size: PositiveInt
    epochs: PositiveInt
    learning_rate: PositiveFloat
    weight_decay: PositiveFloat
    warmup_ratio: PositiveFloat
    dropout: PositiveFloat


class CalibrationConfig(BaseModel):
    """Configuration de la calibration.

    Attributes:
        method: méthode de calibration à utiliser.
        n_bins_ece: nombre de bins pour l'ECE.
        fit_on_validation: active l'ajustement de la calibration sur
            les données de validation.
    """
    method: Literal["temperature_scaling"]
    n_bins_ece: PositiveInt
    fit_on_validation: bool


class PseudoLabelingConfig(BaseModel):
    """Configuration du pseudo-labeling.

    Attributes:
        mode: mode de pseudo-labeling à utiliser.
        confidence_threshold: seuil de confiance pour le pseudo-labeling.
        max_pseudo_labels_per_round: nombre maximal de pseudo-labels à générer
            par round.
        loss_weight: poids de la loss pour le pseudo-labeling.
        re_label_each_round: active le relabeling à chaque round.
    """

    mode: Literal["hard", "soft"]
    confidence_threshold: PositiveFloat
    max_pseudo_labels_per_round: PositiveInt
    loss_weight: PositiveFloat
    re_label_each_round: bool


class CalibrationBiasConfig(BaseModel):
    """Configuration dédiée au biais de confirmation et de calibration.

    Attributes:
        enabled: active le biais de confirmation et de calibration.
        calibration: configuration de la calibration.
        pseudo_labeling: configuration du pseudo-labeling.
    """

    enabled: bool
    calibration: CalibrationConfig
    pseudo_labeling: PseudoLabelingConfig


class AcquisitionConfig(BaseModel):
    """Configuration de l'acquisition d'informations.

    Attributes:
        strategy: stratégie d'acquisition d'informations.
        alpha_uncertainty: coefficient de pondération de l'incertitude.
        distance_metric: métrique de distance utilisée pour la sélection
            des instances.
        pool_subsample_size: taille du sous-échantillon du pool d'instances.
        batch_mode: mode de batch pour la sélection des instances.
        epsilon_tie_break: epsilon pour traiter l'égalité entre les instances.
    """

    strategy: Literal["random", "entropy", "margin", "k_center", "hybrid"]
    alpha_uncertainty: PositiveFloat = Field(min=0.0, max=1.0)
    distance_metric: Literal["euclidean", "cosine", "manhattan", "minkowski"]
    pool_subsample_size: PositiveInt
    batch_mode: Literal["greedy", "top_k", "soft_sampling"]
    epsilon_tie_break: PositiveFloat


class TrainingLoopConfig(BaseModel):
    """Configuration de la boucle d'entraînement.

    Attributes:
        initial_labeled_size: taille initiale du jeu de données labelisé.
        query_batch_size: taille du batch pour les requêtes d'annotation.
        max_labeled_budget: budget maximal de labelisation.
        self_training_rounds_per_al_step: nombre de rounds de self-training
            par étape d'AL.
        reset_model_weights_each_step: active le réinitialisation des poids
            du modèle à chaque étape.
        seeds: liste des graines pour la reproductibilité.
        early_stopping_patience: patience pour l'arrêt anticipé.
    """

    initial_labeled_size: PositiveInt
    query_batch_size: PositiveInt
    max_labeled_budget: PositiveInt
    self_training_rounds_per_al_step: PositiveInt
    reset_model_weights_each_step: bool
    seeds: list[int]
    early_stopping_patience: PositiveInt
