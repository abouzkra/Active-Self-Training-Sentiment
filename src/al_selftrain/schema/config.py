"""Module pour l'implémentation des modèles de validation des configurations."""
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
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
        lsa_components: nombre de dimensions gardées par la LSA.
    """
    ngram_range: tuple[PositiveInt, PositiveInt]
    max_features: PositiveInt
    min_df: PositiveInt
    sublinear_tf: bool
    lsa_components: PositiveInt
    stop_words: Literal["english"] | None = None

    @model_validator(mode="after")
    def validate_ngram_range(self) -> Self:
        if self.ngram_range[0] > self.ngram_range[1]:
            raise ValueError("ngram_range[0] doit être inférieur ou égal à ngram_range[1]")
        return self


SOLVER_L1_RATIO_MAP: dict[str, set[float]] = {
    "lbfgs": {0.0},
    "liblinear": {0.0, 1.0},
    "newton-cg": {0.0},
    "newton-cholesky": {0.0},
}

UNREGULARIZED_SOLVERS: set[str] = {
    "lbfgs",
    "newton-cg",
    "newton-cholesky",
}

class LogRegClassifierConfig(BaseModel):
    """Configuration du classifieur de régression logistique.

    Attributes:
        alpha: force de la régularisation (remplace C).
        l1_ratio: part de pénalité L1 (0 = L2 seule).
        solver: solveur à utiliser pour l'optimisation.
        max_iter: nombre maximum d'itérations pour l'optimisation.
        class_weight: poids des classes pour l'optimisation.
    """
    alpha: NonNegativeFloat
    l1_ratio: NonNegativeFloat = Field(ge=0.0, le=1.0)
    solver: Literal["lbfgs", "liblinear", "newton-cg", "newton-cholesky"]
    max_iter: PositiveInt
    class_weight: Literal["balanced"] | None = None

    @model_validator(mode="after")
    def validate_solver_penalty(self) -> Self:
        if self.alpha == 0.0:
            if self.solver not in UNREGULARIZED_SOLVERS:
                raise ValueError(
                    f"Le solveur '{self.solver}' ne supporte pas alpha=0.0 (sans régularisation)."
                )
            return self
        supported = SOLVER_L1_RATIO_MAP[self.solver]
        if self.l1_ratio not in supported:
            raise ValueError(
                f"Le solveur '{self.solver}' ne supporte pas l1_ratio='{self.l1_ratio}'. "
                f"Valeurs autorisées pour ce solveur : {supported}."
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
        min_steps: nombre minimal de pas, pour les petits budgets.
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
    min_steps: PositiveInt
    learning_rate: PositiveFloat
    weight_decay: PositiveFloat
    warmup_ratio: float = Field(ge=0.0, lt=1.0)
    dropout: float = Field(ge=0.0, lt=1.0)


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
    confidence_threshold: float = Field(gt=0., le=1.)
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
    alpha_uncertainty: float = Field(gt=0.0, lt=1.0)
    distance_metric: Literal["euclidean", "cosine", "manhattan", "minkowski"]
    pool_subsample_size: PositiveInt
    batch_mode: Literal["greedy", "top_k", "soft_sampling"]
    epsilon_tie_break: PositiveFloat


class TrainingLoopConfig(BaseModel):
    """Configuration de la boucle d'entraînement.

    Attributes:
        budgets: nombres d'étiquettes à tester, du plus petit au plus grand.
        self_training_rounds_per_al_step: nombre de rounds de self-training
            par étape d'AL.
        reset_model_weights_each_step: active le réinitialisation des poids
            du modèle à chaque étape.
        seeds: liste des graines pour la reproductibilité.
        early_stopping_patience: patience pour l'arrêt anticipé.
    """

    budgets: list[PositiveInt] = Field(min_length=1)
    self_training_rounds_per_al_step: PositiveInt
    reset_model_weights_each_step: bool
    seeds: list[int]
    early_stopping_patience: PositiveInt

    @model_validator(mode="after")
    def validate_budgets(self) -> Self:
        if self.budgets != sorted(set(self.budgets)):
            raise ValueError("Les budgets doivent être croissants, sans doublon.")
        return self


def load_config[T: BaseModel](path: str, schema: type[T]) -> T:
    """Charge une configuration à partir d'un fichier JSON.

    Arguments:
        path: chemin vers le fichier JSON.
        schema: type de la configuration à charger.

    Returns:
        T: La configuration chargée.
    """
    return schema.model_validate_json(
        Path(path).read_text(encoding="utf-8")
    )