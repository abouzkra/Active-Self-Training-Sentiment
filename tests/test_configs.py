from al_selftrain.model.tfidf_logreg import BaselineModel
from al_selftrain.schema import (
    AcquisitionConfig,
    BaselineModelConfig,
    CalibrationBiasConfig,
    DistilBertConfig,
    TrainingLoopConfig,
    load_config,
)


def test_configs() -> None:
    load_config("configs/acquisition.json", AcquisitionConfig)
    load_config("configs/baseline_tfidf_reg.json", BaselineModelConfig)
    load_config("configs/calibration_bias.json", CalibrationBiasConfig)
    load_config("configs/distilbert_al_st.json", DistilBertConfig)
    load_config("configs/loop.json", TrainingLoopConfig)

def test_baseline_model_init() -> None:
    config = load_config("configs/baseline_tfidf_reg.json", BaselineModelConfig)
    model = BaselineModel(config, ["test test"] * 4)
    assert model is not None

def test_distilbert_init() -> None:
    "Pas encore implémenté"