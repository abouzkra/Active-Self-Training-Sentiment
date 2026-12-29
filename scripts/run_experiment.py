"""Lance des trajectoires d'active learning et affiche les moyennes."""

import argparse
from pathlib import Path

import pandas as pd

from al_selftrain.data.loader import load_data
from al_selftrain.loop import STRATEGIES, run_trajectory
from al_selftrain.model.tfidf_logreg import BaselineModel
from al_selftrain.schema.config import (
    AcquisitionConfig,
    BaselineModelConfig,
    CalibrationBiasConfig,
    DistilBertConfig,
    TrainingLoopConfig,
    load_config,
)


def main() -> None:
    loop = load_config("configs/loop.json", TrainingLoopConfig)
    acquisition = load_config("configs/acquisition.json", AcquisitionConfig)
    bias = load_config("configs/calibration_bias.json", CalibrationBiasConfig)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tfidf", "distilbert"], default="tfidf")
    parser.add_argument(
        "--strategies", nargs="+", default=["random"], choices=STRATEGIES
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=loop.seeds)
    parser.add_argument("--budgets", nargs="+", type=int, default=loop.budgets)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    data = load_data()
    if args.model == "tfidf":
        config = load_config("configs/baseline_tfidf_reg.json", BaselineModelConfig)
        tfidf = BaselineModel(config, data.train.texts)
    else:
        from al_selftrain.model.distilbert import DistilBert  # import lent

        config = load_config("configs/distilbert_al_st.json", DistilBertConfig)
    for strategy in args.strategies:
        for seed in args.seeds:
            model = tfidf if args.model == "tfidf" else DistilBert(config, seed)
            run_trajectory(
                args.model,
                model,
                strategy,
                data,
                args.budgets,
                seed,
                args.output,
                acquisition,
                bias.n_bins_ece,
            )

    runs = pd.read_csv(args.output / "runs.csv")
    runs = runs[runs["model"] == args.model]
    scores = runs.groupby(["strategy", "budget"])[["val_macro_f1", "test_macro_f1"]]
    print(scores.agg(["mean", "std"]).round(1).to_string())


if __name__ == "__main__":
    main()
