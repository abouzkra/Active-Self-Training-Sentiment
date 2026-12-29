"""Self-training à partir des tweets étiquetés au hasard."""

import argparse
from pathlib import Path

import numpy as np

from al_selftrain.analysis import error_persistence
from al_selftrain.data.loader import load_data
from al_selftrain.loop import append_row, finished_budgets
from al_selftrain.metrics import evaluate
from al_selftrain.model.tfidf_logreg import BaselineModel
from al_selftrain.schema.config import (
    BaselineModelConfig,
    CalibrationBiasConfig,
    DistilBertConfig,
    TrainingLoopConfig,
    load_config,
)
from al_selftrain.training.self_training import VARIANTS, self_train


def main() -> None:
    loop = load_config("configs/loop.json", TrainingLoopConfig)
    bias = load_config("configs/calibration_bias.json", CalibrationBiasConfig)
    pseudo = bias.pseudo_labeling
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tfidf", "distilbert"], default="tfidf")
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=loop.seeds)
    parser.add_argument("--budgets", nargs="+", type=int, default=loop.budgets)
    parser.add_argument("--pool-size", type=int, default=None)
    parser.add_argument("--orders", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    data = load_data()
    if args.model == "tfidf":
        config = load_config("configs/baseline_tfidf_reg.json", BaselineModelConfig)
        tfidf = BaselineModel(config, data.train.texts)
    else:
        from al_selftrain.model.distilbert import DistilBert  # import lent

        config = load_config("configs/distilbert_al_st.json", DistilBertConfig)

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "self_training.csv"
    for variant in args.variants:
        for seed in args.seeds:
            run = {"model": args.model, "variant": variant, "seed": seed}
            done = finished_budgets(path, run)
            order = np.load(args.orders / f"order_{args.model}_random_{seed}.npy")
            model = tfidf if args.model == "tfidf" else DistilBert(config, seed)
            for budget in args.budgets:
                if budget in done:
                    continue
                labeled = data.train.subset(order[:budget])
                rest = np.setdiff1d(np.arange(len(data.train)), order[:budget])
                if args.pool_size:
                    rng = np.random.default_rng([seed, budget])
                    rest = rng.choice(rest, args.pool_size, replace=False)
                pool = data.train.subset(rest)
                history = self_train(
                    model,
                    labeled,
                    pool.texts,
                    variant,
                    pseudo.rounds,
                    pseudo.loss_weight,
                    pseudo.confidence_threshold,
                )

                row = run | {"budget": budget}
                for name, split in (("val", data.validation), ("test", data.test)):
                    scores = evaluate(
                        split.labels, model.predict_proba(split.texts), bias.n_bins_ece
                    )
                    row |= {f"{name}_{k}": round(v, 2) for k, v in scores.items()}
                for t, step in enumerate(history, start=1):
                    correct = step["labels"] == pool.labels[step["chosen"]]
                    row[f"pseudo_count_{t}"] = len(correct)
                    row[f"pseudo_accuracy_{t}"] = (
                        round(100 * correct.mean(), 2) if len(correct) else ""
                    )
                row["persistence"] = round(error_persistence(history, pool.labels), 2)
                append_row(path, row)
                print(
                    f"{variant} | graine {seed} | {budget} | {row['test_macro_f1']} %"
                )


if __name__ == "__main__":
    main()
