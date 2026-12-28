"""Affiche les écarts à l'aléatoire et le budget optimal."""

import argparse
from pathlib import Path

import pandas as pd

from al_selftrain.analysis import gaps_per_seed, optimal_budget

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="tfidf")
parser.add_argument("--folder", type=Path, default=Path("results"))
args = parser.parse_args()

runs = pd.read_csv(args.folder / "runs.csv")
runs = runs[runs["model"] == args.model]
for column in ("val_macro_f1", "test_macro_f1"):
    gaps = gaps_per_seed(runs, column)
    summary = pd.DataFrame(
        {"moyenne": gaps.mean(), "graines gagnées": gaps.gt(0).sum()}
    )
    print(f"\n{column} : aire de la stratégie moins aire de random")
    print(summary.round(2).to_string())

# Le budget se choisit sur la validation, jamais sur le test.
print("\nBudget optimal :")
for strategy, group in runs.groupby("strategy"):
    curve = group.groupby("budget")["val_macro_f1"].mean()
    print(f"  {strategy} : {optimal_budget(curve.index.values, curve.values)}")
