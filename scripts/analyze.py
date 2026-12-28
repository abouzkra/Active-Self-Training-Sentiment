"""Affiche les écarts à l'aléatoire et le budget optimal."""

import argparse
from pathlib import Path

import pandas as pd

from al_selftrain.analysis import confidence_interval, gaps_per_seed, optimal_budget

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="tfidf")
parser.add_argument("--folder", type=Path, default=Path("results"))
args = parser.parse_args()

runs = pd.read_csv(args.folder / "runs.csv")
runs = runs[runs["model"] == args.model]


def show_gaps(table: pd.DataFrame, title: str) -> None:
    """Affiche l'écart moyen à random et son intervalle à 95 %."""
    for column in ("val_macro_f1", "test_macro_f1"):
        summary = confidence_interval(gaps_per_seed(table, column))
        print(f"\n{title}, {column} : aire moins aire de random")
        print(summary.round(2).to_string())


show_gaps(runs, "Active learning")

path = args.folder / "self_training.csv"
if path.exists():
    # Chaque variante part des tweets de random : même budget, même graine.
    variants = pd.read_csv(path).rename(columns={"variant": "strategy"})
    variants = variants[variants["model"] == args.model]
    keys = variants[["seed", "budget"]].drop_duplicates()
    reference = runs[runs["strategy"] == "random"].merge(keys, on=["seed", "budget"])
    show_gaps(pd.concat([reference, variants]), "Self-training")

# Le budget se choisit sur la validation, jamais sur le test.
print("\nBudget optimal :")
for strategy, group in runs.groupby("strategy"):
    curve = group.groupby("budget")["val_macro_f1"].mean()
    print(f"  {strategy} : {optimal_budget(curve.index.values, curve.values)}")
