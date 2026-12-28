"""Trace l'exactitude des pseudo-étiquettes et la persistance des erreurs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLES = {
    "naive": ("Naïf", "#257de0"),
    "threshold": ("Seuil 0,8", "#f47230"),
    "global_topk": ("Top-k global", "#00b894"),
    "balanced_topk": ("Top-k équilibré", "#f2a600"),
}
PANELS = {
    "pseudo_accuracy_3": "Pseudo-étiquettes justes au tour 3 (%)",
    "persistence": "Erreurs du tour 1 encore là au tour 3 (%)",
}

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="tfidf")
parser.add_argument("--folder", type=Path, default=Path("results"))
args = parser.parse_args()

runs = pd.read_csv(args.folder / "self_training.csv")
runs = runs[runs["model"] == args.model]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (column, title) in zip(axes, PANELS.items(), strict=True):
    for name, (label, color) in STYLES.items():
        mean = runs[runs["variant"] == name].groupby("budget")[column].mean()
        if mean.empty:
            continue
        ax.plot(mean.index, mean, color=color, label=label, linewidth=2, marker="o")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Nombre d'étiquettes")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, ncols=2, loc="lower right")
fig.tight_layout()
fig.savefig(args.folder / f"biais_{args.model}.png", dpi=200)
