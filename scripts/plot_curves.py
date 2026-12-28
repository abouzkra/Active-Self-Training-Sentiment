"""Trace les courbes d'apprentissage : moyenne et écart-type des graines."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLES = {
    "random": ("Aléatoire", "#257de0"),
    "margin": ("Marge", "#f47230"),
    "entropy": ("Entropie", "#00b894"),
    "k_center": ("Diversité", "#f2a600"),
    "hybrid": ("Hybride", "#ee7fac"),
}

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="tfidf")
parser.add_argument("--folder", type=Path, default=Path("results"))
args = parser.parse_args()

runs = pd.read_csv(args.folder / "runs.csv")
runs = runs[runs["model"] == args.model]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, split, title in zip(axes, ["val", "test"], ["Validation", "Test"], strict=True):
    for name, (label, color) in STYLES.items():
        group = runs[runs["strategy"] == name].groupby("budget")[f"{split}_macro_f1"]
        mean, std = group.mean(), group.std()
        if mean.empty:
            continue
        ax.plot(mean.index, mean, color=color, label=label, linewidth=2)
        ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.12)
    ax.set_title(title)
    ax.set_xlabel("Nombre d'étiquettes")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Macro-F1 (%)")
axes[1].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(args.folder / f"courbes_{args.model}.png", dpi=200)
