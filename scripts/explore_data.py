"""Affiche les classes et trace la longueur des tweets."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from al_selftrain.data.loader import load_data
from al_selftrain.schema.data import LABEL_NAMES


def main() -> None:
    data = load_data()
    splits = {
        "train": data.train,
        "validation": data.validation,
        "test": data.test,
    }

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, split in splits.items():
        shares = np.bincount(split.labels, minlength=3) / len(split) * 100
        words = np.array([len(text.split()) for text in split.texts])
        classes = ", ".join(
            f"{label} {share:.1f} %"
            for label, share in zip(LABEL_NAMES, shares, strict=True)
        )
        print(f"{name} : {len(split)} tweets | {classes}")
        print(f"  mots par tweet : médiane {np.median(words):.0f}")
        ax.hist(words, bins=range(41), density=True, histtype="step", label=name)

    ax.set_xlabel("Nombre de mots par tweet")
    ax.set_ylabel("Part des tweets")
    ax.legend()
    fig.tight_layout()
    output = Path("results/longueur_tweets.png")
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"Figure enregistrée : {output}")


if __name__ == "__main__":
    main()
