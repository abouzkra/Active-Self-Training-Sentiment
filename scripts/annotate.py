"""Annote 150 tweets dans le terminal, sans voir l'étiquette du dataset."""

import argparse
import csv
from pathlib import Path

import numpy as np

from al_selftrain.data.loader import load_data

KEYS = {"0", "1", "2"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, choices=["adnan", "achraf"])
    path = Path("annotation") / f"{parser.parse_args().name}.csv"
    path.parent.mkdir(exist_ok=True)

    train = load_data().train
    # Même graine pour les deux : les 150 tweets sont identiques.
    chosen = np.random.default_rng(2026).choice(len(train), 150, replace=False)
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as file:
            done = {int(row["position"]) for row in csv.DictReader(file)}
    else:
        path.write_text("position,label\n", encoding="utf-8")

    for number, position in enumerate(chosen, start=1):
        if position in done:
            continue
        print(f"\n[{number}/150] {train.texts[position]}")
        answer = ""
        while answer not in KEYS:
            answer = input("0 = négatif, 1 = neutre, 2 = positif : ").strip()
        with path.open("a", encoding="utf-8") as file:
            file.write(f"{position},{answer}\n")


if __name__ == "__main__":
    main()
