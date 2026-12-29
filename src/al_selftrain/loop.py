"""Boucle d'active learning, avec reprise après une coupure."""

import csv
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from al_selftrain.acquisition.diversity import select_k_center
from al_selftrain.acquisition.hybrid import select_hybrid
from al_selftrain.acquisition.uncertainty import select_entropy, select_margin
from al_selftrain.data.pool import Pool
from al_selftrain.metrics import evaluate
from al_selftrain.model.base import BaseModel
from al_selftrain.schema.config import AcquisitionConfig
from al_selftrain.schema.data import SentimentData, Split

# Une stratégie reçoit (modèle, train, pool, nombre, hasard, réglages)
# et renvoie les positions des tweets à étiqueter.
Strategy = Callable[
    [BaseModel, Split, Pool, int, np.random.Generator, AcquisitionConfig], np.ndarray
]


def select_random(
    model: BaseModel,
    train: Split,
    pool: Pool,
    count: int,
    rng: np.random.Generator,
    config: AcquisitionConfig,
) -> np.ndarray:
    """Choisit des tweets au hasard : c'est la référence."""
    return rng.choice(pool.unlabeled, count, replace=False)


STRATEGIES: dict[str, Strategy] = {
    "random": select_random,
    "entropy": select_entropy,
    "margin": select_margin,
    "k_center": select_k_center,
    "hybrid": select_hybrid,
}


def finished_budgets(path: Path, run: dict) -> set[int]:
    """Budgets déjà écrits dans le CSV pour cette trajectoire."""
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as file:
        return {
            int(row["budget"])
            for row in csv.DictReader(file)
            if all(row[key] == str(value) for key, value in run.items())
        }


def append_row(path: Path, row: dict) -> None:
    """Ajoute une ligne au CSV, et l'en-tête si le fichier est nouveau."""
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_trajectory(
    model_name: str,
    model: BaseModel,
    strategy: str,
    data: SentimentData,
    budgets: list[int],
    seed: int,
    folder: Path,
    acquisition: AcquisitionConfig,
    bins: int = 15,
) -> None:
    """Entraîne à chaque budget et écrit une ligne par budget."""
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "runs.csv"
    order_path = folder / f"order_{model_name}_{strategy}_{seed}.npy"
    run = {"model": model_name, "strategy": strategy, "seed": seed}
    done = finished_budgets(csv_path, run)

    # order : positions étiquetées, dans l'ordre où elles ont été choisies.
    if done:
        order = np.load(order_path)
    else:
        # Tirage simple : équilibrer les classes demanderait de connaître les étiquettes.
        order = Pool.from_split(data.train, budgets[0], seed, stratified=False).labeled

    for step, budget in enumerate(budgets):
        if budget in done:
            continue
        start = time.perf_counter()
        labeled = order[:budget]
        train = data.train.subset(labeled)
        model.fit(train.texts, train.labels)
        row = run | {"budget": budget}
        for name, split in (("val", data.validation), ("test", data.test)):
            scores = evaluate(split.labels, model.predict_proba(split.texts), bins)
            row |= {f"{name}_{key}": round(v, 2) for key, v in scores.items()}

        if step + 1 < len(budgets):
            everything = np.arange(len(data.train))
            pool = Pool(
                total_size=len(data.train),
                labeled=labeled,
                unlabeled=np.setdiff1d(everything, labeled),
            )
            count = budgets[step + 1] - budget
            rng = np.random.default_rng([seed, budget])
            chosen = STRATEGIES[strategy](
                model, data.train, pool, count, rng, acquisition
            )
            pool.acquire(chosen)  # refuse un doublon ou un tweet hors du pool
            # Pool trie les positions ; order garde l'ordre des choix.
            order = np.concatenate([labeled, chosen])
        # L'ordre est écrit avant la ligne : une coupure ne perd qu'un budget.
        np.save(order_path, order)
        row["seconds"] = round(time.perf_counter() - start, 1)
        append_row(csv_path, row)
        print(f"{strategy} | graine {seed} | {budget} | {row['test_macro_f1']} %")
