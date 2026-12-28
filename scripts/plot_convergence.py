"""Compare la vitesse des trois optimiseurs sur 500 tweets."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from al_selftrain.data.loader import load_data
from al_selftrain.data.pool import Pool
from al_selftrain.model.tfidf_logreg import BaselineModel
from al_selftrain.schema.config import BaselineModelConfig, load_config
from al_selftrain.training.optim import (
    SoftmaxProblem,
    gradient_descent,
    lbfgs,
    nesterov,
)

STEPS = 600

data = load_data()
config = load_config("configs/baseline_tfidf_reg.json", BaselineModelConfig)
model = BaselineModel(config, data.train.texts)
train = data.train.subset(Pool.from_split(data.train, 500, 0, stratified=False).labeled)
model.fit(train.texts, train.labels)
problem = SoftmaxProblem(model.tfidf.transform(train.texts).toarray(), train.labels)

best = lbfgs(problem, 500)[0][-1]  # valeur minimale, prise comme référence
curves = {
    "Descente de gradient": gradient_descent(problem, STEPS),
    "Nesterov": nesterov(problem, STEPS),
    "L-BFGS": lbfgs(problem, STEPS)[0],
}
fig, ax = plt.subplots(figsize=(7, 3.6))
for (name, values), color in zip(
    curves.items(), ["#257de0", "#f47230", "#00b894"], strict=True
):
    gap = np.maximum(np.array(values) - best, 1e-9)
    ax.semilogy(gap, label=name, color=color, linewidth=2)
    reached = np.flatnonzero(gap < 1e-3)
    print(name, "| écart < 0,001 :", reached[0] if len(reached) else "jamais atteint")
ax.set_xlabel("Itération")
ax.set_ylabel("Écart au minimum f(W) − f*")
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
Path("results").mkdir(exist_ok=True)
fig.savefig("results/convergence.png", dpi=200)
