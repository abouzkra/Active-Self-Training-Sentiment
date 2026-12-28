"""Compare les deux annotations : accord, kappa et désaccords."""

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from al_selftrain.data.loader import load_data

train = load_data().train
both = pd.read_csv("annotation/adnan.csv").merge(
    pd.read_csv("annotation/achraf.csv"),
    on="position",
    suffixes=("_adnan", "_achraf"),
    validate="one_to_one",
)
both["dataset"] = train.labels[both["position"]]
both["text"] = [train.texts[i] for i in both["position"]]
a, b, gold = both["label_adnan"], both["label_achraf"], both["dataset"]

print(f"Tweets annotés par les deux : {len(both)}")
print(f"Accord : {100 * (a == b).mean():.1f} %")
print(f"Kappa Adnan / Achraf  : {cohen_kappa_score(a, b):.2f}")
print(f"Kappa Adnan / dataset : {cohen_kappa_score(a, gold):.2f}")
print(f"Kappa Achraf / dataset : {cohen_kappa_score(b, gold):.2f}")
print(confusion_matrix(a, b, labels=[0, 1, 2]))
both[a != b].to_csv("annotation/desaccords.csv", index=False)
