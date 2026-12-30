# Active learning et self-training économe en données

Classer des tweets en négatif, neutre ou positif avec peu d'étiquettes.

Le projet compare cinq façons de choisir les tweets à étiqueter (active learning) et quatre variantes de self-training. Il utilise deux modèles : TF-IDF + régression logistique, et DistilBERT.

Il répond à trois questions :

1. Quelle stratégie d'acquisition est la plus efficace ?
2. Comment éviter le biais de confirmation du self-training ?
3. Combien d'étiquettes faut-il ?

## Installation

Il faut Python 3.14 et [uv](https://docs.astral.sh/uv/). Les données [TweetEval](https://www.kaggle.com/datasets/thedevastator/tweeteval-a-multi-task-classification-benchmark) sont téléchargées depuis Kaggle au premier lancement.

```shell
uv sync
uv run pytest
```

## Refaire les expériences

Les résultats ne sont pas dans le dépôt : ces commandes les créent dans `results/`. Une expérience interrompue reprend où elle s'est arrêtée.

### TF-IDF (sur CPU)

```shell
uv run python scripts/run_experiment.py --strategies random entropy margin k_center hybrid --output results/tfidf
uv run python scripts/run_self_training.py --orders results/tfidf --output results/tfidf
```

### DistilBERT (sur GPU)

La première commande prend environ 37 minutes sur un GPU T4 de Colab.

```shell
uv run python scripts/run_experiment.py --model distilbert --strategies random margin --seeds 0 1 2 --budgets 100 500 1000 2000 5000 --output results/distilbert
uv run python scripts/run_self_training.py --model distilbert --variants balanced_topk --seeds 0 1 2 --budgets 100 500 2000 --pool-size 5000 --orders results/distilbert --output results/distilbert
```

### Tableaux et figures

```shell
uv run python scripts/analyze.py --folder results/tfidf
uv run python scripts/plot_curves.py --folder results/tfidf
uv run python scripts/plot_bias.py --folder results/tfidf
```

Pour DistilBERT, ajouter `--model distilbert` et utiliser `--folder results/distilbert`.

## Résultats

Les scores sont des macro-F1, en %. TF-IDF : moyenne de 5 graines. DistilBERT : moyenne de 3 graines.

### Le modèle compte plus que le choix des tweets

Tirage aléatoire, score sur le test :

| Étiquettes | 100 | 500 | 1 000 | 2 000 | 5 000 |
|---|---|---|---|---|---|
| TF-IDF | 35,4 | 42,3 | 46,0 | 49,0 | 53,0 |
| DistilBERT | 50,9 | 62,3 | 64,2 | 66,1 | 66,3 |

### 1. Aucune stratégie ne bat clairement le hasard

Écart moyen avec le tirage aléatoire sur toute la courbe, en points, et intervalle de confiance à 95 %. Si l'intervalle contient 0, on ne peut pas conclure.

| Modèle | Stratégie | Validation | Test |
|---|---|---|---|
| TF-IDF | Entropie | −0,32 [−1,76 ; 1,13] | −1,50 [−2,98 ; −0,01] |
| TF-IDF | Marge | +0,07 [−0,50 ; 0,65] | +0,04 [−0,88 ; 0,96] |
| TF-IDF | Diversité | −0,49 [−1,79 ; 0,81] | +0,80 [−1,26 ; 2,87] |
| TF-IDF | Hybride | +0,26 [−0,60 ; 1,11] | +0,82 [−0,73 ; 2,37] |
| DistilBERT | Marge | −0,47 [−0,76 ; −0,18] | +0,36 [−2,21 ; 2,93] |

### 2. Filtrer aide, mais ne supprime pas le biais de confirmation

Pseudo-étiquettes au troisième tour, avec 2 000 étiquettes de départ. La dernière colonne donne la part des erreurs du premier tour encore présentes.

| Modèle | Variante | Gardées | Justes | Erreurs persistantes |
|---|---|---|---|---|
| TF-IDF | Naïf (toutes) | 43 491 | 53,9 % | 86 % |
| TF-IDF | Seuil de confiance 0,8 | 277 | 92,4 % | 100 % |
| TF-IDF | Top-k global | 2 001 | 80,2 % | 100 % |
| TF-IDF | Top-k équilibré par classe | 2 001 | 71,5 % | 100 % |
| DistilBERT | Top-k équilibré par classe | 2 001 | 78,0 % | 100 % |

Sur la validation, les quatre variantes font baisser le score de TF-IDF de 0,3 à 2,1 points en moyenne. Pour DistilBERT, l'effet n'est pas clair.

### 3. Environ 3 000 étiquettes pour TF-IDF, 2 000 pour DistilBERT

Budgets obtenus avec le tirage aléatoire. Règle : s'arrêter quand 500 étiquettes de plus rapportent moins de 1 point sur la validation.

### Limites

- Un seul jeu de données, en anglais.
- DistilBERT : 3 graines et 2 stratégies seulement.
- Le test contient 32,3 % de tweets négatifs, contre 15,6 % dans la validation.

## Annotation

Nous avons annoté séparément les mêmes 150 tweets, tirés au hasard dans le train. Nous sommes d'accord sur 75,3 % des tweets, avec un kappa de Cohen de 0,59. Le désaccord le plus fréquent est entre neutre et positif.

```shell
uv run python scripts/compare_annotations.py
```

## Organisation du dépôt

- `src/al_selftrain` : données, modèles, stratégies, self-training et analyse
- `scripts` : expériences, figures et annotation
- `configs` : réglages
- `annotation` : étiquettes des deux annotateurs
- `notebooks` : premier essai de TF-IDF
- `tests` : tests unitaires

## Auteurs

Achraf Kenni et Adnan Bouzkraoui. Projet de master, sujet 7.

Code sous licence [MIT](LICENSE).
