"""Chargement et nettoyage des tweets TweetEval (sentiment)."""

import re

import kagglehub
import pandas as pd
from kagglehub import KaggleDatasetAdapter

from al_selftrain.schema.data import SentimentData, Split

DATASET = "thedevastator/tweeteval-a-multi-task-classification-benchmark"
UNICODE_CODE = re.compile(r"\\u([0-9a-fA-F]{4})")


def clean_text(text: str) -> str:
    """Décode les codes \\uXXXX et répare les guillemets."""
    text = UNICODE_CODE.sub(lambda m: chr(int(m[1], 16)), text)
    # Un emoji est écrit avec deux codes : cette ligne les réunit.
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    text = text.replace('\\"', '"')
    text = re.sub(r'"{2,}', '"', text)
    return " ".join(text.split())


def comparison_key(text: str) -> str:
    """Texte en minuscules, sans ponctuation, pour trouver les doublons."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def read_split(name: str) -> pd.DataFrame:
    """Lit un fichier du dataset et nettoie ses textes."""
    frame = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS, DATASET, f"sentiment_{name}.csv"
    )
    frame["text"] = frame["text"].map(clean_text)
    return frame


def remove_duplicates(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Retire du train les doublons et les tweets de la validation."""
    keys = train["text"].map(comparison_key)
    validation_keys = validation["text"].map(comparison_key)
    keep = ~keys.duplicated() & ~keys.isin(validation_keys)
    return train[keep]


def to_split(frame: pd.DataFrame) -> Split:
    """Convertit un tableau pandas en Split."""
    return Split(frame["text"].tolist(), frame["label"].to_numpy())


def load_data() -> SentimentData:
    """Charge les trois jeux, nettoyés et sans doublons dans le train."""
    train = read_split("train")
    validation = read_split("validation")
    test = read_split("test")
    train = remove_duplicates(train, validation)
    return SentimentData(to_split(train), to_split(validation), to_split(test))
