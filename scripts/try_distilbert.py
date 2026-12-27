"""Essai de DistilBERT sur 500 tweets (jalon J2)."""

import argparse
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from al_selftrain.data.loader import load_data

MODEL_NAME = "distilbert-base-uncased"
TRAIN_SIZE = 500
BATCH_SIZE = 16
MAX_LENGTH = 64
LEARNING_RATE = 2e-5
SEED = 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    steps = parser.parse_args().steps

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Appareil : {device}")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    data = load_data()
    chosen = rng.choice(len(data.train), TRAIN_SIZE, replace=False)
    train = data.train.subset(chosen)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    def encode(texts: list[str]):
        return tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

    # Entraînement : on mélange les tweets au début de chaque époque.
    start = time.perf_counter()
    model.train()
    step = 0
    while step < steps:
        order = rng.permutation(TRAIN_SIZE)
        for first in range(0, TRAIN_SIZE, BATCH_SIZE):
            batch = train.subset(order[first : first + BATCH_SIZE])
            labels = torch.tensor(batch.labels, device=device)
            loss = model(**encode(batch.texts), labels=labels).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"pas {step}/{steps} | perte {loss.item():.3f}")
            if step == steps:
                break
    print(f"Entraînement : {time.perf_counter() - start:.0f} s")

    # Évaluation sur la validation, jamais sur le test.
    model.eval()
    predictions = []
    with torch.no_grad():
        for first in range(0, len(data.validation), 64):
            texts = data.validation.texts[first : first + 64]
            logits = model(**encode(texts)).logits
            predictions.extend(logits.argmax(dim=1).tolist())

    score = f1_score(data.validation.labels, predictions, average="macro")
    print(f"Macro-F1 validation : {score * 100:.1f} %")


if __name__ == "__main__":
    main()