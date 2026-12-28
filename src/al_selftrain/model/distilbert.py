"""DistilBERT avec une tête de classification à 3 classes."""

import math
from typing import Self

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from al_selftrain.model.base import BaseModel
from al_selftrain.schema.config import DistilBertConfig

PREDICT_BATCH_SIZE = 128


class DistilBert(BaseModel):
    """Repart des poids pré-entraînés à chaque appel de fit."""

    def __init__(self, config: DistilBertConfig, seed: int = 0) -> None:
        self.config = config
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = None

    def encode(self, texts: list[str]):
        """Transforme les textes en tenseurs, sur le bon appareil."""
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        ).to(self.device)

    def fit(
        self,
        texts: list[str],
        labels: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Self:
        config = self.config
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.model_name, num_labels=3, seq_classif_dropout=config.dropout
        ).to(self.device)
        if sample_weight is None:
            sample_weight = np.ones(len(texts))
        targets = torch.tensor(labels, dtype=torch.long, device=self.device)
        weights = torch.tensor(sample_weight, dtype=torch.float, device=self.device)

        batches = math.ceil(len(texts) / config.batch_size)
        steps = max(config.epochs * batches, config.min_steps)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(config.warmup_ratio * steps), steps
        )

        self.model.train()
        for step in range(steps):
            if step % batches == 0:
                order = rng.permutation(len(texts))
            first = step % batches * config.batch_size
            batch = order[first : first + config.batch_size]
            logits = self.model(**self.encode([texts[i] for i in batch])).logits
            losses = cross_entropy(logits, targets[batch], reduction="none")
            loss = (losses * weights[batch]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self._run(texts, lambda inputs: self.model(**inputs).logits.softmax(1))

    def embed(self, texts: list[str]) -> np.ndarray:
        # Vecteur du premier token, celui que lit la tête de classification.
        return self._run(
            texts,
            lambda inputs: self.model.distilbert(**inputs).last_hidden_state[:, 0],
        )

    @torch.no_grad()
    def _run(self, texts: list[str], compute) -> np.ndarray:
        """Applique compute par lots, sans dropout ni gradient."""
        if self.model is None:
            raise RuntimeError("Appeler fit avant de prédire.")
        self.model.eval()
        parts = [
            compute(self.encode(texts[i : i + PREDICT_BATCH_SIZE])).cpu().numpy()
            for i in range(0, len(texts), PREDICT_BATCH_SIZE)
        ]
        return np.concatenate(parts)
