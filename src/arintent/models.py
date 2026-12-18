"""Two intent classifiers behind one interface: TF-IDF + logistic regression, and AraBERT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .text import normalize

MAX_LENGTH = 64


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    top: list[tuple[str, float]]


class IntentClassifier(Protocol):
    labels: list[str]

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...


def to_predictions(labels: list[str], probs: np.ndarray, top_k: int = 3) -> list[Prediction]:
    out = []
    for row in probs:
        order = np.argsort(row)[::-1][:top_k]
        top = [(labels[i], float(row[i])) for i in order]
        out.append(Prediction(label=top[0][0], confidence=top[0][1], top=top))
    return out


def predict(clf: IntentClassifier, texts: list[str], top_k: int = 3) -> list[Prediction]:
    return to_predictions(clf.labels, clf.predict_proba(texts), top_k)


def _prepare(text: str) -> str:
    # Module-level (not a lambda) so the fitted pipeline can be pickled.
    return normalize(text, aggressive=True)


class TfidfClassifier:
    """Character n-gram baseline. Fast, and robust to spelling variation between dialects."""

    def __init__(self, pipeline: Pipeline, labels: list[str]):
        self.pipeline = pipeline
        self.labels = labels

    @classmethod
    def train(cls, texts: list[str], labels: list[str]) -> TfidfClassifier:
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        sublinear_tf=True,
                        min_df=2,
                        preprocessor=_prepare,
                    ),
                ),
                ("lr", LogisticRegression(alpha=1 / 20, max_iter=300)),
            ]
        )
        pipe.fit(texts, labels)
        return cls(pipe, list(pipe.named_steps["lr"].classes_))

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "labels": self.labels}, directory / "tfidf.joblib")

    @classmethod
    def load(cls, directory: str | Path) -> TfidfClassifier:
        blob = joblib.load(Path(directory) / "tfidf.joblib")
        return cls(blob["pipeline"], blob["labels"])


class BertClassifier:
    """A fine-tuned transformer encoder with a classification head."""

    def __init__(self, model, tokenizer, labels: list[str]):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.labels = labels

    @torch.inference_mode()
    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = [normalize(t) for t in texts[i : i + batch_size]]
            enc = self.tokenizer(
                batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
            )
            logits = self.model(**enc).logits
            chunks.append(torch.softmax(logits, dim=-1).numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, len(self.labels)))

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        (directory / "labels.json").write_text(
            json.dumps(self.labels, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> BertClassifier:
        directory = Path(directory)
        labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
        return cls(
            AutoModelForSequenceClassification.from_pretrained(directory),
            AutoTokenizer.from_pretrained(directory),
            labels,
        )


def load_classifier(directory: str | Path) -> IntentClassifier:
    directory = Path(directory)
    if (directory / "tfidf.joblib").exists():
        return TfidfClassifier.load(directory)
    if (directory / "labels.json").exists():
        return BertClassifier.load(directory)
    raise FileNotFoundError(f"No trained model found in {directory}")
