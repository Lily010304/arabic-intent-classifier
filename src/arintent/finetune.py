"""Fine-tune a transformer for intent detection with a plain PyTorch loop (runs on CPU)."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .models import MAX_LENGTH, BertClassifier
from .text import normalize


@dataclass
class TrainConfig:
    base_model: str = "aubmindlab/bert-base-arabertv02"
    epochs: int = 2
    batch_size: int = 32
    learning_rate: float = 4e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 13
    max_steps: int | None = None  # for smoke tests


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(n: int, size: int, rng: random.Random):
    order = list(range(n))
    rng.shuffle(order)
    for i in range(0, n, size):
        yield order[i : i + size]


def _encode(tokenizer, texts: list[str]):
    return tokenizer(
        [normalize(t) for t in texts],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )


def fine_tune(
    train_texts: list[str],
    train_labels: list[str],
    labels: list[str],
    config: TrainConfig,
    val_texts: list[str] | None = None,
    val_labels: list[str] | None = None,
    model=None,
    tokenizer=None,
    log=print,
) -> BertClassifier:
    """Train and return a classifier. ``model``/``tokenizer`` can be passed in for tests."""
    set_seed(config.seed)
    label_to_id = {label: i for i, label in enumerate(labels)}
    if model is None:
        tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        model = AutoModelForSequenceClassification.from_pretrained(
            config.base_model,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id=label_to_id,
        )
    y = torch.tensor([label_to_id[label] for label in train_labels])
    steps_per_epoch = -(-len(train_texts) // config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    if config.max_steps:
        total_steps = min(total_steps, config.max_steps)

    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * config.warmup_ratio), total_steps
    )
    rng = random.Random(config.seed)
    step, started = 0, time.time()
    for epoch in range(config.epochs):
        model.train()
        for idx in _batches(len(train_texts), config.batch_size, rng):
            enc = _encode(tokenizer, [train_texts[i] for i in idx])
            loss = model(**enc, labels=y[idx]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % 25 == 0 or step == total_steps:
                elapsed = time.time() - started
                log(f"epoch {epoch + 1} step {step}/{total_steps} loss {loss.item():.4f} "
                    f"elapsed {elapsed / 60:.1f} min")
            if step >= total_steps:
                break
        if val_texts is not None:
            clf = BertClassifier(model, tokenizer, labels)
            probs = clf.predict_proba(val_texts)
            acc = float(np.mean([labels[i] for i in probs.argmax(1)] == np.array(val_labels)))
            log(f"epoch {epoch + 1} validation accuracy {acc:.4f}")
        if step >= total_steps:
            break
    return BertClassifier(model, tokenizer, labels)
