"""Per-dialect evaluation: accuracy, macro F1 and the most confused intents."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .data import SEEN_DIALECTS
from .models import IntentClassifier


def evaluate_dialect(clf: IntentClassifier, df: pd.DataFrame, top_pairs: int = 5) -> dict:
    probs = clf.predict_proba(df["text"].tolist())
    pred = [clf.labels[i] for i in probs.argmax(1)]
    true = df["label"].tolist()
    wrong = Counter((t, p) for t, p in zip(true, pred) if t != p)
    return {
        "n": len(df),
        "accuracy": round(float(accuracy_score(true, pred)), 4),
        "macro_f1": round(float(f1_score(true, pred, average="macro", zero_division=0)), 4),
        "most_confused": [{"true": t, "predicted": p, "count": c}
                          for (t, p), c in wrong.most_common(top_pairs)],
    }


def evaluate_all(clf: IntentClassifier, test_sets: dict[str, pd.DataFrame]) -> dict:
    per = {dialect: evaluate_dialect(clf, df) for dialect, df in test_sets.items()}
    seen = [per[d]["accuracy"] for d in SEEN_DIALECTS if d in per]
    unseen = [v["accuracy"] for d, v in per.items() if d not in SEEN_DIALECTS]
    return {
        "per_dialect": per,
        "mean_accuracy_seen": round(float(np.mean(seen)), 4) if seen else None,
        "mean_accuracy_unseen": round(float(np.mean(unseen)), 4) if unseen else None,
    }


def markdown_table(results: dict[str, dict]) -> str:
    """``results`` maps a model name to the output of :func:`evaluate_all`."""
    dialects = list(next(iter(results.values()))["per_dialect"])
    lines = ["| Model | " + " | ".join(dialects) + " | seen mean | unseen mean |",
             "|---|" + "---|" * (len(dialects) + 2)]
    for name, res in results.items():
        cells = [f"{res['per_dialect'][d]['accuracy']:.3f}" for d in dialects]
        lines.append(
            f"| {name} | " + " | ".join(cells)
            + f" | {res['mean_accuracy_seen']:.3f} | {res['mean_accuracy_unseen']:.3f} |"
        )
    return "\n".join(lines)
