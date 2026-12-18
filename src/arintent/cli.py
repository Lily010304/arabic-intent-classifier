"""Command line: train, evaluate and serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data, evaluate
from .finetune import TrainConfig, fine_tune
from .models import TfidfClassifier, load_classifier, predict


def _train_baseline(args) -> int:
    train = data.load_split(args.data, data.TRAIN)
    clf = TfidfClassifier.train(train["text"].tolist(), train["label"].tolist())
    clf.save(args.out)
    print(f"saved TF-IDF baseline to {args.out}")
    return 0


def _train_bert(args) -> int:
    train = data.load_split(args.data, data.TRAIN)
    val = data.load_split(args.data, data.VAL)
    labels = data.label_list(train, val)
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                         learning_rate=args.lr, max_steps=args.max_steps)
    clf = fine_tune(train["text"].tolist(), train["label"].tolist(), labels, config,
                    val["text"].tolist(), val["label"].tolist())
    clf.save(args.out)
    print(f"saved fine-tuned model to {args.out}")
    return 0


def _evaluate(args) -> int:
    test_sets = data.load_test_sets(args.data)
    results = {}
    for name in args.models:
        results[name] = evaluate.evaluate_all(load_classifier(Path(args.models_dir) / name), test_sets)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    table = evaluate.markdown_table(results)
    (Path(args.out) / "results.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return 0


def _predict(args) -> int:
    clf = load_classifier(args.model)
    for text, p in zip(args.text, predict(clf, args.text)):
        print(f"{p.confidence:.2f}  {p.label}  <- {text}")
    return 0


def _serve(args) -> int:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(load_classifier(args.model)), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arintent")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train-baseline")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="models/tfidf")
    p.set_defaults(func=_train_baseline)

    p = sub.add_parser("train-bert")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="models/bert")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--max-steps", type=int, default=None)
    p.set_defaults(func=_train_bert)

    p = sub.add_parser("evaluate")
    p.add_argument("--data", default="data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--models", nargs="+", default=["tfidf", "bert"])
    p.add_argument("--out", default="results")
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("predict")
    p.add_argument("--model", default="models/bert")
    p.add_argument("text", nargs="+")
    p.set_defaults(func=_predict)

    p = sub.add_parser("serve")
    p.add_argument("--model", default="models/bert")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (data.DataError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
