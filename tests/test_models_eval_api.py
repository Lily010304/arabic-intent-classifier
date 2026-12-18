import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from arintent import evaluate
from arintent.api import create_app
from arintent.finetune import TrainConfig, fine_tune
from arintent.models import BertClassifier, TfidfClassifier, load_classifier, predict


@pytest.fixture
def tfidf(small_frame):
    return TfidfClassifier.train(small_frame["text"].tolist(), small_frame["label"].tolist())


def test_tfidf_learns_the_toy_intents(tfidf, small_frame):
    preds = predict(tfidf, ["ضاعت بطاقتي", "كم سعر الصرف"])
    assert [p.label for p in preds] == ["فقدان البطاقة", "سعر الصرف"]
    assert all(0 < p.confidence <= 1 for p in preds)
    assert len(preds[0].top) == 3


def test_tfidf_save_load_roundtrip(tfidf, tmp_path):
    tfidf.save(tmp_path)
    loaded = load_classifier(tmp_path)
    texts = ["وين بطاقتي"]
    assert np.allclose(tfidf.predict_proba(texts), loaded.predict_proba(texts))


def test_load_classifier_without_model_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_classifier(tmp_path)


def test_evaluate_reports_seen_and_unseen(tfidf, small_frame):
    sets = {"msa": small_frame, "palestinian": small_frame, "saudi": small_frame.iloc[:6]}
    res = evaluate.evaluate_all(tfidf, sets)
    assert res["per_dialect"]["msa"]["accuracy"] == 1.0
    assert res["per_dialect"]["saudi"]["n"] == 6
    assert res["mean_accuracy_seen"] == 1.0
    assert res["mean_accuracy_unseen"] is not None
    assert "| tfidf |" in evaluate.markdown_table({"tfidf": res})


def test_evaluate_lists_most_confused_pairs(small_frame):
    class AlwaysFirst:
        labels = sorted(set(small_frame["label"]))

        def predict_proba(self, texts):
            out = np.zeros((len(texts), len(self.labels)))
            out[:, 0] = 1
            return out

    res = evaluate.evaluate_dialect(AlwaysFirst(), small_frame)
    assert res["accuracy"] == pytest.approx(1 / 3, abs=0.01)
    assert res["most_confused"][0]["predicted"] == AlwaysFirst.labels[0]


@pytest.fixture
def client(tfidf):
    return TestClient(create_app(tfidf))


def test_api_health(client):
    assert client.get("/health").json() == {"status": "ok", "intents": 3}


def test_api_predict(client):
    r = client.post("/predict", json={"text": "فقدت بطاقتي"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "فقدان البطاقة"
    assert len(body["top"]) == 3


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "x" * 501}, {}, {"text": 5}])
def test_api_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_api_batch_validates_each_text(client):
    assert client.post("/predict/batch", json={"texts": ["وين بطاقتي", "  "]}).status_code == 422
    ok = client.post("/predict/batch", json={"texts": ["وين بطاقتي", "سعر الصرف"]})
    assert [r["intent"] for r in ok.json()] == ["وصول البطاقة", "سعر الصرف"]


def _tiny_bert(tmp_path, small_frame, labels):
    chars = sorted({c for t in small_frame["text"] for c in t} | {" "})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizer(str(vocab_file))
    config = BertConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=2, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
                        num_attention_heads=4, intermediate_size=128, num_labels=len(labels))
    return BertForSequenceClassification(config), tok


def test_fine_tune_reduces_loss_and_roundtrips(tmp_path, small_frame):
    labels = sorted(set(small_frame["label"]))
    model, tok = _tiny_bert(tmp_path, small_frame, labels)
    torch.manual_seed(0)
    logs = []
    clf = fine_tune(small_frame["text"].tolist(), small_frame["label"].tolist(), labels,
                    TrainConfig(epochs=120, batch_size=12, learning_rate=3e-3),
                    small_frame["text"].tolist(), small_frame["label"].tolist(),
                    model=model, tokenizer=tok, log=logs.append)
    assert any("validation accuracy" in line for line in logs)
    probs = clf.predict_proba(small_frame["text"].tolist())
    assert probs.shape == (len(small_frame), 3)
    assert np.allclose(probs.sum(1), 1, atol=1e-5)
    acc = np.mean([labels[i] for i in probs.argmax(1)] == small_frame["label"].to_numpy())
    assert acc > 0.9
    clf.save(tmp_path / "out")
    loaded = load_classifier(tmp_path / "out")
    assert isinstance(loaded, BertClassifier)
    assert np.allclose(probs, loaded.predict_proba(small_frame["text"].tolist()), atol=1e-5)
