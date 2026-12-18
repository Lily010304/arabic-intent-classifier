"""FastAPI service: POST a customer message, get the banking intent back."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .models import IntentClassifier, predict

MAX_CHARS = 500


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)


class Batch(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


class Candidate(BaseModel):
    intent: str
    confidence: float


class Result(BaseModel):
    intent: str
    confidence: float
    top: list[Candidate]


def _result(p) -> Result:
    return Result(
        intent=p.label,
        confidence=round(p.confidence, 4),
        top=[Candidate(intent=lbl, confidence=round(c, 4)) for lbl, c in p.top],
    )


def create_app(clf: IntentClassifier) -> FastAPI:
    app = FastAPI(title="Arabic banking intent classifier", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "intents": len(clf.labels)}

    @app.post("/predict", response_model=Result)
    def predict_one(message: Message) -> Result:
        return _result(predict(clf, [message.text])[0])

    @app.post("/predict/batch", response_model=list[Result])
    def predict_many(batch: Batch) -> list[Result]:
        from fastapi import HTTPException

        if any(not t.strip() or len(t) > MAX_CHARS for t in batch.texts):
            raise HTTPException(422, f"each text must be 1-{MAX_CHARS} characters")
        return [_result(p) for p in predict(clf, batch.texts)]

    return app
