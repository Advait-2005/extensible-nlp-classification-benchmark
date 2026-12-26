from pathlib import Path
import time
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.models.distilbert_clf import DistilBertClassifier
from src.models.tfidf_hybrid import TfidfHybridClassifier
from src.models.w2v_mlp import Word2VecMlpClassifier

MODELS_DIR = Path("artifacts/models")
app = FastAPI(title="Extensible NLP Classification API", version="1.0.0")
_LOADED_MODELS: dict = {}


def get_models() -> dict:
    if not _LOADED_MODELS:
        _LOADED_MODELS["tfidf_hybrid"] = TfidfHybridClassifier.load(MODELS_DIR)
        _LOADED_MODELS["w2v_mlp"] = Word2VecMlpClassifier.load(MODELS_DIR)
        _LOADED_MODELS["distilbert"] = DistilBertClassifier.load(MODELS_DIR)
    return _LOADED_MODELS


class HeadlineRequest(BaseModel):
    text: str = Field(..., min_length=2, examples=["Apple Unveils Next-Gen AI Chip for MacBook"])


@app.get("/health")
def health() -> dict:
    models = get_models()
    return {"status": "ok", "available_models": list(models.keys())}


@app.post("/predict")
def predict(req: HeadlineRequest, model: str = Query(default="distilbert")) -> dict:
    models = get_models()
    if model not in models:
        raise HTTPException(status_code=400, detail=f"Unknown model '{model}'. Choose from {list(models.keys())}")
    clf = models[model]
    t0 = time.perf_counter()
    probs = clf.predict_proba([req.text])[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    best_idx = int(probs.argmax())
    return {
        "model": model,
        "headline": req.text,
        "predicted_label": clf.labels[best_idx],
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(clf.labels, probs)},
        "latency_ms": latency_ms,
    }


@app.post("/compare")
def compare(req: HeadlineRequest) -> dict:
    models = get_models()
    return {
        "headline": req.text,
        "results": {name: predict(req, model=name) for name in models},
    }


if __name__ == "__main__":
    sample = HeadlineRequest(text="Senate Votes on Landmark Artificial Intelligence Regulation Bill")
    out = compare(sample)
    print("\n[FastAPI Smoke Test] Headline:", out["headline"])
    for name, res in out["results"].items():
        print(f"  {name:14s} -> {res['predicted_label']:13s} (conf: {res['confidence']:.4f} | {res['latency_ms']:.2f} ms)")
