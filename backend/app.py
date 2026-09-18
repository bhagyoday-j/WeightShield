"""
app.py - minimal test frontend for the WeightShield detector.

Serves a single-page UI (``static/index.html``) plus a tiny JSON API on top of
the exported model in ``backend/model/``:

    GET  /                     the web UI
    GET  /api/model-info       algorithm, threshold, CV metrics, feature list
    GET  /api/sample-rows      a few example rows from dataset.csv (clean + tampered)
    POST /api/predict-row      {"features": {<name>: <value>, ...}}  -> prediction
    POST /api/predict-dataset  {"n": 10, "shuffle": true}            -> batch prediction

Run::

    cd backend
    py -3 app.py                # http://127.0.0.1:5000

No build step, no external assets - the UI is one HTML file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
MODEL_DIR = HERE / "model"
DATASET_PATH = HERE.parent / "dataset_generator" / "dataset.csv"

import sys

sys.path.insert(0, str(MODEL_DIR))
from predict import load_metadata, load_model, predict_features  # noqa: E402

LOGGER = logging.getLogger("weightshield.frontend")

app = Flask(__name__, static_folder=None)

BUNDLE: Dict[str, Any] = load_model()
METADATA: Dict[str, Any] = load_metadata()
FEATURES: List[str] = list(BUNDLE["feature_columns"])
_DATASET: pd.DataFrame | None = None


def dataset() -> pd.DataFrame:
    """Lazy-load dataset.csv for the sample-row endpoints."""
    global _DATASET
    if _DATASET is None:
        if not DATASET_PATH.exists():
            raise FileNotFoundError(f"dataset not found at {DATASET_PATH}")
        _DATASET = pd.read_csv(DATASET_PATH)
    return _DATASET


@app.get("/")
def index() -> Any:
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/model-info")
def model_info() -> Any:
    return jsonify(
        {
            "algorithm": METADATA.get("algorithm"),
            "transform": METADATA.get("transform"),
            "threshold": METADATA.get("threshold"),
            "trained_at": METADATA.get("trained_at"),
            "version": METADATA.get("version"),
            "features": FEATURES,
            "cv": METADATA.get("cv", {}),
        }
    )


@app.get("/api/sample-rows")
def sample_rows() -> Any:
    """A handful of labelled example rows (mix of clean and tampered)."""
    frame = dataset()
    clean = frame[frame["label"] == 0].sample(n=min(3, (frame["label"] == 0).sum()), random_state=1)
    tampered = frame[frame["label"] == 1].sample(n=min(5, (frame["label"] == 1).sum()), random_state=1)
    rows = pd.concat([clean, tampered])
    return jsonify(
        [
            {
                "model_name": row["model_name"],
                "true_label": int(row["label"]),
                "features": {name: float(row[name]) for name in FEATURES},
            }
            for _, row in rows.iterrows()
        ]
    )


@app.post("/api/predict-row")
def predict_row() -> Any:
    """Score one feature dict; missing features are filled with 0.0."""
    payload = request.get_json(silent=True) or {}
    values = payload.get("features") or {}
    try:
        vector = [[float(values.get(name, 0.0)) for name in FEATURES]]
    except (TypeError, ValueError):
        return jsonify({"error": "all feature values must be numeric"}), 400
    result = predict_features(BUNDLE, vector)
    truth = payload.get("true_label")
    response = {
        "label": int(result["label"]),
        "label_name": result["label_name"],
        "probability": float(result["probability"]),
        "confidence": float(result["confidence"]),
        "threshold": float(result["threshold"]),
    }
    if truth is not None:
        response["correct"] = int(result["label"]) == int(truth)
    return jsonify(response)


@app.post("/api/predict-dataset")
def predict_dataset() -> Any:
    """Score ``n`` random dataset rows and compare against the stored labels."""
    payload = request.get_json(silent=True) or {}
    n = max(1, min(int(payload.get("n", 10)), 243))
    frame = dataset().sample(n=n, random_state=None)
    matrix = frame[FEATURES].astype(float).to_numpy()
    result = predict_features(BUNDLE, matrix)
    predictions = [int(v) for v in result["label"]]
    probabilities = [float(v) for v in result["probability"]]
    truths = frame["label"].astype(int).tolist()
    return jsonify(
        {
            "results": [
                {
                    "model_name": str(name),
                    "true_label": int(truth),
                    "predicted_label": int(pred),
                    "label_name": "tampered" if int(pred) == 1 else "clean",
                    "probability": prob,
                    "correct": int(pred) == int(truth),
                }
                for name, truth, pred, prob in zip(
                    frame["model_name"], truths, predictions, probabilities
                )
            ],
            "accuracy": float(sum(p == t for p, t in zip(predictions, truths)) / n),
        }
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("WeightShield test frontend -> http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
