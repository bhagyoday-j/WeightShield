"""
predict.py - load the exported WeightShield detector and score checkpoints.

The model was trained by ``dataset_generator/train_best_model.py`` on the
27 weight-statistics features and exported to
``backend/model/weightshield_detector.pkl`` (joblib) with
``backend/model/model_metadata.json``.

Single checkpoint
-----------------

    from backend.model.predict import load_model, predict_state_dict
    bundle = load_model()
    result = predict_state_dict(bundle, model.state_dict())
    # {"label": 0|1, "confidence": float, "probability": float}

Raw feature vector (27 values in metadata['feature_columns'] order)
-------------------------------------------------------------------

    from backend.model.predict import load_model, predict_features
    result = predict_features(bundle, [[...27 floats...]])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Union

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "weightshield_detector.pkl"
METADATA_PATH = HERE / "model_metadata.json"

LABEL_NAMES = {0: "clean", 1: "tampered"}


def load_model(path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """Load the exported bundle (model + transform + threshold + features)."""
    import joblib

    path = Path(path) if path else MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"model not found at {path}. Run "
            "`python dataset_generator/train_best_model.py` first."
        )
    return joblib.load(path)


def load_metadata(path: Union[str, Path, None] = None) -> Dict[str, Any]:
    path = Path(path) if path else METADATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"metadata not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def apply_transform(x: np.ndarray, transform: str) -> np.ndarray:
    """Same transform the trainer applied (kept in sync with train_best_model.py)."""
    x = np.asarray(x, dtype=np.float64)
    if transform == "raw":
        return x
    if transform == "signed_log":
        return np.sign(x) * np.log1p(np.abs(x))
    raise ValueError(f"unknown transform '{transform}'")


def predict_features(
    bundle: Dict[str, Any],
    x: Union[np.ndarray, Sequence[Sequence[float]]],
) -> Dict[str, Any]:
    """Score raw 27-feature rows (order = ``bundle['feature_columns']``).

    Returns ``{"label", "label_name", "probability", "confidence", "threshold"}``;
    ``probability`` is P(tampered) per row (array input -> arrays).
    """
    features = bundle["feature_columns"]
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.shape[1] != len(features):
        raise ValueError(
            f"expected {len(features)} features in the order {list(features)}, "
            f"got {x.shape[1]}"
        )

    x_t = apply_transform(x, bundle["transform"])
    probability = bundle["model"].predict_proba(x_t)[:, 1]
    threshold = float(bundle["threshold"])
    labels = (probability >= threshold).astype(int)

    return {
        "label": labels if labels.size > 1 else int(labels[0]),
        "label_name": [LABEL_NAMES[int(v)] for v in labels] if labels.size > 1 else LABEL_NAMES[int(labels[0])],
        "probability": probability if probability.size > 1 else float(probability[0]),
        "confidence": (
            np.where(labels == 1, probability, 1.0 - probability)
            if probability.size > 1
            else float(max(probability[0], 1.0 - probability[0]))
        ),
        "threshold": threshold,
    }


def predict_state_dict(
    bundle: Dict[str, Any],
    state_dict: Mapping[str, "Any"],
    n_bins: int = 256,
    chunk_size: int = 4_000_000,
    max_elements: int = 5_000_000,
) -> Dict[str, Any]:
    """Extract the 27 features from a torch ``state_dict`` and score it.

    Requires ``torch`` + the ``dataset_generator`` package on ``sys.path``;
    the feature extraction is the exact code the dataset was built with.
    """
    try:  # dataset_generator on sys.path
        from feature_extraction import extract_features
    except ImportError:
        from dataset_generator.feature_extraction import extract_features

    features = extract_features(
        state_dict, n_bins=n_bins, chunk_size=chunk_size, max_elements=max_elements
    )
    vector = [[float(features[name]) for name in bundle["feature_columns"]]]
    result = predict_features(bundle, vector)
    result["features"] = {name: float(features[name]) for name in bundle["feature_columns"]}
    return result


def predict_file(
    bundle: Dict[str, Any],
    checkpoint_path: Union[str, Path],
    max_elements: int = 5_000_000,
) -> Dict[str, Any]:
    """Score a checkpoint *file* (``.pth``/``.bin`` or ``.safetensors``)."""
    path = Path(checkpoint_path)
    if path.suffix == ".safetensors":
        try:  # dataset_generator on sys.path
            from models.sources import _load_safetensors
        except ImportError:
            from dataset_generator.models.sources import _load_safetensors
        state_dict, _total = _load_safetensors([path], max_elements, block_elements=4_000_000)
        return predict_state_dict(bundle, state_dict, max_elements=max_elements)
    import torch

    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    return predict_state_dict(bundle, state_dict, max_elements=max_elements)
