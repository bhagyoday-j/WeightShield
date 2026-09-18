"""
risk_engine.py
==============

Rule + model hybrid risk scoring for WeightShield.

Input : the 27 extracted weight-statistics features of one checkpoint.
Output: a JSON-serializable verdict::

    {
      "risk_score": 87.2,
      "risk_level": "HIGH",
      "prediction": "SUSPICIOUS",
      "top_reasons": [...]
    }

Risk levels
-----------

========== ====================
score     level
========== ====================
0 - 30    LOW
31 - 60   MEDIUM
61 - 80   HIGH
81 - 100  CRITICAL
========== ====================

How the score is composed
-------------------------

1. **Model probability (core signal).** The exported detector
   (``backend/model/weightshield_detector.pkl``) yields
   ``P(suspicious)`` from the 27 features; it contributes 80 % of the risk
   score (``0.80 * 100 * probability``). When the bundle is unavailable the
   engine falls back to the pure heuristic score.
2. **Heuristic detector terms (20 %).** Transparent, thresholded checks on
   the features that least-squares-free tampering leaves behind (LSB bit
   plane bias, decimal re-quantisation footprint, per-layer anomalies). Every
   triggered term raises the score by its weight; the terms are reported in
   ``top_reasons`` so every verdict is explainable.
3. **Escalation.** A heuristic score above ``HEURISTIC_CRITICAL_SCORE`` forces
   the level to at least HIGH (a checkpoint can trip several hard signatures
   even when the model probability is moderate).

CLI usage (single row by name, or a JSON feature dict)::

    python risk_engine.py --model-name resnet18_lsb
    python risk_engine.py --features '{"chi_square": 71.9, ...}'
    python risk_engine.py --demo          # score 3 dataset rows
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

try:  # running as a script (``python risk_engine.py``) / inside Colab
    from feature_extraction import FEATURE_COLUMNS
except ImportError:  # pragma: no cover - package style import
    from .feature_extraction import FEATURE_COLUMNS

LOGGER = logging.getLogger("weightshield.risk")

HERE = Path(__file__).resolve().parent
MODEL_BUNDLE_PATH = HERE.parent / "backend" / "model" / "weightshield_detector.pkl"
DATASET_PATH = HERE / "dataset.csv"

CLEAN_LABEL = 0
TAMPERED_LABEL = 1

#: Model probability weight in the final score (0..1); the remainder is the
#: heuristic contribution.
MODEL_WEIGHT = 0.80

#: Risk level bands (inclusive bounds).
RISK_LEVELS: Sequence[tuple[str, int, int]] = (
    ("LOW", 0, 30),
    ("MEDIUM", 31, 60),
    ("HIGH", 61, 80),
    ("CRITICAL", 81, 100),
)

#: A heuristic score above this escalates the level to at least HIGH.
HEURISTIC_CRITICAL_SCORE = 55.0

#: Human-readable phrasing of every heuristic term (mirrors the SHAP reason
#: labels of evaluate_models.py).
TERM_DESCRIPTIONS = {
    "lsb_one_ratio_bias": "Biased LSB one_ratio (bit plane no longer coin-flip)",
    "lsb_zero_ratio_bias": "Biased LSB zero_ratio (bit plane no longer coin-flip)",
    "lsb_entropy_anomaly": "Abnormal lsb_entropy (structured LSB plane)",
    "chi_square_elevated": "High chi_square (LSB plane deviates from uniform)",
    "pattern_score_elevated": "Repetitive LSB embedding pattern (pattern_score)",
    "unique_values_collapse": "Collapsed unique_values_ratio (decimal re-quantisation)",
    "precision_low_ratio_elevated": "Abnormal precision_low_ratio (weights on a coarse decimal grid)",
    "decimal_places_anomaly": "Abnormal min_decimal_places_median (weights rounded/truncated)",
    "decimal_pattern_elevated": "Abnormal decimal_pattern_score (structured decimal digits)",
    "suspicious_layers": "Elevated suspicious_layer_count (layer-localised LSB bias)",
    "precision_histogram_shift": "Abnormal precision_histogram entropy",
}

#: Heuristic terms: (name, feature, (low, high) trigger window, weight).
#: A term fires when the feature value falls inside the (inclusive) window;
#: windows are calibrated on the clean rows of the training dataset
#: (clean checkpoints sit far outside every window).
HEURISTIC_TERMS: Sequence[tuple[str, str, tuple[float, float], float]] = (
    # LSB bit-plane steganography signatures
    ("lsb_one_ratio_bias", "one_ratio", (0.0, 0.48), 14.0),
    ("lsb_one_ratio_bias", "one_ratio", (0.52, 1.0), 14.0),
    ("lsb_zero_ratio_bias", "zero_ratio", (0.0, 0.48), 10.0),
    ("lsb_zero_ratio_bias", "zero_ratio", (0.52, 1.0), 10.0),
    ("lsb_entropy_anomaly", "lsb_entropy", (0.0, 0.995), 12.0),
    ("chi_square_elevated", "chi_square", (5.0, float("inf")), 10.0),
    ("pattern_score_elevated", "pattern_score", (0.001, float("inf")), 12.0),
    # decimal re-quantisation / digit manipulation signatures
    ("unique_values_collapse", "unique_values_ratio", (0.0, 0.5), 14.0),
    ("precision_low_ratio_elevated", "precision_low_ratio", (0.01, float("inf")), 16.0),
    ("decimal_places_anomaly", "min_decimal_places_median", (0.0, 7.0), 16.0),
    ("decimal_pattern_elevated", "decimal_pattern_score", (1e-4, float("inf")), 14.0),
    ("precision_histogram_shift", "precision_histogram", (0.0, 0.9), 10.0),
    # per-layer anomalies
    ("suspicious_layers", "suspicious_layer_count", (1.0, float("inf")), 14.0),
)

#: Sparsity: clean checkpoints can be sparse (pruned models), so sparsity only
#: fires at extreme levels.
SPARSITY_TERM = ("sparsity", (0.5, float("inf")), 8.0)


# ---------------------------------------------------------------------------
# Model bundle
# ---------------------------------------------------------------------------
def load_bundle(path: Path | str = MODEL_BUNDLE_PATH) -> Optional[Dict[str, Any]]:
    """Load the exported detector bundle; ``None`` when it is missing."""
    import joblib

    path = Path(path)
    if not path.exists():
        LOGGER.warning(
            "model bundle not found at %s - using the heuristic score only "
            "(run evaluate_models.py --export first)", path
        )
        return None
    return joblib.load(path)


def model_probability(features: Dict[str, float], bundle: Optional[Dict[str, Any]]) -> Optional[float]:
    """P(suspicious) from the exported detector for one feature dict."""
    if bundle is None:
        return None
    vector = np.asarray([[float(features.get(column, 0.0)) for column in bundle["feature_columns"]]])
    probability = bundle["model"].predict_proba(vector)[0, 1]
    return float(probability)


# ---------------------------------------------------------------------------
# Heuristic score
# ---------------------------------------------------------------------------
def heuristic_terms(features: Dict[str, float]) -> List[Dict[str, Any]]:
    """Triggered heuristic terms with their contributions (explainable)."""
    triggered: List[Dict[str, Any]] = []
    for name, feature, (low, high), weight in HEURISTIC_TERMS:
        value = float(features.get(feature, 0.0))
        if low <= value <= high:
            triggered.append(
                {
                    "term": name,
                    "feature": feature,
                    "value": value,
                    "weight": weight,
                    "description": TERM_DESCRIPTIONS[name],
                }
            )
    sparsity_feature, (low, high), weight = SPARSITY_TERM
    value = float(features.get(sparsity_feature, 0.0))
    if low <= value <= high:
        triggered.append(
            {
                "term": "extreme_sparsity",
                "feature": sparsity_feature,
                "value": value,
                "weight": weight,
                "description": "Extreme sparsity (potential sparse-payload embedding)",
            }
        )
    return triggered


def heuristic_score(triggered: Sequence[Dict[str, Any]]) -> float:
    """Sum of the triggered term weights, capped at 100."""
    return float(min(100.0, sum(term["weight"] for term in triggered)))


def risk_level(score: float, heuristic: float) -> str:
    """Risk band of ``score`` with heuristic escalation to HIGH/CRITICAL."""
    level = next(name for name, low, high in RISK_LEVELS if low <= score <= high)
    if heuristic >= HEURISTIC_CRITICAL_SCORE and level in ("LOW", "MEDIUM"):
        level = "HIGH"
    return level


def risk_level_from_score(score: float) -> str:
    """Risk band without escalation (pure score mapping)."""
    return next(name for name, low, high in RISK_LEVELS if low <= score <= high)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def assess_risk(
    features: Dict[str, float],
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score one checkpoint's 27 features.

    Args:
        features: Mapping of the 27 feature names (``FEATURE_COLUMNS``) to
            values. Missing keys count as 0.0 (heuristic terms may fire on
            their default-window behaviour, so callers should pass complete
            vectors).
        bundle: Pre-loaded model bundle (see :func:`load_bundle`); ``None``
            loads the default bundle path lazily.

    Returns:
        The verdict dict with ``risk_score``, ``risk_level``, ``prediction``,
        ``top_reasons`` and debug details (model probability, heuristic
        components).
    """
    if bundle is None:
        bundle = load_bundle()

    probability = model_probability(features, bundle)
    triggered = heuristic_terms(features)
    heuristic = heuristic_score(triggered)

    if probability is not None:
        score = MODEL_WEIGHT * 100.0 * probability + (1.0 - MODEL_WEIGHT) * heuristic
    else:
        score = heuristic
    score = float(min(100.0, max(0.0, score)))

    level = risk_level(score, heuristic)
    prediction = (
        "SUSPICIOUS"
        if (probability is not None and probability >= float(bundle["threshold"]))
        or (probability is None and heuristic >= 30.0)
        or level in ("HIGH", "CRITICAL")
        else "CLEAN"
    )

    # reasons: heuristic terms first (transparent), then model confidence
    top_reasons: List[Dict[str, Any]] = [
        {
            "source": "heuristic",
            "reason": term["description"],
            "feature": term["feature"],
            "value": term["value"],
            "weight": term["weight"],
        }
        for term in sorted(triggered, key=lambda t: t["weight"], reverse=True)
    ]
    if probability is not None:
        confidence = 100.0 * probability
        if prediction == "SUSPICIOUS":
            top_reasons.insert(
                0,
                {
                    "source": "model",
                    "reason": f"Detector probability {probability:.3f} >= threshold "
                    f"{float(bundle['threshold']):.2f}",
                    "feature": None,
                    "value": probability,
                    "weight": round(MODEL_WEIGHT * confidence, 2),
                },
            )
        else:
            top_reasons.append(
                {
                    "source": "model",
                    "reason": f"Detector probability {probability:.3f} below threshold "
                    f"{float(bundle['threshold']):.2f}",
                    "feature": None,
                    "value": probability,
                    "weight": round(MODEL_WEIGHT * confidence, 2),
                }
            )

    return {
        "risk_score": round(score, 1),
        "risk_level": level,
        "prediction": prediction,
        "top_reasons": top_reasons[:6],
        "details": {
            "model_probability": None if probability is None else round(probability, 6),
            "model_weight": MODEL_WEIGHT if probability is not None else 0.0,
            "heuristic_score": round(heuristic, 1),
            "heuristic_weight": 0.0 if probability is None else 1.0 - MODEL_WEIGHT,
            "triggered_terms": [term["term"] for term in triggered],
        },
    }


def assess_dataframe(
    frame: pd.DataFrame,
    bundle: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Score every row of a frame that contains the feature columns."""
    if bundle is None:
        bundle = load_bundle()
    records = []
    for _, row in frame.iterrows():
        verdict = assess_risk({column: row[column] for column in FEATURE_COLUMNS}, bundle)
        records.append(
            {
                "model_name": row.get("model_name", ""),
                "label": row.get("label", None),
                **{key: verdict[key] for key in ("risk_score", "risk_level", "prediction")},
            }
        )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def dataset_row(name: str, dataset_path: Path | str = DATASET_PATH) -> Optional[Dict[str, float]]:
    """Feature dict of one ``model_name`` row of the dataset (for the CLI)."""
    frame = pd.read_csv(dataset_path)
    match = frame.loc[frame["model_name"] == name]
    if match.empty:
        return None
    return {column: float(match.iloc[0][column]) for column in FEATURE_COLUMNS}


def _print_verdict(name: str, verdict: Dict[str, Any]) -> None:
    print(f"\n{name}:")
    print(json.dumps(verdict, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WeightShield risk engine")
    parser.add_argument("--model-name", help="score one row of dataset.csv by model_name")
    parser.add_argument("--features", help="score a JSON dict of the 27 features")
    parser.add_argument("--demo", action="store_true", help="score three dataset rows")
    parser.add_argument("--dataset", default=str(DATASET_PATH), help="dataset CSV path")
    parser.add_argument("--bundle", default=str(MODEL_BUNDLE_PATH), help="model bundle path")
    args = parser.parse_args(argv)

    if not any((args.model_name, args.features, args.demo)):
        parser.error("one of --model-name, --features or --demo is required")

    bundle = load_bundle(args.bundle)

    if args.model_name:
        features = dataset_row(args.model_name, args.dataset)
        if features is None:
            print(f"model_name '{args.model_name}' not found in {args.dataset}", file=sys.stderr)
            return 1
        _print_verdict(args.model_name, assess_risk(features, bundle))
    if args.features:
        features = json.loads(args.features)
        _print_verdict("custom-features", assess_risk(features, bundle))
    if args.demo:
        frame = pd.read_csv(args.dataset)
        picks = ["resnet18"]  # clean baseline
        tampered = frame.loc[frame["label"] == TAMPERED_LABEL, "model_name"].head(2).tolist()
        for name in picks + tampered:
            features = dataset_row(name, args.dataset)
            if features is not None:
                _print_verdict(name, assess_risk(features, bundle))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
