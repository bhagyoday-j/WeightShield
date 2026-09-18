"""
train_models.py
===============

Train/test example for the WeightShield dataset.

Two detectors are trained on the weight statistics
(``mean, std, min, max, entropy, skewness, kurtosis``):

* **Random Forest** - supervised binary classifier (``0`` = clean,
  ``1`` = tampered);
* **Isolation Forest** - unsupervised anomaly detector, fitted *without* the
  labels and evaluated as an anomaly score (the realistic scenario when no
  labelled tampered models are available).

For both, accuracy, precision, recall and F1 score are printed, together with a
confusion matrix, a per-attack detection-rate breakdown and the Random Forest
feature importances.

Two feature spaces are evaluated (``--feature-space``):

``raw``
    The seven statistics exactly as they are stored in ``dataset.csv``. Because
    the statistics of different architectures differ by orders of magnitude,
    this space is dominated by *which* architecture a row belongs to, not by
    whether its weights were modified - a useful, honest baseline.

``relative``
    The deviation of every statistic from the clean baseline of the **same
    architecture** (``x - x_clean``), i.e. the realistic weight-integrity
    setting: you hold the original published checkpoint and want to know whether
    the copy in front of you was modified. This cancels the architecture
    fingerprint and makes even the sub-precision LSB edits visible.

Usage::

    python train_models.py
    python train_models.py --dataset dataset.csv --test-size 0.3
    python train_models.py --feature-space raw     # only the plain baseline
    python train_models.py --contamination 0.2     # expected tamper rate
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

try:  # running as a script / inside Colab
    from feature_extraction import FEATURE_COLUMNS
except ImportError:  # pragma: no cover - package style import
    from .feature_extraction import FEATURE_COLUMNS

LOGGER = logging.getLogger("weightshield.train")

HERE = Path(__file__).resolve().parent

LABEL_COLUMN = "label"
CLEAN_LABEL = 0
TAMPERED_LABEL = 1

#: Feature spaces that can be evaluated.
FEATURE_SPACES = ("raw", "relative")

#: Fallback attack keys, used when the metadata file is unavailable.
DEFAULT_ATTACK_KEYS = (
    "noise_small",
    "noise_medium",
    "noise_large",
    "noise_large_5pct",
    "lsb",
    "final_layer",
    "quantize_3dp",
    "quantize_6dp",
)


# ---------------------------------------------------------------------------
# Data loading and feature preparation
# ---------------------------------------------------------------------------
def load_dataset(path: Path | str) -> pd.DataFrame:
    """Load and validate ``dataset.csv``.

    Raises:
        FileNotFoundError: if the dataset does not exist yet.
        ValueError: if the dataset does not match the expected schema.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"dataset not found at {path}. Run `python dataset_builder.py` first."
        )
    frame = pd.read_csv(path)
    required = [*FEATURE_COLUMNS, LABEL_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing the columns: {missing}")
    if frame.empty:
        raise ValueError(f"{path} contains no rows")
    if frame[list(FEATURE_COLUMNS)].isna().any().any():
        raise ValueError("dataset contains NaN feature values")
    return frame


def derive_base_models(
    frame: pd.DataFrame, metadata_path: Optional[Path | str] = None
) -> pd.Series:
    """Map every row to the architecture it was derived from.

    ``artifacts/dataset_metadata.csv`` is authoritative when available; as a
    fallback the known attack suffix (``resnet18_lsb`` -> ``resnet18``) is
    stripped from ``model_name``.
    """
    if metadata_path is not None:
        metadata_file = Path(metadata_path)
        if metadata_file.exists():
            metadata = pd.read_csv(metadata_file)
            if {"model_name", "base_model"} <= set(metadata.columns):
                lookup = dict(zip(metadata["model_name"], metadata["base_model"]))
                mapped = frame["model_name"].map(lookup)
                if mapped.notna().all():
                    return mapped.astype(str)

    attack_keys = list(DEFAULT_ATTACK_KEYS)
    try:  # richer source of truth when the package is importable
        from attacks.attacks import ATTACK_INDEX

        attack_keys = list(ATTACK_INDEX)
    except ImportError:  # pragma: no cover
        pass

    attack_keys.sort(key=len, reverse=True)  # longest suffix first
    base = frame["model_name"].astype(str).copy()
    for key in attack_keys:
        suffix = f"_{key}"
        base = base.where(~base.str.endswith(suffix), base.str[: -len(suffix)])
    return base


def baseline_references(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean reference features per architecture (the published checkpoint).

    Raises:
        ValueError: if the dataset holds no clean row at all.
    """
    clean = frame.loc[frame[LABEL_COLUMN] == CLEAN_LABEL].copy()
    if clean.empty:
        raise ValueError("relative features require at least one clean row")
    clean.index = clean["model_name"].astype(str)
    return clean[list(FEATURE_COLUMNS)].astype(np.float64)


def build_feature_matrix(
    frame: pd.DataFrame,
    space: str = "raw",
    base_models: Optional[pd.Series] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build ``(X, y, feature_names)`` for the requested feature space.

    Args:
        frame: Dataset frame.
        space: ``"raw"`` or ``"relative"`` (deviation from the clean baseline).
        base_models: Architecture of every row (required for ``"relative"``).

    Raises:
        ValueError: on an unknown feature space or a missing baseline.
    """
    features = list(FEATURE_COLUMNS)
    raw = frame[features].astype(np.float64).to_numpy()
    labels = frame[LABEL_COLUMN].astype(int).to_numpy()

    if space == "raw":
        return raw, labels, features
    if space != "relative":
        raise ValueError(f"unknown feature space '{space}' (use one of {FEATURE_SPACES})")

    if base_models is None:
        raise ValueError("the 'relative' feature space needs the base model of every row")
    references = baseline_references(frame)
    missing = sorted(set(base_models) - set(references.index))
    if missing:
        raise ValueError(
            "no clean baseline available for: "
            f"{missing[:5]} - regenerate the dataset so that every architecture has a clean row"
        )
    reference_matrix = np.vstack([references.loc[name].to_numpy() for name in base_models])
    return raw - reference_matrix, labels, [f"d_{feature}" for feature in features]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """Accuracy/precision/recall/F1 plus confusion matrix and full report.

    Precision/recall/F1 are reported for the *tampered* class (the positive
    class, ``label = 1``), which is the one that matters operationally.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[CLEAN_LABEL, TAMPERED_LABEL]
        ).tolist(),
        "report": classification_report(
            y_true,
            y_pred,
            labels=[CLEAN_LABEL, TAMPERED_LABEL],
            target_names=["clean (0)", "tampered (1)"],
            digits=4,
            zero_division=0,
        ),
    }


class Reporter:
    """Collects the report lines, prints them and (optionally) saves them."""

    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = Path(path) if path else None
        self.lines: List[str] = []

    def log(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def save(self) -> Optional[Path]:
        if not self.path:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.path


def report_metrics(reporter: Reporter, title: str, metrics: Dict[str, object]) -> None:
    """Print the required metrics table for one detector."""
    reporter.log("")
    reporter.log("-" * 78)
    reporter.log(title)
    reporter.log("-" * 78)
    reporter.log(f"{'Metric':<12}Value")
    reporter.log(f"{'Accuracy':<12}{metrics['accuracy']:.4f}")
    reporter.log(f"{'Precision':<12}{metrics['precision']:.4f}   (tampered class)")
    reporter.log(f"{'Recall':<12}{metrics['recall']:.4f}   (tampered class)")
    reporter.log(f"{'F1 Score':<12}{metrics['f1']:.4f}   (tampered class)")
    reporter.log(
        f"{'Weighted F1':<12}{metrics['f1_weighted']:.4f}   "
        "(accounts for the class imbalance)"
    )
    matrix = metrics["confusion_matrix"]
    reporter.log("")
    reporter.log("Confusion matrix (rows = truth, cols = prediction):")
    reporter.log("                 pred clean   pred tampered")
    reporter.log(f"  true clean     {matrix[0][0]:>10}   {matrix[0][1]:>13}")
    reporter.log(f"  true tampered  {matrix[1][0]:>10}   {matrix[1][1]:>13}")
    reporter.log("")
    reporter.log(str(metrics["report"]).rstrip())


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    n_estimators: int = 500,
) -> Tuple[RandomForestClassifier, np.ndarray, Dict[str, object]]:
    """Supervised baseline: balanced Random Forest on the weight features."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        class_weight="balanced",  # 1 clean model vs 5 tampered variants
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    return model, y_pred, classification_metrics(y_test, y_pred)


def train_isolation_forest(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    contamination: float | str = "auto",
    n_estimators: int = 300,
) -> Tuple[IsolationForest, np.ndarray, Dict[str, object]]:
    """Unsupervised baseline: Isolation Forest (labels are never used to fit).

    Isolation Forest returns ``-1`` for anomalies (tampered weights) and ``1``
    for inliers (clean weights), mapped back to the dataset labels.
    """
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(x_train)
    y_pred = (model.predict(x_test) == -1).astype(int)
    return model, y_pred, classification_metrics(y_test, y_pred)


def train_isolation_forest_tuned(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    n_estimators: int = 300,
) -> Tuple[IsolationForest, np.ndarray, Dict[str, object], float]:
    """Isolation Forest with a threshold tuned to the known tamper rate.

    In practice the expected share of tampered models is often known (e.g. "1 in
    6 published models has been modified"), so the decision threshold is
    calibrated on the *training* anomaly scores instead of relying on
    ``contamination="auto"``.
    """
    model = IsolationForest(
        n_estimators=n_estimators, contamination="auto", random_state=seed, n_jobs=-1
    )
    model.fit(x_train)
    anomaly_scores = -model.score_samples(x_test)
    tamper_rate = float(np.clip(y_train.mean(), 0.01, 0.99))
    threshold = float(np.quantile(-model.score_samples(x_train), 1.0 - tamper_rate))
    y_pred = (anomaly_scores >= threshold).astype(int)
    return model, y_pred, classification_metrics(y_test, y_pred), threshold


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def attack_breakdown(
    frame: pd.DataFrame,
    y_pred: np.ndarray,
    metadata_path: Optional[Path | str] = None,
) -> pd.DataFrame:
    """Per-attack detection rate.

    ``detected`` is the **recall** for tampered rows (share correctly flagged)
    and the **specificity** for clean rows (share correctly left alone).
    """
    data = frame.copy()
    data["prediction"] = np.asarray(y_pred)
    data["attack"] = attack_labels(data, metadata_path)

    rows = []
    for attack, group in data.groupby("attack", sort=False):
        flagged = float(group["prediction"].mean())
        rows.append(
            {
                "attack": attack,
                "samples": int(group.shape[0]),
                "detected": round(1.0 - flagged if attack == "clean" else flagged, 4),
                "metric": "specificity" if attack == "clean" else "recall",
            }
        )
    return pd.DataFrame(rows)


def attack_labels(
    frame: pd.DataFrame, metadata_path: Optional[Path | str] = None
) -> pd.Series:
    """Attack key of every row (``"clean"`` for unmodified models)."""
    if metadata_path is not None:
        metadata_file = Path(metadata_path)
        if metadata_file.exists():
            metadata = pd.read_csv(metadata_file)
            if {"model_name", "attack"} <= set(metadata.columns):
                lookup = dict(zip(metadata["model_name"], metadata["attack"]))
                mapped = frame["model_name"].map(lookup)
                if mapped.notna().all():
                    return mapped.astype(str)

    base_models = derive_base_models(frame)
    names = frame["model_name"].astype(str)
    return pd.Series(
        [
            name[len(base) + 1 :] if name != base else "clean"
            for name, base in zip(names, base_models)
        ],
        index=frame.index,
        dtype=object,
    )


def feature_overview(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean of every feature per class - a quick separability sanity check."""
    grouped = frame.groupby(LABEL_COLUMN)[list(FEATURE_COLUMNS)].mean().transpose()
    grouped.columns = [
        "clean (0)" if column == CLEAN_LABEL else "tampered (1)"
        for column in grouped.columns
    ]
    return grouped.round(6)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def resolve_report_path(dataset_path: Path | str) -> Path:
    """Conventional report location for a given dataset."""
    return Path(dataset_path).resolve().parent / "artifacts" / "training_report.txt"


def resolve_metadata_path(dataset_path: Path | str) -> Path:
    return Path(dataset_path).resolve().parent / "artifacts" / "dataset_metadata.csv"


def evaluate_feature_space(
    reporter: Reporter,
    frame: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    *,
    title: str,
    metadata_path: Optional[Path | str],
    test_size: float,
    seed: int,
    contamination: float | str,
    n_estimators_rf: int,
    n_estimators_if: int,
) -> Dict[str, object]:
    """Split, train all three detectors and report them for one feature space."""
    reporter.log("")
    reporter.log("=" * 78)
    reporter.log(title)
    reporter.log("=" * 78)
    reporter.log(
        f"Samples: {x.shape[0]} (clean={int((y == CLEAN_LABEL).sum())}, "
        f"tampered={int((y == TAMPERED_LABEL).sum())}) - features: {', '.join(feature_names)}"
    )

    # Split *positions* (not arrays) so test rows can be mapped back to their
    # model names / attack types for the breakdown table below.
    stratify = y if np.min(np.bincount(y)) >= 2 else None
    positions = np.arange(len(y))
    train_positions, test_positions = train_test_split(
        positions, test_size=test_size, random_state=seed, stratify=stratify
    )
    x_train, x_test = x[train_positions], x[test_positions]
    y_train, y_test = y[train_positions], y[test_positions]
    test_frame = frame.iloc[test_positions].reset_index(drop=True)

    reporter.log(
        f"Train/test split: {x_train.shape[0]} train / {x_test.shape[0]} test "
        f"(test_size={test_size}, seed={seed}, stratified={stratify is not None}, "
        f"train tamper rate={y_train.mean():.4f})"
    )

    # ---- supervised detector -------------------------------------------
    forest, y_pred_rf, metrics_rf = train_random_forest(
        x_train, y_train, x_test, y_test, seed=seed, n_estimators=n_estimators_rf
    )
    report_metrics(
        reporter,
        f"Random Forest classifier ({n_estimators_rf} trees, class_weight=balanced)",
        metrics_rf,
    )
    importances = pd.Series(
        forest.feature_importances_, index=feature_names
    ).sort_values(ascending=False)
    reporter.log("")
    reporter.log("Random Forest feature importances:")
    for name, value in importances.items():
        reporter.log(f"  {name:<10}{value:.4f}")

    reporter.log("")
    reporter.log("Detection rate per attack (Random Forest):")
    breakdown = attack_breakdown(test_frame, y_pred_rf, metadata_path=metadata_path)
    reporter.log(breakdown.to_string(index=False))

    # ---- unsupervised detector -----------------------------------------
    _, y_pred_iso, metrics_iso = train_isolation_forest(
        x_train,
        x_test,
        y_test,
        seed=seed,
        contamination=contamination,
        n_estimators=n_estimators_if,
    )
    report_metrics(
        reporter,
        f"Isolation Forest (unsupervised, contamination={contamination})",
        metrics_iso,
    )

    _, y_pred_tuned, metrics_tuned, threshold = train_isolation_forest_tuned(
        x_train, y_train, x_test, y_test, seed=seed, n_estimators=n_estimators_if
    )
    report_metrics(
        reporter,
        "Isolation Forest (threshold tuned to the known tamper rate)",
        metrics_tuned,
    )
    reporter.log(f"Tuned anomaly threshold: {threshold:.6f}")

    return {
        "test_size": int(x_test.shape[0]),
        "random_forest": _metric_subset(metrics_rf),
        "isolation_forest": _metric_subset(metrics_iso),
        "isolation_forest_tuned": _metric_subset(metrics_tuned),
        "feature_importances": {k: float(v) for k, v in importances.items()},
        "attack_breakdown": breakdown.to_dict("records"),
    }


def _metric_subset(metrics: Dict[str, object]) -> Dict[str, float]:
    return {
        key: float(metrics[key])  # type: ignore[arg-type]
        for key in ("accuracy", "precision", "recall", "f1", "f1_weighted")
    }


def run_training(
    dataset_path: Path | str = HERE / "dataset.csv",
    report_path: Optional[Path | str] = None,
    test_size: float = 0.3,
    seed: int = 42,
    contamination: float | str = "auto",
    n_estimators_rf: int = 500,
    n_estimators_if: int = 300,
    feature_space: str = "both",
) -> Dict[str, object]:
    """Run the full train/test evaluation and return the metrics as a dict.

    Args:
        dataset_path: Path of ``dataset.csv``.
        report_path: Where to store the text report (default: ``artifacts/``).
        test_size: Test split fraction.
        seed: Random seed for the split and the models.
        contamination: Isolation Forest contamination (``"auto"`` or a float).
        n_estimators_rf: Number of trees of the Random Forest.
        n_estimators_if: Number of trees of the Isolation Forests.
        feature_space: ``"raw"``, ``"relative"`` or ``"both"``.
    """
    dataset_path = Path(dataset_path)
    frame = load_dataset(dataset_path)
    metadata_path = resolve_metadata_path(dataset_path)
    base_models = derive_base_models(frame, metadata_path)
    spaces = list(FEATURE_SPACES) if feature_space == "both" else [feature_space]

    reporter = Reporter(report_path or resolve_report_path(dataset_path))
    reporter.log("=" * 78)
    reporter.log("WeightShield detector - train/test evaluation")
    reporter.log("=" * 78)
    reporter.log(f"Dataset   : {dataset_path}")
    reporter.log(f"Shape     : {frame.shape}")
    reporter.log(f"Architectures: {base_models.nunique()} ({', '.join(sorted(set(base_models))[:5])} ...)")
    reporter.log("Features  : " + ", ".join(FEATURE_COLUMNS))
    reporter.log("")
    reporter.log("Feature means per class (raw space):")
    reporter.log(feature_overview(frame).to_string())

    results: Dict[str, object] = {
        "dataset": str(dataset_path),
        "samples": int(frame.shape[0]),
        "clean_samples": int((frame[LABEL_COLUMN] == CLEAN_LABEL).sum()),
        "tampered_samples": int((frame[LABEL_COLUMN] == TAMPERED_LABEL).sum()),
        "test_size": float(test_size),
        "seed": int(seed),
        "feature_spaces": {},
    }

    titles = {
        "raw": (
            "Feature space: RAW statistics (dataset.csv columns as specified)\n"
            "Note: these numbers are dominated by differences between the 15\n"
            "architectures, not by the tampering itself."
        ),
        "relative": (
            "Feature space: RELATIVE to the clean baseline of the same architecture\n"
            "(x - x_clean). This is the realistic weight-integrity setting: the\n"
            "original published checkpoint of that architecture is available."
        ),
    }

    for space in spaces:
        x, y, feature_names = build_feature_matrix(frame, space=space, base_models=base_models)
        results["feature_spaces"][space] = evaluate_feature_space(  # type: ignore[index]
            reporter,
            frame,
            x,
            y,
            feature_names,
            title=titles[space],
            metadata_path=metadata_path,
            test_size=test_size,
            seed=seed,
            contamination=contamination,
            n_estimators_rf=n_estimators_rf,
            n_estimators_if=n_estimators_if,
        )

    summary = comparison_table(results)  # type: ignore[arg-type]
    reporter.log("")
    reporter.log("=" * 78)
    reporter.log("Summary (metrics for the tampered class)")
    reporter.log("=" * 78)
    reporter.log(summary.to_string(index=False))
    results["comparison"] = summary.to_dict("records")

    saved = reporter.save()
    if saved:
        print(f"\nReport saved to {saved}")
    return results


def comparison_table(results: Dict[str, object]) -> pd.DataFrame:
    """One row per (feature space, detector) with the four headline metrics."""
    rows = []
    detectors = {
        "random_forest": "Random Forest (supervised)",
        "isolation_forest": "Isolation Forest (unsupervised)",
        "isolation_forest_tuned": "Isolation Forest (tuned threshold)",
    }
    for space, payload in results["feature_spaces"].items():  # type: ignore[union-attr]
        for key, name in detectors.items():
            metrics = payload[key]  # type: ignore[index]
            rows.append(
                {
                    "feature_space": space,
                    "detector": name,
                    "accuracy": round(metrics["accuracy"], 4),
                    "precision": round(metrics["precision"], 4),
                    "recall": round(metrics["recall"], 4),
                    "f1": round(metrics["f1"], 4),
                    "f1_weighted": round(metrics["f1_weighted"], 4),
                }
            )
    return pd.DataFrame(rows)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Random Forest / Isolation Forest detectors on dataset.csv",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default=str(HERE / "dataset.csv"), help="dataset CSV")
    parser.add_argument("--test-size", type=float, default=0.3, help="test split fraction")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--contamination",
        default="auto",
        help="Isolation Forest contamination ('auto' or a float such as 0.2)",
    )
    parser.add_argument("--trees-rf", type=int, default=500, help="Random Forest trees")
    parser.add_argument("--trees-if", type=int, default=300, help="Isolation Forest trees")
    parser.add_argument(
        "--feature-space",
        choices=[*FEATURE_SPACES, "both"],
        default="both",
        help="raw statistics, deviation from the clean baseline, or both",
    )
    parser.add_argument("--report", default=None, help="path of the text report")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    contamination: float | str = args.contamination
    if isinstance(contamination, str) and contamination.lower() != "auto":
        try:
            contamination = float(contamination)
        except ValueError:
            LOGGER.error("--contamination must be 'auto' or a float, got %r", contamination)
            return 2

    results = run_training(
        dataset_path=args.dataset,
        report_path=args.report,
        test_size=args.test_size,
        seed=args.seed,
        contamination=contamination,
        n_estimators_rf=args.trees_rf,
        n_estimators_if=args.trees_if,
        feature_space=args.feature_space,
    )
    print(json.dumps({"comparison": results["comparison"]}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
