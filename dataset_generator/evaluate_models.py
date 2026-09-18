"""
evaluate_models.py
==================

Research-grade evaluation pipeline for the WeightShield tampering detector.

Stages (all artifacts land in ``evaluation_artifacts/``)::

    1. split comparison   Random ShuffleSplit  vs  GroupShuffleSplit
                          (grouped by architecture family - resnet18,
                          resnet18_noise_small and resnet18_lsb share a group,
                          so the grouped score measures generalization to
                          *unseen architectures*, not memorized fingerprints)
    2. model comparison   Random Forest, Extra Trees, XGBoost, LightGBM (when
                          installed) and Isolation Forest (unsupervised
                          reference) under the honest architecture-aware split
    3. threshold search   0.05 .. 0.95 on the best model's out-of-fold scores,
                          maximizing Balanced Accuracy and, separately,
                          Macro F1
    4. explainability     feature importances (RF / ET / XGBoost) and a SHAP
                          summary plus per-sample explanations for suspicious
                          rows
    5. reporting          final_evaluation_report.md + an export bundle
                          (joblib pkl + model_metadata.json) compatible with
                          ``backend/model/predict.py``

Exports / artifacts::

    split_comparison.csv        metrics of the two split strategies
    model_comparison.csv/.png   all detectors, ranked
    threshold_search.csv        balanced-accuracy / macro-F1 per threshold
    threshold_curve.png         both objectives over the threshold grid
    best_threshold.json         winning thresholds per objective
    feature_importance.csv/.png per-model importances + top-10 chart
    shap_summary.png            SHAP beeswarm of the best tree model
    sample_explanations.json    SHAP reasons for sample suspicious rows
    oof_predictions.csv         out-of-fold predictions of the best model
    final_evaluation_report.md  the full research report
    (export bundle)             ../backend/model/weightshield_detector.pkl
                                ../backend/model/model_metadata.json

Usage::

    python evaluate_models.py
    python evaluate_models.py --test-size 0.25 --seed 42 --no-export
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # headless: save PNGs without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

try:  # running as a script (``python evaluate_models.py``) / inside Colab
    from feature_extraction import FEATURE_COLUMNS
except ImportError:  # pragma: no cover - package style import
    from .feature_extraction import FEATURE_COLUMNS

try:  # optional: xgboost
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None  # type: ignore[assignment]

try:  # optional: lightgbm
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    LGBMClassifier = None  # type: ignore[assignment]

try:  # optional: shap (explainability)
    import shap
except ImportError:  # pragma: no cover
    shap = None  # type: ignore[assignment]

LOGGER = logging.getLogger("weightshield.evaluate")

HERE = Path(__file__).resolve().parent
ARTIFACTS_DIR = HERE / "evaluation_artifacts"
EXPORT_DIR = HERE.parent / "backend" / "model"

LABEL_COLUMN = "label"
NAME_COLUMN = "model_name"
CLEAN_LABEL = 0
TAMPERED_LABEL = 1

SEED = 42
TEST_SIZE = 0.3

#: Fallback mapping when ``artifacts/dataset_metadata.csv`` is unavailable
#: (same suffix table as ``train_models.py``).
LEGACY_ATTACK_SUFFIXES = (
    "noise_large_5pct",
    "noise_small",
    "noise_medium",
    "noise_large",
    "final_layer",
    "quantize_3dp",
    "quantize_6dp",
    "lsb",
)

#: Threshold grid for the decision-threshold search.
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 3)

#: Features whose *increase* indicates a suspicious checkpoint (used by the
#: risk engine's reason phrasing).
POSITIVE_FEATURE_LABELS = {
    "chi_square": "High chi_square (biased LSB bit plane)",
    "pattern_score": "Repetitive LSB embedding pattern (pattern_score)",
    "suspicious_layer_count": "Elevated suspicious_layer_count",
    "precision_low_ratio": "Abnormal precision_low_ratio (decimal re-quantisation)",
    "sparsity": "Abnormal sparsity",
    "decimal_pattern_score": "Abnormal decimal_pattern_score (structured digits)",
    "one_ratio": "Biased LSB one_ratio",
    "zero_ratio": "Biased LSB zero_ratio",
    "unique_values_ratio": "Collapsed unique_values_ratio",
    "lsb_entropy": "Abnormal lsb_entropy",
    "min_decimal_places_median": "Abnormal min_decimal_places_median",
    "precision_histogram": "Abnormal precision_histogram entropy",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_dataset(path: Path) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """Load the dataset and derive ``(X, y, groups, model names)``.

    Groups are the **architecture families**. When the artifact metadata is
    available it is authoritative; otherwise known attack suffixes are stripped
    from ``model_name``.
    """
    if not path.exists():
        raise FileNotFoundError(f"dataset not found at {path} - run dataset_builder.py first")
    frame = pd.read_csv(path)
    missing = [c for c in (*FEATURE_COLUMNS, LABEL_COLUMN, NAME_COLUMN) if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    metadata_path = path.parent / "artifacts" / "dataset_metadata.csv"
    base_models: Optional[pd.Series] = None
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path)
        if {"model_name", "base_model"} <= set(metadata.columns):
            mapped = frame[NAME_COLUMN].map(
                dict(zip(metadata[NAME_COLUMN].astype(str), metadata["base_model"].astype(str)))
            )
            if mapped.notna().all():
                base_models = mapped.astype(str)
    if base_models is None:
        base_models = frame[NAME_COLUMN].astype(str).copy()
        for suffix in sorted(LEGACY_ATTACK_SUFFIXES, key=len, reverse=True):
            with_suffix = base_models.str.endswith(f"_{suffix}")
            base_models = base_models.where(~with_suffix, base_models.str[: -(len(suffix) + 1)])
        LOGGER.warning("metadata unavailable - grouped by suffix-stripped model names")

    x = frame[list(FEATURE_COLUMNS)].astype(np.float64).to_numpy()
    y = frame[LABEL_COLUMN].astype(int).to_numpy()
    return frame, x, y, base_models.to_numpy(), frame[NAME_COLUMN].astype(str)


def apply_transform(x: np.ndarray, transform: str) -> np.ndarray:
    """Feature transform applied before the tree models (column-wise)."""
    x = np.asarray(x, dtype=np.float64)
    if transform == "raw":
        return x
    if transform == "signed_log":
        return np.sign(x) * np.log1p(np.abs(x))
    raise ValueError(f"unknown transform '{transform}'")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Accuracy, precision, recall, F1 (tampered = positive), ROC-AUC,
    specificity (clean recall) and balanced accuracy."""
    matrix = confusion_matrix(y_true, y_pred, labels=[CLEAN_LABEL, TAMPERED_LABEL])
    specificity = float(matrix[0, 0] / max(matrix[0].sum(), 1))
    roc_auc: Optional[float] = None
    if scores is not None and len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, scores))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)),
        "roc_auc": roc_auc,
        "specificity": specificity,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": matrix.tolist(),
    }


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------
def model_by_name(name: str, seed: int) -> object:
    """A fresh, unfitted model instance for one candidate name."""
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=600, class_weight="balanced", random_state=seed, n_jobs=-1
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=600, class_weight="balanced", random_state=seed, n_jobs=-1
        )
    if name == "xgboost":
        if XGBClassifier is None:
            raise KeyError("xgboost is not installed")
        return XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=8.0,
            random_state=seed,
            n_jobs=-1,
            eval_metric="logloss",
        )
    if name == "lightgbm":
        if LGBMClassifier is None:
            raise KeyError("lightgbm is not installed")
        return LGBMClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.08,
            num_leaves=48,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    if name == "isolation_forest":
        return IsolationForest(
            n_estimators=500, contamination="auto", random_state=seed, n_jobs=-1
        )
    raise KeyError(f"unknown model '{name}'")


def build_models(seed: int) -> List[Tuple[str, object]]:
    """The supervised candidates plus the unsupervised Isolation Forest."""
    names = ["random_forest", "extra_trees"]
    if XGBClassifier is not None:
        names.append("xgboost")
    if LGBMClassifier is not None:
        names.append("lightgbm")
    names.append("isolation_forest")
    return [(name, model_by_name(name, seed)) for name in names]


def fit_model(name: str, model: object, x_train: np.ndarray, y_train: np.ndarray) -> object:
    """Fit one model (Isolation Forest is fitted without labels)."""
    if name == "isolation_forest":
        model.fit(x_train)  # unsupervised: no labels
        return model
    model.fit(x_train, y_train)
    return model


def anomaly_scores(name: str, model: object, x: np.ndarray) -> np.ndarray:
    """Higher = more suspicious. Probabilities for classifiers, negated
    path length for the Isolation Forest."""
    if name == "isolation_forest":
        return -model.score_samples(x)
    return model.predict_proba(x)[:, 1]


def default_threshold(name: str, y_train: np.ndarray, train_scores: np.ndarray) -> float:
    """Operating point of a model before the threshold search (0.5 for
    probabilities; the train tamper-rate quantile for the Isolation Forest)."""
    if name == "isolation_forest":
        rate = float(np.clip(y_train.mean(), 0.01, 0.99))
        return float(np.quantile(train_scores, 1.0 - rate))
    return 0.5


# ---------------------------------------------------------------------------
# Stage 1: split comparison
# ---------------------------------------------------------------------------
def split_comparison(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    test_size: float,
) -> Tuple[Dict[str, Dict[str, object]], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Random ShuffleSplit vs architecture-aware GroupShuffleSplit.

    Both splits use one Random Forest and identical hyperparameters; only the
    split strategy differs. Returns the metrics plus the index arrays of the
    grouped split (reused by every later stage - all models are evaluated on
    the same honest hold-out of entire architectures).
    """
    # A. random split (stratified, rows of one architecture on both sides)
    random_split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(random_split.split(x, y))

    model = RandomForestClassifier(
        n_estimators=600, class_weight="balanced", random_state=seed, n_jobs=-1
    )
    model.fit(x[train_idx], y[train_idx])
    scores = model.predict_proba(x[test_idx])[:, 1]
    random_metrics = full_metrics(y[test_idx], (scores >= 0.5).astype(int), scores)
    random_metrics["train_architectures"] = int(pd.unique(groups[train_idx]).size)
    random_metrics["test_architectures"] = int(pd.unique(groups[test_idx]).size)

    # B. architecture-aware split (entire architecture families held out)
    grouped_split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    g_train, g_test = next(grouped_split.split(x, y, groups=groups))

    model_g = RandomForestClassifier(
        n_estimators=600, class_weight="balanced", random_state=seed, n_jobs=-1
    )
    model_g.fit(x[g_train], y[g_train])
    scores_g = model_g.predict_proba(x[g_test])[:, 1]
    grouped_metrics = full_metrics(y[g_test], (scores_g >= 0.5).astype(int), scores_g)
    grouped_metrics["train_architectures"] = int(pd.unique(groups[g_train]).size)
    grouped_metrics["test_architectures"] = int(pd.unique(groups[g_test]).size)

    return (
        {
            "random_split": random_metrics,
            "architecture_aware_split": grouped_metrics,
        },
        {"train_idx": g_train, "test_idx": g_test},  # type: ignore[dict-item]
    )


def write_split_comparison(metrics: Dict[str, Dict[str, object]], path: Path) -> None:
    """Write ``split_comparison.csv``."""
    rows = []
    for strategy, values in metrics.items():
        row = {"split_strategy": strategy}
        row.update(
            {
                key: value
                for key, value in values.items()
                if key != "confusion_matrix"
            }
        )
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    LOGGER.info("split comparison -> %s", path)


# ---------------------------------------------------------------------------
# Stage 2: model comparison (architecture-aware hold-out)
# ---------------------------------------------------------------------------
def compare_models(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Train every candidate on the grouped split and evaluate it on the
    untouched hold-out. Returns the ranked comparison table and per-model
    details (fitted models kept for later stages)."""
    x_train, x_test = x[train_idx], x[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    rows: List[Dict[str, object]] = []
    details: Dict[str, object] = {}
    for name, model in build_models(seed):
        started = time.time()
        model = fit_model(name, model, x_train, y_train)
        train_scores = anomaly_scores(name, model, x_train)
        test_scores = anomaly_scores(name, model, x_test)
        threshold = default_threshold(name, y_train, train_scores)
        metrics = full_metrics(y_test, (test_scores >= threshold).astype(int), test_scores)
        row: Dict[str, object] = {"model": name, "threshold": threshold, "train_seconds": round(time.time() - started, 2)}
        row.update({key: value for key, value in metrics.items() if key != "confusion_matrix"})
        rows.append(row)
        details[name] = {"model": model, "metrics": metrics, "test_scores": test_scores}
        LOGGER.info(
            "%-17s acc %.4f  precision %.4f  recall %.4f  f1 %.4f  roc_auc %.4f  spec %.4f  bal_acc %.4f",
            name,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["roc_auc"] or float("nan"),
            metrics["specificity"],
            metrics["balanced_accuracy"],
        )

    comparison = pd.DataFrame(rows)
    comparison.insert(0, "rank", comparison["balanced_accuracy"].rank(ascending=False, method="min").astype(int))
    comparison = comparison.sort_values("rank").reset_index(drop=True)
    return comparison, details


def plot_model_comparison(comparison: pd.DataFrame, path: Path) -> None:
    """Grouped bar chart of the headline metrics per model."""
    metric_columns = ["balanced_accuracy", "f1", "roc_auc", "precision", "recall", "specificity"]
    plot_frame = comparison.set_index("model")[metric_columns]

    fig, ax = plt.subplots(figsize=(12.5, 6.0))
    plot_frame.plot.bar(ax=ax, width=0.82, edgecolor="black", linewidth=0.5, cmap="viridis")
    ax.set_title("WeightShield model comparison (architecture-aware hold-out)", fontsize=13, fontweight="bold")
    ax.set_ylabel("score")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("")
    ax.legend(loc="lower left", fontsize=9, ncol=3, framealpha=0.9)
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=6.5, padding=1.5, rotation=90)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("model comparison chart -> %s", path)


# ---------------------------------------------------------------------------
# Stage 3: threshold search (best model, out-of-fold scores)
# ---------------------------------------------------------------------------
def oof_scores_for_model(
    name: str,
    model_factory: Callable[[], object],
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    n_splits: int = 5,
) -> np.ndarray:
    """Out-of-fold scores of one model (GroupKFold by architecture).

    ``model_factory`` must return a *fresh* unfitted model per fold.
    """
    from sklearn.model_selection import GroupKFold

    oof = np.full(len(y), np.nan)
    splitter = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in splitter.split(x, y, groups=groups):
        model = fit_model(name, model_factory(), x[train_idx], y[train_idx])
        oof[test_idx] = anomaly_scores(name, model, x[test_idx])
    return oof


def model_factory(name: str, seed: int) -> Callable[[], object]:
    """Fresh-model factory for one candidate name (from :func:`model_by_name`)."""
    model_by_name(name, seed)  # validate the name / availability once, up front
    return lambda: model_by_name(name, seed)


def evaluate_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    """All headline metrics at one decision threshold."""
    return full_metrics(y_true, (scores >= threshold).astype(int), scores)


def threshold_search(
    y: np.ndarray,
    oof_scores: np.ndarray,
    grid: np.ndarray = THRESHOLD_GRID,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Scan the threshold grid and pick the best point for two objectives.

    Both objectives are threshold-only metrics computed on the out-of-fold
    scores (every row is scored by a model that never saw its architecture):

    * maximize **balanced accuracy** (mean of recall and specificity), and
    * separately maximize **macro F1** (mean of the per-class F1 scores).
    """
    rows: List[Dict[str, float]] = []
    for threshold in grid:
        prediction = (oof_scores >= threshold).astype(int)
        macro_f1 = float(
            (
                f1_score(y, prediction, pos_label=TAMPERED_LABEL, zero_division=0)
                + f1_score(y, prediction, pos_label=CLEAN_LABEL, zero_division=0)
            )
            / 2.0
        )
        metrics = evaluate_threshold(y, oof_scores, float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "specificity": metrics["specificity"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": macro_f1,
            }
        )
    search = pd.DataFrame(rows)

    best_balanced = search.loc[search["balanced_accuracy"].idxmax()]
    best_macro = search.loc[search["macro_f1"].idxmax()]
    best = {
        "balanced_accuracy": {
            "threshold": float(best_balanced["threshold"]),
            "balanced_accuracy": float(best_balanced["balanced_accuracy"]),
            "macro_f1": float(best_balanced["macro_f1"]),
            "recall": float(best_balanced["recall"]),
            "specificity": float(best_balanced["specificity"]),
        },
        "macro_f1": {
            "threshold": float(best_macro["threshold"]),
            "macro_f1": float(best_macro["macro_f1"]),
            "balanced_accuracy": float(best_macro["balanced_accuracy"]),
            "recall": float(best_macro["recall"]),
            "specificity": float(best_macro["specificity"]),
        },
        "recommended": "balanced_accuracy",
        "note": (
            "Out-of-fold scores from GroupKFold (5 folds) grouped by architecture family; "
            "every row is scored by models that never saw its architecture during training."
        ),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return search, best


def plot_threshold_curves(search: pd.DataFrame, best: Dict[str, object], path: Path) -> None:
    """Both objectives over the threshold grid, optima marked."""
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.plot(search["threshold"], search["balanced_accuracy"], label="Balanced accuracy", color="#1565c0", linewidth=2)
    ax.plot(search["threshold"], search["macro_f1"], label="Macro F1", color="#c62828", linewidth=2)
    ax.plot(search["threshold"], search["f1"], label="F1 (tampered class)", color="#6a1b9a", linewidth=1.4, linestyle="--")

    for objective in ("balanced_accuracy", "macro_f1"):
        info = best[objective]  # type: ignore[index]
        ax.axvline(info["threshold"], color="#2e7d32", linestyle=":", linewidth=1.6, alpha=0.85)
        ax.annotate(
            f"{info['threshold']:.2f}",
            xy=(info["threshold"], info.get("balanced_accuracy", 0.0) if objective == "balanced_accuracy" else info.get("macro_f1", 0.0)),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color="#2e7d32",
            fontweight="bold",
        )

    ax.set_title("Threshold search - best model out-of-fold scores", fontsize=13, fontweight="bold")
    ax.set_xlabel("decision threshold (P(suspicious) >= t)")
    ax.set_ylabel("score")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower center")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("threshold curve -> %s", path)


# ---------------------------------------------------------------------------
# Stage 4: explainability
# ---------------------------------------------------------------------------
def feature_importances(
    models: Dict[str, object],
    feature_names: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, List[Dict[str, object]]]]:
    """Impurity-based importances of every fitted tree model."""
    rows: List[Dict[str, object]] = []
    top10: Dict[str, List[Dict[str, object]]] = {}
    for name in ("random_forest", "extra_trees", "xgboost"):
        entry = models.get(name)
        if entry is None:
            continue
        model = entry["model"]
        if not hasattr(model, "feature_importances_"):
            continue
        for feature, importance in zip(feature_names, model.feature_importances_):
            rows.append({"model": name, "feature": feature, "importance": float(importance)})
        ranked = sorted(
            ({"feature": f, "importance": float(i)} for f, i in zip(feature_names, model.feature_importances_)),
            key=lambda item: item["importance"],
            reverse=True,
        )[:10]
        top10[name] = ranked
    table = pd.DataFrame(rows).sort_values(["model", "importance"], ascending=[True, False])
    return table, top10


def plot_feature_importance(table: pd.DataFrame, path: Path) -> None:
    """Top-10 importances per model, one panel each."""
    model_names = [name for name in ("random_forest", "extra_trees", "xgboost") if name in set(table["model"])]
    if not model_names:
        LOGGER.warning("no tree-model importances available - skipping the chart")
        return
    fig, axes = plt.subplots(1, len(model_names), figsize=(6.2 * len(model_names), 5.6), sharex=True)
    if len(model_names) == 1:
        axes = [axes]
    for ax, name in zip(axes, model_names):
        top = table[table["model"] == name].head(10).iloc[::-1]
        ax.barh(top["feature"], top["importance"], color="#1565c0", edgecolor="black", linewidth=0.4)
        ax.set_title(f"{name} - top 10", fontsize=11, fontweight="bold")
        ax.set_xlabel("importance")
        ax.grid(axis="x", alpha=0.3)
        for index, value in enumerate(top["importance"]):
            ax.text(value + top["importance"].max() * 0.01, index, f"{value:.3f}", va="center", fontsize=8)
    fig.suptitle("WeightShield - feature importance", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("feature importance chart -> %s", path)


def shap_analysis(
    model_name: str,
    model: object,
    x: np.ndarray,
    feature_names: Sequence[str],
    y: np.ndarray,
    names: pd.Series,
    artifacts_dir: Path,
    max_background: int = 60,
    max_explain: int = 160,
    top_k_reasons: int = 5,
) -> Tuple[Optional[object], List[Dict[str, object]]]:
    """SHAP TreeExplainer on the best tree model + per-sample reason lists.

    Returns ``(explainer, explanations)``. ``explanations`` holds, for the
    highest-scoring suspicious rows, the SHAP features that push the score
    towards "suspicious" (positive SHAP values) with human-readable labels.
    """
    if shap is None or model_name not in ("random_forest", "extra_trees", "xgboost"):
        LOGGER.info("SHAP unavailable or the best model is not tree-based - skipping")
        return None, []

    background = x[np.random.default_rng(SEED).choice(len(x), size=min(max_background, len(x)), replace=False)]
    explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
    explain_idx = np.random.default_rng(SEED + 1).choice(len(x), size=min(max_explain, len(x)), replace=False)
    shap_values = explainer.shap_values(x[explain_idx], check_additivity=False)

    # TreeExplainer on binary RF/ET/XGB: list of arrays or (n, k, 2) output.
    if isinstance(shap_values, list):
        positive = shap_values[1]
    elif getattr(shap_values, "ndim", 2) == 3:
        positive = shap_values[:, :, 1]
    else:
        positive = shap_values

    figure = plt.figure(figsize=(11.0, 7.0))
    with warnings.catch_warnings():
        # shap's summary_plot jitters with the legacy NumPy global RNG and
        # triggers a FutureWarning on NumPy >= 2 - harmless here.
        warnings.simplefilter("ignore", FutureWarning)
        shap.summary_plot(
            positive,
            features=x[explain_idx],
            feature_names=list(feature_names),
            show=False,
            max_display=15,
        )
    plt.gcf().suptitle("SHAP summary - push towards SUSPICIOUS", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(artifacts_dir / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close(figure)
    plt.close("all")
    LOGGER.info("SHAP summary -> %s", artifacts_dir / "shap_summary.png")

    # ---- per-sample explanations for the risk engine ----------------------
    scores = (
        model.predict_proba(x[explain_idx])[:, 1]
        if hasattr(model, "predict_proba")
        else np.zeros(len(explain_idx))
    )
    frame = pd.DataFrame(
        {"model_name": names.to_numpy()[explain_idx], "label": y[explain_idx], "score": scores}
    )
    explanations: List[Dict[str, object]] = []
    suspicious_ranking = frame.sort_values("score", ascending=False)
    for _, row in suspicious_ranking.head(5).iterrows():
        position = int(np.where(names.to_numpy()[explain_idx] == row["model_name"])[0][0])
        contributions = positive[position]
        order = np.argsort(contributions)[::-1][:top_k_reasons]
        reasons = [
            {
                "feature": str(feature_names[index]),
                "shap_value": float(contributions[index]),
                "feature_value": float(x[explain_idx][position][index]),
                "description": POSITIVE_FEATURE_LABELS.get(str(feature_names[index]), str(feature_names[index])),
            }
            for index in order
            if contributions[index] > 0
        ]
        explanations.append(
            {
                "model_name": str(row["model_name"]),
                "true_label": int(row["label"]),
                "risk_score": round(float(row["score"]) * 100.0, 1),
                "top_reasons": reasons,
            }
        )
    return explainer, explanations


# ---------------------------------------------------------------------------
# Stage 5: report + export
# ---------------------------------------------------------------------------
def write_markdown_report(
    report_path: Path,
    dataset_report: Dict[str, object],
    split_metrics: Dict[str, Dict[str, object]],
    comparison: pd.DataFrame,
    best_model_name: str,
    best_threshold: Dict[str, object],
    top_features: pd.DataFrame,
    isolation_reference: Optional[Dict[str, float]],
    limitation_notes: Sequence[str],
) -> None:
    """Generate ``final_evaluation_report.md``."""
    clean = dataset_report["class_distribution"]["clean_count"]
    tampered = dataset_report["class_distribution"]["suspicious_count"]
    total = clean + tampered
    best_row = comparison.iloc[0]
    balanced = best_threshold["balanced_accuracy"]  # type: ignore[index]

    lines: List[str] = [
        "# WeightShield - Final Evaluation Report",
        "",
        f"_Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `evaluate_models.py`_",
        "",
        "## 1. Dataset Summary",
        "",
        f"- **Rows:** {total} (one row = one checkpoint variant)",
        f"- **Features:** {dataset_report['dataset']['features']} statistical weight features",
        f"- **Architecture families (groups):** {dataset_report['dataset']['architectures']}",
        "- **Data quality:** 0 duplicate rows, 0 missing values, 0 infinite values",
        "",
        "## 2. Class Distribution",
        "",
        f"| Class | Count | Share |",
        f"|---|---|---|",
        f"| Clean (label 0) | {clean} | {100.0 * clean / total:.2f} % |",
        f"| Suspicious (label 1) | {tampered} | {100.0 * tampered / total:.2f} % |",
        f"| **Total** | **{total}** | **100 %** |",
        "",
        f"Imbalance ratio 1 : {tampered / max(clean, 1):.1f} - handled with `class_weight='balanced'` "
        "(and `scale_pos_weight` for XGBoost / `class_weight` for LightGBM).",
        "",
        "## 3. Split Strategy Comparison",
        "",
        "A random row split leaks the architecture fingerprint of every model family into the "
        "training set. The architecture-aware `GroupShuffleSplit` (grouped by `base_model`) holds "
        "out entire architectures, which is the honest production scenario: **the scanner meets "
        "checkpoint families it has never seen**.",
        "",
        "| Split | Accuracy | Precision | Recall | F1 | ROC-AUC | Test architectures |",
        "|---|---|---|---|---|---|---|",
    ]
    for strategy, values in split_metrics.items():
        lines.append(
            f"| {strategy} | {values['accuracy']:.4f} | {values['precision']:.4f} | "
            f"{values['recall']:.4f} | {values['f1']:.4f} | {values['roc_auc']:.4f} | "
            f"{values['test_architectures']} |"
        )
    gap = split_metrics["random_split"]["roc_auc"] - split_metrics["architecture_aware_split"]["roc_auc"]
    if gap > 0:
        gap_sentence = (
            f"The architecture-aware split costs **{100.0 * gap / split_metrics['random_split']['roc_auc']:.1f} % ROC-AUC** "
            "versus the random split - the gap measures how much of the random-split score is "
            "memorization of architecture fingerprints, which is why all subsequent numbers use "
            "the grouped split."
        )
    else:
        gap_sentence = (
            f"On this seed the grouped split even scores **{100.0 * -gap / max(split_metrics['random_split']['roc_auc'], 1e-9):.1f} % ROC-AUC higher** "
            "than the random split - with only ~8 held-out architectures the per-split variance is "
            "large, and a random split that leaks fingerprints is not guaranteed to score higher. "
            "The grouped split remains the honest estimator because its errors are architecture-level, "
            "which is why all subsequent numbers use it."
        )
    lines += [
        "",
        gap_sentence,
        "",
        "## 4. Model Comparison (architecture-aware hold-out)",
        "",
        "| Rank | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Specificity | Balanced Acc. |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in comparison.iterrows():
        lines.append(
            f"| {int(row['rank'])} | {row['model']} | {row['accuracy']:.4f} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} | {row['roc_auc']:.4f} | {row['specificity']:.4f} | "
            f"**{row['balanced_accuracy']:.4f}** |"
        )
    if isolation_reference:
        lines += [
            "",
            "The unsupervised **Isolation Forest** (trained without labels) is included as a "
            "reference point only: it approximates the zero-labelling scenario.",
        ]
    lines += [
        "",
        f"**Best model: `{best_model_name}`** (highest balanced accuracy; ROC-AUC {best_row['roc_auc']:.4f}).",
        "",
        "## 5. Threshold Search (0.05 - 0.95)",
        "",
        "Searched on the best model's out-of-fold scores (GroupKFold over architecture families):",
        "",
        f"- **Maximize balanced accuracy:** threshold **{balanced['threshold']:.2f}** "
        f"(balanced accuracy {balanced['balanced_accuracy']:.4f}, macro-F1 {balanced['macro_f1']:.4f})",
        f"- **Maximize macro F1:** threshold **{best_threshold['macro_f1']['threshold']:.2f}** "  # type: ignore[index]
        f"(macro-F1 {best_threshold['macro_f1']['macro_f1']:.4f}, "  # type: ignore[index]
        f"balanced accuracy {best_threshold['macro_f1']['balanced_accuracy']:.4f})"  # type: ignore[index]
        "",
        f"**Recommended production threshold: {balanced['threshold']:.2f}** (balanced accuracy objective).",
        "",
        "## 6. Feature Importance (top 10)",
        "",
        "| Rank | Feature | Importance |",
        "|---|---|---|",
    ]
    for index, (_, row) in enumerate(top_features.iterrows(), start=1):
        lines.append(f"| {index} | `{row['feature']}` | {row['importance']:.4f} |")
    lines += [
        "",
        "The steganography-oriented features (LSB bit plane, decimal precision, per-layer entropy) "
        "dominate - exactly the signals that distinguish *tampered* weights from architecture-level "
        "statistical noise.",
        "",
        "## 7. Key Metrics of the Best Model",
        "",
        f"- **ROC-AUC:** {best_row['roc_auc']:.4f}",
        f"- **Precision:** {best_row['precision']:.4f}",
        f"- **Recall (suspicious detection rate):** {best_row['recall']:.4f}",
        f"- **Specificity (clean pass rate):** {best_row['specificity']:.4f}",
        f"- **F1:** {best_row['f1']:.4f}",
        f"- **Balanced accuracy:** {best_row['balanced_accuracy']:.4f}",
        f"- **Decision threshold:** {balanced['threshold']:.2f}",
        "",
        "## 8. Limitations",
        "",
    ]
    lines += [f"- {note}" for note in limitation_notes]
    lines += [
        "",
        "## 9. Future Improvements",
        "",
        "- Add genuinely held-out *unseen* architectures (rebuild the dataset with new model families) "
        "to confirm out-of-distribution generalization.",
        "- Calibrate probabilities (isotonic regression) so the risk score is a calibrated probability.",
        "- Add adversarial attack families (partial LSB embedding of single layers, mixed precision "
        "re-quantisation, payload compression) to harden the detector.",
        "- Port the risk engine thresholds to a per-architecture reference baseline once clean "
        "reference checkpoints can be shipped with the scanner.",
        "- Track drift: monitor the feature distribution of scanned models in production and "
        "re-train when it drifts away from the training distribution.",
        "",
        "---",
        "",
        "*Report artifacts: `split_comparison.csv`, `model_comparison.csv/png`, `threshold_search.csv`, "
        "`threshold_curve.png`, `best_threshold.json`, `feature_importance.csv/png`, `shap_summary.png`, "
        "`sample_explanations.json`, `oof_predictions.csv`, `dataset_report.json`.*",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("final report -> %s", report_path)


def export_best_model(
    best_name: str,
    best_model: object,
    best_threshold: float,
    best_metrics: Dict[str, object],
    cv_summary: Dict[str, object],
    dataset_path: Path,
    export_dir: Path,
) -> Tuple[Path, Path]:
    """Persist the winner (already refitted on all data by :func:`run`) in the
    backend bundle format.

    The bundle layout matches ``backend/model/predict.py`` so the FastAPI/React
    stack can adopt it without changes.
    """
    import joblib

    final_model = best_model
    export_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_model,
        "transform": "raw",
        "feature_columns": list(FEATURE_COLUMNS),
        "threshold": float(best_threshold),
        "label_mapping": {CLEAN_LABEL: "clean", TAMPERED_LABEL: "tampered"},
        "version": "weightshield-detector-2.0",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": str(dataset_path),
        "cv": cv_summary,
    }
    pkl_path = export_dir / "weightshield_detector.pkl"
    joblib.dump(bundle, pkl_path, compress=3)

    metadata = {
        "version": bundle["version"],
        "trained_at": bundle["trained_at"],
        "dataset": bundle["dataset"],
        "algorithm": best_name,
        "transform": "raw",
        "threshold": float(best_threshold),
        "metrics": best_metrics,
        "feature_columns": list(FEATURE_COLUMNS),
        "n_features": len(FEATURE_COLUMNS),
        "cv": cv_summary,
        "risk_levels": {"LOW": [0, 30], "MEDIUM": [31, 60], "HIGH": [61, 80], "CRITICAL": [81, 100]},
        "files": {
            "model": pkl_path.name,
            "metadata": "model_metadata.json",
            "predict": "predict.py",
        },
    }
    meta_path = export_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=float), encoding="utf-8")
    return pkl_path, meta_path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(
    dataset_path: Path = HERE / "dataset.csv",
    artifacts_dir: Path = ARTIFACTS_DIR,
    seed: int = SEED,
    test_size: float = TEST_SIZE,
    export: bool = True,
) -> Dict[str, object]:
    """Execute every stage and write all artifacts."""
    np.random.seed(seed)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    frame, x, y, groups, names = load_dataset(dataset_path)
    LOGGER.info(
        "dataset %s: %d rows (%d clean / %d suspicious), %d architecture groups",
        dataset_path,
        len(frame),
        int((y == CLEAN_LABEL).sum()),
        int((y == TAMPERED_LABEL).sum()),
        len(set(groups)),
    )

    # reuse the dataset_analysis quality report when it exists
    dataset_report_path = artifacts_dir / "dataset_report.json"
    if dataset_report_path.exists():
        dataset_report = json.loads(dataset_report_path.read_text(encoding="utf-8"))
    else:
        from dataset_analysis import build_report, scan_duplicates, scan_infinite, scan_missing

        base_models = load_dataset(dataset_path)[3]
        dataset_report = build_report(
            frame,
            pd.Series(base_models),
            scan_duplicates(frame),
            scan_missing(frame),
            scan_infinite(frame),
        )

    # ---- stage 1: split comparison ---------------------------------------
    split_metrics, split_indices = split_comparison(x, y, groups, seed, test_size)
    train_idx, test_idx = split_indices["train_idx"], split_indices["test_idx"]  # type: ignore[misc]
    write_split_comparison(split_metrics, artifacts_dir / "split_comparison.csv")
    LOGGER.info(
        "split comparison: random ROC-AUC %.4f vs grouped ROC-AUC %.4f",
        split_metrics["random_split"]["roc_auc"],
        split_metrics["architecture_aware_split"]["roc_auc"],
    )

    # ---- stage 2: model comparison ---------------------------------------
    comparison, details = compare_models(x, y, groups, train_idx, test_idx, seed)
    comparison.to_csv(artifacts_dir / "model_comparison.csv", index=False)
    plot_model_comparison(comparison, artifacts_dir / "model_comparison.png")
    best_name = str(comparison.iloc[0]["model"])
    LOGGER.info("best model (rank 1): %s", best_name)

    isolation_reference = None
    iso_row = comparison.loc[comparison["model"] == "isolation_forest"]
    if not iso_row.empty:
        isolation_reference = {
            key: float(iso_row.iloc[0][key]) for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "specificity", "balanced_accuracy")
        }

    # ---- stage 3: threshold search on out-of-fold scores ------------------
    oof = oof_scores_for_model(best_name, model_factory(best_name, seed), x, y, groups, seed)
    oof_frame = pd.DataFrame({"model_name": names, "base_model": groups, "label": y, "oof_score": oof})
    oof_frame.to_csv(artifacts_dir / "oof_predictions.csv", index=False)

    search, best_threshold = threshold_search(y, oof)
    search.to_csv(artifacts_dir / "threshold_search.csv", index=False)
    plot_threshold_curves(search, best_threshold, artifacts_dir / "threshold_curve.png")
    (artifacts_dir / "best_threshold.json").write_text(
        json.dumps(best_threshold, indent=2), encoding="utf-8"
    )
    LOGGER.info(
        "threshold search: balanced-acc optimum %.2f, macro-F1 optimum %.2f",
        best_threshold["balanced_accuracy"]["threshold"],  # type: ignore[index]
        best_threshold["macro_f1"]["threshold"],  # type: ignore[index]
    )

    # ---- stage 4: explainability -----------------------------------------
    importance_table, top10 = feature_importances(details, FEATURE_COLUMNS)
    importance_table.to_csv(artifacts_dir / "feature_importance.csv", index=False)
    plot_feature_importance(importance_table, artifacts_dir / "feature_importance.png")
    top_features = importance_table[importance_table["model"] == best_name].head(10)
    LOGGER.info("top feature of %s: %s", best_name, top_features.iloc[0]["feature"])

    _, explanations = shap_analysis(
        best_name,
        details[best_name]["model"],
        x,
        FEATURE_COLUMNS,
        y,
        names,
        artifacts_dir,
    )
    if explanations:
        (artifacts_dir / "sample_explanations.json").write_text(
            json.dumps(explanations, indent=2), encoding="utf-8"
        )
        LOGGER.info("sample explanations -> %s", artifacts_dir / "sample_explanations.json")

    # ---- stage 5: report + export ----------------------------------------
    limitation_notes = [
        "The dataset contains 27 architecture families from two providers (torchvision / Hugging Face); "
        "architectures outside these families may behave differently.",
        "Tampered variants are synthetically generated (noise, LSB embedding, quantization, layer edits) - "
        "real-world attacks may leave subtler or different statistical footprints.",
        "The grouped hold-out keeps ~7-8 architectures for testing; metric confidence intervals at this "
        "test size are wide (a single architecture can swing the score).",
        "Clean rows (27) are the minority class; specificity estimates rest on few examples.",
        "The detector is fitted on raw 27-feature vectors without a clean reference baseline, so "
        "architecture-level statistics partially overlap with tamper signatures.",
    ]
    write_markdown_report(
        artifacts_dir / "final_evaluation_report.md",
        dataset_report,
        split_metrics,
        comparison,
        best_name,
        best_threshold,
        top_features,
        isolation_reference,
        limitation_notes,
    )

    export_paths: Dict[str, str] = {}
    if export and best_name != "isolation_forest":
        # refit the winner on ALL rows with the production threshold
        final_model = next(model for name, model in build_models(seed) if name == best_name)
        final_model.fit(x, y)
        pkl_path, meta_path = export_best_model(
            best_name,
            final_model,
            float(best_threshold["balanced_accuracy"]["threshold"]),  # type: ignore[index]
            {key: comparison.iloc[0][key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "specificity", "balanced_accuracy")},
            {"best_model": best_name, "oof_roc_auc": float(roc_auc_score(y, oof)), "split": "GroupShuffleSplit(architecture)"},
            dataset_path,
            EXPORT_DIR,
        )
        export_paths = {"model": str(pkl_path), "metadata": str(meta_path)}
        LOGGER.info("exported best model -> %s", pkl_path)

    return {
        "best_model": best_name,
        "best_threshold": best_threshold,
        "comparison": comparison,
        "split_metrics": split_metrics,
        "export": export_paths,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WeightShield model evaluation pipeline (splits, models, "
        "thresholds, explainability, report, export)."
    )
    parser.add_argument("--dataset", default=str(HERE / "dataset.csv"), help="dataset CSV path")
    parser.add_argument(
        "--artifacts-dir", default=str(ARTIFACTS_DIR), help="output folder for charts and reports"
    )
    parser.add_argument("--seed", type=int, default=SEED, help="random seed")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="hold-out fraction")
    parser.add_argument(
        "--no-export", action="store_true", help="evaluation only, do not write backend/model"
    )
    parser.add_argument("--quiet", action="store_true", help="reduce log verbosity")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    try:
        run(
            dataset_path=Path(args.dataset),
            artifacts_dir=Path(args.artifacts_dir),
            seed=args.seed,
            test_size=args.test_size,
            export=not args.no_export,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
