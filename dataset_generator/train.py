"""
train.py
========

Train and evaluate tampering detectors on the WeightShield dataset
(``dataset.csv``, schema: ``model_name`` + 27 features + ``label``).

Detectors
---------

* **Random Forest** - supervised ensemble (``class_weight="balanced"``).
* **XGBoost** - supervised gradient boosting (optional dependency; skipped
  with a note when ``xgboost`` is not installed).
* **Isolation Forest** - unsupervised anomaly detector, fitted without labels.

Metrics
-------

Accuracy, precision, recall, F1 (tampered class) and **ROC-AUC** for every
model, plus the confusion matrix and the per-feature importances.

Leakage control
---------------

Rows of the *same base model* are near-duplicates (they differ only by the
attack that was applied), so a random row-wise split would let the classifier
memorize architectures. The default split is therefore **grouped by base
model**: some architectures are held out entirely, which measures how well the
detector generalizes to unseen models. ``--split row`` restores the naive
split for comparison.

Outputs (``artifacts/`` by default, see ``--output-dir``)
---------------------------------------------------------

* ``training_report.txt``  - human readable evaluation report
* ``confusion_matrix.png`` - confusion matrix of the best detector
* ``feature_importance.png`` - ranked importances of the best supervised model
* ``feature_importance.csv`` - importances of *every* supervised model
* ``metrics.json``         - all metrics, machine readable

Usage::

    python train.py                                  # grouped split, all detectors
    python train.py --dataset dataset.csv --model rf xgb iso
    python train.py --split row --test-size 0.3
    python train.py --no-plots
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
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

try:  # running as a script / inside Colab
    from feature_extraction import FEATURE_COLUMNS
except ImportError:  # pragma: no cover - package style import
    try:
        from .feature_extraction import FEATURE_COLUMNS
    except ImportError:
        # Training needs only scikit-learn: fall back to the documented 27-column
        # schema so train.py also runs where torch is not installed.
        FEATURE_COLUMNS = (
            "mean", "std", "min", "max", "entropy", "skewness", "kurtosis",
            "median", "iqr", "range", "l1_norm", "l2_norm", "sparsity",
            "lsb_entropy", "zero_ratio", "one_ratio", "chi_square", "pattern_score",
            "unique_values_ratio", "precision_histogram", "precision_low_ratio",
            "min_decimal_places_median", "decimal_pattern_score",
            "num_layers", "max_layer_entropy", "mean_layer_entropy",
            "suspicious_layer_count",
        )

LOGGER = logging.getLogger("weightshield.train")

HERE = Path(__file__).resolve().parent

LABEL_COLUMN = "label"
NAME_COLUMN = "model_name"
CLEAN_LABEL = 0
TAMPERED_LABEL = 1

SPLITS = ("group", "row")


# ---------------------------------------------------------------------------
# Data loading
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
    required = [NAME_COLUMN, *FEATURE_COLUMNS, LABEL_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing the columns: {missing}")
    if frame.empty:
        raise ValueError(f"{path} contains no rows")
    if frame[list(FEATURE_COLUMNS)].isna().any().any():
        raise ValueError("dataset contains NaN feature values")
    return frame


def derive_base_models(frame: pd.DataFrame, metadata_path: Optional[Path | str] = None) -> pd.Series:
    """Map every row to the architecture it was derived from.

    ``artifacts/dataset_metadata.csv`` is authoritative when available; as a
    fallback the known attack suffix (``resnet18_noise_1`` -> ``resnet18``) is
    stripped from ``model_name``.
    """
    if metadata_path is not None:
        metadata_file = Path(metadata_path)
        if metadata_file.exists():
            metadata = pd.read_csv(metadata_file)
            if {NAME_COLUMN, "base_model"} <= set(metadata.columns):
                lookup = dict(zip(metadata[NAME_COLUMN], metadata["base_model"]))
                mapped = frame[NAME_COLUMN].map(lookup)
                if mapped.notna().all():
                    return mapped.astype(str)

    # v3 names: <model>_<family>_<slot>; legacy names: <model>_<attack_key>
    try:
        from attacks.attacks import RANDOMIZED_FAMILIES, ATTACK_INDEX

        suffixes = [f"{family}_{i}" for family in RANDOMIZED_FAMILIES for i in range(1, 21)]
        suffixes += list(ATTACK_INDEX)
    except ImportError:  # pragma: no cover
        suffixes = [
            f"{family}_{i}"
            for family in ("noise", "lsb", "quantize", "final_layer", "random_layer", "mixed")
            for i in range(1, 21)
        ] + [
            "noise_small",
            "noise_medium",
            "noise_large",
            "noise_large_5pct",
            "lsb",
            "final_layer",
            "quantize_3dp",
            "quantize_6dp",
        ]

    names = frame[NAME_COLUMN].astype(str)
    base = names.copy()
    for suffix in sorted(suffixes, key=len, reverse=True):
        with_suffix = base.str.endswith(f"_{suffix}")
        base = base.where(~with_suffix, base.str[: -(len(suffix) + 1)])
    return base


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: Optional[np.ndarray] = None
) -> Dict[str, object]:
    """Accuracy/precision/recall/F1/ROC-AUC plus confusion matrix and report.

    Precision/recall/F1 are reported for the *tampered* class (the positive
    class, ``label = 1``). ROC-AUC needs scores; when a model cannot provide
    them the metric is reported as ``None``.
    """
    roc_auc: Optional[float] = None
    if y_score is not None and len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, y_score))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[CLEAN_LABEL, TAMPERED_LABEL]
        ).tolist(),
    }


class Reporter:
    """Collects the report lines, prints them and saves them to disk."""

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


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    n_estimators: int = 400,
) -> Tuple[RandomForestClassifier, np.ndarray, np.ndarray, Dict[str, object]]:
    """Supervised baseline: balanced Random Forest on the weight features."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_score = model.predict_proba(x_test)[:, 1]
    return model, y_pred, y_score, classification_metrics(y_test, y_pred, y_score)


def train_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    n_estimators: int = 400,
) -> Tuple[object, np.ndarray, np.ndarray, Dict[str, object]]:
    """Supervised baseline: XGBoost gradient boosting.

    Raises:
        ImportError: when the ``xgboost`` package is not installed.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "xgboost is not installed - `pip install xgboost` to enable the "
            "XGBoost detector (the Random Forest / Isolation Forest results "
            "are unaffected)."
        ) from exc

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=max(float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1.0), 1.0),
        random_state=seed,
        n_jobs=-1,
        eval_metric="logloss",
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_score = model.predict_proba(x_test)[:, 1]
    return model, y_pred, y_score, classification_metrics(y_test, y_pred, y_score)


def train_isolation_forest(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    n_estimators: int = 300,
) -> Tuple[IsolationForest, np.ndarray, np.ndarray, Dict[str, object]]:
    """Unsupervised baseline: Isolation Forest (labels never used to fit).

    The anomaly score (``-score_samples``) doubles as the ROC-AUC score.
    """
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(x_train)
    y_pred = (model.predict(x_test) == -1).astype(int)
    y_score = -model.score_samples(x_test)
    return model, y_pred, y_score, classification_metrics(y_test, y_pred, y_score)


# ---------------------------------------------------------------------------
# Plots and exports
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    title: str,
    path: Path,
) -> Optional[Path]:
    """Save the confusion matrix of the best detector as ``confusion_matrix.png``."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - plotting is optional
        LOGGER.warning("matplotlib not available - skipping confusion_matrix.png")
        return None

    array = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(4.2, 3.6))
    image = axis.imshow(array, cmap="Blues")
    figure.colorbar(image, ax=axis)
    classes = ["clean (0)", "tampered (1)"]
    axis.set_xticks([0, 1], classes, rotation=20, ha="right")
    axis.set_yticks([0, 1], classes)
    for row in range(2):
        for column in range(2):
            value = int(array[row, column])
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if array[row, column] > array.max() / 2 else "black",
            )
    axis.set_title(title, fontsize=10)
    axis.set_ylabel("true label")
    axis.set_xlabel("predicted label")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_feature_importance(
    importances: pd.Series,
    title: str,
    path: Path,
    top_n: int = 27,
) -> Optional[Path]:
    """Save the ranked feature importances as ``feature_importance.png``."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - plotting is optional
        LOGGER.warning("matplotlib not available - skipping feature_importance.png")
        return None

    ranked = importances.sort_values(ascending=True).tail(top_n)
    figure, axis = plt.subplots(figsize=(7.0, 0.32 * len(ranked) + 1.2))
    axis.barh(ranked.index, ranked.values, color="#3b6ea5")
    axis.set_title(title, fontsize=10)
    axis.set_xlabel("importance")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def resolve_report_path(dataset_path: Path | str) -> Path:
    """Conventional report location for a given dataset."""
    return Path(dataset_path).resolve().parent / "artifacts" / "training_report.txt"


def resolve_output_dir(dataset_path: Path | str) -> Path:
    return Path(dataset_path).resolve().parent / "artifacts"


def run_training(
    dataset_path: Path | str = HERE / "dataset.csv",
    report_path: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    test_size: float = 0.3,
    seed: int = 42,
    models: Sequence[str] = ("rf", "xgb", "iso"),
    split: str = "group",
    make_plots: bool = True,
    n_estimators_rf: int = 400,
    n_estimators_xgb: int = 400,
) -> Dict[str, object]:
    """Run the full train/test evaluation and return all metrics as a dict.

    Args:
        dataset_path: Path of ``dataset.csv``.
        report_path: Where to store the text report (default ``artifacts/training_report.txt``).
        output_dir: Where to store plots / CSV / JSON (default ``artifacts/``).
        test_size: Held-out fraction (of groups when ``split="group"``).
        seed: Random seed for the split and the models.
        models: Subset of ``("rf", "xgb", "iso")``.
        split: ``"group"`` (base-model grouped, default) or ``"row"``.
        make_plots: Write ``confusion_matrix.png`` / ``feature_importance.png``.
    """
    dataset_path = Path(dataset_path)
    frame = load_dataset(dataset_path)
    metadata_path = dataset_path.resolve().parent / "artifacts" / "dataset_metadata.csv"
    base_models = derive_base_models(frame, metadata_path)
    if report_path is None:
        report_path = resolve_report_path(dataset_path)
    if output_dir is None:
        output_dir = resolve_output_dir(dataset_path)
    output_dir = Path(output_dir)

    features = list(FEATURE_COLUMNS)
    x = frame[features].astype(np.float64).to_numpy()
    y = frame[LABEL_COLUMN].astype(int).to_numpy()
    groups = base_models.to_numpy()

    reporter = Reporter(report_path)
    reporter.log("=" * 78)
    reporter.log("WeightShield detector - train/test evaluation (train.py)")
    reporter.log("=" * 78)
    reporter.log(f"Dataset   : {dataset_path}")
    reporter.log(f"Shape     : {frame.shape}")
    reporter.log(f"Architectures: {base_models.nunique()}")
    reporter.log(f"Clean/tampered: {int((y == CLEAN_LABEL).sum())} / {int((y == TAMPERED_LABEL).sum())}")
    reporter.log(f"Split     : {split} (test_size={test_size}, seed={seed})")

    if split == "group":
        if base_models.nunique() < 3:
            LOGGER.warning("few base models: falling back to a row-wise split")
            splitter = "row"
        else:
            splitter = "group"
    else:
        splitter = "row"

    if splitter == "group":
        split_index = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_index, test_index = next(split_index.split(x, y, groups=groups))
        # make sure both classes are present in the train part
        if len(np.unique(y[train_index])) < 2:
            raise RuntimeError(
                "grouped split produced a single-class training set - "
                "use --split row or a larger test_size"
            )
    else:
        stratify = y if np.min(np.bincount(y)) >= 2 else None
        train_index, test_index = train_test_split(
            np.arange(len(y)), test_size=test_size, random_state=seed, stratify=stratify
        )

    x_train, x_test = x[train_index], x[test_index]
    y_train, y_test = y[train_index], y[test_index]
    test_base_models = base_models.iloc[test_index]
    held_out = sorted(set(groups[test_index]))
    reporter.log(f"Train/test: {len(train_index)} / {len(test_index)} rows")
    if splitter == "group":
        reporter.log(f"Held-out architectures: {', '.join(held_out)}")

    results: Dict[str, object] = {
        "dataset": str(dataset_path),
        "rows": int(frame.shape[0]),
        "split": splitter,
        "seed": int(seed),
        "held_out_models": held_out if splitter == "group" else [],
        "detectors": {},
        "feature_importances": {},
    }
    importance_rows: List[Dict[str, object]] = []

    detectors_run = []

    # ---- Random Forest ------------------------------------------------------
    if "rf" in models:
        rf, y_pred, y_score, metrics = train_random_forest(
            x_train, y_train, x_test, y_test, seed=seed, n_estimators=n_estimators_rf
        )
        results["detectors"]["random_forest"] = metrics  # type: ignore[index]
        results["feature_importances"]["random_forest"] = {  # type: ignore[index]
            name: float(value) for name, value in zip(features, rf.feature_importances_)
        }
        for name, value in zip(features, rf.feature_importances_):
            importance_rows.append({"model": "random_forest", "feature": name, "importance": float(value)})
        detectors_run.append(("Random Forest", y_pred, y_score, metrics, rf.feature_importances_))

    # ---- XGBoost --------------------------------------------------------------
    xgb_metrics = None
    if "xgb" in models:
        try:
            xgb, y_pred, y_score, metrics = train_xgboost(
                x_train, y_train, x_test, y_test, seed=seed, n_estimators=n_estimators_xgb
            )
        except ImportError as exc:
            LOGGER.warning("%s", exc)
            reporter.log("")
            reporter.log(f"XGBoost skipped: {exc}")
        else:
            results["detectors"]["xgboost"] = metrics  # type: ignore[index]
            booster_importances = xgb.get_booster().get_score(importance_type="gain")
            total = sum(booster_importances.values()) or 1.0
            xgb_importance = {
                feature: float(booster_importances.get(f"f{index}", 0.0)) / total
                for index, feature in enumerate(features)
            }
            results["feature_importances"]["xgboost"] = xgb_importance  # type: ignore[index]
            for feature in features:
                importance_rows.append(
                    {"model": "xgboost", "feature": feature, "importance": xgb_importance[feature]}
                )
            xgb_metrics = metrics
            detectors_run.append(("XGBoost", y_pred, y_score, metrics, np.array([xgb_importance[feature] for feature in features])))

    # ---- Isolation Forest -----------------------------------------------------
    if "iso" in models:
        iso, y_pred, y_score, metrics = train_isolation_forest(
            x_train, x_test, y_test, seed=seed
        )
        results["detectors"]["isolation_forest"] = metrics  # type: ignore[index]
        detectors_run.append(("Isolation Forest", y_pred, y_score, metrics, None))

    # ---- report ---------------------------------------------------------------
    for title, y_pred, y_score, metrics, importances in detectors_run:
        reporter.log("")
        reporter.log("-" * 78)
        reporter.log(f"{title}")
        reporter.log("-" * 78)
        reporter.log(f"{'Metric':<12}Value")
        reporter.log(f"{'Accuracy':<12}{metrics['accuracy']:.4f}")
        reporter.log(f"{'Precision':<12}{metrics['precision']:.4f}   (tampered class)")
        reporter.log(f"{'Recall':<12}{metrics['recall']:.4f}   (tampered class)")
        reporter.log(f"{'F1 Score':<12}{metrics['f1']:.4f}   (tampered class)")
        roc = metrics["roc_auc"]
        reporter.log(
            f"{'ROC-AUC':<12}{roc:.4f}" if roc is not None else f"{'ROC-AUC':<12}n/a"
        )
        matrix = metrics["confusion_matrix"]
        reporter.log("")
        reporter.log("Confusion matrix (rows = truth, cols = prediction):")
        reporter.log("                 pred clean   pred tampered")
        reporter.log(f"  true clean     {matrix[0][0]:>10}   {matrix[0][1]:>13}")
        reporter.log(f"  true tampered  {matrix[1][0]:>10}   {matrix[1][1]:>13}")
        if importances is not None and len(importances) == len(features):
            ranked = sorted(zip(features, importances), key=lambda item: item[1], reverse=True)
            reporter.log("")
            reporter.log(f"{title} feature importances (ranked):")
            for name, value in ranked:
                reporter.log(f"  {name:<28}{value:.4f}")

    # ---- pick the best supervised detector for the plots ----------------------
    supervised = {
        title: (metrics, importances)
        for title, _, _, metrics, importances in detectors_run
        if importances is not None
    }
    best_title = None
    if supervised:
        best_title = max(
            supervised,
            key=lambda title: (
                supervised[title][0]["roc_auc"] or 0.0,
                supervised[title][0]["f1"],
            ),
        )
    if make_plots and best_title is not None:
        metrics, importances = supervised[best_title]
        matrix_path = plot_confusion_matrix(
            metrics["confusion_matrix"],
            f"Confusion matrix - {best_title}",
            output_dir / "confusion_matrix.png",
        )
        importance_series = pd.Series(
            list(importances), index=features, dtype=float
        )
        importance_path = plot_feature_importance(
            importance_series,
            f"Feature importances - {best_title}",
            output_dir / "feature_importance.png",
        )
        if matrix_path:
            reporter.log("")
            reporter.log(f"Confusion matrix plot : {matrix_path}")
        if importance_path:
            reporter.log(f"Importance plot       : {importance_path}")

    # ---- exports ----------------------------------------------------------------
    importance_frame = pd.DataFrame(importance_rows)
    if not importance_frame.empty:
        importance_frame = importance_frame.sort_values(
            ["model", "importance"], ascending=[True, False]
        )
        importance_frame.to_csv(output_dir / "feature_importance.csv", index=False)
        reporter.log(f"Feature importance CSV: {output_dir / 'feature_importance.csv'}")

    comparison = pd.DataFrame(
        [
            {
                "detector": title,
                "accuracy": round(metrics["accuracy"], 4),
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "f1": round(metrics["f1"], 4),
                "roc_auc": round(metrics["roc_auc"], 4) if metrics["roc_auc"] is not None else None,
            }
            for title, _, _, metrics, _ in detectors_run
        ]
    )
    results["comparison"] = comparison.to_dict("records")
    reporter.log("")
    reporter.log("=" * 78)
    reporter.log("Summary (metrics for the tampered class)")
    reporter.log("=" * 78)
    reporter.log(comparison.to_string(index=False))

    try:
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        reporter.log(f"Metrics JSON          : {output_dir / 'metrics.json'}")
    except OSError as exc:
        LOGGER.warning("could not write metrics.json: %s", exc)

    saved = reporter.save()
    if saved:
        print(f"\nReport saved to {saved}")
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Random Forest / XGBoost / Isolation Forest detectors on dataset.csv",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default=str(HERE / "dataset.csv"), help="dataset CSV")
    parser.add_argument("--test-size", type=float, default=0.3, help="held-out fraction")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--model",
        nargs="*",
        choices=["rf", "xgb", "iso"],
        default=["rf", "xgb", "iso"],
        help="detectors to train (default: all three)",
    )
    parser.add_argument(
        "--split",
        choices=list(SPLITS),
        default="group",
        help="group = held-out architectures (no leakage); row = naive row-wise split",
    )
    parser.add_argument(
        "--trees-rf", type=int, default=400, help="Random Forest trees"
    )
    parser.add_argument(
        "--trees-xgb", type=int, default=400, help="XGBoost trees"
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="skip confusion_matrix.png / feature_importance.png"
    )
    parser.add_argument("--report", default=None, help="path of the text report")
    parser.add_argument("--output-dir", default=None, help="folder for plots / CSV / JSON")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    try:
        results = run_training(
            dataset_path=args.dataset,
            report_path=args.report,
            output_dir=args.output_dir,
            test_size=args.test_size,
            seed=args.seed,
            models=tuple(args.model),
            split=args.split,
            make_plots=not args.no_plots,
            n_estimators_rf=args.trees_rf,
            n_estimators_xgb=args.trees_xgb,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    comparison = results.get("comparison", [])
    LOGGER.info("done: %s", json.dumps(comparison))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
