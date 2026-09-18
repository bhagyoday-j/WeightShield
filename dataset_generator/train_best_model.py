"""
train_best_model.py
===================

Train, evaluate, improve and **export** the best tampering detector.

Pipeline
--------

1. **Candidates** - Random Forest, Extra Trees and Histogram Gradient Boosting
   (plus XGBoost when installed), each in two feature transforms:

   * ``raw``        - the 27 dataset columns as they are;
   * ``signed_log`` - ``sign(x) * log1p(|x|)`` per feature, which tames the
     heavy-tailed features (``chi_square`` spans 8e-4 .. 9e7) and is the main
     *improvement* over the previous evaluation.

2. **Honest evaluation** - 5-fold **StratifiedGroupKFold** grouped by base
   model: the test fold holds out *entire architectures*, so the scores
   measure generalization to unseen models, not memorized fingerprints.
   Per fold, the decision threshold is tuned on the training folds (maximize
   F1 of the tampered class) and applied to the untouched test fold.

3. **Selection** - the candidate with the best mean out-of-fold ROC-AUC
   (tie-break: F1) wins.

4. **Export** - the winner is refitted on **all** data with the production
   threshold (tuned on the pooled out-of-fold predictions) and saved to
   ``backend/model/weightshield_detector.pkl`` (joblib) together with
   ``model_metadata.json``. ``backend/model/predict.py`` loads it again.

Usage::

    python train_best_model.py                    # full search + export
    python train_best_model.py --folds 5 --seed 42
    python train_best_model.py --no-export        # evaluation only
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

try:  # running as a script / inside Colab
    from feature_extraction import FEATURE_COLUMNS
except ImportError:
    try:
        from .feature_extraction import FEATURE_COLUMNS
    except ImportError:  # torch-free environment: documented schema
        FEATURE_COLUMNS = (
            "mean", "std", "min", "max", "entropy", "skewness", "kurtosis",
            "median", "iqr", "range", "l1_norm", "l2_norm", "sparsity",
            "lsb_entropy", "zero_ratio", "one_ratio", "chi_square", "pattern_score",
            "unique_values_ratio", "precision_histogram", "precision_low_ratio",
            "min_decimal_places_median", "decimal_pattern_score",
            "num_layers", "max_layer_entropy", "mean_layer_entropy",
            "suspicious_layer_count",
        )

LOGGER = logging.getLogger("weightshield.best")

HERE = Path(__file__).resolve().parent
EXPORT_DIR = HERE.parent / "backend" / "model"

LABEL_COLUMN = "label"
NAME_COLUMN = "model_name"
CLEAN_LABEL = 0
TAMPERED_LABEL = 1

TRANSFORMS = ("raw", "signed_log")


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
def apply_transform(x: np.ndarray, transform: str) -> np.ndarray:
    """Apply the requested feature transform (column-wise)."""
    x = np.asarray(x, dtype=np.float64)
    if transform == "raw":
        return x
    if transform == "signed_log":
        return np.sign(x) * np.log1p(np.abs(x))
    raise ValueError(f"unknown transform '{transform}'")


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    """One (name, factory, transform) triple of the model search."""

    name: str
    transform: str
    factory: callable = field(repr=False)
    supervised: bool = True


class SoftVotingEnsemble:
    """Average ``predict_proba`` of tree members, each with its own transform.

    Module-level (picklable) wrapper so the ensemble can be exported with
    joblib like any single-model candidate.
    """

    def __init__(self, members: List[Tuple[str, object]]):
        self.members = members  # list of (transform, unfitted model)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SoftVotingEnsemble":
        for transform, model in self.members:
            xt = apply_transform(x, transform)
            if isinstance(model, HistGradientBoostingClassifier):
                weight = float((y == TAMPERED_LABEL).sum()) / max(float((y == CLEAN_LABEL).sum()), 1.0)
                model.fit(xt, y, sample_weight=np.where(y == TAMPERED_LABEL, 1.0, weight))
            else:
                model.fit(xt, y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        scores = np.mean(
            [model.predict_proba(apply_transform(x, transform))[:, 1] for transform, model in self.members],
            axis=0,
        )
        return np.column_stack([1.0 - scores, scores])


def build_candidates(seed: int) -> List[Candidate]:
    """The model search space (sklearn-native so it runs anywhere)."""

    def rf():
        return RandomForestClassifier(
            n_estimators=600,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        )

    def extra():
        return ExtraTreesClassifier(
            n_estimators=600,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        )

    def histgb():
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.08,
            max_depth=None,
            random_state=seed,
        )

    candidates: List[Candidate] = []
    for transform in TRANSFORMS:
        candidates.append(Candidate(f"random_forest[{transform}]", transform, rf))
        candidates.append(Candidate(f"extra_trees[{transform}]", transform, extra))
        candidates.append(Candidate(f"hist_gb[{transform}]", transform, histgb))

    def ensemble():
        return SoftVotingEnsemble(
            [
                ("signed_log", extra()),
                ("raw", rf()),
                ("raw", histgb()),
            ]
        )

    candidates.append(Candidate("ensemble[et+rf+histgb]", "raw", ensemble))
    try:
        from xgboost import XGBClassifier

        def xgb():
            return XGBClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=seed,
                n_jobs=-1,
                eval_metric="logloss",
            )

        for transform in TRANSFORMS:
            candidates.append(Candidate(f"xgboost[{transform}]", transform, xgb))
    except ImportError:
        LOGGER.info("xgboost not installed - skipping the xgboost candidates")
    return candidates


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def tune_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Decision threshold maximizing **macro-F1** on ``(y_true, scores)``.

    Macro-F1 averages the F1 of the clean and the tampered class, so the
    threshold cannot degenerate to "flag everything" the way a tampered-class
    F1 objective does under the 8:1 class imbalance of this dataset (that
    pathology produced recall 1.0 with clean specificity 0.0 - useless in
    practice). Both errors now cost the same.
    """
    unique = np.unique(scores)
    if unique.size > 1:
        mids = (unique[1:] + unique[:-1]) / 2.0
        grid = np.concatenate([[unique[0] - 1e-6], mids, [unique[-1] + 1e-6]])
    else:
        grid = np.array([unique[0] if unique.size else 0.5])

    best_threshold, best_value = 0.5, -1.0
    for threshold in grid:
        prediction = (scores >= threshold).astype(int)
        f1_tampered = f1_score(y_true, prediction, pos_label=TAMPERED_LABEL, zero_division=0)
        f1_clean = f1_score(y_true, prediction, pos_label=CLEAN_LABEL, zero_division=0)
        value = (f1_tampered + f1_clean) / 2.0
        if value > best_value:
            best_value, best_threshold = value, float(threshold)
    return best_threshold


def metrics_from(y_true: np.ndarray, y_pred: np.ndarray, scores: Optional[np.ndarray]) -> Dict[str, Optional[float]]:
    matrix = confusion_matrix(y_true, y_pred, labels=[CLEAN_LABEL, TAMPERED_LABEL])
    specificity = float(matrix[0, 0] / max(matrix[0].sum(), 1))
    roc = float(roc_auc_score(y_true, scores)) if scores is not None and len(np.unique(y_true)) == 2 else None
    macro_f1 = float(
        (
            f1_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)
            + f1_score(y_true, y_pred, pos_label=CLEAN_LABEL, zero_division=0)
        )
        / 2.0
    )
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "precision": float(precision_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=TAMPERED_LABEL, zero_division=0)),
        "macro_f1": macro_f1,
        "roc_auc": roc,
        "clean_specificity": specificity,
        "confusion_matrix": matrix.tolist(),
    }


def grouped_cv_evaluate(
    candidate: Candidate,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> Dict[str, object]:
    """Out-of-fold evaluation of one candidate (grouped, threshold tuned per fold)."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics: List[Dict[str, Optional[float]]] = []
    oof_scores = np.full(len(y), np.nan, dtype=np.float64)

    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y, groups=groups), start=1):
        x_train_raw, x_test_raw = x[train_idx], x[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        if len(np.unique(y_train)) < 2:
            LOGGER.warning("fold %d: single-class train set, skipped", fold)
            continue

        x_train = apply_transform(x_train_raw, candidate.transform)
        x_test = apply_transform(x_test_raw, candidate.transform)

        model = candidate.factory()
        if candidate.name.startswith("hist_gb"):
            # class imbalance via sample weights (HistGB has no class_weight)
            weights = np.where(y_train == TAMPERED_LABEL, 1.0, float((y_train == 1).sum() / max((y_train == 0).sum(), 1)))
            model.fit(x_train, y_train, sample_weight=weights)
        else:
            model.fit(x_train, y_train)

        if hasattr(model, "predict_proba"):
            train_scores = model.predict_proba(x_train)[:, 1]
            test_scores = model.predict_proba(x_test)[:, 1]
        else:  # pragma: no cover - all candidates are probabilistic today
            train_scores = -model.score_samples(x_train)
            test_scores = -model.score_samples(x_test)

        threshold = tune_threshold(y_train, train_scores)
        y_pred = (test_scores >= threshold).astype(int)
        fold_metrics.append(metrics_from(y_test, y_pred, test_scores))
        oof_scores[test_idx] = test_scores

    mean = {
        key: float(np.mean([m[key] for m in fold_metrics if m[key] is not None]))
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "clean_specificity", "macro_f1")
    }
    std = {
        key: float(np.std([m[key] for m in fold_metrics if m[key] is not None]))
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "clean_specificity", "macro_f1")
    }
    pooled_roc = (
        float(roc_auc_score(y, oof_scores)) if not np.isnan(oof_scores).any() else None
    )
    return {
        "candidate": candidate.name,
        "transform": candidate.transform,
        "folds": fold_metrics,
        "mean": mean,
        "std": std,
        "oof_roc_auc": pooled_roc,
    }


# ---------------------------------------------------------------------------
# Feature-space improvement: relative features are NOT used here on purpose.
# The exported detector must work on a *single* checkpoint's 27 statistics
# (no clean reference required) - the signed_log transform + tuned threshold
# are the improvements that operate in the raw space.
# ---------------------------------------------------------------------------
def select_best(results: List[Dict[str, object]]) -> Dict[str, object]:
    """Pick the candidate with the best mean CV ROC-AUC (tie-break: F1)."""
    return max(
        results,
        key=lambda r: (
            r["mean"]["roc_auc"],
            r["mean"]["f1"],
            r["mean"]["clean_specificity"],
        ),
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def export_model(
    candidate: Candidate,
    x: np.ndarray,
    y: np.ndarray,
    threshold: float,
    cv_summary: Dict[str, object],
    dataset_path: Path,
    export_dir: Path,
) -> Tuple[Path, Path]:
    """Refit the winner on all data and persist it (joblib) + metadata JSON."""
    import joblib

    export_dir.mkdir(parents=True, exist_ok=True)
    model = candidate.factory()
    x_final = apply_transform(x, candidate.transform)
    if candidate.name.startswith("hist_gb"):
        weights = np.where(y == TAMPERED_LABEL, 1.0, float((y == 1).sum() / max((y == 0).sum(), 1)))
        model.fit(x_final, y, sample_weight=weights)
    else:
        model.fit(x_final, y)

    bundle = {
        "model": model,
        "transform": candidate.transform,
        "feature_columns": list(FEATURE_COLUMNS),
        "threshold": float(threshold),
        "label_mapping": {0: "clean", 1: "tampered"},
        "version": "weightshield-detector-1.0",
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
        "algorithm": candidate.name,
        "transform": candidate.transform,
        "threshold": float(threshold),
        "feature_columns": list(FEATURE_COLUMNS),
        "n_features": len(FEATURE_COLUMNS),
        "cv": cv_summary,
        "files": {
            "model": pkl_path.name,
            "metadata": "model_metadata.json",
            "predict": "predict.py",
        },
        "usage": (
            "import joblib; bundle = joblib.load(<pkl>); "
            "x = [[<27 feature values>]]; "
            "x_t = np.sign(x) * np.log1p(np.abs(x)) if bundle['transform'] == 'signed_log' else x; "
            "p = bundle['model'].predict_proba(x_t)[0, 1]; "
            "label = int(p >= bundle['threshold'])"
        ),
    }
    meta_path = export_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return pkl_path, meta_path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def load_dataset(path: Path) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    missing = [c for c in (*FEATURE_COLUMNS, LABEL_COLUMN, NAME_COLUMN) if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    if frame[list(FEATURE_COLUMNS)].isna().any().any():
        raise ValueError(f"{path} contains NaN feature values - run the sanitizing builder")
    x = frame[list(FEATURE_COLUMNS)].astype(np.float64).to_numpy()
    y = frame[LABEL_COLUMN].astype(int).to_numpy()
    groups = frame[NAME_COLUMN].astype(str).str.replace(
        r"_(noise|lsb|quantize|final_layer|random_layer|mixed)_\d+$", "", regex=True
    ).str.replace(
        r"_(noise_small|noise_medium|noise_large|noise_large_5pct|lsb|final_layer|quantize_3dp|quantize_6dp)$",
        "",
        regex=True,
    ).to_numpy()
    return frame, x, y, groups


def run(
    dataset_path: Path = HERE / "dataset.csv",
    n_splits: int = 5,
    seed: int = 42,
    export: bool = True,
    export_dir: Path = EXPORT_DIR,
    reference_isolation_forest: bool = True,
) -> Dict[str, object]:
    """Full search: evaluate all candidates, pick the best, optionally export."""
    frame, x, y, groups = load_dataset(dataset_path)
    LOGGER.info(
        "dataset %s: %d rows (%d clean / %d tampered), %d base models",
        dataset_path,
        len(frame),
        int((y == CLEAN_LABEL).sum()),
        int((y == TAMPERED_LABEL).sum()),
        len(set(groups)),
    )

    candidates = build_candidates(seed)
    results: List[Dict[str, object]] = []
    for candidate in candidates:
        LOGGER.info("evaluating %-28s ...", candidate.name)
        result = grouped_cv_evaluate(candidate, x, y, groups, n_splits, seed)
        results.append(result)
        mean = result["mean"]
        LOGGER.info(
            "  ROC-AUC %.4f (+-%.4f)  macro-F1 %.4f  recall %.4f  specificity %.4f",
            mean["roc_auc"], result["std"]["roc_auc"], mean["macro_f1"],
            mean["recall"], mean["clean_specificity"],
        )

    # unsupervised reference (not a candidate for export)
    iso_result: Optional[Dict[str, object]] = None
    if reference_isolation_forest:
        iso_result = evaluate_isolation_forest_reference(x, y, groups, n_splits, seed)

    best = select_best(results)
    LOGGER.info("BEST: %s (mean CV ROC-AUC %.4f)", best["candidate"], best["mean"]["roc_auc"])

    # production threshold: tuned once on the pooled out-of-fold scores of the winner
    _, best_result = _recompute_oof_threshold(best, x, y, groups, n_splits, seed)
    threshold = best_result["oof_threshold"]

    payload = {
        "dataset": str(dataset_path),
        "rows": int(len(frame)),
        "clean": int((y == CLEAN_LABEL).sum()),
        "tampered": int((y == TAMPERED_LABEL).sum()),
        "n_splits": n_splits,
        "seed": seed,
        "candidates": [
            {
                "candidate": r["candidate"],
                "mean": r["mean"],
                "std": r["std"],
                "oof_roc_auc": r["oof_roc_auc"],
            }
            for r in results
        ],
        "isolation_forest_reference": iso_result,
        "best": {
            "candidate": best["candidate"],
            "transform": best["transform"],
            "mean": best["mean"],
            "std": best["std"],
            "oof_roc_auc": best["oof_roc_auc"],
            "production_threshold": threshold,
        },
    }

    if export:
        candidate = next(c for c in candidates if c.name == best["candidate"])
        pkl_path, meta_path = export_model(
            candidate, x, y, threshold, payload["best"], dataset_path, export_dir
        )
        payload["export"] = {
            "model": str(pkl_path),
            "metadata": str(meta_path),
        }
        LOGGER.info("exported model -> %s", pkl_path)
        LOGGER.info("exported metadata -> %s", meta_path)
    return payload


def _recompute_oof_threshold(
    best: Dict[str, object],
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> Tuple[float, Dict[str, object]]:
    """Re-run the winner's CV collecting out-of-fold scores, tune one threshold."""
    candidate = Candidate(
        name=str(best["candidate"]),
        transform=str(best["transform"]),
        factory=next(
            c.factory for c in build_candidates(seed) if c.name == best["candidate"]
        ),
    )
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for train_idx, test_idx in splitter.split(x, y, groups=groups):
        model = candidate.factory()
        x_train = apply_transform(x[train_idx], candidate.transform)
        if candidate.name.startswith("hist_gb"):
            yt = y[train_idx]
            weights = np.where(yt == TAMPERED_LABEL, 1.0, float((yt == 1).sum() / max((yt == 0).sum(), 1)))
            model.fit(x_train, yt, sample_weight=weights)
        else:
            model.fit(x_train, y[train_idx])
        x_test = apply_transform(x[test_idx], candidate.transform)
        oof[test_idx] = model.predict_proba(x_test)[:, 1]
    threshold = tune_threshold(y, oof)
    return threshold, {"oof_threshold": threshold, "oof_roc_auc": float(roc_auc_score(y, oof))}


def evaluate_isolation_forest_reference(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int
) -> Dict[str, object]:
    """Unsupervised reference numbers (Isolation Forest on signed_log features)."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics: List[Dict[str, Optional[float]]] = []
    for train_idx, test_idx in splitter.split(x, y, groups=groups):
        model = IsolationForest(n_estimators=400, contamination="auto", random_state=seed, n_jobs=-1)
        model.fit(apply_transform(x[train_idx], "signed_log"))
        scores = -model.score_samples(apply_transform(x[test_idx], "signed_log"))
        # flag the top `contamination-rate` scores using the train tamper rate
        rate = float(np.clip(y[train_idx].mean(), 0.01, 0.99))
        cutoff = np.quantile(scores, 1.0 - rate)
        y_pred = (scores >= cutoff).astype(int)
        fold_metrics.append(metrics_from(y[test_idx], y_pred, scores))
    mean = {
        key: float(np.mean([m[key] for m in fold_metrics if m[key] is not None]))
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "clean_specificity")
    }
    return {"candidate": "isolation_forest[signed_log] (reference)", "mean": mean, "folds": fold_metrics}


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Train, evaluate and export the best WeightShield detector")
    parser.add_argument("--dataset", default=str(HERE / "dataset.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-export", action="store_true", help="evaluation only, do not write backend/model")
    parser.add_argument("--export-dir", default=str(EXPORT_DIR))
    args = parser.parse_args(argv)

    payload = run(
        dataset_path=Path(args.dataset),
        n_splits=args.folds,
        seed=args.seed,
        export=not args.no_export,
        export_dir=Path(args.export_dir),
    )
    print("\n" + "=" * 78)
    print("Candidate comparison (grouped CV, mean over folds)")
    print("=" * 78)
    table = pd.DataFrame(payload["candidates"])
    cols = ["candidate", "oof_roc_auc", "mean", "std"]
    table = table[cols]
    for key in ("accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc", "clean_specificity"):
        table[f"{key}"] = table["mean"].apply(lambda m, k=key: round(m[k], 4))
    table = table.drop(columns=["mean", "std"])
    print(table.sort_values("roc_auc", ascending=False).to_string(index=False))
    if payload.get("isolation_forest_reference"):
        print(
            "\nIsolation Forest reference (unsupervised): "
            + json.dumps(payload["isolation_forest_reference"]["mean"], indent=None)
        )
    print(f"\nBest: {payload['best']['candidate']}  threshold={payload['best']['production_threshold']:.4f}")
    if payload.get("export"):
        print(f"Model : {payload['export']['model']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
